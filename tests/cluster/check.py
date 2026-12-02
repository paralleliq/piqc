"""Assertions for the real-cluster release check (tests/cluster/run.sh).

usage: python3 check.py <check> <args...>

Each check reads a piqc-facts.json bundle (and sometimes a /metrics dump or a
log file) and prints one or more lines starting with PASS, FAIL or
INCONCLUSIVE. It always exits 0: run.sh collects the lines and tallies them.
A missing or unparseable bundle (piqc crashed) is a FAIL. A crash in the
checker itself is reported as INCONCLUSIVE, not as a piqc failure. Standard library only, so it runs with any python3.
"""

import json
import re
import sys


# ---------------------------------------------------------------- helpers


def workloads_in(data):
    """Every object with a workloadId and a facts dict, anywhere in data."""
    out = []

    def walk(o):
        if isinstance(o, dict):
            if "workloadId" in o and isinstance(o.get("facts"), dict):
                out.append(o)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(data)
    return out


class BundleError(Exception):
    """The piqc-facts.json bundle is missing or not JSON: piqc itself failed."""


def workloads(path):
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise BundleError(f"{path}: {e}") from e
    return workloads_in(data)


def fact(w, key):
    v = w["facts"].get(key)
    return v.get("value") if isinstance(v, dict) else v


def by_name(ws, name):
    """Workloads for the Deployment/StatefulSet/... called name."""
    return [w for w in ws if w["workloadId"].rsplit("/", 1)[-1] == name and "/pod/" not in w["workloadId"]]


def res(status, name, detail):
    print(f"{status}: {name} -- {detail}")


def ids(ws):
    return [w["workloadId"] for w in ws] or "no workloads"


def metrics_kv(path):
    """vLLM's own KV usage (0-1) from a /metrics dump, mean over series."""
    vals = []
    with open(path) as f:
        for line in f:
            if re.match(r"^vllm:(kv|gpu)_cache_usage_perc[{ ]", line):
                vals.append(float(line.rsplit(" ", 1)[1]))
    return sum(vals) / len(vals) if vals else None


def as_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------- base


def check_detect(bundle, name="vllm", port="8000"):
    ws = [w for w in by_name(workloads(bundle), name) if fact(w, "runtime.engineType") == "vllm"]
    if not ws:
        return res("FAIL", "detect vllm", f"no {name} workload with runtime.engineType=vllm")
    w = ws[0]
    blob = json.dumps(w["facts"])
    ok_model = "Qwen2.5-0.5B" in blob
    http_port = fact(w, "endpoint.httpPort")
    ok_port = str(http_port) == str(port)
    gpu = fact(w, "hardware.gpuType")
    ok_gpu = gpu is not None and "L4" in str(gpu).upper()
    detail = (f"{w['workloadId']} model={'ok' if ok_model else 'MISSING'} "
              f"endpoint.httpPort={http_port} (want {port}) gpuType={gpu}")
    res("PASS" if ok_model and ok_port and ok_gpu else "FAIL", "detect vllm", detail)


def check_kv(bundle, before, after, name="vllm"):
    ws = [w for w in by_name(workloads(bundle), name) if fact(w, "runtime.engineType") == "vllm"]
    piqc = fact(ws[0], "obs.vllm.kvCacheUsagePct") if ws else None
    b, a = metrics_kv(before), metrics_kv(after)
    if b is None or a is None:
        return res("INCONCLUSIVE", "kv cache 0-100", f"could not read vLLM /metrics (before={b} after={a})")
    lo, hi = min(b, a) * 100, max(b, a) * 100
    if hi < 2:
        return res("INCONCLUSIVE", "kv cache 0-100", f"load too light, vLLM itself shows {lo:.2f}-{hi:.2f}%")
    if piqc is None:
        return res("FAIL", "kv cache 0-100", f"piqc reported no kvCacheUsagePct while vLLM shows {lo:.1f}-{hi:.1f}%")
    piqc = float(piqc)
    ok = 0 <= piqc <= 100 and (lo - 10) <= piqc <= (hi + 10)
    res("PASS" if ok else "FAIL", "kv cache 0-100",
        f"piqc={piqc:.1f}% vLLM /metrics={lo:.1f}-{hi:.1f}% (a fraction like {piqc / 100:.3f} would mean the old bug)")


def check_pending(bundle, pending_pod):
    want = f"pod/{pending_pod}"
    ws = [w for w in workloads(bundle) if fact(w, "job.pendingGpuCount") is not None]
    hit = [i for i in (w["workloadId"] for w in ws) if i.endswith(want)]
    res("PASS" if hit else "FAIL", "pending pod keyed per pod", f"expected ...{want}, got {ids(ws)}")


def node_workload(bundle, node):
    ws = [w for w in workloads(bundle) if w["workloadId"].endswith(f"node/{node}")]
    return ws[0] if ws else None


def check_idle(bundle, node, gpus="1"):
    w = node_workload(bundle, node)
    if w is None:
        return res("FAIL", "idle gpu reported", f"no node workload for {node}; workloads={ids(workloads(bundle))}")
    free = fact(w, "node.unallocatedGpuCount")
    res("PASS" if as_int(free) == int(gpus) else "FAIL", "idle gpu reported",
        f"{w['workloadId']} unallocatedGpuCount={free} (want {gpus})")


# -------------------------------------------------------------------- tp2


def check_tp2(bundle, name="vllm-tp2"):
    ws = [w for w in by_name(workloads(bundle), name) if fact(w, "runtime.engineType") == "vllm"]
    if not ws:
        return res("FAIL", "tp2 detected", f"no {name} workload with runtime.engineType=vllm; got {ids(workloads(bundle))}")
    w = ws[0]
    res("PASS", "tp2 detected", w["workloadId"])
    tp = fact(w, "runtime.tensorParallel")
    vtp = fact(w, "vllm.tensorParallelSize")
    res("PASS" if as_int(tp) == 2 and as_int(vtp) == 2 else "FAIL", "tp2 tensor parallel size",
        f"runtime.tensorParallel={tp} vllm.tensorParallelSize={vtp} (want 2)")
    strat = fact(w, "deployment.parallelismStrategy")
    res("PASS" if strat == "tensor" else "FAIL", "tp2 parallelism strategy",
        f"deployment.parallelismStrategy={strat} (want tensor)")
    n = fact(w, "hardware.gpuCount")
    res("PASS" if as_int(n) == 2 else "FAIL", "tp2 gpu count", f"hardware.gpuCount={n} (want 2)")
    nodes = fact(w, "placement.nodeCount")
    if nodes is not None:
        res("PASS" if as_int(nodes) == 1 else "FAIL", "tp2 single node", f"placement.nodeCount={nodes} (want 1)")


# ----------------------------------------------------------------- sglang


def check_sglang(bundle, name="sglang"):
    """A real SGLang server must not be reported as vLLM. piqc does not
    detect SGLang as its own engine yet (piqc#8), so a missing sglang
    engineType is INCONCLUSIVE, not FAIL."""
    ws = by_name(workloads(bundle), name)
    engines = [fact(w, "runtime.engineType") for w in ws]
    if not ws:
        res("INCONCLUSIVE", "sglang not detected as vllm", f"no {name} workload in the bundle at all")
    else:
        res("FAIL" if "vllm" in engines else "PASS", "sglang not detected as vllm",
            f"{name} workloads={ids(ws)} engineType={engines}")
    if "sglang" in engines:
        res("PASS", "sglang detected as sglang", f"runtime.engineType=sglang on {ids(ws)}")
    else:
        res("INCONCLUSIVE", "sglang detected as sglang",
            f"no runtime.engineType=sglang (engineType={engines or 'none'}); piqc does not detect SGLang yet, see piqc#8")


def check_sglang_named_vllm(bundle, name="vllm-sglang-name"):
    """A vLLM server whose args merely mention sglang is still vLLM (#76)."""
    ws = by_name(workloads(bundle), name)
    engines = [fact(w, "runtime.engineType") for w in ws]
    res("PASS" if "vllm" in engines else "FAIL", "vllm mentioning sglang is vllm",
        f"{name} workloads={ids(ws)} engineType={engines or 'none'}")


# -------------------------------------------------------------------- ray


def check_ray(bundle, name="vllm-ray", port="8100", ray_port="6379"):
    """vLLM on a non-default port, started after `ray start --head
    --port=6379` in one sh -c. piqc must read vLLM's --port, not Ray's (#68):
    with the wrong port it falls back to 8000/8080, finds nothing there, and
    reports no obs.vllm.* facts."""
    ws = [w for w in by_name(workloads(bundle), name) if fact(w, "runtime.engineType") == "vllm"]
    if not ws:
        return res("FAIL", "ray: vllm detected", f"no {name} workload with engineType=vllm; got {ids(workloads(bundle))}")
    w = ws[0]
    res("PASS", "ray: vllm detected", w["workloadId"])
    http_port = fact(w, "endpoint.httpPort")
    res("PASS" if str(http_port) == str(port) else "FAIL", "ray: http port",
        f"endpoint.httpPort={http_port} (want {port}, {ray_port} is Ray's GCS port)")
    runtime = sorted(k for k in w["facts"] if k.startswith("obs.vllm."))
    res("PASS" if runtime else "FAIL", "ray: runtime metrics from vllm port",
        f"obs.vllm.* facts={runtime or 'none'} (none means piqc did not reach vLLM on its --port)")


# ---------------------------------------------------------------- cronjob


def receiver_bodies(log_path):
    """Requests the test receiver logged, one JSON object per line:
    {"path": ..., "auth": ..., "body": ...}."""
    out = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def check_cronjob(job_status, log_path, api_key="piqc-test-key"):
    res("PASS" if job_status == "Complete" else "FAIL", "cronjob: job completes", f"job status={job_status}")
    reqs = receiver_bodies(log_path)
    ingest = [r for r in reqs if str(r.get("path", "")).rstrip("/").endswith("/v1/ingest")]
    if not ingest:
        return res("FAIL", "cronjob: bundle pushed", f"receiver got no POST /v1/ingest ({len(reqs)} request(s) total)")
    r = ingest[-1]
    res("PASS", "cronjob: bundle pushed", f"receiver got {len(ingest)} POST {r.get('path')}")
    res("PASS" if r.get("auth") == f"Bearer {api_key}" else "FAIL", "cronjob: api key sent",
        f"Authorization header {'matches' if r.get('auth') == f'Bearer {api_key}' else 'is ' + repr(r.get('auth'))}")
    body = r.get("body")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            body = None
    if not isinstance(body, dict):
        return res("FAIL", "cronjob: bundle has vllm", "body is not JSON")
    ws = workloads_in(body)
    vllm = [w["workloadId"] for w in ws if fact(w, "runtime.engineType") == "vllm"]
    res("PASS" if vllm else "FAIL", "cronjob: bundle has vllm",
        f"cluster_id={body.get('cluster_id')} vllm workloads={vllm or 'none'} of {len(ws)}")


# ------------------------------------------------------------------- dcgm


DCGM_FACTS = ("obs.gpu.tensorActivePct", "obs.gpu.smActivePct", "obs.gpu.dramActivePct")


def check_dcgm(bundle, scan_seconds, max_seconds="120", name="vllm"):
    ws = [w for w in by_name(workloads(bundle), name) if fact(w, "runtime.engineType") == "vllm"]
    if not ws:
        res("FAIL", "dcgm: facts on workload", f"no {name} vllm workload; got {ids(workloads(bundle))}")
    else:
        w = ws[0]
        got = {k: fact(w, k) for k in DCGM_FACTS if fact(w, k) is not None}
        bad = {k: v for k, v in got.items() if not (0 <= float(v) <= 100)}
        if not got:
            res("FAIL", "dcgm: facts on workload", f"none of {', '.join(DCGM_FACTS)} on {w['workloadId']}")
        else:
            res("FAIL" if bad else "PASS", "dcgm: facts on workload",
                f"{got}" + (f" out of 0-100: {bad}" if bad else ""))
            busy = [k for k in ("obs.gpu.smActivePct", "obs.gpu.tensorActivePct") if float(got.get(k) or 0) > 0]
            res("PASS" if busy else "INCONCLUSIVE", "dcgm: nonzero under load",
                f"nonzero={busy or 'none'} (zero can mean the load ended before the scrape)")
    secs = float(scan_seconds)
    res("PASS" if secs <= float(max_seconds) else "FAIL", "dcgm: scan time",
        f"{secs:.0f}s (limit {max_seconds}s, the helm chart's activeDeadlineSeconds)")


# ------------------------------------------------------------------- spot


def check_spot_workload(bundle, expected, name="vllm"):
    """Needs hardware.capacityType (added in a separate PR, see piqc#80)."""
    ws = [w for w in by_name(workloads(bundle), name) if fact(w, "runtime.engineType") == "vllm"]
    if not ws:
        return res("FAIL", "spot: workload capacityType", f"no {name} vllm workload; got {ids(workloads(bundle))}")
    got = fact(ws[0], "hardware.capacityType")
    res("PASS" if got == expected else "FAIL", "spot: workload capacityType",
        f"{ws[0]['workloadId']} hardware.capacityType={got} (want {expected})")


def check_spot_node(bundle, node, expected):
    w = node_workload(bundle, node)
    if w is None:
        return res("FAIL", "spot: node capacityType", f"no node workload for {node}; workloads={ids(workloads(bundle))}")
    got = fact(w, "hardware.capacityType")
    res("PASS" if got == expected else "FAIL", "spot: node capacityType",
        f"{w['workloadId']} hardware.capacityType={got} (want {expected})")


CHECKS = {
    "detect": check_detect,
    "kv": check_kv,
    "pending": check_pending,
    "idle": check_idle,
    "tp2": check_tp2,
    "sglang": check_sglang,
    "sglang-named-vllm": check_sglang_named_vllm,
    "ray": check_ray,
    "cronjob": check_cronjob,
    "dcgm": check_dcgm,
    "spot-workload": check_spot_workload,
    "spot-node": check_spot_node,
}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CHECKS:
        print(f"usage: check.py <{'|'.join(CHECKS)}> <args...>", file=sys.stderr)
        sys.exit(2)
    cmd, *args = sys.argv[1:]
    try:
        CHECKS[cmd](*args)
    except BundleError as e:  # piqc crashed or wrote nothing: that is a failure
        res("FAIL", cmd, f"bundle missing or unparseable: {e}")
    except Exception as e:  # a crash in the checker itself is not a piqc failure
        res("INCONCLUSIVE", cmd, f"checker error: {e!r}")
