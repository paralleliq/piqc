"""What piqc reports about the cluster run.sh builds. Run it through run.sh."""

import json
import os
import re
import subprocess
import uuid
from functools import lru_cache
from typing import Any, Optional

import pytest

# These tests change the cluster, so KUBECONFIG alone isn't enough: it could be
# anyone's. Only run.sh sets this, for the cluster it just made.
if os.environ.get("PIQC_E2E_CLUSTER") != "piqc-e2e":
    pytest.skip("run it with tests/e2e/run.sh", allow_module_level=True)

# PRICES_URL is a constant: piqc has no option to change it, so set it before main()
WITH_PRICES_FROM = (
    "import piqc.pricing as p; p.PRICES_URL = {url!r}; "
    "from piqc.cli.commands import main; main()"
)


def kubectl(*args: str) -> str:
    done = subprocess.run(["kubectl", *args], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, f"kubectl {' '.join(args)}\n{done.stdout}{done.stderr}"
    return done.stdout


def in_scanner(*args: str) -> str:
    return kubectl("-n", "paralleliq-scan", "exec", "scanner", "--", *args)


def piqc(*args: str, prices_url: Optional[str] = None) -> str:
    command = ["piqc"]
    if prices_url:
        command = ["python", "-c", WITH_PRICES_FROM.format(url=prices_url)]
    return in_scanner(*command, "scan", "--mode", "incluster", *args)


def scan_specs(*args: str) -> dict[str, Any]:
    """The JSON output, by deployment name."""
    out = f"/tmp/{uuid.uuid4().hex}"
    piqc("--format", "json", "--combined", "-o", out, *args)
    doc = json.loads(in_scanner("cat", f"{out}/modelspecs.json"))
    specs = doc if isinstance(doc, list) else next(v for v in doc.values() if isinstance(v, list))
    return {s["metadata"]["name"]: s for s in specs}


def scan_facts(*args: str) -> dict[str, Any]:
    """The vllm workload's facts from piqc-facts.json."""
    out = f"/tmp/{uuid.uuid4().hex}"
    piqc("--output-piqc", "-o", out, *args)
    doc = json.loads(in_scanner("cat", f"{out}/piqc-facts.json"))
    found = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if str(node.get("workloadId", "")).endswith("/vllm") and "facts" in node:
                found.append(node["facts"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(doc)
    assert len(found) == 1, f"expected one vllm workload in the facts, got {len(found)}"
    return found[0]


@lru_cache(maxsize=None)
def specs() -> dict[str, Any]:
    return scan_specs()


@lru_cache(maxsize=None)
def facts() -> dict[str, Any]:
    return scan_facts()


@lru_cache(maxsize=None)
def table() -> str:
    return piqc("--format", "table")


def row(output: str, text: str) -> str:
    rows = [line for line in output.splitlines() if text in line]
    assert rows, f"no line with {text!r} in:\n{output}"
    return rows[0]


def test_finds_the_inference_servers_and_nothing_else() -> None:
    assert set(specs()) == {"vllm", "shared-one-gpu", "shared-two-gpus"}
    vllm = specs()["vllm"]
    assert vllm["engine"]["name"] == "vllm"
    assert vllm["engine"]["version"] == "0.11.0"
    assert vllm["model"]["name"] == "meta-llama/Llama-3.1-8B-Instruct"


def test_reads_the_server_and_its_gpu() -> None:
    assert facts()["endpoint.httpPort"]["value"] == 8000
    assert "L4" in facts()["hardware.gpuType"]["value"]
    assert facts()["hardware.gpuCount"]["value"] == 1
    assert facts()["obs.vllm.kvCacheUsagePct"]["value"] == pytest.approx(42)
    assert 500 <= facts()["obs.requestLatency.p95Ms"]["value"] <= 1000


def test_a_shared_gpu_is_named_and_left_out_of_the_cost() -> None:
    for name in ("shared-one-gpu", "shared-two-gpus"):
        resources = specs()[name]["resources"]
        assert resources["gpuWithoutRequest"] is True
        assert resources["nodeGpuType"] == "Tesla-L4"
    assert not specs()["vllm"]["resources"].get("gpuWithoutRequest")

    shared = row(table(), "Tesla-L4*")
    assert shared.count("N/A*") == 5, "utilization, MFU, cost per token, cost and idle cost"
    assert "* uses the GPU without an nvidia.com/gpu request" in table()
    assert "2 deployment(s) use a GPU without an nvidia.com/gpu request" in table()


def dcgm(output: dict[str, Any], name: str, key: str) -> Optional[tuple[float, ...]]:
    found = (output[name].get("runtimeState") or {}).get(key)
    if not found:
        return None
    return found["smActivePct"], found["tensorActivePct"], found["dramActivePct"]


@pytest.fixture(params=["old", "new"])
def exporter_names(request: pytest.FixtureRequest) -> str:
    """dcgm-exporter before 4.9.0, then since. Ends on "new", as deployed."""
    kubectl("-n", "gpu-system", "set", "env", "daemonset/dcgm-exporter", f"DCGM_NAMES={request.param}")
    kubectl("-n", "gpu-system", "rollout", "status", "daemonset/dcgm-exporter", "--timeout=120s")
    return request.param


def test_gpu_activity_under_both_sets_of_names(exporter_names: str) -> None:
    found = scan_specs()
    # its own GPU, by the pod label
    assert dcgm(found, "vllm", "dcgm") == pytest.approx((80, 60, 40))
    # the whole GPU, kept apart from a workload's own
    assert dcgm(found, "shared-one-gpu", "nodeDcgm") == pytest.approx((50, 30, 20))
    assert dcgm(found, "shared-one-gpu", "dcgm") is None
    # two GPUs: nothing says which one it uses, so nothing is claimed
    assert dcgm(found, "shared-two-gpus", "nodeDcgm") is None
    assert dcgm(found, "shared-two-gpus", "dcgm") is None


def test_a_longer_window_sees_enough_requests_for_p95() -> None:
    # the fake server finishes 2 requests a second; p95 needs 20, p99 needs 100
    short, long = facts(), scan_facts("--metrics-window", "15")
    assert short["obs.requestLatency.p95Ms"]["dataConfidence"] == "low"
    assert long["obs.requestLatency.p95Ms"]["dataConfidence"] == "medium"
    assert long["obs.requestLatency.p99Ms"]["dataConfidence"] == "low"


def cost(output: str) -> str:
    """The $/hr column of the deployment with a GPU of its own."""
    own = [line for line in output.splitlines() if "Tesla-L4" in line and "Tesla-L4*" not in line]
    found = re.findall(r"\$\d+\.\d\d\b", own[0]) if own else []
    assert found, f"no cost in:\n{output}"
    return found[0]


def test_live_prices_replace_the_built_in_ones() -> None:
    live = piqc("--format", "table", "--live-prices", prices_url="http://prices.gpu-system:8080/offers.csv")
    assert cost(live) == "$0.50", "the median of the three clouds"
    assert "Live prices: United Compute GPU Price Tracker (CC BY 4.0)" in live
    assert cost(table()) != "$0.50"
    assert "Live prices" not in table()


def test_without_a_connection_the_built_in_prices_are_used() -> None:
    offline = piqc("--format", "table", "--live-prices", prices_url="http://127.0.0.1:9/offers.csv")
    assert "Live GPU prices unavailable, using built-in prices" in offline
    assert cost(offline) == cost(table())


def execs() -> int:
    """Pod execs the API server has finished serving."""
    metrics = kubectl("get", "--raw", "/metrics")
    return sum(
        int(float(line.rsplit(" ", 1)[1]))
        for line in metrics.splitlines()
        if line.startswith("apiserver_request_total{") and 'subresource="exec"' in line
    )


def test_no_exec_never_enters_a_pod() -> None:
    # running piqc is itself one exec, into the scanner pod
    before = execs()
    piqc("--format", "table", "--no-exec")
    assert execs() - before == 1

    before = execs()
    piqc("--format", "table")
    assert execs() - before > 1, "the default scan should exec, or this test proves nothing"
