"""Unit tests for check.py's assertions, on synthetic bundles. No cluster."""

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("cluster_check", Path(__file__).with_name("check.py"))
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def _bundle(tmp_path, objects, name="b.json"):
    p = tmp_path / name
    p.write_text(json.dumps({"schemaVersion": "piqc-scan.v0.1", "objects": objects}))
    return str(p)


def _w(workload_id, **facts):
    return {"workloadId": workload_id, "facts": {k: {"value": v} for k, v in facts.items()}}


def _lines(capsys):
    return capsys.readouterr().out.strip().splitlines()


def test_tp2_passes_on_tensor_parallel_two(tmp_path, capsys):
    b = _bundle(tmp_path, [_w("ns/inference/deployment/vllm-tp2", **{
        "runtime.engineType": "vllm", "runtime.tensorParallel": 2, "vllm.tensorParallelSize": 2,
        "deployment.parallelismStrategy": "tensor", "hardware.gpuCount": 2, "placement.nodeCount": 1})])
    check.check_tp2(b)
    out = _lines(capsys)
    assert out and all(line.startswith("PASS") for line in out)


def test_tp2_fails_on_one_gpu(tmp_path, capsys):
    b = _bundle(tmp_path, [_w("ns/inference/deployment/vllm-tp2", **{
        "runtime.engineType": "vllm", "hardware.gpuCount": 1})])
    check.check_tp2(b)
    assert any(line.startswith("FAIL: tp2 gpu count") for line in _lines(capsys))


def test_sglang_misdetected_as_vllm_fails(tmp_path, capsys):
    b = _bundle(tmp_path, [_w("ns/inference/deployment/sglang", **{"runtime.engineType": "vllm"})])
    check.check_sglang(b)
    assert _lines(capsys)[0].startswith("FAIL: sglang not detected as vllm")


def test_sglang_absent_is_inconclusive(tmp_path, capsys):
    b = _bundle(tmp_path, [])
    check.check_sglang(b)
    out = _lines(capsys)
    assert out[0].startswith("INCONCLUSIVE: sglang not detected as vllm") and out[1].startswith("INCONCLUSIVE")


def test_sglang_unknown_engine_passes(tmp_path, capsys):
    b = _bundle(tmp_path, [_w("ns/inference/deployment/sglang", **{"runtime.engineType": "unknown"})])
    check.check_sglang(b)
    assert _lines(capsys)[0].startswith("PASS: sglang not detected as vllm")


def test_ray_wrong_port_fails(tmp_path, capsys):
    # what a #68 regression looks like: vLLM not reached, so no obs.vllm.* facts
    b = _bundle(tmp_path, [_w("ns/inference/deployment/vllm-ray", **{
        "runtime.engineType": "vllm", "endpoint.httpPort": 6379})])
    check.check_ray(b, "vllm-ray", "8100", "6379")
    out = "\n".join(_lines(capsys))
    assert "FAIL: ray: http port" in out
    assert "FAIL: ray: runtime metrics" in out


def test_ray_right_port_passes(tmp_path, capsys):
    b = _bundle(tmp_path, [_w("ns/inference/deployment/vllm-ray", **{
        "runtime.engineType": "vllm", "endpoint.httpPort": 8100, "obs.vllm.requestsRunning": 0})])
    check.check_ray(b, "vllm-ray", "8100", "6379")
    out = _lines(capsys)
    assert len(out) == 3 and all(line.startswith("PASS") for line in out)


def test_detect_port_must_match_exactly(tmp_path, capsys):
    b = _bundle(tmp_path, [_w("ns/inference/deployment/vllm", **{
        "runtime.engineType": "vllm", "model.name": "Qwen/Qwen2.5-0.5B-Instruct",
        "hardware.gpuType": "L4", "endpoint.httpPort": 8080, "obs.vllm.note": "8000"})])
    check.check_detect(b)
    assert _lines(capsys)[0].startswith("FAIL: detect vllm")


def _run_cli(*args):
    import subprocess
    import sys
    return subprocess.run([sys.executable, str(Path(check.__file__)), *args],
                          capture_output=True, text=True).stdout.strip()


def test_missing_bundle_is_fail(tmp_path):
    assert _run_cli("detect", str(tmp_path / "nope.json")).startswith("FAIL: detect -- bundle missing")


def test_unparseable_bundle_is_fail(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("Traceback (most recent call last):")
    assert _run_cli("tp2", str(p)).startswith("FAIL: tp2 -- bundle missing or unparseable")


def test_checker_crash_is_inconclusive(tmp_path):
    p = tmp_path / "b.json"
    p.write_text("{}")
    assert _run_cli("dcgm", str(p), "not-a-number").splitlines()[-1].startswith("INCONCLUSIVE: dcgm -- checker error")


def test_cronjob_reads_receiver_log(tmp_path, capsys):
    payload = {"cluster_id": "piqc-cluster-test", "workloads": [
        _w("ns/inference/deployment/vllm", **{"runtime.engineType": "vllm"})]}
    log = tmp_path / "receiver.txt"
    log.write_text("noise\n" + json.dumps({
        "path": "/v1/ingest", "auth": "Bearer piqc-test-key", "body": json.dumps(payload)}) + "\n")
    check.check_cronjob("Complete", str(log))
    out = _lines(capsys)
    assert len(out) == 4 and all(line.startswith("PASS") for line in out)


def test_cronjob_no_push_fails(tmp_path, capsys):
    log = tmp_path / "receiver.txt"
    log.write_text("")
    check.check_cronjob("Failed", str(log))
    out = _lines(capsys)
    assert out[0].startswith("FAIL") and out[1].startswith("FAIL: cronjob: bundle pushed")


def test_dcgm_facts_and_scan_time(tmp_path, capsys):
    b = _bundle(tmp_path, [_w("ns/inference/deployment/vllm", **{
        "runtime.engineType": "vllm", "obs.gpu.smActivePct": 40.5, "obs.gpu.tensorActivePct": 12.0})])
    check.check_dcgm(b, "150", "120")
    out = _lines(capsys)
    assert out[0].startswith("PASS: dcgm: facts") and out[1].startswith("PASS: dcgm: nonzero")
    assert out[2].startswith("FAIL: dcgm: scan time")


def test_spot_workload_and_node(tmp_path, capsys):
    b = _bundle(tmp_path, [
        _w("ns/inference/deployment/vllm", **{"runtime.engineType": "vllm", "hardware.capacityType": "spot"}),
        _w("ns/gpu-pool/node/n1", **{"hardware.capacityType": "on-demand"}),
    ])
    check.check_spot_workload(b, "spot")
    check.check_spot_node(b, "n1", "spot")
    out = _lines(capsys)
    assert out[0].startswith("PASS") and out[1].startswith("FAIL")
