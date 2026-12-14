"""--no-exec must stop every pod exec, not only nvidia-smi and CPU stats."""

from unittest.mock import MagicMock, patch

import click
from click.testing import CliRunner
from kubernetes.client import (
    V1Container,
    V1ObjectMeta,
    V1Pod,
    V1PodSpec,
    V1PodStatus,
    V1ResourceRequirements,
)

from piqc.cli import commands
from piqc.collectors.vllm_api_client import VLLMAPIClient


def _vllm_pod():
    return V1Pod(
        metadata=V1ObjectMeta(name="phi-4-0", namespace="inference", labels={"app": "phi-4"}),
        spec=V1PodSpec(
            node_name="node-1",
            containers=[
                V1Container(
                    name="vllm",
                    image="vllm/vllm-openai:v0.10.0",
                    command=["vllm", "serve", "microsoft/phi-4"],
                    args=["--port", "8000"],
                    resources=V1ResourceRequirements(limits={"nvidia.com/gpu": "1"}),
                )
            ],
        ),
        status=V1PodStatus(phase="Running", pod_ip="10.0.0.1"),
    )


def _scan(args, tmp_path, pod_ip_reachable):
    """Run the real scan on one vLLM pod. Returns (CLI result, commands exec'd, JSON written)."""
    pod = _vllm_pod()
    k8s = MagicMock()
    k8s.get_connection_info.return_value = {"context": "ctx", "cluster": "c"}
    k8s.context = k8s.cluster_name = "test"
    k8s.list_namespaces.return_value = ["inference"]
    k8s.list_pods.return_value = [pod]
    k8s.list_nodes.return_value = []
    executed = []

    def exec_in_pod(pod_name, namespace, command, **kwargs):
        executed.append(command)
        script = command[-1]
        if "/health" in script:
            return "200\n", ""
        if "/metrics" in script:
            return "vllm:num_requests_running 2\n", ""
        return "", ""

    k8s.exec_in_pod.side_effect = exec_in_pod
    with patch.object(commands, "K8sClient", return_value=k8s), \
            patch.object(VLLMAPIClient, "get_health", return_value=pod_ip_reachable), \
            patch.object(VLLMAPIClient, "get_models", return_value=[]), \
            patch.object(VLLMAPIClient, "get_version", return_value=None), \
            patch.object(VLLMAPIClient, "get_metrics_raw", return_value="vllm:num_requests_running 7\n"), \
            patch("piqc.collectors.vllm_api_client.time.sleep"):
        out = CliRunner().invoke(
            commands.scan,
            ["-n", "inference", "--format", "json", "-o", str(tmp_path), *args],
            env={"COLUMNS": "400"},
        )
    assert out.exit_code == 0, out.output
    written = "".join(p.read_text() for p in tmp_path.glob("*.json"))
    assert "microsoft/phi-4" in written
    return out, executed, written


def test_default_scan_execs_into_the_pod(tmp_path):
    """Without the flag the same scan does exec, so the tests below can fail."""
    _, executed, written = _scan([], tmp_path, pod_ip_reachable=False)
    tools = {command[0].rsplit("/", 1)[-1] for command in executed}
    assert {"nvidia-smi", "sh", "python3"} <= tools
    assert '"requestsRunning": 2' in written


def test_no_exec_runs_nothing_in_the_pod(tmp_path):
    out, executed, written = _scan(["--no-exec"], tmp_path, pod_ip_reachable=False)
    assert executed == []
    assert "requestsRunning" not in written
    assert "pod exec is off (--no-exec)" in written
    assert "No vLLM runtime metrics for 1 deployment(s)" in " ".join(
        click.unstyle(out.output).split()
    )


def test_no_exec_still_reads_vllm_over_http(tmp_path):
    out, executed, written = _scan(["--no-exec"], tmp_path, pod_ip_reachable=True)
    assert executed == []
    assert '"requestsRunning": 7' in written
    assert "pod exec is off" not in written
    assert "No vLLM runtime metrics" not in click.unstyle(out.output)


def test_facts_bundle_note_mentions_no_exec(tmp_path):
    _, executed, written = _scan(["--no-exec", "--output-piqc"], tmp_path, pod_ip_reachable=False)
    assert executed == []
    assert "With --no-exec it is only read over the pod IP" in written


def test_server_that_fails_after_the_health_check(tmp_path):
    with patch.object(VLLMAPIClient, "get_runtime_metrics", side_effect=RuntimeError("boom")):
        out, executed, _ = _scan(["--no-exec"], tmp_path, pod_ip_reachable=True)
    assert executed == []
    assert "vLLM couldn't be read over the pod IP" in " ".join(click.unstyle(out.output).split())
