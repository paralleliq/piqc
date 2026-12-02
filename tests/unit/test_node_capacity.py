"""Unit tests for unallocated GPU node detection (_analyze_node_capacity)."""

from unittest.mock import MagicMock

import pytest
from kubernetes.client import (
    V1Container,
    V1EnvVar,
    V1Node,
    V1NodeStatus,
    V1ObjectMeta,
    V1Pod,
    V1PodSpec,
    V1PodStatus,
    V1ResourceRequirements,
)

from kubernetes.client.exceptions import ApiException

from piqc.core.k8s_client import K8sClient
from piqc.core.orchestrator import ScanOrchestrator


def _make_node(name: str = "gpu-node", gpus: int = 1) -> V1Node:
    return V1Node(
        metadata=V1ObjectMeta(name=name, labels={"nvidia.com/gpu.product": "NVIDIA-GB10"}),
        status=V1NodeStatus(allocatable={"nvidia.com/gpu": str(gpus)}),
    )


def _make_pod(
    name: str,
    node_name: str = "gpu-node",
    image: str = "vllm/vllm-openai:latest",
    runtime_class_name: str | None = None,
    gpu_request: str | None = None,
    env_vars: dict | None = None,
) -> V1Pod:
    requests = {"nvidia.com/gpu": gpu_request} if gpu_request else None
    env = [V1EnvVar(name=k, value=v) for k, v in (env_vars or {}).items()] or None
    container = V1Container(
        name="main",
        image=image,
        env=env,
        resources=V1ResourceRequirements(requests=requests),
    )
    return V1Pod(
        metadata=V1ObjectMeta(name=name, namespace="default"),
        spec=V1PodSpec(
            containers=[container],
            node_name=node_name,
            runtime_class_name=runtime_class_name,
        ),
    )


def _analyze(nodes, pods):
    k8s_client = MagicMock()
    k8s_client.list_nodes.return_value = nodes
    k8s_client.list_all_pods.return_value = pods
    return ScanOrchestrator(k8s_client=k8s_client)._analyze_node_capacity()


class TestAnalyzeNodeCapacity:
    def test_empty_gpu_node_is_unallocated(self):
        result = _analyze([_make_node()], [])
        assert len(result) == 1
        assert result[0].node_name == "gpu-node"
        assert result[0].unallocated_gpus == 1

    def test_pod_requesting_gpu_is_allocated(self):
        result = _analyze([_make_node()], [_make_pod("vllm", gpu_request="1")])
        assert result == []

    def test_shared_gpu_pod_with_nvidia_runtime_class_is_not_unallocated(self):
        """runtimeClassName nvidia, no nvidia.com/gpu request -> GPU in use."""
        pods = [
            _make_pod("vllm-a", runtime_class_name="nvidia"),
            _make_pod("vllm-b", runtime_class_name="nvidia"),
        ]
        assert _analyze([_make_node()], pods) == []

    def test_shared_gpu_pod_with_nvidia_visible_devices_is_not_unallocated(self):
        pods = [_make_pod("vllm", env_vars={"NVIDIA_VISIBLE_DEVICES": "all"})]
        assert _analyze([_make_node()], pods) == []

    def test_nvidia_visible_devices_void_still_unallocated(self):
        pods = [_make_pod("cpu-job", env_vars={"NVIDIA_VISIBLE_DEVICES": "void"})]
        assert len(_analyze([_make_node()], pods)) == 1

    def test_shared_gpu_pod_on_other_node_does_not_hide_empty_node(self):
        nodes = [_make_node("gpu-node"), _make_node("empty-node")]
        pods = [_make_pod("vllm", node_name="gpu-node", runtime_class_name="nvidia")]
        result = _analyze(nodes, pods)
        assert [n.node_name for n in result] == ["empty-node"]

    def test_gpu_infra_daemon_does_not_count_as_usage(self):
        """dcgm-exporter often runs with runtimeClassName nvidia; node is still idle."""
        pods = [
            _make_pod(
                "dcgm-exporter-abcde",
                image="nvcr.io/nvidia/k8s/dcgm-exporter:3.3.0",
                runtime_class_name="nvidia",
            )
        ]
        assert len(_analyze([_make_node()], pods)) == 1


def _fake_list_all_pods(pods):
    """Apply status.phase field selectors (=, !=, comma = AND) like the API."""
    def _list(field_selector=None):
        result = pods
        for clause in (field_selector or "").split(","):
            if not clause:
                continue
            if "!=" in clause:
                value = clause.split("!=", 1)[1]
                result = [p for p in result if p.status.phase != value]
            else:
                value = clause.split("=", 1)[1]
                result = [p for p in result if p.status.phase == value]
        return result
    return _list


class TestScheduledPendingPods:
    """A Pending pod already bound to a node holds its GPUs (#53)."""

    def _analyze_with_phases(self, pods):
        k8s_client = MagicMock()
        k8s_client.list_nodes.return_value = [_make_node(gpus=1)]
        k8s_client.list_all_pods.side_effect = _fake_list_all_pods(pods)
        return ScanOrchestrator(k8s_client=k8s_client)._analyze_node_capacity()

    def test_scheduled_pending_pod_counts_as_allocated(self):
        pod = _make_pod("vllm", gpu_request="1")
        pod.status = V1PodStatus(phase="Pending")
        assert self._analyze_with_phases([pod]) == []

    def test_finished_pod_does_not_count_as_allocated(self):
        pod = _make_pod("job", gpu_request="1")
        pod.status = V1PodStatus(phase="Succeeded")
        result = self._analyze_with_phases([pod])
        assert len(result) == 1
        assert result[0].unallocated_gpus == 1


class TestPodListFailure:
    """A failed pod list must not read as 'no GPUs allocated' (#52)."""

    def test_pod_list_error_raises_instead_of_reporting_all_nodes_unallocated(self):
        k8s_client = MagicMock()
        k8s_client.list_nodes.return_value = [_make_node(gpus=8)]
        k8s_client.list_all_pods.side_effect = RuntimeError("timed out")
        with pytest.raises(RuntimeError):
            ScanOrchestrator(k8s_client=k8s_client)._analyze_node_capacity()

    def test_list_all_pods_raises_on_server_error(self):
        client = K8sClient.__new__(K8sClient)
        client.timeout = 5
        client.MAX_RETRIES = 1
        client.core_api = MagicMock()
        client.core_api.list_pod_for_all_namespaces.side_effect = ApiException(status=500, reason="boom")
        with pytest.raises(ApiException):
            client.list_all_pods(field_selector="status.phase=Running")
