"""Deployments that use a GPU without an nvidia.com/gpu request (#96)."""

import json
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest
from kubernetes.client import (
    V1Container,
    V1Node,
    V1NodeStatus,
    V1ObjectMeta,
    V1OwnerReference,
    V1Pod,
    V1PodSpec,
    V1PodStatus,
    V1ResourceRequirements,
)
from rich.console import Console

from piqc.core.orchestrator import ScanOrchestrator
from piqc.generators.piqc_generator import PIQCGenerator
from piqc.generators.table_generator import TableGenerator
from piqc.models.modelspec import GPUInfo


def _node(labels=None):
    return V1Node(
        metadata=V1ObjectMeta(name="spark", labels=labels),
        spec=MagicMock(provider_id=None),
        status=V1NodeStatus(allocatable={"nvidia.com/gpu": "1"}),
    )


def _container(name, limits=None, **kwargs):
    return V1Container(
        name=name, resources=V1ResourceRequirements(limits=limits, requests=limits), **kwargs
    )


def _pod(name, runtime_class="nvidia", gpus=None, limits=None, init_limits=None):
    if gpus:
        limits = {"nvidia.com/gpu": gpus}
    return V1Pod(
        metadata=V1ObjectMeta(
            name=f"{name}-abc12-xyz",
            namespace="ai",
            owner_references=[
                V1OwnerReference(api_version="apps/v1", kind="ReplicaSet", name=f"{name}-abc12", uid="1")
            ],
        ),
        spec=V1PodSpec(
            node_name="spark",
            runtime_class_name=runtime_class,
            containers=[
                _container(
                    "vllm", limits,
                    image="vllm/vllm-openai:v0.10.0", args=["--model", f"org/{name}-7B"],
                )
            ],
            init_containers=[_container("init", init_limits)] if init_limits else None,
        ),
        status=V1PodStatus(phase="Running"),
    )


def _scan(pods, labels=None, runtime=False):
    k8s = MagicMock(cluster_name="c", context="c")
    k8s.list_namespaces.return_value = ["ai"]
    k8s.list_nodes.return_value = [_node(labels)]
    k8s.list_all_pods.return_value = pods

    def list_pods(namespace=None, field_selector="", **_):
        if field_selector.startswith("metadata.name="):
            return [p for p in pods if p.metadata.name == field_selector.split("=", 1)[1]]
        return pods

    k8s.list_pods.side_effect = list_pods
    return ScanOrchestrator(k8s_client=k8s, enable_exec=False, enable_runtime_collection=runtime, workers=1).scan()


def _table(specs):
    buf = StringIO()
    TableGenerator(Console(file=buf, width=220)).generate_summary_table(specs)
    return buf.getvalue()


GB10 = {"nvidia.com/gpu.product": "NVIDIA-GB10"}


class TestSharedGpu:
    def test_table_says_why_the_columns_are_empty(self):
        result = _scan([_pod("phi"), _pod("qwen"), _pod("llama")], GB10)
        out = _table(result.modelspecs)

        rows = [line for line in out.splitlines() if "org/" in line]
        assert len(rows) == 3
        for row in rows:
            cells = [c.strip() for c in row.strip("│ ").split("│")]
            assert cells[2] == "NVIDIA-GB10*"
            assert cells[5:] == ["N/A*"] * 5
        assert "without an nvidia.com/gpu request (shared GPU)" in out
        assert "3 deployment(s) use a GPU without an nvidia.com/gpu request" in out
        assert "Total GPU spend rate" not in out

    def test_gpu_type_stays_unknown_without_the_product_label(self):
        spec = _scan([_pod("phi")], {"node.kubernetes.io/instance-type": "k3s"}).modelspecs[0]
        assert spec.resources.gpu_without_request is True
        assert spec.resources.node_gpu_type is None
        assert "│ N/A* " in _table([spec])

    def test_no_gpu_is_attributed_to_the_deployment(self):
        output = _scan([_pod("phi")], GB10).modelspecs[0].to_dict()
        assert output["resources"]["gpuWithoutRequest"] is True
        assert output["resources"]["nodeGpuType"] == "NVIDIA-GB10"
        assert output["resources"]["gpus"] == []

    def test_cpu_only_deployment_keeps_the_plain_na(self):
        spec = _scan([_pod("phi", runtime_class=None)], GB10).modelspecs[0]
        assert "gpuWithoutRequest" not in spec.to_dict()["resources"]
        assert "N/A*" not in _table([spec])

    def test_pod_with_a_request_is_not_marked_as_shared(self):
        spec = _scan([_pod("phi", gpus="1")], GB10).modelspecs[0]
        assert spec.resources.gpu_without_request is None
        assert spec.resources.gpus[0].type == "NVIDIA-GB10"
        assert "N/A*" not in _table([spec])

    @pytest.mark.parametrize(
        "pod",
        [
            _pod("phi", limits={"nvidia.com/mig-1g.10gb": "1"}),
            _pod("phi", limits={"nvidia.com/gpu.shared": "1"}),
            _pod("phi", init_limits={"nvidia.com/gpu": "1"}),
        ],
        ids=["mig", "gpu.shared", "init-container"],
    )
    def test_other_gpu_requests_are_not_marked_as_missing(self, pod):
        spec = _scan([pod], GB10).modelspecs[0]
        assert spec.resources.gpu_without_request is None
        assert "N/A*" not in _table([spec])

    def test_rdma_only_request_is_still_a_gpu_without_a_request(self):
        spec = _scan([_pod("phi", limits={"nvidia.com/hostdev": "1"})], GB10).modelspecs[0]
        assert spec.resources.gpu_without_request is True

    def test_known_gpus_win_over_the_marker(self):
        """GPUs known some other way (FAKE_GPU_* test workloads) are shown."""
        spec = _scan([_pod("phi")], GB10).modelspecs[0]
        spec.resources.gpus = [GPUInfo(index=0, type="L4", utilization=50)]
        out = _table([spec])
        assert "1xL4" in out and "$0.80" in out
        assert "N/A*" not in out and "not included above" not in out


class TestSharedGpuDcgm:
    """Whole-GPU DCGM figures on the workloads that share the GPU (#99)."""

    def _facts(self, tmp_path, pods, dcgm_text):
        with patch("piqc.core.orchestrator.discover_vllm_service", return_value=None), \
                patch("piqc.core.orchestrator.discover_dcgm_exporter", return_value={"spark": "http://10.0.0.1:9400"}), \
                patch("piqc.collectors.dcgm_collector.requests.get") as get:
            get.return_value.text = dcgm_text
            result = _scan(pods, GB10, runtime=True)
        with open(PIQCGenerator().generate(result.modelspecs, str(tmp_path))) as f:
            return [obj["facts"] for obj in json.load(f)["objects"]]

    def test_every_sharing_workload_gets_the_gpu_under_node_gpu(self, tmp_path):
        text = (
            'DCGM_FI_PROF_SM_UTIL_RATIO{gpu="0",UUID="a"} 0.35\n'
            'DCGM_FI_PROF_DRAM_UTIL_RATIO{gpu="0",UUID="a"} 0.2\n'
        )
        all_facts = self._facts(tmp_path, [_pod("phi"), _pod("qwen")], text)
        assert len(all_facts) == 2
        for facts in all_facts:
            assert facts["node.gpu.smActivePct"]["value"] == 35.0
            assert facts["node.gpu.dramActivePct"]["value"] == 20.0
            assert "node.gpu.tensorActivePct" not in facts
            assert not [key for key in facts if key.startswith("obs.gpu.")]

    def test_tensor_activity_is_sent(self, tmp_path):
        text = 'DCGM_FI_PROF_TENSOR_UTIL_RATIO{gpu="0",UUID="a"} 0.15\n'
        (facts,) = self._facts(tmp_path, [_pod("phi")], text)
        assert facts["node.gpu.tensorActivePct"]["value"] == 15.0

    def test_node_whose_exporter_fails_makes_it_unknown(self):
        """Two replicas on two nodes, one scrape fails: the other node's GPU
        must not stand in for both."""
        pods = [_pod("phi"), _pod("phi")]
        pods[1].metadata.name = "phi-abc12-other"
        pods[1].spec.node_name = "spark-2"
        text = 'DCGM_FI_PROF_SM_UTIL_RATIO{gpu="0",UUID="a"} 0.35\n'
        exporters = {"spark": "http://a:9400", "spark-2": "http://b:9400"}
        for scrapes, expected in (
            ({"http://a:9400": text, "http://b:9400": text}, 35.0),
            ({"http://a:9400": text}, None),
        ):
            with patch("piqc.core.orchestrator.discover_vllm_service", return_value=None), \
                    patch("piqc.core.orchestrator.discover_dcgm_exporter", return_value=exporters), \
                    patch("piqc.collectors.dcgm_collector.DCGMCollector.scrape", side_effect=scrapes.get):
                (spec,) = _scan(pods, GB10, runtime=True).modelspecs
            node_dcgm = spec.runtime_state.node_dcgm if spec.runtime_state else None
            assert (node_dcgm.sm_active_pct if node_dcgm else None) == expected

    def test_workload_with_a_request_does_not_get_node_figures(self, tmp_path):
        text = 'DCGM_FI_PROF_SM_UTIL_RATIO{gpu="0",UUID="a",pod="other",namespace="ai"} 0.35\n'
        (facts,) = self._facts(tmp_path, [_pod("phi", gpus="1")], text)
        assert not [key for key in facts if key.endswith("ActivePct")]
