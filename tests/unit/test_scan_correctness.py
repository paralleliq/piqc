"""
Unit tests for the small correctness fixes in #61.
"""

import json
from io import StringIO
from unittest.mock import MagicMock

from kubernetes.client import V1Container, V1ObjectMeta, V1Pod, V1PodSpec
from rich.console import Console

from piqc.collectors.gpu_collector import GPUMetrics
from piqc.collectors.vllm_api_client import (
    PrometheusMetricsParser,
    VLLMAPIClient,
    VLLMRuntimeMetrics,
)
from piqc.core.discovery import FrameworkDetector
from piqc.generators.piqc_generator import PIQCGenerator
from piqc.generators.table_generator import TableGenerator
from piqc.models.modelspec import GPUInfo

from tests.unit.test_pending_gpu_pods import _make_orchestrator, _make_pending_pod
from tests.unit.test_piqc_generator import create_test_modelspec


def _bundle(tmp_path, specs, **kwargs) -> dict:
    out = PIQCGenerator().generate(specs, str(tmp_path), **kwargs)
    with open(out) as f:
        return json.load(f)


class TestIdleLabel:
    def test_label_does_not_claim_a_util_threshold(self):
        # A 95% busy deployment still contributes its 5% idle share to the total
        spec = create_test_modelspec(gpu_utilization=95)
        buf = StringIO()
        TableGenerator(Console(file=buf, width=200)).print_waste_summary([spec])
        out = buf.getvalue()
        assert "Leased & idle" in out
        assert "util <" not in out


class TestGpuUtilAveraged:
    def test_util_avg_uses_every_gpu(self, tmp_path):
        spec = create_test_modelspec(gpu_count=2, gpu_utilization=20)
        spec.resources.gpus[1].utilization = 80
        facts = _bundle(tmp_path, [spec])["objects"][0]["facts"]
        assert facts["obs.gpu.utilAvgPct"]["value"] == 50.0


class TestMemoryRounding:
    def test_h100_memory_rounds_to_80gb(self):
        m = GPUMetrics(
            gpu_index=0, gpu_model="H100", memory_total_mb=81559,
            memory_used_mb=None, memory_free_mb=None, utilization_percent=None,
            memory_utilization_percent=None, temperature_celsius=None,
            power_draw_watts=None, power_limit_watts=None,
            collection_timestamp=None,
        )
        assert m.to_memory_str(81559) == "80GB"
        assert m.to_memory_str(24564) == "24GB"


class TestNodeLabelGpuSource:
    def test_node_label_gpu_type_is_not_reported_as_nvidia_smi(self, tmp_path):
        spec = create_test_modelspec()
        spec.resources.gpus = [GPUInfo(index=0, type="nvidia-l4", node="node-1")]
        facts = _bundle(tmp_path, [spec])["objects"][0]["facts"]
        gpu_type = facts["hardware.gpuType"]
        assert gpu_type["source"]["type"] == "k8s_api"
        assert gpu_type["source"]["method"] == "node_labels"
        assert gpu_type["dataConfidence"] == "medium"
        assert "hardware.gpuMemoryGB" not in facts


def _pod(image: str, command: list | None = None, args: list | None = None) -> V1Pod:
    return V1Pod(
        metadata=V1ObjectMeta(name="p", namespace="ns", labels={}),
        spec=V1PodSpec(containers=[
            V1Container(name="main", image=image, command=command, args=args)
        ]),
    )


class TestSglangNotVllm:
    def test_sglang_cli_flags_are_not_detected_as_vllm(self):
        pod = _pod(
            "myregistry/llm-server:1.0",
            args=["--model-path", "X", "--trust-remote-code", "--quantization", "fp8"],
        )
        framework, _ = FrameworkDetector().detect(pod)
        assert framework != "vllm"

    def test_sglang_entrypoint_is_not_detected_as_vllm(self):
        pod = _pod(
            "myregistry/llm-server:1.0",
            command=["python3", "-m", "sglang.launch_server"],
            args=["--trust-remote-code", "--quantization", "fp8"],
        )
        framework, _ = FrameworkDetector().detect(pod)
        assert framework != "vllm"

    def test_vllm_serve_with_sglang_in_model_name_is_vllm(self):
        pod = _pod(
            "myregistry/llm-server:1.0",
            command=["vllm", "serve"],
            args=["--served-model-name", "llama-sglang-baseline", "--trust-remote-code"],
        )
        framework, _ = FrameworkDetector().detect(pod)
        assert framework == "vllm"

    def test_sglang_in_registry_path_is_not_sglang(self):
        pod = _pod(
            "acme.io/sglang-migration/llm-server:1.0",
            args=["--model", "X", "--trust-remote-code", "--quantization", "fp8"],
        )
        framework, _ = FrameworkDetector().detect(pod)
        assert framework == "vllm"

    def test_sglang_image_repo_is_not_vllm(self):
        pod = _pod(
            "docker.io/lmsysorg/sglang:v0.4.6",
            args=["--trust-remote-code", "--quantization", "fp8"],
        )
        framework, _ = FrameworkDetector().detect(pod)
        assert framework != "vllm"

    def test_vllm_image_still_detected(self):
        pod = _pod(
            "vllm/vllm-openai:latest",
            args=["--model", "X", "--trust-remote-code", "--quantization", "fp8"],
        )
        framework, _ = FrameworkDetector().detect(pod)
        assert framework == "vllm"


class TestPendingReplicaWorkloadIds:
    def test_pending_replicas_get_distinct_workload_ids(self, tmp_path):
        orch = _make_orchestrator()
        orch.k8s_client.list_all_pods.return_value = [
            _make_pending_pod(name=f"vllm-70b-abc123-{s}") for s in ("aaa", "bbb", "ccc")
        ]
        pending = orch._analyze_pending_gpu_pods()
        assert {p.pod_name for p in pending} == {"vllm-70b"}

        objects = _bundle(tmp_path, [create_test_modelspec()], pending_gpu_pods=pending)["objects"]
        ids = [o["workloadId"] for o in objects if o["kind"] == "Pod"]
        assert len(ids) == 3
        assert len(set(ids)) == 3
        assert "ns/inference/pod/vllm-70b-abc123-aaa" in ids


DP_METRICS = """
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.6
vllm:kv_cache_usage_perc{engine="1",model_name="m"} 0.8
vllm:num_requests_running{engine="0",model_name="m"} 3
vllm:num_requests_running{engine="1",model_name="m"} 4
vllm:e2e_request_latency_seconds_bucket{engine="0",le="1.0"} 10
vllm:e2e_request_latency_seconds_bucket{engine="0",le="2.0"} 10
vllm:e2e_request_latency_seconds_bucket{engine="0",le="+Inf"} 10
vllm:e2e_request_latency_seconds_bucket{engine="1",le="1.0"} 0
vllm:e2e_request_latency_seconds_bucket{engine="1",le="2.0"} 10
vllm:e2e_request_latency_seconds_bucket{engine="1",le="+Inf"} 10
"""


class TestDataParallelEngines:
    def _populate(self) -> VLLMRuntimeMetrics:
        client = VLLMAPIClient("http://localhost:8000")
        parsed = PrometheusMetricsParser().parse(DP_METRICS)
        metrics = VLLMRuntimeMetrics()
        client._populate_metrics(metrics, parsed)
        return metrics

    def test_kv_cache_usage_is_averaged_not_summed(self):
        metrics = self._populate()
        assert abs(metrics.cache.gpu_cache_usage_percent - 70.0) < 1e-9

    def test_request_counts_are_still_summed(self):
        assert self._populate().requests.running == 7

    def test_histogram_percentiles_merge_series_by_bucket(self):
        # 20 requests: 10 under 1s, 10 between 1s and 2s. p50 is 1.0s.
        # Merging the raw series made p50 land at 0.5s.
        pct = PrometheusMetricsParser().parse(DP_METRICS)[
            "vllm:e2e_request_latency_seconds_percentiles"
        ]
        assert abs(pct["p50"] - 1.0) < 1e-9
        assert 1.0 < pct["p95"] <= 2.0
