"""
Unit tests for PIQC generator.

Tests fact extraction, provenance tracking, and factErrors generation.
"""

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from piqc.core.orchestrator import (
    FragmentedNodeInfo,
    PendingGPUPod,
    UnallocatedNodeInfo,
    WorkloadPlacement,
)
from piqc.generators.piqc_generator import PIQCGenerator
from piqc.models.modelspec import (
    AutoscalingInfo,
    CollectionMetadata,
    DataCompleteness,
    DCGMRuntimeState,
    Endpoint,
    EngineInfo,
    GPUInfo,
    InferenceConfig,
    KubernetesMetadata,
    MetadataInfo,
    ModelInfo,
    ModelSpec,
    ResourceInfo,
    RuntimeState,
    VLLMRuntimeState,
)
from piqc.models.piqc_schema import (
    Confidence,
    REQUIRED_FACTS,
    SourceType,
)


def create_test_modelspec(
    name: str = "test-vllm",
    namespace: str = "default",
    framework: str = "vllm",
    confidence: float = 0.9,
    model_name: str = "meta-llama/Llama-2-7b-hf",
    precision: str = "bfloat16",
    max_model_len: int = 4096,
    max_sequences: int = 256,
    tensor_parallel: int = 1,
    pipeline_parallel: int = 1,
    gpu_count: int = 1,
    gpu_type: str = "NVIDIA A100-SXM4-80GB",
    gpu_memory: str = "80GB",
    gpu_utilization: int = 75,
    gpu_memory_bandwidth_util_pct: int | None = None,
    include_runtime: bool = False,
    enable_chunked_prefill: bool | None = None,
    kv_role: str | None = None,
    kv_connector: str | None = None,
    lmcache_enabled: bool | None = None,
    dcgm_tensor_active_pct: float | None = None,
    dcgm_dram_active_pct: float | None = None,
    pod_spec_snapshot: dict | None = None,
    prompt_tokens_p95: float | None = None,
    prompt_tokens_p50: float | None = None,
    generation_tokens_p50: float | None = None,
    generation_tokens_p95: float | None = None,
    requests_per_sec: float | None = None,
    requests_finished_in_window: int | None = None,
    requests_running: int = 5,
    requests_waiting: int = 2,
    tpot_p95: float | None = None,
    e2e_p95: float | None = None,
    e2e_p99: float | None = None,
) -> ModelSpec:
    """Create a test ModelSpec with configurable parameters."""
    runtime_state = None
    if include_runtime:
        runtime_state = RuntimeState(
            collection_method="vllm-api",
            vllm=VLLMRuntimeState(
                loaded_model=model_name,
                requests_running=requests_running,
                requests_waiting=requests_waiting,
                gpu_cache_usage_percent=45.5,
                generation_tokens_per_sec=150.5,
                prompt_tokens_per_sec=45.2,
                prompt_tokens_p95=prompt_tokens_p95,
                prompt_tokens_p50=prompt_tokens_p50,
                generation_tokens_p50=generation_tokens_p50,
                generation_tokens_p95=generation_tokens_p95,
                requests_per_sec=requests_per_sec,
                requests_finished_in_window=requests_finished_in_window,
                tpot_p95=tpot_p95,
                e2e_p95=e2e_p95,
                e2e_p99=e2e_p99,
                api_available=True,
                health_status="healthy",
                collection_timestamp="2024-01-01T00:00:00Z",
            ),
        )

    # DCGM is framework-agnostic -- unlike vLLM's runtime_state.vllm above,
    # it doesn't require include_runtime=True, since it isn't tied to
    # vLLM's own API being enabled.
    if dcgm_tensor_active_pct is not None or dcgm_dram_active_pct is not None:
        if runtime_state is None:
            runtime_state = RuntimeState(collection_method="dcgm-exporter")
        runtime_state.dcgm = DCGMRuntimeState(
            available=True,
            tensor_active_pct=dcgm_tensor_active_pct,
            dram_active_pct=dcgm_dram_active_pct,
        )

    gpus = []
    if gpu_count > 0:
        gpus = [
            GPUInfo(
                index=i,
                type=gpu_type,
                memory_total=gpu_memory,
                memory_used="60GB",
                utilization=gpu_utilization,
                memory_bandwidth_util_pct=gpu_memory_bandwidth_util_pct,
                temperature=65,
                power_draw=250,
                pod_name=f"{name}-pod-{i}",
            )
            for i in range(gpu_count)
        ]

    return ModelSpec(
        metadata=MetadataInfo(
            name=name,
            namespace=namespace,
            labels={"app": "vllm"},
            annotations={},
            collection_timestamp="2024-01-01T00:00:00Z",
            collector_version="0.1.0",
        ),
        model=ModelInfo(
            name=model_name,
            architecture="llama",
            parameters="7B",
            confidence=0.85,
            identification_method="container_args",
        ),
        engine=EngineInfo(
            name=framework,
            version="0.4.0",
            detection_confidence=confidence,
        ),
        inference=InferenceConfig(
            precision=precision,
            max_model_len=max_model_len,
            max_sequences=max_sequences,
            tensor_parallel_size=tensor_parallel,
            pipeline_parallel_size=pipeline_parallel,
            quantization=None,
            enable_chunked_prefill=enable_chunked_prefill,
            kv_role=kv_role,
            kv_connector=kv_connector,
            lmcache_enabled=lmcache_enabled,
        ),
        resources=ResourceInfo(
            replicas=1,
            gpus=gpus,
            cpu_request="4",
            memory_request="32Gi",
        ),
        endpoints=[
            Endpoint(type="http", port=8000, path="/v1/completions"),
        ],
        kubernetes=KubernetesMetadata(
            deployment_type="Deployment",
            cluster_name="test-cluster",
            image="vllm/vllm-openai:v0.4.0",
            image_tag="v0.4.0",
            pod_spec_snapshot=pod_spec_snapshot,
        ),
        runtime_state=runtime_state,
        collection=CollectionMetadata(
            mode="remote",
            duration="5s",
            warnings=[],
            errors=[],
            data_completeness=DataCompleteness(
                static_config=True,
                gpu_metrics=True,
                runtime_metrics=include_runtime,
            ),
        ),
    )


class TestPIQCGenerator:
    """Tests for PIQCGenerator class."""

    def test_generator_initialization(self) -> None:
        """Test generator can be instantiated."""
        generator = PIQCGenerator()
        assert generator is not None

    def test_generate_creates_file(self) -> None:
        """Test generate creates piqc-facts.json file."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate(
                modelspecs=[modelspec],
                output_path=tmpdir,
            )
            assert Path(output_file).exists()
            assert output_file.endswith("piqc-facts.json")

    def test_generate_valid_json(self) -> None:
        """Test generated file is valid JSON."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            assert data["schemaVersion"] == "piqc-scan.v0.1"
            assert "generatedAt" in data
            assert "tool" in data
            assert "objects" in data

    def test_generate_includes_cluster_info(self) -> None:
        """Test generated bundle includes cluster info."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate(
                modelspecs=[modelspec],
                output_path=tmpdir,
                cluster_context="gke_project_zone_cluster",
                cluster_name="production",
            )

            with open(output_file) as f:
                data = json.load(f)

            assert data["cluster"]["context"] == "gke_project_zone_cluster"
            assert data["cluster"]["name"] == "production"

    def test_generate_includes_pod_spec_snapshot(self) -> None:
        """pod_spec_snapshot flows through kubernetes.pod_spec_snapshot on
        the ModelSpec, all the way to the workload object's podSpecSnapshot
        key in the generated bundle -- separate from the facts dict, since
        it isn't a fact any rule reads."""
        generator = PIQCGenerator()
        snapshot = {
            "serviceAccountName": "vllm-runner",
            "nodeSelector": {"gpu-tier": "a100"},
            "tolerations": [{"key": "nvidia.com/gpu", "operator": "Exists"}],
        }
        modelspec = create_test_modelspec(pod_spec_snapshot=snapshot)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            assert data["objects"][0]["podSpecSnapshot"] == snapshot

    def test_generate_omits_pod_spec_snapshot_when_absent(self) -> None:
        """No snapshot captured (e.g. an older agent, or a pod whose spec
        was empty) -- key should be omitted, not present with a null value,
        matching PIQCBundle.to_dict()'s exclude_none=True everywhere else."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(pod_spec_snapshot=None)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            assert "podSpecSnapshot" not in data["objects"][0]


class TestFactExtraction:
    """Tests for fact extraction from ModelSpec."""

    def test_extract_runtime_engine_type(self) -> None:
        """Test runtime.engineType fact extraction."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(framework="vllm", confidence=0.95)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "runtime.engineType" in facts
            assert facts["runtime.engineType"]["value"] == "vllm"
            assert facts["runtime.engineType"]["dataConfidence"] == "high"

    def test_extract_vllm_dtype(self) -> None:
        """Test vllm.dtype fact extraction."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(precision="bfloat16")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "vllm.dtype" in facts
            assert facts["vllm.dtype"]["value"] == "bfloat16"
            assert facts["vllm.dtype"]["dataConfidence"] == "high"
            assert facts["runtime.dtypeSource"]["value"] == "explicit"

    def test_extract_vllm_dtype_defaults_to_auto(self) -> None:
        """Unset --dtype reports vLLM's own default "auto", marked as defaulted."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(precision=None)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["vllm.dtype"]["value"] == "auto"
            assert facts["vllm.dtype"]["source"]["method"] == "vllm_default"
            assert facts["vllm.dtype"]["dataConfidence"] == "medium"
            assert facts["runtime.dtypeSource"]["value"] == "default"
            # runtime.dtype stays engine-agnostic: only set when observed
            assert "runtime.dtype" not in facts

    def test_extract_vllm_enable_chunked_prefill(self) -> None:
        """Test vllm.enableChunkedPrefill fact extraction."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(enable_chunked_prefill=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "vllm.enableChunkedPrefill" in facts
            assert facts["vllm.enableChunkedPrefill"]["value"] is True

    def test_vllm_enable_chunked_prefill_false_is_emitted(self) -> None:
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(enable_chunked_prefill=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["vllm.enableChunkedPrefill"]["value"] is False

    def test_vllm_enable_chunked_prefill_unset_is_omitted(self) -> None:
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(enable_chunked_prefill=None)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "vllm.enableChunkedPrefill" not in facts

    def test_extract_vllm_kv_role(self) -> None:
        """Test vllm.kvRole fact extraction -- the disaggregated-serving
        topology signal the outcome prediction model and several rules
        (unified_serving_underprovisioned_v1, disaggregated_prefill_
        starving_decode_v1) depend on as a required, positively-confirmed
        fact."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(kv_role="kv_both")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "vllm.kvRole" in facts
            assert facts["vllm.kvRole"]["value"] == "kv_both"

    def test_extract_vllm_kv_connector(self) -> None:
        """vllm.kvConnector -- the real KV-transfer mechanism (PyNcclConnector,
        NixlConnector, LMCacheConnectorV1, etc.), parsed from the same
        --kv-transfer-config JSON as kv_role but previously only consumed
        internally for lmcache_enabled, never surfaced on its own."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(kv_role="kv_both", kv_connector="PyNcclConnector")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "vllm.kvConnector" in facts
            assert facts["vllm.kvConnector"]["value"] == "PyNcclConnector"

    def test_vllm_kv_connector_absent_when_not_detected(self) -> None:
        """No fact at all when kv_connector couldn't be confirmed -- same
        absence-over-guessing rule as kv_role."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(kv_connector=None)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "vllm.kvConnector" not in facts

    def test_vllm_kv_role_absent_when_not_detected(self) -> None:
        """No fact at all when kv_role couldn't be confirmed -- absence,
        not a guessed default like 'kv_both'."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(kv_role=None)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "vllm.kvRole" not in facts

    def test_extract_lmcache_enabled(self) -> None:
        """Test lmcache.enabled fact extraction."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(lmcache_enabled=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "lmcache.enabled" in facts
            assert facts["lmcache.enabled"]["value"] is True

    def test_extract_dcgm_tensor_and_dram_active_pct(self) -> None:
        """Test obs.gpu.tensorActivePct / obs.gpu.dramActivePct fact
        extraction -- the real compute-bound vs. memory-bandwidth-bound
        split obs.gpu.utilAvgPct alone can never provide."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(
            dcgm_tensor_active_pct=72.3, dcgm_dram_active_pct=15.8
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.gpu.tensorActivePct"]["value"] == 72.3
            assert facts["obs.gpu.dramActivePct"]["value"] == 15.8

    def test_dcgm_facts_absent_when_not_available(self) -> None:
        """No DCGM Exporter found/reachable during the scan -- must be
        silent absence, not a guessed or zeroed value."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()  # no dcgm_* kwargs -> not available

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "obs.gpu.tensorActivePct" not in facts
            assert "obs.gpu.dramActivePct" not in facts

    def test_extract_vllm_max_model_len(self) -> None:
        """Test vllm.maxModelLen fact extraction."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(max_model_len=8192)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "vllm.maxModelLen" in facts
            assert facts["vllm.maxModelLen"]["value"] == 8192
            assert facts["vllm.maxModelLen"]["units"] == "tokens"

    def test_extract_hardware_gpu_count(self) -> None:
        """Test hardware.gpuCount fact extraction."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(gpu_count=4)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["hardware.gpuCount"]["value"] == 4

    def test_extract_hardware_gpu_type(self) -> None:
        """Test hardware.gpuType fact extraction."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(gpu_type="NVIDIA H100-SXM5-80GB")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["hardware.gpuType"]["value"] == "NVIDIA H100-SXM5-80GB"
            assert facts["hardware.gpuType"]["source"]["type"] == "pod_exec"

    def test_extract_hardware_gpu_memory(self) -> None:
        """Test hardware.gpuMemoryGB fact extraction."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(gpu_memory="80GB")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["hardware.gpuMemoryGB"]["value"] == 80.0
            assert facts["hardware.gpuMemoryGB"]["units"] == "GB"

    def test_extract_observed_gpu_utilization(self) -> None:
        """Test obs.gpu.utilAvgPct fact extraction."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(gpu_utilization=85)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.gpu.utilAvgPct"]["value"] == 85
            assert facts["obs.gpu.utilAvgPct"]["units"] == "%"

    def test_extract_gpu_memory_bandwidth_util_pct(self) -> None:
        """Test obs.gpu.memBandwidthUtilPct fact extraction -- nvidia-smi's
        own utilization.memory column, distinct from both
        obs.gpu.utilAvgPct (SM/kernel-active) and obs.gpu.memUtilAvgPct
        (capacity occupied, not bus activity)."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(gpu_memory_bandwidth_util_pct=22)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.gpu.memBandwidthUtilPct"]["value"] == 22
            assert facts["obs.gpu.memBandwidthUtilPct"]["units"] == "%"

    def test_gpu_memory_bandwidth_util_pct_absent_when_not_collected(self) -> None:
        """nvidia-smi returned [N/A] for utilization.memory (or the field
        was never populated) -- must be silent absence, not a zeroed or
        guessed value."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()  # gpu_memory_bandwidth_util_pct defaults to None

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "obs.gpu.memBandwidthUtilPct" not in facts


class TestExtendedFacts:
    """Tests for extended facts beyond registry."""

    def test_extract_model_name(self) -> None:
        """Test model.name extended fact extraction."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(model_name="mistralai/Mistral-7B-v0.1")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["model.name"]["value"] == "mistralai/Mistral-7B-v0.1"

    def test_extract_model_architecture(self) -> None:
        """Test model.architecture extended fact."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["model.architecture"]["value"] == "llama"

    def test_extract_k8s_replicas(self) -> None:
        """Test k8s.replicas extended fact."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["k8s.replicas"]["value"] == 1

    @pytest.mark.parametrize(
        "snapshot, expected",
        [
            (
                {"priorityClassName": "serving", "preemptionPolicy": "Never"},
                {"k8s.priorityClassName": "serving", "k8s.preemptionPolicy": "Never"},
            ),
            ({}, {}),
        ],
    )
    def test_extract_pod_priority(self, snapshot, expected) -> None:
        """Priority facts come from the pod spec, and only when it has them."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()
        modelspec.kubernetes.pod_spec_snapshot = snapshot

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                facts = json.load(f)["objects"][0]["facts"]

        found = {
            key: facts[key]["value"]
            for key in ("k8s.priorityClassName", "k8s.preemptionPolicy")
            if key in facts
        }
        assert found == expected

    def test_extract_endpoint_http_port(self) -> None:
        """Test endpoint.httpPort extended fact."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["endpoint.httpPort"]["value"] == 8000

    def test_autoscaling_omitted_without_hpa_info(self) -> None:
        """HPAs aren't read, so autoscaling.enabled must not be guessed as False (#56)."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()
        assert modelspec.autoscaling is None

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "autoscaling.enabled" not in facts

    def test_autoscaling_emitted_when_known(self) -> None:
        """autoscaling.enabled is still emitted from real HPA info."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()
        modelspec.autoscaling = AutoscalingInfo(enabled=True, metric_type="cpu")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["autoscaling.enabled"]["value"] is True
            assert facts["autoscaling.metricType"]["value"] == "cpu"


class TestRuntimeMetrics:
    """Tests for vLLM runtime metrics extraction."""

    def test_extract_vllm_tokens_per_sec(self) -> None:
        """Test obs.vllm.tokensPerSec from runtime state."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(include_runtime=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.vllm.tokensPerSec"]["value"] == 150.5
            assert facts["obs.vllm.tokensPerSec"]["units"] == "tokens/s"

    def test_extract_vllm_prompt_tokens_per_sec(self) -> None:
        """Test obs.vllm.promptTokensPerSec from runtime state -- the
        prefill-side counterpart to obs.vllm.tokensPerSec, added 2026-09-14
        for the zero-config unified-serving inference heuristic (sustained
        nonzero prompt AND generation throughput on the same pod, with no
        --kv-transfer-config set, is real evidence of doing both prefill
        and decode)."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(include_runtime=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.vllm.promptTokensPerSec"]["value"] == 45.2
            assert facts["obs.vllm.promptTokensPerSec"]["units"] == "tokens/s"

    def test_extract_prompt_tokens_percentiles(self) -> None:
        """obs.promptTokens.p50/p95 -- prompt LENGTH distribution, not a
        throughput rate. p95 already existed; p50 is new, same histogram."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(
            include_runtime=True, prompt_tokens_p95=850.0, prompt_tokens_p50=320.0
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.promptTokens.p95"]["value"] == 850.0
            assert facts["obs.promptTokens.p95"]["units"] == "tokens"
            assert facts["obs.promptTokens.p50"]["value"] == 320.0
            assert facts["obs.promptTokens.p50"]["units"] == "tokens"

    def test_extract_generation_tokens_percentiles(self) -> None:
        """obs.generationTokens.p50/p95 -- output LENGTH distribution, the
        outcome-prediction model's output_len_p50/output_len_p95 features'
        first real source (previously fully simulated -- see
        docs/ROADMAP.md). Never parsed at all before this."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(
            include_runtime=True, generation_tokens_p50=180.0, generation_tokens_p95=600.0
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.generationTokens.p50"]["value"] == 180.0
            assert facts["obs.generationTokens.p50"]["units"] == "tokens"
            assert facts["obs.generationTokens.p95"]["value"] == 600.0
            assert facts["obs.generationTokens.p95"]["units"] == "tokens"

    def test_prompt_and_generation_percentiles_absent_when_not_detected(self) -> None:
        """No facts at all when the histograms couldn't be read -- absence,
        not a guessed default, same posture as every other optional fact
        here."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(include_runtime=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "obs.promptTokens.p50" not in facts
            assert "obs.generationTokens.p50" not in facts
            assert "obs.generationTokens.p95" not in facts

    def test_extract_vllm_requests_running(self) -> None:
        """Test obs.vllm.requestsRunning from runtime state."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(include_runtime=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.vllm.requestsRunning"]["value"] == 5

    def _facts(self, modelspec: ModelSpec) -> dict:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = PIQCGenerator().generate([modelspec], tmpdir)
            with open(output_file) as f:
                return json.load(f)["objects"][0]["facts"]

    def test_rps_avg_is_request_rate_not_concurrency(self) -> None:
        """obs.rps.avg is the measured request rate, not running + waiting (#81)."""
        facts = self._facts(create_test_modelspec(
            include_runtime=True, requests_per_sec=1.6, requests_finished_in_window=8))
        assert facts["obs.rps.avg"]["value"] == 1.6
        assert facts["obs.rps.avg"]["units"] == "requests/s"
        assert facts["obs.rps.avg"]["dataConfidence"] == "medium"
        # Concurrency is still reported on its own facts
        assert facts["obs.vllm.requestsRunning"]["value"] == 5
        assert facts["obs.vllm.requestsWaiting"]["value"] == 2

    def test_rps_avg_absent_without_measured_rate(self) -> None:
        """No rate measured: obs.rps.avg is left out, no concurrency fallback (#81)."""
        facts = self._facts(create_test_modelspec(include_runtime=True))
        assert "obs.rps.avg" not in facts

    def test_rps_avg_zero_when_idle(self) -> None:
        """Nothing finished and nothing in flight: a real 0 is reported."""
        facts = self._facts(create_test_modelspec(
            include_runtime=True, requests_per_sec=0.0, requests_finished_in_window=0,
            requests_running=0, requests_waiting=0))
        assert facts["obs.rps.avg"]["value"] == 0.0
        assert facts["obs.rps.avg"]["dataConfidence"] == "medium"

    def test_rps_avg_absent_when_none_finished_but_running(self) -> None:
        """Long requests in flight but none finished in the window: rate is
        unknown, not 0, so the fact is left out."""
        facts = self._facts(create_test_modelspec(
            include_runtime=True, requests_per_sec=0.0, requests_finished_in_window=0,
            requests_running=24, requests_waiting=0))
        assert "obs.rps.avg" not in facts

    def test_rps_avg_low_confidence_with_few_completions(self) -> None:
        """Fewer than MIN_COMPLETIONS_FOR_RPS finished: rate is coarse, LOW."""
        facts = self._facts(create_test_modelspec(
            include_runtime=True, requests_per_sec=0.4, requests_finished_in_window=2))
        assert facts["obs.rps.avg"]["value"] == 0.4
        assert facts["obs.rps.avg"]["dataConfidence"] == "low"

    def test_request_latency_low_confidence_with_few_completions(self) -> None:
        """p95 needs 20 finished requests and p99 needs 100, below that the
        percentile is just the slowest request: LOW. TPOT has a sample per
        token, so it stays MEDIUM (#97)."""
        for finished, p95, p99 in (
            (None, "low", "low"),
            (5, "low", "low"),
            (19, "low", "low"),
            (20, "medium", "low"),
            (99, "medium", "low"),
            (100, "medium", "medium"),
        ):
            facts = self._facts(create_test_modelspec(
                include_runtime=True, requests_finished_in_window=finished,
                tpot_p95=0.05, e2e_p95=144.0, e2e_p99=155.0))
            assert facts["obs.requestLatency.p95Ms"]["value"] == 144000.0
            assert facts["obs.requestLatency.p95Ms"]["dataConfidence"] == p95, finished
            assert facts["obs.requestLatency.p99Ms"]["dataConfidence"] == p99, finished
            assert facts["obs.tpot.p95Ms"]["dataConfidence"] == "medium"

    def test_extract_vllm_kv_cache_usage(self) -> None:
        """Test obs.vllm.kvCacheUsagePct from runtime state."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(include_runtime=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.vllm.kvCacheUsagePct"]["value"] == 45.5


class TestFactErrors:
    """Tests for factErrors generation for missing required facts."""

    def test_missing_precision_no_error(self) -> None:
        """Unset dtype is vLLM's "auto" default, not a missing fact."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(precision=None)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            errors = data.get("factErrors", [])
            dtype_errors = [e for e in errors if e["factKey"] == "vllm.dtype"]
            assert dtype_errors == []

    def test_missing_gpu_metrics_generates_errors(self) -> None:
        """Test missing GPU generates factErrors."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(gpu_count=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            errors = data.get("factErrors", [])
            fact_keys = [e["factKey"] for e in errors]
            assert "hardware.gpuType" in fact_keys
            assert "hardware.gpuMemoryGB" in fact_keys

    def test_fact_errors_have_workload_id(self) -> None:
        """Test factErrors include correct workloadId."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(
            name="my-model",
            namespace="production",
            precision=None,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            errors = data.get("factErrors", [])
            if errors:
                assert errors[0]["workloadId"].startswith("ns/production/")


class TestProvenance:
    """Tests for source provenance tracking."""

    def test_k8s_api_source(self) -> None:
        """Test K8s API sources are tracked correctly."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["vllm.maxModelLen"]["source"]["type"] == "k8s_api"
            assert facts["vllm.maxModelLen"]["source"]["method"] == "container_args"

    def test_pod_exec_source(self) -> None:
        """Test pod exec sources are tracked correctly."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["hardware.gpuType"]["source"]["type"] == "pod_exec"
            assert facts["hardware.gpuType"]["source"]["method"] == "nvidia-smi"

    def test_http_metrics_source(self) -> None:
        """Test HTTP metrics sources are tracked correctly."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(include_runtime=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.vllm.tokensPerSec"]["source"]["type"] == "http_metrics"
            assert "GET /metrics" in facts["obs.vllm.tokensPerSec"]["source"]["method"]


class TestConfidenceScoring:
    """Tests for data confidence scoring."""

    def test_high_confidence_from_args(self) -> None:
        """Test high confidence for explicit args."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["vllm.tensorParallelSize"]["dataConfidence"] == "high"

    def test_medium_confidence_for_observations(self) -> None:
        """Test medium confidence for observed metrics."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["obs.gpu.utilAvgPct"]["dataConfidence"] == "medium"

    def test_confidence_from_detection_score(self) -> None:
        """Test confidence derived from detection score."""
        generator = PIQCGenerator()

        # High detection confidence
        modelspec = create_test_modelspec(confidence=0.95)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)
            with open(output_file) as f:
                data = json.load(f)
            facts = data["objects"][0]["facts"]
            assert facts["runtime.engineType"]["dataConfidence"] == "high"

        # Low detection confidence
        modelspec = create_test_modelspec(confidence=0.35)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)
            with open(output_file) as f:
                data = json.load(f)
            facts = data["objects"][0]["facts"]
            assert facts["runtime.engineType"]["dataConfidence"] == "low"


class TestMultipleWorkloads:
    """Tests for multiple workloads in bundle."""

    def test_multiple_modelspecs_creates_multiple_objects(self) -> None:
        """Test multiple ModelSpecs create multiple workload objects."""
        generator = PIQCGenerator()
        modelspecs = [
            create_test_modelspec(name="model-a", namespace="ns-a"),
            create_test_modelspec(name="model-b", namespace="ns-b"),
            create_test_modelspec(name="model-c", namespace="ns-c"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate(modelspecs, tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            assert len(data["objects"]) == 3

    def test_workloads_have_unique_ids(self) -> None:
        """Test each workload has unique workloadId."""
        generator = PIQCGenerator()
        modelspecs = [
            create_test_modelspec(name="model-a", namespace="prod"),
            create_test_modelspec(name="model-b", namespace="prod"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate(modelspecs, tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            workload_ids = [obj["workloadId"] for obj in data["objects"]]
            assert len(workload_ids) == len(set(workload_ids))


class TestNotes:
    """Tests for informational notes generation."""

    def test_notes_when_no_runtime_metrics(self) -> None:
        """Test notes generated when runtime metrics not collected."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(include_runtime=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)

            with open(output_file) as f:
                data = json.load(f)

            notes = data.get("notes", [])
            assert len(notes) >= 1
            assert any("runtime" in note.lower() for note in notes)


class TestParallelismStrategy:
    """Tests for deployment.parallelismStrategy -- tensor_parallel_cross_node_v1
    and fragmentation_v1 both gate on this value directly."""

    def test_tensor_parallel_size_derives_tensor_strategy(self) -> None:
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(tensor_parallel=8)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)
            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["deployment.parallelismStrategy"]["value"] == "tensor"

    def test_pipeline_parallel_size_derives_pipeline_strategy(self) -> None:
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(tensor_parallel=1, pipeline_parallel=4)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)
            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["deployment.parallelismStrategy"]["value"] == "pipeline"

    def test_no_parallelism_omits_the_fact(self) -> None:
        """Size of 1 (vLLM's own default) means "not using this strategy" --
        the fact shouldn't be silently reported as some other value."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(tensor_parallel=1, pipeline_parallel=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)
            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "deployment.parallelismStrategy" not in facts


class TestPendingPodWorkload:
    """Tests for the pod-scoped WorkloadObject fragmentation_v1 needs, from
    _analyze_pending_gpu_pods()/_analyze_node_capacity()/
    _analyze_fragmented_nodes() -- all already computed today for the CLI's
    own table report, wired into this bundle for the first time.

    Cluster-wide fragmentation facts are folded directly onto the same
    pod-scoped object as the pod's own demand facts, not emitted as a
    separate cluster-scoped object -- fragmentation_v1's `when` clause
    evaluates one workload's fact store at a time (_evaluate_from_rules
    takes a single flat scan.facts dict), so a standalone object's facts
    would never be visible to the same evaluation as a pending job's facts.
    An earlier version of this fix emitted them separately and, despite
    every fact being technically present in the bundle, the rule never
    fired against a real /v1/ingest payload -- see test_rule_actually_fires
    below, which guards against that regression directly.
    """

    def test_pending_pod_facts_emitted(self) -> None:
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()
        pending = [
            PendingGPUPod(
                pod_name="vllm-70b",
                namespace="inference",
                gpus_needed=8,
                pending_minutes=47.3,
                parallelism_strategy="tensor",
            )
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir, pending_gpu_pods=pending)
            with open(output_file) as f:
                data = json.load(f)

            pod_obj = next(o for o in data["objects"] if o["workloadId"] == "ns/inference/pod/vllm-70b")
            facts = pod_obj["facts"]
            assert facts["job.pendingGpuCount"]["value"] == 8
            assert facts["job.pendingSinceMinutes"]["value"] == 47.3
            assert facts["deployment.parallelismStrategy"]["value"] == "tensor"

    def test_no_parallelism_strategy_omits_the_fact(self) -> None:
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()
        pending = [
            PendingGPUPod(
                pod_name="batch-job",
                namespace="training",
                gpus_needed=2,
                pending_minutes=5.0,
                parallelism_strategy=None,
            )
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir, pending_gpu_pods=pending)
            with open(output_file) as f:
                data = json.load(f)

            pod_obj = next(o for o in data["objects"] if o["workloadId"] == "ns/training/pod/batch-job")
            assert "deployment.parallelismStrategy" not in pod_obj["facts"]
            assert "deployment.gpuType" not in pod_obj["facts"]

    def test_no_pending_pods_emits_no_pod_objects(self) -> None:
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()
        unallocated = [
            UnallocatedNodeInfo(node_name="node-a", gpu_type="H100", total_gpus=8, allocated_gpus=7, unallocated_gpus=1),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir, unallocated_nodes=unallocated)
            with open(output_file) as f:
                data = json.load(f)

            assert not any(o["kind"] == "Pod" for o in data["objects"])

    def test_cluster_facts_folded_onto_the_pending_pod_object(self) -> None:
        """The core fix: totals/largest-block/fragmented-count -- computed
        cluster-wide, not per-pod -- must land on the SAME object as the
        pod's own job.pendingGpuCount, since that's the only object
        fragmentation_v1 will ever evaluate them together on."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec()
        unallocated = [
            UnallocatedNodeInfo(node_name="node-a", gpu_type="H100", total_gpus=8, allocated_gpus=7, unallocated_gpus=1),
            UnallocatedNodeInfo(node_name="node-b", gpu_type="H100", total_gpus=8, allocated_gpus=3, unallocated_gpus=5),
        ]
        fragmented = [
            FragmentedNodeInfo(node_name="node-a", gpu_type="H100", total_gpus=8, allocated_gpus=7, stranded_gpus=1, min_model_gpus_needed=2),
        ]
        pending = [
            PendingGPUPod(pod_name="vllm-70b", namespace="inference", gpus_needed=4, pending_minutes=42.5, parallelism_strategy="tensor"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate(
                [modelspec],
                tmpdir,
                unallocated_nodes=unallocated,
                fragmented_nodes=fragmented,
                pending_gpu_pods=pending,
            )
            with open(output_file) as f:
                data = json.load(f)

            pod_obj = next(o for o in data["objects"] if o["workloadId"] == "ns/inference/pod/vllm-70b")
            facts = pod_obj["facts"]
            assert facts["job.pendingGpuCount"]["value"] == 4
            assert facts["cluster.totalFreeGpus"]["value"] == 6
            assert facts["cluster.largestContiguousBlock"]["value"] == 5
            assert facts["cluster.fragmentedNodeCount"]["value"] == 1
            # No separate cluster-scoped object -- everything lives on the pod.
            assert not any(o["workloadId"].endswith("/cluster/fleet-wide") for o in data["objects"])

    def test_rule_actually_fires(self) -> None:
        """End-to-end regression guard: run the real fragmentation_v1 rule
        (not just check which facts got emitted) against a bundle shaped
        exactly like what generate() produces, using the same evaluator
        platform's /v1/ingest calls. Written after an earlier version of
        this fix passed every fact-presence test above yet never actually
        fired the rule, because the facts were split across two objects.
        """
        import sys
        from pathlib import Path

        platform_root = Path(__file__).resolve().parents[3] / "platform"
        if not platform_root.is_dir():
            pytest.skip("platform repo not checked out alongside piqc")
        sys.path.insert(0, str(platform_root / "services" / "control-plane"))
        from src.advisor_integration import evaluate_fragmentation  # type: ignore[import-not-found]

        generator = PIQCGenerator()
        modelspec = create_test_modelspec()
        # Enough total free GPUs across the cluster (6) to satisfy the
        # pending job's request (4), but split across nodes such that no
        # single node has more than 2 free -- genuinely fragmented, not
        # simply short on capacity (the rule's `ge total >= needed` /
        # `lt largest_block < needed` pair both need to hold: 6 >= 4, and
        # 2 < 4).
        unallocated = [
            UnallocatedNodeInfo(node_name="node-a", gpu_type="H100", total_gpus=8, allocated_gpus=6, unallocated_gpus=2),
            UnallocatedNodeInfo(node_name="node-b", gpu_type="H100", total_gpus=8, allocated_gpus=6, unallocated_gpus=2),
            UnallocatedNodeInfo(node_name="node-c", gpu_type="H100", total_gpus=8, allocated_gpus=6, unallocated_gpus=2),
        ]
        fragmented = [
            FragmentedNodeInfo(node_name="node-a", gpu_type="H100", total_gpus=8, allocated_gpus=6, stranded_gpus=2, min_model_gpus_needed=4),
        ]
        pending = [
            PendingGPUPod(pod_name="vllm-70b", namespace="inference", gpus_needed=4, pending_minutes=42.5, parallelism_strategy="tensor"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate(
                [modelspec],
                tmpdir,
                unallocated_nodes=unallocated,
                fragmented_nodes=fragmented,
                pending_gpu_pods=pending,
            )
            with open(output_file) as f:
                bundle = json.load(f)

        pod_obj = next(o for o in bundle["objects"] if o["workloadId"] == "ns/inference/pod/vllm-70b")
        scan = {"facts": {k: {"value": v["value"]} for k, v in pod_obj["facts"].items()}}
        result = evaluate_fragmentation(scan)

        issue_codes = [i["issueCode"] for i in result["issues"]]
        assert "fragmentation_v1" in issue_codes


class TestPlacementFacts:
    """Tests for placement.nodeCount/node.gpuCount --
    tensor_parallel_cross_node_v1's two facts, from
    Orchestrator._analyze_workload_placement()."""

    def test_placement_facts_emitted(self) -> None:
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(name="llama-70b", namespace="inference")
        placements = {
            "inference/llama-70b": WorkloadPlacement(node_count=2, node_gpu_count=8),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate(
                [modelspec], tmpdir, workload_placements=placements
            )
            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["placement.nodeCount"]["value"] == 2
            assert facts["node.gpuCount"]["value"] == 8

    def test_no_placement_data_omits_both_facts(self) -> None:
        """Absent, not zeroed -- a workload piqc couldn't resolve node
        assignment for shouldn't look like a confirmed single-node
        placement."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(name="llama-70b", namespace="inference")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate([modelspec], tmpdir)
            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert "placement.nodeCount" not in facts
            assert "node.gpuCount" not in facts

    def test_node_gpu_count_none_omits_only_that_fact(self) -> None:
        """node_count can be known even when node capacity data couldn't be
        resolved (e.g. list_nodes() failed) -- the two facts are independent."""
        generator = PIQCGenerator()
        modelspec = create_test_modelspec(name="llama-70b", namespace="inference")
        placements = {
            "inference/llama-70b": WorkloadPlacement(node_count=2, node_gpu_count=None),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate(
                [modelspec], tmpdir, workload_placements=placements
            )
            with open(output_file) as f:
                data = json.load(f)

            facts = data["objects"][0]["facts"]
            assert facts["placement.nodeCount"]["value"] == 2
            assert "node.gpuCount" not in facts

    def test_placement_keyed_by_namespace_and_name_not_shared_across_workloads(self) -> None:
        generator = PIQCGenerator()
        specs = [
            create_test_modelspec(name="model-a", namespace="ns1"),
            create_test_modelspec(name="model-b", namespace="ns2"),
        ]
        placements = {
            "ns1/model-a": WorkloadPlacement(node_count=3, node_gpu_count=8),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate(specs, tmpdir, workload_placements=placements)
            with open(output_file) as f:
                data = json.load(f)

            obj_a = next(o for o in data["objects"] if o["name"] == "model-a")
            obj_b = next(o for o in data["objects"] if o["name"] == "model-b")
            assert obj_a["facts"]["placement.nodeCount"]["value"] == 3
            assert "placement.nodeCount" not in obj_b["facts"]

    def test_rule_actually_fires(self) -> None:
        """End-to-end regression guard, same shape as fragmentation_v1's
        own test above: run the real tensor_parallel_cross_node_v1 rule
        against a bundle shaped exactly like generate()'s real output.
        scope: workload here (unlike fragmentation_v1's scope: cluster),
        so this isn't guarding against the same cross-object bug -- it's
        guarding against a plain mistake in the fact names/values this
        rule's `when`/`evidence` actually expect.
        """
        import sys
        from pathlib import Path

        platform_root = Path(__file__).resolve().parents[3] / "platform"
        if not platform_root.is_dir():
            pytest.skip("platform repo not checked out alongside piqc")
        sys.path.insert(0, str(platform_root / "services" / "control-plane"))
        from src.advisor_integration import evaluate_inference_reliability  # type: ignore[import-not-found]

        generator = PIQCGenerator()
        modelspec = create_test_modelspec(
            name="llama-70b",
            namespace="inference",
            model_name="meta-llama/Llama-3-70b-hf",
            tensor_parallel=8,
            gpu_type="NVIDIA H100-SXM4-80GB",
            gpu_count=8,
        )
        placements = {
            "inference/llama-70b": WorkloadPlacement(node_count=2, node_gpu_count=8),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = generator.generate(
                [modelspec], tmpdir, workload_placements=placements
            )
            with open(output_file) as f:
                bundle = json.load(f)

        workload_obj = bundle["objects"][0]
        scan = {"facts": {k: {"value": v["value"]} for k, v in workload_obj["facts"].items()}}
        result = evaluate_inference_reliability(scan)

        issue_codes = [i["issueCode"] for i in result["issues"]]
        assert "tensor_parallel_cross_node_v1" in issue_codes


class TestEngineVersion:
    """runtime.engineVersion comes from vLLM /version, not a tag like latest (issue #79)."""

    @staticmethod
    def _facts(image_tag, engine_version=None):
        modelspec = create_test_modelspec()
        modelspec.kubernetes.image_tag = image_tag
        modelspec.engine.version = engine_version
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(PIQCGenerator().generate([modelspec], tmpdir)) as f:
                return json.load(f)["objects"][0]["facts"]

    def test_version_endpoint_wins_over_latest_tag(self) -> None:
        fact = self._facts("latest", "0.34.0")["runtime.engineVersion"]
        assert fact["value"] == "0.34.0"
        assert fact["source"]["type"] == "http_metrics"
        assert fact["source"]["method"] == "GET /version"

    def test_version_endpoint_wins_over_version_tag(self) -> None:
        fact = self._facts("v0.30.0", "0.34.0")["runtime.engineVersion"]
        assert fact["value"] == "0.34.0"

    @pytest.mark.parametrize(
        "tag, version",
        [
            ("v0.34.0", "0.34.0"),
            ("0.34.0", "0.34.0"),
            ("0.34.0-cu128", "0.34.0-cu128"),
            ("v0.34.0-cu128", "0.34.0-cu128"),
            ("v0.6.3.post1", "0.6.3.post1"),
        ],
    )
    def test_version_like_tag_is_the_fallback(self, tag: str, version: str) -> None:
        # Same form as /version: no leading "v", suffixes kept
        fact = self._facts(tag)["runtime.engineVersion"]
        assert fact["value"] == version
        assert fact["source"]["method"] == "container_image_tag"

    @pytest.mark.parametrize(
        "tag", ["latest", "nightly", "main", "sha256", "4f2a9c1e7b3d", "5000/vllm", None]
    )
    def test_non_version_tag_is_left_out(self, tag) -> None:
        assert "runtime.engineVersion" not in self._facts(tag)
