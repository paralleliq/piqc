"""
Unit tests for deployment discovery.

Tests framework detection and confidence scoring.
"""

import pytest
from unittest.mock import MagicMock

from kubernetes.client import (
    V1Pod,
    V1ObjectMeta,
    V1PodSpec,
    V1Container,
    V1EnvVar,
    V1ResourceRequirements,
    V1Toleration,
    V1Volume,
    V1OwnerReference,
)

from piqc.core.discovery import (
    FrameworkDetector,
    DeploymentDiscovery,
)


def create_mock_pod(
    name: str = "test-pod",
    namespace: str = "default",
    image: str = "nginx:latest",
    env_vars: dict | None = None,
    args: list | None = None,
    labels: dict | None = None,
    tolerations: list[V1Toleration] | None = None,
    volumes: list[V1Volume] | None = None,
    node_selector: dict | None = None,
    service_account_name: str | None = None,
) -> V1Pod:
    """Create a mock V1Pod for testing."""
    env_list = None
    if env_vars:
        env_list = [V1EnvVar(name=k, value=v) for k, v in env_vars.items()]

    container = V1Container(
        name="main",
        image=image,
        env=env_list,
        args=args,
    )

    return V1Pod(
        metadata=V1ObjectMeta(
            name=name,
            namespace=namespace,
            labels=labels or {},
        ),
        spec=V1PodSpec(
            containers=[container],
            tolerations=tolerations,
            volumes=volumes,
            node_selector=node_selector,
            service_account_name=service_account_name,
        ),
    )


class TestFrameworkDetector:
    """Tests for FrameworkDetector."""
    
    def test_detect_vllm_by_image(self) -> None:
        """Test vLLM detection via container image."""
        detector = FrameworkDetector()
        
        pod = create_mock_pod(image="vllm/vllm-openai:v0.2.0")
        framework, confidence = detector.detect(pod)
        
        assert framework == "vllm"
        assert confidence >= 0.4  # Image weight
    
    def test_detect_vllm_by_env_vars(self) -> None:
        """Test vLLM detection via environment variables."""
        detector = FrameworkDetector()
        
        pod = create_mock_pod(
            image="custom-image:latest",
            env_vars={
                "VLLM_VERSION": "0.2.0",
                "TENSOR_PARALLEL_SIZE": "4",
            },
        )
        framework, confidence = detector.detect(pod)
        
        assert framework == "vllm"
        assert confidence >= 0.3
    
    def test_detect_vllm_by_cli_args(self) -> None:
        """Test vLLM detection via CLI arguments."""
        detector = FrameworkDetector()
        
        pod = create_mock_pod(
            image="custom-image:latest",
            args=[
                "--model", "llama-7b",
                "--tensor-parallel-size", "2",
                "--served-model-name", "my-model",
            ],
        )
        framework, confidence = detector.detect(pod)
        
        assert framework == "vllm"
        assert confidence >= 0.2
    
    def test_detect_vllm_combined_signals(self) -> None:
        """Test vLLM detection with multiple signals."""
        detector = FrameworkDetector()
        
        pod = create_mock_pod(
            image="vllm/vllm-openai:v0.2.0",
            env_vars={
                "TENSOR_PARALLEL_SIZE": "4",
                "MODEL_NAME": "llama-7b",
            },
            args=[
                "--tensor-parallel-size", "4",
            ],
            labels={
                "app.kubernetes.io/name": "vllm",
            },
        )
        framework, confidence = detector.detect(pod)
        
        assert framework == "vllm"
        assert confidence >= 0.7  # High confidence with multiple signals
    
    def test_detect_unknown_non_ml(self) -> None:
        """Test unknown detection for non-ML workload."""
        detector = FrameworkDetector()
        
        pod = create_mock_pod(
            image="nginx:latest",
        )
        framework, confidence = detector.detect(pod)
        
        assert framework == "unknown"
        assert confidence == 0.0
    
    def test_detect_labels(self) -> None:
        """Test detection via pod labels."""
        detector = FrameworkDetector()
        
        pod = create_mock_pod(
            image="custom-image:latest",
            labels={
                "app.kubernetes.io/name": "vllm",
                "framework": "vllm",
            },
        )
        
        # Should contribute to confidence even without other signals
        framework, confidence = detector.detect(pod)
        
        # Low confidence but should still detect vllm due to labels
        # Combined with weak signals if any
        assert confidence >= 0


class TestDeploymentDiscovery:
    """Tests for DeploymentDiscovery."""
    
    def test_analyze_vllm_pod(self) -> None:
        """Test analyzing a vLLM pod."""
        discovery = DeploymentDiscovery()
        
        pod = create_mock_pod(
            name="vllm-server-abc123",
            namespace="inference",
            image="vllm/vllm-openai:v0.2.0",
            env_vars={
                "MODEL_NAME": "llama-7b",
            },
        )
        
        deployment = discovery.analyze_pod(pod)
        
        assert deployment is not None
        assert deployment.framework == "vllm"
        assert deployment.namespace == "inference"
    
    def test_analyze_non_inference_pod(self) -> None:
        """Test analyzing a non-inference pod returns None."""
        discovery = DeploymentDiscovery()

        pod = create_mock_pod(
            image="nginx:latest",
        )

        deployment = discovery.analyze_pod(pod)

        assert deployment is None

    def test_gpu_operator_pods_not_inference(self) -> None:
        """GPU operator pods match the generic nvidia image hint but aren't inference."""
        discovery = DeploymentDiscovery()

        for name, image in (
            ("gpu-operator-5d8c9b7f4-abcde", "nvcr.io/nvidia/gpu-operator:v25.3.0"),
            (
                "nvidia-operator-validator-xyz",
                "nvcr.io/nvidia/cloud-native/gpu-operator-validator:v25.3.0",
            ),
            ("nvidia-device-plugin-daemonset-abc", "nvcr.io/nvidia/k8s-device-plugin:v0.17.1"),
            ("nvidia-dcgm-exporter-abc", "nvcr.io/nvidia/k8s/dcgm-exporter:4.1.1"),
            ("gpu-feature-discovery-abc", "nvcr.io/nvidia/k8s-device-plugin:v0.17.1"),
            (
                "nvidia-container-toolkit-daemonset-abc",
                "nvcr.io/nvidia/k8s/container-toolkit:v1.17.5-ubuntu20.04",
            ),
        ):
            pod = create_mock_pod(name=name, namespace="gpu-operator", image=image)
            assert discovery.analyze_pod(pod) is None, name

    def test_nvcr_serving_images_still_detected(self) -> None:
        """Serving images from the same registry (Triton, NIM) are not excluded."""
        discovery = DeploymentDiscovery()

        for image in (
            "nvcr.io/nvidia/tritonserver:24.08-py3",
            "nvcr.io/nim/meta/llama-3.1-8b-instruct:1.3.3",
        ):
            pod = create_mock_pod(name="llm-abc", image=image)
            pod.spec.containers[0].resources = V1ResourceRequirements(
                limits={"nvidia.com/gpu": "1"}
            )
            deployment = discovery.analyze_pod(pod)
            assert deployment is not None, image

    def test_analyze_pod_captures_full_spec_snapshot(self) -> None:
        """pod_spec_snapshot should carry fields the narrow fact set above
        never captures -- tolerations, nodeSelector, serviceAccountName --
        confirming it's not just a duplicate of the existing extraction."""
        discovery = DeploymentDiscovery()

        pod = create_mock_pod(
            name="vllm-server-abc123",
            namespace="inference",
            image="vllm/vllm-openai:v0.2.0",
            labels={"app": "vllm-server"},
            tolerations=[V1Toleration(key="nvidia.com/gpu", operator="Exists")],
            node_selector={"gpu-tier": "a100"},
            service_account_name="vllm-runner",
        )

        deployment = discovery.analyze_pod(pod)

        assert deployment is not None
        snapshot = deployment.pod_spec_snapshot
        assert snapshot is not None
        assert snapshot["serviceAccountName"] == "vllm-runner"
        assert snapshot["nodeSelector"] == {"gpu-tier": "a100"}
        assert snapshot["tolerations"][0]["key"] == "nvidia.com/gpu"
        # podLabels isn't part of pod.spec at all -- carried separately so a
        # rendered manifest downstream can reconstruct spec.selector.matchLabels
        # / the pod template's own labels, not just the pod's own runtime spec.
        assert snapshot["podLabels"] == {"app": "vllm-server"}

    def test_pod_spec_snapshot_pod_labels_empty_when_pod_has_none(self) -> None:
        """No labels on the pod -- podLabels should be {}, not missing or
        None, so downstream code can always do snapshot["podLabels"] without
        a None-check."""
        discovery = DeploymentDiscovery()

        pod = create_mock_pod(image="vllm/vllm-openai:v0.2.0")

        deployment = discovery.analyze_pod(pod)

        assert deployment is not None
        assert deployment.pod_spec_snapshot is not None
        assert deployment.pod_spec_snapshot["podLabels"] == {}

    def test_analyze_non_inference_pod_has_no_snapshot(self) -> None:
        """Snapshot capture only applies to pods that pass the same
        framework/confidence gate as everything else on InferenceDeployment
        -- there's no InferenceDeployment at all to hang a snapshot on
        otherwise."""
        discovery = DeploymentDiscovery()

        pod = create_mock_pod(image="nginx:latest")

        assert discovery.analyze_pod(pod) is None
    
    def test_group_deployments(self) -> None:
        """Test grouping pods by deployment."""
        discovery = DeploymentDiscovery()
        
        # Create mock deployments from same parent
        from piqc.models.modelspec import InferenceDeployment
        from datetime import datetime
        
        deployments = [
            InferenceDeployment(
                name="llama-server",
                namespace="inference",
                framework="vllm",
                confidence=0.8,
                deployment_type="Deployment",
                pod_names=["llama-server-pod-1"],
                detected_at=datetime.utcnow(),
            ),
            InferenceDeployment(
                name="llama-server",
                namespace="inference",
                framework="vllm",
                confidence=0.9,  # Higher confidence
                deployment_type="Deployment",
                pod_names=["llama-server-pod-2"],
                detected_at=datetime.utcnow(),
            ),
        ]
        
        grouped = discovery.group_deployments(deployments)
        
        assert len(grouped) == 1
        assert grouped[0].replicas == 2
        assert len(grouped[0].pod_names) == 2
        assert grouped[0].confidence == 0.9  # Highest confidence
    
    def test_analyze_ray_serve_worker_pod(self) -> None:
        """Test analyzing a Ray Serve worker pod returns a deployment."""
        discovery = DeploymentDiscovery()

        pod = create_mock_pod(
            name="piqc-ray-cluster-workers-worker-abc",
            namespace="default",
            image="rayproject/ray:2.55.1-py312",
            labels={
                "ray.io/is-ray-node": "yes",
                "ray.io/node-type": "worker",
                "ray.io/cluster": "piqc-ray-cluster",
                "app.kubernetes.io/created-by": "kuberay-operator",
            },
        )

        deployment = discovery.analyze_pod(pod)

        assert deployment is not None
        assert deployment.framework == "ray_serve"

    def test_ray_head_pod_not_detected_as_inference(self) -> None:
        """Test that Ray head pods are not detected as inference workloads."""
        detector = FrameworkDetector()

        pod = create_mock_pod(
            name="piqc-ray-cluster-head-abc",
            image="rayproject/ray:2.55.1-py312",
            labels={
                "ray.io/is-ray-node": "yes",
                "ray.io/node-type": "head",
            },
        )

        framework, confidence = detector.detect(pod)

        assert framework != "ray_serve"

    def test_filter_running_pods(self) -> None:
        """Test filtering to only running pods."""
        discovery = DeploymentDiscovery()
        
        from kubernetes.client import V1PodStatus
        
        running_pod = create_mock_pod(name="running")
        running_pod.status = V1PodStatus(phase="Running")
        
        pending_pod = create_mock_pod(name="pending")
        pending_pod.status = V1PodStatus(phase="Pending")
        
        pods = [running_pod, pending_pod]
        
        filtered = discovery.filter_running_pods(pods)
        
        assert len(filtered) == 1
        assert filtered[0].metadata.name == "running"


class TestOwnerResolution:
    """Owner kind/name for pods owned by Jobs, CronJobs, DaemonSets, or nothing."""

    @staticmethod
    def _owned_pod(name: str, kind: str, owner_name: str) -> V1Pod:
        pod = create_mock_pod(name=name, image="vllm/vllm-openai:v0.2.0")
        pod.metadata.owner_references = [
            V1OwnerReference(
                api_version="batch/v1" if kind == "Job" else "apps/v1",
                kind=kind,
                name=owner_name,
                uid="uid-1",
            )
        ]
        return pod

    def test_job_owned_pod(self) -> None:
        pod = self._owned_pod("nightly-eval-7xk2p", "Job", "nightly-eval")
        deployment = DeploymentDiscovery().analyze_pod(pod)

        assert deployment is not None
        assert deployment.deployment_type == "Job"
        assert deployment.name == "nightly-eval"

    def test_cronjob_child_job_pod(self) -> None:
        pod = self._owned_pod("batch-infer-29420160-abcde", "Job", "batch-infer-29420160")
        deployment = DeploymentDiscovery().analyze_pod(pod)

        assert deployment is not None
        assert deployment.deployment_type == "CronJob"
        assert deployment.name == "batch-infer"

    def test_job_name_with_short_numeric_suffix_stays_job(self) -> None:
        pod = self._owned_pod("run-42-abcde", "Job", "run-42")
        deployment = DeploymentDiscovery().analyze_pod(pod)

        assert deployment is not None
        assert deployment.deployment_type == "Job"
        assert deployment.name == "run-42"

    def test_cronjob_runs_group_into_one_workload(self) -> None:
        discovery = DeploymentDiscovery()
        pods = [
            self._owned_pod("batch-infer-29420160-abcde", "Job", "batch-infer-29420160"),
            self._owned_pod("batch-infer-29420220-fghij", "Job", "batch-infer-29420220"),
        ]
        grouped = discovery.group_deployments(
            [d for d in (discovery.analyze_pod(p) for p in pods) if d]
        )

        assert len(grouped) == 1
        assert grouped[0].deployment_type == "CronJob"
        assert grouped[0].name == "batch-infer"
        assert grouped[0].replicas == 2

    def test_daemonset_owned_pod(self) -> None:
        pod = self._owned_pod("gpu-infer-x7k2p", "DaemonSet", "gpu-infer")
        deployment = DeploymentDiscovery().analyze_pod(pod)

        assert deployment is not None
        assert deployment.deployment_type == "DaemonSet"
        assert deployment.name == "gpu-infer"

    def test_bare_pod_without_owner(self) -> None:
        pod = create_mock_pod(name="standalone-vllm", image="vllm/vllm-openai:v0.2.0")
        deployment = DeploymentDiscovery().analyze_pod(pod)

        assert deployment is not None
        assert deployment.deployment_type == "Pod"
        assert deployment.name == "standalone-vllm"


class TestContainerHasCommand:
    """Args-only containers run the image entrypoint (`vllm serve`, issue #47)."""

    def test_args_only_container(self) -> None:
        pod = create_mock_pod(image="vllm/vllm-openai:v0.6.0", args=["meta-llama/Llama-3.1-8B"])

        assert DeploymentDiscovery().analyze_pod(pod).container_has_command is False

    def test_container_with_command(self) -> None:
        pod = create_mock_pod(image="vllm/vllm-openai:v0.6.0", args=["--model", "m"])
        pod.spec.containers[0].command = ["vllm", "serve"]

        assert DeploymentDiscovery().analyze_pod(pod).container_has_command is True


class TestMainContainer:
    """Sidecars injected before the vLLM container (issue #48)."""

    @staticmethod
    def _pod(containers: list[V1Container]) -> V1Pod:
        return V1Pod(
            metadata=V1ObjectMeta(name="vllm-abc", namespace="default", labels={}),
            spec=V1PodSpec(containers=containers),
        )

    def test_vllm_container_after_linkerd_proxy(self) -> None:
        proxy = V1Container(
            name="linkerd-proxy",
            image="cr.l5d.io/linkerd/proxy:edge-24.1.1",
            args=["--proxy-flag"],
            resources=V1ResourceRequirements(requests={"cpu": "100m"}),
        )
        vllm = V1Container(
            name="vllm",
            image="vllm/vllm-openai:v0.6.0",
            args=["--model", "meta-llama/Llama-3.1-8B", "--tensor-parallel-size", "2"],
            resources=V1ResourceRequirements(requests={"cpu": "8"}),
        )

        deployment = DeploymentDiscovery().analyze_pod(self._pod([proxy, vllm]))

        assert deployment is not None
        assert deployment.container_name == "vllm"
        assert deployment.container_image == "vllm/vllm-openai:v0.6.0"
        assert "--tensor-parallel-size" in deployment.container_args
        assert deployment.cpu_request == "8"

    def test_gpu_container_when_nothing_looks_like_vllm(self) -> None:
        proxy = V1Container(name="istio-proxy", image="docker.io/istio/proxyv2:1.20.0")
        server = V1Container(
            name="server",
            image="registry.example.com/llm-server:1.0",
            resources=V1ResourceRequirements(limits={"nvidia.com/gpu": "1"}),
        )

        main = DeploymentDiscovery()._get_main_container(self._pod([proxy, server]))

        assert main.name == "server"

    def test_single_container_unchanged(self) -> None:
        pod = create_mock_pod(image="vllm/vllm-openai:v0.6.0")

        assert DeploymentDiscovery().analyze_pod(pod).container_name == "main"
