"""
Unit tests for coverage analysis.

Tests infra-pod classification (discovery.py) and the CoverageAnalyzer that
turns scan data plus a few extra cluster reads into a CoverageReport.
"""

from unittest.mock import MagicMock

from kubernetes.client import V1Container, V1ObjectMeta, V1Pod, V1PodSpec, V1Service, V1ServicePort, V1ServiceSpec

from piqc.core.coverage import CoverageAnalyzer, _selector_matches
from piqc.core.discovery import classify_infra_pod
from piqc.core.k8s_client import K8sClient
from piqc.models.coverage import CoverageReport
from tests.unit.test_piqc_generator import create_test_modelspec


def _pod(
    name: str = "pod",
    image: str = "nginx:latest",
    labels: dict[str, str] | None = None,
) -> V1Pod:
    return V1Pod(
        metadata=V1ObjectMeta(name=name, namespace="default", labels=labels),
        spec=V1PodSpec(containers=[V1Container(name="main", image=image)]),
    )


def _nodes(n: int) -> set[str]:
    return {f"node-{i}" for i in range(n)}


class TestClassifyInfraPod:
    """classify_infra_pod() — same detection discovery.py already used to
    exclude these pods from inference classification, now surfaced."""

    def test_dcgm_exporter_by_name(self) -> None:
        assert classify_infra_pod(_pod(name="dcgm-exporter-abcde")) == "dcgm_exporter"

    def test_dcgm_exporter_by_image(self) -> None:
        pod = _pod(name="some-pod", image="nvcr.io/nvidia/k8s/dcgm-exporter:3.1.0")
        assert classify_infra_pod(pod) == "dcgm_exporter"

    def test_nvidia_device_plugin(self) -> None:
        pod = _pod(name="nvidia-gpu-device-plugin-xyz")
        assert classify_infra_pod(pod) == "nvidia_device_plugin"

    def test_gpu_feature_discovery(self) -> None:
        pod = _pod(name="gpu-feature-discovery-abc")
        assert classify_infra_pod(pod) == "gpu_feature_discovery"

    def test_node_feature_discovery(self) -> None:
        pod = _pod(name="node-feature-discovery-worker-abc")
        assert classify_infra_pod(pod) == "node_feature_discovery"

    def test_non_infra_pod_returns_none(self) -> None:
        pod = _pod(name="vllm-llama-70b-abc", image="vllm/vllm-openai:v0.4.0")
        assert classify_infra_pod(pod) is None

    def test_gpu_operator_pods(self) -> None:
        pods = [
            _pod(name="gpu-operator-5d8c9b7f4-abcde", image="nvcr.io/nvidia/gpu-operator:v25.3.0"),
            _pod(
                name="nvidia-operator-validator-xyz",
                image="nvcr.io/nvidia/cloud-native/gpu-operator-validator:v25.3.0",
            ),
            _pod(
                name="nvidia-container-toolkit-daemonset-abc",
                image="nvcr.io/nvidia/k8s/container-toolkit:v1.17.5-ubuntu20.04",
            ),
            _pod(name="nvidia-mig-manager-abc", image="nvcr.io/nvidia/cloud-native/k8s-mig-manager:v0.12.1"),
            _pod(name="some-pod", labels={"app.kubernetes.io/managed-by": "gpu-operator"}),
        ]
        assert [classify_infra_pod(p) for p in pods] == ["gpu_operator"] * len(pods)

    def test_gpu_operator_device_plugin_and_dcgm_names(self) -> None:
        assert classify_infra_pod(_pod(name="nvidia-device-plugin-daemonset-abc")) == (
            "nvidia_device_plugin"
        )
        assert classify_infra_pod(_pod(name="nvidia-dcgm-exporter-abc")) == "dcgm_exporter"

    def test_gpu_feature_discovery_in_device_plugin_image(self) -> None:
        # GFD ships in the k8s-device-plugin image; it must not be counted
        # as a second device plugin pod.
        pod = _pod(
            name="gpu-feature-discovery-abc",
            image="nvcr.io/nvidia/k8s-device-plugin:v0.17.1",
        )
        assert classify_infra_pod(pod) == "gpu_feature_discovery"

    def test_nvcr_serving_images_are_not_infra(self) -> None:
        for image in (
            "nvcr.io/nvidia/tritonserver:24.08-py3",
            "nvcr.io/nim/meta/llama-3.1-8b-instruct:1.3.3",
            "nvcr.io/nvidia/vllm:25.09-py3",
        ):
            assert classify_infra_pod(_pod(name="llm-abc", image=image)) is None


def _mock_k8s_client(
    has_prometheus_operator: bool = False,
    service_monitors: list[dict] | None = None,
    services: list[V1Service] | None = None,
) -> K8sClient:
    client = MagicMock(spec=K8sClient)
    client.has_api_group.return_value = has_prometheus_operator
    client.list_service_monitors.return_value = service_monitors or []
    client.list_all_services.return_value = services or []
    return client


def _service(name: str, ports: list[int] | None = None) -> V1Service:
    service_ports = [V1ServicePort(port=p) for p in (ports or [])]
    return V1Service(
        metadata=V1ObjectMeta(name=name, namespace="monitoring"),
        spec=V1ServiceSpec(ports=service_ports) if service_ports else None,
    )


class TestGpuHardwareLayer:
    def test_present_on_every_node_is_detected(self) -> None:
        analyzer = CoverageAnalyzer(_mock_k8s_client())
        report = analyzer.analyze(
            infra_pod_nodes={"dcgm_exporter": _nodes(4)},
            modelspecs=[],
            total_nodes=4,
        )
        check = next(c for c in report.gpu_hardware if c.name == "DCGM exporter")
        assert check.status == "detected"
        assert "4/4" in check.detail

    def test_present_on_some_nodes_is_partial(self) -> None:
        analyzer = CoverageAnalyzer(_mock_k8s_client())
        report = analyzer.analyze(
            infra_pod_nodes={"dcgm_exporter": _nodes(2)},
            modelspecs=[],
            total_nodes=4,
        )
        check = next(c for c in report.gpu_hardware if c.name == "DCGM exporter")
        assert check.status == "partial"
        assert "2/4" in check.detail

    def test_counts_distinct_nodes_not_pods(self) -> None:
        # Two device plugin pods on a one-node cluster is still 1/1 node.
        analyzer = CoverageAnalyzer(_mock_k8s_client())
        report = analyzer.analyze(
            infra_pod_nodes={"nvidia_device_plugin": {"node-0", "node-0"}},
            modelspecs=[],
            total_nodes=1,
        )
        check = next(c for c in report.gpu_hardware if c.name == "NVIDIA device plugin")
        assert check.status == "detected"
        assert "1/1" in check.detail

    def test_missing_entirely_is_absent(self) -> None:
        analyzer = CoverageAnalyzer(_mock_k8s_client())
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=[], total_nodes=4)
        check = next(c for c in report.gpu_hardware if c.name == "DCGM exporter")
        assert check.status == "absent"

    def test_all_four_categories_present(self) -> None:
        analyzer = CoverageAnalyzer(_mock_k8s_client())
        report = analyzer.analyze(
            infra_pod_nodes={
                "dcgm_exporter": _nodes(4),
                "nvidia_device_plugin": _nodes(4),
                "gpu_feature_discovery": _nodes(4),
                "node_feature_discovery": _nodes(4),
            },
            modelspecs=[],
            total_nodes=4,
        )
        assert len(report.gpu_hardware) == 4
        assert all(c.status == "detected" for c in report.gpu_hardware)


class TestServingFrameworkLayer:
    def test_vllm_detected_reports_count_and_avg_confidence(self) -> None:
        analyzer = CoverageAnalyzer(_mock_k8s_client())
        specs = [
            create_test_modelspec(name="a", framework="vllm", confidence=0.9),
            create_test_modelspec(name="b", framework="vllm", confidence=0.7),
        ]
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=specs, total_nodes=0)
        check = next(c for c in report.serving_framework if c.name == "vLLM")
        assert check.status == "detected"
        assert "2 deployment(s)" in check.detail
        assert "0.80 avg confidence" in check.detail

    def test_no_vllm_is_absent(self) -> None:
        analyzer = CoverageAnalyzer(_mock_k8s_client())
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=[], total_nodes=0)
        check = next(c for c in report.serving_framework if c.name == "vLLM")
        assert check.status == "absent"

    def test_unclassified_pods_reported_separately(self) -> None:
        analyzer = CoverageAnalyzer(_mock_k8s_client())
        specs = [
            create_test_modelspec(name="a", framework="vllm", confidence=0.9),
            create_test_modelspec(name="b", framework="unknown", confidence=0.1),
        ]
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=specs, total_nodes=0)
        names = [c.name for c in report.serving_framework]
        assert "1 unclassified pod(s)" in names


class TestObservabilityLayer:
    def test_no_prometheus_operator(self) -> None:
        analyzer = CoverageAnalyzer(_mock_k8s_client(has_prometheus_operator=False))
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=[], total_nodes=0)
        check = next(c for c in report.observability if c.name == "Prometheus Operator")
        assert check.status == "absent"

    def test_prometheus_operator_present_no_servicemonitor_for_vllm(self) -> None:
        client = _mock_k8s_client(has_prometheus_operator=True, service_monitors=[])
        analyzer = CoverageAnalyzer(client)
        specs = [create_test_modelspec(name="a", framework="vllm")]
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=specs, total_nodes=0)

        op_check = next(c for c in report.observability if c.name == "Prometheus Operator")
        assert op_check.status == "detected"

        scrape_check = next(c for c in report.observability if c.name == "vLLM → Prometheus")
        assert scrape_check.status == "partial"
        assert "0/1" in scrape_check.detail

    def test_servicemonitors_not_listable_is_unknown_not_zero(self) -> None:
        client = _mock_k8s_client(has_prometheus_operator=True)
        client.list_service_monitors.return_value = None
        analyzer = CoverageAnalyzer(client)
        specs = [create_test_modelspec(name="a", framework="vllm")]
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=specs, total_nodes=0)

        scrape_check = next(c for c in report.observability if c.name == "vLLM → Prometheus")
        assert scrape_check.status == "absent"
        assert "unknown" in scrape_check.detail
        assert "0/1" not in scrape_check.detail

    def test_servicemonitor_selector_matches_vllm_labels(self) -> None:
        # create_test_modelspec() sets metadata.labels={"app": "vllm"}
        service_monitors = [{"spec": {"selector": {"matchLabels": {"app": "vllm"}}}}]
        client = _mock_k8s_client(has_prometheus_operator=True, service_monitors=service_monitors)
        analyzer = CoverageAnalyzer(client)
        specs = [create_test_modelspec(name="a", framework="vllm")]
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=specs, total_nodes=0)

        scrape_check = next(c for c in report.observability if c.name == "vLLM → Prometheus")
        assert scrape_check.status == "detected"
        assert "1/1" in scrape_check.detail

    def test_servicemonitor_selector_not_matching_stays_partial(self) -> None:
        service_monitors = [{"spec": {"selector": {"matchLabels": {"app": "some-other-service"}}}}]
        client = _mock_k8s_client(has_prometheus_operator=True, service_monitors=service_monitors)
        analyzer = CoverageAnalyzer(client)
        specs = [create_test_modelspec(name="a", framework="vllm")]
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=specs, total_nodes=0)

        scrape_check = next(c for c in report.observability if c.name == "vLLM → Prometheus")
        assert scrape_check.status == "partial"

    def test_servicemonitor_match_expressions_exists_matches(self) -> None:
        service_monitors = [
            {"spec": {"selector": {"matchExpressions": [{"key": "app", "operator": "Exists"}]}}}
        ]
        client = _mock_k8s_client(has_prometheus_operator=True, service_monitors=service_monitors)
        analyzer = CoverageAnalyzer(client)
        specs = [create_test_modelspec(name="a", framework="vllm")]
        report = analyzer.analyze({}, modelspecs=specs, total_nodes=0)

        scrape_check = next(c for c in report.observability if c.name == "vLLM → Prometheus")
        assert scrape_check.status == "detected"
        assert "1/1" in scrape_check.detail

    def test_servicemonitor_empty_selector_is_skipped(self) -> None:
        service_monitors = [{"spec": {"selector": {}}}]
        client = _mock_k8s_client(has_prometheus_operator=True, service_monitors=service_monitors)
        analyzer = CoverageAnalyzer(client)
        specs = [create_test_modelspec(name="a", framework="vllm")]
        report = analyzer.analyze({}, modelspecs=specs, total_nodes=0)

        scrape_check = next(c for c in report.observability if c.name == "vLLM → Prometheus")
        assert scrape_check.status == "partial"

    def test_no_vllm_specs_skips_scrape_check(self) -> None:
        client = _mock_k8s_client(has_prometheus_operator=True, service_monitors=[])
        analyzer = CoverageAnalyzer(client)
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=[], total_nodes=0)
        names = [c.name for c in report.observability]
        assert "vLLM → Prometheus" not in names

    def test_otel_collector_detected_by_service_name(self) -> None:
        client = _mock_k8s_client(services=[_service("otel-collector")])
        analyzer = CoverageAnalyzer(client)
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=[], total_nodes=0)
        check = next(c for c in report.observability if c.name == "OpenTelemetry Collector")
        assert check.status == "detected"

    def test_otel_collector_detected_by_port(self) -> None:
        client = _mock_k8s_client(services=[_service("some-collector-service", ports=[4317])])
        analyzer = CoverageAnalyzer(client)
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=[], total_nodes=0)
        check = next(c for c in report.observability if c.name == "OpenTelemetry Collector")
        assert check.status == "detected"

    def test_otel_collector_absent(self) -> None:
        client = _mock_k8s_client(services=[_service("nginx", ports=[80])])
        analyzer = CoverageAnalyzer(client)
        report = analyzer.analyze(infra_pod_nodes={}, modelspecs=[], total_nodes=0)
        check = next(c for c in report.observability if c.name == "OpenTelemetry Collector")
        assert check.status == "absent"


class TestCoverageReportHelpers:
    def test_count_by_status(self) -> None:
        client = _mock_k8s_client(has_prometheus_operator=False)
        analyzer = CoverageAnalyzer(client)
        report: CoverageReport = analyzer.analyze(
            infra_pod_nodes={"dcgm_exporter": _nodes(4)},
            modelspecs=[create_test_modelspec(name="a", framework="vllm")],
            total_nodes=4,
        )
        assert report.count_by_status("detected") >= 1
        assert report.count_by_status("absent") >= 1
        assert len(report.all_checks) == (
            len(report.gpu_hardware) + len(report.serving_framework) + len(report.observability)
        )


def _expr_matches(key: str, operator: str, values: list[str] | None = None) -> bool:
    expr: dict = {"key": key, "operator": operator}
    if values is not None:
        expr["values"] = values
    return _selector_matches({"matchExpressions": [expr]}, {"app": "vllm", "tier": "serving"})


class TestSelectorMatches:
    def test_in(self) -> None:
        assert _expr_matches("app", "In", ["vllm", "x"])
        assert not _expr_matches("app", "In", ["x"])
        assert not _expr_matches("missing", "In", ["x"])

    def test_not_in(self) -> None:
        assert _expr_matches("app", "NotIn", ["x"])
        assert _expr_matches("missing", "NotIn", ["x"])
        assert not _expr_matches("app", "NotIn", ["vllm"])

    def test_exists(self) -> None:
        assert _expr_matches("app", "Exists")
        assert not _expr_matches("missing", "Exists")

    def test_does_not_exist(self) -> None:
        assert _expr_matches("missing", "DoesNotExist")
        assert not _expr_matches("app", "DoesNotExist")

    def test_unknown_operator_does_not_match(self) -> None:
        assert not _expr_matches("app", "Gt", ["1"])

    def test_match_labels_and_expressions_must_all_hold(self) -> None:
        selector = {
            "matchLabels": {"app": "vllm"},
            "matchExpressions": [
                {"key": "tier", "operator": "In", "values": ["serving"]},
                {"key": "canary", "operator": "DoesNotExist"},
            ],
        }
        labels = {"app": "vllm", "tier": "serving"}
        assert _selector_matches(selector, labels)
        assert not _selector_matches(selector, {**labels, "canary": "true"})
        assert not _selector_matches(selector, {**labels, "app": "other"})
        assert not _selector_matches(selector, {"app": "vllm"})
