"""
Unit tests for DCGM Exporter discovery and metrics collection.

Tests the "if it is available" design throughout: a missing service, an
unreachable endpoint, and an exporter that doesn't expose the profiling
fields must all degrade to an empty/unavailable result, never an exception
and never a guessed value. Metrics are attributed to a workload only by the
pod/namespace labels the exporter adds, never from whichever node's
exporter happened to answer.
"""

from unittest.mock import MagicMock, Mock, patch

from piqc.collectors.dcgm_collector import (
    DCGMCollector,
    DCGMProfilingMetrics,
    discover_dcgm_exporter,
)


def _fake_service(name: str, selector: dict | None = None, namespace: str = "gpu-operator") -> Mock:
    svc = MagicMock()
    svc.metadata.name = name
    svc.metadata.namespace = namespace
    svc.spec.cluster_ip = "10.96.0.50"
    svc.spec.selector = {"app": "nvidia-dcgm-exporter"} if selector is None else selector
    return svc


def _fake_pod(pod_ip: str | None, port_name: str | None = "metrics", port: int = 9400) -> Mock:
    pod = MagicMock()
    pod.status.pod_ip = pod_ip
    container_port = MagicMock()
    container_port.name = port_name
    container_port.container_port = port
    pod.spec.containers = [MagicMock(ports=[container_port])]
    return pod


class TestDiscoverDCGMExporter:
    """Tests for discover_dcgm_exporter."""

    def test_returns_every_exporter_pod_not_the_cluster_ip(self) -> None:
        """Scraping the ClusterIP lands on one random node's exporter (#58)."""
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("nvidia-dcgm-exporter")]
        k8s_client.list_pods.return_value = [_fake_pod("10.0.1.5"), _fake_pod("10.0.2.7")]

        urls = discover_dcgm_exporter(k8s_client)

        assert urls == ["http://10.0.1.5:9400", "http://10.0.2.7:9400"]
        k8s_client.list_pods.assert_called_once_with(
            "gpu-operator", label_selector="app=nvidia-dcgm-exporter"
        )

    def test_uses_named_metrics_container_port(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter")]
        k8s_client.list_pods.return_value = [_fake_pod("10.0.1.5", port=9500)]

        assert discover_dcgm_exporter(k8s_client) == ["http://10.0.1.5:9500"]

    def test_falls_back_to_default_port_without_named_metrics_port(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter")]
        k8s_client.list_pods.return_value = [_fake_pod("10.0.1.5", port_name="grpc", port=50051)]

        assert discover_dcgm_exporter(k8s_client) == ["http://10.0.1.5:9400"]

    def test_skips_pods_without_ip(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter")]
        k8s_client.list_pods.return_value = [_fake_pod(None), _fake_pod("10.0.1.5")]

        assert discover_dcgm_exporter(k8s_client) == ["http://10.0.1.5:9400"]

    def test_ignores_unrelated_services(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [
            _fake_service("otel-collector"),
            _fake_service("some-other-service"),
        ]

        assert discover_dcgm_exporter(k8s_client) == []

    def test_service_without_selector_is_skipped(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter", selector={})]

        assert discover_dcgm_exporter(k8s_client) == []

    def test_service_listing_failure_returns_empty(self) -> None:
        """A failed service listing must never raise -- treated the same
        as 'not found'."""
        k8s_client = Mock()
        k8s_client.list_all_services.side_effect = Exception("connection refused")

        assert discover_dcgm_exporter(k8s_client) == []

    def test_pod_listing_failure_returns_empty(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter")]
        k8s_client.list_pods.side_effect = Exception("forbidden")

        assert discover_dcgm_exporter(k8s_client) == []


NODE_A = """
DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{gpu="0",UUID="a",pod="vllm-abc",namespace="inference"} 0.80
DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{gpu="1",UUID="b",pod="vllm-abc",namespace="inference"} 0.60
DCGM_FI_PROF_DRAM_ACTIVE{gpu="0",UUID="a",pod="vllm-abc",namespace="inference"} 0.10
DCGM_FI_PROF_DRAM_ACTIVE{gpu="1",UUID="b",pod="vllm-abc",namespace="inference"} 0.20
"""

NODE_B = """
DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{gpu="0",UUID="c",pod="other-xyz",namespace="inference"} 0.02
DCGM_FI_PROF_DRAM_ACTIVE{gpu="0",UUID="c",pod="other-xyz",namespace="inference"} 0.01
DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{gpu="1",UUID="d"} 0.00
"""


class TestDCGMCollector:
    """Tests for DCGMCollector.collect and scrape."""

    def test_collect_averages_this_workloads_gpus(self) -> None:
        result = DCGMCollector().collect([NODE_A, NODE_B], "inference", ["vllm-abc"])

        assert result.available is True
        assert result.tensor_active_pct == 70.0  # (0.80 + 0.60) / 2 * 100
        assert result.dram_active_pct == 15.0  # (0.10 + 0.20) / 2 * 100

    def test_collect_ignores_other_nodes_and_pods(self) -> None:
        """A busy workload must not get another node's idle GPUs (#58)."""
        result = DCGMCollector().collect([NODE_B, NODE_A], "inference", ["other-xyz"])

        assert result.tensor_active_pct == 2.0
        assert result.dram_active_pct == 1.0

    def test_collect_matches_namespace(self) -> None:
        result = DCGMCollector().collect([NODE_A], "other-namespace", ["vllm-abc"])

        assert result == DCGMProfilingMetrics(available=False)

    def test_collect_accepts_old_pod_label_names(self) -> None:
        text = 'DCGM_FI_PROF_SM_ACTIVE{gpu="0",pod_name="vllm-abc",pod_namespace="inference"} 0.5\n'

        result = DCGMCollector().collect([text], "inference", ["vllm-abc"])

        assert result.sm_active_pct == 50.0

    def test_collect_without_pod_labels_is_unavailable(self) -> None:
        """Exporter not in Kubernetes mode: no way to tell whose GPU a
        sample is, so no facts rather than a node-wide guess."""
        text = 'DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{gpu="0",UUID="a"} 0.8\n'

        result = DCGMCollector().collect([text], "inference", ["vllm-abc"])

        assert result == DCGMProfilingMetrics(available=False)

    def test_collect_when_profiling_metrics_not_exposed(self) -> None:
        """Exporter reachable, but doesn't expose the profiling fields --
        older DCGM versions or profiling disabled in config. Unavailable,
        no guessed values."""
        text = 'DCGM_FI_DEV_GPU_TEMP{gpu="0",pod="vllm-abc",namespace="inference"} 65\n'

        result = DCGMCollector().collect([text], "inference", ["vllm-abc"])

        assert result.available is False
        assert result.tensor_active_pct is None
        assert result.dram_active_pct is None

    def test_collect_with_no_scrapes(self) -> None:
        assert DCGMCollector().collect([], "inference", ["vllm-abc"]) == DCGMProfilingMetrics(available=False)

    @patch("requests.get")
    def test_scrape_returns_text(self, mock_get: Mock) -> None:
        mock_get.return_value.text = NODE_A
        mock_get.return_value.raise_for_status = Mock()

        assert DCGMCollector().scrape("http://10.0.1.5:9400") == NODE_A
        mock_get.assert_called_once_with("http://10.0.1.5:9400/metrics", timeout=5)

    @patch("requests.get")
    def test_scrape_unreachable_endpoint(self, mock_get: Mock) -> None:
        import requests

        mock_get.side_effect = requests.exceptions.ConnectionError()

        assert DCGMCollector().scrape("http://10.0.1.5:9400") is None

    @patch("requests.get")
    def test_scrape_http_error_status(self, mock_get: Mock) -> None:
        import requests

        mock_get.return_value.raise_for_status.side_effect = requests.exceptions.HTTPError()

        assert DCGMCollector().scrape("http://10.0.1.5:9400") is None


class TestOrchestratorDCGMScrapes:
    """Every exporter pod is scraped once per scan, then reused."""

    def test_scrapes_each_exporter_once_and_caches(self) -> None:
        from piqc.core.orchestrator import ScanOrchestrator

        orch = ScanOrchestrator(k8s_client=MagicMock())
        orch.dcgm_collector = MagicMock()
        orch.dcgm_collector.scrape.side_effect = [NODE_A, None]
        with patch(
            "piqc.core.orchestrator.discover_dcgm_exporter",
            return_value=["http://10.0.1.5:9400", "http://10.0.2.7:9400"],
        ) as discover:
            assert orch._get_dcgm_scrapes() == [NODE_A]
            assert orch._get_dcgm_scrapes() == [NODE_A]

        discover.assert_called_once()
        assert orch.dcgm_collector.scrape.call_count == 2
