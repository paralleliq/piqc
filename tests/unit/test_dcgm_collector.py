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


def _fake_pod(
    pod_ip: str | None, node: str | None = "node-a", port_name: str | None = "metrics", port: int = 9400
) -> Mock:
    pod = MagicMock()
    pod.status.pod_ip = pod_ip
    pod.spec.node_name = node
    container_port = MagicMock()
    container_port.name = port_name
    container_port.container_port = port
    pod.spec.containers = [MagicMock(ports=[container_port])]
    return pod


def _named_pod(name: str, labels: dict, pod_ip: str, node: str = "node-a") -> Mock:
    pod = _fake_pod(pod_ip, node)
    pod.metadata.name = name
    pod.metadata.labels = labels
    pod.metadata.deletion_timestamp = None
    return pod


class TestDiscoverDCGMExporter:
    """Tests for discover_dcgm_exporter."""

    def test_returns_every_exporter_pod_not_the_cluster_ip(self) -> None:
        """Scraping the ClusterIP lands on one random node's exporter (#58)."""
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("nvidia-dcgm-exporter")]
        k8s_client.list_pods.return_value = [_fake_pod("10.0.1.5", "node-a"), _fake_pod("10.0.2.7", "node-b")]

        urls = discover_dcgm_exporter(k8s_client)

        assert urls == {"node-a": "http://10.0.1.5:9400", "node-b": "http://10.0.2.7:9400"}
        k8s_client.list_pods.assert_called_once_with(
            "gpu-operator", label_selector="app=nvidia-dcgm-exporter"
        )

    def test_uses_named_metrics_container_port(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter")]
        k8s_client.list_pods.return_value = [_fake_pod("10.0.1.5", port=9500)]

        assert discover_dcgm_exporter(k8s_client) == {"node-a": "http://10.0.1.5:9500"}

    def test_falls_back_to_default_port_without_named_metrics_port(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter")]
        k8s_client.list_pods.return_value = [_fake_pod("10.0.1.5", port_name="grpc", port=50051)]

        assert discover_dcgm_exporter(k8s_client) == {"node-a": "http://10.0.1.5:9400"}

    def test_skips_pods_without_ip_or_node(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter")]
        k8s_client.list_pods.return_value = [
            _fake_pod(None, "node-b"),
            _fake_pod("10.0.3.1", None),
            _fake_pod("10.0.1.5", "node-a"),
        ]

        assert discover_dcgm_exporter(k8s_client) == {"node-a": "http://10.0.1.5:9400"}

    def test_ignores_unrelated_services(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [
            _fake_service("otel-collector"),
            _fake_service("some-other-service"),
        ]
        k8s_client.list_all_pods.return_value = []

        assert discover_dcgm_exporter(k8s_client) == {}

    def test_service_without_selector_is_skipped(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter", selector={})]
        k8s_client.list_all_pods.return_value = []

        assert discover_dcgm_exporter(k8s_client) == {}

    def test_service_listing_failure_returns_empty(self) -> None:
        """A failed service listing must never raise -- treated the same
        as 'not found'."""
        k8s_client = Mock()
        k8s_client.list_all_services.side_effect = Exception("connection refused")
        k8s_client.list_all_pods.return_value = []

        assert discover_dcgm_exporter(k8s_client) == {}
        k8s_client.list_all_pods.assert_called_once()

    def test_pod_listing_failure_returns_empty(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter")]
        k8s_client.list_pods.side_effect = Exception("forbidden")
        k8s_client.list_all_pods.return_value = []

        assert discover_dcgm_exporter(k8s_client) == {}

    def test_gke_managed_exporter_without_service_found_by_label(self) -> None:
        """GKE's managed DCGM (gke-managed-system) has no Service (#89)."""
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("kube-dns")]
        gke = _named_pod("dcgm-exporter-lk9nl", {"app.kubernetes.io/name": "gke-managed-dcgm-exporter"}, "10.120.1.3")
        other = _named_pod("vllm-595c48758f-qwz59", {"app": "vllm"}, "10.120.1.4")
        k8s_client.list_all_pods.return_value = [other, gke]

        assert discover_dcgm_exporter(k8s_client) == {"node-a": "http://10.120.1.3:9400"}
        k8s_client.list_all_pods.assert_called_once_with(field_selector="status.phase=Running")

    def test_exporter_pod_found_by_name_without_labels(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = []
        k8s_client.list_all_pods.return_value = [_named_pod("nvidia-dcgm-exporter-x1", {}, "10.0.1.5")]

        assert discover_dcgm_exporter(k8s_client) == {"node-a": "http://10.0.1.5:9400"}

    def test_unrelated_pods_are_not_exporters(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = []
        k8s_client.list_all_pods.return_value = [
            _named_pod("vllm-abc", {"app": "vllm"}, "10.0.1.5"),
            _named_pod("dcgm-hostengine-abc", {"app": "dcgm"}, "10.0.1.6"),
        ]

        assert discover_dcgm_exporter(k8s_client) == {}

    def test_terminating_exporter_pod_is_skipped(self) -> None:
        """During a DaemonSet rollout the old pod is still Running; keep the new one."""
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = []
        old = _named_pod("dcgm-exporter-old", {}, "10.0.1.5")
        old.metadata.deletion_timestamp = "2026-12-03T11:00:00Z"
        k8s_client.list_all_pods.return_value = [_named_pod("dcgm-exporter-new", {}, "10.0.1.9"), old]

        assert discover_dcgm_exporter(k8s_client) == {"node-a": "http://10.0.1.9:9400"}

    def test_service_match_skips_pod_fallback(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = [_fake_service("dcgm-exporter")]
        k8s_client.list_pods.return_value = [_fake_pod("10.0.1.5")]

        assert discover_dcgm_exporter(k8s_client) == {"node-a": "http://10.0.1.5:9400"}
        k8s_client.list_all_pods.assert_not_called()

    def test_pod_fallback_listing_failure_returns_empty(self) -> None:
        k8s_client = Mock()
        k8s_client.list_all_services.return_value = []
        k8s_client.list_all_pods.side_effect = Exception("forbidden")

        assert discover_dcgm_exporter(k8s_client) == {}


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

    def test_collect_reads_the_dcgm_exporter_4_9_names(self) -> None:
        """dcgm-exporter 4.9.0 renamed the profiling metrics."""
        labels = '{gpu="0",UUID="a",pod="vllm-abc",namespace="inference"}'
        text = (
            f"DCGM_FI_PROF_TENSOR_UTIL_RATIO{labels} 0.8\n"
            f"DCGM_FI_PROF_DRAM_UTIL_RATIO{labels} 0.3\n"
            f"DCGM_FI_PROF_SM_UTIL_RATIO{labels} 0.9\n"
        )

        result = DCGMCollector().collect([text], "inference", ["vllm-abc"])

        assert result == DCGMProfilingMetrics(
            available=True, tensor_active_pct=80.0, dram_active_pct=30.0, sm_active_pct=90.0
        )

    def test_old_and_new_exporters_on_different_nodes_both_count(self) -> None:
        """An exporter upgrade in progress: each node uses its own names."""
        labels = '{gpu="0",UUID="a",pod="vllm-abc",namespace="inference"}'
        old = f"DCGM_FI_PROF_SM_ACTIVE{labels} 0.2\n"
        new = f"DCGM_FI_PROF_SM_UTIL_RATIO{labels} 0.8\n"

        result = DCGMCollector().collect([old, new], "inference", ["vllm-abc"])

        assert result.sm_active_pct == 50.0

    def test_scrape_with_both_names_uses_the_new_one(self) -> None:
        labels = '{gpu="0",UUID="a",pod="vllm-abc",namespace="inference"}'
        text = f"DCGM_FI_PROF_SM_ACTIVE{labels} 0.2\nDCGM_FI_PROF_SM_UTIL_RATIO{labels} 0.8\n"

        result = DCGMCollector().collect([text], "inference", ["vllm-abc"])

        assert result.sm_active_pct == 80.0

    def test_collect_with_no_scrapes(self) -> None:
        assert DCGMCollector().collect([], "inference", ["vllm-abc"]) == DCGMProfilingMetrics(available=False)

    @patch("requests.get")
    def test_scrape_returns_text(self, mock_get: Mock) -> None:
        mock_get.return_value.text = NODE_A
        mock_get.return_value.raise_for_status = Mock()

        assert DCGMCollector().scrape("http://10.0.1.5:9400") == NODE_A
        # Short connect timeout: pod IPs are unroutable from outside the cluster.
        mock_get.assert_called_once_with("http://10.0.1.5:9400/metrics", timeout=(3, 5))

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


def _running_pod(namespace: str, name: str, node: str) -> Mock:
    pod = MagicMock()
    pod.metadata.namespace = namespace
    pod.metadata.name = name
    pod.spec.node_name = node
    return pod


def _orchestrator_with_exporters():
    from piqc.core.orchestrator import ScanOrchestrator

    k8s_client = MagicMock()
    k8s_client.list_all_pods.return_value = [
        _running_pod("inference", "vllm-abc", "node-a"),
        _running_pod("inference", "other-xyz", "node-b"),
    ]
    orch = ScanOrchestrator(k8s_client=k8s_client)
    orch.dcgm_collector = MagicMock()
    orch.dcgm_collector.scrape.side_effect = lambda url: {"http://a:9400": NODE_A, "http://b:9400": NODE_B}.get(url)
    exporters = {"node-a": "http://a:9400", "node-b": "http://b:9400", "node-c": "http://c:9400"}
    return orch, exporters


def _deployment(pod_names: list[str]) -> Mock:
    deployment = MagicMock()
    deployment.namespace = "inference"
    deployment.pod_names = pod_names
    return deployment


class TestOrchestratorDCGMScrapes:
    """Only exporters on a workload's own nodes are scraped, each once per scan."""

    def test_scrapes_only_the_workloads_node(self) -> None:
        orch, exporters = _orchestrator_with_exporters()
        with patch("piqc.core.orchestrator.discover_dcgm_exporter", return_value=exporters):
            texts = orch._get_dcgm_scrapes(_deployment(["vllm-abc"]))

        assert texts == [NODE_A]
        orch.dcgm_collector.scrape.assert_called_once_with("http://a:9400")

    def test_each_exporter_scraped_once_and_discovery_cached(self) -> None:
        orch, exporters = _orchestrator_with_exporters()
        with patch("piqc.core.orchestrator.discover_dcgm_exporter", return_value=exporters) as discover:
            orch._get_dcgm_scrapes(_deployment(["vllm-abc"]))
            orch._get_dcgm_scrapes(_deployment(["vllm-abc", "other-xyz"]))
            orch._get_dcgm_scrapes(_deployment(["other-xyz"]))

        discover.assert_called_once()
        orch.k8s_client.list_all_pods.assert_called_once()
        assert sorted(c.args[0] for c in orch.dcgm_collector.scrape.call_args_list) == [
            "http://a:9400",
            "http://b:9400",
        ]

    def test_unknown_pod_scrapes_nothing(self) -> None:
        orch, exporters = _orchestrator_with_exporters()
        with patch("piqc.core.orchestrator.discover_dcgm_exporter", return_value=exporters):
            assert orch._get_dcgm_scrapes(_deployment(["not-running"])) == []

        orch.dcgm_collector.scrape.assert_not_called()

    def test_concurrent_deployments_scrape_once(self) -> None:
        import threading
        import time

        orch, exporters = _orchestrator_with_exporters()

        def slow_scrape(url: str) -> str:
            time.sleep(0.05)
            return NODE_A

        orch.dcgm_collector.scrape.side_effect = slow_scrape
        with patch("piqc.core.orchestrator.discover_dcgm_exporter", return_value=exporters) as discover:
            threads = [
                threading.Thread(target=orch._get_dcgm_scrapes, args=(_deployment(["vllm-abc"]),))
                for _ in range(8)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        discover.assert_called_once()
        orch.dcgm_collector.scrape.assert_called_once_with("http://a:9400")


def _gpu_samples(gpu: str, sm: float, extra: str = "") -> str:
    labels = f'{{gpu="{gpu}",UUID="GPU-{gpu}"{extra}}}'
    return f"DCGM_FI_DEV_GPU_TEMP{labels} 60\nDCGM_FI_PROF_SM_ACTIVE{labels} {sm}\n"


class TestCollectSharedGpu:
    """Whole-GPU figures for a workload with no nvidia.com/gpu request (#99)."""

    def test_single_gpu_node(self) -> None:
        result = DCGMCollector().collect_shared_gpu([_gpu_samples("0", 0.4)])
        assert result == DCGMProfilingMetrics(available=True, sm_active_pct=40.0)

    def test_samples_repeated_per_sharing_pod_are_one_gpu(self) -> None:
        text = _gpu_samples("0", 0.4, ',pod="a",vgpu="0"') + _gpu_samples("0", 0.4, ',pod="b",vgpu="1"')
        assert DCGMCollector().collect_shared_gpu([text]).sm_active_pct == 40.0

    def test_several_gpus_on_the_node_is_unknown(self) -> None:
        text = _gpu_samples("0", 0.4) + _gpu_samples("1", 0.9)
        assert DCGMCollector().collect_shared_gpu([text]).available is False

    def test_one_usable_node_does_not_stand_in_for_the_other(self) -> None:
        two_gpus = _gpu_samples("0", 0.4) + _gpu_samples("1", 0.9)
        assert DCGMCollector().collect_shared_gpu([_gpu_samples("0", 0.4), two_gpus]).available is False

    def test_metric_missing_on_one_node_is_unknown(self) -> None:
        dram = 'DCGM_FI_PROF_DRAM_ACTIVE{gpu="0",UUID="GPU-0"} 0.3\n'
        result = DCGMCollector().collect_shared_gpu([_gpu_samples("0", 0.4) + dram, _gpu_samples("0", 0.6)])
        assert result == DCGMProfilingMetrics(available=True, sm_active_pct=50.0)

    def test_new_names_win_when_a_scrape_has_both(self) -> None:
        text = _gpu_samples("0", 0.2) + 'DCGM_FI_PROF_SM_UTIL_RATIO{gpu="0",UUID="GPU-0"} 0.8\n'
        assert DCGMCollector().collect_shared_gpu([text]).sm_active_pct == 80.0

    def test_mig_instances_are_unknown(self) -> None:
        text = _gpu_samples("0", 0.4, ',GPU_I_ID="1",GPU_I_PROFILE="1g.10gb"')
        assert DCGMCollector().collect_shared_gpu([text]).available is False

    def test_no_profiling_metrics_is_unavailable(self) -> None:
        text = 'DCGM_FI_DEV_GPU_UTIL{gpu="0",UUID="a"} 96\nDCGM_FI_DEV_FB_USED{gpu="0",UUID="a"} 0\n'
        assert DCGMCollector().collect_shared_gpu([text]) == DCGMProfilingMetrics(available=False)

    def test_no_scrape_is_unavailable(self) -> None:
        assert DCGMCollector().collect_shared_gpu([]).available is False
