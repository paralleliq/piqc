"""
Unit tests for scan CLI flags that used to be parsed but ignored (#60).
"""

import json
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest
import yaml
from click.testing import CliRunner
from rich.console import Console

from piqc.cli import commands
from piqc.collectors.vllm_api_client import (
    KubectlExecVLLMClient,
    VLLMAPIClient,
    VLLMRuntimeMetrics,
)
from piqc.core.orchestrator import ScanOrchestrator, ScanResult, UnallocatedNodeInfo
from piqc.generators.table_generator import TableGenerator
from piqc.models.coverage import CoverageCheck, CoverageReport
from piqc.models.modelspec import InferenceDeployment


def _run_scan(args, result=None):
    """Invoke `piqc scan` with the cluster and orchestrator mocked out."""
    if result is None:
        result = ScanResult()
    k8s = MagicMock()
    k8s.get_connection_info.return_value = {"context": "ctx", "cluster": "c"}
    with patch.object(commands, "K8sClient", return_value=k8s), \
         patch.object(commands, "ScanOrchestrator") as orch_cls:
        orch_cls.return_value.scan.return_value = result
        out = CliRunner().invoke(commands.scan, args)
    return out, orch_cls


class TestRemovedFlags:
    def test_no_aggregate_is_rejected(self):
        out, _ = _run_scan(["--no-aggregate"])
        assert out.exit_code != 0
        assert "No such option" in out.output

    def test_no_logs_is_rejected(self):
        out, _ = _run_scan(["--no-logs"])
        assert out.exit_code != 0
        assert "No such option" in out.output


class TestModeFlag:
    def test_dry_run_disables_exec_and_runtime_collection(self):
        out, orch_cls = _run_scan(["--mode", "dry-run"])
        assert out.exit_code == 0, out.output
        kwargs = orch_cls.call_args.kwargs
        assert kwargs["enable_exec"] is False
        assert kwargs["enable_runtime_collection"] is False

    def test_auto_keeps_exec_and_runtime_collection(self):
        out, orch_cls = _run_scan([])
        assert out.exit_code == 0, out.output
        kwargs = orch_cls.call_args.kwargs
        assert kwargs["enable_exec"] is True
        assert kwargs["enable_runtime_collection"] is True


def _coverage_report():
    return CoverageReport(
        gpu_hardware=[CoverageCheck("NVIDIA device plugin", "detected", "running")],
        observability=[CoverageCheck("DCGM exporter", "absent", "not found")],
    )


class TestCoverageOutput:
    def test_json_format_writes_coverage_file(self, tmp_path):
        result = ScanResult()
        result.coverage = _coverage_report()
        out, _ = _run_scan(
            ["--coverage", "--format", "json", "-o", str(tmp_path)], result
        )
        assert out.exit_code == 0, out.output
        data = json.loads((tmp_path / "coverage.json").read_text())
        assert data["gpu_hardware"][0]["name"] == "NVIDIA device plugin"
        assert data["observability"][0]["status"] == "absent"

    def test_yaml_format_writes_coverage_file(self, tmp_path):
        result = ScanResult()
        result.coverage = _coverage_report()
        out, _ = _run_scan(
            ["--coverage", "--format", "yaml", "-o", str(tmp_path)], result
        )
        assert out.exit_code == 0, out.output
        data = yaml.safe_load((tmp_path / "coverage.yaml").read_text())
        assert data["observability"][0]["name"] == "DCGM exporter"


class TestNodeCostZero:
    def test_node_cost_zero_is_not_replaced_by_gpu_cost(self):
        buf = StringIO()
        gen = TableGenerator(Console(file=buf, width=200))
        node = UnallocatedNodeInfo(
            node_name="n1", gpu_type="A100", total_gpus=8,
            allocated_gpus=0, unallocated_gpus=8,
        )
        gen.print_waste_summary(
            [], gpu_cost_override=3.0, unallocated_nodes=[node], node_cost_override=0.0
        )
        # $3/GPU/hr * 8 GPUs * 24h = $576/day would show up if 0 fell back to --gpu-cost
        assert "576" not in buf.getvalue()


class TestMetricsWindowFlag:
    """--metrics-window / PIQC_METRICS_WINDOW sets the /metrics window (#97)."""

    def test_default_is_five_seconds(self):
        out, orch_cls = _run_scan([])
        assert out.exit_code == 0, out.output
        assert orch_cls.call_args.kwargs["metrics_window"] == 5

    def test_flag_reaches_the_orchestrator(self):
        out, orch_cls = _run_scan(["--metrics-window", "60"])
        assert out.exit_code == 0, out.output
        assert orch_cls.call_args.kwargs["metrics_window"] == 60

    def test_env_var_is_used_and_flag_wins(self, monkeypatch):
        monkeypatch.setenv("PIQC_METRICS_WINDOW", "30")
        _, orch_cls = _run_scan([])
        assert orch_cls.call_args.kwargs["metrics_window"] == 30
        _, orch_cls = _run_scan(["--metrics-window", "60"])
        assert orch_cls.call_args.kwargs["metrics_window"] == 60

    @pytest.mark.parametrize("seconds", ["0", "3601"])
    def test_out_of_range_is_rejected(self, seconds):
        out, _ = _run_scan(["--metrics-window", seconds])
        assert out.exit_code != 0
        assert "Invalid value" in out.output

    @pytest.mark.parametrize(
        "client, service",
        [
            ("VLLMAPIClient", ("http://10.0.0.1:8000", None)),
            ("KubectlExecVLLMClient", ("kubectl-exec", 8000)),
        ],
    )
    def test_window_reaches_both_vllm_clients(self, client, service):
        k8s = MagicMock(cluster_name="c", context="c")
        k8s.list_pods.return_value = []
        orch = ScanOrchestrator(
            k8s_client=k8s, enable_exec=False, enable_runtime_collection=True, metrics_window=60
        )
        deployment = InferenceDeployment(
            name="vllm", namespace="inference", framework="vllm", confidence=0.9,
            deployment_type="Deployment", replicas=1, pod_names=["vllm-abc"],
        )
        with patch("piqc.core.orchestrator.discover_vllm_service", return_value=service), \
                patch(f"piqc.core.orchestrator.{client}") as client_cls:
            client_cls.return_value.get_runtime_metrics.return_value = VLLMRuntimeMetrics()
            orch._generate_modelspec(deployment, ScanResult())
        assert client_cls.call_args.kwargs["scrape_interval"] == 60

    @pytest.mark.parametrize(
        "client",
        [
            VLLMAPIClient("http://10.0.0.1:8000", scrape_interval=60),
            KubectlExecVLLMClient(MagicMock(), "ai", "vllm-abc", scrape_interval=60),
        ],
        ids=["http", "kubectl-exec"],
    )
    def test_both_clients_wait_the_window_between_scrapes(self, client):
        calls = []
        with patch.object(client, "get_health", return_value=True), \
                patch.object(client, "get_models", return_value=[]), \
                patch.object(client, "get_version", return_value=None), \
                patch.object(client, "get_metrics_raw", side_effect=lambda: calls.append("scrape") or ""), \
                patch("piqc.collectors.vllm_api_client.time.sleep", side_effect=calls.append):
            client.get_runtime_metrics()
        assert calls == ["scrape", 60, "scrape"]
