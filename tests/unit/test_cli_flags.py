"""
Unit tests for scan CLI flags that used to be parsed but ignored (#60).
"""

import json
from io import StringIO
from unittest.mock import MagicMock, patch

import yaml
from click.testing import CliRunner
from rich.console import Console

from piqc.cli import commands
from piqc.core.orchestrator import ScanResult, UnallocatedNodeInfo
from piqc.generators.table_generator import TableGenerator
from piqc.models.coverage import CoverageCheck, CoverageReport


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
