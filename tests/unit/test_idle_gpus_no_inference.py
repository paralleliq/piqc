"""Idle GPU nodes and pending GPU pods are reported even with no inference deployments (#57)."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner
from rich.console import Console

from piqc.cli.commands import scan
from piqc.core.orchestrator import PendingGPUPod, ScanResult, UnallocatedNodeInfo
from piqc.generators.table_generator import TableGenerator


def _idle_nodes() -> list[UnallocatedNodeInfo]:
    return [
        UnallocatedNodeInfo(
            node_name=f"gpu-node-{i}",
            gpu_type="H100-SXM5-80GB",
            total_gpus=8,
            allocated_gpus=0,
            unallocated_gpus=8,
        )
        for i in range(2)
    ]


def test_summary_table_reports_idle_nodes_without_modelspecs() -> None:
    console = Console(record=True, width=200)
    TableGenerator(console).generate_summary_table([], unallocated_nodes=_idle_nodes())
    out = console.export_text()
    assert "No inference deployments found" in out
    assert "Unallocated nodes" in out
    assert "16 GPU(s) with no pods scheduled" in out


def test_summary_table_reports_pending_pods_without_modelspecs() -> None:
    console = Console(record=True, width=200)
    pod = PendingGPUPod(pod_name="train-0", namespace="ml", gpus_needed=4, pending_minutes=30)
    TableGenerator(console).generate_summary_table([], pending_gpu_pods=[pod])
    assert "ml/train-0" in console.export_text()


def test_summary_table_unchanged_for_empty_cluster() -> None:
    console = Console(record=True, width=200)
    TableGenerator(console).generate_summary_table([])
    out = console.export_text()
    assert "No inference deployments found" in out
    assert "Cost Summary" not in out


def _run_scan(
    tmp_path: Path, result: ScanResult, extra_args: list[str] | None = None
) -> tuple[int, str]:
    k8s = MagicMock()
    k8s.get_connection_info.return_value = {"context": "test-ctx", "cluster": "test-cluster"}
    orchestrator = MagicMock()
    orchestrator.scan.return_value = result
    with patch("piqc.cli.commands.K8sClient", return_value=k8s), patch(
        "piqc.cli.commands.ScanOrchestrator", return_value=orchestrator
    ):
        res = CliRunner().invoke(
            scan,
            extra_args or ["--format", "table", "--output-piqc", "-o", str(tmp_path)],
        )
    return res.exit_code, res.output


def test_scan_bundles_idle_nodes_without_modelspecs(tmp_path: Path) -> None:
    result = ScanResult()
    result.unallocated_nodes = _idle_nodes()
    exit_code, output = _run_scan(tmp_path, result)

    assert exit_code == 0, output
    assert "Unallocated nodes" in output
    bundles = list(tmp_path.glob("*.json"))
    assert len(bundles) == 1
    data = json.loads(bundles[0].read_text())
    assert len(data["objects"]) == 2


def test_scan_without_any_findings_writes_no_bundle(tmp_path: Path) -> None:
    exit_code, output = _run_scan(tmp_path, ScanResult())

    assert exit_code == 0, output
    assert "No inference deployments found" in output
    assert list(tmp_path.glob("*.json")) == []


def test_scan_yaml_json_report_idle_nodes_without_modelspecs(tmp_path: Path) -> None:
    for fmt in ("yaml", "json"):
        result = ScanResult()
        result.unallocated_nodes = _idle_nodes()
        exit_code, output = _run_scan(
            tmp_path, result, ["--format", fmt, "-o", str(tmp_path)]
        )

        assert exit_code == 0, output
        assert "No inference deployments found" in output
        assert "Unallocated nodes" in output
        assert list(tmp_path.glob("*")) == []
