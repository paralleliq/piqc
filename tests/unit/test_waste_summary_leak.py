"""Total leak must not double count idle and misplaced GPU-hours (#49)."""

import io

from rich.console import Console

from piqc.generators.table_generator import TableGenerator
from tests.unit.test_piqc_generator import create_test_modelspec


def _summary_text(spec) -> str:
    buf = io.StringIO()
    gen = TableGenerator(console=Console(file=buf, width=200, color_system=None))
    gen.print_waste_summary([spec])
    return buf.getvalue()


def test_idle_misplaced_gpu_leak_does_not_exceed_spend() -> None:
    # 8B model on 1x H100 at 0% util: $96/day spend, all of it idle.
    spec = create_test_modelspec(model_name="llama-3-8B", gpu_type="H100", gpu_utilization=0)
    out = _summary_text(spec)
    assert "Total estimated leak     : $96.00/day" in out
    assert "Tier misplacement" not in out


def test_misplacement_counts_only_used_fraction() -> None:
    # 50% util: idle = 4.00 * 0.5 * 24 = 48, misplaced = (4.00 - 0.80) * 0.5 * 24 = 38.40
    spec = create_test_modelspec(model_name="llama-3-8B", gpu_type="H100", gpu_utilization=50)
    out = _summary_text(spec)
    assert "Tier misplacement        : $38.40/day" in out
    assert "Total estimated leak     : $86.40/day" in out


def test_misplacement_full_when_util_unknown() -> None:
    spec = create_test_modelspec(model_name="llama-3-8B", gpu_type="H100")
    for gpu in spec.resources.gpus:
        gpu.utilization = None
    out = _summary_text(spec)
    assert "Tier misplacement        : $76.80/day" in out
    assert "Total estimated leak     : $76.80/day" in out
