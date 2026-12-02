"""GPU tier lookup must not match A10 inside A100 or L4 inside L40S (#51)."""

import pytest

from piqc.generators.table_generator import TableGenerator
from tests.unit.test_piqc_generator import create_test_modelspec


@pytest.mark.parametrize(
    "gpu_type, tier",
    [
        ("A100 80GB PCIe", 4),
        ("nvidia-tesla-a100", 4),
        ("nvidia-a100-80gb", 4),
        ("NVIDIA L40S", 4),
        ("nvidia-l40s", 4),
        ("NVIDIA A10G", 1),
        ("nvidia-tesla-a10", 1),
        ("nvidia-l4", 1),
        ("NVIDIA H100 80GB HBM3", 5),
        ("Tesla T4", 0),
    ],
)
def test_gpu_tier_fuzzy_match(gpu_type: str, tier: int) -> None:
    assert TableGenerator()._get_gpu_tier(gpu_type) == tier


@pytest.mark.parametrize("gpu_type", ["nvidia-tesla-a100", "NVIDIA L40S"])
def test_small_model_on_a100_or_l40s_is_misplaced(gpu_type: str) -> None:
    spec = create_test_modelspec(model_name="meta-llama/Llama-3.1-8B", gpu_type=gpu_type)
    is_misplaced, _, _ = TableGenerator()._compute_misplacement(spec, None)
    assert is_misplaced is True
