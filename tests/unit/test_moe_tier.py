"""MoE models are tiered by total params, MFU keeps active params (#50)."""

from piqc.generators.table_generator import (
    TableGenerator,
    _parse_param_billions,
    _parse_total_param_billions,
)
from tests.unit.test_piqc_generator import create_test_modelspec


def test_total_params_for_moe() -> None:
    assert _parse_total_param_billions("mistralai/Mixtral-8x7B-Instruct-v0.1") == 56.0
    assert _parse_total_param_billions("mistralai/Mixtral-8x22B-v0.1") == 176.0
    assert _parse_total_param_billions("meta-llama/Llama-2-7b-hf") == 7.0
    assert _parse_total_param_billions("") is None


def test_active_params_unchanged_for_mfu() -> None:
    assert _parse_param_billions("mistralai/Mixtral-8x7B-Instruct-v0.1") == 7.0


def test_mixtral_8x7b_on_a100_80gb_not_misplaced() -> None:
    spec = create_test_modelspec(
        model_name="mistralai/Mixtral-8x7B-Instruct-v0.1",
        gpu_type="A100-SXM4-80GB",
        gpu_count=2,
    )
    is_misplaced, waste, _ = TableGenerator()._compute_misplacement(spec, None)
    assert is_misplaced is False
    assert waste is None


def test_mixtral_8x22b_needs_h100_tier() -> None:
    spec = create_test_modelspec(
        model_name="mistralai/Mixtral-8x22B-v0.1",
        gpu_type="H100",
        gpu_count=4,
    )
    is_misplaced, _, _ = TableGenerator()._compute_misplacement(spec, None)
    assert is_misplaced is False
