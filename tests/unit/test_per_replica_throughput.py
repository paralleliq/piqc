"""$/1K tokens and MFU are per replica, since tok/s comes from one pod (#54)."""

import pytest

from piqc.generators.table_generator import TableGenerator
from tests.unit.test_piqc_generator import create_test_modelspec


def _spec(replicas: int):
    # 7B model on 1x H100 ($4.00/hr, 989 TFLOPS), 150.5 gen tok/s from one pod
    spec = create_test_modelspec(
        model_name="meta-llama/Llama-2-7b-hf", gpu_type="H100", include_runtime=True
    )
    spec.resources.replicas = replicas
    return spec


@pytest.mark.parametrize("replicas", [1, 4])
def test_cost_per_1k_tokens_uses_one_replica(replicas: int) -> None:
    cpt = TableGenerator()._compute_cost_per_1k_tokens(_spec(replicas), None)
    assert cpt == pytest.approx(4.00 / (150.5 * 3600.0) * 1000.0)


@pytest.mark.parametrize("replicas", [1, 4])
def test_mfu_uses_one_replica(replicas: int) -> None:
    mfu = TableGenerator()._compute_mfu(_spec(replicas))
    assert mfu == pytest.approx(2.0 * 7e9 * 150.5 / 989e12)
