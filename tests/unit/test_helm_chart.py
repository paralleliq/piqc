"""The helm chart's scan CronJob, rendered with `helm template`."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).parents[2] / "helm" / "piqc"

pytestmark = pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")


def _cronjob_env(*args: str) -> dict:
    out = subprocess.run(
        ["helm", "template", "piqc", str(CHART), "--set", "clusterId=c,pushUrl=http://p,apiKey=k", *args],
        check=True, capture_output=True, text=True,
    ).stdout
    cronjob = next(d for d in yaml.safe_load_all(out) if d and d["kind"] == "CronJob")
    container = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]
    return {e["name"]: e.get("value") for e in container["env"]}


def test_metrics_window_defaults_to_five_seconds() -> None:
    assert _cronjob_env()["PIQC_METRICS_WINDOW"] == "5"


def test_metrics_window_is_configurable() -> None:
    assert _cronjob_env("--set", "metricsWindow=60")["PIQC_METRICS_WINDOW"] == "60"
