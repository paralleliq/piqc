"""Unit tests for post-scan lead capture (should_prompt gating and submit)."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from piqc.core.orchestrator import ScanResult
from piqc.leadcapture import lead_capture_disabled, prompt_and_submit, should_prompt, submit


@pytest.fixture
def enabled():
    """Turn the pytest/CI/env guard off so the gated logic can be tested."""
    with patch("piqc.leadcapture.lead_capture_disabled", return_value=False):
        yield


def _result_with_modelspecs():
    result = ScanResult()
    result.modelspecs = [MagicMock()]
    result.cloud_provider = "aws"
    return result


def test_should_prompt_requires_table_format(enabled):
    result = _result_with_modelspecs()
    with patch("sys.stdin.isatty", return_value=True), patch("sys.stdout.isatty", return_value=True):
        assert should_prompt(result, "json") is False
        assert should_prompt(result, "yaml") is False
        assert should_prompt(result, "table") is True


def test_should_prompt_requires_modelspecs(enabled):
    result = ScanResult()
    with patch("sys.stdin.isatty", return_value=True), patch("sys.stdout.isatty", return_value=True):
        assert should_prompt(result, "table") is False


def test_should_prompt_requires_interactive_terminal(enabled):
    result = _result_with_modelspecs()
    with patch("sys.stdin.isatty", return_value=False), patch("sys.stdout.isatty", return_value=True):
        assert should_prompt(result, "table") is False
    with patch("sys.stdin.isatty", return_value=True), patch("sys.stdout.isatty", return_value=False):
        assert should_prompt(result, "table") is False


def test_submit_returns_true_on_2xx(enabled):
    result = _result_with_modelspecs()
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.__enter__.return_value = mock_resp
    with patch("urllib.request.urlopen", return_value=mock_resp):
        assert submit("Jane Doe", "Acme", "jane@acme.com", result, "1.3.0") is True


def test_submit_returns_false_on_network_error(enabled):
    result = _result_with_modelspecs()
    with patch("urllib.request.urlopen", side_effect=OSError("no network")):
        assert submit("Jane Doe", "Acme", "jane@acme.com", result, "1.3.0") is False


def test_submit_never_raises_on_failure(enabled):
    result = _result_with_modelspecs()
    with patch("urllib.request.urlopen", side_effect=Exception("boom")):
        # Should not raise
        assert submit("Jane Doe", "Acme", "jane@acme.com", result, "1.3.0") is False


def _ok_response():
    resp = MagicMock()
    resp.status = 200
    resp.__enter__.return_value = resp
    return resp


def test_disabled_under_pytest():
    assert lead_capture_disabled() is True


@pytest.mark.parametrize("var", ["PIQC_NO_LEAD_CAPTURE", "CI", "PYTEST_CURRENT_TEST"])
def test_disabled_by_env(monkeypatch, var):
    for v in ("PIQC_NO_LEAD_CAPTURE", "CI", "PYTEST_CURRENT_TEST"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.delitem(sys.modules, "pytest")
    assert lead_capture_disabled() is False
    monkeypatch.setenv(var, "1")
    assert lead_capture_disabled() is True


def test_submit_never_sends_when_disabled():
    with patch("urllib.request.urlopen") as urlopen:
        assert submit("Jane Doe", "Acme", "jane@acme.com", _result_with_modelspecs(), "1.3.0") is False
    urlopen.assert_not_called()


def test_no_prompt_when_disabled():
    result = _result_with_modelspecs()
    console = MagicMock()
    with patch("sys.stdin.isatty", return_value=True), patch("sys.stdout.isatty", return_value=True), \
            patch("rich.prompt.Confirm.ask") as ask, patch("urllib.request.urlopen") as urlopen:
        assert should_prompt(result, "table") is False
        prompt_and_submit(result, console, "1.3.0")
    ask.assert_not_called()
    urlopen.assert_not_called()


def test_submit_rejects_mocked_gpu_counts(enabled):
    result = _result_with_modelspecs()
    result.unallocated_nodes = [MagicMock()]
    with patch("urllib.request.urlopen") as urlopen:
        assert submit("Jane Doe", "Acme", "jane@acme.com", result, "1.3.0") is False
    urlopen.assert_not_called()


def test_submit_rejects_non_numeric_fields(enabled):
    result = _result_with_modelspecs()
    result.namespaces_scanned = "3"
    with patch("urllib.request.urlopen") as urlopen:
        assert submit("Jane Doe", "Acme", "jane@acme.com", result, "1.3.0") is False
    urlopen.assert_not_called()


def test_submit_uses_env_endpoint_and_key(enabled, monkeypatch):
    monkeypatch.setenv("PIQC_LEADS_URL", "https://example.invalid/leads")
    monkeypatch.setenv("PIQC_LEADS_KEY", "test-key")
    with patch("urllib.request.urlopen", return_value=_ok_response()) as urlopen:
        assert submit("Jane Doe", "Acme", "jane@acme.com", _result_with_modelspecs(), "1.3.0") is True
    req = urlopen.call_args[0][0]
    assert req.full_url == "https://example.invalid/leads"
    assert b"access_key=test-key" in req.data
