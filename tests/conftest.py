"""Session-wide test setup."""

import pytest


@pytest.fixture(autouse=True)
def _no_lead_capture(monkeypatch):
    """Second guard (piqc.leadcapture already skips under pytest): a test
    run must never prompt for or send a real lead."""
    monkeypatch.setenv("PIQC_NO_LEAD_CAPTURE", "1")
