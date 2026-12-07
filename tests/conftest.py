"""Shared pytest configuration: no market data is used, every test runs on synthetic models of the paper."""

from pathlib import Path

import pytest

from src import report


@pytest.fixture()
def tmp_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the result writers of src/report.py to a temporary directory."""
    monkeypatch.setattr(report, "RESULTS_DIR", tmp_path)
    return tmp_path
