"""Pytest isolation fixtures for SafeGuard backend tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.config import get_settings


@pytest.fixture(autouse=True)
def _isolated_backend_storage(monkeypatch, tmp_path: Path):
    """Isolate database and evidence storage per test unless explicitly overridden."""
    db_file = tmp_path / "test_safeguard.db"
    evidence_dir = tmp_path / "evidence"
    monkeypatch.setenv("SAFEGUARD_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("SAFEGUARD_EVIDENCE_DIR", str(evidence_dir))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
