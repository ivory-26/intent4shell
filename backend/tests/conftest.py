"""Shared fixtures for backend unit tests (no network, no model weights)."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPO_ROOT / "contracts"


@pytest.fixture()
def stub_settings(tmp_path: Path) -> Settings:
    """Return deterministic stub Settings pointing at the real frozen contracts/."""
    return Settings(
        inference_stub=True,
        runtime_mode="auto",
        artifacts_dir=tmp_path / "artifacts",
        contracts_dir=CONTRACTS_DIR,
        feedback_storage="disabled",
        sqlite_path=tmp_path / "feedback.db",
        cors_origins=("http://localhost:3000", "http://localhost:5173"),
        commit_sha="testsha01",
    )
