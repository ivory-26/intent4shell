"""Restart persistence checks for the local stub backend and restart script (issue #20)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "infra-eval" / "restart_persistence.sh"


def test_feedback_persists_across_restart(stub_server: Any) -> None:
    # stub_server skips when SMOKE_BASE_URL is set (local stub server only).
    url = stub_server.base_url
    with httpx.Client(base_url=url, timeout=30.0, trust_env=False) as client:
        before = client.get("/v1/feedback/stats")
        assert before.status_code == 200, before.text
        total_before = before.json()["total_feedback"]

        route = client.post(
            "/v1/route", json={"text": "My card was swallowed by the ATM"}
        )
        assert route.status_code == 200, route.text
        request_id = route.json()["request_id"]

        feedback = client.post(
            "/v1/feedback",
            json={"request_id": request_id, "feedback_type": "confirm"},
        )
        assert feedback.status_code == 200, feedback.text
        assert feedback.json()["persisted"] is True

        written = client.get("/v1/feedback/stats")
        assert written.status_code == 200, written.text
        written_data = written.json()

    assert written_data["total_feedback"] == total_before + 1
    total_feedback_before_restart = written_data["total_feedback"]
    predictions_before_restart = written_data["total_predictions"]

    stub_server.restart()

    with httpx.Client(base_url=url, timeout=30.0, trust_env=False) as client:
        after = client.get("/v1/feedback/stats")
        assert after.status_code == 200, after.text
        after_data = after.json()

    assert after_data["total_feedback"] == total_feedback_before_restart
    assert after_data["total_predictions"] == predictions_before_restart
    assert after_data["confirms"] >= 1


def _find_bash() -> str | None:
    """Resolve bash, preferring BASH then Git Bash and never WSL System32 bash."""
    candidates: list[str] = []
    env_bash = os.environ.get("BASH", "").strip()
    if env_bash:
        candidates.append(env_bash)
    if os.name == "nt":
        candidates.append(r"C:\Program Files\Git\bin\bash.exe")
    found = shutil.which("bash")
    if found:
        candidates.append(found)

    def _is_wsl_bash(path: str) -> bool:
        normalized = path.replace("\\", "/").lower()
        return normalized.endswith("windows/system32/bash.exe") or normalized.endswith(
            "windows/sysnative/bash.exe"
        )

    for candidate in candidates:
        if _is_wsl_bash(candidate):
            continue
        if Path(candidate).is_file():
            return candidate
        resolved = shutil.which(candidate)
        if resolved and not _is_wsl_bash(resolved):
            return resolved
    return None


def test_restart_persistence_script_syntax_and_help() -> None:
    assert SCRIPT_PATH.is_file(), f"missing script: {SCRIPT_PATH}"
    bash = _find_bash()
    if bash is None:
        pytest.skip("bash not found (set BASH or install Git Bash)")
    script = SCRIPT_PATH.as_posix()

    syntax = subprocess.run(
        [bash, "-n", script], capture_output=True, text=True, timeout=60
    )
    assert syntax.returncode == 0, syntax.stderr

    helped = subprocess.run(
        [bash, script, "--help"], capture_output=True, text=True, timeout=60
    )
    assert helped.returncode == 0, helped.stderr
    assert "--target" in helped.stdout
    assert "--base-url" in helped.stdout
