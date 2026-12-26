"""Integration tests for infra-eval/preflight.sh (Issue #20)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "infra-eval" / "preflight.sh"
WINDOWS_SYSTEM_BASH = os.path.normcase(r"C:\Windows\System32\bash.exe")
PREFLIGHT_TIMEOUT_S = 180


def _is_wsl_bash(candidate: str) -> bool:
    """Reject the WSL launcher at C:\\Windows\\System32\\bash.exe."""
    return os.path.normcase(os.path.abspath(candidate)) == WINDOWS_SYSTEM_BASH


def _find_bash() -> str | None:
    candidates: list[str] = []
    env_bash = os.environ.get("BASH", "").strip()
    if env_bash:
        candidates.append(env_bash)
    candidates.append(r"C:\Program Files\Git\bin\bash.exe")
    which = shutil.which("bash")
    if which:
        candidates.append(which)
    for candidate in candidates:
        if _is_wsl_bash(candidate):
            continue
        if Path(candidate).is_file():
            return candidate
    return None


@pytest.fixture(scope="module")
def bash_bin() -> str:
    bash = _find_bash()
    if bash is None:
        pytest.skip("bash not found (set BASH or install Git Bash)")
    return bash


def _run_preflight(
    bash: str, *args: str, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("MODAL_URL", None)
    env.pop("VERCEL_ORIGIN", None)
    env["PYTHON"] = sys.executable
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [bash, SCRIPT.as_posix(), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=PREFLIGHT_TIMEOUT_S,
    )


def test_script_syntax_ok(bash_bin: str) -> None:
    result = subprocess.run(
        [bash_bin, "-n", SCRIPT.as_posix()], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


def test_preflight_passes_against_backend(bash_bin: str, base_url: str, is_stub: bool) -> None:
    args = ["--target", "local", "--base-url", base_url, "--skip-artifacts"]
    if is_stub:
        args.append("--allow-stub")
    result = _run_preflight(bash_bin, *args)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "PREFLIGHT: PASS" in result.stdout
    assert not [line for line in result.stdout.splitlines() if line.startswith("FAIL ")], output
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines and lines[-1].startswith("PREFLIGHT: PASS ("), output


def test_modal_target_without_base_url_exits_2(bash_bin: str) -> None:
    result = _run_preflight(bash_bin, "--target", "modal")
    assert result.returncode == 2
    assert "--base-url" in result.stderr or "MODAL_URL" in result.stderr
