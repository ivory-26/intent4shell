"""Shared fixtures and helpers for scripts/release tests (Issue #25)."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
FREEZE_SCRIPT = REPO_ROOT / "scripts" / "release" / "freeze_release.sh"
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "release" / "verify_release.sh"
PACKAGE_SCRIPT = REPO_ROOT / "infra-eval" / "deploy" / "package_artifacts.sh"
FAKE_GH_PY = Path(__file__).resolve().parent / "fake_gh.py"

REPO = "ivory-26/intent4shell"
TAG = "v1.0-freeze"
TITLE = "v1.0-freeze-artifacts"
ASSETS = ("artifacts.tar.gz", "MANIFEST.sha256")

FIXTURE_FILES: dict[str, bytes] = {
    "models/baseline/active_model.json": b'{"model_name": "baseline"}\n',
    "models/baseline/onnx/model_fp32.onnx": b"\x08fake-onnx-baseline" * 64,
    "models/tuned/active_model.json": b'{"model_name": "tuned"}\n',
    "models/tuned/onnx/model_fp32.onnx": b"\x08fake-onnx-tuned" * 64,
    "policy/routing_policy.baseline.json": b'{"model_version": "baseline"}\n',
    "policy/routing_policy.tuned.json": b'{"model_version": "tuned"}\n',
    "reports/eval_summary.json": b'{"status": "fixture"}\n',
}


def _find_bash() -> str | None:
    candidates: list[Path] = []
    env_bash = os.environ.get("BASH")
    if env_bash:
        candidates.append(Path(env_bash))
    candidates.append(Path(r"C:\Program Files\Git\bin\bash.exe"))
    which = shutil.which("bash")
    if which:
        candidates.append(Path(which))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        resolved = candidate.resolve().as_posix().lower()
        if sys.platform == "win32" and resolved.endswith("windows/system32/bash.exe"):
            continue  # WSL bash, not Git Bash
        return candidate.as_posix()
    return None


BASH = _find_bash()


def _has_tools() -> bool:
    if BASH is None:
        return False
    probe = subprocess.run(
        [BASH, "-c", "command -v git >/dev/null 2>&1 && command -v tar >/dev/null 2>&1 && command -v curl >/dev/null 2>&1"],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


requires_bash = pytest.mark.skipif(
    not _has_tools(), reason="Git Bash with git, tar and curl is required for release script tests"
)


def base_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "GH", "GIT", "PYTHON", "FREEZE_CONFIRM", "ARTIFACTS_BASE_URL", "ARTIFACTS_TAG",
        "ARTIFACTS_REPO", "ARTIFACTS_ASSET", "ARTIFACTS_DIR", "OUT", "FAKE_GH_STATE", "FAKE_GH_LOG",
    ):
        env.pop(key, None)
    env["PYTHON"] = Path(sys.executable).as_posix()
    if extra:
        env.update(extra)
    return env


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return result.stdout.strip()


def run_script(
    script: Path,
    *args: str,
    cwd: Path,
    env: dict[str, str],
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    assert BASH is not None
    stdin = {"input": input_text} if input_text is not None else {"stdin": subprocess.DEVNULL}
    return subprocess.run(
        [BASH, script.as_posix(), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
        timeout=180,
        **stdin,
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_runs(conclusions: dict[str, str]) -> dict:
    return {
        "total_count": len(conclusions),
        "check_runs": [
            {"id": index + 1, "name": name, "status": "completed", "conclusion": conclusion}
            for index, (name, conclusion) in enumerate(conclusions.items())
        ],
    }


GREEN_CHECKS = {"contracts": "success", "backend": "success", "ml-unit": "success", "frontend": "success"}


def set_state(fake: dict[str, Path], **updates: object) -> None:
    state = json.loads(fake["state"].read_text(encoding="utf-8"))
    state.update(updates)
    fake["state"].write_text(json.dumps(state), encoding="utf-8")


def gh_calls(fake: dict[str, Path]) -> list[dict]:
    log = fake["log"]
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def tag_annotated(work: Path, tag: str = TAG) -> str:
    git(work, "tag", "-a", tag, "-m", f"release {tag}")
    git(work, "push", "origin", f"refs/tags/{tag}")
    return git(work, "rev-parse", f"{tag}^{{commit}}")


def published_release(draft: bool = False) -> dict:
    return {
        "isDraft": draft,
        "title": TITLE,
        "assets": [{"name": name} for name in ASSETS],
    }


@pytest.fixture
def fake_gh(tmp_path: Path) -> dict[str, Path]:
    state = tmp_path / "gh_state.json"
    state.write_text(json.dumps({"api": {}, "release": None}), encoding="utf-8")
    log = tmp_path / "gh_log.jsonl"
    wrapper = tmp_path / "fake_gh.sh"
    wrapper.write_text(
        "#!/usr/bin/env bash\n"
        f"exec {shlex.quote(Path(sys.executable).as_posix())} "
        f"{shlex.quote(FAKE_GH_PY.as_posix())} \"$@\"\n",
        encoding="utf-8",
        newline="\n",
    )
    wrapper.chmod(0o755)
    return {"state": state, "log": log, "wrapper": wrapper}


@pytest.fixture
def git_repo(tmp_path: Path) -> dict[str, object]:
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(origin)], check=True, capture_output=True
    )
    subprocess.run(["git", "init", "-b", "main", str(work)], check=True, capture_output=True)
    git(work, "config", "user.email", "release-test@example.invalid")
    git(work, "config", "user.name", "Release Test")
    git(work, "config", "commit.gpgsign", "false")
    (work / "README.md").write_text("fixture\n", encoding="utf-8")
    git(work, "add", "README.md")
    git(work, "commit", "-m", "init")
    git(work, "remote", "add", "origin", origin.as_posix())
    git(work, "push", "origin", "main")
    return {"origin": origin, "work": work, "head": git(work, "rev-parse", "HEAD")}


@pytest.fixture
def release_assets(tmp_path: Path) -> Path:
    artifacts = tmp_path / "artifacts_src"
    for rel, content in FIXTURE_FILES.items():
        target = artifacts / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    lines = [
        f"{hashlib.sha256(content).hexdigest()}  {rel}"
        for rel, content in sorted(FIXTURE_FILES.items())
    ]
    (artifacts / "MANIFEST.sha256").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    out = tmp_path / "release"
    assert BASH is not None
    result = subprocess.run(
        [BASH, PACKAGE_SCRIPT.as_posix(), "--out", out.as_posix()],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=base_env({"ARTIFACTS_DIR": artifacts.as_posix()}),
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return out
