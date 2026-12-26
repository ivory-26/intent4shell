"""Unit tests for infra-eval/deploy/upload_artifacts.sh (Issue #20)."""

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
UPLOAD_SCRIPT = REPO_ROOT / "infra-eval" / "deploy" / "upload_artifacts.sh"
FAKE_MODAL = Path(__file__).resolve().parent / "fake_modal.py"
VOLUME = "banking77-artifacts"

FIXTURE_FILES: dict[str, bytes] = {
    "models/baseline/tokenizer/tokenizer.json": b'{"version": "1.0"}\n',
    "models/baseline/tokenizer/tokenizer_config.json": b'{"model_max_length": 128}\n',
    "models/baseline/tokenizer/special_tokens_map.json": b'{"pad_token": "[PAD]"}\n',
    "models/tuned/tokenizer/tokenizer.json": b'{"version": "1.0"}\n',
    "models/tuned/tokenizer/tokenizer_config.json": b'{"model_max_length": 128}\n',
    "models/tuned/tokenizer/special_tokens_map.json": b'{"pad_token": "[PAD]"}\n',
    "reports/ablation_table.json": b'{"status": "fixture"}\n',
    "reports/validation_logits.json": b'{"status": "fixture"}\n',
    "reports/validation_logits.json.gz": b"\x1f\x8bnot-a-real-gzip",
    "models/baseline/active_model.json": b'{"model_name": "baseline"}\n',
    "models/baseline/onnx/model_fp32.onnx": b"\x08fake-onnx-baseline" * 64,
    "models/tuned/active_model.json": b'{"model_name": "tuned"}\n',
    "models/tuned/onnx/model_fp32.onnx": b"\x08fake-onnx-tuned" * 64,
    "policy/routing_policy.baseline.json": b'{"model_version": "baseline"}\n',
    "policy/routing_policy.tuned.json": b'{"model_version": "tuned"}\n',
    "reports/eval_summary.json": b'{"status": "fixture"}\n',
    "configs/training_config.json": b'{"seed": 7}\n',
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

pytestmark = pytest.mark.skipif(
    BASH is None, reason="bash (Git Bash on Windows) is required for upload_artifacts.sh tests"
)


def _write_manifest(root: Path) -> None:
    """Write MANIFEST.sha256 for every regular file under root (sorted, no self-entry)."""
    files: dict[str, Path] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel != "MANIFEST.sha256":
            files[rel] = path
    lines = [
        f"{hashlib.sha256(files[rel].read_bytes()).hexdigest()}  {rel}"
        for rel in sorted(files)
    ]
    (root / "MANIFEST.sha256").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def _write_artifacts(root: Path, files: dict[str, bytes] | None = None) -> None:
    for rel, content in (FIXTURE_FILES if files is None else files).items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    _write_manifest(root)


def _tree(root: Path) -> dict[str, bytes]:
    if not root.is_dir():
        return {}
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture
def fake_modal(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "modal_state"
    root.mkdir()
    log = tmp_path / "modal_calls.jsonl"
    wrapper = tmp_path / "fake_modal_bin.sh"
    wrapper.write_text(
        "#!/usr/bin/env bash\n"
        f"exec {shlex.quote(Path(sys.executable).as_posix())} "
        f"{shlex.quote(FAKE_MODAL.as_posix())} \"$@\"\n",
        encoding="utf-8",
        newline="\n",
    )
    wrapper.chmod(0o755)
    return {"root": root, "log": log, "wrapper": wrapper}


def _env(fake: dict[str, Path], extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("VERIFY_ARTIFACTS", "FAKE_MODAL_UNAUTH", "BASH_ENV"):
        env.pop(key, None)
    env["PYTHON"] = Path(sys.executable).as_posix()
    env["MODAL_BIN"] = fake["wrapper"].as_posix()
    env["ARTIFACTS_VOLUME"] = VOLUME
    env["FAKE_MODAL_ROOT"] = str(fake["root"])
    env["FAKE_MODAL_LOG"] = str(fake["log"])
    if extra:
        env.update(extra)
    return env


def _run_upload(
    fake: dict[str, Path],
    artifacts_dir: Path,
    *args: str,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    assert BASH is not None
    return subprocess.run(
        [BASH, UPLOAD_SCRIPT.as_posix(), "--artifacts", artifacts_dir.as_posix(), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_env(fake, extra_env),
        check=False,
        timeout=120,
    )


def _calls(fake: dict[str, Path]) -> list[list[str]]:
    log = fake["log"]
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _puts(fake: dict[str, Path]) -> list[list[str]]:
    return [call for call in _calls(fake) if call[:2] == ["volume", "put"]]


def _volume_dir(fake: dict[str, Path]) -> Path:
    return fake["root"] / "volumes" / VOLUME


def test_help_lists_options_without_calling_modal(fake_modal: dict[str, Path]) -> None:
    assert BASH is not None
    result = subprocess.run(
        [BASH, UPLOAD_SCRIPT.as_posix(), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_env(fake_modal),
        check=False,
    )
    assert result.returncode == 0
    assert "Usage: upload_artifacts.sh" in result.stdout
    assert "--dry-run" in result.stdout
    assert "--force" in result.stdout
    assert _calls(fake_modal) == []


def test_fresh_upload_creates_expected_volume_layout(
    fake_modal: dict[str, Path], tmp_path: Path
) -> None:
    artifacts = tmp_path / "artifacts"
    _write_artifacts(artifacts)

    result = _run_upload(fake_modal, artifacts)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout
    assert "WARNING" not in result.stderr
    volume = _volume_dir(fake_modal)
    assert sorted(p.name for p in volume.iterdir()) == [
        "MANIFEST.sha256",
        "configs",
        "models",
        "policy",
        "reports",
    ]
    assert _tree(volume) == _tree(artifacts)
    assert (volume / "MANIFEST.sha256").read_bytes() == (artifacts / "MANIFEST.sha256").read_bytes()
    # The mounted /artifacts path must contain models/{baseline,tuned} at its root.
    assert sorted(p.name for p in (volume / "models").iterdir()) == ["baseline", "tuned"]

    calls = _calls(fake_modal)
    assert ["volume", "create", VOLUME] in calls
    puts = _puts(fake_modal)
    remotes = [call[-1] for call in puts]
    assert remotes[-1] == "MANIFEST.sha256"  # manifest uploaded last
    assert sorted(remotes[:-1]) == ["configs", "models", "policy", "reports"]
    assert all("--force" not in call for call in puts)
    assert all(call[3].endswith("/" + call[4]) for call in puts)
    assert ["volume", "ls", VOLUME, "--json"] in calls
    assert ["volume", "ls", VOLUME, "models", "--json"] in calls
    gets = [call for call in calls if call[:4] == ["volume", "get", VOLUME, "MANIFEST.sha256"]]
    assert len(gets) == 2  # before upload (idempotency) and after upload (round-trip)


def test_second_run_is_up_to_date_without_put(
    fake_modal: dict[str, Path], tmp_path: Path
) -> None:
    artifacts = tmp_path / "artifacts"
    _write_artifacts(artifacts)
    first = _run_upload(fake_modal, artifacts)
    assert first.returncode == 0, first.stdout + first.stderr
    before = _tree(_volume_dir(fake_modal))
    fake_modal["log"].unlink(missing_ok=True)

    second = _run_upload(fake_modal, artifacts)

    assert second.returncode == 0, second.stdout + second.stderr
    assert "up to date" in second.stdout
    calls = _calls(fake_modal)
    assert not [call for call in calls if call[:2] == ["volume", "put"]]
    assert not [call for call in calls if call[:2] == ["volume", "create"]]
    assert ["volume", "list", "--json"] in calls
    assert any(call[:4] == ["volume", "get", VOLUME, "MANIFEST.sha256"] for call in calls)
    assert _tree(_volume_dir(fake_modal)) == before


def test_differing_manifest_refused_without_force_and_replaced_with_force(
    fake_modal: dict[str, Path], tmp_path: Path
) -> None:
    artifacts = tmp_path / "artifacts"
    _write_artifacts(artifacts)
    assert _run_upload(fake_modal, artifacts).returncode == 0
    original = _tree(_volume_dir(fake_modal))

    (artifacts / "models/tuned/onnx/model_fp32.onnx").write_bytes(b"\x08new-tuned-onnx" * 64)
    _write_manifest(artifacts)
    fake_modal["log"].unlink(missing_ok=True)

    refused = _run_upload(fake_modal, artifacts)

    assert refused.returncode != 0
    assert "--force" in refused.stderr
    assert not _puts(fake_modal)
    assert not [call for call in _calls(fake_modal) if call[:2] == ["volume", "create"]]
    assert _tree(_volume_dir(fake_modal)) == original

    # A stale remote top-level entry: --force overwrites files but never deletes it.
    stale = _volume_dir(fake_modal) / "legacy_extra.txt"
    stale.write_bytes(b"stale\n")
    fake_modal["log"].unlink(missing_ok=True)

    forced = _run_upload(fake_modal, artifacts, "--force")

    assert forced.returncode == 0, forced.stdout + forced.stderr
    assert "WARNING" in forced.stderr
    assert "legacy_extra.txt" in forced.stderr
    puts = _puts(fake_modal)
    assert puts and all("--force" in call for call in puts)
    assert [call[-1] for call in puts][-1] == "MANIFEST.sha256"
    after = _tree(_volume_dir(fake_modal))
    assert {rel: data for rel, data in after.items() if rel != "legacy_extra.txt"} == _tree(artifacts)
    assert stale.exists()


def test_lfs_pointer_file_refused(fake_modal: dict[str, Path], tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    _write_artifacts(artifacts)
    pointer = (
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:" + b"0" * 64 + b"\nsize 123\n"
    )
    (artifacts / "models/tuned/onnx/model_fp32.onnx").write_bytes(pointer)
    _write_manifest(artifacts)

    result = _run_upload(fake_modal, artifacts)

    assert result.returncode != 0
    assert "Git LFS pointer" in result.stderr
    assert "models/tuned/onnx/model_fp32.onnx" in result.stderr
    assert all(call == ["--version"] for call in _calls(fake_modal))
    assert not _volume_dir(fake_modal).exists()


def test_verify_failure_refused_before_modal_mutation(
    fake_modal: dict[str, Path], tmp_path: Path
) -> None:
    artifacts = tmp_path / "artifacts"
    _write_artifacts(artifacts)
    (artifacts / "policy/routing_policy.tuned.json").write_bytes(b'{"tampered": true}\n')

    result = _run_upload(fake_modal, artifacts)

    assert result.returncode != 0
    assert "failed verification" in result.stderr
    assert "nothing uploaded" in result.stderr
    assert all(call == ["--version"] for call in _calls(fake_modal))
    assert not _volume_dir(fake_modal).exists()


def test_dry_run_makes_no_modal_calls_except_version(
    fake_modal: dict[str, Path], tmp_path: Path
) -> None:
    artifacts = tmp_path / "artifacts"
    _write_artifacts(artifacts)

    result = _run_upload(fake_modal, artifacts, "--dry-run")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "dry-run" in result.stdout
    assert "volume put" in result.stdout
    assert "MANIFEST.sha256" in result.stdout
    assert _calls(fake_modal) == [["--version"]]
    assert not _volume_dir(fake_modal).exists()

    forced = _run_upload(fake_modal, artifacts, "--dry-run", "--force")
    assert forced.returncode == 0, forced.stdout + forced.stderr
    assert "volume put --force" in forced.stdout
    assert _calls(fake_modal) == [["--version"], ["--version"]]


def test_missing_auth_refused(fake_modal: dict[str, Path], tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    _write_artifacts(artifacts)

    result = _run_upload(fake_modal, artifacts, extra_env={"FAKE_MODAL_UNAUTH": "1"})

    assert result.returncode != 0
    assert "profile check failed" in result.stderr
    assert "modal setup" in result.stderr
    calls = _calls(fake_modal)
    assert ["profile", "current"] in calls
    assert not [call for call in calls if call[:1] == ["volume"]]
    assert not _volume_dir(fake_modal).exists()


def test_missing_artifacts_dir_refused(fake_modal: dict[str, Path], tmp_path: Path) -> None:
    result = _run_upload(fake_modal, tmp_path / "no_such_artifacts")

    assert result.returncode != 0
    assert "artifacts directory not found" in result.stderr
    assert all(call == ["--version"] for call in _calls(fake_modal))
    assert not _volume_dir(fake_modal).exists()


def test_relative_artifacts_path_works_from_other_cwd(
    fake_modal: dict[str, Path], tmp_path: Path
) -> None:
    artifacts = tmp_path / "artifacts"
    _write_artifacts(artifacts)
    assert BASH is not None
    result = subprocess.run(
        [BASH, UPLOAD_SCRIPT.as_posix(), "--artifacts", "artifacts"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_env(fake_modal),
        check=False,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert _tree(_volume_dir(fake_modal)) == _tree(artifacts)
