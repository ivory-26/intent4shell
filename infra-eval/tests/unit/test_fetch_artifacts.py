"""Unit tests for infra-eval/deploy/{package,fetch}_artifacts.sh (Issue #20)."""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
DEPLOY_DIR = REPO_ROOT / "infra-eval" / "deploy"
FETCH_SCRIPT = DEPLOY_DIR / "fetch_artifacts.sh"
PACKAGE_SCRIPT = DEPLOY_DIR / "package_artifacts.sh"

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
EXPECTED_FILE_COUNT = len(FIXTURE_FILES)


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


def _bash_has_tools() -> bool:
    if BASH is None:
        return False
    probe = subprocess.run(
        [BASH, "-c", "command -v curl >/dev/null 2>&1 && command -v tar >/dev/null 2>&1"],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


pytestmark = pytest.mark.skipif(
    BASH is None or not _bash_has_tools(),
    reason="bash with curl and tar is required for fetch_artifacts.sh tests",
)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_bytes(files: dict[str, bytes] | None = None) -> bytes:
    data = FIXTURE_FILES if files is None else files
    lines = [f"{sha256_hex(content)}  {rel}" for rel, content in sorted(data.items())]
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_fixture_artifacts(root: Path) -> None:
    for rel, content in FIXTURE_FILES.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (root / "MANIFEST.sha256").write_bytes(manifest_bytes())


def script_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "ARTIFACTS_BASE_URL",
        "ARTIFACTS_TAG",
        "ARTIFACTS_ASSET",
        "ARTIFACTS_REPO",
        "ARTIFACTS_DIR",
        "OUT",
    ):
        env.pop(key, None)
    env["PYTHON"] = Path(sys.executable).as_posix()
    if extra:
        env.update(extra)
    return env


def run_bash(
    script: Path,
    *args: str,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    assert BASH is not None
    return subprocess.run(
        [BASH, script.as_posix(), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=script_env(env_extra),
        check=False,
    )


def run_package(artifacts_dir: Path, out_dir: Path) -> subprocess.CompletedProcess[str]:
    return run_bash(
        PACKAGE_SCRIPT,
        "--out",
        out_dir.as_posix(),
        env_extra={"ARTIFACTS_DIR": artifacts_dir.as_posix()},
    )


def make_release(tmp_path: Path, name: str = "release") -> Path:
    artifacts_dir = tmp_path / f"{name}_artifacts"
    write_fixture_artifacts(artifacts_dir)
    release_dir = tmp_path / name
    result = run_package(artifacts_dir, release_dir)
    assert result.returncode == 0, result.stdout + result.stderr
    return release_dir


def run_fetch(
    base_url: str,
    *args: str,
) -> subprocess.CompletedProcess[str]:
    return run_bash(FETCH_SCRIPT, *args, env_extra={"ARTIFACTS_BASE_URL": base_url})


def to_host_path(bash_path: str) -> Path:
    """Convert a path printed by Git Bash (e.g. /tmp/...) into a host Path."""
    if sys.platform != "win32":
        return Path(bash_path)
    assert BASH is not None
    converted = subprocess.run(
        [BASH, "-c", 'cygpath -w "$1"', "_", bash_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return Path(converted.stdout.strip())


def assert_dest_matches_fixture(dest: Path) -> None:
    for rel, content in FIXTURE_FILES.items():
        assert (dest / rel).read_bytes() == content, rel
    assert (dest / "MANIFEST.sha256").read_bytes() == manifest_bytes()


def assert_no_staging_leftovers(directory: Path) -> None:
    leftovers = [p.name for p in directory.glob("*.staging.*")]
    assert leftovers == []


def _tar_add(tf: tarfile.TarFile, name: str, data: bytes = b"") -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    info.mode = 0o644
    tf.addfile(info, io.BytesIO(data))


def write_tar_gz(path: Path, files: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            _tar_add(tf, name, data)


def make_tar_release(tmp_path: Path, name: str, tar_files: dict[str, bytes]) -> Path:
    release = tmp_path / name
    release.mkdir(parents=True, exist_ok=True)
    (release / "MANIFEST.sha256").write_bytes(manifest_bytes())
    write_tar_gz(release / "artifacts.tar.gz", tar_files)
    return release


def test_package_artifacts_builds_release_bundle(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    write_fixture_artifacts(artifacts_dir)
    local_only = artifacts_dir / "reports" / "_synth_local.json"
    local_only.write_bytes(b"local scratch")
    (artifacts_dir / "models/baseline/pytorch_ref").mkdir()
    (artifacts_dir / "models/baseline/pytorch_ref/weights.pt").write_bytes(b"torch")

    release_dir = tmp_path / "release"
    result = run_package(artifacts_dir, release_dir)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "verify_artifacts: OK (17 files)" in result.stdout
    assert "gh release create" in result.stdout
    assert "gh release upload" in result.stdout
    archive = release_dir / "artifacts.tar.gz"
    assert archive.is_file()
    assert (release_dir / "MANIFEST.sha256").read_bytes() == manifest_bytes()

    with tarfile.open(archive, "r:gz") as tf:
        names = tf.getnames()
    assert names == sorted([*FIXTURE_FILES, "MANIFEST.sha256"])
    assert all(not name.startswith("/") and ".." not in name.split("/") for name in names)
    assert all(not name.startswith("artifacts/") for name in names)


def test_package_artifacts_refuses_unverified_tree(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    write_fixture_artifacts(artifacts_dir)
    (artifacts_dir / "policy/routing_policy.tuned.json").unlink()
    release_dir = tmp_path / "release"

    result = run_package(artifacts_dir, release_dir)

    assert result.returncode != 0
    assert "package_artifacts: FAIL:" in result.stderr
    assert not (release_dir / "artifacts.tar.gz").exists()


def test_fetch_fresh_then_idempotent(tmp_path: Path) -> None:
    release_dir = make_release(tmp_path)
    base_url = release_dir.resolve().as_uri()
    dest = tmp_path / "artifacts"

    first = run_fetch(base_url, "--dest", dest.as_posix())
    assert first.returncode == 0, first.stdout + first.stderr
    assert "tag=v1.0-freeze" in first.stdout
    assert "asset=artifacts.tar.gz" in first.stdout
    assert f"files={EXPECTED_FILE_COUNT}" in first.stdout
    assert_dest_matches_fixture(dest)
    assert_no_staging_leftovers(tmp_path)

    marker = dest / "reports/eval_summary.json"
    before_stat = marker.stat()
    second = run_fetch(base_url, "--dest", dest.as_posix())
    assert second.returncode == 0, second.stdout + second.stderr
    assert "up-to-date" in second.stdout
    assert "tag=v1.0-freeze" in second.stdout
    assert f"files={EXPECTED_FILE_COUNT}" in second.stdout
    after_stat = marker.stat()
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
    assert after_stat.st_ino == before_stat.st_ino
    assert_no_staging_leftovers(tmp_path)


def test_fetch_keep_archive_preserves_download(tmp_path: Path) -> None:
    release_dir = make_release(tmp_path)
    dest = tmp_path / "artifacts"

    result = run_fetch(
        release_dir.resolve().as_uri(),
        "--dest",
        dest.as_posix(),
        "--keep-archive",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    kept_lines = [line for line in result.stdout.splitlines() if "kept downloaded files in " in line]
    assert len(kept_lines) == 1, result.stdout
    kept_dir = to_host_path(kept_lines[0].split("kept downloaded files in ", 1)[1].strip())
    try:
        assert (kept_dir / "artifacts.tar.gz").is_file()
        assert (kept_dir / "MANIFEST.sha256").read_bytes() == manifest_bytes()
    finally:
        shutil.rmtree(kept_dir, ignore_errors=True)


def test_fetch_tampered_artifact_fails_and_leaves_dest_untouched(tmp_path: Path) -> None:
    tampered_files = dict(FIXTURE_FILES)
    tampered_files["reports/eval_summary.json"] = b'{"status": "tampered"}\n'
    release_dir = make_tar_release(
        tmp_path,
        "tampered",
        {**tampered_files, "MANIFEST.sha256": manifest_bytes()},
    )
    base_url = release_dir.resolve().as_uri()

    dest = tmp_path / "fresh_dest"
    result = run_fetch(base_url, "--dest", dest.as_posix())
    assert result.returncode != 0
    assert "FAIL" in result.stderr
    assert not dest.exists()
    assert_no_staging_leftovers(tmp_path)

    existing = tmp_path / "existing_dest"
    existing.mkdir()
    (existing / "old.txt").write_text("keep me", encoding="utf-8")
    result2 = run_fetch(base_url, "--dest", existing.as_posix())
    assert result2.returncode != 0
    assert (existing / "old.txt").read_text(encoding="utf-8") == "keep me"
    assert list(tmp_path.glob("existing_dest.bak.*")) == []
    assert_no_staging_leftovers(tmp_path)


def test_fetch_rejects_tampered_manifest_inside_archive(tmp_path: Path) -> None:
    release_dir = tmp_path / "mismatch"
    release_dir.mkdir()
    (release_dir / "MANIFEST.sha256").write_bytes(manifest_bytes())
    write_tar_gz(
        release_dir / "artifacts.tar.gz",
        {**FIXTURE_FILES, "MANIFEST.sha256": manifest_bytes() + b"\n"},
    )
    dest = tmp_path / "dest"

    result = run_fetch(release_dir.resolve().as_uri(), "--dest", dest.as_posix())

    assert result.returncode != 0
    assert "does not match the downloaded MANIFEST.sha256" in result.stderr
    assert not dest.exists()
    assert_no_staging_leftovers(tmp_path)


def _evil_member(kind: str) -> tarfile.TarInfo:
    if kind == "parent":
        return tarfile.TarInfo(name="../evil.txt")
    if kind == "nested_parent":
        return tarfile.TarInfo(name="models/../../evil.txt")
    if kind == "absolute":
        return tarfile.TarInfo(name="/tmp/evil.txt")
    if kind == "backslash":
        return tarfile.TarInfo(name="models\\evil.txt")
    if kind == "top_level":
        return tarfile.TarInfo(name="evil.txt")
    if kind == "symlink":
        info = tarfile.TarInfo(name="models/baseline/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        return info
    if kind == "hardlink":
        info = tarfile.TarInfo(name="models/baseline/hard")
        info.type = tarfile.LNKTYPE
        info.linkname = "reports/eval_summary.json"
        return info
    if kind == "device":
        info = tarfile.TarInfo(name="models/baseline/fifo")
        info.type = tarfile.FIFOTYPE
        return info
    raise AssertionError(f"unknown kind: {kind}")


@pytest.mark.parametrize(
    "kind",
    ["parent", "nested_parent", "absolute", "backslash", "top_level", "symlink", "hardlink", "device"],
)
def test_fetch_rejects_malicious_archive_members(tmp_path: Path, kind: str) -> None:
    release_dir = tmp_path / f"evil_{kind}"
    release_dir.mkdir()
    (release_dir / "MANIFEST.sha256").write_bytes(manifest_bytes())
    evil = _evil_member(kind)
    with tarfile.open(release_dir / "artifacts.tar.gz", "w:gz") as tf:
        for name, data in {**FIXTURE_FILES, "MANIFEST.sha256": manifest_bytes()}.items():
            _tar_add(tf, name, data)
        if evil.isreg():
            payload = b"evil"
            evil.size = len(payload)
            evil.mode = 0o644
            tf.addfile(evil, io.BytesIO(payload))
        else:
            tf.addfile(evil)

    dest = tmp_path / f"dest_{kind}"
    result = run_fetch(release_dir.resolve().as_uri(), "--dest", dest.as_posix())

    assert result.returncode != 0, result.stdout + result.stderr
    assert "unsafe archive" in result.stderr
    assert "nothing extracted" in result.stderr
    assert not dest.exists()
    assert not (tmp_path / "evil.txt").exists()
    assert_no_staging_leftovers(tmp_path)


def test_fetch_refuses_differing_dest_without_force_and_backs_up_with_force(tmp_path: Path) -> None:
    release_dir = make_release(tmp_path)
    base_url = release_dir.resolve().as_uri()
    dest = tmp_path / "artifacts"
    dest.mkdir()
    (dest / "old.txt").write_text("previous artifacts", encoding="utf-8")

    refused = run_fetch(base_url, "--dest", dest.as_posix())
    assert refused.returncode != 0
    assert "destination exists and differs" in refused.stderr
    assert "--force" in refused.stderr
    assert (dest / "old.txt").read_text(encoding="utf-8") == "previous artifacts"
    assert list(tmp_path.glob("artifacts.bak.*")) == []
    assert_no_staging_leftovers(tmp_path)

    forced = run_fetch(base_url, "--dest", dest.as_posix(), "--force")
    assert forced.returncode == 0, forced.stdout + forced.stderr
    assert "previous destination moved to" in forced.stdout
    assert_dest_matches_fixture(dest)
    assert not (dest / "old.txt").exists()
    backups = sorted(tmp_path.glob("artifacts.bak.*"))
    assert len(backups) == 1
    assert (backups[0] / "old.txt").read_text(encoding="utf-8") == "previous artifacts"
    assert_no_staging_leftovers(tmp_path)


def test_fetch_replaces_empty_dest_without_backup(tmp_path: Path) -> None:
    release_dir = make_release(tmp_path)
    dest = tmp_path / "artifacts"
    dest.mkdir()

    result = run_fetch(release_dir.resolve().as_uri(), "--dest", dest.as_posix())

    assert result.returncode == 0, result.stdout + result.stderr
    assert_dest_matches_fixture(dest)
    assert list(tmp_path.glob("artifacts.bak.*")) == []
    assert_no_staging_leftovers(tmp_path)


def test_fetch_missing_release_fails_clearly(tmp_path: Path) -> None:
    base_url = (tmp_path / "no_such_release").resolve().as_uri()
    dest = tmp_path / "artifacts"

    result = run_fetch(base_url, "--dest", dest.as_posix())

    assert result.returncode != 0
    assert "fetch_artifacts: FAIL: failed to download MANIFEST.sha256" in result.stderr
    assert "hint:" in result.stderr
    assert not dest.exists()


def test_fetch_usage_errors_and_help(tmp_path: Path) -> None:
    unused_url = (tmp_path / "unused").as_uri()

    bogus = run_fetch(unused_url, "--bogus")
    assert bogus.returncode == 2
    assert "unknown argument: --bogus" in bogus.stderr

    missing_value = run_fetch(unused_url, "--dest")
    assert missing_value.returncode == 2
    assert "--dest requires a value" in missing_value.stderr

    help_result = run_fetch(unused_url, "--help")
    assert help_result.returncode == 0
    assert "Usage: fetch_artifacts.sh" in help_result.stdout
