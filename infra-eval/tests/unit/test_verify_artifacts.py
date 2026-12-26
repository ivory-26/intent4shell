"""Unit tests for infra-eval/deploy/verify_artifacts.py (Issue #20)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

DEPLOY_DIR = Path(__file__).resolve().parents[2] / "deploy"
VERIFY_SCRIPT = DEPLOY_DIR / "verify_artifacts.py"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from verify_artifacts import (  # noqa: E402
    ArtifactVerificationError,
    ManifestNotFoundError,
    verify,
)

FIXTURE_FILES: dict[str, bytes] = {
    "models/baseline/active_model.json": b'{"model_name": "baseline"}\n',
    "models/baseline/onnx/model_fp32.onnx": b"\x08fake-onnx-baseline" * 64,
    "models/baseline/tokenizer/tokenizer.json": b'{"version": "1.0"}\n',
    "models/baseline/tokenizer/tokenizer_config.json": b'{"model_max_length": 128}\n',
    "models/baseline/tokenizer/special_tokens_map.json": b'{"pad_token": "[PAD]"}\n',
    "models/tuned/active_model.json": b'{"model_name": "tuned"}\n',
    "models/tuned/onnx/model_fp32.onnx": b"\x08fake-onnx-tuned" * 64,
    "models/tuned/tokenizer/tokenizer.json": b'{"version": "1.0"}\n',
    "models/tuned/tokenizer/tokenizer_config.json": b'{"model_max_length": 128}\n',
    "models/tuned/tokenizer/special_tokens_map.json": b'{"pad_token": "[PAD]"}\n',
    "policy/routing_policy.baseline.json": b'{"model_version": "baseline"}\n',
    "policy/routing_policy.tuned.json": b'{"model_version": "tuned"}\n',
    "reports/ablation_table.json": b'{"status": "fixture"}\n',
    "reports/eval_summary.json": b'{"status": "fixture"}\n',
    "reports/validation_logits.json": b'{"status": "fixture"}\n',
    "reports/validation_logits.json.gz": b"\x1f\x8bnot-a-real-gzip",
    "configs/training_config.json": b'{"seed": 7}\n',
}
LAYOUT_TOKENIZER_AND_REPORT_FILES = [
    f"models/{role}/tokenizer/{name}"
    for role in ("baseline", "tuned")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
] + [
    "reports/ablation_table.json",
    "reports/validation_logits.json",
    "reports/validation_logits.json.gz",
]
LFS_POINTER = (
    b"version https://git-lfs.github.com/spec/v1\n"
    b"oid sha256:" + b"0" * 64 + b"\nsize 12345\n"
)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_lines(files: dict[str, bytes] | None = None) -> list[str]:
    data = FIXTURE_FILES if files is None else files
    return [f"{sha256_hex(content)}  {rel}" for rel, content in sorted(data.items())]


def write_manifest_text(root: Path, text: str, name: str = "MANIFEST.sha256") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def make_artifacts(root: Path, files: dict[str, bytes] | None = None) -> Path:
    data = FIXTURE_FILES if files is None else files
    for rel, content in data.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return write_manifest_text(root, "\n".join(manifest_lines(data)) + "\n")


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def try_symlink(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError) as exc:  # pragma: no cover - platform dependent
        pytest.skip(f"symlinks unavailable on this platform: {exc}")


def test_verify_ok_returns_verified_paths(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    expected = sorted(FIXTURE_FILES)

    assert verify(root, layout=True, strict=True) == expected

    result = run_cli("--root", str(root), "--layout", "--strict")
    assert result.returncode == 0
    assert result.stdout.strip() == f"verify_artifacts: OK ({len(expected)} files)"
    assert result.stderr == ""


def test_blank_lines_ignored_and_explicit_manifest(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    custom = tmp_path / "custom.sha256"
    custom.write_bytes(("\n\n" + "\n".join(manifest_lines()) + "\n\n").encode("utf-8"))

    assert verify(root, custom) == sorted(FIXTURE_FILES)
    result = run_cli("--root", str(root), "--manifest", str(custom))
    assert result.returncode == 0
    assert f"OK ({len(FIXTURE_FILES)} files)" in result.stdout


def test_quiet_suppresses_success_output(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    result = run_cli("--root", str(root), "--quiet")
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def test_tampered_hash_fails(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    (root / "models/tuned/onnx/model_fp32.onnx").write_bytes(b"tampered")

    with pytest.raises(ArtifactVerificationError, match="SHA-256 mismatch"):
        verify(root)

    result = run_cli("--root", str(root))
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.startswith("verify_artifacts: FAIL: ")
    assert "SHA-256 mismatch" in result.stderr


def test_missing_listed_file_fails(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    (root / "reports/eval_summary.json").unlink()

    with pytest.raises(ArtifactVerificationError, match="Missing required artifact file"):
        verify(root)

    result = run_cli("--root", str(root))
    assert result.returncode == 1
    assert "Missing required artifact file" in result.stderr


def test_large_file_is_hashed_in_chunks(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    big = bytes(range(256)) * 5000  # ~1.28 MiB, spans multiple read chunks
    files = {"reports/big.bin": big}
    make_artifacts(root, files)
    assert verify(root) == ["reports/big.bin"]

    (root / "reports/big.bin").write_bytes(big[:-1] + bytes([big[-1] ^ 0xFF]))
    with pytest.raises(ArtifactVerificationError, match="SHA-256 mismatch"):
        verify(root)


def test_traversal_and_unsafe_manifest_paths_rejected(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    unsafe_paths = [
        "../outside.txt",
        "models/../../outside.txt",
        "/absolute/path.txt",
        "models\\baseline\\active_model.json",
        "models//active_model.json",
        "models/./active_model.json",
        "C:/Windows/system.ini",
        "models/baseline/active_model.json:stream",
        " models/leading-space.json",
    ]
    for rel in unsafe_paths:
        write_manifest_text(root, f"{'0' * 64}  {rel}\n")
        with pytest.raises(ArtifactVerificationError):
            verify(root)
        result = run_cli("--root", str(root))
        assert result.returncode == 1, rel
        assert result.stderr.startswith("verify_artifacts: FAIL: ")


@pytest.mark.parametrize(
    "line",
    [
        "abc  reports/eval_summary.json",
        "A" * 64 + "  reports/eval_summary.json",
        "z" * 64 + "  reports/eval_summary.json",
        "0" * 64 + " reports/eval_summary.json",
        "0" * 64 + "\treports/eval_summary.json",
        "0" * 64,
        "0" * 64 + "   reports/eval_summary.json",
    ],
)
def test_malformed_manifest_lines_rejected(tmp_path: Path, line: str) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    write_manifest_text(root, line + "\n")
    with pytest.raises(ArtifactVerificationError):
        verify(root)


def test_self_entry_rejected(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    for name in ("MANIFEST.sha256", "MANIFEST.prefreeze.sha256"):
        write_manifest_text(root, f"{'0' * 64}  {name}\n")
        with pytest.raises(ArtifactVerificationError, match="self-entry"):
            verify(root)


def test_duplicate_entry_rejected(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    line = manifest_lines()[0]
    write_manifest_text(root, f"{line}\n{line}\n")
    with pytest.raises(ArtifactVerificationError, match="Duplicate"):
        verify(root)


def test_unsorted_manifest_rejected(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    write_manifest_text(root, "\n".join(reversed(manifest_lines())) + "\n")
    with pytest.raises(ArtifactVerificationError, match="sorted"):
        verify(root)


def test_empty_manifest_rejected(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    write_manifest_text(root, "\n   \n\n")
    with pytest.raises(ArtifactVerificationError, match="empty"):
        verify(root)
    result = run_cli("--root", str(root))
    assert result.returncode == 1
    assert "empty" in result.stderr


def test_lfs_pointer_rejected(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    files = dict(FIXTURE_FILES)
    files["models/tuned/onnx/model_fp32.onnx"] = LFS_POINTER
    make_artifacts(root, files)

    with pytest.raises(ArtifactVerificationError, match="Git LFS pointer"):
        verify(root)

    result = run_cli("--root", str(root))
    assert result.returncode == 1
    assert "Git LFS pointer" in result.stderr


@pytest.mark.parametrize(
    "excluded_rel",
    [
        "models/baseline/pytorch_ref/weights.pt",
        "reports/__pycache__/mod.pyc",
        "reports/.hidden",
        "reports/_synth_probe.json",
    ],
)
def test_excluded_manifest_entry_rejected(tmp_path: Path, excluded_rel: str) -> None:
    root = tmp_path / "artifacts"
    explicit = {excluded_rel: b"local-only"}
    make_artifacts(root, {**FIXTURE_FILES, **explicit})
    with pytest.raises(ArtifactVerificationError, match="Excluded local-only"):
        verify(root)


def test_strict_extra_file_fails(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    assert verify(root, strict=True) == sorted(FIXTURE_FILES)
    (root / "reports/extra.json").write_bytes(b"{}")

    assert verify(root) == sorted(FIXTURE_FILES)
    with pytest.raises(ArtifactVerificationError, match="Strict: file\\(s\\) not in manifest"):
        verify(root, strict=True)

    result = run_cli("--root", str(root), "--strict")
    assert result.returncode == 1
    assert "reports/extra.json" in result.stderr
    assert run_cli("--root", str(root)).returncode == 0


def test_strict_ignores_excluded_local_files(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    ignored = [
        ".hidden_file",
        ".hidden_dir/data.txt",
        "reports/__pycache__/mod.pyc",
        "models/baseline/pytorch_ref/weights.pt",
        "reports/_synth_probe.json",
        "MANIFEST.prefreeze.sha256",
    ]
    for rel in ignored:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"local-only")

    assert verify(root, layout=True, strict=True) == sorted(FIXTURE_FILES)


def test_layout_requires_manifest_entries(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    rel = "policy/routing_policy.tuned.json"
    lines = [line for line in manifest_lines() if not line.endswith(f"  {rel}")]
    write_manifest_text(root, "\n".join(lines) + "\n")

    assert rel not in verify(root)
    with pytest.raises(ArtifactVerificationError, match=rel.replace(".", "\\.")):
        verify(root, layout=True)

    result = run_cli("--root", str(root), "--layout")
    assert result.returncode == 1
    assert "Layout requires manifest entry" in result.stderr


@pytest.mark.parametrize("rel", LAYOUT_TOKENIZER_AND_REPORT_FILES)
def test_layout_requires_tokenizer_files_and_reports(tmp_path: Path, rel: str) -> None:
    root = tmp_path / "artifacts"
    files = {path: data for path, data in FIXTURE_FILES.items() if path != rel}
    make_artifacts(root, files)

    assert verify(root) == sorted(files)
    with pytest.raises(ArtifactVerificationError, match="Layout requires manifest entry"):
        verify(root, layout=True)

    result = run_cli("--root", str(root), "--layout")
    assert result.returncode == 1
    assert f"Layout requires manifest entry: {rel}" in result.stderr


def test_layout_base_release_does_not_require_eval_summary(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    files = {p: d for p, d in FIXTURE_FILES.items() if p != "reports/eval_summary.json"}
    make_artifacts(root, files)
    assert "reports/eval_summary.json" not in verify(root, layout=True, strict=True)
    with pytest.raises(ArtifactVerificationError, match="reports/eval_summary.json"):
        verify(root, layout=True, require_postfreeze=True)
    result = run_cli("--root", str(root), "--layout", "--require-postfreeze")
    assert result.returncode == 1
    assert "Layout requires manifest entry: reports/eval_summary.json" in result.stderr


def test_require_postfreeze_passes_with_eval_summary_and_needs_layout(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    assert "reports/eval_summary.json" in verify(root, layout=True, require_postfreeze=True)
    with pytest.raises(ArtifactVerificationError, match="needs --layout"):
        verify(root, require_postfreeze=True)


def test_layout_requires_directories(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    files = {rel: data for rel, data in FIXTURE_FILES.items() if not rel.startswith("policy/")}
    make_artifacts(root, files)

    assert verify(root) == sorted(files)
    with pytest.raises(ArtifactVerificationError, match="Layout requires directory: policy/"):
        verify(root, layout=True)

    result = run_cli("--root", str(root), "--layout")
    assert result.returncode == 1
    assert "Layout requires directory: policy/" in result.stderr


@pytest.mark.parametrize("via_manifest_flag", [False, True])
def test_missing_manifest_exit_2(tmp_path: Path, via_manifest_flag: bool) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    (root / "MANIFEST.sha256").unlink()

    with pytest.raises(ManifestNotFoundError):
        verify(root)

    args = ["--root", str(root)]
    if via_manifest_flag:
        args += ["--manifest", str(tmp_path / "missing.sha256")]
    result = run_cli(*args)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.startswith("verify_artifacts: FAIL: ")


def test_missing_root_with_missing_default_manifest_exits_2(tmp_path: Path) -> None:
    result = run_cli("--root", str(tmp_path / "does-not-exist"))
    assert result.returncode == 2
    assert "Manifest not found" in result.stderr


def test_missing_root_with_explicit_manifest_fails_verification(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    explicit = tmp_path / "custom.sha256"
    explicit.write_bytes((root / "MANIFEST.sha256").read_bytes())

    result = run_cli(
        "--root",
        str(tmp_path / "does-not-exist"),
        "--manifest",
        str(explicit),
    )
    assert result.returncode == 1
    assert "Artifact root is not a directory" in result.stderr


def test_usage_error_exit_2() -> None:
    result = run_cli("--bogus")
    assert result.returncode == 2


def test_manifest_symlink_component_rejected(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    outside = tmp_path / "outside.json"
    outside.write_bytes(FIXTURE_FILES["reports/eval_summary.json"])
    target = root / "reports/eval_summary.json"
    target.unlink()
    try_symlink(target, outside)

    with pytest.raises(ArtifactVerificationError, match="Symlink component"):
        verify(root)


def test_strict_rejects_unexpected_symlink(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifacts(root)
    outside = tmp_path / "outside.txt"
    outside.write_text("external", encoding="utf-8")
    try_symlink(root / "reports/link.txt", outside)

    verify(root)
    with pytest.raises(ArtifactVerificationError, match="symlink"):
        verify(root, strict=True)
