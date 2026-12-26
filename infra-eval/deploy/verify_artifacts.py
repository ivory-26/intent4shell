#!/usr/bin/env python3
"""Verify an artifacts tree against its root ``MANIFEST.sha256`` (Issue #20).

Stdlib-only, independent copy of the root-manifest rules in ``ml/src/bundle_manifest.py``
(no import from ``ml/``): normalized relative POSIX paths, canonical sorted order, raw-byte
SHA-256 in chunks, no self-entry, no symlinks/traversal/duplicates/excluded local-only files,
Git LFS pointer rejection, and optional layout / strict-completeness checks.

Importable interface::

    verify(root, manifest=None, *, layout=False, strict=False, require_postfreeze=False)

CLI: ``python infra-eval/deploy/verify_artifacts.py [--root DIR] [--manifest PATH]
[--layout] [--strict] [--require-postfreeze] [--quiet]``. Exit codes: 0 ok, 1 verification failure,
2 usage error or missing manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "artifacts"

MANIFEST_NAMES = frozenset({"MANIFEST.sha256", "MANIFEST.prefreeze.sha256"})
EXCLUDED_DIR_NAMES = frozenset({"pytorch_ref", "__pycache__"})
LAYOUT_DIRS = ("models", "policy", "reports")
LAYOUT_MODELS = ("baseline", "tuned")
# Copied (not imported) from ml/src/export_guards.py REQUIRED_TOKENIZER_FILES and
# backend/app/inference.py TOKENIZER_FILES; the backend loads models/<role>/tokenizer/<file>.
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
# Reports required in the base v1.0-freeze release (#25 decision, issue comment
# 8085973026). Derived from ml/src/bundle_manifest.py POSTFREEZE_REQUIRED_REPORTS minus
# eval_summary.json: that report (like k6_summary.json) only exists after the tag and
# ships in the reports-addendum asset, so it is required only with --require-postfreeze.
REQUIRED_REPORTS = (
    "reports/ablation_table.json",
    "reports/validation_logits.json",
    "reports/validation_logits.json.gz",
)
POSTFREEZE_REPORTS = ("reports/eval_summary.json",)
LAYOUT_FILES = (
    *(
        rel
        for role in LAYOUT_MODELS
        for rel in (
            f"models/{role}/active_model.json",
            f"models/{role}/onnx/model_fp32.onnx",
            *(f"models/{role}/tokenizer/{name}" for name in TOKENIZER_FILES),
            f"policy/routing_policy.{role}.json",
        )
    ),
    *REQUIRED_REPORTS,
)
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 20


class ArtifactVerificationError(ValueError):
    """Raised when the manifest, artifact files, layout, or strict inventory fail verification."""


class ManifestNotFoundError(ArtifactVerificationError):
    """Raised when the manifest file does not exist (CLI exit code 2)."""


def _is_excluded_rel(rel: str) -> bool:
    """Exclude local-only pytorch_ref, caches, scratch (_synth*), and hidden entries at any depth."""
    parts = rel.split("/")
    return any(
        p in EXCLUDED_DIR_NAMES or p.startswith(".") or p.startswith("_synth") for p in parts
    )


def _validate_rel(rel: str) -> None:
    if not rel or "\\" in rel or rel.startswith("/"):
        raise ArtifactVerificationError(f"Unsafe manifest path: {rel!r}")
    if rel != rel.strip():
        raise ArtifactVerificationError(f"Leading/trailing whitespace in manifest path: {rel!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in rel):
        raise ArtifactVerificationError(f"Control character in manifest path: {rel!r}")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ArtifactVerificationError(f"Unsafe manifest path component: {rel!r}")
    if any(":" in p for p in parts):
        raise ArtifactVerificationError(f"Drive letter or colon rejected in manifest path: {rel!r}")


def _safe_rel_file(root: Path, rel: str) -> Path:
    """Resolve a manifest path under a resolved root, rejecting symlinks and escapes."""
    _validate_rel(rel)
    cur = root
    for part in rel.split("/"):
        cur = cur / part
        if cur.is_symlink():
            raise ArtifactVerificationError(f"Symlink component rejected in manifest: {rel!r}")
    if root not in cur.resolve().parents:
        raise ArtifactVerificationError(f"Path escapes artifact root: {rel!r}")
    if not cur.is_file():
        raise ArtifactVerificationError(f"Missing required artifact file: {rel!r}")
    return cur


def _hash_and_head(path: Path) -> tuple[str, bytes]:
    """Return (sha256 hex, first bytes up to the LFS prefix length) for raw file bytes."""
    digest = hashlib.sha256()
    head = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            if len(head) < len(LFS_POINTER_PREFIX):
                head += chunk[: len(LFS_POINTER_PREFIX) - len(head)]
            digest.update(chunk)
    return digest.hexdigest(), head


def _parse_manifest(manifest_path: Path) -> list[tuple[str, str]]:
    if manifest_path.is_symlink():
        raise ArtifactVerificationError(f"Manifest must not be a symlink: {manifest_path}")
    if not manifest_path.exists():
        raise ManifestNotFoundError(f"Manifest not found: {manifest_path}")
    if not manifest_path.is_file():
        raise ArtifactVerificationError(f"Manifest is not a regular file: {manifest_path}")
    try:
        text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ArtifactVerificationError(f"Cannot read manifest {manifest_path}: {exc}") from exc

    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ArtifactVerificationError(f"Malformed manifest line {lineno}: {line!r}")
        exp_sha, rel = parts
        if not _HEX64.fullmatch(exp_sha):
            raise ArtifactVerificationError(
                f"Manifest line {lineno}: expected 64-char lowercase hex sha256, got {exp_sha!r}"
            )
        if rel in MANIFEST_NAMES:
            raise ArtifactVerificationError("Manifest must not contain a self-entry.")
        _validate_rel(rel)
        if _is_excluded_rel(rel):
            raise ArtifactVerificationError(
                f"Excluded local-only file must not appear in manifest: {rel!r}"
            )
        if rel in seen:
            raise ArtifactVerificationError(f"Duplicate manifest entry: {rel!r}")
        seen.add(rel)
        entries.append((exp_sha, rel))

    if not entries:
        raise ArtifactVerificationError(f"Manifest is empty: {manifest_path}")
    rels = [rel for _, rel in entries]
    if rels != sorted(rels):
        raise ArtifactVerificationError("Manifest entries are not canonically sorted.")
    return entries


def _check_layout(root: Path, verified: list[str], *, require_postfreeze: bool = False) -> None:
    for name in LAYOUT_DIRS:
        directory = root / name
        if directory.is_symlink() or not directory.is_dir():
            raise ArtifactVerificationError(f"Layout requires directory: {name}/")
    verified_set = set(verified)
    required = (*LAYOUT_FILES, *POSTFREEZE_REPORTS) if require_postfreeze else LAYOUT_FILES
    for rel in required:
        if rel not in verified_set:
            raise ArtifactVerificationError(f"Layout requires manifest entry: {rel}")
        _safe_rel_file(root, rel)


def _walk_error(exc: OSError) -> None:
    raise ArtifactVerificationError(f"Cannot scan artifact root: {exc}")


def _check_strict(root: Path, verified: list[str]) -> None:
    verified_set = set(verified)
    extras: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_walk_error):
        base = Path(dirpath)
        rel_dir = "" if base == root else base.relative_to(root).as_posix()
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            rel = f"{rel_dir}/{dirname}" if rel_dir else dirname
            if _is_excluded_rel(rel):
                continue
            if (base / dirname).is_symlink():
                raise ArtifactVerificationError(
                    f"Strict: unexpected symlink directory under artifact root: {rel!r}"
                )
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs
        for filename in sorted(filenames):
            rel = f"{rel_dir}/{filename}" if rel_dir else filename
            if rel in MANIFEST_NAMES or _is_excluded_rel(rel):
                continue
            if (base / filename).is_symlink():
                raise ArtifactVerificationError(
                    f"Strict: unexpected symlink under artifact root: {rel!r}"
                )
            if rel not in verified_set:
                extras.append(rel)
    if extras:
        shown = ", ".join(extras[:10]) + (" ..." if len(extras) > 10 else "")
        raise ArtifactVerificationError(f"Strict: file(s) not in manifest: {shown}")


def verify(
    root: Path,
    manifest: Path | None = None,
    *,
    layout: bool = False,
    strict: bool = False,
    require_postfreeze: bool = False,
) -> list[str]:
    """Verify ``root`` against ``manifest`` and return verified relative POSIX paths.

    Args:
        root: artifact root directory (manifest paths are relative to it).
        manifest: manifest path; defaults to ``<root>/MANIFEST.sha256``.
        layout: also require the documented deployable layout and its manifest entries.
        strict: also fail on any regular file under root not listed in the manifest.
        require_postfreeze: with ``layout``, also require the post-tag reports
            (``reports/eval_summary.json``) that ship in the reports addendum.

    Raises:
        ManifestNotFoundError: the manifest does not exist.
        ArtifactVerificationError: any verification rule failed.
    """
    root_path = Path(root)
    manifest_path = Path(manifest) if manifest is not None else root_path / "MANIFEST.sha256"
    entries = _parse_manifest(manifest_path)
    if not root_path.is_dir():
        raise ArtifactVerificationError(f"Artifact root is not a directory: {root_path}")
    root_resolved = root_path.resolve()
    verified: list[str] = []
    for exp_sha, rel in entries:
        file_path = _safe_rel_file(root_resolved, rel)
        got_sha, head = _hash_and_head(file_path)
        if head.startswith(LFS_POINTER_PREFIX):
            raise ArtifactVerificationError(
                f"Git LFS pointer rejected (not real artifact content): {rel!r}"
            )
        if got_sha != exp_sha:
            raise ArtifactVerificationError(
                f"SHA-256 mismatch for {rel}: expected {exp_sha}, got {got_sha}"
            )
        verified.append(rel)

    if require_postfreeze and not layout:
        raise ArtifactVerificationError("--require-postfreeze needs --layout")
    if layout:
        _check_layout(root_resolved, verified, require_postfreeze=require_postfreeze)
    if strict:
        _check_strict(root_resolved, verified)
    return verified


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_artifacts.py",
        description="Verify artifacts against MANIFEST.sha256.",
    )
    parser.add_argument(
        "--root",
        default=str(DEFAULT_ROOT),
        help="Artifact root directory (default: <repo>/artifacts).",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Manifest path (default: <root>/MANIFEST.sha256).",
    )
    parser.add_argument(
        "--layout",
        action="store_true",
        help="Require the documented deployable layout (models, tokenizer files, policies, "
        "base release reports) and its manifest entries.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any regular file under --root is not listed in the manifest.",
    )
    parser.add_argument(
        "--require-postfreeze",
        action="store_true",
        help="With --layout, also require post-tag reports (reports/eval_summary.json) "
        "that ship in the reports addendum.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress the success message.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    manifest = Path(args.manifest) if args.manifest is not None else None
    try:
        verified = verify(
            Path(args.root),
            manifest,
            layout=args.layout,
            strict=args.strict,
            require_postfreeze=args.require_postfreeze,
        )
    except ManifestNotFoundError as exc:
        print(f"verify_artifacts: FAIL: {exc}", file=sys.stderr)
        return 2
    except ArtifactVerificationError as exc:
        print(f"verify_artifacts: FAIL: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"verify_artifacts: FAIL: {exc}", file=sys.stderr)
        return 1
    if not args.quiet:
        print(f"verify_artifacts: OK ({len(verified)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
