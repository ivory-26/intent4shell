"""Root artifacts/MANIFEST.sha256 builder and independent verifier (Issue #6).

Enforces normalized relative POSIX paths, sorted order, raw-byte hashing, no self-entry,
no symlinks/traversal/duplicates/unexpected deployable files, and verifies that every
active_model.json selected_runtime and calibration_source resolves on disk.
Excludes local pytorch_ref, caches, scratch, raw data, and credentials.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from contracts_io import atomic_write_text, load_json, sha256_file
    from export_guards import REQUIRED_TOKENIZER_FILES, require_hex64
else:
    from .contracts_io import atomic_write_text, load_json, sha256_file
    from .export_guards import REQUIRED_TOKENIZER_FILES, require_hex64

EXCLUDED_DIR_NAMES = frozenset({"pytorch_ref", "__pycache__"})
DEPLOYABLE_TOP_DIRS = ("models", "policy", "reports", "configs")
PREFREEZE_REQUIRED_REPORTS = ("reports/ablation_table.json",)
POSTFREEZE_REQUIRED_REPORTS = (
    "reports/ablation_table.json",
    "reports/validation_logits.json",
    "reports/validation_logits.json.gz",
    "reports/eval_summary.json",
)
# Exact allowlist from docs/CONTRACTS.md §6 (no arbitrary files permitted).
ALLOWED_OPTIONAL_REPORTS = frozenset(
    {
        "reports/error_taxonomy.json",
        "reports/noisy_train_audit.json",
        "reports/training_log.json",
        "reports/augmentation_report.json",
        "reports/k6_summary.json",
        "reports/event_input_summary.json",
        "reports/eval_summary.json",
        "reports/validation_logits.json",
        "reports/validation_logits.json.gz",
    }
)
ALLOWED_CONFIG_NAMES = frozenset(
    {
        "label_map.json",
        "queue_map.json",
        "splits.json",
        "routing_policy.json",
        "issue3_ladder.json",
        "issue4_plan.json",
        "issue6_plan.json",
        "training_config.json",
        "export_config.json",
    }
)


def _is_excluded_rel(rel: str) -> bool:
    """Exclude local-only pytorch_ref, caches, scratch (_synth*), and hidden entries at ANY depth."""
    parts = rel.split("/")
    return any(
        p in EXCLUDED_DIR_NAMES or p.startswith(".") or p.startswith("_synth") for p in parts
    )


class RootManifestError(ValueError):
    """Raised when root artifact manifest inventory, paths, or digests fail verification."""


def _safe_rel_file(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel or "\\" in rel or rel.startswith("/"):
        raise RootManifestError(f"Unsafe manifest path: {rel!r}")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts) or ":" in parts[0]:
        raise RootManifestError(f"Unsafe manifest path component: {rel!r}")
    cur = root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise RootManifestError(f"Symlink component rejected in root manifest: {rel!r}")
    if root.resolve() not in cur.resolve().parents:
        raise RootManifestError(f"Path escapes artifact root: {rel!r}")
    if not cur.is_file():
        raise RootManifestError(f"Missing required deployable file: {rel!r}")
    return cur


def _collect_deployable_files(
    root: Path,
    *,
    expected_models: Sequence[str] = ("baseline", "tuned"),
    include_reports: bool = True,
    mode: str = "postfreeze",
) -> list[str]:
    if mode not in ("prefreeze", "postfreeze"):
        raise RootManifestError(f"Invalid manifest mode: {mode!r} (expected prefreeze|postfreeze).")
    rels: list[str] = []
    for role in expected_models:
        base = f"models/{role}"
        am_path = _safe_rel_file(root, f"{base}/active_model.json")
        try:
            am = load_json(am_path)
        except (OSError, ValueError) as exc:
            raise RootManifestError(f"Failed to load {base}/active_model.json: {exc}") from exc
        rels.append(f"{base}/active_model.json")
        rels.append(f"{base}/onnx/model_fp32.onnx")
        _safe_rel_file(root, f"{base}/onnx/model_fp32.onnx")

        int8_rel = f"{base}/onnx/model_int8.onnx"
        int8_exists_disk = (root / int8_rel).is_file() or (root / int8_rel).is_symlink()
        if am.get("selected_runtime") == "onnx_int8" and not int8_exists_disk:
            raise RootManifestError(
                f"{base}/active_model.json selects onnx_int8 but {int8_rel} is missing."
            )
        if int8_exists_disk:
            _safe_rel_file(root, int8_rel)
            rels.append(int8_rel)

        for tok in REQUIRED_TOKENIZER_FILES:
            t_rel = f"{base}/tokenizer/{tok}"
            _safe_rel_file(root, t_rel)
            rels.append(t_rel)

        pol_rel = f"policy/routing_policy.{role}.json"
        _safe_rel_file(root, pol_rel)
        rels.append(pol_rel)
        cal_src = str(am.get("calibration_source") or "")
        if cal_src != f"routing_policy.{role}.json":
            raise RootManifestError(
                f"{base}/active_model.json calibration_source {cal_src!r} does not match {pol_rel!r}."
            )

    if include_reports:
        req_reports = (
            PREFREEZE_REQUIRED_REPORTS if mode == "prefreeze" else POSTFREEZE_REQUIRED_REPORTS
        )
        for r_rel in req_reports:
            if (root / r_rel).exists() or (root / r_rel).is_symlink():
                _safe_rel_file(root, r_rel)
                rels.append(r_rel)
            else:
                raise RootManifestError(f"Missing required report file: {r_rel!r}")
        for opt_rel in sorted(ALLOWED_OPTIONAL_REPORTS):
            if opt_rel in rels:
                continue
            if (root / opt_rel).is_file() or (root / opt_rel).is_symlink():
                _safe_rel_file(root, opt_rel)
                rels.append(opt_rel)

    # Allow explicit contract/plan config JSONs under configs/ when present.
    cfg_dir = root / "configs"
    if cfg_dir.is_dir():
        for cname in sorted(ALLOWED_CONFIG_NAMES):
            c_rel = f"configs/{cname}"
            if (root / c_rel).is_file() or (root / c_rel).is_symlink():
                _safe_rel_file(root, c_rel)
                rels.append(c_rel)

    # Reject unexpected extra deployable files inside models/, policy/, reports/, configs/.
    expected_set = set(rels)
    for top in DEPLOYABLE_TOP_DIRS:
        tdir = root / top
        if not tdir.is_dir():
            continue
        for fp in tdir.rglob("*"):
            if fp.is_dir():
                continue
            rel = fp.relative_to(root).as_posix()
            if _is_excluded_rel(rel):
                continue
            if rel.endswith("/MANIFEST.sha256") or rel == "MANIFEST.sha256":
                continue
            if rel.endswith("/MANIFEST.prefreeze.sha256") or rel == "MANIFEST.prefreeze.sha256":
                continue
            if fp.is_symlink():
                raise RootManifestError(f"Unexpected symlink inside deployable tree: {rel!r}")
            if rel not in expected_set:
                raise RootManifestError(f"Unexpected deployable file outside manifest: {rel!r}")
    return sorted(expected_set)


def build_root_artifact_manifest(
    artifact_root: Path,
    *,
    expected_models: Sequence[str] = ("baseline", "tuned"),
    include_reports: bool = True,
    mode: str = "postfreeze",
) -> Path:
    """Atomically write root MANIFEST.sha256 covering exact deployable inventory (no self-entry)."""
    root = artifact_root.resolve()
    rels = _collect_deployable_files(
        root, expected_models=expected_models, include_reports=include_reports, mode=mode
    )
    lines = [f"{sha256_file(_safe_rel_file(root, rel))}  {rel}" for rel in rels]
    manifest_name = "MANIFEST.prefreeze.sha256" if mode == "prefreeze" else "MANIFEST.sha256"
    manifest_path = root / manifest_name
    atomic_write_text(manifest_path, "\n".join(lines) + "\n")
    return manifest_path


def verify_root_artifact_manifest(
    manifest_path: Path,
    artifact_root: Path | None = None,
    *,
    expected_models: Sequence[str] = ("baseline", "tuned"),
    include_reports: bool = True,
    mode: str = "postfreeze",
) -> dict[str, Any]:
    """Independently verify completeness, order, paths, symlinks, and raw-byte SHA-256 digests."""
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise RootManifestError(f"Root manifest missing or symlink: {manifest_path}")
    root = (artifact_root or manifest_path.parent).resolve()
    expected_rels = _collect_deployable_files(
        root, expected_models=expected_models, include_reports=include_reports, mode=mode
    )
    seen: list[str] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise RootManifestError(f"Malformed manifest line: {line!r}")
        exp_sha, rel = parts
        if rel in ("MANIFEST.sha256", "MANIFEST.prefreeze.sha256"):
            raise RootManifestError("Root manifest must not contain a self-entry.")
        if _is_excluded_rel(rel):
            raise RootManifestError(
                f"Excluded local-only file must not appear in manifest: {rel!r}"
            )
        require_hex64(exp_sha, f"manifest[{rel}]")
        if rel in seen:
            raise RootManifestError(f"Duplicate manifest entry: {rel!r}")
        fp = _safe_rel_file(root, rel)
        got_sha = sha256_file(fp)
        if got_sha != exp_sha:
            raise RootManifestError(f"SHA mismatch for {rel}: {got_sha} != {exp_sha}")
        seen.append(rel)

    if set(seen) != set(expected_rels):
        missing = sorted(set(expected_rels) - set(seen))
        extra = sorted(set(seen) - set(expected_rels))
        raise RootManifestError(f"Manifest inventory mismatch: missing={missing}, extra={extra}")
    if seen != sorted(seen):
        raise RootManifestError("Root manifest entries are not canonically sorted.")
    return {"manifest": str(manifest_path), "verified_entries": len(seen), "mode": mode}
