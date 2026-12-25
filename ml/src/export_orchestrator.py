"""Fail-closed production ONNX export orchestration and artifact manifest builder (Issue #6).

Reuses export_onnx.py and onnx_runtime_export.py without duplicating graph/gate math.
Never selects a production checkpoint, never downloads weights, and fails closed unless
explicit owner confirmations, verified checkpoint SHA-256 digests, pinned 77-label order,
tokenizer hashes, matched ordered `val` IDs, and runtime-specific 5-fold OOF provenance
are all supplied and verified.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import (
        atomic_write_json,
        atomic_write_text,
        load_json,
        sha256_file,
        sha256_json,
    )
    from export_onnx import build_active_model_manifest, evaluate_int8_parity_gate
else:
    from .contracts_io import (
        atomic_write_json,
        atomic_write_text,
        load_json,
        sha256_file,
        sha256_json,
    )
    from .export_onnx import build_active_model_manifest, evaluate_int8_parity_gate

PINNED_BASE_MODEL = "distilbert/distilbert-base-uncased"
PINNED_BASE_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
REQUIRED_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
ALLOWED_MODEL_NAMES = frozenset({"baseline", "tuned"})


class ExportOrchestrationError(ValueError):
    """Raised when any pre-export integrity, provenance, or manifest gate fails."""


def _require_hex64(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value.lower())
    ):
        raise ExportOrchestrationError(f"{field} must be a 64-char lowercase hex SHA-256.")
    return value.lower()


def validate_checkpoint_descriptor(
    descriptor: Mapping[str, Any],
    *,
    expected_id2label: Mapping[str, str],
) -> dict[str, Any]:
    """Verify checkpoint SHA-256, model identity, 77-label order, and tokenizer hashes before load."""
    model_name = str(descriptor.get("model_name") or "")
    if model_name not in ALLOWED_MODEL_NAMES:
        raise ExportOrchestrationError(
            f"Invalid model_name {model_name!r}; expected baseline/tuned."
        )
    if descriptor.get("base_model") != PINNED_BASE_MODEL:
        raise ExportOrchestrationError(
            f"base_model mismatch: got {descriptor.get('base_model')!r}, expected {PINNED_BASE_MODEL!r}."
        )
    if descriptor.get("base_model_revision") != PINNED_BASE_REVISION:
        raise ExportOrchestrationError(
            f"base_model_revision mismatch: expected {PINNED_BASE_REVISION!r}."
        )
    ckpt_path = Path(str(descriptor.get("checkpoint_path") or ""))
    if not ckpt_path.is_file() or ckpt_path.is_symlink():
        raise ExportOrchestrationError(f"Checkpoint file missing or symlink: {ckpt_path}")
    exp_ckpt_sha = _require_hex64(descriptor.get("checkpoint_sha256"), "checkpoint_sha256")
    got_ckpt_sha = sha256_file(ckpt_path)
    if got_ckpt_sha != exp_ckpt_sha:
        raise ExportOrchestrationError(
            f"Checkpoint SHA-256 mismatch before deserialization: got {got_ckpt_sha}, expected {exp_ckpt_sha}."
        )

    id2label = descriptor.get("id2label")
    exp_labels = [expected_id2label[str(i)] for i in range(77)]
    if not isinstance(id2label, Mapping) or len(id2label) != 77:
        raise ExportOrchestrationError(
            "Checkpoint descriptor must provide exact 77-class id2label."
        )
    got_labels = [id2label.get(str(i)) for i in range(77)]
    if got_labels != exp_labels:
        raise ExportOrchestrationError(
            "Checkpoint 77-label ordering does not match contract label_map.json."
        )

    tok_dir = Path(str(descriptor.get("tokenizer_dir") or ""))
    tok_hashes = descriptor.get("tokenizer_files_sha256")
    if not tok_dir.is_dir() or not isinstance(tok_hashes, Mapping):
        raise ExportOrchestrationError("Missing tokenizer_dir or tokenizer_files_sha256.")
    verified_tok_hashes: dict[str, str] = {}
    for fname in REQUIRED_TOKENIZER_FILES:
        fpath = tok_dir / fname
        if not fpath.is_file() or fpath.is_symlink():
            raise ExportOrchestrationError(f"Required tokenizer file missing or symlink: {fpath}")
        exp_sha = _require_hex64(tok_hashes.get(fname), f"tokenizer_files_sha256.{fname}")
        got_sha = sha256_file(fpath)
        if got_sha != exp_sha:
            raise ExportOrchestrationError(f"Tokenizer hash mismatch for {fname}: got {got_sha}.")
        verified_tok_hashes[fname] = got_sha

    return {
        "model_name": model_name,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": got_ckpt_sha,
        "tokenizer_dir": tok_dir,
        "tokenizer_files_sha256": verified_tok_hashes,
        "base_model": PINNED_BASE_MODEL,
        "base_model_revision": PINNED_BASE_REVISION,
    }


def validate_runtime_oof_provenance(
    provenance: Mapping[str, Any] | None,
    *,
    expected_model_sha256: str,
    expected_graph_sha256: str,
    expected_policy_sha256: str,
    expected_split_manifest_sha256: str,
    expected_runtime: str = "onnx_int8",
) -> bool:
    """Reject self-declared booleans; require bound 5-fold runtime-specific OOF artifact evidence."""
    if not isinstance(provenance, Mapping):
        return False
    if provenance.get("runtime") != expected_runtime or provenance.get("split") != "train_fit":
        return False
    if provenance.get("n_folds") != 5 or provenance.get("n_rows") != 9003:
        return False
    if provenance.get("model_sha256") != expected_model_sha256:
        return False
    if provenance.get("graph_sha256") != expected_graph_sha256:
        return False
    if provenance.get("policy_sha256") != expected_policy_sha256:
        return False
    if provenance.get("split_manifest_sha256") != expected_split_manifest_sha256:
        return False
    oof_path_raw = provenance.get("oof_artifact_path")
    oof_sha_raw = provenance.get("oof_artifact_sha256")
    if not oof_path_raw or not oof_sha_raw:
        return False
    oof_path = Path(str(oof_path_raw))
    if not oof_path.is_file() or oof_path.is_symlink():
        return False
    exp_oof_sha = _require_hex64(oof_sha_raw, "oof_artifact_sha256")
    return sha256_file(oof_path) == exp_oof_sha


def verify_matched_validation_inputs(
    *,
    val_ids_fp32: Sequence[str],
    val_ids_int8: Sequence[str],
    labels: np.ndarray,
    fp32_logits: np.ndarray,
    int8_logits: np.ndarray,
    expected_val_ids_sha256: str,
    num_labels: int = 77,
) -> dict[str, Any]:
    """Ensure FP32 and INT8 validation predictions share exact ordered IDs matching the contract."""
    ids_f = [str(x) for x in val_ids_fp32]
    ids_i = [str(x) for x in val_ids_int8]
    if ids_f != ids_i:
        raise ExportOrchestrationError("FP32 and INT8 validation ID order mismatch.")
    if len(set(ids_f)) != len(ids_f):
        raise ExportOrchestrationError("Duplicate IDs detected in validation inputs.")
    if sha256_json(ids_f) != expected_val_ids_sha256:
        raise ExportOrchestrationError(
            "Validation IDs do not match contracts/splits.json roles.val.ids_sha256."
        )
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != len(ids_f) or y.dtype.kind not in "iu":
        raise ExportOrchestrationError("Validation labels must be a 1D integer array matching IDs.")
    if np.any((y < 0) | (y >= num_labels)):
        raise ExportOrchestrationError("Validation labels out of valid range 0..76.")
    zf = np.asarray(fp32_logits, dtype=np.float64)
    zi = np.asarray(int8_logits, dtype=np.float64)
    expected_shape = (len(ids_f), num_labels)
    if zf.shape != expected_shape or zi.shape != expected_shape:
        raise ExportOrchestrationError(f"Expected logits shape {expected_shape}.")
    if not (np.all(np.isfinite(zf)) and np.all(np.isfinite(zi))):
        raise ExportOrchestrationError("Non-finite logits in validation inputs.")
    return {"n_val": len(ids_f), "val_ids_sha256": expected_val_ids_sha256}


def build_artifact_manifest(artifact_root: Path, rel_paths: Sequence[str]) -> Path:
    """Atomically write MANIFEST.sha256 covering verified relative files under artifact_root."""
    root = artifact_root.resolve()
    lines: list[str] = []
    for rel in sorted(set(rel_paths)):
        norm = Path(rel).as_posix()
        fp = (root / norm).resolve()
        if root not in fp.parents:
            raise ExportOrchestrationError(f"Manifest path escapes artifact root: {rel}")
        if not fp.is_file() or fp.is_symlink():
            raise ExportOrchestrationError(f"Manifest entry missing or symlink: {fp}")
        lines.append(f"{sha256_file(fp)}  {norm}")
    manifest_path = root / "MANIFEST.sha256"
    atomic_write_text(manifest_path, "\n".join(lines) + "\n")
    return manifest_path


def verify_artifact_manifest(
    manifest_path: Path, artifact_root: Path | None = None
) -> dict[str, Any]:
    """Verify every SHA-256 entry in MANIFEST.sha256 against disk files."""
    if not manifest_path.is_file():
        raise ExportOrchestrationError(f"Manifest missing: {manifest_path}")
    root = (artifact_root or manifest_path.parent).resolve()
    checked = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ExportOrchestrationError(f"Malformed manifest line: {line!r}")
        exp_sha, rel = parts
        _require_hex64(exp_sha, f"manifest[{rel}]")
        fp = (root / rel).resolve()
        if root not in fp.parents or not fp.is_file() or fp.is_symlink():
            raise ExportOrchestrationError(f"Manifest file invalid or missing: {rel}")
        got_sha = sha256_file(fp)
        if got_sha != exp_sha.lower():
            raise ExportOrchestrationError(
                f"Manifest SHA mismatch for {rel}: {got_sha} != {exp_sha}"
            )
        checked += 1
    if checked == 0:
        raise ExportOrchestrationError("Manifest contains zero entries.")
    return {"manifest": str(manifest_path), "verified_entries": checked}


def run_production_export(
    *,
    descriptor: Mapping[str, Any],
    contract_root: Path,
    out_dir: Path,
    checkpoint_identity_confirmed: bool,
    model_freeze_confirmed: bool,
    policy_fp32_path: Path,
    val_eval_inputs: Mapping[str, Any],
    runtime_oof_provenance: Mapping[str, Any] | None,
    git_sha: str,
    config_sha256: str,
    model_version: str,
    training_rung: int,
    export_fn: Any = None,
    quantize_fn: Any = None,
    temp_int8: float | None = None,
    policy_int8: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed production export orchestrator with atomic staging and FP32 fallback."""
    if not checkpoint_identity_confirmed:
        raise ExportOrchestrationError("Blocked: checkpoint_identity_confirmed is False.")
    if not model_freeze_confirmed:
        raise ExportOrchestrationError("Blocked: model_freeze_confirmed is False.")
    if out_dir.exists():
        raise ExportOrchestrationError(
            f"Refusing to overwrite existing output directory: {out_dir}"
        )

    lm = load_json(contract_root / "label_map.json")
    qm = load_json(contract_root / "queue_map.json")
    splits_contract = load_json(contract_root / "splits.json")
    id2label = dict(lm["id2label"])
    verified = validate_checkpoint_descriptor(descriptor, expected_id2label=id2label)

    # Verify matched ordered validation inputs BEFORE running heavy export.
    verify_matched_validation_inputs(
        val_ids_fp32=val_eval_inputs["val_ids_fp32"],
        val_ids_int8=val_eval_inputs["val_ids_int8"],
        labels=val_eval_inputs["labels"],
        fp32_logits=val_eval_inputs["fp32_logits"],
        int8_logits=val_eval_inputs["int8_logits"],
        expected_val_ids_sha256=splits_contract["roles"]["val"]["ids_sha256"],
    )

    policy_fp32 = load_json(policy_fp32_path)
    policy_sha = sha256_file(policy_fp32_path)
    split_sha = splits_contract["split_manifest_sha256"]

    if export_fn is None or quantize_fn is None:
        raise ExportOrchestrationError(
            "Production export functions must be explicitly supplied or run via ONNX runtime module."
        )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.stage.", dir=out_dir.parent))
    try:
        fp32_path = stage_dir / "onnx/model_fp32.onnx"
        int8_path = stage_dir / "onnx/model_int8.onnx"
        tok_out = stage_dir / "tokenizer"
        tok_out.mkdir(parents=True, exist_ok=True)
        for fname in REQUIRED_TOKENIZER_FILES:
            shutil.copy2(verified["tokenizer_dir"] / fname, tok_out / fname)

        fp32_res = export_fn(verified["checkpoint_path"], fp32_path)
        if not fp32_res.get("head_check", {}).get("passed"):
            raise ExportOrchestrationError("FP32 classifier head verification failed.")
        int8_res = quantize_fn(fp32_path, int8_path)
        int8_head_ok = bool(int8_res.get("head_check", {}).get("passed"))

        int8_graph_sha = sha256_file(int8_path) if int8_path.is_file() else ""
        rt_ok = validate_runtime_oof_provenance(
            runtime_oof_provenance,
            expected_model_sha256=verified["checkpoint_sha256"],
            expected_graph_sha256=int8_graph_sha,
            expected_policy_sha256=policy_sha,
            expected_split_manifest_sha256=split_sha,
            expected_runtime="onnx_int8",
        )
        from .policy_core import build_queue_lookup

        ql = build_queue_lookup(id2label, qm)
        gate_res = evaluate_int8_parity_gate(
            val_eval_inputs["fp32_logits"],
            val_eval_inputs["int8_logits"],
            val_eval_inputs["labels"],
            queue_lookup=ql,
            policy_fp32=policy_fp32,
            temp_fp32=float(policy_fp32["calibration"]["temperature"]),
            head_check_result={"passed": int8_head_ok},
            runtime_oof_provenance=(
                {"verified": True, "split": "train_fit", "runtime": "onnx_int8"} if rt_ok else None
            ),
            temp_int8=temp_int8 if rt_ok else None,
            policy_int8=policy_int8 if rt_ok else None,
        )
        active_doc = build_active_model_manifest(
            model_name=verified["model_name"],
            model_version=model_version,
            training_rung=training_rung,
            gate_result=gate_res,
            tokenizer_files_sha256=verified["tokenizer_files_sha256"],
            split_manifest_sha256=split_sha,
            config_sha256=config_sha256,
            git_sha=git_sha,
            calibration_source=str(policy_fp32_path.name),
            schema_path=contract_root / "schemas/active_model.schema.json",
            provenance="measured",
            artifact_root=stage_dir,
        )
        atomic_write_json(stage_dir / "active_model.json", active_doc)
        rel_files = [
            "active_model.json",
            "onnx/model_fp32.onnx",
            "onnx/model_int8.onnx",
            *[f"tokenizer/{f}" for f in REQUIRED_TOKENIZER_FILES],
        ]
        build_artifact_manifest(stage_dir, rel_files)
        verify_artifact_manifest(stage_dir / "MANIFEST.sha256", stage_dir)
        os.replace(stage_dir, out_dir)
        return {
            "out_dir": str(out_dir),
            "selected_runtime": gate_res["selected_runtime"],
            "fallback_reason": gate_res["fallback_reason"],
            "runtime_oof_verified": rt_ok,
        }
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
