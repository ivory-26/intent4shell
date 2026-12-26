"""Fail-closed production ONNX export orchestration and artifact manifest builder (Issue #6).

Reuses export_guards.py and export_staging.py without duplicating graph/gate math.
Stays standalone-importable on ml/06-onnx-export without cross-branch imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import atomic_write_text, load_json, sha256_file, sha256_json
    from export_guards import (
        ALLOWED_MODEL_NAMES,
        EXPECTED_N_FOLDS,
        EXPECTED_NUM_LABELS,
        PINNED_BASE_MODEL,
        PINNED_BASE_REVISION,
        REQUIRED_TOKENIZER_FILES,
        ExportGuardError,
        require_hex64,
        validate_approved_run_record,
        validate_fold_oof_records,
        validate_policy_document_strict,
    )
    from export_staging import stage_and_finalize
else:
    from .contracts_io import atomic_write_text, load_json, sha256_file, sha256_json
    from .export_guards import (
        ALLOWED_MODEL_NAMES,
        EXPECTED_N_FOLDS,
        EXPECTED_NUM_LABELS,
        PINNED_BASE_MODEL,
        PINNED_BASE_REVISION,
        REQUIRED_TOKENIZER_FILES,
        ExportGuardError,
        require_hex64,
        validate_approved_run_record,
        validate_fold_oof_records,
        validate_policy_document_strict,
    )
    from .export_staging import stage_and_finalize

EXPECTED_OOF_ROWS = 9003


class ExportOrchestrationError(ValueError):
    """Raised when any pre-export integrity, provenance, or manifest gate fails."""


def _wrap_guard(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except ExportGuardError as exc:
        raise ExportOrchestrationError(str(exc)) from exc


def _require_strict_true(value: Any, field: str) -> None:
    if value is not True:
        raise ExportOrchestrationError(f"Blocked: {field} must be strictly boolean True.")


def _require_hex64(value: Any, field: str) -> str:
    return _wrap_guard(require_hex64, value, field)


def _check_safe_relative_path(root: Path, raw_rel: str) -> Path:
    if not isinstance(raw_rel, str) or not raw_rel.strip():
        raise ExportOrchestrationError("Manifest entry path must be a non-empty string.")
    if "\\" in raw_rel or raw_rel.startswith("/") or ":" in raw_rel.split("/")[0]:
        raise ExportOrchestrationError(f"Manifest path must be relative POSIX: {raw_rel!r}")
    rel = Path(raw_rel)
    if rel.is_absolute() or any(part in ("..", ".", "") for part in raw_rel.split("/")):
        raise ExportOrchestrationError(f"Manifest path contains unsafe component: {raw_rel!r}")
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ExportOrchestrationError(
                f"Manifest path traverses symlink component: {raw_rel!r}"
            )
    resolved = cur.resolve()
    if root.resolve() not in resolved.parents:
        raise ExportOrchestrationError(f"Manifest path escapes artifact root: {raw_rel!r}")
    if not cur.is_file():
        raise ExportOrchestrationError(f"Manifest entry missing or not a file: {raw_rel!r}")
    return cur


def _validate_policy_doc(
    policy: Mapping[str, Any],
    *,
    schema_path: Path | str,
    field: str,
    expected_model_name: str | None = None,
    expected_model_version: str | None = None,
    expected_split_manifest_sha256: str | None = None,
    require_measured: bool = True,
) -> float:
    return _wrap_guard(
        validate_policy_document_strict,
        policy,
        schema_path=schema_path,
        field=field,
        expected_model_name=expected_model_name,
        expected_model_version=expected_model_version,
        expected_split_manifest_sha256=expected_split_manifest_sha256,
        require_measured=require_measured,
    )


def validate_checkpoint_descriptor(
    descriptor: Mapping[str, Any], *, expected_id2label: Mapping[str, str]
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
    exp_labels = [expected_id2label[str(i)] for i in range(EXPECTED_NUM_LABELS)]
    if not isinstance(id2label, Mapping) or len(id2label) != EXPECTED_NUM_LABELS:
        raise ExportOrchestrationError(
            "Checkpoint descriptor must provide exact 77-class id2label."
        )
    if [id2label.get(str(i)) for i in range(EXPECTED_NUM_LABELS)] != exp_labels:
        raise ExportOrchestrationError(
            "Checkpoint 77-label ordering does not match contract label_map.json."
        )
    tok_dir = Path(str(descriptor.get("tokenizer_dir") or ""))
    tok_hashes = descriptor.get("tokenizer_files_sha256")
    if not tok_dir.is_dir() or tok_dir.is_symlink() or not isinstance(tok_hashes, Mapping):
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


def _validate_fold_digest_map(raw: Any, field: str) -> bool:
    if not isinstance(raw, Mapping) or set(raw.keys()) != {str(k) for k in range(EXPECTED_N_FOLDS)}:
        return False
    try:
        vals = [_require_hex64(raw[str(k)], f"{field}.{k}") for k in range(EXPECTED_N_FOLDS)]
    except ExportOrchestrationError:
        return False
    return len(set(vals)) == EXPECTED_N_FOLDS


def validate_runtime_oof_provenance(
    provenance: Mapping[str, Any] | None,
    *,
    expected_model_sha256: str,
    expected_graph_sha256: str,
    expected_policy_sha256: str,
    expected_split_manifest_sha256: str,
    expected_runtime: str = "onnx_int8",
    expected_train_fit_ids_sha256: str | None = None,
    expected_fold_ids_sha256: Mapping[str, str] | None = None,
    expected_label_names: Sequence[str] | None = None,
    expected_n_rows: int = EXPECTED_OOF_ROWS,
    expected_serving_fold: int | None = None,
    expected_supervised_labels_by_id: Mapping[str, int] | None = None,
    require_fold_records: bool = True,
) -> bool:
    """Validate real runtime-specific 5-fold OOF `.npz` archive and per-fold linkage records."""
    if not isinstance(provenance, Mapping):
        return False
    if provenance.get("runtime") != expected_runtime or provenance.get("split") != "train_fit":
        return False
    if provenance.get("n_folds") != EXPECTED_N_FOLDS or provenance.get("n_rows") != expected_n_rows:
        return False
    for key, exp in (
        ("model_sha256", expected_model_sha256),
        ("graph_sha256", expected_graph_sha256),
        ("policy_sha256", expected_policy_sha256),
        ("split_manifest_sha256", expected_split_manifest_sha256),
    ):
        if provenance.get(key) != exp:
            return False
    if not _validate_fold_digest_map(
        provenance.get("fold_checkpoint_sha256s"), "fold_checkpoint_sha256s"
    ) or not _validate_fold_digest_map(provenance.get("fold_graph_sha256s"), "fold_graph_sha256s"):
        return False
    oof_path_raw, oof_sha_raw = (
        provenance.get("oof_artifact_path"),
        provenance.get("oof_artifact_sha256"),
    )
    if not oof_path_raw or not oof_sha_raw:
        return False
    oof_path = Path(str(oof_path_raw))
    if not oof_path.is_file() or oof_path.is_symlink():
        return False
    try:
        exp_oof_sha = _require_hex64(oof_sha_raw, "oof_artifact_sha256")
    except ExportOrchestrationError:
        return False
    if sha256_file(oof_path) != exp_oof_sha:
        return False
    try:
        with np.load(oof_path, allow_pickle=False) as ar:
            for req in ("logits", "labels", "ids", "folds", "label_names"):
                if req not in ar.files:
                    return False
            z, y = np.asarray(ar["logits"]), np.asarray(ar["labels"])
            ids = [str(x) for x in ar["ids"].tolist()]
            folds = np.asarray(ar["folds"])
            label_names = [str(x) for x in ar["label_names"].tolist()]
    except Exception:
        return False
    if (
        z.ndim != 2
        or z.shape != (expected_n_rows, EXPECTED_NUM_LABELS)
        or z.dtype.kind != "f"
        or not np.all(np.isfinite(z))
        or y.ndim != 1
        or len(y) != expected_n_rows
        or y.dtype.kind not in "iu"
        or np.any((y < 0) | (y >= EXPECTED_NUM_LABELS))
        or len(ids) != expected_n_rows
        or len(set(ids)) != expected_n_rows
        or folds.ndim != 1
        or len(folds) != expected_n_rows
        or folds.dtype.kind not in "iu"
        or {int(k) for k in np.unique(folds)} != set(range(EXPECTED_N_FOLDS))
        or len(label_names) != EXPECTED_NUM_LABELS
    ):
        return False
    if expected_label_names is not None and label_names != list(expected_label_names):
        return False
    if (
        expected_train_fit_ids_sha256 is not None
        and sha256_json(ids) != expected_train_fit_ids_sha256
    ):
        return False
    if expected_supervised_labels_by_id is not None:
        for i, eid in enumerate(ids):
            if expected_supervised_labels_by_id.get(eid) != int(y[i]):
                return False
    if expected_fold_ids_sha256 is not None:
        for k in range(EXPECTED_N_FOLDS):
            k_ids = [ids[i] for i in range(expected_n_rows) if int(folds[i]) == k]
            if sha256_json(k_ids) != expected_fold_ids_sha256.get(str(k)):
                return False
    if require_fold_records:
        fr = provenance.get("fold_records")
        if expected_fold_ids_sha256 is None or not isinstance(fr, Mapping):
            return False
        for k in range(EXPECTED_N_FOLDS):
            rec = fr.get(str(k))
            if (
                not isinstance(rec, Mapping)
                or rec.get("checkpoint_sha256") != provenance["fold_checkpoint_sha256s"][str(k)]
                or rec.get("graph_sha256") != provenance["fold_graph_sha256s"][str(k)]
            ):
                return False
        return validate_fold_oof_records(
            fr,
            pooled_logits=z,
            pooled_labels=y,
            pooled_ids=ids,
            pooled_folds=folds,
            pooled_label_names=label_names,
            expected_fold_ids_sha256=expected_fold_ids_sha256,
            expected_serving_model_sha256=expected_model_sha256,
            expected_serving_graph_sha256=expected_graph_sha256,
            expected_serving_fold=expected_serving_fold,
            expected_supervised_labels_by_id=expected_supervised_labels_by_id,
        )
    return True


def verify_matched_validation_inputs(
    *,
    val_ids_fp32: Sequence[str],
    val_ids_int8: Sequence[str] | None,
    labels: np.ndarray,
    fp32_logits: np.ndarray,
    int8_logits: np.ndarray | None,
    expected_val_ids_sha256: str,
    num_labels: int = EXPECTED_NUM_LABELS,
) -> dict[str, Any]:
    """Ensure validation IDs/labels/logits match contract; allow FP32-only without placeholders."""
    ids_f = [str(x) for x in val_ids_fp32]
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
    expected_shape = (len(ids_f), num_labels)
    if zf.shape != expected_shape or not np.all(np.isfinite(zf)):
        raise ExportOrchestrationError(f"Expected finite FP32 logits with shape {expected_shape}.")
    if (val_ids_int8 is not None) != (int8_logits is not None):
        raise ExportOrchestrationError(
            "INT8 validation inputs must provide both val_ids_int8 and int8_logits or neither."
        )
    if val_ids_int8 is not None and int8_logits is not None:
        if ids_f != [str(x) for x in val_ids_int8]:
            raise ExportOrchestrationError("FP32 and INT8 validation ID order mismatch.")
        zi = np.asarray(int8_logits, dtype=np.float64)
        if zi.shape != expected_shape or not np.all(np.isfinite(zi)):
            raise ExportOrchestrationError(
                f"Expected finite INT8 logits with shape {expected_shape}."
            )
    return {
        "n_val": len(ids_f),
        "val_ids_sha256": expected_val_ids_sha256,
        "has_int8": int8_logits is not None,
    }


def build_artifact_manifest(artifact_root: Path, rel_paths: Sequence[str]) -> Path:
    """Atomically write MANIFEST.sha256 covering verified relative files under artifact_root."""
    root = artifact_root.resolve()
    seen: set[str] = set()
    lines: list[str] = []
    for raw_rel in rel_paths:
        if raw_rel in seen:
            raise ExportOrchestrationError(f"Duplicate manifest entry: {raw_rel!r}")
        seen.add(raw_rel)
        lines.append(f"{sha256_file(_check_safe_relative_path(root, raw_rel))}  {raw_rel}")
    if not lines:
        raise ExportOrchestrationError("Manifest cannot be empty.")
    manifest_path = root / "MANIFEST.sha256"
    atomic_write_text(manifest_path, "\n".join(sorted(lines)) + "\n")
    return manifest_path


def verify_artifact_manifest(
    manifest_path: Path, artifact_root: Path | None = None
) -> dict[str, Any]:
    """Verify every SHA-256 entry in MANIFEST.sha256 against real non-symlink disk files."""
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ExportOrchestrationError(f"Manifest missing or symlink: {manifest_path}")
    root = (artifact_root or manifest_path.parent).resolve()
    seen: set[str] = set()
    checked = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ExportOrchestrationError(f"Malformed manifest line: {line!r}")
        exp_sha, rel = parts
        _require_hex64(exp_sha, f"manifest[{rel}]")
        if rel in seen:
            raise ExportOrchestrationError(f"Duplicate manifest entry: {rel!r}")
        seen.add(rel)
        got_sha = sha256_file(_check_safe_relative_path(root, rel))
        if got_sha != exp_sha:
            raise ExportOrchestrationError(
                f"Manifest SHA mismatch for {rel}: {got_sha} != {exp_sha}"
            )
        checked += 1
    if checked == 0:
        raise ExportOrchestrationError("Manifest contains zero entries.")
    return {"manifest": str(manifest_path), "verified_entries": checked}


def _common_stage_call(
    *,
    verified: Mapping[str, Any],
    contract_root: Path,
    out_dir: Path,
    id2label: Mapping[str, str],
    qm: Mapping[str, Any],
    splits_contract: Mapping[str, Any],
    policy_fp32_path: Path,
    policy_fp32: Mapping[str, Any],
    temp_fp32: float,
    val_eval_inputs: Mapping[str, Any],
    git_sha: str,
    config_sha256: str,
    model_version: str,
    training_rung: int,
    export_fn: Any,
    quantize_fn: Any | None,
    **extra: Any,
) -> dict[str, Any]:
    return stage_and_finalize(
        error_cls=ExportOrchestrationError,
        build_manifest_fn=build_artifact_manifest,
        verify_manifest_fn=verify_artifact_manifest,
        validate_oof_fn=validate_runtime_oof_provenance,
        verified=verified,
        contract_root=contract_root,
        out_dir=out_dir,
        id2label=id2label,
        qm=qm,
        splits_contract=splits_contract,
        policy_fp32_path=policy_fp32_path,
        policy_fp32=policy_fp32,
        temp_fp32=temp_fp32,
        val_eval_inputs=val_eval_inputs,
        git_sha=git_sha,
        config_sha256=config_sha256,
        model_version=model_version,
        training_rung=training_rung,
        export_fn=export_fn,
        quantize_fn=quantize_fn,
        **extra,
    )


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
    policy_int8_path: Path | None = None,
    val_replay_provenance: Mapping[str, Any] | None = None,
    approval_record: Mapping[str, Any] | None = None,
    policy_fp32_runtime_record: Mapping[str, Any] | None = None,
    policy_int8_runtime_record: Mapping[str, Any] | None = None,
    supervised_labels_by_id: Mapping[str, int] | None = None,
    require_measured_policy: bool = True,
    runtime_override: str | None = None,
    runtime_override_reason: str | None = None,
) -> dict[str, Any]:
    """Fail-closed production export orchestrator (ALWAYS measured; no fixture bypass)."""
    _require_strict_true(checkpoint_identity_confirmed, "checkpoint_identity_confirmed")
    _require_strict_true(model_freeze_confirmed, "model_freeze_confirmed")
    _require_strict_true(require_measured_policy, "require_measured_policy")
    if out_dir.exists() or out_dir.is_symlink():
        raise ExportOrchestrationError(
            f"Refusing to overwrite existing output directory: {out_dir}"
        )
    lm, qm = (
        load_json(contract_root / "label_map.json"),
        load_json(contract_root / "queue_map.json"),
    )
    splits_contract = load_json(contract_root / "splits.json")
    id2label = dict(lm["id2label"])
    verified = validate_checkpoint_descriptor(descriptor, expected_id2label=id2label)
    approved = _wrap_guard(
        validate_approved_run_record,
        approval_record,
        descriptor={**descriptor, **verified},
        expected_model_version=model_version,
        expected_training_rung=training_rung,
        expected_label_map_sha256=sha256_file(contract_root / "label_map.json"),
        expected_split_manifest_sha256=splits_contract["split_manifest_sha256"],
        expected_config_sha256=config_sha256,
    )
    verify_matched_validation_inputs(
        val_ids_fp32=val_eval_inputs["val_ids_fp32"],
        val_ids_int8=val_eval_inputs.get("val_ids_int8"),
        labels=val_eval_inputs["labels"],
        fp32_logits=val_eval_inputs["fp32_logits"],
        int8_logits=val_eval_inputs.get("int8_logits"),
        expected_val_ids_sha256=splits_contract["roles"]["val"]["ids_sha256"],
    )
    policy_fp32 = load_json(policy_fp32_path)
    temp_fp32 = _validate_policy_doc(
        policy_fp32,
        schema_path=contract_root / "schemas/routing_policy.schema.json",
        field="policy_fp32",
        expected_model_name=verified["model_name"],
        expected_model_version=model_version,
        expected_split_manifest_sha256=splits_contract["split_manifest_sha256"],
        require_measured=True,
    )
    return _common_stage_call(
        verified=verified,
        contract_root=contract_root,
        out_dir=out_dir,
        id2label=id2label,
        qm=qm,
        splits_contract=splits_contract,
        policy_fp32_path=policy_fp32_path,
        policy_fp32=policy_fp32,
        temp_fp32=temp_fp32,
        val_eval_inputs=val_eval_inputs,
        git_sha=git_sha,
        config_sha256=config_sha256,
        model_version=model_version,
        training_rung=training_rung,
        export_fn=export_fn,
        quantize_fn=quantize_fn,
        policy_fp32_runtime_record=policy_fp32_runtime_record,
        policy_int8_path=policy_int8_path,
        policy_int8_runtime_record=policy_int8_runtime_record,
        runtime_oof_provenance=runtime_oof_provenance,
        val_replay_provenance=val_replay_provenance,
        provenance_mode="measured",
        serving_fold=approved["fold"],
        require_full_evidence=True,
        supervised_labels_by_id=supervised_labels_by_id,
        runtime_override=runtime_override,
        runtime_override_reason=runtime_override_reason,
    )


def run_fixture_export_for_tests(
    *,
    descriptor: Mapping[str, Any],
    contract_root: Path,
    out_dir: Path,
    policy_fp32_path: Path,
    val_eval_inputs: Mapping[str, Any],
    git_sha: str,
    config_sha256: str,
    model_version: str,
    training_rung: int,
    export_fn: Any,
    quantize_fn: Any | None = None,
) -> dict[str, Any]:
    """Offline test-only helper. ALWAYS emits provenance='illustrative', NEVER 'measured'."""
    if out_dir.exists() or out_dir.is_symlink():
        raise ExportOrchestrationError(
            f"Refusing to overwrite existing output directory: {out_dir}"
        )
    lm, qm = (
        load_json(contract_root / "label_map.json"),
        load_json(contract_root / "queue_map.json"),
    )
    splits_contract = load_json(contract_root / "splits.json")
    id2label = dict(lm["id2label"])
    verified = validate_checkpoint_descriptor(descriptor, expected_id2label=id2label)
    verify_matched_validation_inputs(
        val_ids_fp32=val_eval_inputs["val_ids_fp32"],
        val_ids_int8=val_eval_inputs.get("val_ids_int8"),
        labels=val_eval_inputs["labels"],
        fp32_logits=val_eval_inputs["fp32_logits"],
        int8_logits=val_eval_inputs.get("int8_logits"),
        expected_val_ids_sha256=splits_contract["roles"]["val"]["ids_sha256"],
    )
    policy_fp32 = load_json(policy_fp32_path)
    temp_fp32 = _validate_policy_doc(
        policy_fp32,
        schema_path=contract_root / "schemas/routing_policy.schema.json",
        field="policy_fp32",
        require_measured=False,
    )
    return _common_stage_call(
        verified=verified,
        contract_root=contract_root,
        out_dir=out_dir,
        id2label=id2label,
        qm=qm,
        splits_contract=splits_contract,
        policy_fp32_path=policy_fp32_path,
        policy_fp32=policy_fp32,
        temp_fp32=temp_fp32,
        val_eval_inputs=val_eval_inputs,
        git_sha=git_sha,
        config_sha256=config_sha256,
        model_version=model_version,
        training_rung=training_rung,
        export_fn=export_fn,
        quantize_fn=quantize_fn,
        policy_fp32_runtime_record=None,
        policy_int8_path=None,
        policy_int8_runtime_record=None,
        runtime_oof_provenance=None,
        val_replay_provenance=None,
        provenance_mode="illustrative",
        serving_fold=None,
        require_full_evidence=False,
    )
