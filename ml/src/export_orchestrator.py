"""Fail-closed production ONNX export orchestration and artifact manifest builder (Issue #6).

Reuses export_onnx.py and onnx_runtime_export.py without duplicating graph/gate math.
Stays standalone-importable on ml/06-onnx-export without cross-branch imports.
Never selects a production checkpoint, never downloads weights, and fails closed unless:
- explicit strict-bool confirmations (`is True`) precede all input reads and staging;
- checkpoint SHA-256, pinned base model/revision, 77-label order, and tokenizer hashes match;
- runtime-specific 5-fold OOF evidence is a real, structurally verified `.npz` archive (never
  arbitrary bytes) bound to all five fold-specific checkpoint/graph digests;
- the served policy matches the selected runtime (measured v1.1.0, finite T & energy threshold);
- manifest entries reject traversal, absolutes, duplicates, and symlink components pre-resolve.
"""

from __future__ import annotations

import math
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
EXPECTED_OOF_ROWS = 9003
EXPECTED_NUM_LABELS = 77
EXPECTED_N_FOLDS = 5


class ExportOrchestrationError(ValueError):
    """Raised when any pre-export integrity, provenance, or manifest gate fails."""


def _require_strict_true(value: Any, field: str) -> None:
    if value is not True:
        raise ExportOrchestrationError(f"Blocked: {field} must be strictly boolean True.")


def _require_hex64(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise ExportOrchestrationError(f"{field} must be a 64-char lowercase hex SHA-256.")
    return value


def _check_safe_relative_path(root: Path, raw_rel: str) -> Path:
    if not isinstance(raw_rel, str) or not raw_rel.strip():
        raise ExportOrchestrationError("Manifest entry path must be a non-empty string.")
    if "\\" in raw_rel or raw_rel.startswith("/") or ":" in raw_rel.split("/")[0]:
        raise ExportOrchestrationError(f"Manifest path must be relative POSIX: {raw_rel!r}")
    rel = Path(raw_rel)
    if rel.is_absolute() or any(part in ("..", ".", "") for part in raw_rel.split("/")):
        raise ExportOrchestrationError(f"Manifest path contains unsafe component: {raw_rel!r}")
    # Reject symlinks on every prefix component BEFORE resolving!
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
    field: str,
    expected_runtime: str | None = None,
    require_measured: bool = True,
) -> float:
    if not isinstance(policy, Mapping):
        raise ExportOrchestrationError(f"{field} must be a JSON object.")
    if policy.get("schema_version") != "1.1.0":
        raise ExportOrchestrationError(f"{field} must have schema_version='1.1.0'.")
    if require_measured and policy.get("provenance") != "measured":
        raise ExportOrchestrationError(
            f"{field} provenance must be 'measured' (illustrative template rejected)."
        )
    cal = policy.get("calibration")
    if not isinstance(cal, Mapping) or cal.get("fit_split") != "train_fit":
        raise ExportOrchestrationError(f"{field}.calibration.fit_split must be 'train_fit'.")
    temp = cal.get("temperature")
    if isinstance(temp, bool) or not isinstance(temp, (int, float)):
        raise ExportOrchestrationError(f"{field}.calibration.temperature must be numeric.")
    t_val = float(temp)
    if not (math.isfinite(t_val) and t_val > 0.0):
        raise ExportOrchestrationError(f"{field}.calibration.temperature must be finite and > 0.")
    oos = policy.get("oos_guardrail")
    if not isinstance(oos, Mapping):
        raise ExportOrchestrationError(f"{field}.oos_guardrail must be an object.")
    e_thr = oos.get("energy_threshold")
    if (
        isinstance(e_thr, bool)
        or not isinstance(e_thr, (int, float))
        or not math.isfinite(float(e_thr))
    ):
        raise ExportOrchestrationError(f"{field}.oos_guardrail.energy_threshold must be finite.")
    if (
        expected_runtime is not None
        and "runtime" in policy
        and policy["runtime"] != expected_runtime
    ):
        raise ExportOrchestrationError(
            f"{field}.runtime mismatch: got {policy['runtime']!r}, expected {expected_runtime!r}."
        )
    return t_val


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
        for k in range(EXPECTED_N_FOLDS):
            _require_hex64(raw[str(k)], f"{field}.{k}")
    except ExportOrchestrationError:
        return False
    return True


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
) -> bool:
    """Validate real runtime-specific 5-fold OOF `.npz` archive (never arbitrary hashed bytes)."""
    if not isinstance(provenance, Mapping):
        return False
    if provenance.get("runtime") != expected_runtime or provenance.get("split") != "train_fit":
        return False
    if provenance.get("n_folds") != EXPECTED_N_FOLDS or provenance.get("n_rows") != expected_n_rows:
        return False
    if provenance.get("model_sha256") != expected_model_sha256:
        return False
    if provenance.get("graph_sha256") != expected_graph_sha256:
        return False
    if provenance.get("policy_sha256") != expected_policy_sha256:
        return False
    if provenance.get("split_manifest_sha256") != expected_split_manifest_sha256:
        return False
    # Five-fold scoring requires 5 fold-specific checkpoint & graph digests (distinct from serving graph).
    if not _validate_fold_digest_map(
        provenance.get("fold_checkpoint_sha256s"), "fold_checkpoint_sha256s"
    ):
        return False
    if not _validate_fold_digest_map(provenance.get("fold_graph_sha256s"), "fold_graph_sha256s"):
        return False

    oof_path_raw = provenance.get("oof_artifact_path")
    oof_sha_raw = provenance.get("oof_artifact_sha256")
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

    # Inspect actual NPZ archive contents safely (rejects garbage bytes or empty files!).
    try:
        with np.load(oof_path, allow_pickle=False) as ar:
            for req in ("logits", "labels", "ids", "folds", "label_names"):
                if req not in ar.files:
                    return False
            z = np.asarray(ar["logits"])
            y = np.asarray(ar["labels"])
            ids = [str(x) for x in ar["ids"].tolist()]
            folds = np.asarray(ar["folds"])
            label_names = [str(x) for x in ar["label_names"].tolist()]
    except Exception:
        return False

    if z.ndim != 2 or z.shape != (expected_n_rows, EXPECTED_NUM_LABELS) or z.dtype.kind != "f":
        return False
    if not np.all(np.isfinite(z)):
        return False
    if y.ndim != 1 or len(y) != expected_n_rows or y.dtype.kind not in "iu":
        return False
    if np.any((y < 0) | (y >= EXPECTED_NUM_LABELS)):
        return False
    if len(ids) != expected_n_rows or len(set(ids)) != expected_n_rows:
        return False
    if folds.ndim != 1 or len(folds) != expected_n_rows or folds.dtype.kind not in "iu":
        return False
    if {int(k) for k in np.unique(folds)} != set(range(EXPECTED_N_FOLDS)):
        return False
    if len(label_names) != EXPECTED_NUM_LABELS:
        return False
    if expected_label_names is not None and label_names != list(expected_label_names):
        return False
    if (
        expected_train_fit_ids_sha256 is not None
        and sha256_json(ids) != expected_train_fit_ids_sha256
    ):
        return False
    if expected_fold_ids_sha256 is not None:
        for k in range(EXPECTED_N_FOLDS):
            k_ids = [ids[i] for i in range(expected_n_rows) if int(folds[i]) == k]
            if sha256_json(k_ids) != expected_fold_ids_sha256.get(str(k)):
                return False
    return True


def verify_matched_validation_inputs(
    *,
    val_ids_fp32: Sequence[str],
    val_ids_int8: Sequence[str],
    labels: np.ndarray,
    fp32_logits: np.ndarray,
    int8_logits: np.ndarray,
    expected_val_ids_sha256: str,
    num_labels: int = EXPECTED_NUM_LABELS,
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
    seen: set[str] = set()
    lines: list[str] = []
    for raw_rel in rel_paths:
        if raw_rel in seen:
            raise ExportOrchestrationError(f"Duplicate manifest entry: {raw_rel!r}")
        seen.add(raw_rel)
        fp = _check_safe_relative_path(root, raw_rel)
        lines.append(f"{sha256_file(fp)}  {raw_rel}")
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
        fp = _check_safe_relative_path(root, rel)
        got_sha = sha256_file(fp)
        if got_sha != exp_sha:
            raise ExportOrchestrationError(
                f"Manifest SHA mismatch for {rel}: {got_sha} != {exp_sha}"
            )
        checked += 1
    if checked == 0:
        raise ExportOrchestrationError("Manifest contains zero entries.")
    return {"manifest": str(manifest_path), "verified_entries": checked}


def _verify_replay_binding(
    replay: Mapping[str, Any] | None,
    *,
    fp32_graph_sha: str,
    int8_graph_sha: str,
    val_ids_sha: str,
    fp32_logits: np.ndarray,
    int8_logits: np.ndarray,
) -> bool:
    if not isinstance(replay, Mapping):
        return False
    if replay.get("fp32_graph_sha256") != fp32_graph_sha:
        return False
    if replay.get("int8_graph_sha256") != int8_graph_sha:
        return False
    if replay.get("val_ids_sha256") != val_ids_sha:
        return False
    fp_dig = sha256_json(np.asarray(fp32_logits, dtype=np.float64).tolist())
    in_dig = sha256_json(np.asarray(int8_logits, dtype=np.float64).tolist())
    return replay.get("fp32_logits_sha256") == fp_dig and replay.get("int8_logits_sha256") == in_dig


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
    allow_unverified_logits_fixture: bool = False,
    require_measured_policy: bool = True,
) -> dict[str, Any]:
    """Fail-closed production export orchestrator with strict guards and atomic staging."""
    # Strict boolean checks MUST run BEFORE any filesystem reads or staging!
    _require_strict_true(checkpoint_identity_confirmed, "checkpoint_identity_confirmed")
    _require_strict_true(model_freeze_confirmed, "model_freeze_confirmed")
    if out_dir.exists() or out_dir.is_symlink():
        raise ExportOrchestrationError(
            f"Refusing to overwrite existing output directory: {out_dir}"
        )

    lm = load_json(contract_root / "label_map.json")
    qm = load_json(contract_root / "queue_map.json")
    splits_contract = load_json(contract_root / "splits.json")
    id2label = dict(lm["id2label"])
    label_names = [id2label[str(i)] for i in range(EXPECTED_NUM_LABELS)]
    verified = validate_checkpoint_descriptor(descriptor, expected_id2label=id2label)

    verify_matched_validation_inputs(
        val_ids_fp32=val_eval_inputs["val_ids_fp32"],
        val_ids_int8=val_eval_inputs["val_ids_int8"],
        labels=val_eval_inputs["labels"],
        fp32_logits=val_eval_inputs["fp32_logits"],
        int8_logits=val_eval_inputs["int8_logits"],
        expected_val_ids_sha256=splits_contract["roles"]["val"]["ids_sha256"],
    )

    policy_fp32 = load_json(policy_fp32_path)
    temp_fp32 = _validate_policy_doc(
        policy_fp32, field="policy_fp32", require_measured=require_measured_policy
    )
    split_sha = splits_contract["split_manifest_sha256"]
    train_fit_sha = splits_contract["roles"]["train_fit"]["ids_sha256"]
    fold_hashes = {str(e["fold"]): e["ids_sha256"] for e in splits_contract["folds"]["folds"]}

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
        if fp32_res.get("head_check", {}).get("passed") is not True:
            raise ExportOrchestrationError("FP32 classifier head verification failed.")
        fp32_graph_sha = sha256_file(fp32_path)

        int8_res = quantize_fn(fp32_path, int8_path)
        int8_present = int8_path.is_file() and not int8_path.is_symlink()
        int8_head_ok = int8_present and (int8_res.get("head_check", {}).get("passed") is True)
        int8_graph_sha = sha256_file(int8_path) if int8_present else ""

        if not allow_unverified_logits_fixture and not _verify_replay_binding(
            val_replay_provenance,
            fp32_graph_sha=fp32_graph_sha,
            int8_graph_sha=int8_graph_sha,
            val_ids_sha=splits_contract["roles"]["val"]["ids_sha256"],
            fp32_logits=val_eval_inputs["fp32_logits"],
            int8_logits=val_eval_inputs["int8_logits"],
        ):
            raise ExportOrchestrationError(
                "Validation logits are not bound to both staged ONNX graph digests."
            )

        # Validate INT8 policy + 5-fold runtime-specific OOF together as one unit.
        policy_int8 = None
        temp_int8 = None
        rt_ok = False
        if int8_head_ok and policy_int8_path is not None and policy_int8_path.is_file():
            pol_i_doc = load_json(policy_int8_path)
            t_i = _validate_policy_doc(
                pol_i_doc,
                field="policy_int8",
                expected_runtime="onnx_int8",
                require_measured=require_measured_policy,
            )
            rt_ok = validate_runtime_oof_provenance(
                runtime_oof_provenance,
                expected_model_sha256=verified["checkpoint_sha256"],
                expected_graph_sha256=int8_graph_sha,
                expected_policy_sha256=sha256_file(policy_int8_path),
                expected_split_manifest_sha256=split_sha,
                expected_runtime="onnx_int8",
                expected_train_fit_ids_sha256=train_fit_sha,
                expected_fold_ids_sha256=fold_hashes,
                expected_label_names=label_names,
            )
            if rt_ok:
                policy_int8 = pol_i_doc
                temp_int8 = t_i

        from .policy_core import build_queue_lookup

        ql = build_queue_lookup(id2label, qm)
        gate_res = evaluate_int8_parity_gate(
            val_eval_inputs["fp32_logits"],
            val_eval_inputs["int8_logits"],
            val_eval_inputs["labels"],
            queue_lookup=ql,
            policy_fp32=policy_fp32,
            temp_fp32=temp_fp32,
            head_check_result={"passed": int8_head_ok},
            runtime_oof_provenance=(
                {"verified": True, "split": "train_fit", "runtime": "onnx_int8"} if rt_ok else None
            ),
            temp_int8=temp_int8,
            policy_int8=policy_int8,
        )
        cal_source = (
            policy_int8_path.name
            if (gate_res["selected_runtime"] == "onnx_int8" and policy_int8_path is not None)
            else policy_fp32_path.name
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
            calibration_source=cal_source,
            schema_path=contract_root / "schemas/active_model.schema.json",
            provenance="measured" if require_measured_policy else "illustrative",
            artifact_root=stage_dir,
        )
        atomic_write_json(stage_dir / "active_model.json", active_doc)
        rel_files = ["active_model.json", "onnx/model_fp32.onnx"]
        if int8_present:
            rel_files.append("onnx/model_int8.onnx")
        rel_files.extend(f"tokenizer/{f}" for f in REQUIRED_TOKENIZER_FILES)
        build_artifact_manifest(stage_dir, rel_files)
        verify_artifact_manifest(stage_dir / "MANIFEST.sha256", stage_dir)
        os.replace(stage_dir, out_dir)
        return {
            "out_dir": str(out_dir),
            "selected_runtime": gate_res["selected_runtime"],
            "fallback_reason": gate_res["fallback_reason"],
            "calibration_source": cal_source,
            "runtime_oof_verified": rt_ok,
        }
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
