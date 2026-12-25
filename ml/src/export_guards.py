"""Fail-closed approval, policy, runtime-identity, graph-signature, and fold-OOF guards (Issue #6).

Pure CPU helpers with zero hardcoded measured hashes, fold choices, or approvals.
Kept standalone-importable on ml/06-onnx-export without cross-branch imports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator

if __package__ in (None, ""):
    from contracts_io import load_json, sha256_file, sha256_json
else:
    from .contracts_io import load_json, sha256_file, sha256_json

PINNED_BASE_MODEL = "distilbert/distilbert-base-uncased"
PINNED_BASE_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
REQUIRED_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
ALLOWED_MODEL_NAMES = frozenset({"baseline", "tuned"})
TIERS = ("HIGH", "MEDIUM", "LOW")
EXPECTED_NUM_LABELS = 77
EXPECTED_N_FOLDS = 5
REQUIRED_GRAPH_INPUTS = frozenset({"input_ids", "attention_mask"})
REQUIRED_GRAPH_OUTPUTS = frozenset({"logits"})


class ExportGuardError(ValueError):
    """Raised when any approval, policy, runtime, graph, or fold-OOF guard fails."""


def require_strict_int(value: Any, field: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExportGuardError(f"{field} must be an integer (bool rejected).")
    if min_value is not None and value < min_value:
        raise ExportGuardError(f"{field} must be >= {min_value}, got {value}.")
    return value


def require_hex64(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise ExportGuardError(f"{field} must be a 64-char lowercase hex SHA-256.")
    return value


def _require_nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExportGuardError(f"{field} must be a non-empty string.")
    return value


def _require_finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExportGuardError(f"{field} must be numeric.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ExportGuardError(f"{field} must be finite.")
    return fval


def validate_policy_document_strict(
    policy: Mapping[str, Any],
    *,
    schema_path: Path | str,
    field: str,
    expected_model_name: str | None = None,
    expected_model_version: str | None = None,
    expected_split_manifest_sha256: str | None = None,
    require_measured: bool = True,
) -> float:
    """Validate policy JSON against frozen routing_policy.schema.json plus semantic invariants."""
    if not isinstance(policy, Mapping):
        raise ExportGuardError(f"{field} must be a JSON object.")
    schema = load_json(schema_path)
    errors = sorted(Draft202012Validator(schema).iter_errors(policy), key=lambda e: list(e.path))
    if errors:
        raise ExportGuardError(f"{field} schema error: {errors[0].message}")

    model_version = _require_nonempty_str(policy.get("model_version"), f"{field}.model_version")
    if expected_model_name is not None:
        if expected_model_name not in ALLOWED_MODEL_NAMES:
            raise ExportGuardError(f"Invalid expected_model_name: {expected_model_name!r}.")
        prefix = f"{expected_model_name}-"
        if not model_version.startswith(prefix):
            raise ExportGuardError(
                f"{field}.model_version {model_version!r} does not match role {expected_model_name!r}."
            )
    if expected_model_version is not None and model_version != expected_model_version:
        raise ExportGuardError(
            f"{field}.model_version mismatch: got {model_version!r}, expected {expected_model_version!r}."
        )

    for tier in TIERS:
        thr = policy["tier_thresholds"][tier]
        if float(thr["assist_min_p1"]) > float(thr["auto_min_p1"]):
            raise ExportGuardError(f"{field}.tier_thresholds.{tier}: assist_min_p1 > auto_min_p1.")

    cal = policy["calibration"]
    temp = _require_finite_number(cal.get("temperature"), f"{field}.calibration.temperature")
    if temp <= 0.0:
        raise ExportGuardError(f"{field}.calibration.temperature must be > 0.")
    if cal.get("fit_split") != "train_fit":
        raise ExportGuardError(f"{field}.calibration.fit_split must be 'train_fit'.")

    oos = policy["oos_guardrail"]
    e_temp = _require_finite_number(
        oos.get("energy_temperature"), f"{field}.oos_guardrail.energy_temperature"
    )
    e_q = _require_finite_number(
        oos.get("threshold_quantile"), f"{field}.oos_guardrail.threshold_quantile"
    )
    _require_finite_number(oos.get("energy_threshold"), f"{field}.oos_guardrail.energy_threshold")
    if oos.get("fit_split") != "train_fit":
        raise ExportGuardError(f"{field}.oos_guardrail.fit_split must be 'train_fit'.")

    splits = policy["splits"]
    if (
        splits.get("calibration_split") != "train_fit"
        or splits.get("threshold_fit_split") != "train_fit"
        or splits.get("selection_split") != "val"
    ):
        raise ExportGuardError(f"{field}.splits roles violate frozen train_fit/val protocol.")

    if require_measured:
        if policy.get("provenance") != "measured":
            raise ExportGuardError(
                f"{field} provenance must be 'measured' (illustrative template rejected)."
            )
        if cal.get("fit_source") != "oof":
            raise ExportGuardError(f"{field}.calibration.fit_source must be 'oof'.")
        if e_temp != 1.0:
            raise ExportGuardError(
                f"{field}.oos_guardrail.energy_temperature must be 1.0, got {e_temp}."
            )
        if e_q != 0.95:
            raise ExportGuardError(
                f"{field}.oos_guardrail.threshold_quantile must be 0.95, got {e_q}."
            )
        p_split_sha = require_hex64(
            splits.get("split_manifest_sha256"), f"{field}.splits.split_manifest_sha256"
        )
        if (
            expected_split_manifest_sha256 is not None
            and p_split_sha != expected_split_manifest_sha256
        ):
            raise ExportGuardError(
                f"{field}.splits.split_manifest_sha256 mismatch: got {p_split_sha}."
            )
    return temp


def validate_policy_runtime_record(
    record: Mapping[str, Any] | None,
    *,
    policy_path: Path,
    expected_runtime: str,
    expected_model_name: str,
    expected_model_version: str,
    expected_model_sha256: str,
    expected_graph_sha256: str,
    expected_split_manifest_sha256: str,
    expected_oof_sha256: str | None = None,
    require_measured: bool = True,
) -> dict[str, Any]:
    """Validate separate runtime-identity record linked to policy bytes, fit inputs, and model."""
    if not isinstance(record, Mapping):
        raise ExportGuardError("Missing separate policy runtime identity record.")
    if not policy_path.is_file() or policy_path.is_symlink():
        raise ExportGuardError(f"Policy file missing or symlink: {policy_path}")
    actual_policy_sha = sha256_file(policy_path)
    if record.get("policy_sha256") != actual_policy_sha:
        raise ExportGuardError("Policy runtime record policy_sha256 does not match policy bytes.")
    if record.get("runtime") != expected_runtime:
        raise ExportGuardError(
            f"Policy runtime mismatch: got {record.get('runtime')!r}, expected {expected_runtime!r}."
        )
    if record.get("model_name") != expected_model_name:
        raise ExportGuardError(
            f"Policy runtime model_name mismatch: got {record.get('model_name')!r}."
        )
    if record.get("model_version") != expected_model_version:
        raise ExportGuardError(
            f"Policy runtime model_version mismatch: got {record.get('model_version')!r}."
        )
    if record.get("model_sha256") != expected_model_sha256:
        raise ExportGuardError("Policy runtime model_sha256 mismatch.")
    if record.get("graph_sha256") != expected_graph_sha256:
        raise ExportGuardError("Policy runtime graph_sha256 mismatch.")
    if record.get("split_manifest_sha256") != expected_split_manifest_sha256:
        raise ExportGuardError("Policy runtime split_manifest_sha256 mismatch.")
    fit_inputs = record.get("fit_inputs")
    if not isinstance(fit_inputs, Mapping):
        raise ExportGuardError("Policy runtime record missing fit_inputs.")
    if fit_inputs.get("fit_source") != "oof" or fit_inputs.get("fit_split") != "train_fit":
        raise ExportGuardError("Policy runtime fit_inputs must specify oof on train_fit.")
    oof_sha = require_hex64(fit_inputs.get("oof_artifact_sha256"), "fit_inputs.oof_artifact_sha256")
    if expected_oof_sha256 is not None and oof_sha != expected_oof_sha256:
        raise ExportGuardError("Policy runtime fit_inputs.oof_artifact_sha256 mismatch.")
    if require_measured and record.get("provenance") != "measured":
        raise ExportGuardError("Policy runtime record provenance must be 'measured'.")
    return {
        "policy_sha256": actual_policy_sha,
        "runtime": expected_runtime,
        "oof_artifact_sha256": oof_sha,
    }


def validate_approved_run_record(
    approval: Mapping[str, Any] | None,
    *,
    descriptor: Mapping[str, Any],
    expected_model_version: str,
    expected_training_rung: int,
    expected_label_map_sha256: str,
    expected_split_manifest_sha256: str,
    expected_config_sha256: str,
) -> dict[str, Any]:
    """Verify separate trusted local release approval record against checkpoint descriptor."""
    if not isinstance(approval, Mapping):
        raise ExportGuardError(
            "Blocked: missing trusted approved run record for checkpoint identity."
        )
    if approval.get("status") != "approved":
        raise ExportGuardError(
            f"Blocked: run record status must be 'approved', got {approval.get('status')!r}."
        )
    _require_nonempty_str(approval.get("approved_by"), "approval.approved_by")
    model_name = str(descriptor.get("model_name") or "")
    if approval.get("model_name") != model_name:
        raise ExportGuardError("Approval record model_name mismatch.")
    if approval.get("model_version") != expected_model_version:
        raise ExportGuardError("Approval record model_version mismatch.")
    app_rung = require_strict_int(
        approval.get("training_rung"), "approval.training_rung", min_value=0
    )
    if app_rung != expected_training_rung:
        raise ExportGuardError("Approval record training_rung mismatch.")
    fold = require_strict_int(approval.get("fold"), "approval.fold", min_value=0)
    if fold >= EXPECTED_N_FOLDS:
        raise ExportGuardError(f"Approval record fold out of range 0..4: {fold}.")
    if descriptor.get("fold") is not None and descriptor.get("fold") != fold:
        raise ExportGuardError("Approval record fold does not match descriptor fold.")
    run_key = _require_nonempty_str(approval.get("run_key"), "approval.run_key")
    if descriptor.get("run_key") is not None and descriptor.get("run_key") != run_key:
        raise ExportGuardError("Approval record run_key does not match descriptor run_key.")
    if approval.get("selection") != "fixed_final":
        raise ExportGuardError("Approval record selection must be 'fixed_final'.")
    cfg_ep = require_strict_int(
        approval.get("configured_epochs"), "approval.configured_epochs", min_value=1
    )
    done_ep = require_strict_int(
        approval.get("epochs_completed"), "approval.epochs_completed", min_value=1
    )
    best_ep = require_strict_int(approval.get("best_epoch"), "approval.best_epoch", min_value=1)
    if not (cfg_ep == done_ep == best_ep):
        raise ExportGuardError(
            "Approval record requires configured_epochs == epochs_completed == best_epoch."
        )
    if approval.get("checkpoint_sha256") != descriptor.get("checkpoint_sha256"):
        raise ExportGuardError("Approval record checkpoint_sha256 mismatch.")
    if approval.get("config_sha256") != expected_config_sha256:
        raise ExportGuardError("Approval record config_sha256 mismatch.")
    if approval.get("split_manifest_sha256") != expected_split_manifest_sha256:
        raise ExportGuardError("Approval record split_manifest_sha256 mismatch.")
    if approval.get("label_map_sha256") != expected_label_map_sha256:
        raise ExportGuardError("Approval record label_map_sha256 mismatch.")
    if approval.get("base_model") != PINNED_BASE_MODEL:
        raise ExportGuardError("Approval record base_model mismatch.")
    if approval.get("base_model_revision") != PINNED_BASE_REVISION:
        raise ExportGuardError("Approval record base_model_revision mismatch.")
    app_tok = approval.get("tokenizer_files_sha256")
    desc_tok = descriptor.get("tokenizer_files_sha256")
    if not isinstance(app_tok, Mapping) or not isinstance(desc_tok, Mapping):
        raise ExportGuardError("Approval record missing tokenizer_files_sha256.")
    for fname in REQUIRED_TOKENIZER_FILES:
        if app_tok.get(fname) != desc_tok.get(fname):
            raise ExportGuardError(f"Approval record tokenizer hash mismatch for {fname}.")
    return {"fold": fold, "run_key": run_key, "model_name": model_name}


def validate_graph_signature(
    result: Mapping[str, Any] | None,
    *,
    graph_path: Path,
    field: str,
) -> str:
    """Verify real staged-graph identity, IO signature, and strict head_check.passed is True."""
    if not graph_path.is_file() or graph_path.is_symlink():
        raise ExportGuardError(f"{field} graph file missing or symlink: {graph_path}")
    if not isinstance(result, Mapping):
        raise ExportGuardError(f"{field} returned invalid metadata.")
    if result.get("head_check", {}).get("passed") is not True:
        raise ExportGuardError(f"{field} classifier head verification failed.")
    actual_sha = sha256_file(graph_path)
    if result.get("graph_sha256") != actual_sha:
        raise ExportGuardError(f"{field} graph_sha256 does not match staged graph bytes.")
    inputs = result.get("input_names")
    outputs = result.get("output_names")
    if not isinstance(inputs, Sequence) or isinstance(inputs, (str, bytes)):
        raise ExportGuardError(f"{field} missing input_names signature.")
    if not isinstance(outputs, Sequence) or isinstance(outputs, (str, bytes)):
        raise ExportGuardError(f"{field} missing output_names signature.")
    if not REQUIRED_GRAPH_INPUTS.issubset({str(x) for x in inputs}):
        raise ExportGuardError(f"{field} input signature missing required inputs.")
    if not REQUIRED_GRAPH_OUTPUTS.issubset({str(x) for x in outputs}):
        raise ExportGuardError(f"{field} output signature missing required 'logits'.")
    return actual_sha


def validate_fold_oof_records(
    fold_records: Any,
    *,
    pooled_logits: np.ndarray,
    pooled_labels: np.ndarray,
    pooled_ids: list[str],
    pooled_folds: np.ndarray,
    pooled_label_names: list[str],
    expected_fold_ids_sha256: Mapping[str, str],
    expected_serving_model_sha256: str,
    expected_serving_graph_sha256: str,
    expected_serving_fold: int | None = None,
    expected_supervised_labels_by_id: Mapping[str, int] | None = None,
) -> bool:
    """Verify per-fold checkpoints, graphs, provenance hashes, and exact NPZ slices vs pooled OOF."""
    expected_keys = {str(k) for k in range(EXPECTED_N_FOLDS)}
    if not isinstance(fold_records, Mapping) or set(fold_records.keys()) != expected_keys:
        return False

    pooled_idx = {eid: idx for idx, eid in enumerate(pooled_ids)}
    seen_ckpts: set[str] = set()
    seen_graphs: set[str] = set()
    seen_run_keys: set[str] = set()
    seen_fit_shas: set[str] = set()
    seen_hold_shas: set[str] = set()
    seen_pred_shas: set[str] = set()
    all_ids_set = set(pooled_ids)

    try:
        for k in range(EXPECTED_N_FOLDS):
            rec = fold_records[str(k)]
            if not isinstance(rec, Mapping):
                return False
            if require_strict_int(rec.get("fold"), f"fold_records.{k}.fold", min_value=0) != k:
                return False
            run_key = _require_nonempty_str(rec.get("run_key"), f"fold_records.{k}.run_key")
            ckpt_sha = require_hex64(
                rec.get("checkpoint_sha256"), f"fold_records.{k}.checkpoint_sha256"
            )
            graph_sha = require_hex64(rec.get("graph_sha256"), f"fold_records.{k}.graph_sha256")
            fit_sha = require_hex64(rec.get("fit_ids_sha256"), f"fold_records.{k}.fit_ids_sha256")
            hold_sha = require_hex64(
                rec.get("holdout_ids_sha256"), f"fold_records.{k}.holdout_ids_sha256"
            )
            pred_sha = require_hex64(
                rec.get("predictions_sha256"), f"fold_records.{k}.predictions_sha256"
            )

            # Reject repeated or swapped identities across the 5 distinct folds.
            for seen, val in (
                (seen_ckpts, ckpt_sha),
                (seen_graphs, graph_sha),
                (seen_run_keys, run_key),
                (seen_fit_shas, fit_sha),
                (seen_hold_shas, hold_sha),
                (seen_pred_shas, pred_sha),
            ):
                if val in seen:
                    return False
                seen.add(val)

            if hold_sha != expected_fold_ids_sha256.get(str(k)):
                return False
            # Serving fold may legitimately match the serving artifact; other folds must not.
            if expected_serving_fold is not None:
                if k == expected_serving_fold:
                    if (
                        ckpt_sha != expected_serving_model_sha256
                        or graph_sha != expected_serving_graph_sha256
                    ):
                        return False
                elif (
                    ckpt_sha == expected_serving_model_sha256
                    or graph_sha == expected_serving_graph_sha256
                ):
                    return False

            pred_path = Path(str(rec.get("predictions_npz_path") or ""))
            if not pred_path.is_file() or pred_path.is_symlink():
                return False
            if sha256_file(pred_path) != pred_sha:
                return False

            with np.load(pred_path, allow_pickle=False) as far:
                for req in ("logits", "labels", "ids", "label_names"):
                    if req not in far.files:
                        return False
                fz = np.asarray(far["logits"])
                fy = np.asarray(far["labels"])
                fids = [str(x) for x in far["ids"].tolist()]
                fnames = [str(x) for x in far["label_names"].tolist()]

            if fnames != pooled_label_names or len(fids) == 0 or len(fids) != len(set(fids)):
                return False
            if fz.ndim != 2 or fz.shape != (len(fids), EXPECTED_NUM_LABELS) or fz.dtype.kind != "f":
                return False
            if not np.all(np.isfinite(fz)) or fy.ndim != 1 or len(fy) != len(fids):
                return False
            if sha256_json(fids) != hold_sha:
                return False
            # Complement fit_ids must match fit_ids_sha256 (disjointness proof).
            hold_set = set(fids)
            fit_ids_sorted = sorted(all_ids_set - hold_set)
            if (
                sha256_json(fit_ids_sorted) != fit_sha
                and sha256_json([eid for eid in pooled_ids if eid not in hold_set]) != fit_sha
            ):
                return False

            idxs = [pooled_idx[eid] for eid in fids]
            if not np.all(pooled_folds[idxs] == k):
                return False
            if not np.array_equal(fy.astype(np.int64), pooled_labels[idxs].astype(np.int64)):
                return False
            if not np.array_equal(fz.astype(np.float64), pooled_logits[idxs].astype(np.float64)):
                return False

            if expected_supervised_labels_by_id is not None:
                for i, eid in enumerate(fids):
                    if expected_supervised_labels_by_id.get(eid) != int(fy[i]):
                        return False
    except Exception:
        return False

    return True


def verify_replay_binding(
    replay: Mapping[str, Any] | None,
    *,
    fp32_graph_sha: str,
    int8_graph_sha: str | None,
    val_ids_sha: str,
    labels: np.ndarray,
    label_map_sha: str,
    tokenizer_files_sha256: Mapping[str, str],
    fp32_logits: np.ndarray,
    int8_logits: np.ndarray | None,
) -> bool:
    """Bind val IDs, labels, tokenizer/label_map digests, and logits to staged graph SHAs."""
    if not isinstance(replay, Mapping):
        return False
    if (
        replay.get("fp32_graph_sha256") != fp32_graph_sha
        or replay.get("val_ids_sha256") != val_ids_sha
        or replay.get("label_map_sha256") != label_map_sha
        or replay.get("tokenizer_files_sha256") != dict(tokenizer_files_sha256)
    ):
        return False
    lbl_dig = sha256_json(np.asarray(labels, dtype=np.int64).tolist())
    fp_dig = sha256_json(np.asarray(fp32_logits, dtype=np.float64).tolist())
    if replay.get("labels_sha256") != lbl_dig or replay.get("fp32_logits_sha256") != fp_dig:
        return False
    if int8_graph_sha is not None and int8_logits is not None:
        in_dig = sha256_json(np.asarray(int8_logits, dtype=np.float64).tolist())
        return (
            replay.get("int8_graph_sha256") == int8_graph_sha
            and replay.get("int8_logits_sha256") == in_dig
        )
    return replay.get("int8_graph_sha256") in (None, "") and replay.get("int8_logits_sha256") in (
        None,
        "",
    )


def fp32_only_gate_result(
    fp32_logits: np.ndarray,
    labels: np.ndarray,
    *,
    temp_fp32: float,
    fallback_reason: str,
    macro_f1_drop_max: float = 0.005,
    ece_increase_max: float = 0.015,
) -> dict[str, Any]:
    """Compute genuine FP32-only metrics without fabricating INT8 placeholders."""
    from sklearn.metrics import f1_score

    if __package__ in (None, ""):
        from eval_metrics import compute_ece_equal_width, softmax_fp64
    else:
        from .eval_metrics import compute_ece_equal_width, softmax_fp64

    zf = np.asarray(fp32_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pf = softmax_fp64(zf, temperature=temp_fp32)
    pred_f = np.argmax(pf, axis=1)
    all_cls = list(range(EXPECTED_NUM_LABELS))
    return {
        "selected_runtime": "onnx_fp32",
        "fallback_reason": fallback_reason,
        "parity_gate": {
            "macro_f1_drop_max": macro_f1_drop_max,
            "ece_increase_max": ece_increase_max,
            "passed": False,
            "macro_f1_drop": None,
            "ece_increase": None,
            "gate_split": "val",
        },
        "fp32_metrics": {
            "macro_f1": float(
                f1_score(y, pred_f, labels=all_cls, average="macro", zero_division=0)
            ),
            "ece15": compute_ece_equal_width(pf, y, n_bins=15),
            "accuracy_top1": float(np.mean(pred_f == y)),
        },
        "int8_metrics": None,
        "fixed_policy": {"status": "unmeasured_int8_unavailable"},
        "runtime_calibrated": {"status": "unmeasured_int8_unavailable"},
    }
