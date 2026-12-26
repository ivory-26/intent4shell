"""OOS detector signal bake-off on identical row IDs (Issue #5).

Compares Energy (raw T=1), MaxLogit, MSP, normalized entropy, and margin with frozen
higher=more-OOS-like orientation. Rejects non-finite thresholds/temperatures and unknown splits.
Provides a strict eval_summary.schema.json OosBlock adapter.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

if __package__ in (None, ""):
    from contracts_io import sha256_json
    from eval_metrics import compute_energy_scores, softmax_fp64
else:
    from .contracts_io import sha256_json
    from .eval_metrics import compute_energy_scores, softmax_fp64

ALLOWED_BAKEOFF_SPLITS = frozenset({"probe_calib", "probe_eval", "val_synthetic_fixture"})
# Per docs/EVALUATION.md and ADR-0003, operating energy threshold must derive from train_fit OOF only.
ALLOWED_THRESHOLD_FIT_SPLITS = frozenset({"train_fit", "oof"})
REQUIRED_DETECTORS = (
    "energy_raw_t1",
    "neg_max_logit",
    "neg_msp",
    "entropy_norm",
    "neg_margin",
)
DETECTOR_TO_SCHEMA_SIGNAL = {
    "energy_raw_t1": "energy",
    "neg_max_logit": "max_logit",
    "neg_msp": "msp",
    "entropy_norm": "entropy",
    "neg_margin": "margin",
}


def _require_hex64(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise ValueError(f"{name} must be a 64-char lowercase hex SHA-256.")
    return value


def _require_finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number, got bool {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def _validate_row_ids(row_ids: Sequence[str], *, expected_len: int, group_name: str) -> list[str]:
    if len(row_ids) != expected_len:
        raise ValueError(
            f"{group_name} length {len(row_ids)} does not match logits rows {expected_len}."
        )
    out: list[str] = []
    seen: set[str] = set()
    for idx, rid in enumerate(row_ids):
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError(f"{group_name}[{idx}] must be a non-empty string.")
        if rid in seen:
            raise ValueError(f"Duplicate ID {rid!r} detected in {group_name}.")
        seen.add(rid)
        out.append(rid)
    return out


def _validate_label_order(
    labels_id: Sequence[str] | None,
    labels_oos: Sequence[str] | None,
    *,
    num_classes: int,
) -> None:
    if (labels_id is None) != (labels_oos is None):
        raise ValueError("Provide both id_label_order and oos_label_order or neither.")
    if labels_id is None or labels_oos is None:
        return
    if len(labels_id) != num_classes or len(labels_oos) != num_classes:
        raise ValueError("Label order length must match logits class dimension.")
    if list(labels_id) != list(labels_oos):
        raise ValueError("Class label order mismatch between ID and OOS logits.")


def compute_oos_signal_scores(
    raw_logits: np.ndarray, *, temperature: float = 1.0
) -> dict[str, np.ndarray]:
    """Compute all 5 OOS scores oriented so HIGHER = MORE OOS-LIKE."""
    temp = _require_finite_float(temperature, name="temperature")
    if temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}.")
    z = np.asarray(raw_logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] < 2:
        raise ValueError("raw_logits must be a non-empty 2D array [N, C>=2].")
    if not np.all(np.isfinite(z)):
        raise ValueError("Non-finite values in raw_logits.")
    probs = softmax_fp64(z, temperature=temp)
    order = np.argsort(-probs, axis=1, kind="mergesort")
    rows = np.arange(z.shape[0])
    p1 = probs[rows, order[:, 0]]
    p2 = probs[rows, order[:, 1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 0.0, np.log(probs), 0.0)
    h_norm = -np.sum(probs * log_p, axis=1) / math.log(z.shape[1])
    return {
        "energy_raw_t1": compute_energy_scores(z),
        "neg_max_logit": -np.max(z, axis=1),
        "neg_msp": -p1,
        "entropy_norm": h_norm,
        "neg_margin": -(p1 - p2),
    }


def evaluate_detector(
    id_scores: np.ndarray,
    oos_scores: np.ndarray,
    *,
    operating_threshold: float,
    orientation: str = "higher_is_oos",
) -> dict[str, Any]:
    """Compute AUROC, both FPR@95%TPR orientations, TPR@1%FPR, ID flag rate, and OOS recall."""
    if orientation != "higher_is_oos":
        raise ValueError("Only 'higher_is_oos' orientation is permitted in the frozen bake-off.")
    thr = _require_finite_float(operating_threshold, name="operating_threshold")
    s_id = np.asarray(id_scores, dtype=np.float64)
    s_oos = np.asarray(oos_scores, dtype=np.float64)
    if s_id.ndim != 1 or s_oos.ndim != 1:
        raise ValueError("Score arrays must be 1D.")
    if not (np.all(np.isfinite(s_id)) and np.all(np.isfinite(s_oos))):
        raise ValueError("Non-finite values in detector scores.")

    n_id, n_oos = len(s_id), len(s_oos)
    id_flag_rate = float(np.mean(s_id > thr)) if n_id > 0 else None
    oos_recall = float(np.mean(s_oos > thr)) if n_oos > 0 else None

    if n_id == 0 or n_oos == 0:
        return {
            "n_id": n_id,
            "n_oos": n_oos,
            "operating_threshold": thr,
            "operator": "strict_gt",
            "auroc": None,
            "fpr_at_95_tpr_oos_positive": None,
            "fpr_at_95_tpr_id_positive": None,
            "tpr_at_1_fpr_oos_positive": None,
            "id_flag_rate": id_flag_rate,
            "oos_recall_at_threshold": oos_recall,
        }

    y_true = np.concatenate([np.zeros(n_id, dtype=np.int64), np.ones(n_oos, dtype=np.int64)])
    scores = np.concatenate([s_id, s_oos])
    auroc = float(roc_auc_score(y_true, scores))

    fpr_a, tpr_a, _ = roc_curve(y_true, scores, drop_intermediate=False)
    idx_95_a = np.where(tpr_a >= 0.95)[0]
    fpr95_oos = float(fpr_a[idx_95_a[0]]) if len(idx_95_a) else None
    idx_1_a = np.where(fpr_a <= 0.01)[0]
    tpr1_oos = float(np.max(tpr_a[idx_1_a])) if len(idx_1_a) else 0.0

    y_id_pos = 1 - y_true
    fpr_b, tpr_b, _ = roc_curve(y_id_pos, -scores, drop_intermediate=False)
    idx_95_b = np.where(tpr_b >= 0.95)[0]
    fpr95_id = float(fpr_b[idx_95_b[0]]) if len(idx_95_b) else None

    return {
        "n_id": n_id,
        "n_oos": n_oos,
        "operating_threshold": thr,
        "operator": "strict_gt",
        "auroc": auroc,
        "fpr_at_95_tpr_oos_positive": fpr95_oos,
        "fpr_at_95_tpr_id_positive": fpr95_id,
        "tpr_at_1_fpr_oos_positive": tpr1_oos,
        "id_flag_rate": id_flag_rate,
        "oos_recall_at_threshold": oos_recall,
    }


def run_oos_bakeoff(
    *,
    id_logits: np.ndarray,
    oos_logits: np.ndarray,
    operating_thresholds: Mapping[str, float],
    temperature: float = 1.0,
    evaluation_split_name: str,
    allow_heldout_eval: bool = False,  # Deprecated and ignored; probe_eval always requires run_authorized_probe_eval_bakeoff.
    id_row_ids: Sequence[str] | None = None,
    oos_row_ids: Sequence[str] | None = None,
    expected_num_classes: int | None = None,
    id_label_order: Sequence[str] | None = None,
    oos_label_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run all 5 detectors on identical ID/OOS rows using pre-fitted thresholds (no tuning)."""
    if (
        not isinstance(evaluation_split_name, str)
        or evaluation_split_name not in ALLOWED_BAKEOFF_SPLITS
    ):
        raise ValueError(
            f"Invalid evaluation_split_name {evaluation_split_name!r}; "
            f"expected one of {sorted(ALLOWED_BAKEOFF_SPLITS)}."
        )
    if not isinstance(allow_heldout_eval, bool):
        raise ValueError("allow_heldout_eval must be a bool.")
    if evaluation_split_name == "probe_eval":
        raise PermissionError(
            "Refusing to score reserved probe_eval via run_oos_bakeoff; "
            "use run_authorized_probe_eval_bakeoff with a verified post-freeze authorization context."
        )
    z_id = np.asarray(id_logits, dtype=np.float64)
    z_oos = np.asarray(oos_logits, dtype=np.float64)
    if z_id.ndim != 2 or z_oos.ndim != 2:
        raise ValueError("id_logits and oos_logits must be 2D arrays [N, C].")
    if z_id.shape[1] != z_oos.shape[1]:
        raise ValueError(
            f"Class dimension mismatch between ID ({z_id.shape[1]}) and OOS ({z_oos.shape[1]})."
        )
    if expected_num_classes is not None and z_id.shape[1] != expected_num_classes:
        raise ValueError(f"Expected {expected_num_classes} classes, got {z_id.shape[1]}.")
    _validate_label_order(id_label_order, oos_label_order, num_classes=z_id.shape[1])
    if (id_row_ids is None) != (oos_row_ids is None):
        raise ValueError("Provide both id_row_ids and oos_row_ids or neither.")
    if id_row_ids is not None and oos_row_ids is not None:
        clean_id = _validate_row_ids(
            id_row_ids, expected_len=z_id.shape[0], group_name="id_row_ids"
        )
        clean_oos = _validate_row_ids(
            oos_row_ids, expected_len=z_oos.shape[0], group_name="oos_row_ids"
        )
        overlap = set(clean_id).intersection(clean_oos)
        if overlap:
            raise ValueError(f"ID/OOS row overlap detected ({len(overlap)} shared ID(s)).")
    id_sig = compute_oos_signal_scores(z_id, temperature=temperature)
    oos_sig = compute_oos_signal_scores(z_oos, temperature=temperature)
    results: dict[str, Any] = {}
    for name in sorted(id_sig.keys()):
        if name not in operating_thresholds:
            raise ValueError(f"Missing pre-fitted operating threshold for detector {name!r}.")
        thr_val = _require_finite_float(
            operating_thresholds[name], name=f"operating_thresholds[{name!r}]"
        )
        results[name] = evaluate_detector(id_sig[name], oos_sig[name], operating_threshold=thr_val)
    return {
        "split": evaluation_split_name,
        "temperature_for_prob_signals": float(temperature),
        "energy_temperature": 1.0,
        "orientation": "higher_is_oos",
        "synthetic_directional_only": True,
        "mahalanobis_run": False,
        "detectors": results,
    }


def _validate_probe_eval_authorization(
    authorization: Mapping[str, Any] | None,
    *,
    expected_freeze_sha256: str,
    expected_split_manifest_sha256: str,
    expected_oos_probe_csv_sha256: str,
    expected_policy_sha256: str,
) -> dict[str, str]:
    if not isinstance(authorization, Mapping):
        raise PermissionError("Denied: missing post-freeze OOS evaluation authorization context.")
    if authorization.get("status") != "authorized":
        raise PermissionError(
            f"Denied: authorization status must be 'authorized', got {authorization.get('status')!r}."
        )
    if authorization.get("purpose") != "post_freeze_oos_probe_eval":
        raise PermissionError("Denied: authorization purpose must be 'post_freeze_oos_probe_eval'.")
    captain = str(authorization.get("release_captain") or "").strip()
    if not captain:
        raise PermissionError("Denied: authorization missing release_captain.")
    bindings = {
        "freeze_sha256": _require_hex64(expected_freeze_sha256, name="expected_freeze_sha256"),
        "split_manifest_sha256": _require_hex64(
            expected_split_manifest_sha256, name="expected_split_manifest_sha256"
        ),
        "oos_probe_csv_sha256": _require_hex64(
            expected_oos_probe_csv_sha256, name="expected_oos_probe_csv_sha256"
        ),
        "policy_sha256": _require_hex64(expected_policy_sha256, name="expected_policy_sha256"),
    }
    for field, exp_val in bindings.items():
        got_val = authorization.get(field)
        if got_val != exp_val:
            raise PermissionError(f"Denied: authorization {field} mismatch.")
    return {"release_captain": captain, **bindings}


def run_authorized_probe_eval_bakeoff(
    *,
    id_logits: np.ndarray,
    oos_logits: np.ndarray,
    id_row_ids: Sequence[str],
    oos_row_ids: Sequence[str],
    expected_id_ids_sha256: str,
    expected_oos_ids_sha256: str,
    id_label_order: Sequence[str],
    oos_label_order: Sequence[str],
    expected_label_order: Sequence[str],
    operating_thresholds: Mapping[str, float],
    threshold_fit_split: str,
    temperature: float,
    authorization: Mapping[str, Any] | None,
    expected_freeze_sha256: str,
    expected_split_manifest_sha256: str,
    expected_oos_probe_csv_sha256: str,
    expected_policy_sha256: str,
) -> dict[str, Any]:
    """Fail-closed entry point for real post-freeze probe_eval OOS bake-off scoring."""
    auth_meta = _validate_probe_eval_authorization(
        authorization,
        expected_freeze_sha256=expected_freeze_sha256,
        expected_split_manifest_sha256=expected_split_manifest_sha256,
        expected_oos_probe_csv_sha256=expected_oos_probe_csv_sha256,
        expected_policy_sha256=expected_policy_sha256,
    )
    fit_split = (
        str(threshold_fit_split or "").strip() if isinstance(threshold_fit_split, str) else ""
    )
    if fit_split not in ALLOWED_THRESHOLD_FIT_SPLITS:
        raise ValueError(
            f"Invalid threshold_fit_split {threshold_fit_split!r}; "
            f"expected one of {sorted(ALLOWED_THRESHOLD_FIT_SPLITS)} "
            "(val, test, probe_eval, probe_calib, event_day_input, and unknown values are forbidden)."
        )
    exp_labels = list(expected_label_order)
    if len(exp_labels) != 77:
        raise ValueError(
            f"expected_label_order must have exactly 77 labels, got {len(exp_labels)}."
        )
    z_id = np.asarray(id_logits, dtype=np.float64)
    z_oos = np.asarray(oos_logits, dtype=np.float64)
    if z_id.ndim != 2 or z_oos.ndim != 2:
        raise ValueError("id_logits and oos_logits must be 2D arrays [N, 77].")
    if z_id.shape[1] != 77 or z_oos.shape[1] != 77:
        raise ValueError(f"Expected 77-class logits, got ID={z_id.shape[1]}, OOS={z_oos.shape[1]}.")
    _validate_label_order(id_label_order, oos_label_order, num_classes=77)
    if list(id_label_order) != exp_labels:
        raise ValueError("Label order does not match canonical expected_label_order.")

    clean_id = _validate_row_ids(id_row_ids, expected_len=z_id.shape[0], group_name="id_row_ids")
    clean_oos = _validate_row_ids(
        oos_row_ids, expected_len=z_oos.shape[0], group_name="oos_row_ids"
    )
    if set(clean_id).intersection(clean_oos):
        raise ValueError("ID/OOS row overlap detected.")
    exp_id_sha = _require_hex64(expected_id_ids_sha256, name="expected_id_ids_sha256")
    exp_oos_sha = _require_hex64(expected_oos_ids_sha256, name="expected_oos_ids_sha256")
    if sha256_json(clean_id) != exp_id_sha:
        raise ValueError("id_row_ids canonical SHA-256 mismatch.")
    if sha256_json(clean_oos) != exp_oos_sha:
        raise ValueError("oos_row_ids canonical SHA-256 mismatch.")

    id_sig = compute_oos_signal_scores(z_id, temperature=temperature)
    oos_sig = compute_oos_signal_scores(z_oos, temperature=temperature)
    results: dict[str, Any] = {}
    for name in REQUIRED_DETECTORS:
        if name not in operating_thresholds:
            raise ValueError(f"Missing pre-fitted operating threshold for detector {name!r}.")
        thr_val = _require_finite_float(
            operating_thresholds[name], name=f"operating_thresholds[{name!r}]"
        )
        results[name] = evaluate_detector(id_sig[name], oos_sig[name], operating_threshold=thr_val)
    return {
        "split": "probe_eval",
        "threshold_fit_split": fit_split,
        "temperature_for_prob_signals": float(temperature),
        "energy_temperature": 1.0,
        "orientation": "higher_is_oos",
        "synthetic_directional_only": False,
        "mahalanobis_run": False,
        "authorization": auth_meta,
        "id_ids_sha256": exp_id_sha,
        "oos_ids_sha256": exp_oos_sha,
        "detectors": results,
    }


def _require_unit_interval(value: Any, *, name: str) -> float:
    val = _require_finite_float(value, name=name)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}.")
    return val


def _require_nonneg_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def _require_str_list(value: Any, *, name: str, min_items: int) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a list of strings.")
    out = list(value)
    if len(out) < min_items:
        raise ValueError(f"{name} must have at least {min_items} item(s).")
    for idx, item in enumerate(out):
        if not isinstance(item, str):
            raise ValueError(f"{name}[{idx}] must be a string.")
    return out


_PROBE_INFO_KEYS = frozenset({"n", "split", "sources", "subtypes", "synthetic"})
_SWEEP_POINT_KEYS = frozenset({"quantile", "threshold", "id_flag_rate", "oos_recall", "selected"})


def _validate_probe_info(probe_info: Any) -> dict[str, Any]:
    """Fail-closed check against eval_summary.schema.json ProbeInfo (closed object)."""
    if not isinstance(probe_info, Mapping):
        raise ValueError("probe_info must be a mapping.")
    extra = set(probe_info) - _PROBE_INFO_KEYS
    if extra:
        raise ValueError(f"probe_info has unexpected key(s): {sorted(extra)}.")
    for key in ("n", "split", "sources"):
        if key not in probe_info:
            raise ValueError(f"probe_info missing required key {key!r}.")
    split = probe_info["split"]
    if not isinstance(split, Mapping) or set(split) != {"probe_calib", "probe_eval"}:
        raise ValueError("probe_info.split must have exactly keys 'probe_calib' and 'probe_eval'.")
    out: dict[str, Any] = {
        "n": _require_nonneg_int(probe_info["n"], name="probe_info.n"),
        "split": {
            k: _require_nonneg_int(split[k], name=f"probe_info.split.{k}")
            for k in ("probe_calib", "probe_eval")
        },
        "sources": _require_str_list(probe_info["sources"], name="probe_info.sources", min_items=1),
    }
    if "subtypes" in probe_info:
        out["subtypes"] = _require_str_list(
            probe_info["subtypes"], name="probe_info.subtypes", min_items=0
        )
    if "synthetic" in probe_info:
        if not isinstance(probe_info["synthetic"], bool):
            raise ValueError("probe_info.synthetic must be a bool.")
        out["synthetic"] = probe_info["synthetic"]
    return out


def _validate_threshold_sweep(threshold_sweep: Any) -> list[dict[str, Any]]:
    """Fail-closed check against eval_summary.schema.json ThresholdSweepPoint[] (minItems 1)."""
    if isinstance(threshold_sweep, (str, bytes, Mapping)) or not isinstance(
        threshold_sweep, Sequence
    ):
        raise ValueError("threshold_sweep must be a list of sweep points.")
    if len(threshold_sweep) == 0:
        raise ValueError("threshold_sweep must contain at least one point.")
    out: list[dict[str, Any]] = []
    for idx, pt in enumerate(threshold_sweep):
        name = f"threshold_sweep[{idx}]"
        if not isinstance(pt, Mapping):
            raise ValueError(f"{name} must be a mapping.")
        extra = set(pt) - _SWEEP_POINT_KEYS
        if extra:
            raise ValueError(f"{name} has unexpected key(s): {sorted(extra)}.")
        for key in ("quantile", "threshold", "id_flag_rate", "oos_recall"):
            if key not in pt:
                raise ValueError(f"{name} missing required key {key!r}.")
        row: dict[str, Any] = {
            "quantile": _require_unit_interval(pt["quantile"], name=f"{name}.quantile"),
            "threshold": _require_finite_float(pt["threshold"], name=f"{name}.threshold"),
            "id_flag_rate": _require_unit_interval(pt["id_flag_rate"], name=f"{name}.id_flag_rate"),
            "oos_recall": _require_unit_interval(pt["oos_recall"], name=f"{name}.oos_recall"),
        }
        if "selected" in pt:
            if not isinstance(pt["selected"], bool):
                raise ValueError(f"{name}.selected must be a bool.")
            row["selected"] = pt["selected"]
        out.append(row)
    return out


def build_eval_summary_oos_block(
    *,
    bakeoff: Mapping[str, Any],
    probe_info: Mapping[str, Any],
    threshold_sweep: Sequence[Mapping[str, Any]],
    operating_threshold: float,
    operating_quantile: float,
) -> dict[str, Any]:
    """Adapt bakeoff output to the closed eval_summary.schema.json OosBlock (no extra keys)."""
    op_thr = _require_finite_float(operating_threshold, name="operating_threshold")
    op_q = _require_finite_float(operating_quantile, name="operating_quantile")
    if not (0.0 < op_q < 1.0):
        raise ValueError(f"operating_quantile must be in (0, 1), got {op_q!r}.")
    probe_clean = _validate_probe_info(probe_info)
    sweep_clean = _validate_threshold_sweep(threshold_sweep)
    det_rows: list[dict[str, Any]] = []
    for key in ("energy_raw_t1", "neg_max_logit", "neg_msp", "entropy_norm", "neg_margin"):
        d = bakeoff["detectors"][key]
        for field in (
            "auroc",
            "fpr_at_95_tpr_oos_positive",
            "tpr_at_1_fpr_oos_positive",
            "oos_recall_at_threshold",
            "id_flag_rate",
        ):
            if d[field] is None or not math.isfinite(float(d[field])):
                raise ValueError(f"Cannot emit schema OosBlock with unavailable {key}.{field}.")
        det_rows.append(
            {
                "signal": DETECTOR_TO_SCHEMA_SIGNAL[key],
                "auroc": float(d["auroc"]),
                "fpr_at_95_tpr": float(d["fpr_at_95_tpr_oos_positive"]),
                "tpr_at_1_fpr": float(d["tpr_at_1_fpr_oos_positive"]),
                "recall_at_operating_threshold": float(d["oos_recall_at_threshold"]),
                "id_flag_rate": float(d["id_flag_rate"]),
                "orientation": (
                    "higher_is_oos (FPR@95%TPR uses OOS=positive; complementary ID=positive "
                    f"value={d['fpr_at_95_tpr_id_positive']:.6f})"
                    if d["fpr_at_95_tpr_id_positive"] is not None
                    else "higher_is_oos (OOS=positive)"
                ),
            }
        )
    return {
        "probe": probe_clean,
        "detector_bakeoff": det_rows,
        "threshold_sweep": sweep_clean,
        "operating_threshold": op_thr,
        "operating_quantile": op_q,
        "direction_note": "All detector scores oriented higher=more-OOS-like; Energy uses raw T=1 logits.",
    }
