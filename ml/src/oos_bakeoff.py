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
    from eval_metrics import compute_energy_scores, softmax_fp64
else:
    from .eval_metrics import compute_energy_scores, softmax_fp64

ALLOWED_BAKEOFF_SPLITS = frozenset({"probe_calib", "probe_eval", "val_synthetic_fixture"})
DETECTOR_TO_SCHEMA_SIGNAL = {
    "energy_raw_t1": "energy",
    "neg_max_logit": "max_logit",
    "neg_msp": "msp",
    "entropy_norm": "entropy",
    "neg_margin": "margin",
}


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
    allow_heldout_eval: bool = False,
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
    if evaluation_split_name == "probe_eval" and not allow_heldout_eval:
        raise PermissionError(
            "Refusing to score reserved probe_eval without explicit allow_heldout_eval=True."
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
        "probe": dict(probe_info),
        "detector_bakeoff": det_rows,
        "threshold_sweep": [dict(pt) for pt in threshold_sweep],
        "operating_threshold": op_thr,
        "operating_quantile": op_q,
        "direction_note": "All detector scores oriented higher=more-OOS-like; Energy uses raw T=1 logits.",
    }
