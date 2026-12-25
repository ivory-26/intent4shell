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


def compute_oos_signal_scores(
    raw_logits: np.ndarray, *, temperature: float = 1.0
) -> dict[str, np.ndarray]:
    """Compute all 5 OOS scores oriented so HIGHER = MORE OOS-LIKE."""
    if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}.")
    z = np.asarray(raw_logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] < 2:
        raise ValueError("raw_logits must be a non-empty 2D array [N, C>=2].")
    if not np.all(np.isfinite(z)):
        raise ValueError("Non-finite values in raw_logits.")
    probs = softmax_fp64(z, temperature=temperature)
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
    thr = float(operating_threshold)
    if not math.isfinite(thr):
        raise ValueError(f"operating_threshold must be finite, got {operating_threshold!r}.")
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
    if evaluation_split_name == "probe_eval" and not allow_heldout_eval:
        raise PermissionError(
            "Refusing to score reserved probe_eval without explicit allow_heldout_eval=True."
        )
    id_sig = compute_oos_signal_scores(id_logits, temperature=temperature)
    oos_sig = compute_oos_signal_scores(oos_logits, temperature=temperature)
    results: dict[str, Any] = {}
    for name in sorted(id_sig.keys()):
        if name not in operating_thresholds:
            raise ValueError(f"Missing pre-fitted operating threshold for detector {name!r}.")
        results[name] = evaluate_detector(
            id_sig[name], oos_sig[name], operating_threshold=float(operating_thresholds[name])
        )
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
        "operating_threshold": float(operating_threshold),
        "operating_quantile": float(operating_quantile),
        "direction_note": "All detector scores oriented higher=more-OOS-like; Energy uses raw T=1 logits.",
    }
