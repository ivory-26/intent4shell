"""Pure NumPy/SciPy evaluation metrics, OOS Energy scoring, bootstrap CIs, and exact McNemar."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score


def softmax_fp64(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax computed in float64."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    if not np.all(np.isfinite(scaled)):
        raise ValueError("Non-finite values in logits.")
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def compute_energy_scores(raw_logits: np.ndarray) -> np.ndarray:
    """Compute raw-logit Energy score E(x) = -logsumexp(z) at T=1 (higher = more OOS-like)."""
    z = np.asarray(raw_logits, dtype=np.float64)
    if z.ndim != 2 or not np.all(np.isfinite(z)):
        raise ValueError("raw_logits must be a finite 2D array [N, C].")
    return -logsumexp(z, axis=1)


def compute_ece_equal_width(probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 15) -> float:
    """Compute 15-bin equal-width Expected Calibration Error on top-1 confidence."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or y.ndim != 1 or p.shape[0] != y.shape[0] or p.shape[0] == 0:
        raise ValueError("Invalid shapes for ECE.")
    conf = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    correct = (preds == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y.shape[0])
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        in_bin = (conf >= lo) & (conf <= hi) if idx == 0 else (conf > lo) & (conf <= hi)
        count = int(np.sum(in_bin))
        if count > 0:
            acc_b = float(np.mean(correct[in_bin]))
            conf_b = float(np.mean(conf[in_bin]))
            ece += (count / n) * abs(acc_b - conf_b)
    return float(ece)


def compute_classification_metrics(
    raw_logits: np.ndarray,
    labels: np.ndarray,
    *,
    num_labels: int = 77,
    id2label: dict[str, str] | None = None,
    intent_to_queue: dict[str, str] | None = None,
    queue_to_tier: dict[str, str] | None = None,
    rare_class_ids: Sequence[int] = (),
    diag_high_conf_cutoff: float = 0.90,
) -> dict[str, Any]:
    """Compute diagnostic classification, calibration, tier/rare recall, and confusion stats."""
    z = np.asarray(raw_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if z.ndim != 2 or z.shape[1] != num_labels or y.shape != (z.shape[0],):
        raise ValueError(f"Expected logits [N,{num_labels}] and labels [N].")
    if not np.all(np.isfinite(z)):
        raise ValueError("Non-finite logits encountered.")
    if np.any((y < 0) | (y >= num_labels)):
        raise ValueError("Labels out of range.")

    probs = softmax_fp64(z, temperature=1.0)
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    top3 = np.argsort(-z, axis=1)[:, : min(3, num_labels)]
    top3_hits = np.any(top3 == y[:, None], axis=1)

    nll = float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(y)), y]))
    acc = float(np.mean(preds == y))
    top3_acc = float(np.mean(top3_hits))
    all_classes = list(range(num_labels))
    macro_f1 = float(f1_score(y, preds, labels=all_classes, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y, preds, labels=all_classes, average="weighted", zero_division=0))
    ece_15 = compute_ece_equal_width(probs, y, n_bins=15)

    result: dict[str, Any] = {
        "n": int(y.shape[0]),
        "accuracy": round(acc, 6),
        "top3_accuracy": round(top3_acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "raw_nll": round(nll, 6),
        "ece_15_equal_width": round(ece_15, 6),
        "diag_high_conf_cutoff": diag_high_conf_cutoff,
    }

    if rare_class_ids:
        rare_set = set(int(c) for c in rare_class_ids)
        rare_mask = np.array([int(c) in rare_set for c in y], dtype=bool)
        denom = int(np.sum(rare_mask))
        hits = int(np.sum((preds == y) & rare_mask))
        result["rare_class_recall"] = {
            "correct": hits,
            "support": denom,
            "recall": round(hits / denom, 6) if denom > 0 else None,
        }

    if id2label and intent_to_queue and queue_to_tier:
        high_correct = 0
        high_support = 0
        high_conf_wrong_queue = 0
        high_conf_total = 0
        conf_pairs: Counter[tuple[str, str]] = Counter()
        for true_i, pred_i, conf in zip(y.tolist(), preds.tolist(), confs.tolist(), strict=True):
            t_name = id2label[str(true_i)]
            p_name = id2label[str(pred_i)]
            t_q = intent_to_queue[t_name]
            p_q = intent_to_queue[p_name]
            t_tier = queue_to_tier[t_q]
            if t_tier == "HIGH":
                high_support += 1
                if true_i == pred_i:
                    high_correct += 1
            if conf >= diag_high_conf_cutoff:
                high_conf_total += 1
                if t_q != p_q:
                    high_conf_wrong_queue += 1
            if true_i != pred_i:
                conf_pairs[(t_name, p_name)] += 1
        result["high_tier_intent_recall"] = {
            "correct": high_correct,
            "support": high_support,
            "recall": round(high_correct / high_support, 6) if high_support > 0 else None,
        }
        result["high_conf_wrong_queue"] = {
            "cutoff": diag_high_conf_cutoff,
            "wrong_queue_count": high_conf_wrong_queue,
            "high_conf_total": high_conf_total,
        }
        result["top_confused_pairs"] = [
            {"true_intent": a, "pred_intent": b, "count": cnt}
            for (a, b), cnt in conf_pairs.most_common(10)
        ]

    return result


def compute_oos_auroc(id_logits: np.ndarray, oos_logits: np.ndarray) -> dict[str, Any]:
    """Compute Energy AUROC (OOS=1, ID=0; higher Energy = more OOS-like)."""
    id_e = compute_energy_scores(id_logits)
    oos_e = compute_energy_scores(oos_logits)
    y_true = np.concatenate(
        [np.zeros(id_e.shape[0], dtype=np.int64), np.ones(oos_e.shape[0], dtype=np.int64)]
    )
    scores = np.concatenate([id_e, oos_e])
    auroc = float(roc_auc_score(y_true, scores))
    return {
        "n_id": int(id_e.shape[0]),
        "n_oos": int(oos_e.shape[0]),
        "id_energy_mean": round(float(np.mean(id_e)), 6),
        "oos_energy_mean": round(float(np.mean(oos_e)), 6),
        "auroc": auroc,
    }


def select_label_smoothing_from_auroc(
    auroc_by_ls: dict[float, float], *, max_drop: float = 0.01
) -> dict[str, Any]:
    """Default 0.05 unless AUROC drops strictly more than max_drop (0.01) vs LS=0.0."""
    if 0.0 not in auroc_by_ls or 0.05 not in auroc_by_ls:
        raise ValueError("auroc_by_ls must include both 0.0 and 0.05.")
    delta_005 = auroc_by_ls[0.05] - auroc_by_ls[0.0]
    if not all(0.0 <= value <= 1.0 for value in (*auroc_by_ls.values(), max_drop)):
        raise ValueError("AUROCs and max_drop must be finite values in [0, 1].")
    drop = Decimal(str(auroc_by_ls[0.0])) - Decimal(str(auroc_by_ls[0.05]))
    selected = 0.0 if drop > Decimal(str(max_drop)) else 0.05
    return {
        "selected_label_smoothing": selected,
        "auroc_ls_0": auroc_by_ls[0.0],
        "auroc_ls_005": auroc_by_ls[0.05],
        "auroc_ls_010": auroc_by_ls.get(0.10),
        "delta_005_minus_0": round(delta_005, 6),
        "max_allowed_drop": max_drop,
        "note": "0.10 is sensitivity only; default 0.05 unless drop > 0.01 absolute vs LS=0.0.",
    }


def paired_bootstrap_ci(
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    labels: np.ndarray,
    *,
    metric: str = "macro_f1",
    num_labels: int = 77,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap 95% CI for delta = metric(B) - metric(A)."""
    y = np.asarray(labels, dtype=np.int64)
    pa = np.argmax(softmax_fp64(logits_a), axis=1)
    pb = np.argmax(softmax_fp64(logits_b), axis=1)
    n = y.shape[0]
    rng = np.random.default_rng(seed)

    def _score(pred: np.ndarray, target: np.ndarray) -> float:
        if metric == "accuracy":
            return float(np.mean(pred == target))
        if metric == "macro_f1":
            return float(
                f1_score(
                    target, pred, labels=list(range(num_labels)), average="macro", zero_division=0
                )
            )
        raise ValueError(f"Unsupported bootstrap metric: {metric!r}")

    obs = _score(pb, y) - _score(pa, y)
    if metric == "accuracy":
        diff_vec = (pb == y).astype(np.float64) - (pa == y).astype(np.float64)
        idx = rng.integers(0, n, size=(n_resamples, n))
        deltas = np.mean(diff_vec[idx], axis=1)
    else:
        deltas_list: list[float] = []
        for _ in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            yt = y[idx]
            deltas_list.append(_score(pb[idx], yt) - _score(pa[idx], yt))
        deltas = np.asarray(deltas_list, dtype=np.float64)

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "metric": metric,
        "delta_b_minus_a": round(float(obs), 6),
        "ci_95_low": round(float(lo), 6),
        "ci_95_high": round(float(hi), 6),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def exact_mcnemar_test(
    logits_a: np.ndarray, logits_b: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    """Compute exact two-sided McNemar binomial p-value on paired correctness."""
    y = np.asarray(labels, dtype=np.int64)
    ca = np.argmax(np.asarray(logits_a, dtype=np.float64), axis=1) == y
    cb = np.argmax(np.asarray(logits_b, dtype=np.float64), axis=1) == y
    b_only = int(np.sum((~ca) & cb))
    a_only = int(np.sum(ca & (~cb)))
    discordant = b_only + a_only
    if discordant == 0:
        p_val = 1.0
    else:
        res = binomtest(b_only, n=discordant, p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)
    assert math.isfinite(p_val)
    return {
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "discordant": discordant,
        "p_value_exact": round(p_val, 8),
    }
