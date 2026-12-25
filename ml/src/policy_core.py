"""Pure-NumPy signals, temperature scaling, energy sweep, and 3-gate routing (Issue #4)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

if __package__ in (None, ""):
    from eval_metrics import compute_energy_scores, softmax_fp64
else:
    from .eval_metrics import compute_energy_scores, softmax_fp64

TIERS = ("HIGH", "MEDIUM", "LOW")
TIER_TO_IDX = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
TEMP_MIN = 0.05
TEMP_MAX = 20.0
LN_77 = math.log(77)

# Canonical reason-code enum (docs/CONTRACTS.md §4)
RC_AUTO_PASSED = "AUTO_ROUTE_GATES_PASSED"
RC_ASSIST_CROSS_QUEUE = "AGENT_ASSIST_CROSS_QUEUE_CONFLICT"
RC_ASSIST_LOW_MARGIN = "AGENT_ASSIST_LOW_MARGIN"
RC_ASSIST_HIGH_ENTROPY = "AGENT_ASSIST_HIGH_ENTROPY"
RC_ASSIST_P1_BELOW_AUTO = "AGENT_ASSIST_P1_BELOW_AUTO_FLOOR"
RC_ESC_OOS = "HUMAN_ESCALATE_OOS_HIGH_ENERGY"
RC_ESC_CROSS_QUEUE_HIGH = "HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK"
RC_ESC_CROSS_QUEUE_BELOW_ASSIST = "HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR"
RC_ESC_P1_BELOW_ASSIST = "HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR"


def build_queue_lookup(id2label: Mapping[str, str], queue_map: Mapping[str, Any]) -> dict[str, Any]:
    """Build dense integer lookup arrays mapping class indices 0..C-1 to queues and risk tiers."""
    num_labels = len(id2label)
    queues = sorted(queue_map["queues"], key=lambda q: q["id"])
    queue_ids = [str(q["id"]) for q in queues]
    qid_to_idx = {qid: i for i, qid in enumerate(queue_ids)}
    queue_tier_str = [str(q["risk_tier"]) for q in queues]
    queue_tier_idx = np.asarray([TIER_TO_IDX[t] for t in queue_tier_str], dtype=np.int64)

    intent_to_queue = queue_map["intent_to_queue"]
    class_to_queue = np.empty(num_labels, dtype=np.int64)
    class_to_tier = np.empty(num_labels, dtype=np.int64)
    for i in range(num_labels):
        intent = id2label[str(i)]
        qid = intent_to_queue[intent]
        qidx = qid_to_idx[qid]
        class_to_queue[i] = qidx
        class_to_tier[i] = queue_tier_idx[qidx]

    return {
        "queue_ids": queue_ids,
        "qid_to_idx": qid_to_idx,
        "queue_tier_str": queue_tier_str,
        "queue_tier_idx": queue_tier_idx,
        "class_to_queue": class_to_queue,
        "class_to_tier": class_to_tier,
        "intent_to_queue": dict(intent_to_queue),
        "queue_to_tier": {str(q["id"]): str(q["risk_tier"]) for q in queues},
        "id2label": {str(k): str(v) for k, v in id2label.items()},
    }


def temperature_nll_from_beta(beta: float, logits: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean cross-entropy NLL in float64 for inverse temperature b = 1 / T."""
    bz = float(beta) * logits
    return float(np.mean(logsumexp(bz, axis=1) - bz[np.arange(len(labels)), labels]))


def temperature_nll_grad_beta(beta: float, logits: np.ndarray, labels: np.ndarray) -> float:
    """Compute exact first derivative d(NLL)/db in float64 (monotonically nondecreasing in b)."""
    bz = float(beta) * logits
    shifted = bz - np.max(bz, axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=1, keepdims=True)
    ez = np.sum(probs * logits, axis=1)
    zy = logits[np.arange(len(labels)), labels]
    return float(np.mean(ez - zy))


def fit_temperature(
    raw_logits: np.ndarray,
    labels: np.ndarray,
    *,
    t_min: float = TEMP_MIN,
    t_max: float = TEMP_MAX,
) -> dict[str, Any]:
    """Fit bounded temperature T in [t_min, t_max] minimizing float64 NLL via b = 1 / T."""
    z = np.asarray(raw_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if z.ndim != 2 or z.shape[0] == 0 or y.shape != (z.shape[0],):
        raise ValueError("raw_logits must be non-empty 2D [N, C] matching labels [N].")
    if not np.all(np.isfinite(z)):
        raise ValueError("Non-finite values in raw_logits.")
    if np.any((y < 0) | (y >= z.shape[1])):
        raise ValueError("Labels out of range for raw_logits.")
    if not (0.0 < t_min < t_max):
        raise ValueError("Require 0 < t_min < t_max.")

    b_lo = 1.0 / float(t_max)
    b_hi = 1.0 / float(t_min)
    nll_t1 = temperature_nll_from_beta(1.0, z, y)

    # Check degenerate/flat logits.
    row_span = np.max(z, axis=1) - np.min(z, axis=1)
    if float(np.max(row_span)) <= 1e-12:
        return {
            "temperature": 1.0,
            "beta": 1.0,
            "nll_t1": nll_t1,
            "nll_opt": nll_t1,
            "fallback_reason": "flat_logits",
            "converged": True,
        }

    res = minimize_scalar(
        lambda b: temperature_nll_from_beta(b, z, y),
        bounds=(b_lo, b_hi),
        method="bounded",
        options={"xatol": 1e-10, "maxiter": 500},
    )
    candidates = [
        (1.0, nll_t1),
        (b_lo, temperature_nll_from_beta(b_lo, z, y)),
        (b_hi, temperature_nll_from_beta(b_hi, z, y)),
    ]
    if res.success and math.isfinite(float(res.x)) and math.isfinite(float(res.fun)):
        candidates.append((float(res.x), float(res.fun)))
    best_b, best_nll = min(candidates, key=lambda pair: (pair[1], abs(pair[0] - 1.0)))
    if best_nll >= nll_t1 - 1e-12:
        return {
            "temperature": 1.0,
            "beta": 1.0,
            "nll_t1": nll_t1,
            "nll_opt": nll_t1,
            "fallback_reason": "tie_with_t1",
            "converged": bool(res.success),
        }
    temp = min(max(1.0 / best_b, t_min), t_max)
    return {
        "temperature": float(temp),
        "beta": float(1.0 / temp),
        "nll_t1": float(nll_t1),
        "nll_opt": float(best_nll),
        "fallback_reason": None,
        "converged": bool(res.success),
    }


def compute_energy_quantile_sweep(
    energy_scores: np.ndarray,
    *,
    quantiles: Sequence[float] = (0.90, 0.92, 0.95, 0.97, 0.99),
) -> list[dict[str, float]]:
    """Compute linear quantiles and observed strict-greater ID flag rates."""
    e = np.asarray(energy_scores, dtype=np.float64)
    if e.ndim != 1 or e.size == 0 or not np.all(np.isfinite(e)):
        raise ValueError("energy_scores must be a non-empty finite 1D array.")
    rows: list[dict[str, float]] = []
    for q in quantiles:
        thr = float(np.quantile(e, float(q), method="linear"))
        flag_rate = float(np.mean(e > thr))
        rows.append({"quantile": float(q), "energy_threshold": thr, "id_flag_rate": flag_rate})
    return rows


def extract_signals(
    raw_logits: np.ndarray,
    *,
    temperature: float,
    queue_lookup: Mapping[str, Any],
    energy_scores: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extract calibrated probability signals and raw T=1 energy scores with stable tie-breaks."""
    z = np.asarray(raw_logits, dtype=np.float64)
    probs = softmax_fp64(z, temperature=temperature)
    c = probs.shape[1]
    # Stable descending sort preserves lowest label index on ties (matching backend/router).
    order = np.argsort(-probs, axis=1, kind="mergesort")
    top1 = order[:, 0]
    top2 = order[:, 1]
    rows = np.arange(z.shape[0])
    p1 = probs[rows, top1]
    p2 = probs[rows, top2]
    margin = p1 - p2

    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 0.0, np.log(probs), 0.0)
    h_norm = -np.sum(probs * log_p, axis=1) / math.log(c)

    energy = (
        compute_energy_scores(z)
        if energy_scores is None
        else np.asarray(energy_scores, dtype=np.float64)
    )
    c2q = queue_lookup["class_to_queue"]
    c2t = queue_lookup["class_to_tier"]
    top1_q = c2q[top1]
    top2_q = c2q[top2]
    top1_t = c2t[top1]
    top2_t = c2t[top2]
    return {
        "probs": probs,
        "top1": top1,
        "top2": top2,
        "p1": p1,
        "p2": p2,
        "margin": margin,
        "entropy_norm": h_norm,
        "energy_score": energy,
        "top1_queue": top1_q,
        "top2_queue": top2_q,
        "top1_tier": top1_t,
        "top2_tier": top2_t,
    }


def decide_single(
    *,
    top1_queue: str,
    top2_queue: str,
    top1_tier: str,
    top2_tier: str,
    p1: float,
    p2: float,
    entropy_norm: float,
    energy_score: float,
    policy: Mapping[str, Any],
) -> tuple[str, list[str]]:
    """Exact scalar reference implementation of docs/CONTRACTS.md §4 decision precedence."""
    margin = float(p1) - float(p2)
    oos = policy["oos_guardrail"]
    if bool(oos["enabled"]) and float(energy_score) > float(oos["energy_threshold"]):
        return "HUMAN_ESCALATE", [RC_ESC_OOS]

    xq = policy["cross_queue_check"]
    tier_thr = policy["tier_thresholds"][top1_tier]
    cross_conflict = (
        bool(xq["enabled"])
        and (top1_queue != top2_queue)
        and (margin <= float(xq["max_margin_for_dual_intent_flag"]))
    )
    if cross_conflict:
        if float(p1) < float(tier_thr["assist_min_p1"]):
            return "HUMAN_ESCALATE", [RC_ESC_CROSS_QUEUE_BELOW_ASSIST]
        if top1_tier == "HIGH" or top2_tier == "HIGH":
            return "HUMAN_ESCALATE", [RC_ESC_CROSS_QUEUE_HIGH]
        return "AGENT_ASSIST", [RC_ASSIST_CROSS_QUEUE]

    failed: list[str] = []
    if margin < float(tier_thr["auto_min_margin"]):
        failed.append(RC_ASSIST_LOW_MARGIN)
    if float(entropy_norm) > float(tier_thr["auto_max_entropy"]):
        failed.append(RC_ASSIST_HIGH_ENTROPY)
    if float(p1) < float(tier_thr["auto_min_p1"]):
        failed.append(RC_ASSIST_P1_BELOW_AUTO)

    if not failed:
        return "AUTO_ROUTE", [RC_AUTO_PASSED]
    if float(p1) >= float(tier_thr["assist_min_p1"]):
        return "AGENT_ASSIST", failed
    return "HUMAN_ESCALATE", [RC_ESC_P1_BELOW_ASSIST]


def decide_vectorized(
    signals: Mapping[str, np.ndarray],
    policy: Mapping[str, Any],
) -> np.ndarray:
    """Vectorized action codes (0=AUTO_ROUTE, 1=AGENT_ASSIST, 2=HUMAN_ESCALATE)."""
    p1 = signals["p1"]
    margin = signals["margin"]
    ent = signals["entropy_norm"]
    energy = signals["energy_score"]
    q1 = signals["top1_queue"]
    q2 = signals["top2_queue"]
    t1 = signals["top1_tier"]
    t2 = signals["top2_tier"]
    n = p1.shape[0]
    actions = np.empty(n, dtype=np.int8)

    oos = policy["oos_guardrail"]
    oos_flag = (
        (energy > float(oos["energy_threshold"]))
        if bool(oos["enabled"])
        else np.zeros(n, dtype=bool)
    )
    xq = policy["cross_queue_check"]
    xq_flag = (
        (q1 != q2) & (margin <= float(xq["max_margin_for_dual_intent_flag"]))
        if bool(xq["enabled"])
        else np.zeros(n, dtype=bool)
    )

    auto_p1 = np.empty(n, dtype=np.float64)
    auto_m = np.empty(n, dtype=np.float64)
    auto_h = np.empty(n, dtype=np.float64)
    assist_p1 = np.empty(n, dtype=np.float64)
    for idx, tname in enumerate(TIERS):
        mask = t1 == idx
        if np.any(mask):
            thr = policy["tier_thresholds"][tname]
            auto_p1[mask] = float(thr["auto_min_p1"])
            auto_m[mask] = float(thr["auto_min_margin"])
            auto_h[mask] = float(thr["auto_max_entropy"])
            assist_p1[mask] = float(thr["assist_min_p1"])

    gates_ok = (p1 >= auto_p1) & (margin >= auto_m) & (ent <= auto_h)
    below_assist = p1 < assist_p1
    either_high = (t1 == 0) | (t2 == 0)

    # Start with branch 3 (no OOS, no cross-queue)
    actions[:] = np.where(gates_ok, 0, np.where(below_assist, 2, 1))
    # Override branch 2 (cross-queue conflict)
    xq_act = np.where(below_assist, 2, np.where(either_high, 2, 1))
    actions[xq_flag] = xq_act[xq_flag]
    # Override branch 1 (OOS guardrail)
    actions[oos_flag] = 2
    return actions
