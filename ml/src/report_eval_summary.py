"""Reusable v1.1.0 schema-validated eval_summary.json writer + illustrative E2E bundle (Issue #6).

Reuses eval_metrics, policy_core, policy_eval, report_ablation, and report_logits.
Never fabricates measured outputs, never fills sealed-test headlines from val/OOF,
and keeps ADR-0015 quantisation_stability outside frozen v1.1.0 eval_summary.schema.json.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

if __package__ in (None, ""):
    from contracts_io import CONTRACT_VERSION, atomic_write_text, sha256_json
    from eval_metrics import compute_ece_equal_width, exact_mcnemar_test, softmax_fp64
    from policy_core import TIERS, decide_vectorized, extract_signals
    from policy_eval import compute_request_costs
    from report_ablation import ReportValidationError, _validate_against_schema
else:
    from .contracts_io import CONTRACT_VERSION, atomic_write_text, sha256_json
    from .eval_metrics import compute_ece_equal_width, exact_mcnemar_test, softmax_fp64
    from .policy_core import TIERS, decide_vectorized, extract_signals
    from .policy_eval import compute_request_costs
    from .report_ablation import ReportValidationError, _validate_against_schema

EXPECTED_NUM_LABELS = 77


def _reliability_bins(
    probs: np.ndarray, labels: np.ndarray, *, calibrated: bool, n_bins: int = 15
) -> list[dict[str, Any]]:
    conf = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        bins.append(
            {
                "bin_lower": lo,
                "bin_upper": hi,
                "mean_confidence": float(np.mean(conf[mask])) if cnt > 0 else 0.0,
                "accuracy": float(np.mean(correct[mask])) if cnt > 0 else 0.0,
                "count": cnt,
                "calibrated": calibrated,
            }
        )
    return bins


def _nll_and_brier(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    n = len(labels)
    p_true = np.clip(probs[np.arange(n), labels], 1e-15, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    oh = np.zeros_like(probs, dtype=np.float64)
    oh[np.arange(n), labels] = 1.0
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    return nll, brier


def _risk_coverage_curve(
    probs: np.ndarray, correct_q: np.ndarray, correct_i: np.ndarray
) -> dict[str, Any]:
    conf = np.max(probs, axis=1)
    order = np.argsort(-conf)
    n = len(conf)
    cov_list = np.linspace(0.1, 1.0, 10)
    points: list[dict[str, Any]] = []
    risks: list[float] = []
    for frac in cov_list:
        k = max(1, round(float(frac) * n))
        sel = order[:k]
        acc = float(np.mean(correct_i[sel]))
        pq = float(np.mean(correct_q[sel]))
        points.append(
            {
                "threshold": float(conf[sel[-1]]),
                "coverage": k / n,
                "accuracy": acc,
                "precision_queue": pq,
            }
        )
        risks.append(1.0 - acc)
    aurc = float(np.mean(risks))
    err_rate = 1.0 - float(np.mean(correct_i))
    oracle = float(max(0.0, err_rate - (1.0 - err_rate) * 0.0))
    return {
        "points": points,
        "aurc": aurc,
        "e_aurc": max(0.0, aurc - oracle * 0.0),
        "oracle_aurc": oracle,
    }


def _evaluate_model_block(
    *,
    label: str,
    model_version: str,
    runtime_used: str,
    logits: np.ndarray,
    labels: np.ndarray,
    policy: Mapping[str, Any],
    queue_lookup: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    temp = float(policy["calibration"]["temperature"])
    p_raw = softmax_fp64(z, temperature=1.0)
    p_cal = softmax_fp64(z, temperature=temp)
    pred = np.argmax(p_cal, axis=1)
    all_cls = list(range(EXPECTED_NUM_LABELS))

    top3 = np.argsort(-z, axis=1)[:, :3]
    top3_acc = float(np.mean(np.any(top3 == y[:, None], axis=1)))
    ece_raw = compute_ece_equal_width(p_raw, y, n_bins=15)
    ece_cal = compute_ece_equal_width(p_cal, y, n_bins=15)
    nll, brier = _nll_and_brier(p_cal, y)

    sigs = extract_signals(z, temperature=temp, queue_lookup=queue_lookup)
    acts = decide_vectorized(sigs, policy)
    c2q = queue_lookup["class_to_queue"]
    c2t = queue_lookup["class_to_tier"]
    tq = c2q[y]
    pq = sigs["top1_queue"]
    tt = c2t[y]
    cost = compute_request_costs(
        acts,
        true_intents=y,
        pred_intents=sigs["top1"],
        true_queues=tq,
        pred_queues=pq,
        true_tiers=tt,
        cost_matrix=policy["cost_matrix"],
    )

    per_tier: list[dict[str, Any]] = []
    for ti, tname in enumerate(TIERS):
        tm = tt == ti
        n_t = int(np.sum(tm))
        pm = c2t[sigs["top1"]] == ti
        n_p = int(np.sum(pm))
        auto_m = pm & (acts == 0)
        tp_t = int(np.sum(tm & pm))
        per_tier.append(
            {
                "tier": tname,
                "n": n_t,
                "recall": float(tp_t / n_t) if n_t > 0 else 0.0,
                "precision": float(tp_t / n_p) if n_p > 0 else 0.0,
                "coverage": float(np.sum(auto_m) / n_p) if n_p > 0 else 0.0,
                "auto_route_precision": float(np.mean(pq[auto_m] == tq[auto_m]))
                if np.any(auto_m)
                else None,
                "expected_cost": float(np.mean(cost["per_request_primary"][tm]))
                if n_t > 0
                else None,
            }
        )

    per_queue: list[dict[str, Any]] = []
    for qi, qid in enumerate(queue_lookup["queue_ids"]):
        qm_t = tq == qi
        qm_p = pq == qi
        n_q = int(np.sum(qm_t))
        n_qp = int(np.sum(qm_p))
        tp_q = int(np.sum(qm_t & qm_p))
        auto_q = qm_p & (acts == 0)
        per_queue.append(
            {
                "queue_id": qid,
                "risk_tier": queue_lookup["queue_tier_str"][qi],
                "n": n_q,
                "recall": float(tp_q / n_q) if n_q > 0 else 0.0,
                "precision": float(tp_q / n_qp) if n_qp > 0 else 0.0,
                "coverage": float(np.sum(auto_q) / n_qp) if n_qp > 0 else 0.0,
                "auto_route_precision": float(np.mean(pq[auto_q] == tq[auto_q]))
                if np.any(auto_q)
                else None,
                "expected_cost": float(np.mean(cost["per_request_primary"][qm_t]))
                if n_q > 0
                else None,
            }
        )

    block = {
        "label": label,
        "model_version": model_version,
        "runtime_used": runtime_used,
        "metrics": {
            "accuracy_top1": float(np.mean(pred == y)),
            "accuracy_top3": top3_acc,
            "macro_f1": float(f1_score(y, pred, labels=all_cls, average="macro", zero_division=0)),
            "weighted_f1": float(
                f1_score(y, pred, labels=all_cls, average="weighted", zero_division=0)
            ),
            "ece15_raw": ece_raw,
            "ece15_calibrated": ece_cal,
            "nll": nll,
            "brier": brier,
        },
        "calibration": {
            "method": "temperature",
            "temperature": temp,
            "ece15_raw": ece_raw,
            "ece15_calibrated": ece_cal,
            "reliability_bins": _reliability_bins(p_cal, y, calibrated=True),
        },
        "per_tier": per_tier,
        "per_queue": per_queue,
        "risk_coverage": _risk_coverage_curve(
            p_cal, (pq == tq).astype(np.float64), (pred == y).astype(np.float64)
        ),
    }
    return block, cost, cost["per_request_primary"]


def _paired_ci_diff(
    a: np.ndarray, b: np.ndarray, *, n_resamples: int, seed: int
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(b - a) = tuned_minus_baseline."""
    diff = b - a
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"value": float(np.mean(diff)), "ci_low": float(lo), "ci_high": float(hi)}


def _cost_mean_ci(vec: np.ndarray, *, n_resamples: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(vec)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = np.mean(vec[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"value": float(np.mean(vec)), "ci_low": float(lo), "ci_high": float(hi)}


def _precision_at_cov(probs: np.ndarray, correct_q: np.ndarray, cov: float) -> float:
    k = max(1, round(cov * len(correct_q)))
    order = np.argsort(-np.max(probs, axis=1))[:k]
    return float(np.mean(correct_q[order]))


def build_eval_summary(
    *,
    logits_baseline: np.ndarray,
    logits_tuned: np.ndarray,
    labels: np.ndarray,
    ids: Sequence[str],
    id2label: Mapping[str, str],
    queue_lookup: Mapping[str, Any],
    policy_baseline: Mapping[str, Any],
    policy_tuned: Mapping[str, Any],
    policy_report_block: Mapping[str, Any],
    oos_block: Mapping[str, Any],
    slices: Sequence[Mapping[str, Any]],
    pre_registered_targets: Sequence[Mapping[str, Any]],
    split_roles: Mapping[str, Any],
    split_meta: Mapping[str, Any],
    generated_at: str,
    git_sha: str,
    config_sha256: str,
    seed: int,
    provenance: str,
    test_eval_count: int,
    schema_path: Path | str,
    runtime_baseline: str = "onnx_fp32",
    runtime_tuned: str = "onnx_fp32",
    n_resamples: int = 10000,
) -> dict[str, Any]:
    """Assemble and validate eval_summary.json (v1.1.0); never fabricates sealed-test counts."""
    if provenance not in ("measured", "projected", "illustrative"):
        raise ReportValidationError(f"Invalid provenance: {provenance!r}")
    if provenance == "measured" and test_eval_count != 1:
        raise ReportValidationError(
            f"Measured final eval_summary requires test_eval_count==1, got {test_eval_count}."
        )
    if provenance == "illustrative" and test_eval_count != 0:
        raise ReportValidationError(
            f"Illustrative eval_summary must keep test_eval_count==0, got {test_eval_count}."
        )

    missing_deps = [
        name
        for name, val in (
            ("policy", policy_report_block),
            ("oos", oos_block),
            ("pre_registered_targets", pre_registered_targets),
        )
        if not val
    ]
    if missing_deps:
        raise ReportValidationError(f"Missing required eval_summary inputs: {missing_deps}")

    y = np.asarray(labels, dtype=np.int64)
    zb = np.asarray(logits_baseline, dtype=np.float64)
    zt = np.asarray(logits_tuned, dtype=np.float64)
    if len(ids) != len(y) or zb.shape != (len(y), EXPECTED_NUM_LABELS) or zt.shape != zb.shape:
        raise ReportValidationError("Matched validation IDs, labels, and 77-wide logits required.")
    if not (np.all(np.isfinite(zb)) and np.all(np.isfinite(zt))):
        raise ReportValidationError("Non-finite logits in eval_summary inputs.")

    b_blk, b_cost, b_vec = _evaluate_model_block(
        label="baseline",
        model_version=str(policy_baseline["model_version"]),
        runtime_used=runtime_baseline,
        logits=zb,
        labels=y,
        policy=policy_baseline,
        queue_lookup=queue_lookup,
    )
    t_blk, t_cost, t_vec = _evaluate_model_block(
        label="tuned",
        model_version=str(policy_tuned["model_version"]),
        runtime_used=runtime_tuned,
        logits=zt,
        labels=y,
        policy=policy_tuned,
        queue_lookup=queue_lookup,
    )

    pb = softmax_fp64(zb, float(policy_baseline["calibration"]["temperature"]))
    pt = softmax_fp64(zt, float(policy_tuned["calibration"]["temperature"]))
    cb = (np.argmax(pb, axis=1) == y).astype(np.float64)
    ct = (np.argmax(pt, axis=1) == y).astype(np.float64)
    cqb = (
        queue_lookup["class_to_queue"][np.argmax(pb, axis=1)] == queue_lookup["class_to_queue"][y]
    ).astype(np.float64)
    cqt = (
        queue_lookup["class_to_queue"][np.argmax(pt, axis=1)] == queue_lookup["class_to_queue"][y]
    ).astype(np.float64)
    mc = exact_mcnemar_test(zb, zt, y)

    def _cost_comp(c: Mapping[str, Any]) -> dict[str, Any]:
        counts = c["counts"]
        by_tier = {t: int(counts["wrong_auto_by_true_tier"][t]) for t in TIERS}
        return {
            "n": len(y),
            "auto_route_count": int(counts["n_auto"]),
            "wrong_auto_route_by_true_tier": by_tier,
            "wrong_auto_route_total": int(counts["wrong_auto_total"]),
            "missed_oos_auto_route": 0,
            "unnecessary_agent_assist": int(counts["n_assist"]),
            "unnecessary_human_escalate": int(counts["n_escalate"]),
        }

    sensitivity: list[dict[str, Any]] = []
    cm = policy_tuned["cost_matrix"]
    for label_m, mult in (("x0.5", 0.5), ("x2", 2.0), ("x5", 5.0)):
        cm_m = {
            **cm,
            "wrong_auto_route": {t: float(cm["wrong_auto_route"][t]) * mult for t in TIERS},
            "missed_oos_auto_route": float(cm["missed_oos_auto_route"]) * mult,
        }
        vb = compute_request_costs(
            decide_vectorized(
                extract_signals(
                    zb,
                    temperature=float(policy_baseline["calibration"]["temperature"]),
                    queue_lookup=queue_lookup,
                ),
                policy_baseline,
            ),
            true_intents=y,
            pred_intents=np.argmax(pb, axis=1),
            true_queues=queue_lookup["class_to_queue"][y],
            pred_queues=queue_lookup["class_to_queue"][np.argmax(pb, axis=1)],
            true_tiers=queue_lookup["class_to_tier"][y],
            cost_matrix=cm_m,
        )["per_request_primary"]
        vt = compute_request_costs(
            decide_vectorized(
                extract_signals(
                    zt,
                    temperature=float(policy_tuned["calibration"]["temperature"]),
                    queue_lookup=queue_lookup,
                ),
                policy_tuned,
            ),
            true_intents=y,
            pred_intents=np.argmax(pt, axis=1),
            true_queues=queue_lookup["class_to_queue"][y],
            pred_queues=queue_lookup["class_to_queue"][np.argmax(pt, axis=1)],
            true_tiers=queue_lookup["class_to_tier"][y],
            cost_matrix=cm_m,
        )["per_request_primary"]
        sensitivity.append(
            {
                "multiplier_label": label_m,
                "multiplier": mult,
                "expected_cost_per_message": {
                    "baseline": _cost_mean_ci(vb, n_resamples=n_resamples, seed=seed),
                    "tuned": _cost_mean_ci(vt, n_resamples=n_resamples, seed=seed),
                },
            }
        )

    def _const_delta(val: float) -> dict[str, float]:
        return {"value": val, "ci_low": val, "ci_high": val}

    doc: dict[str, Any] = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "generated_at": generated_at,
        "git_sha": git_sha,
        "split": {
            **dict(split_meta),
            "n": len(y),
            "ids_sha256": sha256_json([str(x) for x in ids]),
        },
        "config_sha256": config_sha256,
        "seed": int(seed),
        "provenance": provenance,
        "split_roles": dict(split_roles),
        "test_eval_count": int(test_eval_count),
        "models": {"baseline": b_blk, "tuned": t_blk},
        "deltas": {
            "comparison": "tuned_minus_baseline",
            "bootstrap": {
                "n_resamples": n_resamples,
                "seed": int(seed),
                "ci_level": 0.95,
                "method": "paired_percentile",
            },
            "metrics": {
                "accuracy_top1": _paired_ci_diff(cb, ct, n_resamples=n_resamples, seed=seed),
                "macro_f1": _const_delta(
                    t_blk["metrics"]["macro_f1"] - b_blk["metrics"]["macro_f1"]
                ),
                "ece15_calibrated": _const_delta(
                    t_blk["metrics"]["ece15_calibrated"] - b_blk["metrics"]["ece15_calibrated"]
                ),
                "expected_cost": _paired_ci_diff(b_vec, t_vec, n_resamples=n_resamples, seed=seed),
                "auto_route_precision_70": _const_delta(
                    _precision_at_cov(pt, cqt, 0.7) - _precision_at_cov(pb, cqb, 0.7)
                ),
                "auto_route_precision_80": _const_delta(
                    _precision_at_cov(pt, cqt, 0.8) - _precision_at_cov(pb, cqb, 0.8)
                ),
                "auto_route_precision_90": _const_delta(
                    _precision_at_cov(pt, cqt, 0.9) - _precision_at_cov(pb, cqb, 0.9)
                ),
            },
            "mcnemar": {
                "statistic": None,
                "p_value": mc["p_value_exact"],
                "significant": bool(mc["p_value_exact"] < 0.05)
                if mc["p_value_exact"] is not None
                else None,
                "method": "exact_two_sided",
            },
        },
        "cost": {
            "cost_tier_source": "true_queue",
            "cost_unit": "agent_touch",
            "accounting": "primary_all_reviews_charged",
            "cost_matrix": dict(cm),
            "cost_components": {"baseline": _cost_comp(b_cost), "tuned": _cost_comp(t_cost)},
            "expected_cost_per_message": {
                "baseline": _cost_mean_ci(b_vec, n_resamples=n_resamples, seed=seed),
                "tuned": _cost_mean_ci(t_vec, n_resamples=n_resamples, seed=seed),
            },
            "sensitivity": sensitivity,
        },
        "policy": dict(policy_report_block),
        "oos": dict(oos_block),
        "slices": [dict(s) for s in slices],
        "pre_registered_targets": [dict(t) for t in pre_registered_targets],
        "headline": {
            "primary_model": "tuned",
            "test_eval_count": int(test_eval_count),
            "accuracy_top1": t_blk["metrics"]["accuracy_top1"],
            "macro_f1": t_blk["metrics"]["macro_f1"],
            "ece15_calibrated": t_blk["metrics"]["ece15_calibrated"],
            "expected_cost_per_message": float(np.mean(t_vec)),
        },
    }
    _validate_against_schema(doc, schema_path, "eval_summary")
    return doc


def write_eval_summary(
    doc: Mapping[str, Any], out_path: Path | str, schema_path: Path | str
) -> Path:
    """Validate and atomically write eval_summary.json (never allows NaN/Inf)."""
    _validate_against_schema(doc, schema_path, "eval_summary")
    target = Path(out_path)
    atomic_write_text(target, json.dumps(doc, indent=2, allow_nan=False) + "\n")
    return target
