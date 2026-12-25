"""Calibration metrics, cost accounting, 36 golden cases, and Bayes diagnostic (Issue #4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from sklearn.metrics import f1_score

if __package__ in (None, ""):
    from eval_metrics import compute_ece_equal_width, softmax_fp64
    from policy_core import TIERS, decide_single
else:
    from .eval_metrics import compute_ece_equal_width, softmax_fp64
    from .policy_core import TIERS, decide_single


def compute_ece_equal_mass(probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 15) -> float:
    """Compute stable equal-mass ECE on top-1 confidence."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    conf = np.max(p, axis=1)
    correct = (np.argmax(p, axis=1) == y).astype(np.float64)
    order = np.argsort(conf, kind="mergesort")
    bins = np.array_split(order, min(n_bins, len(order)))
    n = float(len(y))
    ece = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        ece += (len(b) / n) * abs(float(np.mean(correct[b])) - float(np.mean(conf[b])))
    return float(ece)


def compute_reliability_bins(
    probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 15
) -> list[dict[str, float | int | None]]:
    """Compute 15-bin equal-width reliability diagram statistics."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    conf = np.max(p, axis=1)
    correct = (np.argmax(p, axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out: list[dict[str, float | int | None]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        out.append(
            {
                "bin": i,
                "lower": lo,
                "upper": hi,
                "count": cnt,
                "mean_confidence": float(np.mean(conf[mask])) if cnt > 0 else None,
                "accuracy": float(np.mean(correct[mask])) if cnt > 0 else None,
            }
        )
    return out


def compute_calibration_report(
    raw_logits: np.ndarray, labels: np.ndarray, *, temperature: float
) -> dict[str, Any]:
    """Compute full classification + calibration summary at the given temperature."""
    z = np.asarray(raw_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    num_labels = z.shape[1]
    probs = softmax_fp64(z, temperature=temperature)
    order = np.argsort(-probs, axis=1, kind="mergesort")
    preds = order[:, 0]
    top3 = order[:, : min(3, num_labels)]
    y_oh = np.zeros_like(probs)
    y_oh[np.arange(len(y)), y] = 1.0
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
    nll = float(
        np.mean(logsumexp(z / temperature, axis=1) - (z[np.arange(len(y)), y] / temperature))
    )
    all_cls = list(range(num_labels))
    return {
        "n": len(y),
        "temperature": float(temperature),
        "accuracy_top1": float(np.mean(preds == y)),
        "accuracy_top3": float(np.mean(np.any(top3 == y[:, None], axis=1))),
        "macro_f1": float(f1_score(y, preds, labels=all_cls, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y, preds, labels=all_cls, average="weighted", zero_division=0)
        ),
        "nll": nll,
        "brier": brier,
        "ece_15_equal_width": compute_ece_equal_width(probs, y, n_bins=15),
        "ece_15_equal_mass": compute_ece_equal_mass(probs, y, n_bins=15),
        "reliability_bins": compute_reliability_bins(probs, y, n_bins=15),
    }


def compute_request_costs(
    actions: np.ndarray,
    *,
    true_intents: np.ndarray,
    pred_intents: np.ndarray,
    true_queues: np.ndarray,
    pred_queues: np.ndarray,
    true_tiers: np.ndarray,
    cost_matrix: Mapping[str, Any],
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute primary queue-level cost, intent-level variant, and counterfactual attribution."""
    act = np.asarray(actions, dtype=np.int8)
    wrong_q = pred_queues != true_queues
    wrong_i = pred_intents != true_intents
    tier_costs = np.asarray(
        [
            float(cost_matrix["wrong_auto_route"]["HIGH"]),
            float(cost_matrix["wrong_auto_route"]["MEDIUM"]),
            float(cost_matrix["wrong_auto_route"]["LOW"]),
        ],
        dtype=np.float64,
    )
    c_wrong_auto = tier_costs[true_tiers]
    c_assist = float(cost_matrix["unnecessary_agent_assist"])
    c_esc = float(cost_matrix["unnecessary_human_escalate"])

    per_req_primary = np.where(
        act == 0,
        np.where(wrong_q, c_wrong_auto, 0.0),
        np.where(act == 1, c_assist, c_esc),
    )
    per_req_intent = np.where(
        act == 0,
        np.where(wrong_i, c_wrong_auto, 0.0),
        np.where(act == 1, c_assist, c_esc),
    )

    w = (
        np.ones(len(act), dtype=np.float64)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float64)
    )
    w_sum = float(np.sum(w))
    auto_mask = act == 0
    assist_mask = act == 1
    esc_mask = act == 2
    unnec_assist = assist_mask & (~wrong_q)
    unnec_esc = esc_mask & (~wrong_q)
    wrong_auto_high = auto_mask & wrong_q & (true_tiers == 0)
    wrong_auto_med = auto_mask & wrong_q & (true_tiers == 1)
    wrong_auto_low = auto_mask & wrong_q & (true_tiers == 2)

    return {
        "mean_cost_primary": float(np.sum(w * per_req_primary) / w_sum) if w_sum > 0 else 0.0,
        "mean_cost_intent_level": float(np.sum(w * per_req_intent) / w_sum) if w_sum > 0 else 0.0,
        "auto_coverage": float(np.sum(w * auto_mask) / w_sum) if w_sum > 0 else 0.0,
        "assist_rate": float(np.sum(w * assist_mask) / w_sum) if w_sum > 0 else 0.0,
        "escalate_rate": float(np.sum(w * esc_mask) / w_sum) if w_sum > 0 else 0.0,
        "total_cost_primary": float(np.sum(w * per_req_primary)),
        "weighted_wrong_auto_high": float(np.sum(w * wrong_auto_high)),
        "per_request_primary": per_req_primary,
        "counts": {
            "n": len(act),
            "n_auto": int(np.sum(auto_mask)),
            "n_assist": int(np.sum(assist_mask)),
            "n_escalate": int(np.sum(esc_mask)),
            "wrong_auto_total": int(np.sum(auto_mask & wrong_q)),
            "wrong_auto_by_true_tier": {
                "HIGH": int(np.sum(wrong_auto_high)),
                "MEDIUM": int(np.sum(wrong_auto_med)),
                "LOW": int(np.sum(wrong_auto_low)),
            },
            "unnecessary_assist_correct_queue": int(np.sum(unnec_assist)),
            "unnecessary_escalate_correct_queue": int(np.sum(unnec_esc)),
        },
        "counterfactual_correct_only_cost_total": float(
            np.sum(w * np.where(auto_mask & wrong_q, c_wrong_auto, 0.0))
            + np.sum(w * unnec_assist) * c_assist
            + np.sum(w * unnec_esc) * c_esc
        ),
        "all_reviews_minus_correct_only_total": float(
            np.sum(w * (assist_mask & wrong_q)) * c_assist
            + np.sum(w * (esc_mask & wrong_q)) * c_esc
        ),
    }


def compute_component_cost_sensitivity(
    actions: np.ndarray,
    *,
    true_intents: np.ndarray,
    pred_intents: np.ndarray,
    true_queues: np.ndarray,
    pred_queues: np.ndarray,
    true_tiers: np.ndarray,
    cost_matrix: Mapping[str, Any],
    multipliers: Sequence[float] = (0.2, 0.5, 1.0, 2.0, 5.0),
    oos_missed_auto_count: int | None = None,
) -> dict[str, Any]:
    """Vary one cost component at a time while keeping locked routing decisions unchanged.

    Preserves primary all-review accounting and counterfactual correct-top-only attribution.
    Never introduces OOS rows into the ID OOF objective; ``missed_oos_auto_route`` is kept
    explicitly OOS-only (``unmeasured_awaiting_probe_eval`` when no OOS count is provided).
    """
    base = compute_request_costs(
        actions,
        true_intents=true_intents,
        pred_intents=pred_intents,
        true_queues=true_queues,
        pred_queues=pred_queues,
        true_tiers=true_tiers,
        cost_matrix=cost_matrix,
    )
    mult_vals = sorted({float(m) for m in multipliers})
    if any(not np.isfinite(m) or m <= 0.0 for m in mult_vals):
        raise ValueError("Sensitivity multipliers must be finite and > 0.")

    def _clone_cm() -> dict[str, Any]:
        return {
            "wrong_auto_route": {t: float(cost_matrix["wrong_auto_route"][t]) for t in TIERS},
            "missed_oos_auto_route": float(cost_matrix["missed_oos_auto_route"]),
            "unnecessary_agent_assist": float(cost_matrix["unnecessary_agent_assist"]),
            "unnecessary_human_escalate": float(cost_matrix["unnecessary_human_escalate"]),
        }

    base_total = float(base["total_cost_primary"])
    base_cf_total = float(base["counterfactual_correct_only_cost_total"])
    n_rows = int(base["counts"]["n"])
    counts = base["counts"]

    # Exact baseline component totals in primary (all-reviews) and counterfactual ledgers.
    comp_primary_totals = {
        "wrong_auto_route.HIGH": float(counts["wrong_auto_by_true_tier"]["HIGH"])
        * float(cost_matrix["wrong_auto_route"]["HIGH"]),
        "wrong_auto_route.MEDIUM": float(counts["wrong_auto_by_true_tier"]["MEDIUM"])
        * float(cost_matrix["wrong_auto_route"]["MEDIUM"]),
        "wrong_auto_route.LOW": float(counts["wrong_auto_by_true_tier"]["LOW"])
        * float(cost_matrix["wrong_auto_route"]["LOW"]),
        "unnecessary_agent_assist": float(counts["n_assist"])
        * float(cost_matrix["unnecessary_agent_assist"]),
        "unnecessary_human_escalate": float(counts["n_escalate"])
        * float(cost_matrix["unnecessary_human_escalate"]),
    }
    comp_cf_totals = {
        "wrong_auto_route.HIGH": comp_primary_totals["wrong_auto_route.HIGH"],
        "wrong_auto_route.MEDIUM": comp_primary_totals["wrong_auto_route.MEDIUM"],
        "wrong_auto_route.LOW": comp_primary_totals["wrong_auto_route.LOW"],
        "unnecessary_agent_assist": float(counts["unnecessary_assist_correct_queue"])
        * float(cost_matrix["unnecessary_agent_assist"]),
        "unnecessary_human_escalate": float(counts["unnecessary_escalate_correct_queue"])
        * float(cost_matrix["unnecessary_human_escalate"]),
    }

    components: dict[str, Any] = {}
    for comp_name in (
        "wrong_auto_route.HIGH",
        "wrong_auto_route.MEDIUM",
        "wrong_auto_route.LOW",
        "unnecessary_agent_assist",
        "unnecessary_human_escalate",
    ):
        sweeps: dict[str, dict[str, float]] = {}
        for m_val in mult_vals:
            cm_mod = _clone_cm()
            if comp_name.startswith("wrong_auto_route."):
                tier = comp_name.split(".", 1)[1]
                cm_mod["wrong_auto_route"][tier] *= m_val
            else:
                cm_mod[comp_name] *= m_val
            sc = compute_request_costs(
                actions,
                true_intents=true_intents,
                pred_intents=pred_intents,
                true_queues=true_queues,
                pred_queues=pred_queues,
                true_tiers=true_tiers,
                cost_matrix=cm_mod,
            )
            sweeps[f"x{m_val:g}"] = {
                "multiplier": m_val,
                "mean_cost_primary": float(sc["mean_cost_primary"]),
                "total_cost_primary": float(sc["total_cost_primary"]),
                "counterfactual_correct_only_total": float(
                    sc["counterfactual_correct_only_cost_total"]
                ),
            }
        components[comp_name] = {
            "scope": "in_distribution_oof",
            "baseline_component_total_primary": comp_primary_totals[comp_name],
            "baseline_component_total_counterfactual": comp_cf_totals[comp_name],
            "sweeps": sweeps,
        }

    # OOS-only component kept strictly outside the ID OOF objective.
    if oos_missed_auto_count is None:
        components["missed_oos_auto_route"] = {
            "scope": "oos_only",
            "status": "unmeasured_awaiting_probe_eval",
            "baseline_component_total_primary": None,
            "sweeps": {
                f"x{m_val:g}": {
                    "multiplier": m_val,
                    "missed_oos_unit_cost": float(cost_matrix["missed_oos_auto_route"]) * m_val,
                    "oos_component_total": None,
                }
                for m_val in mult_vals
            },
        }
    else:
        if (
            isinstance(oos_missed_auto_count, bool)
            or not isinstance(oos_missed_auto_count, int)
            or oos_missed_auto_count < 0
        ):
            raise ValueError("oos_missed_auto_count must be a non-negative integer or None.")
        unit = float(cost_matrix["missed_oos_auto_route"])
        base_oos_total = float(oos_missed_auto_count) * unit
        components["missed_oos_auto_route"] = {
            "scope": "oos_only",
            "status": "computed_from_supplied_oos_count",
            "oos_missed_auto_count": oos_missed_auto_count,
            "baseline_component_total_primary": base_oos_total,
            "sweeps": {
                f"x{m_val:g}": {
                    "multiplier": m_val,
                    "missed_oos_unit_cost": unit * m_val,
                    "oos_component_total": base_oos_total * m_val,
                }
                for m_val in mult_vals
            },
        }

    return {
        "n_id": n_rows,
        "multipliers": mult_vals,
        "baseline_total_cost_primary": base_total,
        "baseline_counterfactual_correct_only_total": base_cf_total,
        "components": components,
    }


def evaluate_golden_precedence_cases(
    cases_doc: Mapping[str, Any],
    queue_map: Mapping[str, Any],
) -> dict[str, Any]:
    """Run all golden cases from contracts/mocks/precedence_cases.json against decide_single."""
    base_policy = cases_doc["policy"]
    itq = queue_map["intent_to_queue"]
    q2t = {q["id"]: q["risk_tier"] for q in queue_map["queues"]}
    mismatches: list[dict[str, Any]] = []
    for case in cases_doc["cases"]:
        pol = {
            "tier_thresholds": base_policy["tier_thresholds"],
            "cross_queue_check": base_policy["cross_queue_check"],
            "oos_guardrail": base_policy["oos_guardrail"],
        }
        override = case.get("policy_override") or {}
        for sec in ("tier_thresholds", "cross_queue_check", "oos_guardrail"):
            if sec in override:
                pol[sec] = override[sec]
        q1 = itq[case["top1"]]
        q2 = itq[case["top2"]]
        act, codes = decide_single(
            top1_queue=q1,
            top2_queue=q2,
            top1_tier=q2t[q1],
            top2_tier=q2t[q2],
            p1=case["p1"],
            p2=case["p2"],
            entropy_norm=case["entropy_norm"],
            energy_score=case["energy_score"],
            policy=pol,
        )
        exp = case["expected"]
        if act != exp["action"] or codes != exp["reason_codes"]:
            mismatches.append(
                {
                    "id": case["id"],
                    "expected_action": exp["action"],
                    "got_action": act,
                    "expected_codes": exp["reason_codes"],
                    "got_codes": codes,
                }
            )
    return {
        "n_cases": len(cases_doc["cases"]),
        "n_passed": len(cases_doc["cases"]) - len(mismatches),
        "mismatches": mismatches,
    }


def compute_bayes_diagnostic(
    probs: np.ndarray,
    *,
    top1_queue: np.ndarray,
    queue_lookup: Mapping[str, Any],
    cost_matrix: Mapping[str, Any],
    operational_actions: np.ndarray,
    q_oos: float = 0.0,
) -> dict[str, Any]:
    """Bayes expected-cost-over-queue-posterior diagnostic (evaluation reference only, never shipped)."""
    p = np.asarray(probs, dtype=np.float64)
    n_queues = len(queue_lookup["queue_ids"])
    c2q = queue_lookup["class_to_queue"]
    qt = queue_lookup["queue_tier_idx"]
    tier_costs = np.asarray(
        [
            float(cost_matrix["wrong_auto_route"]["HIGH"]),
            float(cost_matrix["wrong_auto_route"]["MEDIUM"]),
            float(cost_matrix["wrong_auto_route"]["LOW"]),
        ],
        dtype=np.float64,
    )
    q_probs = np.zeros((p.shape[0], n_queues), dtype=np.float64)
    for c_idx in range(p.shape[1]):
        q_probs[:, c2q[c_idx]] += p[:, c_idx]

    q_cost = tier_costs[qt]
    rows = np.arange(p.shape[0])
    total_wrong = q_probs @ q_cost
    same_q_contrib = q_probs[rows, top1_queue] * q_cost[top1_queue]
    ec_auto = (total_wrong - same_q_contrib) + float(q_oos) * float(
        cost_matrix["missed_oos_auto_route"]
    )
    ec_assist = np.full(
        p.shape[0], float(cost_matrix["unnecessary_agent_assist"]), dtype=np.float64
    )
    ec_esc = np.full(p.shape[0], float(cost_matrix["unnecessary_human_escalate"]), dtype=np.float64)

    # Deterministic tie order: AUTO (0) < ASSIST (1) < ESCALATE (2).
    stacked = np.stack([ec_auto, ec_assist, ec_esc], axis=1)
    bayes_actions = np.argmin(stacked, axis=1).astype(np.int8)
    op = np.asarray(operational_actions, dtype=np.int8)
    agree = int(np.sum(bayes_actions == op))
    return {
        "diagnostic_only": True,
        "q_oos": float(q_oos),
        "n_compared": len(op),
        "agreement_count": agree,
        "agreement_rate": float(agree / len(op)) if len(op) else None,
        "bayes_action_counts": {
            "AUTO_ROUTE": int(np.sum(bayes_actions == 0)),
            "AGENT_ASSIST": int(np.sum(bayes_actions == 1)),
            "HUMAN_ESCALATE": int(np.sum(bayes_actions == 2)),
        },
        "operational_action_counts": {
            "AUTO_ROUTE": int(np.sum(op == 0)),
            "AGENT_ASSIST": int(np.sum(op == 1)),
            "HUMAN_ESCALATE": int(np.sum(op == 2)),
        },
        "note": (
            "With default zero-cost optional cells, EC(AGENT_ASSIST) <= EC(HUMAN_ESCALATE) always; "
            "escalations in the shipped 3-gate policy arise from explicit safety gates."
        ),
        "tie_order": ["AUTO_ROUTE", "AGENT_ASSIST", "HUMAN_ESCALATE"],
    }


def _tier_metrics_slice(
    actions: np.ndarray,
    *,
    signals: Mapping[str, np.ndarray],
    true_intents: np.ndarray,
    true_queues: np.ndarray,
    true_tiers: np.ndarray,
    cost_matrix: Mapping[str, Any],
    by: str,
) -> dict[str, dict[str, Any]]:
    group_arr = signals["top1_tier"] if by == "predicted" else true_tiers
    out: dict[str, dict[str, Any]] = {}
    for idx, tname in enumerate(TIERS):
        mask = group_arr == idx
        if not np.any(mask):
            out[tname] = {
                "n": 0,
                "n_auto": 0,
                "precision": None,
                "coverage": None,
                "expected_cost": None,
                "wrong_auto": 0,
            }
            continue
        sub_act = actions[mask]
        sub_cost = compute_request_costs(
            sub_act,
            true_intents=true_intents[mask],
            pred_intents=signals["top1"][mask],
            true_queues=true_queues[mask],
            pred_queues=signals["top1_queue"][mask],
            true_tiers=true_tiers[mask],
            cost_matrix=cost_matrix,
        )
        n_auto = sub_cost["counts"]["n_auto"]
        wrong_auto = sub_cost["counts"]["wrong_auto_total"]
        precision = float((n_auto - wrong_auto) / n_auto) if n_auto > 0 else None
        out[tname] = {
            "n": int(np.sum(mask)),
            "n_auto": n_auto,
            "precision": precision,
            "coverage": float(sub_cost["auto_coverage"]),
            "expected_cost": float(sub_cost["mean_cost_primary"]),
            "wrong_auto": wrong_auto,
        }
    return out


def _ranking_precision_at_coverage(
    signals: Mapping[str, np.ndarray],
    true_queues: np.ndarray,
    *,
    coverages: Sequence[float] = (0.70, 0.80, 0.90),
) -> list[dict[str, float]]:
    """Confidence-ranking precision@coverage diagnostic (distinct from fixed-gate coverage)."""
    order = np.argsort(-signals["p1"], kind="mergesort")
    correct_q = (signals["top1_queue"][order] == true_queues[order]).astype(np.float64)
    n = len(order)
    rows: list[dict[str, float]] = []
    for cov in coverages:
        k = max(1, round(cov * n))
        rows.append(
            {
                "target_coverage": float(cov),
                "n_selected": k,
                "queue_precision": float(np.mean(correct_q[:k])),
            }
        )
    return rows


def compute_paired_policy_deltas(
    base_res: Mapping[str, Any],
    tuned_res: Mapping[str, Any],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """10,000 paired bootstrap CIs (seed 42) for cost reduction (baseline - tuned) and accuracy."""
    bc = np.asarray(base_res["outer_per_request_cost"], dtype=np.float64)
    tc = np.asarray(tuned_res["outer_per_request_cost"], dtype=np.float64)
    ba = np.asarray(base_res["outer_correct_intent"], dtype=np.float64)
    ta = np.asarray(tuned_res["outer_correct_intent"], dtype=np.float64)
    diff_cost = bc - tc  # positive = tuned lowers cost
    diff_acc = ta - ba
    rng = np.random.default_rng(seed)
    n = len(bc)
    chunk = 2000
    dc_s: list[np.ndarray] = []
    da_s: list[np.ndarray] = []
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(m, n))
        dc_s.append(np.mean(diff_cost[idx], axis=1))
        da_s.append(np.mean(diff_acc[idx], axis=1))
    all_dc = np.concatenate(dc_s)
    all_da = np.concatenate(da_s)
    b_only = int(np.sum((ba == 1) & (ta == 0)))
    t_only = int(np.sum((ba == 0) & (ta == 1)))
    disc = b_only + t_only
    p_mcn = float(binomtest(t_only, n=disc, p=0.5, alternative="two-sided").pvalue) if disc else 1.0
    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "cost_reduction_baseline_minus_tuned": {
            "delta": float(np.mean(diff_cost)),
            "ci_95_low": float(np.percentile(all_dc, 2.5)),
            "ci_95_high": float(np.percentile(all_dc, 97.5)),
        },
        "accuracy_delta_tuned_minus_baseline": {
            "delta": float(np.mean(diff_acc)),
            "ci_95_low": float(np.percentile(all_da, 2.5)),
            "ci_95_high": float(np.percentile(all_da, 97.5)),
            "mcnemar_exact_p": p_mcn,
            "baseline_only_correct": b_only,
            "tuned_only_correct": t_only,
        },
    }
