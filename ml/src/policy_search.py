"""CM-TO coordinate grid search, admissibility tie-break, and inner CV pool (Issue #4)."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

if __package__ in (None, ""):
    from policy_core import TIERS, decide_vectorized, extract_signals, fit_temperature
    from policy_eval import compute_request_costs
else:
    from .policy_core import TIERS, decide_vectorized, extract_signals, fit_temperature
    from .policy_eval import compute_request_costs

COORD_NAMES = ("auto_min_p1", "auto_min_margin", "auto_max_entropy", "assist_min_p1")


def _threshold_tuple(tier_thresholds: Mapping[str, Mapping[str, float]]) -> tuple[float, ...]:
    vals: list[float] = []
    for t in TIERS:
        block = tier_thresholds[t]
        for c in COORD_NAMES:
            vals.append(float(block[c]))
    return tuple(vals)


def _eval_thresholds_obj(
    tier_thresholds: Mapping[str, Mapping[str, float]],
    *,
    signals: Mapping[str, np.ndarray],
    base_policy: Mapping[str, Any],
    true_intents: np.ndarray,
    true_queues: np.ndarray,
    true_tiers: np.ndarray,
    cost_matrix: Mapping[str, Any],
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    pol = {
        "oos_guardrail": base_policy["oos_guardrail"],
        "cross_queue_check": base_policy["cross_queue_check"],
        "tier_thresholds": tier_thresholds,
    }
    actions = decide_vectorized(signals, pol)
    cost = compute_request_costs(
        actions,
        true_intents=true_intents,
        pred_intents=signals["top1"],
        true_queues=true_queues,
        pred_queues=signals["top1_queue"],
        true_tiers=true_tiers,
        cost_matrix=cost_matrix,
        sample_weights=sample_weights,
    )
    return {
        "mean_cost": cost["mean_cost_primary"],
        "auto_coverage": cost["auto_coverage"],
        "high_wrong_auto": cost["counts"]["wrong_auto_by_true_tier"]["HIGH"],
        "key": _threshold_tuple(tier_thresholds),
        "tier_thresholds": copy.deepcopy(dict(tier_thresholds)),
    }


def _select_admissible_best(
    visited: Sequence[Mapping[str, Any]], *, tie_delta: float = 0.005
) -> dict[str, Any]:
    """Select best candidate inside [global_min_cost, global_min_cost + tie_delta]."""
    global_min = min(float(v["mean_cost"]) for v in visited)
    band_limit = global_min + float(tie_delta)
    admissible = [v for v in visited if float(v["mean_cost"]) <= band_limit + 1e-12]
    admissible.sort(
        key=lambda v: (
            -float(v["auto_coverage"]),
            float(v["mean_cost"]),
            int(v["high_wrong_auto"]),
            tuple(v["key"]),
        )
    )
    best = dict(admissible[0])
    best["global_min_cost"] = global_min
    best["n_admissible"] = len(admissible)
    best["n_visited"] = len(visited)
    return best


def coordinate_grid_search(
    signals: Mapping[str, np.ndarray],
    *,
    true_intents: np.ndarray,
    true_queues: np.ndarray,
    true_tiers: np.ndarray,
    base_policy: Mapping[str, Any],
    grids: Mapping[str, Sequence[float]],
    starts: Sequence[Mapping[str, Mapping[str, float]]] | None = None,
    tie_delta: float = 0.005,
    max_sweeps: int = 10,
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Deterministic coordinate-descent search with global-min + delta coverage tie-break."""
    cost_matrix = base_policy["cost_matrix"]
    strict_start = {
        t: {
            "auto_min_p1": 0.99,
            "auto_min_margin": 0.50,
            "auto_max_entropy": 0.15,
            "assist_min_p1": 0.70,
        }
        for t in TIERS
    }
    start_list = (
        [copy.deepcopy(dict(s)) for s in starts]
        if starts is not None
        else [copy.deepcopy(dict(base_policy["tier_thresholds"])), strict_start]
    )

    visited_map: dict[tuple[float, ...], dict[str, Any]] = {}
    traces: list[dict[str, Any]] = []

    def _visit(thr: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
        k = _threshold_tuple(thr)
        if k not in visited_map:
            visited_map[k] = _eval_thresholds_obj(
                thr,
                signals=signals,
                base_policy=base_policy,
                true_intents=true_intents,
                true_queues=true_queues,
                true_tiers=true_tiers,
                cost_matrix=cost_matrix,
                sample_weights=sample_weights,
            )
        return visited_map[k]

    for s_idx, init_thr in enumerate(start_list):
        cur = copy.deepcopy(init_thr)
        # Ensure feasible start (0 <= assist_min_p1 <= auto_min_p1 <= 1).
        for t in TIERS:
            if float(cur[t]["assist_min_p1"]) > float(cur[t]["auto_min_p1"]):
                cur[t]["assist_min_p1"] = float(cur[t]["auto_min_p1"])
        cur_eval = _visit(cur)
        seen_states = {cur_eval["key"]}
        converged = "max_sweeps"
        sweeps_done = 0
        for sweep in range(max_sweeps):
            sweeps_done = sweep + 1
            changed = False
            for t in TIERS:
                for coord in COORD_NAMES:
                    best_val = float(cur[t][coord])
                    best_eval = cur_eval
                    for gval in grids[coord]:
                        gv = float(gval)
                        if not (0.0 <= gv <= 1.0):
                            continue
                        if coord == "assist_min_p1" and gv > float(cur[t]["auto_min_p1"]):
                            continue
                        if coord == "auto_min_p1" and gv < float(cur[t]["assist_min_p1"]):
                            continue
                        trial = copy.deepcopy(cur)
                        trial[t][coord] = gv
                        ev = _visit(trial)
                        # Strictly improve cost during descent; final band selection picks best coverage.
                        if (ev["mean_cost"] < best_eval["mean_cost"] - 1e-12) or (
                            abs(ev["mean_cost"] - best_eval["mean_cost"]) <= 1e-12
                            and ev["auto_coverage"] > best_eval["auto_coverage"] + 1e-12
                        ):
                            best_val = gv
                            best_eval = ev
                    if best_val != float(cur[t][coord]):
                        cur[t][coord] = best_val
                        cur_eval = best_eval
                        changed = True
            if not changed:
                converged = "no_change"
                break
            if cur_eval["key"] in seen_states:
                converged = "repeat_state"
                break
            seen_states.add(cur_eval["key"])
        traces.append({"start_index": s_idx, "sweeps": sweeps_done, "reason": converged})

    selected = _select_admissible_best(list(visited_map.values()), tie_delta=tie_delta)
    selected["traces"] = traces
    return selected


def _concat_signal_dicts(parts: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = list(parts[0].keys())
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def _fit_inner_thresholds(
    raw_logits: np.ndarray,
    labels: np.ndarray,
    *,
    queue_lookup: Mapping[str, Any],
    base_policy: Mapping[str, Any],
    grids: Mapping[str, Sequence[float]],
    tie_delta: float,
    max_sweeps: int,
    n_inner_folds: int,
    seed: int,
    energy_quantile: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build inner-OOF signals without leakage and run CM-TO search on pooled inner holdouts."""
    c2q = queue_lookup["class_to_queue"]
    c2t = queue_lookup["class_to_tier"]
    skf = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=seed)
    sig_parts: list[dict[str, np.ndarray]] = []
    ti_parts: list[np.ndarray] = []
    tq_parts: list[np.ndarray] = []
    tt_parts: list[np.ndarray] = []
    e_parts: list[np.ndarray] = []

    for tr_idx, va_idx in skf.split(raw_logits, labels):
        z_tr, y_tr = raw_logits[tr_idx], labels[tr_idx]
        z_va, y_va = raw_logits[va_idx], labels[va_idx]
        t_fit = fit_temperature(z_tr, y_tr)
        s_tr = extract_signals(z_tr, temperature=t_fit["temperature"], queue_lookup=queue_lookup)
        s_va = extract_signals(z_va, temperature=t_fit["temperature"], queue_lookup=queue_lookup)
        sig_parts.append(s_va)
        ti_parts.append(y_va)
        tq_parts.append(c2q[y_va])
        tt_parts.append(c2t[y_va])
        e_parts.append(s_tr["energy_score"])

    # Use mean inner energy quantile threshold solely for inner gate scoring; outer refits cleanly.
    inner_thr = float(
        np.mean([float(np.quantile(e, energy_quantile, method="linear")) for e in e_parts])
    )
    inner_pol = copy.deepcopy(dict(base_policy))
    inner_pol["oos_guardrail"] = {**inner_pol["oos_guardrail"], "energy_threshold": inner_thr}
    pooled_sig = _concat_signal_dicts(sig_parts)
    pooled_ti = np.concatenate(ti_parts, axis=0)
    pooled_tq = np.concatenate(tq_parts, axis=0)
    pooled_tt = np.concatenate(tt_parts, axis=0)
    search = coordinate_grid_search(
        pooled_sig,
        true_intents=pooled_ti,
        true_queues=pooled_tq,
        true_tiers=pooled_tt,
        base_policy=inner_pol,
        grids=grids,
        tie_delta=tie_delta,
        max_sweeps=max_sweeps,
    )
    return search, pooled_sig, pooled_ti, pooled_tq, pooled_tt, np.asarray([inner_thr])
