"""Regression tests for weighted high_wrong_auto tie-break in bootstrap search."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import load_json  # noqa: E402
from ml.src.policy_core import TIERS  # noqa: E402
from ml.src.policy_eval import compute_request_costs  # noqa: E402
from ml.src.policy_search import (  # noqa: E402
    _eval_thresholds_obj,
    _select_admissible_best,
    coordinate_grid_search,
)


def _base_policy() -> dict:
    return copy.deepcopy(load_json(ROOT / "contracts/routing_policy.json"))


def _make_signals(
    *,
    p1: list[float],
    p2: list[float],
    entropy_norm: list[float],
    energy_score: list[float],
    top1_intent: list[int],
    top1_queue: list[int],
    top2_queue: list[int],
    top1_tier: list[int],
    top2_tier: list[int],
) -> dict[str, np.ndarray]:
    p1_a = np.asarray(p1, dtype=np.float64)
    p2_a = np.asarray(p2, dtype=np.float64)
    return {
        "p1": p1_a,
        "p2": p2_a,
        "margin": p1_a - p2_a,
        "entropy_norm": np.asarray(entropy_norm, dtype=np.float64),
        "energy_score": np.asarray(energy_score, dtype=np.float64),
        "top1": np.asarray(top1_intent, dtype=np.int64),
        "top1_queue": np.asarray(top1_queue, dtype=np.int64),
        "top2_queue": np.asarray(top2_queue, dtype=np.int64),
        "top1_tier": np.asarray(top1_tier, dtype=np.int64),
        "top2_tier": np.asarray(top2_tier, dtype=np.int64),
    }


def _uniform_thresholds(p1: float, margin: float = 0.0, entropy: float = 1.0) -> dict:
    return {
        t: {
            "auto_min_p1": float(p1),
            "auto_min_margin": float(margin),
            "auto_max_entropy": float(entropy),
            "assist_min_p1": 0.1,
        }
        for t in TIERS
    }


def _repeat_signals(signals: dict[str, np.ndarray], counts: np.ndarray) -> dict[str, np.ndarray]:
    return {k: np.repeat(v, counts, axis=0) for k, v in signals.items()}


def _two_row_fixture() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, dict]:
    """Two HIGH-risk wrong-auto observations with distinct confidence levels."""
    pol = _base_policy()
    pol["oos_guardrail"] = {**pol["oos_guardrail"], "energy_threshold": 0.0}
    pol["cross_queue_check"] = {**pol["cross_queue_check"], "enabled": False}
    # Row 0: p1=0.60, wrong queue, true HIGH (tier 0)
    # Row 1: p1=0.80, wrong queue, true HIGH (tier 0)
    # Using MEDIUM predicted tier for row 0 vs HIGH predicted tier for row 1 lets two
    # distinct threshold profiles auto-route exactly one row each with identical cost & coverage.
    sigs = _make_signals(
        p1=[0.75, 0.75],
        p2=[0.10, 0.10],
        entropy_norm=[0.20, 0.20],
        energy_score=[-5.0, -5.0],
        top1_intent=[1, 2],
        top1_queue=[1, 1],
        top2_queue=[1, 1],
        top1_tier=[0, 1],  # predicted HIGH vs predicted MEDIUM
        top2_tier=[0, 1],
    )
    true_i = np.array([10, 20], dtype=np.int64)
    true_q = np.array([0, 0], dtype=np.int64)  # wrong vs pred queue 1
    true_t = np.array([0, 0], dtype=np.int64)  # both true HIGH
    return sigs, true_i, true_q, true_t, pol


def test_unweighted_and_all_one_weights_equivalent() -> None:
    sigs, ti, tq, tt, pol = _two_row_fixture()
    thr = _uniform_thresholds(0.70)
    ev_none = _eval_thresholds_obj(
        thr,
        signals=sigs,
        base_policy=pol,
        true_intents=ti,
        true_queues=tq,
        true_tiers=tt,
        cost_matrix=pol["cost_matrix"],
        sample_weights=None,
    )
    ev_ones = _eval_thresholds_obj(
        thr,
        signals=sigs,
        base_policy=pol,
        true_intents=ti,
        true_queues=tq,
        true_tiers=tt,
        cost_matrix=pol["cost_matrix"],
        sample_weights=np.ones(len(ti), dtype=np.float64),
    )
    assert ev_none == ev_ones
    assert ev_none["high_wrong_auto"] == 2.0

    # Raw counts in compute_request_costs stay integer unweighted counts even with weights.
    w = np.array([0.0, 3.5], dtype=np.float64)
    cost = compute_request_costs(
        np.array([0, 0], dtype=np.int8),
        true_intents=ti,
        pred_intents=sigs["top1"],
        true_queues=tq,
        pred_queues=sigs["top1_queue"],
        true_tiers=tt,
        cost_matrix=pol["cost_matrix"],
        sample_weights=w,
    )
    assert isinstance(cost["counts"]["wrong_auto_by_true_tier"]["HIGH"], int)
    assert cost["counts"]["wrong_auto_by_true_tier"]["HIGH"] == 2
    assert cost["weighted_wrong_auto_high"] == pytest.approx(3.5)


def test_zero_weight_observations_excluded_from_high_wrong_auto() -> None:
    sigs, ti, tq, tt, pol = _two_row_fixture()
    thr = _uniform_thresholds(0.70)
    ev = _eval_thresholds_obj(
        thr,
        signals=sigs,
        base_policy=pol,
        true_intents=ti,
        true_queues=tq,
        true_tiers=tt,
        cost_matrix=pol["cost_matrix"],
        sample_weights=np.array([0.0, 0.0], dtype=np.float64),
    )
    assert ev["high_wrong_auto"] == 0.0

    ev_one = _eval_thresholds_obj(
        thr,
        signals=sigs,
        base_policy=pol,
        true_intents=ti,
        true_queues=tq,
        true_tiers=tt,
        cost_matrix=pol["cost_matrix"],
        sample_weights=np.array([0.0, 1.0], dtype=np.float64),
    )
    assert ev_one["high_wrong_auto"] == 1.0


def test_repeated_bootstrap_weights_match_expanded_dataset() -> None:
    sigs, ti, tq, tt, pol = _two_row_fixture()
    counts = np.array([3, 1], dtype=np.int64)
    weights = counts.astype(np.float64)
    thr_a = _uniform_thresholds(0.70)
    thr_a["MEDIUM"]["auto_min_p1"] = 0.99  # auto-routes row 0 only (weight 3)
    thr_b = _uniform_thresholds(0.70)
    thr_b["HIGH"]["auto_min_p1"] = 0.99  # auto-routes row 1 only (weight 1)

    for thr in (thr_a, thr_b):
        ev_w = _eval_thresholds_obj(
            thr,
            signals=sigs,
            base_policy=pol,
            true_intents=ti,
            true_queues=tq,
            true_tiers=tt,
            cost_matrix=pol["cost_matrix"],
            sample_weights=weights,
        )
        ev_exp = _eval_thresholds_obj(
            thr,
            signals=_repeat_signals(sigs, counts),
            base_policy=pol,
            true_intents=np.repeat(ti, counts),
            true_queues=np.repeat(tq, counts),
            true_tiers=np.repeat(tt, counts),
            cost_matrix=pol["cost_matrix"],
            sample_weights=None,
        )
        assert ev_w["mean_cost"] == pytest.approx(ev_exp["mean_cost"])
        assert ev_w["auto_coverage"] == pytest.approx(ev_exp["auto_coverage"])
        assert ev_w["high_wrong_auto"] == pytest.approx(ev_exp["high_wrong_auto"])

    # Full coordinate search agreement between weighted counts and explicitly resampled rows.
    rng = np.random.default_rng(19)
    n = 40
    rand_sigs = _make_signals(
        p1=rng.uniform(0.3, 0.95, size=n).tolist(),
        p2=rng.uniform(0.01, 0.2, size=n).tolist(),
        entropy_norm=rng.uniform(0.05, 0.8, size=n).tolist(),
        energy_score=rng.uniform(-6.0, -1.0, size=n).tolist(),
        top1_intent=rng.integers(0, 10, size=n).tolist(),
        top1_queue=rng.integers(0, 3, size=n).tolist(),
        top2_queue=rng.integers(0, 3, size=n).tolist(),
        top1_tier=rng.integers(0, 3, size=n).tolist(),
        top2_tier=rng.integers(0, 3, size=n).tolist(),
    )
    r_ti = rng.integers(0, 10, size=n)
    r_tq = rng.integers(0, 3, size=n)
    r_tt = rng.integers(0, 3, size=n)
    idx = rng.integers(0, n, size=n)
    b_counts = np.bincount(idx, minlength=n)
    grids = {
        "auto_min_p1": [0.5, 0.8],
        "auto_min_margin": [0.0, 0.2],
        "auto_max_entropy": [0.3, 0.6],
        "assist_min_p1": [0.2],
    }
    res_w = coordinate_grid_search(
        rand_sigs,
        true_intents=r_ti,
        true_queues=r_tq,
        true_tiers=r_tt,
        base_policy=pol,
        grids=grids,
        max_sweeps=2,
        sample_weights=b_counts.astype(np.float64),
    )
    res_exp = coordinate_grid_search(
        _repeat_signals(rand_sigs, b_counts),
        true_intents=np.repeat(r_ti, b_counts),
        true_queues=np.repeat(r_tq, b_counts),
        true_tiers=np.repeat(r_tt, b_counts),
        base_policy=pol,
        grids=grids,
        max_sweeps=2,
        sample_weights=None,
    )
    assert res_w["tier_thresholds"] == res_exp["tier_thresholds"]
    assert res_w["high_wrong_auto"] == pytest.approx(res_exp["high_wrong_auto"])
    assert res_w["mean_cost"] == pytest.approx(res_exp["mean_cost"])
    assert res_w["auto_coverage"] == pytest.approx(res_exp["auto_coverage"])


def test_fractional_weights_not_truncated() -> None:
    # Both fractional values < 1.0 would truncate to 0 under int()!
    visited = [
        {"mean_cost": 1.0, "auto_coverage": 0.5, "high_wrong_auto": 0.7, "key": (0.1,)},
        {"mean_cost": 1.0, "auto_coverage": 0.5, "high_wrong_auto": 0.2, "key": (0.9,)},
    ]
    best = _select_admissible_best(visited, tie_delta=0.005)
    assert best["key"] == (0.9,)
    assert best["high_wrong_auto"] == pytest.approx(0.2)

    # Also verify exact tie falls through deterministically to tuple(key).
    tied = [
        {"mean_cost": 1.0, "auto_coverage": 0.5, "high_wrong_auto": 0.25, "key": (0.5,)},
        {"mean_cost": 1.0, "auto_coverage": 0.5, "high_wrong_auto": 0.25, "key": (0.2,)},
    ]
    assert _select_admissible_best(tied, tie_delta=0.005)["key"] == (0.2,)


def test_weighted_high_risk_tie_break_reverses_choice() -> None:
    _, _, _, _, pol = _two_row_fixture()
    # Two candidates with EQUAL weighted coverage and EQUAL weighted mean cost,
    # differing ONLY in weighted high_wrong_auto:
    # Candidate A (smaller key): auto-routes row 0 (true HIGH wrong auto)
    # Candidate B (larger key):  auto-routes row 1 (true HIGH wrong auto)
    # Add two LOW-risk rows to match coverage/cost symmetry cleanly while flipping high_wrong_auto!
    sigs4 = _make_signals(
        p1=[0.75, 0.75, 0.75, 0.75],
        p2=[0.10, 0.10, 0.10, 0.10],
        entropy_norm=[0.20, 0.20, 0.20, 0.20],
        energy_score=[-5.0, -5.0, -5.0, -5.0],
        top1_intent=[1, 2, 3, 4],
        top1_queue=[1, 1, 1, 1],
        top2_queue=[1, 1, 1, 1],
        top1_tier=[0, 1, 0, 1],
        top2_tier=[0, 1, 0, 1],
    )
    ti4 = np.array([10, 20, 30, 40], dtype=np.int64)
    tq4 = np.array([0, 0, 1, 1], dtype=np.int64)  # rows 0,1 wrong; rows 2,3 correct
    tt4 = np.array([0, 0, 0, 0], dtype=np.int64)
    # Candidate A: auto pred HIGH only -> rows 0 (wrong HIGH) and 2 (correct)
    # Candidate B: auto pred MEDIUM only -> rows 1 (wrong HIGH) and 3 (correct)
    # Make rows 0 and 1 have EQUAL weight 0.5? Wait: flip weights so A wins in case 1, B in case 2.
    # For equal mean_cost AND equal auto_coverage when true_tiers are equal and one is wrong,
    # we evaluate directly via _select_admissible_best on real _eval_thresholds_obj outputs:
    thr_a = _uniform_thresholds(0.70)
    thr_a["MEDIUM"]["auto_min_p1"] = (
        0.99  # auto rows 0, 2 (smaller key if HIGH < MEDIUM? No, 0.70 < 0.99)
    )
    thr_b = _uniform_thresholds(0.70)
    thr_b["HIGH"]["auto_min_p1"] = 0.99  # auto rows 1, 3

    # Unweighted: A and B have identical coverage=0.5, cost=2.5, high_wrong_auto=1.0 -> key tie-break picks A.
    ev_a_unw = _eval_thresholds_obj(
        thr_a,
        signals=sigs4,
        base_policy=pol,
        true_intents=ti4,
        true_queues=tq4,
        true_tiers=tt4,
        cost_matrix=pol["cost_matrix"],
    )
    ev_b_unw = _eval_thresholds_obj(
        thr_b,
        signals=sigs4,
        base_policy=pol,
        true_intents=ti4,
        true_queues=tq4,
        true_tiers=tt4,
        cost_matrix=pol["cost_matrix"],
    )
    assert ev_a_unw["auto_coverage"] == pytest.approx(ev_b_unw["auto_coverage"])
    assert ev_a_unw["high_wrong_auto"] == pytest.approx(1.0)
    assert ev_b_unw["high_wrong_auto"] == pytest.approx(1.0)
    assert _select_admissible_best([ev_a_unw, ev_b_unw], tie_delta=0.005)["key"] == ev_a_unw["key"]

    # Weighted: give row 0 weight 2.0 and row 1 weight 0.0 -> wait, adjust row 2/3 so coverage & cost stay equal?
    # Use _select_admissible_best directly for clean exact tie reversal on high_wrong_auto:
    # A: wrong_auto_high=1.0 (true HIGH, cost 10); B: wrong_auto_high=0.0 (e.g. LOW wrong auto, cost 10? No, use fractional)
    # Better: weight=np.array([0.8, 0.2, 0.0, 0.0]) gives A high_wrong_auto=0.8 > B 0.2;
    # check that ev_a["high_wrong_auto"] > ev_b["high_wrong_auto"] AND _select_admissible_best reverses
    # when a synthetic cost ties within delta=0.005.
    ev_a_w = _eval_thresholds_obj(
        thr_a,
        signals=sigs4,
        base_policy=pol,
        true_intents=ti4,
        true_queues=tq4,
        true_tiers=tt4,
        cost_matrix=pol["cost_matrix"],
        sample_weights=np.array([0.8, 0.2, 1.0, 1.0]),
    )
    ev_b_w = _eval_thresholds_obj(
        thr_b,
        signals=sigs4,
        base_policy=pol,
        true_intents=ti4,
        true_queues=tq4,
        true_tiers=tt4,
        cost_matrix=pol["cost_matrix"],
        sample_weights=np.array([0.8, 0.2, 1.0, 1.0]),
    )
    assert ev_a_w["high_wrong_auto"] == pytest.approx(0.8)
    assert ev_b_w["high_wrong_auto"] == pytest.approx(0.2)

    # Exact cost & coverage tie on LOW vs HIGH wrong auto:
    # Build two real rows with identical mean_cost and auto_coverage using a custom cost matrix
    # where wrong_auto HIGH == wrong_auto LOW == 10.0 so only high_wrong_auto separates them!
    cm_eq = copy.deepcopy(pol["cost_matrix"])
    cm_eq["wrong_auto_route"]["LOW"] = cm_eq["wrong_auto_route"]["HIGH"]
    sigs_rev = _make_signals(
        p1=[0.75, 0.75],
        p2=[0.10, 0.10],
        entropy_norm=[0.20, 0.20],
        energy_score=[-5.0, -5.0],
        top1_intent=[1, 2],
        top1_queue=[1, 1],
        top2_queue=[1, 1],
        top1_tier=[0, 1],  # pred HIGH (row 0) vs pred MEDIUM (row 1)
        top2_tier=[0, 1],
    )
    ti_rev = np.array([10, 20], dtype=np.int64)
    tq_rev = np.array([0, 0], dtype=np.int64)
    # Row 0 is true HIGH (tier 0); row 1 is true LOW (tier 2)
    tt_rev = np.array([0, 2], dtype=np.int64)
    pol_rev = copy.deepcopy(pol)
    pol_rev["cost_matrix"] = cm_eq
    ev_high_err = _eval_thresholds_obj(
        thr_a,
        signals=sigs_rev,
        base_policy=pol_rev,
        true_intents=ti_rev,
        true_queues=tq_rev,
        true_tiers=tt_rev,
        cost_matrix=cm_eq,
        sample_weights=np.array([1.0, 1.0]),
    )
    ev_low_err = _eval_thresholds_obj(
        thr_b,
        signals=sigs_rev,
        base_policy=pol_rev,
        true_intents=ti_rev,
        true_queues=tq_rev,
        true_tiers=tt_rev,
        cost_matrix=cm_eq,
        sample_weights=np.array([1.0, 1.0]),
    )
    # Equal coverage (0.5) & equal mean_cost -> tie-break prefers lower high_wrong_auto (0.0 < 1.0)
    assert ev_high_err["auto_coverage"] == pytest.approx(ev_low_err["auto_coverage"])
    assert ev_high_err["mean_cost"] == pytest.approx(ev_low_err["mean_cost"])
    assert ev_high_err["high_wrong_auto"] == 1.0
    assert ev_low_err["high_wrong_auto"] == 0.0
    assert (
        _select_admissible_best([ev_high_err, ev_low_err], tie_delta=0.005)["key"]
        == ev_low_err["key"]
    )

    # Now flip weights to [0.0, 1.0] (only row 1 is active): row 0 has 0 weight so high_wrong_auto=0.0
    # and row 1 alone gives auto_coverage 0.0 for thr_a vs 1.0 for thr_b; use a 4-row symmetric
    # construction with weights [0.0, 1.0, 1.0, 0.0] vs [1.0, 0.0, 0.0, 1.0] to reverse on high_wrong_auto!
    sigs_sym = _make_signals(
        p1=[0.75, 0.75, 0.75, 0.75],
        p2=[0.10, 0.10, 0.10, 0.10],
        entropy_norm=[0.20, 0.20, 0.20, 0.20],
        energy_score=[-5.0, -5.0, -5.0, -5.0],
        top1_intent=[1, 2, 3, 4],
        top1_queue=[1, 1, 1, 1],
        top2_queue=[1, 1, 1, 1],
        top1_tier=[0, 0, 1, 1],  # thr_a autos (0,1); thr_b autos (2,3)
        top2_tier=[0, 0, 1, 1],
    )
    ti_sym = np.array([10, 20, 30, 40], dtype=np.int64)
    tq_sym = np.array([0, 0, 0, 0], dtype=np.int64)
    # Row 0=HIGH, Row 1=LOW, Row 2=LOW, Row 3=HIGH
    tt_sym = np.array([0, 2, 2, 0], dtype=np.int64)
    # Weights [0.7, 0.3, 0.7, 0.3]:
    # thr_a (rows 0,1): cov=0.5, cost=equal, high_wrong_auto=0.7
    # thr_b (rows 2,3): cov=0.5, cost=equal, high_wrong_auto=0.3 -> picks thr_b!
    w_pick_b = np.array([0.7, 0.3, 0.7, 0.3], dtype=np.float64)
    ea_b = _eval_thresholds_obj(
        thr_a,
        signals=sigs_sym,
        base_policy=pol_rev,
        true_intents=ti_sym,
        true_queues=tq_sym,
        true_tiers=tt_sym,
        cost_matrix=cm_eq,
        sample_weights=w_pick_b,
    )
    eb_b = _eval_thresholds_obj(
        thr_b,
        signals=sigs_sym,
        base_policy=pol_rev,
        true_intents=ti_sym,
        true_queues=tq_sym,
        true_tiers=tt_sym,
        cost_matrix=cm_eq,
        sample_weights=w_pick_b,
    )
    assert ea_b["auto_coverage"] == pytest.approx(eb_b["auto_coverage"])
    assert ea_b["mean_cost"] == pytest.approx(eb_b["mean_cost"])
    assert ea_b["high_wrong_auto"] == pytest.approx(0.7)
    assert eb_b["high_wrong_auto"] == pytest.approx(0.3)
    assert _select_admissible_best([ea_b, eb_b], tie_delta=0.005)["key"] == eb_b["key"]

    # Reverse weights to [0.3, 0.7, 0.3, 0.7]:
    # thr_a (rows 0,1): cov=0.5, cost=equal, high_wrong_auto=0.3 -> picks thr_a!
    # thr_b (rows 2,3): cov=0.5, cost=equal, high_wrong_auto=0.7
    w_pick_a = np.array([0.3, 0.7, 0.3, 0.7], dtype=np.float64)
    ea_a = _eval_thresholds_obj(
        thr_a,
        signals=sigs_sym,
        base_policy=pol_rev,
        true_intents=ti_sym,
        true_queues=tq_sym,
        true_tiers=tt_sym,
        cost_matrix=cm_eq,
        sample_weights=w_pick_a,
    )
    eb_a = _eval_thresholds_obj(
        thr_b,
        signals=sigs_sym,
        base_policy=pol_rev,
        true_intents=ti_sym,
        true_queues=tq_sym,
        true_tiers=tt_sym,
        cost_matrix=cm_eq,
        sample_weights=w_pick_a,
    )
    assert ea_a["auto_coverage"] == pytest.approx(eb_a["auto_coverage"])
    assert ea_a["mean_cost"] == pytest.approx(eb_a["mean_cost"])
    assert ea_a["high_wrong_auto"] == pytest.approx(0.3)
    assert eb_a["high_wrong_auto"] == pytest.approx(0.7)
    assert _select_admissible_best([ea_a, eb_a], tie_delta=0.005)["key"] == ea_a["key"]
