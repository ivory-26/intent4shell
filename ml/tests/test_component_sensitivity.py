"""Focused regression tests for component-wise one-at-a-time cost sensitivity (Stage 1)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.src.policy_eval import compute_component_cost_sensitivity, compute_request_costs

COST_MATRIX = {
    "wrong_auto_route": {"HIGH": 10.0, "MEDIUM": 3.0, "LOW": 1.0},
    "missed_oos_auto_route": 8.0,
    "unnecessary_agent_assist": 0.5,
    "unnecessary_human_escalate": 1.0,
}


def test_component_sensitivity_exact_identity_and_isolation() -> None:
    # 6 synthetic rows covering every cost term:
    # 0: AUTO wrong HIGH (10.0)
    # 1: AUTO wrong MEDIUM (3.0)
    # 2: AUTO wrong LOW (1.0)
    # 3: AUTO correct HIGH (0.0)
    # 4: ASSIST correct LOW (0.5 primary, 0.5 counterfactual)
    # 5: ESCALATE wrong LOW (1.0 primary, 0.0 counterfactual)
    actions = np.array([0, 0, 0, 0, 1, 2], dtype=np.int8)
    true_intents = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    pred_intents = np.array([9, 9, 9, 3, 4, 9], dtype=np.int64)
    true_queues = np.array(["qH", "qM", "qL", "qH", "qL", "qL"])
    pred_queues = np.array(["qX", "qX", "qX", "qH", "qL", "qX"])
    true_tiers = np.array([0, 1, 2, 0, 2, 2], dtype=np.int64)

    base = compute_request_costs(
        actions,
        true_intents=true_intents,
        pred_intents=pred_intents,
        true_queues=true_queues,
        pred_queues=pred_queues,
        true_tiers=true_tiers,
        cost_matrix=COST_MATRIX,
    )
    assert math.isclose(base["total_cost_primary"], 15.5)
    assert math.isclose(base["counterfactual_correct_only_cost_total"], 14.5)

    res = compute_component_cost_sensitivity(
        actions,
        true_intents=true_intents,
        pred_intents=pred_intents,
        true_queues=true_queues,
        pred_queues=pred_queues,
        true_tiers=true_tiers,
        cost_matrix=COST_MATRIX,
        multipliers=(0.2, 0.5, 1.0, 2.0, 5.0),
    )
    assert math.isclose(res["baseline_total_cost_primary"], 15.5)
    assert math.isclose(res["baseline_counterfactual_correct_only_total"], 14.5)

    expected_primary_totals = {
        "wrong_auto_route.HIGH": 10.0,
        "wrong_auto_route.MEDIUM": 3.0,
        "wrong_auto_route.LOW": 1.0,
        "unnecessary_agent_assist": 0.5,
        "unnecessary_human_escalate": 1.0,
    }
    expected_cf_totals = {
        "wrong_auto_route.HIGH": 10.0,
        "wrong_auto_route.MEDIUM": 3.0,
        "wrong_auto_route.LOW": 1.0,
        "unnecessary_agent_assist": 0.5,
        "unnecessary_human_escalate": 0.0,
    }
    for comp, ctot in expected_primary_totals.items():
        c_obj = res["components"][comp]
        assert c_obj["scope"] == "in_distribution_oof"
        assert math.isclose(c_obj["baseline_component_total_primary"], ctot)
        assert math.isclose(
            c_obj["baseline_component_total_counterfactual"], expected_cf_totals[comp]
        )
        for m in (0.2, 0.5, 1.0, 2.0, 5.0):
            sw = c_obj["sweeps"][f"x{m:g}"]
            exp_p = 15.5 + (m - 1.0) * ctot
            exp_cf = 14.5 + (m - 1.0) * expected_cf_totals[comp]
            assert math.isclose(sw["total_cost_primary"], exp_p, abs_tol=1e-12)
            assert math.isclose(sw["mean_cost_primary"], exp_p / 6.0, abs_tol=1e-12)
            assert math.isclose(sw["counterfactual_correct_only_total"], exp_cf, abs_tol=1e-12)

    # Without OOS count, missed_oos_auto_route stays unmeasured & outside ID OOF totals.
    oos = res["components"]["missed_oos_auto_route"]
    assert oos["scope"] == "oos_only"
    assert oos["status"] == "unmeasured_awaiting_probe_eval"
    assert oos["baseline_component_total_primary"] is None
    assert math.isclose(oos["sweeps"]["x5"]["missed_oos_unit_cost"], 40.0)
    assert oos["sweeps"]["x5"]["oos_component_total"] is None


def test_component_sensitivity_oos_fixture_and_validation() -> None:
    actions = np.array([0], dtype=np.int8)
    ti = np.array([0], dtype=np.int64)
    tq = np.array(["qL"])
    tt = np.array([2], dtype=np.int64)
    res = compute_component_cost_sensitivity(
        actions,
        true_intents=ti,
        pred_intents=ti,
        true_queues=tq,
        pred_queues=tq,
        true_tiers=tt,
        cost_matrix=COST_MATRIX,
        oos_missed_auto_count=3,
    )
    oos = res["components"]["missed_oos_auto_route"]
    assert oos["status"] == "computed_from_supplied_oos_count"
    assert math.isclose(oos["baseline_component_total_primary"], 24.0)
    assert math.isclose(oos["sweeps"]["x2"]["oos_component_total"], 48.0)
    assert math.isclose(res["baseline_total_cost_primary"], 0.0)

    with pytest.raises(ValueError, match="finite and > 0"):
        compute_component_cost_sensitivity(
            actions,
            true_intents=ti,
            pred_intents=ti,
            true_queues=tq,
            pred_queues=tq,
            true_tiers=tt,
            cost_matrix=COST_MATRIX,
            multipliers=(0.0, 1.0),
        )
    with pytest.raises(ValueError, match="non-negative integer"):
        compute_component_cost_sensitivity(
            actions,
            true_intents=ti,
            pred_intents=ti,
            true_queues=tq,
            pred_queues=tq,
            true_tiers=tt,
            cost_matrix=COST_MATRIX,
            oos_missed_auto_count=-1,
        )
