"""Tests for the 3-gate router engine, math stability, golden fixture, and policy overlays."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from backend.app.inference import NUM_LABELS, load_and_validate_contracts
from backend.app.router import (
    PolicyManager,
    PolicyValidationError,
    compute_delta_flags,
    compute_energy_score,
    compute_entropy_norm,
    compute_probabilities,
    evaluate_decision,
    route_logits,
    verify_admin_token,
)
from backend.app.schemas import PolicyOverlayRequest, RoutingPolicy

CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "contracts"
PRECEDENCE_FIXTURE = json.loads(
    (CONTRACTS_DIR / "mocks" / "precedence_cases.json").read_text(encoding="utf-8")
)
CONTRACTS = load_and_validate_contracts(CONTRACTS_DIR)
BASE_POLICY = RoutingPolicy.model_validate_json(
    (CONTRACTS_DIR / "routing_policy.json").read_text(encoding="utf-8")
)


def _merge_fixture_policy(case: dict[str, Any]) -> dict[str, Any]:
    """Per fixture rule, each named top-level section replaces the entire section."""
    policy = copy.deepcopy(PRECEDENCE_FIXTURE["policy"])
    override = case.get("policy_override")
    if isinstance(override, dict):
        for section, value in override.items():
            policy[section] = copy.deepcopy(value)
    return policy


@pytest.mark.parametrize(
    "case",
    PRECEDENCE_FIXTURE["cases"],
    ids=[c["id"] for c in PRECEDENCE_FIXTURE["cases"]],
)
def test_golden_precedence_cases(case: dict[str, Any]) -> None:
    policy = _merge_fixture_policy(case)
    result = evaluate_decision(
        top1=case["top1"],
        p1=case["p1"],
        top2=case["top2"],
        p2=case["p2"],
        entropy_norm=case["entropy_norm"],
        energy_score=case["energy_score"],
        contracts=CONTRACTS,
        policy=policy,
    )
    expected = case["expected"]
    assert result.action == expected["action"]
    assert list(result.reason_codes) == expected["reason_codes"]
    # OOS and conflict escalations must always keep the top-1 queue and risk tier.
    expected_qid = CONTRACTS.intent_to_queue[case["top1"]]
    assert result.top1_queue.id == expected_qid
    assert result.risk_tier == CONTRACTS.queues[expected_qid].risk_tier


def test_precedence_fixture_has_at_least_25_cases_and_all_reason_codes() -> None:
    cases = PRECEDENCE_FIXTURE["cases"]
    assert len(cases) >= 25
    seen_codes = {code for c in cases for code in c["expected"]["reason_codes"]}
    assert seen_codes == {
        "AUTO_ROUTE_GATES_PASSED",
        "AGENT_ASSIST_CROSS_QUEUE_CONFLICT",
        "AGENT_ASSIST_LOW_MARGIN",
        "AGENT_ASSIST_HIGH_ENTROPY",
        "AGENT_ASSIST_P1_BELOW_AUTO_FLOOR",
        "HUMAN_ESCALATE_OOS_HIGH_ENERGY",
        "HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK",
        "HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR",
        "HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR",
    }


def test_softmax_entropy_and_energy_math_and_stability() -> None:
    uniform_logits = np.zeros(NUM_LABELS, dtype=np.float32)
    probs = compute_probabilities(uniform_logits, temperature=1.0)
    assert math.isclose(float(probs.sum()), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(compute_entropy_norm(probs), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    # Energy of all-zero logits with T_e=1 is -ln(77).
    assert math.isclose(
        compute_energy_score(uniform_logits, energy_temperature=1.0),
        -math.log(NUM_LABELS),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )
    # Energy with T_e=2.5 is -2.5 * ln(77).
    assert math.isclose(
        compute_energy_score(uniform_logits, energy_temperature=2.5),
        -2.5 * math.log(NUM_LABELS),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )

    # One-hot distribution has normalized entropy 0.
    one_hot = np.zeros(NUM_LABELS, dtype=np.float64)
    one_hot[0] = 1.0
    assert compute_entropy_norm(one_hot) == 0.0

    # Extreme logits must remain finite with no overflow/NaN.
    extreme = np.full(NUM_LABELS, -1000.0, dtype=np.float32)
    extreme[5] = 1000.0
    p_ext = compute_probabilities(extreme, temperature=0.5)
    assert np.isfinite(p_ext).all()
    assert math.isclose(float(p_ext[5]), 1.0, abs_tol=1e-9)
    assert np.isfinite(compute_energy_score(extreme, energy_temperature=1.0))

    # Higher temperature flattens probabilities (raises entropy).
    peaked = np.zeros(NUM_LABELS, dtype=np.float32)
    peaked[0] = 4.0
    p_cold = compute_probabilities(peaked, temperature=0.5)
    p_warm = compute_probabilities(peaked, temperature=2.0)
    assert compute_entropy_norm(p_warm) > compute_entropy_norm(p_cold)


def test_route_logits_invariants_and_oos_keeps_top1_queue() -> None:
    mgr = PolicyManager({"tuned": BASE_POLICY, "baseline": BASE_POLICY})
    snap = mgr.snapshot("tuned")

    logits = np.full(NUM_LABELS, -4.0, dtype=np.float32)
    target_idx = CONTRACTS.label2id["card_swallowed"]
    logits[target_idx] = 8.0

    resp = route_logits(
        logits,
        model="tuned",
        request_id="req_0123456789abcdef",
        latency_ms=4.2,
        runtime_used="stub",
        model_version="tuned-stub",
        contracts=CONTRACTS,
        snapshot=snap,
    )
    assert resp.predicted_intent == "card_swallowed"
    assert resp.predicted_intent == resp.top3[0].intent
    assert resp.confidence == resp.signals.p1
    assert resp.review_recommendation == resp.action
    assert resp.needs_review == (resp.action != "AUTO_ROUTE")
    assert resp.queue.id == "atm_cash"
    assert resp.risk_tier == "MEDIUM"
    assert resp.policy_overridden is False
    assert resp.contract_version == "1.2.0"
    assert "ATM & Cash" in resp.explanation

    # Force OOS escalation via policy overlay; top-1 queue and risk_tier stay populated.
    oos_snap = mgr.apply_overlay(
        PolicyOverlayRequest(model="tuned", oos_guardrail={"enabled": True, "energy_threshold": -100.0})
    )
    oos_resp = route_logits(
        logits,
        model="tuned",
        request_id="req_fedcba9876543210",
        latency_ms=1.1,
        runtime_used="stub",
        model_version="tuned-stub",
        contracts=CONTRACTS,
        snapshot=oos_snap,
    )
    assert oos_resp.action == "HUMAN_ESCALATE"
    assert oos_resp.needs_review is True
    assert oos_resp.reason_codes == ["HUMAN_ESCALATE_OOS_HIGH_ENERGY"]
    assert oos_resp.queue.id == "atm_cash"
    assert oos_resp.risk_tier == "MEDIUM"
    assert oos_resp.policy_overridden is True
    assert oos_resp.policy_version == "overlay-1"


def test_policy_manager_overlay_isolation_bounds_versioning_and_reset() -> None:
    mgr = PolicyManager({"tuned": BASE_POLICY, "baseline": BASE_POLICY})
    initial = mgr.snapshot("tuned")
    assert initial.policy_overridden is False
    assert initial.overlay_version == "none"

    # Empty overlay and empty nested sections must all be rejected without bumping version.
    for empty_req in (
        PolicyOverlayRequest(model="tuned"),
        PolicyOverlayRequest(model="tuned", tier_thresholds={}),
        PolicyOverlayRequest(model="tuned", tier_thresholds={"HIGH": {}}),
        PolicyOverlayRequest(model="tuned", cost_matrix={"wrong_auto_route": {}}),
    ):
        with pytest.raises(PolicyValidationError, match="at least one field"):
            mgr.apply_overlay(empty_req)
    assert mgr.snapshot("tuned").policy_overridden is False
    assert mgr.snapshot("tuned").overlay_version == "none"

    # Out-of-bounds value rejected by Pydantic.
    with pytest.raises(ValidationError):
        PolicyOverlayRequest(model="tuned", calibration={"temperature": 99.0})

    # Merged assist_min_p1 > auto_min_p1 rejected atomically without bumping version.
    with pytest.raises(PolicyValidationError, match="Invalid merged policy"):
        mgr.apply_overlay(
            PolicyOverlayRequest(
                model="tuned",
                tier_thresholds={"HIGH": {"assist_min_p1": 0.99}},
            )
        )
    assert mgr.snapshot("tuned").policy_overridden is False

    # Valid overlays bump overlay-N and keep baseline untouched.
    s1 = mgr.apply_overlay(
        PolicyOverlayRequest(model="tuned", tier_thresholds={"LOW": {"auto_min_p1": 0.75}})
    )
    s2 = mgr.apply_overlay(
        PolicyOverlayRequest(model="tuned", cost_matrix={"missed_oos_auto_route": 12.0})
    )
    assert s1.overlay_version == "overlay-1"
    assert s2.overlay_version == "overlay-2"
    assert s2.policy.tier_thresholds.LOW.auto_min_p1 == 0.75
    assert s2.policy.cost_matrix.missed_oos_auto_route == 12.0
    assert s2.policy.reported_oof_metrics_per_tier == BASE_POLICY.reported_oof_metrics_per_tier
    assert mgr.snapshot("baseline").policy_overridden is False

    # Reset single model vs both.
    mgr.apply_overlay(
        PolicyOverlayRequest(model="baseline", calibration={"temperature": 1.5})
    )
    mgr.reset("tuned")
    assert mgr.snapshot("tuned").policy_overridden is False
    assert mgr.snapshot("tuned").policy.tier_thresholds.LOW.auto_min_p1 == 0.70
    assert mgr.snapshot("baseline").policy_overridden is True
    mgr.reset("both")
    assert mgr.snapshot("baseline").policy_overridden is False


def test_compute_delta_flags_and_admin_token_guard() -> None:
    mgr = PolicyManager({"tuned": BASE_POLICY, "baseline": BASE_POLICY})
    snap = mgr.snapshot("tuned")

    logits_a = np.full(NUM_LABELS, -3.0, dtype=np.float32)
    logits_a[CONTRACTS.label2id["card_swallowed"]] = 6.0
    logits_b = np.full(NUM_LABELS, -3.0, dtype=np.float32)
    logits_b[CONTRACTS.label2id["compromised_card"]] = 6.0

    r_base = route_logits(
        logits_a,
        model="baseline",
        request_id="req_0000000000000001",
        latency_ms=2.0,
        runtime_used="stub",
        model_version="baseline-stub",
        contracts=CONTRACTS,
        snapshot=snap,
    )
    r_tuned_same = route_logits(
        logits_a,
        model="tuned",
        request_id="req_0000000000000002",
        latency_ms=2.0,
        runtime_used="stub",
        model_version="tuned-stub",
        contracts=CONTRACTS,
        snapshot=snap,
    )
    assert compute_delta_flags(r_base, r_tuned_same) == []

    r_tuned_diff = route_logits(
        logits_b,
        model="tuned",
        request_id="req_0000000000000003",
        latency_ms=2.0,
        runtime_used="stub",
        model_version="tuned-stub",
        contracts=CONTRACTS,
        snapshot=snap,
    )
    flags = compute_delta_flags(r_base, r_tuned_diff)
    assert "RISK_TIER_CHANGED" in flags
    assert "QUEUE_CHANGED" in flags
    assert "INTENT_CHANGED" in flags

    assert verify_admin_token(None, None) is True
    assert verify_admin_token("", "") is True
    assert verify_admin_token(None, "secret-token") is False
    assert verify_admin_token("wrong", "secret-token") is False
    assert verify_admin_token("tökén-✓", "secret-token") is False
    assert verify_admin_token("tökén-✓", "tökén-✓") is True
    assert verify_admin_token("secret-token", "secret-token") is True
