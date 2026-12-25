"""Unit and adversarial tests for policy_core.py and calibrate_policy.py (Issue #4)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.calibrate_policy import (  # noqa: E402
    _select_admissible_best,
    run_nested_policy_fit,
    validate_policy_document,
)
from ml.src.contracts_io import load_json  # noqa: E402
from ml.src.policy_core import (  # noqa: E402
    TIERS,
    build_queue_lookup,
    compute_energy_quantile_sweep,
    compute_energy_scores,
    decide_single,
    decide_vectorized,
    extract_signals,
    fit_temperature,
    softmax_fp64,
    temperature_nll_from_beta,
    temperature_nll_grad_beta,
)
from ml.src.policy_eval import (  # noqa: E402
    compute_bayes_diagnostic,
    compute_request_costs,
    evaluate_golden_precedence_cases,
)


def _load_maps() -> tuple[dict[str, str], dict, dict]:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    pol = load_json(ROOT / "contracts/routing_policy.json")
    return dict(lm["id2label"]), qm, pol


def test_temperature_convexity_fallback_and_energy_shift() -> None:
    rng = np.random.default_rng(7)
    z = rng.normal(scale=2.5, size=(120, 10))
    y = rng.integers(0, 10, size=120)

    # First derivative d(NLL)/db is nondecreasing in b (convexity).
    betas = np.linspace(0.05, 5.0, 25)
    grads = [temperature_nll_grad_beta(float(b), z, y) for b in betas]
    assert all(grads[i] <= grads[i + 1] + 1e-10 for i in range(len(grads) - 1))

    # Overconfident wrong logits -> T > 1 improves NLL.
    z_over = np.full((60, 5), -2.0)
    y_over = np.arange(60) % 5
    for i in range(60):
        z_over[i, (y_over[i] + 1) % 5] = 4.0
    fit = fit_temperature(z_over, y_over)
    assert fit["temperature"] > 1.0
    assert fit["nll_opt"] <= fit["nll_t1"] + 1e-12

    # Flat logits -> T = 1 fallback.
    flat = fit_temperature(np.ones((10, 5)), np.zeros(10, dtype=np.int64))
    assert flat["temperature"] == 1.0
    assert flat["fallback_reason"] == "flat_logits"

    # Bad inputs rejected.
    with pytest.raises(ValueError, match="Non-finite"):
        fit_temperature(np.array([[np.nan, 0.0]]), np.array([0]))
    with pytest.raises(ValueError, match="out of range"):
        fit_temperature(np.array([[0.0, 1.0]]), np.array([5]))

    # Constant row shift preserves probabilities and shifts Energy down by c.
    shift = 3.5
    p0 = softmax_fp64(z, 1.0)
    p1 = softmax_fp64(z + shift, 1.0)
    np.testing.assert_allclose(p0, p1, atol=1e-12)
    e0 = compute_energy_scores(z)
    e1 = compute_energy_scores(z + shift)
    np.testing.assert_allclose(e1, e0 - shift, atol=1e-12)

    # Confirm NLL at optimum never worse than T=1.
    fit_rand = fit_temperature(z, y)
    assert temperature_nll_from_beta(fit_rand["beta"], z, y) <= fit_rand["nll_t1"] + 1e-12


def test_energy_quantile_strict_greater_boundary() -> None:
    energies = np.array([-5.0, -5.0, -4.0, -3.0, -2.0], dtype=np.float64)
    sweep = compute_energy_quantile_sweep(energies, quantiles=(0.50, 0.95))
    # Median is -4.0: strict > flags {-3.0, -2.0} = 2/5 = 0.4, NOT -4.0.
    assert sweep[0]["energy_threshold"] == -4.0
    assert sweep[0]["id_flag_rate"] == pytest.approx(0.4)
    # Ties at exact 0.95 quantile stay unflagged.
    tied = np.full(100, -3.0)
    sw_tied = compute_energy_quantile_sweep(tied, quantiles=(0.95,))
    assert sw_tied[0]["id_flag_rate"] == 0.0


def test_36_golden_cases_and_vectorized_parity() -> None:
    id2label, qm, base_pol = _load_maps()
    cases_doc = load_json(ROOT / "contracts/mocks/precedence_cases.json")
    res = evaluate_golden_precedence_cases(cases_doc, qm)
    assert res["n_cases"] == 36
    assert res["n_passed"] == 36, f"Mismatches: {res['mismatches']}"

    # Cross-check vectorized fast path against scalar reference on 400 random rows + ties.
    ql = build_queue_lookup(id2label, qm)
    rng = np.random.default_rng(123)
    z = rng.normal(scale=1.8, size=(400, 77))
    z[0] = 0.0  # exact tie across all 77 classes
    sigs = extract_signals(z, temperature=1.0, queue_lookup=ql)
    pol = copy.deepcopy(base_pol)
    pol["oos_guardrail"]["energy_threshold"] = float(np.quantile(sigs["energy_score"], 0.90))
    vec = decide_vectorized(sigs, pol)
    act_map = {"AUTO_ROUTE": 0, "AGENT_ASSIST": 1, "HUMAN_ESCALATE": 2}
    for i in range(len(z)):
        q1_id = ql["queue_ids"][int(sigs["top1_queue"][i])]
        q2_id = ql["queue_ids"][int(sigs["top2_queue"][i])]
        act, _codes = decide_single(
            top1_queue=q1_id,
            top2_queue=q2_id,
            top1_tier=ql["queue_tier_str"][int(sigs["top1_queue"][i])],
            top2_tier=ql["queue_tier_str"][int(sigs["top2_queue"][i])],
            p1=float(sigs["p1"][i]),
            p2=float(sigs["p2"][i]),
            entropy_norm=float(sigs["entropy_norm"][i]),
            energy_score=float(sigs["energy_score"][i]),
            policy=pol,
        )
        assert int(vec[i]) == act_map[act], f"Parity mismatch at row {i}"


def test_known_answer_costs_and_tie_band() -> None:
    _, _, pol = _load_maps()
    cm = pol["cost_matrix"]
    # 4 cases:
    # 0: correct auto (HIGH) -> 0
    # 1: wrong LOW auto on true HIGH -> 10 primary, 10 intent
    # 2: wrong-top assist (MEDIUM) -> 0.5 primary, 0 unnecessary-assist count
    # 3: correct-top escalate (LOW) -> 1.0 primary, 1 unnecessary-escalate count
    actions = np.array([0, 0, 1, 2], dtype=np.int8)
    true_i = np.array([1, 2, 3, 4], dtype=np.int64)
    pred_i = np.array([1, 9, 8, 4], dtype=np.int64)
    true_q = np.array([0, 0, 1, 2], dtype=np.int64)
    pred_q = np.array([0, 2, 2, 2], dtype=np.int64)
    true_t = np.array([0, 0, 1, 2], dtype=np.int64)
    out = compute_request_costs(
        actions,
        true_intents=true_i,
        pred_intents=pred_i,
        true_queues=true_q,
        pred_queues=pred_q,
        true_tiers=true_t,
        cost_matrix=cm,
    )
    assert out["mean_cost_primary"] == pytest.approx(11.5 / 4.0)
    assert out["counts"]["wrong_auto_by_true_tier"]["HIGH"] == 1
    assert out["counts"]["unnecessary_assist_correct_queue"] == 0
    assert out["counts"]["unnecessary_escalate_correct_queue"] == 1
    assert out["all_reviews_minus_correct_only_total"] == pytest.approx(0.5)

    # Wrong intent in correct HIGH queue costs 0 primary, 10 intent-level.
    same_q = compute_request_costs(
        np.array([0], dtype=np.int8),
        true_intents=np.array([1]),
        pred_intents=np.array([2]),
        true_queues=np.array([0]),
        pred_queues=np.array([0]),
        true_tiers=np.array([0]),
        cost_matrix=cm,
    )
    assert same_q["mean_cost_primary"] == 0.0
    assert same_q["mean_cost_intent_level"] == 10.0

    # Global-min + delta admissibility band cannot drift past global_min + 0.005.
    visited = [
        {"mean_cost": 1.000, "auto_coverage": 0.40, "high_wrong_auto": 0, "key": (1.0,)},
        {"mean_cost": 1.004, "auto_coverage": 0.55, "high_wrong_auto": 0, "key": (2.0,)},
        {"mean_cost": 1.006, "auto_coverage": 0.90, "high_wrong_auto": 0, "key": (3.0,)},
    ]
    best = _select_admissible_best(visited, tie_delta=0.005)
    assert best["key"] == (2.0,)
    assert best["global_min_cost"] == 1.000


def test_nested_policy_fit_outer_invariance_and_schema() -> None:
    id2label, qm, base_pol = _load_maps()
    plan = load_json(ROOT / "ml/configs/issue4_plan.json")
    # Compact grid for fast deterministic test (<2s).
    small_plan = copy.deepcopy(plan)
    small_plan["policy_and_cmto"]["grids"] = {
        "auto_min_p1": [0.70, 0.85, 0.95],
        "auto_min_margin": [0.05, 0.20],
        "auto_max_entropy": [0.35, 0.55],
        "assist_min_p1": [0.35, 0.55],
    }
    small_plan["policy_and_cmto"]["nested_cv_inner_folds"] = 3
    small_plan["policy_and_cmto"]["max_sweeps_per_start"] = 2

    ql = build_queue_lookup(id2label, qm)
    rng = np.random.default_rng(42)
    # 5 folds x 6 classes? Use 15 classes with >= 10 rows each for clean 3-fold inner StratifiedKFold.
    classes = list(range(15))
    y = np.repeat(classes, 15)
    n = len(y)
    folds = np.tile(np.arange(5), n // 5)
    z = rng.normal(scale=0.6, size=(n, 77))
    for i in range(n):
        z[i, y[i]] += 2.2

    res1 = run_nested_policy_fit(
        z,
        y,
        folds,
        queue_lookup=ql,
        base_policy=base_pol,
        plan=small_plan,
        model_version="tuned-rung3-fixture",
        split_manifest_sha256="a" * 64,
        n_bootstrap_stability=3,
    )
    validate_policy_document(res1["policy"], ROOT / "contracts/schemas/routing_policy.schema.json")
    assert set(res1["sidecar"]["outer_by_predicted_tier"].keys()) == set(TIERS)

    # Leakage invariance: mutate ONLY outer fold 0 labels -> fold 0 fitted params MUST NOT change.
    y_mut = y.copy()
    mask0 = folds == 0
    y_mut[mask0] = (y_mut[mask0] + 1) % 77
    res2 = run_nested_policy_fit(
        z,
        y_mut,
        folds,
        queue_lookup=ql,
        base_policy=base_pol,
        plan=small_plan,
        model_version="tuned-rung3-fixture",
        split_manifest_sha256="a" * 64,
        n_bootstrap_stability=0,
    )
    f0_1 = res1["sidecar"]["outer_fold_details"][0]
    f0_2 = res2["sidecar"]["outer_fold_details"][0]
    assert f0_1["temperature"] == f0_2["temperature"]
    assert f0_1["energy_threshold"] == f0_2["energy_threshold"]
    assert f0_1["tier_thresholds"] == f0_2["tier_thresholds"]

    # Bayes diagnostic check: q_oos=0, diagnostic_only=True, EC(assist) <= EC(escalate).
    bayes = compute_bayes_diagnostic(
        softmax_fp64(z[:20], 1.0),
        top1_queue=ql["class_to_queue"][y[:20]],
        queue_lookup=ql,
        cost_matrix=base_pol["cost_matrix"],
        operational_actions=res1["outer_actions"][:20],
        q_oos=0.0,
    )
    assert bayes["diagnostic_only"] is True
    assert bayes["bayes_action_counts"]["HUMAN_ESCALATE"] == 0
