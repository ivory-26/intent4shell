"""Standalone CPU formula & contract regression tests (Issue #7)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import ContractValidationError, load_json, validate_label_map  # noqa: E402
from ml.src.eval_metrics import (  # noqa: E402
    compute_ece_equal_width,
    compute_energy_scores,
    exact_mcnemar_test,
    paired_bootstrap_ci,
    softmax_fp64,
)
from ml.src.policy_core import build_queue_lookup, extract_signals  # noqa: E402
from ml.src.policy_eval import compute_calibration_report, compute_request_costs  # noqa: E402


def test_quirky_labels_verbatim_and_lowercase_rejected() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    id2label = validate_label_map(lm)
    assert id2label["51"] == "Refund_not_showing_up"
    assert id2label["53"] == "reverted_card_payment?"

    bad = dict(lm)
    bad["id2label"] = {**lm["id2label"], "51": "refund_not_showing_up"}
    bad["label2id"] = {v: int(k) for k, v in bad["id2label"].items()}
    with pytest.raises(ContractValidationError, match="Quirky label mismatch"):
        validate_label_map(bad)


def test_probability_entropy_ln77_energy_ece_brier_bootstrap_mcnemar() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)

    # Uniform logits -> p = 1/77, margin = 0, H_norm = 1.0, Energy = -ln(77), Brier = 76/77
    z_unif = np.zeros((2, 77), dtype=np.float64)
    sigs = extract_signals(z_unif, temperature=1.0, queue_lookup=ql)
    np.testing.assert_allclose(sigs["p1"], 1.0 / 77.0, atol=1e-12)
    np.testing.assert_allclose(sigs["margin"], 0.0, atol=1e-12)
    np.testing.assert_allclose(sigs["entropy_norm"], 1.0, atol=1e-12)
    np.testing.assert_allclose(compute_energy_scores(z_unif), -math.log(77.0), atol=1e-12)
    rep_unif = compute_calibration_report(z_unif, np.array([0, 1]), temperature=1.0)
    assert rep_unif["brier"] == pytest.approx(76.0 / 77.0, abs=1e-12)

    # Production Brier: perfect one-hot ~ 0, completely wrong one-hot ~ 2.
    z_perf = np.full((4, 4), -40.0)
    z_perf[np.arange(4), np.arange(4)] = 40.0
    rep_perf = compute_calibration_report(z_perf, np.arange(4), temperature=1.0)
    assert rep_perf["brier"] == pytest.approx(0.0, abs=1e-12)
    rep_wrong = compute_calibration_report(z_perf, (np.arange(4) + 1) % 4, temperature=1.0)
    assert rep_wrong["brier"] == pytest.approx(2.0, abs=1e-12)

    # Energy direction & temperature scaling
    z_sharp = np.full((1, 77), -2.0)
    z_sharp[0, 0] = 10.0
    assert float(compute_energy_scores(z_sharp)[0]) < float(compute_energy_scores(z_unif[:1])[0])
    assert np.sum(softmax_fp64(z_sharp, temperature=2.0)) == pytest.approx(1.0)

    # ECE 15-bin equal-width interior edge + 1.0 edge
    p_edge = np.array([[0.5, 0.5], [1.0 / 15.0, 14.0 / 15.0], [1.0, 0.0]])
    y_edge = np.array([0, 0, 0])
    ece_edge = compute_ece_equal_width(p_edge, y_edge, n_bins=15)
    assert ece_edge > 0.0
    p_perf = np.zeros((10, 4))
    y_perf = np.arange(10) % 4
    p_perf[np.arange(10), y_perf] = 1.0
    assert compute_ece_equal_width(p_perf, y_perf, n_bins=15) == pytest.approx(0.0)

    # Bootstrap with real discordant gains & losses -> nonzero CI & exact determinism!
    n = 40
    yt = np.zeros(n, dtype=np.int64)
    za = np.full((n, 3), -1.0)
    zb = np.full((n, 3), -1.0)
    za[:20, 0] = 2.0  # A gets 20 right
    za[20:, 1] = 2.0
    zb[:10, 1] = 2.0  # B gets 30 right (gains 20, loses 10 -> +0.25)
    zb[10:, 0] = 2.0
    b1 = paired_bootstrap_ci(za, zb, yt, metric="accuracy", num_labels=3, n_resamples=500, seed=42)
    b2 = paired_bootstrap_ci(za, zb, yt, metric="accuracy", num_labels=3, n_resamples=500, seed=42)
    assert b1 == b2
    assert b1["delta_b_minus_a"] == pytest.approx(0.25)
    assert b1["ci_95_low"] < b1["delta_b_minus_a"] < b1["ci_95_high"]

    # Exact McNemar known discordant case (10 vs 0 -> 2 / 2^10 = 0.001953125)
    ma = np.full((10, 3), -1.0)
    mb = np.full((10, 3), -1.0)
    ym = np.zeros(10, dtype=np.int64)
    ma[:, 1] = 2.0
    mb[:, 0] = 2.0
    mc = exact_mcnemar_test(ma, mb, ym)
    assert mc["a_only_correct"] == 0 and mc["b_only_correct"] == 10
    assert mc["p_value_exact"] == pytest.approx(2.0 / (2**10), abs=1e-7)


def test_queue_vs_intent_cost_components() -> None:
    pol = load_json(ROOT / "contracts/routing_policy.json")
    out = compute_request_costs(
        np.array([0, 0, 1, 2], dtype=np.int8),
        true_intents=np.array([10, 10, 20, 30]),
        pred_intents=np.array([11, 99, 20, 30]),
        true_queues=np.array([0, 0, 1, 2]),
        pred_queues=np.array([0, 2, 1, 2]),
        true_tiers=np.array([0, 0, 1, 2]),
        cost_matrix=pol["cost_matrix"],
    )
    assert out["mean_cost_primary"] == pytest.approx(11.5 / 4.0)
    assert out["mean_cost_intent_level"] == pytest.approx(21.5 / 4.0)
