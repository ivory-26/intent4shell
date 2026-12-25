"""Focused regression tests for calibration_report.py dynamic prose & reconciliation guards."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from ml.src.calibration_report import render_calibration_markdown


def _base_bundle() -> dict[str, Any]:
    tier_row = {
        "n": 100,
        "n_auto": 80,
        "precision": 0.95,
        "coverage": 0.80,
        "expected_cost": 0.25,
    }
    model = {
        "model_version": "tuned-test",
        "temperature": 0.4,
        "raw_nll": 1.2,
        "scaled_nll": 0.7,
        "raw_ece_15": 0.4,
        "scaled_ece_15": 0.02,
        "energy_threshold_q95": -4.0,
        "auto_coverage": 0.8,
        "mean_cost_primary": 0.25,
        "total_cost_primary": 250.0,
        "counterfactual_correct_only_cost_total": 200.0,
        "all_reviews_minus_correct_only_total": 50.0,
        "wrong_auto_true_high": 10,
        "by_predicted_tier": {"HIGH": tier_row, "MEDIUM": tier_row, "LOW": tier_row},
        "policy_sha256": "a" * 64,
    }
    base_m = copy.deepcopy(model)
    base_m["model_version"] = "baseline-test"
    base_m["wrong_auto_true_high"] = 5
    return {
        "meta": {
            "contract_version": "1.1.0",
            "source_git_sha": "0" * 40,
            "plan_sha256": "b" * 64,
            "split_manifest_sha256": "c" * 64,
            "test_eval_count": 0,
        },
        "soup": {
            "baseline": {
                "best_single_acc": 0.7,
                "uniform_acc": 0.69,
                "greedy_acc": 0.7,
                "statistical_winner": "best_single",
                "selected_candidate": "best_single",
                "selection_reason": "test",
            },
            "tuned": {
                "best_single_acc": 0.8,
                "uniform_acc": 0.79,
                "greedy_acc": 0.81,
                "statistical_winner": "best_single",
                "selected_candidate": "best_single",
                "selection_reason": "test",
            },
        },
        "baseline": base_m,
        "tuned": model,
        "paired_policy_delta": {
            "delta": 0.05,
            "ci_95_low": 0.02,
            "ci_95_high": 0.08,
            "n_resamples": 1000,
            "seed": 42,
        },
        "nl_dw_audit": {
            "status": "audited_no_downweighting",
            "n_inspected": 10,
            "n_suspected": 3,
            "n_downweighted": 0,
            "report_sha256": "d" * 64,
        },
        "extended": {
            "wrong_queue_autos": {"baseline": 20, "tuned": 15},
            "cost_sensitivity": {
                "baseline": {"wrong_auto_x5": {"mean_cost_primary": 0.6}},
                "tuned": {"wrong_auto_x5": {"mean_cost_primary": 0.7}},
            },
            "bayes_diagnostic": {
                "baseline": {
                    "agreement_rate": 0.75,
                    "agreement_count": 75,
                    "n_compared": 100,
                    "bayes_action_counts": {
                        "AUTO_ROUTE": 80,
                        "AGENT_ASSIST": 20,
                        "HUMAN_ESCALATE": 0,
                    },
                    "operational_action_counts": {
                        "AUTO_ROUTE": 70,
                        "AGENT_ASSIST": 20,
                        "HUMAN_ESCALATE": 10,
                    },
                },
                "tuned": {
                    "agreement_rate": 0.8,
                    "agreement_count": 80,
                    "n_compared": 100,
                    "bayes_action_counts": {
                        "AUTO_ROUTE": 85,
                        "AGENT_ASSIST": 15,
                        "HUMAN_ESCALATE": 0,
                    },
                    "operational_action_counts": {
                        "AUTO_ROUTE": 75,
                        "AGENT_ASSIST": 15,
                        "HUMAN_ESCALATE": 10,
                    },
                },
            },
            "high_risk_policy_cv_diagnostic": {
                "op_correct": 96,
                "op_auto": 100,
                "op_precision": 0.96,
                "op_coverage": 0.85,
                "diag_correct": 99,
                "diag_auto": 100,
                "diag_precision": 0.99,
                "diag_pred_high_coverage": 0.40,
                "diag_wilson_lower": 0.985,
                "diag_mean_cost": 0.27,
            },
            "nl_dw_provenance": {
                "keep_hard": 5,
                "ambiguous": 2,
                "suspect_mislabel": 3,
                "distinct_true_intents": 3,
                "distinct_pairs": 3,
                "high": 1,
                "medium": 1,
                "low": 1,
                "rationale": "Test rationale.",
                "provenance_note": "Test provenance.",
            },
        },
    }


def test_high_risk_and_bayes_wording_follow_actual_values() -> None:
    b = _base_bundle()
    md_low = render_calibration_markdown(b)
    assert "below the 99% target" in md_low
    assert "remains below 99%" in md_low
    assert "selects `0` `HUMAN_ESCALATE` actions" in md_low
    assert "no repeated pair cluster" in md_low
    assert "because" not in md_low.lower()
    assert "R0 (`0.6000`) has lower mean primary cost than R3 (`0.7000`)" in md_low

    b["extended"]["high_risk_policy_cv_diagnostic"]["op_precision"] = 0.995
    b["extended"]["high_risk_policy_cv_diagnostic"]["diag_wilson_lower"] = 0.992
    b["extended"]["bayes_diagnostic"]["tuned"]["bayes_action_counts"]["HUMAN_ESCALATE"] = 4
    b["extended"]["nl_dw_provenance"]["distinct_pairs"] = 2
    b["extended"]["cost_sensitivity"]["baseline"]["wrong_auto_x5"]["mean_cost_primary"] = 0.8
    md_hi = render_calibration_markdown(b)
    assert "meets or exceeds the 99% target" in md_hi
    assert "meets or exceeds 99%" in md_hi
    assert "selects `4` total `HUMAN_ESCALATE` actions" in md_hi
    assert "repeated true-to-predicted pairs present" in md_hi
    assert "R3 (`0.7000`) has lower mean primary cost than R0 (`0.8000`)" in md_hi


def test_nl_dw_status_and_reconciliation_guards() -> None:
    b = _base_bundle()
    b["nl_dw_audit"]["status"] = "downweighted"
    b["nl_dw_audit"]["n_downweighted"] = 2
    md_dw = render_calibration_markdown(b)
    assert "Treatment experiment: `downweighted` (`n_downweighted=2`" in md_dw
    assert "no weights applied" not in md_dw

    bad_status = _base_bundle()
    bad_status["nl_dw_audit"]["n_downweighted"] = 1
    with pytest.raises(ValueError, match="audited_no_downweighting"):
        render_calibration_markdown(bad_status)

    bad_dw = _base_bundle()
    bad_dw["nl_dw_audit"]["status"] = "downweighted"
    bad_dw["nl_dw_audit"]["n_downweighted"] = 0
    with pytest.raises(ValueError, match="requires n_downweighted > 0"):
        render_calibration_markdown(bad_dw)

    bad_sum = _base_bundle()
    bad_sum["extended"]["nl_dw_provenance"]["keep_hard"] = 4
    with pytest.raises(ValueError, match="do not reconcile with n_inspected"):
        render_calibration_markdown(bad_sum)

    bad_sus = _base_bundle()
    bad_sus["extended"]["nl_dw_provenance"]["suspect_mislabel"] = 2
    bad_sus["extended"]["nl_dw_provenance"]["keep_hard"] = 6
    with pytest.raises(ValueError, match="does not reconcile with n_suspected"):
        render_calibration_markdown(bad_sus)
