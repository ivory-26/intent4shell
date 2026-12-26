"""Offline CPU invariant suite covering all 7 Issue #4 pre-compute checks (no Torch required)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.calibrate_policy import run_nested_policy_fit, validate_policy_document  # noqa: E402
from ml.src.calibration_report import render_calibration_markdown  # noqa: E402
from ml.src.contracts_io import load_json, sha256_file  # noqa: E402
from ml.src.nl_dw_audit import build_noisy_train_audit_report  # noqa: E402
from ml.src.oof_soup import (  # noqa: E402
    OOFIntegrityError,
    benchmark_and_select_soup,
    verify_and_load_fold_archive,
)
from ml.src.policy_core import (  # noqa: E402
    TEMP_MAX,
    TEMP_MIN,
    build_queue_lookup,
    compute_energy_quantile_sweep,
    fit_temperature,
)
from ml.src.policy_eval import _tier_metrics_slice, compute_request_costs  # noqa: E402
from ml.src.split_guard import GuardedSplitLoader  # noqa: E402


def _maps() -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    pol = load_json(ROOT / "contracts/routing_policy.json")
    return dict(lm["id2label"]), qm, pol


def test_oof_vs_guarded_val_separation(tmp_path: Path) -> None:
    """Fold holdout OOF logits (1,801/1,800) and guarded 1,000-row val logits cannot mix."""
    splits_path = ROOT / "artifacts/splits.json"
    if not splits_path.is_file():
        pytest.skip("artifacts/splits.json not present")
    id2label, _qm, _pol = _maps()
    loader = GuardedSplitLoader(
        splits_path,
        schema_path=ROOT / "contracts/splits.schema.json",
        contract_path=ROOT / "contracts/splits.json",
    )
    _fit0, hold0 = loader.get_fold_ids(0)
    val_rows = loader.load_examples("fold_selection", lambda req: [{"id": s} for s in req])
    soup_rows = loader.load_examples("soup_selection", lambda req: [{"id": s} for s in req])
    val_ids = [r["id"] for r in val_rows]
    assert [r["id"] for r in soup_rows] == val_ids
    assert len(val_ids) == 1000
    assert not (set(val_ids) & set(hold0))

    # Archive containing 1,000 val IDs MUST be rejected by fold holdout loader.
    npz_path = tmp_path / "wrong_val.npz"
    z_val = np.zeros((1000, 77), dtype=np.float32)
    np.savez_compressed(
        npz_path,
        logits=z_val,
        labels=np.zeros(1000, dtype=np.int64),
        ids=np.asarray(val_ids, dtype=str),
        label_names=np.asarray([id2label[str(i)] for i in range(77)], dtype=str),
    )
    meta = {
        "file": npz_path.name,
        "sha256": sha256_file(npz_path),
        "n_rows": 1000,
        "num_labels": 77,
        "fold": 0,
        "epoch": 3,
        "smoke": False,
        "config_hash": "a" * 64,
        "provenance_hashes": {"config_hash": "a" * 64},
    }
    npz_path.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(OOFIntegrityError, match="n_rows mismatch"):
        verify_and_load_fold_archive(
            npz_path,
            expected_fold=0,
            expected_ids=hold0,
            expected_labels=None,
            id2label=id2label,
        )

    # Soup benchmark rejects fold-holdout-sized logits paired with 1,000 val labels.
    bad_fold_logits = {f: np.zeros((len(hold0), 77), dtype=np.float64) for f in range(5)}
    with pytest.raises(OOFIntegrityError, match="Invalid val logits shape"):
        benchmark_and_select_soup(
            bad_fold_logits, np.zeros(1000, dtype=np.int64), n_resamples=100, seed=42
        )


def test_temperature_bounds_endpoints_and_energy_090_099_sweep() -> None:
    """Checks [0.05, 20.0] + T=1.0 endpoint optimality and 0.90..0.99 strict > energy sweep."""
    # Extreme overconfidence hits upper bound region (T > 1) and stays <= 20.0.
    z_over = np.full((50, 4), -5.0)
    y_over = np.arange(50) % 4
    for i in range(50):
        z_over[i, (y_over[i] + 1) % 4] = 5.0
    fit_hi = fit_temperature(z_over, y_over)
    assert TEMP_MIN <= fit_hi["temperature"] <= TEMP_MAX
    assert fit_hi["nll_opt"] <= fit_hi["nll_t1"] + 1e-12

    # Mildly underconfident correct logits -> T < 1 improves NLL and stays >= 0.05.
    z_under = np.full((50, 4), 0.0)
    y_under = np.arange(50) % 4
    for i in range(50):
        z_under[i, y_under[i]] = 0.05
    fit_lo = fit_temperature(z_under, y_under)
    assert TEMP_MIN <= fit_lo["temperature"] < 1.0
    assert fit_lo["nll_opt"] <= fit_lo["nll_t1"] + 1e-12

    # Exact 0.90..0.99 sweep with strict > boundary.
    energies = np.linspace(-10.0, 0.0, 101)
    sweep = compute_energy_quantile_sweep(energies, quantiles=(0.90, 0.92, 0.95, 0.97, 0.99))
    assert [r["quantile"] for r in sweep] == [0.90, 0.92, 0.95, 0.97, 0.99]
    assert sweep[2]["energy_threshold"] == pytest.approx(-0.5)
    assert sweep[2]["id_flag_rate"] == pytest.approx(5 / 101)
    # Exact threshold equals element -> NOT flagged under strict >.
    assert all(0.0 <= r["id_flag_rate"] <= 1.0 for r in sweep)
    assert [r["id_flag_rate"] for r in sweep] == sorted(
        (r["id_flag_rate"] for r in sweep), reverse=True
    )


def test_zero_coverage_undefined_precision_is_null() -> None:
    """When zero predictions auto-route in a tier, precision is None (JSON null) and support is 0."""
    id2label, qm, pol = _maps()
    ql = build_queue_lookup(id2label, qm)
    actions = np.array([1, 2, 1], dtype=np.int8)  # zero AUTO_ROUTE
    signals = {
        "top1": np.array([0, 1, 2], dtype=np.int64),
        "top1_queue": ql["class_to_queue"][[0, 1, 2]],
        "top1_tier": np.array([0, 0, 1], dtype=np.int64),  # zero LOW predicted
    }
    sl = _tier_metrics_slice(
        actions,
        signals=signals,
        true_intents=np.array([0, 1, 2], dtype=np.int64),
        true_queues=ql["class_to_queue"][[0, 1, 2]],
        true_tiers=np.array([0, 0, 1], dtype=np.int64),
        cost_matrix=pol["cost_matrix"],
        by="predicted",
    )
    assert sl["HIGH"]["n_auto"] == 0 and sl["HIGH"]["precision"] is None
    assert sl["LOW"]["n"] == 0 and sl["LOW"]["precision"] is None
    assert sl["LOW"]["coverage"] is None and sl["LOW"]["expected_cost"] is None

    # Primary vs counterfactual attribution ledger consistency.
    cost = compute_request_costs(
        np.array([0, 0, 1, 2], dtype=np.int8),
        true_intents=np.array([0, 1, 2, 3]),
        pred_intents=np.array([0, 9, 8, 3]),
        true_queues=np.array([0, 0, 1, 2]),
        pred_queues=np.array([0, 2, 2, 2]),
        true_tiers=np.array([0, 0, 1, 2]),
        cost_matrix=pol["cost_matrix"],
    )
    assert cost["total_cost_primary"] == pytest.approx(
        cost["counterfactual_correct_only_cost_total"]
        + cost["all_reviews_minus_correct_only_total"]
    )


def test_baseline_tuned_policy_and_audit_schemas_v110() -> None:
    """Validate routing_policy.{baseline,tuned}.json and noisy_train_audit.json v1.2.0 schemas."""
    id2label, qm, base_pol = _maps()
    plan = load_json(ROOT / "ml/configs/issue4_plan.json")
    small_plan = copy.deepcopy(plan)
    small_plan["policy_and_cmto"]["grids"] = {
        "auto_min_p1": [0.75, 0.90],
        "auto_min_margin": [0.05, 0.20],
        "auto_max_entropy": [0.35, 0.55],
        "assist_min_p1": [0.35, 0.55],
    }
    small_plan["policy_and_cmto"]["nested_cv_inner_folds"] = 3
    small_plan["policy_and_cmto"]["max_sweeps_per_start"] = 2

    ql = build_queue_lookup(id2label, qm)
    rng = np.random.default_rng(99)
    y = np.repeat(np.arange(15), 15)
    folds = np.tile(np.arange(5), len(y) // 5)
    z = rng.normal(scale=0.5, size=(len(y), 77))
    z[np.arange(len(y)), y] += 2.0

    for mv in ("baseline-rung0-fixture", "tuned-rung3-fixture"):
        res = run_nested_policy_fit(
            z,
            y,
            folds,
            queue_lookup=ql,
            base_policy=base_pol,
            plan=small_plan,
            model_version=mv,
            split_manifest_sha256="a" * 64,
            n_bootstrap_stability=0,
        )
        pol_doc = res["policy"]
        validate_policy_document(pol_doc, ROOT / "contracts/schemas/routing_policy.schema.json")
        assert pol_doc["contract_version"] == "1.2.0"
        assert pol_doc["splits"]["test_eval_count"] == 0

    audit = build_noisy_train_audit_report(
        git_sha="0" * 40,
        config_sha256="c" * 64,
        inspected_top_fraction=0.01,
        candidates=[
            {
                "sample_id": "banking77:train:00001",
                "text_sha256": "d" * 64,
                "true_intent": "card_not_working",
                "predicted_intent": "contactless_not_working",
                "oof_loss": 2.5,
            }
        ],
        validated_answers=[
            {
                "sample_id": "banking77:train:00001",
                "text_sha256": "d" * 64,
                "decision": "KEEP_HARD",
                "note": "Plausible hard example.",
            }
        ],
        schema_path=ROOT / "contracts/schemas/noisy_train_audit.schema.json",
        status="audited_no_downweighting",
    )
    assert audit["contract_version"] == "1.2.0"
    assert audit["status"] == "audited_no_downweighting"
    assert audit["treatment_control_delta"]["delta"] is None
    assert audit["guardrails"]["tail_class_recall_delta"] is None
    assert audit["guardrails"]["high_tier_recall_delta"] is None


def test_deterministic_calibration_markdown_and_no_raw_fields() -> None:
    """CALIBRATION.md renderer is deterministic LF-normalized and rejects raw text/logits."""
    tier_row = {"n": 100, "n_auto": 50, "precision": 0.98, "coverage": 0.5, "expected_cost": 0.25}
    model_blk = {
        "model_version": "tuned-rung3",
        "temperature": 1.15,
        "raw_nll": 0.98,
        "scaled_nll": 0.91,
        "raw_ece_15": 0.35,
        "scaled_ece_15": 0.04,
        "energy_threshold_q95": -3.1,
        "auto_coverage": 0.5,
        "mean_cost_primary": 0.25,
        "total_cost_primary": 225.0,
        "counterfactual_correct_only_cost_total": 180.0,
        "all_reviews_minus_correct_only_total": 45.0,
        "wrong_auto_true_high": 1,
        "by_predicted_tier": {"HIGH": tier_row, "MEDIUM": tier_row, "LOW": tier_row},
        "policy_sha256": "a" * 64,
    }
    bundle = {
        "meta": {
            "contract_version": "1.2.0",
            "source_git_sha": "0" * 40,
            "plan_sha256": "b" * 64,
            "split_manifest_sha256": "c" * 64,
            "test_eval_count": 0,
        },
        "soup": {
            "baseline": {
                "best_single_acc": 0.78,
                "uniform_acc": 0.79,
                "greedy_acc": 0.79,
                "statistical_winner": "best_single",
                "selected_candidate": "best_single",
                "selection_reason": "no_soup_cleared_paired_ci_and_ece_gates",
            },
            "tuned": {
                "best_single_acc": 0.85,
                "uniform_acc": 0.86,
                "greedy_acc": 0.86,
                "statistical_winner": "uniform_soup",
                "selected_candidate": "best_single",
                "selection_reason": "fallback_to_single_d4_d20:uniform_soup_lacks_eligible_nested_oof",
            },
        },
        "baseline": {**model_blk, "model_version": "baseline-rung0", "policy_sha256": "e" * 64},
        "tuned": model_blk,
        "paired_policy_delta": {
            "delta": 0.12,
            "ci_95_low": 0.08,
            "ci_95_high": 0.16,
            "n_resamples": 10000,
            "seed": 42,
        },
        "nl_dw_audit": {
            "status": "audited_no_downweighting",
            "n_inspected": 91,
            "n_suspected": 0,
            "n_downweighted": 0,
            "report_sha256": "f" * 64,
        },
    }
    md1 = render_calibration_markdown(bundle)
    md2 = render_calibration_markdown(bundle)
    assert md1 == md2
    assert "\r" not in md1
    assert "audited_no_downweighting" in md1
    assert "fallback_to_single_d4_d20" in md1

    # Raw text / logits fields MUST be rejected.
    with pytest.raises(ValueError, match="Forbidden raw field"):
        render_calibration_markdown({**bundle, "raw_text": "secret customer message"})
    with pytest.raises(ValueError, match="Forbidden raw field"):
        render_calibration_markdown({**bundle, "logits": [[0.1, 0.2]]})
