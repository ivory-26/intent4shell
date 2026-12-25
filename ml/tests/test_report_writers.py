"""Offline tests for ablation_table, validation_logits, and eval_summary writers (Issue #6)."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import report_ablation as ra  # noqa: E402
from ml.src import report_eval_summary as res_mod  # noqa: E402
from ml.src import report_logits as rl  # noqa: E402
from ml.src.contracts_io import load_json  # noqa: E402
from ml.src.policy_core import build_queue_lookup  # noqa: E402


def _null_metrics() -> dict[str, None]:
    return {k: None for k in ra.REQUIRED_METRICS}


def _meas_metrics() -> dict[str, float]:
    return {
        "accuracy_top1": 0.8,
        "accuracy_top3": 0.9,
        "macro_f1": 0.78,
        "weighted_f1": 0.79,
        "ece15": 0.03,
        "nll": 0.9,
    }


def _make_six_rows(*, status: str = "pending") -> list[dict]:
    return [
        {
            "rung": r,
            "name": f"rung{r}",
            "additions": [],
            "config_path": f"ml/configs/r{r}.yaml",
            "config_sha256": None if r == 5 else "a" * 64,
            "status": "not_run" if r == 5 else status,
            "split": "val",
            "metrics": _null_metrics() if (r == 5 or status != "measured") else _meas_metrics(),
        }
        for r in range(6)
    ]


def test_ablation_table_schema_determinism_and_negatives(tmp_path: Path) -> None:
    schema_p = ROOT / "contracts/schemas/ablation_table.schema.json"
    doc = ra.build_ablation_table(
        rows_input=_make_six_rows(status="pending"),
        generated_at="2026-12-25T00:00:00Z",
        git_sha="0" * 40,
        split={"name": "val", "n": 1000},
        config_sha256="b" * 64,
        seed=42,
        provenance="illustrative",
        schema_path=schema_p,
    )
    p1 = ra.write_ablation_table(doc, tmp_path / "a1.json", schema_p)
    p2 = ra.write_ablation_table(doc, tmp_path / "a2.json", schema_p)
    assert p1.read_bytes() == p2.read_bytes()
    assert doc["rows"][5]["status"] == "not_run"

    # Reject duplicate rung, missing rung, illustrative row status, Rung 5 score, NaN metric.
    rows_dup = _make_six_rows()
    rows_dup[1]["rung"] = 0
    rows_miss = _make_six_rows()[:-1]
    rows_ill = _make_six_rows()
    rows_ill[0]["status"] = "illustrative"
    rows_r5 = _make_six_rows()
    rows_r5[5]["metrics"]["accuracy_top1"] = 0.5
    rows_nan = _make_six_rows(status="measured")
    rows_nan[0]["metrics"]["nll"] = float("nan")
    for bad in (rows_dup, rows_miss, rows_ill, rows_r5, rows_nan):
        with pytest.raises(ra.ReportValidationError):
            ra.build_ablation_table(
                rows_input=bad,
                generated_at="2026-12-25T00:00:00Z",
                git_sha="0" * 40,
                split={"name": "val"},
                config_sha256="b" * 64,
                seed=42,
                provenance="illustrative",
                schema_path=schema_p,
            )


def test_validation_logits_roundtrip_gzip_and_negatives(tmp_path: Path) -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    id2label = dict(lm["id2label"])
    ql = build_queue_lookup(id2label, qm)
    schema_p = ROOT / "contracts/schemas/validation_logits.schema.json"
    pol_b = load_json(ROOT / "contracts/routing_policy.json")
    pol_b["calibration"]["temperature"] = 1.0
    pol_b["oos_guardrail"]["energy_threshold"] = -2.0
    pol_t = load_json(ROOT / "contracts/routing_policy.json")
    pol_t["calibration"]["temperature"] = 0.7
    pol_t["oos_guardrail"]["energy_threshold"] = -2.5

    # Include quirky canonical spellings (Refund_not_showing_up & reverted_card_payment?)!
    quirky = [
        int(k)
        for k, v in id2label.items()
        if v in ("Refund_not_showing_up", "reverted_card_payment?")
    ]
    assert len(quirky) == 2
    y = np.array([*quirky, 0, 1], dtype=np.int64)
    ids = [f"invented:val:{i}" for i in range(4)]
    zb = np.zeros((4, 77), dtype=np.float64)
    zt = np.zeros((4, 77), dtype=np.float64)
    for i in range(4):
        zb[i, y[i]] = 3.0
        zt[i, y[i]] = 4.0

    doc = rl.build_validation_logits(
        ids_baseline=ids,
        ids_tuned=ids,
        labels=y,
        logits_baseline=zb,
        logits_tuned=zt,
        split_name="val",
        id2label=id2label,
        queue_lookup=ql,
        policy_baseline=pol_b,
        policy_tuned=pol_t,
        generated_at="2026-12-25T00:00:00Z",
        git_sha="0" * 40,
        config_sha256="c" * 64,
        seed=42,
        provenance="illustrative",
        schema_path=schema_p,
    )
    assert all("text_preview" not in rec for rec in doc["records"])
    assert {r["intent"] for r in doc["records"][:2]} == {
        "Refund_not_showing_up",
        "reverted_card_payment?",
    }
    o1 = rl.write_validation_logits_pair(doc, tmp_path / "r1" / "vl.json", schema_path=schema_p)
    o2 = rl.write_validation_logits_pair(doc, tmp_path / "r2" / "vl.json", schema_path=schema_p)
    assert o1["gz"].read_bytes() == o2["gz"].read_bytes()
    decoded = json.loads(gzip.decompress(o1["gz"].read_bytes()).decode("utf-8"))
    assert decoded["gzip"] is True and decoded["records"] == doc["records"]

    # Reordered IDs and non-finite logits rejected.
    with pytest.raises(ra.ReportValidationError, match="ID ordering"):
        rl.build_validation_logits(
            ids_baseline=ids,
            ids_tuned=list(reversed(ids)),
            labels=y,
            logits_baseline=zb,
            logits_tuned=zt,
            split_name="val",
            id2label=id2label,
            queue_lookup=ql,
            policy_baseline=pol_b,
            policy_tuned=pol_t,
            generated_at="2026-12-25T00:00:00Z",
            git_sha="0" * 40,
            config_sha256="c" * 64,
            seed=42,
            provenance="illustrative",
            schema_path=schema_p,
        )


def test_eval_summary_deltas_cost_and_test_eval_count_guards() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    id2label = dict(lm["id2label"])
    ql = build_queue_lookup(id2label, qm)
    schema_p = ROOT / "contracts/schemas/eval_summary.schema.json"
    pol_b = load_json(ROOT / "contracts/routing_policy.json")
    pol_b.update({"model_version": "baseline-synth"})
    pol_b["calibration"]["temperature"] = 1.0
    pol_b["oos_guardrail"]["energy_threshold"] = -2.0
    pol_t = load_json(ROOT / "contracts/routing_policy.json")
    pol_t.update({"model_version": "tuned-synth"})
    pol_t["calibration"]["temperature"] = 0.8
    pol_t["oos_guardrail"]["energy_threshold"] = -2.5

    ids = [f"synth:{i}" for i in range(10)]
    y = np.arange(10, dtype=np.int64) % 77
    zb = np.zeros((10, 77), dtype=np.float64)
    zt = np.zeros((10, 77), dtype=np.float64)
    for i in range(10):
        zb[i, y[i]] = 3.0 if i < 6 else 0.0
        zt[i, y[i]] = 5.0
    pblk = {
        k: {
            "policy_version": f"{k}-synth",
            "thresholds": pol_t["tier_thresholds"],
            "energy_threshold": -2.5,
            "energy_threshold_quantile": 0.95,
            "cross_queue": {
                "enabled": True,
                "max_margin": 0.1,
                "escalate_if_either_queue_high_risk": True,
            },
            "nested_cv_stability": {
                "n_folds": 5,
                "seed": 42,
                "threshold_intervals": [
                    {"tier": "HIGH", "field": "auto_min_p1", "ci_low": 0.4, "ci_high": 0.4}
                ],
            },
            "bayes_diagnostic": {"agreement_rate": 1.0, "n_compared": 10, "note": "synthetic"},
        }
        for k in ("baseline", "tuned")
    }
    oos_b = {
        "probe": {
            "n": 0,
            "split": {"probe_calib": 0, "probe_eval": 0},
            "sources": ["synth"],
            "synthetic": True,
        },
        "detector_bakeoff": [
            {
                "signal": "energy",
                "auroc": 0.5,
                "fpr_at_95_tpr": 0.5,
                "tpr_at_1_fpr": 0.0,
                "recall_at_operating_threshold": 0.0,
                "id_flag_rate": 0.05,
            }
        ],
        "threshold_sweep": [
            {
                "quantile": 0.95,
                "threshold": -2.5,
                "id_flag_rate": 0.05,
                "oos_recall": 0.0,
                "selected": True,
            }
        ],
    }
    roles = {
        r: {"role": r, "allowed_uses": [], "forbidden_uses": []}
        for r in ("val", "train_fit", "test")
    }
    kw = dict(
        logits_baseline=zb,
        logits_tuned=zt,
        labels=y,
        ids=ids,
        id2label=id2label,
        queue_lookup=ql,
        policy_baseline=pol_b,
        policy_tuned=pol_t,
        policy_report_block=pblk,
        oos_block=oos_b,
        slices=[
            {
                "name": "all",
                "n": 10,
                "accuracy_top1": 1.0,
                "macro_f1": 1.0,
                "notes": "synth",
                "synthetic": True,
            }
        ],
        pre_registered_targets=[
            {"target": "t", "criterion": "c", "status": "pending", "value": None, "evidence": "s"}
        ],
        split_roles=roles,
        split_meta={"name": "val"},
        generated_at="2026-12-25T00:00:00Z",
        git_sha="0" * 40,
        config_sha256="d" * 64,
        seed=42,
        schema_path=schema_p,
        n_resamples=200,
    )
    doc = res_mod.build_eval_summary(**kw, provenance="illustrative", test_eval_count=0)
    assert doc["deltas"]["comparison"] == "tuned_minus_baseline"
    assert doc["deltas"]["metrics"]["accuracy_top1"]["value"] > 0.0
    assert doc["cost"]["cost_tier_source"] == "true_queue"
    assert [s["multiplier_label"] for s in doc["cost"]["sensitivity"]] == ["x0.5", "x2", "x5"]

    with pytest.raises(ra.ReportValidationError, match="test_eval_count==0"):
        res_mod.build_eval_summary(**kw, provenance="illustrative", test_eval_count=1)
    with pytest.raises(ra.ReportValidationError, match="test_eval_count==1"):
        res_mod.build_eval_summary(**kw, provenance="measured", test_eval_count=0)
    with pytest.raises(ra.ReportValidationError, match="Missing required"):
        res_mod.build_eval_summary(
            **{**kw, "oos_block": {}}, provenance="illustrative", test_eval_count=0
        )
