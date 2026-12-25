"""Focused regression tests for PR #55 review blocker, should-fixes, and code nits (Phase 6K)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import export_cli  # noqa: E402
from ml.src import export_onnx as ex_onnx  # noqa: E402
from ml.src import report_eval_summary as res_mod  # noqa: E402
from ml.src import report_logits as rl_mod  # noqa: E402
from ml.src import sealed_test_guard as stg  # noqa: E402
from ml.src.contracts_io import load_json  # noqa: E402
from ml.src.policy_core import build_queue_lookup  # noqa: E402
from ml.src.report_ablation import ReportValidationError  # noqa: E402


def _valid_oos_block() -> dict[str, Any]:
    return {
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
            {"quantile": 0.95, "threshold": -2.5, "id_flag_rate": 0.05, "oos_recall": 0.0}
        ],
    }


def _synth_policy(
    model_version: str, *, margin_cap: float = 0.10, xq_enabled: bool = True
) -> dict[str, Any]:
    pol = load_json(ROOT / "contracts/routing_policy.json")
    pol["model_version"] = model_version
    pol["calibration"]["temperature"] = 1.0
    pol["oos_guardrail"]["enabled"] = False
    pol["oos_guardrail"]["energy_threshold"] = 100.0
    pol["cross_queue_check"] = {
        "enabled": xq_enabled,
        "max_margin_for_dual_intent_flag": margin_cap,
        "escalate_if_either_queue_high_risk": True,
    }
    return pol


def test_cost_components_use_correct_queue_attribution_and_full_sensitivity() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)
    id2label = dict(lm["id2label"])
    # Pick class 0 (known queue) and another class in a DIFFERENT queue.
    q0 = ql["class_to_queue"][0]
    diff_cls = next(i for i in range(1, 77) if ql["class_to_queue"][i] != q0)
    # 4 rows:
    # row 0: correct queue, AGENT_ASSIST (counts as unnecessary_agent_assist)
    # row 1: wrong queue, AGENT_ASSIST (must NOT count as unnecessary_agent_assist)
    # row 2: correct queue, HUMAN_ESCALATE (counts as unnecessary_human_escalate)
    # row 3: wrong queue, HUMAN_ESCALATE (must NOT count as unnecessary_human_escalate)
    y = np.array([0, 0, 0, 0], dtype=np.int64)
    z = np.full((4, 77), -10.0, dtype=np.float64)
    z[0, 0] = 0.50
    z[0, diff_cls] = 0.40  # moderate conf, correct queue
    z[1, diff_cls] = 0.50
    z[1, 0] = 0.40  # moderate conf, WRONG queue
    z[2, 0] = 0.10
    z[2, diff_cls] = 0.05  # low conf, correct queue
    z[3, diff_cls] = 0.10
    z[3, 0] = 0.05  # low conf, WRONG queue

    # Force exact actions via deterministic tier thresholds (assist rows 0-1, escalate rows 2-3).
    pol_b = _synth_policy("baseline-synth", xq_enabled=False)
    for t in ("HIGH", "MEDIUM", "LOW"):
        pol_b["tier_thresholds"][t] = {
            "auto_min_p1": 0.99,
            "auto_min_margin": 0.99,
            "auto_max_entropy": 0.01,
            "assist_min_p1": 0.52,
        }
    pol_t = _synth_policy("tuned-synth", xq_enabled=False)
    for t in ("HIGH", "MEDIUM", "LOW"):
        pol_t["tier_thresholds"][t] = dict(pol_b["tier_thresholds"][t])

    roles = {
        r: {"role": r, "allowed_uses": [], "forbidden_uses": []}
        for r in ("val", "train_fit", "test")
    }
    p_rep = {
        "policy_version": "1.1.0",
        "thresholds": pol_b["tier_thresholds"],
        "energy_threshold": 100.0,
        "energy_threshold_quantile": 0.95,
        "cross_queue": {
            "enabled": False,
            "max_margin": 0.10,
            "escalate_if_either_queue_high_risk": True,
        },
        "nested_cv_stability": {
            "n_folds": 5,
            "seed": 42,
            "threshold_intervals": [
                {"tier": "HIGH", "field": "auto_min_p1", "ci_low": 0.5, "ci_high": 0.9}
            ],
        },
        "bayes_diagnostic": {"agreement_rate": 1.0, "n_compared": 4, "note": "synth"},
    }
    doc = res_mod.build_eval_summary(
        logits_baseline=z,
        logits_tuned=z,
        labels=y,
        ids=[f"synth:{i}" for i in range(4)],
        id2label=id2label,
        queue_lookup=ql,
        policy_baseline=pol_b,
        policy_tuned=pol_t,
        policy_report_block={"baseline": p_rep, "tuned": p_rep},
        oos_block=_valid_oos_block(),
        slices=[],
        pre_registered_targets=[
            {"target": "t", "criterion": "c", "status": "pending", "value": None, "evidence": "s"}
        ],
        split_roles=roles,
        split_meta={"name": "val"},
        generated_at="2026-12-26T00:00:00Z",
        git_sha="0" * 40,
        config_sha256="a" * 64,
        seed=42,
        provenance="illustrative",
        test_eval_count=0,
        schema_path=ROOT / "contracts/schemas/eval_summary.schema.json",
        n_resamples=20,
    )
    cc = doc["cost"]["cost_components"]["tuned"]
    assert cc["unnecessary_agent_assist"] == 1  # NOT 2 (row 1 is wrong queue)
    assert cc["unnecessary_human_escalate"] == 1  # NOT 2 (row 3 is wrong queue)
    assert "correct-queue attribution" in doc["cost"]["components_note"]
    assert "Raw action counts:" in doc["cost"]["components_note"]
    # Full matrix scaling: x2 doubles ALL primary costs when every row is assist/escalate!
    base_cost = doc["cost"]["expected_cost_per_message"]["tuned"]["value"]
    x05 = next(s for s in doc["cost"]["sensitivity"] if s["multiplier_label"] == "x0.5")[
        "expected_cost_per_message"
    ]["tuned"]["value"]
    x2 = next(s for s in doc["cost"]["sensitivity"] if s["multiplier_label"] == "x2")[
        "expected_cost_per_message"
    ]["tuned"]["value"]
    x5 = next(s for s in doc["cost"]["sensitivity"] if s["multiplier_label"] == "x5")[
        "expected_cost_per_message"
    ]["tuned"]["value"]
    assert x05 == pytest.approx(base_cost * 0.5)
    assert x2 == pytest.approx(base_cost * 2.0)
    assert x5 == pytest.approx(base_cost * 5.0)

    # One-component-at-a-time sidecar reuses policy_eval cleanly.
    sidecar = res_mod.build_component_cost_sensitivity_report(
        logits_baseline=z,
        logits_tuned=z,
        labels=y,
        policy_baseline=pol_b,
        policy_tuned=pol_t,
        queue_lookup=ql,
        multipliers=(0.5, 1.0, 2.0),
        provenance="illustrative",
    )
    assert (
        sidecar["roles"]["tuned"]["components"]["missed_oos_auto_route"]["status"]
        == "unmeasured_awaiting_probe_eval"
    )
    assert (
        sidecar["roles"]["tuned"]["components"]["wrong_auto_route.HIGH"][
            "baseline_component_total_primary"
        ]
        == 0.0
    )
    assert (
        sidecar["roles"]["tuned"]["components"]["unnecessary_agent_assist"]["sweeps"]["x2"][
            "total_cost_primary"
        ]
        > sidecar["roles"]["tuned"]["components"]["unnecessary_agent_assist"]["sweeps"]["x1"][
            "total_cost_primary"
        ]
    )


def test_measured_eval_summary_rejects_missing_missed_oos_counts() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)
    pol = _synth_policy("baseline-synth")
    z = np.zeros((2, 77), dtype=np.float64)
    z[0, 0] = z[1, 1] = 5.0
    with (
        patch.object(
            res_mod, "validate_sealed_eval_receipt", return_value={"freeze_sha256": "f" * 64}
        ),
        pytest.raises(ReportValidationError, match="missed_oos_auto_route_counts"),
    ):
        res_mod.build_eval_summary(
            logits_baseline=z,
            logits_tuned=z,
            labels=np.array([0, 1]),
            ids=["t:0", "t:1"],
            id2label=dict(lm["id2label"]),
            queue_lookup=ql,
            policy_baseline=pol,
            policy_tuned=_synth_policy("tuned-synth"),
            policy_report_block={"baseline": {}, "tuned": {}},
            oos_block=_valid_oos_block(),
            slices=[],
            pre_registered_targets=[
                {
                    "target": "t",
                    "criterion": "c",
                    "status": "pending",
                    "value": None,
                    "evidence": "s",
                }
            ],
            split_roles={"test": {"role": "test", "allowed_uses": [], "forbidden_uses": []}},
            split_meta={"name": "test"},
            generated_at="2026-12-26T00:00:00Z",
            git_sha="0" * 40,
            config_sha256="a" * 64,
            seed=42,
            provenance="measured",
            test_eval_count=1,
            schema_path=ROOT / "contracts/schemas/eval_summary.schema.json",
            missed_oos_auto_route_counts=None,
        )


def test_parity_gate_rejects_spoofed_verified_dict() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    pol = _synth_policy("tuned-synth")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)
    y = np.arange(10, dtype=np.int64) % 77
    z = np.full((10, 77), -2.0, dtype=np.float64)
    z[np.arange(10), y] = 4.0

    # Caller-forged verified=True dict WITHOUT real cryptographic verification context MUST fail closed!
    res = ex_onnx.evaluate_int8_parity_gate(
        z,
        z.copy(),
        y,
        queue_lookup=ql,
        policy_fp32=pol,
        temp_fp32=1.0,
        head_check_result={"passed": True},
        temp_int8=1.0,
        policy_int8=pol,
        runtime_oof_provenance={"verified": True, "split": "train_fit", "runtime": "onnx_int8"},
    )
    assert res["parity_gate"]["passed"] is True
    assert res["selected_runtime"] == "onnx_fp32"
    assert res["fallback_reason"] == "runtime_specific_oof_calibration_unverified"


def test_report_logits_respects_policy_cross_queue_enabled_and_cap() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)
    id2label = dict(lm["id2label"])
    q0 = ql["class_to_queue"][0]
    diff_cls = next(i for i in range(1, 77) if ql["class_to_queue"][i] != q0)
    z = np.full((1, 77), -100.0, dtype=np.float64)
    # Construct exact margin = 0.06 (between 0.05 and 0.10): softmax([0, ln(47/53)])
    z[0, 0] = 0.0
    z[0, diff_cls] = np.log(47.0 / 53.0)

    pol_b = _synth_policy("baseline-synth", margin_cap=0.05, xq_enabled=True)
    pol_t = _synth_policy("tuned-synth", margin_cap=0.10, xq_enabled=False)
    doc = rl_mod.build_validation_logits(
        ids_baseline=["val:0"],
        ids_tuned=["val:0"],
        labels=np.array([0]),
        logits_baseline=z,
        logits_tuned=z,
        split_name="val",
        id2label=id2label,
        queue_lookup=ql,
        policy_baseline=pol_b,
        policy_tuned=pol_t,
        generated_at="2026-12-26T00:00:00Z",
        git_sha="0" * 40,
        config_sha256="a" * 64,
        seed=42,
        provenance="illustrative",
        schema_path=ROOT / "contracts/schemas/validation_logits.schema.json",
    )
    rec = doc["records"][0]
    assert abs(rec["signals_baseline"]["margin"] - 0.06) < 1e-9
    assert rec["signals_baseline"]["cross_queue_conflict"] is False  # cap=0.05 < 0.06
    assert rec["signals_tuned"]["cross_queue_conflict"] is False  # disabled even though cap=0.10

    pol_on = _synth_policy("tuned-synth", margin_cap=0.06, xq_enabled=True)
    doc2 = rl_mod.build_validation_logits(
        ids_baseline=["val:0"],
        ids_tuned=["val:0"],
        labels=np.array([0]),
        logits_baseline=z,
        logits_tuned=z,
        split_name="val",
        id2label=id2label,
        queue_lookup=ql,
        policy_baseline=pol_on,
        policy_tuned=pol_on,
        generated_at="2026-12-26T00:00:00Z",
        git_sha="0" * 40,
        config_sha256="a" * 64,
        seed=42,
        provenance="illustrative",
        schema_path=ROOT / "contracts/schemas/validation_logits.schema.json",
    )
    assert doc2["records"][0]["signals_baseline"]["cross_queue_conflict"] is True  # margin <= cap


def test_sealed_guard_initial_write_failure_notifies_backend_and_locks(tmp_path: Path) -> None:
    events: list[str] = []

    class _Backend:
        def reserve_once(self, freeze_sha256: str, metadata: Any) -> None:
            events.append("reserve_once")

        def mark_completed(self, freeze_sha256: str, receipt: Any) -> None:
            events.append("mark_completed")

        def mark_failed(self, freeze_sha256: str, error_type: str) -> None:
            events.append(f"mark_failed:{error_type}")
            raise RuntimeError("backend down")

    freeze = "f" * 64
    auth = {
        "status": "authorized",
        "purpose": "single_post_freeze_test_pass",
        "release_captain": "captain-synth",
        "freeze_sha256": freeze,
        "split_manifest_sha256": "1" * 64,
        "models": ["baseline", "tuned"],
        "model_digests": {"baseline": "a" * 64, "tuned": "b" * 64},
        "policy_digests": {"baseline": "c" * 64, "tuned": "d" * 64},
        "shared_authority_confirmed": True,
    }
    state_p = tmp_path / "state.json"
    res_p = tmp_path / "results.json"
    reader_called = []
    with (
        patch.object(stg.os, "fsync", side_effect=[OSError("simulated fsync error"), None]),
        pytest.raises(stg.SealedTestGuardError, match="failed_uncertain_partial"),
    ):
        stg.execute_single_sealed_test_pass(
            state_path=state_p,
            results_path=res_p,
            authorization=auth,
            expected_freeze_sha256=freeze,
            reader_fn=lambda: reader_called.append(1) or {},
            reservation_backend=_Backend(),
        )
    assert reader_called == []
    assert events == ["reserve_once", "mark_failed:OSError"]
    saved_state = json.loads(state_p.read_text(encoding="utf-8"))
    assert saved_state["status"] == "failed_uncertain_partial"
    assert saved_state["backend_mark_failed_error_type"] == "RuntimeError"


def test_export_cli_prefreeze_stage_runs_without_freeze_tag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = export_cli.main(["--prefreeze-stage", "--out-dir", str(tmp_path / "missing")])
    assert rc == 2
    assert "BLOCKED" in capsys.readouterr().err
