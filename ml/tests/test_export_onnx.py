"""Unit tests for ml/src/export_onnx.py (ADR-0008 parity gate & ADR-0015 routing stability)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import load_json  # noqa: E402
from ml.src.export_onnx import (  # noqa: E402
    ECE_INCREASE_MAX,
    MACRO_F1_DROP_MAX,
    build_active_model_manifest,
    evaluate_int8_parity_gate,
    verify_fp32_classifier_head,
)
from ml.src.policy_core import build_queue_lookup  # noqa: E402


def test_verify_fp32_classifier_head_fail_closed() -> None:
    good_nodes = [
        {"name": "/distilbert/transformer/layer.0/MatMul", "op_type": "MatMulInteger"},
        {"name": "/pre_classifier/MatMul", "op_type": "MatMul"},
        {"name": "/classifier/MatMul", "op_type": "MatMul"},
    ]
    res_ok = verify_fp32_classifier_head(good_nodes)
    assert res_ok["passed"] is True and res_ok["reason"] == "ok"

    # Quantized classifier node fails
    bad_quant = [
        {"name": "/pre_classifier/MatMul", "op_type": "MatMul"},
        {"name": "/classifier/MatMul", "op_type": "MatMulInteger"},
    ]
    res_q = verify_fp32_classifier_head(bad_quant)
    assert res_q["passed"] is False and "quantized_head_nodes" in res_q["reason"]

    # Missing pre_classifier fails closed
    bad_miss = [{"name": "/classifier/MatMul", "op_type": "MatMul"}]
    res_m = verify_fp32_classifier_head(bad_miss)
    assert res_m["passed"] is False and "pre_classifier" in res_m["reason"]


def test_parity_gate_boundaries_stability_and_manifest() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    pol = load_json(ROOT / "contracts/routing_policy.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)

    n = 40
    y = np.arange(n, dtype=np.int64) % 77
    z_f = np.full((n, 77), -2.0, dtype=np.float64)
    z_f[np.arange(n), y] = 4.0

    # Identical logits -> passes parity, falls back to FP32 if runtime OOF calibration missing.
    res_no_cal = evaluate_int8_parity_gate(
        z_f, z_f.copy(), y, queue_lookup=ql, policy_fp32=pol, temp_fp32=1.0
    )
    assert res_no_cal["parity_gate"]["passed"] is True
    assert res_no_cal["selected_runtime"] == "onnx_fp32"
    assert res_no_cal["fallback_reason"] == "runtime_specific_oof_calibration_unavailable"
    assert res_no_cal["fixed_policy"]["action_flips"] == 0

    # With runtime calibration -> selects onnx_int8.
    res_ok = evaluate_int8_parity_gate(
        z_f,
        z_f.copy(),
        y,
        queue_lookup=ql,
        policy_fp32=pol,
        temp_fp32=1.0,
        temp_int8=1.0,
        policy_int8=pol,
    )
    assert res_ok["selected_runtime"] == "onnx_int8"
    assert res_ok["runtime_calibrated"]["status"] == "measured"

    # Corrupt logits -> Macro-F1 drop > 0.005 forces FP32 fallback and detects HIGH flips.
    z_bad = z_f.copy()
    z_bad[0] = -2.0
    z_bad[0, (y[0] + 1) % 77] = 4.0
    res_bad = evaluate_int8_parity_gate(
        z_f,
        z_bad,
        y,
        queue_lookup=ql,
        policy_fp32=pol,
        temp_fp32=1.0,
        temp_int8=1.0,
        policy_int8=pol,
    )
    assert res_bad["parity_gate"]["macro_f1_drop"] > MACRO_F1_DROP_MAX
    assert res_bad["parity_gate"]["passed"] is False
    assert res_bad["selected_runtime"] == "onnx_fp32"
    assert res_bad["fixed_policy"]["intent_flips"] == 1
    assert res_bad["fixed_policy"]["correct_to_incorrect_intent"] == 1

    # Schema-valid active_model.json (v1.1.0)
    manifest = build_active_model_manifest(
        model_name="tuned",
        model_version="tuned-rung3-fold",
        training_rung=3,
        gate_result=res_ok,
        tokenizer_files_sha256={
            "tokenizer.json": "a" * 64,
            "tokenizer_config.json": "b" * 64,
            "special_tokens_map.json": "c" * 64,
        },
        split_manifest_sha256="d" * 64,
        config_sha256="e" * 64,
        git_sha="0" * 40,
        calibration_source="artifacts/policy/routing_policy.tuned.json",
        schema_path=ROOT / "contracts/schemas/active_model.schema.json",
        notes="Dry-run unit test fixture only.",
    )
    assert manifest["contract_version"] == "1.1.0"
    assert manifest["parity_gate"]["macro_f1_drop_max"] == MACRO_F1_DROP_MAX
    assert manifest["parity_gate"]["ece_increase_max"] == ECE_INCREASE_MAX
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate_int8_parity_gate(
            z_f, z_f[:, :5], y, queue_lookup=ql, policy_fp32=pol, temp_fp32=1.0
        )
