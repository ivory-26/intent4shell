"""Red-to-green safety tests for ml/src/export_onnx.py (ADR-0008 & ADR-0015)."""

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
from ml.src.export_onnx import main as export_main  # noqa: E402
from ml.src.policy_core import build_queue_lookup  # noqa: E402


def test_verify_fp32_head_rejects_identity_fp16_missing_and_noop_int8() -> None:
    # Real FP32 head with quantized backbone passes.
    good_nodes = [
        {"name": "/distilbert/transformer/layer.0/MatMul", "op_type": "MatMulInteger"},
        {
            "name": "/pre_classifier/MatMul",
            "op_type": "MatMul",
            "inputs": ["h", "pre_w"],
            "outputs": ["pre_out"],
        },
        {
            "name": "/classifier/MatMul",
            "op_type": "MatMul",
            "inputs": ["pre_act", "cls_w"],
            "outputs": ["logits"],
        },
    ]
    good_dtypes = {"h": "float32", "pre_w": "float32", "pre_act": "float32", "cls_w": "float32"}
    res_ok = verify_fp32_classifier_head(
        good_nodes,
        tensor_dtypes=good_dtypes,
        output_names=["logits"],
        require_backbone_quantized=True,
    )
    assert res_ok["passed"] is True and res_ok["backbone_quant_nodes"] == 1

    # Identity stubs MUST fail!
    id_stubs = [
        {
            "name": "/pre_classifier/Identity",
            "op_type": "Identity",
            "inputs": ["x"],
            "outputs": ["y"],
        },
        {
            "name": "/classifier/Identity",
            "op_type": "Identity",
            "inputs": ["y"],
            "outputs": ["logits"],
        },
    ]
    res_id = verify_fp32_classifier_head(id_stubs, tensor_dtypes={"x": "float32", "y": "float32"})
    assert res_id["passed"] is False and "missing_linear_head_ops" in res_id["reason"]

    # FLOAT16 head MatMul MUST fail!
    fp16_nodes = [
        {
            "name": "/pre_classifier/MatMul",
            "op_type": "MatMul",
            "inputs": ["h", "pre_w"],
            "outputs": ["p"],
        },
        {
            "name": "/classifier/MatMul",
            "op_type": "MatMul",
            "inputs": ["p", "cls_w"],
            "outputs": ["logits"],
        },
    ]
    res_16 = verify_fp32_classifier_head(
        fp16_nodes,
        tensor_dtypes={"h": "FLOAT16", "pre_w": "FLOAT16", "p": "FLOAT16", "cls_w": "FLOAT16"},
    )
    assert res_16["passed"] is False and "head_dtype_violation" in res_16["reason"]

    # Missing dtype metadata MUST fail closed!
    res_nodt = verify_fp32_classifier_head(fp16_nodes)
    assert res_nodt["passed"] is False and "head_dtype_violation" in res_nodt["reason"]

    # Zero quantized backbone nodes MUST fail when require_backbone_quantized=True!
    res_noop = verify_fp32_classifier_head(
        fp16_nodes, tensor_dtypes=good_dtypes, require_backbone_quantized=True
    )
    assert res_noop["passed"] is False and res_noop["reason"] == "no_backbone_quantization_detected"


def test_parity_gate_fail_closed_provenance_and_disk_manifest(tmp_path: Path) -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    pol = load_json(ROOT / "contracts/routing_policy.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)

    n = 40
    y = np.arange(n, dtype=np.int64) % 77
    z_f = np.full((n, 77), -2.0, dtype=np.float64)
    z_f[np.arange(n), y] = 4.0

    # Absent head_check_result MUST fail closed to FP32!
    res_nohead = evaluate_int8_parity_gate(
        z_f,
        z_f.copy(),
        y,
        queue_lookup=ql,
        policy_fp32=pol,
        temp_fp32=1.0,
        head_check_result=None,
        temp_int8=1.0,
        policy_int8=pol,
        runtime_oof_provenance={"verified": True, "split": "train_fit", "runtime": "onnx_int8"},
    )
    assert res_nohead["parity_gate"]["passed"] is False
    assert res_nohead["selected_runtime"] == "onnx_fp32"

    # Unverified runtime OOF provenance blocks INT8 even when policy & temp passed!
    res_unver = evaluate_int8_parity_gate(
        z_f,
        z_f.copy(),
        y,
        queue_lookup=ql,
        policy_fp32=pol,
        temp_fp32=1.0,
        head_check_result={"passed": True},
        temp_int8=1.0,
        policy_int8=pol,
        runtime_oof_provenance=None,
    )
    assert res_unver["selected_runtime"] == "onnx_fp32"
    assert res_unver["fallback_reason"] == "runtime_specific_oof_calibration_unverified"

    # Full verified evidence selects INT8.
    res_ok = evaluate_int8_parity_gate(
        z_f,
        z_f.copy(),
        y,
        queue_lookup=ql,
        policy_fp32=pol,
        temp_fp32=1.0,
        head_check_result={"passed": True},
        temp_int8=1.0,
        policy_int8=pol,
        runtime_oof_provenance={"verified": True, "split": "train_fit", "runtime": "onnx_int8"},
    )
    assert res_ok["selected_runtime"] == "onnx_int8"

    # Missing file on disk fails manifest; explicit illustrative flags succeed.
    with pytest.raises(FileNotFoundError, match="FP32"):
        build_active_model_manifest(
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
            provenance="measured",
            artifact_root=tmp_path,
        )

    man = build_active_model_manifest(
        model_name="tuned",
        model_version="tuned-rung3-fold",
        training_rung=3,
        gate_result=res_nohead,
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
        provenance="illustrative",
        fp32_exists=True,
        int8_exists=False,
    )
    assert man["candidates"]["int8"]["exists"] is False
    assert man["candidates"]["int8"]["metrics"] is None
    assert man["parity_gate"]["macro_f1_drop_max"] == MACRO_F1_DROP_MAX
    assert man["parity_gate"]["ece_increase_max"] == ECE_INCREASE_MAX
    assert export_main(["--dry-run"]) == 0
