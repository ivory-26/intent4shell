"""Regression tests for Issue #6 Phase 6B.1 INT8 v2 hardening and provenance guards."""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import onnx_runtime_export as ore  # noqa: E402
from contracts_io import sha256_file  # noqa: E402
from export_graph_check import StagedGraphError  # noqa: E402
from export_guards import (  # noqa: E402
    ExportGuardError,
    validate_policy_document_strict,
    validate_policy_runtime_record,
)
from export_onnx import evaluate_int8_parity_gate  # noqa: E402
from policy_core import build_queue_lookup  # noqa: E402


def _mini_lookup() -> dict[str, Any]:
    lm = json.loads((REPO_ROOT / "contracts/label_map.json").read_text(encoding="utf-8"))
    qm = json.loads((REPO_ROOT / "contracts/queue_map.json").read_text(encoding="utf-8"))
    return build_queue_lookup(dict(lm["id2label"]), qm)


def _mini_policy(model_name: str = "tuned", *, split_sha: str = "a" * 64) -> dict[str, Any]:
    p = json.loads((REPO_ROOT / "contracts/routing_policy.json").read_text(encoding="utf-8"))
    p["provenance"] = "measured"
    p["model_version"] = f"{model_name}-r3-int8-v2"
    p["calibration"]["fit_source"] = "oof"
    p["calibration"]["fit_split"] = "train_fit"
    p["calibration"]["temperature"] = 0.5
    p["oos_guardrail"]["fit_split"] = "train_fit"
    p["oos_guardrail"]["energy_temperature"] = 1.0
    p["oos_guardrail"]["threshold_quantile"] = 0.95
    p["oos_guardrail"]["energy_threshold"] = -4.0
    p["splits"]["calibration_split"] = "train_fit"
    p["splits"]["threshold_fit_split"] = "train_fit"
    p["splits"]["selection_split"] = "val"
    p["splits"]["split_manifest_sha256"] = split_sha
    return p


def _fake_onnx_model(
    *,
    weight_vals: list[int] | None = None,
    weight_dtype: int | None = None,
    scale_vals: list[float] | None = None,
    zp_vals: list[int] | None = None,
    extra_op: str | None = None,
    quant_embedding: bool = False,
    quant_head: bool = False,
) -> tuple[Any, Any]:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w_arr = np.asarray(
        weight_vals if weight_vals is not None else [[-10, 20], [30, -64]], dtype=np.int8
    )
    w_init = numpy_helper.from_array(w_arr, name="layer.0.q_lin.weight_quantized")
    if weight_dtype is not None:
        w_init.data_type = weight_dtype
    s_arr = np.asarray(scale_vals if scale_vals is not None else [0.05, 0.02], dtype=np.float32)
    s_init = numpy_helper.from_array(s_arr, name="layer.0.q_lin.weight_scale")
    z_arr = np.asarray(zp_vals if zp_vals is not None else [0, 0], dtype=np.int8)
    z_init = numpy_helper.from_array(z_arr, name="layer.0.q_lin.weight_zero_point")
    inits = [w_init, s_init, z_init]
    nodes = [
        helper.make_node(
            "MatMulInteger",
            ["x_q", w_init.name, "x_zp", z_init.name],
            ["y_i32"],
            name="/inner/distilbert/transformer/layer.0/attention/q_lin/MatMul_quant",
        )
    ]
    if quant_embedding:
        emb_q = numpy_helper.from_array(
            np.asarray([[1, -2]], dtype=np.int8),
            name="inner.distilbert.embeddings.word_embeddings.weight_quantized",
        )
        inits.append(emb_q)
    if quant_head:
        nodes.append(
            helper.make_node(
                "MatMulInteger",
                ["h_q", w_init.name, "h_zp", z_init.name],
                ["pre_out"],
                name="/inner/pre_classifier/MatMul_quant",
            )
        )
    if extra_op is not None:
        nodes.append(helper.make_node(extra_op, ["a", "b"], ["c"], name=f"/inner/extra/{extra_op}"))
    graph = helper.make_graph(
        nodes,
        "test_int8_v2",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 77])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    return model, onnx


def test_quantization_config_pins_v2_matmul_and_reduce_range() -> None:
    cfg = ore.INT8_QUANTIZATION_CONFIG
    assert tuple(cfg["op_types_to_quantize"]) == ("MatMul",)
    assert cfg["per_channel"] is True
    assert cfg["reduce_range"] is True
    assert cfg["weight_type"] == "QInt8"
    # Verify quantize_int8_preserve_head source passes op_types_to_quantize and reduce_range from constant
    src = inspect.getsource(ore.quantize_int8_preserve_head)
    assert "reduce_range=" in src
    assert "op_types_to_quantize=" in src


def test_verify_int8_invariants_rejects_bad_configs() -> None:
    from export_graph_check import verify_int8_quantization_invariants

    # Valid reduced-range MatMul-only model passes
    ok_model, onnx_mod = _fake_onnx_model()
    audit = verify_int8_quantization_invariants(ok_model, onnx_mod)
    assert audit["max_abs_quant_weight"] == 64
    assert audit["n_matmul_integer"] == 1

    # Missing reduce_range (|w| > 64) rejected
    m_range, onnx_mod = _fake_onnx_model(weight_vals=[[-10, 65], [30, -20]])
    with pytest.raises(StagedGraphError, match="reduced-range"):
        verify_int8_quantization_invariants(m_range, onnx_mod)

    # Non-INT8 weight dtype rejected
    m_dt, onnx_mod = _fake_onnx_model(weight_dtype=onnx_mod.TensorProto.UINT8)
    with pytest.raises(StagedGraphError, match="INT8"):
        verify_int8_quantization_invariants(m_dt, onnx_mod)

    # Nonpositive and nonfinite scales rejected
    for bad_s in ([0.0, 0.05], [-0.01, 0.05], [float("nan"), 0.05], [float("inf"), 0.05]):
        m_sc, onnx_mod = _fake_onnx_model(scale_vals=bad_s)
        with pytest.raises(StagedGraphError, match="scale"):
            verify_int8_quantization_invariants(m_sc, onnx_mod)

    # Mismatched zero-point shape rejected
    m_zp, onnx_mod = _fake_onnx_model(zp_vals=[0])
    with pytest.raises(StagedGraphError, match="zero_point"):
        verify_int8_quantization_invariants(m_zp, onnx_mod)

    # Quantized embeddings rejected
    m_emb, onnx_mod = _fake_onnx_model(quant_embedding=True)
    with pytest.raises(StagedGraphError, match="embedding"):
        verify_int8_quantization_invariants(m_emb, onnx_mod)

    # Quantized classifier head rejected
    m_hd, onnx_mod = _fake_onnx_model(quant_head=True)
    with pytest.raises(StagedGraphError, match="head"):
        verify_int8_quantization_invariants(m_hd, onnx_mod)

    # Disallowed non-MatMul quantized op (missing MatMul-only restriction) rejected
    m_op, onnx_mod = _fake_onnx_model(extra_op="ConvInteger")
    with pytest.raises(StagedGraphError, match="MatMul"):
        verify_int8_quantization_invariants(m_op, onnx_mod)


def test_stale_quantization_output_never_preserved_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    fp32 = tmp_path / "model_fp32.onnx"
    int8 = tmp_path / "model_int8.onnx"
    fp32.write_bytes(b"fake-fp32")
    int8.write_bytes(b"stale-int8-do-not-reuse")

    import onnxruntime.quantization as orq

    def _boom_pre(*_a: Any, **_kw: Any) -> None:
        raise RuntimeError("simulated preprocess failure")

    monkeypatch.setattr(orq, "quant_pre_process", _boom_pre)
    with pytest.raises(RuntimeError, match="simulated preprocess failure"):
        ore.quantize_int8_preserve_head(fp32, int8)
    # Stale output bytes must NOT be left behind pretending to be newly exported, and no .tmp leftover
    assert list(tmp_path.glob("*.tmp")) == []
    assert int8.read_bytes() == b"stale-int8-do-not-reuse"
    # Verify quantize_int8_preserve_head does not write persistent .preprocessed.onnx cache
    assert not (tmp_path / "model_int8.preprocessed.onnx").exists()


def test_spoofed_flags_wrong_role_missing_oof_and_graph_policy_mismatch(tmp_path: Path) -> None:
    ql = _mini_lookup()
    pol = _mini_policy("tuned")
    rng = np.random.default_rng(7)
    zf = rng.normal(size=(20, 77))
    y = np.arange(20, dtype=np.int64) % 77

    # Missing OOF evidence stays onnx_fp32
    r_no_oof = evaluate_int8_parity_gate(
        zf,
        zf,
        y,
        queue_lookup=ql,
        policy_fp32=pol,
        temp_fp32=0.5,
        head_check_result={"passed": True},
        runtime_oof_provenance=None,
        temp_int8=0.5,
        policy_int8=pol,
    )
    assert r_no_oof["selected_runtime"] == "onnx_fp32"
    assert r_no_oof["fallback_reason"] == "runtime_specific_oof_calibration_unverified"

    # Spoofed/truthy-but-non-bool head_check or incomplete provenance fails closed
    r_spoof = evaluate_int8_parity_gate(
        zf,
        zf,
        y,
        queue_lookup=ql,
        policy_fp32=pol,
        temp_fp32=0.5,
        head_check_result={"passed": "yes"},
        runtime_oof_provenance={"verified": True},  # missing split/runtime
        temp_int8=0.5,
        policy_int8=pol,
    )
    assert r_spoof["selected_runtime"] == "onnx_fp32"
    assert r_spoof["parity_gate"]["passed"] is False

    # Wrong role assignment rejected
    schema_p = REPO_ROOT / "contracts/schemas/routing_policy.schema.json"
    with pytest.raises(ExportGuardError, match="role"):
        validate_policy_document_strict(
            pol,
            schema_path=schema_p,
            field="p",
            expected_model_name="baseline",
        )

    # Mismatched graph-policy association rejected
    pol_p = tmp_path / "routing_policy.tuned.json"
    pol_p.write_bytes((json.dumps(pol, indent=2) + "\n").encode("utf-8"))
    rec = {
        "policy_sha256": sha256_file(pol_p),
        "runtime": "onnx_int8",
        "model_name": "tuned",
        "model_version": pol["model_version"],
        "model_sha256": "1" * 64,
        "graph_sha256": "2" * 64,
        "split_manifest_sha256": "a" * 64,
        "provenance": "measured",
        "fit_inputs": {
            "fit_source": "oof",
            "fit_split": "train_fit",
            "oof_artifact_sha256": "3" * 64,
        },
    }
    with pytest.raises(ExportGuardError, match="graph_sha256 mismatch"):
        validate_policy_runtime_record(
            rec,
            policy_path=pol_p,
            expected_runtime="onnx_int8",
            expected_model_name="tuned",
            expected_model_version=pol["model_version"],
            expected_model_sha256="1" * 64,
            expected_graph_sha256="9" * 64,  # wrong graph!
            expected_split_manifest_sha256="a" * 64,
            expected_oof_sha256="3" * 64,
        )


def test_crlf_induced_raw_byte_digest_mismatch(tmp_path: Path) -> None:
    lf_bytes = b'{\n  "status": "OK"\n}\n'
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
    p_lf = tmp_path / "lf.json"
    p_crlf = tmp_path / "crlf.json"
    p_lf.write_bytes(lf_bytes)
    p_crlf.write_bytes(crlf_bytes)
    exp = hashlib.sha256(lf_bytes).hexdigest()
    assert sha256_file(p_lf) == exp
    assert sha256_file(p_crlf) != exp
    assert hashlib.sha256(p_crlf.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == exp


def test_quantize_rejects_missing_fp32_input(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    missing_fp32 = tmp_path / "does_not_exist_fp32.onnx"
    with pytest.raises(FileNotFoundError, match="FP32 input graph missing"):
        ore.quantize_int8_preserve_head(missing_fp32, tmp_path / "out_int8.onnx")


def test_export_fp32_uses_atomic_temp_staging() -> None:
    src = inspect.getsource(ore.export_fp32_onnx)
    assert "TemporaryDirectory" in src
    assert "os.replace(" in src
    assert '"graph_sha256": sha256_file(out)' in src


def test_quantize_rejects_fp32_input_output_collisions(tmp_path: Path) -> None:
    import os

    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    fp32 = tmp_path / "sub" / "model_fp32.onnx"
    fp32.parent.mkdir(parents=True, exist_ok=True)
    sentinel = b"ORIGINAL-FP32-BYTES-MUST-NOT-CHANGE"
    fp32.write_bytes(sentinel)

    # 1. Identical path
    with pytest.raises(ValueError, match="aliases FP32 input"):
        ore.quantize_int8_preserve_head(fp32, fp32)
    assert fp32.read_bytes() == sentinel

    # 2. Parent-directory alias (../sub/model_fp32.onnx)
    parent_alias = fp32.parent / ".." / "sub" / "model_fp32.onnx"
    with pytest.raises(ValueError, match="aliases FP32 input"):
        ore.quantize_int8_preserve_head(fp32, parent_alias)
    assert fp32.read_bytes() == sentinel

    # 3. Relative vs absolute alias
    cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        with pytest.raises(ValueError, match="aliases FP32 input"):
            ore.quantize_int8_preserve_head(fp32, Path("sub/model_fp32.onnx"))
    finally:
        os.chdir(cwd)
    assert fp32.read_bytes() == sentinel

    # 4. Hard-link alias
    hardlink = tmp_path / "hardlink_out.onnx"
    try:
        os.link(fp32, hardlink)
    except OSError:
        pytest.skip("Hard links not permitted on this filesystem.")
    with pytest.raises(ValueError, match="hard-links FP32 input"):
        ore.quantize_int8_preserve_head(fp32, hardlink)
    assert fp32.read_bytes() == sentinel
