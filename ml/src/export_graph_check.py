"""Lazy ONNX/ORT staged-graph integrity verifier for Issue #6 (no eager heavy imports).

Checks real `.onnx` files independently of callback metadata:
- rejects missing/symlinked files and unsupported external-data references;
- runs `onnx.checker.check_model` and strict shape inference;
- verifies exact input/output names, dtypes, ranks, and output width (77);
- verifies FP32 `pre_classifier`/`classifier` connectivity & optional INT8 backbone quant ops;
- runs CPUExecutionProvider ORT checks with padded attention masks and dynamic batch/seq shapes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import sha256_file
    from export_onnx import verify_fp32_classifier_head
else:
    from .contracts_io import sha256_file
    from .export_onnx import verify_fp32_classifier_head

EXPECTED_INPUT_NAMES = ("input_ids", "attention_mask")
EXPECTED_OUTPUT_NAMES = ("logits",)
EXPECTED_NUM_LABELS = 77
DEFAULT_VERIFY_SHAPES: tuple[tuple[int, int], ...] = ((1, 8), (2, 16), (4, 32))
REDUCED_RANGE_MAX_ABS = 64
ALLOWED_INT8_QUANT_OPS = frozenset({"MatMulInteger", "DynamicQuantizeLinear"})
DISALLOWED_INT8_QUANT_OPS = frozenset(
    {"ConvInteger", "QLinearConv", "QLinearAdd", "QLinearMatMul", "QuantizeLinear"}
)


def verify_int8_quantization_invariants(
    model: Any,
    onnx_mod: Any,
    *,
    require_distilbert_embeddings: bool | None = None,
) -> dict[str, Any]:
    """Enforce verified INT8 v2 invariants: MatMul-only, FP32 head/embeddings, connectivity, reduce_range, scales/ZPs."""
    from onnx import numpy_helper

    graph = model.graph
    n_mmi = 0
    mmi_nodes: list[Any] = []
    has_distilbert_emb_nodes = False
    for node in graph.node:
        op = str(node.op_type or "")
        name = str(node.name or "")
        parts = [tok for tok in name.replace("/", ".").split(".") if tok]
        if "distilbert" in parts and "embeddings" in parts:
            has_distilbert_emb_nodes = True
        if op in DISALLOWED_INT8_QUANT_OPS:
            raise StagedGraphError(f"Disallowed non-MatMul quantized op {op!r} at {name!r}.")
        if op in ALLOWED_INT8_QUANT_OPS:
            if op == "MatMulInteger":
                n_mmi += 1
                mmi_nodes.append(node)
                if "embeddings" in parts:
                    raise StagedGraphError(f"Quantized embedding node rejected: {name!r} ({op}).")
            if "pre_classifier" in parts or "classifier" in parts:
                raise StagedGraphError(f"Quantized classifier head node rejected: {name!r} ({op}).")
            # Reject DynamicQuantizeLinear applied directly to embedding weight/lookup tables
            # (ORT inserts DynamicQuantizeLinear after embeddings/LayerNorm output feeding layer.0 Q/K/V).
            if op == "DynamicQuantizeLinear" and any(
                ("word_embeddings" in inp.lower() or "position_embeddings" in inp.lower())
                for inp in node.input
            ):
                raise StagedGraphError(f"Quantized embedding node rejected: {name!r} ({op}).")
    if n_mmi == 0:
        raise StagedGraphError("Expected at least one MatMulInteger node in INT8 v2 graph.")

    inits = {init.name: init for init in graph.initializer}
    must_have_emb = (
        has_distilbert_emb_nodes
        if require_distilbert_embeddings is None
        else require_distilbert_embeddings
    )
    found_word_emb = False
    found_pos_emb = False
    for name, init in inits.items():
        low = name.lower()
        is_word = "word_embeddings.weight" in low and not low.endswith(
            ("_quantized", "_scale", "_zero_point")
        )
        is_pos = "position_embeddings.weight" in low and not low.endswith(
            ("_quantized", "_scale", "_zero_point")
        )
        if is_word or is_pos:
            if init.data_type != onnx_mod.TensorProto.FLOAT:
                raise StagedGraphError(
                    f"Embedding table {name!r} must remain FLOAT (FP32), got {onnx_mod.TensorProto.DataType.Name(init.data_type)!r}."
                )
            if is_word:
                found_word_emb = True
            if is_pos:
                found_pos_emb = True
    if must_have_emb and not (found_word_emb and found_pos_emb):
        raise StagedGraphError(
            "Missing required DistilBERT FP32 embedding tables "
            f"(word_embeddings={found_word_emb}, position_embeddings={found_pos_emb})."
        )

    q_weights = [k for k in inits if k.endswith("_quantized")]
    if not q_weights:
        raise StagedGraphError("INT8 v2 graph contains zero quantized weight initializers.")

    # Trace real MatMulInteger connectivity so detached dummy initializers/scales cannot pass.
    consumed_w: set[str] = set()
    consumed_zp: set[str] = set()
    for nd in mmi_nodes:
        if len(nd.input) < 2 or nd.input[1] not in inits:
            raise StagedGraphError(
                f"MatMulInteger node {nd.name!r} missing connected weight initializer."
            )
        wn = nd.input[1]
        if not wn.endswith("_quantized"):
            raise StagedGraphError(
                f"MatMulInteger node {nd.name!r} weight {wn!r} is not a *_quantized initializer."
            )
        consumed_w.add(wn)
        if len(nd.input) >= 4 and nd.input[3]:
            zpn = nd.input[3]
            if zpn not in inits:
                raise StagedGraphError(
                    f"MatMulInteger node {nd.name!r} missing connected zero_point initializer {zpn!r}."
                )
            consumed_zp.add(zpn)

    for name in q_weights:
        low = name.lower()
        if "embeddings" in low:
            raise StagedGraphError(f"Quantized embedding initializer rejected: {name!r}.")
        if "pre_classifier" in low or ".classifier." in low or "/classifier/" in low:
            raise StagedGraphError(f"Quantized classifier head initializer rejected: {name!r}.")
        if name not in consumed_w:
            raise StagedGraphError(
                f"Detached unconsumed quantized weight initializer rejected: {name!r}."
            )

    w_shapes: dict[str, tuple[int, ...]] = {}
    max_abs_w = 0
    for name in sorted(consumed_w):
        init = inits[name]
        if init.data_type != onnx_mod.TensorProto.INT8:
            raise StagedGraphError(
                f"Quantized weight {name!r} must have INT8 dtype, got {onnx_mod.TensorProto.DataType.Name(init.data_type)!r}."
            )
        arr = numpy_helper.to_array(init)
        w_shapes[name] = tuple(int(d) for d in arr.shape)
        w_max = int(np.max(np.abs(arr.astype(np.int32)))) if arr.size else 0
        if w_max > REDUCED_RANGE_MAX_ABS:
            raise StagedGraphError(
                f"Quantized weight {name!r} violates reduced-range [-64, 64] (max |w|={w_max})."
            )
        max_abs_w = max(max_abs_w, w_max)

    scale_names = sorted(k for k in inits if k.endswith("_scale"))
    if not scale_names:
        raise StagedGraphError("INT8 v2 graph missing quantization scale initializers.")
    for sname in scale_names:
        base_stem = sname[: -len("_scale")]
        w_pair = base_stem + "_quantized"
        if w_pair not in consumed_w:
            raise StagedGraphError(f"Unassociated scale initializer rejected: {sname!r}.")
        s_init = inits[sname]
        s_arr = np.asarray(numpy_helper.to_array(s_init), dtype=np.float64)
        if s_arr.size == 0 or not np.all(np.isfinite(s_arr)) or np.any(s_arr <= 0.0):
            raise StagedGraphError(f"Invalid non-finite or non-positive scale tensor: {sname!r}.")
        w_sh = w_shapes[w_pair]
        if len(w_sh) >= 2 and s_arr.ndim > 0 and s_arr.size != 1 and s_arr.shape != (w_sh[-1],):
            raise StagedGraphError(
                f"Mismatched per-channel scale shape for {sname!r}: {s_arr.shape} vs weight output dim {w_sh[-1]}."
            )
        zp_name = base_stem + "_zero_point"
        if zp_name in inits:
            if consumed_zp and zp_name not in consumed_zp:
                raise StagedGraphError(f"Detached zero_point initializer rejected: {zp_name!r}.")
            z_init = inits[zp_name]
            if z_init.data_type not in (onnx_mod.TensorProto.INT8, onnx_mod.TensorProto.UINT8):
                raise StagedGraphError(
                    f"Invalid zero_point dtype for {zp_name!r}: {onnx_mod.TensorProto.DataType.Name(z_init.data_type)!r}."
                )
            z_arr = np.asarray(numpy_helper.to_array(z_init))
            if z_arr.shape != s_arr.shape:
                raise StagedGraphError(
                    f"Mismatched zero_point shape for {zp_name!r}: {z_arr.shape} vs scale {s_arr.shape}."
                )

    return {
        "n_matmul_integer": n_mmi,
        "n_quant_weights": len(q_weights),
        "n_scales": len(scale_names),
        "max_abs_quant_weight": max_abs_w,
        "all_scales_finite_positive": True,
        "embeddings_quantized": False,
        "distilbert_embeddings_present": found_word_emb and found_pos_emb,
        "reduced_range_verified": True,
    }


class StagedGraphError(ValueError):
    """Raised when a staged ONNX artifact fails independent ONNX or ORT verification."""


def _tensor_rank(value_info: Any) -> int | None:
    tt = value_info.type.tensor_type
    if not tt.HasField("shape"):
        return None
    return len(tt.shape.dim)


def _check_no_external_data(model: Any, onnx_mod: Any) -> None:
    ext_loc = onnx_mod.TensorProto.EXTERNAL
    for init in model.graph.initializer:
        if init.data_location == ext_loc or len(init.external_data) > 0:
            raise StagedGraphError(
                f"Unsupported external data reference in initializer {init.name!r}."
            )


def verify_staged_onnx_file(
    onnx_path: Path | str,
    *,
    expected_graph_sha256: str | None = None,
    require_backbone_quantized: bool = False,
    num_labels: int = EXPECTED_NUM_LABELS,
    shapes: Sequence[tuple[int, int]] = DEFAULT_VERIFY_SHAPES,
    check_ort: bool = True,
) -> dict[str, Any]:
    """Independently load, check, inspect, and CPU-ORT-verify a real staged ONNX file."""
    path = Path(onnx_path)
    if not path.is_file() or path.is_symlink():
        raise StagedGraphError(f"ONNX file missing or symlink: {path}")
    actual_sha = sha256_file(path)
    if expected_graph_sha256 is not None and actual_sha != expected_graph_sha256:
        raise StagedGraphError(
            f"ONNX SHA-256 mismatch: got {actual_sha}, expected {expected_graph_sha256}."
        )

    try:
        import onnx
    except ImportError as exc:
        raise StagedGraphError("Optional dependency 'onnx' is required to verify graphs.") from exc

    try:
        model = onnx.load(str(path), load_external_data=False)
        _check_no_external_data(model, onnx)
        onnx.checker.check_model(model)
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    except StagedGraphError:
        raise
    except Exception as exc:
        raise StagedGraphError(f"Invalid ONNX graph file {path.name}: {exc}") from exc

    graph = model.graph
    elem_name = onnx.TensorProto.DataType.Name

    # Exclude initializers from required runtime inputs (opset compatibility).
    init_names = {init.name for init in graph.initializer}
    rt_inputs = [vi for vi in graph.input if vi.name not in init_names]
    in_names = [vi.name for vi in rt_inputs]
    out_names = [vi.name for vi in graph.output]
    if tuple(in_names) != EXPECTED_INPUT_NAMES:
        raise StagedGraphError(
            f"Unexpected ONNX input names {in_names!r}; expected {list(EXPECTED_INPUT_NAMES)!r}."
        )
    if tuple(out_names) != EXPECTED_OUTPUT_NAMES:
        raise StagedGraphError(
            f"Unexpected ONNX output names {out_names!r}; expected {list(EXPECTED_OUTPUT_NAMES)!r}."
        )

    for vi in rt_inputs:
        dtype_name = elem_name(vi.type.tensor_type.elem_type)
        if dtype_name != "INT64":
            raise StagedGraphError(f"Input {vi.name!r} dtype must be INT64, got {dtype_name!r}.")
        rank = _tensor_rank(vi)
        if rank != 2:
            raise StagedGraphError(f"Input {vi.name!r} rank must be 2, got {rank!r}.")

    out_vi = graph.output[0]
    out_dtype = elem_name(out_vi.type.tensor_type.elem_type)
    if out_dtype != "FLOAT":
        raise StagedGraphError(f"Output 'logits' dtype must be FLOAT (FP32), got {out_dtype!r}.")
    out_rank = _tensor_rank(out_vi)
    if out_rank != 2:
        raise StagedGraphError(f"Output 'logits' rank must be 2, got {out_rank!r}.")
    last_dim = out_vi.type.tensor_type.shape.dim[1]
    if last_dim.HasField("dim_value") and int(last_dim.dim_value) != num_labels:
        raise StagedGraphError(
            f"Output 'logits' width must be {num_labels}, got {last_dim.dim_value}."
        )

    tensor_dtypes: dict[str, str] = {}
    for init in graph.initializer:
        tensor_dtypes[init.name] = elem_name(init.data_type)
    for vi in (*graph.input, *graph.output, *graph.value_info):
        ttype = vi.type.tensor_type
        if ttype.elem_type:
            tensor_dtypes[vi.name] = elem_name(ttype.elem_type)

    nodes = [
        {
            "name": node.name,
            "op_type": node.op_type,
            "inputs": list(node.input),
            "outputs": list(node.output),
        }
        for node in graph.node
    ]
    head_check = verify_fp32_classifier_head(
        nodes,
        tensor_dtypes=tensor_dtypes,
        output_names=out_names,
        require_backbone_quantized=require_backbone_quantized,
    )
    if head_check.get("passed") is not True:
        raise StagedGraphError(
            f"ONNX classifier head verification failed: {head_check.get('reason')}"
        )
    quant_audit = (
        verify_int8_quantization_invariants(model, onnx) if require_backbone_quantized else None
    )

    shape_checks: list[dict[str, Any]] = []
    if check_ort:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise StagedGraphError(
                "Optional dependency 'onnxruntime' is required for ORT verification."
            ) from exc
        try:
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            for batch, seq_len in shapes:
                ids = np.ones((batch, seq_len), dtype=np.int64)
                mask = np.ones((batch, seq_len), dtype=np.int64)
                if seq_len >= 4:
                    mask[0, -2:] = 0
                    ids[0, -2:] = 0
                (logits,) = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})
                arr = np.asarray(logits)
                if arr.shape != (batch, num_labels) or arr.dtype.kind != "f":
                    raise StagedGraphError(
                        f"ORT output shape/dtype mismatch for {(batch, seq_len)}: {arr.shape} {arr.dtype}."
                    )
                if not np.all(np.isfinite(arr)):
                    raise StagedGraphError(f"Non-finite ORT logits for shape {(batch, seq_len)}.")
                shape_checks.append(
                    {
                        "batch": batch,
                        "seq_len": seq_len,
                        "logits_shape": list(arr.shape),
                        "padded": seq_len >= 4,
                    }
                )
        except StagedGraphError:
            raise
        except Exception as exc:
            raise StagedGraphError(f"ORT CPUExecutionProvider check failed: {exc}") from exc

    return {
        "graph_sha256": actual_sha,
        "input_names": in_names,
        "output_names": out_names,
        "head_check": head_check,
        "quant_audit": quant_audit,
        "shape_checks": shape_checks,
        "num_nodes": len(nodes),
    }


def verify_callback_or_staged_graph(
    result: Mapping[str, Any] | None,
    *,
    graph_path: Path,
    field: str,
    verify_onnx_bytes: bool = False,
    require_backbone_quantized: bool = False,
) -> str:
    """Verify staged graph via SHA/signature and optionally independent ONNX/ORT inspection."""
    if __package__ in (None, ""):
        from export_guards import validate_graph_signature
    else:
        from .export_guards import validate_graph_signature

    actual_sha = validate_graph_signature(result, graph_path=graph_path, field=field)
    if verify_onnx_bytes:
        verify_staged_onnx_file(
            graph_path,
            expected_graph_sha256=actual_sha,
            require_backbone_quantized=require_backbone_quantized,
        )
    return actual_sha
