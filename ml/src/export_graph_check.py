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
