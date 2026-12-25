"""Lazy-imported ONNX FP32 export, dynamic INT8 quantization, and ORT parity helpers (Issue #6).

This module isolates heavy optional runtime imports (`torch`, `transformers`, `onnx`,
`onnxruntime`) from lightweight CI checks in `export_onnx.py`. Production deployment
remains blocked until owner confirms exact checkpoint identity and required packages
are installed in an approved environment.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import sha256_file
    from export_graph_check import verify_int8_quantization_invariants
    from export_onnx import HEAD_MODULES, verify_fp32_classifier_head
else:
    from .contracts_io import sha256_file
    from .export_graph_check import verify_int8_quantization_invariants
    from .export_onnx import HEAD_MODULES, verify_fp32_classifier_head

NUM_LABELS = 77
DEFAULT_BATCH_LENGTH_SHAPES: tuple[tuple[int, int], ...] = ((1, 8), (2, 16), (4, 32))
# Verified v2 INT8 dynamic quantization configuration (prevents non-VNNI AVX2 VPMADDUBSW saturation
# and keeps embeddings and classifier heads strictly FP32).
INT8_QUANTIZATION_CONFIG: dict[str, Any] = {
    "op_types_to_quantize": ("MatMul",),
    "per_channel": True,
    "reduce_range": True,
    "weight_type": "QInt8",
}


def inspect_onnx_graph(onnx_path: Path | str) -> dict[str, Any]:
    """Load an ONNX file and extract nodes, tensor dtypes, and output names for head checking."""
    import onnx

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    # Legacy exports may omit intermediate activation metadata.
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    graph = model.graph

    tensor_dtypes: dict[str, str] = {}
    elem_name = onnx.TensorProto.DataType.Name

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
    return {
        "nodes": nodes,
        "tensor_dtypes": tensor_dtypes,
        "output_names": [o.name for o in graph.output],
    }


def find_head_nodes_to_exclude(
    onnx_path: Path | str,
    head_modules: Sequence[str] = HEAD_MODULES,
) -> list[str]:
    """Discover exact ONNX node names belonging to FP32 head modules on a preprocessed graph."""
    info = inspect_onnx_graph(onnx_path)
    excluded: list[str] = []
    for node in info["nodes"]:
        name = str(node.get("name") or "")
        op_type = str(node.get("op_type") or "")
        parts = [tok for tok in name.replace("/", ".").split(".") if tok]
        if any(mod in parts for mod in head_modules) and name:
            excluded.append(name)
            # ORT quantize_dynamic decomposes Gemm node `X` into `X_MatMul` + `X_Add`
            # before applying nodes_to_exclude, so exclude the decomposed name too.
            if op_type == "Gemm":
                excluded.append(f"{name}_MatMul")
    return sorted(set(excluded))


def export_fp32_onnx(
    model: Any,
    output_path: Path | str,
    *,
    num_labels: int = NUM_LABELS,
    opset_version: int = 17,
    sample_seq_len: int = 16,
    use_dynamo: bool = False,
) -> dict[str, Any]:
    """Export a PyTorch classifier to dynamic-axis FP32 ONNX with `input_ids` and `attention_mask`."""
    import torch

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy_ids = torch.ones((1, sample_seq_len), dtype=torch.long)
    dummy_mask = torch.ones((1, sample_seq_len), dtype=torch.long)

    class _LogitWrapper(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            res = self.inner(input_ids=input_ids, attention_mask=attention_mask)
            return res.logits if hasattr(res, "logits") else res

    wrapper = _LogitWrapper(model).eval()
    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    export_kwargs["dynamo"] = use_dynamo
    with tempfile.TemporaryDirectory(prefix=f".{out.stem}_", dir=str(out.parent)) as tmp_dir:
        candidate = Path(tmp_dir) / out.name
        torch.onnx.export(wrapper, (dummy_ids, dummy_mask), str(candidate), **export_kwargs)
        info = inspect_onnx_graph(candidate)
        head_check = verify_fp32_classifier_head(
            info["nodes"],
            tensor_dtypes=info["tensor_dtypes"],
            output_names=info["output_names"],
            require_backbone_quantized=False,
        )
        if head_check.get("passed") is not True:
            raise ValueError(f"Invalid ONNX classification head: {head_check['reason']}")
        ort_shapes = validate_ort_dynamic_shapes(candidate, num_labels=num_labels)
        os.replace(candidate, out)
    return {
        "path": str(out),
        "graph_sha256": sha256_file(out),
        "head_check": head_check,
        "shape_checks": ort_shapes,
    }


def quantize_int8_preserve_head(
    fp32_onnx_path: Path | str,
    int8_onnx_path: Path | str,
    *,
    num_labels: int = NUM_LABELS,
    head_modules: Sequence[str] = HEAD_MODULES,
) -> dict[str, Any]:
    """Run fresh temp preprocessing and reduced-range MatMul-only dynamic INT8 excluding head/embeddings.

    Stages both preprocessed and quantized graphs inside a disposable temp directory and atomically
    replaces `int8_onnx_path` only after head, embedding, reduced-range, scale/zero-point, and ORT
    dynamic-shape verification all pass (prevents stale cache reuse or partial outputs).
    """
    import onnx
    from onnxruntime.quantization import (
        QuantType,
        quant_pre_process,
        quantize_dynamic,
    )

    fp32 = Path(fp32_onnx_path)
    if not fp32.is_file() or fp32.is_symlink():
        raise FileNotFoundError(f"FP32 input graph missing or symlink: {fp32}")
    out = Path(int8_onnx_path)
    if out.is_symlink():
        raise ValueError(f"Refusing to write INT8 graph through symlink: {out}")
    if out.is_dir():
        raise ValueError(f"INT8 output path must be a file, not a directory: {out}")
    # Fail-closed input/output path collision checks (normalized, relative/abs, parent alias, hard-link).
    fp32_res = fp32.resolve(strict=True)
    out_res = out.resolve(strict=False)
    if fp32_res == out_res:
        raise ValueError(f"Refusing INT8 quantization: output path aliases FP32 input ({out}).")
    if out.exists():
        try:
            if os.path.samefile(fp32, out):
                raise ValueError(
                    f"Refusing INT8 quantization: output hard-links FP32 input ({out})."
                )
        except OSError as exc:
            raise ValueError(
                f"Cannot safely compare FP32 input and INT8 output paths: {exc}"
            ) from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.stem}_", dir=str(out.parent)) as tmp_dir:
        tmp_root = Path(tmp_dir)
        prep = tmp_root / "model.preprocessed.onnx"
        candidate = tmp_root / out.name
        quant_pre_process(str(fp32), str(prep), skip_symbolic_shape=True)
        excluded = find_head_nodes_to_exclude(prep, head_modules=head_modules)
        if not excluded:
            raise ValueError("Refusing INT8 quantization: zero FP32 head nodes found to exclude.")
        quantize_dynamic(
            model_input=str(prep),
            model_output=str(candidate),
            op_types_to_quantize=list(INT8_QUANTIZATION_CONFIG["op_types_to_quantize"]),
            per_channel=bool(INT8_QUANTIZATION_CONFIG["per_channel"]),
            reduce_range=bool(INT8_QUANTIZATION_CONFIG["reduce_range"]),
            weight_type=QuantType.QInt8,
            nodes_to_exclude=excluded,
        )
        info = inspect_onnx_graph(candidate)
        head_check = verify_fp32_classifier_head(
            info["nodes"],
            tensor_dtypes=info["tensor_dtypes"],
            output_names=info["output_names"],
            require_backbone_quantized=True,
        )
        if head_check.get("passed") is not True:
            raise ValueError(f"Invalid ONNX classification head: {head_check['reason']}")
        quant_model = onnx.load(str(candidate), load_external_data=False)
        quant_audit = verify_int8_quantization_invariants(quant_model, onnx)
        ort_shapes = validate_ort_dynamic_shapes(candidate, num_labels=num_labels)
        os.replace(candidate, out)
    return {
        "path": str(out),
        "graph_sha256": sha256_file(out),
        "quantization_config": {
            **INT8_QUANTIZATION_CONFIG,
            "op_types_to_quantize": list(INT8_QUANTIZATION_CONFIG["op_types_to_quantize"]),
        },
        "quant_audit": quant_audit,
        "excluded_nodes": excluded,
        "head_check": head_check,
        "shape_checks": ort_shapes,
    }


def run_ort_logits(
    onnx_path: Path | str,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
) -> np.ndarray:
    """Run CPU-only ONNX Runtime inference returning FP64 logits."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    (logits,) = sess.run(
        ["logits"],
        {
            "input_ids": np.asarray(input_ids, dtype=np.int64),
            "attention_mask": np.asarray(attention_mask, dtype=np.int64),
        },
    )
    return np.asarray(logits, dtype=np.float64)


def validate_ort_dynamic_shapes(
    onnx_path: Path | str,
    *,
    num_labels: int = NUM_LABELS,
    shapes: Sequence[tuple[int, int]] = DEFAULT_BATCH_LENGTH_SHAPES,
) -> list[dict[str, Any]]:
    """Verify ONNX Runtime returns finite (batch, num_labels) logits across batch/length pairs."""
    results: list[dict[str, Any]] = []
    for batch, seq_len in shapes:
        ids = np.ones((batch, seq_len), dtype=np.int64)
        mask = np.ones((batch, seq_len), dtype=np.int64)
        logits = run_ort_logits(onnx_path, ids, mask)
        if logits.shape != (batch, num_labels) or not np.all(np.isfinite(logits)):
            raise ValueError(f"Invalid ORT output for shape {(batch, seq_len)}: got {logits.shape}")
        results.append({"batch": batch, "seq_len": seq_len, "logits_shape": list(logits.shape)})
    return results


def check_tokenizer_parity(
    ref_tokenizer: Any,
    exported_tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int = 128,
) -> Mapping[str, Any]:
    """Compare token IDs and attention masks between reference and exported tokenizers."""
    mismatches = 0
    for text in texts:
        a = ref_tokenizer(text, truncation=True, max_length=max_length, padding=False)
        b = exported_tokenizer(text, truncation=True, max_length=max_length, padding=False)
        if a["input_ids"] != b["input_ids"] or a["attention_mask"] != b["attention_mask"]:
            mismatches += 1
    return {"n_checked": len(texts), "mismatches": mismatches, "passed": mismatches == 0}


def run_tiny_smoke_export(
    out_dir: Path | str,
    *,
    num_labels: int = NUM_LABELS,
    use_dynamo: bool = False,
) -> dict[str, Any]:
    """Offline tiny randomly initialized 77-class DistilBERT FP32+INT8 smoke (no active_model.json)."""
    import torch
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    cfg = DistilBertConfig(
        vocab_size=128,
        max_position_embeddings=64,
        n_layers=1,
        n_heads=2,
        dim=16,
        hidden_dim=32,
        num_labels=num_labels,
    )
    model = DistilBertForSequenceClassification(cfg).eval()
    fp32_res = export_fp32_onnx(
        model,
        target / "tiny_fp32.onnx",
        num_labels=num_labels,
        use_dynamo=use_dynamo,
    )
    int8_res = quantize_int8_preserve_head(
        target / "tiny_fp32.onnx",
        target / "tiny_int8.onnx",
        num_labels=num_labels,
    )
    comparisons = []
    rng = np.random.default_rng(42)
    for batch, length in DEFAULT_BATCH_LENGTH_SHAPES:
        ids = rng.integers(1, cfg.vocab_size, (batch, length), dtype=np.int64)
        mask = np.ones_like(ids)
        mask[0, -2:] = 0
        ids[mask == 0] = 0
        with torch.inference_mode():
            ref = (
                model(input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(mask))
                .logits.cpu()
                .numpy()
            )
        fp = run_ort_logits(fp32_res["path"], ids, mask)
        quant = run_ort_logits(int8_res["path"], ids, mask)
        for logits in (ref, fp, quant):
            if logits.shape != (batch, num_labels) or not np.isfinite(logits).all():
                raise ValueError("Invalid masked smoke output.")
        # Numerical smoke only. Production selection needs separate validation evidence.
        np.testing.assert_allclose(fp, ref, rtol=1e-4, atol=1e-5)
        comparisons.append(
            {
                "batch": batch,
                "length": length,
                "torch_fp32_max_abs": float(np.max(np.abs(fp - ref))),
                "fp32_int8_max_abs": float(np.max(np.abs(quant - fp))),
            }
        )
    return {
        "mode": "tiny_offline_smoke",
        "fp32": fp32_res,
        "int8": int8_res,
        "masked_comparisons": comparisons,
    }
