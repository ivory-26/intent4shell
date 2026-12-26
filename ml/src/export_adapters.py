"""Offline CPU DistilBERT/ONNX export adapters for Issue #6 (lazy heavy imports).

Forces offline Hugging Face mode and CPU execution.
Never downloads weights, never assumes approval, and never weakens strict state loading.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import sha256_file
    from export_guards import (
        EXPECTED_NUM_LABELS,
        PINNED_BASE_MODEL,
        PINNED_BASE_REVISION,
        REQUIRED_TOKENIZER_FILES,
        validate_approved_run_record,
    )
else:
    from .contracts_io import sha256_file
    from .export_guards import (
        EXPECTED_NUM_LABELS,
        PINNED_BASE_MODEL,
        PINNED_BASE_REVISION,
        REQUIRED_TOKENIZER_FILES,
        validate_approved_run_record,
    )


def force_offline_cpu_env() -> None:
    """Disable Hugging Face network calls and hide CUDA devices before heavy imports."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _safe_torch_load_cpu(ckpt_path: Path, torch_mod: Any) -> Any:
    """Load training checkpoint on CPU with weights_only=True + narrow NumPy RNG allowlist.

    Supports real save_atomic_epoch_checkpoint + capture_rng_states payloads (which store
    NumPy uint32 RNG arrays) without disabling safe unpickling globally.
    """
    ma = getattr(np, "_core", getattr(np, "core", None)).multiarray
    safe_types = [ma._reconstruct, np.ndarray, np.dtype, type(np.dtype("uint32"))]
    try:
        with torch_mod.serialization.safe_globals(safe_types):
            return torch_mod.load(ckpt_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise RuntimeError(
            f"Failed to safely load CPU checkpoint {ckpt_path}: {exc}"
        ) from exc


def load_approved_distilbert_cpu(
    *,
    descriptor: Mapping[str, Any],
    approval_record: Mapping[str, Any] | None,
    expected_id2label: Mapping[str, str],
    expected_label_map_sha256: str,
    expected_split_manifest_sha256: str,
    expected_config_sha256: str,
    expected_model_version: str,
    expected_training_rung: int,
    config_override: Any | None = None,
) -> tuple[Any, Any]:
    """Verify approval + hashes BEFORE deserializing a local DistilBERT checkpoint on CPU."""
    force_offline_cpu_env()
    if __package__ in (None, ""):
        from export_orchestrator import validate_checkpoint_descriptor
    else:
        from .export_orchestrator import validate_checkpoint_descriptor

    verified = validate_checkpoint_descriptor(descriptor, expected_id2label=expected_id2label)
    validate_approved_run_record(
        approval_record,
        descriptor={**descriptor, **verified},
        expected_model_version=expected_model_version,
        expected_training_rung=expected_training_rung,
        expected_label_map_sha256=expected_label_map_sha256,
        expected_split_manifest_sha256=expected_split_manifest_sha256,
        expected_config_sha256=expected_config_sha256,
    )

    import torch
    from transformers import AutoTokenizer, DistilBertConfig, DistilBertForSequenceClassification

    id2l = {int(k): str(v) for k, v in expected_id2label.items()}
    l2id = {v: k for k, v in id2l.items()}
    if config_override is not None:
        cfg = config_override
        cfg.num_labels = EXPECTED_NUM_LABELS
        cfg.id2label = id2l
        cfg.label2id = l2id
    else:
        cfg = DistilBertConfig.from_pretrained(
            PINNED_BASE_MODEL,
            revision=PINNED_BASE_REVISION,
            num_labels=EXPECTED_NUM_LABELS,
            id2label=id2l,
            label2id=l2id,
            local_files_only=True,
        )
    tokenizer = AutoTokenizer.from_pretrained(str(verified["tokenizer_dir"]), local_files_only=True)
    model = DistilBertForSequenceClassification(cfg)
    payload = _safe_torch_load_cpu(verified["checkpoint_path"], torch)
    state_dict = (
        payload["model_state_dict"]
        if isinstance(payload, Mapping) and "model_state_dict" in payload
        else payload
    )
    model.load_state_dict(state_dict, strict=True)
    model.to("cpu")
    model.eval()
    return model, tokenizer


def build_real_fp32_export_fn(
    model: Any,
    *,
    num_labels: int = EXPECTED_NUM_LABELS,
    opset_version: int = 17,
    sample_seq_len: int = 16,
    use_dynamo: bool = False,
) -> Any:
    """Return an export_fn producing a real FP32 ONNX graph with independently checked metadata."""

    def _export(_ckpt_path: Path, dst_path: Path) -> dict[str, Any]:
        if __package__ in (None, ""):
            from export_graph_check import verify_staged_onnx_file
            from onnx_runtime_export import export_fp32_onnx
        else:
            from .export_graph_check import verify_staged_onnx_file
            from .onnx_runtime_export import export_fp32_onnx

        export_fp32_onnx(
            model,
            dst_path,
            num_labels=num_labels,
            opset_version=opset_version,
            sample_seq_len=sample_seq_len,
            use_dynamo=use_dynamo,
        )
        return verify_staged_onnx_file(
            dst_path, require_backbone_quantized=False, num_labels=num_labels
        )

    return _export


def build_real_int8_quantize_fn(*, num_labels: int = EXPECTED_NUM_LABELS) -> Any:
    """Return a quantize_fn running per-channel dynamic INT8 with verified FP32 head exclusions."""

    def _quantize(fp32_path: Path, int8_path: Path) -> dict[str, Any]:
        if __package__ in (None, ""):
            from export_graph_check import verify_staged_onnx_file
            from onnx_runtime_export import quantize_int8_preserve_head
        else:
            from .export_graph_check import verify_staged_onnx_file
            from .onnx_runtime_export import quantize_int8_preserve_head

        quantize_int8_preserve_head(fp32_path, int8_path, num_labels=num_labels)
        return verify_staged_onnx_file(
            int8_path, require_backbone_quantized=True, num_labels=num_labels
        )

    return _quantize


def score_texts_ort_cpu(
    onnx_path: Path | str,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int = 128,
    batch_size: int = 16,
) -> np.ndarray:
    """Compute CPU ORT logits using max_length=128 and dynamic padding (no network)."""
    if __package__ in (None, ""):
        from onnx_runtime_export import run_ort_logits
    else:
        from .onnx_runtime_export import run_ort_logits

    if not texts:
        return np.zeros((0, EXPECTED_NUM_LABELS), dtype=np.float64)
    chunks: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch_texts = list(texts[start : start + batch_size])
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="np",
        )
        chunks.append(run_ort_logits(onnx_path, enc["input_ids"], enc["attention_mask"]))
    return np.concatenate(chunks, axis=0)


def _create_mini_local_tokenizer(tok_dir: Path) -> Any:
    """Build a tiny offline WordPiece tokenizer saved with the 3 required tokenizer files."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "[MASK]": 4,
        "card": 5,
        "payment": 6,
        "lost": 7,
        "transfer": 8,
        "balance": 9,
        "pin": 10,
        "refund": 11,
    }
    tok = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    tok_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(tok_dir))
    for fname in REQUIRED_TOKENIZER_FILES:
        if not (tok_dir / fname).is_file():
            raise RuntimeError(f"Miniature tokenizer missing required file: {fname}")
    return fast


def run_tiny_adapter_parity_smoke(out_dir: Path | str) -> dict[str, Any]:
    """Real offline CPU smoke of adapters + ONNX/ORT verifier + miniature tokenizer parity."""
    force_offline_cpu_env()
    import torch
    from transformers import AutoTokenizer, DistilBertConfig, DistilBertForSequenceClassification

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    tok_dir = target / "mini_tokenizer"
    ref_tok = _create_mini_local_tokenizer(tok_dir)
    reloaded_tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)

    torch.manual_seed(7)
    cfg = DistilBertConfig(
        vocab_size=64,
        max_position_embeddings=128,
        n_layers=1,
        n_heads=2,
        dim=16,
        hidden_dim=32,
        num_labels=EXPECTED_NUM_LABELS,
    )
    model = DistilBertForSequenceClassification(cfg).eval()
    ckpt_dummy = target / "tiny_state.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_dummy)

    fp32_path = target / "tiny_fp32.onnx"
    int8_path = target / "tiny_int8.onnx"
    fp32_res = build_real_fp32_export_fn(model, sample_seq_len=8)(ckpt_dummy, fp32_path)
    int8_res = build_real_int8_quantize_fn()(fp32_path, int8_path)

    texts = ["card payment lost", "pin refund transfer balance", "card"]
    if __package__ in (None, ""):
        from onnx_runtime_export import check_tokenizer_parity
    else:
        from .onnx_runtime_export import check_tokenizer_parity

    tok_par = check_tokenizer_parity(ref_tok, reloaded_tok, texts, max_length=128)
    fp_logits = score_texts_ort_cpu(fp32_path, reloaded_tok, texts, max_length=128)
    i8_logits = score_texts_ort_cpu(int8_path, reloaded_tok, texts, max_length=128)
    if fp_logits.shape != (3, EXPECTED_NUM_LABELS) or i8_logits.shape != (3, EXPECTED_NUM_LABELS):
        raise ValueError("Unexpected adapter smoke logits shape.")
    if not (np.all(np.isfinite(fp_logits)) and np.all(np.isfinite(i8_logits))):
        raise ValueError("Non-finite adapter smoke logits.")
    return {
        "mode": "real_tiny_cpu_adapter_smoke",
        "tokenizer_parity": dict(tok_par),
        "tokenizer_files_sha256": {f: sha256_file(tok_dir / f) for f in REQUIRED_TOKENIZER_FILES},
        "fp32_graph_sha256": fp32_res["graph_sha256"],
        "int8_graph_sha256": int8_res["graph_sha256"],
        "fp32_head_passed": fp32_res["head_check"]["passed"],
        "int8_head_passed": int8_res["head_check"]["passed"],
        "fp32_int8_max_abs_diff": float(np.max(np.abs(i8_logits - fp_logits))),
    }
