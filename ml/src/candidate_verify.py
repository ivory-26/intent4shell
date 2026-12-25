"""Isolated, non-activating FP32-only candidate ONNX verification (Issue #6).

Strict guarantees:
- Loads the checkpoint itself through `load_approved_distilbert_cpu()` after pre-load
  raw-byte SHA-256 and approval-record verification (never accepts an externally loaded model).
- Exports the exact verified loaded PyTorch instance to FP32 ONNX (no caller export callback
  and no caller-supplied logits).
- Runs independent CPU PyTorch and ONNX Runtime inference on identical invented smoke inputs
  (including padded variable-length batches and single-item batch).
- Never activates any model, policy, canonical `active_model.json`, or `artifacts/` bundle.
- Never runs validation-set evaluation or reports measured accuracy/INT8/serving readiness.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import atomic_write_text, load_json, sha256_file
    from export_adapters import force_offline_cpu_env, load_approved_distilbert_cpu
    from export_guards import EXPECTED_NUM_LABELS, ExportGuardError, validate_approved_run_record
else:
    from .contracts_io import atomic_write_text, load_json, sha256_file
    from .export_adapters import force_offline_cpu_env, load_approved_distilbert_cpu
    from .export_guards import EXPECTED_NUM_LABELS, ExportGuardError, validate_approved_run_record

DEFAULT_INVENTED_SMOKE_TEXTS: tuple[str, ...] = (
    "lost my card yesterday",
    "why was my payment declined twice for my transfer",
    "pin refund",
)

# Pre-established FP32 CPU PyTorch vs ONNX Runtime tolerances before running candidate checks.
FP32_TORCH_ORT_ATOL = 1e-4
FP32_TORCH_ORT_RTOL = 1e-4
MAX_SMOKE_LENGTH = 128


class CandidateVerificationError(ValueError):
    """Raised when isolated FP32 candidate verification fails closed."""


def _validate_out_dir_isolated(out_dir: Path) -> Path:
    resolved = out_dir.resolve()
    if resolved.exists():
        raise CandidateVerificationError(f"Refusing to overwrite existing --out-dir: {resolved}")
    if "artifacts" in resolved.parts and "tmp" not in resolved.parts:
        raise CandidateVerificationError(
            "Refusing to write candidate verification outputs under canonical artifacts/."
        )
    return resolved


def _load_smoke_texts(smoke_texts_path: Path | None) -> tuple[list[str], str]:
    if smoke_texts_path is None:
        return list(DEFAULT_INVENTED_SMOKE_TEXTS), "builtin_invented_smoke_texts"
    if not smoke_texts_path.is_file() or smoke_texts_path.is_symlink():
        raise CandidateVerificationError(f"Smoke texts file missing or symlink: {smoke_texts_path}")
    raw = load_json(smoke_texts_path)
    if (
        not isinstance(raw, list)
        or not raw
        or not all(isinstance(x, str) and x.strip() for x in raw)
    ):
        raise CandidateVerificationError("smoke_texts JSON must be a non-empty list of strings.")
    return [str(x) for x in raw], "custom_synthetic_smoke_texts"


def _inspect_payload_metadata(ckpt_path: Path, torch_mod: Any) -> dict[str, Any]:
    """Read non-tensor metadata from the already-hash-verified checkpoint using safe CPU load."""
    if __package__ in (None, ""):
        from export_adapters import _safe_torch_load_cpu
    else:
        from .export_adapters import _safe_torch_load_cpu

    payload = _safe_torch_load_cpu(ckpt_path, torch_mod)
    if not isinstance(payload, Mapping):
        return {"payload_keys": [], "is_dict_payload": False}
    meta: dict[str, Any] = {
        "payload_keys": sorted(str(k) for k in payload),
        "is_dict_payload": True,
    }
    for key in (
        "epoch",
        "best_epoch",
        "global_step",
        "run_key",
        "fold",
        "config_hash",
        "split_manifest_sha256",
        "source_git_sha",
        "git_sha",
    ):
        if key in payload:
            val = payload[key]
            if isinstance(val, (str, int, float, bool)) or val is None:
                meta[key] = val
    prov = payload.get("provenance_hashes")
    if isinstance(prov, Mapping):
        meta["provenance_hashes"] = {
            str(k): v
            for k, v in prov.items()
            if isinstance(v, (str, int, float, bool)) or v is None
        }
    return meta


def verify_fp32_candidate(
    *,
    descriptor: Mapping[str, Any],
    approval_record: Mapping[str, Any],
    contract_root: Path,
    out_dir: Path,
    model_version: str,
    training_rung: int,
    config_sha256: str,
    smoke_texts_path: Path | None = None,
    config_json_path: Path | None = None,
    opset_version: int = 17,
    sample_seq_len: int = 16,
    atol: float = FP32_TORCH_ORT_ATOL,
    rtol: float = FP32_TORCH_ORT_RTOL,
    max_length: int = MAX_SMOKE_LENGTH,
) -> dict[str, Any]:
    """Run isolated non-activating FP32 candidate verification using verified CPU adapters."""
    force_offline_cpu_env()
    target = _validate_out_dir_isolated(out_dir)
    if not isinstance(descriptor, Mapping) or not isinstance(approval_record, Mapping):
        raise CandidateVerificationError("descriptor and approval_record must be JSON objects.")
    if not isinstance(atol, (int, float)) or not math.isfinite(atol) or atol < 0:
        raise CandidateVerificationError("atol must be finite and >= 0.")
    if not isinstance(rtol, (int, float)) or not math.isfinite(rtol) or rtol < 0:
        raise CandidateVerificationError("rtol must be finite and >= 0.")

    smoke_texts, smoke_source = _load_smoke_texts(smoke_texts_path)

    lm_path = contract_root / "label_map.json"
    splits_path = contract_root / "splits.json"
    if not lm_path.is_file() or not splits_path.is_file():
        raise CandidateVerificationError("Missing contract label_map.json or splits.json.")
    lm = load_json(lm_path)
    splits = load_json(splits_path)
    id2label = dict(lm["id2label"])
    label_map_sha = sha256_file(lm_path)
    split_sha = str(splits["split_manifest_sha256"])

    if __package__ in (None, ""):
        from export_orchestrator import validate_checkpoint_descriptor
    else:
        from .export_orchestrator import validate_checkpoint_descriptor

    try:
        verified = validate_checkpoint_descriptor(descriptor, expected_id2label=id2label)
        approved = validate_approved_run_record(
            approval_record,
            descriptor={**descriptor, **verified},
            expected_model_version=model_version,
            expected_training_rung=training_rung,
            expected_label_map_sha256=label_map_sha,
            expected_split_manifest_sha256=split_sha,
            expected_config_sha256=config_sha256,
        )
    except (ExportGuardError, ValueError) as exc:
        raise CandidateVerificationError(str(exc)) from exc

    # Optional explicit local config.json (offline only, never fetches from HF).
    config_override = None
    if config_json_path is not None:
        if not config_json_path.is_file() or config_json_path.is_symlink():
            raise CandidateVerificationError(
                f"Local config_json_path missing or symlink: {config_json_path}"
            )
        from transformers import DistilBertConfig

        config_override = DistilBertConfig.from_json_file(str(config_json_path))

    # Load the exact approved checkpoint via the guarded CPU loader (rehashes BEFORE load).
    loaded_model, loaded_tokenizer = load_approved_distilbert_cpu(
        descriptor=descriptor,
        approval_record=approval_record,
        expected_id2label=id2label,
        expected_label_map_sha256=label_map_sha,
        expected_split_manifest_sha256=split_sha,
        expected_config_sha256=config_sha256,
        expected_model_version=model_version,
        expected_training_rung=training_rung,
        config_override=config_override,
    )

    import torch

    payload_meta = _inspect_payload_metadata(verified["checkpoint_path"], torch)
    nested_prov = payload_meta.get("provenance_hashes") or {}
    # Verify embedded top-level AND nested provenance_hashes metadata when present.
    for key, expected_val in (
        ("run_key", approved["run_key"]),
        ("fold", approved["fold"]),
        ("config_hash", config_sha256),
        ("split_manifest_sha256", split_sha),
    ):
        top_val = payload_meta.get(key)
        nest_val = nested_prov.get(key) if isinstance(nested_prov, Mapping) else None
        if top_val is not None and top_val != expected_val:
            raise CandidateVerificationError(
                f"Checkpoint payload {key} mismatch: {top_val!r} != {expected_val!r}."
            )
        if nest_val is not None and nest_val != expected_val:
            raise CandidateVerificationError(
                f"Checkpoint nested provenance_hashes.{key} mismatch: {nest_val!r} != {expected_val!r}."
            )

    # Export the EXACT verified loaded instance to FP32 ONNX (no external callback allowed).
    if __package__ in (None, ""):
        from export_graph_check import verify_staged_onnx_file
        from onnx_runtime_export import export_fp32_onnx, run_ort_logits
    else:
        from .export_graph_check import verify_staged_onnx_file
        from .onnx_runtime_export import export_fp32_onnx, run_ort_logits

    target.mkdir(parents=True, exist_ok=False)
    fp32_path = target / "candidate_fp32.onnx"
    export_fp32_onnx(
        loaded_model,
        fp32_path,
        num_labels=EXPECTED_NUM_LABELS,
        opset_version=opset_version,
        sample_seq_len=sample_seq_len,
        use_dynamo=False,
    )
    graph_meta = verify_staged_onnx_file(
        fp32_path, require_backbone_quantized=False, num_labels=EXPECTED_NUM_LABELS
    )
    if graph_meta["head_check"]["passed"] is not True:
        raise CandidateVerificationError(
            f"FP32 graph head check failed: {graph_meta['head_check']['reason']}"
        )

    # Compare PyTorch vs ONNX Runtime on identical tokenized smoke batches:
    # (1) padded variable-length multi-item batch, (2) single-item batch.
    batches: list[tuple[str, list[str]]] = [
        ("padded_batch", smoke_texts),
        ("single_item", [smoke_texts[0]]),
    ]
    batch_results: list[dict[str, Any]] = []
    global_max_abs = 0.0
    total_items = 0
    total_top1_agree = 0
    all_within_tol = True

    for bname, btexts in batches:
        enc = loaded_tokenizer(
            btexts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="np",
        )
        ids_np = np.asarray(enc["input_ids"], dtype=np.int64)
        mask_np = np.asarray(enc["attention_mask"], dtype=np.int64)
        with torch.inference_mode():
            t_out = (
                loaded_model(
                    input_ids=torch.from_numpy(ids_np),
                    attention_mask=torch.from_numpy(mask_np),
                )
                .logits.cpu()
                .numpy()
                .astype(np.float64)
            )
        o_out = run_ort_logits(fp32_path, ids_np, mask_np)
        exp_shape = (len(btexts), EXPECTED_NUM_LABELS)
        if t_out.shape != exp_shape or o_out.shape != exp_shape:
            raise CandidateVerificationError(
                f"Output width/shape mismatch on {bname}: torch={t_out.shape}, ort={o_out.shape}, expected={exp_shape}."
            )
        if not (np.all(np.isfinite(t_out)) and np.all(np.isfinite(o_out))):
            raise CandidateVerificationError(f"Non-finite logits detected on {bname}.")

        abs_diff = np.abs(o_out - t_out)
        max_abs = float(np.max(abs_diff))
        mean_abs = float(np.mean(abs_diff))
        within = bool(np.allclose(o_out, t_out, rtol=rtol, atol=atol))
        top1_t = np.argmax(t_out, axis=1)
        top1_o = np.argmax(o_out, axis=1)
        agree = int(np.sum(top1_t == top1_o))

        global_max_abs = max(global_max_abs, max_abs)
        total_items += len(btexts)
        total_top1_agree += agree
        all_within_tol = all_within_tol and within
        batch_results.append(
            {
                "batch": bname,
                "n_items": len(btexts),
                "seq_len": int(ids_np.shape[1]),
                "has_padding": bool(np.any(mask_np == 0)),
                "logits_shape": list(exp_shape),
                "finite": True,
                "torch_ort_max_abs_diff": max_abs,
                "torch_ort_mean_abs_diff": mean_abs,
                "within_tolerance": within,
                "top1_agreement": f"{agree}/{len(btexts)}",
            }
        )

    # Confirm no activation artifacts were written.
    for forbidden in (
        "active_model.json",
        "routing_policy.baseline.json",
        "routing_policy.tuned.json",
    ):
        if (target / forbidden).exists():
            raise CandidateVerificationError(f"Forbidden activation file written: {forbidden}")

    report: dict[str, Any] = {
        "status": "GRAPH_SMOKE_VERIFIED" if all_within_tol else "BLOCKED_NUMERICAL_MISMATCH",
        "mode": "fp32_candidate_graph_smoke",
        "activation": False,
        "provenance": "illustrative",
        "canonical_active_model_written": False,
        "measured_validation_metrics": None,
        "int8_eligible": None,
        "serving_ready": False,
        "opset_version": int(opset_version),
        "verified_at": datetime.now(UTC).isoformat(),
        "role": approved["model_name"],
        "model_version": model_version,
        "training_rung": training_rung,
        "fold": approved["fold"],
        "run_key": approved["run_key"],
        "checkpoint_sha256": verified["checkpoint_sha256"],
        "config_sha256": config_sha256,
        "split_manifest_sha256": split_sha,
        "label_map_sha256": label_map_sha,
        "tokenizer_files_sha256": verified["tokenizer_files_sha256"],
        "payload_metadata": payload_meta,
        "fp32_graph_path": "candidate_fp32.onnx",
        "fp32_graph_sha256": graph_meta["graph_sha256"],
        "fp32_graph_size_bytes": fp32_path.stat().st_size,
        "fp32_head_check": graph_meta["head_check"],
        "smoke_source": smoke_source,
        "n_smoke_items": total_items,
        "tolerance": {"atol": atol, "rtol": rtol},
        "global_torch_ort_max_abs_diff": global_max_abs,
        "top1_agreement": f"{total_top1_agree}/{total_items}",
        "all_batches_within_tolerance": all_within_tol,
        "batches": batch_results,
    }
    atomic_write_text(
        target / "candidate_fp32_verification.json", json.dumps(report, indent=2) + "\n"
    )
    return report
