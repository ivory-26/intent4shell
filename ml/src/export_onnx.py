"""ONNX FP32/INT8 exporter CLI, strict FP32 head verifier, parity gate, and manifest builder (Issue #6).

Lazy-imports torch/onnx/onnxruntime/optimum so lightweight CI runs fast without heavy deps.
Follows ADR-0008 (macro_f1_drop <= 0.005, ece_increase <= 0.015) and ADR-0015 (fixed_policy vs
runtime_calibrated routing stability diagnostics with true-tier HIGH slices).

CLI:
    python ml/src/export_onnx.py --help
    python ml/src/export_onnx.py --dry-run --models baseline,tuned --gate-split val
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator
from sklearn.metrics import f1_score

if __package__ in (None, ""):
    from contracts_io import CONTRACT_VERSION, load_json, sha256_file
    from eval_metrics import compute_ece_equal_width, softmax_fp64
    from policy_core import decide_vectorized, extract_signals
else:
    from .contracts_io import CONTRACT_VERSION, load_json, sha256_file
    from .eval_metrics import compute_ece_equal_width, softmax_fp64
    from .policy_core import decide_vectorized, extract_signals

MACRO_F1_DROP_MAX = 0.005
ECE_INCREASE_MAX = 0.015
LINEAR_HEAD_OPS = frozenset({"MatMul", "Gemm"})
QUANT_OP_TYPES = frozenset(
    {
        "MatMulInteger",
        "DynamicQuantizeLinear",
        "QLinearMatMul",
        "QLinearAdd",
        "QLinearConv",
        "QuantizeLinear",
        "DequantizeLinear",
        "ConvInteger",
    }
)
HEAD_MODULES = ("pre_classifier", "classifier")
FP32_DTYPES = frozenset({"float", "float32", "fp32", "1"})
ACTION_LABELS = ("AUTO_ROUTE", "AGENT_ASSIST", "HUMAN_ESCALATE")


def _matches_module(node: Mapping[str, Any], module: str) -> bool:
    name = str(node.get("name") or "")
    parts = [tok for tok in name.replace("/", ".").split(".") if tok]
    return module in parts


def _normalize_dtype(raw: Any) -> str:
    return str(raw or "").strip().lower().removeprefix("tensor_proto.").removeprefix("onnx.")


def _bfs_reachable_tensors(
    start_tensors: set[str],
    edges: Mapping[str, list[str]],
) -> set[str]:
    visited = set(start_tensors)
    stack = list(start_tensors)
    while stack:
        cur = stack.pop()
        for nxt in edges.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return visited


def verify_fp32_classifier_head(
    graph_nodes: Sequence[Mapping[str, Any]],
    *,
    tensor_dtypes: Mapping[str, Any] | None = None,
    output_names: Sequence[str] | None = None,
    require_backbone_quantized: bool = False,
) -> dict[str, Any]:
    """Fail-closed graph inspection proving pre_classifier & classifier are connected FP32 ops.

    Traces real tensor edges (NO substring matches):
    - Every linear head op's non-empty inputs must have explicit FP32 dtype evidence.
    - `pre_classifier` output must reach a `classifier` input along real graph edges.
    - `classifier` output (or its bias Add) must match an exact entry in `output_names`.
    - When `require_backbone_quantized=True`, a quantized backbone node must be an
      ancestor of `pre_classifier` (rejects standalone disconnected quantization markers).
    """
    matched_ops: dict[str, list[str]] = {h: [] for h in HEAD_MODULES}
    linear_hits: dict[str, list[Mapping[str, Any]]] = {h: [] for h in HEAD_MODULES}
    quant_head_hits: list[dict[str, str]] = []
    dtype_errors: list[str] = []
    backbone_quant_nodes: list[Mapping[str, Any]] = []

    fwd_edges: dict[str, list[str]] = {}
    rev_edges: dict[str, list[str]] = {}
    for node in graph_nodes:
        name = str(node.get("name") or "")
        op = str(node.get("op_type") or "")
        inps = [str(x) for x in (node.get("inputs") or ()) if x]
        outs = [str(x) for x in (node.get("outputs") or ()) if x]
        for inp in inps:
            fwd_edges.setdefault(inp, []).extend(outs)
        for out in outs:
            rev_edges.setdefault(out, []).extend(inps)

        is_head_any = False
        for h in HEAD_MODULES:
            if _matches_module(node, h):
                is_head_any = True
                matched_ops[h].append(f"{name}:{op}")
                if op in QUANT_OP_TYPES:
                    quant_head_hits.append({"module": h, "node": name, "op_type": op})
                if op in LINEAR_HEAD_OPS:
                    linear_hits[h].append(node)
        if not is_head_any and op in {"MatMulInteger", "QLinearMatMul"}:
            backbone_quant_nodes.append(node)

    missing_linear = [h for h in HEAD_MODULES if not linear_hits[h]]
    # Require explicit FP32 dtype evidence for EVERY input tensor of every linear head op.
    for h in HEAD_MODULES:
        for node in linear_hits[h]:
            n_name = str(node.get("name") or "")
            node_dtype = node.get("dtype")
            inputs = [str(x) for x in (node.get("inputs") or ()) if x]
            if not inputs and node_dtype is None:
                dtype_errors.append(f"{h}:{n_name}:missing_inputs_and_dtype")
                continue
            if node_dtype is not None and _normalize_dtype(node_dtype) not in FP32_DTYPES:
                dtype_errors.append(f"{h}:{n_name}:bad_dtype={node_dtype!r}")
                continue
            if tensor_dtypes is not None:
                for inp in inputs:
                    if inp not in tensor_dtypes:
                        dtype_errors.append(f"{h}:{n_name}:{inp}:unknown_tensor_dtype")
                        continue
                    dt = _normalize_dtype(tensor_dtypes[inp])
                    if dt not in FP32_DTYPES:
                        dtype_errors.append(f"{h}:{n_name}:{inp}:bad_dtype={dt!r}")
            elif node_dtype is None:
                dtype_errors.append(f"{h}:{n_name}:missing_dtype_metadata")

    # Trace real edge connectivity: pre_classifier -> classifier -> exact graph output.
    pre_outs = {
        str(o) for n in linear_hits["pre_classifier"] for o in (n.get("outputs") or ()) if o
    }
    cls_inps = {str(i) for n in linear_hits["classifier"] for i in (n.get("inputs") or ()) if i}
    cls_outs = {str(o) for n in linear_hits["classifier"] for o in (n.get("outputs") or ()) if o}
    pre_inps = {str(i) for n in linear_hits["pre_classifier"] for i in (n.get("inputs") or ()) if i}

    head_chain_connected = bool(pre_outs and cls_inps) and bool(
        _bfs_reachable_tensors(pre_outs, fwd_edges) & cls_inps
    )
    logits_connected = True
    if output_names is not None and linear_hits["classifier"]:
        out_set = {str(o) for o in output_names}
        # Exact match only (NO substring check!) along forward edges from classifier outputs.
        logits_connected = bool(_bfs_reachable_tensors(cls_outs, fwd_edges) & out_set)

    # Backbone quantization must lie on the path feeding pre_classifier (not a disconnected marker).
    if require_backbone_quantized:
        ancestors = _bfs_reachable_tensors(pre_inps, rev_edges)
        backbone_quant_on_path = sum(
            1
            for qnode in backbone_quant_nodes
            if ({str(o) for o in (qnode.get("outputs") or ()) if o} & ancestors)
        )
    else:
        backbone_quant_on_path = len(backbone_quant_nodes)

    backbone_ok = (not require_backbone_quantized) or (backbone_quant_on_path > 0)
    passed = (
        (not missing_linear)
        and (not quant_head_hits)
        and (not dtype_errors)
        and head_chain_connected
        and logits_connected
        and backbone_ok
    )
    reason = "ok"
    if missing_linear:
        reason = f"missing_linear_head_ops:{','.join(missing_linear)}"
    elif quant_head_hits:
        reason = f"quantized_head_nodes:{len(quant_head_hits)}"
    elif dtype_errors:
        reason = f"head_dtype_violation:{dtype_errors[0]}"
    elif not head_chain_connected:
        reason = "pre_classifier_not_connected_to_classifier"
    elif not logits_connected:
        reason = "classifier_not_connected_to_logits"
    elif not backbone_ok:
        reason = "no_backbone_quantization_on_logits_path"

    return {
        "passed": passed,
        "reason": reason,
        "missing_modules": missing_linear,
        "quantized_hits": quant_head_hits,
        "dtype_errors": dtype_errors,
        "backbone_quant_nodes": backbone_quant_on_path,
        "head_chain_connected": head_chain_connected,
        "logits_connected": logits_connected,
        "matched_nodes": matched_ops,
    }


def _compute_routing_stability(
    *,
    fp32_sig: Mapping[str, np.ndarray],
    int8_sig: Mapping[str, np.ndarray],
    fp32_actions: np.ndarray,
    int8_actions: np.ndarray,
    labels: np.ndarray,
    class_to_tier: np.ndarray,
) -> dict[str, Any]:
    n = len(labels)
    if n == 0:
        raise ValueError("Cannot compute routing stability on empty slice.")
    p1_f, p1_i = fp32_sig["top1"], int8_sig["top1"]
    q_f, q_i = fp32_sig["top1_queue"], int8_sig["top1_queue"]
    conf_drift = np.abs(fp32_sig["p1"] - int8_sig["p1"])
    true_high = class_to_tier[labels] == 0
    n_high = int(np.sum(true_high))
    intent_flips = int(np.sum(p1_f != p1_i))
    queue_flips = int(np.sum(q_f != q_i))
    action_flips = int(np.sum(fp32_actions != int8_actions))
    high_action_flips = int(np.sum(true_high & (fp32_actions != int8_actions)))
    esc_to_auto = int(np.sum((fp32_actions == 2) & (int8_actions == 0)))
    high_esc_to_auto = int(np.sum(true_high & (fp32_actions == 2) & (int8_actions == 0)))
    return {
        "n_matched": n,
        "true_high_n": n_high,
        "intent_flips": intent_flips,
        "intent_flip_rate": float(intent_flips / n),
        "queue_flips": queue_flips,
        "queue_flip_rate": float(queue_flips / n),
        "action_flips": action_flips,
        "action_flip_rate": float(action_flips / n),
        "high_risk_action_flips": high_action_flips,
        "high_risk_action_flip_rate": float(high_action_flips / n_high) if n_high > 0 else None,
        "escalation_to_auto_transitions": esc_to_auto,
        "high_risk_escalation_to_auto": high_esc_to_auto,
        "correct_to_incorrect_intent": int(np.sum((p1_f == labels) & (p1_i != labels))),
        "incorrect_to_correct_intent": int(np.sum((p1_f != labels) & (p1_i == labels))),
        "mean_abs_confidence_drift": float(np.mean(conf_drift)),
        "p95_abs_confidence_drift": float(np.percentile(conf_drift, 95)),
        "fp32_action_counts": {ACTION_LABELS[a]: int(np.sum(fp32_actions == a)) for a in range(3)},
        "int8_action_counts": {ACTION_LABELS[a]: int(np.sum(int8_actions == a)) for a in range(3)},
        "action_transition_matrix": {
            f"{ACTION_LABELS[a]}->{ACTION_LABELS[b]}": int(
                np.sum((fp32_actions == a) & (int8_actions == b))
            )
            for a in range(3)
            for b in range(3)
        },
    }


def evaluate_int8_parity_gate(
    fp32_logits: np.ndarray,
    int8_logits: np.ndarray,
    labels: np.ndarray,
    *,
    queue_lookup: Mapping[str, Any],
    policy_fp32: Mapping[str, Any],
    temp_fp32: float,
    head_check_result: Mapping[str, Any] | None,
    runtime_oof_provenance: Mapping[str, Any] | None = None,
    runtime_oof_verified: bool = False,
    oof_verification_context: Mapping[str, Any] | None = None,
    temp_int8: float | None = None,
    policy_int8: Mapping[str, Any] | None = None,
    num_labels: int = 77,
    runtime_override: str | None = None,
    runtime_override_reason: str | None = None,
) -> dict[str, Any]:
    """Fail-closed ADR-0008 parity gate & ADR-0015 routing stability evaluator.

    Requires explicit head_check_result (no implicit True default) and either an internal
    ``runtime_oof_verified=True`` (set strictly by ``export_staging`` after full 5-fold
    cryptographic verification) or a concrete ``oof_verification_context`` validated through
    ``export_orchestrator.validate_runtime_oof_provenance``. Arbitrary dicts containing
    ``verified=True`` alone are NEVER trusted.
    """
    zf = np.asarray(fp32_logits, dtype=np.float64)
    zi = np.asarray(int8_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if (
        zf.shape != zi.shape
        or zf.ndim != 2
        or zf.shape[1] != num_labels
        or y.shape != (zf.shape[0],)
    ):
        raise ValueError("FP32/INT8 logits and labels shape mismatch.")
    if not (np.all(np.isfinite(zf)) and np.all(np.isfinite(zi))):
        raise ValueError("Non-finite values in FP32/INT8 logits.")
    if np.any((y < 0) | (y >= num_labels)):
        raise ValueError("Labels out of valid range.")
    if not (np.isfinite(temp_fp32) and float(temp_fp32) > 0.0):
        raise ValueError("temp_fp32 must be finite and > 0.")

    head_ok = bool(head_check_result is not None and head_check_result.get("passed") is True)
    pf = softmax_fp64(zf, temperature=temp_fp32)
    pi = softmax_fp64(zi, temperature=temp_fp32)
    pred_f, pred_i = np.argmax(pf, axis=1), np.argmax(pi, axis=1)
    all_cls = list(range(num_labels))

    f1_fp32 = float(f1_score(y, pred_f, labels=all_cls, average="macro", zero_division=0))
    f1_int8 = float(f1_score(y, pred_i, labels=all_cls, average="macro", zero_division=0))
    ece_fp32 = compute_ece_equal_width(pf, y, n_bins=15)
    ece_int8 = compute_ece_equal_width(pi, y, n_bins=15)
    macro_f1_drop = float(f1_fp32 - f1_int8)
    ece_increase = float(ece_int8 - ece_fp32)

    parity_passed = (
        head_ok and (macro_f1_drop <= MACRO_F1_DROP_MAX) and (ece_increase <= ECE_INCREASE_MAX)
    )

    sig_f = extract_signals(zf, temperature=temp_fp32, queue_lookup=queue_lookup)
    sig_i_fixed = extract_signals(zi, temperature=temp_fp32, queue_lookup=queue_lookup)
    act_f = decide_vectorized(sig_f, policy_fp32)
    act_i_fixed = decide_vectorized(sig_i_fixed, policy_fp32)
    fixed_stab = _compute_routing_stability(
        fp32_sig=sig_f,
        int8_sig=sig_i_fixed,
        fp32_actions=act_f,
        int8_actions=act_i_fixed,
        labels=y,
        class_to_tier=queue_lookup["class_to_tier"],
    )

    has_rt_prov = bool(runtime_oof_verified is True)
    if not has_rt_prov and runtime_oof_provenance is not None and oof_verification_context:
        if __package__ in (None, ""):
            from export_orchestrator import validate_runtime_oof_provenance
        else:
            from .export_orchestrator import validate_runtime_oof_provenance
        has_rt_prov = bool(
            validate_runtime_oof_provenance(
                runtime_oof_provenance, **dict(oof_verification_context)
            )
        )
    has_rt_cal = (temp_int8 is not None) and (policy_int8 is not None) and has_rt_prov
    if has_rt_cal:
        assert temp_int8 is not None and policy_int8 is not None
        sig_i_cal = extract_signals(zi, temperature=temp_int8, queue_lookup=queue_lookup)
        act_i_cal = decide_vectorized(sig_i_cal, policy_int8)
        rt_stab: dict[str, Any] = {
            "status": "measured",
            **_compute_routing_stability(
                fp32_sig=sig_f,
                int8_sig=sig_i_cal,
                fp32_actions=act_f,
                int8_actions=act_i_cal,
                labels=y,
                class_to_tier=queue_lookup["class_to_tier"],
            ),
        }
    else:
        rt_stab = {"status": "unmeasured_runtime_oof_unavailable"}

    if runtime_override not in (None, "onnx_fp32", "onnx_int8"):
        raise ValueError(f"Unsupported runtime_override: {runtime_override!r}.")
    if runtime_override == "onnx_int8" and not (parity_passed and has_rt_cal):
        raise ValueError(
            "Cannot force onnx_int8 when parity gate failed or INT8 OOF calibration is unverified."
        )
    if runtime_override == "onnx_fp32":
        selected = "onnx_fp32"
        fallback_reason = runtime_override_reason or "maintainer_approved_fp32_selection"
    else:
        selected = "onnx_int8" if (parity_passed and has_rt_cal) else "onnx_fp32"
        fallback_reason = None
        if selected == "onnx_fp32":
            if not head_ok:
                fallback_reason = "fp32_classifier_head_verification_failed"
            elif macro_f1_drop > MACRO_F1_DROP_MAX:
                fallback_reason = "macro_f1_drop_exceeded"
            elif ece_increase > ECE_INCREASE_MAX:
                fallback_reason = "ece_increase_exceeded"
            elif not has_rt_cal:
                fallback_reason = "runtime_specific_oof_calibration_unverified"

    return {
        "selected_runtime": selected,
        "fallback_reason": fallback_reason,
        "parity_gate": {
            "macro_f1_drop_max": MACRO_F1_DROP_MAX,
            "ece_increase_max": ECE_INCREASE_MAX,
            "passed": parity_passed,
            "macro_f1_drop": macro_f1_drop,
            "ece_increase": ece_increase,
            "gate_split": "val",
        },
        "fp32_metrics": {
            "macro_f1": f1_fp32,
            "ece15": ece_fp32,
            "accuracy_top1": float(np.mean(pred_f == y)),
        },
        "int8_metrics": {
            "macro_f1": f1_int8,
            "ece15": ece_int8,
            "accuracy_top1": float(np.mean(pred_i == y)),
        },
        "fixed_policy": fixed_stab,
        "runtime_calibrated": rt_stab,
    }


def build_active_model_manifest(
    *,
    model_name: str,
    model_version: str,
    training_rung: int,
    gate_result: Mapping[str, Any],
    tokenizer_files_sha256: Mapping[str, str],
    split_manifest_sha256: str,
    config_sha256: str,
    git_sha: str,
    calibration_source: str,
    schema_path: Path | str,
    provenance: str,
    artifact_root: Path | None = None,
    fp32_exists: bool | None = None,
    int8_exists: bool | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Build and schema-validate active_model.json (v1.2.0), verifying actual file presence."""
    if provenance not in ("measured", "projected", "illustrative"):
        raise ValueError(f"Invalid provenance {provenance!r}.")
    if artifact_root is not None:
        fp32_ok = (artifact_root / "onnx/model_fp32.onnx").is_file()
        int8_ok = (artifact_root / "onnx/model_int8.onnx").is_file()
        if not fp32_ok:
            raise FileNotFoundError(f"Missing required FP32 model under {artifact_root}")
        # Check actual tokenizer digests exist when verifying on disk.
        for fname, exp_sha in tokenizer_files_sha256.items():
            fpath = artifact_root / "tokenizer" / fname
            if not fpath.is_file() or sha256_file(fpath) != exp_sha:
                raise ValueError(f"Tokenizer file missing or hash mismatch: {fpath}")
    else:
        if fp32_exists is None or int8_exists is None:
            raise ValueError("Provide artifact_root or explicit fp32_exists/int8_exists flags.")
        fp32_ok, int8_ok = bool(fp32_exists), bool(int8_exists)

    pg = gate_result["parity_gate"]
    if gate_result["selected_runtime"] == "onnx_int8":
        if not int8_ok:
            raise ValueError("Cannot select onnx_int8 when model_int8.onnx does not exist.")
        if pg.get("passed") is not True:
            raise ValueError(
                "Cannot select onnx_int8 when parity_gate.passed is not True (ADR-0008 requires FP32 fallback)."
            )
    doc = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "provenance": provenance,
        "model_name": model_name,
        "model_version": model_version,
        "training_rung": training_rung,
        "selected_runtime": gate_result["selected_runtime"],
        "candidates": {
            "fp32": {
                "path": "onnx/model_fp32.onnx",
                "exists": fp32_ok,
                "metrics": gate_result["fp32_metrics"] if fp32_ok else None,
                "gate_result": None,
            },
            "int8": {
                "path": "onnx/model_int8.onnx",
                "exists": int8_ok,
                "metrics": gate_result["int8_metrics"] if int8_ok else None,
                "gate_result": (
                    {
                        "passed": bool(pg["passed"]),
                        "macro_f1_drop": pg["macro_f1_drop"],
                        "ece_increase": pg["ece_increase"],
                    }
                    if int8_ok
                    else None
                ),
            },
        },
        "parity_gate": dict(pg),
        "tokenization": {
            "max_length": 128,
            "truncation": "longest_first",
            "padding": "dynamic",
            "tokenizer_files_sha256": dict(tokenizer_files_sha256),
        },
        "base_model": "distilbert/distilbert-base-uncased",
        "base_model_revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
        "dataset": "PolyAI/banking77",
        "dataset_revision": "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
        "split_manifest_sha256": split_manifest_sha256,
        "config_sha256": config_sha256,
        "git_sha": git_sha,
        "calibration_source": calibration_source,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": notes,
    }
    schema = load_json(schema_path)
    errors = sorted(Draft202012Validator(schema).iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        raise ValueError(f"active_model schema error: {errors[0].message}")
    return doc


def main(argv: list[str] | None = None) -> int:
    import importlib.util

    parser = argparse.ArgumentParser(description="ONNX FP32/INT8 exporter and parity gate CLI.")
    parser.add_argument("--models", type=str, default="baseline,tuned")
    parser.add_argument("--gate-split", type=str, default="val", choices=("val",))
    parser.add_argument("--backend", type=str, default="native", choices=("native", "optimum"))
    parser.add_argument("--dry-run", action="store_true", help="Check runtime deps & print plan.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run offline tiny random 77-class DistilBERT ONNX smoke (never writes active_model.json).",
    )
    parser.add_argument("--out-dir", type=Path, help="Temporary output directory for --smoke.")
    parser.add_argument("--exporter", type=str, default="legacy", choices=("legacy", "dynamo"))
    args = parser.parse_args(argv)

    req_pkgs = (
        ("torch", "transformers", "onnx", "onnxruntime")
        if args.backend == "native"
        else ("torch", "transformers", "onnx", "onnxruntime", "optimum")
    )
    deps = {pkg: bool(importlib.util.find_spec(pkg)) for pkg in req_pkgs}
    if args.dry_run:
        print(
            f"EXPORT_DRY_RUN | backend={args.backend} | exporter={args.exporter} | "
            f"models={args.models} | gate_split={args.gate_split} | "
            f"deps={deps} | head_exclusions={list(HEAD_MODULES)}"
        )
        return 0
    missing = [k for k, v in deps.items() if not v]
    if missing:
        raise RuntimeError(f"Export blocked by missing optional dependencies: {missing}")
    if args.smoke:
        if args.backend != "native" or args.exporter != "legacy":
            raise ValueError("Offline smoke currently supports only native legacy export.")
        if not args.out_dir:
            raise ValueError("--smoke requires --out-dir pointing to temporary storage.")
        if __package__ in (None, ""):
            from onnx_runtime_export import run_tiny_smoke_export
        else:
            from .onnx_runtime_export import run_tiny_smoke_export

        res = run_tiny_smoke_export(args.out_dir, use_dynamo=(args.exporter == "dynamo"))
        failed = [
            key
            for key in ("fp32", "int8")
            if res.get(key, {}).get("head_check", {}).get("passed") is not True
        ]
        if failed:
            print(f"EXPORT_SMOKE_FAILED | failed_heads={','.join(failed)}", file=sys.stderr)
            return 1
        if "masked_comparisons" in res:
            print(f"MASKED_COMPARISONS | {res['masked_comparisons']}")
        print(
            f"EXPORT_SMOKE_OK | fp32_head={res['fp32']['head_check']['passed']} | int8_head={res['int8']['head_check']['passed']}"
        )
        return 0
    raise RuntimeError(
        "Direct production export via export_onnx.py is disabled to prevent unverified runs. "
        "Use `python -m ml.src.export_cli --dry-run` / `--verify-candidate` / "
        "`--prefreeze-stage` / `--production` with explicit evidence records."
    )


if __name__ == "__main__":
    sys.exit(main())
