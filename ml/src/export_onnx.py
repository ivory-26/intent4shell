"""ONNX FP32/INT8 graph-head checks, parity gate, routing stability, and manifest builder (Issue #6).

Lazy-imports optional torch/onnx/optimum packages so CI and pure-NumPy tests run fast on CPU.
Follows ADR-0008 (macro_f1_drop <= 0.005, ece_increase <= 0.015) and ADR-0015 (fixed_policy vs
runtime_calibrated routing stability diagnostics with true-tier HIGH slices).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator
from sklearn.metrics import f1_score

if __package__ in (None, ""):
    from contracts_io import CONTRACT_VERSION, load_json
    from eval_metrics import compute_ece_equal_width, softmax_fp64
    from policy_core import decide_vectorized, extract_signals
else:
    from .contracts_io import CONTRACT_VERSION, load_json
    from .eval_metrics import compute_ece_equal_width, softmax_fp64
    from .policy_core import decide_vectorized, extract_signals

MACRO_F1_DROP_MAX = 0.005
ECE_INCREASE_MAX = 0.015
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
ACTION_LABELS = ("AUTO_ROUTE", "AGENT_ASSIST", "HUMAN_ESCALATE")


def verify_fp32_classifier_head(graph_nodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Fail-closed inspection confirming pre_classifier and classifier remain FP32 (ADR-0015)."""
    found: dict[str, list[str]] = {h: [] for h in HEAD_MODULES}
    quant_hits: list[dict[str, str]] = []

    for node in graph_nodes:
        name = str(node.get("name") or "")
        op = str(node.get("op_type") or "")
        refs = " ".join(str(x) for x in (*(node.get("inputs") or ()), *(node.get("outputs") or ())))
        haystack = f"{name} {refs}"
        for h in HEAD_MODULES:
            # Match module segment boundaries cleanly so 'pre_classifier' does not mask 'classifier'.
            tokens = [tok for tok in haystack.replace("/", ".").replace("_", "_").split(".")]
            if h in tokens or f"/{h}/" in f"/{name}/" or f".{h}." in f".{name}.":
                found[h].append(f"{name}:{op}")
                if op in QUANT_OP_TYPES:
                    quant_hits.append({"module": h, "node": name, "op_type": op})

    missing = [h for h in HEAD_MODULES if not found[h]]
    passed = (not missing) and (not quant_hits)
    reason = "ok"
    if missing:
        reason = f"missing_head_nodes:{','.join(missing)}"
    elif quant_hits:
        reason = f"quantized_head_nodes:{len(quant_hits)}"
    return {
        "passed": passed,
        "reason": reason,
        "missing_modules": missing,
        "quantized_hits": quant_hits,
        "matched_nodes": found,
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
    corr_to_inc = int(np.sum((p1_f == labels) & (p1_i != labels)))
    inc_to_corr = int(np.sum((p1_f != labels) & (p1_i == labels)))

    matrix = {
        f"{ACTION_LABELS[a]}->{ACTION_LABELS[b]}": int(
            np.sum((fp32_actions == a) & (int8_actions == b))
        )
        for a in range(3)
        for b in range(3)
    }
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
        "correct_to_incorrect_intent": corr_to_inc,
        "incorrect_to_correct_intent": inc_to_corr,
        "mean_abs_confidence_drift": float(np.mean(conf_drift)),
        "p95_abs_confidence_drift": float(np.percentile(conf_drift, 95)),
        "fp32_action_counts": {ACTION_LABELS[a]: int(np.sum(fp32_actions == a)) for a in range(3)},
        "int8_action_counts": {ACTION_LABELS[a]: int(np.sum(int8_actions == a)) for a in range(3)},
        "action_transition_matrix": matrix,
    }


def evaluate_int8_parity_gate(
    fp32_logits: np.ndarray,
    int8_logits: np.ndarray,
    labels: np.ndarray,
    *,
    queue_lookup: Mapping[str, Any],
    policy_fp32: Mapping[str, Any],
    temp_fp32: float,
    temp_int8: float | None = None,
    policy_int8: Mapping[str, Any] | None = None,
    head_check_passed: bool = True,
    num_labels: int = 77,
) -> dict[str, Any]:
    """Evaluate ADR-0008 parity gate (<=0.005 F1 drop, <=0.015 ECE increase) and ADR-0015 stability."""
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

    pf = softmax_fp64(zf, temperature=temp_fp32)
    pi = softmax_fp64(zi, temperature=temp_fp32)
    pred_f = np.argmax(pf, axis=1)
    pred_i = np.argmax(pi, axis=1)
    all_cls = list(range(num_labels))

    f1_fp32 = float(f1_score(y, pred_f, labels=all_cls, average="macro", zero_division=0))
    f1_int8 = float(f1_score(y, pred_i, labels=all_cls, average="macro", zero_division=0))
    ece_fp32 = compute_ece_equal_width(pf, y, n_bins=15)
    ece_int8 = compute_ece_equal_width(pi, y, n_bins=15)
    acc_fp32 = float(np.mean(pred_f == y))
    acc_int8 = float(np.mean(pred_i == y))

    macro_f1_drop = float(f1_fp32 - f1_int8)
    ece_increase = float(ece_int8 - ece_fp32)
    # Exact boundary passes (<=); strictly greater forces FP32 fallback.
    parity_passed = (
        bool(head_check_passed)
        and (macro_f1_drop <= MACRO_F1_DROP_MAX)
        and (ece_increase <= ECE_INCREASE_MAX)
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

    has_rt_cal = (temp_int8 is not None) and (policy_int8 is not None)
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

    selected = "onnx_int8" if (parity_passed and has_rt_cal) else "onnx_fp32"
    fallback_reason = None
    if selected == "onnx_fp32":
        if not head_check_passed:
            fallback_reason = "fp32_classifier_head_verification_failed"
        elif macro_f1_drop > MACRO_F1_DROP_MAX:
            fallback_reason = "macro_f1_drop_exceeded"
        elif ece_increase > ECE_INCREASE_MAX:
            fallback_reason = "ece_increase_exceeded"
        elif not has_rt_cal:
            fallback_reason = "runtime_specific_oof_calibration_unavailable"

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
        "fp32_metrics": {"macro_f1": f1_fp32, "ece15": ece_fp32, "accuracy_top1": acc_fp32},
        "int8_metrics": {"macro_f1": f1_int8, "ece15": ece_int8, "accuracy_top1": acc_int8},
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
    provenance: str = "measured",
    notes: str = "",
) -> dict[str, Any]:
    """Build and schema-validate per-model active_model.json (v1.1.0)."""
    pg = gate_result["parity_gate"]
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
                "exists": True,
                "metrics": gate_result["fp32_metrics"],
                "gate_result": None,
            },
            "int8": {
                "path": "onnx/model_int8.onnx",
                "exists": True,
                "metrics": gate_result["int8_metrics"],
                "gate_result": {
                    "passed": bool(pg["passed"]),
                    "macro_f1_drop": pg["macro_f1_drop"],
                    "ece_increase": pg["ece_increase"],
                },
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
