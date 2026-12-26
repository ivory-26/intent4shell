"""Reusable v1.2.0 schema-validated eval_summary.json writer + illustrative E2E bundle (Issue #6).

Reuses eval_metrics, policy_core, policy_eval, report_ablation, and report_logits.
Never fabricates measured outputs, never fills sealed-test headlines from val/OOF,
and keeps ADR-0015 quantisation_stability outside frozen v1.2.0 eval_summary.schema.json.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator
from sklearn.metrics import f1_score

if __package__ in (None, ""):
    from contracts_io import (
        CONTRACT_VERSION,
        atomic_write_text,
        load_json,
        sha256_file,
        sha256_json,
    )
    from eval_bootstrap import (
        compute_canonical_array_sha256,
        compute_paired_bootstrap_deltas,
        discrete_prefix_risk_coverage,
        validate_paired_inputs,
        validate_sealed_eval_receipt,
    )
    from eval_metrics import compute_ece_equal_width, exact_mcnemar_test, softmax_fp64
    from policy_core import TIERS, decide_vectorized, extract_signals
    from policy_eval import compute_component_cost_sensitivity, compute_request_costs
    from report_ablation import ReportValidationError, _validate_against_schema
else:
    from .contracts_io import (
        CONTRACT_VERSION,
        atomic_write_text,
        load_json,
        sha256_file,
        sha256_json,
    )
    from .eval_bootstrap import (
        compute_canonical_array_sha256,
        compute_paired_bootstrap_deltas,
        discrete_prefix_risk_coverage,
        validate_paired_inputs,
        validate_sealed_eval_receipt,
    )
    from .eval_metrics import compute_ece_equal_width, exact_mcnemar_test, softmax_fp64
    from .policy_core import TIERS, decide_vectorized, extract_signals
    from .policy_eval import compute_component_cost_sensitivity, compute_request_costs
    from .report_ablation import ReportValidationError, _validate_against_schema

EXPECTED_NUM_LABELS = 77


def _reliability_bins(
    probs: np.ndarray, labels: np.ndarray, *, calibrated: bool, n_bins: int = 15
) -> list[dict[str, Any]]:
    conf = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        bins.append(
            {
                "bin_lower": lo,
                "bin_upper": hi,
                "mean_confidence": float(np.mean(conf[mask])) if cnt > 0 else 0.0,
                "accuracy": float(np.mean(correct[mask])) if cnt > 0 else 0.0,
                "count": cnt,
                "calibrated": calibrated,
            }
        )
    return bins


def _nll_and_brier(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    n = len(labels)
    p_true = np.clip(probs[np.arange(n), labels], 1e-15, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    oh = np.zeros_like(probs, dtype=np.float64)
    oh[np.arange(n), labels] = 1.0
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    return nll, brier


def _risk_coverage_curve(
    probs: np.ndarray, correct_q: np.ndarray, correct_i: np.ndarray
) -> dict[str, Any]:
    """Delegate to exact discrete prefix AURC / oracle AURC / E-AURC over k=1..N."""
    return discrete_prefix_risk_coverage(probs, correct_q, correct_i, max_display_points=10)


def _evaluate_model_block(
    *,
    label: str,
    model_version: str,
    runtime_used: str,
    logits: np.ndarray,
    labels: np.ndarray,
    policy: Mapping[str, Any],
    queue_lookup: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    temp = float(policy["calibration"]["temperature"])
    p_raw = softmax_fp64(z, temperature=1.0)
    p_cal = softmax_fp64(z, temperature=temp)
    pred = np.argmax(p_cal, axis=1)
    all_cls = list(range(EXPECTED_NUM_LABELS))

    top3 = np.argsort(-z, axis=1)[:, :3]
    top3_acc = float(np.mean(np.any(top3 == y[:, None], axis=1)))
    ece_raw = compute_ece_equal_width(p_raw, y, n_bins=15)
    ece_cal = compute_ece_equal_width(p_cal, y, n_bins=15)
    nll, brier = _nll_and_brier(p_cal, y)

    sigs = extract_signals(z, temperature=temp, queue_lookup=queue_lookup)
    acts = decide_vectorized(sigs, policy)
    c2q = queue_lookup["class_to_queue"]
    c2t = queue_lookup["class_to_tier"]
    tq = c2q[y]
    pq = sigs["top1_queue"]
    tt = c2t[y]
    cost = compute_request_costs(
        acts,
        true_intents=y,
        pred_intents=sigs["top1"],
        true_queues=tq,
        pred_queues=pq,
        true_tiers=tt,
        cost_matrix=policy["cost_matrix"],
    )

    per_tier: list[dict[str, Any]] = []
    for ti, tname in enumerate(TIERS):
        tm = tt == ti
        n_t = int(np.sum(tm))
        pm = c2t[sigs["top1"]] == ti
        n_p = int(np.sum(pm))
        auto_m = pm & (acts == 0)
        tp_t = int(np.sum(tm & pm))
        per_tier.append(
            {
                "tier": tname,
                "n": n_t,
                "recall": float(tp_t / n_t) if n_t > 0 else 0.0,
                "precision": float(tp_t / n_p) if n_p > 0 else 0.0,
                "coverage": float(np.sum(auto_m) / n_p) if n_p > 0 else 0.0,
                "auto_route_precision": float(np.mean(pq[auto_m] == tq[auto_m]))
                if np.any(auto_m)
                else None,
                "expected_cost": float(np.mean(cost["per_request_primary"][tm]))
                if n_t > 0
                else None,
            }
        )

    per_queue: list[dict[str, Any]] = []
    for qi, qid in enumerate(queue_lookup["queue_ids"]):
        qm_t = tq == qi
        qm_p = pq == qi
        n_q = int(np.sum(qm_t))
        n_qp = int(np.sum(qm_p))
        tp_q = int(np.sum(qm_t & qm_p))
        auto_q = qm_p & (acts == 0)
        per_queue.append(
            {
                "queue_id": qid,
                "risk_tier": queue_lookup["queue_tier_str"][qi],
                "n": n_q,
                "recall": float(tp_q / n_q) if n_q > 0 else 0.0,
                "precision": float(tp_q / n_qp) if n_qp > 0 else 0.0,
                "coverage": float(np.sum(auto_q) / n_qp) if n_qp > 0 else 0.0,
                "auto_route_precision": float(np.mean(pq[auto_q] == tq[auto_q]))
                if np.any(auto_q)
                else None,
                "expected_cost": float(np.mean(cost["per_request_primary"][qm_t]))
                if n_q > 0
                else None,
            }
        )

    block = {
        "label": label,
        "model_version": model_version,
        "runtime_used": runtime_used,
        "metrics": {
            "accuracy_top1": float(np.mean(pred == y)),
            "accuracy_top3": top3_acc,
            "macro_f1": float(f1_score(y, pred, labels=all_cls, average="macro", zero_division=0)),
            "weighted_f1": float(
                f1_score(y, pred, labels=all_cls, average="weighted", zero_division=0)
            ),
            "ece15_raw": ece_raw,
            "ece15_calibrated": ece_cal,
            "nll": nll,
            "brier": brier,
        },
        "calibration": {
            "method": "temperature",
            "temperature": temp,
            "ece15_raw": ece_raw,
            "ece15_calibrated": ece_cal,
            "reliability_bins": _reliability_bins(p_cal, y, calibrated=True),
        },
        "per_tier": per_tier,
        "per_queue": per_queue,
        "risk_coverage": _risk_coverage_curve(
            p_cal, (pq == tq).astype(np.float64), (pred == y).astype(np.float64)
        ),
    }
    return block, cost, cost["per_request_primary"]


def _cost_mean_ci(vec: np.ndarray, *, n_resamples: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(vec)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = np.mean(vec[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"value": float(np.mean(vec)), "ci_low": float(lo), "ci_high": float(hi)}


def _assert_all_finite_json(value: Any, path: str = "oos") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReportValidationError(f"Non-finite number in {path}: {value!r}")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _assert_all_finite_json(v, f"{path}.{k}")
        return
    if isinstance(value, Sequence):
        for idx, item in enumerate(value):
            _assert_all_finite_json(item, f"{path}[{idx}]")
        return


def _validate_oos_block(oos_block: Mapping[str, Any], schema_path: Path | str) -> None:
    """Validate oos_block strictly against eval_summary.schema.json $defs/OosBlock + finiteness."""
    if not isinstance(oos_block, Mapping):
        raise ReportValidationError("oos_block must be a JSON object.")
    _assert_all_finite_json(oos_block, "oos_block")
    full_schema = load_json(schema_path)
    oos_schema = {
        "$schema": full_schema.get("$schema", "https://json-schema.org/draft/2020-12/schema"),
        "$defs": full_schema.get("$defs", {}),
        "$ref": "#/$defs/OosBlock",
    }
    errors = sorted(
        Draft202012Validator(oos_schema).iter_errors(dict(oos_block)), key=lambda e: list(e.path)
    )
    if errors:
        err = errors[0]
        loc = ".".join(str(p) for p in err.path) or "oos"
        raise ReportValidationError(f"eval_summary OosBlock schema error at {loc}: {err.message}")


def build_eval_summary(
    *,
    logits_baseline: np.ndarray,
    logits_tuned: np.ndarray,
    labels: np.ndarray,
    ids: Sequence[str],
    id2label: Mapping[str, str],
    queue_lookup: Mapping[str, Any],
    policy_baseline: Mapping[str, Any],
    policy_tuned: Mapping[str, Any],
    policy_report_block: Mapping[str, Any],
    oos_block: Mapping[str, Any],
    slices: Sequence[Mapping[str, Any]],
    pre_registered_targets: Sequence[Mapping[str, Any]],
    split_roles: Mapping[str, Any],
    split_meta: Mapping[str, Any],
    generated_at: str,
    git_sha: str,
    config_sha256: str,
    seed: int,
    provenance: str,
    test_eval_count: int,
    schema_path: Path | str,
    runtime_baseline: str = "onnx_fp32",
    runtime_tuned: str = "onnx_fp32",
    n_resamples: int = 10000,
    ids_tuned: Sequence[str] | None = None,
    sealed_eval_receipt: Mapping[str, Any] | None = None,
    expected_freeze_sha256: str | None = None,
    expected_split_manifest_sha256: str | None = None,
    expected_model_digests: Mapping[str, str] | None = None,
    expected_policy_digests: Mapping[str, str] | None = None,
    saved_results_path: Path | str | None = None,
    missed_oos_auto_route_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Assemble and validate eval_summary.json (v1.2.0); never fabricates sealed-test counts."""
    if provenance not in ("measured", "projected", "illustrative"):
        raise ReportValidationError(f"Invalid provenance: {provenance!r}")
    if isinstance(test_eval_count, bool) or not isinstance(test_eval_count, int):
        raise ReportValidationError(
            f"test_eval_count must be an integer (bool rejected), got {test_eval_count!r}."
        )
    if provenance == "illustrative" and test_eval_count != 0:
        raise ReportValidationError(
            f"Illustrative eval_summary must keep test_eval_count==0, got {test_eval_count}."
        )

    missing_deps = [
        name
        for name, val in (
            ("policy", policy_report_block),
            ("oos", oos_block),
            ("pre_registered_targets", pre_registered_targets),
        )
        if not val
    ]
    if missing_deps:
        raise ReportValidationError(f"Missing required eval_summary inputs: {missing_deps}")
    _validate_oos_block(oos_block, schema_path)

    try:
        ids_clean, y, zb, zt = validate_paired_inputs(
            ids=ids,
            ids_tuned=ids_tuned,
            labels=labels,
            logits_baseline=logits_baseline,
            logits_tuned=logits_tuned,
            num_labels=EXPECTED_NUM_LABELS,
        )
    except ValueError as exc:
        raise ReportValidationError(str(exc)) from exc

    paired_ids_sha = sha256_json(ids_clean)
    if provenance == "measured":
        if test_eval_count != 1:
            raise ReportValidationError(
                f"Measured final eval_summary requires test_eval_count==1, got {test_eval_count}."
            )
        if split_meta.get("name") != "test":
            raise ReportValidationError(
                f"Measured headline eval_summary requires split name 'test', got {split_meta.get('name')!r}."
            )
        labels_sha = compute_canonical_array_sha256(y)
        logits_b_sha = compute_canonical_array_sha256(zb)
        logits_t_sha = compute_canonical_array_sha256(zt)
        try:
            verified_receipt = validate_sealed_eval_receipt(
                sealed_eval_receipt,
                expected_freeze_sha256=expected_freeze_sha256,
                expected_split_manifest_sha256=expected_split_manifest_sha256,
                expected_paired_ids_sha256=paired_ids_sha,
                expected_model_digests=expected_model_digests,
                expected_policy_digests=expected_policy_digests,
                expected_labels_sha256=labels_sha,
                expected_logits_baseline_sha256=logits_b_sha,
                expected_logits_tuned_sha256=logits_t_sha,
                require_independent_anchors=True,
            )
            if saved_results_path is not None:
                srp = Path(saved_results_path)
                if not srp.is_file() or srp.is_symlink():
                    raise ValueError(f"Saved sealed results file missing or symlink: {srp}")
                if sha256_file(srp) != verified_receipt["results_sha256"]:
                    raise ValueError("Saved sealed results raw-byte SHA-256 mismatch.")
                saved_doc = load_json(srp)
                if saved_doc.get("split") != "test":
                    raise ValueError("Saved sealed results split must be 'test'.")
                if saved_doc.get("freeze_sha256") != verified_receipt["freeze_sha256"]:
                    raise ValueError("Saved sealed results freeze_sha256 mismatch.")
                if (
                    saved_doc.get("split_manifest_sha256")
                    != verified_receipt["split_manifest_sha256"]
                ):
                    raise ValueError("Saved sealed results split_manifest_sha256 mismatch.")
                if saved_doc.get("paired_ids_sha256") != paired_ids_sha:
                    raise ValueError("Saved sealed results paired_ids_sha256 mismatch.")
                if dict(saved_doc.get("model_digests") or {}) != dict(
                    verified_receipt["model_digests"]
                ):
                    raise ValueError("Saved sealed results model_digests mismatch.")
                if dict(saved_doc.get("policy_digests") or {}) != dict(
                    verified_receipt["policy_digests"]
                ):
                    raise ValueError("Saved sealed results policy_digests mismatch.")
                for key, exp_digest in (
                    ("labels_sha256", labels_sha),
                    ("logits_baseline_sha256", logits_b_sha),
                    ("logits_tuned_sha256", logits_t_sha),
                ):
                    if saved_doc.get(key) != exp_digest:
                        raise ValueError(f"Saved sealed results {key} mismatch.")
        except ValueError as exc:
            raise ReportValidationError(str(exc)) from exc
        if (
            not isinstance(missed_oos_auto_route_counts, Mapping)
            or "baseline" not in missed_oos_auto_route_counts
            or "tuned" not in missed_oos_auto_route_counts
        ):
            raise ReportValidationError(
                "Measured eval_summary requires explicit missed_oos_auto_route_counts for both "
                "baseline and tuned (never silently defaults unmeasured probe counts to 0)."
            )
        for role in ("baseline", "tuned"):
            val = missed_oos_auto_route_counts[role]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ReportValidationError(
                    f"missed_oos_auto_route_counts[{role!r}] must be a non-negative integer."
                )

    b_blk, b_cost, b_vec = _evaluate_model_block(
        label="baseline",
        model_version=str(policy_baseline["model_version"]),
        runtime_used=runtime_baseline,
        logits=zb,
        labels=y,
        policy=policy_baseline,
        queue_lookup=queue_lookup,
    )
    t_blk, t_cost, t_vec = _evaluate_model_block(
        label="tuned",
        model_version=str(policy_tuned["model_version"]),
        runtime_used=runtime_tuned,
        logits=zt,
        labels=y,
        policy=policy_tuned,
        queue_lookup=queue_lookup,
    )

    pb = softmax_fp64(zb, float(policy_baseline["calibration"]["temperature"]))
    pt = softmax_fp64(zt, float(policy_tuned["calibration"]["temperature"]))
    mc = exact_mcnemar_test(zb, zt, y)

    boot_deltas = compute_paired_bootstrap_deltas(
        y=y,
        probs_baseline=pb,
        probs_tuned=pt,
        cost_baseline=b_vec,
        cost_tuned=t_vec,
        class_to_queue=queue_lookup["class_to_queue"],
        num_labels=EXPECTED_NUM_LABELS,
        n_resamples=n_resamples,
        seed=seed,
    )

    def _cost_comp(c: Mapping[str, Any], role: str) -> dict[str, Any]:
        counts = c["counts"]
        by_tier = {t: int(counts["wrong_auto_by_true_tier"][t]) for t in TIERS}
        missed_oos = (
            int(missed_oos_auto_route_counts[role])
            if missed_oos_auto_route_counts and role in missed_oos_auto_route_counts
            else 0
        )
        return {
            "n": len(y),
            "auto_route_count": int(counts["n_auto"]),
            "wrong_auto_route_by_true_tier": by_tier,
            "wrong_auto_route_total": int(counts["wrong_auto_total"]),
            "missed_oos_auto_route": missed_oos,
            "unnecessary_agent_assist": int(counts["unnecessary_assist_correct_queue"]),
            "unnecessary_human_escalate": int(counts["unnecessary_escalate_correct_queue"]),
        }

    def _scale_cm(base_cm: Mapping[str, Any], mult: float) -> dict[str, Any]:
        return {
            **base_cm,
            "wrong_auto_route": {t: float(base_cm["wrong_auto_route"][t]) * mult for t in TIERS},
            "missed_oos_auto_route": float(base_cm["missed_oos_auto_route"]) * mult,
            "unnecessary_agent_assist": float(base_cm["unnecessary_agent_assist"]) * mult,
            "unnecessary_human_escalate": float(base_cm["unnecessary_human_escalate"]) * mult,
        }

    sensitivity: list[dict[str, Any]] = []
    cm = policy_tuned["cost_matrix"]
    cm_b = policy_baseline["cost_matrix"]
    for label_m, mult in (("x0.5", 0.5), ("x2", 2.0), ("x5", 5.0)):
        cm_bm = _scale_cm(cm_b, mult)
        cm_tm = _scale_cm(cm, mult)
        vb = compute_request_costs(
            decide_vectorized(
                extract_signals(
                    zb,
                    temperature=float(policy_baseline["calibration"]["temperature"]),
                    queue_lookup=queue_lookup,
                ),
                policy_baseline,
            ),
            true_intents=y,
            pred_intents=np.argmax(pb, axis=1),
            true_queues=queue_lookup["class_to_queue"][y],
            pred_queues=queue_lookup["class_to_queue"][np.argmax(pb, axis=1)],
            true_tiers=queue_lookup["class_to_tier"][y],
            cost_matrix=cm_bm,
        )["per_request_primary"]
        vt = compute_request_costs(
            decide_vectorized(
                extract_signals(
                    zt,
                    temperature=float(policy_tuned["calibration"]["temperature"]),
                    queue_lookup=queue_lookup,
                ),
                policy_tuned,
            ),
            true_intents=y,
            pred_intents=np.argmax(pt, axis=1),
            true_queues=queue_lookup["class_to_queue"][y],
            pred_queues=queue_lookup["class_to_queue"][np.argmax(pt, axis=1)],
            true_tiers=queue_lookup["class_to_tier"][y],
            cost_matrix=cm_tm,
        )["per_request_primary"]
        sensitivity.append(
            {
                "multiplier_label": label_m,
                "multiplier": mult,
                "expected_cost_per_message": {
                    "baseline": _cost_mean_ci(vb, n_resamples=n_resamples, seed=seed),
                    "tuned": _cost_mean_ci(vt, n_resamples=n_resamples, seed=seed),
                },
            }
        )

    doc: dict[str, Any] = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "generated_at": generated_at,
        "git_sha": git_sha,
        "split": {
            **dict(split_meta),
            "n": len(y),
            "ids_sha256": paired_ids_sha,
        },
        "config_sha256": config_sha256,
        "seed": int(seed),
        "provenance": provenance,
        "split_roles": dict(split_roles),
        "test_eval_count": int(test_eval_count),
        "models": {"baseline": b_blk, "tuned": t_blk},
        "deltas": {
            "comparison": "tuned_minus_baseline",
            "bootstrap": {
                "n_resamples": n_resamples,
                "seed": int(seed),
                "ci_level": 0.95,
                "method": "paired_percentile_shared_draws",
            },
            "metrics": boot_deltas,
            "mcnemar": {
                "statistic": None,
                "p_value": mc["p_value_exact"],
                "significant": bool(mc["p_value_exact"] < 0.05)
                if mc["p_value_exact"] is not None
                else None,
                "method": "exact_two_sided",
            },
        },
        "cost": {
            "cost_tier_source": "true_queue",
            "cost_unit": "agent_touch",
            "accounting": "primary_all_reviews_charged_correct_only_separate",
            "components_note": (
                "Primary expected_cost charges all reviews (all_reviews_charged). "
                "cost_components.unnecessary_agent_assist and unnecessary_human_escalate use "
                "correct-queue attribution (action != AUTO_ROUTE where predicted top-1 queue == true queue; "
                "CONTRACTS.md §5 / EVALUATION.md §5). "
                f"Raw action counts: baseline assist={b_cost['counts']['n_assist']}, escalate={b_cost['counts']['n_escalate']}; "
                f"tuned assist={t_cost['counts']['n_assist']}, escalate={t_cost['counts']['n_escalate']}. "
                f"Correct-only counterfactual totals: baseline={b_cost['counterfactual_correct_only_cost_total']:.2f}, "
                f"tuned={t_cost['counterfactual_correct_only_cost_total']:.2f}. "
                "Canonical sensitivity rows (x0.5, x2, x5) scale all cost_matrix cells uniformly "
                "(wrong_auto_route.{HIGH,MEDIUM,LOW}, missed_oos_auto_route, unnecessary_agent_assist, "
                "unnecessary_human_escalate); one-component-at-a-time sweeps are emitted via "
                "build_component_cost_sensitivity_report(). "
                + (
                    "missed_oos_auto_route is supplied from probe_eval scoring."
                    if missed_oos_auto_route_counts is not None
                    else "missed_oos_auto_route=0 is an ID-only non-measured placeholder (not probe evidence)."
                )
            ),
            "cost_matrix": dict(cm),
            "cost_components": {
                "baseline": _cost_comp(b_cost, "baseline"),
                "tuned": _cost_comp(t_cost, "tuned"),
            },
            "expected_cost_per_message": {
                "baseline": _cost_mean_ci(b_vec, n_resamples=n_resamples, seed=seed),
                "tuned": _cost_mean_ci(t_vec, n_resamples=n_resamples, seed=seed),
            },
            "sensitivity": sensitivity,
        },
        "policy": dict(policy_report_block),
        "oos": dict(oos_block),
        "slices": [dict(s) for s in slices],
        "pre_registered_targets": [dict(t) for t in pre_registered_targets],
        "headline": {
            "primary_model": "tuned",
            "test_eval_count": int(test_eval_count),
            "accuracy_top1": t_blk["metrics"]["accuracy_top1"],
            "macro_f1": t_blk["metrics"]["macro_f1"],
            "ece15_calibrated": t_blk["metrics"]["ece15_calibrated"],
            "expected_cost_per_message": float(np.mean(t_vec)),
        },
    }
    _validate_against_schema(doc, schema_path, "eval_summary")
    return doc


def write_eval_summary(
    doc: Mapping[str, Any], out_path: Path | str, schema_path: Path | str
) -> Path:
    """Validate and atomically write eval_summary.json (never allows NaN/Inf)."""
    _validate_against_schema(doc, schema_path, "eval_summary")
    target = Path(out_path)
    atomic_write_text(target, json.dumps(doc, indent=2, allow_nan=False) + "\n")
    return target


def build_component_cost_sensitivity_report(
    *,
    logits_baseline: np.ndarray,
    logits_tuned: np.ndarray,
    labels: np.ndarray,
    policy_baseline: Mapping[str, Any],
    policy_tuned: Mapping[str, Any],
    queue_lookup: Mapping[str, Any],
    multipliers: Sequence[float] = (0.2, 0.5, 1.0, 2.0, 5.0),
    missed_oos_auto_route_counts: Mapping[str, int] | None = None,
    provenance: str = "illustrative",
) -> dict[str, Any]:
    """Emit sidecar one-component-at-a-time sensitivity reusing policy_eval."""
    if provenance not in ("measured", "projected", "illustrative"):
        raise ReportValidationError(f"Invalid provenance: {provenance!r}")
    y = np.asarray(labels, dtype=np.int64)
    c2q = queue_lookup["class_to_queue"]
    c2t = queue_lookup["class_to_tier"]
    out_roles: dict[str, Any] = {}
    for role, z_raw, pol in (
        ("baseline", logits_baseline, policy_baseline),
        ("tuned", logits_tuned, policy_tuned),
    ):
        temp = float(pol["calibration"]["temperature"])
        sigs = extract_signals(
            np.asarray(z_raw, dtype=np.float64), temperature=temp, queue_lookup=queue_lookup
        )
        acts = decide_vectorized(sigs, pol)
        oos_cnt = (
            int(missed_oos_auto_route_counts[role])
            if (missed_oos_auto_route_counts and role in missed_oos_auto_route_counts)
            else None
        )
        out_roles[role] = compute_component_cost_sensitivity(
            acts,
            true_intents=y,
            pred_intents=sigs["top1"],
            true_queues=c2q[y],
            pred_queues=sigs["top1_queue"],
            true_tiers=c2t[y],
            cost_matrix=pol["cost_matrix"],
            multipliers=multipliers,
            oos_missed_auto_count=oos_cnt,
        )
    return {
        "provenance": provenance,
        "method": "one_component_at_a_time_locked_decisions",
        "multipliers": [float(m) for m in multipliers],
        "roles": out_roles,
    }
