"""Nested 5-fold policy CV, stability, sensitivity, schema validation, and CLI (Issue #4)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator

if __package__ in (None, ""):
    from contracts_io import (
        CONTRACT_VERSION,
        load_json,
        sha256_file,
        sha256_json,
        validate_label_map,
        validate_queue_map,
    )
    from policy_core import (
        TIERS,
        build_queue_lookup,
        compute_energy_quantile_sweep,
        decide_vectorized,
        extract_signals,
        fit_temperature,
    )
    from policy_eval import (
        _ranking_precision_at_coverage,
        _tier_metrics_slice,
        compute_bayes_diagnostic,
        compute_calibration_report,
        compute_component_cost_sensitivity,
        compute_paired_policy_deltas,
        compute_request_costs,
        evaluate_golden_precedence_cases,
    )
    from policy_search import (
        COORD_NAMES,
        _fit_inner_thresholds,
        _select_admissible_best,
        coordinate_grid_search,
    )
    from split_guard import GuardedSplitLoader
else:
    from .contracts_io import (
        CONTRACT_VERSION,
        load_json,
        sha256_file,
        sha256_json,
        validate_label_map,
        validate_queue_map,
    )
    from .policy_core import (
        TIERS,
        build_queue_lookup,
        compute_energy_quantile_sweep,
        decide_vectorized,
        extract_signals,
        fit_temperature,
    )
    from .policy_eval import (
        _ranking_precision_at_coverage,
        _tier_metrics_slice,
        compute_bayes_diagnostic,
        compute_calibration_report,
        compute_component_cost_sensitivity,
        compute_paired_policy_deltas,
        compute_request_costs,
        evaluate_golden_precedence_cases,
    )
    from .policy_search import (
        COORD_NAMES,
        _fit_inner_thresholds,
        _select_admissible_best,
        coordinate_grid_search,
    )
    from .split_guard import GuardedSplitLoader

__all__ = [
    "COORD_NAMES",
    "_select_admissible_best",
    "compute_paired_policy_deltas",
    "coordinate_grid_search",
    "run_nested_policy_fit",
    "validate_policy_document",
]


def run_nested_policy_fit(
    raw_logits: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    *,
    queue_lookup: Mapping[str, Any],
    base_policy: Mapping[str, Any],
    plan: Mapping[str, Any],
    model_version: str,
    split_manifest_sha256: str,
    fit_source: str = "oof",
    n_bootstrap_stability: int | None = None,
) -> dict[str, Any]:
    """Run nested 5-fold policy CV + final full-OOF fit + stability + sensitivity + Bayes."""
    z = np.asarray(raw_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    f_arr = np.asarray(folds, dtype=np.int64)
    if sorted(set(f_arr.tolist())) != [0, 1, 2, 3, 4]:
        raise ValueError("folds array must contain exact outer fold indices 0..4.")

    cmto = plan["policy_and_cmto"]
    grids = cmto["grids"]
    tie_delta = float(cmto["tie_delta_cost_units"])
    max_sweeps = int(cmto["max_sweeps_per_start"])
    n_inner = int(cmto["nested_cv_inner_folds"])
    seed = int(cmto["nested_cv_seed"])
    e_q = float(plan["calibration_and_energy"]["energy_quantile"])
    b_stab = (
        int(cmto["bootstrap_stability_resamples"])
        if n_bootstrap_stability is None
        else n_bootstrap_stability
    )

    c2q = queue_lookup["class_to_queue"]
    c2t = queue_lookup["class_to_tier"]
    n_total = len(y)
    outer_actions = np.full(n_total, -1, dtype=np.int8)
    outer_signals: dict[str, np.ndarray] | None = None
    outer_fold_details: list[dict[str, Any]] = []

    for outer_f in range(5):
        out_mask = f_arr == outer_f
        tr_mask = ~out_mask
        z_tr, y_tr = z[tr_mask], y[tr_mask]
        z_out = z[out_mask]

        search, _ps, _pti, _ptq, _ptt, _ithr = _fit_inner_thresholds(
            z_tr,
            y_tr,
            queue_lookup=queue_lookup,
            base_policy=base_policy,
            grids=grids,
            tie_delta=tie_delta,
            max_sweeps=max_sweeps,
            n_inner_folds=n_inner,
            seed=seed,
            energy_quantile=e_q,
        )
        t_fit = fit_temperature(z_tr, y_tr)
        s_tr = extract_signals(z_tr, temperature=t_fit["temperature"], queue_lookup=queue_lookup)
        e_thr = float(np.quantile(s_tr["energy_score"], e_q, method="linear"))
        fold_pol = copy.deepcopy(dict(base_policy))
        fold_pol["tier_thresholds"] = search["tier_thresholds"]
        fold_pol["oos_guardrail"] = {**fold_pol["oos_guardrail"], "energy_threshold": e_thr}

        s_out = extract_signals(z_out, temperature=t_fit["temperature"], queue_lookup=queue_lookup)
        act_out = decide_vectorized(s_out, fold_pol)
        outer_actions[out_mask] = act_out

        if outer_signals is None:
            outer_signals = {
                k: np.empty((n_total, *v.shape[1:]), dtype=v.dtype) for k, v in s_out.items()
            }
        for k, v in s_out.items():
            outer_signals[k][out_mask] = v

        outer_fold_details.append(
            {
                "fold": outer_f,
                "temperature": t_fit["temperature"],
                "energy_threshold": e_thr,
                "tier_thresholds": search["tier_thresholds"],
                "search_meta": {
                    "n_visited": search["n_visited"],
                    "n_admissible": search["n_admissible"],
                    "global_min_cost": search["global_min_cost"],
                    "traces": search["traces"],
                },
            }
        )

    assert outer_signals is not None and np.all(outer_actions >= 0)
    true_q = c2q[y]
    true_t = c2t[y]
    cost_matrix = base_policy["cost_matrix"]
    pooled_cost = compute_request_costs(
        outer_actions,
        true_intents=y,
        pred_intents=outer_signals["top1"],
        true_queues=true_q,
        pred_queues=outer_signals["top1_queue"],
        true_tiers=true_t,
        cost_matrix=cost_matrix,
    )
    by_pred_tier = _tier_metrics_slice(
        outer_actions,
        signals=outer_signals,
        true_intents=y,
        true_queues=true_q,
        true_tiers=true_t,
        cost_matrix=cost_matrix,
        by="predicted",
    )
    by_true_tier = _tier_metrics_slice(
        outer_actions,
        signals=outer_signals,
        true_intents=y,
        true_queues=true_q,
        true_tiers=true_t,
        cost_matrix=cost_matrix,
        by="true",
    )

    # Final deployable policy fit on entire OOF pool (inner CV for gates, full OOF for T and energy).
    final_search, pooled_sig, pooled_ti, pooled_tq, pooled_tt, final_inner_thr = (
        _fit_inner_thresholds(
            z,
            y,
            queue_lookup=queue_lookup,
            base_policy=base_policy,
            grids=grids,
            tie_delta=tie_delta,
            max_sweeps=max_sweeps,
            n_inner_folds=n_inner,
            seed=seed,
            energy_quantile=e_q,
        )
    )
    final_t = fit_temperature(z, y)
    final_sig = extract_signals(z, temperature=final_t["temperature"], queue_lookup=queue_lookup)
    final_e_thr = float(np.quantile(final_sig["energy_score"], e_q, method="linear"))
    e_sweep = compute_energy_quantile_sweep(
        final_sig["energy_score"],
        quantiles=plan["calibration_and_energy"]["energy_sweep_quantiles"],
    )

    # Conditional bootstrap stability of the 12 coordinates on cached inner-OOF signals.
    stab_samples: dict[str, list[float]] = {f"{t}.{c}": [] for t in TIERS for c in COORD_NAMES}
    if b_stab > 0:
        rng = np.random.default_rng(int(cmto["bootstrap_stability_seed"]))
        stab_pol = copy.deepcopy(dict(base_policy))
        stab_pol["oos_guardrail"] = {
            **stab_pol["oos_guardrail"],
            "energy_threshold": float(final_inner_thr[0]),
        }
        n_pool = len(pooled_ti)
        for _ in range(b_stab):
            idx = rng.integers(0, n_pool, size=n_pool)
            weights = np.bincount(idx, minlength=n_pool).astype(np.float64)
            res = coordinate_grid_search(
                pooled_sig,
                true_intents=pooled_ti,
                true_queues=pooled_tq,
                true_tiers=pooled_tt,
                base_policy=stab_pol,
                grids=grids,
                tie_delta=tie_delta,
                max_sweeps=max_sweeps,
                sample_weights=weights,
            )
            for t in TIERS:
                for c in COORD_NAMES:
                    stab_samples[f"{t}.{c}"].append(float(res["tier_thresholds"][t][c]))

    stability_summary = {
        k: {
            "ci_95_low": float(np.percentile(v, 2.5)) if v else None,
            "ci_95_high": float(np.percentile(v, 97.5)) if v else None,
            "n_resamples": len(v),
        }
        for k, v in stab_samples.items()
    }

    # Sensitivity on locked outer actions across multipliers (preserve legacy wrong_auto_x* keys).
    sens_mults = (
        *cmto["cost_sensitivity_multipliers"],
        *cmto.get("cost_sensitivity_sidecar_multipliers", []),
    )
    sensitivity: dict[str, Any] = {}
    for mult in sens_mults:
        m_val = float(mult)
        cm_mod = {
            "wrong_auto_route": {
                t: float(cost_matrix["wrong_auto_route"][t]) * m_val for t in TIERS
            },
            "missed_oos_auto_route": float(cost_matrix["missed_oos_auto_route"]) * m_val,
            "unnecessary_agent_assist": float(cost_matrix["unnecessary_agent_assist"]),
            "unnecessary_human_escalate": float(cost_matrix["unnecessary_human_escalate"]),
        }
        sc = compute_request_costs(
            outer_actions,
            true_intents=y,
            pred_intents=outer_signals["top1"],
            true_queues=true_q,
            pred_queues=outer_signals["top1_queue"],
            true_tiers=true_t,
            cost_matrix=cm_mod,
        )
        sensitivity[f"wrong_auto_x{m_val:g}"] = {
            "mean_cost_primary": sc["mean_cost_primary"],
            "total_cost_primary": sc["total_cost_primary"],
        }

    component_sensitivity = compute_component_cost_sensitivity(
        outer_actions,
        true_intents=y,
        pred_intents=outer_signals["top1"],
        true_queues=true_q,
        pred_queues=outer_signals["top1_queue"],
        true_tiers=true_t,
        cost_matrix=cost_matrix,
        multipliers=sens_mults,
    )

    policy_doc = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "model_version": model_version,
        "provenance": "measured",
        "calibration": {
            "method": "temperature",
            "temperature": float(final_t["temperature"]),
            "fit_source": fit_source,
            "fit_split": "train_fit",
        },
        "oos_guardrail": {
            "enabled": bool(base_policy["oos_guardrail"]["enabled"]),
            "method": "energy",
            "energy_temperature": 1.0,
            "energy_threshold": float(final_e_thr),
            "threshold_quantile": float(e_q),
            "fit_split": "train_fit",
        },
        "cost_matrix": copy.deepcopy(dict(cost_matrix)),
        "tier_thresholds": final_search["tier_thresholds"],
        "cross_queue_check": copy.deepcopy(dict(base_policy["cross_queue_check"])),
        "reported_oof_metrics_per_tier": {
            t: {
                "precision": by_pred_tier[t]["precision"],
                "coverage": by_pred_tier[t]["coverage"],
                "expected_cost": by_pred_tier[t]["expected_cost"],
            }
            for t in TIERS
        },
        "splits": {
            "manifest": "contracts/splits.json",
            "seed": 42,
            "split_manifest_sha256": split_manifest_sha256,
            "calibration_split": "train_fit",
            "threshold_fit_split": "train_fit",
            "selection_split": "val",
            "test_eval_count": 0,
        },
        "cost_tier_source": "true_queue",
        "threshold_tier_source": "predicted_top1_queue",
    }

    bayes = compute_bayes_diagnostic(
        outer_signals["probs"],
        top1_queue=outer_signals["top1_queue"],
        queue_lookup=queue_lookup,
        cost_matrix=cost_matrix,
        operational_actions=outer_actions,
        q_oos=float(cmto["bayes_q_oos"]),
    )

    return {
        "policy": policy_doc,
        "outer_actions": outer_actions,
        "outer_per_request_cost": pooled_cost["per_request_primary"],
        "outer_correct_intent": (outer_signals["top1"] == y).astype(np.int8),
        "sidecar": {
            "model_version": model_version,
            "temperature_fit": final_t,
            "calibration_raw": compute_calibration_report(z, y, temperature=1.0),
            "calibration_scaled": compute_calibration_report(
                z, y, temperature=final_t["temperature"]
            ),
            "energy_sweep": e_sweep,
            "outer_pooled_cost": {
                k: v
                for k, v in pooled_cost.items()
                if k not in ("per_request_primary", "weighted_wrong_auto_high")
            },
            "outer_by_predicted_tier": by_pred_tier,
            "outer_by_true_tier": by_true_tier,
            "outer_fold_details": outer_fold_details,
            "final_search_meta": {
                "n_visited": final_search["n_visited"],
                "n_admissible": final_search["n_admissible"],
                "global_min_cost": final_search["global_min_cost"],
                "traces": final_search["traces"],
            },
            "bootstrap_stability": stability_summary,
            "sensitivity": sensitivity,
            "component_sensitivity": component_sensitivity,
            "ranking_precision_at_coverage": _ranking_precision_at_coverage(outer_signals, true_q),
            "bayes_diagnostic": bayes,
        },
    }


def validate_policy_document(policy_doc: Mapping[str, Any], schema_path: Path | str) -> None:
    """Validate policy JSON against routing_policy.schema.json and semantic invariants."""
    schema = load_json(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(policy_doc), key=lambda e: list(e.path))
    if errors:
        raise ValueError(f"routing_policy schema error: {errors[0].message}")
    for tier in TIERS:
        thr = policy_doc["tier_thresholds"][tier]
        if float(thr["assist_min_p1"]) > float(thr["auto_min_p1"]):
            raise ValueError(f"Policy invariant violated on {tier}: assist_min_p1 > auto_min_p1.")
    mv = str(policy_doc["model_version"])
    if not (mv.startswith("baseline-") or mv.startswith("tuned-")):
        raise ValueError(
            f"Runtime policy model_version must start with baseline-/tuned-, got {mv!r}."
        )
    if policy_doc["provenance"] != "measured":
        raise ValueError("Runtime policy provenance must be 'measured'.")
    if policy_doc["splits"]["split_manifest_sha256"] is None:
        raise ValueError("Runtime policy must pin splits.split_manifest_sha256.")


def _cmd_check_golden(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    cases = load_json(root / "contracts/mocks/precedence_cases.json")
    qm = load_json(root / "contracts/queue_map.json")
    res = evaluate_golden_precedence_cases(cases, qm)
    if res["mismatches"]:
        print(f"GOLDEN_FAIL | {res['n_passed']}/{res['n_cases']} | {res['mismatches'][:3]}")
        return 1
    print(f"GOLDEN_OK | {res['n_passed']}/{res['n_cases']} cases matched exactly")
    return 0


def _cmd_dry_run(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    plan = load_json(args.plan)
    label_map = load_json(root / "contracts/label_map.json")
    queue_map = load_json(root / "contracts/queue_map.json")
    validate_label_map(label_map)
    validate_queue_map(queue_map, label_map=label_map)
    splits_path = root / "artifacts/splits.json"
    loader = GuardedSplitLoader(
        splits_path,
        schema_path=root / "contracts/splits.schema.json",
        contract_path=root / "contracts/splits.json",
    )
    print(
        f"POLICY_DRY_RUN OK | plan={plan['plan_id']} | plan_sha256={sha256_json(plan)} | "
        f"split_sha256={loader.split_manifest_sha256}"
    )
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    policy = load_json(args.policy)
    validate_policy_document(policy, root / "contracts/schemas/routing_policy.schema.json")
    label_map = validate_label_map(load_json(root / "contracts/label_map.json"))
    qm = load_json(root / "contracts/queue_map.json")
    validate_queue_map(qm, label_map=load_json(root / "contracts/label_map.json"))
    ql = build_queue_lookup(label_map, qm)
    with np.load(args.oof_npz, allow_pickle=False) as data:
        z = np.asarray(data["logits"], dtype=np.float64)
        y = np.asarray(data["labels"], dtype=np.int64)
    sigs = extract_signals(
        z, temperature=float(policy["calibration"]["temperature"]), queue_lookup=ql
    )
    actions = decide_vectorized(sigs, policy)
    cost = compute_request_costs(
        actions,
        true_intents=y,
        pred_intents=sigs["top1"],
        true_queues=ql["class_to_queue"][y],
        pred_queues=sigs["top1_queue"],
        true_tiers=ql["class_to_tier"][y],
        cost_matrix=policy["cost_matrix"],
    )
    print(
        f"POLICY_REPLAY OK | model={policy['model_version']} | policy_sha256={sha256_file(args.policy)} | "
        f"mean_cost={cost['mean_cost_primary']:.6f} | auto_cov={cost['auto_coverage']:.6f}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibration, CM-TO thresholds, and Bayes diagnostic CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gold = sub.add_parser("check-golden", help="Run all 36 golden precedence cases.")
    p_gold.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p_gold.set_defaults(func=_cmd_check_golden)

    p_dry = sub.add_parser("dry-run", help="Validate plan, maps, and split manifest.")
    p_dry.add_argument("--plan", type=Path, default=Path("ml/configs/issue4_plan.json"))
    p_dry.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p_dry.set_defaults(func=_cmd_dry_run)

    p_rep = sub.add_parser("replay", help="Validate and replay a policy JSON against an OOF NPZ.")
    p_rep.add_argument("--policy", type=Path, required=True)
    p_rep.add_argument("--oof-npz", type=Path, required=True)
    p_rep.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p_rep.set_defaults(func=_cmd_replay)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
