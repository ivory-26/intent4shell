"""CPU model-soup averaging, D4/D20 calibration eligibility, and selection CLI (Issue #4)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logsumexp

if __package__ in (None, ""):
    from config import load_training_config
    from contracts_io import EXPECTED_NUM_LABELS, load_json, sha256_file, sha256_json
    from eval_metrics import (
        compute_classification_metrics,
        compute_ece_equal_width,
        exact_mcnemar_test,
        softmax_fp64,
    )
    from oof_assembly import (
        REQUIRED_NPZ_KEYS,
        REQUIRED_PROVENANCE_KEYS,
        OOFIntegrityError,
        assemble_canonical_oof,
        verify_and_load_fold_archive,
    )
    from train_data import load_verified_contracts_and_loader
    from train_fold import make_run_key
else:
    from .config import load_training_config
    from .contracts_io import EXPECTED_NUM_LABELS, load_json, sha256_file, sha256_json
    from .eval_metrics import (
        compute_classification_metrics,
        compute_ece_equal_width,
        exact_mcnemar_test,
        softmax_fp64,
    )
    from .oof_assembly import (
        REQUIRED_NPZ_KEYS,
        REQUIRED_PROVENANCE_KEYS,
        OOFIntegrityError,
        assemble_canonical_oof,
        verify_and_load_fold_archive,
    )
    from .train_data import load_verified_contracts_and_loader
    from .train_fold import make_run_key

__all__ = [
    "REQUIRED_NPZ_KEYS",
    "REQUIRED_PROVENANCE_KEYS",
    "OOFIntegrityError",
    "assemble_canonical_oof",
    "average_state_dicts_cpu",
    "benchmark_and_select_soup",
    "check_calibration_eligibility",
    "verify_and_load_fold_archive",
]


def _is_torch_tensor(obj: Any) -> bool:
    return (
        type(obj).__module__.startswith("torch") and hasattr(obj, "dtype") and hasattr(obj, "shape")
    )


def _to_numpy(val: Any) -> np.ndarray:
    if _is_torch_tensor(val):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def average_state_dicts_cpu(
    state_dicts: Sequence[Mapping[str, Any]],
    *,
    member_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Average model state dicts on CPU in float64 precision; reject mismatched keys/shapes/buffers."""
    if not state_dicts:
        raise OOFIntegrityError("Cannot average an empty list of state dicts.")
    n = len(state_dicts)
    labels = list(member_names) if member_names is not None else [f"m{i}" for i in range(n)]
    if len(labels) != n:
        raise OOFIntegrityError("member_names length must match state_dicts length.")

    base = state_dicts[0]
    base_keys = set(base.keys())
    if not base_keys:
        raise OOFIntegrityError("State dict cannot be empty.")

    out: dict[str, Any] = {}
    for idx, sd in enumerate(state_dicts[1:], start=1):
        if set(sd.keys()) != base_keys:
            missing = sorted(base_keys - set(sd.keys()))[:5]
            extra = sorted(set(sd.keys()) - base_keys)[:5]
            raise OOFIntegrityError(
                f"State dict key mismatch on {labels[idx]}: missing={missing}, extra={extra}."
            )

    for key in sorted(base_keys):
        first_val = base[key]
        first_is_torch = _is_torch_tensor(first_val)
        first_np = _to_numpy(first_val)
        is_float = np.issubdtype(first_np.dtype, np.floating)

        for idx, sd in enumerate(state_dicts[1:], start=1):
            cur_np = _to_numpy(sd[key])
            if cur_np.shape != first_np.shape:
                raise OOFIntegrityError(
                    f"Shape mismatch on {key!r} for {labels[idx]}: {cur_np.shape} != {first_np.shape}."
                )
            if cur_np.dtype != first_np.dtype:
                raise OOFIntegrityError(
                    f"Dtype mismatch on {key!r} for {labels[idx]}: {cur_np.dtype} != {first_np.dtype}."
                )

        if is_float:
            acc = np.zeros_like(first_np, dtype=np.float64)
            for idx, sd in enumerate(state_dicts):
                cur_np = _to_numpy(sd[key])
                if not np.all(np.isfinite(cur_np)):
                    raise OOFIntegrityError(f"Non-finite value in {key!r} on member {labels[idx]}.")
                acc += cur_np.astype(np.float64)
            avg = (acc / float(n)).astype(first_np.dtype)
            if first_is_torch:
                import torch

                out[key] = torch.from_numpy(avg).to(dtype=first_val.dtype)
            else:
                out[key] = avg
        else:
            for idx, sd in enumerate(state_dicts[1:], start=1):
                cur_np = _to_numpy(sd[key])
                if not np.array_equal(cur_np, first_np):
                    raise OOFIntegrityError(
                        f"Non-floating buffer mismatch on {key!r} for {labels[idx]}."
                    )
            out[key] = first_val.clone() if first_is_torch else np.array(first_np, copy=True)
    return out


def check_calibration_eligibility(
    calibration_ids: Sequence[str],
    member_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify calibration_ids are disjoint from ALL member train_fit_ids and selection_ids (D4/D20)."""
    calib_set = frozenset(calibration_ids)
    if not calib_set:
        raise OOFIntegrityError("calibration_ids must be non-empty.")
    if not member_records:
        raise OOFIntegrityError("member_records must be non-empty.")

    contaminated_train: list[str] = []
    contaminated_sel: list[str] = []
    union_train: set[str] = set()
    union_sel: set[str] = set()

    for idx, mem in enumerate(member_records):
        name = str(mem.get("name", f"member_{idx}"))
        tr_ids = frozenset(mem.get("train_fit_ids", ()))
        sel_ids = frozenset(mem.get("selection_ids", ()))
        if not tr_ids:
            raise OOFIntegrityError(f"Member {name!r} is missing train_fit_ids manifest.")
        if calib_set & tr_ids:
            contaminated_train.append(name)
        if calib_set & sel_ids:
            contaminated_sel.append(name)
        union_train |= tr_ids
        union_sel |= sel_ids

    n_train_overlap = len(calib_set & union_train)
    n_sel_overlap = len(calib_set & union_sel)
    eligible = (n_train_overlap == 0) and (n_sel_overlap == 0)
    reason = "disjoint_from_all_members"
    if n_train_overlap > 0:
        reason = f"train_leakage_overlap:{n_train_overlap}:{','.join(contaminated_train)}"
    elif n_sel_overlap > 0:
        reason = f"selection_leakage_overlap:{n_sel_overlap}:{','.join(contaminated_sel)}"
    return {
        "eligible": eligible,
        "reason": reason,
        "n_calibration": len(calib_set),
        "n_train_overlap": n_train_overlap,
        "n_selection_overlap": n_sel_overlap,
        "contaminated_train_members": contaminated_train,
        "contaminated_selection_members": contaminated_sel,
    }


def _raw_nll(logits: np.ndarray, labels: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    return float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(y)), y]))


def _paired_acc_bootstrap(
    logits_base: np.ndarray,
    logits_cand: np.ndarray,
    labels: np.ndarray,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% percentile CI for cand - base Top-1 accuracy and raw ECE."""
    y = np.asarray(labels, dtype=np.int64)
    pb = softmax_fp64(logits_base, 1.0)
    pc = softmax_fp64(logits_cand, 1.0)
    pred_b = np.argmax(pb, axis=1)
    pred_c = np.argmax(pc, axis=1)
    corr_b = (pred_b == y).astype(np.float64)
    corr_c = (pred_c == y).astype(np.float64)
    obs_acc_diff = float(np.mean(corr_c - corr_b))
    ece_b = compute_ece_equal_width(pb, y, n_bins=15)
    ece_c = compute_ece_equal_width(pc, y, n_bins=15)
    obs_ece_diff = float(ece_c - ece_b)

    n = y.shape[0]
    rng = np.random.default_rng(seed)
    diff_vec = corr_c - corr_b
    chunk = 2000
    samples: list[np.ndarray] = []
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(m, n))
        samples.append(np.mean(diff_vec[idx], axis=1))
    all_acc = np.concatenate(samples)
    lo, hi = np.percentile(all_acc, [2.5, 97.5])
    mcnemar = exact_mcnemar_test(logits_base, logits_cand, y)
    return {
        "accuracy_delta": obs_acc_diff,
        "accuracy_ci_95_low": float(lo),
        "accuracy_ci_95_high": float(hi),
        "raw_ece_base": ece_b,
        "raw_ece_cand": ece_c,
        "raw_ece_delta": obs_ece_diff,
        "mcnemar": mcnemar,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def benchmark_and_select_soup(
    fold_val_logits: Mapping[int, np.ndarray],
    labels: np.ndarray,
    *,
    uniform_logits: np.ndarray | None = None,
    greedy_score_fn: Callable[[Sequence[int]], tuple[np.ndarray, dict[str, Any]]] | None = None,
    greedy_logits: np.ndarray | None = None,
    greedy_members: Sequence[int] | None = None,
    soup_calibration_eligible: Mapping[str, bool] | None = None,
    soup_calibration_reasons: Mapping[str, str] | None = None,
    num_labels: int = EXPECTED_NUM_LABELS,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Rank 5 single folds, evaluate uniform & greedy soups on val, and apply D4/D20 selection."""
    if sorted(fold_val_logits.keys()) != [0, 1, 2, 3, 4]:
        raise OOFIntegrityError("fold_val_logits must contain exact fold keys 0..4.")
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or len(y) == 0:
        raise OOFIntegrityError("Validation labels must be a non-empty 1D array.")

    single_rows: list[dict[str, Any]] = []
    for f in range(5):
        z = np.asarray(fold_val_logits[f], dtype=np.float64)
        if z.shape != (len(y), num_labels) or not np.all(np.isfinite(z)):
            raise OOFIntegrityError(f"Invalid val logits shape/values for fold {f}.")
        m = compute_classification_metrics(z, y, num_labels=num_labels)
        raw_acc = float(np.mean(np.argmax(z, axis=1) == y))
        raw_nll = _raw_nll(z, y)
        raw_ece = compute_ece_equal_width(softmax_fp64(z, 1.0), y, n_bins=15)
        single_rows.append(
            {
                "fold": f,
                "accuracy": raw_acc,
                "raw_nll": raw_nll,
                "raw_ece_15": raw_ece,
                "macro_f1": m["macro_f1"],
                "top3_accuracy": m["top3_accuracy"],
            }
        )
    single_rows.sort(key=lambda r: (-r["accuracy"], r["raw_nll"], r["fold"]))
    best_fold = int(single_rows[0]["fold"])
    best_z = np.asarray(fold_val_logits[best_fold], dtype=np.float64)
    best_acc = float(single_rows[0]["accuracy"])
    best_ece = float(single_rows[0]["raw_ece_15"])

    # Greedy soup search (strictly improves running Top-1 accuracy).
    greedy_trace: list[dict[str, Any]] = []
    chosen_greedy_members: list[int] = [best_fold]
    greedy_z: np.ndarray | None = None
    if greedy_score_fn is not None:
        cur_z, cur_info = greedy_score_fn(tuple(chosen_greedy_members))
        cur_acc = float(np.mean(np.argmax(cur_z, axis=1) == y))
        greedy_trace.append(
            {
                "members": list(chosen_greedy_members),
                "accuracy": cur_acc,
                "accepted": True,
                **cur_info,
            }
        )
        for row in single_rows[1:]:
            cand_fold = int(row["fold"])
            trial = [*chosen_greedy_members, cand_fold]
            trial_z, trial_info = greedy_score_fn(tuple(trial))
            trial_acc = float(np.mean(np.argmax(trial_z, axis=1) == y))
            accepted = trial_acc > cur_acc
            greedy_trace.append(
                {"members": trial, "accuracy": trial_acc, "accepted": accepted, **trial_info}
            )
            if accepted:
                chosen_greedy_members = trial
                cur_z = trial_z
                cur_acc = trial_acc
        greedy_z = np.asarray(cur_z, dtype=np.float64)
    elif greedy_logits is not None:
        greedy_z = np.asarray(greedy_logits, dtype=np.float64)
        chosen_greedy_members = list(greedy_members) if greedy_members is not None else [best_fold]

    elig_map = soup_calibration_eligible or {}
    reason_map = soup_calibration_reasons or {}

    candidates: dict[str, dict[str, Any]] = {
        "best_single": {
            "name": "best_single",
            "members": [best_fold],
            "accuracy": best_acc,
            "raw_nll": float(single_rows[0]["raw_nll"]),
            "raw_ece_15": best_ece,
            "macro_f1": float(single_rows[0]["macro_f1"]),
            "calibration_eligible": True,
            "calibration_eligibility_reason": "protocol_pooled_oof_single_proxy",
            "statistically_qualifies": False,
            "vs_best_single": None,
        }
    }

    qualifying: list[tuple[str, dict[str, Any]]] = []
    for cname, cz, members in (
        ("uniform_soup", uniform_logits, [0, 1, 2, 3, 4]),
        ("greedy_soup", greedy_z, chosen_greedy_members),
    ):
        if cz is None:
            candidates[cname] = {
                "name": cname,
                "members": members,
                "status": "not_run",
                "calibration_eligible": False,
                "statistically_qualifies": False,
            }
            continue
        cz_arr = np.asarray(cz, dtype=np.float64)
        if cz_arr.shape != (len(y), num_labels) or not np.all(np.isfinite(cz_arr)):
            raise OOFIntegrityError(f"Invalid val logits shape/values for {cname}.")
        comp = _paired_acc_bootstrap(best_z, cz_arr, y, n_resamples=n_resamples, seed=seed)
        c_acc = float(np.mean(np.argmax(cz_arr, axis=1) == y))
        c_nll = _raw_nll(cz_arr, y)
        c_ece = comp["raw_ece_cand"]
        c_m = compute_classification_metrics(cz_arr, y, num_labels=num_labels)
        is_same_as_single = cname == "greedy_soup" and members == [best_fold]
        qualifies = (
            (not is_same_as_single) and (comp["accuracy_ci_95_low"] > 0.0) and (c_ece <= best_ece)
        )
        cal_elig = bool(elig_map.get(cname, False))
        cal_reason = str(reason_map.get(cname, "nested_cross_fit_unavailable"))
        row_obj = {
            "name": cname,
            "members": members,
            "equals_best_single": is_same_as_single,
            "accuracy": c_acc,
            "raw_nll": c_nll,
            "raw_ece_15": c_ece,
            "macro_f1": c_m["macro_f1"],
            "vs_best_single": comp,
            "statistically_qualifies": qualifies,
            "calibration_eligible": cal_elig,
            "calibration_eligibility_reason": cal_reason,
        }
        candidates[cname] = row_obj
        if qualifies:
            qualifying.append((cname, row_obj))

    # Selection tie-break: higher accuracy, lower ECE, then prefer uniform_soup.
    if qualifying:
        qualifying.sort(
            key=lambda kv: (
                -kv[1]["accuracy"],
                kv[1]["raw_ece_15"],
                0 if kv[0] == "uniform_soup" else 1,
            )
        )
        stat_winner = qualifying[0][0]
        if qualifying[0][1]["calibration_eligible"]:
            selected = stat_winner
            reason = "soup_cleared_bootstrap_and_ece_gates_with_eligible_calibration"
        else:
            selected = "best_single"
            reason = f"fallback_to_single_d4_d20:{stat_winner}_lacks_eligible_nested_oof"
    else:
        stat_winner = "best_single"
        selected = "best_single"
        reason = "no_soup_cleared_paired_ci_and_ece_gates"

    return {
        "primary_metric": "accuracy_top1",
        "single_fold_ranking": single_rows,
        "best_fold": best_fold,
        "greedy_trace": greedy_trace,
        "candidates": candidates,
        "statistical_winner": stat_winner,
        "selected_candidate": selected,
        "selection_reason": reason,
        "bootstrap_resamples": n_resamples,
        "bootstrap_seed": seed,
        "selection_split": "val",
        "note": "Model choice on val is descriptive; nominal CIs do not adjust for multi-candidate search.",
    }


def _cmd_dry_run(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    cfg = load_training_config(args.config)
    if args.selected_ls is not None:
        from ml.src.aggregate_runs import derive_effective_config

        cfg, _ = derive_effective_config(cfg, selected_ls=args.selected_ls)
    paths = cfg.raw["paths"]
    _id2label, _itq, loader = load_verified_contracts_and_loader(
        repo_root=root,
        label_map_path=root / paths["label_map"],
        queue_map_path=root / paths["queue_map"],
        splits_manifest_path=root / paths["splits_manifest"],
        splits_contract_path=root / paths["splits_contract"],
        splits_schema_path=root / paths["splits_schema"],
        id_prefix=str(cfg.raw["dataset"]["id_prefix"]),
    )
    keys = [
        {
            "fold": f,
            "run_key": f"train_{make_run_key(cfg, fold=f, split_manifest_sha256=loader.split_manifest_sha256)}",
            "n_fit": len(loader.get_fold_ids(f)[0]),
            "n_holdout": len(loader.get_fold_ids(f)[1]),
        }
        for f in range(5)
    ]
    print(
        f"OOF_DRY_RUN OK | rung={cfg.rung} | name={cfg.name} | ls={cfg.label_smoothing} | "
        f"config_hash={cfg.config_hash} | split_sha={loader.split_manifest_sha256} | "
        f"folds={len(keys)} | total_holdout={sum(k['n_holdout'] for k in keys)}"
    )
    for k in keys:
        print(
            f"  fold={k['fold']} run_key={k['run_key']} fit={k['n_fit']} holdout={k['n_holdout']}"
        )
    return 0


def _cmd_verify_oof(args: argparse.Namespace) -> int:
    oof_dir = args.oof_dir.resolve()
    prov = load_json(oof_dir / "oof_provenance.json")
    npz_path = oof_dir / "oof_logits.npz"
    actual_sha = sha256_file(npz_path)
    if prov.get("oof_npz_sha256") != actual_sha:
        raise OOFIntegrityError("OOF NPZ SHA-256 mismatch against oof_provenance.json.")
    with np.load(npz_path, allow_pickle=False) as data:
        logits = np.asarray(data["logits"], dtype=np.float32)
        labels = np.asarray(data["labels"], dtype=np.int64)
        ids = data["ids"].tolist()
        folds = data["folds"].tolist()
    if logits.shape != (prov["n_rows"], prov["num_labels"]) or not np.all(np.isfinite(logits)):
        raise OOFIntegrityError("Corrupt or non-finite OOF logits.")
    if len(ids) != len(set(ids)) or sha256_json(ids) != prov["ids_sha256"]:
        raise OOFIntegrityError("OOF IDs mismatch provenance digest.")
    if sha256_json(labels.tolist()) != prov["labels_sha256"]:
        raise OOFIntegrityError("OOF labels mismatch provenance digest.")
    print(
        f"OOF_VERIFY OK | recipe={prov['recipe_name']} | n={len(ids)} | folds={len(set(folds))} | "
        f"sha256={actual_sha}"
    )
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    doc = load_json(args.manifest)
    print(
        f"SOUP_REPLAY OK | selected={doc['selected_candidate']} | "
        f"stat_winner={doc['statistical_winner']} | reason={doc['selection_reason']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Leak-free OOF assembly and soup selection CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dry = sub.add_parser("dry-run", help="Verify split hashes and print 5 fold run keys.")
    p_dry.add_argument("--config", type=Path, required=True)
    p_dry.add_argument("--selected-ls", type=float, choices=(0.0, 0.05), default=None)
    p_dry.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p_dry.set_defaults(func=_cmd_dry_run)

    p_ver = sub.add_parser("verify-oof", help="Verify assembled canonical OOF archive and sidecar.")
    p_ver.add_argument("--oof-dir", type=Path, required=True)
    p_ver.set_defaults(func=_cmd_verify_oof)

    p_rep = sub.add_parser("replay", help="Summarize a recorded soup selection JSON.")
    p_rep.add_argument("--manifest", type=Path, required=True)
    p_rep.set_defaults(func=_cmd_replay)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
