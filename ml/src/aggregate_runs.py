"""Reproducible multi-run aggregation, LS propagation, and evidence verification (Issue #3)."""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import platform
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from augmentation import build_augmentation_report
    from config import (
        TrainingConfig,
        compute_config_hash,
        load_training_config,
        validate_training_config,
    )
    from contracts_io import atomic_write_json, load_json, sha256_file
    from measurement import (
        check_measured_run,
        check_validation_archive,
        load_training_environment,
        validation_identity,
    )
    from train_reports import (
        build_training_log_report,
        compute_config_index_sha256,
        save_loss_curve_png,
        write_run_manifest,
    )
else:
    from .augmentation import build_augmentation_report
    from .config import (
        TrainingConfig,
        compute_config_hash,
        load_training_config,
        validate_training_config,
    )
    from .contracts_io import atomic_write_json, load_json, sha256_file
    from .measurement import (
        check_measured_run,
        check_validation_archive,
        load_training_environment,
        validation_identity,
    )
    from .train_reports import (
        build_training_log_report,
        compute_config_index_sha256,
        save_loss_curve_png,
        write_run_manifest,
    )


def derive_effective_config(
    base_cfg: TrainingConfig,
    *,
    selected_ls: float,
) -> tuple[TrainingConfig, dict[str, Any]]:
    """Derive a validated effective config when propagating selected LS to rungs 2-4."""
    if selected_ls not in (0.0, 0.05):
        raise ValueError(f"selected_ls must be 0.0 or 0.05 for rungs 2-4, got {selected_ls!r}.")
    if base_cfg.rung < 2:
        raise ValueError(f"LS propagation applies to rungs 2-4 only, got rung={base_cfg.rung}.")
    raw_eff = copy.deepcopy(base_cfg.raw)
    raw_eff["regularization"]["label_smoothing"] = float(selected_ls)
    validate_training_config(raw_eff)
    eff_cfg = TrainingConfig(
        raw=raw_eff,
        config_hash=compute_config_hash(raw_eff),
        config_path=base_cfg.config_path,
    )
    meta = {
        "base_name": base_cfg.name,
        "base_config_hash": base_cfg.config_hash,
        "effective_config_hash": eff_cfg.config_hash,
        "selected_label_smoothing": float(selected_ls),
        "changed": eff_cfg.config_hash != base_cfg.config_hash,
    }
    return eff_cfg, meta


def collect_sanitized_env_manifest(
    *, git_sha: str, source_digest: str | None = None
) -> dict[str, Any]:
    """Capture installed package versions without exposing environment variables or secrets."""
    packages = sorted(
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    )
    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_sha": git_sha,
        "source_digest_sha256": source_digest,
        "packages": packages,
        "env_vars_included": False,
    }


def verify_run_logits_archives(run_dir: Path, *, expected_epochs: int) -> list[dict[str, Any]]:
    """Verify every expected epoch's validation logits .npz archive and companion SHA-256."""
    logits_dir = run_dir / "val_logits"
    if not logits_dir.is_dir():
        raise FileNotFoundError(f"Missing val_logits directory: {logits_dir}")
    verified: list[dict[str, Any]] = []
    for epoch in range(1, expected_epochs + 1):
        npz_path = logits_dir / f"epoch_{epoch}_val_logits.npz"
        meta_path = npz_path.with_suffix(".meta.json")
        if not npz_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"Missing logits archive/meta for epoch {epoch} under {logits_dir}"
            )
        meta = load_json(meta_path)
        actual_sha = sha256_file(npz_path)
        if meta.get("sha256") != actual_sha:
            raise ValueError(
                f"Logits SHA-256 mismatch for {npz_path.name}: "
                f"expected={meta.get('sha256')}, actual={actual_sha}."
            )
        with np.load(npz_path, allow_pickle=False) as arc:
            logits = arc["logits"]
            labels = arc["labels"]
            ids = arc["ids"]
            if logits.ndim != 2 or logits.shape[0] != len(ids) or labels.shape != (len(ids),):
                raise ValueError(f"Invalid logits archive shapes in {npz_path.name}.")
            if not np.all(np.isfinite(logits)):
                raise ValueError(f"Non-finite logits in {npz_path.name}.")
        verified.append(
            {"epoch": epoch, "file": npz_path.name, "sha256": actual_sha, "n_rows": len(ids)}
        )
    return verified


def _validate_run_summary(
    summary: dict[str, Any],
    *,
    path: Path,
    expected_epochs: int,
    expected_split_sha: str,
    expected_train_sha: str,
    expected_seed: int,
    expected_git_sha: str,
    selected_ls: float | None,
    configs_by_hash: dict[str, TrainingConfig],
) -> None:
    if summary.get("smoke") is True or str(summary.get("run_key", "")).startswith("smoke_"):
        raise ValueError(f"Refusing smoke run in evidence aggregation: {path}")
    history = summary.get("history") or []
    if (
        int(summary.get("epochs_completed", -1)) != expected_epochs
        or len(history) != expected_epochs
    ):
        raise ValueError(
            f"Incomplete run {summary.get('run_key')!r}: expected {expected_epochs} epochs, "
            f"got {summary.get('epochs_completed')} / {len(history)} history rows."
        )
    if any(row.get("status") == "smoke" for row in history):
        raise ValueError(f"Smoke epoch entry found in {path}.")
    prov = summary.get("provenance_hashes") or {}
    checks = {
        "split_manifest_sha256": expected_split_sha,
        "train_parquet_sha256": expected_train_sha,
        "git_sha": expected_git_sha,
    }
    for key, exp in checks.items():
        if prov.get(key) != exp:
            raise ValueError(
                f"Incompatible {key} in {path}: expected={exp!r}, got={prov.get(key)!r}."
            )
    if int(summary.get("seed", -1)) != expected_seed:
        raise ValueError(
            f"Seed mismatch in {path}: expected={expected_seed}, got={summary.get('seed')}."
        )
    cfg_hash = str(summary.get("config_hash", ""))
    if selected_ls is not None and int(summary.get("rung", -1)) >= 2:
        matched_cfg = configs_by_hash.get(cfg_hash)
        if matched_cfg is None:
            raise ValueError(
                f"Run {summary.get('run_key')!r} rung {summary.get('rung')} has unrecognized "
                f"config_hash={cfg_hash!r}; cannot verify propagated selected_ls={selected_ls}."
            )
        if matched_cfg.label_smoothing != selected_ls:
            raise ValueError(
                f"Run {summary.get('run_key')!r} uses label_smoothing={matched_cfg.label_smoothing}, "
                f"expected propagated selected_ls={selected_ls}."
            )


def aggregate_ladder_runs(
    summary_paths: Sequence[Path],
    *,
    out_dir: Path,
    git_sha: str,
    configs_by_hash: dict[str, TrainingConfig] | None = None,
    expected_epochs: int = 3,
    expected_seed: int = 42,
    selected_ls: float | None = None,
    aug_report_source: dict[str, Any] | None = None,
    verify_logits: bool = True,
    plot_curves: bool = True,
    provenance: str = "measured",
    generated_at: str | None = None,
    schema_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate and aggregate per-run summaries into schema-valid reports and manifests."""
    if not summary_paths:
        raise ValueError("At least one summary.json path is required.")
    cfg_map = configs_by_hash or {}
    sdir = schema_dir or (Path(__file__).resolve().parents[2] / "contracts" / "schemas")
    summaries = [(p, load_json(p)) for p in sorted(summary_paths)]

    first_prov = summaries[0][1].get("provenance_hashes") or {}
    expected_split_sha = str(first_prov.get("split_manifest_sha256", ""))
    expected_train_sha = str(first_prov.get("train_parquet_sha256", ""))
    if not expected_split_sha or not expected_train_sha:
        raise ValueError(f"Missing provenance hashes in {summaries[0][0]}.")

    # Never infer authoritative split or class identity from the supplied run.
    environments = {}
    identity = validation_identity() if provenance == "measured" else None
    source_sha = first_prov.get("source_digest_sha256")
    label_hash = None
    if identity and (not verify_logits or not re.fullmatch("[0-9a-f]{64}", source_sha or "")):
        raise ValueError("Measured runs require logits and a source digest")
    seen_run_keys: set[str] = set()
    all_entries: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    config_pairs: list[tuple[str, str]] = []
    seen_cfg_pairs: set[tuple[str, str]] = set()
    logits_index: dict[str, list[dict[str, Any]]] = {}
    curve_paths: list[str] = []

    for path, summary in summaries:
        run_key = str(summary.get("run_key", ""))
        if not re.fullmatch("[A-Za-z0-9_-]+", run_key) or run_key in seen_run_keys:
            raise ValueError(f"Missing or duplicate run_key {run_key!r} at {path}.")
        seen_run_keys.add(run_key)
        _validate_run_summary(
            summary,
            path=path,
            expected_epochs=expected_epochs,
            expected_split_sha=expected_split_sha,
            expected_train_sha=expected_train_sha,
            expected_seed=expected_seed,
            expected_git_sha=git_sha,
            selected_ls=selected_ls,
            configs_by_hash=cfg_map,
        )
    for path, summary in summaries:
        run_key = summary["run_key"]
        if verify_logits:
            logits_index[run_key] = verify_run_logits_archives(
                path.parent, expected_epochs=expected_epochs
            )
        if identity:
            split_sha, val_hash, names = identity
            check_measured_run(
                summary,
                cfg_map.get(summary["config_hash"]),
                split_sha=split_sha,
                selected_ls=selected_ls,
                source_sha=source_sha,
            )
            environments[run_key] = load_training_environment(
                path.parent, summary["provenance_hashes"]
            )
            for epoch in range(1, expected_epochs + 1):
                archive = path.parent / "val_logits" / f"epoch_{epoch}_val_logits.npz"
                with np.load(archive, allow_pickle=False) as arc:
                    observed = check_validation_archive(
                        arc,
                        load_json(archive.with_suffix(".meta.json")),
                        summary,
                        epoch,
                        val_hash=val_hash,
                        names=names,
                    )
                if label_hash is not None and observed != label_hash:
                    raise ValueError("Validation targets differ between archives")
                label_hash = observed
        history = [
            {**entry, "status": "measured" if provenance == "measured" else "pending"}
            for entry in summary["history"]
        ]
        all_entries.extend(history)
        cfg_pair = (str(summary.get("name", run_key)), str(summary["config_hash"]))
        if cfg_pair not in seen_cfg_pairs:
            seen_cfg_pairs.add(cfg_pair)
            config_pairs.append(cfg_pair)
        run_rows.append(
            {
                "rung": int(summary["rung"]),
                "fold": summary.get("fold"),
                "config_hash": str(summary["config_hash"]),
                "seed": int(summary["seed"]),
                "gpu": str(summary["gpu"]),
                "status": "measured" if provenance == "measured" else "pending",
                "epochs_completed": int(summary["epochs_completed"]),
                "wall_time_s": float(summary["wall_time_s"]),
                "best_epoch": summary.get("best_epoch"),
                "best_val_loss": summary.get("best_val_loss"),
                "notes": f"run_key={run_key}",
            }
        )
        if plot_curves:
            try:
                png = save_loss_curve_png(
                    history,
                    out_dir / "curves" / f"{run_key}_loss.png",
                    title=f"Rung {summary['rung']} ({summary.get('name', run_key)}) — Fold {summary.get('fold')}",
                )
                curve_paths.append(str(png))
            except ImportError:
                if identity:
                    raise

    if identity:
        augmented = [(p, s) for p, s in summaries if s["rung"] == 4]
        if aug_report_source is not None and not augmented:
            raise ValueError("No measured Rung 4 for augmentation evidence")
        if augmented:
            if len(augmented) != 1:
                raise ValueError("Expected one Rung 4")
            path, run = augmented[0]
            stored = load_json(path.parent / "augmentation_source.json")
            if aug_report_source is not None and aug_report_source != stored:
                raise ValueError("Augmentation source mismatch")
            counts = {k: v for k, v in stored["summary"].items() if k != "example_candidates"}
            if (
                stored["config_sha256"] != run["config_hash"]
                or stored["run_key"] != run["run_key"]
                or stored["split_n"] != run["n_fit"]
                or counts.get("epoch") != 1
                or counts != run["aug_summaries"][0]
            ):
                raise ValueError("Unmatched Rung 4 augmentation evidence")
            aug_report_source = stored
    config_index_sha = compute_config_index_sha256(config_pairs)
    split_n = int(summaries[0][1].get("n_fit", 9003))
    training_log = build_training_log_report(
        entries=all_entries,
        runs=run_rows,
        git_sha=git_sha,
        config_sha256=config_index_sha,
        seed=expected_seed,
        split_n=split_n,
        provenance=provenance,
        generated_at=generated_at,
        schema_path=sdir / "training_log.schema.json",
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    aug_report_path: str | None = None
    if aug_report_source is not None:
        aug_report = build_augmentation_report(
            summary=aug_report_source["summary"],
            git_sha=git_sha,
            config_sha256=str(aug_report_source["config_sha256"]),
            seed=expected_seed,
            split_n=int(aug_report_source.get("split_n", split_n)),
            provenance=provenance,
            schema_path=sdir / "augmentation_report.schema.json",
            generated_at=generated_at,
        )
        if identity:
            aug_report["notes"] += (
                " Counts and examples cover epoch 1. See run summary for all epoch counts."
            )
        target_aug = out_dir / "augmentation_report.json"
        atomic_write_json(target_aug, aug_report)
        aug_report_path = str(target_aug)

    env_manifest = (
        {"training_environments": environments}
        if identity
        else collect_sanitized_env_manifest(
            git_sha=git_sha, source_digest=first_prov.get("source_digest_sha256")
        )
    )
    atomic_write_json(out_dir / "training_log.json", training_log)
    write_run_manifest(out_dir / "environment_manifest.json", env_manifest)
    atomic_write_json(out_dir / "logits_checksums.json", logits_index)
    return {
        "training_log_path": str(out_dir / "training_log.json"),
        "augmentation_report_path": aug_report_path,
        "environment_manifest_path": str(out_dir / "environment_manifest.json"),
        "logits_checksums_path": str(out_dir / "logits_checksums.json"),
        "curve_paths": curve_paths,
        "config_index_sha256": config_index_sha,
        "runs_count": len(run_rows),
        "entries_count": len(all_entries),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate verified IntentFit Issue #3 runs.")
    parser.add_argument("--summaries", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--git-sha", type=str, required=True)
    parser.add_argument("--configs", type=Path, nargs="*", default=[])
    parser.add_argument("--selected-ls", type=float, default=None)
    parser.add_argument("--aug-source-json", type=Path, default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--provenance",
        type=str,
        default="measured",
        choices=("measured", "illustrative", "projected"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg_map: dict[str, TrainingConfig] = {}
    for cp in args.configs:
        c = load_training_config(cp)
        cfg_map[c.config_hash] = c
        if c.rung >= 2 and args.selected_ls is not None and c.label_smoothing != args.selected_ls:
            eff, _meta = derive_effective_config(c, selected_ls=args.selected_ls)
            cfg_map[eff.config_hash] = eff
    aug_src = load_json(args.aug_source_json) if args.aug_source_json else None
    result = aggregate_ladder_runs(
        args.summaries,
        out_dir=args.out_dir,
        git_sha=args.git_sha,
        configs_by_hash=cfg_map,
        selected_ls=args.selected_ls,
        aug_report_source=aug_src,
        plot_curves=not args.no_plots,
        provenance=args.provenance,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
