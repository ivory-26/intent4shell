"""Reproducible CPU-only CLI for the Issue #3 LS x synthetic OOS-AUROC dev diagnostic.

Scores ONLY the three full Rung 1 checkpoints (LS 0.00, 0.05, 0.10) on the frozen
1,000-row validation split and the 110-row synthetic ``probe_calib`` partition.
``probe_eval`` and the official BANKING77 ``test`` split are never tokenized, scored,
exported, or printed.

Use only local checkpoints from a trusted training job. The manifest is a
JSON object with a "runs" list containing one entry per full Rung 1 variant.
Each entry needs run_dir (absolute or relative to the current working directory),
run_key, config_hash, best_epoch (integer) and expected_checkpoint_sha256.
Use the run's summary.json for identity and the independently saved training
job manifest for the checkpoint hash. A sidecar alone cannot establish trust.
Each directory must hold summary.json, checkpoint_best.pt and its .sha256.json
sidecar. For this measured diagnostic use the frozen probe and split IDs below.

Example (from repo root, after regenerating artifacts/splits.json):
    python ml/src/score_oos_probe.py \\
        --runs-manifest artifacts/reports/r1_runs.json \\
        --configs ml/configs/rung1_ls0.yaml ml/configs/rung1_llrd_ls.yaml ml/configs/rung1_ls10.yaml \\
        --probe-csv ml/probes/oos_probe.csv \\
        --expected-probe-sha256 24405fccd01b6b977f658c56d6d7576f2f156076689240d01d003753867ea7b1 \\
        --expected-calib-ids-sha256 4885ea02ea629622903e76cb2158b76c692e2dee6e7dc21a59d8dc7a2b8900e6 \\
        --out artifacts/reports/ls_oos_dev_diagnostic.json

Note: ``ml/configs/rung2_rdrop.yaml`` retains its historical ``"default LS 0.05 pending CP3"``
description to preserve the measured ``config_hash``. The measured LS decision is ``0.05``;
downstream measured Rungs 2-4 always require explicit ``--selected-ls 0.05``.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from checkpointing import load_verified_checkpoint, verify_checkpoint_checksum
    from config import TrainingConfig, load_training_config
    from contracts_io import (
        EXPECTED_NUM_LABELS,
        atomic_write_json,
        load_json,
        sha256_file,
        sha256_json,
    )
    from eval_metrics import compute_oos_auroc, select_label_smoothing_from_auroc
    from measurement import check_measured_run
    from oos_probe import (
        check_probe_train_overlap,
        load_oos_probe,
        probe_file_sha256,
        split_oos_probe,
    )
    from train_data import (
        PINNED_TRAIN_SHA,
        TextExample,
        load_train_index,
        load_verified_contracts_and_loader,
        make_id_reader,
    )
    from train_engine import tokenize_examples, verify_label_order
    from train_fold import make_run_key
else:
    from .checkpointing import load_verified_checkpoint, verify_checkpoint_checksum
    from .config import TrainingConfig, load_training_config
    from .contracts_io import (
        EXPECTED_NUM_LABELS,
        atomic_write_json,
        load_json,
        sha256_file,
        sha256_json,
    )
    from .eval_metrics import compute_oos_auroc, select_label_smoothing_from_auroc
    from .measurement import check_measured_run
    from .oos_probe import (
        check_probe_train_overlap,
        load_oos_probe,
        probe_file_sha256,
        split_oos_probe,
    )
    from .train_data import (
        PINNED_TRAIN_SHA,
        TextExample,
        load_train_index,
        load_verified_contracts_and_loader,
        make_id_reader,
    )
    from .train_engine import tokenize_examples, verify_label_order
    from .train_fold import make_run_key

REQUIRED_LS_VALUES: tuple[float, ...] = (0.0, 0.05, 0.10)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _source_digest(src_dir: Path) -> str:
    return sha256_json({p.name: sha256_file(p) for p in sorted(src_dir.glob("*.py"))})


def _detect_git_sha(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        if re.fullmatch(r"[0-9a-f]{40}", out):
            return out
    except (OSError, subprocess.CalledProcessError):
        pass
    return "0" * 40


def _ensure_safe_local_path(path: Path, *, root: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing {label}: {resolved}")
    return resolved


def _check_output_path(out_path: Path, *, protected_paths: Sequence[Path], root: Path) -> Path:
    resolved = out_path.resolve()
    for base in (root / "contracts", root / "ml", root / ".git"):
        if resolved.is_relative_to(base.resolve()):
            raise ValueError(f"Refusing to write output inside protected directory: {base}")
    for inp in protected_paths:
        if resolved == inp.resolve():
            raise ValueError(f"Output path collides with input file: {inp}")
    if resolved.exists():
        raise FileExistsError(f"Refusing to overwrite existing evidence file: {resolved}")
    return resolved


def validate_rung1_manifest_and_configs(
    manifest_entries: Sequence[dict[str, Any]],
    configs: Sequence[TrainingConfig],
    *,
    expected_split_sha: str,
    expected_train_sha: str = PINNED_TRAIN_SHA,
    expected_seed: int = 42,
) -> list[dict[str, Any]]:
    """Validate exactly the three full Rung 1 LS variants (0.00, 0.05, 0.10) and provenance."""
    if len(manifest_entries) != 3 or len(configs) != 3:
        raise ValueError(
            "Exactly three Rung 1 runs and configs (LS 0.00, 0.05, 0.10) are required."
        )
    cfgs_by_hash: dict[str, TrainingConfig] = {}
    for cfg in configs:
        if cfg.rung != 1:
            raise ValueError(f"Expected rung=1 config, got rung={cfg.rung} ({cfg.name}).")
        if cfg.config_hash in cfgs_by_hash:
            raise ValueError(f"Duplicate config hash supplied: {cfg.config_hash}")
        cfgs_by_hash[cfg.config_hash] = cfg

    seen_ls: set[float] = set()
    seen_keys: set[str] = set()
    checkpoint_hashes: set[str] = set()
    ref_git: str | None = None
    ref_src: str | None = None
    validated: list[dict[str, Any]] = []

    for entry in manifest_entries:
        run_dir = Path(str(entry["run_dir"])).resolve()
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing summary.json in {run_dir}")
        summary = load_json(summary_path)
        run_key = str(summary.get("run_key", ""))
        if not run_key or run_key != entry.get("run_key") or run_key in seen_keys:
            raise ValueError(f"Missing, mismatched, or duplicate run_key: {run_key!r}")
        seen_keys.add(run_key)
        if summary.get("smoke") is not False or summary.get("fold") is not None:
            raise ValueError(f"Run {run_key} must be a full non-smoke training run.")
        if int(summary.get("rung", -1)) != 1 or int(summary.get("seed", -1)) != expected_seed:
            raise ValueError(f"Run {run_key} must be rung=1 with seed={expected_seed}.")
        cfg_hash = str(summary.get("config_hash", ""))
        cfg = cfgs_by_hash.get(cfg_hash)
        if cfg is None or entry.get("config_hash") != cfg_hash:
            raise ValueError(f"Config hash mismatch or missing config for {run_key}.")
        ls_val = float(cfg.label_smoothing)
        if ls_val not in REQUIRED_LS_VALUES or ls_val in seen_ls:
            raise ValueError(f"Invalid or duplicate Rung 1 label_smoothing={ls_val!r} ({run_key}).")
        seen_ls.add(ls_val)

        prov = summary.get("provenance_hashes") or {}
        if prov.get("split_manifest_sha256") != expected_split_sha:
            raise ValueError(f"Split manifest hash mismatch for {run_key}.")
        if prov.get("train_parquet_sha256") != expected_train_sha:
            raise ValueError(f"Train parquet hash mismatch for {run_key}.")
        git_sha = str(prov.get("git_sha", ""))
        src_sha = str(prov.get("source_digest_sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", git_sha) or not _HEX64.fullmatch(src_sha):
            raise ValueError(f"Invalid git_sha or source_digest_sha256 in {run_key}.")
        if ref_git is None:
            ref_git, ref_src = git_sha, src_sha
        elif git_sha != ref_git or src_sha != ref_src:
            raise ValueError(f"Training provenance differs across Rung 1 runs at {run_key}.")

        trusted_ckpt_sha = str(entry.get("expected_checkpoint_sha256", ""))
        if not _HEX64.fullmatch(trusted_ckpt_sha):
            raise ValueError(f"Missing or invalid expected_checkpoint_sha256 for {run_key}.")
        if trusted_ckpt_sha in checkpoint_hashes:
            raise ValueError("Duplicate checkpoint digest across Rung 1 variants.")
        checkpoint_hashes.add(trusted_ckpt_sha)

        # Bind the public LS identity to the provenance passed to the checkpoint loader.
        key = make_run_key(cfg, fold=None, split_manifest_sha256=expected_split_sha)
        if run_key != f"train_{key}" or summary.get("name") != cfg.name:
            raise ValueError(f"Run identity mismatch for {run_key}.")
        if summary.get("epochs_completed") != cfg.epochs or not summary.get("history"):
            raise ValueError(f"Incomplete Rung 1 history for {run_key}.")
        check_measured_run(
            summary, cfg, split_sha=expected_split_sha, selected_ls=None, source_sha=src_sha
        )
        best_epoch = summary.get("best_epoch")
        if (
            type(best_epoch) is not int
            or type(entry.get("best_epoch")) is not int
            or not 1 <= best_epoch <= cfg.epochs
            or best_epoch != entry["best_epoch"]
        ):
            raise ValueError(f"Best epoch mismatch for {run_key}: summary={best_epoch}.")

        losses = [row.get("val_loss") for row in summary["history"]]
        if (
            not all(type(v) in (int, float) and np.isfinite(v) for v in losses)
            or losses[best_epoch - 1] != min(losses)
            or summary.get("best_val_loss") != losses[best_epoch - 1]
        ):
            raise ValueError(f"Best epoch disagrees with validation NLL for {run_key}.")

        validated.append(
            {
                "run_key": run_key,
                "run_dir": run_dir,
                "name": cfg.name,
                "label_smoothing": ls_val,
                "config_hash": cfg_hash,
                "best_epoch": best_epoch,
                "ckpt_path": run_dir / "checkpoint_best.pt",
                "expected_checkpoint_sha256": trusted_ckpt_sha,
                "provenance_hashes": prov,
                "cfg": cfg,
            }
        )

    if seen_ls != set(REQUIRED_LS_VALUES):
        raise ValueError(f"Expected LS set {sorted(REQUIRED_LS_VALUES)}, got {sorted(seen_ls)}.")
    return sorted(validated, key=lambda r: r["label_smoothing"])


def validate_and_split_probe_calib(
    probe_csv: Path,
    *,
    expected_probe_sha256: str,
    expected_calib_ids_sha256: str,
    seed: int = 42,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Verify frozen probe CSV hash, split deterministically, and return probe_calib ONLY."""
    actual_csv_sha = probe_file_sha256(probe_csv)
    if actual_csv_sha != expected_probe_sha256:
        raise ValueError(
            f"OOS probe CSV SHA-256 mismatch: expected={expected_probe_sha256}, actual={actual_csv_sha}."
        )
    rows = load_oos_probe(probe_csv)
    calib_rows, _eval_rows_unused, split_meta = split_oos_probe(rows, seed=seed, calib_fraction=0.5)
    if split_meta["calib_ids_sha256"] != expected_calib_ids_sha256:
        raise ValueError(
            f"probe_calib ID hash mismatch: expected={expected_calib_ids_sha256}, "
            f"actual={split_meta['calib_ids_sha256']}."
        )
    meta = {
        "probe_csv_sha256": actual_csv_sha,
        "probe_seed": seed,
        "probe_calib_count": len(calib_rows),
        "probe_calib_ids_sha256": split_meta["calib_ids_sha256"],
        "probe_eval_scored": False,
        "probe_eval_tokenized": False,
    }
    return calib_rows, meta


def score_models_and_decide_ls(
    runs: Sequence[dict[str, Any]],
    *,
    val_examples: Sequence[TextExample],
    calib_rows: Sequence[dict[str, str]],
    id2label: dict[str, str],
    scorer_fn: Callable[
        [dict[str, Any], Sequence[TextExample], Sequence[dict[str, str]]], dict[str, np.ndarray]
    ],
    split_manifest_sha256: str,
    probe_meta: dict[str, Any],
    scorer_git_sha: str,
    scorer_source_digest: str,
) -> dict[str, Any]:
    """Score one model at a time on val + probe_calib only and apply locked LS selection rule."""
    expected_names = [id2label[str(i)] for i in range(EXPECTED_NUM_LABELS)]
    near_mask = np.array([r["subtype"].startswith("near_") for r in calib_rows], dtype=bool)
    far_mask = np.array([r["subtype"].startswith("far_") for r in calib_rows], dtype=bool)
    if not (np.all(near_mask | far_mask) and near_mask.any() and far_mask.any()):
        raise ValueError("probe_calib must contain only near_ and far_ subtypes (both non-empty).")

    auroc_by_ls: dict[float, float] = {}
    model_results: dict[str, Any] = {}
    val_ids_hash = sha256_json([ex.id for ex in val_examples])
    val_labels_ref = np.array([ex.label for ex in val_examples], dtype=np.int64)

    for run in runs:
        scored = scorer_fn(run, val_examples, calib_rows)
        val_logits = np.asarray(scored["val_logits"], dtype=np.float64)
        calib_logits = np.asarray(scored["calib_logits"], dtype=np.float64)
        if scored.get("label_names") is not None and list(scored["label_names"]) != expected_names:
            raise ValueError(f"Label order mismatch for {run['run_key']}.")
        if val_logits.shape != (len(val_examples), EXPECTED_NUM_LABELS):
            raise ValueError(f"Invalid val_logits shape for {run['run_key']}: {val_logits.shape}")
        if calib_logits.shape != (len(calib_rows), EXPECTED_NUM_LABELS):
            raise ValueError(
                f"Invalid calib_logits shape for {run['run_key']}: {calib_logits.shape}"
            )
        if not (np.all(np.isfinite(val_logits)) and np.all(np.isfinite(calib_logits))):
            raise ValueError(f"Non-finite logits encountered for {run['run_key']}.")

        overall = compute_oos_auroc(val_logits, calib_logits)
        near = compute_oos_auroc(val_logits, calib_logits[near_mask])
        far = compute_oos_auroc(val_logits, calib_logits[far_mask])
        val_acc = float(np.mean(val_logits.argmax(axis=1) == val_labels_ref))
        ls_val = float(run["label_smoothing"])
        auroc_by_ls[ls_val] = float(overall["auroc"])
        model_results[run["name"]] = {
            "run_key": run["run_key"],
            "label_smoothing": ls_val,
            "config_hash": run["config_hash"],
            "best_epoch": run["best_epoch"],
            "checkpoint_sha256": run["expected_checkpoint_sha256"],
            "val_acc": round(val_acc, 6),
            "overall": overall,
            "near_oos": near,
            "far_oos": far,
        }

    decision = select_label_smoothing_from_auroc(auroc_by_ls, max_drop=0.01)
    first_prov = runs[0]["provenance_hashes"]
    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "diagnostic": "ls_x_synthetic_oos_auroc_dev",
        "label_note": "Synthetic development diagnostic only; not final OOS performance.",
        "energy_temperature": 1.0,
        "calibration_fitted": False,
        "thresholds_fitted": False,
        "test_accessed": False,
        "probe_eval_scored": False,
        "split_manifest_sha256": split_manifest_sha256,
        "val_count": len(val_examples),
        "val_ids_sha256": val_ids_hash,
        "probe": probe_meta,
        "training_provenance": {
            "git_sha": first_prov["git_sha"],
            "source_digest_sha256": first_prov["source_digest_sha256"],
            "train_parquet_sha256": first_prov["train_parquet_sha256"],
        },
        "scorer_provenance": {
            "git_sha": scorer_git_sha,
            "source_digest_sha256": scorer_source_digest,
            "device": "cpu",
            "dtype": "fp32",
        },
        "models": model_results,
        "decision": decision,
    }


def _load_and_score_cpu_checkpoint(
    run: dict[str, Any],
    *,
    val_examples: Sequence[TextExample],
    calib_rows: Sequence[dict[str, str]],
    id2label: dict[str, str],
    cache_dir: Path,
) -> dict[str, Any]:
    """Verify independent hash + sidecar BEFORE deserialization, then score CPU FP32."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ckpt_path: Path = run["ckpt_path"]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    actual_sha = sha256_file(ckpt_path)
    if actual_sha != run["expected_checkpoint_sha256"]:
        raise ValueError(
            f"Trusted manifest SHA-256 mismatch for {ckpt_path.name} before deserialization."
        )
    verify_checkpoint_checksum(ckpt_path)
    payload = load_verified_checkpoint(ckpt_path, expected_hashes=run["provenance_hashes"])
    if payload.get("epoch") != run["best_epoch"] or payload.get("best_epoch") != run["best_epoch"]:
        raise ValueError(
            f"Checkpoint epoch mismatch for {run['run_key']}: "
            f"got={payload.get('epoch')}, expected={run['best_epoch']}."
        )

    cfg: TrainingConfig = run["cfg"]
    tok_cfg = cfg.raw["tokenizer"]
    mdl_cfg = cfg.raw["model"]
    max_len = int(tok_cfg["max_length"])
    tokenizer = AutoTokenizer.from_pretrained(
        str(tok_cfg["id"]), revision=str(tok_cfg["revision"]), cache_dir=str(cache_dir)
    )
    pad_id = int(tokenizer.pad_token_id or 0)
    label2id = {v: int(k) for k, v in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        str(mdl_cfg["id"]),
        revision=str(mdl_cfg["revision"]),
        num_labels=EXPECTED_NUM_LABELS,
        id2label={int(k): v for k, v in id2label.items()},
        label2id=label2id,
        cache_dir=str(cache_dir),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(torch.device("cpu"))
    model.float()
    model.eval()

    calib_examples = [TextExample(id=r["id"], text=r["text"], label=0) for r in calib_rows]

    def _infer(net: Any, examples: Sequence[TextExample]) -> np.ndarray:
        encoded = tokenize_examples(examples, tokenizer, max_length=max_len)
        batches: list[np.ndarray] = []
        bs = int(cfg.batch_size)
        with torch.inference_mode():
            for st in range(0, len(encoded), bs):
                chunk = encoded[st : st + bs]
                ml = max(len(x["input_ids"]) for x in chunk)
                ids_t = torch.full((len(chunk), ml), pad_id, dtype=torch.long)
                mask_t = torch.zeros((len(chunk), ml), dtype=torch.long)
                for i, item in enumerate(chunk):
                    ln = len(item["input_ids"])
                    ids_t[i, :ln] = torch.tensor(item["input_ids"], dtype=torch.long)
                    mask_t[i, :ln] = torch.tensor(item["attention_mask"], dtype=torch.long)
                logits = net(input_ids=ids_t, attention_mask=mask_t).logits
                batches.append(logits.float().cpu().numpy())
        return np.concatenate(batches, axis=0).astype(np.float32)

    val_logits = _infer(model, val_examples)
    calib_logits = _infer(model, calib_examples)
    label_names = [model.config.id2label[i] for i in range(EXPECTED_NUM_LABELS)]
    del model, payload
    return {"val_logits": val_logits, "calib_logits": calib_logits, "label_names": label_names}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = _repo_root()
    p = argparse.ArgumentParser(
        description="Score the three Rung 1 checkpoints on val + synthetic probe_calib (CPU FP32)."
    )
    p.add_argument(
        "--runs-manifest", type=Path, required=True, help="JSON list of 3 Rung 1 entries."
    )
    p.add_argument("--configs", type=Path, nargs=3, required=True, help="3 Rung 1 YAML configs.")
    p.add_argument("--probe-csv", type=Path, required=True, help="Frozen OOS probe CSV path.")
    p.add_argument("--expected-probe-sha256", type=str, required=True)
    p.add_argument("--expected-calib-ids-sha256", type=str, required=True)
    p.add_argument("--out", type=Path, required=True, help="New ignored JSON output path.")
    p.add_argument("--cache-dir", type=Path, default=root / "ml" / ".cache")
    p.add_argument("--root", type=Path, default=root)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    root = args.root.resolve()
    manifest_path = _ensure_safe_local_path(args.runs_manifest, root=root, label="runs manifest")
    probe_csv = _ensure_safe_local_path(args.probe_csv, root=root, label="probe CSV")
    out_path = _check_output_path(
        args.out, protected_paths=[manifest_path, probe_csv, *args.configs], root=root
    )

    configs = [load_training_config(p) for p in args.configs]
    paths = configs[0].raw["paths"]
    id2label, _itq, loader = load_verified_contracts_and_loader(
        repo_root=root,
        label_map_path=root / paths["label_map"],
        queue_map_path=root / paths["queue_map"],
        splits_manifest_path=root / paths["splits_manifest"],
        splits_contract_path=root / paths["splits_contract"],
        splits_schema_path=root / paths["splits_schema"],
        id_prefix=str(configs[0].raw["dataset"]["id_prefix"]),
    )
    verify_label_order(id2label)
    manifest_raw = load_json(manifest_path)
    entries = manifest_raw["runs"] if isinstance(manifest_raw, dict) else manifest_raw
    runs = validate_rung1_manifest_and_configs(
        entries, configs, expected_split_sha=loader.split_manifest_sha256
    )
    calib_rows, probe_meta = validate_and_split_probe_calib(
        probe_csv,
        expected_probe_sha256=args.expected_probe_sha256,
        expected_calib_ids_sha256=args.expected_calib_ids_sha256,
    )

    ds_cfg = configs[0].raw["dataset"]
    index, _train_sha = load_train_index(
        dataset_id=str(ds_cfg["id"]),
        revision=str(ds_cfg["revision"]),
        train_file=str(ds_cfg["train_file"]),
        cache_dir=args.cache_dir,
        id_prefix=str(ds_cfg["id_prefix"]),
    )
    # Compare development rows to all pinned training-source rows, including validation.
    probe_meta["train_overlap"] = check_probe_train_overlap(
        calib_rows, [row.text for row in index.values()], list(index)
    )
    reader = make_id_reader(index, id_prefix=str(ds_cfg["id_prefix"]))
    val_examples = [
        TextExample(id=r["id"], text=r["text"], label=int(r["label"]))
        for r in loader.load_examples("epoch_choice", reader)
    ]

    report = score_models_and_decide_ls(
        runs,
        val_examples=val_examples,
        calib_rows=calib_rows,
        id2label=id2label,
        scorer_fn=lambda run, vex, crows: _load_and_score_cpu_checkpoint(
            run, val_examples=vex, calib_rows=crows, id2label=id2label, cache_dir=args.cache_dir
        ),
        split_manifest_sha256=loader.split_manifest_sha256,
        probe_meta=probe_meta,
        scorer_git_sha=_detect_git_sha(root),
        scorer_source_digest=_source_digest(Path(__file__).resolve().parent),
    )
    atomic_write_json(out_path, report)
    print(
        f"OOS_SCORE_OK | selected_ls={report['decision']['selected_label_smoothing']} | out={out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
