"""CLI entrypoint for training one IntentFit DistilBERT ladder rung or fold (Issue #3).

Supports:
    python ml/src/train_fold.py --config ml/configs/rung0_vanilla.yaml --dry-run
    python ml/src/train_fold.py --config ml/configs/rung0_vanilla.yaml --smoke
    python ml/src/train_fold.py --config ml/configs/rung0_vanilla.yaml
    python ml/src/train_fold.py --config ml/configs/rung1_llrd_ls.yaml --fold 0 --resume
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from augmentation import augment_fit_examples
    from config import TrainingConfig, load_training_config
    from contracts_io import EXPECTED_NUM_LABELS, sha256_file, sha256_json
    from train_data import (
        compute_inverse_sqrt_class_weights,
        load_fit_and_val_examples,
        load_train_index,
        load_verified_contracts_and_loader,
    )
    from train_engine import (
        evaluate_model,
        run_training_loop,
        seed_everything,
        tokenize_examples,
        verify_label_order,
    )
else:
    from .augmentation import augment_fit_examples
    from .config import TrainingConfig, load_training_config
    from .contracts_io import EXPECTED_NUM_LABELS, sha256_file, sha256_json
    from .train_data import (
        compute_inverse_sqrt_class_weights,
        load_fit_and_val_examples,
        load_train_index,
        load_verified_contracts_and_loader,
    )
    from .train_engine import (
        evaluate_model,
        run_training_loop,
        seed_everything,
        tokenize_examples,
        verify_label_order,
    )

__all__ = [
    "evaluate_model",
    "main",
    "make_run_key",
    "run_training_loop",
    "seed_everything",
    "tokenize_examples",
    "verify_label_order",
]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(path_str: str, root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else root / p


def _source_digest(src_dir: Path) -> str:
    entries = {p.name: sha256_file(p) for p in sorted(src_dir.glob("*.py"))}
    return sha256_json(entries)


def _detect_git_sha(root: Path, provided: str | None = None) -> str:
    if provided is not None:
        if len(provided) != 40 or not all(ch in "0123456789abcdef" for ch in provided):
            raise ValueError(f"--git-sha must be 40-char lowercase hex, got {provided!r}.")
        return provided
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        if len(out) == 40 and all(ch in "0123456789abcdef" for ch in out):
            return out
    except (OSError, subprocess.CalledProcessError):
        pass
    return "0" * 40


def make_run_key(cfg: TrainingConfig, *, fold: int | None, split_manifest_sha256: str) -> str:
    """Build a deterministic run identifier independent of session or account."""
    fold_tag = "full" if fold is None else f"fold{fold}"
    payload = {
        "rung": cfg.rung,
        "name": cfg.name,
        "config_hash": cfg.config_hash,
        "fold": fold_tag,
        "seed": cfg.seed,
        "split_manifest_sha256": split_manifest_sha256,
    }
    short = hashlib.sha256(str(sorted(payload.items())).encode("utf-8")).hexdigest()[:12]
    return f"r{cfg.rung}_{cfg.name}_{fold_tag}_{short}"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = _repo_root()
    parser = argparse.ArgumentParser(description="Train one IntentFit DistilBERT rung/fold.")
    parser.add_argument("--config", type=Path, required=True, help="Path to rung YAML config.")
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Optional fold index 0..4 (default: full train_fit -> val).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, contracts, and splits without training.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run disposable 1-epoch mini smoke check (no measured report).",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume from verified atomic checkpoint_latest.pt."
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Override run output directory.")
    parser.add_argument(
        "--splits-path", type=Path, default=None, help="Override artifacts/splits.json path."
    )
    parser.add_argument(
        "--contract-path", type=Path, default=None, help="Override contracts/splits.json path."
    )
    parser.add_argument(
        "--git-sha", type=str, default=None, help="Optional 40-char lowercase Git SHA."
    )
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--root", type=Path, default=root, help="Repository root.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    root = args.root.resolve()
    cfg = load_training_config(args.config)
    if args.fold is not None and not (0 <= args.fold < 5):
        raise ValueError(f"--fold must be 0..4, got {args.fold}.")

    paths = cfg.raw["paths"]
    id2label, _itq, loader = load_verified_contracts_and_loader(
        repo_root=root,
        label_map_path=_resolve_path(paths["label_map"], root),
        queue_map_path=_resolve_path(paths["queue_map"], root),
        splits_manifest_path=args.splits_path or _resolve_path(paths["splits_manifest"], root),
        splits_contract_path=args.contract_path or _resolve_path(paths["splits_contract"], root),
        splits_schema_path=_resolve_path(paths["splits_schema"], root),
        id_prefix=str(cfg.raw["dataset"]["id_prefix"]),
    )
    verify_label_order(id2label)
    run_key = make_run_key(cfg, fold=args.fold, split_manifest_sha256=loader.split_manifest_sha256)
    out_dir = args.out_dir or _resolve_path(paths["output_dir"], root)
    git_sha = _detect_git_sha(root, args.git_sha)

    if args.dry_run:
        print(
            f"DRY_RUN OK | run_key={run_key} | rung={cfg.rung} | name={cfg.name} | "
            f"fold={args.fold} | config_hash={cfg.config_hash} | "
            f"split_sha={loader.split_manifest_sha256} | git_sha={git_sha}"
        )
        return 0

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    cache_dir = _resolve_path(paths["cache_dir"], root)
    ds_cfg = cfg.raw["dataset"]
    index, train_sha = load_train_index(
        dataset_id=str(ds_cfg["id"]),
        revision=str(ds_cfg["revision"]),
        train_file=str(ds_cfg["train_file"]),
        cache_dir=cache_dir,
        id_prefix=str(ds_cfg["id_prefix"]),
    )
    fit_ex, val_ex = load_fit_and_val_examples(
        loader, index, fold=args.fold, id_prefix=str(ds_cfg["id_prefix"])
    )
    if args.smoke:
        fit_ex = fit_ex[:64]
        val_ex = val_ex[:32]

    class_weights = None
    if cfg.class_weight_mode == "inverse_sqrt_normalized":
        class_weights = compute_inverse_sqrt_class_weights([ex.label for ex in fit_ex])

    seed_everything(cfg.seed)
    tok_cfg = cfg.raw["tokenizer"]
    tokenizer = AutoTokenizer.from_pretrained(
        str(tok_cfg["id"]), revision=str(tok_cfg["revision"]), cache_dir=str(cache_dir)
    )
    mdl_cfg = cfg.raw["model"]
    label2id = {v: int(k) for k, v in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        str(mdl_cfg["id"]),
        revision=str(mdl_cfg["revision"]),
        num_labels=EXPECTED_NUM_LABELS,
        id2label={int(k): v for k, v in id2label.items()},
        label2id=label2id,
        cache_dir=str(cache_dir),
    )

    encoded_val = tokenize_examples(val_ex, tokenizer, max_length=cfg.max_length)
    aug_cfg = cfg.raw["augmentation"]

    def _fit_for_epoch(epoch: int) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        if not cfg.aug_enabled:
            return tokenize_examples(fit_ex, tokenizer, max_length=cfg.max_length), None
        aug_rows, summary = augment_fit_examples(
            fit_ex,
            id2label,
            rate=float(aug_cfg["rate"]),
            min_rate=float(aug_cfg["min_rate"]),
            max_rate=float(aug_cfg["max_rate"]),
            seed=cfg.seed,
            fold=args.fold,
            epoch=epoch,
            allowed_methods=list(aug_cfg["methods"]),
        )
        return tokenize_examples(aug_rows, tokenizer, max_length=cfg.max_length), summary

    provenance_hashes = {
        "config_hash": cfg.config_hash,
        "split_manifest_sha256": loader.split_manifest_sha256,
        "train_parquet_sha256": train_sha,
        "source_digest_sha256": _source_digest(Path(__file__).resolve().parent),
        "git_sha": git_sha,
    }
    summary = run_training_loop(
        cfg=cfg,
        model=model,
        encoded_fit_fn=_fit_for_epoch,
        encoded_val=encoded_val,
        class_weights=class_weights,
        out_dir=out_dir,
        id2label=id2label,
        provenance_hashes=provenance_hashes,
        device=device,
        fold=args.fold,
        pad_token_id=int(tokenizer.pad_token_id or 0),
        resume=args.resume,
        max_epochs=1 if args.smoke else None,
    )
    print(
        f"TRAIN_OK | run_key={run_key} | epochs={summary['epochs_completed']} | "
        f"best_epoch={summary['best_epoch']} | best_val_loss={summary['best_val_loss']} | "
        f"wall_s={summary['wall_time_s']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
