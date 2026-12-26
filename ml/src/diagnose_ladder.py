"""Reproduce the seven-run validation comparison from private validation archives.

Run python -m ml.src.diagnose_ladder --help at the repository root.
Only aggregate statistics and provenance digests are printed.
This report covers the measured ladder with label smoothing 0.05 for Rungs 2-4.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from scipy.stats import binomtest

from .aggregate_runs import verify_run_logits_archives
from .config import load_training_config
from .contracts_io import load_json, sha256_file, validate_queue_map
from .eval_metrics import compute_classification_metrics, softmax_fp64
from .measurement import check_measured_run, check_validation_archive, validation_identity
from .train_fold import make_run_key
from .train_reports import compute_config_index_sha256, validate_training_log_invariants

ROOT = Path(__file__).resolve().parents[2]
NAMES = (
    "rung0_vanilla",
    "rung1_ls0",
    "rung1_llrd_ls",
    "rung1_ls10",
    "rung2_rdrop",
    "rung3_classweight",
    "rung4_aug",
)
PAIRS = ((0, 5), (2, 4), (4, 5), (5, 6))


def verified_inputs(log_path, summaries):
    """Join by config, never by command-line position. Verify all 21 archives."""
    log = load_json(log_path)
    schema = load_json(ROOT / "contracts/schemas/training_log.schema.json")
    Draft202012Validator(schema).validate(log)
    validate_training_log_invariants(log)
    if (
        log["provenance"] != "measured"
        or log["seed"] != 42
        or len(log["runs"]) != 7
        or len(log["entries"]) != 21
        or log["split"]["name"] != "train_fit"
        or log["split"]["n"] != 9003
        or not re.fullmatch(r"[0-9a-f]{40}", log["git_sha"])
    ):
        raise ValueError("Expected the complete measured ladder")
    split, val_hash, names = validation_identity()
    by_name = {}
    for path in summaries:
        summary = load_json(path)
        name = summary["name"]
        if name not in NAMES or name in by_name:
            raise ValueError("Unexpected or duplicate ladder run")
        by_name[name] = (path.parent, summary)
    if len(by_name) != 7:
        raise ValueError("Missing ladder run")
    source = by_name[NAMES[0]][1]["provenance_hashes"]["source_digest_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", source):
        raise ValueError("Invalid training source digest")
    configs = {name: load_training_config(ROOT / "ml/configs" / f"{name}.yaml") for name in NAMES}
    lookup = {cfg.config_hash: name for name, cfg in configs.items()}
    runs = {row["config_hash"]: row for row in log["runs"]}
    if len(runs) != 7 or set(runs) != set(lookup):
        raise ValueError("Training log config set mismatch")
    if compute_config_index_sha256([(lookup[h], h) for h in runs]) != log["config_sha256"]:
        raise ValueError("Training log config index mismatch")
    labels = None
    logits, hashes = [], []
    for name, cfg in configs.items():
        directory, summary = by_name[name]
        check_measured_run(summary, cfg, split_sha=split, selected_ls=0.05, source_sha=source)
        row = runs[cfg.config_hash]
        key = "train_" + make_run_key(cfg, fold=None, split_manifest_sha256=split)
        history = [e for e in log["entries"] if e["config_hash"] == cfg.config_hash]
        best = summary["best_epoch"]
        if (
            summary["run_key"] != key
            or summary["config_hash"] != cfg.config_hash
            or summary["provenance_hashes"]["git_sha"] != log["git_sha"]
            or row["status"] != "measured"
            or history != summary["history"]
            or any(
                row[k] != summary[k]
                for k in ("rung", "fold", "seed", "epochs_completed", "best_epoch", "best_val_loss")
            )
            or summary["epochs_completed"] != cfg.epochs
            or not 1 <= best <= cfg.epochs
            or history[best - 1]["val_loss"] != min(e["val_loss"] for e in history)
            or history[best - 1]["val_loss"] != summary["best_val_loss"]
        ):
            raise ValueError(f"Training record mismatch for {name}")
        for item in verify_run_logits_archives(directory, expected_epochs=cfg.epochs):
            path = directory / "val_logits" / item["file"]
            meta = load_json(path.with_suffix(".meta.json"))
            with np.load(path, allow_pickle=False) as arc:
                check_validation_archive(
                    arc, meta, summary, item["epoch"], val_hash=val_hash, names=names
                )
                y = arc["labels"]
                if labels is not None and not np.array_equal(y, labels):
                    raise ValueError("Validation targets differ")
                labels = y.astype(np.int64)
                if item["epoch"] == best:
                    logits.append(arc["logits"].astype(np.float64))
                    hashes.append((best, item["sha256"]))
    return log, names, labels, logits, hashes, source


def scores(y, pred, confidence, classes=77):
    """Rows are bootstrap samples. All classes count, including absent classes."""
    rows, size = y.shape
    hit = pred == y
    offset = np.arange(rows)[:, None]

    def counts(values):
        return np.bincount(values.ravel(), minlength=rows * classes).reshape(rows, classes)

    truth = y + classes * offset
    denom = counts(truth) + counts(pred + classes * offset)
    f1 = (2 * counts(truth[hit]) / denom.clip(min=1)).mean(axis=1)
    # Same right-inclusive equal-width bins as compute_ece_equal_width.
    bins = np.searchsorted(np.linspace(0, 1, 16)[1:-1], confidence, side="left")
    gap = np.bincount(
        (bins + 15 * offset).ravel(), weights=(hit - confidence).ravel(), minlength=rows * 15
    )
    ece = np.abs(gap.reshape(rows, 15)).sum(axis=1) / size
    return np.stack((hit.mean(axis=1), f1, ece), axis=-1)


def bootstrap(y, predictions, confidences, *, samples=10000):
    rng = np.random.default_rng(42)
    chunks = []
    for start in range(0, samples, 100):
        idx = rng.integers(len(y), size=(min(100, samples - start), len(y)))
        chunks.append(
            np.stack(
                [
                    scores(y[idx], p[idx], c[idx])
                    for p, c in zip(predictions, confidences, strict=True)
                ],
                axis=1,
            )
        )
    return np.concatenate(chunks)


def paired(a, b):
    fixed = int(np.sum(~a & b))
    lost = int(np.sum(a & ~b))
    # Preserve very small p-values without rounding them to zero.
    p = float(binomtest(fixed, fixed + lost, 0.5).pvalue) if fixed + lost else 1.0
    return fixed, lost, p


def report(log_path, summaries):
    log, names, y, zs, hashes, source = verified_inputs(log_path, summaries)
    mapping = load_json(ROOT / "contracts/queue_map.json")
    queues = validate_queue_map(mapping, label_map=load_json(ROOT / "contracts/label_map.json"))
    q = np.array([queues[n] for n in names])
    high = np.isin(q, [x["id"] for x in mapping["queues"] if x["risk_tier"] == "HIGH"])
    preds = [z.argmax(axis=1) for z in zs]
    confs = [softmax_fp64(z).max(axis=1) for z in zs]
    correct_queue = [q[p] == q[y] for p in preds]
    down = [high[y] & ~high[p] for p in preds]
    lines = [
        "# BANKING77 validation evidence",
        "",
        f"Training commit `{log['git_sha']}` used seed 42 and 9,003 training examples. "
        "These are exploratory single-seed validation results before calibration or routing rules.",
        "",
        f"Raw top-1 queue errors use {len(y):,} validation examples. "
        f"Of these, {high[y].sum()} belong to HIGH-risk queues. "
        "The Downgrades column shows how many of those requests the model assigned to lower-risk queues.",
        "",
        "| Run | Accuracy | Macro-F1 | Top 3 | NLL | ECE-15 | Wrong queue | Downgrades |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    observed = []
    for i, name in enumerate(NAMES):
        m = compute_classification_metrics(zs[i], y)
        observed.append(scores(y[None], preds[i][None], confs[i][None])[0])
        lines.append(
            f"| `{name}` | {m['accuracy']:.1%} | {m['macro_f1']:.4f} | "
            f"{m['top3_accuracy']:.1%} | {m['raw_nll']:.6f} | {m['ece_15_equal_width']:.6f} | "
            f"{(~correct_queue[i]).sum()} | {down[i].sum()} |"
        )
    res = bootstrap(y, preds, confs)
    lines += [
        "",
        "## Paired comparisons",
        "",
        "Each row shows the second model minus the first in the indicated transition. "
        "The 95% percentile intervals use the same 10,000 paired resamples "
        "from NumPy default_rng(42). The p-values use exact two-sided McNemar tests "
        "on intent correctness. Accuracy is in percentage points.",
        "",
        "| Transition | Accuracy | Macro-F1 | ECE-15 | Fixed / new errors | p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a, b in PAIRS:
        lo, hi = np.quantile(res[:, b] - res[:, a], [0.025, 0.975], axis=0)
        delta = observed[b] - observed[a]
        fixed, lost, p = paired(preds[a] == y, preds[b] == y)
        lines.append(
            f"| {NAMES[a]} → {NAMES[b]} | {100 * delta[0]:+.1f} "
            f"[{100 * lo[0]:.1f}, {100 * hi[0]:.1f}] | {delta[1]:+.4f} "
            f"[{lo[1]:.4f}, {hi[1]:.4f}] | {delta[2]:+.4f} "
            f"[{lo[2]:.4f}, {hi[2]:.4f}] | {fixed} / {lost} | {p:.6g} |"
        )
    fq, nq, _ = paired(correct_queue[0], correct_queue[5])
    fh, nh, _ = paired(~down[0], ~down[5])
    coverage = [int(np.sum(c >= 0.9)) for c in confs]
    lines += [
        "",
        "## Support impact",
        "",
        f"Rung 3 fixed {fq} baseline queue errors and introduced {nq}. "
        f"It fixed {fh} HIGH downgrades and introduced {nh}.",
        "",
        f"Counts at raw confidence ≥0.90 in table order are {coverage}. "
        "An error rate at zero coverage is undefined.",
        "",
        "| Rung 3 intent | Support | Top 1 hits | Top 3 hits |",
        "|---|---:|---:|---:|",
    ]
    top3 = np.argsort(-zs[5], axis=1)[:, :3]
    for label in (
        "lost_or_stolen_card",
        "card_swallowed",
        "contactless_not_working",
        "virtual_card_not_working",
    ):
        k = names.index(label)
        mask = y == k
        lines.append(
            f"| {label} | {mask.sum()} | {(preds[5][mask] == k).sum()} | "
            f"{(top3[mask] == k).any(axis=1).sum()} |"
        )
    errors = (y == names.index("lost_or_stolen_card")) & (preds[5] == names.index("card_arrival"))
    lines += [
        "",
        f"Rung 3 classified {errors.sum()} lost or stolen card requests as card arrival.",
        "",
        "## Reproduction",
        "",
        "Run `python -m ml.src.diagnose_ladder --help` at the repository root. "
        "Supply the measured training log and seven private summary paths. Each run "
        "directory must include all three validation archives and their metadata. "
        "The release contains the training log and curves. Logits stay outside Git.",
        "",
        f"- Training log SHA-256 `{sha256_file(log_path)}`",
        f"- Training source SHA-256 `{source}`",
        f"- Queue map SHA-256 `{mapping['queue_map_sha256']}`",
        f"- Validation ID SHA-256 `{validation_identity()[1]}`",
        "",
        "| Run | Selected epoch | Validation archive SHA-256 |",
        "|---|---:|---|",
    ]
    for name, (epoch, digest) in zip(NAMES, hashes, strict=True):
        lines.append(f"| {name} | {epoch} | `{digest}` |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-log", required=True, type=Path)
    parser.add_argument("--summaries", required=True, type=Path, nargs=7)
    args = parser.parse_args()
    try:
        text = report(args.training_log, args.summaries)
        sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
