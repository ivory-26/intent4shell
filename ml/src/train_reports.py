"""Schema-validated training_log.json assembly, run manifests, and loss-curve PNG plotting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

if __package__ in (None, ""):
    from contracts_io import CONTRACT_VERSION, atomic_write_json, load_json, sha256_json
else:
    from .contracts_io import CONTRACT_VERSION, atomic_write_json, load_json, sha256_json


def _validate_against_schema(obj: dict[str, Any], schema_path: Path, name: str) -> None:
    schema = load_json(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(obj), key=lambda err: list(err.path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.path) or "<root>"
        raise ValueError(f"{name} schema validation failed at {loc}: {first.message}")


def validate_training_log_invariants(report: dict[str, Any]) -> None:
    """Assert unique (rung, config_hash, fold, epoch) keys and finite numeric fields."""
    seen_keys: set[tuple[Any, ...]] = set()
    for idx, entry in enumerate(report.get("entries", [])):
        key = (entry["rung"], entry["config_hash"], entry["fold"], entry["epoch"])
        if key in seen_keys:
            raise ValueError(f"Duplicate training_log entry key at index {idx}: {key}")
        seen_keys.add(key)
        for num_field in ("train_loss", "val_loss", "val_acc", "lr", "epoch_time_s", "wall_time_s"):
            val = entry.get(num_field)
            if val is not None and not math.isfinite(float(val)):
                raise ValueError(f"Non-finite {num_field}={val!r} at entry {key}")


def build_training_log_report(
    *,
    entries: Sequence[dict[str, Any]],
    runs: Sequence[dict[str, Any]],
    git_sha: str,
    config_sha256: str,
    seed: int = 42,
    split_n: int = 9003,
    provenance: str = "measured",
    generated_at: str | None = None,
    schema_path: Path | None = None,
) -> dict[str, Any]:
    """Build and strictly validate artifacts/reports/training_log.json."""
    ts = generated_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    report: dict[str, Any] = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "generated_at": ts,
        "git_sha": git_sha,
        "split": {
            "name": "train_fit",
            "role": "fast ladder training on train_fit -> val diagnostics",
            "n": split_n,
            "source": "PolyAI/banking77 train (stratified 90/10, seed 42)",
        },
        "config_sha256": config_sha256,
        "seed": seed,
        "provenance": provenance,
        "entries": list(entries),
        "runs": list(runs),
    }
    spath = schema_path or (
        Path(__file__).resolve().parents[2] / "contracts" / "schemas" / "training_log.schema.json"
    )
    _validate_against_schema(report, spath, "training_log")
    validate_training_log_invariants(report)
    return report


def compute_config_index_sha256(configs: Sequence[tuple[str, str]]) -> str:
    """Hash ordered (name, config_hash) pairs, retaining the historical JSON key "path"."""
    ordered = [{"path": p, "sha256": h} for p, h in configs]
    return sha256_json(ordered)


def save_loss_curve_png(
    entries: Sequence[dict[str, Any]],
    out_path: Path,
    *,
    title: str,
) -> Path:
    """Plot labeled train_loss and unsmoothed val_loss curves using matplotlib (Agg backend)."""
    if not entries:
        raise ValueError("Cannot plot loss curve with empty entries.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(entries, key=lambda e: int(e["epoch"]))
    epochs = [int(e["epoch"]) for e in ordered]
    train_losses = [float(e["train_loss"]) for e in ordered]
    val_losses = [float(e["val_loss"]) for e in ordered if e["val_loss"] is not None]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=120)
    ax.plot(epochs, train_losses, marker="o", label="train_loss")
    if len(val_losses) == len(epochs):
        ax.plot(epochs, val_losses, marker="s", label="val_loss (unsmoothed NLL)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def write_run_manifest(out_path: Path, manifest: dict[str, Any]) -> None:
    """Write ignored per-run provenance manifest (pip freeze, source hashes, environment)."""
    atomic_write_json(out_path, manifest)
