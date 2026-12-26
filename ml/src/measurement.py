"""Evidence checks specific to the full-split Issue 3 ladder. No model downloads."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import (
        atomic_write_json,
        load_json,
        sha256_file,
        sha256_json,
        validate_label_map,
    )
    from train_data import PINNED_TRAIN_SHA
else:
    from .contracts_io import (
        atomic_write_json,
        load_json,
        sha256_file,
        sha256_json,
        validate_label_map,
    )
    from .train_data import PINNED_TRAIN_SHA

ROOT = Path(__file__).resolve().parents[2]


def save_training_environment(directory: Path, env: dict[str, Any], *, resume: bool) -> str:
    """Persist only version pins. Never store direct URLs, editable paths or pip stderr."""
    path = directory / "training_environment.json"
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        raise RuntimeError(f"Failed to capture pip freeze for training environment: {exc}") from exc
    lines = result.stdout.splitlines()
    pins = sorted(line for line in lines if re.fullmatch(r"[\w.-]+==[\w.+!-]+", line))
    if not pins:
        raise ValueError("Empty pip freeze in training environment")
    captured = {**env, "pip_freeze": pins, "omitted_lines": len(lines) - len(pins)}
    if resume:
        try:
            old = load_json(path)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to read existing training environment {path}: {exc}") from exc
        for key in (
            "git_sha",
            "source_digest_sha256",
            "python_version",
            "packages",
            "pip_freeze",
            "device",
            "cuda_build",
        ):
            if old.get(key) != captured[key]:
                raise ValueError(f"Training environment changed on resume: {key}")
    else:
        atomic_write_json(path, captured)
    return sha256_file(path)


def load_training_environment(directory: Path, prov: dict[str, Any]) -> dict[str, Any]:
    path = directory / "training_environment.json"
    if sha256_file(path) != prov.get("environment_sha256"):
        raise ValueError("Missing or mismatched training environment digest")
    try:
        env = load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse training environment {path}: {exc}") from exc
    if not env.get("pip_freeze") or any(
        env.get(k) != prov.get(k) for k in ("git_sha", "source_digest_sha256")
    ):
        raise ValueError("Mismatched training environment provenance")
    return env


def check_measured_run(summary, cfg, *, split_sha, selected_ls, source_sha):
    prov = summary["provenance_hashes"]
    if (
        prov.get("split_manifest_sha256") != split_sha
        or prov.get("train_parquet_sha256") != PINNED_TRAIN_SHA
    ):
        raise ValueError("Split or training data differs from the tracked audit")
    if prov.get("source_digest_sha256") != source_sha:
        raise ValueError("Source digest mismatch between runs")
    if (
        summary.get("fold") is not None
        or summary.get("n_fit") != 9003
        or summary.get("n_eval") != 1000
    ):
        raise ValueError("Expected full training and validation sizes for the fast ladder")
    if (
        cfg is None
        or cfg.config_hash != prov.get("config_hash")
        or cfg.rung != summary["rung"]
        or cfg.name != summary["name"]
    ):
        raise ValueError("Config not supplied or incompatible with training provenance")
    if prov.get("run_key") != summary["run_key"] or summary.get("smoke") is not False:
        raise ValueError("Run identity mismatch")
    if cfg.rung >= 2 and (selected_ls is None or cfg.label_smoothing != selected_ls):
        raise ValueError("Supply the exact --selected-ls used in training")
    if [entry["epoch"] for entry in summary["history"]] != list(range(1, cfg.epochs + 1)):
        raise ValueError("Invalid epoch sequence")
    for row in summary["history"]:
        if row.get("status") != "measured" or any(
            row[k] != summary[k] for k in ("seed", "rung", "fold", "config_hash")
        ):
            raise ValueError("Epoch metadata does not match its run")


def validation_identity():
    contract = load_json(ROOT / "contracts/splits.json")
    labels = validate_label_map(load_json(ROOT / "contracts/label_map.json"))
    return (
        contract["split_manifest_sha256"],
        contract["roles"]["val"]["ids_sha256"],
        [labels[str(i)] for i in range(77)],
    )


def check_validation_archive(arc, meta, summary, epoch, *, val_hash, names):
    z, y, ids = arc["logits"], arc["labels"], arc["ids"]
    if z.shape != (1000, 77) or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError("Expected finite, full validation logits [1000, 77] in FP32")
    if (
        ids.shape != (1000,)
        or len(set(ids.tolist())) != 1000
        or sha256_json(ids.tolist()) != val_hash
    ):
        raise ValueError("Validation IDs or order differ from the frozen split")
    if arc["label_names"].tolist() != names:
        raise ValueError("Validation label order differs from the frozen map")
    if y.shape != (1000,) or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= 77)):
        raise ValueError("Invalid validation class IDs")
    if meta.get("epoch") != epoch or any(
        meta.get(k) != summary[k]
        for k in ("rung", "config_hash", "seed", "fold", "provenance_hashes")
    ):
        raise ValueError("Logits do not belong to this run and epoch")
    row = summary["history"][epoch - 1]
    pred_acc = float((z.argmax(axis=1) == y).mean())
    z64 = z.astype(np.float64)
    nll = float((np.logaddexp.reduce(z64, axis=1) - z64[np.arange(len(y)), y]).mean())
    if not np.isclose(pred_acc, row["val_acc"], atol=1e-6, rtol=0) or not np.isclose(
        nll, row["val_loss"], atol=1e-5, rtol=1e-6
    ):
        raise ValueError("Validation metrics disagree with saved predictions")
    return sha256_json(y.tolist())
