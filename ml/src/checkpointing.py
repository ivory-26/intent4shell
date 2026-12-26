"""Atomic epoch checkpointing, checksum verification, logits archiving, and run-lock ledger."""

from __future__ import annotations

import json
import logging
import os
import random
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import atomic_write_json, load_json, sha256_file
else:
    from .contracts_io import atomic_write_json, load_json, sha256_file


def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, and Torch/CUDA RNG states for exact resume."""
    import torch

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_states(state: dict[str, Any]) -> None:
    """Restore Python, NumPy, and Torch/CUDA RNG states captured before interruption."""
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


def _atomic_torch_save(target: Path, payload: dict[str, Any]) -> str:
    import torch

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    digest = sha256_file(target)
    atomic_write_json(
        target.with_suffix(target.suffix + ".sha256.json"), {"file": target.name, "sha256": digest}
    )
    return digest


def verify_checkpoint_checksum(ckpt_path: Path) -> str:
    """Verify a checkpoint's companion SHA-256 sidecar before loading it."""
    sidecar = ckpt_path.with_suffix(ckpt_path.suffix + ".sha256.json")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Checkpoint checksum sidecar missing: {sidecar}")
    meta = load_json(sidecar)
    expected = meta.get("sha256")
    actual = sha256_file(ckpt_path)
    if expected != actual:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {ckpt_path.name}: expected={expected}, actual={actual}."
        )
    return actual


def save_atomic_epoch_checkpoint(
    out_dir: Path,
    *,
    payload: dict[str, Any],
    is_best: bool,
) -> dict[str, str]:
    """Save latest atomically, preserve previous good copy, and update best when improved."""
    out_dir.mkdir(parents=True, exist_ok=True)
    latest = out_dir / "checkpoint_latest.pt"
    prev_good = out_dir / "checkpoint_last_good.pt"
    best = out_dir / "checkpoint_best.pt"

    if latest.is_file():
        try:
            verify_checkpoint_checksum(latest)
            shutil.copy2(latest, prev_good)
            sidecar = latest.with_suffix(latest.suffix + ".sha256.json")
            if sidecar.is_file():
                shutil.copy2(sidecar, prev_good.with_suffix(prev_good.suffix + ".sha256.json"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logging.getLogger(__name__).warning(
                "Could not rotate previous checkpoint %s to %s (%s): %s",
                latest.name,
                prev_good.name,
                type(exc).__name__,
                exc,
            )

    latest_sha = _atomic_torch_save(latest, payload)
    result = {"latest_path": str(latest), "latest_sha256": latest_sha}
    if is_best:
        best_sha = _atomic_torch_save(best, payload)
        result["best_path"] = str(best)
        result["best_sha256"] = best_sha
    return result


def load_verified_checkpoint(
    ckpt_path: Path, *, expected_hashes: dict[str, str] | None = None
) -> dict[str, Any]:
    """Verify SHA-256 sidecar and provenance hashes before loading checkpoint state."""
    import torch

    verify_checkpoint_checksum(ckpt_path)
    # weights_only=False is required because optimizer/RNG states include Python/NumPy objects;
    # checksum verification above ensures only our own verified local checkpoints load.
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if expected_hashes:
        stored = payload.get("provenance_hashes") or {}
        for key, exp_val in expected_hashes.items():
            got_val = stored.get(key)
            if got_val != exp_val:
                raise ValueError(
                    f"Checkpoint provenance mismatch on {key}: expected={exp_val!r}, got={got_val!r}."
                )
    return dict(payload)


def save_validation_logits_archive(
    out_path: Path,
    *,
    logits_fp32: np.ndarray,
    labels: np.ndarray,
    ids: list[str],
    id2label: dict[str, str],
    meta: dict[str, Any],
) -> str:
    """Atomically save ordered FP32 validation logits + IDs + label order and companion metadata."""
    arr = np.asarray(logits_fp32, dtype=np.float32)
    lbl = np.asarray(labels, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] != len(ids) or lbl.shape != (len(ids),):
        raise ValueError("Logits/labels/ids shape mismatch when archiving.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Refusing to archive non-finite validation logits.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(
            tmp_npz,
            logits=arr,
            labels=lbl,
            ids=np.asarray(ids, dtype=str),
            label_names=np.asarray([id2label[str(i)] for i in range(arr.shape[1])], dtype=str),
        )
        os.replace(tmp_npz, out_path)
    except Exception:
        tmp_npz.unlink(missing_ok=True)
        raise

    digest = sha256_file(out_path)
    meta_out = {
        **meta,
        "file": out_path.name,
        "sha256": digest,
        "n_rows": int(arr.shape[0]),
        "num_labels": int(arr.shape[1]),
    }
    atomic_write_json(out_path.with_suffix(".meta.json"), meta_out)
    return digest


def append_run_ledger(ledger_path: Path, record: dict[str, Any]) -> None:
    """Append one compact JSONL attempt/status record safely."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), **record}
    line = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    with ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


class RunLock:
    """Simple exclusive lockfile keyed on immutable run inputs to prevent duplicate runs."""

    def __init__(self, lock_dir: Path, run_key: str) -> None:
        self.lock_path = lock_dir / f"{run_key}.lock"
        self.run_key = run_key
        self._owner = uuid.uuid4().hex

    def acquire(self, *, metadata: dict[str, Any]) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps({**metadata, "run_key": self.run_key, "owner": self._owner})
        try:
            with self.lock_path.open("x", encoding="utf-8") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
        except FileExistsError as exc:
            raise RuntimeError(
                f"Existing lock, reconcile run before retry: {self.lock_path}"
            ) from exc

    def release(self) -> None:
        if load_json(self.lock_path).get("owner") != self._owner:
            raise RuntimeError("Cannot release another run's lock.")
        self.lock_path.unlink()
