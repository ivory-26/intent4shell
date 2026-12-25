"""Guarded train-only data loading, class-weight calculation, and deterministic dynamic batching."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from contracts_io import (
        EXPECTED_DATASET_ID,
        EXPECTED_DATASET_REVISION,
        EXPECTED_NUM_LABELS,
        load_json,
        sha256_file,
        validate_label_map,
        validate_queue_map,
    )
    from hf_assets import download_train_only_parquet, read_train_parquet
    from split_guard import GuardedSplitLoader
    from splits import parse_source_id
else:
    from .contracts_io import (
        EXPECTED_DATASET_ID,
        EXPECTED_DATASET_REVISION,
        EXPECTED_NUM_LABELS,
        load_json,
        sha256_file,
        validate_label_map,
        validate_queue_map,
    )
    from .hf_assets import download_train_only_parquet, read_train_parquet
    from .split_guard import GuardedSplitLoader
    from .splits import parse_source_id


PINNED_TRAIN_SHA = "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a"


@dataclass(frozen=True)
class TextExample:
    """Single immutable training or validation example preserving its namespaced source ID."""

    id: str
    text: str
    label: int


def compute_inverse_sqrt_class_weights(
    labels: Sequence[int], *, num_labels: int = EXPECTED_NUM_LABELS
) -> list[float]:
    """Compute inverse-sqrt class weights normalized to mean 1.0 over unaugmented FIT labels."""
    if not labels:
        raise ValueError("labels must be non-empty to compute class weights.")
    if num_labels <= 0:
        raise ValueError(f"num_labels must be positive, got {num_labels}.")
    counts = Counter(labels)
    invalid = sorted(
        k
        for k in counts
        if isinstance(k, bool) or not isinstance(k, int) or not (0 <= k < num_labels)
    )
    if invalid:
        raise ValueError(f"Out-of-range class labels in weight calculation: {invalid[:5]}")
    missing = [cls for cls in range(num_labels) if counts.get(cls, 0) == 0]
    if missing:
        raise ValueError(
            f"All {num_labels} classes must be present in FIT labels; missing {missing[:5]}."
        )
    raw = [1.0 / math.sqrt(float(counts[cls])) for cls in range(num_labels)]
    mean_w = sum(raw) / float(num_labels)
    if mean_w <= 0.0 or not math.isfinite(mean_w):
        raise ValueError("Computed non-finite mean class weight.")
    return [w / mean_w for w in raw]


def load_verified_contracts_and_loader(
    *,
    repo_root: Path,
    label_map_path: Path,
    queue_map_path: Path,
    splits_manifest_path: Path,
    splits_contract_path: Path,
    splits_schema_path: Path,
    id_prefix: str = "banking77",
) -> tuple[dict[str, str], dict[str, str], GuardedSplitLoader]:
    """Validate frozen maps and return a contract-anchored GuardedSplitLoader."""
    label_map = load_json(label_map_path)
    queue_map = load_json(queue_map_path)
    id2label = validate_label_map(label_map)
    intent_to_queue = validate_queue_map(queue_map, label_map=label_map)
    loader = GuardedSplitLoader(
        splits_manifest_path,
        schema_path=splits_schema_path,
        contract_path=splits_contract_path,
        id_prefix=id_prefix,
        expected_revision=EXPECTED_DATASET_REVISION,
    )
    return id2label, intent_to_queue, loader


def load_train_index(
    *,
    dataset_id: str = EXPECTED_DATASET_ID,
    revision: str = EXPECTED_DATASET_REVISION,
    train_file: str = "data/train-00000-of-00001.parquet",
    cache_dir: Path,
    id_prefix: str = "banking77",
) -> tuple[dict[str, TextExample], str]:
    """Download/read only the pinned training parquet and index examples by namespaced ID."""
    if "test" in train_file.lower():
        raise ValueError(f"Refusing to load non-training file: {train_file!r}.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = download_train_only_parquet(dataset_id, revision, train_file, cache_dir)
    train_sha = sha256_file(parquet_path)
    # SHA-256 of the training parquet measured twice in the pinned Issue 2 audit.
    if train_sha != PINNED_TRAIN_SHA:
        raise ValueError("Training parquet differs from the pinned audit. Verify the cache.")
    texts, labels = read_train_parquet(parquet_path)
    index: dict[str, TextExample] = {}
    for row_idx, (text, label) in enumerate(zip(texts, labels, strict=True)):
        sid = f"{id_prefix}:train:{row_idx:05d}"
        if not isinstance(text, str) or not isinstance(label, int) or isinstance(label, bool):
            raise ValueError(f"Malformed training row at {sid}.")
        if not (0 <= label < EXPECTED_NUM_LABELS):
            raise ValueError(f"Invalid label {label!r} at {sid}.")
        index[sid] = TextExample(id=sid, text=text, label=label)
    return index, train_sha


def make_id_reader(index: dict[str, TextExample], *, id_prefix: str = "banking77") -> Any:
    """Build a read-only callback for GuardedSplitLoader preserving exact requested order."""

    def _read(requested_ids: tuple[str, ...]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for sid in requested_ids:
            src_split, _idx = parse_source_id(sid, prefix=id_prefix)
            if src_split != "train":
                raise PermissionError(f"Refusing non-train ID {sid!r} inside train reader.")
            if sid not in index:
                raise KeyError(f"Training index missing requested ID {sid!r}.")
            ex = index[sid]
            rows.append({"id": ex.id, "text": ex.text, "label": ex.label})
        return rows

    return _read


def records_to_examples(records: Sequence[dict[str, Any]]) -> list[TextExample]:
    """Convert GuardedSplitLoader records to immutable TextExample objects."""
    return [
        TextExample(id=str(r["id"]), text=str(r["text"]), label=int(r["label"])) for r in records
    ]


def deterministic_epoch_order(n_items: int, *, seed: int, epoch: int) -> list[int]:
    """Return a reproducible permutation of 0..n_items-1 keyed on (seed, epoch)."""
    if n_items <= 0:
        raise ValueError("n_items must be positive.")
    order = list(range(n_items))
    seed_digest = hashlib.sha256(f"{seed}:epoch:{epoch}".encode()).digest()
    rng = random.Random(int.from_bytes(seed_digest[:8], "big"))
    rng.shuffle(order)
    return order


def make_dynamic_batch_indices(order: Sequence[int], batch_size: int) -> list[list[int]]:
    """Chunk *order* into batches retaining the final partial batch for complete coverage."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    return [list(order[i : i + batch_size]) for i in range(0, len(order), batch_size)]


def collate_tokenized_batch(
    encoded_rows: Sequence[dict[str, Any]],
    *,
    pad_token_id: int = 0,
) -> dict[str, list[Any]]:
    """Dynamically pad a batch of tokenized examples without token_type_ids."""
    if not encoded_rows:
        raise ValueError("Cannot collate an empty batch.")
    max_len = max(len(row["input_ids"]) for row in encoded_rows)
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[int] = []
    ids: list[str] = []
    for row in encoded_rows:
        seq = list(row["input_ids"])
        mask = list(row["attention_mask"])
        if len(seq) != len(mask):
            raise ValueError(f"input_ids/attention_mask length mismatch for {row.get('id')}.")
        pad = max_len - len(seq)
        input_ids.append(seq + [pad_token_id] * pad)
        attention_mask.append(mask + [0] * pad)
        labels.append(int(row["label"]))
        ids.append(str(row["id"]))
    return {
        "ids": ids,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def load_fit_and_val_examples(
    loader: GuardedSplitLoader,
    index: dict[str, TextExample],
    *,
    fold: int | None = None,
    val_purpose: str = "epoch_choice",
    smoke: bool = False,
    id_prefix: str = "banking77",
) -> tuple[list[TextExample], list[TextExample]]:
    """Load disjoint FIT and validation/holdout examples strictly through GuardedSplitLoader."""
    reader = make_id_reader(index, id_prefix=id_prefix)
    if smoke:
        rows = loader.load_examples("model_training", reader, fold=fold)
        if len(rows) < 288:
            raise ValueError("Smoke requires at least 288 FIT examples.")
        # Include every class once, then fill up to eight batches deterministically.
        first = {}
        for i, row in enumerate(rows):
            first.setdefault(row["label"], i)
        first_indices = set(first.values())
        order = [*first.values(), *(i for i in range(len(rows)) if i not in first_indices)]
        fit_records = [rows[i] for i in order[:256]]
        val_records = [rows[i] for i in order[256:288]]
    elif fold is None:
        fit_records = loader.load_examples("model_training", reader)
        val_records = loader.load_examples(val_purpose, reader)
    else:
        fit_records = loader.load_examples("model_training", reader, fold=fold, fold_part="fit")
        val_records = loader.load_examples(
            "oof_calibration", reader, fold=fold, fold_part="holdout"
        )
    fit_ex = records_to_examples(fit_records)
    val_ex = records_to_examples(val_records)
    if {e.id for e in fit_ex} & {e.id for e in val_ex}:
        raise RuntimeError("FIT and eval examples unexpectedly overlap.")
    return fit_ex, val_ex
