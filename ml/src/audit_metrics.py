"""Pure aggregate data-audit metrics (zero raw customer/message text stored)."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

NORMALIZATION_RULE = "casefold and collapse ASCII/Unicode whitespace runs to single space; trim"


def normalize_text(text: str) -> str:
    """Normalize text for near-exact duplicate detection without mutating labels or source text."""
    return " ".join(text.casefold().split())


def text_fingerprint(text: str) -> str:
    """Return SHA-256 of UTF-8 text so overlap audits never store raw messages."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _duplicate_stats(
    keys: Sequence[str],
    labels: Sequence[int],
) -> dict[str, Any]:
    by_key: dict[str, list[int]] = defaultdict(list)
    for key, label in zip(keys, labels, strict=True):
        by_key[key].append(label if isinstance(label, int) and not isinstance(label, bool) else -1)
    dup_groups = 0
    excess_rows = 0
    rows_in_dup_groups = 0
    conflicting_groups = 0
    rows_in_conflicting_groups = 0
    for group_labels in by_key.values():
        if len(group_labels) > 1:
            dup_groups += 1
            rows_in_dup_groups += len(group_labels)
            excess_rows += len(group_labels) - 1
            if len(set(group_labels)) > 1:
                conflicting_groups += 1
                rows_in_conflicting_groups += len(group_labels)
    return {
        "unique_keys": len(by_key),
        "duplicate_groups": dup_groups,
        "rows_in_duplicate_groups": rows_in_dup_groups,
        "excess_duplicate_rows": excess_rows,
        "conflicting_label_groups": conflicting_groups,
        "rows_in_conflicting_label_groups": rows_in_conflicting_groups,
    }


def _cross_overlap(
    hashes_a: Sequence[str],
    hashes_b: Sequence[str],
) -> dict[str, int]:
    set_a = set(hashes_a)
    set_b = set(hashes_b)
    shared = set_a & set_b
    return {
        "unique_shared_fingerprints": len(shared),
        "train_fit_rows_matching_val": sum(1 for h in hashes_a if h in shared),
        "val_rows_matching_train_fit": sum(1 for h in hashes_b if h in shared),
    }


def audit_training_rows(
    texts: Sequence[Any],
    labels: Sequence[Any],
    id2label: dict[str, str],
    *,
    train_fit_indices: Sequence[int],
    val_indices: Sequence[int],
    expected_min: int = 35,
    expected_max: int = 187,
) -> dict[str, Any]:
    """Compute aggregate quality, class balance, duplicate, and split-overlap metrics on train only."""
    if len(texts) != len(labels):
        raise ValueError(f"texts ({len(texts)}) and labels ({len(labels)}) lengths must match.")
    num_labels = len(id2label)

    non_string_texts = 0
    blank_texts = 0
    invalid_labels = 0
    valid_labels: list[int] = []
    exact_hashes: list[str] = []
    norm_hashes: list[str] = []
    class_counts: Counter[int] = Counter()

    for raw_text, raw_label in zip(texts, labels, strict=True):
        if not isinstance(raw_text, str):
            non_string_texts += 1
            exact_hashes.append(text_fingerprint("<NON_STRING>"))
            norm_hashes.append(text_fingerprint("<NON_STRING>"))
        else:
            if raw_text.strip() == "":
                blank_texts += 1
            exact_hashes.append(text_fingerprint(raw_text))
            norm_hashes.append(text_fingerprint(normalize_text(raw_text)))

        if (
            isinstance(raw_label, bool)
            or not isinstance(raw_label, int)
            or not (0 <= raw_label < num_labels)
        ):
            invalid_labels += 1
            valid_labels.append(-1)
        else:
            valid_labels.append(raw_label)
            class_counts[raw_label] += 1

    per_class_histogram = {
        id2label[str(idx)]: int(class_counts.get(idx, 0)) for idx in range(num_labels)
    }
    observed_counts = list(per_class_histogram.values())
    obs_min = min(observed_counts) if observed_counts else 0
    obs_max = max(observed_counts) if observed_counts else 0

    fit_set = set(train_fit_indices)
    val_set = set(val_indices)
    fit_exact = [exact_hashes[i] for i in train_fit_indices]
    val_exact = [exact_hashes[i] for i in val_indices]
    fit_norm = [norm_hashes[i] for i in train_fit_indices]
    val_norm = [norm_hashes[i] for i in val_indices]

    return {
        "row_count": len(texts),
        "malformed_rows": {
            "non_string_text_count": non_string_texts,
            "blank_text_count": blank_texts,
            "invalid_label_count": invalid_labels,
        },
        "class_distribution": {
            "num_classes_present": sum(1 for c in observed_counts if c > 0),
            "expected_num_classes": num_labels,
            "observed_min": obs_min,
            "observed_max": obs_max,
            "expected_min": expected_min,
            "expected_max": expected_max,
            "matches_expected_range": obs_min == expected_min and obs_max == expected_max,
            "per_class_counts": per_class_histogram,
        },
        "duplicates": {
            "exact_definition": "exact raw UTF-8 text string (SHA-256 fingerprint)",
            "normalized_definition": f"{NORMALIZATION_RULE} (SHA-256 fingerprint)",
            "exact": _duplicate_stats(exact_hashes, valid_labels),
            "normalized": _duplicate_stats(norm_hashes, valid_labels),
        },
        "train_fit_val_overlap": {
            "shared_source_indices": len(fit_set & val_set),
            "exact_text": _cross_overlap(fit_exact, val_exact),
            "normalized_text": _cross_overlap(fit_norm, val_norm),
            "cross_test_text_audit_performed": False,
            "cross_test_text_audit_note": (
                "Official test text and labels are sealed and were never read during data audit."
            ),
        },
    }


def compute_token_length_stats(
    lengths: Sequence[int],
    *,
    max_length: int = 128,
    add_special_tokens: bool = True,
    truncation: bool = False,
    percentile_method: str = "linear",
) -> dict[str, Any]:
    """Compute untruncated token-length statistics with explicit policy metadata."""
    if not lengths:
        raise ValueError("lengths must be non-empty.")
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in lengths):
        raise ValueError("All token lengths must be non-negative integers.")
    arr = np.asarray(lengths, dtype=np.int64)
    p50 = float(np.percentile(arr, 50, method=percentile_method))
    p95 = float(np.percentile(arr, 95, method=percentile_method))
    p99 = float(np.percentile(arr, 99, method=percentile_method))
    mean_val = float(np.mean(arr))
    if not all(math.isfinite(v) for v in (p50, p95, p99, mean_val)):
        raise ValueError("Non-finite token length summary statistic encountered.")
    return {
        "policy": {
            "add_special_tokens": add_special_tokens,
            "truncation": truncation,
            "max_length_limit": max_length,
            "percentile_method": percentile_method,
        },
        "count": int(arr.size),
        "min": int(np.min(arr)),
        "mean": round(mean_val, 4),
        "median": p50,
        "p95": p95,
        "p99": p99,
        "max": int(np.max(arr)),
        "count_gt_max_length": int(np.sum(arr > max_length)),
    }
