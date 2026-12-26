"""Shared synthetic OOS probe validation, overlap checks, and deterministic calib/eval splitting."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from audit_metrics import normalize_text
    from contracts_io import sha256_file, sha256_json
else:
    from .audit_metrics import normalize_text
    from .contracts_io import sha256_file, sha256_json

REQUIRED_COLUMNS: tuple[str, ...] = ("id", "text", "source", "subtype")
ALLOWED_SOURCE_PREFIXES = ("synthetic_",)
FAR_SUBTYPES = frozenset(
    {"far_unrelated", "far_gibberish", "far_commerce", "far_travel", "far_weather", "far_tech"}
)
NEAR_SUBTYPES = frozenset(
    {"near_loans", "near_investments", "near_crypto", "near_insurance", "near_tax", "near_branch"}
)


def load_oos_probe(path: Path | str) -> list[dict[str, str]]:
    """Load and validate ml/probes/oos_probe.csv (exact columns, unique IDs/texts, source tags)."""
    probe_path = Path(path)
    try:
        fh = probe_path.open("r", encoding="utf-8", newline="")
    except OSError as exc:
        raise OSError(f"Failed to open OOS probe CSV {probe_path}: {exc}") from exc
    with fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != REQUIRED_COLUMNS:
            raise ValueError(
                f"OOS probe columns must be exactly {list(REQUIRED_COLUMNS)}, got {reader.fieldnames!r}."
            )
        rows: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        seen_norm: set[str] = set()
        for line_num, raw in enumerate(reader, start=2):
            row = {col: (raw.get(col) or "").strip() for col in REQUIRED_COLUMNS}
            for col in REQUIRED_COLUMNS:
                if not row[col]:
                    raise ValueError(f"OOS probe line {line_num} has blank {col!r}.")
            if row["id"] in seen_ids:
                raise ValueError(f"Duplicate OOS probe id {row['id']!r} at line {line_num}.")
            if not row["source"].startswith(ALLOWED_SOURCE_PREFIXES):
                raise ValueError(
                    f"OOS probe source {row['source']!r} must carry synthetic_ provenance prefix."
                )
            if not (row["subtype"].startswith("far_") or row["subtype"].startswith("near_")):
                raise ValueError(
                    f"OOS probe subtype {row['subtype']!r} must start with 'far_' or 'near_'."
                )
            norm = normalize_text(row["text"])
            if norm in seen_norm:
                raise ValueError(f"Duplicate normalized OOS probe text at id={row['id']!r}.")
            seen_ids.add(row["id"])
            seen_norm.add(norm)
            rows.append(row)
    if len(rows) < 200:
        raise ValueError(f"OOS probe requires >=200 unique rows, got {len(rows)}.")
    has_far = any(r["subtype"].startswith("far_") for r in rows)
    has_near = any(r["subtype"].startswith("near_") for r in rows)
    if not (has_far and has_near):
        raise ValueError("OOS probe must include both far_ and near_ subtypes.")
    return rows


def check_probe_train_overlap(
    probe_rows: Sequence[dict[str, str]],
    train_texts: Sequence[str],
    train_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Reject any exact/normalized text overlap with training texts or ID collisions."""
    probe_ids = {r["id"] for r in probe_rows}
    if train_ids and (probe_ids & set(train_ids)):
        raise ValueError("OOS probe contains IDs colliding with training IDs.")
    train_norm = {normalize_text(t) for t in train_texts}
    overlap_ids = [r["id"] for r in probe_rows if normalize_text(r["text"]) in train_norm]
    if overlap_ids:
        raise ValueError(f"OOS probe overlaps training texts on ids: {overlap_ids[:10]}")
    return {
        "probe_rows": len(probe_rows),
        "train_rows_checked": len(train_texts),
        "overlap_count": 0,
        "test_compared": False,
    }


def _paraphrase_family_key(row: dict[str, str]) -> str:
    """Group rows by shared ID family stem (e.g. 'far_weather_001a'/'001b' -> 'far_weather_001')."""
    rid = row["id"]
    if rid and rid[-1].isalpha() and len(rid) > 1 and rid[-2].isdigit():
        return rid[:-1]
    return rid


def split_oos_probe(
    rows: Sequence[dict[str, str]],
    *,
    seed: int = 42,
    calib_fraction: float = 0.5,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Deterministically split probe into disjoint subtype-balanced probe_calib / probe_eval."""
    if not (0.2 <= calib_fraction <= 0.8):
        raise ValueError(f"calib_fraction must be in [0.2, 0.8], got {calib_fraction}.")
    by_subtype_family: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_subtype_family[row["subtype"]][_paraphrase_family_key(row)].append(row)

    calib: list[dict[str, str]] = []
    eval_rows: list[dict[str, str]] = []
    for subtype in sorted(by_subtype_family):
        families = sorted(
            by_subtype_family[subtype].items(),
            key=lambda kv: hashlib.sha256(f"{seed}:{subtype}:{kv[0]}".encode()).hexdigest(),
        )
        total_st = sum(len(members) for _fk, members in families)
        target_calib = round(total_st * calib_fraction)
        running = 0
        for _fk, members in families:
            ordered_members = sorted(members, key=lambda r: r["id"])
            if running < target_calib:
                calib.extend(ordered_members)
                running += len(ordered_members)
            else:
                eval_rows.extend(ordered_members)

    calib_ids = {r["id"] for r in calib}
    eval_ids = {r["id"] for r in eval_rows}
    if calib_ids & eval_ids:
        raise RuntimeError("probe_calib and probe_eval overlap.")
    if len(calib_ids) + len(eval_ids) != len(rows):
        raise RuntimeError("probe_calib U probe_eval does not cover all probe rows.")

    calib_sorted = sorted(calib, key=lambda r: r["id"])
    eval_sorted = sorted(eval_rows, key=lambda r: r["id"])
    meta = {
        "seed": seed,
        "calib_count": len(calib_sorted),
        "eval_count": len(eval_sorted),
        "calib_ids_sha256": sha256_json([r["id"] for r in calib_sorted]),
        "eval_ids_sha256": sha256_json([r["id"] for r in eval_sorted]),
    }
    return calib_sorted, eval_sorted, meta


def probe_file_sha256(path: Path | str) -> str:
    """Return lowercase SHA-256 digest of the frozen OOS probe CSV."""
    return sha256_file(path)
