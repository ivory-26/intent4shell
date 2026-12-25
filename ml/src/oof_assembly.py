"""Fold-holdout NPZ verification and canonical [9003, 77] OOF table assembly (Issue #4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import (
        EXPECTED_NUM_LABELS,
        EXPECTED_QUIRKY_LABELS,
        atomic_write_json,
        load_json,
        sha256_file,
        sha256_json,
    )
    from split_guard import GuardedSplitLoader, SplitAccessError
else:
    from .contracts_io import (
        EXPECTED_NUM_LABELS,
        EXPECTED_QUIRKY_LABELS,
        atomic_write_json,
        load_json,
        sha256_file,
        sha256_json,
    )
    from .split_guard import GuardedSplitLoader, SplitAccessError

REQUIRED_NPZ_KEYS = frozenset({"logits", "labels", "ids", "label_names"})
REQUIRED_PROVENANCE_KEYS = (
    "config_hash",
    "split_manifest_sha256",
    "source_digest_sha256",
    "train_parquet_sha256",
    "environment_sha256",
)


class OOFIntegrityError(ValueError):
    """Raised when fold archives, provenance, or soup members violate integrity or leakage rules."""


def _verify_label_names(label_names: Sequence[str], id2label: Mapping[str, str]) -> None:
    expected = [id2label[str(i)] for i in range(len(id2label))]
    actual = [str(x) for x in label_names]
    if actual != expected:
        raise OOFIntegrityError("Archive label_names order/content does not match label_map.json.")
    if len(expected) == EXPECTED_NUM_LABELS:
        for idx_str, quirky in EXPECTED_QUIRKY_LABELS.items():
            if actual[int(idx_str)] != quirky:
                raise OOFIntegrityError(
                    f"Quirky label mismatch at index {idx_str}: {actual[int(idx_str)]!r}."
                )


def verify_and_load_fold_archive(
    npz_path: Path | str,
    *,
    expected_fold: int,
    expected_ids: Sequence[str],
    expected_labels: Mapping[str, int] | None,
    id2label: Mapping[str, str],
    expected_epoch: int = 3,
    expected_hashes: Mapping[str, str] | None = None,
    summary_path: Path | str | None = None,
    num_labels: int = EXPECTED_NUM_LABELS,
) -> dict[str, Any]:
    """Load one fold-holdout NPZ archive strictly and cross-check metadata, hashes, and summary."""
    archive_path = Path(npz_path)
    meta_path = archive_path.with_suffix(".meta.json")
    if not archive_path.is_file():
        raise FileNotFoundError(f"Missing fold archive: {archive_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing fold archive metadata sidecar: {meta_path}")

    meta = load_json(meta_path)
    if not isinstance(meta, dict):
        raise OOFIntegrityError(f"Archive metadata must be a JSON object: {meta_path}")
    actual_sha = sha256_file(archive_path)
    if meta.get("sha256") != actual_sha:
        raise OOFIntegrityError(
            f"Archive SHA-256 mismatch for {archive_path.name}: "
            f"meta={meta.get('sha256')!r}, actual={actual_sha!r}."
        )
    if meta.get("smoke") is True:
        raise OOFIntegrityError(f"Refusing smoke archive for OOF assembly: {archive_path.name}.")
    if meta.get("fold") != expected_fold or isinstance(meta.get("fold"), bool):
        raise OOFIntegrityError(
            f"Archive fold mismatch: expected={expected_fold}, got={meta.get('fold')!r}."
        )
    if meta.get("epoch") != expected_epoch or isinstance(meta.get("epoch"), bool):
        raise OOFIntegrityError(
            f"Archive epoch mismatch: expected={expected_epoch}, got={meta.get('epoch')!r}."
        )
    if meta.get("num_labels") != num_labels:
        raise OOFIntegrityError(
            f"Archive num_labels mismatch: expected={num_labels}, got={meta.get('num_labels')!r}."
        )
    if meta.get("n_rows") != len(expected_ids):
        raise OOFIntegrityError(
            f"Archive n_rows mismatch: expected={len(expected_ids)}, got={meta.get('n_rows')!r}."
        )

    with np.load(archive_path, allow_pickle=False) as data:
        keys = set(data.files)
        if not REQUIRED_NPZ_KEYS.issubset(keys):
            raise OOFIntegrityError(
                f"Archive missing required keys {sorted(REQUIRED_NPZ_KEYS - keys)}."
            )
        logits = np.asarray(data["logits"], dtype=np.float32)
        labels = np.asarray(data["labels"], dtype=np.int64)
        ids = [str(x) for x in data["ids"].tolist()]
        label_names = [str(x) for x in data["label_names"].tolist()]

    if logits.ndim != 2 or logits.shape != (len(expected_ids), num_labels):
        raise OOFIntegrityError(
            f"Logits shape mismatch: expected=({len(expected_ids)}, {num_labels}), got={logits.shape}."
        )
    if not np.all(np.isfinite(logits)):
        raise OOFIntegrityError(f"Non-finite values in fold {expected_fold} logits.")
    if labels.shape != (len(expected_ids),):
        raise OOFIntegrityError("Labels shape mismatch in fold archive.")
    if np.any((labels < 0) | (labels >= num_labels)):
        raise OOFIntegrityError("Out-of-range integer label in fold archive.")
    _verify_label_names(label_names, id2label)

    if len(ids) != len(set(ids)):
        raise OOFIntegrityError(f"Duplicate IDs in fold {expected_fold} archive.")
    exp_ids_list = list(expected_ids)
    if ids != exp_ids_list:
        if set(ids) != set(exp_ids_list):
            raise OOFIntegrityError(f"Fold {expected_fold} IDs do not match expected holdout set.")
        raise OOFIntegrityError(
            f"Fold {expected_fold} IDs are permuted relative to canonical holdout order."
        )
    if expected_labels is not None:
        for sid, lbl in zip(ids, labels.tolist(), strict=True):
            if sid not in expected_labels or int(expected_labels[sid]) != int(lbl):
                raise OOFIntegrityError(f"Label mismatch for {sid!r} in fold {expected_fold}.")

    meta_prov = meta.get("provenance_hashes") or {}
    if not isinstance(meta_prov, Mapping):
        raise OOFIntegrityError("Archive provenance_hashes must be a JSON object.")
    if "config_hash" in meta_prov and meta.get("config_hash") != meta_prov.get("config_hash"):
        raise OOFIntegrityError("Archive config_hash does not match provenance_hashes.config_hash.")
    if expected_hashes:
        for key, exp_val in expected_hashes.items():
            got_val = meta_prov.get(key, meta.get(key))
            if got_val != exp_val:
                raise OOFIntegrityError(
                    f"Archive provenance mismatch on {key}: expected={exp_val!r}, got={got_val!r}."
                )

    run_key = meta_prov.get("run_key", meta.get("run_key"))
    if summary_path is not None:
        summary = load_json(summary_path)
        if not isinstance(summary, dict):
            raise OOFIntegrityError(f"Run summary must be a JSON object: {summary_path}")
        if summary.get("smoke") is True:
            raise OOFIntegrityError("Refusing smoke run summary for OOF assembly.")
        if summary.get("selection") != "fixed_final":
            raise OOFIntegrityError(
                f"Fold run must use selection='fixed_final', got {summary.get('selection')!r}."
            )
        if (
            summary.get("best_epoch") != expected_epoch
            or summary.get("epochs_completed") != expected_epoch
        ):
            raise OOFIntegrityError(
                f"Fold run must finish and select fixed epoch {expected_epoch}."
            )
        if run_key is not None and summary.get("run_key") != run_key:
            raise OOFIntegrityError("Archive metadata run_key does not match run summary.")
        run_key = summary.get("run_key")
        prov = summary.get("provenance_hashes") or {}
        if expected_hashes:
            for key, exp_val in expected_hashes.items():
                if prov.get(key) != exp_val:
                    raise OOFIntegrityError(
                        f"Summary provenance mismatch on {key}: expected={exp_val!r}, got={prov.get(key)!r}."
                    )
        for key in REQUIRED_PROVENANCE_KEYS:
            meta_val = meta_prov.get(key, meta.get(key))
            if key in prov and meta_val is not None and meta_val != prov[key]:
                raise OOFIntegrityError(f"Archive vs summary mismatch on {key}.")

    return {
        "fold": expected_fold,
        "epoch": expected_epoch,
        "run_key": run_key,
        "archive_path": str(archive_path),
        "archive_sha256": actual_sha,
        "ids": ids,
        "labels": labels,
        "logits": logits,
        "meta": meta,
    }


def assemble_canonical_oof(
    loader: GuardedSplitLoader,
    fold_records: Mapping[int, Mapping[str, Any]],
    *,
    id2label: Mapping[str, str],
    recipe_name: str,
    config_hash: str,
    out_dir: Path | str | None = None,
    num_labels: int = EXPECTED_NUM_LABELS,
) -> dict[str, Any]:
    """Assemble five verified fold-holdout archives into one canonical [9003, 77] OOF table."""
    if sorted(fold_records.keys()) != [0, 1, 2, 3, 4]:
        raise OOFIntegrityError(
            f"OOF assembly requires exactly folds 0..4, got {sorted(fold_records.keys())}."
        )
    fold_to_ids = {f: list(fold_records[f]["ids"]) for f in range(5)}
    loader.verify_oof_prediction_provenance(fold_to_ids, require_full_coverage=True)

    # Canonical train_fit order via loader (read-only ID enumeration, no test/val access).
    canonical_ids = list(
        loader.load_examples("oof_calibration", lambda req_ids: [{"id": s} for s in req_ids])
    )
    ordered_ids = [r["id"] for r in canonical_ids]
    id_to_row = {sid: idx for idx, sid in enumerate(ordered_ids)}
    n_total = len(ordered_ids)

    logits_out = np.empty((n_total, num_labels), dtype=np.float32)
    labels_out = np.full(n_total, -1, dtype=np.int64)
    folds_out = np.full(n_total, -1, dtype=np.int64)
    filled = np.zeros(n_total, dtype=bool)
    producers: list[dict[str, Any]] = []

    for fold in range(5):
        fit_ids, holdout_ids = loader.get_fold_ids(fold)
        rec = fold_records[fold]
        rec_ids = list(rec["ids"])
        rec_labels = np.asarray(rec["labels"], dtype=np.int64)
        rec_logits = np.asarray(rec["logits"], dtype=np.float32)
        if set(rec_ids) & set(fit_ids):
            raise SplitAccessError(f"Fold {fold} archive contains in-fold fit IDs (leakage).")
        if set(rec_ids) != set(holdout_ids):
            raise OOFIntegrityError(f"Fold {fold} IDs mismatch canonical holdout set.")
        if rec_logits.shape != (len(rec_ids), num_labels) or not np.all(np.isfinite(rec_logits)):
            raise OOFIntegrityError(f"Fold {fold} logits malformed or non-finite.")

        for sid, lbl, row_vec in zip(rec_ids, rec_labels.tolist(), rec_logits, strict=True):
            pos = id_to_row[sid]
            if filled[pos]:
                raise OOFIntegrityError(f"Duplicate OOF prediction assigned to {sid!r}.")
            logits_out[pos] = row_vec
            labels_out[pos] = lbl
            folds_out[pos] = fold
            filled[pos] = True

        producers.append(
            {
                "fold": fold,
                "epoch": int(rec.get("epoch", 3)),
                "run_key": rec.get("run_key"),
                "archive_sha256": rec.get("archive_sha256"),
                "n_fit": len(fit_ids),
                "fit_ids_sha256": sha256_json(list(fit_ids)),
                "n_holdout": len(holdout_ids),
                "holdout_ids_sha256": sha256_json(list(holdout_ids)),
            }
        )

    if not np.all(filled) or np.any(labels_out < 0) or np.any(folds_out < 0):
        raise OOFIntegrityError("Incomplete OOF coverage after assembly.")

    provenance = {
        "recipe_name": recipe_name,
        "config_hash": config_hash,
        "split_manifest_sha256": loader.split_manifest_sha256,
        "n_rows": n_total,
        "num_labels": num_labels,
        "ids_sha256": sha256_json(ordered_ids),
        "labels_sha256": sha256_json(labels_out.tolist()),
        "label_order_sha256": sha256_json([id2label[str(i)] for i in range(num_labels)]),
        "producers": producers,
    }
    provenance["provenance_sha256"] = sha256_json(provenance)

    if out_dir is not None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        npz_file = target / "oof_logits.npz"
        np.savez_compressed(
            npz_file,
            logits=logits_out,
            labels=labels_out,
            ids=np.asarray(ordered_ids, dtype=str),
            folds=folds_out,
            label_names=np.asarray([id2label[str(i)] for i in range(num_labels)], dtype=str),
        )
        provenance["oof_npz_sha256"] = sha256_file(npz_file)
        atomic_write_json(target / "oof_provenance.json", provenance)

    return {
        "ids": ordered_ids,
        "labels": labels_out,
        "folds": folds_out,
        "logits": logits_out,
        "provenance": provenance,
    }
