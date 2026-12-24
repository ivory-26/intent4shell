"""BANKING77 train-only data audit, asset verification, and split manifest generator (Issue #2).

Usage from repo root:
    python ml/src/data_audit.py
    python ml/src/data_audit.py --config ml/configs/banking77.yaml --out contracts/splits.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from audit_metrics import audit_training_rows, compute_token_length_stats
    from contracts_io import (
        CONTRACT_VERSION,
        atomic_write_json,
        load_json,
        load_yaml_config,
        sha256_file,
        sha256_json,
        validate_banking77_config,
        validate_label_map,
        validate_queue_map,
        verify_hf_class_label_names,
    )
    from hf_assets import (
        compute_untruncated_lengths_from_tokenizer_json,
        download_train_only_parquet,
        fetch_dataset_metadata,
        read_train_parquet,
        verify_model_and_tokenizer_assets,
    )
    from splits import (
        EXPECTED_TEST_COUNT,
        EXPECTED_TRAIN_COUNT,
        build_splits_manifest,
    )
else:
    from .audit_metrics import audit_training_rows, compute_token_length_stats
    from .contracts_io import (
        CONTRACT_VERSION,
        atomic_write_json,
        load_json,
        load_yaml_config,
        sha256_file,
        sha256_json,
        validate_banking77_config,
        validate_label_map,
        validate_queue_map,
        verify_hf_class_label_names,
    )
    from .hf_assets import (
        compute_untruncated_lengths_from_tokenizer_json,
        download_train_only_parquet,
        fetch_dataset_metadata,
        read_train_parquet,
        verify_model_and_tokenizer_assets,
    )
    from .splits import (
        EXPECTED_TEST_COUNT,
        EXPECTED_TRAIN_COUNT,
        build_splits_manifest,
    )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(path_str: str, base_dir: Path) -> Path:
    candidate = Path(path_str)
    return candidate if candidate.is_absolute() else base_dir / candidate


def _git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if len(out) == 40 and all(ch in "0123456789abcdef" for ch in out):
            return out
    except (OSError, subprocess.CalledProcessError):
        pass
    return "unknown"


def _source_digest(src_dir: Path) -> str:
    entries: dict[str, str] = {}
    for py_file in sorted(src_dir.glob("*.py")):
        entries[py_file.name] = sha256_file(py_file)
    return sha256_json(entries)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_audit(
    config_path: Path,
    *,
    splits_out: Path | None = None,
    report_out: Path | None = None,
    cache_dir: Path | None = None,
    base_dir: Path | None = None,
    generated_at: str | None = None,
    metadata_fetcher: Any = None,
    train_reader: Any = None,
    asset_verifier: Any = None,
    length_encoder: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the full train-only audit, write outputs atomically, and return (manifest, report)."""
    root = base_dir or _repo_root()
    cfg = load_yaml_config(config_path)
    validate_banking77_config(cfg)

    label_map_path = _resolve_path(cfg["paths"]["label_map"], root)
    queue_map_path = _resolve_path(cfg["paths"]["queue_map"], root)
    schema_path = _resolve_path(cfg["paths"]["splits_schema"], root)
    out_splits_path = splits_out or _resolve_path(cfg["paths"]["splits_out"], root)
    out_report_path = report_out or _resolve_path(cfg["paths"]["audit_report_out"], root)
    work_cache = cache_dir or _resolve_path(cfg["paths"]["cache_dir"], root)

    label_map = load_json(label_map_path)
    queue_map = load_json(queue_map_path)
    id2label = validate_label_map(label_map)
    validate_queue_map(queue_map, label_map=label_map)

    ds_cfg = cfg["dataset"]
    fetcher = metadata_fetcher or fetch_dataset_metadata
    ds_meta = fetcher(ds_cfg["id"], ds_cfg["revision"])
    verify_hf_class_label_names(ds_meta["hf_class_label_names"], label_map)

    split_meta = ds_meta["split_counts_from_metadata"]
    if (
        split_meta.get("train") != EXPECTED_TRAIN_COUNT
        or split_meta.get("test") != EXPECTED_TEST_COUNT
    ):
        raise ValueError(f"Metadata split counts mismatch: {split_meta}")

    if train_reader is not None:
        texts, labels, train_file_sha = train_reader()
    else:
        work_cache.mkdir(parents=True, exist_ok=True)
        train_parquet = download_train_only_parquet(
            ds_cfg["id"], ds_cfg["revision"], ds_cfg["train_file"], work_cache
        )
        train_file_sha = sha256_file(train_parquet)
        texts, labels = read_train_parquet(train_parquet)

    if len(texts) != EXPECTED_TRAIN_COUNT or len(labels) != EXPECTED_TRAIN_COUNT:
        raise ValueError(
            f"Train row count mismatch: expected {EXPECTED_TRAIN_COUNT}, got {len(texts)}/{len(labels)}."
        )

    verifier = asset_verifier or (
        lambda m_cfg, t_cfg, c_dir: verify_model_and_tokenizer_assets(
            m_cfg, t_cfg, c_dir, download_weights=True
        )
    )
    assets = verifier(cfg["model"], cfg["tokenizer"], work_cache)

    tok_cfg = cfg["tokenizer"]
    tok_json_path = Path(assets["tokenizer"].pop("tokenizer_json_path"))
    encoder = length_encoder or (
        lambda rows: compute_untruncated_lengths_from_tokenizer_json(
            tok_json_path,
            rows,
            add_special_tokens=bool(tok_cfg.get("add_special_tokens", True)),
        )
    )
    safe_texts = [t if isinstance(t, str) else "" for t in texts]
    token_lengths = encoder(safe_texts)
    token_stats = compute_token_length_stats(
        token_lengths,
        max_length=int(cfg["max_length"]),
        add_special_tokens=bool(tok_cfg.get("add_special_tokens", True)),
        truncation=bool(tok_cfg.get("truncation", False)),
        percentile_method="linear",
    )

    ts = generated_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest, train_fit_idx, val_idx = build_splits_manifest(
        labels,
        int(split_meta["test"]),
        dataset_revision=ds_cfg["revision"],
        seed=int(cfg["seed"]),
        val_size=int(cfg["splits"]["val_size"]),
        n_folds=int(cfg["splits"]["n_folds"]),
        id_prefix=str(ds_cfg["id_prefix"]),
        generated_at=ts,
        schema_path=schema_path,
    )

    train_quality = audit_training_rows(
        texts,
        labels,
        id2label,
        train_fit_indices=train_fit_idx,
        val_indices=val_idx,
        expected_min=int(ds_cfg["expected_train_class_count_min"]),
        expected_max=int(ds_cfg["expected_train_class_count_max"]),
    )

    config_sha256 = sha256_file(config_path)
    dataset_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "dataset_id": ds_cfg["id"],
                "revision": ds_cfg["revision"],
                "train_file": ds_cfg["train_file"],
                "train_file_sha256": train_file_sha,
                "label_map_sha256": label_map["label_map_sha256"],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    report: dict[str, Any] = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "report_type": "data_audit",
        "provenance": "measured",
        "generated_at": ts,
        "git_sha": _git_sha(root),
        "source_digest_sha256": _source_digest(Path(__file__).resolve().parent),
        "config_sha256": config_sha256,
        "seed": int(cfg["seed"]),
        "dataset": {
            "id": ds_cfg["id"],
            "revision": ds_cfg["revision"],
            "license": ds_cfg["license"],
            "metadata_licenses": ds_meta["licenses"],
            "train_file": ds_cfg["train_file"],
            "train_file_sha256": train_file_sha,
            "train_rows_enumerated": len(texts),
            "test_rows_from_metadata_only": int(split_meta["test"]),
            "test_rows_downloaded_or_read": False,
            "dataset_fingerprint_sha256": dataset_fingerprint,
            "files_present_in_repo": ds_meta["files_present"],
        },
        "assets": assets,
        "contracts": {
            "label_map_sha256": label_map["label_map_sha256"],
            "queue_map_sha256": queue_map["queue_map_sha256"],
            "quirky_labels_verified": {
                "51": id2label["51"],
                "53": id2label["53"],
            },
            "label_queue_cardinality": {
                "id2label": 77,
                "label2id": 77,
                "intent_to_queue": 77,
                "queues": 8,
            },
        },
        "splits": {
            "status": manifest["status"],
            "counts": {
                "train_fit": len(train_fit_idx),
                "val": len(val_idx),
                "test_metadata_only": int(split_meta["test"]),
                "fold_sizes": [len(f["ids"]) for f in manifest["folds"]["folds"]],
            },
            "hashes": {
                "val_ids_sha256": manifest["roles"]["val"]["ids_sha256"],
                "train_fit_ids_sha256": manifest["roles"]["train_fit"]["ids_sha256"],
                "test_ids_sha256": manifest["roles"]["test"]["ids_sha256"],
                "fold_assignment_sha256": manifest["folds"]["fold_assignment_sha256"],
                "split_manifest_sha256": manifest["split_manifest_sha256"],
            },
            "semantic_digest_excludes": ["split_manifest_sha256", "generated_at"],
            "order_before_folds": cfg["splits"]["order_before_folds"],
            "id_format": f"{ds_cfg['id_prefix']}:<split>:<5-digit-zero-padded-index>",
        },
        "train_audit": train_quality,
        "token_lengths": {
            **token_stats,
            "expected_p99": int(ds_cfg["expected_token_length_p99"]),
            "expected_max": int(ds_cfg["expected_token_length_max"]),
            "matches_expected_p99": token_stats["p99"] == int(ds_cfg["expected_token_length_p99"]),
            "matches_expected_max": token_stats["max"] == int(ds_cfg["expected_token_length_max"]),
        },
        "checks": {
            "hf_labels_match_contract": True,
            "counts_match_10003_3080": True,
            "quirky_labels_exact": True,
            "zero_raw_messages_stored": True,
            "sealed_test_not_read": True,
            "splits_schema_valid": True,
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: _pkg_version(name)
                for name in (
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "pyarrow",
                    "huggingface_hub",
                    "tokenizers",
                    "transformers",
                    "torch",
                    "datasets",
                    "accelerate",
                    "optimum",
                    "optimum-onnx",
                    "onnx",
                    "onnxruntime",
                    "jsonschema",
                    "PyYAML",
                )
            },
        },
        "limitations": [
            "Official BANKING77 test split text and labels were not read; test count is metadata-derived only.",
            "Cross-split overlap audit covers train_fit vs val only; no cross-test text audit was performed.",
            "Duplicate text rows are reported via aggregate SHA-256 fingerprint counts without raw messages.",
            "Token length percentiles use numpy linear interpolation over untruncated sequences with special tokens.",
        ],
    }

    # Atomic writes ensure existing canonical files remain untouched if any check above raises.
    atomic_write_json(out_splits_path, manifest)
    atomic_write_json(out_report_path, report)
    return manifest, report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = _repo_root()
    parser = argparse.ArgumentParser(
        description="Run BANKING77 train-only data audit and build reproducible split manifest."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "ml" / "configs" / "banking77.yaml",
        help="Path to banking77 YAML configuration.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Override output path for the generated splits JSON manifest.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Override output path for the aggregate data_audit.json report.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override Hugging Face cache directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest, report = run_audit(
        args.config,
        splits_out=args.out,
        report_out=args.report_out,
        cache_dir=args.cache_dir,
    )
    print(
        f"data_audit: OK | status={manifest['status']} | "
        f"train={report['dataset']['train_rows_enumerated']} "
        f"(train_fit={report['splits']['counts']['train_fit']}, val={report['splits']['counts']['val']}) | "
        f"test_metadata={report['dataset']['test_rows_from_metadata_only']} | "
        f"tok_p99={report['token_lengths']['p99']} tok_max={report['token_lengths']['max']} | "
        f"split_manifest_sha256={manifest['split_manifest_sha256']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
