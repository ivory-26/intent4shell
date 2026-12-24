"""BANKING77 train-only data audit, asset verification, and split manifest generator (Issue #2).

Usage from repo root:
    python ml/src/data_audit.py
    python ml/src/data_audit.py --config ml/configs/banking77.yaml --out artifacts/splits.json --verify-contract contracts/splits.json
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
        SEMANTIC_DIGEST_EXCLUDED_FIELDS,
        build_compact_splits_contract,
        build_splits_manifest,
        validate_splits_manifest,
        verify_manifest_against_contract,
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
        SEMANTIC_DIGEST_EXCLUDED_FIELDS,
        build_compact_splits_contract,
        build_splits_manifest,
        validate_splits_manifest,
        verify_manifest_against_contract,
    )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(path_str: str, base_dir: Path) -> Path:
    candidate = Path(path_str)
    return candidate if candidate.is_absolute() else base_dir / candidate


def _is_hex40(value: str) -> bool:
    return len(value) == 40 and all(ch in "0123456789abcdef" for ch in value)


def _resolve_git_sha(repo_root: Path, provided_sha: str | None = None) -> tuple[str, str]:
    if provided_sha is not None and not _is_hex40(provided_sha):
        raise ValueError(f"--git-sha must be a 40-char lowercase hex SHA, got {provided_sha!r}.")
    detected: str | None = None
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if _is_hex40(out):
            detected = out
    except (OSError, subprocess.CalledProcessError):
        detected = None
    if detected is not None:
        if provided_sha is not None and provided_sha != detected:
            raise ValueError(
                f"Provided --git-sha {provided_sha} does not match git HEAD {detected}."
            )
        return detected, "git_rev_parse"
    if provided_sha is not None:
        return provided_sha, "provided_cli"
    return "unknown", "unavailable"


def _portable_path_label(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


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
    verify_contract: Path | None = None,
    write_compact_contract: Path | None = None,
    git_sha: str | None = None,
    cache_dir: Path | None = None,
    base_dir: Path | None = None,
    generated_at: str | None = None,
    metadata_fetcher: Any = None,
    train_reader: Any = None,
    asset_verifier: Any = None,
    length_encoder: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run train-only audit, verify hashes fail-fast, write outputs atomically, return (manifest, report)."""
    if verify_contract is not None and write_compact_contract is not None:
        raise ValueError("--verify-contract and --write-compact-contract are mutually exclusive.")
    root = base_dir or _repo_root()
    cfg = load_yaml_config(config_path)
    validate_banking77_config(cfg)

    label_map_path = _resolve_path(cfg["paths"]["label_map"], root)
    queue_map_path = _resolve_path(cfg["paths"]["queue_map"], root)
    schema_path = _resolve_path(cfg["paths"]["splits_schema"], root)
    out_splits_path = splits_out or _resolve_path(cfg["paths"]["splits_out"], root)
    out_report_path = report_out or _resolve_path(cfg["paths"]["audit_report_out"], root)
    work_cache = cache_dir or _resolve_path(cfg["paths"]["cache_dir"], root)
    tracked_default_contract = (root / "contracts" / "splits.json").resolve()

    if out_splits_path.resolve() == tracked_default_contract or (
        out_splits_path.as_posix().endswith("contracts/splits.json")
    ):
        raise ValueError(
            "Refusing to write complete split manifest to tracked contracts/splits.json."
        )

    # Resolve aliases before any network request or write, including bootstrap mode.
    splits_target = out_splits_path.resolve()
    report_target = out_report_path.resolve()
    contract_target = (
        verify_contract or _resolve_path(cfg["paths"]["splits_contract"], root)
    ).resolve()
    if splits_target == report_target:
        raise ValueError("--out and --report-out must be distinct files.")
    inputs = {
        config_path.resolve(),
        label_map_path.resolve(),
        queue_map_path.resolve(),
        schema_path.resolve(),
    }
    protected = inputs | {tracked_default_contract, contract_target}
    contracts_dir = tracked_default_contract.parent
    for option, target in (("--out", splits_target), ("--report-out", report_target)):
        if target in protected or target.is_relative_to(contracts_dir):
            raise ValueError(f"{option} cannot overwrite an input or a tracked contract: {target}")
    if write_compact_contract is not None:
        bootstrap = write_compact_contract.resolve()
        if bootstrap in inputs or (
            bootstrap.is_relative_to(contracts_dir) and bootstrap != tracked_default_contract
        ):
            raise ValueError(
                "--write-compact-contract cannot replace an unrelated contract or input."
            )

    contract_path: Path | None = None
    contract_manifest: dict[str, Any] | None = None
    if write_compact_contract is not None:
        if write_compact_contract.resolve() in (
            out_splits_path.resolve(),
            out_report_path.resolve(),
        ):
            raise ValueError("--write-compact-contract must differ from --out and --report-out.")
    else:
        contract_path = verify_contract or _resolve_path(cfg["paths"]["splits_contract"], root)
        contract_manifest = load_json(contract_path)
        validate_splits_manifest(
            contract_manifest,
            schema_path=schema_path,
            require_complete=True,
            enforce_role_policies=True,
            manifest_form="compact",
            id_prefix=str(cfg["dataset"]["id_prefix"]),
            expected_revision=str(cfg["dataset"]["revision"]),
        )

    resolved_git_sha, git_sha_source = _resolve_git_sha(root, git_sha)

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

    verified_against_contract = False
    compact_to_write: dict[str, Any] | None = None
    if write_compact_contract is not None:
        compact_to_write = build_compact_splits_contract(
            manifest,
            generated_at=None,
            schema_path=schema_path,
            id_prefix=str(ds_cfg["id_prefix"]),
            expected_revision=str(ds_cfg["revision"]),
        )
    else:
        assert contract_manifest is not None
        verify_manifest_against_contract(
            manifest,
            contract_manifest,
            schema_path=schema_path,
            id_prefix=str(ds_cfg["id_prefix"]),
            expected_revision=str(ds_cfg["revision"]),
        )
        verified_against_contract = True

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
        "git_sha": resolved_git_sha,
        "git_sha_source": git_sha_source,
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
            "delivery_mode": manifest["delivery"]["mode"],
            "hash_spec_version": CONTRACT_VERSION,
            "verified_against_contract": verified_against_contract,
            "contract_path": (
                _portable_path_label(contract_path, root) if contract_path is not None else None
            ),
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
                "fold_ids_sha256": {
                    str(f["fold"]): f["ids_sha256"]
                    for f in sorted(manifest["folds"]["folds"], key=lambda x: x["fold"])
                },
                "fold_assignment_sha256": manifest["folds"]["fold_assignment_sha256"],
                "split_manifest_sha256": manifest["split_manifest_sha256"],
            },
            "semantic_digest_excludes": list(SEMANTIC_DIGEST_EXCLUDED_FIELDS),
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
            "contract_hashes_verified": verified_against_contract,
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
    if compact_to_write is not None and write_compact_contract is not None:
        atomic_write_json(write_compact_contract, compact_to_write)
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
        help="Output path for the complete generated splits JSON manifest (default: artifacts/splits.json).",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Override output path for the aggregate data_audit.json report.",
    )
    contract_group = parser.add_mutually_exclusive_group()
    contract_group.add_argument(
        "--verify-contract",
        type=Path,
        default=None,
        help="Read-only compact tracked splits contract to verify all 10 expected hashes against.",
    )
    contract_group.add_argument(
        "--write-compact-contract",
        type=Path,
        default=None,
        help="Bootstrap only: write compact tracked splits contract (ids=null, status=complete).",
    )
    parser.add_argument(
        "--git-sha",
        type=str,
        default=None,
        help="Optional 40-char lowercase Git commit SHA when running outside a .git worktree.",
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
        verify_contract=args.verify_contract,
        write_compact_contract=args.write_compact_contract,
        git_sha=args.git_sha,
        cache_dir=args.cache_dir,
    )
    mode = (
        "write_compact"
        if args.write_compact_contract is not None
        else f"verified={report['splits']['verified_against_contract']}"
    )
    print(
        f"data_audit: OK | status={manifest['status']} | {mode} | "
        f"train={report['dataset']['train_rows_enumerated']} "
        f"(train_fit={report['splits']['counts']['train_fit']}, val={report['splits']['counts']['val']}) | "
        f"test_metadata={report['dataset']['test_rows_from_metadata_only']} | "
        f"tok_p99={report['token_lengths']['p99']} tok_max={report['token_lengths']['max']} | "
        f"split_manifest_sha256={manifest['split_manifest_sha256']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
