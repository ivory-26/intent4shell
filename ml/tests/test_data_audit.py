"""Offline CPU unit tests for audit metrics and data_audit.py orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ml.src.audit_metrics import audit_training_rows, compute_token_length_stats
from ml.src.contracts_io import load_json, validate_label_map
from ml.src.data_audit import run_audit
from ml.src.splits import EXPECTED_TEST_COUNT, EXPECTED_TRAIN_COUNT, validate_splits_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
LABEL_MAP_PATH = REPO_ROOT / "contracts" / "label_map.json"
SPLITS_SCHEMA_PATH = REPO_ROOT / "contracts" / "splits.schema.json"
BANKING77_CFG_PATH = REPO_ROOT / "ml" / "configs" / "banking77.yaml"


def _mock_train_data() -> tuple[list[str], list[int], str]:
    texts: list[str] = []
    labels: list[int] = []
    base, remainder = divmod(EXPECTED_TRAIN_COUNT, 77)
    counts = [base + (1 if cls < remainder else 0) for cls in range(77)]
    for cls, count in enumerate(counts):
        for j in range(count):
            texts.append(f"sample message class {cls} row {j}")
            labels.append(cls)
    # Inject one exact duplicate, one normalized duplicate with conflicting label, and one blank.
    texts[5] = texts[0]
    texts[6] = "  " + texts[0].upper() + "  "
    labels[6] = 1
    texts[7] = "   "
    return texts, labels, "b" * 64


def test_audit_training_rows_and_no_raw_text_leak() -> None:
    id2label = validate_label_map(load_json(LABEL_MAP_PATH))
    texts = [
        "secret_raw_alpha",
        "secret_raw_alpha",
        "  SECRET_RAW_ALPHA  ",
        "unique_beta",
        "   ",
    ]
    labels = [0, 0, 1, 2, 3]
    result = audit_training_rows(
        texts,
        labels,
        id2label,
        train_fit_indices=[0, 1, 3, 4],
        val_indices=[2],
        expected_min=1,
        expected_max=2,
    )
    serialized = json.dumps(result)
    assert "secret_raw_alpha" not in serialized
    assert "unique_beta" not in serialized
    assert result["malformed_rows"]["blank_text_count"] == 1
    assert result["duplicates"]["exact"]["duplicate_groups"] == 1
    assert result["duplicates"]["normalized"]["conflicting_label_groups"] == 1
    assert result["train_fit_val_overlap"]["exact_text"]["unique_shared_fingerprints"] == 0
    assert result["train_fit_val_overlap"]["normalized_text"]["unique_shared_fingerprints"] == 1
    assert result["train_fit_val_overlap"]["cross_test_text_audit_performed"] is False


def test_token_length_stats_policy_and_percentiles() -> None:
    lengths = [5, 10, 20, 50, 128, 140]
    stats = compute_token_length_stats(
        lengths, max_length=128, add_special_tokens=True, truncation=False
    )
    assert stats["count"] == 6
    assert stats["min"] == 5
    assert stats["max"] == 140
    assert stats["count_gt_max_length"] == 1
    assert stats["policy"]["add_special_tokens"] is True
    assert stats["policy"]["truncation"] is False
    assert stats["policy"]["percentile_method"] == "linear"
    with pytest.raises(ValueError, match="non-empty"):
        compute_token_length_stats([])


def test_audit_training_rows_counts_malformed_and_invalid_labels() -> None:
    id2label = validate_label_map(load_json(LABEL_MAP_PATH))
    res = audit_training_rows(
        [None, "   ", "ok text"],
        [0, True, 99],
        id2label,
        train_fit_indices=[0, 1],
        val_indices=[2],
        expected_min=0,
        expected_max=1,
    )
    assert res["malformed_rows"] == {
        "non_string_text_count": 1,
        "blank_text_count": 1,
        "invalid_label_count": 2,
    }


def test_run_audit_end_to_end_reproducible_and_atomic(tmp_path: Path) -> None:
    label_map = load_json(LABEL_MAP_PATH)
    id2label = validate_label_map(label_map)
    hf_names = [id2label[str(i)] for i in range(77)]

    def fake_meta(_ds_id: str, rev: str) -> dict[str, Any]:
        return {
            "id": "PolyAI/banking77",
            "revision": rev,
            "licenses": ["cc-by-4.0"],
            "split_counts_from_metadata": {
                "train": EXPECTED_TRAIN_COUNT,
                "test": EXPECTED_TEST_COUNT,
            },
            "hf_class_label_names": hf_names,
            "files_present": ["data/train-00000-of-00001.parquet"],
        }

    def fake_assets(_m: dict[str, Any], _t: dict[str, Any], _c: Path) -> dict[str, Any]:
        return {
            "model": {
                "id": "distilbert/distilbert-base-uncased",
                "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
                "files": {},
            },
            "tokenizer": {
                "id": "distilbert/distilbert-base-uncased",
                "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
                "files": {},
                "tokenizer_json_path": str(tmp_path / "tokenizer.json"),
            },
        }

    def fake_lengths(rows: list[str]) -> list[int]:
        return [max(2, len(r.split()) + 2) for r in rows]

    out1_s = tmp_path / "r1" / "splits.json"
    out1_r = tmp_path / "r1" / "audit.json"
    compact_contract = tmp_path / "contracts" / "splits.json"
    out2_s = tmp_path / "r2" / "splits.json"
    out2_r = tmp_path / "r2" / "audit.json"

    m1, r1 = run_audit(
        BANKING77_CFG_PATH,
        splits_out=out1_s,
        report_out=out1_r,
        write_compact_contract=compact_contract,
        base_dir=REPO_ROOT,
        generated_at="2026-12-24T01:00:00Z",
        metadata_fetcher=fake_meta,
        train_reader=_mock_train_data,
        asset_verifier=fake_assets,
        length_encoder=fake_lengths,
    )
    m2, r2 = run_audit(
        BANKING77_CFG_PATH,
        splits_out=out2_s,
        report_out=out2_r,
        verify_contract=compact_contract,
        base_dir=REPO_ROOT,
        generated_at="2026-12-24T02:00:00Z",
        metadata_fetcher=fake_meta,
        train_reader=_mock_train_data,
        asset_verifier=fake_assets,
        length_encoder=fake_lengths,
    )

    validate_splits_manifest(m1, schema_path=SPLITS_SCHEMA_PATH, manifest_form="complete")
    validate_splits_manifest(
        load_json(compact_contract), schema_path=SPLITS_SCHEMA_PATH, manifest_form="compact"
    )
    assert r1["splits"]["verified_against_contract"] is False
    assert r2["splits"]["verified_against_contract"] is True
    assert r2["checks"]["contract_hashes_verified"] is True
    assert m1["split_manifest_sha256"] == m2["split_manifest_sha256"]
    assert m1["folds"] == m2["folds"]
    assert r1["splits"]["hashes"] == r2["splits"]["hashes"]
    assert r1["dataset"]["test_rows_downloaded_or_read"] is False
    assert "sample message class" not in out1_r.read_text(encoding="utf-8")

    # Failure must not overwrite an existing output file (atomic safety).
    sentinel_path = tmp_path / "protected" / "splits.json"
    sentinel_path.parent.mkdir(parents=True)
    sentinel_path.write_text('{"sentinel": true}\n', encoding="utf-8")

    def bad_meta(_ds_id: str, rev: str) -> dict[str, Any]:
        names = list(hf_names)
        names[51] = "refund_not_showing_up"
        return {
            "id": "PolyAI/banking77",
            "revision": rev,
            "licenses": ["cc-by-4.0"],
            "split_counts_from_metadata": {
                "train": EXPECTED_TRAIN_COUNT,
                "test": EXPECTED_TEST_COUNT,
            },
            "hf_class_label_names": names,
            "files_present": [],
        }

    with pytest.raises(ValueError, match="Label mismatch"):
        run_audit(
            BANKING77_CFG_PATH,
            splits_out=sentinel_path,
            report_out=tmp_path / "protected" / "audit.json",
            verify_contract=compact_contract,
            base_dir=REPO_ROOT,
            metadata_fetcher=bad_meta,
            train_reader=_mock_train_data,
            asset_verifier=fake_assets,
            length_encoder=fake_lengths,
        )
    assert sentinel_path.read_text(encoding="utf-8") == '{"sentinel": true}\n'
