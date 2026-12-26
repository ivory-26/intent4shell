"""Tests for contract v1.1.0 deterministic split delivery and canonical hash rules."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ml.src.contracts_io import atomic_write_json, load_json, sha256_json
from ml.src.data_audit import _resolve_git_sha, run_audit
from ml.src.split_guard import GuardedSplitLoader
from ml.src.splits import (
    DELIVERY_SPEC,
    EXPECTED_TEST_COUNT,
    EXPECTED_TRAIN_COUNT,
    SplitValidationError,
    build_compact_splits_contract,
    build_splits_manifest,
    compute_fold_assignment_sha256,
    compute_semantic_manifest_digest,
    validate_splits_manifest,
    verify_manifest_against_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LABEL_MAP_PATH = REPO_ROOT / "contracts" / "label_map.json"
SPLITS_SCHEMA_PATH = REPO_ROOT / "contracts" / "splits.schema.json"
BANKING77_CFG_PATH = REPO_ROOT / "ml" / "configs" / "banking77.yaml"
DATA_AUDIT_SCRIPT = REPO_ROOT / "ml" / "src" / "data_audit.py"

# Independent known-answer SHA-256 digests computed via stdlib hashlib outside production code.
KNOWN_UNSORTED_VAL_SHA = "c481be36abb18b8f2a918c5428fe3c2837387d176d7fd361a87b0e7de7157ac8"
KNOWN_SORTED_VAL_SHA = "c7f667047b34ba5ad82c18e915a75e99433b954a2d1ba0941e9564bc2b0a5680"
KNOWN_FOLD_DICT_SHA = "23b7d684ed029c059a112dc83af4ffee43f95664f9dbfa72522d7235551f6191"
KNOWN_OLD_FOLD_LIST_SHA = "a13050491dabc06394b2bc9a33e09f2bc58d88ce19c232f4890d7add65cb5f86"
KNOWN_FOLD0_SHA = "c35b3425415eb6d6c17cb3bf5b6a194bb8522cb001e9e97ae1b41a45e4f6985a"
KNOWN_TOY_MANIFEST_SHA = "08919ea8c1d8a3f773acb9fac53409a1afe40f63ad03308ecddceedd8e7991a8"


def _synthetic_train_data() -> tuple[list[str], list[int], str]:
    texts: list[str] = []
    labels: list[int] = []
    base, remainder = divmod(EXPECTED_TRAIN_COUNT, 77)
    for cls in range(77):
        count = base + (1 if cls < remainder else 0)
        for idx in range(count):
            texts.append(f"synthetic utterance {cls} item {idx}")
            labels.append(cls)
    return texts, labels, "e" * 64


@pytest.fixture(scope="module")
def full_and_compact() -> tuple[dict[str, Any], dict[str, Any]]:
    _texts, labels, _sha = _synthetic_train_data()
    full_manifest, _fit, _val = build_splits_manifest(
        labels,
        EXPECTED_TEST_COUNT,
        generated_at="2026-12-24T00:00:00Z",
        generated_by="generator-alpha",
        schema_path=SPLITS_SCHEMA_PATH,
    )
    compact_contract = build_compact_splits_contract(
        full_manifest,
        generated_at=None,
        schema_path=SPLITS_SCHEMA_PATH,
    )
    return full_manifest, compact_contract


def test_independent_known_answer_canonical_hashes() -> None:
    val_ids = ["banking77:train:00001", "banking77:train:00000"]
    assert sha256_json(val_ids) == KNOWN_UNSORTED_VAL_SHA
    assert sha256_json(sorted(val_ids)) == KNOWN_SORTED_VAL_SHA
    assert KNOWN_UNSORTED_VAL_SHA != KNOWN_SORTED_VAL_SHA

    folds_list = [
        {"fold": 4, "ids": ["banking77:train:00006"], "ids_sha256": "0" * 64},
        {"fold": 0, "ids": ["banking77:train:00002"], "ids_sha256": KNOWN_FOLD0_SHA},
        {"fold": 2, "ids": ["banking77:train:00004"], "ids_sha256": "2" * 64},
        {"fold": 1, "ids": ["banking77:train:00003"], "ids_sha256": "1" * 64},
        {"fold": 3, "ids": ["banking77:train:00005"], "ids_sha256": "3" * 64},
    ]
    assert sha256_json(folds_list[1]["ids"]) == KNOWN_FOLD0_SHA
    fa_digest = compute_fold_assignment_sha256(folds_list)
    assert fa_digest == KNOWN_FOLD_DICT_SHA
    assert fa_digest != KNOWN_OLD_FOLD_LIST_SHA

    toy_manifest: dict[str, Any] = {
        "schema_version": "1.1.0",
        "contract_version": "1.1.0",
        "status": "complete",
        "delivery": {"mode": "deterministic_regeneration"},
        "roles": {
            "val": {"ids": val_ids},
            "train_fit": {"ids": ["banking77:train:00002"]},
            "test": {"ids": ["banking77:test:00000"]},
        },
        "folds": {
            "folds": [
                {"fold": f["fold"], "ids": f["ids"]}
                for f in sorted(folds_list, key=lambda x: x["fold"])
            ]
        },
        "split_manifest_sha256": "f" * 64,
        "generated_at": "2026-12-24T00:00:00Z",
        "generated_by": "test-harness-1",
    }
    toy_subset = {
        "schema_version": "1.1.0",
        "contract_version": "1.1.0",
        "status": "complete",
        "delivery": {"mode": "deterministic_regeneration"},
        "roles": {"val": {"ids": val_ids}},
        "folds": {
            "folds": [
                {"fold": f["fold"], "ids": f["ids"]}
                for f in sorted(folds_list, key=lambda x: x["fold"])
            ]
        },
    }
    assert sha256_json(toy_subset) == KNOWN_TOY_MANIFEST_SHA
    d1 = compute_semantic_manifest_digest(toy_manifest)
    toy_manifest["generated_at"] = "2099-01-01T00:00:00Z"
    toy_manifest["generated_by"] = "completely-different-generator"
    toy_manifest["split_manifest_sha256"] = "a" * 64
    assert compute_semantic_manifest_digest(toy_manifest) == d1

    toy_manifest["delivery"] = {"mode": "other"}
    assert compute_semantic_manifest_digest(toy_manifest) != d1


def test_compact_and_complete_contract_forms_and_loader_rejection(
    full_and_compact: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    full_manifest, compact_contract = full_and_compact
    validate_splits_manifest(
        full_manifest, schema_path=SPLITS_SCHEMA_PATH, manifest_form="complete"
    )
    validate_splits_manifest(
        compact_contract, schema_path=SPLITS_SCHEMA_PATH, manifest_form="compact"
    )

    # Compact contract must be rejected everywhere a populated manifest is required.
    with pytest.raises(SplitValidationError, match="populated ids"):
        validate_splits_manifest(
            compact_contract, schema_path=SPLITS_SCHEMA_PATH, manifest_form="complete"
        )
    with pytest.raises(SplitValidationError, match="compact manifests are rejected"):
        compute_semantic_manifest_digest(compact_contract)
    with pytest.raises(SplitValidationError):
        GuardedSplitLoader(compact_contract, schema_path=SPLITS_SCHEMA_PATH)

    # Full manifest must be rejected as compact contract.
    with pytest.raises(SplitValidationError, match="must keep ids=null"):
        validate_splits_manifest(
            full_manifest, schema_path=SPLITS_SCHEMA_PATH, manifest_form="compact"
        )

    # Missing or invalid delivery metadata must fail both forms.
    missing_delivery = copy.deepcopy(full_manifest)
    missing_delivery.pop("delivery")
    with pytest.raises(SplitValidationError, match="delivery"):
        validate_splits_manifest(missing_delivery, schema_path=SPLITS_SCHEMA_PATH)

    bad_mode = copy.deepcopy(compact_contract)
    bad_mode["delivery"]["mode"] = "tracked_full_ids"
    with pytest.raises(SplitValidationError, match="delivery"):
        validate_splits_manifest(bad_mode, schema_path=SPLITS_SCHEMA_PATH, manifest_form="compact")


def test_semantic_digest_excludes_volatile_fields_only(
    full_and_compact: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    full_manifest, compact_contract = full_and_compact
    _texts, labels, _sha = _synthetic_train_data()
    regen, _fit, _val = build_splits_manifest(
        labels,
        EXPECTED_TEST_COUNT,
        generated_at="2027-06-01T12:00:00Z",
        generated_by="generator-beta",
        schema_path=SPLITS_SCHEMA_PATH,
    )
    assert regen["split_manifest_sha256"] == full_manifest["split_manifest_sha256"]
    assert regen["delivery"] == DELIVERY_SPEC
    verified = verify_manifest_against_contract(
        regen, compact_contract, schema_path=SPLITS_SCHEMA_PATH
    )
    assert len(verified) == 10

    # Changing any semantic field changes the manifest digest.
    mutated = copy.deepcopy(full_manifest)
    mutated["seed"] = 99
    assert compute_semantic_manifest_digest(mutated) != full_manifest["split_manifest_sha256"]


def test_verify_rejects_every_tampered_or_missing_expected_hash(
    full_and_compact: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    full_manifest, compact_contract = full_and_compact

    for role_name in ("val", "train_fit", "test"):
        bad = copy.deepcopy(compact_contract)
        bad["roles"][role_name]["ids_sha256"] = "0" * 64
        with pytest.raises(SplitValidationError, match=f"roles\\.{role_name}\\.ids_sha256"):
            verify_manifest_against_contract(full_manifest, bad, schema_path=SPLITS_SCHEMA_PATH)

        missing = copy.deepcopy(compact_contract)
        missing["roles"][role_name]["ids_sha256"] = None
        with pytest.raises(SplitValidationError, match=f"roles\\.{role_name}\\.ids_sha256"):
            verify_manifest_against_contract(full_manifest, missing, schema_path=SPLITS_SCHEMA_PATH)

    for fold_idx in range(5):
        bad = copy.deepcopy(compact_contract)
        bad["folds"]["folds"][fold_idx]["ids_sha256"] = "1" * 64
        with pytest.raises(
            SplitValidationError, match=f"folds\\.folds\\[{fold_idx}\\]\\.ids_sha256"
        ):
            verify_manifest_against_contract(full_manifest, bad, schema_path=SPLITS_SCHEMA_PATH)

        missing = copy.deepcopy(compact_contract)
        missing["folds"]["folds"][fold_idx]["ids_sha256"] = None
        with pytest.raises(
            SplitValidationError, match=f"folds\\.folds\\[{fold_idx}\\]\\.ids_sha256"
        ):
            verify_manifest_against_contract(full_manifest, missing, schema_path=SPLITS_SCHEMA_PATH)

    bad_fa = copy.deepcopy(compact_contract)
    bad_fa["folds"]["fold_assignment_sha256"] = "2" * 64
    with pytest.raises(SplitValidationError, match="folds\\.fold_assignment_sha256"):
        verify_manifest_against_contract(full_manifest, bad_fa, schema_path=SPLITS_SCHEMA_PATH)

    bad_root = copy.deepcopy(compact_contract)
    bad_root["split_manifest_sha256"] = "3" * 64
    with pytest.raises(SplitValidationError, match="split_manifest_sha256"):
        verify_manifest_against_contract(full_manifest, bad_root, schema_path=SPLITS_SCHEMA_PATH)

    bad_rev = copy.deepcopy(compact_contract)
    bad_rev["dataset"]["revision"] = "a" * 40
    with pytest.raises(SplitValidationError, match="revision mismatch"):
        verify_manifest_against_contract(full_manifest, bad_rev, schema_path=SPLITS_SCHEMA_PATH)

    bad_seed = copy.deepcopy(compact_contract)
    bad_seed["seed"] = 99
    with pytest.raises(SplitValidationError, match="Schema validation failed"):
        verify_manifest_against_contract(full_manifest, bad_seed, schema_path=SPLITS_SCHEMA_PATH)


def test_run_audit_preserves_outputs_on_contract_mismatch_and_blocks_overwrite(
    tmp_path: Path,
    full_and_compact: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    _full, compact_contract = full_and_compact
    label_map = load_json(LABEL_MAP_PATH)
    hf_names = [label_map["id2label"][str(i)] for i in range(77)]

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

    tampered_contract = copy.deepcopy(compact_contract)
    tampered_contract["roles"]["val"]["ids_sha256"] = "9" * 64
    tampered_path = tmp_path / "tampered.splits.json"
    atomic_write_json(tampered_path, tampered_contract)

    existing_splits = tmp_path / "artifacts" / "splits.json"
    existing_report = tmp_path / "artifacts" / "data_audit.json"
    existing_splits.parent.mkdir(parents=True)
    existing_splits.write_text('{"preserved_splits": true}\n', encoding="utf-8")
    existing_report.write_text('{"preserved_report": true}\n', encoding="utf-8")

    with pytest.raises(SplitValidationError, match="roles\\.val\\.ids_sha256"):
        run_audit(
            BANKING77_CFG_PATH,
            splits_out=existing_splits,
            report_out=existing_report,
            verify_contract=tampered_path,
            base_dir=REPO_ROOT,
            metadata_fetcher=fake_meta,
            train_reader=_synthetic_train_data,
            asset_verifier=fake_assets,
            length_encoder=lambda rows: [10 for _ in rows],
        )
    assert existing_splits.read_text(encoding="utf-8") == '{"preserved_splits": true}\n'
    assert existing_report.read_text(encoding="utf-8") == '{"preserved_report": true}\n'

    with pytest.raises(ValueError, match="Refusing to write complete split manifest"):
        run_audit(
            BANKING77_CFG_PATH,
            splits_out=REPO_ROOT / "contracts" / "splits.json",
            report_out=existing_report,
            verify_contract=tampered_path,
            base_dir=REPO_ROOT,
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        run_audit(
            BANKING77_CFG_PATH,
            splits_out=existing_splits,
            report_out=existing_report,
            verify_contract=tampered_path,
            write_compact_contract=tmp_path / "compact.json",
            base_dir=REPO_ROOT,
        )


def test_cli_flag_validation_and_git_sha_provenance(tmp_path: Path) -> None:
    # Mutually exclusive flags must fail non-zero via actual CLI invocation.
    proc_excl = subprocess.run(
        [
            sys.executable,
            str(DATA_AUDIT_SCRIPT),
            "--verify-contract",
            str(REPO_ROOT / "contracts" / "splits.json"),
            "--write-compact-contract",
            str(tmp_path / "out.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_excl.returncode != 0
    assert "not allowed with argument" in proc_excl.stderr

    # Refusing --out contracts/splits.json via actual CLI invocation.
    proc_overwrite = subprocess.run(
        [
            sys.executable,
            str(DATA_AUDIT_SCRIPT),
            "--config",
            str(BANKING77_CFG_PATH),
            "--out",
            str(REPO_ROOT / "contracts" / "splits.json"),
            "--verify-contract",
            str(REPO_ROOT / "contracts" / "splits.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_overwrite.returncode != 0
    assert "Refusing to write complete split manifest" in proc_overwrite.stderr

    # Non-git directory uses validated --git-sha or reports unavailable.
    sha_val = "a" * 40
    assert _resolve_git_sha(tmp_path, sha_val) == (sha_val, "provided_cli")
    assert _resolve_git_sha(tmp_path, None) == ("unknown", "unavailable")
    with pytest.raises(ValueError, match="40-char"):
        _resolve_git_sha(tmp_path, "not-a-sha")


@pytest.mark.parametrize("case", ["same", "tracked", "verify", "schema", "bootstrap", "config"])
def test_output_collisions_fail_before_download(tmp_path: Path, case: str) -> None:
    output = tmp_path / "splits.json"
    output.write_text("preserved", encoding="utf-8")
    args = {
        "same": {"splits_out": output, "report_out": tmp_path / "sub" / ".." / output.name},
        "tracked": {"report_out": REPO_ROOT / "contracts" / "splits.json"},
        "verify": {"report_out": output, "verify_contract": output},
        "schema": {"splits_out": SPLITS_SCHEMA_PATH},
        "bootstrap": {"write_compact_contract": LABEL_MAP_PATH},
        "config": {"report_out": BANKING77_CFG_PATH},
    }[case]

    def unexpected_fetch(*_args: Any) -> None:
        pytest.fail("A colliding output reached the data reader")

    with pytest.raises(ValueError, match=r"distinct files|cannot overwrite|cannot replace"):
        run_audit(BANKING77_CFG_PATH, metadata_fetcher=unexpected_fetch, **args)
    assert output.read_text(encoding="utf-8") == "preserved"


def test_split_manifest_version_pinned_to_tracked_contract(
    full_and_compact: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    """Keep split manifests pinned at 1.1.0 so ADR-0018 split_manifest_sha256 stays valid."""
    full_manifest, compact_manifest = full_and_compact
    tracked = load_json(REPO_ROOT / "contracts" / "splits.json")
    assert tracked["schema_version"] == tracked["contract_version"] == "1.1.0"
    assert full_manifest["schema_version"] == full_manifest["contract_version"] == "1.1.0"
    assert compact_manifest["schema_version"] == compact_manifest["contract_version"] == "1.1.0"
    validate_splits_manifest(
        full_manifest,
        schema_path=SPLITS_SCHEMA_PATH,
        manifest_form="complete",
        require_complete=True,
    )
    validate_splits_manifest(
        tracked,
        schema_path=SPLITS_SCHEMA_PATH,
        manifest_form="compact",
        require_complete=True,
    )
