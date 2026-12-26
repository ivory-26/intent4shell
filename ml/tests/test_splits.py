"""Offline CPU unit tests for contracts I/O, split invariants, and GuardedSplitLoader."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from ml.src.contracts_io import (
    EXPECTED_MODEL_ID,
    ContractValidationError,
    atomic_write_json,
    load_json,
    load_yaml_config,
    sha256_json,
    validate_banking77_config,
    validate_ingest_config,
    validate_label_map,
    validate_queue_map,
    verify_hf_class_label_names,
)
from ml.src.split_guard import (
    PURPOSE_TO_FOLD_PART,
    GuardedSplitLoader,
    SplitAccessError,
)
from ml.src.splits import (
    EXPECTED_TEST_COUNT,
    EXPECTED_TRAIN_COUNT,
    ROLE_POLICIES,
    SplitValidationError,
    build_compact_splits_contract,
    build_splits_manifest,
    compute_fold_assignment_sha256,
    compute_semantic_manifest_digest,
    compute_stratified_split_indices,
    make_source_id,
    parse_source_id,
    validate_splits_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LABEL_MAP_PATH = REPO_ROOT / "contracts" / "label_map.json"
QUEUE_MAP_PATH = REPO_ROOT / "contracts" / "queue_map.json"
SPLITS_CONTRACT_PATH = REPO_ROOT / "contracts" / "splits.json"
SPLITS_SCHEMA_PATH = REPO_ROOT / "contracts" / "splits.schema.json"
BANKING77_CFG_PATH = REPO_ROOT / "ml" / "configs" / "banking77.yaml"
INGEST_CFG_PATH = REPO_ROOT / "ml" / "configs" / "ingest.yaml"


def _synthetic_train_labels() -> list[int]:
    """Build deterministic 10,003-row imbalanced 77-class labels matching production counts."""
    base, remainder = divmod(EXPECTED_TRAIN_COUNT, 77)
    counts = [base + (1 if cls < remainder else 0) for cls in range(77)]
    labels: list[int] = []
    for cls, count in enumerate(counts):
        labels.extend([cls] * count)
    assert len(labels) == EXPECTED_TRAIN_COUNT
    return labels


@pytest.fixture(scope="module")
def synthetic_manifest() -> dict[str, Any]:
    manifest, _fit_idx, _val_idx = build_splits_manifest(
        _synthetic_train_labels(),
        EXPECTED_TEST_COUNT,
        generated_at="2026-12-24T00:00:00Z",
        schema_path=SPLITS_SCHEMA_PATH,
    )
    return manifest


@pytest.fixture(scope="module")
def synthetic_contract(
    synthetic_manifest: dict[str, Any], tmp_path_factory: pytest.TempPathFactory
) -> Path:
    path = tmp_path_factory.mktemp("fixture") / "splits.json"
    atomic_write_json(path, build_compact_splits_contract(synthetic_manifest))
    return path


def test_loader_rejects_stale_but_internally_consistent_fold_data(
    synthetic_manifest: dict[str, Any], synthetic_contract: Path
) -> None:
    stale = copy.deepcopy(synthetic_manifest)
    folds = stale["folds"]["folds"]
    left, right = folds[:2]
    left["ids"], right["ids"] = right["ids"], left["ids"]
    for fold in (left, right):
        fold["ids_sha256"] = sha256_json(fold["ids"])
    stale["folds"]["fold_assignment_sha256"] = compute_fold_assignment_sha256(folds)
    stale["split_manifest_sha256"] = compute_semantic_manifest_digest(stale)
    validate_splits_manifest(stale)
    with pytest.raises(SplitValidationError, match="fold_assignment_sha256"):
        GuardedSplitLoader(stale, contract_path=synthetic_contract)


def test_real_contract_maps_and_quirky_labels() -> None:
    label_map = load_json(LABEL_MAP_PATH)
    queue_map = load_json(QUEUE_MAP_PATH)
    id2label = validate_label_map(label_map)
    itq = validate_queue_map(queue_map, label_map=label_map)
    assert len(id2label) == 77
    assert len(itq) == 77
    assert id2label["51"] == "Refund_not_showing_up"
    assert id2label["53"] == "reverted_card_payment?"
    hf_names = [id2label[str(i)] for i in range(77)]
    verify_hf_class_label_names(hf_names, label_map)


def test_quirky_label_case_punctuation_and_order_rejected() -> None:
    label_map = load_json(LABEL_MAP_PATH)
    id2label = validate_label_map(label_map)
    base_names = [id2label[str(i)] for i in range(77)]

    lower_refund = list(base_names)
    lower_refund[51] = "refund_not_showing_up"
    with pytest.raises(ContractValidationError, match="Label mismatch"):
        verify_hf_class_label_names(lower_refund, label_map)

    no_qmark = list(base_names)
    no_qmark[53] = "reverted_card_payment"
    with pytest.raises(ContractValidationError, match="Label mismatch"):
        verify_hf_class_label_names(no_qmark, label_map)

    swapped = list(base_names)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ContractValidationError, match="Label mismatch"):
        verify_hf_class_label_names(swapped, label_map)

    tampered = copy.deepcopy(label_map)
    tampered["id2label"]["51"] = "refund_not_showing_up"
    tampered["label2id"].pop("Refund_not_showing_up")
    tampered["label2id"]["refund_not_showing_up"] = 51
    tampered["label_map_sha256"] = sha256_json(tampered["id2label"])
    with pytest.raises(ContractValidationError, match="Quirky label mismatch"):
        validate_label_map(tampered)


def test_queue_map_rejects_unknown_label_or_bad_hash() -> None:
    label_map = load_json(LABEL_MAP_PATH)
    queue_map = load_json(QUEUE_MAP_PATH)

    bad_label = copy.deepcopy(queue_map)
    q = bad_label["intent_to_queue"].pop("Refund_not_showing_up")
    bad_label["intent_to_queue"]["refund_not_showing_up"] = q
    with pytest.raises(ContractValidationError, match="77/77"):
        validate_queue_map(bad_label, label_map=label_map)

    bad_hash = copy.deepcopy(queue_map)
    bad_hash["queue_map_sha256"] = "0" * 64
    with pytest.raises(ContractValidationError, match="queue_map_sha256 mismatch"):
        validate_queue_map(bad_hash, label_map=label_map)


def test_configs_validate_and_reject_invalid_values() -> None:
    b_cfg = load_yaml_config(BANKING77_CFG_PATH)
    i_cfg = load_yaml_config(INGEST_CFG_PATH)
    validate_banking77_config(b_cfg)
    validate_ingest_config(i_cfg)

    bad_b = copy.deepcopy(b_cfg)
    bad_b["dataset"]["train_file"] = "data/test-00000-of-00001.parquet"
    with pytest.raises(ContractValidationError, match="training file"):
        validate_banking77_config(bad_b)

    bad_b2 = copy.deepcopy(b_cfg)
    bad_b2["model"]["revision"] = "main"
    with pytest.raises(ContractValidationError, match="40-char"):
        validate_banking77_config(bad_b2)

    bad_i = copy.deepcopy(i_cfg)
    bad_i["used_for_training"] = True
    with pytest.raises(ContractValidationError, match="evaluation_only"):
        validate_ingest_config(bad_i)

    bad_overwrite = copy.deepcopy(b_cfg)
    bad_overwrite["paths"]["splits_out"] = "contracts/splits.json"
    with pytest.raises(ContractValidationError, match="must not overwrite"):
        validate_banking77_config(bad_overwrite)

    bad_alt_overwrite = copy.deepcopy(b_cfg)
    bad_alt_overwrite["paths"]["splits_out"] = "/tmp/contracts/splits.json"
    with pytest.raises(ContractValidationError, match="never point to tracked"):
        validate_banking77_config(bad_alt_overwrite)


@pytest.mark.parametrize(
    ("section", "value", "omit"),
    [
        ("model", "bert-base-uncased", False),
        ("tokenizer", "bert-base-uncased", False),
        ("both", "bert-base-uncased", False),
        ("model", None, True),
        ("tokenizer", None, True),
        ("model", "", False),
        ("tokenizer", "   ", False),
        ("model", None, False),
        ("tokenizer", 123, False),
        ("model", True, False),
        ("tokenizer", [EXPECTED_MODEL_ID], False),
        ("model", "DistilBERT/distilbert-base-uncased", False),
        ("tokenizer", f" {EXPECTED_MODEL_ID}", False),
        ("model", f"{EXPECTED_MODEL_ID} ", False),
    ],
)
def test_banking77_config_rejects_unpinned_model_and_tokenizer_ids(
    section: str, value: Any, omit: bool
) -> None:
    cfg = load_yaml_config(BANKING77_CFG_PATH)
    assert cfg["model"]["id"] == EXPECTED_MODEL_ID
    assert cfg["tokenizer"]["id"] == EXPECTED_MODEL_ID

    mutated = copy.deepcopy(cfg)
    targets = ("model", "tokenizer") if section == "both" else (section,)
    for target in targets:
        if omit:
            mutated[target].pop("id")
        else:
            mutated[target]["id"] = value

    expected_sec = "model" if section == "both" else section
    with pytest.raises(
        ContractValidationError,
        match=rf"{expected_sec}\.id must be '{EXPECTED_MODEL_ID}'",
    ):
        validate_banking77_config(mutated)


@pytest.mark.parametrize("section", ["model", "tokenizer"])
def test_banking77_config_preserves_revision_check_with_pinned_ids(section: str) -> None:
    cfg = load_yaml_config(BANKING77_CFG_PATH)
    mutated = copy.deepcopy(cfg)
    mutated[section]["revision"] = "main"
    with pytest.raises(ContractValidationError, match=rf"{section}\.revision must be a 40-char"):
        validate_banking77_config(mutated)


def test_data_audit_rejects_unpinned_model_id_before_fetch(tmp_path: Path) -> None:
    import yaml

    from ml.src.data_audit import run_audit

    cfg = load_yaml_config(BANKING77_CFG_PATH)
    cfg["model"]["id"] = "bert-base-uncased"
    bad_cfg_path = tmp_path / "bad_banking77.yaml"
    bad_cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_splits = tmp_path / "splits.json"
    out_report = tmp_path / "data_audit.json"

    def unexpected_fetch(*_args: Any) -> None:
        pytest.fail("Unpinned model.id reached metadata fetcher")

    with pytest.raises(ContractValidationError, match=rf"model\.id must be '{EXPECTED_MODEL_ID}'"):
        run_audit(
            bad_cfg_path,
            splits_out=out_splits,
            report_out=out_report,
            base_dir=REPO_ROOT,
            metadata_fetcher=unexpected_fetch,
        )
    assert not out_splits.exists()
    assert not out_report.exists()


def test_pending_compact_contract_passes_only_without_require_complete() -> None:
    tracked = load_json(SPLITS_CONTRACT_PATH)
    # Tracked contract must always remain compact (IDs null) and valid against v1.2.0 schema.
    validate_splits_manifest(
        tracked,
        schema_path=SPLITS_SCHEMA_PATH,
        require_complete=False,
        manifest_form="compact",
    )
    # Synthetic pending copy must fail require_complete=True and manifest_form='complete'.
    pending = copy.deepcopy(tracked)
    pending["status"] = "pending_data_audit"
    pending["split_manifest_sha256"] = None
    pending["folds"]["fold_assignment_sha256"] = None
    for role_name in ("val", "train_fit", "test"):
        pending["roles"][role_name]["ids"] = None
        pending["roles"][role_name]["ids_sha256"] = None
    for fold_entry in pending["folds"]["folds"]:
        fold_entry["ids"] = None
        fold_entry["ids_sha256"] = None

    validate_splits_manifest(
        pending,
        schema_path=SPLITS_SCHEMA_PATH,
        require_complete=False,
        manifest_form="compact",
    )
    with pytest.raises(SplitValidationError, match="must be 'complete'"):
        validate_splits_manifest(
            pending,
            schema_path=SPLITS_SCHEMA_PATH,
            require_complete=True,
            manifest_form="compact",
        )
    with pytest.raises(SplitValidationError, match="requires status='complete'"):
        validate_splits_manifest(
            pending,
            schema_path=SPLITS_SCHEMA_PATH,
            require_complete=False,
            manifest_form="complete",
        )


def test_tiny_stratified_split_indices_deterministic() -> None:
    labels = [cls for cls in range(5) for _ in range(12)]
    fit1, val1, folds1 = compute_stratified_split_indices(labels, val_size=10, n_folds=5, seed=42)
    fit2, val2, folds2 = compute_stratified_split_indices(labels, val_size=10, n_folds=5, seed=42)
    assert (fit1, val1, folds1) == (fit2, val2, folds2)
    assert len(fit1) == 50 and len(val1) == 10
    assert not (set(fit1) & set(val1))
    assert set(fit1) | set(val1) == set(range(60))
    flat_folds = [i for f in folds1 for i in f]
    assert len(flat_folds) == 50 and set(flat_folds) == set(fit1)


def test_manifest_deterministic_across_timestamps(synthetic_manifest: dict[str, Any]) -> None:
    labels = _synthetic_train_labels()
    second, _fit2, _val2 = build_splits_manifest(
        labels,
        EXPECTED_TEST_COUNT,
        generated_at="2026-12-25T12:34:56Z",
        schema_path=SPLITS_SCHEMA_PATH,
    )
    assert second["roles"]["val"]["ids"] == synthetic_manifest["roles"]["val"]["ids"]
    assert second["roles"]["train_fit"]["ids"] == synthetic_manifest["roles"]["train_fit"]["ids"]
    assert second["roles"]["test"]["ids"] == synthetic_manifest["roles"]["test"]["ids"]
    assert second["folds"] == synthetic_manifest["folds"]
    assert second["split_manifest_sha256"] == synthetic_manifest["split_manifest_sha256"]
    fold_sizes = [len(f["ids"]) for f in synthetic_manifest["folds"]["folds"]]
    assert sorted(fold_sizes) == [1800, 1800, 1801, 1801, 1801]


def test_source_id_format_and_validation() -> None:
    sid = make_source_id("train", 7)
    assert sid == "banking77:train:00007"
    assert parse_source_id(sid) == ("train", 7)
    with pytest.raises(SplitValidationError, match="Malformed split ID"):
        parse_source_id("banking77:val:00007")
    with pytest.raises(ValueError, match="Unsupported source split"):
        make_source_id("val", 0)


def _rehash_manifest(m: dict[str, Any]) -> dict[str, Any]:
    for role in ("val", "train_fit", "test"):
        m["roles"][role]["ids_sha256"] = sha256_json(m["roles"][role]["ids"])
    for f in m["folds"]["folds"]:
        f["ids_sha256"] = sha256_json(f["ids"])
    m["folds"]["fold_assignment_sha256"] = compute_fold_assignment_sha256(m["folds"]["folds"])
    m["split_manifest_sha256"] = compute_semantic_manifest_digest(m)
    return m


def test_validator_rejects_corrupt_hashes_overlaps_and_tampered_roles(
    synthetic_manifest: dict[str, Any],
) -> None:
    # Corrupt role hash
    bad_hash = copy.deepcopy(synthetic_manifest)
    bad_hash["roles"]["val"]["ids_sha256"] = "a" * 64
    with pytest.raises(SplitValidationError, match="ids_sha256 mismatch"):
        validate_splits_manifest(bad_hash, schema_path=SPLITS_SCHEMA_PATH)

    # Duplicate ID in val (rehashed)
    dup_val = copy.deepcopy(synthetic_manifest)
    dup_val["roles"]["val"]["ids"][0] = dup_val["roles"]["val"]["ids"][1]
    _rehash_manifest(dup_val)
    with pytest.raises(SplitValidationError, match="duplicate IDs"):
        validate_splits_manifest(dup_val, schema_path=SPLITS_SCHEMA_PATH)

    # Missing/foreign test ID sneaked into train_fit (even when rehashed!)
    leaked = copy.deepcopy(synthetic_manifest)
    leaked["roles"]["train_fit"]["ids"][0] = leaked["roles"]["test"]["ids"][0]
    _rehash_manifest(leaked)
    with pytest.raises(SplitValidationError, match="foreign source split"):
        validate_splits_manifest(leaked, schema_path=SPLITS_SCHEMA_PATH)

    # Fold overlap (even when rehashed)
    overlap = copy.deepcopy(synthetic_manifest)
    overlap["folds"]["folds"][0]["ids"][0] = overlap["folds"]["folds"][1]["ids"][0]
    _rehash_manifest(overlap)
    with pytest.raises(SplitValidationError, match="overlaps"):
        validate_splits_manifest(overlap, schema_path=SPLITS_SCHEMA_PATH)

    # Tampered role policy (even when rehashed)
    tampered_policy = copy.deepcopy(synthetic_manifest)
    tampered_policy["roles"]["test"]["allowed_uses"].append("model_training")
    _rehash_manifest(tampered_policy)
    with pytest.raises(SplitValidationError, match="Tampered role policy"):
        validate_splits_manifest(tampered_policy, schema_path=SPLITS_SCHEMA_PATH)

    # Out-of-bounds train index (even when rehashed)
    oob = copy.deepcopy(synthetic_manifest)
    oob["roles"]["val"]["ids"][0] = make_source_id("train", EXPECTED_TRAIN_COUNT)
    _rehash_manifest(oob)
    with pytest.raises(SplitValidationError, match="out-of-bounds"):
        validate_splits_manifest(oob, schema_path=SPLITS_SCHEMA_PATH)

    # Missing coverage (valid train ID swapped so one index vanishes, even when rehashed)
    val_id_in_fold = copy.deepcopy(synthetic_manifest)
    val_id_in_fold["folds"]["folds"][0]["ids"][0] = synthetic_manifest["roles"]["val"]["ids"][0]
    _rehash_manifest(val_id_in_fold)
    with pytest.raises(SplitValidationError, match="non-train_fit ID"):
        validate_splits_manifest(val_id_in_fold, schema_path=SPLITS_SCHEMA_PATH)

    # Corrupt fold_assignment_sha256 and split_manifest_sha256
    bad_fa = copy.deepcopy(synthetic_manifest)
    bad_fa["folds"]["fold_assignment_sha256"] = "c" * 64
    with pytest.raises(SplitValidationError, match="fold_assignment_sha256 mismatch"):
        validate_splits_manifest(bad_fa, schema_path=SPLITS_SCHEMA_PATH)

    bad_root = copy.deepcopy(synthetic_manifest)
    bad_root["split_manifest_sha256"] = "d" * 64
    with pytest.raises(SplitValidationError, match="split_manifest_sha256 mismatch"):
        validate_splits_manifest(bad_root, schema_path=SPLITS_SCHEMA_PATH)


def test_guarded_loader_blocks_val_train_fit_cross_leak(
    synthetic_manifest: dict[str, Any], synthetic_contract: Path
) -> None:
    loader = GuardedSplitLoader(synthetic_manifest, contract_path=synthetic_contract)
    val_leak_id = synthetic_manifest["roles"]["val"]["ids"][0]
    fit_leak_id = synthetic_manifest["roles"]["train_fit"]["ids"][0]

    with pytest.raises(SplitAccessError, match="leak val IDs into train_fit"):
        loader.load_examples(
            "model_training",
            lambda ids: [{"id": val_leak_id}] + [{"id": sid} for sid in ids[1:]],
        )

    with pytest.raises(SplitAccessError, match="leak train_fit IDs into val"):
        loader.load_examples(
            "int8_parity_gate",
            lambda ids: [{"id": fit_leak_id}] + [{"id": sid} for sid in ids[1:]],
        )

    # Unknown / missing ID substitution must also fail post-check.
    with pytest.raises(SplitAccessError, match="do not exactly match"):
        loader.load_examples(
            "int8_parity_gate",
            lambda ids: [{"id": sid} for sid in ids[:-1]],
        )


def test_guarded_loader_blocks_forbidden_access_before_reader(
    synthetic_manifest: dict[str, Any], synthetic_contract: Path
) -> None:
    loader = GuardedSplitLoader(synthetic_manifest, contract_path=synthetic_contract)
    called = False

    def spy_reader(ids: tuple[str, ...]) -> list[dict[str, str]]:
        nonlocal called
        called = True
        return [{"id": sid} for sid in ids]

    for bad_purpose in (
        "single_reporting_pass_after_freeze",
        "test",
        "unknown_purpose",
        "headline_reporting",
    ):
        with pytest.raises(SplitAccessError):
            loader.load_examples(bad_purpose, spy_reader)
        assert called is False

    # Wrong role for purpose must fail BEFORE reader executes.
    with pytest.raises(SplitAccessError):
        loader.load_examples("model_training", spy_reader, role="val")
    assert called is False
    with pytest.raises(SplitAccessError):
        loader.load_examples("int8_parity_gate", spy_reader, role="train_fit")
    assert called is False
    with pytest.raises(SplitAccessError):
        loader.load_examples("model_training", spy_reader, role="test")
    assert called is False
    with pytest.raises(SplitAccessError):
        loader.load_examples("int8_parity_gate", spy_reader, fold=0)
    assert called is False

    # Valid fold holdout call works and fit/holdout are disjoint.
    fit_ids, holdout_ids = loader.get_fold_ids(2)
    assert not (set(fit_ids) & set(holdout_ids))
    records = loader.load_examples("oof_calibration", spy_reader, fold=2, fold_part="holdout")
    assert called is True
    assert len(records) == len(holdout_ids)

    # Reader returning test or val leakage inside train_fit must fail post-check.
    test_leak_id = synthetic_manifest["roles"]["test"]["ids"][0]
    with pytest.raises(SplitAccessError, match="sealed test IDs"):
        loader.load_examples(
            "model_training",
            lambda ids: [{"id": test_leak_id}] + [{"id": sid} for sid in ids[1:]],
        )

    # Metadata-only helper exposes no row IDs.
    meta = loader.get_sealed_test_metadata()
    assert meta["count"] == EXPECTED_TEST_COUNT
    assert "ids" not in meta


def test_fold_partition_policy_across_all_folds_and_purposes(
    synthetic_manifest: dict[str, Any],
    synthetic_contract: Path,
) -> None:
    assert set(PURPOSE_TO_FOLD_PART) == set(ROLE_POLICIES["train_fit"]["allowed_uses"])
    loader = GuardedSplitLoader(synthetic_manifest, contract_path=synthetic_contract)
    val_set = frozenset(synthetic_manifest["roles"]["val"]["ids"])
    test_set = frozenset(synthetic_manifest["roles"]["test"]["ids"])
    train_fit_set = frozenset(synthetic_manifest["roles"]["train_fit"]["ids"])

    fit_only_purposes = ("model_training", "augmentation")
    holdout_only_purposes = (
        "oof_calibration",
        "oof_threshold_fitting",
        "oof_energy_quantile",
        "error_taxonomy",
        "noisy_label_audit",
    )

    for fold in range(5):
        fit_ids, holdout_ids = loader.get_fold_ids(fold)
        fit_set = frozenset(fit_ids)
        hold_set = frozenset(holdout_ids)
        assert not (fit_set & hold_set)
        assert (fit_set | hold_set) == train_fit_set
        assert not (fit_set & val_set) and not (fit_set & test_set)
        assert not (hold_set & val_set) and not (hold_set & test_set)
        assert len(holdout_ids) in (1800, 1801)
        assert len(fit_ids) + len(holdout_ids) == 9003

        # Fit-only purposes: omitted fold_part resolves to FIT; explicit holdout fails pre-reader.
        for purpose in fit_only_purposes:
            recs_default = loader.load_examples(
                purpose, lambda ids: [{"id": sid} for sid in ids], fold=fold
            )
            assert frozenset(r["id"] for r in recs_default) == fit_set

            recs_explicit = loader.load_examples(
                purpose, lambda ids: [{"id": sid} for sid in ids], fold=fold, fold_part="fit"
            )
            assert frozenset(r["id"] for r in recs_explicit) == fit_set

            called = False

            def spy_forbidden_holdout(ids: tuple[str, ...]) -> list[dict[str, str]]:
                nonlocal called
                called = True
                return [{"id": sid} for sid in ids]

            with pytest.raises(SplitAccessError, match="forbidden for purpose"):
                loader.load_examples(purpose, spy_forbidden_holdout, fold=fold, fold_part="holdout")
            assert called is False

        # Holdout-only OOF purposes: omitted resolves to HOLDOUT; explicit fit fails pre-reader.
        for purpose in holdout_only_purposes:
            recs_default = loader.load_examples(
                purpose, lambda ids: [{"id": sid} for sid in ids], fold=fold
            )
            assert frozenset(r["id"] for r in recs_default) == hold_set

            recs_explicit = loader.load_examples(
                purpose, lambda ids: [{"id": sid} for sid in ids], fold=fold, fold_part="holdout"
            )
            assert frozenset(r["id"] for r in recs_explicit) == hold_set

            called = False

            def spy_forbidden_fit(ids: tuple[str, ...]) -> list[dict[str, str]]:
                nonlocal called
                called = True
                return [{"id": sid} for sid in ids]

            with pytest.raises(SplitAccessError, match="forbidden for purpose"):
                loader.load_examples(purpose, spy_forbidden_fit, fold=fold, fold_part="fit")
            assert called is False


def test_fold_part_edge_cases_and_full_train_fit_workflows(
    synthetic_manifest: dict[str, Any], synthetic_contract: Path
) -> None:
    loader = GuardedSplitLoader(synthetic_manifest, contract_path=synthetic_contract)
    called = False

    def spy_reader(ids: tuple[str, ...]) -> list[dict[str, str]]:
        nonlocal called
        called = True
        return [{"id": sid} for sid in ids]

    # fold_part without fold must always fail before reader.
    for bad_part in ("fit", "holdout", "bogus", ""):
        with pytest.raises(SplitAccessError, match="without an explicit fold"):
            loader.load_examples("model_training", spy_reader, fold_part=bad_part)
        assert called is False

    # Invalid fold_part values with fold must fail before reader.
    for bad_part in ("bogus", "", "train", 123):
        with pytest.raises(SplitAccessError, match="Unknown fold_part"):
            loader.load_examples("model_training", spy_reader, fold=0, fold_part=bad_part)  # type: ignore[arg-type]
        assert called is False

    # Selection (val) purposes reject fold and fold_part before reader.
    for val_purpose in ROLE_POLICIES["val"]["allowed_uses"]:
        with pytest.raises(SplitAccessError):
            loader.load_examples(val_purpose, spy_reader, fold=0)
        assert called is False
        with pytest.raises(SplitAccessError):
            loader.load_examples(val_purpose, spy_reader, fold_part="holdout")
        assert called is False

    # Full train_fit workflows (no fold) remain valid.
    for purpose in ("model_training", "augmentation", "oof_calibration", "error_taxonomy"):
        called = False
        recs = loader.load_examples(purpose, spy_reader)
        assert called is True
        assert len(recs) == 9003


def test_verify_oof_prediction_provenance(
    synthetic_manifest: dict[str, Any], synthetic_contract: Path
) -> None:
    loader = GuardedSplitLoader(synthetic_manifest, contract_path=synthetic_contract)
    valid_oof = {fold: loader.get_fold_ids(fold)[1] for fold in range(5)}
    loader.verify_oof_prediction_provenance(valid_oof)

    # Partial fold map allowed only when require_full_coverage=False.
    partial = {0: valid_oof[0]}
    loader.verify_oof_prediction_provenance(partial, require_full_coverage=False)
    with pytest.raises(SplitAccessError, match="cover every train_fit row"):
        loader.verify_oof_prediction_provenance(partial, require_full_coverage=True)

    # In-fold fit row sneaked into holdout OOF predictions must fail.
    fit_leak = dict(valid_oof)
    fit_leak[0] = (loader.get_fold_ids(0)[0][0], *valid_oof[0][1:])
    with pytest.raises(SplitAccessError, match="in-fold fit IDs"):
        loader.verify_oof_prediction_provenance(fit_leak)

    # Sealed test ID sneaked into OOF predictions must fail.
    test_leak = dict(valid_oof)
    test_leak[1] = (synthetic_manifest["roles"]["test"]["ids"][0], *valid_oof[1][1:])
    with pytest.raises(SplitAccessError, match="sealed test IDs"):
        loader.verify_oof_prediction_provenance(test_leak)

    # Val ID sneaked into OOF predictions must fail.
    val_leak = dict(valid_oof)
    val_leak[2] = (synthetic_manifest["roles"]["val"]["ids"][0], *valid_oof[2][1:])
    with pytest.raises(SplitAccessError, match="val IDs"):
        loader.verify_oof_prediction_provenance(val_leak)

    # Duplicate ID in a single fold must fail.
    dup = dict(valid_oof)
    dup[3] = (valid_oof[3][0], valid_oof[3][0], *valid_oof[3][2:])
    with pytest.raises(SplitAccessError, match="duplicate IDs"):
        loader.verify_oof_prediction_provenance(dup)
