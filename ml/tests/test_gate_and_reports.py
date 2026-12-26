"""Schema mock validation & augmentation fit-only isolation tests (Issue #7)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.augmentation import augment_fit_examples  # noqa: E402
from ml.src.contracts_io import load_json  # noqa: E402
from ml.src.split_guard import GuardedSplitLoader, SplitAccessError  # noqa: E402
from ml.src.train_data import TextExample  # noqa: E402

SCHEMA_TO_MOCK = (
    ("ablation_table.schema.json", "ablation_table.mock.json"),
    ("active_model.schema.json", "active_model.mock.json"),
    ("augmentation_report.schema.json", "augmentation_report.mock.json"),
    ("error_taxonomy.schema.json", "error_taxonomy.mock.json"),
    ("eval_summary.schema.json", "eval_summary.mock.json"),
    ("event_input_summary.schema.json", "event_input_summary.mock.json"),
    ("k6_summary.schema.json", "k6_summary.mock.json"),
    ("noisy_train_audit.schema.json", "noisy_train_audit.mock.json"),
    ("training_log.schema.json", "training_log.mock.json"),
    ("validation_logits.schema.json", "validation_logits.mock.json"),
)


@pytest.mark.parametrize("schema_name,mock_name", SCHEMA_TO_MOCK)
def test_contract_mocks_validate_against_schemas(schema_name: str, mock_name: str) -> None:
    schema = load_json(ROOT / "contracts/schemas" / schema_name)
    mock = load_json(ROOT / "contracts/mocks" / mock_name)
    errors = sorted(Draft202012Validator(schema).iter_errors(mock), key=lambda e: list(e.path))
    assert not errors, f"{mock_name} failed {schema_name}: {errors[0].message}"


def test_augmentation_nonzero_deterministic_and_fit_isolated(tmp_path: Path) -> None:
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    rows = [
        TextExample(
            id=f"banking77:train:{i:05d}",
            text="I cannot activate my new card today, please help!",
            label=i % 77,
        )
        for i in range(40)
    ]
    methods = ["typo/keyboard-neighbor", "contraction/expansion", "dropped_punctuation"]
    out1, sum1 = augment_fit_examples(
        rows,
        id2label,
        rate=0.12,
        min_rate=0.10,
        max_rate=0.15,
        seed=42,
        fold=0,
        epoch=1,
        allowed_methods=methods,
    )
    out2, sum2 = augment_fit_examples(
        rows,
        id2label,
        rate=0.12,
        min_rate=0.10,
        max_rate=0.15,
        seed=42,
        fold=0,
        epoch=1,
        allowed_methods=methods,
    )
    assert out1 == out2
    assert sum1["rows_augmented"] > 0
    assert sum1["rows_augmented"] == sum2["rows_augmented"]
    assert [r.label for r in out1] == [r.label for r in rows]
    assert [r.id for r in out1] == [r.id for r in rows]

    # Build a clean synthetic contract + manifest inside tmp_path (zero machine-specific paths!).
    from ml.src.contracts_io import atomic_write_json, sha256_json
    from ml.src.splits import (
        compute_fold_assignment_sha256,
        compute_semantic_manifest_digest,
    )

    # Exact BANKING77 counts satisfy contracts/splits.schema.json without any external files.
    fit_ids = [f"banking77:train:{i:05d}" for i in range(9003)]
    val_ids = [f"banking77:train:{i:05d}" for i in range(9003, 10003)]
    test_ids = [f"banking77:test:{i:05d}" for i in range(3080)]
    fold_lists = [
        {"fold": k, "ids": [fit_ids[i] for i in range(k, len(fit_ids), 5)]} for k in range(5)
    ]
    for entry in fold_lists:
        entry["ids_sha256"] = sha256_json(entry["ids"])
    assign_sha = compute_fold_assignment_sha256(fold_lists)

    contract_base = load_json(ROOT / "contracts/splits.json")
    manifest = dict(contract_base)
    manifest["dataset"] = {
        **contract_base["dataset"],
        "source_splits": {"train": len(fit_ids) + len(val_ids), "test": len(test_ids)},
    }
    manifest["protocol"] = {
        **contract_base["protocol"],
        "expected_counts": {
            "train": len(fit_ids) + len(val_ids),
            "train_fit": len(fit_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
    }
    manifest["roles"] = {
        "train_fit": {
            **contract_base["roles"]["train_fit"],
            "size_expected": len(fit_ids),
            "ids": fit_ids,
            "ids_sha256": sha256_json(fit_ids),
        },
        "val": {
            **contract_base["roles"]["val"],
            "size_expected": len(val_ids),
            "ids": val_ids,
            "ids_sha256": sha256_json(val_ids),
        },
        "test": {
            **contract_base["roles"]["test"],
            "size_expected": len(test_ids),
            "ids": test_ids,
            "ids_sha256": sha256_json(test_ids),
        },
    }
    manifest["folds"] = {
        **contract_base["folds"],
        "fold_assignment_sha256": assign_sha,
        "folds": fold_lists,
    }
    manifest["split_manifest_sha256"] = compute_semantic_manifest_digest(manifest)
    manifest["generated_at"] = "2026-12-25T00:00:00Z"

    compact = dict(manifest)
    compact["roles"] = {role: {**body, "ids": None} for role, body in manifest["roles"].items()}
    compact["folds"] = {
        **manifest["folds"],
        "folds": [{**e, "ids": None} for e in fold_lists],
    }

    contract_path = tmp_path / "splits.contract.json"
    manifest_path = tmp_path / "splits.manifest.json"
    atomic_write_json(contract_path, compact)
    atomic_write_json(manifest_path, manifest)

    loader = GuardedSplitLoader(
        manifest_path,
        schema_path=ROOT / "contracts/splits.schema.json",
        contract_path=contract_path,
    )
    called_ids: list[str] = []

    def spy(req_ids: tuple[str, ...]) -> list[dict]:
        called_ids.extend(req_ids)
        return [{"id": s} for s in req_ids]

    # Positive control: fold 0 FIT rows load cleanly.
    loaded_fit = loader.load_examples("augmentation", spy, fold=0, fold_part="fit")
    expected_fit = set(fit_ids) - set(fold_lists[0]["ids"])
    assert len(loaded_fit) == len(expected_fit)
    assert set(called_ids) == expected_fit

    # Negative controls: val, holdout, and test are rejected BEFORE calling spy!
    called_ids.clear()
    with pytest.raises(SplitAccessError):
        loader.load_examples("augmentation", spy, role="val")
    with pytest.raises(SplitAccessError):
        loader.load_examples("augmentation", spy, fold=0, fold_part="holdout")
    with pytest.raises(SplitAccessError):
        loader.load_examples("augmentation", spy, role="test")
    assert called_ids == []
