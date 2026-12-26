"""Reproducible BANKING77 split generation and strict manifest validation."""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from sklearn.model_selection import StratifiedKFold, train_test_split

if __package__ in (None, ""):
    from contracts_io import (
        CONTRACT_VERSION,
        EXPECTED_DATASET_ID,
        EXPECTED_DATASET_REVISION,
        EXPECTED_NUM_LABELS,
        load_json,
        sha256_json,
    )
else:
    from .contracts_io import (
        CONTRACT_VERSION,
        EXPECTED_DATASET_ID,
        EXPECTED_DATASET_REVISION,
        EXPECTED_NUM_LABELS,
        load_json,
        sha256_json,
    )

EXPECTED_TRAIN_COUNT = 10003
EXPECTED_TRAIN_FIT_COUNT = 9003
EXPECTED_VAL_COUNT = 1000
EXPECTED_TEST_COUNT = 3080
EXPECTED_N_FOLDS = 5
EXPECTED_SEED = 42
DEFAULT_ID_PREFIX = "banking77"
EXPECTED_HASH_FIELDS: tuple[str, ...] = (
    "roles.val.ids_sha256",
    "roles.train_fit.ids_sha256",
    "roles.test.ids_sha256",
    "folds.fold_assignment_sha256",
    "folds.folds[].ids_sha256",
    "split_manifest_sha256",
)
SEMANTIC_DIGEST_EXCLUDED_FIELDS: tuple[str, ...] = (
    "split_manifest_sha256",
    "generated_at",
    "generated_by",
)
DELIVERY_SPEC: dict[str, Any] = {
    "mode": "deterministic_regeneration",
    "tracked_fields": list(EXPECTED_HASH_FIELDS),
    "generated_manifest": {
        "path": "artifacts/splits.json",
        "gitignored": True,
        "contains_ids": True,
        "schema": "contracts/splits.schema.json",
    },
    "regenerate": {
        "command": (
            "python ml/src/data_audit.py --config ml/configs/banking77.yaml "
            "--out artifacts/splits.json --verify-contract contracts/splits.json"
        ),
        "entrypoint": "ml/src/data_audit.py",
        "inputs": ["dataset.id", "dataset.revision", "seed", "protocol", "folds"],
        "pinned_environment": "ml/requirements.txt",
    },
    "verify": {
        "fail_fast": True,
        "compare_fields": list(EXPECTED_HASH_FIELDS),
    },
}
# Pinned at 1.1.0 so ADR-0018 split_manifest_sha256 (which hashes version fields) stays verifiable.
SPLIT_MANIFEST_VERSION = "1.1.0"
DEFAULT_GENERATED_BY = (
    f"ml/src/data_audit.py (contract v{SPLIT_MANIFEST_VERSION}; seed=42, stratified_holdout + 5-fold StratifiedKFold)"
)
DEFAULT_COMPACT_GENERATED_BY = (
    f"ml/src/data_audit.py (contract v{SPLIT_MANIFEST_VERSION}; expected hashes populated for ADR-0018 "
    "deterministic regeneration; complete ID manifest generated at artifacts/splits.json)"
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

ROLE_POLICIES: dict[str, dict[str, Any]] = {
    "val": {
        "role": "selection",
        "source_split": "train",
        "size_expected": EXPECTED_VAL_COUNT,
        "allowed_uses": [
            "fold_selection",
            "soup_selection",
            "epoch_choice",
            "int8_parity_gate",
            "preset_verification",
            "optimism_check",
        ],
        "forbidden_uses": [
            "training",
            "calibration_fitting",
            "threshold_fitting",
            "energy_threshold_fitting",
            "headline_reporting",
        ],
    },
    "train_fit": {
        "role": "oof_fit",
        "source_split": "train",
        "size_expected": EXPECTED_TRAIN_FIT_COUNT,
        "allowed_uses": [
            "model_training",
            "oof_calibration",
            "oof_threshold_fitting",
            "oof_energy_quantile",
            "error_taxonomy",
            "noisy_label_audit",
            "augmentation",
        ],
        "forbidden_uses": [
            "test_access",
            "headline_reporting",
        ],
    },
    "test": {
        "role": "sealed_test",
        "source_split": "test",
        "size_expected": EXPECTED_TEST_COUNT,
        "allowed_uses": [
            "single_reporting_pass_after_freeze",
        ],
        "forbidden_uses": [
            "training",
            "early_stopping",
            "model_selection",
            "soup_selection",
            "epoch_choice",
            "calibration_fitting",
            "threshold_fitting",
            "energy_threshold_fitting",
            "int8_parity_gate",
            "preset_selection",
            "augmentation",
            "any_tuning",
            "noisy_label_audit",
        ],
    },
}

_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$")


class SplitValidationError(ValueError):
    """Raised when a split manifest fails schema, membership, policy, or hash checks."""


def make_source_id(split_name: str, row_index: int, prefix: str = DEFAULT_ID_PREFIX) -> str:
    """Create a collision-free, zero-padded ID namespaced by original split and row index."""
    if split_name not in ("train", "test"):
        raise ValueError(f"Unsupported source split name: {split_name!r}.")
    if (
        isinstance(row_index, bool)
        or not isinstance(row_index, int)
        or not (0 <= row_index < 100000)
    ):
        raise ValueError(f"row_index must be an integer in [0, 99999], got {row_index!r}.")
    if not prefix or ":" in prefix or not re.fullmatch(r"[A-Za-z0-9._-]+", prefix):
        raise ValueError(f"Invalid ID prefix: {prefix!r}.")
    return f"{prefix}:{split_name}:{row_index:05d}"


def parse_source_id(sample_id: str, prefix: str = DEFAULT_ID_PREFIX) -> tuple[str, int]:
    """Parse and strictly validate a namespaced split source ID."""
    if not isinstance(sample_id, str):
        raise SplitValidationError(f"Split ID must be a string, got {type(sample_id).__name__}.")
    pattern = re.compile(rf"^{re.escape(prefix)}:(train|test):(\d{{5}})$")
    match = pattern.match(sample_id)
    if match is None:
        raise SplitValidationError(
            f"Malformed split ID {sample_id!r} (expected {prefix}:<split>:<5-digit>)."
        )
    return match.group(1), int(match.group(2))


def _require_hex64(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise SplitValidationError(
            f"{field_name} must be a non-null 64-char lowercase hex SHA-256, got {value!r}."
        )
    return value


def _require_populated_ids(ids: Any, field_name: str) -> list[str]:
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise SplitValidationError(
            f"{field_name} must be a populated list of string IDs (compact manifests are rejected)."
        )
    return ids


def compute_fold_assignment_sha256(folds_list: Sequence[dict[str, Any]]) -> str:
    """Compute canonical SHA-256 over {'0': fold0_ids, ..., '4': fold4_ids}."""
    ordered = sorted(folds_list, key=lambda item: item["fold"])
    fold_numbers = [item.get("fold") for item in ordered]
    if any(isinstance(n, bool) or not isinstance(n, int) for n in fold_numbers):
        raise SplitValidationError(f"Fold indices must be integers, got {fold_numbers!r}.")
    if fold_numbers != list(range(EXPECTED_N_FOLDS)):
        raise SplitValidationError(f"Fold numbers must be unique 0..4, got {fold_numbers!r}.")
    payload = {
        str(item["fold"]): _require_populated_ids(item.get("ids"), f"folds[{item['fold']}].ids")
        for item in ordered
    }
    return sha256_json(payload)


def compute_semantic_manifest_digest(manifest: dict[str, Any]) -> str:
    """Hash the complete populated manifest omitting split_manifest_sha256, generated_at, generated_by."""
    if not isinstance(manifest, dict):
        raise SplitValidationError("Split manifest root must be a JSON object.")
    if manifest.get("status") != "complete":
        raise SplitValidationError(
            "compute_semantic_manifest_digest requires a complete populated manifest."
        )
    roles = manifest.get("roles")
    if not isinstance(roles, dict):
        raise SplitValidationError("Split manifest missing roles object.")
    for role_name in ("val", "train_fit", "test"):
        role_obj = roles.get(role_name)
        if not isinstance(role_obj, dict):
            raise SplitValidationError(f"Split manifest missing role {role_name!r}.")
        _require_populated_ids(role_obj.get("ids"), f"roles.{role_name}.ids")
    folds_block = manifest.get("folds")
    folds_list = folds_block.get("folds") if isinstance(folds_block, dict) else None
    if not isinstance(folds_list, list) or len(folds_list) != EXPECTED_N_FOLDS:
        raise SplitValidationError("Split manifest must contain 5 fold entries.")
    for fold_entry in folds_list:
        if not isinstance(fold_entry, dict):
            raise SplitValidationError("Each fold entry must be an object.")
        _require_populated_ids(fold_entry.get("ids"), f"folds.folds[{fold_entry.get('fold')}].ids")

    semantic = copy.deepcopy(manifest)
    for excluded in SEMANTIC_DIGEST_EXCLUDED_FIELDS:
        semantic.pop(excluded, None)
    return sha256_json(semantic)


def extract_expected_split_hashes(manifest: dict[str, Any]) -> dict[str, str | None]:
    """Return all ten expected split digest fields keyed canonically."""
    if not isinstance(manifest, dict):
        raise SplitValidationError("Split manifest root must be a JSON object.")
    roles = manifest.get("roles")
    folds_block = manifest.get("folds")
    folds_list = folds_block.get("folds") if isinstance(folds_block, dict) else None
    if not isinstance(roles, dict) or not isinstance(folds_list, list):
        raise SplitValidationError("Split manifest missing roles or folds section.")
    ordered_folds = sorted(folds_list, key=lambda item: item["fold"])
    if [f.get("fold") for f in ordered_folds] != list(range(EXPECTED_N_FOLDS)):
        raise SplitValidationError("Fold entries must cover unique indices 0..4.")
    hashes: dict[str, str | None] = {
        "roles.val.ids_sha256": roles["val"].get("ids_sha256"),
        "roles.train_fit.ids_sha256": roles["train_fit"].get("ids_sha256"),
        "roles.test.ids_sha256": roles["test"].get("ids_sha256"),
    }
    for fold_entry in ordered_folds:
        hashes[f"folds.folds[{fold_entry['fold']}].ids_sha256"] = fold_entry.get("ids_sha256")
    hashes["folds.fold_assignment_sha256"] = folds_block.get("fold_assignment_sha256")
    hashes["split_manifest_sha256"] = manifest.get("split_manifest_sha256")
    return hashes


def compute_stratified_split_indices(
    train_labels: Sequence[int],
    *,
    val_size: int,
    n_folds: int,
    seed: int = EXPECTED_SEED,
) -> tuple[list[int], list[int], list[list[int]]]:
    """Return sorted (train_fit_idx, val_idx, fold_holdout_idx_lists) deterministically."""
    if not train_labels:
        raise SplitValidationError("train_labels must be non-empty.")
    if any(isinstance(y, bool) or not isinstance(y, int) for y in train_labels):
        raise SplitValidationError("All train_labels must be integer class indices.")
    if val_size <= 0 or val_size >= len(train_labels):
        raise SplitValidationError(
            f"val_size ({val_size}) must be strictly inside (0, {len(train_labels)})."
        )
    if n_folds < 2:
        raise SplitValidationError(f"n_folds must be >= 2, got {n_folds}.")

    all_indices = list(range(len(train_labels)))
    raw_fit, raw_val = train_test_split(
        all_indices,
        test_size=val_size,
        shuffle=True,
        random_state=seed,
        stratify=list(train_labels),
    )
    # Sort numerically before fold assignment so order is explicit and platform-independent.
    train_fit_idx = sorted(int(i) for i in raw_fit)
    val_idx = sorted(int(i) for i in raw_val)

    fit_labels = [train_labels[i] for i in train_fit_idx]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds: list[list[int]] = []
    for _fit_pos, holdout_pos in skf.split(train_fit_idx, fit_labels):
        holdout_indices = sorted(train_fit_idx[int(p)] for p in holdout_pos)
        folds.append(holdout_indices)
    return train_fit_idx, val_idx, folds


def build_splits_manifest(
    train_labels: Sequence[int],
    test_count: int,
    *,
    dataset_revision: str = EXPECTED_DATASET_REVISION,
    seed: int = EXPECTED_SEED,
    val_size: int = EXPECTED_VAL_COUNT,
    n_folds: int = EXPECTED_N_FOLDS,
    id_prefix: str = DEFAULT_ID_PREFIX,
    generated_at: str | None = None,
    generated_by: str = DEFAULT_GENERATED_BY,
    schema_path: Path | str | None = None,
) -> tuple[dict[str, Any], list[int], list[int]]:
    """Build and verify a complete BANKING77 split manifest conforming to contracts/splits.schema.json."""
    if len(train_labels) != EXPECTED_TRAIN_COUNT:
        raise SplitValidationError(
            f"Expected {EXPECTED_TRAIN_COUNT} train rows, got {len(train_labels)}."
        )
    if test_count != EXPECTED_TEST_COUNT:
        raise SplitValidationError(
            f"Expected {EXPECTED_TEST_COUNT} test metadata rows, got {test_count}."
        )
    if seed != EXPECTED_SEED or val_size != EXPECTED_VAL_COUNT or n_folds != EXPECTED_N_FOLDS:
        raise SplitValidationError(
            "Split seed/val_size/n_folds must match frozen protocol (42/1000/5)."
        )
    if any(
        isinstance(y, bool) or not isinstance(y, int) or not (0 <= y < EXPECTED_NUM_LABELS)
        for y in train_labels
    ):
        raise SplitValidationError("train_labels must contain integer class IDs in [0, 76].")
    if len(set(train_labels)) != EXPECTED_NUM_LABELS:
        raise SplitValidationError("All 77 classes must be represented in train_labels.")

    train_fit_idx, val_idx, fold_idx_lists = compute_stratified_split_indices(
        train_labels,
        val_size=val_size,
        n_folds=n_folds,
        seed=seed,
    )
    train_fit_ids = [make_source_id("train", i, id_prefix) for i in train_fit_idx]
    val_ids = [make_source_id("train", i, id_prefix) for i in val_idx]
    # Sealed test IDs are derived purely from metadata count (no test text/labels read).
    test_ids = [make_source_id("test", i, id_prefix) for i in range(test_count)]

    folds_entries: list[dict[str, Any]] = []
    for fold_num, holdout_indices in enumerate(fold_idx_lists):
        fold_ids = [make_source_id("train", i, id_prefix) for i in holdout_indices]
        folds_entries.append(
            {
                "fold": fold_num,
                "ids": fold_ids,
                "ids_sha256": sha256_json(fold_ids),
            }
        )

    roles_block: dict[str, dict[str, Any]] = {}
    role_ids_map = {"val": val_ids, "train_fit": train_fit_ids, "test": test_ids}
    for role_name in ("val", "train_fit", "test"):
        policy = copy.deepcopy(ROLE_POLICIES[role_name])
        ids = role_ids_map[role_name]
        policy["ids"] = ids
        policy["ids_sha256"] = sha256_json(ids)
        roles_block[role_name] = policy

    ts = generated_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest: dict[str, Any] = {
        "schema_version": SPLIT_MANIFEST_VERSION,
        "contract_version": SPLIT_MANIFEST_VERSION,
        "status": "complete",
        "dataset": {
            "id": EXPECTED_DATASET_ID,
            "revision": dataset_revision,
            "license": "CC-BY-4.0",
            "num_labels": EXPECTED_NUM_LABELS,
            "source_splits": {
                "train": EXPECTED_TRAIN_COUNT,
                "test": EXPECTED_TEST_COUNT,
            },
        },
        "seed": seed,
        "protocol": {
            "method": "stratified_holdout",
            "source_split": "train",
            "stratify_column": "label",
            "shuffle": True,
            "train_fraction": 0.9,
            "val_fraction": 0.1,
            "expected_counts": {
                "train": EXPECTED_TRAIN_COUNT,
                "train_fit": EXPECTED_TRAIN_FIT_COUNT,
                "val": EXPECTED_VAL_COUNT,
                "test": EXPECTED_TEST_COUNT,
            },
        },
        "delivery": copy.deepcopy(DELIVERY_SPEC),
        "roles": roles_block,
        "folds": {
            "n_folds": n_folds,
            "method": "StratifiedKFold",
            "seed": seed,
            "source_split": "train_fit",
            "stratify_column": "label",
            "fold_assignment_sha256": compute_fold_assignment_sha256(folds_entries),
            "folds": folds_entries,
        },
        "split_manifest_sha256": None,
        "generated_at": ts,
        "generated_by": generated_by,
    }
    manifest["split_manifest_sha256"] = compute_semantic_manifest_digest(manifest)

    validate_splits_manifest(
        manifest,
        schema_path=schema_path,
        require_complete=True,
        manifest_form="complete",
        id_prefix=id_prefix,
        expected_revision=dataset_revision,
    )
    return manifest, train_fit_idx, val_idx


def build_compact_splits_contract(
    full_manifest: dict[str, Any],
    *,
    generated_by: str = DEFAULT_COMPACT_GENERATED_BY,
    generated_at: str | None = None,
    schema_path: Path | str | None = None,
    id_prefix: str = DEFAULT_ID_PREFIX,
    expected_revision: str = EXPECTED_DATASET_REVISION,
) -> dict[str, Any]:
    """Derive the compact tracked contracts/splits.json (ids=null, all 10 hashes retained)."""
    validate_splits_manifest(
        full_manifest,
        schema_path=schema_path,
        require_complete=True,
        manifest_form="complete",
        id_prefix=id_prefix,
        expected_revision=expected_revision,
    )
    compact = copy.deepcopy(full_manifest)
    for role_name in ("val", "train_fit", "test"):
        compact["roles"][role_name]["ids"] = None
    for fold_entry in compact["folds"]["folds"]:
        fold_entry["ids"] = None
    compact["generated_at"] = generated_at
    compact["generated_by"] = generated_by
    validate_splits_manifest(
        compact,
        schema_path=schema_path,
        require_complete=True,
        manifest_form="compact",
        id_prefix=id_prefix,
        expected_revision=expected_revision,
    )
    return compact


def verify_manifest_against_contract(
    generated_manifest: Any,
    contract_manifest: Any,
    *,
    schema_path: Path | str | None = None,
    id_prefix: str = DEFAULT_ID_PREFIX,
    expected_revision: str = EXPECTED_DATASET_REVISION,
) -> dict[str, str]:
    """Fail-fast compare all recipe fields and 10 SHA-256 digests against compact contract."""
    validate_splits_manifest(
        contract_manifest,
        schema_path=schema_path,
        require_complete=True,
        enforce_role_policies=True,
        manifest_form="compact",
        id_prefix=id_prefix,
        expected_revision=expected_revision,
    )
    validate_splits_manifest(
        generated_manifest,
        schema_path=schema_path,
        require_complete=True,
        enforce_role_policies=True,
        manifest_form="complete",
        id_prefix=id_prefix,
        expected_revision=expected_revision,
    )

    mismatches: list[str] = []
    for key in ("schema_version", "contract_version", "dataset", "seed", "protocol", "delivery"):
        if generated_manifest[key] != contract_manifest[key]:
            mismatches.append(f"{key}: generated does not match tracked contract")
    for fkey in ("n_folds", "method", "seed", "source_split", "stratify_column"):
        if generated_manifest["folds"][fkey] != contract_manifest["folds"][fkey]:
            mismatches.append(f"folds.{fkey}: generated does not match tracked contract")

    expected_hashes = extract_expected_split_hashes(contract_manifest)
    actual_hashes = extract_expected_split_hashes(generated_manifest)
    verified: dict[str, str] = {}
    for field_name, exp_val in expected_hashes.items():
        act_val = actual_hashes[field_name]
        if act_val != exp_val:
            mismatches.append(f"{field_name}: expected={exp_val!r}, actual={act_val!r}")
        else:
            verified[field_name] = _require_hex64(act_val, field_name)
    if mismatches:
        raise SplitValidationError(
            "Generated split manifest failed contract verification: " + "; ".join(mismatches)
        )
    return verified


def _default_schema_path() -> Path:
    return Path(__file__).resolve().parents[2] / "contracts" / "splits.schema.json"


def _validate_role_memberships(
    ids: list[str],
    expected_split: str,
    expected_len: int,
    max_source_index: int,
    role_name: str,
    id_prefix: str,
) -> set[tuple[str, int]]:
    if len(ids) != expected_len:
        raise SplitValidationError(
            f"Role {role_name!r} expected {expected_len} IDs, got {len(ids)}."
        )
    if len(set(ids)) != len(ids):
        raise SplitValidationError(f"Role {role_name!r} contains duplicate IDs.")
    parsed_set: set[tuple[str, int]] = set()
    for sample_id in ids:
        src_split, row_idx = parse_source_id(sample_id, prefix=id_prefix)
        if src_split != expected_split:
            raise SplitValidationError(
                f"Role {role_name!r} contains foreign source split ID {sample_id!r} "
                f"(expected {expected_split!r})."
            )
        if not (0 <= row_idx < max_source_index):
            raise SplitValidationError(
                f"Role {role_name!r} contains out-of-bounds index {row_idx} in {sample_id!r}."
            )
        parsed_set.add((src_split, row_idx))
    return parsed_set


def validate_splits_manifest(
    manifest: Any,
    *,
    schema_path: Path | str | None = None,
    require_complete: bool = True,
    enforce_role_policies: bool = True,
    manifest_form: str = "complete",
    id_prefix: str = DEFAULT_ID_PREFIX,
    expected_revision: str = EXPECTED_DATASET_REVISION,
) -> None:
    """Strictly validate schema, delivery metadata, role policies, IDs, folds, and hashes."""
    if manifest_form not in ("complete", "compact"):
        raise SplitValidationError(
            f"Unsupported manifest_form {manifest_form!r}; expected 'complete' or 'compact'."
        )
    if not isinstance(manifest, dict):
        raise SplitValidationError("Split manifest root must be a JSON object.")

    spath = Path(schema_path) if schema_path is not None else _default_schema_path()
    schema = load_json(spath)
    validator = Draft202012Validator(schema)
    schema_errors = sorted(validator.iter_errors(manifest), key=lambda err: list(err.path))
    if schema_errors:
        first = schema_errors[0]
        loc = ".".join(str(p) for p in first.path) or "<root>"
        raise SplitValidationError(f"Schema validation failed at {loc}: {first.message}")

    ds_rev = manifest["dataset"]["revision"]
    if ds_rev != expected_revision:
        raise SplitValidationError(
            f"Dataset revision mismatch: manifest={ds_rev!r}, expected={expected_revision!r}."
        )

    if manifest.get("delivery") != DELIVERY_SPEC:
        raise SplitValidationError(
            f"Split manifest delivery block does not match the frozen v{SPLIT_MANIFEST_VERSION} contract spec."
        )

    if enforce_role_policies:
        for role_name, expected in ROLE_POLICIES.items():
            actual = manifest["roles"][role_name]
            for key in ("role", "source_split", "size_expected", "allowed_uses", "forbidden_uses"):
                if actual.get(key) != expected[key]:
                    raise SplitValidationError(
                        f"Tampered role policy for {role_name}.{key}: "
                        f"expected {expected[key]!r}, got {actual.get(key)!r}."
                    )

    status = manifest["status"]
    if require_complete and status != "complete":
        raise SplitValidationError(f"Split manifest status must be 'complete', got {status!r}.")

    if manifest_form == "compact":
        for role_name in ("val", "train_fit", "test"):
            if manifest["roles"][role_name].get("ids") is not None:
                raise SplitValidationError(
                    f"Compact split contract role {role_name!r} must keep ids=null."
                )
        folds_list = manifest["folds"]["folds"]
        fold_numbers = [f["fold"] for f in folds_list]
        if sorted(fold_numbers) != list(range(EXPECTED_N_FOLDS)):
            raise SplitValidationError(f"Fold numbers must be unique 0..4, got {fold_numbers!r}.")
        for fold_entry in folds_list:
            if fold_entry.get("ids") is not None:
                raise SplitValidationError(
                    f"Compact split contract fold {fold_entry['fold']} must keep ids=null."
                )
        if status != "complete":
            return
        generated_at = manifest.get("generated_at")
        if generated_at is not None and (
            not isinstance(generated_at, str) or not _ISO_UTC_RE.match(generated_at)
        ):
            raise SplitValidationError(
                f"Compact contract generated_at must be null or ISO-8601, got {generated_at!r}."
            )
        expected_hashes = extract_expected_split_hashes(manifest)
        for field_name, digest in expected_hashes.items():
            _require_hex64(digest, field_name)
        return

    if status != "complete":
        raise SplitValidationError(
            f"Complete split manifest requires status='complete', got {status!r}."
        )

    roles = manifest["roles"]
    for role_name in ("val", "train_fit", "test"):
        role_obj = roles[role_name]
        if not isinstance(role_obj.get("ids"), list) or not isinstance(
            role_obj.get("ids_sha256"), str
        ):
            raise SplitValidationError(
                f"Role {role_name!r} missing populated ids or ids_sha256 "
                "(compact contracts cannot be used as complete manifests)."
            )

    generated_at = manifest.get("generated_at")
    if not isinstance(generated_at, str) or not _ISO_UTC_RE.match(generated_at):
        raise SplitValidationError(
            f"Complete manifest requires ISO-8601 generated_at, got {generated_at!r}."
        )

    parsed_by_role: dict[str, set[tuple[str, int]]] = {}
    for role_name, src_split, expected_len, bound in (
        ("val", "train", EXPECTED_VAL_COUNT, EXPECTED_TRAIN_COUNT),
        ("train_fit", "train", EXPECTED_TRAIN_FIT_COUNT, EXPECTED_TRAIN_COUNT),
        ("test", "test", EXPECTED_TEST_COUNT, EXPECTED_TEST_COUNT),
    ):
        role_obj = roles[role_name]
        ids = role_obj.get("ids")
        ids_hash = role_obj.get("ids_sha256")
        if not isinstance(ids, list) or not isinstance(ids_hash, str):
            raise SplitValidationError(f"Role {role_name!r} missing populated ids or ids_sha256.")
        parsed_by_role[role_name] = _validate_role_memberships(
            ids, src_split, expected_len, bound, role_name, id_prefix
        )
        computed_hash = sha256_json(ids)
        if ids_hash != computed_hash:
            raise SplitValidationError(
                f"Role {role_name!r} ids_sha256 mismatch: stored={ids_hash}, computed={computed_hash}."
            )

    val_set = parsed_by_role["val"]
    fit_set = parsed_by_role["train_fit"]
    test_set = parsed_by_role["test"]

    if val_set & fit_set:
        raise SplitValidationError("val and train_fit overlap on source indices.")
    if val_set & test_set or fit_set & test_set:
        raise SplitValidationError("Sealed test IDs leaked into val or train_fit.")

    expected_train_all = {("train", i) for i in range(EXPECTED_TRAIN_COUNT)}
    expected_test_all = {("test", i) for i in range(EXPECTED_TEST_COUNT)}
    if (val_set | fit_set) != expected_train_all:
        raise SplitValidationError(
            "val U train_fit does not cover every BANKING77 train index exactly."
        )
    if test_set != expected_test_all:
        raise SplitValidationError("test role does not cover every BANKING77 test index exactly.")

    folds_block = manifest["folds"]
    folds_list = folds_block["folds"]
    fold_numbers = [f["fold"] for f in folds_list]
    if sorted(fold_numbers) != list(range(EXPECTED_N_FOLDS)):
        raise SplitValidationError(f"Fold numbers must be unique 0..4, got {fold_numbers!r}.")

    seen_fold_members: set[tuple[str, int]] = set()
    for fold_entry in folds_list:
        fnum = fold_entry["fold"]
        fids = fold_entry.get("ids")
        fhash = fold_entry.get("ids_sha256")
        if not isinstance(fids, list) or not isinstance(fhash, str):
            raise SplitValidationError(f"Fold {fnum} missing populated ids or ids_sha256.")
        if len(fids) not in (1800, 1801):
            raise SplitValidationError(f"Fold {fnum} size must be 1800 or 1801, got {len(fids)}.")
        if len(set(fids)) != len(fids):
            raise SplitValidationError(f"Fold {fnum} contains duplicate IDs.")
        parsed_fold: set[tuple[str, int]] = set()
        for sample_id in fids:
            src_split, row_idx = parse_source_id(sample_id, prefix=id_prefix)
            if src_split != "train" or (src_split, row_idx) not in fit_set:
                raise SplitValidationError(f"Fold {fnum} contains non-train_fit ID {sample_id!r}.")
            parsed_fold.add((src_split, row_idx))
        if seen_fold_members & parsed_fold:
            raise SplitValidationError(f"Fold {fnum} overlaps with another fold.")
        seen_fold_members |= parsed_fold
        computed_fhash = sha256_json(fids)
        if fhash != computed_fhash:
            raise SplitValidationError(
                f"Fold {fnum} ids_sha256 mismatch: stored={fhash}, computed={computed_fhash}."
            )

    if seen_fold_members != fit_set:
        raise SplitValidationError("Union of 5 fold holdout sets does not equal train_fit exactly.")

    computed_fa_hash = compute_fold_assignment_sha256(folds_list)
    if folds_block["fold_assignment_sha256"] != computed_fa_hash:
        raise SplitValidationError(
            "fold_assignment_sha256 mismatch: "
            f"stored={folds_block['fold_assignment_sha256']}, computed={computed_fa_hash}."
        )

    computed_manifest_hash = compute_semantic_manifest_digest(manifest)
    if manifest["split_manifest_sha256"] != computed_manifest_hash:
        raise SplitValidationError(
            "split_manifest_sha256 mismatch: "
            f"stored={manifest['split_manifest_sha256']}, computed={computed_manifest_hash}."
        )
