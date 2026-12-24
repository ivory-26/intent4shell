"""Leak-free guarded split loader enforcing role isolation before and after data access."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from contracts_io import EXPECTED_DATASET_REVISION, load_json
    from splits import (
        DEFAULT_ID_PREFIX,
        ROLE_POLICIES,
        parse_source_id,
        verify_manifest_against_contract,
    )
else:
    from .contracts_io import EXPECTED_DATASET_REVISION, load_json
    from .splits import (
        DEFAULT_ID_PREFIX,
        ROLE_POLICIES,
        parse_source_id,
        verify_manifest_against_contract,
    )

# Explicit purpose allowlist for model-facing loaders. Sealed test is never reachable here.
PURPOSE_TO_ROLE: dict[str, str] = {
    **{use: "train_fit" for use in ROLE_POLICIES["train_fit"]["allowed_uses"]},
    **{use: "val" for use in ROLE_POLICIES["val"]["allowed_uses"]},
}

# Explicit fold-partition policy for every train_fit purpose when fold is specified.
# Training and augmentation may read FIT rows only; OOF evaluation/fitting may read HOLDOUT only.
PURPOSE_TO_FOLD_PART: dict[str, str] = {
    "model_training": "fit",
    "augmentation": "fit",
    "oof_calibration": "holdout",
    "oof_threshold_fitting": "holdout",
    "oof_energy_quantile": "holdout",
    "error_taxonomy": "holdout",
    "noisy_label_audit": "holdout",
}
if set(PURPOSE_TO_FOLD_PART) != set(ROLE_POLICIES["train_fit"]["allowed_uses"]):
    raise RuntimeError("PURPOSE_TO_FOLD_PART must cover every train_fit allowed_uses entry.")

_VALID_FOLD_PARTS = frozenset({"fit", "holdout"})


class SplitAccessError(PermissionError):
    """Raised before data access when a loader request violates split-role isolation."""


def _extract_record_id(record: Any) -> str:
    if isinstance(record, dict) and isinstance(record.get("id"), str):
        return record["id"]
    if isinstance(record, str):
        return record
    raise SplitAccessError("Reader returned a record without a string 'id' field.")


class GuardedSplitLoader:
    """Enforces leak-free split isolation before and after invoking any data reader."""

    def __init__(
        self,
        manifest: dict[str, Any] | Path | str,
        *,
        schema_path: Path | str | None = None,
        contract_path: Path | str | None = None,
        id_prefix: str = DEFAULT_ID_PREFIX,
        expected_revision: str = EXPECTED_DATASET_REVISION,
    ) -> None:
        raw = load_json(manifest) if isinstance(manifest, (Path, str)) else manifest
        # A stale manifest can be internally consistent but belong to a different run.
        anchor = contract_path or Path(__file__).resolve().parents[2] / "contracts" / "splits.json"
        verify_manifest_against_contract(
            raw,
            load_json(anchor),
            schema_path=schema_path,
            id_prefix=id_prefix,
            expected_revision=expected_revision,
        )
        self._manifest = copy.deepcopy(raw)
        self._id_prefix = id_prefix
        self._val_ids = tuple(raw["roles"]["val"]["ids"])
        self._train_fit_ids = tuple(raw["roles"]["train_fit"]["ids"])
        self._val_set = frozenset(self._val_ids)
        self._train_fit_set = frozenset(self._train_fit_ids)
        self._test_set = frozenset(raw["roles"]["test"]["ids"])
        self._folds: dict[int, tuple[str, ...]] = {
            f["fold"]: tuple(f["ids"]) for f in raw["folds"]["folds"]
        }

    @property
    def split_manifest_sha256(self) -> str:
        """Return the verified semantic digest of the loaded manifest."""
        return str(self._manifest["split_manifest_sha256"])

    def get_sealed_test_metadata(self) -> dict[str, Any]:
        """Return metadata only for the sealed test role (never exposes row IDs or text)."""
        test_role = self._manifest["roles"]["test"]
        return {
            "role": test_role["role"],
            "source_split": test_role["source_split"],
            "count": test_role["size_expected"],
            "ids_sha256": test_role["ids_sha256"],
            "allowed_uses": list(test_role["allowed_uses"]),
            "forbidden_uses": list(test_role["forbidden_uses"]),
        }

    def get_fold_ids(self, fold: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return disjoint (fit_ids, holdout_ids) strictly within train_fit."""
        if isinstance(fold, bool) or not isinstance(fold, int) or fold not in self._folds:
            raise SplitAccessError(f"Invalid fold index {fold!r}; expected integer 0..4.")
        holdout_ids = self._folds[fold]
        holdout_set = set(holdout_ids)
        fit_ids = tuple(sid for sid in self._train_fit_ids if sid not in holdout_set)
        if set(fit_ids) & holdout_set or (set(fit_ids) | holdout_set) != self._train_fit_set:
            raise SplitAccessError("Fold partition invariant violated.")
        return fit_ids, holdout_ids

    def verify_oof_prediction_provenance(
        self,
        fold_to_prediction_ids: dict[int, Sequence[str]],
        *,
        require_full_coverage: bool = True,
    ) -> None:
        """Verify each fold's OOF prediction IDs match that fold's holdout set strictly."""
        if not isinstance(fold_to_prediction_ids, dict) or not fold_to_prediction_ids:
            raise SplitAccessError("OOF provenance map must be a non-empty fold->ids mapping.")
        seen: set[str] = set()
        for fold, pred_ids in fold_to_prediction_ids.items():
            fit_ids, holdout_ids = self.get_fold_ids(fold)
            pred_list = list(pred_ids)
            if len(pred_list) != len(set(pred_list)):
                raise SplitAccessError(f"Fold {fold} OOF predictions contain duplicate IDs.")
            pred_set = frozenset(pred_list)
            if pred_set & self._test_set:
                raise SplitAccessError(f"Fold {fold} OOF predictions contain sealed test IDs.")
            if pred_set & self._val_set:
                raise SplitAccessError(f"Fold {fold} OOF predictions contain val IDs.")
            if pred_set & frozenset(fit_ids):
                raise SplitAccessError(
                    f"Fold {fold} OOF predictions contain in-fold fit IDs (leakage)."
                )
            if pred_set != frozenset(holdout_ids):
                raise SplitAccessError(
                    f"Fold {fold} OOF predictions do not exactly match fold holdout IDs."
                )
            if seen & pred_set:
                raise SplitAccessError(f"Fold {fold} OOF predictions overlap another fold.")
            seen |= set(pred_set)
        if require_full_coverage and seen != self._train_fit_set:
            raise SplitAccessError(
                "Combined OOF predictions do not cover every train_fit row exactly once."
            )

    def load_examples(
        self,
        purpose: str,
        reader: Callable[[tuple[str, ...]], Sequence[Any]],
        *,
        role: str | None = None,
        fold: int | None = None,
        fold_part: str | None = None,
    ) -> list[Any]:
        """Validate purpose/role/fold_part strictly BEFORE invoking reader and verify records."""
        if not isinstance(purpose, str) or purpose not in PURPOSE_TO_ROLE:
            raise SplitAccessError(
                f"Purpose {purpose!r} is forbidden or unknown for model-facing split loading."
            )
        allowed_role = PURPOSE_TO_ROLE[purpose]
        if role is not None and role != allowed_role:
            raise SplitAccessError(
                f"Role {role!r} is forbidden for purpose {purpose!r} (only {allowed_role!r} allowed)."
            )
        if fold is None and fold_part is not None:
            raise SplitAccessError(
                f"fold_part={fold_part!r} cannot be specified without an explicit fold index."
            )
        if fold is not None:
            if allowed_role != "train_fit":
                raise SplitAccessError("Fold selection is only permitted for train_fit purposes.")
            if purpose not in PURPOSE_TO_FOLD_PART:
                raise SplitAccessError(
                    f"Purpose {purpose!r} has no approved fold partition policy."
                )
            required_part = PURPOSE_TO_FOLD_PART[purpose]
            if fold_part is None:
                effective_part = required_part
            else:
                if not isinstance(fold_part, str) or fold_part not in _VALID_FOLD_PARTS:
                    raise SplitAccessError(
                        f"Unknown fold_part {fold_part!r}; expected 'fit' or 'holdout'."
                    )
                if fold_part != required_part:
                    raise SplitAccessError(
                        f"fold_part={fold_part!r} is forbidden for purpose {purpose!r} "
                        f"(only {required_part!r} is permitted)."
                    )
                effective_part = fold_part
            fit_ids, holdout_ids = self.get_fold_ids(fold)
            target_ids = fit_ids if effective_part == "fit" else holdout_ids
        elif allowed_role == "train_fit":
            target_ids = self._train_fit_ids
        else:
            target_ids = self._val_ids

        target_set = frozenset(target_ids)
        if target_set & self._test_set:
            raise SplitAccessError("Internal guard blocked sealed test ID leakage.")
        for sid in target_ids:
            src_split, _ = parse_source_id(sid, prefix=self._id_prefix)
            if src_split != "train":
                raise SplitAccessError(f"Non-train source ID {sid!r} blocked for {allowed_role!r}.")

        records = list(reader(target_ids))
        returned_ids = [_extract_record_id(rec) for rec in records]
        if len(returned_ids) != len(set(returned_ids)):
            raise SplitAccessError("Reader returned duplicate IDs.")
        returned_set = frozenset(returned_ids)
        if returned_set & self._test_set:
            raise SplitAccessError("Reader attempted to return sealed test IDs.")
        if allowed_role == "train_fit" and (returned_set & self._val_set):
            raise SplitAccessError("Reader attempted to leak val IDs into train_fit.")
        if allowed_role == "val" and (returned_set & self._train_fit_set):
            raise SplitAccessError("Reader attempted to leak train_fit IDs into val.")
        if returned_set != target_set:
            raise SplitAccessError(
                "Reader returned IDs that do not exactly match the requested split."
            )
        return records
