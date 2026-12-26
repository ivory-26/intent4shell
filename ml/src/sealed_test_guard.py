"""Deny-by-default single-pass sealed-test guard with durable receipt verification (Issue #6).

Separates checkpoint-identity approval from release-captain sealed-test authorization.
One shared pass covers both models. Atomically reserves state BEFORE invoking any reader,
durably writes and re-verifies results BEFORE marking completed, preserves an uncertain
failure lock on any crash/IO error (no auto-reset, no double reads), and allows report
regeneration ONLY after verifying the saved bytes digest, roles, split, and freeze.

A local filesystem lock + `shared_authority_confirmed=True` boolean CANNOT coordinate
multiple machines. Real execution is disabled unless an explicit trusted
`reservation_backend` (shared authority) is supplied.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

if __package__ in (None, ""):
    from contracts_io import atomic_write_json, load_json, sha256_file, sha256_json
    from eval_bootstrap import compute_canonical_array_sha256, validate_paired_inputs
else:
    from .contracts_io import atomic_write_json, load_json, sha256_file, sha256_json
    from .eval_bootstrap import compute_canonical_array_sha256, validate_paired_inputs

ARRAY_PAYLOAD_KEYS = ("ids", "labels", "logits_baseline", "logits_tuned")
ARRAY_DIGEST_KEYS = (
    "paired_ids_sha256",
    "labels_sha256",
    "logits_baseline_sha256",
    "logits_tuned_sha256",
)

REQUIRED_RESULT_KEYS = (
    "split",
    "split_manifest_sha256",
    "freeze_sha256",
    "models",
    "model_digests",
    "policy_digests",
    "paired_ids_sha256",
)


class SharedReservationBackend(Protocol):
    """Protocol for an external cross-machine single-pass reservation authority."""

    def reserve_once(self, freeze_sha256: str, metadata: Mapping[str, Any]) -> None: ...
    def mark_completed(self, freeze_sha256: str, receipt: Mapping[str, Any]) -> None: ...
    def mark_failed(self, freeze_sha256: str, error_type: str) -> None: ...


class SealedTestGuardError(RuntimeError):
    """Raised whenever sealed-test authorization, durability, or single-pass invariants fail."""


def _require_hex64(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise SealedTestGuardError(f"Denied: {field} must be a 64-char hex SHA-256.")
    return value


def _read_existing_state_status(state_path: Path) -> str:
    """Best-effort read of an existing state file's status; never raises or alters the lock."""
    try:
        if not state_path.is_file() or state_path.is_symlink():
            return "unknown"
        existing = load_json(state_path)
        if not isinstance(existing, Mapping):
            return "unknown"
        raw_status = existing.get("status")
        return str(raw_status) if raw_status else "unknown"
    except Exception:
        return "unknown"


def _deny_existing_state(state_path: Path) -> SealedTestGuardError:
    status = _read_existing_state_status(state_path)
    return SealedTestGuardError(
        f"Denied: sealed-test state already exists (status={status!r}); automatic reset forbidden."
    )


def _validate_authorization(
    auth: Mapping[str, Any] | None,
    *,
    expected_freeze_sha256: str,
    expected_models: tuple[str, ...] = ("baseline", "tuned"),
) -> dict[str, Any]:
    if not isinstance(auth, Mapping):
        raise SealedTestGuardError("Denied: missing release-captain sealed-test authorization.")
    if auth.get("status") != "authorized":
        raise SealedTestGuardError(
            f"Denied: authorization status must be 'authorized', got {auth.get('status')!r}."
        )
    if auth.get("purpose") != "single_post_freeze_test_pass":
        raise SealedTestGuardError(
            "Denied: authorization purpose mismatch (identity approval is insufficient)."
        )
    captain = str(auth.get("release_captain") or "").strip()
    if not captain:
        raise SealedTestGuardError("Denied: missing release_captain identifier.")
    if auth.get("freeze_sha256") != expected_freeze_sha256:
        raise SealedTestGuardError("Denied: stale or mismatched freeze_sha256.")
    models = tuple(auth.get("models") or ())
    if set(models) != set(expected_models) or len(models) != len(expected_models):
        raise SealedTestGuardError(
            f"Denied: single shared pass must cover exact models {expected_models}, got {models}."
        )
    if auth.get("shared_authority_confirmed") is not True:
        raise SealedTestGuardError("Denied: shared_authority_confirmed must be strictly True.")
    split_sha = _require_hex64(auth.get("split_manifest_sha256"), "split_manifest_sha256")
    for dkey in ("model_digests", "policy_digests"):
        dmap = auth.get(dkey)
        if not isinstance(dmap, Mapping) or set(dmap.keys()) != set(expected_models):
            raise SealedTestGuardError(f"Denied: authorization missing exact {dkey}.")
        for role in expected_models:
            _require_hex64(dmap[role], f"{dkey}.{role}")
    return {
        "release_captain": captain,
        "freeze_sha256": expected_freeze_sha256,
        "split_manifest_sha256": split_sha,
        "model_digests": {r: auth["model_digests"][r] for r in expected_models},
        "policy_digests": {r: auth["policy_digests"][r] for r in expected_models},
    }


def _compute_and_bind_array_digests(
    payload: dict[str, Any], *, require_arrays: bool
) -> dict[str, str]:
    """Validate persisted arrays and compute canonical digests (never trust caller hashes alone)."""
    has_any = any(k in payload for k in ARRAY_PAYLOAD_KEYS)
    if not require_arrays and not has_any:
        return {}
    missing = [k for k in ARRAY_PAYLOAD_KEYS if k not in payload]
    if missing:
        raise SealedTestGuardError(f"Sealed-test results missing required array keys: {missing}.")
    try:
        ids_clean, y, zb, zt = validate_paired_inputs(
            ids=payload["ids"],
            labels=payload["labels"],
            logits_baseline=payload["logits_baseline"],
            logits_tuned=payload["logits_tuned"],
        )
    except ValueError as exc:
        raise SealedTestGuardError(f"Malformed sealed-test result arrays: {exc}") from exc

    computed = {
        "paired_ids_sha256": sha256_json(ids_clean),
        "labels_sha256": compute_canonical_array_sha256(y),
        "logits_baseline_sha256": compute_canonical_array_sha256(zb),
        "logits_tuned_sha256": compute_canonical_array_sha256(zt),
    }
    for key, exp_digest in computed.items():
        if key in payload and payload[key] != exp_digest:
            raise SealedTestGuardError(
                f"Sealed-test results {key} disagrees with actual array content."
            )
    payload.update(computed)
    return computed


def _verify_result_payload(
    payload: Any,
    *,
    expected_freeze_sha256: str,
    expected_split_sha256: str,
    expected_model_digests: Mapping[str, str],
    expected_policy_digests: Mapping[str, str],
    require_arrays: bool = True,
) -> tuple[dict[str, Any], dict[str, str]]:
    if not isinstance(payload, Mapping):
        raise SealedTestGuardError("Sealed-test results must be a JSON object.")
    for key in REQUIRED_RESULT_KEYS:
        if key not in payload and not (key == "paired_ids_sha256" and "ids" in payload):
            raise SealedTestGuardError(f"Sealed-test results missing required key: {key!r}.")
    if payload.get("split") != "test":
        raise SealedTestGuardError(
            f"Sealed-test results split must be 'test', got {payload.get('split')!r}."
        )
    if payload.get("freeze_sha256") != expected_freeze_sha256:
        raise SealedTestGuardError("Sealed-test results freeze_sha256 mismatch.")
    if payload.get("split_manifest_sha256") != expected_split_sha256:
        raise SealedTestGuardError("Sealed-test results split_manifest_sha256 mismatch.")
    if set((payload.get("models") or {}).keys()) != {"baseline", "tuned"}:
        raise SealedTestGuardError("Sealed-test results must cover exact baseline and tuned roles.")
    if dict(payload.get("model_digests") or {}) != dict(expected_model_digests):
        raise SealedTestGuardError("Sealed-test results model_digests mismatch.")
    if dict(payload.get("policy_digests") or {}) != dict(expected_policy_digests):
        raise SealedTestGuardError("Sealed-test results policy_digests mismatch.")
    out = dict(payload)
    array_digests = _compute_and_bind_array_digests(out, require_arrays=require_arrays)
    if not array_digests:
        _require_hex64(out.get("paired_ids_sha256"), "results.paired_ids_sha256")
    return out, array_digests


def execute_single_sealed_test_pass(
    *,
    state_path: Path,
    results_path: Path,
    authorization: Mapping[str, Any] | None,
    expected_freeze_sha256: str,
    reader_fn: Callable[[], dict[str, Any]],
    reservation_backend: SharedReservationBackend | None = None,
    allow_local_test_only: bool = False,
) -> dict[str, Any]:
    """Reserve atomically, persist & re-verify results durably, THEN commit receipt."""
    if reservation_backend is None and allow_local_test_only is not True:
        raise SealedTestGuardError(
            "Denied: real sealed-test execution disabled without a trusted shared reservation backend "
            "(a local lock and boolean flag cannot coordinate multiple machines)."
        )
    meta = _validate_authorization(authorization, expected_freeze_sha256=expected_freeze_sha256)
    if state_path.is_symlink() or results_path.is_symlink():
        raise SealedTestGuardError("Denied: state_path and results_path must not be symlinks.")
    if state_path.resolve() == results_path.resolve():
        raise SealedTestGuardError("Denied: state_path and results_path must not alias each other.")
    # Reject pre-existing state/results and unready output parents BEFORE reservation or reading!
    if state_path.exists():
        raise _deny_existing_state(state_path)
    if results_path.exists():
        raise SealedTestGuardError(
            f"Denied: pre-existing results_path blocks reservation and read: {results_path}"
        )
    for parent in (state_path.parent, results_path.parent):
        if parent.exists() and not parent.is_dir():
            raise SealedTestGuardError(f"Denied: output parent is not a directory: {parent}")
        if parent.is_symlink():
            raise SealedTestGuardError(f"Denied: output parent must not be a symlink: {parent}")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    if reservation_backend is not None:
        reservation_backend.reserve_once(expected_freeze_sha256, meta)

    try:
        fd = os.open(str(state_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        # Ambiguous ownership if another lock appeared: never call mark_failed or touch the lock.
        raise _deny_existing_state(state_path) from exc
    except OSError as exc:
        # Genuine claim owner failed before creating any local lock file; record failure safely.
        if reservation_backend is not None:
            with contextlib.suppress(Exception):
                reservation_backend.mark_failed(expected_freeze_sha256, type(exc).__name__)
        raise SealedTestGuardError(
            "Denied: local reservation file creation failed after shared claim; reservation locked."
        ) from exc

    reserved_doc = {
        "status": "reserved_in_progress",
        "test_eval_count": 1,
        "split": "test",
        "freeze_sha256": meta["freeze_sha256"],
        "split_manifest_sha256": meta["split_manifest_sha256"],
        "model_digests": meta["model_digests"],
        "policy_digests": meta["policy_digests"],
        "release_captain": meta["release_captain"],
    }

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(reserved_doc, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        require_arrays = reservation_backend is not None
        results = reader_fn()
        verified_payload, pre_digests = _verify_result_payload(
            results,
            expected_freeze_sha256=meta["freeze_sha256"],
            expected_split_sha256=meta["split_manifest_sha256"],
            expected_model_digests=meta["model_digests"],
            expected_policy_digests=meta["policy_digests"],
            require_arrays=require_arrays,
        )
        if results_path.exists() or results_path.is_symlink():
            raise SealedTestGuardError(
                f"Refusing to overwrite existing results_path: {results_path}"
            )
        # Durable write BEFORE marking completed!
        atomic_write_json(results_path, verified_payload)
        # Reopen and re-verify persisted bytes, arrays, and digests before committing receipt.
        reopened = load_json(results_path)
        reopened_verified, post_digests = _verify_result_payload(
            reopened,
            expected_freeze_sha256=meta["freeze_sha256"],
            expected_split_sha256=meta["split_manifest_sha256"],
            expected_model_digests=meta["model_digests"],
            expected_policy_digests=meta["policy_digests"],
            require_arrays=require_arrays,
        )
        if pre_digests != post_digests:
            raise SealedTestGuardError(
                "Reopened persisted array digests differ from pre-write digests."
            )
        results_sha = sha256_file(results_path)
        receipt = {
            **reserved_doc,
            "status": "completed",
            "results_saved": True,
            "results_sha256": results_sha,
            "paired_ids_sha256": reopened_verified["paired_ids_sha256"],
            **post_digests,
        }
        if reservation_backend is not None:
            reservation_backend.mark_completed(expected_freeze_sha256, receipt)
        atomic_write_json(state_path, receipt)
        return {
            "status": "completed",
            "test_eval_count": 1,
            "receipt": receipt,
            "results": reopened_verified,
        }
    except Exception as exc:
        backend_err_type: str | None = None
        if reservation_backend is not None:
            try:
                reservation_backend.mark_failed(expected_freeze_sha256, type(exc).__name__)
            except Exception as backend_exc:
                backend_err_type = type(backend_exc).__name__
        fail_doc: dict[str, Any] = {
            **reserved_doc,
            "status": "failed_uncertain_partial",
            "error_type": type(exc).__name__,
        }
        if backend_err_type is not None:
            fail_doc["backend_mark_failed_error_type"] = backend_err_type
        atomic_write_json(state_path, fail_doc)
        raise SealedTestGuardError(
            "Sealed-test pass failed after reservation; state locked at failed_uncertain_partial."
        ) from exc


def regenerate_from_saved_results(
    *,
    state_path: Path,
    saved_results_path: Path,
    expected_freeze_sha256: str,
    build_report_fn: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Regenerate reports ONLY after verifying receipt, raw-byte SHA-256, roles, split, and freeze."""
    if not state_path.is_file() or state_path.is_symlink():
        raise SealedTestGuardError(
            "Cannot regenerate: completed sealed-test receipt missing or symlink."
        )
    state = load_json(state_path)
    if state.get("status") != "completed":
        raise SealedTestGuardError(f"Cannot regenerate from state status={state.get('status')!r}.")
    cnt = state.get("test_eval_count")
    if isinstance(cnt, bool) or cnt != 1:
        raise SealedTestGuardError(f"Cannot regenerate: invalid test_eval_count={cnt!r}.")
    if state.get("freeze_sha256") != expected_freeze_sha256:
        raise SealedTestGuardError("Cannot regenerate: freeze_sha256 mismatch.")
    if not saved_results_path.is_file() or saved_results_path.is_symlink():
        raise SealedTestGuardError("Saved approved results file missing or symlink.")
    exp_sha = _require_hex64(state.get("results_sha256"), "receipt.results_sha256")
    actual_sha = sha256_file(saved_results_path)
    if actual_sha != exp_sha:
        raise SealedTestGuardError(
            f"Saved results SHA-256 mismatch: actual={actual_sha}, receipt={exp_sha}."
        )
    saved = load_json(saved_results_path)
    has_receipt_array_digests = any(k in state for k in ARRAY_DIGEST_KEYS[1:])
    saved_verified, computed_digests = _verify_result_payload(
        saved,
        expected_freeze_sha256=expected_freeze_sha256,
        expected_split_sha256=str(state.get("split_manifest_sha256") or ""),
        expected_model_digests=state.get("model_digests") or {},
        expected_policy_digests=state.get("policy_digests") or {},
        require_arrays=has_receipt_array_digests,
    )
    for key in ARRAY_DIGEST_KEYS:
        if key in computed_digests and state.get(key) != computed_digests[key]:
            raise SealedTestGuardError(f"Saved results {key} does not match receipt.")
    return build_report_fn(saved_verified)
