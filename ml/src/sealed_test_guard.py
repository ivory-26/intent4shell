"""Deny-by-default single-pass sealed-test guard (Issue #6).

Separates checkpoint-identity approval from release-captain sealed-test authorization.
One shared pass covers both models. Atomically reserves state BEFORE invoking any reader,
fails closed on uncertain partial execution or concurrent invocations, and never resets
state automatically. Allows regenerating reports from saved approved results without a
second read.

NOTE: A local filesystem reservation cannot coordinate multiple machines. If no shared
authority exists, real sealed-test execution MUST remain disabled.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from contracts_io import atomic_write_json, load_json
else:
    from .contracts_io import atomic_write_json, load_json


class SealedTestGuardError(RuntimeError):
    """Raised whenever sealed-test authorization, concurrency, or single-pass invariants fail."""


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
        raise SealedTestGuardError(
            "Denied: local lock alone cannot coordinate multiple machines; shared_authority_confirmed must be True."
        )
    return {"release_captain": captain, "freeze_sha256": expected_freeze_sha256}


def execute_single_sealed_test_pass(
    *,
    state_path: Path,
    authorization: Mapping[str, Any] | None,
    expected_freeze_sha256: str,
    reader_fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Reserve atomically BEFORE calling reader_fn; fail closed on rerun, crash, or concurrency."""
    meta = _validate_authorization(authorization, expected_freeze_sha256=expected_freeze_sha256)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic O_CREAT | O_EXCL prevents concurrent or repeat reservations on the local host.
    try:
        fd = os.open(str(state_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        existing = load_json(state_path) if state_path.is_file() else {}
        status = existing.get("status", "unknown")
        raise SealedTestGuardError(
            f"Denied: sealed-test state already exists (status={status!r}); automatic reset forbidden."
        ) from exc

    reserved_doc = {
        "status": "reserved_in_progress",
        "test_eval_count": 1,
        "freeze_sha256": meta["freeze_sha256"],
        "release_captain": meta["release_captain"],
    }
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(reserved_doc, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        raise

    # Reader executes AFTER durable reservation; any crash leaves status='reserved_in_progress' (fail closed).
    try:
        results = reader_fn()
    except Exception as exc:
        atomic_write_json(
            state_path,
            {
                **reserved_doc,
                "status": "failed_uncertain_partial",
                "error_type": type(exc).__name__,
            },
        )
        raise SealedTestGuardError(
            "Sealed-test pass failed after reservation; state locked at failed_uncertain_partial."
        ) from exc

    atomic_write_json(
        state_path,
        {**reserved_doc, "status": "completed", "results_saved": True},
    )
    return {"status": "completed", "test_eval_count": 1, "results": results}


def regenerate_from_saved_results(
    *,
    state_path: Path,
    saved_results_path: Path,
    expected_freeze_sha256: str,
    build_report_fn: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Regenerate reports from an already-completed single pass WITHOUT reading sealed test again."""
    if not state_path.is_file():
        raise SealedTestGuardError("Cannot regenerate: no completed sealed-test state found.")
    state = load_json(state_path)
    if state.get("status") != "completed" or state.get("test_eval_count") != 1:
        raise SealedTestGuardError(
            f"Cannot regenerate from state status={state.get('status')!r}, count={state.get('test_eval_count')!r}."
        )
    if state.get("freeze_sha256") != expected_freeze_sha256:
        raise SealedTestGuardError("Cannot regenerate: freeze_sha256 mismatch.")
    if not saved_results_path.is_file() or saved_results_path.is_symlink():
        raise SealedTestGuardError("Saved approved results file missing or symlink.")
    saved = load_json(saved_results_path)
    return build_report_fn(saved)
