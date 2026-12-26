"""Synthetic 10-scenario regression matrix for SharedReservationBackend adapter (Phase 6G.1)."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.sealed_test_guard import (  # noqa: E402
    SealedTestGuardError,
    execute_single_sealed_test_pass,
    regenerate_from_saved_results,
)

FREEZE = "a" * 64
SPLIT = "b" * 64
MB = "c" * 64
MT = "d" * 64
PB = "e" * 64
PT = "f" * 64


def _auth(*, freeze: str = FREEZE, split: str = SPLIT) -> dict[str, Any]:
    return {
        "status": "authorized",
        "purpose": "single_post_freeze_test_pass",
        "release_captain": "test-captain",
        "freeze_sha256": freeze,
        "split_manifest_sha256": split,
        "models": ["baseline", "tuned"],
        "shared_authority_confirmed": True,
        "model_digests": {"baseline": MB, "tuned": MT},
        "policy_digests": {"baseline": PB, "tuned": PT},
    }


def _results_payload(*, freeze: str = FREEZE, split: str = SPLIT) -> dict[str, Any]:
    row0_b = [2.0] + [-1.0] * 76
    row1_b = [-1.0, 2.0] + [-1.0] * 75
    row0_t = [3.0] + [-1.0] * 76
    row1_t = [-1.0, 3.0] + [-1.0] * 75
    return {
        "split": "test",
        "freeze_sha256": freeze,
        "split_manifest_sha256": split,
        "models": {"baseline": {"accuracy": 0.7}, "tuned": {"accuracy": 0.8}},
        "model_digests": {"baseline": MB, "tuned": MT},
        "policy_digests": {"baseline": PB, "tuned": PT},
        "ids": ["banking77:test:00001", "banking77:test:00002"],
        "labels": [0, 1],
        "logits_baseline": [row0_b, row1_b],
        "logits_tuned": [row0_t, row1_t],
    }


class _InMemorySharedBackend:
    """Thread-safe synthetic backend (test-only; NOT a production cross-machine store)."""

    def __init__(self, *, fail_reserve: bool = False, fail_mark_failed: bool = False) -> None:
        self._lock = threading.Lock()
        self.records: dict[str, dict[str, Any]] = {}
        self.fail_reserve = fail_reserve
        self.fail_mark_failed = fail_mark_failed

    def reserve_once(self, freeze_sha256: str, metadata: Mapping[str, Any]) -> None:
        if self.fail_reserve:
            raise ConnectionError("backend unavailable")
        with self._lock:
            if freeze_sha256 in self.records:
                raise SealedTestGuardError("duplicate reservation")
            self.records[freeze_sha256] = {"status": "reserved_in_progress", "meta": dict(metadata)}

    def mark_completed(self, freeze_sha256: str, receipt: Mapping[str, Any]) -> None:
        with self._lock:
            rec = self.records.get(freeze_sha256)
            if not rec or rec["status"] != "reserved_in_progress":
                raise SealedTestGuardError("invalid transition to completed")
            rec["status"] = "completed"
            rec["receipt"] = dict(receipt)

    def mark_failed(self, freeze_sha256: str, error_type: str) -> None:
        if self.fail_mark_failed:
            raise ConnectionError("backend unavailable during mark_failed")
        with self._lock:
            rec = self.records.get(freeze_sha256)
            if rec and rec["status"] == "reserved_in_progress":
                rec["status"] = "failed_uncertain_partial"
                rec["error_type"] = error_type


def test_concurrent_reservation_and_duplicate_rejection(tmp_path: Path) -> None:
    backend = _InMemorySharedBackend()
    outcomes: list[str] = []
    barrier = threading.Barrier(2)

    def worker(idx: int) -> None:
        barrier.wait()
        try:
            execute_single_sealed_test_pass(
                state_path=tmp_path / f"state_{idx}.json",
                results_path=tmp_path / f"res_{idx}.json",
                authorization=_auth(),
                expected_freeze_sha256=FREEZE,
                reader_fn=_results_payload,
                reservation_backend=backend,
            )
            outcomes.append("ok")
        except SealedTestGuardError:
            outcomes.append("denied")

    t0 = threading.Thread(target=worker, args=(0,))
    t1 = threading.Thread(target=worker, args=(1,))
    t0.start()
    t1.start()
    t0.join()
    t1.join()
    assert sorted(outcomes) == ["denied", "ok"]
    assert backend.records[FREEZE]["status"] == "completed"


def test_crash_after_reservation_and_backend_mark_failed_outage(tmp_path: Path) -> None:
    backend = _InMemorySharedBackend(fail_mark_failed=True)
    calls = 0

    def boom() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        raise RuntimeError("simulated scoring crash")

    state_p = tmp_path / "state.json"
    with pytest.raises(SealedTestGuardError, match="failed_uncertain_partial"):
        execute_single_sealed_test_pass(
            state_path=state_p,
            results_path=tmp_path / "res.json",
            authorization=_auth(),
            expected_freeze_sha256=FREEZE,
            reader_fn=boom,
            reservation_backend=backend,
        )
    assert calls == 1
    st = json.loads(state_p.read_text(encoding="utf-8"))
    assert st["status"] == "failed_uncertain_partial"
    assert st["backend_mark_failed_error_type"] == "ConnectionError"

    # Retry rejected without invoking reader_fn again.
    with pytest.raises(SealedTestGuardError):
        execute_single_sealed_test_pass(
            state_path=state_p,
            results_path=tmp_path / "res.json",
            authorization=_auth(),
            expected_freeze_sha256=FREEZE,
            reader_fn=boom,
            reservation_backend=backend,
        )
    assert calls == 1


def test_replay_tamper_mismatch_and_outage_guards(tmp_path: Path) -> None:
    # Outage on reserve_once fails closed before creating state or calling reader.
    outage = _InMemorySharedBackend(fail_reserve=True)
    called = 0

    def spy() -> dict[str, Any]:
        nonlocal called
        called += 1
        return _results_payload()

    with pytest.raises(ConnectionError):
        execute_single_sealed_test_pass(
            state_path=tmp_path / "o_state.json",
            results_path=tmp_path / "o_res.json",
            authorization=_auth(),
            expected_freeze_sha256=FREEZE,
            reader_fn=spy,
            reservation_backend=outage,
        )
    assert called == 0
    assert not (tmp_path / "o_state.json").exists()

    # Completed-result replay requires zero additional scoring calls.
    backend = _InMemorySharedBackend()
    st_p = tmp_path / "state.json"
    res_p = tmp_path / "res.json"
    execute_single_sealed_test_pass(
        state_path=st_p,
        results_path=res_p,
        authorization=_auth(),
        expected_freeze_sha256=FREEZE,
        reader_fn=spy,
        reservation_backend=backend,
    )
    assert called == 1
    regen = regenerate_from_saved_results(
        state_path=st_p,
        saved_results_path=res_p,
        expected_freeze_sha256=FREEZE,
        build_report_fn=lambda p: {"ok": True, "n": len(p["ids"])},
    )
    assert regen == {"ok": True, "n": 2}
    assert called == 1

    # Wrong freeze rejected on regenerate.
    with pytest.raises(SealedTestGuardError, match="freeze_sha256"):
        regenerate_from_saved_results(
            state_path=st_p,
            saved_results_path=res_p,
            expected_freeze_sha256="9" * 64,
            build_report_fn=lambda p: {"ok": True},
        )

    # Mutated results bytes rejected.
    tampered = json.loads(res_p.read_text(encoding="utf-8"))
    tampered["logits_tuned"][0][0] = 9.0
    res_p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(SealedTestGuardError, match="SHA-256 mismatch"):
        regenerate_from_saved_results(
            state_path=st_p,
            saved_results_path=res_p,
            expected_freeze_sha256=FREEZE,
            build_report_fn=lambda p: {"ok": True},
        )

    # Stale/foreign reservation rejected pre-read.
    with pytest.raises(SealedTestGuardError, match="stale or mismatched"):
        execute_single_sealed_test_pass(
            state_path=tmp_path / "s2.json",
            results_path=tmp_path / "r2.json",
            authorization=_auth(freeze="1" * 64),
            expected_freeze_sha256=FREEZE,
            reader_fn=spy,
            reservation_backend=backend,
        )
    assert called == 1

    # No backend without allow_local_test_only fails closed.
    with pytest.raises(SealedTestGuardError, match="disabled without a trusted shared"):
        execute_single_sealed_test_pass(
            state_path=tmp_path / "s3.json",
            results_path=tmp_path / "r3.json",
            authorization=_auth(),
            expected_freeze_sha256=FREEZE,
            reader_fn=spy,
            reservation_backend=None,
        )
    assert called == 1
