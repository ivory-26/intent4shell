"""Phase 6N deterministic concurrency and conflict-path tests for sealed_test_guard."""

from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import sealed_test_guard as stg  # noqa: E402

FREEZE = "a" * 64
SPLIT = "b" * 64
MB = "c" * 64
MT = "d" * 64
PB = "e" * 64
PT = "f" * 64


def _auth() -> dict[str, Any]:
    return {
        "status": "authorized",
        "purpose": "single_post_freeze_test_pass",
        "release_captain": "captain-synth",
        "freeze_sha256": FREEZE,
        "split_manifest_sha256": SPLIT,
        "models": ["baseline", "tuned"],
        "shared_authority_confirmed": True,
        "model_digests": {"baseline": MB, "tuned": MT},
        "policy_digests": {"baseline": PB, "tuned": PT},
    }


def _results_local() -> dict[str, Any]:
    return {
        "split": "test",
        "split_manifest_sha256": SPLIT,
        "freeze_sha256": FREEZE,
        "models": {"baseline": {"acc": 0.7}, "tuned": {"acc": 0.8}},
        "model_digests": {"baseline": MB, "tuned": MT},
        "policy_digests": {"baseline": PB, "tuned": PT},
        "paired_ids_sha256": "1" * 64,
    }


def _results_with_arrays() -> dict[str, Any]:
    row0_b = [2.0] + [-1.0] * 76
    row1_b = [-1.0, 2.0] + [-1.0] * 75
    row0_t = [3.0] + [-1.0] * 76
    row1_t = [-1.0, 3.0] + [-1.0] * 75
    return {
        **_results_local(),
        "ids": ["banking77:test:00001", "banking77:test:00002"],
        "labels": [0, 1],
        "logits_baseline": [row0_b, row1_b],
        "logits_tuned": [row0_t, row1_t],
    }


class _RecordingBackend:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.events: list[str] = []
        self.status: str | None = None

    def reserve_once(self, freeze_sha256: str, metadata: Mapping[str, Any]) -> None:
        with self.lock:
            self.events.append("reserve_once")
            if self.status is not None:
                raise stg.SealedTestGuardError("duplicate shared reservation")
            self.status = "reserved_in_progress"

    def mark_completed(self, freeze_sha256: str, receipt: Mapping[str, Any]) -> None:
        with self.lock:
            self.events.append("mark_completed")
            self.status = "completed"

    def mark_failed(self, freeze_sha256: str, error_type: str) -> None:
        with self.lock:
            self.events.append(f"mark_failed:{error_type}")
            self.status = "failed_uncertain_partial"


def test_a_loser_during_paused_writer_after_exclusive_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test A: Winner creates empty lock via O_CREAT|O_EXCL and pauses; loser must get SealedTestGuardError."""
    state_p = tmp_path / "state_a.json"
    res_p = tmp_path / "res_a.json"
    created = threading.Event()
    release = threading.Event()
    orig_os_open = os.open
    orig_fdopen = os.fdopen
    winner_tid = {"id": None}
    calls = {"n": 0}
    lock = threading.Lock()

    def _spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = orig_os_open(path, flags, *args, **kwargs)
        if Path(path) == state_p and (flags & os.O_EXCL):
            winner_tid["id"] = threading.get_ident()
            created.set()
        return fd

    def _spy_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        if threading.get_ident() == winner_tid["id"]:
            assert release.wait(timeout=5.0), "timed out waiting for release"
        return orig_fdopen(fd, *args, **kwargs)

    def _reader() -> dict[str, Any]:
        with lock:
            calls["n"] += 1
        return _results_local()

    monkeypatch.setattr(stg.os, "open", _spy_open)
    monkeypatch.setattr(stg.os, "fdopen", _spy_fdopen)

    winner_exc: list[BaseException] = []

    def _winner() -> None:
        try:
            stg.execute_single_sealed_test_pass(
                state_path=state_p,
                results_path=res_p,
                authorization=_auth(),
                expected_freeze_sha256=FREEZE,
                reader_fn=_reader,
                allow_local_test_only=True,
            )
        except BaseException as exc:
            winner_exc.append(exc)

    t_win = threading.Thread(target=_winner)
    t_win.start()
    try:
        assert created.wait(timeout=5.0), "winner did not reach os.open"
        # Loser observes empty mid-creation file BEFORE writer emits reserved_doc.
        with pytest.raises(stg.SealedTestGuardError, match="already exists"):
            stg.execute_single_sealed_test_pass(
                state_path=state_p,
                results_path=res_p,
                authorization=_auth(),
                expected_freeze_sha256=FREEZE,
                reader_fn=_reader,
                allow_local_test_only=True,
            )
    finally:
        release.set()
        t_win.join(timeout=5.0)
    assert not t_win.is_alive()
    assert not winner_exc, f"winner failed unexpectedly: {winner_exc}"
    assert calls["n"] == 1
    assert json.loads(state_p.read_text(encoding="utf-8"))["status"] == "completed"


def test_b_both_pass_precheck_loser_hits_file_exists_error_while_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test B: Both threads pass initial state_path.exists(); loser hits FileExistsError mid-write."""
    state_p = tmp_path / "state_b.json"
    res_p = tmp_path / "res_b.json"
    precheck_barrier = threading.Barrier(2, timeout=5.0)
    created = threading.Event()
    loser_done = threading.Event()
    orig_os_open = os.open
    orig_fdopen = os.fdopen
    winner_tid = {"id": None}
    calls = {"n": 0}
    lock = threading.Lock()

    def _spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path) == state_p and (flags & os.O_EXCL):
            precheck_barrier.wait()
            try:
                fd = orig_os_open(path, flags, *args, **kwargs)
            except FileExistsError:
                raise
            winner_tid["id"] = threading.get_ident()
            created.set()
            return fd
        return orig_os_open(path, flags, *args, **kwargs)

    def _spy_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        if threading.get_ident() == winner_tid["id"]:
            assert loser_done.wait(timeout=5.0), "loser did not finish in time"
        return orig_fdopen(fd, *args, **kwargs)

    def _reader() -> dict[str, Any]:
        with lock:
            calls["n"] += 1
        return _results_local()

    monkeypatch.setattr(stg.os, "open", _spy_open)
    monkeypatch.setattr(stg.os, "fdopen", _spy_fdopen)

    # First thread becomes winner; second thread waits until empty file is created then calls open -> FileExistsError.
    errors: dict[str, BaseException | None] = {"w1": None, "w2": None}

    def _w1() -> None:
        try:
            stg.execute_single_sealed_test_pass(
                state_path=state_p,
                results_path=res_p,
                authorization=_auth(),
                expected_freeze_sha256=FREEZE,
                reader_fn=_reader,
                allow_local_test_only=True,
            )
        except BaseException as exc:
            errors["w1"] = exc

    def _w2() -> None:
        try:
            assert created.wait(timeout=5.0)
            stg.execute_single_sealed_test_pass(
                state_path=state_p,
                results_path=res_p,
                authorization=_auth(),
                expected_freeze_sha256=FREEZE,
                reader_fn=_reader,
                allow_local_test_only=True,
            )
        except BaseException as exc:
            errors["w2"] = exc
        finally:
            loser_done.set()

    # For w2 to pass precheck while state_p does not exist, synchronize via custom exists check.
    monkeypatch.undo()
    precheck_gate = threading.Barrier(2, timeout=5.0)
    orig_exists = Path.exists

    def _sync_exists(self: Path) -> bool:
        res = orig_exists(self)
        if self == state_p and not res:
            precheck_gate.wait()
        return res

    def _open_race(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path) == state_p and (flags & os.O_EXCL):
            if threading.get_ident() == t2.ident:
                assert created.wait(timeout=5.0)
                return orig_os_open(path, flags, *args, **kwargs)  # must raise FileExistsError
            fd = orig_os_open(path, flags, *args, **kwargs)
            winner_tid["id"] = threading.get_ident()
            created.set()
            return fd
        return orig_os_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", _sync_exists)
    monkeypatch.setattr(stg.os, "open", _open_race)
    monkeypatch.setattr(stg.os, "fdopen", _spy_fdopen)

    t1 = threading.Thread(target=_w1)
    t2 = threading.Thread(target=_w2)

    # Remove extra wait inside _w2 because _open_race gates t2 on created!
    def _w2_clean() -> None:
        try:
            stg.execute_single_sealed_test_pass(
                state_path=state_p,
                results_path=res_p,
                authorization=_auth(),
                expected_freeze_sha256=FREEZE,
                reader_fn=_reader,
                allow_local_test_only=True,
            )
        except BaseException as exc:
            errors["w2"] = exc
        finally:
            loser_done.set()

    t2 = threading.Thread(target=_w2_clean)
    t1.start()
    t2.start()
    try:
        assert loser_done.wait(timeout=5.0)
    finally:
        loser_done.set()
        created.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
    assert not t1.is_alive() and not t2.is_alive()
    assert errors["w1"] is None, f"winner failed: {errors['w1']!r}"
    assert isinstance(errors["w2"], stg.SealedTestGuardError), f"bad loser exc: {errors['w2']!r}"
    assert calls["n"] == 1
    assert json.loads(state_p.read_text(encoding="utf-8"))["status"] == "completed"


@pytest.mark.parametrize(
    "label,content",
    [
        ("c_empty", ""),
        ("d_partial_json", '{"status": "reserved_in_progr'),
        ("e_non_mapping_list", "[1, 2, 3]"),
        ("e_non_mapping_scalar", '"hello"'),
        ("e_non_mapping_null", "null"),
    ],
)
def test_c_d_e_preexisting_invalid_state_files_fail_closed(
    tmp_path: Path, label: str, content: str
) -> None:
    state_p = tmp_path / f"{label}.json"
    res_p = tmp_path / f"{label}_res.json"
    state_p.write_text(content, encoding="utf-8")
    calls = {"n": 0}

    def _reader() -> dict[str, Any]:
        calls["n"] += 1
        return _results_local()

    with pytest.raises(stg.SealedTestGuardError, match="already exists"):
        stg.execute_single_sealed_test_pass(
            state_path=state_p,
            results_path=res_p,
            authorization=_auth(),
            expected_freeze_sha256=FREEZE,
            reader_fn=_reader,
            allow_local_test_only=True,
        )
    assert calls["n"] == 0
    assert state_p.read_text(encoding="utf-8") == content
    assert not res_p.exists()


def test_f_existing_completed_receipt_preserved_and_denied(tmp_path: Path) -> None:
    state_p = tmp_path / "done.json"
    res_p = tmp_path / "done_res.json"
    calls = {"n": 0}

    def _reader() -> dict[str, Any]:
        calls["n"] += 1
        return _results_local()

    stg.execute_single_sealed_test_pass(
        state_path=state_p,
        results_path=res_p,
        authorization=_auth(),
        expected_freeze_sha256=FREEZE,
        reader_fn=_reader,
        allow_local_test_only=True,
    )
    orig_state = state_p.read_bytes()
    orig_res = res_p.read_bytes()
    assert calls["n"] == 1

    with pytest.raises(stg.SealedTestGuardError, match="completed"):
        stg.execute_single_sealed_test_pass(
            state_path=state_p,
            results_path=tmp_path / "other_res.json",
            authorization=_auth(),
            expected_freeze_sha256=FREEZE,
            reader_fn=_reader,
            allow_local_test_only=True,
        )
    assert calls["n"] == 1
    assert state_p.read_bytes() == orig_state
    assert res_p.read_bytes() == orig_res


def test_g_simulated_state_read_failure_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_p = tmp_path / "unreadable.json"
    state_p.write_text('{"status": "completed"}', encoding="utf-8")
    calls = {"n": 0}

    def _bad_load(_p: Path) -> dict[str, Any]:
        raise PermissionError("simulated EACCES")

    monkeypatch.setattr(stg, "load_json", _bad_load)
    with pytest.raises(stg.SealedTestGuardError, match="already exists"):
        stg.execute_single_sealed_test_pass(
            state_path=state_p,
            results_path=tmp_path / "u_res.json",
            authorization=_auth(),
            expected_freeze_sha256=FREEZE,
            reader_fn=lambda: calls.__setitem__("n", calls["n"] + 1) or _results_local(),
            allow_local_test_only=True,
        )
    assert calls["n"] == 0


def test_h_shared_claim_then_local_open_failure_vs_ambiguous_file_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # H1: genuine owner hits non-FileExistsError OSError during local os.open -> marks claim failed safely.
    backend1 = _RecordingBackend()
    state_1 = tmp_path / "h1.json"
    calls = {"n": 0}
    orig_open = os.open

    def _perm_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path) == state_1 and (flags & os.O_EXCL):
            raise PermissionError("simulated local create failure")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(stg.os, "open", _perm_open)
    with pytest.raises(stg.SealedTestGuardError, match="local reservation"):
        stg.execute_single_sealed_test_pass(
            state_path=state_1,
            results_path=tmp_path / "h1_res.json",
            authorization=_auth(),
            expected_freeze_sha256=FREEZE,
            reader_fn=lambda: calls.__setitem__("n", calls["n"] + 1) or _results_with_arrays(),
            reservation_backend=backend1,
        )
    assert calls["n"] == 0
    assert backend1.status == "failed_uncertain_partial"
    assert backend1.events == ["reserve_once", "mark_failed:PermissionError"]
    assert not state_1.exists()

    # H2: FileExistsError right after reserve_once (ambiguous ownership) -> DO NOT overwrite/mark other reservation failed!
    backend2 = _RecordingBackend()
    state_2 = tmp_path / "h2.json"

    def _race_exists_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path) == state_2 and (flags & os.O_EXCL):
            state_2.write_text('{"status": "reserved_in_progress"}', encoding="utf-8")
            raise FileExistsError("another writer appeared")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(stg.os, "open", _race_exists_open)
    with pytest.raises(stg.SealedTestGuardError, match="already exists"):
        stg.execute_single_sealed_test_pass(
            state_path=state_2,
            results_path=tmp_path / "h2_res.json",
            authorization=_auth(),
            expected_freeze_sha256=FREEZE,
            reader_fn=lambda: calls.__setitem__("n", calls["n"] + 1) or _results_with_arrays(),
            reservation_backend=backend2,
        )
    assert calls["n"] == 0
    # Must NOT have called mark_failed because another lock appeared (ambiguous ownership)!
    assert backend2.events == ["reserve_once"]
    assert backend2.status == "reserved_in_progress"
    assert json.loads(state_2.read_text(encoding="utf-8"))["status"] == "reserved_in_progress"
