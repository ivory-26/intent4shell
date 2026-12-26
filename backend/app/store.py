"""Single-writer SQLite store for anonymized predictions and feedback events.

Implements the schema, pragmas, migration (``user_version``), privacy defaults,
30-day retention, and async-safe throttled ``after_write`` Volume commit hook
specified in ``docs/SECURITY_PRIVACY.md`` §3–4 and Issue #11. Never stores raw
message text.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import logging
import secrets
import sqlite3
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from backend.app.schemas import FeedbackStatsResponse, FeedbackType, RouteResponse

SCHEMA_VERSION = 2
MAX_FEEDBACK_NOTE_CHARS = 500
_LOGGER = logging.getLogger("intentfit.backend")

_CREATE_PREDICTIONS_SQL = """
CREATE TABLE IF NOT EXISTS feedback_predictions (
    request_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    predicted_intent TEXT NOT NULL,
    queue_id TEXT NOT NULL,
    risk_tier TEXT NOT NULL,
    action TEXT NOT NULL,
    p1 REAL NOT NULL,
    margin REAL NOT NULL,
    entropy_norm REAL NOT NULL,
    energy_score REAL NOT NULL,
    oos_flagged INTEGER NOT NULL,
    cross_queue_conflict INTEGER NOT NULL,
    runtime_used TEXT NOT NULL,
    model_version TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    policy_overridden INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    text_sha256 TEXT NULL,
    text_len INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    client_id TEXT NULL
);
"""

_CREATE_API_CLIENTS_SQL = """
CREATE TABLE IF NOT EXISTS api_clients (
    client_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    key_prefix TEXT NOT NULL UNIQUE,
    key_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked_at TEXT NULL,
    rotated_at TEXT NULL
);
"""

_CREATE_PREDICTIONS_IDX_SQL = """
CREATE INDEX IF NOT EXISTS idx_feedback_predictions_created_at
ON feedback_predictions (created_at);
"""

_CREATE_FEEDBACK_EVENTS_SQL = """
CREATE TABLE IF NOT EXISTS feedback_events (
    feedback_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL UNIQUE REFERENCES feedback_predictions(request_id) ON DELETE CASCADE,
    feedback_type TEXT NOT NULL CHECK (feedback_type IN ('confirm', 'override')),
    corrected_intent TEXT NULL,
    note TEXT NULL,
    created_at TEXT NOT NULL
);
"""


class FeedbackNotFoundError(LookupError):
    """Raised when feedback targets an unknown ``request_id``."""


class FeedbackConflictError(ValueError):
    """Raised on conflicting confirm/override feedback or mismatched replay."""


class FeedbackValidationError(ValueError):
    """Raised when feedback violates override/confirm business rules."""


@dataclass(frozen=True)
class FeedbackRecordResult:
    feedback_id: str
    request_id: str
    feedback_type: FeedbackType
    idempotent_replay: bool = False


def hash_text(text: str, salt: str | None = None) -> str | None:
    """Return a keyed HMAC-SHA256 digest when ``salt`` is configured, else ``None``.

    Unsalted digests of short customer messages are dictionary-reversible, so
    ``text_sha256`` stays NULL unless ``TEXT_HASH_SALT`` is explicitly provided.
    """
    if not salt:
        return None
    return hmac.new(
        salt.encode("utf-8"),
        text.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def sanitize_feedback_note(note: str | None, *, store_note: bool = True) -> str | None:
    """Strip Unicode control chars and bound feedback notes to 500 chars."""
    if not store_note or note is None:
        return None
    cleaned = "".join(
        ch for ch in note if unicodedata.category(ch)[0] != "C"
    ).strip()
    if not cleaned:
        return None
    return cleaned[:MAX_FEEDBACK_NOTE_CHARS]


AfterWriteCallback = Callable[[], Any]


class PredictionStore:
    """Thread-safe single-writer SQLite store with throttled after-write hook."""

    def __init__(
        self,
        db_path: Path,
        *,
        journal_mode: Literal["DELETE", "WAL"] = "DELETE",
        retention_days: int = 30,
        coalesce_seconds: float = 1.5,
    ) -> None:
        self.db_path = db_path
        normalized_mode = str(journal_mode).strip().upper()
        if normalized_mode not in {"DELETE", "WAL"}:
            raise ValueError(f"Unsupported SQLite journal_mode: {journal_mode!r}")
        self.journal_mode: Literal["DELETE", "WAL"] = normalized_mode  # type: ignore[assignment]
        self.retention_days = retention_days
        self.coalesce_seconds = max(0.0, float(coalesce_seconds))
        self._lock = threading.Lock()
        self._hook_lock = threading.Lock()
        self._initialized = False
        self._after_write_cbs: list[AfterWriteCallback] = []
        self._dirty = False
        self._last_commit_ts = 0.0
        self._timer: threading.Timer | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def register_after_write(self, cb: AfterWriteCallback) -> None:
        """Register a sync or async Volume-commit callback; errors never propagate."""
        with self._hook_lock:
            self._after_write_cbs.append(cb)
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                pass

    def _invoke_callbacks(self) -> None:
        with self._hook_lock:
            callbacks = list(self._after_write_cbs)
            loop = self._loop
            self._dirty = False
            self._last_commit_ts = time.monotonic()
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

        for cb in callbacks:
            try:
                if inspect.iscoroutinefunction(cb):
                    if loop is not None and loop.is_running():
                        asyncio.run_coroutine_threadsafe(cb(), loop)
                    else:
                        asyncio.run(cb())
                else:
                    result = cb()
                    if inspect.isawaitable(result):
                        if loop is not None and loop.is_running():
                            asyncio.run_coroutine_threadsafe(result, loop)  # type: ignore[arg-type]
                        else:
                            async def _await_res(aw: Any) -> Any:
                                return await aw

                            asyncio.run(_await_res(result))
            except Exception as exc:
                _LOGGER.warning("after_write callback failed: %s", type(exc).__name__)

    def _trigger_after_write(self, *, immediate: bool) -> None:
        with self._hook_lock:
            if not self._after_write_cbs:
                return
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
            if immediate or self.coalesce_seconds == 0.0:
                self._dirty = True
                run_now = True
            else:
                self._dirty = True
                elapsed = time.monotonic() - self._last_commit_ts
                if elapsed >= self.coalesce_seconds:
                    run_now = True
                else:
                    run_now = False
                    if self._timer is None:
                        delay = max(0.01, self.coalesce_seconds - elapsed)
                        self._timer = threading.Timer(delay, self._flush_if_dirty)
                        self._timer.daemon = True
                        self._timer.start()
        if run_now:
            self._invoke_callbacks()

    def _flush_if_dirty(self) -> None:
        with self._hook_lock:
            if not self._dirty:
                self._timer = None
                return
        self._invoke_callbacks()

    def flush_after_write(self) -> None:
        """Flush any pending coalesced write hook (called on graceful shutdown)."""
        with self._hook_lock:
            timer = self._timer
            self._timer = None
            should_flush = self._dirty
        if timer is not None:
            timer.cancel()
        if should_flush:
            self._invoke_callbacks()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute(f"PRAGMA journal_mode={self.journal_mode};")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def initialize(self) -> None:
        """Create parent dir, apply ``user_version`` migrations, and run ``quick_check``."""
        with self._lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._connect()
            try:
                row = conn.execute("PRAGMA user_version;").fetchone()
                version = int(row[0]) if row else 0
                if version < 1:
                    conn.execute(_CREATE_PREDICTIONS_SQL)
                    conn.execute(_CREATE_PREDICTIONS_IDX_SQL)
                    conn.execute(_CREATE_FEEDBACK_EVENTS_SQL)
                    conn.execute("PRAGMA user_version=1;")
                    conn.commit()
                    version = 1
                if version < 2:
                    conn.execute(_CREATE_API_CLIENTS_SQL)
                    existing_cols = {
                        row[1]
                        for row in conn.execute("PRAGMA table_info(feedback_predictions);").fetchall()
                    }
                    if "client_id" not in existing_cols:
                        conn.execute(
                            "ALTER TABLE feedback_predictions ADD COLUMN client_id TEXT NULL;"
                        )
                    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION};")
                    conn.commit()
                check_row = conn.execute("PRAGMA quick_check;").fetchone()
                if not check_row or check_row[0] != "ok":
                    raise RuntimeError(f"SQLite quick_check failed for {self.db_path}: {check_row!r}")
            finally:
                conn.close()
            self._initialized = True
        self.purge_expired(self.retention_days)

    def record_prediction(
        self,
        response: RouteResponse,
        *,
        text_len: int,
        text_sha256: str | None = None,
        client_id: str | None = None,
    ) -> None:
        """Insert one anonymized prediction row; coalesces ``after_write`` callback."""
        if not self._initialized:
            raise RuntimeError("PredictionStore is not initialized")
        created_at = datetime.now(timezone.utc).isoformat()
        params = (
            response.request_id,
            response.model,
            response.predicted_intent,
            response.queue.id,
            response.risk_tier,
            response.action,
            response.signals.p1,
            response.signals.margin,
            response.signals.entropy_norm,
            response.signals.energy_score,
            int(response.signals.oos_flagged),
            int(response.signals.cross_queue_conflict),
            response.runtime_used,
            response.model_version,
            response.policy_version,
            int(response.policy_overridden),
            response.latency_ms,
            text_sha256,
            int(text_len),
            created_at,
            client_id,
        )
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO feedback_predictions (
                        request_id, model, predicted_intent, queue_id, risk_tier,
                        action, p1, margin, entropy_norm, energy_score, oos_flagged,
                        cross_queue_conflict, runtime_used, model_version,
                        policy_version, policy_overridden, latency_ms,
                        text_sha256, text_len, created_at, client_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    params,
                )
                conn.commit()
            finally:
                conn.close()
        self._trigger_after_write(immediate=False)

    def get_prediction_owner(self, request_id: str) -> tuple[bool, str | None]:
        """Return ``(exists, client_id)`` for ``request_id`` in ``feedback_predictions``."""
        if not self._initialized:
            raise RuntimeError("PredictionStore is not initialized")
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT client_id FROM feedback_predictions WHERE request_id = ?;",
                    (request_id,),
                ).fetchone()
            finally:
                conn.close()
        if row is None:
            return False, None
        return True, (str(row[0]) if row[0] is not None else None)

    def record_feedback(
        self,
        *,
        request_id: str,
        feedback_type: FeedbackType,
        corrected_intent: str | None = None,
        note: str | None = None,
        store_note: bool = True,
    ) -> FeedbackRecordResult:
        """Persist confirm/override feedback with idempotent replay and conflict checks."""
        if not self._initialized:
            raise RuntimeError("PredictionStore is not initialized")
        sanitized_note = sanitize_feedback_note(note, store_note=store_note)
        created_at = datetime.now(timezone.utc).isoformat()
        result: FeedbackRecordResult

        with self._lock:
            conn = self._connect()
            try:
                pred_row = conn.execute(
                    "SELECT predicted_intent FROM feedback_predictions WHERE request_id = ?;",
                    (request_id,),
                ).fetchone()
                if not pred_row:
                    raise FeedbackNotFoundError(f"Unknown request_id: {request_id}")
                predicted_intent = str(pred_row[0])

                stored_corrected: str | None
                if feedback_type == "override":
                    if not corrected_intent:
                        raise FeedbackValidationError(
                            "Override feedback requires corrected_intent."
                        )
                    if corrected_intent == predicted_intent:
                        raise FeedbackValidationError(
                            "Override corrected_intent must differ from predicted_intent."
                        )
                    stored_corrected = corrected_intent
                else:
                    if corrected_intent is not None and corrected_intent != predicted_intent:
                        raise FeedbackConflictError(
                            "Confirm feedback cannot carry a conflicting corrected_intent."
                        )
                    stored_corrected = None

                existing = conn.execute(
                    """
                    SELECT feedback_id, feedback_type, corrected_intent, note
                    FROM feedback_events WHERE request_id = ?;
                    """,
                    (request_id,),
                ).fetchone()
                if existing:
                    ex_id, ex_type, ex_corrected, ex_note = existing
                    if (
                        ex_type == feedback_type
                        and ex_corrected == stored_corrected
                        and ex_note == sanitized_note
                    ):
                        return FeedbackRecordResult(
                            feedback_id=str(ex_id),
                            request_id=request_id,
                            feedback_type=feedback_type,
                            idempotent_replay=True,
                        )
                    raise FeedbackConflictError(
                        "Conflicting feedback already exists for this request_id."
                    )

                feedback_id = f"fb_{secrets.token_hex(8)}"
                conn.execute(
                    """
                    INSERT INTO feedback_events (
                        feedback_id, request_id, feedback_type, corrected_intent, note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (feedback_id, request_id, feedback_type, stored_corrected, sanitized_note, created_at),
                )
                conn.commit()
                result = FeedbackRecordResult(
                    feedback_id=feedback_id,
                    request_id=request_id,
                    feedback_type=feedback_type,
                    idempotent_replay=False,
                )
            finally:
                conn.close()

        self._trigger_after_write(immediate=True)
        return result

    def get_feedback_stats(self) -> FeedbackStatsResponse:
        """Return aggregate feedback counts with zero raw text or note content."""
        if not self._initialized:
            raise RuntimeError("PredictionStore is not initialized")
        with self._lock:
            conn = self._connect()
            try:
                total_predictions = int(
                    conn.execute("SELECT COUNT(*) FROM feedback_predictions;").fetchone()[0]
                )
                confirms = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM feedback_events WHERE feedback_type = 'confirm';"
                    ).fetchone()[0]
                )
                overrides = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM feedback_events WHERE feedback_type = 'override';"
                    ).fetchone()[0]
                )
                by_intent_rows = conn.execute(
                    """
                    SELECT p.predicted_intent, COUNT(*)
                    FROM feedback_events e
                    JOIN feedback_predictions p ON p.request_id = e.request_id
                    GROUP BY p.predicted_intent
                    ORDER BY p.predicted_intent;
                    """
                ).fetchall()
            finally:
                conn.close()

        total_feedback = confirms + overrides
        conf_rate = (confirms / total_feedback) if total_feedback > 0 else 0.0
        over_rate = (overrides / total_feedback) if total_feedback > 0 else 0.0
        return FeedbackStatsResponse(
            total_predictions=total_predictions,
            total_feedback=total_feedback,
            confirms=confirms,
            overrides=overrides,
            confirmation_rate=conf_rate,
            override_rate=over_rate,
            by_predicted_intent={str(intent): int(cnt) for intent, cnt in by_intent_rows},
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

    def purge_expired(self, retention_days: int | None = None) -> int:
        """Delete prediction and cascaded feedback rows older than ``retention_days``."""
        days = self.retention_days if retention_days is None else retention_days
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM feedback_predictions WHERE created_at < ?;",
                    (cutoff,),
                )
                deleted = int(cur.rowcount or 0)
                conn.commit()
            finally:
                conn.close()
        if deleted > 0:
            self._trigger_after_write(immediate=True)
        return deleted

    def reset_all(self) -> int:
        """Delete all feedback events and predictions (for demo reset)."""
        with self._lock:
            conn = self._connect()
            try:
                c1 = int(conn.execute("DELETE FROM feedback_events;").rowcount or 0)
                c2 = int(conn.execute("DELETE FROM feedback_predictions;").rowcount or 0)
                conn.commit()
            finally:
                conn.close()
        self._trigger_after_write(immediate=True)
        return c1 + c2

    def count_predictions(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT COUNT(*) FROM feedback_predictions;").fetchone()
                return int(row[0]) if row else 0
            finally:
                conn.close()

    def close(self) -> None:
        self.flush_after_write()
        with self._lock:
            self._initialized = False
