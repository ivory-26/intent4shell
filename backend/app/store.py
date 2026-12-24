"""Minimal single-writer SQLite store for anonymized prediction records.

Matches the ``feedback_predictions`` schema and privacy defaults from
``docs/SECURITY_PRIVACY.md`` §4: never stores raw message text.
"""

from __future__ import annotations

import hashlib
import hmac
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from backend.app.schemas import RouteResponse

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
    created_at TEXT NOT NULL
);
"""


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


class PredictionStore:
    """Thread-safe SQLite store writing anonymized prediction metadata only."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def initialize(self) -> None:
        """Create parent directory, schema, and verify DB integrity via ``quick_check``."""
        with self._lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._connect()
            try:
                conn.execute(_CREATE_PREDICTIONS_SQL)
                conn.commit()
                row = conn.execute("PRAGMA quick_check;").fetchone()
                if not row or row[0] != "ok":
                    raise RuntimeError(f"SQLite quick_check failed for {self.db_path}: {row!r}")
            finally:
                conn.close()
            self._initialized = True

    def record_prediction(
        self,
        response: RouteResponse,
        *,
        text_len: int,
        text_sha256: str | None = None,
    ) -> None:
        """Insert one anonymized prediction row; short-lived connection closed immediately."""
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
                        text_sha256, text_len, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    params,
                )
                conn.commit()
            finally:
                conn.close()

    def count_predictions(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT COUNT(*) FROM feedback_predictions;").fetchone()
                return int(row[0]) if row else 0
            finally:
                conn.close()

    def close(self) -> None:
        with self._lock:
            self._initialized = False
