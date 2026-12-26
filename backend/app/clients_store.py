"""API client identity storage and key lifecycle operations (Issue #56).

Shares ``PredictionStore``'s single serialized writer lock, short-lived SQLite
connections, and immediate ``after_write`` Volume commit hook. Never stores or
returns ``key_hash`` from listing operations.
"""

from __future__ import annotations

import secrets
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from backend.app.auth import (
    generate_api_key,
    hash_api_key_secret,
    parse_api_key,
    verify_api_key_hash,
)
from backend.app.store import PredictionStore


class ClientNotFoundError(LookupError):
    """Raised when a client_id does not exist in ``api_clients``."""


class ClientRevokedError(ValueError):
    """Raised when attempting to rotate the key of a revoked client."""


@dataclass(frozen=True)
class ApiClientRecord:
    client_id: str
    name: str
    role: str
    key_prefix: str
    created_at: str
    revoked_at: str | None = None
    rotated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _row_to_record(row: tuple[Any, ...]) -> ApiClientRecord:
    return ApiClientRecord(
        client_id=str(row[0]),
        name=str(row[1]),
        role=str(row[2]),
        key_prefix=str(row[3]),
        created_at=str(row[4]),
        revoked_at=str(row[5]) if row[5] is not None else None,
        rotated_at=str(row[6]) if row[6] is not None else None,
    )


class ApiClientStore:
    """Manages hashed API keys and client identities inside ``PredictionStore``'s DB."""

    def __init__(self, store: PredictionStore) -> None:
        self._store = store

    def create_client(
        self,
        *,
        name: str,
        role: str = "client",
        pepper: str,
    ) -> tuple[ApiClientRecord, str]:
        """Create a client and return ``(record, plaintext_api_key_once)``."""
        clean_name = name.strip()
        clean_role = role.strip()
        if not clean_name:
            raise ValueError("Client name must be non-empty")
        if not clean_role:
            raise ValueError("Client role must be non-empty")
        full_key, key_prefix, secret = generate_api_key()
        key_hash = hash_api_key_secret(secret, pepper)
        client_id = f"cli_{secrets.token_hex(8)}"
        created_at = datetime.now(timezone.utc).isoformat()

        with self._store._lock:
            conn = self._store._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO api_clients (
                        client_id, name, role, key_prefix, key_hash,
                        created_at, revoked_at, rotated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL);
                    """,
                    (client_id, clean_name, clean_role, key_prefix, key_hash, created_at),
                )
                conn.commit()
            finally:
                conn.close()
        self._store._trigger_after_write(immediate=True)
        record = ApiClientRecord(
            client_id=client_id,
            name=clean_name,
            role=clean_role,
            key_prefix=key_prefix,
            created_at=created_at,
        )
        return record, full_key

    def list_clients(self) -> list[ApiClientRecord]:
        """List all API clients (never returns ``key_hash`` or plaintext keys)."""
        with self._store._lock:
            conn = self._store._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT client_id, name, role, key_prefix, created_at, revoked_at, rotated_at
                    FROM api_clients
                    ORDER BY created_at ASC, client_id ASC;
                    """
                ).fetchall()
            finally:
                conn.close()
        return [_row_to_record(row) for row in rows]

    def verify_api_key(self, raw_key: str | None, *, pepper: str) -> dict[str, str] | None:
        """Verify an API key and return ``{client_id, role, key_prefix}`` or ``None``."""
        parsed = parse_api_key(raw_key)
        if parsed is None or not pepper:
            return None
        with self._store._lock:
            conn = self._store._connect()
            try:
                row = conn.execute(
                    """
                    SELECT client_id, role, key_prefix, key_hash, revoked_at
                    FROM api_clients
                    WHERE key_prefix = ?;
                    """,
                    (parsed.prefix,),
                ).fetchone()
            finally:
                conn.close()
        if row is None:
            return None
        client_id, role, key_prefix, stored_hash, revoked_at = row
        if revoked_at is not None:
            return None
        if not verify_api_key_hash(parsed.secret, str(stored_hash), pepper):
            return None
        return {
            "client_id": str(client_id),
            "role": str(role),
            "key_prefix": str(key_prefix),
        }

    def rotate_client_key(
        self,
        client_id: str,
        *,
        pepper: str,
    ) -> tuple[ApiClientRecord, str]:
        """Rotate a client's key, immediately invalidating the previous key."""
        full_key, new_prefix, new_secret = generate_api_key()
        new_hash = hash_api_key_secret(new_secret, pepper)
        rotated_at = datetime.now(timezone.utc).isoformat()

        with self._store._lock:
            conn = self._store._connect()
            try:
                row = conn.execute(
                    """
                    SELECT client_id, name, role, key_prefix, created_at, revoked_at, rotated_at
                    FROM api_clients
                    WHERE client_id = ?;
                    """,
                    (client_id,),
                ).fetchone()
                if row is None:
                    raise ClientNotFoundError(f"Unknown client_id: {client_id}")
                if row[5] is not None:
                    raise ClientRevokedError(f"Cannot rotate key for revoked client: {client_id}")
                conn.execute(
                    """
                    UPDATE api_clients
                    SET key_prefix = ?, key_hash = ?, rotated_at = ?
                    WHERE client_id = ?;
                    """,
                    (new_prefix, new_hash, rotated_at, client_id),
                )
                conn.commit()
            finally:
                conn.close()
        self._store._trigger_after_write(immediate=True)
        record = ApiClientRecord(
            client_id=str(row[0]),
            name=str(row[1]),
            role=str(row[2]),
            key_prefix=new_prefix,
            created_at=str(row[4]),
            revoked_at=None,
            rotated_at=rotated_at,
        )
        return record, full_key

    def revoke_client(self, client_id: str) -> ApiClientRecord:
        """Revoke a client's key idempotently."""
        revoked_at = datetime.now(timezone.utc).isoformat()
        with self._store._lock:
            conn = self._store._connect()
            try:
                row = conn.execute(
                    """
                    SELECT client_id, name, role, key_prefix, created_at, revoked_at, rotated_at
                    FROM api_clients
                    WHERE client_id = ?;
                    """,
                    (client_id,),
                ).fetchone()
                if row is None:
                    raise ClientNotFoundError(f"Unknown client_id: {client_id}")
                effective_revoked = str(row[5]) if row[5] is not None else revoked_at
                did_update = False
                if row[5] is None:
                    conn.execute(
                        "UPDATE api_clients SET revoked_at = ? WHERE client_id = ?;",
                        (effective_revoked, client_id),
                    )
                    conn.commit()
                    did_update = True
            finally:
                conn.close()
        if did_update:
            self._store._trigger_after_write(immediate=True)
        return ApiClientRecord(
            client_id=str(row[0]),
            name=str(row[1]),
            role=str(row[2]),
            key_prefix=str(row[3]),
            created_at=str(row[4]),
            revoked_at=effective_revoked,
            rotated_at=str(row[6]) if row[6] is not None else None,
        )
