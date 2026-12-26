"""Management CLI for API client identities and hashed API keys (Issue #56).

Chosen over new HTTP routes so ``contracts/openapi.yaml`` stays frozen at v1.1.0.
Reads ``API_KEY_PEPPER`` strictly from the environment (never as a CLI flag).

Usage:
    python -m backend.app.cli_clients create --name "Partner A" [--role client]
    python -m backend.app.cli_clients list
    python -m backend.app.cli_clients rotate --client-id cli_...
    python -m backend.app.cli_clients revoke --client-id cli_...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from backend.app.clients_store import (
    ApiClientStore,
    ClientNotFoundError,
    ClientRevokedError,
)
from backend.app.rbac import VALID_ROLES
from backend.app.store import PredictionStore
from backend.app.telemetry import configure_logging, log_event


def _require_pepper() -> str:
    pepper = os.environ.get("API_KEY_PEPPER", "").strip()
    if not pepper:
        raise ValueError("API_KEY_PEPPER environment variable must be set and non-empty.")
    return pepper


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.app.cli_clients",
        description="Manage IntentFit API client identities and hashed API keys.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("SQLITE_PATH", "./data/feedback.db")),
        help="Path to SQLite database (default: SQLITE_PATH or ./data/feedback.db).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="Create a new API client and emit its key once.")
    p_create.add_argument("--name", required=True, help="Human-readable client name.")
    p_create.add_argument(
        "--role",
        default="member",
        choices=sorted(VALID_ROLES),
        help="RBAC client role (default: member).",
    )

    sub.add_parser("list", help="List API clients without hashes or plaintext keys.")

    p_rotate = sub.add_parser("rotate", help="Rotate a client's key (invalidates the old key).")
    p_rotate.add_argument("--client-id", required=True, help="Target client_id.")

    p_revoke = sub.add_parser("revoke", help="Revoke a client's API key.")
    p_revoke.add_argument("--client-id", required=True, help="Target client_id.")

    args = parser.parse_args(argv)
    logger = configure_logging()
    store = PredictionStore(args.db)
    store.initialize()
    client_store = ApiClientStore(store)
    try:
        if args.command == "create":
            pepper = _require_pepper()
            record, full_key = client_store.create_client(
                name=args.name, role=args.role, pepper=pepper
            )
            log_event(
                logger,
                "client.created",
                client_id=record.client_id,
                key_prefix=record.key_prefix,
                role=record.role,
            )
            payload = record.to_dict()
            payload["api_key"] = full_key
            print(json.dumps(payload, indent=2))
            print(
                "Store api_key securely now; it will not be shown again.",
                file=sys.stderr,
            )
            return 0
        if args.command == "list":
            print(json.dumps([r.to_dict() for r in client_store.list_clients()], indent=2))
            return 0
        if args.command == "rotate":
            pepper = _require_pepper()
            record, full_key = client_store.rotate_client_key(args.client_id, pepper=pepper)
            log_event(
                logger,
                "client.rotated",
                client_id=record.client_id,
                key_prefix=record.key_prefix,
                role=record.role,
            )
            payload = record.to_dict()
            payload["api_key"] = full_key
            print(json.dumps(payload, indent=2))
            print(
                "Previous key is now invalid. Store the new api_key securely.",
                file=sys.stderr,
            )
            return 0
        if args.command == "revoke":
            record = client_store.revoke_client(args.client_id)
            log_event(
                logger,
                "client.revoked",
                client_id=record.client_id,
                key_prefix=record.key_prefix,
                role=record.role,
            )
            print(json.dumps(record.to_dict(), indent=2))
            return 0
        return 2
    except (ValueError, ClientNotFoundError, ClientRevokedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
