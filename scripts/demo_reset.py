#!/usr/bin/env python3
"""Reset local demo feedback SQLite database and optional live policy overlays.

Invoked via ``make demo-reset`` (see Makefile). Stdlib-only so it works in any
Python 3.11+ environment without installing backend packages.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from pathlib import Path


def reset_sqlite_db(db_path: Path) -> tuple[bool, int]:
    """Clear ``feedback_events`` and ``feedback_predictions`` if the DB exists."""
    if not db_path.is_file():
        return False, 0
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        deleted = 0
        for table in ("feedback_events", "feedback_predictions"):
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?;",
                (table,),
            ).fetchone()
            if exists:
                cur = conn.execute(f"DELETE FROM {table};")
                deleted += int(cur.rowcount or 0)
        conn.commit()
        check = conn.execute("PRAGMA quick_check;").fetchone()
        if not check or check[0] != "ok":
            raise RuntimeError(f"SQLite quick_check failed: {check!r}")
        return True, deleted
    finally:
        conn.close()


def reset_live_policy(api_url: str, admin_token: str | None) -> int:
    """Send ``DELETE /v1/policy?model=both`` to reset in-memory overlays."""
    url = api_url.rstrip("/") + "/v1/policy?model=both"
    headers: dict[str, str] = {}
    if admin_token:
        headers["X-Admin-Token"] = admin_token
    req = urllib.request.Request(url, method="DELETE", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reset demo feedback DB and policy overlays.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("SQLITE_PATH", "./data/feedback.db")),
        help="Path to SQLite feedback database (default: SQLITE_PATH or ./data/feedback.db).",
    )
    parser.add_argument(
        "--api-url",
        default=os.environ.get("API_BASE_URL", ""),
        help="Optional running backend base URL to reset live policy overlays.",
    )
    args = parser.parse_args(argv)

    existed, deleted = reset_sqlite_db(args.db)
    if existed:
        print(f"demo-reset: cleared {deleted} rows from {args.db}")
    else:
        print(f"demo-reset: no database at {args.db} (nothing to clear)")

    if args.api_url.strip():
        status = reset_live_policy(args.api_url.strip(), os.environ.get("ADMIN_TOKEN"))
        if status == 204:
            print("demo-reset: reset live policy overlays (model=both)")
        else:
            print(f"demo-reset: live policy reset returned HTTP {status}", file=sys.stderr)
            return 1
    else:
        print(
            "demo-reset: skipped live policy overlay reset "
            "(pass --api-url or set API_BASE_URL to reset a running backend)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
