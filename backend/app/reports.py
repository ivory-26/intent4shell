"""Startup-loaded allowlisted report store with precompressed gzip support.

Enforces ``docs/CONTRACTS.md`` §3.2 & §7: report names are resolved strictly via
an in-memory allowlist dict loaded at startup — never via user-controlled paths.
"""

from __future__ import annotations

import gzip
import json
import logging
import zlib
from dataclasses import dataclass
from pathlib import Path

from backend.app.http_cache import compute_etag
from backend.app.schemas import REPORT_ALLOWLIST

_ALLOWLIST_SET = frozenset(REPORT_ALLOWLIST)
_LOGGER = logging.getLogger("intentfit.backend")


@dataclass(frozen=True)
class CachedReport:
    name: str
    raw_bytes: bytes
    gzip_bytes: bytes
    raw_etag: str
    gzip_etag: str


def _is_within(base_dir: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(base_dir.resolve())
        return True
    except ValueError:
        return False


class ReportStore:
    """In-memory allowlisted cache of JSON reports loaded from ``artifacts/reports``."""

    def __init__(self) -> None:
        self._reports: dict[str, CachedReport] = {}

    def load(self, reports_dir: Path) -> None:
        """Load allowlisted ``.json.gz`` (preferred) or ``.json`` files with containment check."""
        loaded: dict[str, CachedReport] = {}
        if not reports_dir.is_dir():
            self._reports = loaded
            return

        for name in REPORT_ALLOWLIST:
            gz_path = reports_dir / f"{name}.json.gz"
            json_path = reports_dir / f"{name}.json"

            # Prefer precompressed .json.gz if present and contained within reports_dir.
            if gz_path.is_file() and _is_within(reports_dir, gz_path):
                try:
                    gz_bytes = gz_path.read_bytes()
                    raw_bytes = gzip.decompress(gz_bytes)
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                    if isinstance(parsed, dict):
                        loaded[name] = CachedReport(
                            name=name,
                            raw_bytes=raw_bytes,
                            gzip_bytes=gz_bytes,
                            raw_etag=compute_etag(raw_bytes),
                            gzip_etag=compute_etag(gz_bytes),
                        )
                        continue
                except (OSError, EOFError, zlib.error, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    _LOGGER.warning(
                        "Failed to load gzipped report %s (%s); falling back to plain JSON.",
                        name,
                        type(exc).__name__,
                    )

            if json_path.is_file() and _is_within(reports_dir, json_path):
                try:
                    raw_bytes = json_path.read_bytes()
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                    if not isinstance(parsed, dict):
                        continue
                    gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
                    loaded[name] = CachedReport(
                        name=name,
                        raw_bytes=raw_bytes,
                        gzip_bytes=gz_bytes,
                        raw_etag=compute_etag(raw_bytes),
                        gzip_etag=compute_etag(gz_bytes),
                    )
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    _LOGGER.warning(
                        "Failed to load JSON report %s (%s); skipping.",
                        name,
                        type(exc).__name__,
                    )
                    continue

        self._reports = loaded

    def get(self, name: str) -> CachedReport | None:
        """Return a cached allowlisted report, or ``None`` for unknown/missing keys."""
        if name not in _ALLOWLIST_SET:
            return None
        return self._reports.get(name)

    def loaded_names(self) -> list[str]:
        return sorted(self._reports.keys())
