# ADR-0009: Platform-agnostic FastAPI, single-writer SQLite, privacy defaults

**Status:** accepted (2026-12-24)

## Context
The backend must run identically under Uvicorn, local Docker Compose, and Modal. A public fintech
demo also needs a defensible privacy posture: stored raw support messages would be a red flag and
a liability. SQLite on a Modal Volume has single-writer and filesystem-locking constraints.

## Decision
Keep `backend/app/` free of `modal`/`torch` imports; Modal is a thin wrapper. Use FastAPI +
Pydantic v2, single Uvicorn worker (in-memory policy overlay, micro-batcher, Prometheus registry,
single SQLite writer). SQLite: serialized single writer, short-lived connections closed before
Volume commits, `busy_timeout=5000`, foreign keys on, `journal_mode=DELETE` default on Modal
Volume (WAL only if smoke-tested), throttled async commits for predictions, immediate for
feedback; routing fails open if storage is unavailable. Privacy defaults:
`STORE_TEXT=false`, no raw text in logs/errors/reports, feedback note ≤500 chars stored by
default, 30-day metadata retention, `make demo-reset`, public `/docs`, policy overlay validated
and bounded with optional `ADMIN_TOKEN`, rate limits + caps (text 2000, batch 500, body/CSV
5 MiB), micro-batching default OFF.

## Alternatives considered
- Store raw text for convenience — rejected for privacy; opt-in local-only flag documented.
- Postgres/Neon now — adds secret/network surface for a single demo writer; swap path documented.
- Multiple Uvicorn workers — breaks in-memory overlay/registry and complicates SQLite writes.
- WAL on Modal Volume by default — SQLite warns against network filesystems; smoke test first.

## Consequences
- No raw customer text is needed for demo; retraining from stored feedback is not automatic.
- Scale benchmarks use `FEEDBACK_STORAGE=disabled`; Modal needs `max_containers=1` for feedback.
- All endpoints and caps are documented; tests enforce import ban and privacy rules.
