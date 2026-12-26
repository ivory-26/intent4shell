# Security, Privacy & Reliability

A public hackathon demo for a fintech-like support flow. No real customer data is needed or
collected; no authentication is planned. This page records the threat model, defaults, and the
tests that prove them. Controls are P0 unless marked P1.

## 1. Threat model (public demo)

| Threat | Impact | Control |
|---|---|---|
| Cost/availability abuse: huge texts, giant batches, loops | Container saturation during evaluation | Body/text/batch caps, per-IP + global token buckets, in-flight limits, 429 + Retry-After, Modal `max_containers=1` and budget |
| Malicious input (control chars, CSV formula injection, XSS payloads) | UI/export compromise, spreadsheet injection | React text-only rendering (no `dangerouslySetInnerHTML`), strict CSP, CSV cell neutralization (`= + - @ \t \r` and fullwidth variants), Pydantic strict validation |
| Path traversal on reports | File read | Startup-loaded allowlist dict; no user-supplied paths; 404 for unknown names |
| Feedback abuse / invalid overrides | Corrupt feedback, DB errors | `request_id` pattern + existence check (404), `corrected_intent` ∈ 77 labels, `note` ≤500 chars, idempotent/conflict rules, parameterized SQL |
| Policy overlay abuse | Router misbehaviour/DoS | Strict schema + numeric bounds (`0..1` probabilities, temperature `0.05..20`, costs `0..100`), versioned overlay, reset via `DELETE`, optional `ADMIN_TOKEN` |
| Raw PII leakage | Fintech trust/privacy harm | `STORE_TEXT=false`; no text in logs/traces/422 echoes/reports; hashed/length-only metadata; UI notice; 30-day retention; reset |
| Secret leakage | Account compromise | `.env` gitignored; `.env.example` only; secret scan before freeze; no tokens in frontend bundle or Modal image |
| Supply-chain drift | Unpinned/compromised deps | Exact pinned requirements + lockfile; no torch/transformers in prod image; minimal non-root images |
| SQLite corruption / multi-writer loss | Lost feedback, demo errors | Single writer + `max_containers=1`, `busy_timeout=5000`, FK on, DELETE journal on Modal Volume (WAL only if smoke-tested), `.backup` + `quick_check`, routing fails open |
| Third-party data misuse | License/ethics breach | Public dataset/model only; event-day data inference-only; no external LLM calls at runtime; synthetic probes labelled |

## 2. Input caps and rate limits

- Pydantic (strict, `extra="forbid"` on mutating bodies): `text` 1–2000 chars; batch ≤500 items;
  `note` ≤500 chars with control chars stripped; labels validated against `label_map`.
- Body middleware: 64 KiB default JSON cap; multipart/CSV cap 5 MiB; `MAX_BODY_BYTES` env-tunable.
- Rate limits (in-process token buckets): anonymous/unauthenticated traffic uses per-IP (`10 rps / 20 burst`) + global (`50 rps / 100 burst`) on `/v1/route`, `/v1/compare`, `/v1/route/batch`, `/v1/feedback`, `PUT /v1/policy`; when `AUTH_ENABLED=true`, all auth-required routes use role-tiered per-client (`admin 25/50`, `member 10/20`, `viewer 5/10`) + global buckets (with non-consuming pre-auth IP peek). Emits `RateLimit-Limit`, `RateLimit-Remaining`, `RateLimit-Reset` on limited-route responses and `Retry-After` on `429`; benchmark Compose sets `RATE_LIMIT_ENABLED=false`. Restart resets buckets (acceptable; global bucket refills at rate).
- In-flight inference cap + bounded micro-batcher queue → `503 OVERLOADED` rather than unbounded
  memory growth.
- 422 handler must not echo user input back; error envelope includes `code`, `message`,
  `details`, `request_id`.

## 3. Privacy-by-default (locked with the team)

- `STORE_TEXT=false`: the feedback DB stores `request_id`, predicted intent/queue/tier/action,
  signals, latency, model/policy version, timestamp, optional salted `text_sha256` + text length
  — **not raw message text**.
- `STORE_FEEDBACK_NOTE=true` by default (bounded ≤500 chars, rendered as text) with a UI warning
  "no personal data". Can be set false via env.
- No message text, note text, or user identifiers in application logs, traces, metrics labels,
  error responses, or committed reports. Logs use `request_id`, model, action, latency, codes.
- Retention: 30 days for feedback metadata; `make demo-reset` clears the DB; optional `DELETE`
  admin path token-gated if enabled. Local-only opt-in `STORE_TEXT` exists for future retraining
  experiments but must stay false on public Modal.
- `validation_logits.json` / reports: BANKING77 is public; omit or preview text only per license
  policy (≤120 chars where allowed); event-day raw inputs are never committed.
- UI notice: "Demo only — do not paste real personal data." README repeats it.
- Offline LLM credits (if used) only draft synthetic probe/stress or taxonomy helpers; never
  send organizer event-day inputs or private text; label all synthetic rows with `source`.
- Licenses: BANKING77 CC-BY-4.0 (cite Casanueva et al., 2020); DistilBERT Apache-2.0. See
  [`NOTICE.md`](../NOTICE.md).

## 4. Feedback data model (SQLite)

- `feedback_predictions`: `request_id TEXT PRIMARY KEY`, `model`, `predicted_intent`,
  `queue_id`, `risk_tier`, `action`, `p1`, `margin`, `entropy_norm`, `energy_score`,
  `oos_flagged`, `cross_queue_conflict`, `runtime_used`, `model_version`, `policy_version`,
  `policy_overridden INTEGER`, `latency_ms`, `text_sha256 TEXT NULL`, `text_len INTEGER`,
  `created_at`. No raw text column when `STORE_TEXT=false`.
- `feedback_events`: `feedback_id TEXT PRIMARY KEY`, `request_id TEXT NOT NULL REFERENCES
  feedback_predictions(request_id)`, `feedback_type CHECK(IN ('confirm','override'))`,
  `corrected_intent TEXT NULL`, `note TEXT NULL`, `created_at`, unique rule for idempotent
  replay; `override` requires `corrected_intent` ≠ predicted intent (validation); `confirm`
  forbidden with a conflicting corrected intent (409).
- SQLite pragmas: `journal_mode=DELETE` default on Modal Volume (`WAL` only if smoke tests
  pass), `busy_timeout=5000`, `foreign_keys=ON`, `synchronous=NORMAL`; single serialized writer
  thread; short-lived connections closed before any Modal `Volume.commit()` call; commit
  throttled (≤1–2 s) for predictions, immediate for feedback, plus shutdown commit; commit in
  `to_thread`/`commit.aio()`; failures logged, never break routing.
- Data integrity: `PRAGMA quick_check` at startup/backup; `.backup` command in RUNBOOK.

## 5. HTTP & browser hardening

- CORS: exact origin allowlist (localhost dev origins + exact Vercel production URL); methods
  GET/POST/PUT/DELETE; `allow_credentials=false`; no `*`.
- Security headers on static hosts (Nginx/Vercel): `X-Content-Type-Options: nosniff`,
  `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy` minimal, CSP with
  `frame-ancestors 'none'`, `default-src 'self'`, `connect-src 'self' <API origin>` (adjust for
  Vercel build), `script-src 'self'`; no inline scripts except a tiny no-flash theme bootstrap
  if required (hash/nonce preferred). HSTS only on HTTPS production.
- React renders all model/feedback text as text nodes; no `dangerouslySetInnerHTML`; no URLs
  built from model output.
- `/docs`, `/openapi.json` are intentionally public (evaluator-friendly); document this.
  `DOCS_ENABLED=false` env can disable if needed.
- CSV export: prefix `'` for cells starting with `=`, `+`, `-`, `@`, tab, CR, LF (also after
  leading whitespace/fullwidth variants), quote all fields, strip NUL; JSON export unaffected.
- Containers: non-root users (backend slim, `nginxinc/nginx-unprivileged` on 8080), no torch in
  prod image, `.dockerignore`, read-only artifacts mount, minimal packages.

## 6. Startup & failure behaviour

- Fail fast with actionable errors on bad label/queue maps, missing model/policy files, wrong
  ONNX output dim, or non-finite warmup output.
- `INFERENCE_STUB=true` skips model checks only in test/dev; `/healthz` reports runtime state.
- `/readyz` returns 503 with reasons until models warm and DB/storage initializes; `/healthz`
  stays 200 for liveness with metadata (`commit_sha`, `artifact_sha256`, base model, dataset,
  training rung, active precision, policy version, feedback storage, otel flag).
- Batch: validate per item; partial failures returned per row (`ok:false`, error code), not one
  opaque 500. Inference chunk size bounded.
- Storage failure: routing continues (fail open for inference); feedback returns 503 with metric;
  `FEEDBACK_STORAGE=disabled` returns 202 `persisted:false` (stateless benchmarks).
- Graceful shutdown drains micro-batcher and commits/closes SQLite; no reload with open DB.

## 7. Modal / deployment operations

- `max_containers=1` on the feedback-writing function (single-writer invariant); do not deploy
  during the evaluation window; `min_containers=0` except Saturday 09:00–14:50 IST; region
  unset; preemptible default; workspace budget alert configured; never expose tokens.
- Volume layout verified after upload (`modal volume ls`); no trailing slash on `put`; upload
  script guards against Git LFS pointer files and double-nesting.
- Event-day input: read-only, hashed, timestamped, inference-only; never sent to LLMs; never
  committed; never used for training/calibration.

## 8. Verification checklist

- [ ] Unit tests: caps/422 no echo, rate-limit 429, CSV injection neutralization, report
      traversal/404, feedback 404/409/idempotent/disabled, policy bounds/reset, startup
      assertions, forbidden imports, label-map exact strings, precedence golden fixture.
- [ ] Integration: feedback persists across local Compose restart and Modal restart; event-day
      file ingest; CORS from deployed origin; `/metrics` scrape; security headers checked with
      `curl -I` on `/` and `/assets/*.js`.
- [ ] Privacy grep: no raw message text in logs/reports/DB (except public BANKING77 text where
      explicitly allowed); `STORE_TEXT=false` verified in Modal env.
- [ ] Secret scan before freeze; `git status` clean; no `.env`, DB, weights, research files
      tracked.
- [ ] License/NOTICE present; demo UI carries the "no personal data" notice.
