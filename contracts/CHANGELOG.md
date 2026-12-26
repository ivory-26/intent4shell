# Changelog — Contracts

All notable changes to the `contracts/` directory are recorded here.

**Versioning policy:** `contract_version` follows SemVer — major for breaking changes,
minor for backward-compatible additions, patch for clarifications and fixes. `schema_version`
is tied to `contract_version` unless a specific schema entry notes otherwise. Every change
requires team agreement, updated schemas/mocks, a changelog entry, and a `contract-change`
pull request.

## [Unreleased]

Future contract changes go here. Each entry must state the proposed `contract_version` bump
and the schemas, mocks, and docs updated in the same `contract-change` PR.

## [1.2.0] - 2026-12-26

**Backward-compatible additive addition — deterministic pre-inference guard, provenance headers, and #69/#73/#76 backend extensions.**

### Added

- **Pre-inference negation (`422`) on `POST /v1/route` and `POST /v1/compare`**:
  deterministic offline guard rejects empty/whitespace, control characters, prompt-injection
  attempts, symbol-only gibberish, and whole-token repeated-character gibberish before model
  inference. Error envelopes set `details.handling_mode` (`"deterministic_negated"`) and
  `details.guard_reason` without echoing raw user text.
- **Provenance response headers** declared in `contracts/openapi.yaml` for `200` and `422`
  responses on `POST /v1/route` and `POST /v1/compare`:
  - `X-IntentFit-Handling-Mode` (`"model_routed"` | `"deterministic_negated"`)
  - `X-IntentFit-Guard-Reason` (exact guard/validation reason: `ok`,
    `empty_or_whitespace`, `control_characters`, `prompt_injection`, `gibberish_symbols`,
    `gibberish_repeated`, `invalid_type`, `limit_exceeded`, or `validation_error`)
- **Explicit batch scoping**: `POST /v1/route/batch` is documented in `contracts/openapi.yaml`,
  `docs/CONTRACTS.md`, and `docs/ARCHITECTURE.md` as an offline-evaluation endpoint that
  intentionally bypasses the single-turn pre-inference guard.
- **#69 — HTTP conditional-GET caching**: `GET /v1/reports/{name}` emits per-encoding strong `ETag`, `Cache-Control: public, max-age=<REPORT_CACHE_MAX_AGE_SECONDS>`, `Vary: Accept-Encoding`, and returns empty `304 Not Modified` (omitting `Content-Encoding`) on matching `If-None-Match`; `GET /v1/policy` emits canonical-JSON `ETag`, `Cache-Control: no-cache`, and `304` on match; `/healthz` and `/readyz` emit `Cache-Control: no-store`; CORS exposes `ETag` and allows `If-None-Match`.
- **#73 — RBAC `FORBIDDEN` error code**: added `FORBIDDEN` to `ErrorEnvelope.error.code` in `contracts/openapi.yaml` and `backend/app/schemas.py`; HTTP `403` RBAC denials now emit `code: "FORBIDDEN"` instead of the interim `"UNAUTHORIZED"`.
- **#76 — Rate-limit quota headers & docs sync**: documented `RateLimit-Limit`, `RateLimit-Remaining`, `RateLimit-Reset` (and `Retry-After` on `429`), CORS exposure of all four headers, and synced `docs/SECURITY_PRIVACY.md` §2 with role-tiered per-client quotas (`admin 25/50`, `member 10/20`, `viewer 5/10`, anonymous `10/20`, global `50/100`).

### Changed

- **Version bump `1.1.0` → `1.2.0`** across `contract_version` / `schema_version` in
  `contracts/openapi.yaml`, `contracts/*.json`, `contracts/schemas/*.schema.json`, and
  `contracts/mocks/*.json` (mock payload shapes are unchanged because all additions are HTTP
  headers and `422` error `details`).
- **Contract checks, backend, frontend, ML, and infra-eval** updated to expect `1.2.0`
  constants and fixtures. `backend/app/schemas.py` retains read compatibility for
  `1.1.0` and `1.2.0` on `RoutingPolicy` and `ActiveModelManifest` so deployments serving the
  existing `v1.0-freeze` Release artifacts continue booting without interruption.
- **`contracts/splits.json` & `contracts/splits.schema.json` pinned at `1.1.0`**:
  `compute_semantic_manifest_digest` hashes `schema_version` and `contract_version`, so the
  immutable ADR-0018 split manifest (`split_manifest_sha256: 7b3aaa22...`) and
  `ml/src/splits.py` (`SPLIT_MANIFEST_VERSION = "1.1.0"`) remain pinned at `1.1.0`. Regenerating
  `artifacts/splits.json` via `ml/src/data_audit.py --verify-contract contracts/splits.json`
  therefore continues to match the tracked expected digest verbatim.
- **Docs updated**: `contracts/README.md`, `docs/CONTRACTS.md`, `docs/ARCHITECTURE.md`,
  `docs/API_EXAMPLES.md`, `docs/PROJECT_OVERVIEW.md`, `docs/RUNBOOK.md`,
  `docs/SATURDAY_RUN_SHEET.md`, `docs/assets/README.md`, `AGENTS.md`, and `Makefile`.

## [1.1.0] - 2026-12-24

**Backward-compatible additive adjustment — split manifest delivery.**

### Added

- **`delivery` object in `splits.schema.json` / `splits.json`**: `mode: deterministic_regeneration`,
  `tracked_fields`, `generated_manifest` (`path: artifacts/splits.json`, gitignored, contains
  full IDs), `regenerate` (`command`, `entrypoint`, `inputs`, pinned `ml/requirements.txt`), and
  `verify` (`fail_fast: true`, `compare_fields`).
- **Split delivery contract**: tracked `contracts/splits.json` remains the compact authoritative
  contract with the pinned dataset revision, seed 42, protocol, folds, and expected SHA-256
  hashes; full ID arrays stay `null`. The complete manifest is regenerated deterministically
  during setup at gitignored `artifacts/splits.json`, validates against `splits.schema.json`,
  and is verified fail-fast against the tracked expected hashes. See ADR-0018 and
  `contracts/README.md` § Split manifest delivery.
- **Contract checker** (`scripts/contracts_checks/policy_groups.py`): when `status: complete`,
  requires non-null valid 64-hex expected hash fields and `delivery.mode`, while allowing
  `ids` arrays to remain `null` in the tracked compact contract.

### Clarified

- **Canonical split hash rules** documented in `contracts/README.md` and
  `splits.schema.json`: lowercase SHA-256 over canonical JSON (`sort_keys=true`,
  separators `(",", ":")`, `ensure_ascii=false`); individual role/fold `ids_sha256`
  over the ordered `ids` array; `fold_assignment_sha256` over
  `{"0": [...], ..., "4": [...]}`; `split_manifest_sha256` over the complete
  generated manifest with `split_manifest_sha256`, `generated_at`, and `generated_by`
  omitted.

### Changed

- **Version bump `1.0.0` → `1.1.0`** across `contract_version` / `schema_version` in
  `contracts/*.json`, `contracts/schemas/*.schema.json`, `contracts/mocks/*.json`, and
  `contracts/openapi.yaml` (info version/description, RouteResponse / FeedbackResponse /
  RoutingPolicy / HealthResponse consts); schema titles/descriptions updated to v1.1.0.
- **Docs updated for the delivery model**: `contracts/README.md`, `docs/CONTRACTS.md`,
  `docs/EVALUATION.md`, `docs/RUNBOOK.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`,
  `docs/SUBMISSION_CHECKLIST.md`, `docs/MODEL_CARD.md`, `docs/API_EXAMPLES.md`,
  `docs/DEMO_SCRIPT.md`, `docs/PROJECT_OVERVIEW.md`, `AGENTS.md`, and ADR-0018.
- **`.gitignore`**: ignores `artifacts/splits.json` (generated complete manifest).
- **Contract checks** updated to expect `1.1.0` constants.

## [1.0.0] - 2026-12-24

Status: **Frozen**.

### Added

- **OpenAPI 3.1 REST contract** (`openapi.yaml`): all endpoints (`GET /healthz`, `GET /readyz`,
  `POST /v1/route`, `POST /v1/compare`, `POST /v1/route/batch` JSON and CSV/TSV multipart,
  `POST /v1/feedback`, `GET /v1/feedback/stats`, `GET`/`PUT`/`DELETE /v1/policy`,
  `GET /v1/reports/{name}`, `GET /metrics`, `GET /docs`, `GET /openapi.json`), unified error
  envelope, limits, judged fields, reason-code enum, and component schemas.
- **`label_map.json`** and `schemas/label_map.schema.json`: 77 exact HuggingFace `ClassLabel`
  names in index order, preserving `Refund_not_showing_up` and `reverted_card_payment?`;
  dataset `PolyAI/banking77` revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`; canonical
  hash rule (SHA-256 over UTF-8 JSON of `id2label` with sorted keys, separators `(",", ":")`,
  and `ensure_ascii=false`); `label_map_sha256`
  `5fa4d42f53edab630f597a5822eb5c591a0cfc7be13108f85c91ebbedbe5ca7c`.
- **`queue_map.json`** and `schemas/queue_map.schema.json`: 8 queues, 3 risk tiers
  (`HIGH`, `MEDIUM`, `LOW`), `intent_to_queue` for all 77 exact labels, 1:1 with `label_map`;
  hash rule (SHA-256 over canonical JSON of `{"intent_to_queue": intent_to_queue, "queues":
  sorted by id}`); `queue_map_sha256`
  `cf341a523d887614939acb61493572be5d517afa4fd0d955e8bb74a7a70d2cbf`; product design choice,
  not an organiser specification.
- **`splits.schema.json`** and **`splits.json`**: roles `val`, `train_fit`, `test`; seed 42;
  stratified 90/10 split of the BANKING77 train split; 5 `StratifiedKFold` folds on
  `train_fit`; status `pending_data_audit` with exact IDs and hashes filled by the ML lane
  data-audit issue #2; `test` sealed.
- **`routing_policy.json`** and **`schemas/routing_policy.schema.json`**: illustrative schema
  defaults and template for stub/dev mode; runtime fitted policies live per model at
  `artifacts/policy/routing_policy.tuned.json` and
  `artifacts/policy/routing_policy.baseline.json`.
- **`schemas/active_model.schema.json`**: schema for per-model
  `artifacts/models/{baseline,tuned}/active_model.json`.
- **Report schemas**: `ablation_table.schema.json`, `eval_summary.schema.json`,
  `validation_logits.schema.json`, `error_taxonomy.schema.json`,
  `noisy_train_audit.schema.json`, `k6_summary.schema.json`, `training_log.schema.json`,
  `augmentation_report.schema.json`, `event_input_summary.schema.json`.
- **Mocks** (all illustrative, not measured): `route_response.sample.json`,
  `compare_response.sample.json`, `batch_response.sample.json`, `healthz.sample.json`,
  `ablation_table.mock.json`, `eval_summary.mock.json`, `validation_logits.mock.json`,
  `error_taxonomy.mock.json`, `noisy_train_audit.mock.json`, `k6_summary.mock.json`,
  `training_log.mock.json`, `augmentation_report.mock.json`, `event_input_summary.mock.json`,
  `active_model.mock.json`, and `precedence_cases.json`.
- **Precedence golden fixture** (`mocks/precedence_cases.json`): at least 25 cases shared by
  Python `pytest` and TypeScript `vitest` tests, including exact binary-fraction boundary
  cases and `policy_override` section-replacement semantics.
- **Contract checker and Make targets**: `scripts/check_contracts.py` (stdlib-only Python) and
  `make contracts-check`, wired into `make verify`.
- **Naming resolutions**: `NL-DW` for noisy-label downweighting; `CM-TO` for cost-matrix
  threshold optimization; report name `k6_summary` at `artifacts/reports/k6_summary.json`;
  per-model `active_model.json` and `routing_policy.tuned.json` / `routing_policy.baseline.json`;
  judged fields `predicted_intent`, `confidence`, `review_recommendation`, `needs_review`;
  baseline UI label "Vanilla fine-tune (Rung 0, raw softmax)"; `INFERENCE_STUB=true` only for
  unit tests and offline UI dev; nine-code reason-code enum; nine-key report allowlist.
- **`contracts/README.md`** (layout, canonical naming, precedence fixture format, consumption
  rules, validation, change control) and **`contracts/CHANGELOG.md`**.
