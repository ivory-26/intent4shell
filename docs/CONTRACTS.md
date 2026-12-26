# Contracts — Frozen Interface & Semantics (v1.2.0)

Status: **frozen at v1.2.0 (2026-12-26)**. All lanes build against these names and semantics
until the integration point. Changes require team agreement, a `contract_version` bump, updated
schemas/mocks, and a `contract-change` PR. This document is the readable companion to
`contracts/openapi.yaml`, `contracts/schemas/*.schema.json`, and `contracts/mocks/*.json`
(which are authored in the contract-freeze sprint before lane code lands).

## 1. Naming resolutions

| Ambiguity in drafts | Canonical choice |
|---|---|
| "Option B" used for two ideas | **NL-DW** = noisy-label downweighting; **CM-TO** = cost-matrix threshold optimization |
| k6 result location/name | `artifacts/reports/k6_summary.json`; report name `k6_summary`; schema `k6_summary.schema.json` |
| `active_model.json` | Per model: `artifacts/models/{baseline,tuned}/active_model.json` |
| `routing_policy.json` | `contracts/routing_policy.json` = schema defaults/template; runtime per model = `artifacts/policy/routing_policy.tuned.json` and `routing_policy.baseline.json` |
| Organizer/stand-in checkpoint | **Does not exist**; public pretrained base fine-tuned by us. No `standin.yaml`/`organizer.yaml`/`baseline_mock/` in user-facing paths. `ml/configs/banking77.yaml` + `ingest.yaml` (event-day only) |
| Baseline label in UI | **"Vanilla fine-tune (Rung 0, raw softmax)"** |
| Dev stub flag | `INFERENCE_STUB=true` only for unit tests / offline UI dev; deployed builds must be `false`; mock ribbon only in dev build |
| Frontend contracts data | Synced `frontend/public/contracts/*.json` by prebuild script (no static imports outside root); deploy root = repo root or synced copies |
| Reason codes | Freeze enum below; no ad-hoc strings |

## 2. Frozen file layout

```text
contracts/
  README.md                 change-control + versioning
  CHANGELOG.md
  openapi.yaml              full REST contract
  label_map.json            { num_labels: 77, id2label: {"0": "activate_my_card", ...}, label2id, label_order_source, dataset_revision, label_map_sha256, contract_version }
  queue_map.json            8 queues + 3 risk tiers + intent_to_queue for all 77 exact label strings
  splits.json               split contract: recipe + expected SHA-256 hashes (ids null); full manifest generated at artifacts/splits.json
  routing_policy.json       illustrative defaults for stub/dev + schema reference
  schemas/
    routing_policy.schema.json  active_model.schema.json  label_map.schema.json  queue_map.schema.json
    ablation_table.schema.json  eval_summary.schema.json  validation_logits.schema.json
    error_taxonomy.schema.json  noisy_train_audit.schema.json  k6_summary.schema.json
    training_log.schema.json    augmentation_report.schema.json  event_input_summary.schema.json
  mocks/
    route_response.sample.json  compare_response.sample.json  batch_response.sample.json
    healthz.sample.json         ablation_table.mock.json       eval_summary.mock.json
    validation_logits.mock.json error_taxonomy.mock.json       k6_summary.mock.json
    precedence_cases.json       golden routing cases (Python + TypeScript tests share this)
```

Exact label strings include `Refund_not_showing_up` and `reverted_card_payment?` — never
normalize them. HF `ClassLabel` index order is authoritative (not `categories.json`).

### 2.1 Split manifest delivery (v1.1.0)

`contracts/splits.json` is the tracked, compact authoritative split contract: pinned dataset
revision, seed 42, stratified 90/10 protocol, 5-fold `StratifiedKFold` settings, expected
SHA-256 hashes for `val`, `train_fit`, `test`, each fold, the fold assignment, and the complete
manifest. Full `ids` arrays stay `null` in Git. During setup/audit the complete manifest is
regenerated deterministically from the pinned data, seed, and configuration into gitignored
`artifacts/splits.json` (validated against `contracts/splits.schema.json`) using:

```sh
python ml/src/data_audit.py --config ml/configs/banking77.yaml --out artifacts/splits.json --verify-contract contracts/splits.json
```

The generator verifies every regenerated hash against the tracked expected hashes and fails
fast on any mismatch before training, selection, or calibration proceeds. The additive
`delivery` object in `splits.schema.json` records the mode, generated path, command, inputs,
and verification fields (ADR-0018). Canonical split hash rules are defined in
[`contracts/README.md`](../contracts/README.md#split-manifest-delivery-v110-pinned): lowercase
SHA-256 over canonical JSON (sorted keys, separators `(",", ":")`, `ensure_ascii=false`);
role/fold `ids_sha256` over the ordered `ids` array; `fold_assignment_sha256` over
`{"0": ids0, ..., "4": ids4}`; `split_manifest_sha256` over the complete generated manifest
with `split_manifest_sha256`, `generated_at`, and `generated_by` omitted. The generated
manifest must also emit the required top-level `delivery` block.

## 3. REST API

Base: `/v1` (health/metrics at root). JSON UTF-8. Request ID: `req_<16 hex>` returned in body
and `X-Request-ID` response header. All errors use one envelope:

```json
{"error": {"code": "LIMIT_EXCEEDED", "message": "human readable", "details": {}, "request_id": "req_..."}}
```

| Method & path | Purpose | Success | Notes |
|---|---|---|---|
| `GET /healthz` | Liveness + runtime metadata | 200 | status, runtime_mode, models_loaded, active_precision, base_model, dataset, training_rung, commit_sha, artifact_sha256, contract_version, micro_batching, feedback_storage, otel_enabled |
| `GET /readyz` | Readiness (models warm, DB usable) | 200 / 503 | 503 with reasons until warmup completes |
| `POST /v1/route` | Single-message routing | 200 | `{text, model?: "tuned"\|"baseline"}` (default tuned) |
| `POST /v1/compare` | Baseline vs tuned, same text | 200 | `{text}` -> `{baseline, tuned, delta_flags[]}` |
| `POST /v1/route/batch` | Batch JSON items or CSV/TSV multipart | 200 | Items ≤500; per-item `ok/error`; summary |
| `POST /v1/feedback` | Confirm/Override a stored prediction | 200 / 404 / 409 | `{request_id, feedback_type, corrected_intent?, note?}` |
| `GET /v1/policy` | Effective policy for model(s) | 200 | `?model=tuned\|baseline` |
| `PUT /v1/policy` | Validated partial overlay (in-memory) | 200 | `{model?, overlay fields}`; versioned `overlay-N`; bounds checked |
| `DELETE /v1/policy` | Reset overlay | 204 | `?model=tuned\|baseline\|both` (default tuned) |
| `GET /v1/reports/{name}` | Serve allowlisted report JSON | 200 | gzip if accepted; 404 unknown/missing |
| `GET /v1/feedback/stats` | Aggregate feedback counters | 200 | No message text |
| `GET /metrics` | Prometheus scrape | 200 | Single-worker registry |
| `GET /docs`, `/openapi.json` | Swagger UI + schema | 200 | Public intentionally (docs are evaluator-friendly) |

### 3.1 Route response (target shape; final field-level schema in `openapi.yaml`)

```json
{
  "request_id": "req_0123456789abcdef",
  "model": "tuned",
  "predicted_intent": "card_swallowed",
  "confidence": 0.93,
  "review_recommendation": "AUTO_ROUTE",
  "needs_review": false,
  "action": "AUTO_ROUTE",
  "queue": {"id": "atm_cash", "name": "ATM & Cash"},
  "risk_tier": "MEDIUM",
  "top3": [
    {"intent": "card_swallowed", "probability": 0.93, "queue_id": "atm_cash", "risk_tier": "MEDIUM"},
    {"intent": "card_not_working", "probability": 0.02, "queue_id": "atm_cash", "risk_tier": "MEDIUM"},
    {"intent": "declined_card_payment", "probability": 0.01, "queue_id": "card_payments", "risk_tier": "MEDIUM"}
  ],
  "signals": {
    "p1": 0.93, "p2": 0.02, "margin": 0.91, "entropy_norm": 0.08,
    "energy_score": -3.2, "oos_flagged": false, "cross_queue_conflict": false
  },
  "reason_codes": ["AUTO_ROUTE_GATES_PASSED"],
  "explanation": "Routed automatically to ATM & Cash: calibrated confidence 93% passes the MEDIUM tier floor with a wide margin and low entropy.",
  "latency_ms": 18.4,
  "runtime_used": "onnx_int8",
  "model_version": "tuned-rung4",
  "policy_version": "tuned-v1.0.0",
  "policy_overridden": false,
  "contract_version": "1.2.0"
}
```

Values above are **illustrative only**. Invariants:
- `predicted_intent == top3[0].intent`; `confidence == signals.p1` and equals calibrated
  top-1 probability; `review_recommendation == action`; `needs_review == (action != "AUTO_ROUTE")`.
- OOS and cross-queue escalations still return the top-1 `queue` and its `risk_tier` (never null).
- `explanation` is backend-generated plain text from trusted label names, reason codes, and numbers.

### 3.2 Other response shapes (summary)

- **Compare:** `{baseline: RouteResponse, tuned: RouteResponse, delta_flags: [...]}` where
  `delta_flags` is an enum list (for example `ACTION_CHANGED`, `RISK_TIER_CHANGED`,
  `QUEUE_CHANGED`, `INTENT_CHANGED`, `OOS_FLAG_CHANGED`, `CONFLICT_FLAG_CHANGED`,
  `CONFIDENCE_SHIFT`). Only the tuned prediction is persisted for feedback.
- **Single-turn pre-inference guard & provenance headers (`contract-change`):**
  `POST /v1/route` and `POST /v1/compare` run a deterministic offline pre-inference guard
  before local model execution (empty/whitespace, disallowed ASCII control characters, narrow
  prompt/script/SQL injection signatures, symbol-only strings, and whole-token repeated
  single characters). Real, slangy, typo-heavy, elongated-word, greeting, and off-topic
  queries always proceed to model inference so `predicted_intent` remains populated.
  - Both `200` and `422` responses emit `X-IntentFit-Handling-Mode` (`model_routed` |
    `deterministic_negated`) and `X-IntentFit-Guard-Reason` (`ok` | `empty_or_whitespace` |
    `control_characters` | `prompt_injection` | `gibberish_symbols` | `gibberish_repeated` |
    `invalid_type` | `limit_exceeded` | `validation_error`), exposed via CORS. Non-guard
    `LIMIT_EXCEEDED` and Pydantic `validation_error` rejections also emit
    `X-IntentFit-Handling-Mode: deterministic_negated`; consumers distinguishing guard blocks
    from request-limit or schema rejections should inspect `X-IntentFit-Guard-Reason`.
  - Guard-blocked turns return HTTP `422` `ErrorEnvelope` (`code: "VALIDATION_ERROR"`,
    `details: {handling_mode: "deterministic_negated", guard_reason: "..."}`) without
    echoing user text or invoking inference.
- **Batch:** request `{"items":[{"id":"...","text":"...","label?":"..."}], "model?":"tuned"}`
  or multipart CSV/TSV. Intentionally **bypasses** the single-turn pre-inference guard so
  offline batch evaluation scores every schema-valid row directly through the model. Response
  `{results:[{id, ok, prediction?|error?}], summary:{n, ok, errors,
  actions:{AUTO_ROUTE,AGENT_ASSIST,HUMAN_ESCALATE}, tiers, queues, scored?:{accuracy_top1,
  accuracy_top3, macro_f1, weighted_f1, ece15}}}`. Labels are matched to the 77 exact strings
  or accepted aliases; unknown labels do not crash — they mark that row `label_valid:false`.
- **Feedback:** `{feedback_id, request_id, persisted: true, feedback_type}`; `corrected_intent`
  must be one of the 77 labels; `note` ≤500 chars with control chars stripped; duplicate
  identical feedback is idempotent, conflicting change returns 409. When storage is disabled,
  respond 202 `{persisted:false}`.
- **Policy GET:** `{model, base_version, overlay_version, policy_overridden, policy: {...}}`.
  PUT merges a validated subset (thresholds, cross-queue, cost matrix; temperature/energy fields
  only if explicitly allowed in schema) and returns the effective policy.
- **Reports:** allowlist keys: `ablation_table`, `eval_summary`, `validation_logits`,
  `error_taxonomy`, `noisy_train_audit`, `k6_summary`, `training_log`, `augmentation_report`,
  `event_input_summary`. Unknown or missing → 404, never file-path lookup.

### 3.3 Limits (env-tunable; defaults)

| Limit | Default |
|---|---|
| `MAX_TEXT_LEN` | 2000 chars |
| `MAX_BATCH_ITEMS` | 500 |
| `MAX_CSV_BYTES` / `MAX_BODY_BYTES` | 5 MiB / 5 MiB (JSON default low cap ~64 KiB) |
| Feedback `note` | 500 chars |
| Micro-batching | disabled by default; 15 ms window, max 24 |
| Rate limits | in-process per-IP + global token buckets; 429 + `Retry-After` |
| CORS | explicit origin allowlist only; `allow_credentials=false` |

## 4. Signals & routing semantics

All probabilities use temperature-scaled logits: `p = softmax(z / T)` where `T` is the
model's fitted `T_oof` (calibration). Let `p1 = p[top1]`, `p2 = p[top2]`,
`margin = p1 - p2`, `H_norm = -Σ p_i ln p_i / ln(77)`.
Energy score uses raw logits with temperature `T_e` (default 1.0) and **higher = more OOS-like**:
`E = -T_e * ln Σ exp(z_i / T_e)`; flag when `E > energy_threshold` (strict, enabled=true).
Cross-queue conflict: `queue(top1) != queue(top2)` **and** `margin <= max_margin_for_dual_intent_flag`.

**Decision precedence (exact):**

```text
1. if oos_guardrail.enabled and energy_score > energy_threshold:
       action = HUMAN_ESCALATE ; codes = [HUMAN_ESCALATE_OOS_HIGH_ENERGY]
2. elif cross_queue_conflict:
       if p1 < assist_min_p1:
           action = HUMAN_ESCALATE ; codes = [HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR]
       elif tier(top1_queue) == HIGH or tier(top2_queue) == HIGH:
           action = HUMAN_ESCALATE ; codes = [HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK]
       else:
           action = AGENT_ASSIST ; codes = [AGENT_ASSIST_CROSS_QUEUE_CONFLICT]
3. else:
       tier = risk_tier(queue(top1))
       gates_ok = (p1 >= auto_min_p1) and (margin >= auto_min_margin) and (H_norm <= auto_max_entropy)
       if gates_ok:
           action = AUTO_ROUTE ; codes = [AUTO_ROUTE_GATES_PASSED]
       elif p1 >= assist_min_p1:
           action = AGENT_ASSIST ; codes = failed-gate codes in fixed order
       else:
           action = HUMAN_ESCALATE ; codes = [HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR]
```

- Threshold tier lookup uses the **predicted top-1 queue's** risk tier. If the cross-queue rule
  applies, the HIGH check uses both predicted top-1 and top-2 queues.
- Failed-gate codes for `AGENT_ASSIST` (fixed order): `LOW_MARGIN` (margin < floor),
  `HIGH_ENTROPY` (H_norm > cap), `P1_BELOW_AUTO_FLOOR` (p1 < tier auto floor). At least one is
  present; when margin/entropy pass and only p1 fails, only `P1_BELOW_AUTO_FLOOR` appears.
- Reason-code enum:
  `AUTO_ROUTE_GATES_PASSED`, `AGENT_ASSIST_CROSS_QUEUE_CONFLICT`, `AGENT_ASSIST_LOW_MARGIN`,
  `AGENT_ASSIST_HIGH_ENTROPY`, `AGENT_ASSIST_P1_BELOW_AUTO_FLOOR`,
  `HUMAN_ESCALATE_OOS_HIGH_ENERGY`, `HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK`,
  `HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR`, `HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR`.
- Boundary rules: `>=` for p1/margin floors, `<=` for entropy and margin-in-conflict caps,
  strict `>` for energy flag. Golden cases in `contracts/mocks/precedence_cases.json` must pass
  in both Python (`pytest`) and TypeScript (`vitest`).

## 5. Cost-matrix semantics (for reporting and CM-TO)

- `wrong_auto_route[t]` is charged to an `AUTO_ROUTE` prediction whose predicted **queue**
  differs from the true intent's queue, using the **true queue's** risk tier `t` (harm follows
  the real issue). Same-queue wrong intents cost 0 in the primary queue-level accounting; an
  intent-level sensitivity (`cost_intent_level`) charges them.
- `unnecessary_agent_assist` applies when action is `AGENT_ASSIST` and the predicted queue was
  already correct (or could have been auto-routed under the primary accounting).
- `unnecessary_human_escalate` applies when action is `HUMAN_ESCALATE` for a sample that did not
  need it under the primary accounting.
- `missed_oos_auto_route` applies when a probe-OOS sample is `AUTO_ROUTE`d (reported separately
  on probes; OOS probe rows never enter the primary OOF threshold objective).
- Defaults: `wrong_auto_route = {HIGH: 10, MEDIUM: 3, LOW: 1}`, `missed_oos_auto_route = 8`,
  `unnecessary_agent_assist = 0.5`, `unnecessary_human_escalate = 1.0`; one cost unit = one
  unnecessary agent/human touch. Always report components separately and a ±2×/±5× sensitivity.

## 6. Artifacts layout (generated by Lane 1; Release asset)

```text
artifacts/
  models/
    baseline/  onnx/{model_fp32.onnx, model_int8.onnx}, tokenizer/{tokenizer.json, tokenizer_config.json, special_tokens_map.json}, active_model.json, pytorch_ref/ (local only)
    tuned/     same layout + pytorch_ref/ (local only)
  policy/
    routing_policy.tuned.json  routing_policy.baseline.json
  reports/
    eval_summary.json  ablation_table.json  validation_logits.json  error_taxonomy.json
    noisy_train_audit.json  training_log.json  augmentation_report.json  k6_summary.json
    event_input_summary.json (only when event data was ingested)
  MANIFEST.sha256
```

`active_model.json` (per model) includes: `model_name`, `training_rung`, `selected_runtime`
(`onnx_int8` or `onnx_fp32`), `candidates` (fp32/int8 paths + metrics + gate result),
`parity_gate` (`macro_f1_drop_max: 0.005`, `ece_increase_max: 0.015`, pass/fail + deltas),
`tokenization` (`max_length`, truncation, padding, tokenizer files sha), `base_model` +
`revision`, `dataset` + `revision`, `split_manifest_sha256`, `config_sha256`, `git_sha`,
`calibration_source`, `created_at`.

`routing_policy.{model}.json` includes: `contract_version`, `model_version`, `calibration`
(`method`, `temperature`, `fit_source`, `fit_split`), `oos_guardrail` (`enabled`, `method`,
`energy_temperature`, `energy_threshold`, `threshold_quantile`, `fit_split`), `cost_matrix`,
`tier_thresholds` (HIGH/MEDIUM/LOW with `auto_min_p1`, `auto_min_margin`, `auto_max_entropy`,
`assist_min_p1`), `cross_queue_check` (`enabled`, `max_margin_for_dual_intent_flag`,
`escalate_if_either_queue_high_risk`), `reported_oof_metrics_per_tier` (precision, coverage,
expected_cost with CIs or explicit nulls before fit), `splits` metadata, `cost_tier_source:
"true_queue"`, `threshold_tier_source: "predicted_top1_queue"`.

## 7. Startup assertions and invariants

- `len(id2label) == len(label2id) == len(intent_to_queue) == 77`; set equality; round-trip ids;
  8 queues; all queue values valid; queue risk tiers ∈ {HIGH, MEDIUM, LOW}.
- Model config `num_labels == 77`; ONNX output dim 77 on warmup; tokenizer files match manifest.
- `active_model.json` `selected_runtime` file exists; missing files fail fast with an actionable
  error (except `INFERENCE_STUB=true`).
- Live mode (`INFERENCE_STUB=false`) fails fast if per-model policy files are missing; stub/dev
  mode may use `contracts/routing_policy.json`.
- No `import modal`, `import torch`, or `import transformers` anywhere under `backend/app/`
  (enforced by a test).
- Report names resolved via allowlist only; no user-controlled filesystem paths.

## 8. Runtime environment

`INFERENCE_STUB`, `RUNTIME_MODE=auto|onnx_int8|onnx_fp32|pytorch`, `ARTIFACTS_DIR`,
`CONTRACTS_DIR`, `CORS_ORIGINS`, `FEEDBACK_STORAGE=sqlite|disabled`, `SQLITE_PATH`,
`STORE_TEXT=false`, `STORE_FEEDBACK_NOTE=true`, `MICRO_BATCH_ENABLED=false`,
`MICRO_BATCH_WINDOW_MS=15`, `MICRO_BATCH_MAX_SIZE=24`, `MAX_TEXT_LEN=2000`,
`MAX_BATCH_ITEMS=500`, `MAX_BODY_BYTES`, `MAX_CSV_BYTES`, `RATE_LIMIT_ENABLED=true`,
`OTEL_ENABLED=false`, `DOCS_ENABLED=true`, `REPORT_CACHE_MAX_AGE_SECONDS=300`, optional `ADMIN_TOKEN`; frontend `VITE_API_MODE`,
`VITE_API_BASE_URL`, optional `VITE_GRAFANA_URL`. See `.env.example`.

## 9. Contract tests

- `contracts/mocks/*.json` validate against `contracts/schemas/*.json` (AJV/jsonschema).
- `label_map` ↔ `queue_map` 1:1 with exact strings (including both quirky names).
- `openapi.yaml` route/field checks; golden `precedence_cases.json` parity in Python + TypeScript.
- Forbidden-import scan; report allowlist + traversal tests; CSV alias matrix tests.
- Contract check runs in CI (`make contracts-check`) and before every artifact upload.
- Split determinism test: regenerate `artifacts/splits.json` from the pinned dataset revision +
  seed 42 + config twice, assert identical expected hashes match `contracts/splits.json`, and
  assert a tampered/mismatched hash fails verification fast.
