# Contracts — v1.2.0 (frozen)

**Status:** Frozen at `contract_version` **1.2.0** — freeze date **2026-12-26**. Supersedes
`1.0.0` with the additive split-manifest delivery metadata; see
[CHANGELOG.md](CHANGELOG.md), [ADR-0018](../docs/adr/0018-split-manifest-deterministic-regeneration.md),
and [Split manifest delivery](#split-manifest-delivery-v110-pinned).

This directory is the machine-readable interface between the ML, backend, frontend, and
infra lanes. The readable semantics — formulas, decision precedence, reason codes, cost
accounting, privacy rules — live in [docs/CONTRACTS.md](../docs/CONTRACTS.md), which is the
source of truth; the files here implement that contract as frozen JSON/YAML. Supporting
references: [docs/EVALUATION.md](../docs/EVALUATION.md) (protocol and formulas),
[docs/API_EXAMPLES.md](../docs/API_EXAMPLES.md) (curl and response examples),
[docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) (lane ownership),
[docs/SECURITY_PRIVACY.md](../docs/SECURITY_PRIVACY.md) (caps, privacy defaults), and
[CHANGELOG.md](CHANGELOG.md) (version history and versioning policy).

All sample payloads and mocks in this directory are **illustrative** (provenance
`illustrative`), never measured results. Measured values come only from generated artifacts
under `artifacts/`.

## Frozen layout

Paths are relative to `contracts/`.

| File(s) | Contents |
|---|---|
| `openapi.yaml` | Full REST contract (OpenAPI 3.1) for every endpoint: `GET /healthz`, `GET /readyz`, `POST /v1/route`, `POST /v1/compare`, `POST /v1/route/batch` (JSON items and CSV/TSV multipart), `POST /v1/feedback`, `GET /v1/feedback/stats`, `GET`/`PUT`/`DELETE /v1/policy`, `GET /v1/reports/{name}`, `GET /metrics`, `GET /docs`, `GET /openapi.json`. Includes the unified error envelope (`{"error": {"code", "message", "details", "request_id"}}`), request limits, judged fields, the reason-code enum, and all component schemas. |
| [label_map.json](label_map.json) + `schemas/label_map.schema.json` | 77 exact HuggingFace `ClassLabel` names in index order (authoritative over `categories.json`), preserving `Refund_not_showing_up` and `reverted_card_payment?` verbatim. Dataset `PolyAI/banking77`, revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`. Hash rule: SHA-256 over the UTF-8 JSON of `id2label` serialized with sorted keys, separators `(",", ":")`, and `ensure_ascii=false`. Current `label_map_sha256`: `5fa4d42f53edab630f597a5822eb5c591a0cfc7be13108f85c91ebbedbe5ca7c`. |
| [queue_map.json](queue_map.json) + `schemas/queue_map.schema.json` | 8 queues and 3 risk tiers (`HIGH`, `MEDIUM`, `LOW`), with `intent_to_queue` covering all 77 exact label strings 1:1 with `label_map`. Hash rule: SHA-256 over the canonical JSON of `{"intent_to_queue": intent_to_queue, "queues": sorted by id}`. Current `queue_map_sha256`: `cf341a523d887614939acb61493572be5d517afa4fd0d955e8bb74a7a70d2cbf`. The eight queues and tier assignments are a product design choice, not an organiser specification. |
| `splits.schema.json` + `splits.json` | Compact split contract (pinned at `1.1.0` so the ADR-0018 `split_manifest_sha256` digest remains verifiable while API contracts bump to `1.2.0`): roles `val`, `train_fit`, `test`; `seed: 42`; stratified 90/10 split of the BANKING77 train split; 5 `StratifiedKFold` folds on `train_fit`; `test` is sealed (report-only once after freeze). Tracks the deterministic recipe and expected SHA-256 hashes (`ids` arrays are `null`); the complete manifest is regenerated at gitignored `artifacts/splits.json` and verified fail-fast against the tracked hashes. Status `pending_data_audit` — expected hashes are filled by the ML lane data-audit issue #2. |
| `routing_policy.json` + `schemas/routing_policy.schema.json` | Illustrative schema defaults and template for stub/dev mode. Runtime fitted policies live per model at `artifacts/policy/routing_policy.tuned.json` and `artifacts/policy/routing_policy.baseline.json`. |
| `schemas/active_model.schema.json` | Schema for the per-model `active_model.json` manifest at `artifacts/models/baseline/active_model.json` and `artifacts/models/tuned/active_model.json`. |
| Report schemas: `schemas/ablation_table.schema.json`, `schemas/eval_summary.schema.json`, `schemas/validation_logits.schema.json`, `schemas/error_taxonomy.schema.json`, `schemas/noisy_train_audit.schema.json`, `schemas/k6_summary.schema.json`, `schemas/training_log.schema.json`, `schemas/augmentation_report.schema.json`, `schemas/event_input_summary.schema.json` | Field-level validation for the nine allowlisted JSON reports under `artifacts/reports/`. Every report carries `schema_version`, `contract_version`, `generated_at`, `git_sha`, split metadata, `seed`, and `provenance`. |
| `mocks/route_response.sample.json`, `mocks/compare_response.sample.json`, `mocks/batch_response.sample.json`, `mocks/healthz.sample.json` | Illustrative REST response payloads matching `openapi.yaml`. |
| `mocks/ablation_table.mock.json`, `mocks/eval_summary.mock.json`, `mocks/validation_logits.mock.json`, `mocks/error_taxonomy.mock.json`, `mocks/noisy_train_audit.mock.json`, `mocks/k6_summary.mock.json`, `mocks/training_log.mock.json`, `mocks/augmentation_report.mock.json`, `mocks/event_input_summary.mock.json`, `mocks/active_model.mock.json` | Illustrative report/manifest mocks validating against their schemas. All mocks are illustrative — not measured. |
| `mocks/precedence_cases.json` | Golden routing-decision fixture shared by Python `pytest` and TypeScript `vitest`. Illustrative inputs with expected actions and reason codes. |

## Split manifest delivery (v1.1.0, pinned)

The complete split manifest contains all 13,083 role IDs plus 9,003 fold memberships
(roughly 22,000 lines and ~750 KB based on the local data-audit run; estimate, not committed),
which would exceed the repository commit guard. It is therefore
**not committed**. Instead, ADR-0018 defines deterministic regeneration with tracked hashes:

- `contracts/splits.json` (tracked) is the compact authoritative contract: pinned dataset
  revision, seed 42, stratified 90/10 protocol, 5-fold `StratifiedKFold` settings, and expected
  SHA-256 values. `roles.*.ids`, `folds.folds[].ids`, `fold_assignment_sha256`, and
  `split_manifest_sha256` are `null` while `status: pending_data_audit`; when `status: complete`
  every expected `*_sha256` field is a non-null 64-hex digest, while ID arrays stay `null`.
- The complete manifest is regenerated during setup/audit from the pinned
  `PolyAI/banking77` revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`, the frozen config,
  seed 42, and pinned dependencies in `ml/requirements.txt`:

  ```sh
  python ml/src/data_audit.py --config ml/configs/banking77.yaml --out artifacts/splits.json --verify-contract contracts/splits.json
  ```

- `artifacts/splits.json` is gitignored (never committed, never a precondition for the
  `v1.0-freeze` Release). It contains the full ID arrays and must validate against
  `contracts/splits.schema.json`; because `delivery` is required at the top level, the generated
  manifest must emit the same `delivery` block as the tracked contract.
- Verification is fail-fast: setup compares every regenerated role, fold, fold-assignment, and
  full-manifest SHA-256 against the tracked expected hashes in `contracts/splits.json`. Any
  mismatch (for example dataset revision or dependency drift) aborts setup before training or
  selection proceeds.
- `delivery` in `splits.schema.json` / `splits.json` records the mode
  (`deterministic_regeneration`), tracked fields, generated manifest path, regeneration
  command, inputs, and verification fields. The full manifest is a reproducible derived
  artifact; weights/reports remain GitHub Release assets per ADR-0011.

### Canonical split hash rules

All split digests are lowercase SHA-256 hex over the UTF-8 bytes of canonical JSON:
`json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.

- `roles.<role>.ids_sha256` (`val`, `train_fit`, `test`): canonical JSON of that role's ordered
  `ids` array exactly as emitted in the complete manifest (array order preserved; IDs are not
  sorted).
- `folds.folds[].ids_sha256`: canonical JSON of that fold's ordered `ids` array exactly as
  emitted in the complete manifest.
- `folds.fold_assignment_sha256`: canonical JSON of the object
  `{"0": <fold 0 ordered ids>, "1": ..., "4": <fold 4 ordered ids>}` mapping each decimal fold
  index to its ordered ID array.
- `split_manifest_sha256`: canonical JSON of the complete generated manifest object with
  `split_manifest_sha256`, `generated_at`, and `generated_by` omitted. The digest therefore
  covers `schema_version`, `contract_version`, `status: "complete"`, `dataset`, `seed`,
  `protocol`, `delivery`, `roles` (full `ids` + `ids_sha256`), and `folds` (full fold `ids` +
  hashes), and is independent of timestamps and generator metadata. The generated manifest and
  every report/policy `split_manifest_sha256` must equal this value and the tracked
  `contracts/splits.json` expected value.

## Canonical naming

Use these exact strings across code, schemas, docs, and UI:

| Concept | Canonical name |
|---|---|
| Noisy-label downweighting | `NL-DW` (never the retired ambiguous label) |
| Cost-matrix threshold optimization | `CM-TO` (never the retired ambiguous label) |
| k6 report | report name `k6_summary`; file `artifacts/reports/k6_summary.json`; schema `k6_summary.schema.json` |
| Active model manifest | `active_model.json`, per model: `artifacts/models/baseline/active_model.json`, `artifacts/models/tuned/active_model.json` |
| Fitted routing policies | per model: `artifacts/policy/routing_policy.tuned.json`, `artifacts/policy/routing_policy.baseline.json` (`contracts/routing_policy.json` is schema defaults/template only) |
| Judged fields | `predicted_intent`, `confidence`, `review_recommendation`, `needs_review` |
| Baseline UI label | "Vanilla fine-tune (Rung 0, raw softmax)" |
| Dev stub flag | `INFERENCE_STUB=true` only for unit tests and offline UI dev; deployed builds must set it to `false` |

**Reason-code enum** (exactly these nine codes, no ad-hoc strings):

1. `AUTO_ROUTE_GATES_PASSED`
2. `AGENT_ASSIST_CROSS_QUEUE_CONFLICT`
3. `AGENT_ASSIST_LOW_MARGIN`
4. `AGENT_ASSIST_HIGH_ENTROPY`
5. `AGENT_ASSIST_P1_BELOW_AUTO_FLOOR`
6. `HUMAN_ESCALATE_OOS_HIGH_ENERGY`
7. `HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK`
8. `HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR`
9. `HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR`

**Report allowlist** (`GET /v1/reports/{name}`, exactly these nine keys; anything else is 404 and
no user-supplied path is ever resolved):

`ablation_table`, `eval_summary`, `validation_logits`, `error_taxonomy`, `noisy_train_audit`,
`k6_summary`, `training_log`, `augmentation_report`, `event_input_summary`.

## Precedence fixture format (`mocks/precedence_cases.json`)

The fixture records `contract_version`, a `description`, `signal_definitions`,
`policy_merge_rule`, a base `policy` object, and a `cases` array.

```json
{
  "policy": {
    "tier_thresholds": {
      "HIGH":   {"auto_min_p1": 0.90, "auto_min_margin": 0.20, "auto_max_entropy": 0.35, "assist_min_p1": 0.55},
      "MEDIUM": {"auto_min_p1": 0.80, "auto_min_margin": 0.15, "auto_max_entropy": 0.45, "assist_min_p1": 0.45},
      "LOW":    {"auto_min_p1": 0.70, "auto_min_margin": 0.10, "auto_max_entropy": 0.55, "assist_min_p1": 0.35}
    },
    "cross_queue_check": {
      "enabled": true,
      "max_margin_for_dual_intent_flag": 0.10,
      "escalate_if_either_queue_high_risk": true
    },
    "oos_guardrail": {"enabled": true, "energy_threshold": -6.0}
  },
  "cases": [
    {
      "id": "case_id",
      "description": "what this case pins down",
      "tags": ["boundary"],
      "top1": "card_swallowed",
      "p1": 0.52,
      "top2": "declined_card_payment",
      "p2": 0.44,
      "entropy_norm": 0.30,
      "energy_score": -8.0,
      "expected": {"action": "AGENT_ASSIST", "reason_codes": ["AGENT_ASSIST_CROSS_QUEUE_CONFLICT"]}
    }
  ]
}
```

- `policy.tier_thresholds` has entries for `HIGH`, `MEDIUM`, `LOW`, each with
  `auto_min_p1`, `auto_min_margin`, `auto_max_entropy`, `assist_min_p1`.
- `policy.cross_queue_check` has `enabled`, `max_margin_for_dual_intent_flag`,
  `escalate_if_either_queue_high_risk`. Decision precedence follows
  [docs/CONTRACTS.md](../docs/CONTRACTS.md) §4 exactly: once a cross-queue conflict has
  `p1 >= assist_min_p1`, escalation is unconditional when either the top-1 or top-2 queue is
  `HIGH` risk; the `escalate_if_either_queue_high_risk` field does not suppress that rule (a
  fixture case pins this with the field set to `false`).
- `policy.oos_guardrail` has `enabled`, `energy_threshold`.
- Each case has `id`, `description`, `tags[]`, `top1`, `p1`, `top2`, `p2`, `entropy_norm`,
  `energy_score`, an optional `policy_override`, and `expected` with `action` and
  `reason_codes`. `policy_override` may name any top-level policy section
  (`tier_thresholds`, `cross_queue_check`, `oos_guardrail`); each named section replaces that
  entire section of the base policy (no deep merge), so an overridden section must be complete.

Signals and boundary rules (mirrored by the backend router and the frontend `policyMath`):

- `margin = p1 - p2`
- `oos_flagged = (oos_guardrail.enabled and energy_score > energy_threshold)` — strict `>`
- `cross_queue_conflict = (cross_queue_check.enabled and queue(top1) != queue(top2) and margin <= max_margin_for_dual_intent_flag)`
- Floors use `>=`: `p1 >= auto_min_p1`, `margin >= auto_min_margin`, `p1 >= assist_min_p1`.
- Caps use `<=`: `entropy_norm <= auto_max_entropy`, conflict `margin <= max_margin_for_dual_intent_flag`.
- Boundary cases use exact binary fractions (for example `0.75`, `0.125`, `0.875`) for
  margin equality so Python and TypeScript agree without floating-point drift.

The same fixture must pass in Python (`pytest`) and TypeScript (`vitest`) tests.

## How lanes consume contracts

- **Backend:** loads the contract JSON files at startup and validates them (label/queue
  consistency, schema shapes, policy bounds) before serving; `backend/app/` never imports
  `modal` or `torch`.
- **ML:** emits policies, manifests, and reports that validate against
  `contracts/schemas/*.schema.json` before upload.
- **Frontend:** a prebuild script syncs `contracts/*.json` into `frontend/public/contracts/`;
  the app fetches them at runtime and never static-imports from `contracts/` outside the
  frontend root.
- **PR review / CI:** runs `python scripts/check_contracts.py` on every pull request and
  before artifact upload.

## Validation

Run from the repository root:

```sh
python scripts/check_contracts.py
make contracts-check
```

`scripts/check_contracts.py` is stdlib-only Python and validates: 77/77/77 label, label-index,
and queue mapping equality with index round-trip; 8 queues with valid risk tiers; JSON Schema
validation of contract documents, mocks, and report samples; precedence fixture reason-code
coverage; OpenAPI paths and fields; and canonical naming.

## Change control

`contracts/` is **frozen at v1.2.0**. Any change requires team agreement, a `contract_version`
bump (and `schema_version` / report schema versions as applicable), updated schemas, mocks,
and [CHANGELOG.md](CHANGELOG.md), and a `contract-change` pull request. No breaking change
lands without a version bump. Never normalize the exact label strings (case or punctuation).
Mocks remain illustrative unless explicitly replaced by measured artifacts.
