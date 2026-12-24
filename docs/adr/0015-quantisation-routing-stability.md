# ADR-0015: Quantisation routing stability and runtime-specific calibration

**Status:** proposed (2026-12-24)

**Extends:** ADR-0008, ADR-0005, ADR-0006

## Context

The existing INT8 parity gate verifies Macro-F1 and calibration
quality against FP32. Aggregate metrics can conceal individual
routing changes caused by quantisation, particularly near decision
thresholds and for HIGH-risk support requests.

An FP32 prediction requiring human escalation may become an
automatic route after quantisation even when aggregate quality
remains within the existing parity limits.

The Evidence & Scale view also requires traceable evidence of
the operational impact of model optimisation.

## Decision

Preserve the existing FP32/INT8 parity gate and add routing
stability diagnostics for both baseline and tuned models.

- Inspect the exported ONNX graph and verify that pre_classifier
  and classifier operations remain FP32 after quantisation.
- Compare FP32 and INT8 on identical validation IDs using the
  same temperature and routing policy.
- Retain the existing Macro-F1 drop limit of 0.005 and ECE
  increase limit of 0.015.
- If INT8 passes, refit or verify temperature, raw-logit energy
  threshold and routing thresholds using genuinely out-of-fold
  INT8 predictions from train_fit.
- Preserve FP32 fallback when parity or runtime-specific
  calibration cannot be verified.

Report two distinct comparisons:

- fixed_policy: identical temperature and routing policy to
  isolate quantisation effects.
- runtime_calibrated: corresponding runtime-specific calibration
  and routing policies to measure final operational behaviour.

Record matched example counts, split identity, intent flips,
queue flips, routing-action flips, HIGH-risk action flips,
escalation-to-auto-route transitions, correct-to-incorrect and
incorrect-to-correct intent changes, mean and p95 absolute
confidence drift, review counts and action transition matrices.

Use ground-truth queue tiers for HIGH-risk evaluation slices.
Retain predicted top-1 queue tiers for runtime threshold selection.

Report explicit denominators. Undefined rates remain null.
Unavailable comparisons remain explicitly unmeasured.

Expose the approved diagnostics through an optional versioned
quantisation_stability block in eval_summary.json.
Keep active_model.json authoritative for runtime selection
and parity-gate results.

Routing diagnostics do not introduce an additional release
threshold unless separately approved.

## Alternatives considered

- Aggregate Macro-F1 and ECE alone — insufficient visibility
  into individual routing changes.
- Always deploy FP32 — avoids quantisation drift but forfeits
  potential CPU and memory improvements.
- Reuse FP32 calibration without verification — may produce
  unreliable confidence and routing thresholds after compression.
- Introduce a separate report endpoint — unnecessary additional
  integration and maintenance overhead.

## Consequences

- Additional validation inference and INT8 OOF processing.
- Reproducible evidence connecting model optimisation to
  customer-support decisions.
- Evidence & Scale can display routing stability alongside
  inference performance.
- Contract-visible additions require team approval, a contract
  version bump, updated schemas, mocks, changelog and checks.
- No changes to the baseline recipe, intent taxonomy, routing
  precedence, sealed-test protocol or event-day restrictions.