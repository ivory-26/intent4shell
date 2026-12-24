# ADR-0006: OOF-quantile Energy OOS guardrail and synthetic probe bake-off

**Status:** accepted (2026-12-24)

## Context
Closed-set classifiers force an out-of-scope message into one of 77 intents. Energy Score computed
over logits can flag such messages, but its threshold is undefined without OOS data, and synthetic
stress data must not be presented as field evidence.

## Decision
Set the Energy threshold to the **95th percentile of OOF Energy** on `train_fit` (raw logits,
T=1), with a sweep over 0.90–0.99 to show the ID flag-rate trade-off. Build a **≥200-row synthetic
OOS probe** (handwritten + offline-LLM; far-OOS and near-OOS) with a `source` column, split into
disjoint `probe_calib`/`probe_eval`, and bake off Energy vs MaxLogit vs MSP vs entropy vs margin on
`probe_eval`. Report AUROC, FPR@95%TPR, TPR@1%FPR, OOS recall at the operating threshold, and ID
flag rate, labelled synthetic/directional. OOS probe rows never enter the primary OOF threshold
objective or classifier training. No Mahalanobis comparison is planned.

## Alternatives considered
- Magic threshold (`-5.5`) from early drafts — arbitrary; rejected.
- Fit threshold on the OOS probe — makes the probe calibration data; rejected for the primary.
- External OOS corpus (e.g., CLINC150) — optional eval-only only if license/time permits; not a
  dependency.
- Mahalanobis centroid detector (former stretch SR-4) — dropped to protect core scope.

## Consequences
- In-distribution false-flag rate is controlled by construction; OOS detection evidence is
  honestly directional.
- Near-domain OOS remains a documented weakness; the probe split prevents self-confirmation.
- Flagged messages always route to `HUMAN_ESCALATE` with `HUMAN_ESCALATE_OOS_HIGH_ENERGY`.
