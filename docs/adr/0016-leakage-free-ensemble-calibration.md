# ADR-0016: Leakage-free ensemble calibration

**Status:** proposed (2026-12-24)

**Partially supersedes:** ADR-0004 (ensemble calibration method)

## Context

ADR-0004 proposes calibrating a five-fold model soup using the
other four fold checkpoints to predict each held-out fold.

Under ordinary five-fold cross-validation, the other four
checkpoints generally trained on the target fold's examples.

Averaging these checkpoints therefore produces predictions
that cannot be treated as genuinely out-of-fold for that fold.

This can bias temperature fitting, energy thresholds, routing
thresholds and reported calibration quality.

## Decision

Retain the existing validation comparison between the best
single fold, uniform soup and greedy soup.

Retain the existing statistical selection rule. Prefer the
single model unless a soup demonstrates a statistically
supported improvement without calibration regression.

For ensemble calibration, every prediction used for fitting
must originate from contributing models that excluded the
corresponding example from training and model construction.

Use nested cross-fitting when ensemble deployment is justified
and compute resources permit:

- Partition train_fit into outer folds.
- Exclude the complete outer held-out fold.
- Train and construct the candidate ensemble using only the
  remaining outer-training rows.
- Perform any ensemble member selection without using the
  outer held-out fold.
- Generate predictions for the excluded outer fold.
- Combine disjoint outer-fold predictions for calibration.
- Record training and prediction ID hashes for verification.

If leakage-free ensemble calibration cannot be completed within
the approved compute and delivery budget, retain the eligible
single-model deployment path and disclose the limitation.

Never fit calibration parameters or routing thresholds on val,
official test data or event-day inputs.

## Alternatives considered

- Existing four-of-five checkpoint averaging — rejected because
  contributing checkpoints may have trained on calibration rows.
- Calibrating a soup directly on validation data — violates
  the locked selection-only validation protocol.
- Introducing an additional calibration split — reduces training
  data and requires separate split-protocol approval.
- Deploying an unverified ensemble — incompatible with the
  project's confidence reliability requirements.

## Consequences

- Ensemble calibration may require additional training runs.
- The single-model path remains available within the delivery budget.
- Calibration and routing thresholds retain training-data
  separation guarantees.
- Automated tests must verify that calibration row IDs are
  disjoint from every contributing training manifest.
- ADR-0004's model comparison and statistical tie rule remain
  unchanged.
- The evaluation protocol, decision log and affected issue
  acceptance criteria must reflect the approved method.