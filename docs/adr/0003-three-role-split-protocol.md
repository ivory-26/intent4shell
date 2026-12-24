# ADR-0003: Three-role split protocol — val, OOF train_fit, sealed test

**Status:** accepted (2026-12-24)

## Context
BANKING77 has 10,003 train and 3,080 test rows, no official validation split. The organiser
requires a validation split derived from the training portion and requires the test portion to
stay separate from training and model selection. Calibration, threshold fitting, and model
selection on the same rows would inflate reported numbers.

## Decision
Create a stratified **90/10 split of BANKING77 train** (seed 42):
- `val` (~1,000) — **selection only**: fold/soup/epoch choice, ONNX INT8 parity gate, preset
  sanity.
- `train_fit` (~9,003) — 5-fold StratifiedKFold (seed 42); **OOF** predictions used only for
  temperature, energy quantile, CM-TO thresholds, error taxonomy/gallery, and NL-DW audit.
- Official **test (3,080) sealed** — scored once after model/policy freeze for headline reporting.

Selection scripts are physically prevented from reading test; CI asserts no test ID appears in any
fit/selection manifest; reports record `val_usage` and `test_eval_count`.

## Alternatives considered
- 85/15 split (more selection power, less training data) — accepted as viable but 90/10 chosen
  for more training data; both are within noise.
- Full-train OOF only with no val — no clean selection split for soup/gate; rejected.

## Consequences
- Headline numbers are leak-free; val remains diagnostic only.
- Soup calibration requires LOFO-OOF (ADR-0004) because soups have no honest OOF logits.
- Threshold optimizer must use nested CV on OOF to avoid in-sample optimism.
