# ADR-0004: Single-model tie rule and LOFO-soup calibration

**Status:** accepted (2026-12-24)

## Context
A weight average of five fold checkpoints (model soup) can improve accuracy slightly, but it has
no natural out-of-fold logits; calibrating a soup using fold OOF logits mismatches the shipped
model. Greedy soup selection on a ~1,000-row validation split can also overfit noise.

## Decision
Train all five folds. Benchmark **best single fold**, **Uniform Soup**, and **Greedy Soup** on
`val`. Ship the **single fold** unless a soup beats it by a paired-bootstrap-significant margin
and does not worsen ECE. If a soup ships, fit temperature, energy quantile, and thresholds on
**leave-one-fold-out (LOFO) soup OOF logits** (for each fold, the soup of the other four folds
predicts its held-out rows), disclose the 4-of-5 approximation, and report transport on `val`.

## Alternatives considered
- Always ship the best val scorer — higher overfit risk and calibration mismatch.
- Always ship a uniform soup — simple artifact, but often within noise and can hurt calibration.
- Skip soup entirely — less evidence; rejected because benchmarking is cheap once folds exist.

## Consequences
- All three candidates are reported even if the single model ships.
- Soup shipping adds five forward passes for LOFO calibration; compute is small.
- Tie rule is pre-registered before looking at test; results are reported regardless.
