# ADR-0005: Three-gate cost-optimized router with Bayes diagnostic

**Status:** accepted (2026-12-24)

## Context
The router must be explainable to support staff (reason codes, sliders, plain-English rationale)
while being grounded in the business cost of mistakes. Default illustrative thresholds in early
drafts were not optimized, and a pure Bayes-expected-cost rule is harder to explain and depends
on calibrated class probabilities across all 77 intents.

## Decision
Ship an explainable **three-gate** decision policy — `(p1 >= auto_min_p1, margin >=
auto_min_margin, H_norm <= auto_max_entropy)` per risk tier — preceded by the Energy OOS guardrail
and the cross-queue dual-intent check, with `assist_min_p1` as the assist floor. Fit thresholds by
**CM-TO** (cost-matrix threshold optimization) on `train_fit` OOF with nested 5-fold CV,
coordinate-descent grid search, bootstrap stability, and a `δ=0.005` coverage tie-break. Compute a
**Bayes expected-cost-over-queue-posterior diagnostic** as an evaluation reference only, not the
shipped policy. Cost defaults: wrong auto-route 10/3/1 by true-queue tier (HIGH/MEDIUM/LOW),
missed OOS auto-route 8, unnecessary assist 0.5, unnecessary escalate 1.0 (unit = one unnecessary
agent touch), with ±2×/±5× sensitivity. Gate lookup tier = predicted top-1 queue; harm cost tier =
true queue.

## Alternatives considered
- Pure Bayes expected-cost action — theoretically clean, changes contract/UI and depends on
  probabilities for outcomes whose costs default to zero; kept as diagnostic.
- Fixed illustrative thresholds — simpler, but no optimization evidence; rejected.
- Optimize on `val` or test — leaks selection/reporting; rejected.

## Consequences
- Policy remains explainable and slider-driven; reason codes map to gates.
- We must disclose that the 3-gate policy is not Bayes-optimal and that with default zero-cost
  optional cells `AGENT_ASSIST` is never expected-costlier than `HUMAN_ESCALATE`; escalation
  arises from explicit gates.
- Threshold stability and cost sensitivity are part of the required evidence.
