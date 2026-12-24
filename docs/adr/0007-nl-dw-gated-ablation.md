# ADR-0007: NL-DW as a gated exploratory ablation (renamed from "Option B")

**Status:** accepted (2026-12-24)

## Context
The plan called noisy-label soft-downweighting "Option B", colliding with "Option B" expected-cost
threshold optimization. Suspected label noise exists in BANKING77 (e.g., confusing pin/card
phrasing), but automatically downweighting high-loss rows risks suppressing genuine hard or
tail-class examples.

## Decision
Rename the two mechanisms: **NL-DW** = noisy-label downweighting; **CM-TO** = cost-matrix threshold
optimization. Run NL-DW as a **gated, human-inspected exploratory experiment**: rank `train_fit`
rows by clean OOF loss, normalize per class, inspect the top 1–3%, soft-downweight only genuine
suspected mislabels by 0.3–0.5 (never delete), run an identical control, evaluate on `val` (OOF
delta reported as exploratory), guard tail-class/HIGH-tier recall. Ship only if clearly positive;
"audited, no downweighting" is an acceptable outcome. Record audit in `noisy_train_audit.json`.

## Alternatives considered
- Mandatory final recipe change — risk of harming tail classes for uncertain gain; rejected.
- Fully automatic top-2% downweight — no human sanity check; rejected.
- Skip entirely — loses an honest ablation; rejected (cheap once OOF exists).

## Consequences
- No "Option B" strings in contracts, docs, or UI.
- Neutral/negative result is reported honestly and costs little time.
- Human inspection adds a small manual step and must be documented with counts and examples.
