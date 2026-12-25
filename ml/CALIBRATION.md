# Issue #4 Calibration, Policy & Audit Summary

Aggregate metrics and SHA-256 digests only (no raw text, row IDs, or logits).

## Provenance

- Contract version: `1.1.0`
- Source SHA: `0a3c9c77e4f56c7c8a14dde091f063179bbf7a1c`
- Plan SHA-256: `5004fe9fabaececc5fcb9e472f5513a3c6077888f4e5da085367609dc1da7577`
- Split manifest SHA-256: `7b3aaa22421e9d3c03b18e6f8f52bb387103b15b037f5a6e8bf1f487279c3081`
- Official `test` evaluations: `0` (sealed)
- Calibration / threshold fit split: `train_fit` (9,003 rows, 5-fold OOF)
- Soup / fold selection split: `val` (1,000 rows, selection-only)

## Model & Soup Selection (`val`, raw T=1)

| Recipe | Best single acc | Uniform acc | Greedy acc | Statistical winner | Selected (D4/D20) | Reason |
|---|---:|---:|---:|---|---|---|
| baseline (R0) | 0.7080 | 0.6940 | 0.7080 | `best_single` | `best_single` | `no_soup_cleared_paired_ci_and_ece_gates` |
| tuned (R3) | 0.8110 | 0.8000 | 0.8130 | `best_single` | `best_single` | `no_soup_cleared_paired_ci_and_ece_gates` |

## Calibration & Outer-CV Policy Summary (`train_fit` OOF)

| Model | Version | T_oof | Raw NLL | Scaled NLL | Raw ECE-15 | Scaled ECE-15 | Raw q95 energy | Auto cov | Mean cost (primary) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (R0) | `baseline-rung0-fold` | 0.3462 | 2.1273 | 1.0643 | 0.5229 | 0.0150 | -4.1504 | 0.6584 | 0.3000 |
| Tuned (R3) | `tuned-rung3-fold` | 0.4049 | 1.3771 | 0.6809 | 0.4671 | 0.0260 | -4.0665 | 0.8331 | 0.2361 |

## Cost Accounting & Paired Policy Delta

- Cost reduction (baseline - tuned): `0.0638` [95% CI: `0.0473`, `0.0801`] (10000 paired resamples, seed 42)

| Model | Primary total (all reviews) | Counterfactual correct-only total | Diff | True-HIGH wrong autos |
|---|---:|---:|---:|---:|
| Baseline (R0) | 2700.50 | 2089.00 | 611.50 | 37 |
| Tuned (R3) | 2126.00 | 1818.00 | 308.00 | 62 |

## Per-Tier Outer-CV Metrics (Predicted Tier Lookup, True-Tier Harm)

| Model | Tier | Support | Autos | Queue precision | Coverage | Mean cost |
|---|---|---:|---:|---:|---:|---:|
| Baseline (R0) | HIGH | 1826 | 1305 | 0.9034 | 0.7147 | 0.3001 |
| Baseline (R0) | MEDIUM | 3858 | 2201 | 0.9637 | 0.5705 | 0.3337 |
| Baseline (R0) | LOW | 3319 | 2422 | 0.9674 | 0.7297 | 0.2606 |
| Tuned (R3) | HIGH | 1769 | 1577 | 0.9689 | 0.8915 | 0.1704 |
| Tuned (R3) | MEDIUM | 3975 | 3296 | 0.9587 | 0.8292 | 0.2660 |
| Tuned (R3) | LOW | 3259 | 2627 | 0.9699 | 0.8061 | 0.2353 |

## Extended Quantitative Diagnostics

- True-HIGH (`n=1846`): R0 wrong=`37`, R3 wrong=`62`, both=`26`, R3-only new=`36` (R0 prior: auto=`8`, assist=`26`, escalate=`2`), R0-only fixed=`11` (R3 action: auto=`2`, assist=`8`, escalate=`1`).

| Wrong-auto weight | R0 mean cost | R3 mean cost |
|---|---:|---:|
| `wrong_auto_x0.2` | 0.2216 | 0.1370 |
| `wrong_auto_x0.5` | 0.2510 | 0.1742 |
| `wrong_auto_x1` | 0.3000 | 0.2361 |
| `wrong_auto_x2` | 0.3979 | 0.3601 |
| `wrong_auto_x5` | 0.6918 | 0.7320 |

### Component-Wise One-at-a-Time Cost Sensitivity (Primary Total Cost)

| Component | Scope | R0 x0.2 | R0 x0.5 | R0 x1 | R0 x2 | R0 x5 | R3 x0.2 | R3 x0.5 | R3 x1 | R3 x2 | R3 x5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wrong_auto_route.HIGH` | ID OOF | 2404.5 | 2515.5 | 2700.5 | 3070.5 | 4180.5 | 1630.0 | 1816.0 | 2126.0 | 2746.0 | 4606.0 |
| `wrong_auto_route.MEDIUM` | ID OOF | 2383.7 | 2502.5 | 2700.5 | 3096.5 | 4284.5 | 1773.2 | 1905.5 | 2126.0 | 2567.0 | 3890.0 |
| `wrong_auto_route.LOW` | ID OOF | 2607.7 | 2642.5 | 2700.5 | 2816.5 | 3164.5 | 2082.0 | 2098.5 | 2126.0 | 2181.0 | 2346.0 |
| `unnecessary_agent_assist` | ID OOF | 1695.3 | 2072.2 | 2700.5 | 3957.0 | 7726.5 | 1731.6 | 1879.5 | 2126.0 | 2619.0 | 4098.0 |
| `unnecessary_human_escalate` | ID OOF | 2250.9 | 2419.5 | 2700.5 | 3262.5 | 4948.5 | 1712.4 | 1867.5 | 2126.0 | 2643.0 | 4194.0 |

- `missed_oos_auto_route` (OOS-only scope): **`unmeasured_awaiting_probe_eval`** (no OOS rows enter the ID OOF objective).

| Quantile | R0 threshold | R0 ID flag rate | R3 threshold | R3 ID flag rate |
|---|---:|---:|---:|---:|
| `0.90` | -4.1840 | 0.1001 | -4.1430 | 0.1001 |
| `0.92` | -4.1703 | 0.0801 | -4.1191 | 0.0801 |
| `0.95` | -4.1504 | 0.0501 | -4.0665 | 0.0501 |
| `0.97` | -4.1318 | 0.0301 | -4.0194 | 0.0301 |
| `0.99` | -4.0954 | 0.0101 | -3.9336 | 0.0101 |

- Greedy soup member trace: R0 len=`0`, R3 len=`0` (The precomputed selection summaries contain empty greedy_trace arrays. Both original Kaggle soup_trace.json files preserve all five member-selection steps (R0 retained [0]; R3 retained [1, 0]).)

- Wrong-queue auto-routes (`train_fit` OOF, `n=9003`): R0=`285` (true-HIGH=`37`), R3=`264` (true-HIGH=`62`).
- Cost sensitivity at `wrong_auto_x5`: R0 (`0.6918`) has lower mean primary cost than R3 (`0.7320`); true-HIGH wrong auto-routes are R0=`37` and R3=`62`.

## Selected Checkpoint Provenance (Best-Single, D4/D20)

- Baseline (`R0`): fold `0`, `val` raw acc `0.7080`, SHA-256 `5a316e8a956f2366189fb8f403aed15b27d3323f70f2ddf8cf8c6f28234b7e9e`
- Tuned (`R3`, LS `0.05`): fold `1`, `val` raw acc `0.8110`, SHA-256 `a9d758594e0524c30d7d1ce2bd82f881fd75725689fdd8094915b40aeaa4974b`
- Selection confirmation: Confirmed by maintainer (`ivory-26`) for Issue #6 export-verification scope only ([PR #50 comment 8062988278](https://github.com/ivory-26/intent4shell/pull/50#issuecomment-8062988278); standing confirmation [comment 8071545419](https://github.com/ivory-26/intent4shell/pull/50#issuecomment-8071545419)). Not merge, activation, deployment, or release freeze.

## Bayes Expected-Cost Diagnostic (`diagnostic_only=true`)

| Model | Agreement vs Bayes | Bayes AUTO / ASSIST / ESC | Operational AUTO / ASSIST / ESC |
|---|---:|---|---|
| Baseline (R0) | 0.7372 (6637/9003) | `6860` / `2143` / `0` | `5928` / `2513` / `562` |
| Tuned (R3) | 0.8022 (7222/9003) | `7446` / `1557` / `0` | `7500` / `986` / `517` |

- With the recorded Bayes action counts, Bayes selects `0` `HUMAN_ESCALATE` actions; escalations in the operating 3-gate policy come from explicit safety gates.

## HIGH-Risk Target Status & Corrected Nested Policy-CV Diagnostic

- **Frozen operating policy (`R3`):** predicted-HIGH auto precision is `1528/1577` (**96.89%**) at 89.15% pred-HIGH coverage — **below the 99% target** (target not waived; operating policy unchanged).
- **Diagnostic only (corrected nested 5x4 policy-CV, `R3` FP32 `wilson_lb_99`):** `697/699` (**99.71%** observed precision, 39.51% pred-HIGH coverage, Wilson 95% LB `0.9896` — **remains below 99%**; mean cost `0.2692`). Historical Phase 6C leakage-affected diagnostics are excluded; alternative thresholds were **not** adopted.

## NL-DW Human Audit (`noisy_train_audit.json`)

- Status: `audited_no_downweighting`
- Inspected / suspected / downweighted: `91` / `18` / `0`
- Audit report SHA-256: `1ce63558ea0126ef0fff301aed63772aaacdd76f7cd506fcc9d4abe49713efc3`
- Aggregate decisions: `KEEP_HARD=49`, `AMBIGUOUS=24`, `SUSPECT_MISLABEL=18` (targeted top-1% audit: `18/91` = `19.78%` reviewed; `18/9003` = `0.20%` of `train_fit`; not a dataset-wide error rate and not confirmed errors).
- Suspect profile: `16` distinct true intents, `18` unique true-to-predicted pairs (no repeated pair cluster), risk tiers `HIGH=5`, `MEDIUM=4`, `LOW=9`.
- Decision rationale: Maintainer-approved deviation under ADR-0007 ([PR #50 comment 8071545419](https://github.com/ivory-26/intent4shell/pull/50#issuecomment-8071545419)), exercising the `treatment_requires_separate_compute_and_owner_alignment` branch in `ml/configs/issue4_plan.json` (owner alignment granted in writing; no treatment compute allocated). This is NOT the default 'no convincing mislabels' audit-only outcome and is NOT a claim that zero mislabels exist. The 18 suspected cases (0.20% of `train_fit`; no repeated true-to-predicted pair cluster) remain unconfirmed and at full weight to avoid introducing an uncalibrated late recipe change. No treatment experiment was conducted, and no treatment benefit or degradation is claimed.
- Provenance: Classification decisions were provided by the original human reviewer; PII-free rationales were AI-assisted drafts independently reviewed and confirmed by a second human reviewer.
- Treatment experiment: `not_run` (no weights applied; no treatment benefit or degradation claimed).
- Privacy note: `noisy_train_audit.json` remains local/gitignored and is not published as a Release asset without separate privacy review.

## Known Limitations & Unresolved Release Decisions

- NL-DW `audited_no_downweighting` is an explicit maintainer-approved deviation ([PR #50 comment 8071545419](https://github.com/ivory-26/intent4shell/pull/50#issuecomment-8071545419)) — not the default 'no convincing mislabels' outcome and not a claim of zero mislabels.
- R3 operating policy predicted-HIGH precision (`96.89%`) remains below the `99%` target; reporting approach confirmed by maintainer ([PR #50 comment 8071545419](https://github.com/ivory-26/intent4shell/pull/50#issuecomment-8071545419)), target not waived, no alternative thresholds adopted.
- Official BANKING77 `test` split (3,080 rows) and `probe_eval` remain sealed (`test_eval_count = 0`).
- No downweighting treatment experiment was run; no treatment benefit or degradation is claimed.
- Component-wise `missed_oos_auto_route` sensitivity remains `unmeasured_awaiting_probe_eval` until post-freeze OOS scoring.
- The precomputed selection summaries contain empty `greedy_trace: []` arrays; both original Kaggle `soup_trace.json` files preserve all five member-selection steps (R0 retained `[0]`; R3 retained `[1, 0]`).

## Artifact Digests

- `routing_policy.baseline.json`: `08213d8d6ffd8bd890f3000f2123ecb430f68ef9939355ef1cac9d3155f5fd68`
- `routing_policy.tuned.json`: `d55a3fece6bebc85e3c1984fdd64135274d5b57d5ba833b71a52f1e1e9687e5c`
- `noisy_train_audit.json`: `1ce63558ea0126ef0fff301aed63772aaacdd76f7cd506fcc9d4abe49713efc3`
