# Limitations and Failure Analysis

This project is a hackathon prototype. Honest limits and failure evidence are part of the
deliverable, not fine print. Pre-freeze numbers below are populated from the `v1.0-freeze`
Release JSON (`reports/error_taxonomy.json`, `reports/ablation_table.json`,
`models/*/active_model.json`, `policy/routing_policy.*.json`). Test-split numbers come from the
single sealed test pass (`eval_summary.json` in `reports-addendum-test.tar.gz`, `test_eval_count: 1`,
reservation `bd78d8c2...`; tuned Top-1 0.7870, Macro-F1 0.7743, calibrated ECE-15 0.0306,
expected cost 0.2420 units/message). k6 evidence is a preliminary scoped k6 probe (measured; 30 s
stages, `onnx_int8` only, in `reports-addendum-p3.tar.gz` of the `v1.0-freeze` Release); served
ONNX FP32 latency and the full 3-mode run are not measured.

## 1. Known limitations

| Area | Limitation | Mitigation / honesty rule |
|---|---|---|
| Language | Backbone is English, uncased; non-English or mixed-language messages are unreliable | Document; upstream language gate would be needed in production; report as failure family |
| Scope | Closed set of 77 BANKING77 intents; does not model general fintech requests | Energy guardrail flags many OOS inputs, but near-domain OOS is hard; disclose |
| OOS evidence | OOS probe is synthetic/handwritten + offline-LLM generated, not field data | Label synthetic/directional; split probe_calib/eval; never quote as field accuracy |
| Baseline | No organiser baseline exists; baseline is our own vanilla fine-tune | Report recipe + training evidence; do not claim our baseline represents organizer expectations |
| Test balance | BANKING77 test has 40/class (balanced); train is imbalanced (35–187/class) | Report train-derived val vs test clearly; per-class/per-tier metrics |
| Validation size | `val` ≈1,000 rows: selection noise roughly ±1–2pp | Use paired bootstrap, prefer simpler model on ties, avoid chasing <0.3pp |
| Calibration | Temperature fitted on OOF fold models; soup requires LOFO approximation (4-of-5) | Report transport check on val/test; disclose discrepancy |
| Thresholds | 3-gate policy is not Bayes-optimal; default zero-cost cells mean assist never costs more than escalate in primary accounting | Disclose; show Bayes diagnostic + cost sensitivity ±2×/±5× |
| Label noise | Suspected mislabels in BANKING77; NL-DW is gated/exploratory and may not help | Never delete rows; report neutral results honestly |
| Stress slices | Synthetic stress slices are small and not representative of real traffic | Label synthetic; no significance claims on tiny slices |
| Baseline overconfidence | Not assumed; our vanilla baseline may be reasonably calibrated | Only claim after measuring raw vs calibrated ECE |
| Serving | CPU ONNX single process; in-memory policy overlay; rate-limit state resets on restart; no auth | Public demo only; caps + rate limits; do not expose real customer data |
| Storage | SQLite single writer; Modal RW Volume requires `max_containers=1`; no raw text stored | Document Postgres swap path; backup/restore drill; stateless mode for benchmarks |
| Scale | k6 measured on a laptop/container; no cloud SLA; Modal default cap ~200 req/s/function | Label measured vs projected; capacity model uses measured RPS |
| Frontend | Demo-quality SPA; no auth; Vercel-only static hosting; build-time `VITE_*` env | Rebuild on API URL change; local Compose primary stage |
| Not run | LGTM+Alloy observability, SupCon Rung 5, Mahalanobis OOS, live ticket simulator, micro-batching by default | Mark `not_run` / default-off in reports; do not imply results |

## 2. Failure taxonomy (`error_taxonomy.json`)

Computed from **OOF `train_fit` errors only** (never cherry-picked test examples). Primary
failure families (attribution precedence top to bottom):

1. **Out-of-scope misroute** — OOS-like text not flagged by energy and assigned a supported intent.
2. **Cross-queue semantic confusion** — Top-1 queue differs from the true intent's queue and both
   intents are plausible paraphrases or near-duplicates.
3. **Informal language / typo failure** — heavy typos, slang, abbreviations, missing punctuation
   that shift the prediction.
4. **Short / underspecified input** — too little context to identify one intent.
5. **Entity or polarity mismatch** — wrong card/transfer/merchant entity, negation, or amount logic.
6. **Ambiguous or noisy ground truth** — labels that look mismatched (e.g., pin vs physical-card
   phrasing); audited, not silently "fixed".
7. **Long / truncated input** — rare; follows max_length 128 (max observed token length 98).
8. **Other** — residual cases, listed explicitly.

Each record links to `sample_id`, `text_sha256` (and an optional `text_preview` ≤120 chars where
public-data policy allows), true intent/queue/tier, predicted intent/queue/tier, action, p1,
margin, entropy, energy, OOS flag, conflict flag, failure family, and plain-English note.
`confusable_pairs[]` ranks pairs by cross-queue HIGH count and OOF count; slices report
short/long/typo/dual-intent/OOS/rare/HIGH metrics. `decision_impact` summarizes whether each
family caused wrong auto-route, unnecessary assist, or unnecessary escalation.

### Measured pre-freeze results (`reports/error_taxonomy.json`, `train_fit` OOF, measured)

Split `train_fit` OOF: n=9,003 rows, 5-fold, seed 42, 1,831 errors; the policy sha256 in
`decision_impact.note` matches `policy/routing_policy.tuned.json`. The emitted `family_counts`
has six families; `out_of_scope_misroute` and `long_truncated_input` have no records in this OOF
taxonomy. Family counts and decision impact (rows are error records):

| Failure family | n | wrong auto-route | unnecessary agent assist | unnecessary human escalate |
|---|---:|---:|---:|---:|
| `other` | 882 | 0 | 297 | 43 |
| `cross_queue_semantic_confusion` | 576 | 240 | 0 | 0 |
| `entity_or_polarity_mismatch` | 209 | 5 | 46 | 4 |
| `short_underspecified_input` | 137 | 17 | 22 | 4 |
| `informal_language_typo_failure` | 23 | 2 | 4 | 1 |
| `ambiguous_or_noisy_ground_truth` | 4 | 0 | 1 | 0 |

**Slices (`slices`, measured):**

| Slice | n | Top-1 accuracy | Macro-F1 | Errors | Notes |
|---|---:|---:|---:|---:|---|
| `all_train_fit_oof` | 9,003 | 0.7966 | 0.7748 | 1,831 | All clean `train_fit` OOF rows |
| `high_risk_true_tier` | 1,846 | 0.7925 | 0.8096 | 383 | Ground-truth HIGH-risk queue intents |
| `rare_classes_lt50` | 68 | 0.3676 | 0.4464 | 43 | Intents with <50 `train_fit` rows |
| `short_le_5_tokens` | 610 | 0.7754 | 0.6804 | 137 | Whitespace word count ≤5 |
| `long_gt_p95_tokens` | 446 | 0.6861 | 0.6705 | 140 | Word count > p95 (not proof of truncation) |
| `typo_slang_cue` | 68 | 0.6029 | 0.6160 | 27 | Surface informal/slang cue |
| `dual_intent_cross_queue` | 197 | 0.3046 | 0.2381 | 137 | Predicted top-1/top-2 in different queues within margin cap |
| `near_oos_probe_companion` | 0 | — | — | 0 | Synthetic, eval-only; never OOF (`synthetic: true`) |

**Most confusable cross-queue pairs (`confusable_pairs`, top 5 by `cross_queue_high_count`):**
`lost_or_stolen_card` ↔ `card_arrival` 31 OOF occurrences; `card_payment_not_recognised` ↔
`transaction_charged_twice` 12; `cash_withdrawal_not_recognised` ↔ `declined_cash_withdrawal` 12;
`pin_blocked` ↔ `get_physical_card` 10; `cash_withdrawal_not_recognised` ↔
`pending_cash_withdrawal` 8 (all 50 pairs are in the report).

**Failure gallery:** 14 entries across six families (2–3 per family), each a `train_fit` OOF
`sample_id` with reason text; confident wrong auto-routes and a near-duplicate pair
(`[75ab9b66337d]`) are included. No test-split rows are used.

## 3. Failure gallery rules

- **Exactly ≥10 selected OOF examples** in the UI/docs, spanning at least five families, each
  with its signals and what the router did; include at least one **confident wrong auto-route**,
  one **near-duplicate pair**, one **short/underspecified** text, and one **near-OOS** miss.
- Never select examples from the sealed test split for the gallery; test errors are reported in
  aggregate only.
- The gallery must be reproducible from `error_taxonomy.json` row IDs.
- In a live demo, if a judge's fresh message fails, name the likely failure family honestly and
  point to the gallery; never argue with the model or hide the output.

## 4. Claims we will not make

- "Synthetic stress CSV proves real-world robustness." → It is a directional robustness probe.
- "Baseline is overconfident." → Only if measured; phrase as "we measured raw vs calibrated ECE".
  Pre-freeze diagnostics (measured): on `val` (n=1,000) the ablation ladder ECE-15 (no policy
  temperature applied) is 0.5248 (Rung 0) vs 0.3810 (Rung 3) (`reports/ablation_table.json`),
  while the selected-fold `val` candidates with the OOF-fitted policy temperature report ECE-15
  0.0422 (baseline) vs 0.0517 (tuned) (`models/*/active_model.json`). On the sealed test
  (n=3,080): tuned ECE-15 raw 0.4599 → calibrated 0.0306; baseline raw 0.4953 → calibrated 0.0391.
  The calibration target passes (calibrated ECE < 0.5 × raw ECE), but the paired calibrated-ECE
  delta vs baseline is −0.0085 (95% CI −0.0240 to 0.0061) and includes 0, so no calibration
  superiority over baseline is claimed.
- "INT8 is lossless." → Only report the measured parity delta and gate outcome. Measured
  pre-freeze on `val` (n=1,000; ΔMacro-F1 = FP32 − INT8, ΔECE = INT8 − FP32): both gates passed
  (baseline ΔMacro-F1 −0.0035, ΔECE +0.0065; tuned ΔMacro-F1 +0.0037, ΔECE −0.0051;
  `models/*/active_model.json`), but `selected_runtime` is `onnx_fp32` for both models — INT8 is
  not served ([Issue #6 decision](https://github.com/ivory-26/intent4shell/issues/6#issuecomment-8073272034)).
- "The thresholds are optimal." → They are cost-optimized under stated assumptions on OOF, with
  stability and sensitivity evidence.
- "Saves $X." → Report cost units and wrong-auto-route counts; no dollar conversion without
  validated unit costs.
- "Scales to 500k/day" without measurement → Show the formulas with measured inputs and label
  projections.
- Any significance claim whose bootstrap CI includes zero or McNemar is non-significant.

## 5. What we would do with more time

Human-rated fresh-message and OOS evaluation set; real operations cost weights and handle times;
per-queue calibration / threshold ownership; Postgres feedback + active-learning review queue;
retraining cadence and drift monitoring; Householder/embedding-level robustness experiments;
soup with true nested selection; query-level confidence on ambiguous dual-intent inputs.
