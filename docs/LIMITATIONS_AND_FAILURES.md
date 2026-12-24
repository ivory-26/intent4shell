# Limitations and Failure Analysis

This project is a hackathon prototype. Honest limits and failure evidence are part of the
deliverable, not fine print. Numbers referenced below are populated from `eval_summary.json`,
`error_taxonomy.json`, and `k6_summary.json` after training.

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
- "INT8 is lossless." → Only report the measured parity delta and gate outcome.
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
