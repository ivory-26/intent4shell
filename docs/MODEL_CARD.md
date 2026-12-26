# Model Card — IntentFit Support Router (DistilBERT / BANKING77)

Status: **protocol locked 2026-12-24; artifacts frozen in `v1.0-freeze` (tag commit
`f7dcaf94017660fff54b3f20b3d004b767f5a805`, 2026-12-26)**. Pre-freeze measured diagnostics on
`val` and `train_fit` OOF are filled from the `v1.0-freeze` Release JSON (`reports/*.json`,
`models/*/active_model.json`, `policy/routing_policy.*.json`). The sealed test split was scored
**once** after freeze (`test_eval_count: 1`, reservation `bd78d8c2...`) and is published in
`reports-addendum-test.tar.gz` on the same Release (`reports/eval_summary.json`, plus probe
reports).

## 1. Model details

| Field | Value |
|---|---|
| Model family | `DistilBertForSequenceClassification` (77-class classification head) |
| Base checkpoint | `distilbert/distilbert-base-uncased` (public pretrained; revision recorded in manifest) |
| Parameters | 67,012,685 (67.0M; `reports/training_log.json`, measured) |
| Tokenizer | Pretrained `distilbert-base-uncased` tokenizer; `max_length=128`, dynamic padding; uncased |
| Shipped artifact | Single ONNX model per variant (`baseline`, `tuned`). `selected_runtime` is `onnx_fp32` for both (`models/*/active_model.json`, measured); INT8 candidates are present and `parity_gate.passed: true` on `val`, but INT8 is not served per the [Issue #6 maintainer decision](https://github.com/ivory-26/intent4shell/issues/6#issuecomment-8073272034). |
| Training data | `PolyAI/banking77` (public, CC-BY-4.0), training portion only |
| Model version | `baseline-rung0-fold` (rung 0) and `tuned-rung3-fold` (rung 3) (`models/*/active_model.json`, measured) |
| Training rung/config | Baseline Rung 0 (`ml/configs/rung0_vanilla.yaml`); tuned Rung 3 (`ml/configs/rung3_classweight.yaml`: LLRD 0.90, head LR 3e-5, cosine 10% warmup, label smoothing 0.05, R-Drop α=0.5, inverse-sqrt class weights; `reports/ablation_table.json`, measured). Rung 4 augmentation measured on `val` but not selected; Rung 5 SupCon `not_run`. |
| Git SHA / manifest | `artifacts/MANIFEST.sha256` (Release asset sha256 `aa49a76d69528b3034f0026403a75a6bc92014dca0e284e056defa6f51c55840`); `git_sha` recorded in every report (`active_model.json` preserves training git sha `0a3c9c77…`) |
| License | Our code MIT; base model Apache-2.0; dataset CC-BY-4.0 (see [`NOTICE.md`](../NOTICE.md)) |

No organizer-supplied checkpoint, splits, or baseline scores exist. Both variants are trained
by us from the pretrained base.

## 2. Intended use

**Primary use:** route fintech support messages (English, BANKING77 scope) to one of eight
support queues, surface calibrated top-1 confidence and a review recommendation
(`AUTO_ROUTE` / `AGENT_ASSIST` / `HUMAN_ESCALATE`), and show Top-3 alternatives and reason codes
to support agents. Evaluators inspect fine-tuning evidence, failure behaviour, and scale.

**Users:** support operations leads tuning cost/threshold policy; tier-1/specialist agents
reviewing suggested intent or escalations; evaluators/judges running fresh messages through the
prototype.

**Out of scope / not intended:** production deployment without human oversight; languages other
than English; intents outside BANKING77 (only guardrail-flagged, see limitations); any decision
about credit, fraud adjudication, or financial advice; runtime LLM use; replacing the
DistilBERT backbone or ensembling other model families.

## 3. Factors and robustness

Relevant variation: informal phrasing, typos/slang, short or long messages, dual-intent
messages (cross-queue), near-domain out-of-scope requests, imbalanced class frequency
(train 35–187; test 40/class), and confidence calibration under distribution shift. Training
uses a permitted train-only noise-augmentation rung (documented); evaluation reports separate
slices for typo/slang, dual-intent, OOS probes, short/long, rare classes, and HIGH-risk tier.

## 4. Training data and preprocessing

- **Dataset:** BANKING77 — 10,003 train / 3,080 test, 77 intents; exact HF label order; quirky
  labels preserved (`Refund_not_showing_up`, `reverted_card_payment?`).
- **Splits (`contracts/splits.json`):** stratified 90/10 from train, seed 42; tracked contract
  holds the recipe + expected SHA-256 hashes (IDs null), and the complete manifest is
  regenerated deterministically at gitignored `artifacts/splits.json`, verified fail-fast
  against those hashes (ADR-0018) → `val` ≈1,000
  (selection only) and `train_fit` ≈9,003 (5-fold StratifiedKFold, seed 42 → OOF for calibration,
  thresholds, error gallery, NL-DW). **Official test (3,080) is sealed** and scored once after
  freeze; it is not used for any selection, augmentation, calibration, or threshold.
- **Preprocessing:** raw message string, whitespace strip only; tokenizer truncation at
  `max_length=128` (documented rationale: token p99 = 53, max = 98 on train); dynamic padding to
  longest sequence in batch. No stopword removal, stemming, or external features.
- **Augmentation (Rung 4 only, training folds only):** 10–15% of training rows per fold;
  keyboard-neighbor typos, contractions/expansions, dropped punctuation; labels unchanged;
  deterministic seed; ≥10 before/after examples and counts in `augmentation_report.json`.
  Pre-freeze measured (`reports/augmentation_report.json`, `train_fit`, `applied_to:
  train_fold_only`, never on `val`/`test`/`oos`): epoch-1 counts 1,080 of 9,003 rows augmented
  (realized rate 0.11996 vs target 0.12; range 0.10–0.15) — typo/keyboard-neighbor 380,
  contraction/expansion 129, dropped punctuation 571; 12 before/after examples, all
  `label_changed: false`.
- **Synthetic stress/OOS probes** are evaluation-only and never training data.

## 5. Training procedure

- **Baseline (Rung 0 vanilla):** AdamW lr 2e-5, weight decay 0.01, linear schedule no warmup,
  3 epochs, batch 32, `max_length=128`, seed 42; no LLRD/LS/R-Drop/class weights/aug.
- **Rungs 1–4:** + LLRD (0.90 decay, head LR 2e-5–3e-5) + cosine 8–10% warmup + label smoothing
  0.05 → + R-Drop α∈{0.5,1.0} → + class weighting `1/sqrt(count)` or light focal → + noise aug.
  Each rung starts from pretrained base. Rung 5 SupCon **not run**.
- **Compute (`reports/training_log.json`, train_fit→val, measured):** 7 full-train-fit runs ×
  3 epochs on the recorded Tesla T4 (Rung 0, three Rung 1 LS-sensitivity controls, Rungs 2–4),
  wall time 103.3 s (Rung 0) to 129.7 s (Rung 4) per run, best epoch 3 for every run; configs,
  seeds, per-epoch losses, and parameter counts recorded.
- **Selection:** best single fold / uniform soup / greedy soup benchmarked on `val`; ship single
  unless a soup wins by paired-bootstrap-significant margin without ECE regression; LOFO-soup
  OOF calibration if a soup ships. Measured pre-freeze: the full-train-fit `val` ladder selected
  Rung 3 (`rung3_classweight`, rule `macro_f1_and_high_risk_queue_recall`,
  `reports/ablation_table.json`); the served candidates are the single folds
  `baseline-rung0-fold` and `tuned-rung3-fold` (`models/*/active_model.json`). Soup selection was
  not needed: the single folds are the shipped candidates; there is no post-freeze soup refit. The
  single sealed test pass results are in §6 (`eval_summary.json`).

## 6. Evaluation and results (single sealed test pass, measured; val/OOF diagnostics)

Headline evaluation on the sealed BANKING77 test split (n=3,080), one pass after freeze
(`reports-addendum-test.tar.gz`, `eval_summary.json` sha256 `5b476cf5...`, `test_eval_count: 1`,
reservation `bd78d8c2...`, ONNX FP32); `val` and OOF shown only as labelled diagnostics. See
[EVALUATION.md](EVALUATION.md) for definitions.

| Metric (test split) | Rung 0 baseline (raw softmax) | Tuned (calibrated) | Delta (paired 95% CI) |
|---|---|---|---|
| Top-1 accuracy | 0.6542 | 0.7870 | +0.1328 [0.1192, 0.1461] |
| Top-3 accuracy | 0.8513 | 0.9370 | not reported |
| Macro-F1 | 0.5999 | 0.7743 | +0.1744 [0.1618, 0.1869] |
| Weighted-F1 | 0.5999 | 0.7743 | not reported |
| ECE 15-bin (raw / calibrated) | 0.4953 / 0.0391 | 0.4599 / 0.0306 | calibrated −0.0085 [−0.0240, 0.0061] (includes 0) |
| NLL / Brier | 1.2047 / 0.4631 | 0.7028 / 0.2940 | not reported |
| Auto-route precision @ coverage | 0.9221 / 0.9071 / 0.8903 at 70/80/90% | 0.9666 / 0.9598 / 0.9452 at 70/80/90% | +0.0445 / +0.0528 / +0.0548 (CIs exclude 0) |
| Expected cost (units/msg) | 0.2998 [0.2763, 0.3248] | 0.2420 [0.2114, 0.2750] | −0.0578 [−0.0815, −0.0323] |
| HIGH-tier auto-route precision | 0.8953 @ coverage 0.7679 | 0.9688 @ coverage 0.8729 | target 0.99 missed (FAIL) |
| INT8 vs FP32 parity (selection split) | FP32 served; `val` (n=1,000): Macro-F1 0.6212, ECE-15 0.0422, Top-1 0.708. INT8 gate passed: ΔMacro-F1 −0.0035, ΔECE +0.0065 | FP32 served; `val` (n=1,000): Macro-F1 0.7846, ECE-15 0.0517, Top-1 0.811. INT8 gate passed: ΔMacro-F1 +0.0037, ΔECE −0.0051 | Both `parity_gate.passed: true` on `val`; `selected_runtime: onnx_fp32` for both (INT8 not served) — `models/*/active_model.json`, measured |
| OOS probe AUROC / FPR@95%TPR (tuned energy, synthetic `probe_eval` n=110) | 0.9480 / 0.1708 | 0.9883 / 0.0367 | synthetic, directional; not field evidence |

McNemar exact two-sided on top-1 correctness: `p_value` 0.0 as written in the report,
`significant: true`. Pre-registered target pass/fail from `eval_summary.pre_registered_targets`
(test-split targets): calibration, expected cost, Macro-F1, INT8 parity and OOS **pass**;
HIGH-tier safety **fail** (precision 0.9688 at coverage 0.8729, below the 0.99 target). Latency is
not in `eval_summary.pre_registered_targets`; it is not evaluated as specified (see k6 note below).
Reliability and risk–coverage charts are in [`docs/assets/charts/`](assets/charts/); AURC tuned
0.0599 vs baseline 0.1390 (`risk_coverage`). OOS numbers are synthetic and directional, never field
accuracy. k6 serving evidence is a preliminary scoped k6
probe (measured; 30 s stages, `onnx_int8` only, in `reports-addendum-p3.tar.gz` of the
`v1.0-freeze` Release); served ONNX FP32 latency and the full 3-mode run are not measured
(Issue #66 is closed with these scope limits; not the full 3-mode 30/60/60 run originally
planned). Environment-specific probe results (`k6_summary.json`, `git_sha` f7dcaf9, local Docker
Compose on an i5-1335U laptop): p95 60.38 ms at 1x (1,841 HTTP 200), p95 403.18 ms at 10x
(2,406 HTTP 200); at 50x `error_rate` 0.931 (6,789 × 503 of 7,292) is load shedding at
`MAX_IN_FLIGHT_REQUESTS` 32, not inference latency. Modal sanity (`modal_sanity_summary.json`,
same addendum, deployed Modal app): 479/479 HTTP 200 at 8 req/s for 60 s, p95 748 ms end-to-end
from India to us-east (includes network); cold start unmeasured.

### 6.1 Pre-freeze measured diagnostics (`val` and `train_fit` OOF)

Selection-only `val` (n=1,000; 10% stratified split of BANKING77 train, seed 42) and `train_fit`
5-fold OOF (n=9,003; seed 42) from the `v1.0-freeze` Release JSON. These are diagnostics, not
headline test results.

**Ablation ladder on `val` (full-train-fit ladder; `reports/ablation_table.json`, measured):**

| Rung | Name | Additions (cumulative) | Top-1 | Top-3 | Macro-F1 | Weighted-F1 | ECE-15 | NLL | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 0 | `rung0_vanilla` | — | 0.779 | 0.919 | 0.7193 | 0.7556 | 0.5248 | 1.6702 | measured |
| 1 | `rung1_llrd_ls` | LLRD 0.90, head LR 3e-5, cosine 10% warmup, LS 0.05 | 0.822 | 0.946 | 0.7754 | 0.8064 | 0.3919 | 1.1188 | measured |
| 2 | `rung2_rdrop` | + R-Drop α=0.5 | 0.844 | 0.954 | 0.8149 | 0.8354 | 0.3545 | 0.9721 | measured |
| 3 | `rung3_classweight` | + inverse-sqrt class weights | 0.855 | 0.954 | 0.8399 | 0.8487 | 0.3810 | 0.9775 | measured (selected) |
| 4 | `rung4_aug` | + 12% train-fold noise augmentation | 0.849 | 0.950 | 0.8314 | 0.8416 | 0.3816 | 0.9900 | measured |
| 5 | `rung5_supcon` | SupCon | — | — | — | — | — | — | `not_run` (ADR-0013) |

Full-train-fit ladder rows are distinct from the selected-fold serving candidates below
(`ablation_table.json` notes; winner `selected_rung: 3`, rule `macro_f1_and_high_risk_queue_recall`).

**Selected-fold serving candidates on `val` (`models/*/active_model.json`, measured):**

| Variant | `model_version` | FP32 Top-1 | FP32 Macro-F1 | FP32 ECE-15 | INT8 Top-1 | INT8 Macro-F1 | INT8 ECE-15 | Parity gate (`val`) | `selected_runtime` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| baseline | `baseline-rung0-fold` | 0.708 | 0.6212 | 0.0422 | 0.711 | 0.6247 | 0.0487 | passed: ΔMacro-F1 −0.0035, ΔECE +0.0065 | `onnx_fp32` |
| tuned | `tuned-rung3-fold` | 0.811 | 0.7846 | 0.0517 | 0.807 | 0.7810 | 0.0467 | passed: ΔMacro-F1 +0.0037, ΔECE −0.0051 | `onnx_fp32` |

ΔMacro-F1 = FP32 − INT8 and ΔECE = INT8 − FP32, as recorded in `parity_gate`; gate thresholds
are ΔMacro-F1 ≤ 0.005 and ΔECE ≤ 0.015. Candidate metrics are computed on `val` with
probabilities temperature-scaled by the OOF-fitted policy temperature (Top-1 and Macro-F1 are
unaffected by temperature). `active_model.json` notes record matched fixed-policy routing
diagnostics on `val` (local batch=32): baseline 48/1,000 action flips, 9/203 true-HIGH flips,
0 ESC→AUTO (0 true-HIGH), wrong autos 31→28; tuned 54/1,000 action flips, 20/203 true-HIGH flips,
7 ESC→AUTO (4 true-HIGH), wrong autos 20→23. FP32 is served for both models even though the
numerical parity gate passed ([Issue #6 decision](https://github.com/ivory-26/intent4shell/issues/6#issuecomment-8073272034)).

**Frozen policies fit on `train_fit` OOF (`policy/routing_policy.{baseline,tuned}.json`, measured):**

| Variant | Temperature `T` | Energy threshold (q95) | HIGH precision / coverage / expected cost | MEDIUM precision / coverage / expected cost | LOW precision / coverage / expected cost |
|---|---:|---:|---|---|---|
| baseline | 0.3462 | −4.1504 | 0.9034 / 0.7147 / 0.3001 | 0.9637 / 0.5705 / 0.3337 | 0.9674 / 0.7297 / 0.2606 |
| tuned | 0.4049 | −4.0665 | 0.9689 / 0.8915 / 0.1704 | 0.9587 / 0.8292 / 0.2660 | 0.9699 / 0.8061 / 0.2353 |

Source fields: `calibration.temperature`, `oos_guardrail.energy_threshold` (fit_split `train_fit`,
`threshold_quantile` 0.95), and `reported_oof_metrics_per_tier` (predicted-tier lookup, true-tier
cost; expected cost in cost units/msg). `test_eval_count: 0` in both policy files.

**`train_fit` OOF error diagnostics (`reports/error_taxonomy.json`, measured; policy sha256 matches
`routing_policy.tuned.json`):** overall Top-1 accuracy 0.7966, Macro-F1 0.7748, 1,831 errors of
9,003 rows; 14 failure-gallery examples across six families and 50 confusable pairs. Slices:
HIGH true tier n=1,846, Top-1 0.7925 / Macro-F1 0.8096 (383 errors); rare classes (<50 rows)
n=68, 0.3676 / 0.4464 (43); short (≤5 tokens) n=610, 0.7754 / 0.6804 (137); long (>p95 tokens)
n=446, 0.6861 / 0.6705 (140); typo/slang cue n=68, 0.6029 / 0.6160 (27); dual-intent cross-queue
n=197, 0.3046 / 0.2381 (137). Family counts: other 882, cross-queue semantic confusion 576,
entity/polarity mismatch 209, short/underspecified 137, informal language/typo 23,
ambiguous/noisy ground truth 4. Detail and claim rules:
[LIMITATIONS_AND_FAILURES.md](LIMITATIONS_AND_FAILURES.md) §2.

## 7. Calibration, routing, and OOS policy

- Temperature scaling fitted on OOF NLL; per-model policy (`routing_policy.{tuned,baseline}.json`).
- Signals: p1, p2, margin, normalized entropy, Energy Score, cross-queue conflict.
- Router: OOS guardrail → cross-queue rule → tier gates (see [CONTRACTS.md](CONTRACTS.md) §4).
  Cost-optimized thresholds (CM-TO) with nested-CV stability; Bayes expected-cost diagnostic.
- Energy threshold = 95th percentile of OOF energy (raw logits, T=1); OOS probe is synthetic and
  split into `probe_calib`/`probe_eval` for detector bake-off (Energy, MaxLogit, MSP, entropy,
  margin). No Mahalanobis comparison is run.

## 8. Limitations and ethical considerations

English-only, closed-set 77 intents, synthetic OOS evidence, near-domain OOS weakness,
calibration transport risk for soup, small stress slices, possible label noise, single-writer
SQLite demo storage, single-container Modal deployment, demo-only scale. No real customer data
is stored or needed; UI warns evaluators not to paste personal data. The system assists human
routing; it must not be used to deny service, make credit decisions, or replace human review.
Full list: [LIMITATIONS_AND_FAILURES.md](LIMITATIONS_AND_FAILURES.md).

## 9. Reproducibility

Fixed seeds (42); pinned Stack A versions (Stack B fallback documented); split manifest with
hashes; configs per rung; per-epoch training logs; `MANIFEST.sha256` for artifacts; reports carry
`git_sha`, `config_sha256`, split metadata, and package versions. Reproduction steps are in
[RUNBOOK.md](RUNBOOK.md); artifacts are attached to the `v1.0-freeze` GitHub Release.

## 10. Citation

- Sanh et al. (2019), *DistilBERT* — arXiv:1910.01108.
- Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders* —
  arXiv:2003.04807 (BANKING77).
