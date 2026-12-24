# Model Card — IntentFit Support Router (DistilBERT / BANKING77)

Status: **protocol locked 2026-12-24; artifacts PENDING** (fill every PENDING cell from
`artifacts/reports/*.json` after training and the single sealed test evaluation).

## 1. Model details

| Field | Value |
|---|---|
| Model family | `DistilBertForSequenceClassification` (77-class classification head) |
| Base checkpoint | `distilbert/distilbert-base-uncased` (public pretrained; revision recorded in manifest) |
| Parameters | ~66–67M (DistilBERT base) |
| Tokenizer | Pretrained `distilbert-base-uncased` tokenizer; `max_length=128`, dynamic padding; uncased |
| Shipped artifact | Single ONNX model per variant (`baseline`, `tuned`), selected precision `onnx_int8` or `onnx_fp32` from per-model `active_model.json` |
| Training data | `PolyAI/banking77` (public, CC-BY-4.0), training portion only |
| Model version | `tuned-rung<N>` and `baseline-rung0` (fill from manifest) |
| Training rung/config | `configs/rung*.yaml` (see `ml/configs/`), Stack A pinned; Stack B fallback |
| Git SHA / manifest | `artifacts/MANIFEST.sha256`; recorded in every report |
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
- **Synthetic stress/OOS probes** are evaluation-only and never training data.

## 5. Training procedure

- **Baseline (Rung 0 vanilla):** AdamW lr 2e-5, weight decay 0.01, linear schedule no warmup,
  3 epochs, batch 32, `max_length=128`, seed 42; no LLRD/LS/R-Drop/class weights/aug.
- **Rungs 1–4:** + LLRD (0.90 decay, head LR 2e-5–3e-5) + cosine 8–10% warmup + label smoothing
  0.05 → + R-Drop α∈{0.5,1.0} → + class weighting `1/sqrt(count)` or light focal → + noise aug.
  Each rung starts from pretrained base. Rung 5 SupCon **not run**.
- **Compute:** Kaggle T4 x2 primary (Colab T4 backup); hardware, wall time per epoch, GPU, and
  library versions recorded in `training_log.json`. Training evidence: loss curves, configs,
  seeds, stack pins.
- **Selection:** best single fold / uniform soup / greedy soup benchmarked on `val`; ship single
  unless a soup wins by paired-bootstrap-significant margin without ECE regression; LOFO-soup
  OOF calibration if a soup ships. Everything recorded in `ablation_table.json` and `eval_summary`.

## 6. Evaluation and results (PENDING)

Headline evaluation on the sealed BANKING77 test split (n=3,080), one pass after freeze; `val`
and OOF shown only as labelled diagnostics. See [EVALUATION.md](EVALUATION.md) for definitions.

| Metric (test split) | Rung 0 baseline (raw softmax) | Tuned (calibrated) | Delta (paired 95% CI) |
|---|---|---|---|
| Top-1 accuracy | PENDING | PENDING | PENDING |
| Top-3 accuracy | PENDING | PENDING | PENDING |
| Macro-F1 | PENDING | PENDING | PENDING |
| Weighted-F1 | PENDING | PENDING | PENDING |
| ECE 15-bin (raw / calibrated) | PENDING | PENDING | PENDING |
| NLL / Brier | PENDING | PENDING | PENDING |
| Auto-route precision @ coverage | PENDING | PENDING | PENDING |
| Expected cost (units/msg) | PENDING | PENDING | PENDING |
| HIGH-tier auto-route precision | PENDING | PENDING | PENDING |
| INT8 vs FP32 parity (selection split) | PENDING | PENDING | PENDING |
| OOS probe AUROC / FPR@95%TPR | PENDING | PENDING | PENDING |

McNemar p-value: PENDING. Pre-registered target pass/fail table: PENDING (copied from
`eval_summary.json`). k6 serving numbers (p50/p95/p99, RPS, peak RSS) are in `k6_summary.json`
and are environment-specific.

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
