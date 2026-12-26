# Evaluation Protocol

Status: protocol locked 2026-12-24. Pre-freeze measured diagnostics from the `v1.0-freeze`
Release (selection-only `val` and `train_fit` OOF) are filled where a report JSON exists
(`reports/*.json`, `models/*/active_model.json`, `policy/routing_policy.*.json`). **Test-split
results come from the single sealed test pass** (`test_eval_count: 1`, reservation
`bd78d8c230336846288f69c4322d6d92395bf212`), published after freeze in
`reports-addendum-test.tar.gz` on the same Release (sha256 `7ca69d48...`, manifest
`MANIFEST.addendum-test.sha256` `740d9556...`); see section 11.1. k6 evidence is a preliminary scoped k6 probe (measured; 30 s stages,
`onnx_int8` only, in `reports-addendum-p3.tar.gz` of the `v1.0-freeze` Release); served ONNX FP32
latency and the full 3-mode run are not measured. Copy numbers from those files only. Formulas
and conventions below are the single source of truth for `ml/`, `backend/app/router.py`,
`frontend/src/lib/policyMath.ts`, and the docs.

## 1. Splits (from BANKING77 train only; test sealed)

BANKING77: 10,003 train / 3,080 test (exactly 40 per class in test); 77 exact label names;
train class counts 35–187; token length (incl. specials) p99 = 53, max = 98.

| Split | Size | Derived from | Allowed uses | Forbidden uses |
|---|---|---|---|---|
| `val` | ~1,000 (10%) | stratified 90/10 split of train, seed 42 | **Selection only:** fold/soup/epoch choice, INT8 parity gate, preset verification, optimism check | Training, calibration fitting, threshold fitting, headline reporting |
| `train_fit` | ~9,003 (90%) | remaining train | 5-fold StratifiedKFold (seed 42) OOF: temperature, energy quantile, CM-TO thresholds, error taxonomy/gallery, NL-DW audit, ablation OOF metrics | Test access |
| `test` | 3,080 | official BANKING77 test | **Report-only once after freeze:** headline metrics, CIs, McNemar, reliability, per-tier/queue table, cost | Training, early stopping, soup/epoch/rung choice, calibration, OOS threshold, INT8 gate, preset selection, augmentation, any tuning |
| `oos_probe` | ≥200 synthetic rows | handwritten + offline-LLM far/near OOS; `source` per row | OOS detector evaluation (AUROC, FPR@95%TPR, TPR@1%FPR, ID flag rate); split `probe_calib`/`probe_eval` | Training, calibration of classifier, headline ID metrics |
| `event_day_input` | unknown | organizer-provided on event day | Inference + optional scored summary, provenance `event_day_input` | Training, calibration, threshold/preset selection, LLM calls |

Rules: record `val_usage`, `test_eval_count`, split hashes, `seed=42` in `contracts/splits.json`
and every report; `contracts/splits.json` tracks the recipe + expected SHA-256 hashes (IDs null),
while setup regenerates the complete manifest at gitignored `artifacts/splits.json` and verifies
it fail-fast against those expected hashes; scripts physically cannot read `test` for selection;
CI asserts no test ID appears in any fit/selection manifest. `validation_logits.json` stores both models' signals and
logits for `val` and `test` (gzip; raw text only if the public dataset license permits —
otherwise hash/omit text).

## 2. Baseline (Rung 0) definition

Our own vanilla fine-tune of `distilbert/distilbert-base-uncased`:
AdamW `lr=2e-5`, linear schedule with **no warmup**, `weight_decay=0.01`, 3 epochs, batch size
32, `max_length=128` (dynamic padding; covers 100% of observed tokens), seed 42, no LLRD, no
label smoothing, no R-Drop, no class weights/focal loss, no augmentation, no early stopping
(fixed epochs; checkpoint chosen by val loss for the final model). Evaluate raw softmax on test;
also report a **Rung 0 + temperature scaling** attribution row (`T` fit on Rung 0 OOF) so readers
can separate calibration gains from recipe gains. Do not claim the baseline is overconfident
until measured (it may or may not be).

## 3. Training ladder

All rungs train from the pretrained base (no chaining). Fast ladder on `train_fit`→`val`;
full 5-fold OOF for Rung 0 and the shipped rung at minimum (single-split fallback must be
labelled honestly).

| Rung | Additions over Rung 0 | Notes |
|---|---|---|
| 0 | none (vanilla) | baseline |
| 1 | LLRD (decay 0.90, head LR 2e-5–3e-5), cosine 8–10% warmup, label smoothing 0.05 | default LS 0.05; confirm via LS×OOS mini-ablation |
| 2 | + R-Drop: `0.5*(CE1+CE2) + (α/2)*KL_sym(p1||p2)`, α ∈ {0.5, 1.0} | two dropout passes; ~2× compute; training only |
| 3 | + mild class weighting `1/sqrt(count)` or light focal loss | pick one; report tail-class and HIGH-tier recall |
| 4 | + train-fold-only noise augmentation | 10–15% of training rows per fold; typo/keyboard-neighbor swap, contraction/expansion, dropped punctuation; labels unchanged; deterministic seed; never on val/test/OOS; ≥10 before/after examples in `augmentation_report.json` |
| 5 | + SupCon auxiliary loss | **not run** (skipped; record `status: not_run`) |

Training evidence: `training_log.json` per rung/fold/epoch (`train_loss`, `val_loss`, `val_acc`,
`lr`, `epoch_time_s`, `gpu`, `seed`, `config_hash`, `wall_time_s`, `params`), loss-curve PNGs,
per-rung configs/YAML, and `augmentation_report.json`. **LS × OOS AUROC mini-ablation**: compare
LS ∈ {0, 0.05, 0.10} for OOS detector AUROC before locking Rung 1; drop/reduce LS if AUROC
degrades materially (>1pp), then refit T and thresholds.

## 4. Soup selection and calibration ownership

- Benchmark **best single fold**, **Uniform Soup** (average 5 fold weights), **Greedy Soup**
  (greedy fold addition) on `val`.
- Ship the single fold unless a soup beats it on `val` by a paired-bootstrap-significant margin
  and does not worsen ECE. Report all candidates regardless (including `not run`).
- Calibration for fold models: fit `T_oof`, energy quantile, and CM-TO thresholds on 5-fold OOF
  predictions from `train_fit`.
- If a soup ships: calibrate with **LOFO-soup OOF** (for each fold, the soup of the other four
  folds predicts that fold's held-out rows); fit `T`, energy quantile, thresholds on those
  logits. Disclose the 4-of-5 approximation; compare on `val` and report transport.
- Never fit calibration/thresholds on `val` or `test`.

## 5. Signals, calibration, routing, cost

**Signals:** `p = softmax(z/T)`, `p1=p[top1]`, `p2=p[top2]`, `margin=p1-p2`,
`H_norm = -Σ p_i ln p_i / ln(77)`, `E(x;T_e) = -T_e ln Σ exp(z_i/T_e)` (raw logits,
`T_e=1.0`; higher = more OOS-like). `oos_flagged = (E > energy_threshold)`.
`cross_queue_conflict = queue(top1) != queue(top2) and margin <= max_margin_for_dual_intent_flag`.

**Decision rule:** OOS guardrail → cross-queue rule → tier gates (exact pseudocode and reason
codes in [CONTRACTS.md](CONTRACTS.md) §4). Serving threshold tier = predicted top-1 queue tier.
Cost harm uses the **true queue's** risk tier (`cost_tier_source: true_queue`); report both
predicted-tier and true-tier cuts.

**Cost matrix defaults (assumptions, cost unit = one unnecessary agent/human touch):**

| Field | Default | Sensitivity |
|---|---|---|
| `wrong_auto_route.HIGH` | 10.0 | 5, 10, 20 |
| `wrong_auto_route.MEDIUM` | 3.0 | 1.5, 3, 6 |
| `wrong_auto_route.LOW` | 1.0 | 0.5, 1, 2 |
| `missed_oos_auto_route` | 8.0 | 4, 8, 16 |
| `unnecessary_agent_assist` | 0.5 | 0.25, 0.5, 1 |
| `unnecessary_human_escalate` | 1.0 | 0.5, 1, 2 |

Primary accounting is **queue-level**: same-queue wrong intent costs 0 under AUTO_ROUTE; an
intent-level variant (`cost_intent_level`) charges `wrong_auto_route[true_tier]` for same-queue
errors. Components reported separately: wrong auto-route by true tier, missed OOS auto-route
(probe only), unnecessary agent assist, unnecessary human escalate.

Per-sample primary cost (OOF in-distribution rows; no OOS term):

```text
cost_i = 0                                      if action=AUTO_ROUTE and queue(pred)==queue(true)
       = wrong_auto_route[tier(true_queue)]     if action=AUTO_ROUTE and queue(pred)!=queue(true)
       = unnecessary_agent_assist               if action=AGENT_ASSIST (primary; see below)
       = unnecessary_human_escalate             if action=HUMAN_ESCALATE (primary)
```

For component attribution, unnecessary assist/escalate are counted when action != AUTO_ROUTE
and the top-1 queue was correct (i.e., automation would have worked); document this
convention in `eval_summary.cost_components`. Probe OOS rows are scored separately with
`missed_oos_auto_route` when action=AUTO_ROUTE; they never enter the primary OOF objective.

**CM-TO:** coordinate descent over each tier's `auto_min_p1`, `auto_min_margin`,
`auto_max_entropy`, `assist_min_p1` on fixed grids (with constraints e.g. `assist_min_p1 <=
auto_min_p1`), nested 5-fold CV on OOF for stability, bootstrap threshold intervals/selection
frequencies, coverage tie-break `δ=0.005`. Optimize per model (baseline and tuned each get their
own policy). Bayes expected-cost-over-queue-posterior diagnostic (not shipped):

```text
Q_j = Σ_{k∈queue j} p_k ;  EC(A) = Σ_{j≠q_top1} Q_j·wrong_auto_route[tier(j)] + q_oos·missed_oos_auto_route
EC(G) = unnecessary_agent_assist ;  EC(H) = unnecessary_human_escalate
```

Report whether the operational 3-gate policy agrees with the Bayes diagnostic and explain that
with default zero-cost optional cells, `EC(G) ≤ EC(H)` always, so `HUMAN_ESCALATE` arises from
explicit gates (OOS, cross-queue, low p1), not from the primary cost table.

## 6. OOS protocol

- **Threshold:** `energy_threshold` = 95th percentile of OOF energy on `train_fit` (raw logits,
  T=1); sweep quantile ∈ {0.90, 0.92, 0.95, 0.97, 0.99} to show ID flag rate vs threshold;
  report observed ID flag rate at the chosen threshold.
- **Probe:** ≥200 source-tagged rows (handwritten + offline-LLM generated), covering **far-OOS**
  (unrelated topics/gibberish) and **near-OOS** (banking-adjacent but outside the 77 intents),
  with `source` and `subtype`. Split into `probe_calib` / `probe_eval` (disjoint) before looking
  at scores; evaluation metrics on `probe_eval`; label synthetic/directional.
- **Bake-off:** Energy vs MaxLogit vs MSP (max softmax) vs entropy vs margin on the same probe;
  report AUROC, FPR@95%TPR, TPR@1%FPR, OOS recall at the operating threshold, and ID flag rate.
  No Mahalanobis comparison is planned.
- **Optional external eval-only OOS** (e.g., a public OOS split) only if license/time permits
  and clearly labelled; never used for calibration/threshold selection.

## 7. NL-DW (noisy-label downweighting) — gated experiment

Rank `train_fit` rows by clean (unaugmented) OOF loss, normalize per class, inspect top 1–3%
manually; soft-downweight only genuine suspected mislabels by 0.3–0.5 (never delete); run a
treatment and identical control 5-fold OOF; evaluate on `val` and report OOF delta as
exploratory. Guard tail-class and HIGH-tier recall. Ship only if clearly positive; "audited,
no downweighting" is an acceptable outcome. Save audit in `noisy_train_audit.json`.

## 8. Metric definitions & statistics

- **Classification:** Top-1 accuracy, Top-3 accuracy, Macro-F1, Weighted-F1, per-tier and
  per-queue recall; auto-route precision at 70/80/90% coverage (coverage = auto-routed share;
  precision = predicted-queue-correct share among auto-routed; also intent-level precision).
- **Calibration:** ECE 15-bin equal-width (`Σ_b (n_b/n)|acc_b − conf_b|`) and equal-mass; NLL
  (`-ln p_true`, calibrated); multiclass Brier (`Σ_k (p_k - y_k)^2`, unscaled, range 0–2);
  reliability-diagram bins; calibration of Top-1 confidence.
- **Selective:** risk–coverage curve (coverage vs error/AUC-style included), AURC and E-AURC
  with oracle references; report both FPR@95%TPR orientations explicitly (FPR when TPR=95% for
  OOS detection; and the complementary convention labelled).
- **Significance:** paired bootstrap 95% CIs (10,000 resamples, seed 42) for every delta
  (Top-1, Macro-F1, ECE, expected cost, auto-route precision); exact McNemar test on paired
  correctness (with continuity correction / exact binomial p-value). Pre-register primaries:
  Top-1 accuracy, Macro-F1, calibrated ECE (15 equal-width), expected cost (queue-level,
  true-tier), auto-route precision at 70/80/90% coverage. Treat "not significant" as a result.
- **Slices:** short (≤5 tokens), long (> p95), typo/slang stress, dual-intent, OOS, rare class
  (train count <50), HIGH tier. Stress slices from synthetic probes are labelled synthetic.

## 9. Report provenance & schemas

Every JSON report includes `schema_version`, `contract_version`, `generated_at`, `git_sha`,
`split` metadata, `config_sha256`, `seed`, and `provenance` (`measured|projected|illustrative`).
Key reports: `eval_summary.json` (split roles, baseline/tuned metrics + CIs + McNemar,
reliability bins, per-tier/per-queue, cost components + sensitivity, OOS bake-off, policy +
thresholds + stability, pre-registered target pass/fail), `ablation_table.json`,
`validation_logits.json`, `error_taxonomy.json`, `noisy_train_audit.json`, `training_log.json`,
`augmentation_report.json`, `k6_summary.json`. Field-level lists are in
`contracts/schemas/*.schema.json`; UI needs (reliability, risk–coverage, cost sliders, confused
pairs, slices) must be computable from these files.

## 10. k6 & capacity methodology

- **Modes (sequential, local Compose, `FEEDBACK_STORAGE=disabled`, obs off):**
  `pytorch_fp32` (bench image, Dockerfile.bench), `onnx_int8` (no micro-batching),
  `onnx_int8_microbatch` (window 15 ms, max 24).
- **Stages:** 1x/10x/50x = 2/20/100 VUs (constant-vus or ramping consistent per mode); warm-up
  excluded from percentiles; durations 30 s / 60 s / 60 s (reduce only if total >12 min and
  record). Endpoints: `/v1/route` (and batch separately if time).
- **Record per mode/stage:** p50/p90/p95/p99 `http_req_duration`, RPS, request count, error
  rate, `http_req_failed`, status counts, peak RSS, CPU model/cores/RAM, commit SHA, config.
  K6 v2 uses `handleSummary()` to write raw JSON; merge into `k6_summary.json` (schema).
- **Modal sanity:** ≤100 req/s, below the documented 200 req/s per-function default cap, with
  `FEEDBACK_STORAGE=disabled` if using a stateless second function; record cold-start latency
  separately. Local 50x is not run against Modal.
- **Capacity projection formulas (measured inputs only):**
  `avg_rps = D / 86,400`; `peak_rps = avg_rps × P` (P = 3 and 5 shown);
  `replicas = ceil(peak_rps / (R_measured × 0.70))`;
  `reviews/day = D × escalation_rate`; `agent_hours/day = reviews × AHT_minutes / 60`;
  `FTE = agent_hours / 8`; cost/day = `D × E[cost/message]` in cost units plus wrong-auto-route
  counts by tier. Example rates: 1k/day = 0.012 avg RPS; 500k/day = 5.79 avg, 17.4 @3×, 28.9 @5×.
  Label every output as **measured** (R_measured, escalation rate, cost) or **projected**
  (scaled volumes); never present illustrative slider numbers as measured.

### Interpreting `k6_summary.json`

Tooling and commands: [`infra-eval/k6/README.md`](../infra-eval/k6/README.md).

- VUs are closed-loop with no think time, so RPS is the throughput the server sustained at
  that concurrency and latency rises with queueing at 50x.
- Warm-up runs as a separate tagged scenario and is excluded from stage results.
- Percentiles are per stage from `http_req_duration{stage:<label>}`; `rps = requests /
  duration_s`.
- `error_rate` counts non-200 responses or failed body checks; `http_req_failed` is k6's
  transport/status failure rate. `status_counts` shows 429/503 if the in-flight limiter sheds
  load: rate limiting is off in the bench override, but `MAX_IN_FLIGHT_REQUESTS` still applies.
- `peak_rss_mb` is the maximum VmRSS of container PID 1 sampled about once per second inside
  the stage window, not cgroup memory. `hardware` is the host; the container is bounded by the
  Docker Desktop VM and the 2g `mem_limit` (both recorded in notes). One uvicorn worker per
  container; k6 runs on the same host and competes for CPU, so results are a single-host lower
  bound, not a cloud SLA.
- `provenance` is `measured` only for real non-stub local Compose runs; `illustrative` for
  `--quick`, stub, external, or missing-RSS runs. The pre-registered latency target (p95 <= 250 ms warm at
  target local load) is judged from the measured file only.
- Micro-batching: compare `onnx_int8_microbatch` against `onnx_int8` at equal stage and claim a
  gain only if RPS rises without a p95 regression (D10, ROADMAP). At the current commit the
  backend exposes `MICRO_BATCH_ENABLED` in `/healthz`, but the async micro-batcher itself is
  still an open backend roadmap item; until it lands the two ONNX modes are expected to match
  and no micro-batching claim may be made.
- `pytorch_fp32` runs the same FastAPI app through `infra-eval/k6/pytorch_bench_adapter.py`
  (bench image only, never deployed); `/healthz` reports `runtime_mode` `auto` with
  `active_precision` `pytorch`.
- Capacity projections use measured RPS with the §10 formulas and stay labelled projected. The
  merge writes no `capacity` block because the escalation rate must come from
  `eval_summary.json`.

## 11. Pre-registered targets (set before the single test run)

| Target | Criterion | Result |
|---|---|---|
| Calibration | tuned calibrated ECE < 0.5 x tuned raw ECE (CI evidence) | **PASS (test, measured)** - tuned ECE-15 0.0306 calibrated vs 0.4599 raw. Tuned minus baseline calibrated ECE is -0.0085, 95% CI [-0.0240, 0.0061]: the CI includes 0, so no claim that tuned is better calibrated than baseline |
| Expected cost | tuned policy reduces expected cost vs Rung 0 with 95% CI lower bound > 0 | **PASS (test, measured)** - 0.2420 vs 0.2998 cost units/msg; tuned minus baseline -0.0578, 95% CI [-0.0815, -0.0323] (reduction CI excludes 0) |
| HIGH-tier safety | HIGH-tier auto-route precision ≥ 99% at reported coverage (or state coverage needed) | **FAIL (test, measured)** - tuned HIGH-tier auto-route precision 0.9688 at coverage 0.8729 (baseline 0.8953 at 0.7679). The report does not give the coverage at which 99% would be reached. Tuned wrongly auto-routed 17 true-HIGH rows vs 7 for baseline |
| Macro-F1 | tuned - baseline CI reported; claim gain only if CI excludes 0 or McNemar significant | **PASS (test, measured)** - 0.7743 vs 0.5999; delta +0.1744, 95% CI [0.1618, 0.1869]; exact two-sided McNemar `p_value` 0.0 as written in the report, `significant: true` |
| INT8 parity | ΔMacro-F1 ≤ 0.005 and ΔECE ≤ 0.015 on val; otherwise FP32 fallback | **PASS on `val` (measured)** — baseline: ΔMacro-F1 −0.0035, ΔECE +0.0065; tuned: ΔMacro-F1 +0.0037, ΔECE −0.0051 (`models/*/active_model.json`, `gate_split: val`, n=1,000; ΔMacro-F1 = FP32 − INT8, ΔECE = INT8 − FP32). `parity_gate.passed: true` for both; `selected_runtime` stays `onnx_fp32` for both per the [Issue #6 maintainer decision](https://github.com/ivory-26/intent4shell/issues/6#issuecomment-8073272034) (INT8 not served). |
| Latency | p95 ≤ 250 ms warm at target local load on demo hardware | **NOT EVALUATED as specified** (not in `eval_summary.json` `pre_registered_targets`) - only a preliminary scoped k6 probe (measured; 30 s stages, `onnx_int8` only, in `reports-addendum-p3.tar.gz` of the `v1.0-freeze` Release); served ONNX FP32 latency and the full 3-mode run are not measured. Issue #66 is closed with these scope limits; this is not the full 3-mode 30/60/60 run originally planned. Probe results (`k6_summary.json`, `git_sha` f7dcaf9, local Docker Compose on an i5-1335U laptop): p95 60.38 ms at 1x (1,841 HTTP 200), p95 403.18 ms at 10x (2,406 HTTP 200); at 50x `error_rate` 0.931 (6,789 × 503 of 7,292) is load shedding at `MAX_IN_FLIGHT_REQUESTS` 32, not inference latency. |
| OOS | AUROC/FPR@95%TPR reported on synthetic probe, honestly labelled directional | **PASS (reported; synthetic, directional)** - tuned energy AUROC 0.9883, FPR@95%TPR 0.0367 on `probe_eval` (110 OOS rows, synthetic) vs sealed-test ID rows (n=3,080). Not field evidence |

Pre-freeze diagnostic note (not a pass/fail substitute): on `train_fit` OOF
(`policy/routing_policy.tuned.json`, measured), tuned predicted-HIGH auto-route precision is
0.9689 at 0.8915 coverage (baseline: 0.9034 at 0.7147; `policy/routing_policy.baseline.json`) —
below the 99% target in this OOF diagnostic. The sealed test pass confirmed the miss (FAIL above).

Pass/fail values above are copied from `eval_summary.json` `pre_registered_targets` (Latency is
not listed there). See also [MODEL_CARD.md](MODEL_CARD.md).

### 11.1 Sealed test results (single post-freeze pass)

Source: `reports/eval_summary.json` in `reports-addendum-test.tar.gz` (sha256
`5b476cf50978f6ee3a0dbb3142caac2fea569b29101760bf737266a3664ba536`), split `test`, n=3,080,
`git_sha` f7dcaf9, `provenance: measured`, `test_eval_count: 1`, ONNX FP32 for both models.
Deltas are tuned minus baseline with paired percentile bootstrap (10,000 shared draws, seed 42).

| Metric (test) | Baseline (Rung 0) | Tuned | Delta [95% CI] |
|---|---|---|---|
| Top-1 accuracy | 0.6542 | 0.7870 | +0.1328 [0.1192, 0.1461] |
| Top-3 accuracy | 0.8513 | 0.9370 | not reported |
| Macro-F1 | 0.5999 | 0.7743 | +0.1744 [0.1618, 0.1869] |
| ECE-15 raw / calibrated | 0.4953 / 0.0391 | 0.4599 / 0.0306 | calibrated -0.0085 [-0.0240, 0.0061] (includes 0) |
| NLL / Brier | 1.2047 / 0.4631 | 0.7028 / 0.2940 | not reported |
| AURC (risk-coverage) | 0.1390 | 0.0599 | not reported |
| Expected cost (units/msg) | 0.2998 [0.2763, 0.3248] | 0.2420 [0.2114, 0.2750] | -0.0578 [-0.0815, -0.0323] |
| Auto-route precision delta at 70 / 80 / 90% coverage | - | - | +0.0445 / +0.0528 / +0.0548 (CIs exclude 0) |
| HIGH-tier auto-route precision @ coverage | 0.8953 @ 0.7679 | 0.9688 @ 0.8729 | target 0.99 not met |
| Wrong auto-routes (true HIGH / MEDIUM / LOW) | 7 / 65 / 47 | 17 / 69 / 9 | counts, n=3,080 |
| Missed OOS auto-routes (cost component) | 6 | 2 | counts |

McNemar (exact, two-sided) on top-1 correctness: `p_value` 0.0 as written, `significant: true`.
Cost sensitivity (all cost cells x0.5 / x2 / x5) keeps tuned below baseline at every multiplier
(`cost.sensitivity`). The nested-CV threshold intervals in `policy.*.nested_cv_stability` are
degenerate point intervals of the frozen thresholds (the report says so); they are not a
stability result.

HIGH-tier trade-off: tuned auto-routes more HIGH-tier traffic (coverage 0.8729 vs 0.7679) at
higher precision, but its HIGH-tier expected cost is 0.3713 vs 0.3029 for baseline
(`models.*.per_tier`), and it wrongly auto-routed 17 true-HIGH rows vs 7. The overall cost
reduction comes from fewer unnecessary reviews (235 vs 557 unnecessary agent assists) and fewer
LOW-tier errors.

**OOS detector bake-off** (`eval_summary.oos` and `reports/oos_probe_report.json`, sha256
`b0f8971f...`; `probe_eval` 110 synthetic OOS rows, disjoint `probe_calib` 110; ID side is the
sealed test n=3,080; synthetic and directional, not field evidence; no Mahalanobis run):

| Signal (tuned) | AUROC | FPR@95%TPR | TPR@1%FPR | OOS recall at operating threshold | ID flag rate |
|---|---|---|---|---|---|
| Energy (raw logits, T=1; served) | 0.9883 | 0.0367 | 0.6818 | 0.9727 | 0.0578 |
| MaxLogit | 0.9821 | 0.0974 | 0.6727 | 0.9091 | 0.0601 |
| Entropy | 0.9542 | 0.3461 | 0.6818 | 0.8545 | 0.0614 |
| MSP | 0.9086 | 0.4847 | 0.5273 | 0.6909 | 0.0558 |
| Margin | 0.8572 | 0.5308 | 0.1091 | 0.4000 | 0.0565 |

Baseline energy on the same rows: AUROC 0.9480, FPR@95%TPR 0.1708, recall at threshold 0.7818
(`oos_probe_report.json`). Energy operating threshold is the frozen `train_fit` OOF q0.95; the
other signals' thresholds are `train_fit` in-sample q0.95 (the report notes OOF logits for them
were not released).

**Synthetic companion evals** (same addendum; measured on synthetic data, not field or ID
evidence; no text emitted):

- `probe_eval_routing_report.json` (`17376a69...`): OOS flagged by the guardrail, tuned 53/55
  near and 54/55 far; baseline 38/55 near and 48/55 far.
- `near_oos_probe_companion.json` (`8ebbef6a...`): near-OOS rows missed by the guardrail, tuned
  2/55 (1 auto-routed), baseline 17/55 (2 auto-routed).
- `stress_slice_eval.json` (`37fcccc2...`, 300 rows, 225 labelled; directional): labelled top-1
  tuned 0.502 vs baseline 0.387. Tuned per category: typo_slang 0.28, short_underspecified 0.66,
  polarity_contrast 0.48, long_complex 0.58, high_risk 0.52. Tuned auto-routed 10/25
  `dual_intent_ambiguous` rows.
- `val_runtime_parity.json` (`852da685...`, `val` n=1,000, runtime parity only): max |logit
  diff| 0.0, argmax and action agreement 1.0 for both models.

Charts: [calibrated reliability](assets/charts/reliability_calibrated.png),
[risk-coverage](assets/charts/risk_coverage_curve.png).

## 12. Claims we do not make

- No claim of field/fresh-message accuracy from synthetic probes.
- No claim that threshold optimization is Bayes-optimal; it is a constrained 3-gate search with
  disclosed zero-cost cells.
- No dollar savings claim unless a validated unit-cost mapping exists; cost units only.
- No significance or superiority claim when a CI includes zero or McNemar is non-significant.
- No headline metric on `val`; headline is the sealed test split once, with `val`/OOF shown only
  as labelled diagnostics.
