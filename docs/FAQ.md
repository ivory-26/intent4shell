# FAQ — Judge Questions & Honest Answers

Bracketed values `[...]` are filled from the `v1.0-freeze` Release JSON files (`reports/*.json`,
`models/*/active_model.json`, `policy/routing_policy.*.json`) on the stated split; never quote a
number that is not in a report on the stated split. Test-split values stay PENDING — pending the
single sealed test pass (post-freeze addendum). k6 evidence is a preliminary scoped k6 probe
(measured; 30 s stages, `onnx_int8` only, in `reports-addendum-p3.tar.gz` of the `v1.0-freeze`
Release); served ONNX FP32 latency and the full 3-mode run are not measured.

## Baseline, data, and training

**What is your baseline?**
Our own vanilla fine-tune of the public `distilbert/distilbert-base-uncased` on the same
`train_fit` split (AdamW 2e-5, 3 epochs, batch 32, max_length 128, seed 42; no LLRD, label
smoothing, R-Drop, class weights, or augmentation). It is Rung 0 in the ladder and the Baseline
toggle in the UI. There is no organiser-supplied checkpoint or score.

**Did you tune on the test set?**
No. We split BANKING77 train 90/10: `val` for selection (fold/soup/epoch, INT8 gate, preset
sanity), `train_fit` 5-fold OOF for calibration, thresholds, noisy audit, and error gallery;
official test (3,080) remains sealed until the single post-freeze pass: **PENDING** — pending
the single sealed test pass (post-freeze addendum). Pre-freeze artifacts record
`test_eval_count: 0` (`policy/routing_policy.*.json` `splits`, measured). CI asserts no test ID
enters selection.

**Is augmentation allowed, and did it change labels?**
Yes — the organiser permits lightweight augmentation from training examples only. We use it
only in Rung 4, on training-fold rows (10–15%), keeping labels unchanged and logging ≥10
before/after examples and rates in `augmentation_report.json`. Never on val/test/OOS.
Pre-freeze measured (`reports/augmentation_report.json`, `train_fit`, `applied_to:
train_fold_only`): epoch-1 counts 1,080 / 9,003 rows augmented (realized 0.11996 vs target 0.12;
typo/keyboard-neighbor 380, contraction/expansion 129, dropped punctuation 571), 12 before/after
examples, all `label_changed: false`. On `val` the Rung 4 ladder row scored Macro-F1 0.8314 vs
0.8399 for Rung 3, so Rung 4 was not selected (`reports/ablation_table.json`, measured).

**Why DistilBERT and not RoBERTa/DeBERTa/an LLM?**
The brief fixes the DistilBERT backbone and forbids runtime LLM calls. Within that constraint
the contribution is fine-tuning evidence, calibration, abstention, and cost-aware routing. LLM
credits are not used at runtime; any synthetic probe data is labelled.

**Why max_length 128?**
Token length on BANKING77 train has p99 = 53 and max = 98 (incl. special tokens); 128 covers
100% of training examples. Documented in the model card; truncation counts are reported.

**Is your improvement statistically significant?**
We report paired bootstrap 95% CIs (10k resamples) and exact McNemar for each delta. Test-split
CIs and McNemar: PENDING — pending the single sealed test pass (post-freeze addendum;
`eval_summary.json`). Pre-freeze `val` diagnostics (selection only, measured): the full-train-fit
ladder Macro-F1 rises 0.7193 (Rung 0) → 0.8399 (Rung 3) at n=1,000 (`reports/ablation_table.json`),
while the selected-fold serving candidates score Macro-F1 0.6212 (`baseline-rung0-fold`) and
0.7846 (`tuned-rung3-fold`) on `val` (`models/*/active_model.json`) — these are different
training runs and neither is a test result or a significance claim. If a CI includes 0 we say it
is not significant.

## Calibration, routing, and OOS

**How do you know your thresholds generalize?**
Thresholds are fit on 5-fold OOF predictions from `train_fit` with nested CV and bootstrap
stability; `val` selects the candidate; test is scored once. We report OOF fit metrics next to
held-out numbers and the optimism gap. Pre-freeze frozen policies (`policy/routing_policy.*.json`,
`fit_split: train_fit`, measured): tuned temperature 0.4049 and energy threshold −4.0665;
baseline temperature 0.3462 and energy threshold −4.1504. Nested-CV stability and the optimism
gap depend on `eval_summary.json` and remain PENDING — pending the single sealed test pass
(post-freeze addendum).

**What is the routing policy exactly?**
Precedence: (1) OOS energy flag → `HUMAN_ESCALATE`; (2) cross-queue conflict → escalate if p1 <
assist floor, else escalate if either top queue is HIGH, else `AGENT_ASSIST`; (3) tier gates on
p1/margin/entropy → `AUTO_ROUTE`, else `AGENT_ASSIST` if p1 ≥ assist floor, else `HUMAN_ESCALATE`.
Tier lookup uses predicted top-1 queue; cost harm uses the true queue's tier.

**What happens on out-of-scope messages?**
Energy Score above the OOF 95th-percentile threshold (`threshold_quantile: 0.95`, fit on
`train_fit` OOF; tuned threshold −4.0665, baseline −4.1504 in `policy/routing_policy.*.json`,
measured) flags OOS and escalates with `HUMAN_ESCALATE_OOS_HIGH_ENERGY`. On our synthetic OOS
probe (≥200 rows, far + near OOS) AUROC and FPR@95%TPR are PENDING — pending post-freeze
`probe_eval` scoring (`eval_summary.json` addendum; not in the `v1.0-freeze` Release). This is
directional evidence, not field proof. Near-domain OOS is a known weakness.

**What's the expected cost reduction?**
On the test split under the stated cost matrix, tuned policy expected cost is PENDING — pending
the single sealed test pass (post-freeze addendum; `eval_summary.json`), vs the Rung 0 baseline,
with 95% CI. Pre-freeze `train_fit` OOF diagnostic (`reported_oof_metrics_per_tier` in
`policy/routing_policy.*.json`, measured; not a test result): per-tier expected cost (units/msg)
is HIGH 0.1704 tuned vs 0.3001 baseline, MEDIUM 0.2660 vs 0.3337, LOW 0.2353 vs 0.2606. Weights
are explicit assumptions (1 unit = one unnecessary agent touch), with ±2×/±5× sensitivity and
component breakdown (wrong auto-route by true tier, unnecessary assist/escalate).

**Why 8 queues and 3 tiers — aren't they arbitrary?**
They are a product design choice, not an organiser spec; every one of the 77 intents maps to
one queue in `contracts/queue_map.json` with rationale. Routing takes the map as config, and
we state that in limitations.

**Is Energy Score actually better than max-softmax or entropy?**
We benchmark Energy, MaxLogit, MSP, entropy, and margin on the same disjoint probe half:
PENDING — pending post-freeze `probe_eval` scoring (`eval_summary.json` `oos` addendum; not in
the `v1.0-freeze` Release). We report the honest read; with synthetic probes this is directional.

**Do you learn from Confirm/Override feedback?**
Not online — that would contaminate evaluation and is unsafe without review. Events are stored
for audit and stats; retraining/calibration refresh is a deliberate batch step on confirmed
labels.

**What about dual-intent messages within the same queue?**
The cross-queue rule only fires when Top-2 are in different queues. Same-queue dual intent is
not escalated unless confidence/margin/entropy/energy gates fail; agents still see Top-3.

**What about non-English or gibberish?**
Gibberish is often energy-flagged; non-English is unreliable and documented as a limitation
(English uncased backbone). Production would need an upstream language gate.

## Model, export, and privacy

**Is INT8 actually accurate?**
We gated INT8 against FP32 on `val` (n=1,000): both variants passed the numerical-parity gate
(`parity_gate.passed: true`, thresholds ΔMacro-F1 ≤ 0.005 and ΔECE ≤ 0.015) — baseline
ΔMacro-F1 −0.0035, ΔECE +0.0065; tuned ΔMacro-F1 +0.0037, ΔECE −0.0051 (`models/*/active_model.json`,
measured; ΔMacro-F1 = FP32 − INT8, ΔECE = INT8 − FP32). `selected_runtime` is nevertheless
`onnx_fp32` for both models: INT8 is not served, per the [Issue #6 maintainer decision](https://github.com/ivory-26/intent4shell/issues/6#issuecomment-8073272034)
(FP32 is the OOF-calibration source for the frozen policies; the `active_model.json` notes record
routing-action changes under those fixed policies on `val`). `/healthz.active_precision` shows
what is served.

**Is this an ensemble of different model families?**
No. Inference uses a single DistilBERT-family checkpoint. Weight averaging (soup) is only an
internal same-backbone ablation and shipped only under the tie rule.

**Privacy / PII — are you storing support messages?**
Feedback stores request_id, predicted fields, signals, latency, model/policy version and an
optional bounded note — no raw text by default (`STORE_TEXT=false`), no text in logs/errors/
reports, 30-day retention, `make demo-reset`. UI warns not to paste real personal data.

**Why SQLite?**
One file, zero ops, single writer by construction, not on the inference read path. It is the
first component to replace at scale (documented Postgres swap); `FEEDBACK_STORAGE=disabled`
supports stateless benchmarks.

**What breaks at 500k msgs/day?**
500k/day = 5.79 msg/s average, 28.9 at 5× peak. Whether that fits inside one container's
measured RPS stays **PENDING**: k6 evidence is a preliminary scoped k6 probe (measured; 30 s
stages, `onnx_int8` only, in `reports-addendum-p3.tar.gz` of the `v1.0-freeze` Release); served
ONNX FP32 latency and the full 3-mode run are not measured. In the probe (`k6_summary.json`,
`git_sha` f7dcaf9, local Docker Compose on an i5-1335U laptop), p95 was 60.38 ms at 1x (1,841
HTTP 200) and 403.18 ms at 10x (2,406 HTTP 200); at 50x `error_rate` 0.931 (6,789 × 503 of
7,292) is load shedding at `MAX_IN_FLIGHT_REQUESTS` 32, not inference latency. Modal sanity
(`modal_sanity_summary.json`, same addendum, deployed Modal app): 479/479 HTTP 200 at 8 req/s
for 60 s, p95 748 ms end-to-end from India to us-east (includes network); cold start unmeasured.
Modal's default 200 req/s/function cap ≈ 17.3M/day flat (~3.46M/day at 5× peak). First
bottlenecks: single-writer SQLite and single-container availability → Postgres + N replicas.
Numbers are labelled measured vs projected.

**Does the UI hardcode or fake its numbers?**
No. Charts read `/v1/reports/*` and synced contract files; baseline/tuned labels, split, n, and
`generated_at` are shown; mock ribbon exists only in dev builds; `/healthz` shows commit/artifact
hashes.

**Why no Grafana/Loki/Tempo stack?**
It was explicitly stretch. We skipped it to protect core reliability and docs; core has
`/metrics`, structured logs, `/healthz`, `/readyz`, and Modal metrics. Stated in limitations.

**Can I call the API right now?**
Yes — `/docs` on the API URL, or curl examples in [API_EXAMPLES.md](API_EXAMPLES.md). Same
endpoints the SPA uses, versioned under `/v1`.

**What if organizer validation data arrives on the day?**
We save it with hash/timestamp, map columns via `ingest.yaml`, predict only (never train/tune),
and report it separately with `source=event_day_input`, `used_for_training=false`; predictions
CSV is downloadable during the window.

**Is it reproducible?**
Fixed seeds, pinned Stack A (Stack B fallback), split manifest + hashes, per-epoch training logs,
config hashes, artifact manifest. `make verify` + fetch/verify artifacts + Compose reproduce the
serving stack; training evidence is in the Release and docs.

**What is genuinely novel here?**
Modest in ML terms: end-to-end cost-aware abstention over one fine-tuned DistilBERT with
leak-free calibration, cross-queue dual-intent guardrail, energy OOS guardrail, and evidence
recomputable from exported logits.

**What would you do with two more weeks?**
Human-rated fresh-message/OOS set; real handle-time cost weights; per-queue calibration;
Postgres feedback + active learning; drift monitoring and retraining cadence; multilingual
front-end gate.
