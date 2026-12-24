# FAQ — Judge Questions & Honest Answers

Bracketed values `[...]` are filled from `artifacts/reports/*.json` after training; never quote
a number that is not in a report on the stated split.

## Baseline, data, and training

**What is your baseline?**
Our own vanilla fine-tune of the public `distilbert/distilbert-base-uncased` on the same
`train_fit` split (AdamW 2e-5, 3 epochs, batch 32, max_length 128, seed 42; no LLRD, label
smoothing, R-Drop, class weights, or augmentation). It is Rung 0 in the ladder and the Baseline
toggle in the UI. There is no organiser-supplied checkpoint or score.

**Did you tune on the test set?**
No. We split BANKING77 train 90/10: `val` for selection (fold/soup/epoch, INT8 gate, preset
sanity), `train_fit` 5-fold OOF for calibration, thresholds, noisy audit, and error gallery;
official test (3,080) was scored once after freeze. CI asserts no test ID enters selection.

**Is augmentation allowed, and did it change labels?**
Yes — the organiser permits lightweight augmentation from training examples only. We use it
only in Rung 4, on training-fold rows (10–15%), keeping labels unchanged and logging ≥10
before/after examples and rates in `augmentation_report.json`. Never on val/test/OOS.

**Why DistilBERT and not RoBERTa/DeBERTa/an LLM?**
The brief fixes the DistilBERT backbone and forbids runtime LLM calls. Within that constraint
the contribution is fine-tuning evidence, calibration, abstention, and cost-aware routing. LLM
credits are not used at runtime; any synthetic probe data is labelled.

**Why max_length 128?**
Token length on BANKING77 train has p99 = 53 and max = 98 (incl. special tokens); 128 covers
100% of training examples. Documented in the model card; truncation counts are reported.

**Is your improvement statistically significant?**
We report paired bootstrap 95% CIs (10k resamples) and exact McNemar for each delta. Result:
[copy from eval_summary]. If a CI includes 0 we say it is not significant.

## Calibration, routing, and OOS

**How do you know your thresholds generalize?**
Thresholds are fit on 5-fold OOF predictions from `train_fit` with nested CV and bootstrap
stability; `val` selects the candidate; test is scored once. We report OOF fit metrics next to
held-out numbers and the optimism gap.

**What is the routing policy exactly?**
Precedence: (1) OOS energy flag → `HUMAN_ESCALATE`; (2) cross-queue conflict → escalate if p1 <
assist floor, else escalate if either top queue is HIGH, else `AGENT_ASSIST`; (3) tier gates on
p1/margin/entropy → `AUTO_ROUTE`, else `AGENT_ASSIST` if p1 ≥ assist floor, else `HUMAN_ESCALATE`.
Tier lookup uses predicted top-1 queue; cost harm uses the true queue's tier.

**What happens on out-of-scope messages?**
Energy Score above the OOF 95th-percentile threshold flags OOS and escalates with
`HUMAN_ESCALATE_OOS_HIGH_ENERGY`. On our synthetic OOS probe (≥200 rows, far + near OOS)
AUROC was [x], FPR@95%TPR [y] — directional evidence, not field proof. Near-domain OOS is a
known weakness.

**What's the expected cost reduction?**
On the test split under the stated cost matrix, tuned policy expected cost is [x] units/msg vs
[y] for our vanilla baseline, a [z]% change (95% CI [a,b]). Weights are explicit assumptions
(1 unit = one unnecessary agent touch), with ±2×/±5× sensitivity and component breakdown
(wrong auto-route by true tier, unnecessary assist/escalate).

**Why 8 queues and 3 tiers — aren't they arbitrary?**
They are a product design choice, not an organiser spec; every one of the 77 intents maps to
one queue in `contracts/queue_map.json` with rationale. Routing takes the map as config, and
we state that in limitations.

**Is Energy Score actually better than max-softmax or entropy?**
We benchmark Energy, MaxLogit, MSP, entropy, and margin on the same disjoint probe half: [from
eval_summary.oos]. We report the honest read; with synthetic probes this is directional.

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
We gate INT8 against FP32 on `val`: ΔMacro-F1 [x] ≤ 0.005 and ΔECE [y] ≤ 0.015 (else automatic
FP32 fallback). `active_model.json` and `/healthz.active_precision` show what is served.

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
500k/day = 5.79 msg/s average, 28.9 at 5× peak. That is inside [measured R] req/s on one
container if sustained; Modal's default 200 req/s/function cap ≈ 17.3M/day flat (~3.46M/day at
5× peak). First bottlenecks: single-writer SQLite and single-container availability → Postgres +
N replicas. Numbers are labelled measured vs projected.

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
