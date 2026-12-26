# Demo Script & Walkthrough

Status: pre-freeze artifacts are frozen in the `v1.0-freeze` Release; measured `val` (selection
only) and `train_fit` OOF numbers below are cited from the Release JSON
(`reports/ablation_table.json`, `reports/training_log.json`, `reports/augmentation_report.json`,
`reports/error_taxonomy.json`, `models/*/active_model.json`, `policy/routing_policy.*.json`).
Test-split numbers come from the single sealed test pass (`eval_summary.json` in
`reports-addendum-test.tar.gz`, `test_eval_count: 1`, reservation `bd78d8c2...`): tuned Top-1
0.7870, Macro-F1 0.7743, calibrated ECE-15 0.0306, expected cost 0.2420 units/message; tuned
minus Rung 0 Macro-F1 +0.1744 (95% CI 0.1618–0.1869); HIGH-tier auto-route precision 0.9688 at
coverage 0.8729 misses the 0.99 target. OOS bake-off is synthetic/directional (`probe_eval`
n=110, tuned energy AUROC 0.9883, FPR@95%TPR 0.0367). k6 evidence is a preliminary scoped k6 probe
(measured; 30 s stages, `onnx_int8` only, in `reports-addendum-p3.tar.gz` of the `v1.0-freeze`
Release); served ONNX FP32 latency and the full 3-mode run are not measured. Preset 01's live action is recorded from the `v1.0-freeze`
deployment (see §2); verify the other presets on the served build before relying on them, and
never script a number before it is measured on its stated split.

## 1. Six-minute-thirty pitch (in-person or screen share)

| Time | Beat | What to say / show |
|---|---|---|
| 0:00–0:35 | Hook & thesis | "Fintech support gets similar-sounding messages meaning different things. A confidently wrong classifier auto-routes to the wrong queue. We fine-tuned DistilBERT ourselves and built a router that knows when not to guess." Show the reliability thumbnail (Rung 0 raw vs tuned calibrated). |
| 0:35–1:25 | What we built + **how we trained it** | One line per rung: "Our baseline is our own vanilla fine-tune, Rung 0. Rungs add LLRD/cosine/label smoothing, R-Drop, class weighting, and train-only noise augmentation. Same split, same seed. Three epochs per run, 103.3 s (Rung 0) to 129.7 s (Rung 4) per run on the recorded Tesla T4, with the shipped Rung 3 at 129.3 s; the full-train-fit ladder selected Rung 3 on val (n=1,000; Macro-F1 0.8399 vs 0.7193 for Rung 0, measured); Rung 4 noise augmentation scored 0.8314 on val, below Rung 3, so we did not ship it — we report what didn't help too." Show per-epoch train/val loss from `training_log.json` (7 runs × 3 epochs, measured). |
| 1:25–3:05 | **Triage — 5 presets** | Single-message primary surface. For each preset point at the three biggest outputs: **Predicted intent · Calibrated confidence · Review recommendation** (+ `needs_review`), then Top-3/signals/reason codes. Toggle Baseline on presets 1/4/5 ("Vanilla fine-tune, Rung 0 — raw softmax, not a probability you can plan with"). |
| 3:05–3:45 | Batch & event-day intake | Upload a small labeled CSV or paste unlabeled lines. Show counts, review queue, export; mention organiser-provided file path uses the same parser (`make ingest-event`) and is inference-only. |
| 3:45–5:15 | **Evidence & Scale** | Fine-tuning evidence (ladder incl. Rung 0, configs, augmentation examples), calibration diagram, cost-matrix/threshold sliders recomputing coverage/cost on held-out signals, risk–coverage, confused-pair diff, error taxonomy + failure gallery. Name one honest limitation. |
| 5:15–5:55 | Scale & engineering | One compact table from the preliminary scoped k6 probe (measured; 30 s stages, `onnx_int8` only, in `reports-addendum-p3.tar.gz` of the `v1.0-freeze` Release); served ONNX FP32 latency and the full 3-mode run are not measured — do not present the probe as the served runtime's latency. Probe numbers (`k6_summary.json`, `git_sha` f7dcaf9, local Docker Compose on an i5-1335U laptop): p95 60.38 ms at 1x (1,841 HTTP 200), 403.18 ms at 10x (2,406 HTTP 200); at 50x `error_rate` 0.931 (6,789 × 503 of 7,292) is load shedding at `MAX_IN_FLIGHT_REQUESTS` 32, not inference latency. Never show projected or illustrative numbers as measured. + volume calculator (formulas on screen, projections labelled); `/healthz` provenance, `/docs`, CI, Release manifest. |
| 5:55–6:30 | Limits + judge's turn | "Validation came from train for selection; OOF fit calibration/thresholds; the official test was scored once after freeze: tuned Macro-F1 0.7743 vs 0.5999 for our Rung 0 baseline, +0.1744 [0.1618, 0.1869]; but HIGH-tier auto-route precision 0.9688 at 0.8729 coverage misses our 0.99 target — we report that as a fail. Stress/OOS probes are synthetic. Here's a failure." Invite a fresh message. |

## 2. The five Triage presets

Each preset teaches one mechanism: clear auto-route, phrasing robustness, cross-queue safety,
tier confidence floor, OOS abstention. Verify after training and adjust wording if the trained
model does not trigger the intended branch.

| # | Preset | Message (starting text) | Target intent → queue (tier) | Expected tuned action / reason | Baseline contrast to verify |
|---|---|---|---|---|---|
| 1 | Clear transfer delay | "I sent £200 to my sister's account yesterday morning but she still hasn't received it. The transfer shows as completed in my app." | `transfer_not_received_by_recipient` → Transfers & Delays (MEDIUM) | `AGENT_ASSIST` on the live `v1.0-freeze` deployment (Modal): `signals.entropy_norm` 0.316 is just above the MEDIUM `auto_max_entropy` gate 0.30, so the tier gate returns `AGENT_ASSIST` (`AGENT_ASSIST_HIGH_ENTROPY`; live check 2026-12-26: `POST /v1/route` with this text and `"model":"tuned"` returned `model_version` `tuned-rung3-fold`, `runtime_used` `onnx_fp32`, p1 0.645). **Do not claim `AUTO_ROUTE`**, even though the preset chip's static lesson tag reads "Auto-Route". | verify (baseline contrast not scripted) |
| 2 | Typo + slang | "yo my card got swallowd by the cash mashine lol, how do i get it back??" | `card_swallowed` → ATM & Cash (MEDIUM) | `AUTO_ROUTE` expected; if it lands in `AGENT_ASSIST`, that is an honest result to narrate | verify |
| 3 | Cross-queue dual intent | "I think someone got into my account — there's a transfer to an account I don't know and my card is missing from my wallet." | `lost_or_stolen_card` → Fraud & Card Security (HIGH) + transfer intent → Transfers & Delays (MEDIUM) | `HUMAN_ESCALATE` · `HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK` | baseline must pick one class and auto-route |
| 4 | High-risk, unsure | "There's a card payment on my statement I don't remember making. It might have been me but I'm not sure." | `card_payment_not_recognised` → Fraud & Card Security (HIGH) | `AGENT_ASSIST` or `HUMAN_ESCALATE` (must **not** be `AUTO_ROUTE`); `P1_BELOW_AUTO_FLOOR` / `LOW_MARGIN` / `HIGH_ENTROPY` | baseline auto-routes on argmax with high raw confidence |
| 5 | Out of scope | "Hey, can you recommend a good pizza place near King's Cross? Also what's the weather tomorrow?" | none (OOS) | `HUMAN_ESCALATE` · `HUMAN_ESCALATE_OOS_HIGH_ENERGY` | baseline is forced to pick one of 77 labels |

Presenter notes:
- Call baseline confidence **"raw softmax (uncalibrated)"**; call tuned **"calibrated (T fit on OOF)"**.
  Never compare the two under the same unqualified "confidence %".
- **Preset 01 is `AGENT_ASSIST` live, not `AUTO_ROUTE`:** the preset chip's static lesson tag
  reads "Auto-Route", but on the live `v1.0-freeze` deployment (Modal, tag commit `f7dcaf94`) it
  returns `AGENT_ASSIST` because `signals.entropy_norm` is 0.316, just above the MEDIUM tier
  `auto_max_entropy` gate 0.30 (`policy/routing_policy.tuned.json`); the preset 01 row in the
  table above records the live-check request and response. Narrate it as an example of the tier
  gate; do not claim `AUTO_ROUTE` and do not relabel the frozen UI.
- Quote only measured signals. If a preset behaves differently, say what happened and why it is
  still a valid example of the mechanism (or switch to the verified alternate in `presets.ts`).
- **Judge types their own message:** if it fails, respond "That's a miss — likely [failure
  family]. It belongs to the gallery." Never argue live.

## 3. Self-serve judge walkthrough (~8–10 min)

1. README → live URL, `/healthz` provenance badge (`commit_sha`, base model, dataset, rung, precision).
2. Triage: run presets 1→5; toggle Baseline on 1, 4, 5; type own message; Confirm/Override → stats increment.
3. Batch: download example CSV or upload judge CSV; try unlabeled lines; inspect summary/export.
4. Evidence & Scale: KPI cards show n/split/CI; open a JSON; drag threshold/cost sliders; read
   fine-tuning evidence, reliability, risk–coverage, confused pairs, taxonomy, gallery, k6,
   volume calculator; verify every number traces to a report.
5. `/docs`: run a copy-curl; try empty text / overlong text → structured 422, no stack trace.
6. GitHub: README → EVALUATION → MODEL_CARD → LIMITATIONS → RUNBOOK → FAQ; CI badge, LICENSE,
   Release assets with manifest.
7. Optional deep dive: fetch artifacts, verify sha256, run Compose locally.

## 4. Failure playbook

| Failure | Immediate move | Script line |
|---|---|---|
| Modal cold / 429 / 503 | Wait 5 s, retry once, switch to local Compose (`localhost:3000`) or tunnel | "Cloud is cold — switching to the local copy of the same artifacts." |
| Vercel ↔ API CORS/offline | Use local Compose UI; or open API `/docs` directly | "Origin issue on the cloud edge; same flow locally." |
| Stale frontend build | Hard refresh; compare `/healthz` commit sha with tag | "Cached bundle; the header shows the current build." |
| Preset output differs | Stay honest; narrate mechanism; toggle baseline | "Calibrated thresholds moved this to agent assist — here is why." |
| Judge's odd input (emoji, long, foreign) | Let it run; name failure family if wrong | "Known weak slice; here is the limitation." |
| Feedback write fails | Routing still works; note single-writer; show stats | "Write path hit the single-writer limit." |
| CSV slow | Reduce rows / paste ≤100 lines | "Chunked inference on CPU." |
| Network outage | Hotspot; run everything locally | "Local stack uses the same artifacts." |

## 5. Proof map — "is that number real?"

| Claim | Source of truth | One-step check |
|---|---|---|
| Baseline vs tuned metrics | `eval_summary.json` in `reports-addendum-test.tar.gz` | **Measured — sealed test (n=3,080), single post-freeze pass, `test_eval_count: 1`.** Tuned Top-1 0.7870 / Macro-F1 0.7743 / ECE-15 calibrated 0.0306 / cost 0.2420 vs Rung 0 0.6542 / 0.5999 / 0.0391 / 0.2998; deltas Top-1 +0.1328 [0.1192, 0.1461], Macro-F1 +0.1744 [0.1618, 0.1869], cost −0.0578 [−0.0815, −0.0323]; McNemar `p_value` 0.0. HIGH-tier auto-route precision 0.9688 at coverage 0.8729 misses the 0.99 target (FAIL). Pre-freeze `val` diagnostics in `ablation_table.json` and `models/*/active_model.json` |
| Reliability improved | `eval_summary.json` / `validation_logits.json` | **Measured — sealed test (n=3,080):** tuned ECE-15 raw 0.4599 → calibrated 0.0306 (Rung 0 raw 0.4953 → calibrated 0.0391); the calibrated-ECE delta vs baseline is −0.0085 [−0.0240, 0.0061] (includes 0, so no superiority claim over baseline); charts in `docs/assets/charts/reliability_raw_vs_calibrated.png` and `risk_coverage_curve.png`. `validation_logits.json` (`val`, n=1,000) is the `val` diagnostic |
| Sliders recompute cost/coverage | `policyMath.ts` + `validation_logits.json` | Vitest parity vs Python fixture; note "recomputed on held-out signals" |
| Ablation ladder | `ablation_table.json` | Open row; config hash, seed, status (`not_run` honest; Rung 5 SupCon `not_run`; Rung 3 selected on `val`, n=1,000) |
| We fine-tuned DistilBERT ourselves | `training_log.json`, loss curves, configs, manifest | Epoch losses decrease; 7 runs × 3 epochs on Tesla T4, 103.3–129.7 s per run; config hash and base model + revision recorded |
| Augmentation train-only | `augmentation_report.json` | 12 before/after examples; labels unchanged; `applied_to: train_fold_only`; epoch-1 counts 1,080 / 9,003 rows (11.996% realized, target 12%) |
| Test untouched for selection | `contracts/splits.json` expected hashes + regenerated `artifacts/splits.json` + eval `split` fields + CI test | `report_split: banking77_test`; no test IDs in selection manifests; frozen policies record `test_eval_count: 0` |
| OOS handling | `eval_summary.json` (`oos`) + `oos_probe_report.json` in `reports-addendum-test.tar.gz` | **Measured, synthetic/directional:** `probe_eval` n=110 — tuned energy AUROC 0.9883, FPR@95%TPR 0.0367, TPR@1%FPR 0.6818, recall@op 0.9727, ID flag rate 0.0578; missed OOS auto-routes 6 baseline / 2 tuned. Not field evidence |
| INT8 within gate | `active_model.json` + `/healthz` | gate `passed: true` on `val` for both, but `selected_runtime: onnx_fp32` for both (INT8 not served); parity deltas in `active_model.json` |
| Latency/RPS | `k6_summary.json` (in `reports-addendum-p3.tar.gz`) | Preliminary scoped k6 probe (measured; 30 s stages, `onnx_int8` only, in `reports-addendum-p3.tar.gz` of the `v1.0-freeze` Release); served ONNX FP32 latency and the full 3-mode run are not measured. Probe: p95 60.38 ms at 1x (1,841 HTTP 200), 403.18 ms at 10x (2,406 HTTP 200); at 50x `error_rate` 0.931 (6,789 × 503 of 7,292) is load shedding at `MAX_IN_FLIGHT_REQUESTS` 32, not inference latency |
| 500k/day capacity | volume calculator formulas | average = 5.79 rps; 5× peak = 28.9 rps; label measured vs projected |
| Feedback persists | `/v1/feedback/stats` | Persist → restart container → stats survive |
| Artifacts served are the ones built | `MANIFEST.sha256` | `verify-artifacts`; `/healthz.artifact_sha256` matches |
