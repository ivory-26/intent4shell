# Demo Script & Walkthrough

Status: script designed before trained artifacts exist. **Verify every preset action on `val`
during integration and swap wording if needed; never script a number before it is measured.**
Fill bracketed numbers from `artifacts/reports/eval_summary.json` and `k6_summary.json` only.

## 1. Six-minute-thirty pitch (in-person or screen share)

| Time | Beat | What to say / show |
|---|---|---|
| 0:00–0:35 | Hook & thesis | "Fintech support gets similar-sounding messages meaning different things. A confidently wrong classifier auto-routes to the wrong queue. We fine-tuned DistilBERT ourselves and built a router that knows when not to guess." Show the reliability thumbnail (Rung 0 raw vs tuned calibrated). |
| 0:35–1:25 | What we built + **how we trained it** | One line per rung: "Our baseline is our own vanilla fine-tune, Rung 0. Rungs add LLRD/cosine/label smoothing, R-Drop, class weighting, and train-only noise augmentation. Same split, same seed. [wall time] on Kaggle T4×2; we report what didn't help too." Show loss-curve thumbnail from `training_log.json`. |
| 1:25–3:05 | **Triage — 5 presets** | Single-message primary surface. For each preset point at the three biggest outputs: **Predicted intent · Calibrated confidence · Review recommendation** (+ `needs_review`), then Top-3/signals/reason codes. Toggle Baseline on presets 1/4/5 ("Vanilla fine-tune, Rung 0 — raw softmax, not a probability you can plan with"). |
| 3:05–3:45 | Batch & event-day intake | Upload a small labeled CSV or paste unlabeled lines. Show counts, review queue, export; mention organiser-provided file path uses the same parser (`make ingest-event`) and is inference-only. |
| 3:45–5:15 | **Evidence & Scale** | Fine-tuning evidence (ladder incl. Rung 0, configs, augmentation examples), calibration diagram, cost-matrix/threshold sliders recomputing coverage/cost on held-out signals, risk–coverage, confused-pair diff, error taxonomy + failure gallery. Name one honest limitation. |
| 5:15–5:55 | Scale & engineering | One compact k6 table + volume calculator (formulas on screen); `/healthz` provenance, `/docs`, CI, Release manifest. |
| 5:55–6:30 | Limits + judge's turn | "Validation came from train for selection; OOF fit calibration/thresholds; official test was scored once. Stress/OOS probes are synthetic. Here's a failure." Invite a fresh message. |

## 2. The five Triage presets

Each preset teaches one mechanism: clear auto-route, phrasing robustness, cross-queue safety,
tier confidence floor, OOS abstention. Verify after training and adjust wording if the trained
model does not trigger the intended branch.

| # | Preset | Message (starting text) | Target intent → queue (tier) | Expected tuned action / reason | Baseline contrast to verify |
|---|---|---|---|---|---|
| 1 | Clear transfer delay | "I sent £200 to my sister's account yesterday morning but she still hasn't received it. The transfer shows as completed in my app." | `transfer_not_received_by_recipient` → Transfers & Delays (MEDIUM) | `AUTO_ROUTE` · `AUTO_ROUTE_GATES_PASSED` | likely `AUTO_ROUTE` with high raw softmax |
| 2 | Typo + slang | "yo my card got swallowd by the cash mashine lol, how do i get it back??" | `card_swallowed` → ATM & Cash (MEDIUM) | `AUTO_ROUTE` expected; if it lands in `AGENT_ASSIST`, that is an honest result to narrate | verify |
| 3 | Cross-queue dual intent | "I think someone got into my account — there's a transfer to an account I don't know and my card is missing from my wallet." | `lost_or_stolen_card` → Fraud & Card Security (HIGH) + transfer intent → Transfers & Delays (MEDIUM) | `HUMAN_ESCALATE` · `HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK` | baseline must pick one class and auto-route |
| 4 | High-risk, unsure | "There's a card payment on my statement I don't remember making. It might have been me but I'm not sure." | `card_payment_not_recognised` → Fraud & Card Security (HIGH) | `AGENT_ASSIST` or `HUMAN_ESCALATE` (must **not** be `AUTO_ROUTE`); `P1_BELOW_AUTO_FLOOR` / `LOW_MARGIN` / `HIGH_ENTROPY` | baseline auto-routes on argmax with high raw confidence |
| 5 | Out of scope | "Hey, can you recommend a good pizza place near King's Cross? Also what's the weather tomorrow?" | none (OOS) | `HUMAN_ESCALATE` · `HUMAN_ESCALATE_OOS_HIGH_ENERGY` | baseline is forced to pick one of 77 labels |

Presenter notes:
- Call baseline confidence **"raw softmax (uncalibrated)"**; call tuned **"calibrated (T fit on OOF)"**.
  Never compare the two under the same unqualified "confidence %".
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
| Baseline vs tuned metrics | `artifacts/reports/eval_summary.json` | KPI card shows split, n, `generated_at`, `git_sha`; matches JSON |
| Reliability improved | `eval_summary.json` / `validation_logits.json` | Recompute bins; raw vs calibrated labelled |
| Sliders recompute cost/coverage | `policyMath.ts` + `validation_logits.json` | Vitest parity vs Python fixture; note "recomputed on held-out signals" |
| Ablation ladder | `ablation_table.json` | Open row; config hash, seed, status (`not_run` honest) |
| We fine-tuned DistilBERT ourselves | `training_log.json`, loss curves, configs, manifest | Epoch losses decrease; config hash matches; base model + revision recorded |
| Augmentation train-only | `augmentation_report.json` | ≥10 before/after examples; labels unchanged; `applied_to: train_fold_only` |
| Test untouched for selection | `contracts/splits.json` expected hashes + regenerated `artifacts/splits.json` + eval `split` fields + CI test | `report_split: banking77_test`; no test IDs in selection manifests |
| OOS handling | `eval_summary.json` (`oos`) | Synthetic probe labelled; AUROC/FPR/ID flag rate on `probe_eval` |
| INT8 within gate | `active_model.json` + `/healthz` | `selected_runtime` and parity deltas |
| Latency/RPS | `k6_summary.json` | Hardware, VUs, duration, p50/p95/p99, error rate |
| 500k/day capacity | volume calculator formulas | average = 5.79 rps; 5× peak = 28.9 rps; label measured vs projected |
| Feedback persists | `/v1/feedback/stats` | Persist → restart container → stats survive |
| Artifacts served are the ones built | `MANIFEST.sha256` | `verify-artifacts`; `/healthz.artifact_sha256` matches |
