# Project Overview — IntentFit

**Project:** Uncertainty-Aware Fintech Support Routing (BANKING77 / DistilBERT)
**Repository:** `ivory-26/intent4shell`
**Documented:** 2026-12-24 · **Freeze:** Fri 2026-12-25 21:30 IST · **Evaluation:** Sat 2026-12-26 09:30–14:45 IST

> This document is the canonical project summary. The original PRD/SPEC drafts are kept as
> working attachments, not committed; wherever they conflict with the organiser clarification
> of 2026-12-24 or the decisions in [DECISIONS.md](DECISIONS.md), **this repository wins**.

## 1. Problem

A fintech startup receives customer messages about payments, transfers, refunds, and account
access. Similar-looking queries can describe different problems, while the same issue arrives
in informal, panicked, typo-heavy, or abbreviated phrasing. A closed-set classifier that is
confidently wrong routes tickets to the wrong specialist queue and creates extra handoffs.

**What improvement means here:** better fine-tuning of the DistilBERT backbone, trustworthy
calibrated confidence, an explicit **review recommendation** when a human should look closer,
cost-aware routing decisions, and evidence of how the approach behaves as message volume grows
— not a higher accuracy headline alone.

## 2. Organiser constraints and clarifications (as received 2026-12-24)

Latest clarification supersedes the earlier "supplied checkpoint" wording in the IntentFit
overview:

- **Starting resources are public:** download
  [`distilbert/distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased)
  (model + tokenizer) and
  [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77) (77 intents) directly.
- **No organiser-prepared weights, custom splits, or baseline scores will be distributed.**
  Teams fine-tune the pretrained DistilBERT themselves. "Supplied checkpoint" means the public
  pretrained checkpoint; no asset swap exists.
- **Splits are ours to create.** Make a validation split from the BANKING77 **training**
  portion and keep the BANKING77 **test** portion separate from training and model selection.
  Document the split, preprocessing, training choices, and measured results.
- **Lightweight augmentation is permitted** using only training examples, preserving intended
  labels and documenting the changes. Retain the DistilBERT backbone.
- **Event-day testing:** judges send fresh messages through our working prototype; a simple
  single-message interface is sufficient and judges assess **predicted intent, confidence, and
  review recommendation**. Organiser-provided input validation data may arrive depending on
  teams' progress; it is evaluation-only and never used for training or tuning.
- **Focus:** working routing solution, evidence of fine-tuning, explanation of results and
  limitations. Baseline accuracy, Macro-F1, confidence, and manual-review behaviour all matter.
- **IntentFit overview intent (preserved):** connect the model we trained, the evidence we
  collected, and the support experience we intend to improve; surface where the model still
  struggles; show volume behaviour.

## 3. What we build

1. **Fine-tuning pipeline (`ml/`)** — data audit, reproducible splits, five-rung ablation ladder
   (Rung 0 vanilla baseline + four improvements), optional soup comparison, OOF calibration,
   cost-matrix threshold optimization, error analysis, ONNX export with FP32/INT8 parity gate.
2. **Platform-agnostic API (`backend/`)** — FastAPI + Pydantic v2 serving baseline and tuned
   ONNX models side by side, with explicit judged outputs, routing engine, micro-batcher (default
   off), SQLite feedback storage, policy overlay, report endpoints, `/metrics`, `/healthz`,
   `/readyz`, and hardening.
3. **3-tab evidence console (`frontend/`)** — **Triage** (single-message hero), **Batch**
   (CSV/JSON intake, event-day flexible columns, scored/unscored summaries, export), and
   **Evidence & Scale** (calibration, ablations, training evidence, cost/policy sliders,
   confusion pairs, error taxonomy, failure gallery, k6, volume calculator).
4. **Deployment and scale (`infra-eval/`)** — Modal thin wrapper (read-only artifacts Volume +
   single-writer feedback Volume), local Docker Compose primary stage, Vercel static SPA, k6
   benchmarks, CI, preflight and runbook.

## 4. People and jobs to be done

| Persona | Job | Surface |
|---|---|---|
| Support operations lead | Trade automation coverage against misroute risk and agent workload per queue | Policy Workbench sliders, cost sensitivity, volume calculator |
| Tier-1 / specialist agent | See the suggested intent, calibrated confidence, Top-3, and whether review is needed | Triage result card, Batch review queue |
| Evaluator / judge | Verify fine-tuning evidence, calibration, failure behaviour, scale, and reproducibility | README, Triage presets, Evidence & Scale, `/docs`, Release manifest |

## 5. Locked stack

| Layer | Choice | Notes |
|---|---|---|
| Base model & data | `distilbert/distilbert-base-uncased` + `PolyAI/banking77` | Fine-tuned by us; 77 intents; HF label order verified |
| Training compute | Kaggle T4 x2 primary; Colab T4 backup; Modal/Shadeform burst reserve | TPUs skipped; ~2–4 h GPU total expected |
| Offline LLM credits | Kaggle AI / Adaption.ai (offline only) | Synthetic OOS/stress drafting and taxonomy helper only; never runtime |
| ML stack | Python 3.11+, PyTorch, HF transformers/datasets/accelerate, scikit-learn, scipy.optimize | Stack A pinned with Stack B fallback (ADR-0008) |
| Experiment tracking | JSON artifacts only | No W&B/MLflow; report JSON powers UI |
| Export & runtime | ONNX Runtime dynamic INT8 + FP32 parity gate; Rust `tokenizers` in prod | Prod/Modal images exclude torch; PyTorch FP32 bench only |
| Artifact handoff | GitHub Release asset + `MANIFEST.sha256` | No Git LFS; `fetch_artifacts.sh` |
| Backend API | FastAPI + Pydantic v2 + Uvicorn + asyncio micro-batcher | Zero `modal`/`torch` imports in `backend/app/` |
| Feedback storage | SQLite (`feedback.db`) | Local named volume; Modal RW Volume with `max_containers=1`; `FEEDBACK_STORAGE=disabled` stateless mode |
| Frontend | Vite 8 + React 19 + TS 7 + Tailwind v4 + shadcn/ui + Recharts 3 | 3-tab SPA; Vercel only; build-time `VITE_*` |
| Load testing | Grafana k6 v2 (`handleSummary`) | 1x/10x/50x = 2/20/100 VUs across 3 serving modes |
| Cloud hosting | Modal (`@modal.asgi_app()`) + Vercel static `dist/` | Local Docker Compose + Nginx is primary live stage |
| Local demo | Docker Compose + Nginx + FastAPI ONNX + SQLite | Optional Cloudflare Quick Tunnel backup |
| Observability | Core: `/metrics` + structured logs + Modal metrics | Stretch LGTM+Alloy **skipped** (see ADR-0013) |
| Contracts & testing | Frozen `contracts/` + schemas + mocks + smoke tests | Contract-first lock v1.1.0; CI 4 jobs |

## 6. Success metrics

| Category | Metrics (defined in [EVALUATION.md](EVALUATION.md)) |
|---|---|
| Classification | Top-1, Top-3, Macro-F1, Weighted-F1, per-tier recall |
| Calibration | ECE (15-bin equal-width and equal-mass), NLL, multiclass Brier, reliability diagram |
| Selective routing | Auto-route precision at 70/80/90% coverage, risk–coverage AUC/E-AURC, expected cost vs baseline with 95% CI |
| Robustness | Typo/slang slice, dual-intent flag rate, synthetic OOS probe AUROC/FPR@95%TPR/TPR@1%FPR |
| Scale | p50/p95/p99 latency, throughput, peak memory, INT8 vs FP32 parity, projected capacity |
| Fine-tuning evidence | Rung 0 vs tuned deltas, per-epoch training logs, loss curves, augmentation examples, ablations |

Every headline delta is reported with paired bootstrap 95% CIs and McNemar's test on the sealed
test split after freeze.

## 7. Timeline (IST)

| Window | Milestone |
|---|---|
| Thu 24 Dec | Docs/contracts locked; Rung 0 baseline + fast ablations begin on Kaggle; skeleton + CI |
| Fri 25 Dec 12:00 | Recipe frozen; OOF + training-evidence bundle complete; event-ingest tested |
| Fri 25 Dec 12:00–15:30 | Final artifacts, ONNX export/gate, reports, Modal Volume upload |
| Fri 25 Dec 15:30–17:30 | Integration point: Compose, Modal, Vercel, k6, smoke tests, preflight |
| Fri 25 Dec 17:30–19:00 | Core-green gate; any stretch (default none) with hard merge stop 19:00 |
| Fri 25 Dec 19:00–21:15 | Regression, screenshots, docs sync, demo dry run |
| Fri 25 Dec 21:30 | **Hard freeze**, tag `v1.0-freeze`, Release artifacts, `min_containers=0` |
| Sat 26 Dec 08:45–09:15 | Pre-warm Modal (`min_containers=1`), local Compose, event-ingest retest |
| Sat 26 Dec 09:30–14:45 | Live evaluation window (fresh messages, Triage primary) |
| Sat 26 Dec ~14:50 | Revert `min_containers=0`; stop local stack; confirm zero active containers |

## 8. Account readiness (confirmed by team, 2026-12-24)

- GitHub (`ivory-26/intent4shell`) — push, Releases, Actions.
- Modal — account and credits available; verify workspace budget at integration.
- Kaggle T4 x2 and Colab T4 available for training.
- Vercel — account ready for the static frontend.

Secrets and tokens never live in the repository. See [RUNBOOK.md](RUNBOOK.md) and
[SECURITY_PRIVACY.md](SECURITY_PRIVACY.md).

## 9. In scope vs out of scope

**In scope:** fine-tuning evidence and ablation ladder; calibration and OOS guardrail; cost-aware
3-way routing; Triage/Batch/Evidence console; ONNX export and CPU serving; local Docker +
Modal + Vercel; k6 benchmarks; event-day ingestion; full docs and failure analysis.

**Out of scope:** swapping the backbone or adding external model families; runtime LLM calls;
auth/RBAC/SSO; SSR; CRM integration; W&B/MLflow; production SLAs; Grafana/LGTM stack; live
ticket-stream simulator; SupCon Rung 5; Mahalanobis OOS detector; claim of field-data evidence
for synthetic probes.

## 10. Canonical record

- Domain vocabulary: [`GLOSSARY.md`](../GLOSSARY.md)
- Decisions + grilling log: [`DECISIONS.md`](DECISIONS.md) and [`adr/`](adr/)
- Engineering rules and hook: [`AGENTS.md`](../AGENTS.md)
- Risks and honest limits: [`LIMITATIONS_AND_FAILURES.md`](LIMITATIONS_AND_FAILURES.md)
