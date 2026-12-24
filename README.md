# IntentFit — Uncertainty-Aware Fintech Support Routing

[![CI status](https://github.com/ivory-26/intent4shell/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ivory-26/intent4shell/actions/workflows/ci.yml)

**Fine-tuned DistilBERT over BANKING77 (77 intents) that routes support tickets to the right team, abstains when uncertain, and explains why — with leak-free calibration evidence.**

> **Status (2026-12-24):** design, contracts, and documentation locked. Implementation and measured results are **PENDING** and will be filled from generated artifacts before the Friday freeze. No result numbers are claimed in this README until they exist in `artifacts/reports/`.

---

## The problem

A fintech support desk receives customer messages about payments, transfers, refunds, and
account access. Similar-looking messages can mean different things; the same problem arrives
in many phrasings (typos, slang, dual intent). A closed-set classifier that is confidently
wrong sends tickets to the wrong specialist queue and creates extra handoffs.

**Our thesis:** improvement is not a higher headline score alone. It is:

1. **Better fine-tuning** of the supplied DistilBERT backbone (LLRD, label smoothing, R-Drop,
   mild class weighting, train-only noise augmentation) measured against **our own vanilla
   Rung 0 baseline** with confidence intervals.
2. **Calibration + multi-signal uncertainty** (temperature scaling, calibration error, margin,
   normalized entropy, Energy-Score out-of-scope guardrail, cross-queue dual-intent check).
3. **Cost-aware 3-way routing** — `AUTO_ROUTE` vs `AGENT_ASSIST` vs `HUMAN_ESCALATE` — with
   thresholds optimized for expected cost over OOF predictions.
4. **Evidence and scale** — a 3-tab console, JSON-only experiment reports, ONNX INT8 export
   with an FP32 parity gate, k6 load tests, and honest failure analysis.

This is a **prototype** for a hackathon, not a production system. See
[`docs/LIMITATIONS_AND_FAILURES.md`](docs/LIMITATIONS_AND_FAILURES.md).

---

## For Evaluators — start here (60 seconds)

- **What we were given (organizer clarification 2026-12-24):** public
  [`distilbert/distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased)
  + [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77). No organizer
  checkpoint, custom splits, or baseline scores were distributed; **we fine-tune the baseline
  and tuned models ourselves**. The earlier IntentFit overview's "supplied checkpoint" wording
  is reconciled in [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md).
- **Primary judged surface:** the single-message **Triage** tab, showing **Predicted intent ·
  Calibrated confidence · Review recommendation** (`AUTO_ROUTE` / `AGENT_ASSIST` /
  `HUMAN_ESCALATE`, plus `needs_review`), with Top-3, signals, reason codes, and a Baseline toggle.
- **Honest data protocol:** `val` = stratified 10% of BANKING77 train (selection only);
  `train_fit` = remaining 90% with 5-fold OOF (calibration, thresholds, error gallery);
  official BANKING77 **test (3,080) is sealed** and scored once after freeze. Tests enforce this.
- **Where the evidence will live:** [`docs/EVALUATION.md`](docs/EVALUATION.md) explains every
  formula and protocol; measured numbers will be in `artifacts/reports/*.json` and linked here
  after training. PENDING placeholders are explicit.

| Evidence | Source of truth | Status |
|---|---|---|
| Baseline (Rung 0) vs tuned metrics, CIs, McNemar | `artifacts/reports/eval_summary.json` | PENDING |
| Ablation ladder + training logs | `artifacts/reports/ablation_table.json`, `training_log.json` | PENDING |
| Calibration / reliability / risk–coverage | `validation_logits.json`, `eval_summary.json` | PENDING |
| OOS probe + signal bake-off | `eval_summary.json` (`oos`) | PENDING |
| Cost/threshold optimization + stability | `eval_summary.json` (`policy`) | PENDING |
| Error taxonomy + failure gallery | `error_taxonomy.json` | PENDING |
| k6 latency/throughput/memory | `k6_summary.json` | PENDING |
| Augmentation evidence | `augmentation_report.json` | PENDING |

Quick links: [Architecture](docs/ARCHITECTURE.md) · [Contracts](docs/CONTRACTS.md) ·
[Evaluation](docs/EVALUATION.md) · [Model Card](docs/MODEL_CARD.md) ·
[Decisions / ADRs](docs/DECISIONS.md) · [Runbook](docs/RUNBOOK.md) ·
[API Examples](docs/API_EXAMPLES.md) · [Demo Script](docs/DEMO_SCRIPT.md) · [FAQ](docs/FAQ.md).

---

## Architecture at a glance

```mermaid
flowchart LR
  subgraph Data["Training data (public)"]
    B["BANKING77 train 10,003"] --> S["90/10 stratified split (seed 42)"]
    S --> TF["train_fit ~9,003<br/>5-fold OOF: T, energy quantile, thresholds"]
    S --> V["val ~1,000<br/>selection: soup/fold, INT8 gate"]
    T["BANKING77 test 3,080<br/>SEALED, report once"] -.-> R["Reports (JSON)"]
    TF --> R
    V --> R
  end
  subgraph ML["ml/ (Lane 1)"]
    FT["Fine-tune distilbert-base-uncased<br/>Rungs 0..4 + optional soup"] --> Q["ONNX FP32 + Dynamic INT8<br/>parity gate on val"]
  end
  Q --> A["artifacts/ (Release asset + sha256)<br/>models, tokenizers, policies, reports"]
  A --> API["backend/ FastAPI (Lane 2)<br/>router, micro-batcher, SQLite feedback"]
  A --> UI["frontend/ Vite+React SPA (Lane 3)<br/>Triage | Batch | Evidence & Scale"]
  API --> MR["Modal deployment + local Docker Compose (Lane 4)"]
  UI --> API
  K6["Grafana k6 stepped load"] --> API
  EVD["Event-day organiser input<br/>inference only, never trained on"] --> API
```

---

## Repository layout (planned lanes)

```text
contracts/     frozen API + JSON schemas, label/queue maps, mocks, split manifest
ml/            data audit, training configs, OOF, calibration, policy fit, ONNX export
backend/       platform-agnostic FastAPI service (no modal/torch imports in app/)
frontend/      Vite + React + TypeScript + Tailwind v4 + shadcn/ui + Recharts SPA
infra-eval/    Modal wrapper, upload script, k6 suite, Compose, CI helpers, stretch obs
artifacts/     generated models/tokenizers/policies/reports (gitignored; Release asset)
docs/          project documentation, ADRs, runbook, evaluation, glossary
.githooks/     versioned git hooks (agent-agnostic bulk-commit guard)
scripts/       hook installer and docs checker
```

Lane ownership and zero-conflict rules are in [`AGENTS.md`](AGENTS.md) and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Quickstart

```sh
# 1. Clone and activate the commit-size guard (works for every contributor and coding agent)
git clone https://github.com/ivory-26/intent4shell.git
cd intent4shell
bash scripts/install-hooks.sh      # or: make install-hooks

# 2. Configuration (no secrets committed)
cp .env.example .env

# 3. Repo gates that work now (no lane code required; run after step 1)
make verify                        # hooks-check + docs-check + contracts-check
```

**Makefile command surface** (single entry point; lane details are in
[`docs/RUNBOOK.md`](docs/RUNBOOK.md)):

| Target | What it does |
|---|---|
| `make help` | Lists all targets and variables. |
| `make install-hooks` | Runs `scripts/install-hooks.sh`; sets `core.hooksPath=.githooks` for the tracked commit-size guard. |
| `make hooks-check` | Verifies `core.hooksPath` is `.githooks`. |
| `make docs-check` | Runs `scripts/docs-check.sh`: required docs exist and relative Markdown links resolve. |
| `make contracts-check` | Runs `scripts/check_contracts.py`: contracts/schemas, maps, splits, policy, OpenAPI, golden precedence cases, canonical names. |
| `make test` | Backend pytest in stub mode (`INFERENCE_STUB=true FEEDBACK_STORAGE=disabled`); needs `backend/tests/`. |
| `make ml-test` | ML pytest suite (`ml/tests/`). |
| `make typecheck` | Frontend TypeScript typecheck (`frontend/`). |
| `make build-fe` | Frontend production build (`frontend/`). |
| `make up` / `make down` | Start/stop local Docker Compose (Nginx SPA + FastAPI ONNX + SQLite) via `infra-eval/docker-compose.yml`. |
| `make bench` | Graded k6 benchmarks (`infra-eval/k6/`); optional quick mode: `make bench BENCH_ARGS=--quick`. |
| `make preflight` | Runs `infra-eval/preflight.sh` (accepts `PREFLIGHT_ARGS=...`); see [`docs/RUNBOOK.md`](docs/RUNBOOK.md) §9. |
| `make demo-reset` | Resets the policy overlay, clears the feedback DB, and restarts the backend (planned `scripts/demo_reset.py` path per Issue #11; lane-dependent). |
| `make ingest-event FILE=<path> [LABELED=auto]` | Event-day inference only (`ml/src/ingest_event.py`); see [`docs/EVENT_DAY_DATA.md`](docs/EVENT_DAY_DATA.md). |
| `make verify` | `hooks-check` + `docs-check` + `contracts-check`; works now, no lane code required. |

Targets that invoke lane scripts or paths (`backend/tests`, `ml/tests`, `frontend/`, `infra-eval/...`,
`scripts/demo_reset.py`, `ml/src/ingest_event.py`) become runnable as those lanes land;
`make verify` works now. Override the interpreter with `make <target> PYTHON=python3`.
GitHub Actions runs the repository gates plus lane jobs on PRs and `main` — see
[`docs/CI.md`](docs/CI.md).

The full sequence for training, export, deployment, the Friday freeze, and Saturday
evaluation is in [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

---

## Locked constraints and choices

| Area | Decision |
|---|---|
| Backbone & data | `distilbert/distilbert-base-uncased` + `PolyAI/banking77`; no runtime LLM; no external runtime ensemble |
| Baseline | Our vanilla Rung 0 fine-tune (AdamW 2e-5, 3 epochs, batch 32, max_length 128, seed 42, no tricks) |
| Splits | 90/10 stratified seed 42 from train; 5-fold OOF on train_fit; test sealed, scored once |
| Training ladder | Rung 0 vanilla → 1 LLRD+cosine+LS → 2 +R-Drop → 3 +class weights/focal → 4 +train-only noise aug; Rung 5 SupCon not run |
| Routing | 3-gate (p1/margin/entropy) + Energy OOS guardrail + cross-queue check; thresholds cost-optimized on OOF; Bayes diagnostic |
| Export | ONNX FP32 + dynamic INT8; parity gate on val (ΔMacro-F1 ≤ 0.005, ΔECE ≤ 0.015) else FP32 |
| Backend | FastAPI + Pydantic v2 + Uvicorn; SQLite feedback (privacy-by-default); zero Modal/torch imports in `backend/app/` |
| Frontend | Vite 8 + React 19 + TypeScript 7 + Tailwind v4 + shadcn/ui + Recharts 3; 3 tabs |
| Deploy | Modal thin wrapper + **Vercel** static SPA + local Docker Compose primary stage |
| Artifacts | GitHub Release asset + SHA-256 manifest (no Git LFS) |
| Stretch | Skipped by default: LGTM+Alloy, live simulator, SupCon, Mahalanobis — report honestly if not run |

Full record of choices and alternatives: [`docs/DECISIONS.md`](docs/DECISIONS.md) and
[`docs/adr/`](docs/adr/).

---

## Scope and non-goals

In scope: classification quality beyond accuracy (calibration, selective routing, robustness),
fine-tuning evidence, cost-aware support routing, ONNX/CPU serving, batch + API + single-message
UI, event-day input ingestion, k6 scale evidence, and reproducible docs.

Out of scope: runtime LLM fallbacks, swapping backbones, auth/RBAC, SSR, a full CRM, W&B/MLflow,
production-grade observability, and claiming field data where probes are synthetic.

---

## License and attribution

- Our code and docs: [MIT](LICENSE).
- Third-party models, datasets, and tools: [NOTICE.md](NOTICE.md) (DistilBERT Apache-2.0;
  BANKING77 CC-BY-4.0, cite Casanueva et al. 2020).
- **Do not paste real customer data into the demo.** The prototype stores no raw message text
  by default and logs no text. See [`docs/SECURITY_PRIVACY.md`](docs/SECURITY_PRIVACY.md).
