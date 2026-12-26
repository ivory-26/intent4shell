# IntentFit — Uncertainty-Aware Fintech Support Routing

[![CI status](https://github.com/ivory-26/intent4shell/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ivory-26/intent4shell/actions/workflows/ci.yml)

**Fine-tuned DistilBERT over BANKING77 (77 intents) that routes support tickets to the right team, abstains when uncertain, and explains why — with leak-free calibration evidence.**

> **Status (2026-12-26):** protocol and contracts are locked; models, tokenizers, policies, and pre-freeze report artifacts are frozen in the [`v1.0-freeze` Release](https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze) (see the freeze record below). Measured `val` (selection only) and `train_fit` OOF diagnostics are filled from the Release JSON reports. The sealed BANKING77 test split was scored **once** after freeze (`test_eval_count: 1`, reservation `bd78d8c2...`) and is published in `reports-addendum-test.tar.gz` on the same Release: tuned Top-1 accuracy 0.7870, Macro-F1 0.7743, calibrated ECE-15 0.0306, expected cost 0.2420 units/message; tuned minus Rung 0 Macro-F1 +0.1744 (95% CI 0.1618–0.1869). The OOS `probe_eval` bake-off is directional only (synthetic probe; tuned energy AUROC 0.9883, FPR@95%TPR 0.0367). k6 evidence is a preliminary scoped k6 probe (measured; 30 s stages, `onnx_int8` only, in `reports-addendum-p3.tar.gz` of the `v1.0-freeze` Release); served ONNX FP32 latency and the full 3-mode run are not measured.

**Freeze record**

Freeze tag: `v1.0-freeze`
Freeze commit: `f7dcaf94017660fff54b3f20b3d004b767f5a805`

- Release: [`v1.0-freeze` assets](https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze) — `artifacts.tar.gz` (sha256 `60b8e80bbb96b2209ff3f61ceaa82fb31f62c3e3b35f9c18080d1e1feaa1de71`, 743 MB) and `MANIFEST.sha256` (sha256 `aa49a76d69528b3034f0026403a75a6bc92014dca0e284e056defa6f51c55840`), verified with `infra-eval/deploy/fetch_artifacts.sh`.
- Serving runtime: **ONNX FP32** for both `baseline` and `tuned` (`selected_runtime: onnx_fp32` in both `active_model.json`, measured). The INT8 `val` numerical-parity gate passed (`parity_gate.passed: true`) but INT8 is not served, per the [Issue #6 maintainer decision](https://github.com/ivory-26/intent4shell/issues/6#issuecomment-8073272034).
- P3 addendum (same Release): `reports-addendum-p3.tar.gz` (sha256 `6c266f9a8a8cb2df1c9c673539a0d4c2875cb2061719e2d8f479f5f7c7398d03`) adds `reports/k6_summary.json` and `reports/modal_sanity_summary.json`; the frozen `artifacts.tar.gz` does not contain `k6_summary.json`.
- Test addendum (same Release): `reports-addendum-test.tar.gz` (sha256 `7ca69d48030597098f318651744d046cb27eb079e0bcfa1d856d9025ad187067`, `MANIFEST.addendum-test.sha256` sha256 `740d955617291afdd078b643f436185f83863efd7789ac44c495d1b953176db5`) adds `reports/eval_summary.json` (single sealed test pass, `test_eval_count: 1`, reservation `bd78d8c230336846288f69c4322d6d92395bf212`), `reports/oos_probe_report.json`, `reports/near_oos_probe_companion.json`, `reports/stress_slice_eval.json`, `reports/probe_eval_routing_report.json` and `reports/val_runtime_parity.json`. Frozen `artifacts.tar.gz` / `MANIFEST.sha256` are unchanged and the tag was not moved.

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
- **Where the evidence lives:** [`docs/EVALUATION.md`](docs/EVALUATION.md) explains every formula and protocol. Pre-freeze measured diagnostics live in the [`v1.0-freeze` Release](https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze) (`reports/*.json`, `models/*/active_model.json`, `policy/routing_policy.*.json`). Post-freeze evidence lives in `reports-addendum-test.tar.gz` and `reports-addendum-p3.tar.gz` on the same Release (`eval_summary.json`, `oos_probe_report.json`, synthetic companions, `k6_summary.json`). k6 evidence is a preliminary scoped k6 probe (measured; 30 s stages, `onnx_int8` only); served ONNX FP32 latency and the full 3-mode run are not measured. `val` numbers are selection-only diagnostics, never headline test results.

| Evidence | Source of truth (`v1.0-freeze` Release, or post-freeze addendum) | Status |
|---|---|---|
| Baseline (Rung 0) vs tuned metrics, CIs, McNemar | `eval_summary.json` in `reports-addendum-test.tar.gz` | **Measured — sealed `test` (n=3,080), single post-freeze pass, `test_eval_count: 1`.** Tuned Top-1 0.7870, Macro-F1 0.7743, calibrated ECE-15 0.0306, expected cost 0.2420 units/msg; Rung 0 Top-1 0.6542, Macro-F1 0.5999, ECE-15 raw/calibrated 0.4953/0.0391, cost 0.2998. Deltas (tuned − baseline, paired 95% CI): Top-1 +0.1328 [0.1192, 0.1461], Macro-F1 +0.1744 [0.1618, 0.1869], expected cost −0.0578 [−0.0815, −0.0323]; exact McNemar `p_value` 0.0, significant. Pre-registered targets: calibration, expected cost, Macro-F1, INT8 parity and OOS pass; HIGH-tier auto-route precision 0.9688 at coverage 0.8729 misses the 0.99 target (FAIL). |
| Ablation ladder + training logs | [`ablation_table.json`](https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze), [`training_log.json`](https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze) | **Measured** — `val` (n=1,000, selection only) full-train-fit ladder: R0–R4 measured, Rung 5 SupCon `not_run`, Rung 3 selected (`rung3_classweight`: Top-1 0.855, Macro-F1 0.8399 vs Rung 0 0.779 / 0.7193). Logs: 7 runs × 3 epochs on Tesla T4, 103.3–129.7 s per run, 67,012,685 params (`train_fit`→`val`). |
| Calibration / reliability / risk–coverage | `validation_logits.json` in the `v1.0-freeze` Release; `eval_summary.json` in `reports-addendum-test.tar.gz` | **Measured** — sealed `test` (n=3,080): tuned ECE-15 0.4599 raw → 0.0306 calibrated (Rung 0 raw 0.4953 → 0.0391); AURC 0.0599 tuned vs 0.1390 baseline; reliability and risk–coverage charts in [`docs/assets/charts/`](docs/assets/charts/). `validation_logits.json` (`val`, n=1,000, both models) remains the `val` diagnostic. Tuned-minus-baseline calibrated ECE −0.0085, 95% CI [−0.0240, 0.0061] includes 0 (no calibration-superiority claim over baseline). |
| OOS probe + signal bake-off | `eval_summary.json` (`oos`) and `oos_probe_report.json` in `reports-addendum-test.tar.gz` | **Measured, synthetic/directional only** — `probe_eval` n=110 (synthetic, disjoint from `probe_calib` 110), ID side sealed test n=3,080. Tuned energy AUROC 0.9883, FPR@95%TPR 0.0367, TPR@1%FPR 0.6818, recall at operating threshold 0.9727, ID flag rate 0.0578; max_logit AUROC 0.9821, entropy 0.9542, MSP 0.9086, margin 0.8572. Missed OOS auto-routes baseline 6 / tuned 2. Not field evidence. |
| Cost/threshold optimization + stability | frozen [`routing_policy.baseline.json`](https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze) / [`routing_policy.tuned.json`](https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze); `eval_summary.json` (`policy`, `cost`) in `reports-addendum-test.tar.gz` | **Measured on `test` with frozen policies** — expected cost 0.2420 [0.2114, 0.2750] tuned vs 0.2998 [0.2763, 0.3248] baseline; tuned-minus-baseline −0.0578 [−0.0815, −0.0323]. Cost sensitivity (×0.5/×2/×5) keeps tuned below baseline at every multiplier. HIGH-tier auto-route precision 0.9688 at 0.8729 coverage (baseline 0.8953 at 0.7679) misses the 0.99 target. The nested-CV intervals in the report are degenerate point intervals of the frozen thresholds, not a refit stability result; policies were fit on `train_fit` OOF only and never tuned on `test`. |
| Error taxonomy + failure gallery | [`error_taxonomy.json`](https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze) | **Measured** — `train_fit` OOF, n=9,003: 1,831 errors, six failure families, 50 confusable pairs, 14 gallery examples (`error_taxonomy.json`). |
| k6 latency/throughput/memory | `k6_summary.json` in [`reports-addendum-p3.tar.gz`](https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze) | **Preliminary scoped k6 probe (measured; 30 s stages, `onnx_int8` only, in `reports-addendum-p3.tar.gz` of the `v1.0-freeze` Release); served ONNX FP32 latency and the full 3-mode run are not measured.** Issue #66 is closed with these scope limits; this is not the full 3-mode 30/60/60 run originally planned. `k6_summary.json` (`git_sha` f7dcaf9, local Docker Compose on an i5-1335U laptop): p95 60.38 ms at 1x (1,841 HTTP 200), p95 403.18 ms at 10x (2,406 HTTP 200); at 50x `error_rate` 0.931 (6,789 × 503 of 7,292) is load shedding at `MAX_IN_FLIGHT_REQUESTS` 32, not inference latency. Modal sanity (`modal_sanity_summary.json`, same addendum, deployed Modal app): 479/479 HTTP 200 at 8 req/s for 60 s, p95 748 ms end-to-end from India to us-east (includes network); cold start unmeasured. |
| Augmentation evidence | [`augmentation_report.json`](https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze) | **Measured** — `train_fit`, `applied_to: train_fold_only`: epoch-1 counts 1,080 / 9,003 rows augmented (11.996% realized; target 12%, range 10–15%), 12 before/after examples, labels unchanged (`augmentation_report.json`). |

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
| Baseline | Our vanilla Rung 0 fine-tune (AdamW 2e-5, 3 epochs, batch 32, max_length 128, seed 42, no tricks); served candidate `baseline-rung0-fold` |
| Splits | 90/10 stratified seed 42 from train; 5-fold OOF on train_fit; test sealed, scored once (`test_eval_count: 0` in the frozen policies) |
| Training ladder | Rung 0 vanilla → 1 LLRD+cosine+LS → 2 +R-Drop α=0.5 → 3 +inverse-sqrt class weights → 4 +train-only noise aug; Rung 5 SupCon not run. Full-train-fit `val` ladder selected Rung 3 (`tuned-rung3-fold` served; Rung 4 measured on `val` but not selected, `ablation_table.json`) |
| Routing | 3-gate (p1/margin/entropy) + Energy OOS guardrail + cross-queue check; thresholds cost-optimized on OOF; Bayes diagnostic |
| Export | ONNX FP32 served for both models (`selected_runtime: onnx_fp32`); dynamic INT8 parity gate on val (ΔMacro-F1 ≤ 0.005, ΔECE ≤ 0.015) passed for both, but INT8 is not served per Issue #6 |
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
