# Architecture

Status: design locked 2026-12-24. Directory names are the planned monorepo layout; code lands
per [ROADMAP.md](ROADMAP.md). Contracts and semantics are in [CONTRACTS.md](CONTRACTS.md).

## 1. Principles

1. **Contract-first, four lanes, zero blocking:** all lanes develop against frozen
   `contracts/` (schemas + mocks) until the integration point on Friday afternoon.
2. **One backbone, one shipped model:** DistilBERT fine-tuned by us; no runtime LLM, no
   external model-family ensemble. A weight soup is a single inference model.
3. **Leak-free evidence:** selection uses `val` (carved from BANKING77 train); calibration and
   thresholds fit on 5-fold OOF `train_fit`; official test is sealed and scored once after freeze.
4. **Platform-agnostic core:** `backend/app/` never imports `modal` or `torch`; it runs the same
   under Uvicorn, Docker Compose, or Modal's ASGI wrapper.
5. **Honest reporting:** every number carries provenance (split, measured/projected/synthetic,
   report path + git SHA). Missing runs are marked `not_run`, never fabricated.
6. **Privacy by default:** no raw message text stored or logged unless explicitly opted in.

## 2. Lanes and ownership

| Lane | Owns | Delivers |
|---|---|---|
| Release captain / contracts | `contracts/`, root docs, `scripts/`, `.github/` | Contract v1.2.0, CI, integration runbook, freeze tag + Release |
| Lane 1 (ML) | `ml/`, `artifacts/` (generated) | Baseline + tuned ONNX, OOF calibration/policy, JSON reports, training evidence |
| Lane 2 (backend) | `backend/` | FastAPI service, router, batcher, SQLite store, metrics, tests |
| Lane 3 (frontend) | `frontend/` | Vite/React 3-tab SPA, policy math, screenshots |
| Lane 4 (infra) | `infra-eval/` | Modal wrapper, upload/preflight, Compose, k6, Vercel config, CI helpers |

No lane edits another lane's directory. Contract changes need a `contract-change` PR, a
`contract_version` bump, and regenerated schemas/mocks. Every commit stays under 600 changed
lines and 20 files (agent-agnostic hook in `.githooks/`, see [`AGENTS.md`](../AGENTS.md)).

## 3. Repository layout (planned)

```text
contracts/                 FROZEN v1.2.0: openapi.yaml, label_map.json, queue_map.json,
                           splits.json (recipe + expected hashes), routing_policy.json
                           (template), schemas/, mocks/
ml/                        configs/, src/ (audit, train, oof_soup, calibrate_policy,
                           error_analysis, export_onnx, ingest_event), tests/, notebooks/
backend/                   app/{main,config,schemas,inference,batcher,router,store,telemetry}.py
                           tests/, requirements.*.txt, Dockerfile, Dockerfile.bench
frontend/                  src/{main,App}.tsx, views/, components/, lib/{api,policyMath,scaleMath,types}.ts
                           public/, vercel.json, nginx.conf, Dockerfile, package.json
infra-eval/                deploy/{modal_app.py,upload_artifacts.sh}, k6/, docker-compose*.yml,
                           preflight.sh, tests/integration/, obs/ (not used)
artifacts/                 models/{baseline,tuned}/, policy/, reports/ (gitignored; Release)
docs/, scripts/, .githooks/, .github/workflows/
```

## 4. System context

```mermaid
flowchart TB
  subgraph Offline["Offline (Lane 1, Kaggle T4 x2 / Colab)"]
    DS["PolyAI/banking77<br/>train 10,003 / test 3,080"] --> SPL["contracts/splits.json<br/>val ~1,000 | train_fit ~9,003 | test sealed"]
    SPL --> TR["Train Rungs 0..4<br/>Stack A pinned"]
    TR --> OOF["5-fold OOF on train_fit<br/>T_oof, energy quantile, CM-TO thresholds"]
    TR --> VAL["Select on val<br/>fold/soup, INT8 parity gate"]
    OOF --> EXP["Export ONNX FP32 + INT8<br/>baseline & tuned"]
    VAL --> EXP
    EXP --> ART["artifacts/ + reports JSON<br/>GitHub Release + sha256"]
  end
  subgraph Online["Online"]
    ART -->|"fetch / upload"| BE["FastAPI backend<br/>ONNX Runtime + tokenizers"]
    BE -->|"SQLite"| DB["feedback.db (no raw text)"]
    FE["Vite SPA (Vercel)<br/>Triage | Batch | Evidence"] -->|"/v1/* over CORS"| BE
    K6["k6 load tests"] --> BE
    MODAL["Modal wrapper<br/>@modal.asgi_app()"] -.->|"runs"| BE
    COMPOSE["Local Docker Compose<br/>Nginx + backend + volume"] -.->|"primary stage"| FE
    COMPOSE -.->|"runs"| BE
    EV["Event-day organiser input"] -->|"inference only"| BE
  end
```

## 5. Data and training pipeline (Lane 1)

1. **Audit** — download pinned dataset/model revisions; verify 77 labels, exact strings, class
   counts, lengths, duplicates, leakage; write `contracts/splits.json` expected hashes +
   `label_map.json`, and regenerate the complete gitignored manifest at `artifacts/splits.json`
   for fail-fast verification against those hashes (ADR-0018).
2. **Split** — stratified 90/10 on BANKING77 train (seed 42) → `val` (selection) and
   `train_fit`; 5-fold stratified (seed 42) inside `train_fit`; test sealed. A guard prevents
   training/selection scripts from reading test.
3. **Ablation ladder** — each rung starts from the pretrained base:
   - Rung 0: vanilla (AdamW 2e-5, linear no warmup, 3 epochs, batch 32, max_length 128, seed 42)
   - Rung 1: + LLRD (decay 0.90, head LR 2e-5–3e-5), cosine 8–10% warmup, label smoothing 0.05
   - Rung 2: + R-Drop (0.5·(CE1+CE2) + (α/2)·KL_sym, α ∈ {0.5, 1.0})
   - Rung 3: + mild class weighting `1/sqrt(count)` or light focal loss
   - Rung 4: + train-fold-only noise augmentation (10–15% of rows; labels preserved)
   - Rung 5 (not run): SupCon.
   Fast ladder on `train_fit`→`val`; winner and Rung 0 run full 5-fold OOF.
4. **Soup & selection** — benchmark best single fold, uniform soup, greedy soup on `val`; ship
   single unless a soup wins by paired-bootstrap-significant margin without ECE regression; if
   a soup ships, calibrate via LOFO-soup OOF.
5. **Calibration & policy** — temperature on OOF NLL; signals; energy quantile; cost-optimized
   3-gate thresholds (nested CV + bootstrap); Bayes expected-cost reference diagnostic.
6. **Export** — ONNX FP32 + dynamic INT8 for baseline and tuned; parity gate on `val`
   (ΔMacro-F1 ≤ 0.005 and ΔECE ≤ 0.015, else FP32); write `active_model.json`, per-model
   `routing_policy.{tuned,baseline}.json`, reports, `MANIFEST.sha256`.

Training evidence artifacts: `training_log.json`, loss curves, `configs/rung0..4.yaml`,
`augmentation_report.json`, `ablation_table.json`, `eval_summary.json`,
`validation_logits.json`, `error_taxonomy.json`, `noisy_train_audit.json`, `k6_summary.json`.

## 6. Request lifecycle (Lane 2)

```text
POST /v1/route {text, model?}
  -> Pydantic bounds + body limit + rate limit
  -> deterministic offline pre-guard (empty, control chars, injection, symbol/repeated-char junk)
     - blocked: 422 VALIDATION_ERROR + X-IntentFit-Handling-Mode: deterministic_negated (skips inference)
     - passed: sets X-IntentFit-Handling-Mode: model_routed, X-IntentFit-Guard-Reason: ok
  -> router: effective policy snapshot (base + overlay, per model)
  -> inference: tokenizer -> ONNX session (direct or micro-batcher)
  -> router: softmax(z/T) -> p1,p2,margin,H_norm,Energy -> OOS? -> cross-queue? -> tier gates
  -> persist anonymized prediction row (request_id, signals, action, runtime; no raw text)
  -> response: explicit judged fields (predicted_intent, confidence, review_recommendation,
     needs_review) + action, queue, risk_tier, top3, signals, reason_codes, explanation,
     latency_ms, runtime_used, model_version, policy_version, policy_overridden
```

- **Compare:** runs the same deterministic offline pre-guard, then baseline and tuned on the
  same text and returns both responses plus `delta_flags` (only the tuned prediction is
  persisted for feedback; see [CONTRACTS.md](CONTRACTS.md)).
- **Batch:** JSON items or CSV/TSV multipart with flexible column aliases; offline evaluation
  endpoint that intentionally bypasses the single-turn pre-guard so every valid row is scored;
  per-item validation and partial errors; chunked inference; summary counts and scored metrics
  when labels map.
- **Feedback:** looks up the persisted prediction by `request_id`, validates
  `corrected_intent` against the 77 labels, stores confirm/override + bounded note.
- **Policy overlay:** `PUT /v1/policy` merges a validated partial overlay in memory (per model),
  `DELETE /v1/policy` resets; base OOF metrics never change; responses flag `policy_overridden`.
- **Reports:** startup-loaded allowlist dict; cached JSON; gzip; 404 for absent names.
- **Health:** `/healthz` liveness + runtime/model/policy metadata; `/readyz` 503 until warm.
- **Metrics:** `/metrics` Prometheus (single worker; low-cardinality labels).

## 7. Serving runtime

- **Models:** per-model directories `artifacts/models/{baseline,tuned}/` containing `onnx/`,
  `tokenizer/`, `active_model.json`; policy at `artifacts/policy/routing_policy.{tuned,baseline}.json`.
- **Runtime resolution:** `RUNTIME_MODE=auto` reads `selected_runtime` from `active_model.json`;
  explicit modes fail fast if files are missing. `pytorch` mode exists only in the local bench
  image for FP32 comparison.
- **Tokenization:** Rust `tokenizers` loaded from `tokenizer.json`; batch encode; max_length
  and padding from `active_model.json` (`tokenization`), dynamic padding to longest in batch.
- **Micro-batcher (default OFF):** per-model `asyncio.Queue` + worker; 15 ms window; max 24;
  dedicated single-thread executor; bounded queue → 503 `OVERLOADED`; drained on shutdown.
  Enabled only if k6 shows throughput gain without p95 regression.
- **SQLite:** single serialized writer; short-lived connections closed before Volume commits;
  `journal_mode=DELETE` default on Modal Volume (WAL only if smoke-tested), `busy_timeout=5000`,
  foreign keys on; throttled async commits for predictions, immediate for feedback; routing
  never fails if storage is unavailable.
- **Dev stub:** `INFERENCE_STUB=true` for unit tests/frontend dev only; never in deployed builds.

## 8. Frontend architecture (Lane 3)

- Vite 8 + React 19 + TS 7 + Tailwind v4 + shadcn/ui (Radix) + Recharts 3; hash-based tabs.
- **Triage:** verdict strip first (predicted intent · calibrated confidence · review
  recommendation + `needs_review`), then Top-3 bars, signal chips, plain-English rationale,
  Confirm/Override, 5 presets verified on `val`, Baseline toggle labelled "Vanilla fine-tune
  (Rung 0, raw softmax)".
- **Batch:** RFC 4180 CSV/JSON upload or paste, column mapping/aliases (event-day files),
  chunked requests, scored summary when labels exist, unscored distributions otherwise,
  injection-safe export (CSV cells starting `= + - @` neutralized), event-day card when
  `event_input_summary` exists.
- **Evidence & Scale (lazy-loaded):** KPI cards with CIs, Fine-tuning evidence (ladder + loss
  curves + augmentation examples), reliability diagram, risk–coverage, Policy Workbench
  (presets, cost/threshold/energy sliders, apply-to-live + reset, diff, stability bands), OOS
  detector comparison, confused-pair diff, error taxonomy + failure gallery, k6 chart, volume
  calculator with formulas.
- **Data access:** runtime fetch of `/v1/reports/*` and synced `/contracts/*.json`; `policyMath.ts`
  mirrors the Python router formulas, verified against a shared `precedence_cases.json` fixture.
- **States:** loading, empty, error, offline, API-down; "MOCK DATA" ribbon in dev build only;
  runtime provenance from `/healthz`.

## 9. Deployment topology (Lane 4)

- **Primary live stage:** local Docker Compose — Nginx (non-root, Vite `dist/`) on `:3000`,
  FastAPI ONNX on `:8000`, named `sqlite_data` volume, read-only `./artifacts:/artifacts:ro`,
  healthchecks. Optional Cloudflare Quick Tunnel backup.
- **Cloud backend:** Modal `@modal.asgi_app()` wrapper, `max_containers=1`, `min_containers=0`
  except Saturday eval; read-only artifacts Volume + RW feedback Volume; `@modal.concurrent`;
  preemptible, region unset.
- **Cloud frontend:** Vercel static deployment from `frontend/dist/` with `vercel.json` SPA
  rewrites and headers; `VITE_API_BASE_URL` baked at build (rebuild if Modal URL changes).
- **Benchmarks:** k6 v2 (`handleSummary`) against local Compose per mode — PyTorch FP32 bench
  image, ONNX INT8, ONNX INT8 + micro-batching — sequentially with `FEEDBACK_STORAGE=disabled`.
- **Stretch obs:** not run (LGTM+Alloy skipped); `/metrics` + structured logs + Modal built-in
  metrics are core.

## 10. Toolchain versions (verified 2026-12-24)

| Area | Pins / notes |
|---|---|
| Python | 3.11 images; local 3.14 may lack wheels → use Docker/venv |
| Stack A (ML/export) | `transformers==4.57.6`, `optimum==2.1.0`, `optimum-onnx[onnxruntime]==0.1.0`, `onnx==1.24.0`, `tokenizers==0.22.2`, `torch==2.10.0` (CPU index), `datasets==4.5.0`, `accelerate==1.16.0` |
| Stack B fallback | native `transformers 5.x`, `torch.onnx.export(dynamo=True)`, `onnxruntime.quantization.quantize_dynamic`, no optimum |
| Backend | `fastapi==0.168.4`, `starlette==1.11.2`, `pydantic==2.14.4`, `uvicorn==0.58.0`, `onnxruntime==1.32.0`, `numpy==2.4.0`, `prometheus-client==0.27.0`, `python-multipart==0.0.37` |
| Frontend | Node 26, Vite 8.4.6, React 19.3.1, TypeScript 7.1.2, Tailwind 4.3.5, shadcn CLI 4.24.1, Recharts 3.11.3, lucide-react 1.96.0 |
| Infra | Modal SDK 1.7.x (SPEC 1.5.x APIs valid), k6 v2.4.0, Docker Compose v2, GitHub Actions (checkout/setup-node/setup-python latest majors) |

Versions are pins to verify at install; record `pip freeze`/lockfiles in every artifact manifest.
