# Roadmap, Feature Backlog & Optimizations

Research-informed plan locked 2026-12-24. **Rules:** P0 ships before anything else; P1 only after
core is green; P2 is stretch and defaults OFF; DND is never done. All work obeys the
agent-agnostic commit guard (<600 lines, <20 files per commit).

## 1. P0 — must land before freeze

### Lane 1 — ML / evaluation (`ml/`, `artifacts/`)
- [ ] Contracts-consuming data audit; write tracked `contracts/splits.json` (recipe + expected
      SHA-256 hashes; IDs null), `label_map.json`, `queue_map.json` (all 77 exact labels), verify
      counts/sizes/duplicates/leakage; regenerate complete `artifacts/splits.json` (gitignored)
      and verify tracked hashes fail-fast (ADR-0018).
- [ ] Rung 0 vanilla baseline trained on `train_fit`, documented recipe + `training_log.json`.
- [ ] Fast ablation ladder Rungs 1–4 on `train_fit`→`val` with loss curves, configs, seeds,
      `augmentation_report.json` (≥10 before/after examples).
- [ ] LS × OOS-AUROC mini-ablation before locking Rung 1.
- [ ] Full 5-fold OOF for Rung 0 + winning rung; LOFO-soup OOF if a soup ships; soup tie rule.
- [ ] Temperature, energy quantile (0.95 default), CM-TO thresholds (nested CV, bootstrap),
      Bayes diagnostic; per-model `routing_policy.{tuned,baseline}.json`.
- [ ] OOS synthetic probe ≥200 rows (far + near), source-tagged, `probe_calib`/`probe_eval`;
      signal bake-off (Energy/MaxLogit/MSP/entropy/margin).
- [ ] Error taxonomy + failure gallery (≥10 OOF examples); NL-DW gated experiment + audit.
- [ ] Paired bootstrap CIs (10k) + McNemar; pre-registered targets pass/fail; single sealed-test
      evaluation after freeze.
- [ ] Export baseline + tuned ONNX FP32 + dynamic INT8; parity gate on `val`; manifest sha256.
- [ ] Unit tests: split integrity, label strings, formulas, gate boundary, report schemas.

### Lane 2 — backend (`backend/`)
- [ ] Implement all routes + judged fields (`predicted_intent`, `confidence`,
      `review_recommendation`, `needs_review`) and per-model policy/active_model loading.
- [ ] Router precedence (OOS → cross-queue → tier gates) + reason-code enum; shared golden
      `precedence_cases.json`; per-model thresholds; startup assertions + warmup.
- [ ] ONNX Runtime + Rust tokenizers with parity check; `INFERENCE_STUB` dev mode; auto runtime
      resolution; `backend/app/` import-ban test.
- [ ] Async micro-batcher (default OFF) with bounded queue/drain/timeouts.
- [ ] SQLite single-writer store: persist predictions at route time, feedback validation/idempotency,
      `STORE_TEXT=false`, retention, reset; async Volume commit hook; disabled mode.
- [ ] Batch JSON/CSV aliases + limits + per-item errors; policy overlay PUT/DELETE; report
      allowlist (incl. `training_log`, `augmentation_report`, `event_input_summary`) + gzip.
- [ ] Caps/rate limits/CORS/security headers; 422 no-echo handler; `/healthz`, `/readyz`,
      `/metrics`, `/docs`; structured no-PII logs.
- [ ] Tests: precedence table, caps, traversal, feedback, overlay bounds, import ban, parity.

### Lane 3 — frontend (`frontend/`)
- [ ] Scaffold Vite 8/React 19/TS 7/Tailwind 4/shadcn/Recharts 3; TS paths only
      (`import.meta.dirname`); sync contracts to `public/contracts/`.
- [ ] Triage hero: verdict strip (predicted intent · calibrated confidence · review
      recommendation · needs_review), Top-3 bars, signal chips, rationale, Confirm/Override,
      5 verified presets, Baseline toggle ("Vanilla fine-tune (Rung 0, raw softmax)").
- [ ] Batch: CSV/JSON/paste, RFC 4180 parsing, column aliases, chunking, scored/unscored summary,
      review-queue preview, injection-safe export; event-day card when report exists.
- [ ] Evidence & Scale (lazy-loaded): KPI CIs + provenance, fine-tuning evidence (ladder, loss
      curves, augmentation examples), reliability, risk–coverage, Policy Workbench (presets,
      sliders, apply-to-live/reset, diff), OOS comparison, confused-pair diff, taxonomy/gallery,
      k6 chart, volume calculator.
- [ ] Hash tabs; loading/empty/error/offline states; a11y (contrast AA, keyboard, labels);
      dark mode; responsive; no purple gradients; no hardcoded numbers.
- [ ] Build + Vitest policyMath parity, typecheck; Vercel config/deploy; screenshots.

### Lane 4 — infra / release (`infra-eval/`, `.github/`, root)
- [ ] Slim prod Dockerfile (no torch), bench Dockerfile, Compose core with healthchecks/limits;
      bench profile; `.dockerignore`; non-root.
- [ ] Modal wrapper (per-model volumes, CORS, `max_containers=1`, `min_containers=0`),
      `upload_artifacts.sh` layout assertions, `fetch_artifacts.sh`.
- [ ] k6 v2 `handleSummary` script + 3-mode sequential runner + merge to `k6_summary.json` (tooling in #21; measured run pending artifacts).
- [ ] Vercel config + deploy with live `VITE_API_BASE_URL`; exact CORS origin.
- [ ] CI: contracts, backend pytest, ML unit, frontend typecheck/build (<6 min); branch/main jobs.
- [ ] Makefile targets, preflight, `docs-check`; Release asset + manifest; runbook verified.

### Docs / release
- [x] Docs lock (this repo): README, docs set, glossary, ADRs, decision log, event-day guide.
- [ ] Fill PENDING result cells from reports; final screenshots; sign checklist; tag + Release.

## 2. P1 — high ROI if P0 green

- Dark mode (default follow system) with contrast pass; print stylesheet for Evidence.
- Fine-tuning evidence polish: per-epoch loss curves, config table, augmentation examples in UI.
- Policy presets (Conservative / Balanced / Throughput) + policy diff view + apply-to-live.
- Per-class F1 delta table; cost sensitivity heatmap; predicted-tier × true-tier misroute cross-tab.
- Copy-as-JSON / copy-curl in Triage; shareable hash state (`#/evidence?preset=...&vol=...`).
- Optional 2nd seed on fast splits for seed-noise bounds; optional FGM embedding perturbation if
  quick and clearly documented.
- Optional public external OOS eval-only split (license/time permitting; labelled).
- Event-ingest CLI polish; Batch column-mapping UI; downloadable example CSV.

## 3. P2 — stretch / skipped by default

| Item | Status | Notes |
|---|---|---|
| SR-4 Mahalanobis OOS comparison | **Not planned** | Only if everything else green and time remains; would add embedding dump + centroid fit |
| SR-2 Rung 5 SupCon | **Not run** | Record `status: not_run`; never imply result |
| SR-3b Live ticket-stream simulator | **Skipped** | Animation distracts from evidence; label SIMULATED if ever added |
| SR-1 Grafana + Prometheus + Loki + Tempo + Alloy | **Skipped** | Heavy on 8 GB laptop; `/metrics` + `/healthz` + structured logs remain core |
| Micro-batching enabled by default | **Off** | Only claim if k6 shows throughput gain without p95 regression |

Stretch gate: no stretch starts unless core checks (artifacts, preflight, live URL, evidence,
README/docs, CI, backup) are green at Fri 17:30; any stretch merges only before 19:00.

## 4. Cut-line (if behind schedule)

Drop in this order: Greedy Soup → micro-batching → live policy apply (keep sliders) → F1
per-class table → dark mode. **Never drop:** baseline Rung 0, split integrity, calibration + CIs,
3-way routing, Triage + release logic, Batch upload/export, real JSON reports, README/docs, CI,
privacy defaults. If a run is skipped, record `not_run`/`null` honestly.

## 5. Optimizations adopted from research

1. **Contract-first freeze** (60–90 min) with golden precedence fixture shared by Python + TS.
2. **Pinned era-matched Stack A** (`transformers 4.57.6` + `optimum 2.1.0` + `optimum-onnx 0.1.0`
   + `tokenizers 0.22.2` + `torch 2.10.0` CPU) with Stack B fallback; avoids transformer/optimum
   and datasets/hub conflicts; `tokenizers 1.0.0` avoided.
3. **Leak-proof three-role split** (val selection / OOF fitting / sealed test) enforced by tests.
4. **LOFO-soup OOF calibration** so a shipped soup's temperature/thresholds match its logits;
   single-model tie rule avoids soup overfitting.
5. **Expected-cost CM-TO with nested CV + bootstrap stability** and Bayes diagnostic; cost
   components separate; ±2×/±5× sensitivity; true-tier harm vs predicted-tier bucket fixed.
6. **Energy threshold from OOF quantile** (not a magic number) + disjoint probe halves +
   multi-signal bake-off; LS×OOS check.
7. **Model soup only if significant**; no numerical chasing below practical significance.
8. **Static Vercel build with synced contracts**; lazy-loaded Evidence tab (saves ~120 kB gz on
   first load); worker/memoized policyMath; gzip/precompressed reports.
9. **Backend hardening** (caps, token buckets, 422 no-echo, allowlist reports, WAL/DELETE smoke
   test, async throttled Volume commits, bounded batcher, startup assertions, no-torch prod).
10. **Modal cost discipline** ($0.33–$0.66 window; flip `min_containers` Saturday; verify
    workspace credits; no redeploy during eval; single-writer volume).
11. **k6 v2 `handleSummary()`** + sequential modes + measured-vs-projected capacity math.
12. **Training-evidence bundle** (per-epoch logs, loss curves, configs, augmentation examples)
    and **judged-output API fields** front-and-center in contract/UI.
13. **Privacy-by-default** with hashed metadata, no raw text, notice + retention + reset.
14. **Agent-agnostic commit hook** versioned in `.githooks/` + installer + AGENTS.md, pushed.
15. **Docs as evaluator landing**: README For-Evaluators, proof map, failure gallery, FAQ,
    limitations, pre-registered targets, single number source of truth.
