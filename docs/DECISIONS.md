# Decisions & Grilling Record

**Locked:** 2026-12-24 (IST) · **Method:** structured decision questionnaire (T3 Code) covering
four rounds; every question offered alternatives with a recommendation. All choices below are
the user's confirmed answers unless marked "recommended accepted".

## 1. Locked decisions

| ID | Decision | Choice | Why / consequence | ADR |
|---|---|---|---|---|
| D1 | Starting assets | Public `distilbert/distilbert-base-uncased` + `PolyAI/banking77`; no organiser checkpoint/splits/scores; we fine-tune ourselves | Organiser clarification supersedes earlier "supplied checkpoint" wording; baseline becomes our Rung 0 vanilla fine-tune | [0002](adr/0002-public-base-and-own-baseline.md) |
| D2 | Split protocol | Stratified 90/10 from BANKING77 train (seed 42): `val` ≈1,000 selection only; `train_fit` ≈9,003 with 5-fold OOF for calibration/thresholds/gallery; **official test 3,080 sealed**, scored once post-freeze | Max training data with clean selection + leak-free reporting; tests enforce | [0003](adr/0003-three-role-split-protocol.md) |
| D3 | Baseline recipe | Rung 0 vanilla fine-tune: AdamW 2e-5, linear no warmup, 3 epochs, batch 32, max_length 128, seed 42, no LLRD/LS/R-Drop/weights/aug; each rung trains from pretrained base | Fair, reproducible comparator; max_length 128 covers 100% of train tokens (max 98) | [0002](adr/0002-public-base-and-own-baseline.md) |
| D4 | Soup policy | Benchmark best single fold, Uniform Soup and Greedy Soup on `val`; ship single unless soup wins by a paired-bootstrap-significant margin without ECE regression; require leakage-free nested cross-fitting for ensemble calibration, otherwise retain the eligible single-model path | Avoid validation overfitting and calibration leakage while preserving reproducible model selection | [0004](adr/0004-single-model-tie-rule-and-lofo-calibration.md), [0016](adr/0016-leakage-free-ensemble-calibration.md) |
| D5 | Policy form | Explainable 3-gate router (p1/margin/entropy) + Energy OOS guardrail + cross-queue check, thresholds cost-optimized on OOF (CM-TO) with nested CV; Bayes expected-cost diagnostic (not shipped) | Keeps contract/UI explainability while adding cost optimization evidence | [0005](adr/0005-three-gate-cost-optimized-router.md) |
| D6 | OOS protocol | Energy threshold = 95th percentile OOF energy (raw logits, T=1; sweep 0.90–0.99); ≥200-row source-tagged synthetic probe (far + near), split calib/eval; bake-off Energy/MaxLogit/MSP/entropy/margin; no Mahalanobis | No external OOS data; honest directional evidence; avoids magic threshold | [0006](adr/0006-oof-quantile-energy-oos-guardrail.md) |
| D7 | NL-DW | Gated, human-inspected exploratory ablation: inspect top 1–3% OOF-loss rows, downweight 0.3–0.5 never delete, control run, evaluate on val; report even if neutral | Prevents silently hurting tail classes; renames "Option B" | [0007](adr/0007-nl-dw-gated-ablation.md) |
| D8 | API contract changes | Add explicit judged fields (`predicted_intent`, `confidence`, `review_recommendation`, `needs_review`); tier from predicted top-1 queue; cross-queue rule adds `p1 < assist_min_p1 → HUMAN_ESCALATE`; OOS/conflict return top-1 queue/tier; per-model `active_model.json` + `routing_policy.{tuned,baseline}.json`; canonical reports incl. `k6_summary`; rename Option B → NL-DW/CM-TO | Matches organiser's judged outputs and fixes edge-case ambiguity; contracts v1.0.0 | [0008](adr/0008-onnx-export-gate-and-contract-v1.md) |
| D9 | Cost matrix & stats | Defaults 10/3/1 (HIGH/MED/LOW), 8, 0.5, 1.0 in agent-touch units; ±2×/±5× sensitivity; 10k-resample paired bootstrap CIs + exact McNemar; LS 0.05; energy quantile 0.95 | Standard, explicit assumptions; honest significance | [0005](adr/0005-three-gate-cost-optimized-router.md) |
| D10 | API limits & batching | `MAX_TEXT_LEN=2000`, batch ≤500, body/CSV ≤5 MiB; micro-batching default OFF (claim only if k6 proves gain) | Balanced hackathon safety; avoids unproven latency claim | [0009](adr/0009-platform-agnostic-fastapi-and-privacy-defaults.md) |
| D11 | Privacy defaults | `STORE_TEXT=false`; no raw text in logs/errors/reports; note ≤500 stored; 30-day retention; `make demo-reset`; public `/docs`; PUT policy open but validated/bounded/versioned; optional `ADMIN_TOKEN`; CORS allowlist; rate limits | Fintech trust; demo-only posture | [0009](adr/0009-platform-agnostic-fastapi-and-privacy-defaults.md) |
| D12 | Frontend hosting | Vercel only (Cloudflare Pages config dropped); Modal backend; local Docker Compose primary live stage | User choice; single path for CORS/runbook | [0010](adr/0010-vercel-modal-local-compose.md) |
| D13 | Artifact handoff | GitHub Release assets + `MANIFEST.sha256` + fetch script; no Git LFS; weights gitignored | Avoids LFS quota and bloated git history | [0011](adr/0011-github-release-artifacts.md) |
| D14 | Stretch scope | Core-first; skip LGTM+Alloy, live ticket simulator, SupCon Rung 5, Mahalanobis; include cheap P1 (dark mode, event card, policy workbench, fine-tuning evidence) | Revised rubric emphasizes working prototype + fine-tuning evidence + explanation/limits | [0013](adr/0013-core-first-skip-heavy-stretch.md) |
| D15 | Docs deliverable | Full `docs/` set + root README/GLOSSARY/LICENSE/NOTICE; **no PRD.md/SPEC.md committed**; IntentFit overview + organiser clarification documented in `PROJECT_OVERVIEW.md` | Single source of truth in repo without stale drafts | [0014](adr/0014-docs-without-prd-spec.md) |
| D16 | ML toolchain | Stack A pinned primary (`transformers==4.57.6`, `optimum==2.1.0`, `optimum-onnx==0.1.0`, `onnx==1.24.0`, `tokenizers==0.22.2`, `torch==2.10.0` CPU); Stack B fallback (native transformers 5.x + `torch.onnx.export` + ORT `quantize_dynamic`) | Verified dependency incompatibilities; documented in ADR | [0008](adr/0008-onnx-export-gate-and-contract-v1.md) |
| D17 | Commit-size hook | Agent-agnostic guard versioned at `.githooks/pre-commit` + `scripts/install-hooks.sh`; <600 lines and <20 files; pushed to origin; no AI-tool collaborator attribution anywhere | Works for every contributor/agent; no attribution to specific agents | [0012](adr/0012-agent-agnostic-commit-guard.md) |
| D18 | Repo metadata | MIT LICENSE + NOTICE (DistilBERT Apache-2.0; BANKING77 CC-BY-4.0 + Casanueva 2020); `.gitignore`/`.gitattributes`/`.env.example`; pre-existing local config files left untouched and untracked | Clean public repo without touching local config | — |
| D19 | Quantisation routing stability | Preserve the existing INT8 parity gate, verify FP32 classification head, runtime-specific OOF calibration and matched routing-decision diagnostics | Detect operational routing changes hidden by aggregate classification metrics | [0015](adr/0015-quantisation-routing-stability.md) |
| D20 | Leakage-free ensemble calibration | Nested cross-fitting for eligible ensembles, single-model fallback when unavailable, disjoint training and calibration manifests | Prevent calibration leakage while retaining the existing model-selection rule | [0016](adr/0016-leakage-free-ensemble-calibration.md) |
| D21 | Split manifest delivery | Deterministic regeneration during setup from pinned dataset revision, config, and seed 42; tracked `contracts/splits.json` holds the recipe + expected SHA-256 hashes only (IDs null); complete manifest generated at gitignored `artifacts/splits.json`, verified fail-fast against tracked hashes; contract v1.1.0 | Avoids hook bypass and Release timing dependency; reproducible from public pinned data; hash drift caught before training | [0018](adr/0018-split-manifest-deterministic-regeneration.md) |
## 2. Grilling record (rounds)

**Round 1 — Foundations**
- Split protocol: **90/10 stratified (Recommended)** accepted.
- Soup/calibration: **Single unless soup clearly wins (Recommended)** accepted.
- Baseline: **Standard vanilla, max_length 128 (Recommended)** accepted.
- "GrailMIS skill" clarified as **`grill-with-docs`** (grilling + domain-modeling → ADRs/glossary).

**Round 2 — Routing, OOS, label noise, contract**
- Policy form: **3-gate + cost opt + Bayes reference (Recommended)**.
- OOS protocol: **OOF quantile + synthetic probe (Recommended)** (no Mahalanobis add-on).
- NL-DW: **Gated exploratory ablation (Recommended)**.
- API contract: **Accept all as recommended** (judged fields, tier/edge semantics, per-model files,
  renames, canonical report names → `k6_summary`).

**Round 3 — Privacy, hosting, scope, artifacts**
- Privacy: **Privacy-by-default (Recommended)**.
- Hosting: **Vercel only** (user choice; not the "both configs" recommendation).
- Stretch: **Core-first, skip heavy stretch (Recommended)**.
- Artifacts: **GitHub Release + sha256 (Recommended)**.

**Round 4 — Docs, defaults, accounts, IntentFit overview**
- Docs scope: **Full docs, no PRD/SPEC files** (user choice; PRD/SPEC stay attachments).
- Technical defaults: **Balanced defaults (Recommended)**.
- Accounts: GitHub push/Releases/Actions, Modal + credits, Kaggle T4x2/Colab, Vercel — all ready.
- IntentFit overview: user pasted the overview text; reconciled in `PROJECT_OVERVIEW.md` §2
  (original supplied-asset wording superseded by the later clarification).

**Round 5 — Confirmation**
- Lock & write docs: **Yes**.
- ML toolchain: **Stack A primary, Stack B fallback (Recommended)**.
- Repo files: user asked to make the commit-size hook agent-agnostic, push it, and avoid
  attributing/tagging any AI tool as a collaborator anywhere. Implemented: `.githooks/pre-commit`,
  `scripts/install-hooks.sh`, `AGENTS.md`, hook installed and pushed; repo config left untouched.

## 3. ADR index

ADRs live in [`docs/adr/`](adr/) and follow a short format. Each records a decision that is
hard to reverse, surprising without context, and chosen among real alternatives.

| ADR | Title |
|---|---|
| [0001](adr/0001-contract-first-monorepo.md) | Contract-first monorepo with four parallel lanes |
| [0002](adr/0002-public-base-and-own-baseline.md) | Public DistilBERT base and our own Rung 0 baseline |
| [0003](adr/0003-three-role-split-protocol.md) | Three-role split protocol: val, OOF train_fit, sealed test |
| [0004](adr/0004-single-model-tie-rule-and-lofo-calibration.md) | Single-model tie rule and LOFO-soup calibration |
| [0005](adr/0005-three-gate-cost-optimized-router.md) | Three-gate cost-optimized router with Bayes diagnostic |
| [0006](adr/0006-oof-quantile-energy-oos-guardrail.md) | OOF-quantile Energy OOS guardrail and synthetic probe |
| [0007](adr/0007-nl-dw-gated-ablation.md) | NL-DW as a gated exploratory ablation |
| [0008](adr/0008-onnx-export-gate-and-contract-v1.md) | ONNX FP32/INT8 gate, per-model artifacts, Stack A pins, contract v1 |
| [0009](adr/0009-platform-agnostic-fastapi-and-privacy-defaults.md) | Platform-agnostic FastAPI, SQLite single-writer, privacy defaults |
| [0010](adr/0010-vercel-modal-local-compose.md) | Vercel static frontend, Modal backend, local Compose primary stage |
| [0011](adr/0011-github-release-artifacts.md) | GitHub Release artifacts with SHA-256, no Git LFS |
| [0012](adr/0012-agent-agnostic-commit-guard.md) | Agent-agnostic versioned commit-size guard |
| [0013](adr/0013-core-first-skip-heavy-stretch.md) | Core-first delivery and skipped heavy stretch items |
| [0014](adr/0014-docs-without-prd-spec.md) | Docs in docs/ without committing PRD/SPEC drafts |
| [0015](adr/0015-quantisation-routing-stability.md) | Quantisation routing stability and runtime-specific calibration |
| [0016](adr/0016-leakage-free-ensemble-calibration.md) | Leakage-free ensemble calibration |
| [0017](adr/0017-frontend-ts7-vitest-and-dockerfile-contracts.md) | Frontend TS 7 vitest config exclusion and optional contracts bind-mount |
| [0018](adr/0018-split-manifest-deterministic-regeneration.md) | Split manifest delivery by deterministic regeneration with tracked hashes |
## 4. Change control

A locked decision changes only by adding a new ADR (or superseding an existing one) and updating
this table + affected docs/contracts. Contract-visible changes bump `contract_version` and update
`contracts/CHANGELOG.md` plus mocks/schemas.
