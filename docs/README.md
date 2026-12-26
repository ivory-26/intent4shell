# Documentation Index

Project documentation for **IntentFit / intent4shell**. Start with the root
[`README.md`](../README.md) for the 60-second overview, then use this index.

| Document | What it answers | Read when |
|---|---|---|
| [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) | What problem we solve, organiser constraints, locked stack, success metrics, timeline | First |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design, lanes, data flow, request lifecycle, deployment topology | Before writing code |
| [CONTRACTS.md](CONTRACTS.md) | Frozen API/schema names, routing semantics, reason codes, artifact layout, env vars | Before touching `contracts/`, backend, or UI |
| [EVALUATION.md](EVALUATION.md) | Splits, baseline recipe, rungs, metrics/formulas, cost model, OOS, k6, pre-registered targets | Before any training or reporting |
| [MODEL_CARD.md](MODEL_CARD.md) | Intended use, data, training protocol, metrics (measured: sealed test; val/OOF diagnostics), limitations, ethics | Before publishing |
| [DECISIONS.md](DECISIONS.md) | Decision log (grilling record) and ADR index | When wondering "why this way?" |
| [adr/](adr/) | Short architecture decision records | Same |
| [LIMITATIONS_AND_FAILURES.md](LIMITATIONS_AND_FAILURES.md) | Honest limitations, failure families, gallery rules, claims we refuse to make | Before writing any claim |
| [RUNBOOK.md](RUNBOOK.md) | Setup, training/export, local Compose, Modal, Vercel, k6, freeze, Saturday ops, rollback | During build and on event days |
| [CI.md](CI.md) | GitHub Actions CI workflow, branch protection on `main`, local Makefile equivalents, secret boundary | Before pushing or changing CI/repo checks |
| [EVENT_DAY_DATA.md](EVENT_DAY_DATA.md) | Ingesting organiser-provided validation data: formats, aliases, outputs, provenance | Friday tests and Saturday |
| [SECURITY_PRIVACY.md](SECURITY_PRIVACY.md) | Threat model, caps, rate limits, privacy defaults, SQLite reliability, headers | Before exposing any URL |
| [API_EXAMPLES.md](API_EXAMPLES.md) | Endpoint catalogue and curl examples with target payloads | When calling or testing the API |
| [FAQ.md](FAQ.md) | Likely judge questions and honest one-line answers | Demo rehearsal |
| [DEMO_SCRIPT.md](DEMO_SCRIPT.md) | Timed pitch, five Triage presets, self-serve walkthrough, failure playbook, proof map | Demo prep |
| [ROADMAP.md](ROADMAP.md) | Prioritized backlog (P0/P1/P2/DND) and optimization opportunities | Planning and cut-line calls |
| [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) | Freeze checklist, release steps, Saturday ops | Thursday through Saturday |
| [RELEASE.md](RELEASE.md) | `v1.0-freeze` tag and Release assets: ML handoff, packaging, publish and verify commands | Before the freeze |
| [SEALED_TEST_RESERVATION.md](SEALED_TEST_RESERVATION.md) | Single cross-machine sealed-test claim: store, record schema, claim/complete/fail/recovery | Before the sealed test pass |
| [SATURDAY_RUN_SHEET.md](SATURDAY_RUN_SHEET.md) | Saturday operator sheet: warm-up, `min_containers` flip, live window, shutdown | Saturday 26 Dec |
| [RETRO_TEMPLATE.md](RETRO_TEMPLATE.md) | Post-event retrospective template | After the event |
| [RETRO.md](RETRO.md) | Filled retrospective for the 26 Dec 2026 event | After the event |
| [PR_REVIEW_BOT.md](PR_REVIEW_BOT.md) | Automated OpenCode Go PR review: secret setup, pinned model, checks, trust boundary, troubleshooting | Before opening PRs |
| [assets/](assets/) | Index of charts rendered from report JSONs and screenshots of the live build | Before final freeze |

Root-level references: [`README.md`](../README.md), [`GLOSSARY.md`](../GLOSSARY.md),
[`AGENTS.md`](../AGENTS.md), [`NOTICE.md`](../NOTICE.md), [`LICENSE`](../LICENSE).

> **Status:** documentation and design locked on 2026-12-24. Metrics and any result tables
> are marked **PENDING** until the pipeline writes `artifacts/reports/*.json`. Never fill a
> PENDING cell by hand — copy it from the generated report and cite the split.
