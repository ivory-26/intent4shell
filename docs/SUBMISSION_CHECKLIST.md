# Submission Checklist

All times IST (HH:MM). No AI-tool co-author tags in commits or docs.

**How to sign.** Fill each sign-off row with the time (IST `HH:MM`), your initials and an evidence
pointer: a URL, a file path, a commit sha or an artifact sha256. Tick a box only after verifying
its evidence; an item without evidence stays unticked. Unsigned items at freeze are listed as
pending, not ticked. Every sign-off cell stays blank (`____`) until a human records it.

> [!NOTE]
> **Status on Sat 26 Dec (issue #25 closeout):** the tag, Release assets, P3 addendum, Modal
> non-stub deploy and Vercel production deploy have evidence (Release record below). The official
> `test` pass ran once (reservation `bd78d8c2...`) and its addendum is published. The phone check of the Vercel site
> (C7) was waived by the repository owner on 26 Dec; automated live checks stand in its place.
> The Saturday `min_containers=1` flip (F2) was not run. Boxes stay unticked until a human signs.
**Freeze handoff.** `ivory-26` owns the final freeze, the annotated `v1.0-freeze` tag, the Release
publication and the single sealed-test reservation. Lane 1 hands off the final `main` SHA,
per-model `active_model.json` hashes, unchanged policy hashes, `MANIFEST.sha256`, the split hash
and `test_eval_count == 0` before tagging. Selected release runtime: `onnx_fp32` for both models, per the issue #6 maintainer confirmation (comment 8073272034); the INT8 parity gate result is recorded separately.

**Evidence tooling.** `make verify` runs `make hooks-check`, `make docs-check` and
`make contracts-check`. Preflight reports: `infra-eval/preflight.sh --out <file>`. Release assets:
`infra-eval/deploy/package_artifacts.sh`, `infra-eval/deploy/verify_artifacts.py --layout --strict`,
`infra-eval/deploy/fetch_artifacts.sh`. Release scripts (plain paths; these may land after this
checklist): `python scripts/release/hygiene_audit.py`, `scripts/release/freeze_release.sh` (dry-run
prechecks first, `--execute` only after approval), `scripts/release/verify_release.sh`
(post-publish download and SHA-256 verification), `python scripts/release/check_live_sha.py`
(README, live `/healthz` and header sha match the tag).

## Release record

Record the observed values; leave every cell `____` until then.

| Field | Value | Recorded by (initials) | Time (IST) |
|---|---|---|---|
| Main commit sha (tagged) | `f7dcaf94017660fff54b3f20b3d004b767f5a805` (#44 merge) (#25 evidence posted 12:23 IST; unsigned) | ____ | ____ |
| README `Freeze commit:` line added (docs-only commit sha) | `f1d8d04d8e5836ae4adf088750c547a7b07318d5`, merged via #81 as `9c1a102` (#25 evidence posted 13:21 IST; unsigned) | ____ | ____ |
| Tag name (expected: `v1.0-freeze`) | `v1.0-freeze` (annotated, tagger ivory-26) (#25 evidence posted 12:23 IST; unsigned) | ____ | ____ |
| Tag object sha (annotated) | `1d1aa42ae178f586a23c367577dda88808c145a7` (#25 evidence posted 12:23 IST; unsigned) | ____ | ____ |
| CI run URL (green) | https://github.com/ivory-26/intent4shell/actions/runs/51911640855 (push, `f7dcaf9`, success) (#25 evidence posted 12:22 IST; unsigned) | ____ | ____ |
| Release URL (title `v1.0-freeze-artifacts`) | https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze (#25 evidence posted 12:23 IST; unsigned) | ____ | ____ |
| `artifacts.tar.gz` sha256 | `60b8e80bbb96b2209ff3f61ceaa82fb31f62c3e3b35f9c18080d1e1feaa1de71` (743,003,491 B) (#25 evidence posted 12:23 IST; unsigned) | ____ | ____ |
| `MANIFEST.sha256` sha256 | `aa49a76d69528b3034f0026403a75a6bc92014dca0e284e056defa6f51c55840` (#25 evidence posted 12:23 IST; unsigned) | ____ | ____ |
| P3 addendum (`reports-addendum-p3.tar.gz`) sha256 | `6c266f9a8a8cb2df1c9c673539a0d4c2875cb2061719e2d8f479f5f7c7398d03`; `MANIFEST.addendum-p3.sha256` `a1275d7423ebe4ea7c224deb07f86f225f37be0387b8768ba376f36e93a9df8b` (#25 evidence posted 12:56 IST; unsigned) | ____ | ____ |
| Test addendum (`reports-addendum-test.tar.gz`) sha256 | `7ca69d48030597098f318651744d046cb27eb079e0bcfa1d856d9025ad187067` (18,734 B); `MANIFEST.addendum-test.sha256` `740d955617291afdd078b643f436185f83863efd7789ac44c495d1b953176db5`; download-back `sha256sum -c` OK (#25 evidence posted 14:45 IST; unsigned) | ____ | ____ |
| `active_model.json` sha256, baseline (runtime `onnx_fp32`) | `d46d3fae4bbf30e295164d9044bc5805e4959982ea5c97ef956f19f4425ef6db` (#25 evidence posted 11:41 IST; unsigned) | ____ | ____ |
| `active_model.json` sha256, tuned (runtime `onnx_fp32`) | `f9cfc180b28ccf2fc18db71fe723c019923abb40b01b5acdfce01dc75c0d2ce9` (#25 evidence posted 11:41 IST; unsigned) | ____ | ____ |
| Policy sha256, baseline (`routing_policy.baseline.json`) | `08213d8d6ffd8bd890f3000f2123ecb430f68ef9939355ef1cac9d3155f5fd68` (#25 evidence posted 11:41 IST; unsigned) | ____ | ____ |
| Policy sha256, tuned (`routing_policy.tuned.json`) | `d55a3fece6bebc85e3c1984fdd64135274d5b57d5ba833b71a52f1e1e9687e5c` (#25 evidence posted 11:41 IST; unsigned) | ____ | ____ |
| Split manifest hash | `7b3aaa22421e9d3c03b18e6f8f52bb387103b15b037f5a6e8bf1f487279c3081` (#25 evidence posted 11:41 IST; unsigned) | ____ | ____ |
| `test_eval_count` before sealed pass | 0 (both policy files) (#25 evidence posted 12:23 IST; unsigned) | ____ | ____ |
| `test_eval_count` after sealed pass | 1 (`eval_summary.json`, sealed-test guard state; `results_sha256` `8b4853b72c1c2ed0cd47be239868dcbff55e598c0a6e5ef93c281cd5c3a7671c`) (#25 evidence posted 14:17 IST; unsigned) | ____ | ____ |
| Sealed-test reservation id | `bd78d8c230336846288f69c4322d6d92395bf212` (`refs/tags/sealed-test/v1.0-freeze/claim`); `completed` tag object `b538ff44510b41eb6b77a2ee03251814b26c4bdd` (#25 evidence posted 14:17 IST; unsigned) | ____ | ____ |
| Modal API URL | https://karpesahil2007--intentfit-api.us-east.modal.run (#25 evidence posted 12:43 IST; unsigned) | ____ | ____ |
| Modal app name | `intentfit` (#25 evidence posted 12:43 IST; unsigned) | ____ | ____ |
| Vercel URL | https://intent4shell.vercel.app (#25 evidence posted 12:43 IST; unsigned) | ____ | ____ |
| `/healthz` `commit_sha` seen live | `f7dcaf94017660fff54b3f20b3d004b767f5a805` (#25 evidence posted 13:22 IST; unsigned) | ____ | ____ |
| Header sha seen on Vercel | `f7dcaf9401` (#25 evidence posted 13:22 IST; unsigned). The header reads Modal `/healthz`; since 14:36 IST the Vercel bundle itself is `main@82b0405` at the user's request, so the frontend no longer matches the tag | ____ | ____ |
| Preflight report path (local) | Not committed (local only); PASS 15/1 skip (`eval_summary.json`), #25 comment 8087666660 (#25 evidence posted 13:01 IST; unsigned) | ____ | ____ |
| Preflight report path (Modal) | Not committed (local only); PASS 15/1 skip (`eval_summary.json`), #25 comment 8087666660 (#25 evidence posted 13:01 IST; unsigned) | ____ | ____ |
| Preflight report path (`preflight_sat.txt`) | Not produced: the Saturday `min_containers=1` flip was not run (Modal stayed at 0) | ____ | ____ |

Values marked `(#25 evidence posted HH:MM IST; unsigned)` were copied from issue #25 by the closeout
pass; the time is when that evidence was posted. The `Recorded by` and `Time` cells stay blank
until the release captain records them.

## A. Repository and hygiene (throughout)

- [ ] `bash scripts/install-hooks.sh` run locally; `make hooks-check` passes.
- [ ] Every commit <600 changed lines and <20 files (hook passes; any `ALLOW_BULK_COMMIT=1` has a
      reason in the body).
- [ ] No secrets, `.env`, DB files, weights, raw event-day data, or research dumps committed.
- [ ] `git status` clean; `.gitignore`/`.gitattributes` present; `LICENSE`, `NOTICE.md`, `AGENTS.md`.
- [ ] CI green on `main` (contracts, backend tests, ML unit tests, frontend typecheck/build).
- [ ] `make docs-check` green; no broken links; no PENDING placeholders left in user-facing UI.

Hygiene evidence: `python scripts/release/hygiene_audit.py` (secrets, weights, DB files, research
dumps, `git status`, hook active, no AI-tool attribution); `make verify` covers `make hooks-check`,
`make docs-check` and `make contracts-check`.

| # | Item (short) | Time (IST) | Initials | Evidence (URL / path / sha) |
|---|---|---|---|---|
| A1 | Hook installed locally; `make hooks-check` passes | ____ | ____ | ____ |
| A2 | Commits <600 lines and <20 files; hook passes | ____ | ____ | ____ |
| A3 | No secrets, `.env`, DB files, weights, raw event-day data or research dumps committed | ____ | ____ | ____ |
| A4 | `git status` clean; ignore/attributes and license/notice/AGENTS files present | ____ | ____ | ____ |
| A5 | CI green on `main` (contracts, backend, ML, frontend) | ____ | ____ | ____ |
| A6 | `make docs-check` green; links valid; no PENDING placeholders in UI | ____ | ____ | ____ |

Section signed off by ____ at ____ IST.

## B. Evidence & artifacts (Fri 25 Dec 12:00–17:30)

- [ ] `contracts/splits.json` verified (seed 42, 90/10 + 5 folds, test sealed; compact recipe +
      expected SHA-256 hashes, IDs null); `artifacts/splits.json` (gitignored) regenerated
      deterministically and verified fail-fast against tracked hashes; CI asserts no test IDs
      in fit/selection manifests.
- [ ] Rung 0 baseline trained and documented; 5-fold OOF for baseline + shipped rung.
- [ ] `ablation_table.json`, `eval_summary.json`, `validation_logits.json`, `error_taxonomy.json`,
      `noisy_train_audit.json`, `training_log.json`, `augmentation_report.json` exist and
      validate against schemas; numbers match docs/README.
- [ ] OOS synthetic probe (≥200, far+near, source-tagged) split into calib/eval; bake-off done.
- [ ] ONNX FP32 + INT8 for baseline and tuned; gate on `val` recorded in `active_model.json`;
      per-model `routing_policy.{tuned,baseline}.json`; `MANIFEST.sha256`.
- [ ] Test split evaluated **once** after freeze; pre-registered targets pass/fail recorded.
- [ ] `artifacts/` uploaded to Modal read-only Volume (layout verified: `models/ policy/ reports/`).
- [ ] GitHub Release `v1.0-freeze-artifacts` attached to tag with weights/tokenizers/configs/
      reports + `MANIFEST.sha256`; `fetch_artifacts.sh` + `verify-artifacts` work.

Artifact evidence: `infra-eval/deploy/package_artifacts.sh`,
`infra-eval/deploy/verify_artifacts.py --layout --strict`,
`infra-eval/deploy/fetch_artifacts.sh`; manifest at `artifacts/MANIFEST.sha256`.

| # | Item (short) | Time (IST) | Initials | Evidence (URL / path / sha) |
|---|---|---|---|---|
| B1 | `contracts/splits.json` verified; `artifacts/splits.json` regenerated; no test IDs in fit/selection | ____ | ____ | ____ |
| B2 | Rung 0 baseline trained and documented; 5-fold OOF for baseline + shipped rung | ____ | ____ | ____ |
| B3 | Reports exist, validate against schemas; numbers match docs/README | ____ | ____ | ____ |
| B4 | OOS synthetic probe split calib/eval; bake-off done | ____ | ____ | ____ |
| B5 | ONNX FP32 + INT8 baseline/tuned; `val` gate in `active_model.json`; policies; manifest | ____ | ____ | ____ |
| B6 | Test split evaluated once after freeze; pre-registered targets recorded | ____ | ____ | `eval_summary.json` in `reports-addendum-test.tar.gz`, `test_eval_count` 1; targets: calibration, expected cost, Macro-F1, INT8 parity, OOS PASS; HIGH-tier safety FAIL (precision 0.9688 at coverage 0.8729, below 0.99) |
| B7 | `artifacts/` uploaded to Modal read-only Volume; layout verified | ____ | ____ | ____ |
| B8 | Release `v1.0-freeze-artifacts` attached to tag with manifest; fetch and verify work | ____ | ____ | ____ |

Section signed off by ____ at ____ IST.

## C. Product & serving (Fri 25 Dec 15:30–17:30)

- [ ] Local Compose up: backend healthy, Nginx SPA on `:3000`; `curl /healthz`, `/readyz` 200.
- [ ] Triage: 5 presets verified on `val`; judged outputs dominant; baseline toggle labelled
      "Vanilla fine-tune (Rung 0, raw softmax)"; Confirm/Override persists.
- [ ] Batch: labeled CSV scored, unlabeled CSV distributions + export (injection-safe), large
      file chunking, event-day aliases work.
- [ ] Evidence & Scale: every panel reads real JSON; CIs/provenance/split labels visible; policy
      sliders recompute cost/coverage; no placeholder numbers; failure gallery ≥10 OOF examples.
- [ ] `/docs` public; `/metrics` scrapes; health shows commit sha + artifact sha + base model +
      dataset + rung + active precision.
- [ ] Modal deployed with `min_containers=0`, `max_containers=1`; CORS verified from exact
      Vercel origin; feedback persists across container restart; `/v1/reports/k6_summary` works.
- [ ] Vercel frontend deployed with live `VITE_API_BASE_URL`; incognito + phone check passes;
      header sha matches tag.
- [ ] k6 real runs (3 modes) merged into `k6_summary.json`; hardware + measured/projected labels.
- [ ] `infra-eval/preflight.sh` PASS saved locally for local + Modal.
- [ ] Event-day dry run: `make ingest-event` with renamed columns, unlabeled, unknown label;
      `event_input_summary.json` + predictions CSV have `used_for_training:false`.
- [ ] Privacy: `STORE_TEXT=false` on Modal; grep logs/reports/DB for raw text; UI notice present.

Serving evidence: `infra-eval/preflight.sh --target local --out <file>` and
`infra-eval/preflight.sh --target modal --base-url <url> --origin <vercel-origin> --out <file>`;
`python scripts/release/check_live_sha.py` checks README, live `/healthz` and header sha against
the tag.

| # | Item (short) | Time (IST) | Initials | Evidence (URL / path / sha) |
|---|---|---|---|---|
| C1 | Local Compose up; backend healthy; nginx SPA; `/healthz`, `/readyz` 200 | ____ | ____ | ____ |
| C2 | Triage presets verified on `val`; baseline toggle label; Confirm/Override persists | ____ | ____ | ____ |
| C3 | Batch labeled/unlabeled CSV, export, chunking, event-day aliases | ____ | ____ | ____ |
| C4 | Evidence & Scale reads real JSON; sliders recompute; no placeholders; failure gallery | ____ | ____ | ____ |
| C5 | `/docs` public; `/metrics` scrapes; health shows sha, artifact, model, dataset, rung, precision | ____ | ____ | ____ |
| C6 | Modal deployed (`min_containers=0`, `max_containers=1`); CORS; feedback persists; k6 report endpoint | ____ | ____ | ____ |
| C7 | Vercel live with `VITE_API_BASE_URL`; incognito + phone check; header sha matches tag | ____ | ____ | `verify-deploy.sh --expect-live` 44/44, header sha `f7dcaf9` (#22 comment 8087453125); phone check waived by owner 26 Dec. Incident 14:17-14:27 IST: Git auto-deploy put `main` (`6dd63fc`) live; rolled back to the tag deployment, Git link removed, 44/44 PASS again. **Deviation from 14:36 IST:** at the user's request the Vercel frontend is `main@82b0405` (post-freeze PR #79 new UI, `dpl_5pHaN7T41Yg3rZHRjqnRbqTzBqmp`); the header sha still shows `f7dcaf9` because it comes from Modal `/healthz`, not from the bundle (#25 tracker) |
| C8 | k6 real runs (3 modes) merged into `k6_summary.json`; hardware + labels | ____ | ____ | ____ |
| C9 | `infra-eval/preflight.sh` PASS saved for local + Modal | ____ | ____ | ____ |
| C10 | Event-day dry run; `used_for_training:false` in summary + predictions | ____ | ____ | ____ |
| C11 | Privacy: `STORE_TEXT=false` on Modal; log/report/DB grep; UI notice | ____ | ____ | ____ |

Section signed off by ____ at ____ IST.

## D. Docs & demo (Fri 25 Dec 17:30–21:15)

- [ ] README For-Evaluators links valid; PENDING table filled from reports; screenshots from
      deployed build added to `docs/assets/` (real data only, no PII).
- [ ] `MODEL_CARD.md`, `EVALUATION.md`, `LIMITATIONS_AND_FAILURES.md`, `FAQ.md` updated with
      measured numbers and honest "not run" rows (SupCon, Mahalanobis, LGTM, simulator).
- [ ] `DECISIONS.md` / ADRs reflect any changes since lock; contract changelog updated.
- [ ] Demo dry run #1 completed ≤ 6:45; failure playbook rehearsed (kill API, switch to local,
      cold start, weird input); numbers sheet printed.
- [ ] Submission checklist signed; known limitations stated aloud in demo.
- [ ] No stretch started unless core checks above are green before 17:30; anything unmerged by
      19:00 dropped.

Docs evidence: `make verify` (`make docs-check`); numbers copied from committed reports only.

| # | Item (short) | Time (IST) | Initials | Evidence (URL / path / sha) |
|---|---|---|---|---|
| D1 | README links valid; PENDING table filled; screenshots from deployed build | ____ | ____ | ____ |
| D2 | `MODEL_CARD.md`, `EVALUATION.md`, `LIMITATIONS_AND_FAILURES.md`, `FAQ.md` updated with "not run" rows | ____ | ____ | ____ |
| D3 | `DECISIONS.md` / ADRs updated; contract changelog updated | ____ | ____ | ____ |
| D4 | Demo dry run #1 ≤ 6:45; failure playbook rehearsed; numbers sheet printed | ____ | ____ | ____ |
| D5 | Submission checklist signed; known limitations stated in demo | ____ | ____ | ____ |
| D6 | No stretch unless core green before 17:30; unmerged work by 19:00 dropped | ____ | ____ | ____ |

Section signed off by ____ at ____ IST.

## E. Freeze (Fri 25 Dec 21:15–21:30)

- [ ] Final commits in hook-sized chunks; `git status` clean; no uncommitted artifacts needed.
- [ ] Tag `v1.0-freeze` (annotated) pushed to `origin/main`.
- [ ] GitHub Release `v1.0-freeze-artifacts` published with assets + manifest; Actions green.
- [ ] Modal `min_containers=0` (do not leave warm overnight); local Compose stopped or left
      healthy per plan; both URLs recorded.
- [ ] After 21:30: **no code changes** (docs-only only if explicitly allowed by organisers).

Freeze tooling: `scripts/release/freeze_release.sh` (dry-run prechecks first, `--execute` only
after approval); `scripts/release/verify_release.sh` (post-publish download and SHA-256
verification); record the values in the Release record above.

| # | Item (short) | Time (IST) | Initials | Evidence (URL / path / sha) |
|---|---|---|---|---|
| E1 | Final commits hook-sized; `git status` clean; no uncommitted artifacts needed | ____ | ____ | ____ |
| E2 | Annotated tag `v1.0-freeze` pushed to `origin/main` | ____ | ____ | ____ |
| E3 | Release `v1.0-freeze-artifacts` published with assets + manifest; Actions green | ____ | ____ | ____ |
| E4 | Modal `min_containers=0`; Compose stopped or healthy per plan; both URLs recorded | ____ | ____ | ____ |
| E5 | After 21:30 no code changes (docs-only only if organisers allow) | ____ | ____ | ____ |

Section signed off by ____ at ____ IST.

## F. Saturday 26 Dec (IST)

Run sheet: `docs/SATURDAY_RUN_SHEET.md` (mirrors the steps below; follow it on the day).

- [ ] 08:45–09:00: local Compose cold start; preflight; `make demo-reset`; tabs open.
- [ ] 09:00–09:15: Modal `min_containers=1`, warm `/healthz` + one `/v1/route`; verify CORS from
      Vercel; retest event-day ingest with sample; save `preflight_sat.txt`.
- [ ] 09:30–14:45: evaluation; Triage single-message primary; if organizer data arrives: save
      raw with timestamp/hash → `make ingest-event` → show card/predictions; never tune/train.
- [ ] Log judge questions/answers in scratch note for retro.
- [ ] 14:50: set Modal `min_containers=0`, redeploy, confirm zero active containers; `docker
      compose down`; verify no demo URL left accepting writes.
- [ ] Post-event: archive final reports/feedback stats (metadata only), write retro, keep
      artifacts manifest.

| # | Item (short) | Time (IST) | Initials | Evidence (URL / path / sha) |
|---|---|---|---|---|
| F1 | Local Compose cold start; preflight; `make demo-reset`; tabs open | ____ | ____ | ____ |
| F2 | Modal `min_containers=1`; warm `/healthz` + `/v1/route`; CORS from Vercel; event-day sample; `preflight_sat.txt` | ____ | ____ | Not run: Modal stayed at `min_containers=0` all day |
| F3 | Evaluation; Triage single-message primary; organiser data saved, ingested, never tuned on | ____ | ____ | ____ |
| F4 | Judge questions/answers logged in scratch note for retro | ____ | ____ | No judge Q&A log exists (see [RETRO.md](RETRO.md)) |
| F5 | Modal `min_containers=0`; redeploy; zero active containers; `docker compose down`; no open write URL | ____ | ____ | Modal stayed `min_containers=0` (deployment v3, 12:44 IST; no redeploy); last live API request 14:49:32 IST, `shutdown.complete` 14:55:20, `modal container list --json` = `[]` at 14:56:10 IST; Docker daemon not running and `curl` to `:8000`/`:3000` refused (exit 7) at 14:47 IST; no local write URL open |
| F6 | Post-event archive (metadata only); retro; artifacts manifest kept | ____ | ____ | [RETRO.md](RETRO.md) written from #25 evidence (archive list §8, metadata only; human sign-off left blank); Release assets unchanged (`artifacts.tar.gz` `60b8e80b...`, `MANIFEST.sha256` `aa49a76d...`); test addendum `7ca69d48...` published; no organiser file received (#25 tracker) |

Section signed off by ____ at ____ IST.

## G. Rollback / incident quick reference

- Regression after merge → `git revert <merge>` and redeploy last green tag/Release.
- Modal issue → local Compose + optional Quick Tunnel; note cloud status in README/answer.
- DB issue → routing still works; check `/v1/feedback/stats`; restore from `.backup` if needed;
  `FEEDBACK_STORAGE=disabled` for benchmarks.
- Frontend stale → hard refresh; rebuild/redeploy with current `VITE_API_BASE_URL` if Modal URL
  changed.
