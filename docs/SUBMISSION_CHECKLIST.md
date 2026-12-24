# Submission Checklist

All times IST. Tick boxes with time + initials. Do not claim a box without verifying the
evidence artifact. No AI-tool co-author tags in commits or docs.

## A. Repository and hygiene (throughout)

- [ ] `bash scripts/install-hooks.sh` run locally; `make hooks-check` passes.
- [ ] Every commit <600 changed lines and <20 files (hook passes; any `ALLOW_BULK_COMMIT=1` has a
      reason in the body).
- [ ] No secrets, `.env`, DB files, weights, raw event-day data, or research dumps committed.
- [ ] `git status` clean; `.gitignore`/`.gitattributes` present; `LICENSE`, `NOTICE.md`, `AGENTS.md`.
- [ ] CI green on `main` (contracts, backend tests, ML unit tests, frontend typecheck/build).
- [ ] `make docs-check` green; no broken links; no PENDING placeholders left in user-facing UI.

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

## E. Freeze (Fri 25 Dec 21:15–21:30)

- [ ] Final commits in hook-sized chunks; `git status` clean; no uncommitted artifacts needed.
- [ ] Tag `v1.0-freeze` (annotated) pushed to `origin/main`.
- [ ] GitHub Release `v1.0-freeze-artifacts` published with assets + manifest; Actions green.
- [ ] Modal `min_containers=0` (do not leave warm overnight); local Compose stopped or left
      healthy per plan; both URLs recorded.
- [ ] After 21:30: **no code changes** (docs-only only if explicitly allowed by organisers).

## F. Saturday 26 Dec (IST)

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

## G. Rollback / incident quick reference

- Regression after merge → `git revert <merge>` and redeploy last green tag/Release.
- Modal issue → local Compose + optional Quick Tunnel; note cloud status in README/answer.
- DB issue → routing still works; check `/v1/feedback/stats`; restore from `.backup` if needed;
  `FEEDBACK_STORAGE=disabled` for benchmarks.
- Frontend stale → hard refresh; rebuild/redeploy with current `VITE_API_BASE_URL` if Modal URL
  changed.
