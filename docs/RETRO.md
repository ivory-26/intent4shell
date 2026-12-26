# Post-Event Retrospective: v1.0-freeze, Sat 26 Dec 2026

Filled from [RETRO_TEMPLATE.md](RETRO_TEMPLATE.md) using issue #25 evidence and committed or
released reports only. No raw customer or organiser text appears here. Every metric is labelled
measured, projected or illustrative. Times are IST. Cells that need a human are marked
`human: ____` and are left for the release captain.

## 1. Event metadata

| Field | Value |
|---|---|
| Event name | IntentFit / intent4shell submission (issue #25) |
| Date and time window (IST) | Sat 26 Dec 2026; evaluation window 09:30-14:45 per [SATURDAY_RUN_SHEET.md](SATURDAY_RUN_SHEET.md) |
| Frozen tag / commit sha | v1.0-freeze / `f7dcaf94017660fff54b3f20b3d004b767f5a805` (tag object `1d1aa42ae178f586a23c367577dda88808c145a7`) |
| Modal URL used | https://karpesahil2007--intentfit-api.us-east.modal.run (app `intentfit`) |
| Vercel URL used | https://intent4shell.vercel.app |
| Local stack URL used | Local Compose was used for the scoped k6 probe only (before 12:40, #25 comment 8087318350), not for the live demo; not running at the 14:05 closeout check |
| Quick Tunnel used (yes/no; URL) | No record of a tunnel |
| `preflight_local_sat.txt` result / SHA-256 | Not produced. Earlier local preflight PASS 15/1 skip (`eval_summary.json`), #25 comment 8087666660 |
| `preflight_sat.txt` result / SHA-256 | Not produced: the `min_containers=1` flip was not run |
| Operator(s) and roles | ivory-26 (release captain), @CyberCodezilla (ML owner, #6) |
| GO / NO-GO at 09:15 | Not recorded. The freeze tag was cut at 12:23, after the planned 09:15 check |
| Modal flipped back to `min_containers=0` at (IST) | Never flipped to 1; deployed with `MODAL_MIN_CONTAINERS=0` (#20, #25 comment 8087364484) |
| Local stack stopped at (IST) | Stop time not recorded. `docker compose ps` empty at 14:05; at 14:47 `curl` to `:8000` and `:3000` refused (exit 7) and the Docker daemon was not running |
| Modal zero active containers confirmed at (IST) | 14:56:10 (`modal container list --json` = `[]`); last live request 14:49:32, `shutdown.complete` 14:55:20; `min_containers=0` deployment v3 (12:44 IST) was not redeployed |

## 2. What was demoed

No demo log was kept. The live surfaces verified on the day were Triage through Vercel to Modal
(fresh-context Triage request returned 200, #22 comment 8087453125) and the Modal API preflight.

| Time (IST) | Surface | What was shown | Outcome |
|---|---|---|---|
| human: ____ | ____ | ____ | ____ |

## 3. Judge questions and answers log

No judge Q&A log exists. No live judge session was recorded in issue #25 or the lane threads.

## 4. Incidents timeline

| Time (IST) | Symptom | Action taken | Minutes affected | Resolved (yes/no) | Follow-up issue |
|---|---|---|---|---|---|
| 26 Dec, before 12:43 | Modal container crash loop on deploy | Wrapper fix in `infra-eval/deploy/modal_app.py` (#80, merged as `bc41f59`); backend, contracts and artifacts stay the tag's | Not measured | yes | #80 |
| 26 Dec | Preset 01 "Clear transfer delay" badged Auto-Route; live model returns AGENT_ASSIST (entropy 0.32 > 0.30) | Code frozen; docs and demo script describe the live behaviour (documented, not changed) | n/a | yes | #25 tracker (P3 finding) |
| 26 Dec, 14:17-14:27 | Vercel project linked to GitHub after the freeze; `main` auto-deployed to production (`4a6acf3`, then `6dd63fc` with post-freeze frontend PR #79, bundle `index-D3mpbem8.js`) | With owner approval: promoted the frozen-tag deployment `dpl_GTQAznLPjk6XZTTesYU5RdLgH6rY` (from `f7dcaf9`) back to production and removed the GitHub link from the Vercel project. Verified bundle `index-W8bZjhLH.js`, `verify-deploy.sh --expect-live` 44/44 PASS, `check_live_sha.py` PASS at 14:26. Modal not redeployed | ~10 (not measured precisely) | yes | #25 tracker |
| 26 Dec, 14:36 onward | The user asked a separate thread to deploy the new UI; it ran `vercel --prod` from `main@82b0405` (post-freeze frontend PR #79, new Chat/Triage UI) as `dpl_5pHaN7T41Yg3rZHRjqnRbqTzBqmp` at 14:36:53 | The orchestrator first re-promoted the tag build (14:49), then restored the user-requested deployment (about 14:52) once the request was found. Final state: the Vercel frontend is `main@82b0405` (bundle `index-we8Dwwcc.js`); the Modal API, models, policies, contracts and artifacts stay at the tag `f7dcaf9`. The tag build `dpl_GTQAznLPjk6XZTTesYU5RdLgH6rY` stays available for rollback. Deviation kept by the user (intended) | n/a (intended) | yes | #25 tracker |
| 26 Dec, 14:50-14:56 | Modal container `ta-01MARRDYRGQ10K79EDYXMEPFHR` (started 14:15:48) was still active just after the 14:50 shutdown time | Live API traffic continued until 14:49:32 IST (reports/policy/compare requests), so the 300 s scaledown window started then. No redeploy; `min_containers` stayed 0. `shutdown.complete` 14:55:20; `modal container list --json` = `[]` at 14:56:10 IST | ~6 | yes | #25 tracker |
| 26 Dec | `ml/src/ingest_event.py` (`make ingest-event`) not on `main` | Run sheet falls back to the Batch tab | n/a | Open gap | #25 tracker (P1 gap) |

## 5. What worked / what didn't

### Worked

- The tag froze code, models and policies while docs stayed editable, so the README freeze line,
  #24 sync and this retro landed as docs-only commits without a re-tag.
- Post-freeze evidence went to separately named addendum assets, so `artifacts.tar.gz` and
  `MANIFEST.sha256` were never replaced.
- `check_live_sha.py` tied the README, Modal `/healthz` and the Vercel bundle to one commit
  (`LIVE_SHA: PASS`, #25 comment 8088036640).

### Didn't work or was awkward

- The freeze slipped from Fri 21:15 to Sat 12:23, which pushed deploys and k6 into the Saturday
  window; the sealed pass completed at 14:17, near the end of the window. The Saturday warm flip and `preflight_sat.txt` were skipped.
- k6 covered `onnx_int8` only with shortened stages; the served `onnx_fp32` runtime is not
  measured under k6.
- The Vercel phone check was not done; the owner waived it on 26 Dec.
- The Modal container stayed warm past the 14:50 shutdown time because live API traffic continued until 14:49:32 IST; it scaled down at 14:55:20 and zero containers were confirmed at 14:56:10 IST.
- A post-freeze GitHub link on the Vercel project made `main` merges deploy to production for about
  10 minutes. Later the user deployed `main` on purpose from a separate thread, and two threads
  promoted different deployments within minutes. After a freeze, one owner should hold Vercel deploy
  rights and any post-freeze frontend deploy should be recorded as a deviation when it happens.
- The bundle manifest naming (`MANIFEST.prefreeze.sha256` vs `MANIFEST.sha256`) needed a
  late decision (Option A rename, byte-identical).

## 6. Metrics observed

No event-day organiser file was received, so there is no `event_input_summary.json`. Feedback
stats were not exported.

| Metric | Value | Source report / endpoint | Label | Notes |
|---|---|---|---|---|
| k6 p95 at 1x | 60.38 ms (1,841 HTTP 200) | `k6_summary.json`, `reports-addendum-p3.tar.gz` | measured | Local Compose, i5-1335U, `onnx_int8`, 30 s stages |
| k6 p95 at 10x | 403.18 ms (2,406 HTTP 200) | same | measured | same scope |
| k6 50x error rate | 0.931 (6,789 of 7,292 were 503) | same | measured | Load shedding at `MAX_IN_FLIGHT_REQUESTS` 32 |
| Modal sanity | 479/479 HTTP 200 at 8 req/s, p95 748 ms end-to-end | `modal_sanity_summary.json`, same addendum | measured | India to us-east, includes network; cold start unmeasured |
| Selected rung on `val` | Top-1 0.855, Macro-F1 0.8399 (Rung 0: 0.779 / 0.7193) | `ablation_table.json`, `v1.0-freeze` Release | measured | `val` is selection-only, not a headline result |
| Tuned, sealed `test` (n=3,080) | Top-1 0.7870, Macro-F1 0.7743, calibrated ECE 0.0306, expected cost/message 0.2420 | `eval_summary.json`, `reports-addendum-test.tar.gz` | measured | Single pass, `test_eval_count` 1 |
| Tuned minus Rung 0 on `test` | Top-1 +0.1328 (95% CI 0.1192-0.1461), Macro-F1 +0.1744 (95% CI 0.1618-0.1869), calibrated ECE -0.0085 (95% CI -0.0240 to 0.0061; includes 0), expected cost -0.0578 (95% CI -0.0815 to -0.0323) | same (`deltas.metrics`, `cost.expected_cost_per_message`) | measured | Paired bootstrap 10,000 shared resamples, seed 42; McNemar exact p reported as 0.0 (`deltas.mcnemar`) |
| Pre-registered targets (test-split targets in `eval_summary`) | Calibration (ECE 0.0306 calibrated vs 0.4599 raw), expected cost (CI upper bound for tuned-minus-baseline -0.0323 < 0), Macro-F1, INT8 parity, OOS: pass. HIGH-tier safety: fail (precision 0.9688 at coverage 0.8729, target 0.99). Latency is not in `eval_summary.pre_registered_targets` and remains not evaluated as specified (scoped k6 probe only, `onnx_int8`) | `eval_summary.pre_registered_targets`; `docs/EVALUATION.md` §11 | measured | Policy frozen; not retuned |
| OOS `probe_eval` (n=110), tuned energy | AUROC 0.9883, FPR@95%TPR 0.0367 | `oos_probe_report.json`, same addendum | measured (synthetic probe, directional) | Not field evidence |

## 7. Privacy check

Human attestation is required for each line; none is ticked here.

- [ ] No raw organiser or customer text committed, archived or sent to an external LLM.
      Done at ____ IST / initials ____ (no organiser file was received)
- [ ] `data/incoming/` stays local; no raw files or `event_input_predictions.csv` in git, docs,
      issues or PRs. Done at ____ IST / initials ____
- [ ] Feedback DB stores metadata only (`STORE_TEXT=false` on Modal). Done at ____ IST / initials ____
- [ ] Logs, reports and the Q&A log contain no raw text or personal data. Done at ____ IST / initials ____
- [ ] Event-day data was inference only. Done at ____ IST / initials ____ (no event-day data)
- [ ] Demo-only no-personal-data UI notice visible. Done at ____ IST / initials ____

## 8. Archive list

| Item | Location after event | SHA-256 | Status / owner |
|---|---|---|---|
| Final reports (`artifacts/reports/*.json`) | `artifacts.tar.gz` on the `v1.0-freeze` Release | `60b8e80bbb96b2209ff3f61ceaa82fb31f62c3e3b35f9c18080d1e1feaa1de71` (tarball, not individual reports) | Published |
| `artifacts/MANIFEST.sha256` | Release asset `MANIFEST.sha256` | `aa49a76d69528b3034f0026403a75a6bc92014dca0e284e056defa6f51c55840` | Published |
| `k6_summary.json` | `reports-addendum-p3.tar.gz` (Release asset) | `40c4a9e6a5f1515dd84f845bc1fbf97b220fdf8dcd0ddcc60c7a4787a040fc8a` (file); `6c266f9a8a8cb2df1c9c673539a0d4c2875cb2061719e2d8f479f5f7c7398d03` (tarball) | Published |
| Test addendum (`eval_summary.json`, probe reports) | `reports-addendum-test.tar.gz` (Release asset) | `7ca69d48030597098f318651744d046cb27eb079e0bcfa1d856d9025ad187067` (tarball); `eval_summary.json` `5b476cf50978f6ee3a0dbb3142caac2fea569b29101760bf737266a3664ba536` | Published |
| Feedback stats export | Not exported | n/a | human: ____ |
| `preflight_local_sat.txt` / `preflight_sat.txt` | Not produced | n/a | n/a |
| `event_input_summary.json` | Not produced (no organiser file) | n/a | n/a |
| Release URL + tag commit sha | https://github.com/ivory-26/intent4shell/releases/tag/v1.0-freeze | n/a (`f7dcaf9`) | Published |

## 9. Follow-up issues

| # | Title | Owner | Priority | Issue link | Notes |
|---|---|---|---|---|---|
| 1 | Add `ml/src/ingest_event.py` for `make ingest-event` | human: ____ | P2 | not filed | Noted under P1 (ML closeout) on #25; P2 after the event because no organiser file arrived |
| 2 | Preset 01 badge vs live AGENT_ASSIST | human: ____ | P2 | not filed | Needs a post-freeze frontend change |
| 3 | k6 on served `onnx_fp32`, full 3-mode stages | human: ____ | P2 | not filed | Scope limit from #21 / #66 |
| 4 | HIGH-tier safety target missed on `test` (precision 0.9688 vs 0.99) | human: ____ | P1 | not filed | Needs a new policy version; never tune on `test` |

## 10. Retro sign-off

| Field | Value |
|---|---|
| Retro completed at (IST) | Drafted 26 Dec from #25 evidence; human: ____ |
| Completed by / initials | human: ____ |
| Reviewed by / initials | human: ____ |
