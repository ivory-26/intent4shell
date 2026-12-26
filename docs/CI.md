# CI and Repository Checks

This document covers the GitHub Actions CI workflow (`.github/workflows/ci.yml`), branch
protection on `main`, local `make` equivalents, and the secret boundary with the PR review bot
(documented separately in [PR_REVIEW_BOT.md](PR_REVIEW_BOT.md)).

> **Observed timing:** recorded in §5 from a real Actions run. Each job sets
> `timeout-minutes: 10` as a safety ceiling, not a runtime target; re-measure when lane
> dependencies are installed.

## 1. Workflow `.github/workflows/ci.yml`

- **Triggers:** `push` to `main` and `pull_request` targeting `main`.
- **Toolchains and runners:** Python 3.11 for the Python jobs and Node 26 (pinned `26.13.1`) for
  the frontend job, all on `ubuntu-latest`.
- **Caching:** pip caching (`actions/cache` for `~/.cache/pip`) on the `backend` and `ml-unit`
  jobs, and npm caching via `setup-node` on the `frontend` job (keyed on
  `frontend/package-lock.json`). The `contracts` job installs no pip dependencies.
- **Permissions and secrets:** workflow permissions are `contents: read`; no repository or
  environment secrets are referenced. CI does not use `OPENCODE_GO_API_KEY` (see §4).
- **Job IDs / required check contexts:** `contracts`, `backend`, `ml-unit`, `frontend` (the
  workflow omits job `name:` overrides so GitHub reports checks under these exact job IDs).
  The `infra-eval` job also runs on every PR but is not a required context.

| Job | Toolchain | What it runs | While a lane is missing |
|---|---|---|---|
| `contracts` | Python 3.11 | `python scripts/check_contracts.py` (also `make contracts-check`) and `bash scripts/docs-check.sh` (also `make docs-check`) | Runs now; contracts and docs already exist. |
| `backend` | Python 3.11 (pip cache) | Stub-mode pytest with `INFERENCE_STUB=true` and `FEEDBACK_STORAGE=disabled` against `backend/tests` | If `backend/tests/` is absent, skip cleanly with a notice; test failures fail the job once the lane lands. |
| `ml-unit` | Python 3.11 (pip cache) | `pytest ml/tests` | If `ml/tests/` is absent, skip cleanly with a notice; test failures fail the job once the lane lands. |
| `frontend` | Node 26 (pinned `26.13.1`, npm cache) | `npm ci`, typecheck, build, and vitest (`npm test`) in `frontend/` | Runs against the frontend lane (`frontend/package.json` and lockfile). |
| `infra-eval` | Python 3.11 (pip cache) | Installs backend prod/dev deps and `infra-eval/deploy/requirements.txt` (`modal==1.7.1`, no credentials); `pytest infra-eval/k6/tests`, `merge_k6.py --check` on the contract mock, `pytest infra-eval/tests` (Modal wrapper, artifact scripts, preflight, smoke tests against a local stub backend), `shellcheck` on the infra-eval scripts, and `pytest scripts/release/tests` (release tooling: temp repos and a fake `gh`) | If `infra-eval/k6/tests/` is absent, skip that step cleanly with a notice. |

### Missing test directories while lanes land

`backend/tests/` and `ml/tests/` do not exist until the backend and ML lanes land. Until then,
the `backend` and `ml-unit` jobs detect the missing directory, emit a visible notice, and
complete without failing so `main` and pull requests are not blocked by absent lane code. This
mirrors the `SKIP (<reason>)` behavior in
[`run-checks.sh`](../.github/scripts/run-checks.sh) used by the PR review bot: a skip is
explicitly surfaced and is **not** a test pass. As soon as the directory and tests exist, the
same job runs the suite and failures block the required check.

## 2. Branch protection on `main`

Branch protection is GitHub repository configuration, not a tracked file:
**Settings → Branches** (branch protection rule for `main`) or **Rulesets**. The `main` branch
protection rule configured for Issue #23 declares:

| Setting | Required value |
|---|---|
| Pull request before merging | Enabled — direct pushes to `main` are blocked for non-bypass users |
| Required status checks | `contracts`, `backend`, `ml-unit`, `frontend` |
| Force pushes | Disabled |
| Branch deletion | Disabled |
| Required approving reviews | None (0 required approvals) |
| Admin bypass | Enabled (`enforce_admins: false`) — maintainers can still bypass in emergencies |

With no required approving reviews, a pull request with all four checks green can merge.
Admin bypass is enabled so maintainers are not locked out; the normal flow still merges only
green PRs.

**Check-name alignment:** GitHub reports an Actions job's check under its `name:` when set,
otherwise its job ID. `.github/workflows/ci.yml` intentionally omits `name:` overrides so the
required contexts are exactly `contracts`, `backend`, `ml-unit`, and `frontend`. If a job gains a
display name or is renamed later, update branch protection in the same change.

## 3. Local equivalents (Makefile)

The [Makefile](../Makefile) is the single local command surface; the root
[README](../README.md) summarizes all targets and [RUNBOOK.md](RUNBOOK.md) covers lane workflows.

| CI job | Local command | Notes |
|---|---|---|
| `contracts` | `make contracts-check` and `make docs-check` | `make verify` runs both plus `hooks-check` (local hook installation), which CI's `contracts` job does not perform. |
| `backend` | `make test` | Stub mode (`INFERENCE_STUB=true`, `FEEDBACK_STORAGE=disabled`); requires `backend/tests/`. |
| `ml-unit` | `make ml-test` | Requires `ml/tests/`. |
| `frontend` | `make typecheck`, `make build-fe`, and `npm test` in `frontend/` | Vitest via the frontend `test` script; run `npm ci` in `frontend/` first for a clean install matching CI. |
| `infra-eval` | `python -m pytest infra-eval/k6/tests -q`, `python infra-eval/k6/merge_k6.py --check contracts/mocks/k6_summary.mock.json`, `python -m pytest infra-eval/tests -q` and `make release-test` | Needs backend requirements plus `infra-eval/deploy/requirements.txt`; torch-only adapter tests skip, Modal wrapper tests skip without `modal`; shell tests need bash (Git Bash on Windows). |

`make verify` (`hooks-check` + `docs-check` + `contracts-check`) works now without lane code.
Repo scripts use POSIX shell/bash and run from Git Bash on Windows as well as Linux/macOS.

## 4. Secrets and the PR review bot

CI (`.github/workflows/ci.yml`) needs **no repository secrets**. It runs with
`permissions: contents: read` and must stay secret-free.

The separate PR review workflow (`.github/workflows/pr-review.yml`, documented in
[PR_REVIEW_BOT.md](PR_REVIEW_BOT.md)) uses the repository secret `OPENCODE_GO_API_KEY` only in
its `review` job. Its `checks` job runs
[`run-checks.sh`](../.github/scripts/run-checks.sh) with no repository secrets and no persisted
credentials. Keep the trust boundaries separate: never expose `OPENCODE_GO_API_KEY` to CI jobs,
and never commit it to `.env*`, configs, or source; set it only as a GitHub Actions repository
secret.

## 5. Timing, caching, and status badge

- Issue #23 targets a total CI wall-clock of **<6 minutes**. Observed on the first PR #30 head
  (`678c5f8`, [Actions run 51592329382](https://github.com/ivory-26/intent4shell/actions/runs/51592329382)):
  **21s** total on `ubuntu-latest` — `contracts` 7s, `backend` 8s, `ml-unit` 6s, `frontend` 14s.
  `backend` and `ml-unit` skipped their suites while those lanes were absent, so re-measure once
  they install real dependencies. Per-job `timeout-minutes: 10` remain safety ceilings.
- Caching (pip for the backend and ML jobs, npm for the frontend job) keeps repeat runs shorter,
  especially once the backend and ML lanes install dependencies.
- The root [README](../README.md) carries the CI status badge for `.github/workflows/ci.yml` on
  `main`, linking to the [Actions workflow page](https://github.com/ivory-26/intent4shell/actions/workflows/ci.yml).
  The badge reflects the latest run on `main`; it is not evidence of a green run until Actions
  has executed the workflow.
- To reproduce a failure locally, run the matching command from §3 and compare with the failed
  job logs on the Actions run page.
