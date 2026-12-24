# Automated PR Review Bot (OpenCode Go)

An automated, read-only code review for pull requests that close or reference issues.
It is adapted from the `research-graph` review workflow and runs on GitHub Actions using an
OpenCode Go API key. It never edits the repository, pushes commits, or posts as a contributor.

## 1. Where the OpenCode API key goes (only place)

Add it as a **GitHub Actions repository secret**:

1. Open `https://github.com/ivory-26/intent4shell/settings/secrets/actions`.
2. **New repository secret**.
3. Name: **`OPENCODE_GO_API_KEY`** (exact spelling).
4. Secret: your OpenCode Go API key (OpenCode Console → Go → API keys; it needs an active Go
   subscription or workspace balance).
5. Save.

Or with the GitHub CLI (avoid shell history):

```sh
gh secret set OPENCODE_GO_API_KEY --repo ivory-26/intent4shell
# paste the key at the prompt, or pipe it from a password manager/stdin
```

**When:** before opening or syncing the first pull request you want reviewed. Existing PRs can
be re-run from the Actions tab (**PR review** → Run workflow → enter the PR number).

Rules:
- Never put the key in `.env`, `opencode.json`, source code, or a commit; `.env*` is gitignored.
- The secret is exposed only to the **Ask OpenCode for a review** step in the `review` job.
- The `checks` job runs PR code with **no repository secrets and no persisted credentials**.
- If the secret is absent the review fails fast with an explicit error on that step and posts a
  failure comment on the PR.

## 2. Model (strictly pinned)

The OpenCode call is pinned everywhere to one model:

| Where | Value |
|---|---|
| `.opencode/agents/pr-review.md` frontmatter | `model: opencode-go/deepseek-v4.1-flash#low` |
| Workflow CLI call | `--model "opencode-go/deepseek-v4.1-flash#low"` |
| Workflow OpenCode config | `"model": "opencode-go/deepseek-v4.1-flash#low"` |

- `opencode-go/deepseek-v4.1-flash` is the OpenCode Go catalog entry named **DeepSeek V4.1
  Flash 1214** (`https://opencode.ai/inference/go/v1/models`; canonical
  `deepseek/deepseek-v4.1-flash-1214`), a reasoning ("Thinking") model.
- `#low` is its **low** reasoning-effort variant. The Go catalog exposes `low`, `high`, and
  `max` for this model; `medium` is not an available variant (OpenCode rejects it with
  `Variant unavailable`), so the bot uses **low** as agreed.
- There is no fallback model. Subagents, skills, web access, shell, edits, and unlisted tools
  are denied in the agent permissions; plugins are disabled; the session title is passed
  explicitly (`--title`) so no separate title-generation model is invoked.

## 3. What runs on a pull request

Trigger: `pull_request` `[opened, reopened, ready_for_review, synchronize]` (non-draft,
non-Bot author) or manual `workflow_dispatch` with a PR number. Same-repository PRs only.

| Job | Runs | Secret access | Output |
|---|---|---|---|
| `target` | Validates PR number, open/non-draft state, same-repo head, resolves head SHA | none | `head` output |
| `checks` | Runs `.github/scripts/run-checks.sh` on the merge commit (PR head for dispatch) | none | `pr-checks` artifact containing `checks.md` |
| `review` | Restores trusted rules/scripts from the base branch, builds PR context, invokes OpenCode, posts/updates one sticky comment | only `OPENCODE_GO_API_KEY` | PR comment + `pr-review-<n>` artifact |

### Checks (`checks.md`)

`run-checks.sh` writes one line per check: `- <name>: PASS | FAIL (...) | NOT RUN (...) |
SKIP (<reason>)`.

- Always: `hook-check` (agent-agnostic commit-size hook syntax/install), `docs-check`
  (`scripts/docs-check.sh`), `review-scripts` (`node --test` on the extractor).
- Conditional: `contracts-check` (when present), `backend-tests` (installs
  `backend/requirements*.txt` then `pytest`), `ml-tests` (`pytest ml/tests`), and frontend
  `frontend-install`, `frontend-typecheck`, `frontend-build`, `frontend-tests`.
- A subsystem that does not exist in the checkout yet reports `SKIP (<reason>)`. `SKIP` is not a
  pass. Any `FAIL` or `NOT RUN` blocks a `READY` gate in the workflow and in the agent rules.

### Review, trust boundary, and posting

- The `review` job checks out the PR head only to read the diff. It restores `docs/`,
  `GLOSSARY.md`, every `AGENTS.md`, `.opencode/`, `opencode.json(c)`, `.npmrc`, and
  `.github/scripts/*` from the base branch before running the reviewer.
- A PR that modifies `.github/workflows/pr-review.yml` fails once the workflow exists on the
  base branch (“A maintainer must review it”). The introducing PR (base has no workflow yet)
  warns instead. While the base branch cannot supply the reviewer/scripts, transitional SHA-256
  pins in the workflow enforce their exact contents; update the pins and the files in the same
  PR if you change them before the base has them.
- `pr-context.mjs` gathers the PR body, diff (with a local merge-base fallback only for GitHub's
  HTTP 406 diff-too-large case), linked issue bodies, all reviews, inline comments, issue
  comments, and the previous bot comment (`intent4shell-pr-review` marker).
- `extract-review.mjs` pulls the final answer from `opencode run --format json`; the workflow
  requires a single `GATE: READY` or `GATE: FINDINGS` line followed by `## Definition of done`
  and `## Checks`.
- Hard gates applied by the workflow after the model answers:
  - any `FAIL`/`NOT RUN` in `checks.md` forces `FINDINGS` and adds a `## Blockers` item;
  - `reviewDecision == CHANGES_REQUESTED` forces `FINDINGS`;
  - `READY` with any `[ ]`/`[?]` in `## Definition of done` forces `FINDINGS`;
  - `READY` with `## Blockers` or `## Should fix` forces `FINDINGS`;
  - `@` mentions in model output are escaped and the sticky marker is stripped.
- One comment is maintained per PR (edit-in-place with a hidden SHA-256/gate marker); it is
  updated only if the PR head still matches. Authors are notified on re-review changes.
- Output artifacts are kept for 7 days: context, diff, checks, OpenCode event stream, raw review,
  and posted comment.

## 4. Files

| Path | Purpose |
|---|---|
| `.github/workflows/pr-review.yml` | Triggers, target/checks/review jobs, OpenCode install (v2.4.1 + checksum), posting, pins |
| `.github/scripts/pr-context.mjs` | Builds `pr-context.json`, `pr-body.md`, `pr-discussion.md`, `pr.diff`, `linked-issues.md` |
| `.github/scripts/extract-review.mjs` | Extracts final review text from OpenCode JSON events |
| `.github/scripts/extract-review.test.mjs` | Node tests for the extractor |
| `.github/scripts/run-checks.sh` | Deterministic check runner producing `checks.md` |
| `.opencode/agents/pr-review.md` | Reviewer instructions, permissions, and model pin |

## 5. Local verification and manual run

```sh
node --test .github/scripts/extract-review.test.mjs
bash .github/scripts/run-checks.sh /tmp/pr-checks-local && cat /tmp/pr-checks-local/checks.md
gh workflow run pr-review.yml --repo ivory-26/intent4shell -f pr=<PR_NUMBER>
gh run watch --repo ivory-26/intent4shell
```

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Repository secret OPENCODE_GO_API_KEY is not set` | Add the secret in Settings → Secrets and variables → Actions |
| `Variant unavailable ...: medium` (or similar) | Use `#low`; only `low`, `high`, `max` exist for this model |
| `provider.no-route` / 401 / 403 | Key is invalid, lacks Go subscription/balance, or wrong key selected in OpenCode Go Console |
| Review job stops at “This PR changes the review workflow” | Expected: a maintainer must review workflow changes |
| `fork` PR skipped / fails scope check | Only same-repository branches are supported by design |
| Checks artifact missing | Checks job failed before upload or artifact expired (7-day retention); review posts `NOT RUN` |
| OpenCode Go usage limits | Check the Go usage endpoint/Console; the bot makes one request per review run |

## 7. Cost, retries, and privacy

- One OpenCode run per PR event/dispatch; concurrent runs for the same PR cancel older ones.
- Only `pr-context.json` and files in the repo are sent to OpenCode Go (public repository content);
  the API key is not included in the prompt or artifact.
- The bot never commits, edits files, or pushes. Its review is a second opinion; human re-review
  is still required for workflow changes and any `CHANGES_REQUESTED` state.
