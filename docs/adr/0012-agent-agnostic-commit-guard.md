# ADR-0012: Agent-agnostic versioned commit-size guard

**Status:** accepted (2026-12-24)

## Context
The repository rule rejects commits changing ≥600 lines or ≥20 files (merge commits skipped) to
avoid bulk dumps. A hook that lives only in `.git/hooks/` is not pushed and does not reach
collaborators or their coding agents. A rule tied to one assistant/tool would not work for the
team's mixed workflows, and tool attribution should not appear as collaborator metadata.

## Decision
Version the guard at **`.githooks/pre-commit`** (pure POSIX sh, no tool-specific logic) with
`scripts/install-hooks.sh` setting `git config core.hooksPath .githooks`. `Makefile` exposes
`install-hooks` and `hooks-check`; `.git/hooks/pre-commit` is a local compatibility shim that
delegates to the versioned hook. Thresholds remain 600/20, configurable via
`BULK_COMMIT_MAX_LINES`/`BULK_COMMIT_MAX_FILES`. Overrides: `ALLOW_BULK_COMMIT=1` with a reason
in the commit body, or `--no-verify` (discouraged). `AGENTS.md` documents the rule for humans and
any agent; no AI tool is listed as a collaborator or co-author anywhere.

## Alternatives considered
- Local `.git/hooks/pre-commit` only — not shared/pushed; collaborators would miss it.
- Server-side/CI check only — detects after push, slower feedback; hook gives immediate feedback.
- Tool-specific hook/config — violates agent-agnostic requirement.

## Consequences
- The hook and installer are committed and pushed; every clone runs `bash scripts/install-hooks.sh`.
- Large generated files (e.g., `package-lock.json`) may need one deliberate `ALLOW_BULK_COMMIT=1`
  commit with an explanation, or splitting.
- Windows line endings handled via `.gitattributes` (`eol=lf` for `.githooks/*`, `*.sh`).
