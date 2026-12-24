# ADR-0014: Docs in docs/ without committing PRD/SPEC drafts

**Status:** accepted (2026-12-24)

## Context
Long PRD/SPEC drafts predate the organiser clarification (no supplied checkpoint/splits/scores,
public base, own baseline, single-message judged outputs). Committing them verbatim would create
two contradictory sources of truth and stale "stand-in/organizer swap" text. The team still wants
a full documentation deliverable.

## Decision
Commit a complete `docs/` set (index, project overview, architecture, contracts, evaluation,
model card, decisions/ADRs, limitations, runbook, event-day data, security/privacy, API examples,
FAQ, demo script, roadmap, submission checklist, assets index), plus root `README.md`,
`GLOSSARY.md`, `LICENSE`, `NOTICE.md`, and `AGENTS.md`. **Do not commit PRD.md/SPEC.md.** Their
content is reconciled into `docs/PROJECT_OVERVIEW.md` (including the IntentFit overview text and
the later clarification) and `docs/CONTRACTS.md`; original drafts remain working attachments.

## Alternatives considered
- Commit reconciled PRD/SPEC at root — extra maintenance and duplication with docs; user preferred
  full docs without them.
- Lean docs — less useful for evaluators and future contributors; rejected.
- Copy raw research reports into docs — large and contains pre-clarification contradictions.

## Consequences
- `docs/` is the single source of truth; changes go through ADRs/contract changelog.
- `make docs-check` guards required files and relative links.
- Anyone needing the historical drafts must ask the team; no contradictory wording ships.
