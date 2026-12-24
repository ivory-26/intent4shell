# ADR-0001: Contract-first monorepo with four parallel lanes

**Status:** accepted (2026-12-24)

## Context
A four-person team working in parallel for ~24 hours needs to avoid merge conflicts and runtime
blocking while building ML, backend, frontend, and deployment/infra. The frozen contracts
(OpenAPI, JSON schemas, label/queue maps, split manifest, mocks) let every lane develop without
waiting for another lane.

## Decision
One monorepo with lane ownership (`ml/`, `backend/`, `frontend/`, `infra-eval/`, plus `contracts/`
and `docs/`). Freeze `contracts/` at v1.0.0; lanes build against mocks/schemas; a shared golden
`precedence_cases.json` is consumed by both Python and TypeScript tests. Contract changes require
team agreement, a version bump, regenerated schemas/mocks, and a `contract-change` PR. No lane
edits another lane's directory.

## Consequences
- Real parallel progress before the integration point; integration is wiring, not rewriting.
- Contract changes are deliberately heavier; naming ambiguities (Option B, k6 location,
  active_model location) had to be resolved up front.
- The commit-size guard applies to all lanes; work is sliced into focused commits.
