# ADR-0017: Frontend TS 7 Vitest Config Exclusion and Optional Contracts Bind-Mount

- **Status:** Accepted
- **Date:** 2026-12-24
- **Related:** Issue #14, Issue #19, ADR-0001, ADR-0010

## Context

1. The pinned frontend toolchain combines `vite@8.4.6` (using `rolldown` plugin types) with `vitest@^3.2.0` (which currently bundles Vite 7 `rollup` plugin types) and `typescript@7.1.2` (which disallows `baseUrl`). Including `vitest.config.ts` in `frontend/tsconfig.json`'s `include` array causes a false-positive `PluginOption` type incompatibility between `rolldown` and `rollup`.
2. `frontend/Dockerfile` builds from the repository root so `npm run prebuild` (`scripts/sync-contracts.mjs`) can read `contracts/` without violating the lane rule or duplicating frozen files into `frontend/`.

## Decision

1. Exclude `vitest.config.ts` from `frontend/tsconfig.json` `include` (`["src", "vite.config.ts"]`). All application source, tests under `src/`, and `vite.config.ts` remain strictly type-checked by `tsc --noEmit` with zero `baseUrl`.
2. Use a BuildKit bind mount (`RUN --mount=type=bind,source=.,target=/src if [ -d /src/contracts ]; then cp -r /src/contracts ./contracts; fi`) in `frontend/Dockerfile` (`node:26-alpine` builder -> `nginxinc/nginx-unprivileged:1.27-alpine`) so the builder automatically copies `contracts/` when present. Because `sync-contracts.mjs` fails fast by default, building without `contracts/` requires `ALLOW_MISSING_CONTRACTS=1`.

## Consequences

- `npm run qa` (`typecheck && test && build`) stays green without downgrading Vite 8, React 19, or TypeScript 7.
- `contracts/` is present on `main` post-PR #26, so `docker build -f frontend/Dockerfile .` automatically copies and syncs real contracts into `public/contracts/` inside the builder stage (without `contracts/`, pass `ALLOW_MISSING_CONTRACTS=1`).
- Re-include `vitest.config.ts` in `tsconfig.json` once Vitest aligns its bundled Vite types with Vite 8.
