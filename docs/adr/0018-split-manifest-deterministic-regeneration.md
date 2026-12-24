# ADR-0018: Split Manifest Delivery by Deterministic Regeneration with Tracked Hashes

- **Status:** Accepted
- **Date:** 2026-12-24
- **Related:** Issue #2, ADR-0003, ADR-0011, ADR-0012, contracts v1.1.0

## Context

The complete split manifest for the BANKING77 three-role protocol contains all 13,083 role IDs
plus 9,003 fold memberships (roughly 22,000 lines and ~750 KB based on the local data-audit
run; estimate, not committed). Committing it to Git would exceed the
repository commit guard (<600 changed lines, <20 files per commit). The guard exists to keep the
repository auditable and must not be bypassed or worked around with artificial formatting.

The split manifest is also needed before the Friday freeze: data audit, training, OOF fitting,
and CI split guards all consume it, while the `v1.0-freeze` GitHub Release is only published at
the freeze step. The split recipe is fully deterministic from the pinned public dataset revision
(`PolyAI/banking77` @ `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`), the StratifiedKFold/split
configuration, and seed 42.

## Decision

Use **deterministic regeneration during setup** with tracked expected hashes:

1. `contracts/splits.json` remains the tracked, authoritative, compact contract. It records the
   pinned dataset revision, seed, stratified 90/10 protocol, 5-fold `StratifiedKFold` settings,
   and expected SHA-256 hashes for `val`, `train_fit`, `test`, each fold, the fold assignment,
   and the complete manifest. Full `ids` arrays stay `null` in the tracked contract.
2. Setup/audit regenerates the complete manifest deterministically from the pinned dataset
   revision, config, and seed, writing it to the gitignored path `artifacts/splits.json`.
3. The generator verifies every regenerated role/fold/manifest hash against the tracked expected
   hashes in `contracts/splits.json` and fails fast on any mismatch. Training and selection must
   not proceed after a failed verification. The canonical hash rules are defined in
   `contracts/README.md` § Split manifest delivery and in `contracts/splits.schema.json`: all
   digests are lowercase SHA-256 over canonical JSON (sorted keys, separators `(",", ":")`,
   `ensure_ascii=false`); `ids_sha256` covers the ordered `ids` array;
   `fold_assignment_sha256` covers `{"0": ids0, ..., "4": ids4}`; `split_manifest_sha256`
   covers the complete generated manifest with `split_manifest_sha256`, `generated_at`, and
   `generated_by` omitted.
4. The additive `delivery` object in `contracts/splits.schema.json` records the regeneration
   command, generated manifest path, inputs, and verification fields. This is a backward-
   compatible addition, so the contract is bumped from `1.0.0` to `1.1.0`.
5. The generated complete manifest must validate against `contracts/splits.schema.json`
   (including emitting the required top-level `delivery` block) and is
   gitignored; it is never committed. Reproducibility tests assert that two regenerations
   produce identical hashes and that a tampered/mismatched hash fails verification.

## Alternatives considered

- **Publish the complete manifest as a GitHub Release asset with tracked SHA-256 metadata.**
  Rejected as the primary delivery path: the Release only exists at freeze time, jobs before
  freeze would still need to generate splits locally, and judges/training environments would
  gain an extra download dependency for data that is cheap to regenerate from the pinned public
  dataset. Release assets remain appropriate for weights and reports under ADR-0011.
- **Commit the complete manifest with a bulk-commit override or formatting workaround.**
  Rejected: violates the agent-agnostic commit guard in ADR-0012 and the repository's explicit
  no-hook-bypass rule.
- **Store ID arrays in Git LFS.**
  Rejected: adds an LFS dependency and quota risk for deterministic derived data.

## Consequences

- Tracked contract diffs stay small and pass the commit guard normally.
- `contracts/splits.json` carries the integrity anchor (expected hashes) needed for CI and for
  reports' `split_manifest_sha256`.
- Setup requires the pinned dataset revision and the pinned ML environment in
  `ml/requirements.txt`; hash drift from dependency or dataset changes fails fast with an
  actionable error.
- The full generated manifest lives only locally/transiently at `artifacts/splits.json`; no raw
  IDs are duplicated in Git history.
