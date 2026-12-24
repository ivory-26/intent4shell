# ADR-0011: GitHub Release artifacts with SHA-256 manifest, no Git LFS

**Status:** accepted (2026-12-24)

## Context
ONNX FP32 models are roughly 250 MB each (baseline + tuned), INT8 tens of MB, plus tokenizers,
policies, and reports; putting them in plain Git history would bloat the repo, and Git LFS free
bandwidth/quota is tight. Judges need to verify which artifacts were served.

## Decision
Publish all generated artifacts (baseline + tuned ONNX FP32/INT8, tokenizers, configs, policies,
reports, training logs, augmentation report) as **GitHub Release assets** attached to the
`v1.0-freeze` tag, with `artifacts/MANIFEST.sha256` and a `fetch_artifacts.sh` script. Weights,
logits, and generated model directories stay gitignored; no Git LFS. Google Drive is backup only.
`/healthz.artifact_sha256` and `/healthz.commit_sha` let anyone confirm the served build matches
the tag/Release.

## Alternatives considered
- Git LFS — bandwidth/quota risk and requires LFS client; rejected.
- Commit small reports only, omit weights — judges could not reproduce serving; rejected.
- Google Drive only — brittle links, no integrity check; rejected.

## Consequences
- Release upload is a freeze step; manifest verification runs in preflight and CI/manual check.
- A clone needs `fetch_artifacts.sh` before local serving; docs/runbook document the step.
- GitHub Release attachment limits are sufficient; keep per-file assets unzipped or tarred if needed.
