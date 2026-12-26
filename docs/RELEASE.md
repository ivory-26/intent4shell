# Release: `v1.0-freeze` tag and `v1.0-freeze-artifacts` assets

How the frozen model bundle moves from the ML owner to a published GitHub Release, and how the
release captain tags `main`. Tracked in issue #25. Related: #6 (export and runtime selection),
#20 (Modal), #21 (k6), #22 (Vercel), #24 (docs sync).

## Roles

| Role | Who | Owns |
|---|---|---|
| ML owner (Lane 1) | @CyberCodezilla | Final export into `artifacts/`, `MANIFEST.sha256`, packaged assets, handoff values |
| Release captain | @ivory-26 | Annotated `v1.0-freeze` tag on `main`, publishing the Release, single sealed-test reservation |

## Release format

The Release lives on tag `v1.0-freeze` and is titled `v1.0-freeze-artifacts`. At the freeze it
has exactly two freeze assets (the addendum below adds two more later), both produced by
[`package_artifacts.sh`](../infra-eval/deploy/package_artifacts.sh):

- `artifacts.tar.gz`: gzip tar with members relative to the artifacts root (`models/`,
  `policy/`, `reports/`, optional `configs/`, and `MANIFEST.sha256`).
- `MANIFEST.sha256`: the same root manifest as a standalone file, lines `<sha256>  <relpath>`.

[`fetch_artifacts.sh`](../infra-eval/deploy/fetch_artifacts.sh) downloads both assets from that
tag and verifies them with [`verify_artifacts.py`](../infra-eval/deploy/verify_artifacts.py)
`--layout --strict`. Weights, logits and reports never enter git history (see
[AGENTS.md](../AGENTS.md)).

Required layout (checked by `verify_artifacts.py --layout`):

```text
artifacts/
  MANIFEST.sha256
  models/baseline/active_model.json
  models/baseline/onnx/model_fp32.onnx
  models/baseline/tokenizer/{tokenizer.json,tokenizer_config.json,special_tokens_map.json}
  models/tuned/active_model.json
  models/tuned/onnx/model_fp32.onnx
  models/tuned/tokenizer/{tokenizer.json,tokenizer_config.json,special_tokens_map.json}
  policy/routing_policy.baseline.json
  policy/routing_policy.tuned.json
  reports/...            # eval_summary.json, validation_logits.json, ablation_table.json, ...
```

Tokenizer files live in `models/<role>/tokenizer/` (a sibling of `onnx/`) as written by the production export
(`python -m ml.src.export_cli --production ...`, see [RUNBOOK.md](RUNBOOK.md) section 2).
`selected_runtime` is `onnx_fp32` for both models, as recorded in the issue #6 maintainer
confirmation (https://github.com/ivory-26/intent4shell/issues/6#issuecomment-8073272034); the
INT8 `val` parity gate result is kept separately in each `active_model.json`.

## Step 1: ML owner exports and packages

Run from the repository root in Git Bash (Windows) or a Linux/macOS shell, on the commit the
export was produced from.

```sh
# 1. Production export into ./artifacts (see RUNBOOK section 2 for the full flag list)
python -m ml.src.export_cli --production --out-dir artifacts ...

# 2. Verify manifest, layout and completeness (no LFS pointers, no stray files)
python infra-eval/deploy/verify_artifacts.py --root artifacts --layout --strict

# 3. Build the two release assets into gitignored tmp/release/
bash infra-eval/deploy/package_artifacts.sh --out tmp/release

# 4. Record the asset hashes for the handoff
sha256sum tmp/release/artifacts.tar.gz tmp/release/MANIFEST.sha256
```

Step 5 depends on repository access:

- **With write access:** create a draft Release, which publishes nothing and creates no tag.

  ```sh
  gh release create v1.0-freeze tmp/release/artifacts.tar.gz tmp/release/MANIFEST.sha256 \
    --repo ivory-26/intent4shell --draft --title v1.0-freeze-artifacts \
    --notes "Artifacts for v1.0-freeze. Handoff values in issue #25."
  ```

  Do not pass `--target` and do not publish the draft. The release captain creates the
  annotated tag first, because publishing a draft whose tag does not exist makes GitHub create
  a lightweight tag on the default branch.
- **Without write access:** share the two files with the release captain through a channel the
  team agrees on, plus the hashes from step 4.

## Step 2: ML owner hands off

Post these values on issue #25 (from issue #25's freeze coordination note):

- final `main` commit sha the export corresponds to;
- sha256 of `models/baseline/active_model.json` and `models/tuned/active_model.json`;
- sha256 of both policy files (expected unchanged: baseline `08213d8d...`, tuned `d55a3fec...`);
- sha256 of `MANIFEST.sha256` and of `artifacts.tar.gz`;
- split manifest hash;
- `test_eval_count == 0` (the sealed test split has not been read).

## Step 3: Release captain tags and publishes

Preconditions: the #20, #21, #22, #24 and ML lane PRs are merged, CI is green on the `main`
commit, `git status` is clean, and the handoff values match the assets.

```sh
git fetch origin main --tags
SHA="$(git rev-parse origin/main)"
# Verify the assets locally before tagging
mkdir -p tmp/release-check && tar -xzf tmp/release/artifacts.tar.gz -C tmp/release-check
cmp tmp/release-check/MANIFEST.sha256 tmp/release/MANIFEST.sha256
python infra-eval/deploy/verify_artifacts.py --root tmp/release-check --layout --strict

git tag -a v1.0-freeze "$SHA" -m "v1.0-freeze: frozen model, policy and code (issue #25)"
git push origin refs/tags/v1.0-freeze

# Draft already uploaded by the ML owner:
gh release edit v1.0-freeze --repo ivory-26/intent4shell --draft=false --title v1.0-freeze-artifacts
# Or, if no draft exists yet:
gh release create v1.0-freeze tmp/release/artifacts.tar.gz tmp/release/MANIFEST.sha256 \
  --repo ivory-26/intent4shell --verify-tag --title v1.0-freeze-artifacts \
  --notes "Frozen artifacts for commit $SHA (issue #25)."
```

The tag push, Release publication, Modal production deploy, Vercel production deploy and the
single official test-split pass each need explicit approval from the release captain. None of
them is run by tooling without that approval.

## Step 4: Verify after publishing

```sh
git ls-remote origin refs/tags/v1.0-freeze 'refs/tags/v1.0-freeze^{}'   # two lines = annotated
infra-eval/deploy/fetch_artifacts.sh --dest tmp/release-fetch   # fresh download, sha256 verified
```

Record the commit sha, tag, Release URL and both asset hashes in the release record of
[SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md). After the tag: no model or policy changes.

Then add the freeze record to the root `README.md` in a docs-only commit (allowed after the tag).
`scripts/release/check_live_sha.py --readme` parses the `Freeze commit:` line (full 40-character
tag commit); the `Freeze tag:` line is for readers:

```text
Freeze tag: `v1.0-freeze`
Freeze commit: `<40-hex tag commit sha>`
```

Until that commit lands, the README part of the live sha check reports FAIL by design.

## Post-freeze evidence: addendum asset

The sealed test report (single pass, after the tag) and the measured `k6_summary.json` and Modal
sanity summary cannot exist when the tag is cut. They are added later to the **same** Release
as an addendum. The tag is not moved and no re-tag happens.

- Each addendum is a pair of assets with its own names, so no asset is ever replaced. Inside each
  tarball the manifest is named `MANIFEST.addendum.sha256` (lines `<sha256>  <relpath>` covering
  that addendum's members only, relative to the artifacts root); the standalone copy carries the
  suffix:

  | Addendum | Assets | Contents | Status |
  |---|---|---|---|
  | P3 (deploy evidence) | `reports-addendum-p3.tar.gz`, `MANIFEST.addendum-p3.sha256` | `reports/k6_summary.json`, `reports/modal_sanity_summary.json` | Published (`6c266f9a...`, `a1275d74...`) |
  | Test (sealed pass) | `reports-addendum-test.tar.gz`, `MANIFEST.addendum-test.sha256` | `reports/eval_summary.json`, `reports/oos_probe_report.json`, `reports/near_oos_probe_companion.json`, `reports/stress_slice_eval.json`, `reports/probe_eval_routing_report.json`, `reports/val_runtime_parity.json` | Published 26 Dec (`7ca69d48...`, `740d9556...`); reservation id `bd78d8c2...`, `test_eval_count: 1` |
- `artifacts.tar.gz` and `MANIFEST.sha256` are never replaced or re-uploaded. Models, tokenizers
  and policies are unchanged.
- The addendum notes cite the tag commit, the sha256 of the original `MANIFEST.sha256`, and for
  the test report the reservation id and `test_eval_count: 1`.
- Docs-only commits after the tag are allowed (#24 sync, checklist sign-off, retro). Deployed
  code stays at the tag commit, and `check_live_sha.py` compares against the tag commit.

```sh
# Build: stage/ holds MANIFEST.addendum.sha256 and the reports/ members
tar -czf tmp/addendum/reports-addendum-<name>.tar.gz --owner=0 --group=0 --numeric-owner \
  -C tmp/addendum/stage MANIFEST.addendum.sha256 reports/...
cp tmp/addendum/stage/MANIFEST.addendum.sha256 tmp/addendum/MANIFEST.addendum-<name>.sha256
# Publish (new asset names only; never --clobber)
gh release upload v1.0-freeze tmp/addendum/reports-addendum-<name>.tar.gz \
  tmp/addendum/MANIFEST.addendum-<name>.sha256 --repo ivory-26/intent4shell
# Verify: download, extract, `sha256sum -c MANIFEST.addendum.sha256`
```

The single sealed-test pass is claimed through [SEALED_TEST_RESERVATION.md](SEALED_TEST_RESERVATION.md).
The phase plan and current status are tracked on issue #25.
