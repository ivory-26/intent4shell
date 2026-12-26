# Docs Assets

Assets referenced by the README and docs. Nothing here is illustrative: every image is either
captured from the deployed build or rendered from a report JSON published on the `v1.0-freeze`
GitHub Release. Each chart carries a footer with its source file, split, provenance and `git_sha`.

## Screenshots (deployed `v1.0-freeze` build, f7dcaf9)

These show the frozen `v1.0-freeze` build (commit `f7dcaf9`, Vercel deployment
`dpl_GTQAznLPjk6XZTTesYU5RdLgH6rY`). They were captured between about 14:09 and 14:15 IST on
2026-12-26 from <https://intent4shell.vercel.app> in a fresh headless Chromium context (no cookies
or storage), backed by the Modal API. Deployment incident: at about 14:17 IST a new Vercel Git link
auto-deployed `main` (`6dd63fc`, which includes post-freeze frontend PR #79) to production. At
about 14:26 IST the frozen-tag deployment above was promoted back to production and the Git link
was removed, so the live URL again served the tag build. Later, at the owner's request, a separate
thread deployed `main@82b0405` (post-freeze frontend PR #79, new Chat/Triage UI) to production at
14:36:53 IST as `dpl_5pHaN7T41Yg3rZHRjqnRbqTzBqmp` (bundle `index-we8Dwwcc.js`); after a brief
re-promote of the tag build at 14:49 IST that user-requested deployment was restored at about
14:52 IST and remains live. The screenshots above document the frozen `v1.0-freeze` tag build
captured at 14:09–14:15 IST, before either change; the live frontend since 14:36 IST is
`main@82b0405` while the Modal API, models, policies and artifacts stay at the tag `f7dcaf9`. The footer of every console screenshot
shows `mode=live`, `Commit f7dcaf9401` (the `v1.0-freeze` tag commit), `Artifact 5d446a7f2a` (the
first 10 hex of `models/tuned/onnx/model_fp32.onnx` in `MANIFEST.sha256`) and `contract=1.1.0`.
All text shown is either an authored demo preset, the authored sample batch, or public BANKING77
training rows (failure gallery). No personal data.

| File | View | What it shows |
|---|---|---|
| [`screenshots/overview.png`](screenshots/overview.png) | Overview landing, 1440x900 | Landing hero |
| [`screenshots/triage.png`](screenshots/triage.png) | Triage, preset 01 | Live `/v1/route` verdict: AGENT_ASSIST, MEDIUM tier, gate trace, signals |
| [`screenshots/triage_cross_queue.png`](screenshots/triage_cross_queue.png) | Triage, preset 03 | Live verdict for the cross-queue preset (AGENT_ASSIST on the live model) |
| [`screenshots/triage_mobile.png`](screenshots/triage_mobile.png) | Triage, 390x844 @2x | Mobile layout |
| [`screenshots/batch.png`](screenshots/batch.png) | Batch | Live `/v1/route/batch` on the 8-row authored sample (one invalid label flagged) |
| [`screenshots/evidence.png`](screenshots/evidence.png) | Evidence & Scale, top | Ablation ladder (val, selection diagnostic), training loss, augmentation |
| [`screenshots/evidence_scale.png`](screenshots/evidence_scale.png) | Evidence & Scale, middle | Policy workbench summary, k6 probe table, volume calculator (projected) |
| [`screenshots/failure_gallery.png`](screenshots/failure_gallery.png) | Evidence & Scale, failure gallery | OOF error taxonomy cards (train_fit OOF) |

The "Scored metrics" strip in `batch.png` is computed on the 8 sample rows only. It is a UI
demonstration, not a model metric. The cross-queue preset routed AGENT_ASSIST, not
HUMAN_ESCALATE, on the live build; the screenshot records what the build did. The live
`/v1/reports/eval_summary` and `/v1/reports/event_input_summary` returned 404 at capture time,
so no test-split numbers appear in these screenshots.

## Charts (rendered from report JSONs)

Rendered with [`make_charts.py`](make_charts.py) from Release files whose SHA-256 matched
`MANIFEST.sha256` / `MANIFEST.addendum-p3.sha256` / `MANIFEST.addendum-test.sha256`:

| File | Source report (Release asset) | Split / provenance | Label |
|---|---|---|---|
| [`charts/loss_curves_rung0_vs_tuned.png`](charts/loss_curves_rung0_vs_tuned.png) | `reports/training_log.json` (`artifacts.tar.gz`) | train loss on `train_fit` (n=9003); val loss on `val` (n=1000) | measured; val is a selection diagnostic only |
| [`charts/k6_summary_chart.png`](charts/k6_summary_chart.png) | `reports/k6_summary.json` (`reports-addendum-p3.tar.gz`) | `local_compose_benchmark`, `onnx_int8` only, 30 s stages | measured; preliminary scoped probe; 50x is load shedding (503s) |
| [`charts/confused_pairs.png`](charts/confused_pairs.png) | `reports/error_taxonomy.json` (`artifacts.tar.gz`) | `train_fit` 5-fold OOF (n=9003) | measured |
| [`charts/reliability_calibrated.png`](charts/reliability_calibrated.png) | `reports/eval_summary.json` (`reports-addendum-test.tar.gz`) | sealed `test` (n=3080), single post-freeze pass, `test_eval_count: 1` | measured; plots the report's calibrated `reliability_bins` only (temperature fit on `train_fit` OOF); raw vs calibrated ECE-15 is in each panel title because raw bins are not in the report; bins with few rows are noisy (counts printed per point) |
| [`charts/risk_coverage_curve.png`](charts/risk_coverage_curve.png) | `reports/eval_summary.json` (`reports-addendum-test.tar.gz`) | sealed `test` (n=3080) | measured; the 10 coverage points are the report's own; nothing tuned on test |

Reproduce:

```sh
tar -xzf artifacts.tar.gz reports
tar -xzf reports-addendum-p3.tar.gz          # adds reports/k6_summary.json
tar -xzf reports-addendum-test.tar.gz        # adds reports/eval_summary.json and probe reports
python docs/assets/make_charts.py --reports reports
```

## Not yet produced

| File (planned) | Source | Status |
|---|---|---|
| `architecture.svg` | hand-maintained | Not produced; the diagram lives in `ARCHITECTURE.md` |

Rules: no fabricated numbers, no mock-mode screenshots presented as live, no personal data in
screenshots, PNG for UI, SVG/Mermaid for diagrams. Reliability and risk-coverage charts are drawn
only from the single post-freeze test pass, never from `val`.
