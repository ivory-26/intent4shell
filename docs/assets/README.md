# Docs Assets

Planned generated assets referenced by the README and docs. Nothing here is illustrative;
every image is captured from the working build or generated from committed reports.

| File (planned) | Source | Rules |
|---|---|---|
| `loss_curves_rung0_vs_tuned.png` | `training_log.json` | Real per-epoch losses; label rung/seed |
| `reliability_raw_vs_calibrated.png` | `eval_summary.json` | Test split, n, split label |
| `risk_coverage_curve.png` | `eval_summary.json` | Mark tuning/optimized points honestly |
| `confused_pairs.png` | `error_taxonomy.json` | OOF only; cross-queue pairs highlighted |
| `k6_summary_chart.png` | `k6_summary.json` | Hardware + measured vs projected label |
| `architecture.svg` | hand-maintained | Matches `ARCHITECTURE.md` |
| `screenshots/triage.png` | deployed Vercel UI | Real Triage verdict; no PII |
| `screenshots/batch.png` | deployed UI | Labeled or unlabeled summary visible |
| `screenshots/evidence.png` | deployed UI | Provenance/split visible |
| `screenshots/failure_gallery.png` | deployed UI | Honest failure example |

Rules: no fabricated numbers, no mock-mode screenshots presented as live, no personal data in
screenshots, prefer PNG for UI and SVG/Mermaid for diagrams. Update screenshots after final
deploy and before freeze.
