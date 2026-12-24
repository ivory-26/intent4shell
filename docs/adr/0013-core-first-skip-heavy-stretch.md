# ADR-0013: Core-first delivery and skipped heavy stretch items

**Status:** accepted (2026-12-24)

## Context
The fixed freeze window (~24h) and a demo laptop (possibly 8 GB RAM) make breadth risky. After
the organiser clarification, judging emphasizes a working single-message prototype, evidence of
fine-tuning, and explanation of results/limitations; scale and observability carry less weight.
Heavy stretch items compete for the same hours as docs, artifacts, and demo rehearsal.

## Decision
Ship all P0 core plus cheap P1 polish (dark mode, event-day card, policy workbench, fine-tuning
evidence panels, per-class/cost evidence). **Skip:** SR-1 Grafana/Prometheus/Loki/Tempo/Alloy
stack, SR-3b live ticket-stream simulator, Rung 5 SupCon, and Mahalanobis OOS comparison. No
stretch work starts before the Friday 17:30 core-green gate; any work merged has a hard stop at
19:00. Missing runs are recorded as `status: not_run` / `null` honestly; `/metrics`, structured
logs, `/healthz`, `/readyz`, and Modal built-in metrics remain core.

## Alternatives considered
- Attempt all stretches after core — high risk of breaking demo/docs and OOM on 8 GB laptop.
- ML stretches only (SupCon + Mahalanobis) — still costs GPU/time for low judge weight.
- P0 only — would miss cheap high-ROI polish like dark mode/evidence panels.

## Consequences
- Limitations doc explicitly lists skipped items and why.
- Laptop memory stays low (Compose core only); regression/debug/demo time is protected.
- If all core is green early, a stretch may still be attempted only with a written GO decision
  and revert-ready branch; default is no.
