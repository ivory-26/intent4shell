# Event-Day Input Data Guide

Organisers may provide input validation data during the evaluation window (format/arrival time
unknown as of 2026-12-24). This guide makes ingestion first-class, flexible, and strictly
evaluation-only.

## 1. Hard rules

- Event-day input is **inference-only**. It is never used for training, fine-tuning, calibration,
  threshold fitting, model/preset selection, or offline LLM calls.
- Save the raw file under `data/incoming/` (gitignored) with a timestamp and SHA-256; record
  `source: "event_day_input"` and `used_for_training: false` in all outputs.
- Support **labeled** files (score metrics: Top-1/Top-3/Macro-F1/ECE where labels map to the 77
  intents) and **unlabeled** files (report distributions + review rate + predictions export).
- Do not crash on unknown labels or columns: mark unknown label rows `label_valid: false` and
  report unmatched counts; ignore extra columns.
- Never commit raw event files or predictions containing real customer text to git; save outputs
  under gitignored `artifacts/reports/` and share/local-export as needed.

## 2. Accepted formats and column aliases (`ml/configs/ingest.yaml`)

Formats: `.csv` (UTF-8/UTF-8-SIG, comma or semicolon, RFC 4180 quoting), `.tsv`, `.json`
(array of objects, or `{items:[...]}`), and multipart upload in the Batch tab.

| Canonical field | Accepted column names (case-insensitive, trimmed) | Required |
|---|---|---|
| `text` | `text`, `message`, `customer_message`, `query`, `utterance`, `input`, `body` | yes (exactly one match; else actionable error listing accepted names) |
| `id` | `id`, `ticket_id`, `row_id`, `message_id` | no — auto `row_0001`, `row_0002`, … |
| `label` | `label`, `intent`, `intent_name`, `category`, `label_name`, `true_intent` | no |
| `note` / other | ignored or passed through as metadata | no |

Aliases are configurable in `ml/configs/ingest.yaml`; unknown extra columns are ignored and
counted in the summary. Duplicate text rows are kept with separate IDs.

## 3. CLI flow (`make ingest-event FILE=<path> [LABELED=auto]`)

Planned implementation in `ml/src/ingest_event.py`; runs in the same environment as the backend
(local Compose or host with the artifacts mounted):

```sh
make ingest-event FILE=data/incoming/organizer_day2.csv LABELED=auto
```

Steps:
1. Hash + copy raw input to `data/incoming/<timestamp>_<sha8>_<name>`; parse with aliases.
2. Validate rows; collect per-row errors (empty text, over `MAX_TEXT_LEN`, unknown label) without
   aborting the batch.
3. Call the same inference path as `POST /v1/route/batch` (tuned model by default; baseline
   optional) in chunks (≤500 items, chunk size 24–100); persist nothing to the feedback DB.
4. Write `artifacts/reports/event_input_summary.json` and
   `artifacts/reports/event_input_predictions.csv`.

### Outputs

`event_input_summary.json`: `source: "event_day_input"`, `used_for_training: false`,
`received_at`, `file_name`, `file_sha256`, `format`, `n`, `n_errors`, `column_mapping`, `model`,
`model_version`, `policy_version`, `runtime_used`, action/tier/queue counts, confidence
quantiles, `review_rate`, label-match counts; if labels exist: `accuracy_top1`,
`accuracy_top3`, `macro_f1`, `weighted_f1`, `ece15`, `auto_route_precision`, `coverage`, plus
`label_valid:false` count. `provenance: "measured_event_day_input"`.

`event_input_predictions.csv` columns: `id, text, predicted_intent, confidence,
review_recommendation, needs_review, action, queue_id, queue_name, risk_tier, p2, margin,
entropy_norm, energy_score, oos_flagged, cross_queue_conflict, reason_codes, explanation,
label_valid?, label?, runtime_used, model_version`. CSV cell neutralization applied on export for
formula-injection safety.

## 4. UI path

- **Batch tab:** drop the organiser file (or paste rows). Column-mapping UI shows detected
  `text/id/label` columns; chunked `POST /v1/route/batch`; scored summary when labels map;
  review-queue preview; export CSV/JSON.
- **Event-day card (Evidence & Scale):** appears only when `GET /v1/reports/event_input_summary`
  returns 200. Shows N, provenance, file hash/time, action distribution, confidence quantiles,
  review rate, and scored metrics if labeled; caption "evaluation-only, never trained on".

## 5. Formats we may receive — quick examples

CSV with labels:

```csv
id,message,intent
t1,"my card was swallowed by the atm lol",card_swallowed
t2,"I sent money yesterday and it still hasn't arrived",transfer_not_received_by_recipient
```

Unlabeled JSON:

```json
[{"ticket_id": "a1", "query": "why is my top up still pending?"},
 {"ticket_id": "a2", "query": "can I get a refund for a duplicate charge?"}]
```

Unknown label handling: a label not in the 77 exact strings (after trim/case normalization and
configured aliases) marks that row `label_valid:false`; the row's prediction is still returned,
and scored metrics use valid-label rows only (counts reported).

## 6. Provenance and disclosure

Every event-day table/chart must carry: source = event-day input, timestamp, file SHA-256,
`used_for_training: false`, and whether labels were present. If event data exposes a weakness,
report it honestly; do not re-tune on it. If the input contains real customer text, respect the
privacy notice: do not log text, do not paste into external LLMs, do not commit it.

## 7. Dry-run checklist

- Before Friday freeze: run `make ingest-event` against a renamed-column sample
  (`message,intent`), an unlabeled sample, and a file with an unknown label; verify outputs,
  counts, and `used_for_training: false`.
- Saturday 09:10 IST: re-test `make ingest-event` and the Batch tab with the sample file; keep a
  terminal ready in the repo root; confirm `data/incoming/` exists (gitignored).
