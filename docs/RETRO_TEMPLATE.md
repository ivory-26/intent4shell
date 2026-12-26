# Post-Event Retrospective Template

Fill after the evaluation window closes and the stack is stopped (see
[SATURDAY_RUN_SHEET.md](SATURDAY_RUN_SHEET.md)). Fill blanks from notes or committed reports
only. No fabricated numbers, no raw customer or organiser text. Label every metric measured,
projected or illustrative. Related: [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) section F,
[RUNBOOK.md](RUNBOOK.md) section 13, [EVENT_DAY_DATA.md](EVENT_DAY_DATA.md).

## 1. Event metadata

| Field | Value |
|---|---|
| Event name | ____ |
| Date and time window (IST) | ____ |
| Frozen tag / commit sha | v1.0-freeze / ____ |
| Modal URL used | ____ |
| Vercel URL used | ____ |
| Local stack URL used | ____ |
| Quick Tunnel used (yes/no; URL) | ____ |
| `preflight_local_sat.txt` result / SHA-256 | ____ |
| `preflight_sat.txt` result / SHA-256 | ____ |
| Operator(s) and roles | ____ |
| GO / NO-GO at 09:15 | ____ |
| Modal flipped back to `min_containers=0` at (IST) | ____ |
| Local stack stopped at (IST) | ____ |

## 2. What was demoed

| Time (IST) | Surface (Triage / Batch / Evidence & Scale / API / event-day) | What was shown | Outcome |
|---|---|---|---|
| ____ | ____ | ____ | ____ |

## 3. Judge questions and answers log

Paraphrase questions. No personal data and no raw customer text. Do not name judges unless they
ask to be credited.

| # | Time (IST) | Question (paraphrased) | Answer given | Follow-up / owner |
|---|---|---|---|---|
| 1 | ____ | ____ | ____ | ____ |

## 4. Incidents timeline

| Time (IST) | Symptom | Action taken | Minutes affected | Resolved (yes/no) | Follow-up issue |
|---|---|---|---|---|---|
| ____ | ____ | ____ | ____ | ____ | ____ |

## 5. What worked / what didn't

### Worked

- ____

### Didn't work or was awkward

- ____

## 6. Metrics observed

Cite committed reports under `artifacts/reports/` (published with the Release manifest) or the
frozen Release manifest. Label each row `measured`, `projected` or `illustrative`. Event-day
organiser metrics come from `event_input_summary.json` (`provenance: measured_event_day_input`,
evaluation-only, never trained on) and are reported as event-day input, not field evidence.
Feedback counts come from `/v1/feedback/stats` (metadata only).

| Metric | Value | Source report / endpoint | Label (measured / projected / illustrative) | Notes |
|---|---|---|---|---|
| ____ | ____ | ____ | ____ | ____ |

## 7. Privacy check

- [ ] No raw organiser or customer text committed, archived or sent to an external LLM.
      Done at ____ IST / initials ____
- [ ] `data/incoming/` stays local (gitignored); raw files and
      `artifacts/reports/event_input_predictions.csv` were not copied into git, docs, issues or
      PRs. Done at ____ IST / initials ____
- [ ] Feedback DB stores metadata only (`STORE_TEXT=false` on Modal, forced in Compose); the
      `/v1/feedback/stats` export contains no raw text. Done at ____ IST / initials ____
- [ ] Logs, reports and the Q&A log contain no raw text or personal data.
      Done at ____ IST / initials ____
- [ ] Event-day data was inference only: no training, fine-tuning, calibration, threshold or
      preset selection on it. Done at ____ IST / initials ____
- [ ] The demo-only no-personal-data UI notice was visible during the window.
      Done at ____ IST / initials ____

## 8. Archive list

Keep final reports, feedback stats (metadata only) and the artifacts manifest hash. Never archive
raw organiser data, `event_input_predictions.csv`, DB files, `.env`, or anything containing
customer text. Record the SHA-256 of each archived file.

| Item | Location after event | SHA-256 | Status / owner |
|---|---|---|---|
| Final reports (`artifacts/reports/*.json`) | ____ | ____ | ____ |
| `artifacts/MANIFEST.sha256` (frozen Release manifest) | ____ | ____ | ____ |
| `k6_summary.json` (if published as a Release asset) | ____ | ____ | ____ |
| Feedback stats export (metadata only, `/v1/feedback/stats`) | ____ | ____ | ____ |
| `preflight_local_sat.txt` (local only) | ____ | ____ | ____ |
| `preflight_sat.txt` (local only) | ____ | ____ | ____ |
| `event_input_summary.json` (evaluation-only, no raw text; local only) | ____ | ____ | ____ |
| Release URL + tag commit sha | ____ | n/a | ____ |

Never archive: raw organiser files under `data/incoming/`, `event_input_predictions.csv`,
feedback DB files, `.env`.

## 9. Follow-up issues

| # | Title | Owner | Priority (P0/P1/P2) | Issue link | Notes |
|---|---|---|---|---|---|
| 1 | ____ | ____ | ____ | ____ | ____ |

## 10. Retro sign-off

| Field | Value |
|---|---|
| Retro completed at (IST) | ____ |
| Completed by / initials | ____ |
| Reviewed by / initials | ____ |
