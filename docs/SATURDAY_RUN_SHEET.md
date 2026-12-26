# Saturday Run Sheet: 26 Dec 2026 (IST)

Operator run sheet for the evaluation window. All times IST (UTC+5:30). Run every command from the repository root in Git Bash on Windows (`"C:\Program Files\Git\bin\bash.exe"`, not WSL `bash`) or a Linux/macOS shell. Tick `Done at ____ IST / initials ____` only after the expected result is seen. Related: [RUNBOOK.md](RUNBOOK.md) sections 7, 11 and 13, [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) section F, [RETRO_TEMPLATE.md](RETRO_TEMPLATE.md).

**Freeze rule:** the tree stays on the frozen tag. The only deploy on Saturday is the `MODAL_MIN_CONTAINERS` flip from the same frozen tree. No code, config, contract, policy, artifact or Vercel build changes. Vercel already points at the Modal URL from Friday. No training or tuning on organiser data.

## Placeholders

- `<modal-url>`: Modal web endpoint printed by `modal deploy`, no trailing slash, e.g. `https://<workspace>--intentfit-api.<region>.modal.run`
- `<vercel-origin>`: exact Vercel production origin, scheme + host, no trailing slash, no path, e.g. `https://<app>.vercel.app`
- `<vercel-url>`: Vercel production URL opened in the browser (same origin as above)
- `<tag-sha>`: commit the annotated tag `v1.0-freeze` points to

## Pre-reqs (Friday after 21:30, or Saturday 08:30-08:45 IST)

### P1. Frozen tree

```sh
git fetch origin main --tags
git checkout v1.0-freeze
git status --short                 # expected: no output (clean tree)
git describe --tags --exact-match  # expected: v1.0-freeze
git rev-parse HEAD                 # record as <tag-sha>
```

Expected: detached HEAD on the annotated tag `v1.0-freeze`, clean working tree, `<tag-sha>` recorded. Do not switch branches on Saturday.

- [ ] Done at ____ IST / initials ____

### P2. Artifacts fetched and verified

```sh
infra-eval/deploy/fetch_artifacts.sh
python infra-eval/deploy/verify_artifacts.py --layout --strict
```

Expected: `fetch_artifacts: OK tag=v1.0-freeze asset=artifacts.tar.gz files=<N> dest=<repo>/artifacts` (or `fetch_artifacts: up-to-date`), then `verify_artifacts: OK (<N> files)`. If the destination exists and differs, re-run with `--force`; the old copy moves to `artifacts.bak.<UTC timestamp>`, never deleted. `artifacts/` is gitignored; never commit it.

- [ ] Done at ____ IST / initials ____

### P3. Modal CLI and shell env for both deploys

```sh
pip install -r infra-eval/deploy/requirements.txt   # modal==1.7.1 pin, once per environment
modal token new                                     # or export MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in this shell
export CORS_ORIGINS="<vercel-origin>"
export COMMIT_SHA="$(git rev-parse HEAD)"
# export MODAL_SECRET_NAME="<secret-name>"   # only if Friday's deploy attached a Modal Secret
# export MODAL_APP_NAME="intentfit"          # default; set only if Friday used another name
```

Expected: `echo "$CORS_ORIGINS"` prints the exact Vercel origin with no trailing slash; `echo "$COMMIT_SHA"` equals `<tag-sha>`. `CORS_ORIGINS` is baked into the Modal image at deploy time; omitting it falls back to localhost origins and breaks the Vercel frontend. Omitting `MODAL_SECRET_NAME` drops `ADMIN_TOKEN` / `TEXT_HASH_SALT` from the container. Never put tokens in a repo file. Keep this terminal for the 09:00 and 14:50 deploys. The artifacts Volume `banking77-artifacts` was populated Friday (RUNBOOK section 7); if not, run `infra-eval/deploy/upload_artifacts.sh` before the flip, since deploy fails loudly if the Volume is missing.

- [ ] Done at ____ IST / initials ____

## 08:45-09:00: local Compose cold start

### 1. 08:45 Start the local stack

For an empty feedback DB first run `docker compose -f infra-eval/docker-compose.yml down -v` (deletes the `sqlite_data` volume). `make up` passes `../.env` into the backend via `env_file`; a shell `export` alone does not reach the container, so set `COMMIT_SHA` there. `.env` is gitignored; never commit it.

```sh
TAG_SHA="$(git rev-parse HEAD)"
[ -f .env ] || cp .env.example .env
grep -q '^COMMIT_SHA=' .env || echo "COMMIT_SHA=$TAG_SHA" >> .env
make up     # = docker compose -f infra-eval/docker-compose.yml up -d --build
docker compose -f infra-eval/docker-compose.yml ps
curl -fsS http://127.0.0.1:8000/healthz
curl -fsS http://127.0.0.1:8000/readyz
```

Expected: `backend` and `frontend` running and healthy (`backend` healthcheck hits `/readyz`). `/healthz` JSON shows `status: "ok"`, `runtime_mode` not `stub`, `feedback_storage: "sqlite"`, `commit_sha` equal to `<tag-sha>`, and `artifact_sha256` equal to an `.onnx` hash in `artifacts/MANIFEST.sha256`. `/readyz` returns 200 with `status: "ready"`. The first build can take several minutes; watch `docker compose -f infra-eval/docker-compose.yml logs -f backend` if needed.

- [ ] Done at ____ IST / initials ____

### 2. 08:50 Local preflight

```sh
infra-eval/preflight.sh --target local --out preflight_local_sat.txt
```

Expected: one `PASS|FAIL|SKIP` line per check, final line `PREFLIGHT: PASS (<N> pass, <M> skip)`, exit code 0. Investigate any `FAIL` before the window opens; do not change frozen code. `preflight_local_sat.txt` is a local working file; do not commit it.

- [ ] Done at ____ IST / initials ____

### 3. 08:55 Reset demo state and open the tabs

```sh
API_BASE_URL=http://localhost:3000 make demo-reset
```

Expected: `demo-reset: cleared <n> rows from ./data/feedback.db` (or `no database at ./data/feedback.db (nothing to clear)`), then `demo-reset: reset live policy overlays (model=both)`, exit code 0. If the backend has `ADMIN_TOKEN` set in `.env`, pass the same value in the shell (`ADMIN_TOKEN=<token> API_BASE_URL=http://localhost:3000 make demo-reset`) or the reset returns HTTP 401. Compose keeps its feedback DB in the `sqlite_data` volume, not `./data/feedback.db`; this command clears the host DB if present and resets live policy overlays. Then open `http://localhost:3000`: Triage, Batch and Evidence & Scale tabs load real reports (no `PENDING` placeholders), and Triage runs a preset showing predicted intent, confidence and review recommendation.

- [ ] Done at ____ IST / initials ____

## 09:00-09:15: Modal flip and verification

### 4. 09:00 Flip Modal to `min_containers=1`

```sh
MODAL_MIN_CONTAINERS=1 CORS_ORIGINS="<vercel-origin>" modal deploy infra-eval/deploy/modal_app.py
```

Expected: deploy succeeds from the frozen tree and prints the web endpoint URL; record it as `<modal-url>` (it should match Friday's Vercel build target). `MODAL_MIN_CONTAINERS` accepts only `0` or `1`; `max_containers` stays fixed at `1` for single-writer SQLite. `COMMIT_SHA` and `MODAL_SECRET_NAME` come from the P3 shell exports.

- [ ] Done at ____ IST / initials ____

### 5. 09:02 Warm and verify `/healthz`

```sh
curl -fsS <modal-url>/healthz
grep '\.onnx$' artifacts/MANIFEST.sha256
```

Expected: HTTP 200 JSON with `status: "ok"`, `runtime_mode` not `stub`, `contract_version: "1.2.0"`, `feedback_storage: "sqlite"`, `commit_sha` equal to `<tag-sha>`, and `artifact_sha256` equal to one of the `.onnx` hashes printed from `artifacts/MANIFEST.sha256`. Retry once if the first call waits on container start.

- [ ] Done at ____ IST / initials ____

### 6. 09:04 One `POST /v1/route`

```sh
curl -fsS -X POST <modal-url>/v1/route \
  -H 'Content-Type: application/json' \
  -d '{"text":"my card got swallowed by the ATM yesterday, how do I get it back?","model":"tuned"}'
```

Expected: HTTP 200 JSON with `request_id` (`req_` + 16 hex), `predicted_intent`, `confidence` in [0, 1], `review_recommendation` one of `AUTO_ROUTE` / `AGENT_ASSIST` / `HUMAN_ESCALATE`, and `needs_review` true or false. Body fields per [API_EXAMPLES.md](API_EXAMPLES.md): `text` required, `model` optional (`tuned` or `baseline`). The sentence is a public demo example, not customer text.

- [ ] Done at ____ IST / initials ____

### 7. 09:06 CORS from the Vercel origin

```sh
curl -sS -i -X OPTIONS <modal-url>/v1/route \
  -H "Origin: <vercel-origin>" \
  -H "Access-Control-Request-Method: POST" \
  -H "Access-Control-Request-Headers: content-type"
```

Expected: HTTP 2xx and header `access-control-allow-origin: <vercel-origin>` (exact match). Then open `<vercel-url>` in an incognito window and on a phone; run one Triage preset on each. Expected: no CORS errors and the header build sha matches the tag. If CORS fails, see incident quick actions.

- [ ] Done at ____ IST / initials ____

### 8. 09:08 Live SHA check

The frozen tag tree cannot contain the README freeze record: it lands in a docs-only commit on `main` after the tag ([RELEASE.md](RELEASE.md) step 4). Check the `main` README instead:

```sh
git fetch origin main
mkdir -p tmp && git show origin/main:README.md > tmp/README.main.md
python scripts/release/check_live_sha.py --tag v1.0-freeze --api-url <modal-url> --api-url http://127.0.0.1:8000 \
  --frontend-url <vercel-url> --readme tmp/README.main.md
```

Expected: exit code 0 and `LIVE_SHA: PASS` (Modal API, local API, frontend bundle and the `main` README all agree on the tag commit). If the docs-only README commit has not landed yet, the README line FAILs while the API and frontend lines PASS; record the README item as pending in the checklist and continue. If an API reports a mismatch, check `/healthz` `commit_sha` on both APIs before the window opens.

- [ ] Done at ____ IST / initials ____

### 9. 09:10 Event-ingest sample retest

> [!WARNING]
> At the time of writing `ml/src/ingest_event.py` (called by `make ingest-event`) is not on
> `main`; it is ML-lane work (see [EVENT_DAY_DATA.md](EVENT_DAY_DATA.md)). If it is still missing
> on the frozen tag, use the Batch tab for organiser files and mark this step not run. The
> expected output fields below come from EVENT_DAY_DATA.md, not from a run.

```sh
mkdir -p data/incoming
cat > data/incoming/sample_labeled.csv <<'CSV'
id,message,intent
t1,"my card was swallowed by the atm lol",card_swallowed
t2,"I sent money yesterday and it still hasn't arrived",transfer_not_received_by_recipient
CSV
make ingest-event FILE=data/incoming/sample_labeled.csv LABELED=auto
python -c "import json; d=json.load(open('artifacts/reports/event_input_summary.json')); print({k: d.get(k) for k in ('source','used_for_training','provenance','n','n_errors')})"
```

Expected: `event_input_summary.json` and `event_input_predictions.csv` written under `artifacts/reports/` (gitignored). The printed dict shows `source: 'event_day_input'`, `used_for_training: False`, `provenance: 'measured_event_day_input'`, `n: 2`, `n_errors: 0`. `data/incoming/` is gitignored and holds the hashed copy of the raw input. Never commit the raw input or the predictions CSV. Optionally drop the same file into the Batch tab. Fields and format rules: [EVENT_DAY_DATA.md](EVENT_DAY_DATA.md).

- [ ] Done at ____ IST / initials ____

### 10. 09:12 Modal preflight

```sh
infra-eval/preflight.sh --target modal --base-url <modal-url> --origin <vercel-origin> --out preflight_sat.txt
sha256sum preflight_sat.txt
```

Expected: one line per check, final line `PREFLIGHT: PASS (<N> pass, <M> skip)`, exit code 0. Keep `preflight_sat.txt` locally. Do not commit it unless it contains no secrets or raw input text. Record its path and the SHA-256 from `sha256sum` next to the section F checkbox in [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) and in the sign-off below.

- [ ] Done at ____ IST / initials ____

### 11. 09:15 GO / NO-GO

All checks above green: record GO and continue to the live window. If not, record NO-GO, run the demo on local Compose only (`http://localhost:3000`), and flip Modal back to `min_containers=0` with step 13 now.

GO / NO-GO: ____

- [ ] Done at ____ IST / initials ____

## 09:30-14:45: live window rules

### 12. During the window

- [ ] No redeploy of Modal or Vercel. No code, config, policy or artifact changes. The frozen tag stays checked out.
- [ ] Evaluation: Triage single-message (predicted intent, calibrated confidence, review recommendation), presets, judge fresh messages, Batch and unlabeled CSV, Evidence & Scale, and the event-day card after ingest.
- [ ] Judge Q&A: log each question and answer in a scratch note for the retro. Paraphrase; no personal data and no raw customer text.
- [ ] Organiser data: inference only. Save the raw file under `data/incoming/` (gitignored) with a timestamp (UTC) and SHA-256, ingest it, show the event-day card. Never train, fine-tune, calibrate, tune or select on it. Never commit the raw file, `event_input_predictions.csv`, or paste it into an external LLM.

```sh
mkdir -p data/incoming
cp <organiser-file> data/incoming/raw_event_day.csv
date -u +%Y%m%dT%H%M%SZ
sha256sum data/incoming/raw_event_day.csv
make ingest-event FILE=data/incoming/raw_event_day.csv LABELED=auto
```

`make ingest-event` also copies the raw input to `data/incoming/<timestamp>_<sha8>_<name>` and records `file_sha256` and `received_at` in `event_input_summary.json`.

**Incident quick actions** (full table: [RUNBOOK.md section 13](RUNBOOK.md#13-incident-playbook-live-window); failure playbook: [DEMO_SCRIPT.md](DEMO_SCRIPT.md)):

| Symptom | Immediate action |
|---|---|
| Modal cold, slow, 429 or 503 | Retry once. Switch to local Compose `http://localhost:3000`; say "cloud is cold, local copy uses the same artifacts". |
| Vercel calls blocked (CORS) | Do not redeploy during the window. Use local Compose UI; show the API via `/docs`. |
| Frontend stale build | Hard refresh. Compare the header build sha and `/healthz` `commit_sha` with `<tag-sha>`. |
| Feedback write fails | Routing still responds. Note the single-writer limit; show `/v1/feedback/stats`. Do not change config. |
| Large CSV slow | Reduce rows or paste at most 100 lines; point to `make ingest-event`. |
| Organiser file format unknown | Inspect headers; use the Batch tab column mapping or paste rows; run `make ingest-event`. Never commit the raw file. |
| Total network outage | Hotspot; run everything locally on Compose (artifacts are local). |

- [ ] Done at ____ IST / initials ____

## After 14:50: shutdown

### 13. 14:50 Flip Modal back to `min_containers=0`

```sh
MODAL_MIN_CONTAINERS=0 CORS_ORIGINS="<vercel-origin>" modal deploy infra-eval/deploy/modal_app.py
```

Expected: deploy succeeds and prints the same web endpoint URL. Re-export `CORS_ORIGINS`, `COMMIT_SHA` (and `MODAL_SECRET_NAME` / `MODAL_APP_NAME` if used) first if this is a new shell.

- [ ] Done at ____ IST / initials ____

### 14. 14:52 Confirm zero active containers

```sh
modal container list
modal container list --json | python -c "import json,sys; print([c.get('container_id') for c in json.load(sys.stdin) if c.get('app_name') == 'intentfit'])"
# optional: modal app list    (shows intentfit deployed)
```

Expected: no container listed for the app; the JSON filter prints `[]`. Replace `intentfit` if Friday used a different `MODAL_APP_NAME`. If a container is still listed right after the redeploy, wait up to the 300 s scaledown window (`scaledown_window=300` in [modal_app.py](../infra-eval/deploy/modal_app.py)) and check again. Never run `modal app stop`; it undeploys the app.

- [ ] Done at ____ IST / initials ____

### 15. 14:54 Stop local Compose

```sh
make down     # = docker compose -f infra-eval/docker-compose.yml down; keeps the sqlite_data volume
```

Expected: `backend` and `frontend` containers removed. The `sqlite_data` volume is kept for post-event feedback stats (metadata only). If a Cloudflare Quick Tunnel was started during the window, stop it (Ctrl-C) and close that terminal.

- [ ] Done at ____ IST / initials ____

### 16. 14:56 Verify nothing is left serving

```sh
curl -sS --max-time 5 http://127.0.0.1:8000/healthz    # expected: connection refused (curl exit 7)
curl -sS --max-time 5 http://localhost:3000/            # expected: connection refused (curl exit 7)
modal container list                                    # expected: no container for the app
```

What this does and does not prove:

- Local Compose: both curl calls fail to connect. Nothing listens on `:8000` or `:3000`; any Quick Tunnel is closed.
- Modal: the app stays deployed with `min_containers=0`. The demo URL is not deleted and still accepts requests: a route or feedback POST would cold-start a container (at most `max_containers=1`). The control is zero listed containers plus `MODAL_MIN_CONTAINERS=0` recorded in step 13. Do not claim the Modal URL refuses writes.
- Vercel: the static SPA at `<vercel-url>` stays online. Its API calls would cold-start Modal; nothing runs locally.

- [ ] Done at ____ IST / initials ____

### 17. 14:58 Record in the checklist and retro

Tick the section F lines in [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) (08:45 local start, 09:00 Modal checks, 09:30-14:45 evaluation and ingest, judge Q&A log, 14:50 shutdown, post-event archive). Attach `preflight_sat.txt` path and SHA-256. Fill [RETRO_TEMPLATE.md](RETRO_TEMPLATE.md) after the event.

- [ ] Done at ____ IST / initials ____

## Rollback and abort criteria

Local Compose is the backup stage and serves the same frozen artifacts at `http://localhost:3000` (SPA plus same-origin API proxy). If a public URL is needed, optional Cloudflare Quick Tunnel per RUNBOOK section 5:

```sh
cloudflared tunnel --url http://localhost:3000
```

The tunnel is public and short-lived. It exposes `/metrics`, `/docs` and `/openapi.json` publicly while open; close it right after the demo. Never paste real customer data while it is open. Tunnelled clients share one per-IP rate-limit bucket. If `cloudflared` is unavailable, the local stack remains the stage.

Switch or abort when:

- Modal cold, slow, 429 or 503 after one retry: switch to local Compose.
- CORS blocked from Vercel and not fixable without a redeploy: use the local Compose UI; do not redeploy during the window.
- Feedback write fails: routing still works; show `/v1/feedback/stats`; do not change config.
- Network outage: hotspot; run everything locally on Compose.
- Frontend stale: hard refresh; compare `/healthz` `commit_sha` with `<tag-sha>`.
- Never change code, config, policy, artifacts or training during the window. If a regression is found after the window, follow [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) section G: `git revert <merge>` and redeploy the last green tag / Release.

**Cost guard:** never leave `min_containers=1` overnight. Run step 13 right after the window closes, even if the demo ends early. RUNBOOK section 7: "Never leave warm 24/7 (approx. $1.52/day at 1c/2GiB, $3.03/day at 2c/4GiB preemptible; eval window ~$0.33/$0.66)." This function is `cpu=2`, `memory=4096` (2c/4GiB). See RUNBOOK section 7 for the source.

## Sign-off

| Field | Value |
|---|---|
| Event / date | ____ |
| Frozen tag / commit sha | v1.0-freeze / ____ |
| `<modal-url>` | ____ |
| `<vercel-origin>` | ____ |
| `preflight_local_sat.txt` result | ____ |
| `preflight_sat.txt` result / SHA-256 | ____ |
| GO / NO-GO at 09:15 | ____ |
| Modal flipped back to `min_containers=0` at (IST) | ____ |
| Local Compose stopped at (IST) | ____ |
| Operator name / initials | ____ |
| Signed at (IST) | ____ |
