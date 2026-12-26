# Runbook

Operational guide for local development, training, export, deployment, the Friday freeze, and
Saturday evaluation. All times **IST (UTC+5:30)**. Commands marked *planned* are the target
interface for lane code; exact flags live in `Makefile` / `contracts/README.md` once implemented.
Never run credentialed steps with secrets in the repo or shell history; use your own accounts
(confirmed ready: GitHub, Modal, Kaggle/Colab, Vercel).

## 1. First-time setup (every clone and every contributor/agent)

```sh
git clone https://github.com/ivory-26/intent4shell.git
cd intent4shell
bash scripts/install-hooks.sh      # or: make install-hooks (activates .githooks/pre-commit)
cp .env.example .env               # never commit .env
python -m venv .venv && . .venv/bin/activate   # local Python 3.11+ preferred; containers use 3.11
```

The commit-size hook (600 lines / 20 files, agent-agnostic) is tracked; `make hooks-check`
verifies it. If you must make a deliberate large commit (e.g., lockfile), use
`ALLOW_BULK_COMMIT=1 git commit ...` and explain in the commit body.

## 2. ML toolchain (Lane 1, Kaggle T4 x2 / Colab T4)

**Stack A (primary, pinned):** `transformers==4.57.6`, `optimum==2.1.0`,
`optimum-onnx[onnxruntime]==0.1.0`, `onnx==1.24.0`, `onnxruntime==1.32.0`,
`tokenizers==0.22.2` (not 1.0.0), `torch==2.10.0` (CPU index for bench/local; Kaggle supplies CUDA),
`datasets==4.5.0`, `accelerate==1.16.0`, `scikit-learn`, `scipy`, `numpy`.

Run `pip install --dry-run` + `pip check` before long jobs; on Kaggle create a venv with
`--system-site-packages` to reuse preinstalled torch, then pin the rest. **Do not mix
transformers 5.x with optimum 2.1.0.** Stack B fallback (native `transformers 5.x` +
`torch.onnx.export(dynamo=True)` + `onnxruntime.quantization.quantize_dynamic`, no optimum) is
documented in `ml/requirements.txt` if export stalls. Record `pip freeze`, GPU/driver, wall time
in every report.

### Data and splits (planned)

```sh
python ml/src/data_audit.py --config ml/configs/banking77.yaml --out artifacts/splits.json --verify-contract contracts/splits.json
# regenerates the complete split manifest at gitignored artifacts/splits.json (90/10 stratified
# seed 42 + 5 folds, test 3,080 sealed) and verifies every role/fold/manifest SHA-256 against
# the tracked expected hashes in contracts/splits.json (fail-fast on mismatch)
# writes label_map.json (HF ClassLabel order), data audit summary; verifies 77 exact labels,
# counts 10,003/3,080, test not read by trainers
```

### Training and calibration (planned)

```sh
python ml/src/train_fold.py --config ml/configs/rung0_vanilla.yaml   # baseline first
python ml/src/train_fold.py --config ml/configs/rung1_llrd_ls.yaml   # fast ladder on train_fit->val
python ml/src/train_fold.py --config ml/configs/rung2_rdrop.yaml --selected-ls 0.05
python ml/src/train_fold.py --config ml/configs/rung3_classweight.yaml --selected-ls 0.05
python ml/src/train_fold.py --config ml/configs/rung4_aug.yaml --selected-ls 0.05
python ml/src/oof_soup.py       --folds 5 --soup uniform,greedy   # OOF for Rung 0 + winning rung; LOFO if soup
python ml/src/calibrate_policy.py --oof artifacts/oof/ --val split --soup none   # T, energy quantile, CM-TO, Bayes diagnostic
python -m ml.src.error_analysis --oof artifacts/oof/r3 --policy artifacts/policy/routing_policy.tuned.json --sidecar "$SIDECAR_JSON" --outer-actions "$OUTER_ACTIONS_NPZ" --text-hashes "$TEXT_HASHES_JSON" --texts-json "$TEXTS_JSON" --token-counts-json "$TOKEN_COUNTS_JSON" --max-token-length 128 --splits artifacts/splits.json --provenance measured --out artifacts/reports/error_taxonomy.json   # see ml/ROBUSTNESS.md
# Export CLI (Issue #6) — export/verification only; does NOT authorize or trigger live deployment.
# 1) Dry run (deps and evidence status only):
python -m ml.src.export_cli --dry-run
# 2) Tiny offline smoke (random 77-class DistilBERT FP32+INT8 head check):
python -m ml.src.export_onnx --smoke --out-dir "$TMP_SMOKE_DIR"
# 3) Non-activating candidate verification (pre-freeze):
python -m ml.src.export_cli --verify-candidate --out-dir "$CAND_DIR" --descriptor "$DESC_JSON" --approval-record "$APPROVAL_JSON" --model-version "$MODEL_VER" --training-rung "$RUNG" --config-sha256 "$CONFIG_SHA256"
# 4) Pre-freeze bundle verification (without and with optional --sealed-state receipt):
python -m ml.src.export_cli --prefreeze-stage --out-dir "$PREFREEZE_DIR"
python -m ml.src.export_cli --prefreeze-stage --out-dir "$PREFREEZE_DIR" --sealed-state "$SEALED_STATE_JSON"
# 5) Authorized production export — FP32-only (stages & verifies bundle; does not deploy/activate):
python -m ml.src.export_cli --production --out-dir "$OUT_DIR" --descriptor "$DESC_JSON" --approval-record "$APPROVAL_JSON" --freeze-record "$FREEZE_JSON" --policy-fp32 "$POLICY_FP32_JSON" --policy-fp32-runtime-record "$POLICY_FP32_RT_JSON" --val-replay-bundle "$VAL_REPLAY_JSON" --model-version "$MODEL_VER" --training-rung "$RUNG" --config-sha256 "$CONFIG_SHA256" --git-sha "$GIT_SHA"
# 6) Authorized production export with optional INT8 candidate evidence (all 4 INT8 flags together)
#    and maintainer-approved FP32 runtime override (RUNTIME_OVERRIDE_REASON cites Issue #6 comment #8073272034):
python -m ml.src.export_cli --production --out-dir "$OUT_DIR" --descriptor "$DESC_JSON" --approval-record "$APPROVAL_JSON" --freeze-record "$FREEZE_JSON" --policy-fp32 "$POLICY_FP32_JSON" --policy-fp32-runtime-record "$POLICY_FP32_RT_JSON" --val-replay-bundle "$VAL_REPLAY_JSON" --model-version "$MODEL_VER" --training-rung "$RUNG" --config-sha256 "$CONFIG_SHA256" --git-sha "$GIT_SHA" --policy-int8 "$POLICY_INT8_JSON" --policy-int8-runtime-record "$POLICY_INT8_RT_JSON" --runtime-oof-provenance "$OOF_PROV_JSON" --supervised-labels-json "$SUPERVISED_LABELS_JSON" --runtime-override onnx_fp32 --runtime-override-reason "$RUNTIME_OVERRIDE_REASON"
python ml/src/ingest_event.py --file <path> --labeled auto             # event-day inference only
```

Artifacts land in `artifacts/models/{baseline,tuned}/`, `artifacts/policy/`, `artifacts/reports/`,
and `artifacts/MANIFEST.sha256`. Record training evidence: `training_log.json`, loss-curve PNGs,
`configs/rung0..4.yaml`, `augmentation_report.json`, `noisy_train_audit.json`, `ablation_table.json`.

**Rules:** never read `test` before freeze; selection only on `val`; fit calibration/thresholds
only on OOF; augmentation only on training folds. Export gate: ΔMacro-F1 ≤ 0.005 and ΔECE ≤
0.015 on `val`, else `onnx_fp32`.

## 3. Backend (Lane 2)

```sh
pip install -r backend/requirements.prod.txt
INFERENCE_STUB=true FEEDBACK_STORAGE=disabled uvicorn backend.app.main:app --port 8000
# live: INFERENCE_STUB=false RUNTIME_MODE=auto ARTIFACTS_DIR=./artifacts CONTRACTS_DIR=./contracts
INFERENCE_STUB=true FEEDBACK_STORAGE=disabled pytest backend/tests -q   # CI-ready stub suite (live parity skips if artifacts absent)
sh scripts/curl_smoke.sh http://127.0.0.1:8000                          # quick endpoint smoke check
python scripts/demo_reset.py                                            # clears SQLite DB; pass --api-url to reset live overlays
```

Single worker only (in-memory overlay, micro-batcher, Prometheus registry, single SQLite writer).
Checklist: `curl localhost:8000/healthz`, `/readyz`, `/metrics`, `/docs`; test `/v1/route`,
`/v1/compare`, `/v1/route/batch` (labeled + unlabeled CSV), `/v1/feedback` roundtrip,
`PUT/DELETE /v1/policy`, `/v1/reports/eval_summary`. Import scan must show no `modal`/`torch`
in `backend/app/`.

## 4. Frontend (Lane 3) and Vercel

```sh
cd frontend
npm ci
npm run sync:contracts     # copies contracts mocks/label_map/queue_map/policy to public/contracts
npm run dev                # VITE_API_MODE=mock or live; Vite 8 on Node 26
npm run typecheck && npm run build && npm test
```

- `predev` and `prebuild` run `sync:contracts` automatically; `npm run sync:contracts` on its own
  refreshes `public/contracts/`.
- Do not import `../contracts` statically; use synced files under `public/contracts/`.

### Vercel production deploy

Deploy config is [`frontend/vercel.json`](../frontend/vercel.json): framework `vite`,
`installCommand` `npm ci`, `buildCommand` `npm run build`, `outputDirectory` `dist`.

- **Rewrites:** SPA fallback for everything except `/assets/` and `/contracts/`; a missing asset
  under `/assets/` returns 404, not `index.html`.
- **Caching:** `/assets/*` is `Cache-Control: public, max-age=31536000, immutable` (hashed
  filenames); HTML and `/contracts/*` are `no-cache`.
- **Security headers on all paths:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`,
  `Cross-Origin-Opener-Policy: same-origin`, `Strict-Transport-Security`, and CSP
  `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; ...;
  connect-src 'self' https://*.modal.run; ...; frame-ancestors 'none'`.
- **Build-time meta CSP:** a live build injects `<meta http-equiv="Content-Security-Policy"
  content="connect-src 'self' <exact API origin>">` into `index.html`. Browsers enforce both
  policies, so the effective `connect-src` is the exact Modal origin. Changing the Modal URL
  needs a rebuild, never a `vercel.json` edit. The static header keeps `https://*.modal.run`
  because the Modal origin is only known at build time; this wildcard is the accepted residual
  scope, and the exact-origin limit from [SECURITY_PRIVACY.md](SECURITY_PRIVACY.md) holds only
  for live builds that carry the meta (the build guard requires one for production).
- **Build guard** ([`frontend/deploy-env.ts`](../frontend/deploy-env.ts), called from
  `vite.config.ts` on `vite build`): when
  `VERCEL_ENV=production` (set by Vercel) or `INTENTFIT_REQUIRE_LIVE=1`, the build fails unless
  `VITE_API_MODE=live` and `VITE_API_BASE_URL` is an https origin with no path, query, or
  credentials. Live builds compile out the mock ribbon.

**One-time project setup:**

1. Import the repo in Vercel and set Root Directory to `frontend`. Keep "Include files outside
   the Root Directory" enabled: the `prebuild` hook reads `../contracts`.
2. Use Node 22.x or newer (`engines.node` is `>=22.12.0`). Framework and commands come from
   `frontend/vercel.json`; do not override them in the dashboard.
3. Production environment variables: `VITE_API_MODE=live`,
   `VITE_API_BASE_URL=https://<workspace>--<app>.modal.run` (origin only, no trailing slash or
   path), `VITE_SITE_URL=https://<project>.vercel.app` (production URL).
4. Preview environment: either set `VITE_API_MODE=mock`, or leave it live and accept that
   previews fail CORS because preview origins are not in `CORS_ORIGINS`. Never add a wildcard
   to `CORS_ORIGINS`.
5. Deploy by merging to `main` (Git integration) or with `vercel deploy --prod` from the repo
   root. The CLI must be logged in; never commit Vercel tokens, and `.vercel/` is local
   (gitignored). Repo-root [`.vercelignore`](../.vercelignore) is an allowlist: a root CLI
   deploy uploads only `frontend/` and `contracts/`, never `.env`, `artifacts/`, `data/`, or
   `ml/`.
6. Record the production URL in the PR or README only after it actually loads. Real deploy
   outputs (production URL, header captures) are recorded only when measured; until then use
   the placeholders `https://<project>.vercel.app` and `https://<workspace>--<app>.modal.run`.

**Set CORS on Modal:**

Set `CORS_ORIGINS` in the Modal app env to the exact Vercel origin (scheme + host, no trailing
slash, no path), e.g. `https://<project>.vercel.app`. Parsing accepts comma-separated exact
origins only; `*` is rejected and each entry must start with `http://` or `https://`. Keep
localhost dev origins (`http://localhost:3000`, `http://localhost:5173`) only if needed. Redeploy
Modal with the origin set at deploy time (§7):
`CORS_ORIGINS="https://<project>.vercel.app" modal deploy infra-eval/deploy/modal_app.py`, then
verify the preflight (or run `infra-eval/preflight.sh --target modal ... --origin <vercel-origin>`):

```sh
curl -sSI -X OPTIONS https://<workspace>--<app>.modal.run/v1/route \
  -H 'Origin: https://<project>.vercel.app' \
  -H 'Access-Control-Request-Method: POST' \
  -H 'Access-Control-Request-Headers: content-type'
```

Expect `access-control-allow-origin` echoing the exact origin.

**Verify the deploy:** local first, then production.

Local: build with live env, serve `frontend/dist` with the local emulator (approximates the
`vercel.json` rewrites and headers; local only), then run the verifier:

```sh
cd frontend
VITE_API_MODE=live VITE_API_BASE_URL=https://<workspace>--<app>.modal.run npm run build
cd ..
node infra-eval/vercel/serve-local.mjs --dir frontend/dist --config frontend/vercel.json --port 4173 &
bash infra-eval/vercel/verify-deploy.sh --url http://localhost:4173 \
  --api-base https://<workspace>--<app>.modal.run --dist frontend/dist --expect-live
```

Against production:

```sh
bash infra-eval/vercel/verify-deploy.sh --url https://<project>.vercel.app \
  --api-base https://<workspace>--<app>.modal.run --expect-live
```

The verifier checks `curl -I` headers on `/` and hashed assets, an SPA deep link, a missing
asset returning 404, `/contracts/*` JSON `no-cache`, the CSP meta exact origin, a bundle scan
for the mock ribbon (with `--expect-live`) and secret-like strings, and that the API origin is
baked into the bundle.

Manual checks: an incognito window and a phone on mobile data load the SPA; Triage routes a
message through Modal (network tab shows the Modal origin, no CORS errors); the `/healthz`
provenance (commit sha, contract version, runtime) shown in the UI matches the release tag
(`git rev-parse <tag>`).

**Redeploy when the Modal URL changes** (Vite env is baked at build time):

1. If the Vercel domain changed, update `CORS_ORIGINS` on Modal and redeploy Modal first.
2. Update `VITE_API_BASE_URL` in the Vercel Production environment variables.
3. Redeploy without the build cache: Vercel "Redeploy" with the build cache disabled, or
   `vercel deploy --prod --force` from the repo root.
4. Confirm the new origin is in the bundle with `verify-deploy.sh --url https://<project>.vercel.app
   --api-base <new origin> --expect-live`.

## 5. Local Docker Compose (primary live stage)

Compose files: [`infra-eval/docker-compose.yml`](../infra-eval/docker-compose.yml) (project
`intent4shell`), [`docker-compose.bench.yml`](../infra-eval/docker-compose.bench.yml) (bench image
override), [`docker-compose.stub.yml`](../infra-eval/docker-compose.stub.yml) (dev-only stub
override), [`nginx-compose.conf`](../infra-eval/nginx-compose.conf) (mounted over the frontend
image default; serves the SPA and proxies the API same-origin).

**Prerequisites:** Docker Engine/Desktop with Linux containers + Compose v2.24+ / BuildKit (on
Windows use Docker Desktop with Git Bash or PowerShell; LF line endings are enforced by
`.gitattributes`). Run `cp .env.example .env`: root `.env` is injected via compose `env_file`
(`../.env`, optional), while container-internal paths and safety invariants (`ARTIFACTS_DIR`,
`CONTRACTS_DIR`, `SQLITE_PATH`, `INFERENCE_STUB=false`, `STORE_TEXT=false`,
`FEEDBACK_STORAGE=sqlite`, `RATE_LIMIT_ENABLED=true`, `TRUST_PROXY_HEADERS=true`) are forced in
compose `environment` — host-relative `.env.example` values never leak into containers, and the
core stack cannot be left in stub mode by a stale `.env`. Core live runs need exported artifacts
in `./artifacts/` — `models/{baseline,tuned}/...` and
`policy/routing_policy.{tuned,baseline}.json` (see §2/§7). Create the bind-source directory up
front (`mkdir -p artifacts`; the stub override still mounts it) so Compose does not auto-create a
root-owned directory on a fresh Linux clone, and keep its files readable by container UID 999
(`app`). Before ML export artifacts exist, use the explicit dev-only stub override below
(`/healthz` reports `stub`; never for measured evidence, the judged demo, or deployed builds).

```sh
mkdir -p artifacts                                              # bind source (stub override too)
docker compose -f infra-eval/docker-compose.yml config --quiet  # validate
docker compose -f infra-eval/docker-compose.yml up -d --build   # or: make up (live ONNX)
docker compose -f infra-eval/docker-compose.yml ps
docker compose -f infra-eval/docker-compose.yml logs -f backend
docker compose -f infra-eval/docker-compose.yml down            # keeps sqlite_data volume
docker compose -f infra-eval/docker-compose.yml down -v         # deletes sqlite_data volume
BACKEND_PORT=8001 FRONTEND_PORT=3001 docker compose -f infra-eval/docker-compose.yml up -d
docker compose -f infra-eval/docker-compose.yml \
  -f infra-eval/docker-compose.stub.yml up -d --build            # dev/UI smoke only, no artifacts
```

**Topology** (project `intent4shell`, single-origin):

- `backend`: builds `../backend` [`Dockerfile`](../backend/Dockerfile) — prod `python:3.11-slim`
  with ONNX Runtime + Rust tokenizers, non-root user `app`, **no torch/transformers**. Mounts
  `../artifacts:/artifacts:ro`, `../contracts:/contracts:ro`, named volume `sqlite_data` at
  `/app/data` with `SQLITE_PATH=/app/data/feedback.db`. Root `.env` via compose `env_file`;
  `environment` forces container paths plus `INFERENCE_STUB=false`, `STORE_TEXT=false`,
  `FEEDBACK_STORAGE=sqlite`, `RATE_LIMIT_ENABLED=true`, and `TRUST_PROXY_HEADERS=true` (Nginx is
  the only external edge; proxied per-IP limits use the rightmost `X-Forwarded-For` hop).
  Published loopback-only on `127.0.0.1:${BACKEND_PORT:-8000}:8000`; healthcheck `/readyz` via
  Python `urllib`; `mem_limit` 1g (`BACKEND_MEM_LIMIT`), `restart: unless-stopped`,
  `stop_grace_period: 15s`, json-file logs 10m × 3.
- `frontend`: builds repo root `..` via [`frontend/Dockerfile`](../frontend/Dockerfile)
  (`nginxinc/nginx-unprivileged:1.27-alpine`, listens on `:8080`); published loopback-only on
  `${BIND_HOST:-127.0.0.1}:${FRONTEND_PORT:-3000}:8080` (`BIND_HOST=0.0.0.0` only for a trusted
  LAN/phone demo; the backend port stays loopback either way); `depends_on` backend
  `condition: service_healthy`. Mounts `infra-eval/nginx-compose.conf` over
  `/etc/nginx/conf.d/default.conf:ro`: serves the SPA at `/`, static `/assets` and `/contracts`,
  and proxies `/v1/`, `/healthz`, `/readyz`, `/metrics`, `/docs`, `/openapi.json` to
  `backend:8000` so the stack is single-origin (prod/live build with default empty
  `VITE_API_BASE_URL` makes API calls relative; Docker DNS re-resolves a recreated backend).
  Healthcheck hits `/` via `wget`; `mem_limit` 128m (`FRONTEND_MEM_LIMIT`),
  `restart: unless-stopped`, same log rotation.
- `.dockerignore`: `backend/.dockerignore` and `frontend/Dockerfile.dockerignore` keep `.env*`
  (including nested `frontend/.env*`), `node_modules`, tests, DBs, weights, and artifacts out of
  build contexts.

**Smoke checks** (host ports; same API works through the `:3000` same-origin proxy):

```sh
curl -fsS http://localhost:8000/healthz && curl -fsS http://localhost:8000/readyz
curl -fsS http://localhost:3000/healthz         # proxied backend JSON
curl -fsSI http://localhost:3000/ | grep -iE '^(HTTP/|content-security-policy)'  # SPA + headers
curl -fsS http://localhost:3000/contracts/label_map.json >/dev/null && echo contracts-ok
curl -fsS -X POST http://localhost:3000/v1/route \
  -H 'Content-Type: application/json' -d '{"text":"my card was swallowed by an ATM"}'
curl -fsS http://localhost:3000/metrics | head
```

**SQLite persistence across restart** (`sqlite_data` named volume; `total_feedback` survives):

```sh
RID=$(curl -fsS -X POST http://localhost:3000/v1/route \
  -H 'Content-Type: application/json' \
  -d '{"text":"my card was swallowed by an ATM"}' \
  | python -c 'import json,sys; print(json.load(sys.stdin)["request_id"])')
curl -fsS -X POST http://localhost:3000/v1/feedback \
  -H 'Content-Type: application/json' \
  -d "{\"request_id\":\"$RID\",\"feedback_type\":\"confirm\"}"
docker compose -f infra-eval/docker-compose.yml restart backend
curl -fsS http://localhost:3000/v1/feedback/stats   # total_feedback persists
```

**Bench override** (`docker-compose.bench.yml`): builds `backend/Dockerfile.bench` (CPU torch from
`download.pytorch.org/whl/cpu` + transformers) for the #21 FP32 parity/benchmark path (the backend
app itself still serves ONNX; `RUNTIME_MODE` stays `auto`), with `FEEDBACK_STORAGE=disabled`,
`RATE_LIMIT_ENABLED=false`, `OTEL_ENABLED=false`, `mem_limit` 2g (`BENCH_MEM_LIMIT`), and
micro-batching off by default. Sequential use only — one k6 mode at a time (see §6 and
[`EVALUATION.md`](EVALUATION.md) §10). Never deploy the bench image; rebuild/rerun the core stack
(`make up`) afterwards.

```sh
docker compose -f infra-eval/docker-compose.yml \
  -f infra-eval/docker-compose.bench.yml build backend
docker compose -f infra-eval/docker-compose.yml \
  -f infra-eval/docker-compose.bench.yml up -d backend
```

**Optional Cloudflare Quick Tunnel** (not required; backup only): gives a temporary public HTTPS
URL for the single-origin stack (SPA + `/v1/*` + `/healthz` via the Nginx proxy; no rebuild or
CORS change needed). It is public and short-lived: use only during the demo, stop afterwards,
never paste real customer data. Because `cloudflared` connects to `:3000` from loopback, the
backend's rightmost `X-Forwarded-For` hop is `127.0.0.1`, so all tunnelled clients share one
per-IP rate-limit bucket — fine for a single demo user; the primary local path and LAN binding
keep distinct client IPs. While the tunnel is open, the same-origin proxy also exposes `/metrics`,
`/docs`, and `/openapi.json` publicly (`/docs` is intentionally public; `/metrics` is not), so
close the tunnel right after the demo. If `cloudflared` is unavailable, the local Compose stack is
the primary stage anyway.

```sh
cloudflared tunnel --url http://localhost:3000
```

LGTM/Alloy is **not run** (stretch observability skipped).

## 6. k6 benchmarks (`infra-eval/k6/`)

Full flags, outputs, exit codes, and interpretation:
[`infra-eval/k6/README.md`](../infra-eval/k6/README.md). Methodology:
[`EVALUATION.md`](EVALUATION.md) §10.

**Prerequisites:** Docker Compose v2 (Linux containers), k6 v2.4.0, Python 3.11+, and on
Windows Git Bash (`C:\Program Files\Git\bin\bash.exe`), not PowerShell or WSL bash. Real modes
need the Release model artifacts (`artifacts/models/...`, `artifacts/policy/...`, verified
against `artifacts/MANIFEST.sha256`); `pytorch_fp32` also needs local
`pytorch_ref/checkpoint_best.pt` per model. Run `mkdir -p artifacts` first.

```sh
# 1. Smoke first (stub needs no artifacts; output is illustrative, never evidence, never published)
bash infra-eval/k6/run_benchmarks.sh --quick --stub --modes onnx_int8
bash infra-eval/k6/run_benchmarks.sh --quick     # quick smoke on artifacts; or: make bench BENCH_ARGS=--quick

# 2. Full run: 3 modes sequentially, obs off, FEEDBACK_STORAGE=disabled, backend only
bash infra-eval/k6/run_benchmarks.sh             # or: make bench; publishes by default
```

- Modes run sequentially, one at a time: build/start Compose `backend`, wait for `/readyz`,
  check `/healthz` gates, run k6, tear down. `pytorch_fp32` uses the bench image plus
  `infra-eval/k6/docker-compose.pytorch.yml`; the two ONNX modes use core plus bench. Options:
  `--modes`, `--endpoint route|batch`, `--batch-size N`, `--skip-build`, `--keep-up`,
  `--no-merge`, `--publish`, `--dry-run` (see the k6 README).
- k6 v2.4.0 uses `handleSummary()` (not `--summary-export`). Per mode: warm-up 10 s, then
  1x/10x/50x = 2/20/100 VUs for 30 s / 60 s / 60 s with 3 s gaps. Budget about 3 minutes per
  mode plus build and readiness, under the 12-minute budget for 3 modes.
- Raw JSON, `run_meta.json`, `mode_meta.json`, `healthz.json`, `rss_samples.csv`, and logs land
  in `artifacts/reports/k6_raw/<UTC timestamp>/` (gitignored). The merge writes
  `<run dir>/k6_summary.json`; a threshold breach (k6 exit 99) keeps the data valid and is
  recorded as `thresholds_failed`.

**After the run, check before publishing:**

- `python infra-eval/k6/merge_k6.py --check artifacts/reports/k6_summary.json` passes against
  the frozen v1.1.0 schema; `provenance` is `measured` (not `illustrative`), and `config` shows
  `feedback_storage: disabled` and `obs_off: true`.
- Each mode has stages `1x`, `10x`, `50x` with `warmup_excluded: true`, p50/p90/p95/p99, RPS,
  request count, `error_rate`, `http_req_failed`, `status_counts`, and `peak_rss_mb`;
  `hardware` records CPU model/cores/RAM and `git_sha` matches `git rev-parse HEAD`. `--quick`
  and `--stub` runs do not count as evidence.
- A full non-stub run publishes by default: `--publish` copies the merged summary to
  `artifacts/reports/k6_summary.json` and is refused with `--quick`/`--stub`/`--external`. That path is
  gitignored; the file goes out as a Release asset listed in `artifacts/MANIFEST.sha256`, never
  in plain git.

**Modal sanity** (needs the #20 deployment; URL passed at runtime, never committed):

```sh
bash infra-eval/k6/run_modal_sanity.sh --base-url https://<modal-url> --rate 20 [--cold-idle-s S]
```

At most 100 req/s (below the default 200 req/s per-function cap); one warm k6 run and, when
`--cold-idle-s S` is greater than 0 (default 0 skips it), separately timed cold-candidate
requests after idling with `min_containers=0`. Never run the 1x/10x/50x stages against Modal.
The URL is recorded as `redacted`; output under `artifacts/reports/modal_sanity/<UTC
timestamp>/` is not a contract report.

**Restore the normal stack** after bench runs: `make up` rebuilds the core ONNX stack; `make
down` stops it.

## 7. Modal deploy (`infra-eval/deploy/`)

Tooling: [`modal_app.py`](../infra-eval/deploy/modal_app.py) (thin `@modal.asgi_app()` wrapper, the
only file that imports `modal`), [`upload_artifacts.sh`](../infra-eval/deploy/upload_artifacts.sh),
[`fetch_artifacts.sh`](../infra-eval/deploy/fetch_artifacts.sh),
[`package_artifacts.sh`](../infra-eval/deploy/package_artifacts.sh),
[`verify_artifacts.py`](../infra-eval/deploy/verify_artifacts.py),
[`preflight.sh`](../infra-eval/preflight.sh) and
[`restart_persistence.sh`](../infra-eval/restart_persistence.sh). Local CLI pin:
`pip install -r infra-eval/deploy/requirements.txt` (`modal==1.7.1`); authenticate with
`modal token new` or `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` in the shell env (never in a file in
the repo). Run the shell scripts from Git Bash on Windows; set `PYTHON` if `python3` is absent.

```sh
# 0. Get artifacts: a clone fetches the frozen Release (#25); the exporter already has ./artifacts
infra-eval/deploy/fetch_artifacts.sh                 # v1.0-freeze assets -> ./artifacts, sha256-verified
python infra-eval/deploy/verify_artifacts.py --layout --strict   # MANIFEST.sha256 + layout + LFS guard
# 1. Upload to the read-only artifacts Volume (idempotent; --dry-run prints the modal commands)
infra-eval/deploy/upload_artifacts.sh                # refuses a different remote manifest unless --force
# 2. Deploy (CORS_ORIGINS must hold the exact Vercel origin; VITE_API_BASE_URL is the URL printed here)
CORS_ORIGINS="https://<app>.vercel.app" modal deploy infra-eval/deploy/modal_app.py
# 3. Verify
infra-eval/preflight.sh --target modal --base-url https://<workspace>--intentfit-api.<region>.modal.run \
  --origin https://<app>.vercel.app --out preflight_modal.txt
infra-eval/restart_persistence.sh --target modal --base-url https://<modal-url>   # feedback survives restart
SMOKE_BASE_URL=https://<modal-url> SMOKE_ORIGIN=https://<app>.vercel.app \
  python -m pytest infra-eval/tests/integration -q                                # read-only smoke suite
```

- **Volume layout.** `upload_artifacts.sh` uploads each top-level entry (`models`, `policy`,
  `reports`, optional `configs`) to the same name at the volume root, then `MANIFEST.sha256`
  last, so the container sees `/artifacts/models/...`. Do not run
  `modal volume put banking77-artifacts ./artifacts /artifacts` (or `/`) by hand: Modal 1.7.1
  appends the local basename when the remote path ends in `/` and puts directory contents under
  the remote path, which yields `/artifacts/artifacts/...` in the container. `--force` overwrites
  but never deletes stale remote files; the script warns about unexpected top-level entries.
- **Release format** (used by `fetch_artifacts.sh`; produced by `package_artifacts.sh`, output in
  gitignored `tmp/release/`): assets `MANIFEST.sha256` and `artifacts.tar.gz` (members relative
  to the artifacts root) on tag `v1.0-freeze`. Override with `ARTIFACTS_REPO`, `ARTIFACTS_TAG`,
  `ARTIFACTS_ASSET` or `ARTIFACTS_BASE_URL`. Fetch is idempotent, rejects unsafe archive
  members, verifies before swapping into place, and keeps `<dest>.bak.<ts>` with `--force`.
- **Base release layout** (`verify_artifacts.py --layout`, used by fetch/package/upload): for
  `models/{baseline,tuned}/`: `active_model.json`, `onnx/model_fp32.onnx` and
  `tokenizer/{tokenizer.json,tokenizer_config.json,special_tokens_map.json}`; both
  `policy/routing_policy.{baseline,tuned}.json`; `reports/ablation_table.json`,
  `reports/validation_logits.json` and `reports/validation_logits.json.gz`, all listed in the root
  `MANIFEST.sha256`. `reports/eval_summary.json` and `reports/k6_summary.json` only exist after
  the tag and ship in the reports addendum (`reports-addendum.tar.gz` +
  `MANIFEST.addendum.sha256`, #25); add `--require-postfreeze` to require `eval_summary.json`.
  Until the addendum is uploaded, run Modal preflight with `--allow-missing-addendum`.
- **Volumes:** `banking77-artifacts` mounted read-only at `/artifacts` (never auto-created, so a
  deploy before upload fails loudly); `banking77-feedback` mounted RW at `/feedback`;
  `SQLITE_PATH=/feedback/feedback.db`, `SQLITE_JOURNAL_MODE=DELETE`. Names override via
  `ARTIFACTS_VOLUME` / `FEEDBACK_VOLUME`.
- **Function:** `cpu=2`, `memory=4096`, `max_containers=1` (fixed, single SQLite writer),
  `min_containers=0` (`MODAL_MIN_CONTAINERS`, only 0 or 1), `scaledown_window=300`,
  `@modal.concurrent(max_inputs=32, target_inputs=20)`, region unset, preemptible.
- **Env in image:** `INFERENCE_STUB=false`, `RUNTIME_MODE=auto`, `ARTIFACTS_DIR=/artifacts`,
  `CONTRACTS_DIR=/root/contracts`, `FEEDBACK_STORAGE=sqlite`, `STORE_TEXT=false`,
  `RATE_LIMIT_ENABLED=true`, `DOCS_ENABLED=true`, `CORS_ORIGINS` (explicit origins, no `*`),
  `COMMIT_SHA` (git HEAD at deploy). Dependencies come pinned from
  `backend/requirements.prod.txt` via `uv_pip_install` (no torch). Secrets (`ADMIN_TOKEN`,
  `TEXT_HASH_SALT`) only through a Modal Secret named by `MODAL_SECRET_NAME` at deploy time.
- **Feedback persistence:** the wrapper registers an async `feedback_volume.commit.aio()` callback
  with the store's `register_after_write` hook after lifespan startup (immediate for feedback,
  coalesced for predictions) and commits once more on shutdown. `restart_persistence.sh --target
  modal` stops the running container (`modal container stop`, never `modal app stop`) and checks
  `/v1/feedback/stats` after the cold start.
- **Verified on Modal (2026-12-26, throwaway app `intentfit-smoke` in stub mode, separate
  volumes, torn down afterwards):** image build from the pinned requirements, `backend` import
  from `/root`, ASGI lifespan startup/shutdown, artifacts read from `/artifacts/policy/...`,
  feedback persisted across a container stop, CORS and security headers, preflight PASS with
  `--allow-stub`. The real non-stub deploy is pending the #25 artifacts.
- **`min_containers` flip:** Saturday **09:00–09:15 IST** run
  `MODAL_MIN_CONTAINERS=1 CORS_ORIGINS=... modal deploy infra-eval/deploy/modal_app.py`; warm
  `/healthz` + one `/v1/route`. After **14:50** redeploy with `MODAL_MIN_CONTAINERS=0` and confirm
  `modal container list` is empty. Never leave warm 24/7 (approx. $1.52/day at 1c/2GiB, $3.03/day
  at 2c/4GiB preemptible; eval window ~$0.33/$0.66).
- No redeploy during the evaluation window (Volume visibility/restart risk). If Modal fails,
  local Compose + optional Cloudflare Quick Tunnel is the backup and README states cloud status.

## 8. Event-day ingestion

See [EVENT_DAY_DATA.md](EVENT_DAY_DATA.md). Quick path: save organizer file to `data/incoming/`,
run `make ingest-event FILE=<path> LABELED=auto`, or drop into Batch tab. Outputs:
`artifacts/reports/event_input_summary.json` + `event_input_predictions.csv`. Never tune on it.

## 9. Preflight (before declaring done)

`make preflight PREFLIGHT_ARGS="--target local"` (or `bash infra-eval/preflight.sh ...`) runs the
import scan, manifest check and the HTTP checks (healthz/readyz, route, compare, batch
labeled/unlabeled, feedback roundtrip, policy, reports, metrics, docs, CORS, security headers,
error envelope) and prints one `PASS`/`FAIL`/`SKIP` line each plus a `PREFLIGHT:` verdict. Use
`--target modal --base-url <modal-url> --origin <vercel-origin>` for the cloud stage and
`--out preflight_sat.txt` to save the report (`--target modal` requires `--origin` or `VERCEL_ORIGIN`; a missing `k6_summary` fails on Modal unless `--allow-missing-k6`, and a missing `eval_summary` fails unless `--allow-missing-addendum`). A stub backend fails unless `--allow-stub`
(dev only). Integration smoke tests: `python -m pytest infra-eval/tests -q` (starts a local stub
backend unless `SMOKE_BASE_URL` is set).

1. `make verify` (hooks-check + docs-check + contracts-check); see [CI.md](CI.md) for the GitHub Actions jobs and branch protection on `main`.
2. Contracts validate; backend tests green; frontend typecheck/build/tests green; CI green on main.
3. `artifacts/MANIFEST.sha256` verified; baseline + tuned ONNX present; active_model + policies
   present; reports validate against schemas; no PENDING/TODO in user-facing UI.
4. Local Compose up: `/healthz` ok, `/readyz` 200, presets 1–5 match expected actions on `val`,
   Batch labeled/unlabeled works, event ingest works, feedback persists, `/metrics` scraped.
5. k6 real numbers in `k6_summary.json` (not illustrative); no placeholder numbers.
6. Modal deployed, CORS verified from Vercel URL, feedback persistence verified, phone/incognito
   check, docs links valid. Run the deploy verifier (see §4 Verification):
   `bash infra-eval/vercel/verify-deploy.sh --url https://<project>.vercel.app
   --api-base https://<workspace>--<app>.modal.run --expect-live` from the repo root.
7. `git status` clean (except ignored local files); no secrets; no weights/db/research committed.

## 10. Friday 25 Dec timeline (IST)

| Time | Step | Exit gate |
|---|---|---|
| 12:00 | Freeze recipe; Rung 0 + shipped OOF complete; training evidence + augmentation report complete; event-ingest dry run | Reports valid; `make training-report` reproduces tables |
| 12:00–15:30 | Final artifacts, ONNX + gate on val, reports, manifest, upload to Modal Volume | Manifest verified; `v1.0-rc0` tag |
| 15:30–17:30 | Integration point: contracts/tests → artifacts → Compose → Modal → Vercel → k6 → preflight | Preflight PASS local + Modal |
| 17:30–17:45 | Core-green gate (C1–C8); no stretch unless green | Written GO/NO-GO (default: no stretch) |
| 17:45–19:00 | Stretch window (default none); hard merge stop **19:00** | Any revert if regression |
| 19:00–20:00 | Regression, screenshots from deployed build, docs/numbers sync, docs-check | Preflight PASS; docs-check green |
| 20:00–20:45 | Demo dry run #1 timed ≤6:45 + failure drills | Run sheet verified |
| 20:45–21:15 | Final docs edits in hook-sized commits; verify phone + incognito; sign checklist | Checklist complete |
| 21:15–21:30 | **Hard freeze:** tag annotated `v1.0-freeze`, push, create GitHub Release `v1.0-freeze-artifacts` with weights/policies/reports + `MANIFEST.sha256`; confirm Actions green | Remote tag + Release assets download |
| 21:30+ | No code changes; optional read-only Q&A prep | — |

## 11. Saturday 26 Dec evaluation (IST)

Step-by-step operator sheet with sign-off fields: [SATURDAY_RUN_SHEET.md](SATURDAY_RUN_SHEET.md).
Release and freeze commands: [RELEASE.md](RELEASE.md).

| Time | Step |
|---|---|
| 08:45–09:00 | Local Compose cold start + preflight; `make demo-reset`; open Triage, Batch, Evidence |
| 09:00–09:15 | Modal `min_containers=1`, warm-up requests, confirm `/healthz` commit sha, test CORS from Vercel; retest `make ingest-event` with sample; save `preflight_sat.txt` |
| 09:30–14:45 | Evaluation: lead Triage single-message (predicted intent, confidence, review recommendation); presets; judge fresh messages; Batch/unlabeled CSV; Evidence & Scale; if organizer data arrives: save raw file with timestamp → `make ingest-event` → show card/predictions; never tune |
| 14:45–14:55 | Revert Modal `min_containers=0`, redeploy, confirm 0 active containers; `docker compose down` |

## 12. Backup, restore, reset, rollback

- **Local DB backup:** `sqlite3 data/feedback.db ".backup 'data/backup_$(date +%Y%m%d_%H%M%S).db'"` then
  verify `PRAGMA quick_check;`. Restore by stopping backend, copying the backup over
  `data/feedback.db`, starting backend.
- **Modal DB backup:** pause writes, `.backup` to `/feedback/backup.db`, `feedback_vol.commit()`,
  download with `modal volume get`, verify; or rely on local Compose DB as primary.
- **Demo reset:** `make demo-reset` resets policy overlay, clears feedback DB (and optional dev
  state), and restarts backend; no destructive public endpoint by default (optional token-gated
  admin route if configured).
- **Rollback:** every post-17:30 merge must pass preflight; if regression, `git revert <merge>`
  and redeploy the last green tag (`v1.0-rc0`/`v1.0-rc2`). The Release at freeze must be the last
  green build. Stopping the stack: `docker compose down`, Modal `min_containers=0`.
- **Vercel rollback:** `vercel rollback` (or promote a previous production deployment in the
  dashboard, or `vercel promote <deployment-url>`). A rolled-back build still carries its own
  baked `VITE_API_BASE_URL`, so check that origin points at a live Modal deployment whose
  `CORS_ORIGINS` contains the Vercel origin. Order: if the API changed incompatibly, roll back
  the backend (Modal) first, then the frontend; rerun `verify-deploy.sh` afterwards.

## 13. Incident playbook (live window)

| Symptom | Immediate action |
|---|---|
| Modal cold / slow / 429 / 503 | Retry once; switch to local Compose UI/API; state "cloud is cold, local copy uses same artifacts" |
| Vercel calls blocked (CORS) | Check `CORS_ORIGINS` holds the exact Vercel origin (scheme + host, no trailing slash, no path); a trailing-slash mismatch or a preview URL that is not allowlisted is rejected. Fix the list and redeploy Modal (first) if time; use local Compose UI; show API via `/docs` |
| Vercel shows mock ribbon or calls the wrong API | Build env missing or stale: set `VITE_API_MODE=live` and `VITE_API_BASE_URL=<Modal origin>` in Vercel Production env, then redeploy without the build cache |
| Frontend stale build | Hard refresh; confirm `/healthz` commit sha matches tag |
| Feedback write fails | Routing still responds; note single-writer issue; show `/v1/feedback/stats`; keep `FEEDBACK_STORAGE=disabled` fallback for bench |
| Large CSV slow | Reduce rows / paste ≤100 lines; point to event ingest CLI |
| Event-day file unknown format | Inspect headers; add alias in `ingest.yaml` quickly; or paste rows in Batch; never commit raw file |
| Total network outage | Hotspot; run everything locally on Compose (artifacts local) |
