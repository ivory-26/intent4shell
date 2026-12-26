# k6 benchmarks (`infra-eval/k6/`)

Load tests for the routing API against local Docker Compose, one mode at a time. Three
modes run sequentially (`pytorch_fp32`, `onnx_int8`, `onnx_int8_microbatch`), each raw
summary is written by the k6 v2 `handleSummary()` hook, and the raws are merged into one
`k6_summary.json` that validates against the frozen v1.2.0 schema. A separate script runs
a low-rate sanity probe against the deployed Modal endpoint.

Methodology and definitions: [EVALUATION.md](../../docs/EVALUATION.md) §10.
Operator procedure: [RUNBOOK.md](../../docs/RUNBOOK.md) §6.

## Files

| File | What it does |
|---|---|
| `load_test.js` | k6 v2 script. Warm-up scenario plus 1x/10x/50x constant-VU stages, per-stage thresholds, synthetic payload rotation, and `handleSummary()` that writes the raw JSON summary and a short text table. No jslib or network imports. |
| `run_benchmarks.sh` | Sequential mode runner. For each mode it builds and starts Compose `backend`, waits for `/readyz`, checks the `/healthz` gates, samples container RSS, runs k6, writes metadata, stops the backend container, and finally calls `merge_k6.py`. |
| `pytorch_bench_adapter.py` | Serves the same FastAPI app with the PyTorch reference checkpoint for `pytorch_fp32`. Runs in the bench image only and is never deployed. |
| `docker-compose.pytorch.yml` | Compose override that switches the `pytorch_fp32` backend service to the adapter entrypoint in the bench image. |
| `merge_k6.py` | Merges per-mode raw summaries and metadata into `k6_summary.json`, validates it against the frozen schema, and supports `--check` on an existing file. |
| `modal_sanity.js` | k6 script for the Modal warm probe at a fixed constant arrival rate. |
| `run_modal_sanity.sh` | Fetches `/healthz`, runs the optional cold-candidate probe, runs the warm k6 probe, and writes the Modal sanity outputs. |
| `tests/` | Pytest tests and clearly labelled synthetic fixtures. Fixture numbers are never measurements. Run with `python -m pytest infra-eval/k6/tests -q`. |

## Prerequisites

- Docker Engine or Docker Desktop with Linux containers and Compose v2 (BuildKit), plus
  `curl` on `PATH` (readiness, `/healthz`, and Modal cold-start timing).
- k6 v2.4.0 (`k6 version`). On Windows use the native `k6.exe`, or set `K6` to its path.
- Python 3.11+ for `merge_k6.py` (stdlib only). `pytest` is needed only to run the tests.
- Model artifacts for real runs, from the GitHub Release asset bundle and verified against
  `artifacts/MANIFEST.sha256`: `artifacts/models/{baseline,tuned}/onnx/model_fp32.onnx`,
  `onnx/model_int8.onnx`, `tokenizer/`, `active_model.json`, and
  `artifacts/policy/routing_policy.{tuned,baseline}.json`. The core stack mounts `./artifacts`
  read-only at `/artifacts`; create it up front with `mkdir -p artifacts`.
- For `pytorch_fp32` only: `artifacts/models/{baseline,tuned}/pytorch_ref/checkpoint_best.pt`
  for each model (`BENCH_TORCH_CHECKPOINT_NAME` overrides the filename; default
  `checkpoint_best.pt`). This file is local only, gitignored, and not part of the Release
  bundle. The adapter also verifies `active_model.json`, the tokenizer files, and both
  routing policy files.
- On Windows: Git Bash (`C:\Program Files\Git\bin\bash.exe`), not PowerShell and not WSL's
  `bash.exe`.

## Quick start

```sh
make bench BENCH_ARGS=--quick
# same thing:
bash infra-eval/k6/run_benchmarks.sh --quick
# stub smoke, no model artifacts needed (harness check only):
bash infra-eval/k6/run_benchmarks.sh --quick --stub --modes onnx_int8
```

Stub and `--quick` output has provenance `illustrative`. It is never evidence, never satisfies the
pre-registered latency target, and is never published: `--publish` is refused with `--quick`,
`--stub` or `--external`.

## Full run and `--publish`

```sh
bash infra-eval/k6/run_benchmarks.sh        # or: make bench
```

- Modes run sequentially, one at a time: build and start `backend` only, wait for `/readyz`,
  check the `/healthz` gates, run k6, stop and remove the backend container (the `sqlite_data`
  volume is untouched), then start the next mode.
- A full run (without `--quick`) publishes by default unless `--stub` or `--external` is set.
  `--publish` copies the merged summary to `artifacts/reports/k6_summary.json`.
- `--quick` shortens the warm-up and stage durations for smoke checks. Reported numbers come
  from a full-duration run.
- Publish does not upload anything. Raw runs and `artifacts/reports/` are gitignored; the
  published `k6_summary.json` goes out as a GitHub Release asset listed in
  `artifacts/MANIFEST.sha256`, never in plain git history.

## `run_benchmarks.sh` flags

| Flag | Effect |
|---|---|
| `--quick` | Short durations in `load_test.js` (`QUICK=1`). |
| `--modes A,B,C` | Comma-separated subset of `pytorch_fp32,onnx_int8,onnx_int8_microbatch`. Default: all three in that order. |
| `--stub` | Appends `infra-eval/docker-compose.stub.yml` to every mode. Forces provenance `illustrative`; never published. Defaults to the two ONNX modes; `pytorch_fp32` is rejected because the adapter refuses `INFERENCE_STUB=true`. |
| `--external --base-url URL` | Runs k6 against an already running target at `URL` instead of Compose (no RSS sampling; merge runs with `--allow-missing-rss`). Both flags are required together. Forces provenance `illustrative`; never published. |
| `--endpoint route\|batch` | Target `POST /v1/route` (default) or `POST /v1/route/batch`. |
| `--batch-size N` | Items per batch request for `--endpoint batch` (default 16, range 1..500). Rejected without `--endpoint batch`. |
| `--out-dir DIR` | Run directory. Default `artifacts/reports/k6_raw/<UTC YYYYMMDDTHHMMSSZ>/`. |
| `--skip-build` | Do not build the bench backend image before starting. |
| `--keep-up` | Leave the backend container running after the run. |
| `--no-merge` | Skip the merge step (no `k6_summary.json`). |
| `--publish` | Copy the merged summary to `artifacts/reports/k6_summary.json`. On by default for full non-stub, non-external runs; refused with `--quick`, `--stub`, `--external`, or `--no-merge`. |
| `--dry-run` | Print the plan and every docker/k6 command; run nothing (writes only inside a temp dir). |
| `-h`, `--help` | Usage text. |

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `K6` | `k6` | k6 binary. |
| `PYTHON` | first of `python3`, `python` that runs | Python interpreter for `merge_k6.py`. |
| `BACKEND_PORT` | `8000` | Host port for the Compose backend (`127.0.0.1:$BACKEND_PORT:8000`). |
| `BENCH_MEM_LIMIT` | `2g` | Compose `mem_limit` for the bench backend container. |
| `READY_TIMEOUT_S` | `240` | Seconds to wait for `/readyz` before marking the mode failed. |

Mode environment in the container (from the Compose files):

| Mode | Compose files | `RUNTIME_MODE` | `MICRO_BATCH_ENABLED` |
|---|---|---|---|
| `pytorch_fp32` | core + `infra-eval/docker-compose.bench.yml` + `infra-eval/k6/docker-compose.pytorch.yml` | `auto` | `false` |
| `onnx_int8` | core + `infra-eval/docker-compose.bench.yml` | `onnx_int8` | `false` |
| `onnx_int8_microbatch` | core + `infra-eval/docker-compose.bench.yml` | `onnx_int8` | `true` |

`core` is `infra-eval/docker-compose.yml`. `--stub` appends
`infra-eval/docker-compose.stub.yml` to every mode.

Health gates checked on `GET /healthz` before k6 starts:

- `feedback_storage == disabled`
- `otel_enabled == false`
- `micro_batching` matches the mode's `MICRO_BATCH_ENABLED`
- `runtime_mode == "stub"` if and only if `--stub`
- for `pytorch_fp32`, `active_precision == "pytorch"`

A failed gate marks the mode `failed` with the reason in `error`.

## `load_test.js` environment

All variables are optional.

| Variable | Default | Meaning |
|---|---|---|
| `BASE_URL` | `http://127.0.0.1:8000` | Target base URL; a trailing slash is stripped. |
| `ENDPOINT` | `route` | `route` (`POST /v1/route`) or `batch` (`POST /v1/route/batch`). |
| `BATCH_SIZE` | `16` | Items per batch request, range 1..500; used when `ENDPOINT=batch`. |
| `MODEL` | `tuned` | `model` field sent in the request body (`tuned` or `baseline`). |
| `QUICK` | unset | `1` selects the quick profile, `0` the full profile; unset means full. |
| `SUMMARY_PATH` | `k6_raw_summary.json` | File path written by `handleSummary()`. |
| `WARMUP_DURATION` | `10s` (quick `5s`) | Warm-up scenario duration. |
| `WARMUP_VUS` | `2` | Warm-up VUs. |
| `STAGE_1X_VUS` | `2` | Stage 1x VUs. |
| `STAGE_10X_VUS` | `20` | Stage 10x VUs. |
| `STAGE_50X_VUS` | `100` | Stage 50x VUs. |
| `STAGE_1X_DURATION` | `30s` (quick `10s`) | Stage 1x duration. |
| `STAGE_10X_DURATION` | `60s` (quick `10s`) | Stage 10x duration. |
| `STAGE_50X_DURATION` | `60s` (quick `10s`) | Stage 50x duration. |
| `STAGE_GAP` | `3s` | Gap between scenarios; also the `gracefulStop` of every scenario, so stages do not overlap. |
| `REQUEST_TIMEOUT` | `10s` | Per-request timeout. |
| `P95_MS` | `250` | Per-stage threshold `p(95) < P95_MS`. |
| `RUN_LABEL` | empty | Free text echoed into `run_label` in the raw summary. |

Durations accept `<int>s` or `<int>m` only; invalid values fail in the init context before
any request is sent.

Behavior:

- Scenarios: `warmup`, `stage_1x`, `stage_10x`, `stage_50x`, all with the `constant-vus`
  executor, run sequentially via `startTime`.
- Every request is tagged `stage` (`warmup|1x|10x|50x`) and `endpoint`.
- Request bodies rotate deterministically by `__VU` and `__ITER` through 24 short handwritten
  synthetic banking-support phrases authored inside the script. They are not BANKING77 rows
  and are never used for training, calibration, or evaluation.
- Thresholds: `http_req_failed: rate<0.01`, `checks: rate>0.99`, and per stage
  `http_req_duration{stage:<label>}: p(95)<P95_MS`. Always-true thresholds expose the
  per-stage tagged sub-metrics needed by the summary.
- A threshold breach exits k6 with code 99. The raw summary is still written and its data is
  valid; the runner records the mode as `thresholds_failed`.

## Outputs and directory layout

```
artifacts/reports/k6_raw/<UTC YYYYMMDDTHHMMSSZ>/   # or --out-dir
  run_meta.json                  # runner version, started_at, git sha/dirty, k6 version, quick/stub/external, provenance, modes, host hardware, docker info, base_url
  <mode>/
    k6_raw_summary.json          # load_test.js handleSummary() output
    mode_meta.json               # mode, status, k6 exit code, k6 start/end epoch ms, compose files, env, image, mem limit, nano_cpus, readyz wait, error
    healthz.json                 # GET /healthz after /readyz returned 200, before k6
    rss_samples.csv              # header epoch_ms,vmrss_kb,vmhwm_kb; ~1 sample/s of /proc/1/status in the container
    k6_stdout.log                # k6 text output
    backend.log                  # compose logs on build/start/readiness failure (only when it happens)
  k6_summary.json                # merge_k6.py output; also copied to artifacts/reports/k6_summary.json on --publish
```

- `run_meta.json` is `intent4shell-k6-run/1`. `provenance` is `measured` only when not quick,
  not stub and not external; otherwise `illustrative`.
- `mode_meta.json` `status` is one of `ok` (k6 exit 0), `thresholds_failed` (exit 99, data
  still valid), `cloud_failed` (exit 97, data valid if a summary exists), or `failed`
  (anything else, a missing summary, or a readiness timeout; `error` says why).
- Raw outputs and `artifacts/reports/` are gitignored. Never commit raw k6 dumps, logs, or
  metrics. The published summary is a Release asset with the SHA-256 manifest
  (`artifacts/MANIFEST.sha256`).

## Exit codes

k6 (recorded per mode in `mode_meta.json`, not passed through as the runner's exit):

| Code | Meaning | Recorded status |
|---|---|---|
| 0 | Completed, no threshold failed | `ok` |
| 99 | A threshold failed; data still valid | `thresholds_failed` |
| 97 | k6 cloud error; data valid if the summary exists | `cloud_failed` |
| other | Error or crash; mode skipped in the merge | `failed` |

`merge_k6.py`: 0 on success, 1 on validation or data error, 2 on usage error.

`run_benchmarks.sh`: 0 when at least one mode produced usable data (`ok`, `thresholds_failed`,
or `cloud_failed`) and the merge passed (or was skipped with `--no-merge`); 1 for a missing
tool, no usable mode, or a failed merge; 2 for bad arguments. A single failed mode does not
fail the runner when another mode is usable.

## How `merge_k6.py` validates

```sh
python infra-eval/k6/merge_k6.py --run-dir RUN_DIR [--out PATH] [--allow-missing-rss] [--schema PATH]
python infra-eval/k6/merge_k6.py --check FILE [--schema PATH]
```

- Default `--out` is `RUN_DIR/k6_summary.json`.
- The merged document is validated with the stdlib validator in
  [common.py](../../scripts/contracts_checks/common.py) (`validate(instance, schema)`)
  against the frozen v1.2.0 schema
  [k6_summary.schema.json](../../contracts/schemas/k6_summary.schema.json). `--schema`
  overrides the path for tests. A file is written only if validation passes; the write is
  atomic (temp file plus `os.replace`), UTF-8, LF, with a trailing newline.
- `--check FILE` validates an existing file only and writes nothing (`--out` and
  `--allow-missing-rss` are rejected with it). `--run-dir` and `--check` are mutually
  exclusive and one is required.
- A mode whose status is `failed`, whose `mode_meta.json` is missing or invalid, or that has
  no valid raw summary is skipped and named in `environment_notes`. Statuses
  `thresholds_failed` and `cloud_failed` are kept and named in the mode notes. Zero usable
  modes exits 1. All kept modes must share the same k6 plan and script version.
- `rps = requests / duration_s` per stage, rounded to 3 decimals. Percentiles are rounded to
  2 decimals; `error_rate` and `http_req_failed` (from the raw `http_req_failed_rate`) are
  rounded to 6 decimals; a rate above 1 is rejected as a corrupted raw summary. Missing or non-numeric required stats exit
  1; values are never invented.
- `peak_rss_mb` is the maximum `vmrss_kb` divided by 1024 (rounded to 1 decimal) over samples
  inside the stage window: `k6_start_epoch_ms + start_offset_s*1000 <= epoch_ms <=
  k6_start_epoch_ms + (start_offset_s + duration_s + gap_s)*1000`. No samples exits 1 unless
  `--allow-missing-rss` is passed; that writes `0`, forces provenance `illustrative`, and
  says so in the notes.
- `warmup_excluded` is `true` on every stage. Provenance comes from `run_meta.json`; stub
  and external runs force `illustrative`. `config` is written as `feedback_storage:
  disabled` and `obs_off: true`.
- Config gates: `healthz.json` `feedback_storage` must equal `disabled` and `otel_enabled`
  must be `false`; otherwise exit 1.
- `runtime` for a mode is healthz `active_precision`. `split.name` is
  `local_compose_benchmark` (`local_stub_smoke` for stub, `external_target` for external),
  `role` is `benchmark`, `n` is the number of stage results across kept modes, `seed` is 0.
- `config_sha256` is the SHA-256 of canonical JSON (sorted keys, `(",", ":")`) over
  `{plan, endpoint, batch_size, modes_env, script_versions, quick, stub}` (kept modes only).
- `script_version` is `<raw script_version>+merge-k6-1.0.0`.
- The merge writes no `capacity` block. Capacity projections need the escalation rate from
  `eval_summary.json`; compute them from the measured RPS with the EVALUATION §10 formulas
  and keep them labelled projected.

## Modal sanity

Requires the deployed Modal endpoint from issue #20. The URL is passed at runtime on the
command line and is never committed. `run_modal_sanity.sh` records the base URL as
`redacted` in `meta.json` and in the raw summary; `RECORD_HOST=1` is an explicit opt-in to
record it in the raw summary only.

```sh
bash infra-eval/k6/run_modal_sanity.sh --base-url https://<modal-url> \
  [--rate 20] [--duration 60s] [--cold-idle-s S] [--cold-samples 3] [--out-dir DIR]
```

| Flag | Default | Meaning |
|---|---|---|
| `--base-url URL` | required | Deployed Modal base URL (`https://`; `http://` needs `--allow-http`). |
| `--rate N` | `20` | Warm constant arrival rate in req/s; integer 1..100 (hard cap 100, below the 200 req/s per-function default cap). |
| `--duration` | `60s` | Warm k6 run duration, `<int>s` or `<int>m`; max `5m`. |
| `--cold-idle-s S` | `0` | Idle seconds before the cold-candidate samples. `0` skips the cold probe. |
| `--cold-samples` | `3` | Sequential cold-candidate `POST /v1/route` samples (used only when `--cold-idle-s` > 0). |
| `--out-dir DIR` | `artifacts/reports/modal_sanity/<UTC YYYYMMDDTHHMMSSZ>/` | Output directory. |
| `--allow-http` | off | Allow an `http://` base URL (local mock smoke only). |

Environment: `K6` (k6 binary), `PYTHON` (interpreter), `RECORD_HOST=1` (opt-in URL capture
in the raw summary). Exit codes: 0 when the warm summary is produced and k6 exits 0 or 99;
1 for a runtime, setup, or target failure, another k6 exit, or a missing/invalid raw
summary; 2 for bad arguments.

Procedure:

1. `GET /healthz` (HTTP 200 required); saved as `healthz.json`. A non-disabled
   `feedback_storage` is recorded as a warning in the metadata and summary; this script
   calls only `GET /healthz` and `POST /v1/route` and never writes feedback.
2. Optional cold candidate (`--cold-idle-s` > 0): after idling, time `--cold-samples`
   sequential `POST /v1/route` requests with curl `-w` (`http_code`, `time_connect`,
   `time_starttransfer`, `time_total`, 180 s timeout). `cold.json` stores every sample plus
   `first_total_s` and `rest_median_total_s` separately from the warm k6 statistics. The
   first sample is a "cold candidate" only: a true cold start needs the app scaled to zero
   (`min_containers=0` and an idle period longer than Modal's scale-down window).
3. Warm phase: `modal_sanity.js` runs one `constant-arrival-rate` scenario at `--rate`
   req/s, `POST /v1/route` only, tagged `phase:warm`. VUs are capped at 50 (`PRE_VUS=10`,
   `MAX_VUS=50`). Thresholds: `http_req_failed: rate<0.01`, `dropped_iterations: count<1`,
   `http_req_duration: p(95)<1000`. `handleSummary()` writes `k6_raw_summary.json`
   (format `intent4shell-modal-sanity-raw/1`). The script rejects `RATE` outside 1..100 in
   init, before any request.
4. Outputs in the run directory: `healthz.json`, `cold.json` (only when the cold phase
   ran), `k6_raw_summary.json`, `meta.json` (format `intent4shell-modal-sanity-run/1`), and
   `modal_sanity_summary.json` (format `intent4shell-modal-sanity/1`, provenance
   `measured` with target `modal`; `illustrative` with target `local_mock` for an `http://` URL with `--allow-http`,
   or when the warm phase failed).

Rules:

- Never run the 1x/10x/50x VU stages against Modal and never exceed 100 req/s.
- `modal_sanity_summary.json` is not a contract report. It is not written to
  `artifacts/reports/k6_summary.json` and is not validated against the `k6_summary` schema.

## Windows (Docker Desktop + Git Bash)

- Run the scripts from Git Bash (`C:\Program Files\Git\bin\bash.exe`), not PowerShell and
  not WSL's `C:\Windows\System32\bash.exe`. The `make bench` recipe runs through the same
  shell.
- Docker Desktop runs Linux containers in a WSL2 VM. The `hardware` block in `run_meta.json`
  describes the host; the container is bounded by the Docker Desktop VM allocation and the
  Compose `mem_limit` (default `2g` for the bench override). Both are recorded in the run
  metadata and notes.
- Use the native `k6.exe` (v2.4.0). Set `K6` if it is not on `PATH`.
- Prefix Docker commands that take Linux paths with `MSYS_NO_PATHCONV=1` in Git Bash, for
  example `MSYS_NO_PATHCONV=1 docker exec ... cat /proc/1/status`. The runner does this for
  its own sampling command.
- Shell scripts use LF line endings; keep them that way (enforced by `.gitattributes`).
- k6 and the container share the host CPU. Close other heavy work during a run.

## How to read the numbers

- VUs are closed-loop with no think time: each VU sends its next request when the previous
  response returns. RPS is the throughput the server sustained at that concurrency. Latency
  rises with queueing at 50x, so a higher stage measures a loaded server, not a fixed
  request rate.
- The warm-up scenario runs first as a separate tagged scenario and is excluded. It is
  stored as `warmup` in the raw summary for information only; every stage result has
  `warmup_excluded: true`.
- Percentiles (p50/p90/p95/p99) are per stage, from `http_req_duration{stage:<label>}`.
  `rps = requests / duration_s` for the stage.
- `error_rate` counts responses that were not HTTP 200 or failed the body check.
  `http_req_failed` is k6's own transport and status failure rate; the two can differ.
- `status_counts` lists observed codes and omits zero entries except `200`, which is always
  present. A `429` or `503` means the backend shed load. Rate limiting is off in the bench
  override (`RATE_LIMIT_ENABLED=false`), but the in-flight limit (`MAX_IN_FLIGHT_REQUESTS`,
  default 32) still applies. At 50x (100 VUs) most requests can exceed it and return `503`,
  so that stage then measures load shedding as much as inference; read its RPS and
  percentiles together with `status_counts`. Whether to raise the limit for benchmarks is an
  open decision (issue #25).
- `peak_rss_mb` is the maximum VmRSS of container PID 1 (uvicorn) sampled about once per
  second inside the stage window. It is not cgroup memory and excludes page cache.
- `hardware` describes the host. The container is bounded by the Docker Desktop VM and the
  `2g` `mem_limit`; both are recorded in notes. There is one uvicorn worker per container.
- k6 runs on the same host as the container and competes for CPU. A local result is a
  single-host lower bound, not a cloud SLA.
- `provenance` is `measured` only for real non-stub local Compose runs. It is `illustrative`
  for `--quick` runs, stub runs, external targets, and runs with missing RSS (`--allow-missing-rss`).
- The pre-registered latency target (p95 <= 250 ms warm at target local load, EVALUATION
  §11) is judged from the measured file only. Stub, external, and quick runs do not
  establish it.
- Micro-batching: compare `onnx_int8_microbatch` against `onnx_int8` at the same stage
  (same VUs and duration) and claim a gain only if RPS rises without a p95 regression
  (D10, [DECISIONS.md](../../docs/DECISIONS.md); ROADMAP). At this commit the backend
  exposes `MICRO_BATCH_ENABLED` in `/healthz` (`micro_batching` echoes the flag), but the
  async micro-batcher itself is still an open backend roadmap item. Until it lands, the two
  ONNX modes are expected to match and no micro-batching claim may be made.
- `pytorch_fp32` runs the same FastAPI app through `pytorch_bench_adapter.py` in the bench
  image (never deployed). `/healthz` reports `runtime_mode` `auto` and `active_precision`
  `pytorch`. Treat it as a parity and speed reference on the same host, not a production
  runtime.
- The release runtime selected in issue #6 is ONNX FP32, but the frozen `k6_summary` schema
  only has the `pytorch_fp32`, `onnx_int8` and `onnx_int8_microbatch` modes. None of them is
  the shipped runtime, so a measured file does not by itself report the shipped runtime's
  latency. This is an open decision (issue #25).
- Capacity projections use measured RPS with the EVALUATION §10 formulas and stay labelled
  projected. The merge writes no `capacity` block because the escalation rate must come
  from `eval_summary.json`.
