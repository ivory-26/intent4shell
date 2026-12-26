#!/usr/bin/env bash
# run_benchmarks.sh — local k6 benchmark runner for IntentFit / intent4shell (issue #21).
#
# Purpose: runs the docs/EVALUATION.md §10 k6 load test sequentially on local Docker
# Compose (bench image), one backend mode at a time: start only `backend`, wait for
# /readyz, enforce the /healthz gates, sample RSS, run load_test.js, record metadata,
# stop/remove the container (never the sqlite_data volume), merge k6_summary.json.
# Usage: infra-eval/k6/run_benchmarks.sh [--quick] [--modes MODE[,MODE...]] [--stub]
#   [--external --base-url URL] [--endpoint route|batch] [--batch-size N] [--out-dir DIR]
#   [--skip-build] [--keep-up] [--no-merge] [--publish] [--dry-run] [-h|--help]
# Options:
#   --quick            Short k6 smoke profile (QUICK=1); full run otherwise
#   --modes LIST       Comma-separated subset of pytorch_fp32,onnx_int8,onnx_int8_microbatch
#                      (default: all three, in that order)
#   --stub             Append infra-eval/docker-compose.stub.yml to every mode (dev smoke
#                      only; provenance illustrative; never evidence)
#   --external --base-url URL  Skip Compose; run k6 against URL (no RSS; the merge gets
#                      --allow-missing-rss)
#   --endpoint route|batch     k6 endpoint (default: route)
#   --batch-size N     Batch items per request, 1..500 (for --endpoint batch; default 16)
#   --out-dir DIR      Run directory (default: artifacts/reports/k6_raw/<UTC ts>/)
#   --skip-build       Do not build the bench backend image before starting
#   --keep-up          Leave the backend container running after the run
#   --no-merge         Skip merge_k6.py (no k6_summary.json)
#   --publish          Copy merged k6_summary.json to artifacts/reports/k6_summary.json
#                      (default for full runs without --quick/--stub/--external)
#   --dry-run          Print the plan and every docker/k6 command; run nothing (temp dir only)
#   -h, --help         Show this help
# Modes (default: pytorch_fp32,onnx_int8,onnx_int8_microbatch, sequential; --stub defaults to the two ONNX modes):
#   pytorch_fp32          core+bench+infra-eval/k6/docker-compose.pytorch.yml,
#                         RUNTIME_MODE=auto, MICRO_BATCH_ENABLED=false
#   onnx_int8             core+bench, RUNTIME_MODE=onnx_int8, MICRO_BATCH_ENABLED=false
#   onnx_int8_microbatch  core+bench, RUNTIME_MODE=onnx_int8, MICRO_BATCH_ENABLED=true
# Outputs (RUN_DIR = artifacts/reports/k6_raw/<UTC YYYYMMDDTHHMMSSZ>/ or --out-dir):
#   run_meta.json; <mode>/{k6_raw_summary.json,mode_meta.json,healthz.json,
#   rss_samples.csv,k6_stdout.log}; k6_summary.json (merge); on --publish also
#   artifacts/reports/k6_summary.json. Raw outputs are gitignored, never committed.
# Exit codes: 0 = >=1 usable mode and merge passed (or skipped); 1 = missing tool, no
#   usable mode, or merge failed; 2 = bad arguments. k6's per-mode exit code (0 ok,
#   99 thresholds_failed, 97 cloud_failed) is recorded in <mode>/mode_meta.json.
# Environment: K6 (k6), PYTHON (first working python3/python), BACKEND_PORT (8000),
#   BENCH_MEM_LIMIT (2g), READY_TIMEOUT_S (240).
# Windows (Docker Desktop + Git Bash):
#   - Run from Git Bash (C:\Program Files\Git\bin\bash.exe), not PowerShell or WSL bash.
#   - Docker Desktop with WSL2 Linux containers must be running.
#   - Use native k6.exe on PATH, or set K6=/c/Program\ Files/k6/k6.exe (quoted:
#     K6="/c/Program Files/k6/k6.exe").
#   - MSYS_NO_PATHCONV=1 is applied internally to docker exec paths so /proc/1/status
#     is not rewritten into a Windows path.
#   - The Docker Desktop VM's CPU/RAM (Settings > Resources) bound the container and
#     are recorded from `docker info` in run_meta.json next to the host hardware.
#   - LF line endings are enforced by .gitattributes; keep this file LF.
set -euo pipefail

# Static Python helpers; values arrive via argv/env, never spliced into code.
IFS= read -r -d '' RUN_META_PY <<'PY' || true
import json, os, sys
e = os.environ
def num(v, fn=int):
    try: return fn((v or "").strip())
    except ValueError: return None
try: d = json.loads(e.get("META_DOCKER_JSON") or "{}")
except Exception: d = {}
if not isinstance(d, dict): d = {}
ram = num(e.get("META_RAM_BYTES"))
meta = {
    "format": "intent4shell-k6-run/1", "runner_version": "run-benchmarks-1.0.0",
    "started_at": e.get("META_STARTED_AT", ""), "git_sha": e.get("META_GIT_SHA", ""),
    "git_dirty": e.get("META_GIT_DIRTY") == "true", "k6_version": e.get("META_K6_VERSION", ""),
    "quick": e.get("META_QUICK") == "true", "stub": e.get("META_STUB") == "true",
    "external": e.get("META_EXTERNAL") == "true", "endpoint": e.get("META_ENDPOINT", ""),
    "batch_size": num(e.get("META_BATCH_SIZE")), "provenance": e.get("META_PROVENANCE", ""),
    "modes": [m for m in e.get("META_MODES", "").split(",") if m],
    "hardware": {"cpu_model": e.get("META_CPU_MODEL", ""), "cores": num(e.get("META_CORES")),
        "ram_gb": round(ram / 1073741824, 1) if ram and ram > 0 else None, "os": e.get("META_OS", "")},
    "docker": {"server_version": d.get("ServerVersion"), "ncpu": d.get("NCPU"),
        "mem_total_bytes": d.get("MemTotal"), "operating_system": d.get("OperatingSystem")},
    "base_url": e.get("META_BASE_URL", ""),
}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as fh:
    json.dump(meta, fh, indent=2); fh.write("\n")
PY

IFS= read -r -d '' MODE_META_PY <<'PY' || true
import json, os, sys
e = os.environ
def num(v, fn=int):
    try: return fn((v or "").strip())
    except ValueError: return None
meta = {
    "mode": e["MM_MODE"], "status": e["MM_STATUS"], "k6_exit_code": num(e.get("MM_K6_EXIT")),
    "k6_start_epoch_ms": num(e.get("MM_K6_START")), "k6_end_epoch_ms": num(e.get("MM_K6_END")),
    "compose_files": e.get("MM_COMPOSE_FILES", "").split(),
    "env": {"RUNTIME_MODE": e.get("MM_ENV_RUNTIME_MODE", ""),
            "MICRO_BATCH_ENABLED": e.get("MM_ENV_MICRO_BATCH_ENABLED", "")},
    "image": e.get("MM_IMAGE") or None, "container_mem_limit_bytes": num(e.get("MM_MEM_BYTES")),
    "container_nano_cpus": num(e.get("MM_NANO_CPUS")), "readyz_wait_s": num(e.get("MM_READYZ_WAIT"), float),
    "error": (e.get("MM_ERROR", "").strip() or None),
}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as fh:
    json.dump(meta, fh, indent=2); fh.write("\n")
PY

# /healthz gates: feedback_storage disabled, otel off, micro_batching matches the mode,
# runtime_mode is "stub" iff --stub, and pytorch_fp32 serves active_precision=pytorch.
IFS= read -r -d '' HEALTH_GATE_PY <<'PY' || true
import json, sys
path, mode = sys.argv[1], sys.argv[2]
want_stub, want_micro = sys.argv[3] == "true", sys.argv[4] == "true"
try:
    with open(path, encoding="utf-8") as fh: h = json.load(fh)
except Exception as exc:
    print("healthz unreadable: %s" % exc); sys.exit(1)
if not isinstance(h, dict):
    print("healthz is not a JSON object"); sys.exit(1)
errs = []
def need(ok, name, got, want):
    if not ok: errs.append("%s=%r (expected %s)" % (name, got, want))
need(h.get("feedback_storage") == "disabled", "feedback_storage", h.get("feedback_storage"), "'disabled'")
need(h.get("otel_enabled") is False, "otel_enabled", h.get("otel_enabled"), "false")
need(h.get("micro_batching") is want_micro, "micro_batching", h.get("micro_batching"), "true" if want_micro else "false")
rm = h.get("runtime_mode")
need(rm == "stub" if want_stub else (isinstance(rm, str) and bool(rm) and rm != "stub"), "runtime_mode", rm, "'stub'" if want_stub else "a non-stub runtime")
if mode == "pytorch_fp32":
    need(h.get("active_precision") == "pytorch", "active_precision", h.get("active_precision"), "'pytorch'")
if errs:
    print("; ".join(errs)); sys.exit(1)
PY

# --- Defaults and state ------------------------------------------------------
QUICK=0 STUB=0 EXTERNAL=0 SKIP_BUILD=0 KEEP_UP=0 NO_MERGE=0 PUBLISH=0 DRY_RUN=0
MODES_RAW="" MODES_SET=0
OUT_DIR="" OUT_DIR_SET=0 BASE_URL="" ENDPOINT="route" BATCH_SIZE=""
BACKEND_PORT="${BACKEND_PORT:-8000}" BENCH_MEM_LIMIT="${BENCH_MEM_LIMIT:-2g}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-240}" K6_BIN="${K6:-k6}" PYTHON_ENV="${PYTHON:-}"
ACTIVE_STARTED=0 SAMPLER_PID="" SAMPLER_STOP=""
ACTIVE_COMPOSE=()
CORE_FILES=(infra-eval/docker-compose.yml infra-eval/docker-compose.bench.yml)

# --- Helpers -----------------------------------------------------------------
usage() { awk 'NR > 1 && /^set -euo pipefail$/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }
die_usage() { echo "run_benchmarks.sh: error: $*" >&2; echo "Try 'infra-eval/k6/run_benchmarks.sh --help' for usage." >&2; exit 2; }
bool_word() { if [[ "${1:-0}" == "1" ]]; then printf 'true'; else printf 'false'; fi; }
trim() {
  local s="${1-}"; s="${s//$'\r'/}"; s="${s#"${s%%[![:space:]]*}"}"
  printf '%s' "${s%"${s##*[![:space:]]}"}"
}
CAPTURED=""
try_capture() {
  CAPTURED=""; local out
  if out="$("$@" 2>/dev/null)"; then CAPTURED="$(trim "$out")"; return 0; fi
  return 1
}
dry_echo() { printf '[dry-run] '; printf '%q ' "$@"; printf '\n'; }
dry_compose() { dry_echo env RUNTIME_MODE="$RUNTIME_MODE" MICRO_BATCH_ENABLED="$MICRO_BATCH_ENABLED" BENCH_MEM_LIMIT="$BENCH_MEM_LIMIT" "${COMPOSE_CMD[@]}" "$@"; }
epoch_ms() { if [[ "$HAVE_DATE_MS" == "1" ]]; then date +%s%3N; else "$PYTHON_BIN" -c 'import time; print(int(time.time() * 1000))'; fi; }
# k6 is a native binary on Windows: convert the summary path for MSYS hosts.
to_k6_path() {
  local p="$1" abs
  case "$p" in /*) abs="$p" ;; [A-Za-z]:*) abs="$p" ;; *) abs="$(pwd)/$p" ;; esac
  if [[ "$MSYS_HOST" == "1" ]] && command -v cygpath >/dev/null 2>&1; then cygpath -w "$abs" 2>/dev/null || printf '%s' "$abs"; else printf '%s' "$abs"; fi
}
setup_mode() {
  case "$1" in
    pytorch_fp32) RUNTIME_MODE=auto MICRO_BATCH_ENABLED=false EXPECT_MICRO=0; MODE_COMPOSE=("${CORE_FILES[@]}" infra-eval/k6/docker-compose.pytorch.yml) ;;
    onnx_int8) RUNTIME_MODE=onnx_int8 MICRO_BATCH_ENABLED=false EXPECT_MICRO=0; MODE_COMPOSE=("${CORE_FILES[@]}") ;;
    onnx_int8_microbatch) RUNTIME_MODE=onnx_int8 MICRO_BATCH_ENABLED=true EXPECT_MICRO=1; MODE_COMPOSE=("${CORE_FILES[@]}") ;;
  esac
  if [[ "$EXTERNAL" == "1" ]]; then MODE_COMPOSE=(); elif [[ "$STUB" == "1" ]]; then MODE_COMPOSE+=(infra-eval/docker-compose.stub.yml); fi
  COMPOSE_CMD=(docker compose); local f
  for f in "${MODE_COMPOSE[@]+"${MODE_COMPOSE[@]}"}"; do COMPOSE_CMD+=(-f "$f"); done
}
write_run_meta() {
  printf '%s\n' "$RUN_META_PY" | \
    META_STARTED_AT="$STARTED_AT" META_GIT_SHA="$GIT_SHA" META_GIT_DIRTY="$(bool_word "$GIT_DIRTY")" META_K6_VERSION="$K6_VERSION" \
    META_QUICK="$(bool_word "$QUICK")" META_STUB="$(bool_word "$STUB")" META_EXTERNAL="$(bool_word "$EXTERNAL")" META_ENDPOINT="$ENDPOINT" \
    META_BATCH_SIZE="$META_BATCH_SIZE" META_PROVENANCE="$PROVENANCE" META_MODES="$MODES_CSV" META_CPU_MODEL="$CPU_MODEL" META_CORES="$CORES" \
    META_RAM_BYTES="$RAM_BYTES" META_OS="$OS_STRING" META_DOCKER_JSON="$DOCKER_INFO_JSON" META_BASE_URL="$TARGET_URL" "$PYTHON_BIN" - "$1"
}
rss_sampler() {
  local cid="$1" out="$2" stop="$3" status_text vals rss hwm ts t0
  while [[ ! -e "$stop" ]]; do
    t0=$SECONDS
    status_text="$(MSYS_NO_PATHCONV=1 docker exec "$cid" cat /proc/1/status 2>/dev/null || true)"
    if [[ -n "$status_text" ]]; then
      vals="$(printf '%s\n' "$status_text" | awk '$1 == "VmRSS:" { r = $2 } $1 == "VmHWM:" { h = $2 } END { if (r != "") printf "%s %s", r, (h == "" ? 0 : h) }')"
      if [[ -n "$vals" ]]; then
        read -r rss hwm <<< "$vals"; ts="$(epoch_ms || true)"
        if [[ -n "$ts" && "$rss" =~ ^[0-9]+$ ]]; then printf '%s,%s,%s\n' "$ts" "$rss" "$hwm" >> "$out"; fi
      fi
    fi
    # At most one sample per second; skip the sleep if docker exec itself was slower than 1 s.
    if [[ $((SECONDS - t0)) -lt 1 ]]; then sleep 1; fi
  done
}
stop_sampler() {
  if [[ -n "${SAMPLER_PID:-}" ]]; then
    if [[ -n "${SAMPLER_STOP:-}" ]]; then : > "$SAMPLER_STOP"; fi
    kill "$SAMPLER_PID" 2>/dev/null || true; wait "$SAMPLER_PID" 2>/dev/null || true
    if [[ -n "${SAMPLER_STOP:-}" ]]; then rm -f "$SAMPLER_STOP"; fi
    SAMPLER_PID=""
  fi
}
# Stops and removes only the backend container; never touches the sqlite_data volume.
stop_backend() {
  if [[ -n "${ACTIVE_COMPOSE[*]+x}" && ${#ACTIVE_COMPOSE[@]} -gt 0 ]]; then
    "${ACTIVE_COMPOSE[@]}" stop backend >/dev/null 2>&1 || true
    "${ACTIVE_COMPOSE[@]}" rm -f backend >/dev/null 2>&1 || true
  fi
}
teardown_backend() {
  stop_sampler
  if [[ "${ACTIVE_STARTED:-0}" != "1" || "$EXTERNAL" == "1" || "$KEEP_UP" == "1" || "$DRY_RUN" == "1" ]]; then return 0; fi
  stop_backend; ACTIVE_STARTED=0
}
# shellcheck disable=SC2329  # invoked indirectly via `trap cleanup EXIT`
cleanup() {
  local rc=$?
  trap - EXIT INT TERM; stop_sampler
  if [[ "${ACTIVE_STARTED:-0}" == "1" && "$EXTERNAL" != "1" && "$DRY_RUN" != "1" ]]; then
    if [[ "$KEEP_UP" == "1" ]]; then echo "run_benchmarks.sh: --keep-up: backend container left running" >&2; else stop_backend; fi
  fi
  exit "$rc"
}

# --- Argument parsing --------------------------------------------------------
while [[ $# -gt 0 ]]; do
  opt="$1"; val=""; has_val=0
  case "$opt" in --*=*) val="${opt#*=}"; opt="${opt%%=*}"; has_val=1 ;; esac
  case "$opt" in
    --quick) QUICK=1 ;; --stub) STUB=1 ;; --external) EXTERNAL=1 ;; --skip-build) SKIP_BUILD=1 ;;
    --keep-up) KEEP_UP=1 ;; --no-merge) NO_MERGE=1 ;; --publish) PUBLISH=1 ;; --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    --modes|--base-url|--endpoint|--batch-size|--out-dir)
      if [[ "$has_val" != "1" ]]; then
        [[ $# -ge 2 ]] || die_usage "option $opt requires a value"
        val="$2"; shift
      fi
      case "$opt" in
        --modes) MODES_RAW="$val" MODES_SET=1 ;; --base-url) BASE_URL="$val" ;; --endpoint) ENDPOINT="$val" ;;
        --batch-size) BATCH_SIZE="$val" ;; --out-dir) OUT_DIR="$val" OUT_DIR_SET=1 ;;
      esac ;;
    --) shift; [[ $# -eq 0 ]] || die_usage "unexpected positional argument: $1" ;;
    -*) die_usage "unknown option: $opt" ;;
    *) die_usage "unexpected positional argument: $opt" ;;
  esac
  shift
done

# --- Validation ----------------------------------------------------------------
if [[ "$MODES_SET" != "1" ]]; then
  # The PyTorch adapter refuses INFERENCE_STUB=true, so stub smoke runs default to the ONNX modes.
  if [[ "$STUB" == "1" ]]; then MODES_RAW="onnx_int8,onnx_int8_microbatch"; else MODES_RAW="pytorch_fp32,onnx_int8,onnx_int8_microbatch"; fi
fi
[[ -n "$MODES_RAW" ]] || die_usage "--modes must not be empty"
MODES=(); IFS=',' read -r -a RAW_MODES <<< "$MODES_RAW"
for m in "${RAW_MODES[@]+"${RAW_MODES[@]}"}"; do
  case "$m" in pytorch_fp32|onnx_int8|onnx_int8_microbatch) ;; *) die_usage "invalid mode '$m' (allowed: pytorch_fp32, onnx_int8, onnx_int8_microbatch)" ;; esac
  if [[ " ${MODES[*]-} " == *" $m "* ]]; then die_usage "duplicate mode '$m' in --modes"; fi
  MODES+=("$m")
done
[[ ${#MODES[@]} -gt 0 ]] || die_usage "--modes must list at least one mode"
MODES_CSV="$(IFS=,; printf '%s' "${MODES[*]}")"
if [[ "$STUB" == "1" && " ${MODES[*]} " == *" pytorch_fp32 "* ]]; then die_usage "pytorch_fp32 cannot run with --stub (the PyTorch adapter refuses INFERENCE_STUB=true)"; fi
case "$ENDPOINT" in route|batch) ;; *) die_usage "--endpoint must be 'route' or 'batch' (got '$ENDPOINT')" ;; esac
if [[ -n "$BATCH_SIZE" ]] && { [[ ! "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || (( BATCH_SIZE > 500 )); }; then
  die_usage "--batch-size must be an integer 1..500 (got '$BATCH_SIZE')"
fi
if [[ -n "$BATCH_SIZE" && "$ENDPOINT" != "batch" ]]; then die_usage "--batch-size requires --endpoint batch"; fi
META_BATCH_SIZE="$BATCH_SIZE"; if [[ -z "$META_BATCH_SIZE" && "$ENDPOINT" == "batch" ]]; then META_BATCH_SIZE="16"; fi
EFFECTIVE_BATCH_SIZE="${META_BATCH_SIZE:-16}"
if [[ "$EXTERNAL" == "1" ]]; then
  [[ -n "$BASE_URL" ]] || die_usage "--external requires --base-url URL"
elif [[ -n "$BASE_URL" ]]; then die_usage "--base-url is only valid with --external"
fi
if [[ -n "$BASE_URL" ]]; then
  case "$BASE_URL" in http://*|https://*) ;; *) die_usage "--base-url must start with http:// or https:// (got '$BASE_URL')" ;; esac
  [[ "$BASE_URL" =~ ^https?://[^/]+ ]] || die_usage "--base-url must include a host (got '$BASE_URL')"
  while [[ "$BASE_URL" == */ ]]; do BASE_URL="${BASE_URL%/}"; done
fi
if [[ "$STUB" == "1" && "$PUBLISH" == "1" ]]; then die_usage "--publish cannot be combined with --stub"; fi
if [[ "$EXTERNAL" == "1" && "$PUBLISH" == "1" ]]; then die_usage "--publish cannot be combined with --external"; fi
if [[ "$PUBLISH" == "1" && "$NO_MERGE" == "1" ]]; then die_usage "--publish cannot be combined with --no-merge"; fi
if [[ "$QUICK" == "1" && "$PUBLISH" == "1" ]]; then die_usage "--publish cannot be combined with --quick (quick runs are smoke only)"; fi
if [[ "$QUICK" != "1" && "$STUB" != "1" && "$EXTERNAL" != "1" && "$NO_MERGE" != "1" ]]; then PUBLISH=1; fi
if [[ "$OUT_DIR_SET" == "1" ]]; then
  [[ -n "$OUT_DIR" ]] || die_usage "--out-dir must not be empty"
  while [[ "$OUT_DIR" == */ && "$OUT_DIR" != "/" ]]; do OUT_DIR="${OUT_DIR%/}"; done
  [[ "$OUT_DIR" != "/" ]] || die_usage "--out-dir must not be the filesystem root"
fi
if [[ ! "$BACKEND_PORT" =~ ^[1-9][0-9]*$ ]] || (( BACKEND_PORT > 65535 )); then die_usage "BACKEND_PORT must be an integer 1..65535 (got '$BACKEND_PORT')"; fi
[[ "$READY_TIMEOUT_S" =~ ^[1-9][0-9]*$ ]] || die_usage "READY_TIMEOUT_S must be a positive integer (got '$READY_TIMEOUT_S')"
[[ -n "$BENCH_MEM_LIMIT" ]] || die_usage "BENCH_MEM_LIMIT must not be empty"
QUICK_FLAG="0"; if [[ "$QUICK" == "1" ]]; then QUICK_FLAG="1"; fi
PROVENANCE="measured"; if [[ "$STUB" == "1" || "$EXTERNAL" == "1" || "$QUICK" == "1" ]]; then PROVENANCE="illustrative"; fi
TARGET_URL="http://127.0.0.1:${BACKEND_PORT}"; if [[ "$EXTERNAL" == "1" ]]; then TARGET_URL="$BASE_URL"; fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM

# --- Tool discovery ------------------------------------------------------------
HOST_UNAME="$(trim "$(uname -s 2>/dev/null || printf 'unknown')")"
MSYS_HOST=0; case "$HOST_UNAME" in MINGW*|MSYS*|CYGWIN*) MSYS_HOST=1 ;; esac
PYTHON_BIN=""
if [[ -n "$PYTHON_ENV" ]]; then
  if "$PYTHON_ENV" -c 'import sys' >/dev/null 2>&1; then PYTHON_BIN="$PYTHON_ENV"; fi
else
  for c in python3 python; do if "$c" -c 'import sys' >/dev/null 2>&1; then PYTHON_BIN="$c"; break; fi; done
fi
PYTHON_OK=0; if [[ -n "$PYTHON_BIN" ]]; then PYTHON_OK=1; fi
# Probe `date +%s%3N` once: GNU date prints epoch ms, BSD/macOS date does not.
HAVE_DATE_MS=0; if [[ "$(date +%s%3N 2>/dev/null || true)" =~ ^[0-9]{13}$ ]]; then HAVE_DATE_MS=1; fi
K6_VERSION=""; if try_capture "$K6_BIN" version; then K6_VERSION="${CAPTURED%%$'\n'*}"; fi
CURL_OK=0; if command -v curl >/dev/null 2>&1; then CURL_OK=1; fi
DOCKER_OK=0; if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then DOCKER_OK=1; fi
if [[ "$DRY_RUN" != "1" ]]; then
  tool_rc=0
  if [[ "$PYTHON_OK" != "1" ]]; then
    if [[ -n "$PYTHON_ENV" ]]; then echo "ERROR: PYTHON='$PYTHON_ENV' is not a working Python interpreter" >&2
    else echo "ERROR: no working Python found (tried python3, python); set PYTHON=/path/to/python" >&2; fi
    tool_rc=1
  fi
  if [[ -z "$K6_VERSION" ]]; then echo "ERROR: k6 is not runnable (K6='$K6_BIN' version failed); install k6 or set K6=/path/to/k6" >&2; tool_rc=1; fi
  if [[ "$CURL_OK" != "1" ]]; then echo "ERROR: curl not found on PATH" >&2; tool_rc=1; fi
  if [[ "$EXTERNAL" != "1" && "$DOCKER_OK" != "1" ]]; then echo "ERROR: docker compose v2 not available; start Docker Desktop / install Compose v2" >&2; tool_rc=1; fi
  [[ "$tool_rc" == "0" ]] || exit 1
else
  if [[ "$PYTHON_OK" != "1" ]]; then echo "dry-run: warning: no working Python found; run_meta.json not written" >&2; fi
  if [[ -z "$K6_VERSION" ]]; then K6_VERSION="unavailable"; echo "dry-run: warning: k6 not runnable (K6='$K6_BIN')" >&2; fi
  if [[ "$EXTERNAL" != "1" && "$DOCKER_OK" != "1" ]]; then echo "dry-run: warning: docker compose v2 not available" >&2; fi
fi

# --- Host / git / docker metadata ----------------------------------------------
ps_get() { try_capture powershell.exe -NoProfile -Command "$1"; }
CPU_MODEL=""; CORES=""; RAM_BYTES=""; OS_STRING=""
case "$HOST_UNAME" in
  MINGW*|MSYS*|CYGWIN*)
    if ps_get "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"; then CPU_MODEL="$CAPTURED"; fi
    CORES="${NUMBER_OF_PROCESSORS:-}"; [[ "$CORES" =~ ^[1-9][0-9]*$ ]] || CORES="$(nproc 2>/dev/null || true)"
    if ps_get "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"; then RAM_BYTES="$CAPTURED"; fi
    CAPTION="$HOST_UNAME"; if ps_get "(Get-CimInstance Win32_OperatingSystem).Caption"; then CAPTION="$CAPTURED"; fi
    OS_STRING="$CAPTION (host: $(uname -sr 2>/dev/null || true)); Linux containers via Docker Desktop" ;;
  Darwin)
    if try_capture sysctl -n machdep.cpu.brand_string; then CPU_MODEL="$CAPTURED"; fi
    if [[ -z "$CPU_MODEL" ]] && try_capture sysctl -n hw.model; then CPU_MODEL="$CAPTURED"; fi
    if try_capture sysctl -n hw.logicalcpu; then CORES="$CAPTURED"; fi
    if try_capture sysctl -n hw.memsize; then RAM_BYTES="$CAPTURED"; fi
    OS_STRING="macOS $(sw_vers -productVersion 2>/dev/null || true) (host: $(uname -sr 2>/dev/null || true)); Linux containers via Docker Desktop" ;;
  *)
    if [[ -r /proc/cpuinfo ]]; then CPU_MODEL="$(trim "$(awk -F: '/^model name[[:space:]]*:/ { sub(/^[ \t]+/, "", $2); print $2; exit }' /proc/cpuinfo 2>/dev/null || true)")"; fi
    if try_capture nproc; then CORES="$CAPTURED"; fi
    [[ "$CORES" =~ ^[1-9][0-9]*$ ]] || CORES="$(getconf _NPROCESSORS_ONLN 2>/dev/null || true)"
    if [[ -r /proc/meminfo ]]; then RAM_BYTES="$(awk '/^MemTotal:/ { printf "%d", $2 * 1024; exit }' /proc/meminfo 2>/dev/null || true)"; fi
    PRETTY_NAME=""; if [[ -r /etc/os-release ]]; then PRETTY_NAME="$(sed -n 's/^PRETTY_NAME=//p' /etc/os-release 2>/dev/null | head -n 1 | tr -d '"')"; fi
    OS_STRING="$(uname -sr 2>/dev/null || true)"; if [[ -n "$PRETTY_NAME" ]]; then OS_STRING="$PRETTY_NAME ($OS_STRING)"; fi ;;
esac
[[ -n "$CPU_MODEL" ]] || CPU_MODEL="unknown"
[[ "$CORES" =~ ^[1-9][0-9]*$ ]] || CORES="1"
[[ "$RAM_BYTES" =~ ^[1-9][0-9]*$ ]] || RAM_BYTES=""
[[ -n "$OS_STRING" ]] || OS_STRING="$HOST_UNAME"
GIT_SHA="$(trim "$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)")"
GIT_DIRTY=0; if [[ -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true)" ]]; then GIT_DIRTY=1; fi
DOCKER_INFO_JSON=""; if command -v docker >/dev/null 2>&1; then DOCKER_INFO_JSON="$(docker info --format '{{json .}}' 2>/dev/null || true)"; fi
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"; TS_DIR="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -n "$OUT_DIR" ]]; then PLANNED_RUN_DIR="$OUT_DIR"; else PLANNED_RUN_DIR="artifacts/reports/k6_raw/$TS_DIR"; fi
if [[ "$DRY_RUN" == "1" ]]; then RUN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/intent4shell-k6-dryrun.XXXXXX")"
else RUN_DIR="$PLANNED_RUN_DIR"; mkdir -p "$RUN_DIR"; fi

# --- Dry run -------------------------------------------------------------------
if [[ "$DRY_RUN" == "1" ]]; then
  if [[ "$PYTHON_OK" == "1" ]]; then write_run_meta "$RUN_DIR/run_meta.json"; fi
  echo "run_benchmarks.sh: --dry-run (plan only; no containers started, k6 not executed)"
  echo "  dry-run temp dir: $RUN_DIR"
  echo "  planned run dir:  $PLANNED_RUN_DIR"
  echo "  modes:            ${MODES[*]}"
  echo "  quick: $(bool_word "$QUICK")  stub: $(bool_word "$STUB")  external: $(bool_word "$EXTERNAL")  publish: $(bool_word "$PUBLISH")  merge: $(bool_word "$((1 - NO_MERGE))")"
  echo "  endpoint: $ENDPOINT  batch_size: ${META_BATCH_SIZE:-null}  provenance: $PROVENANCE"
  echo "  target_url: $TARGET_URL  backend_port: $BACKEND_PORT  bench_mem_limit: $BENCH_MEM_LIMIT  ready_timeout_s: $READY_TIMEOUT_S"
  echo "  k6: $K6_BIN ($K6_VERSION)  python: ${PYTHON_BIN:-<not found>}  docker compose: $(if [[ "$DOCKER_OK" == "1" ]]; then echo available; else echo '<not found>'; fi)"
  echo "  run_meta.json: $RUN_DIR/run_meta.json"
  if [[ "$EXTERNAL" != "1" ]]; then dry_echo mkdir -p artifacts; fi
  for mode in "${MODES[@]}"; do
    setup_mode "$mode"; mode_dir="$RUN_DIR/$mode"
    echo ""; echo "mode: $mode (RUNTIME_MODE=$RUNTIME_MODE MICRO_BATCH_ENABLED=$MICRO_BATCH_ENABLED)"
    dry_echo mkdir -p "$mode_dir"
    if [[ "$EXTERNAL" != "1" ]]; then
      echo "[dry-run] compose files: ${MODE_COMPOSE[*]}"
      if [[ "$SKIP_BUILD" != "1" ]]; then dry_compose build backend; fi
      dry_compose up -d --force-recreate backend
    fi
    dry_echo curl -fsS --max-time 3 "$TARGET_URL/readyz"
    echo "[dry-run]   # poll every 1s until HTTP 200 or ${READY_TIMEOUT_S}s, else fail the mode"
    dry_echo curl -fsS --max-time 10 -o "$mode_dir/healthz.json" "$TARGET_URL/healthz"
    gate_extra=""; if [[ "$mode" == "pytorch_fp32" ]]; then gate_extra=", active_precision=pytorch"; fi
    echo "[dry-run] health gates: feedback_storage=disabled, otel_enabled=false, micro_batching=$(bool_word "$EXPECT_MICRO"), runtime_mode==stub: $(bool_word "$STUB")$gate_extra"
    if [[ "$EXTERNAL" != "1" ]]; then
      dry_echo "${COMPOSE_CMD[@]}" ps -q backend
      echo "[dry-run] docker inspect --format '{{.Config.Image}}|{{.HostConfig.Memory}}|{{.HostConfig.NanoCpus}}' <backend-container-id>"
      echo "[dry-run] env MSYS_NO_PATHCONV=1 docker exec <backend-container-id> cat /proc/1/status"
      echo "[dry-run]   # background RSS sampler every 1s -> $mode_dir/rss_samples.csv (killed after k6)"
    fi
    printf '[dry-run] '
    printf '%q ' "$K6_BIN" run -e "BASE_URL=$TARGET_URL" -e "SUMMARY_PATH=$(to_k6_path "$mode_dir/k6_raw_summary.json")" \
      -e "QUICK=$QUICK_FLAG" -e "ENDPOINT=$ENDPOINT" -e "BATCH_SIZE=$EFFECTIVE_BATCH_SIZE" -e "RUN_LABEL=$mode" infra-eval/k6/load_test.js
    printf '2>&1 | tee %q\n' "$mode_dir/k6_stdout.log"
    if [[ "$EXTERNAL" != "1" && "$KEEP_UP" != "1" ]]; then dry_compose stop backend; dry_compose rm -f backend; fi
  done
  echo ""
  if [[ "$NO_MERGE" == "1" ]]; then echo "[dry-run] merge: skipped (--no-merge)"
  else
    DRY_MERGE=(infra-eval/k6/merge_k6.py --run-dir "$RUN_DIR" --out "$RUN_DIR/k6_summary.json")
    if [[ "$EXTERNAL" == "1" ]]; then DRY_MERGE+=(--allow-missing-rss); fi
    dry_echo "${PYTHON_BIN:-python3}" "${DRY_MERGE[@]}"
    if [[ "$PUBLISH" == "1" ]]; then dry_echo mkdir -p artifacts/reports; dry_echo cp "$RUN_DIR/k6_summary.json" artifacts/reports/k6_summary.json; fi
  fi
  echo "[dry-run] done; nothing was written outside $RUN_DIR"
  exit 0
fi

# --- Real run ------------------------------------------------------------------
# Mode env is exported for Compose interpolation. COMPOSE_PROJECT_NAME is left untouched:
# the project name comes from the core compose file (`name: intent4shell`).
export RUNTIME_MODE MICRO_BATCH_ENABLED BENCH_MEM_LIMIT
write_run_meta "$RUN_DIR/run_meta.json"
echo "==> run dir: $RUN_DIR"
if [[ "$EXTERNAL" != "1" ]]; then mkdir -p artifacts; fi
BUILT_KEYS=""; MODE_NAMES=(); MODE_STATUSES=(); MODE_EXITS=(); MODE_NOTES=()
finalize_mode() {
  local exit_show="${k6_exit:-}"; if [[ -z "$exit_show" ]]; then exit_show="-"; fi
  printf '%s\n' "$MODE_META_PY" | \
    MM_MODE="$mode" MM_STATUS="$status" MM_ERROR="${err:-}" MM_K6_EXIT="$k6_exit" MM_K6_START="$k6_start" MM_K6_END="$k6_end" \
    MM_COMPOSE_FILES="${MODE_COMPOSE[*]:-}" MM_ENV_RUNTIME_MODE="$RUNTIME_MODE" MM_ENV_MICRO_BATCH_ENABLED="$MICRO_BATCH_ENABLED" \
    MM_IMAGE="$image" MM_MEM_BYTES="$mem_bytes" MM_NANO_CPUS="$nano_cpus" MM_READYZ_WAIT="$readyz_wait" "$PYTHON_BIN" - "$mode_dir/mode_meta.json"
  MODE_NAMES+=("$mode"); MODE_STATUSES+=("$status"); MODE_EXITS+=("$exit_show"); MODE_NOTES+=("${err:-}")
  echo "==> [$mode] status=$status (k6 exit $exit_show)${err:+: $err}"
  teardown_backend; ACTIVE_COMPOSE=()
}
fail_mode() { err="$1"; finalize_mode; }

for mode in "${MODES[@]}"; do
  mode_dir="$RUN_DIR/$mode"; mkdir -p "$mode_dir"
  status="failed"; k6_exit=""; k6_start=""; k6_end=""; readyz_wait=""; image=""; mem_bytes=""; nano_cpus=""; err=""
  setup_mode "$mode"; export RUNTIME_MODE MICRO_BATCH_ENABLED
  echo ""; echo "==> [$mode] RUNTIME_MODE=$RUNTIME_MODE MICRO_BATCH_ENABLED=$MICRO_BATCH_ENABLED compose: ${MODE_COMPOSE[*]:-<none: external>}"
  if [[ "$EXTERNAL" != "1" ]]; then
    missing=""
    for cf in "${MODE_COMPOSE[@]+"${MODE_COMPOSE[@]}"}"; do if [[ ! -f "$REPO_ROOT/$cf" ]]; then missing="$missing $cf"; fi; done
    if [[ -n "$missing" ]]; then fail_mode "missing compose file(s):$missing"; continue; fi
    build_key="${MODE_COMPOSE[*]}"
    if [[ "$SKIP_BUILD" != "1" && "$BUILT_KEYS" != *"|$build_key|"* ]]; then
      echo "==> [$mode] building backend image"
      if ! "${COMPOSE_CMD[@]}" build backend; then fail_mode "docker compose build backend failed"; continue; fi
      BUILT_KEYS="${BUILT_KEYS}|${build_key}|"
    fi
    ACTIVE_COMPOSE=("${COMPOSE_CMD[@]}"); ACTIVE_STARTED=1
    echo "==> [$mode] docker compose up -d --force-recreate backend"
    if ! "${COMPOSE_CMD[@]}" up -d --force-recreate backend; then
      "${COMPOSE_CMD[@]}" logs --tail 200 backend > "$mode_dir/backend.log" 2>&1 || true
      fail_mode "docker compose up -d backend failed"; continue
    fi
  fi
  up_ms="$(epoch_ms)"; ready=0; deadline_ms=$(( up_ms + READY_TIMEOUT_S * 1000 ))
  echo "==> [$mode] waiting for ${TARGET_URL}/readyz (timeout ${READY_TIMEOUT_S}s)"
  while :; do
    if curl -fsS --max-time 3 "$TARGET_URL/readyz" >/dev/null 2>&1; then ready=1; break; fi
    if [[ "$(epoch_ms)" -ge "$deadline_ms" ]]; then break; fi
    sleep 1
  done
  ready_ms="$(epoch_ms)"; readyz_wait="$(awk -v a="$up_ms" -v b="$ready_ms" 'BEGIN { printf "%.1f", (b - a) / 1000 }')"
  if [[ "$ready" != "1" ]]; then
    if [[ "$EXTERNAL" != "1" ]]; then "${COMPOSE_CMD[@]}" logs --tail 200 backend > "$mode_dir/backend.log" 2>&1 || true; fi
    fail_mode "readiness timeout after ${READY_TIMEOUT_S}s: ${TARGET_URL}/readyz never returned 200"; continue
  fi
  echo "==> [$mode] ready after ${readyz_wait}s"
  hz_msg=""
  if ! hz_msg="$(curl -fsS --max-time 10 -o "$mode_dir/healthz.json" "$TARGET_URL/healthz" 2>&1)"; then
    fail_mode "healthz fetch failed: ${hz_msg:-curl error}"; continue
  fi
  gate_msg=""
  if ! gate_msg="$(printf '%s\n' "$HEALTH_GATE_PY" | "$PYTHON_BIN" - "$mode_dir/healthz.json" "$mode" "$(bool_word "$STUB")" "$(bool_word "$EXPECT_MICRO")")"; then
    fail_mode "health gate failed: ${gate_msg:-unknown error}"; continue
  fi
  echo "==> [$mode] health gates passed"
  if [[ "$EXTERNAL" != "1" ]]; then
    cid="$("${COMPOSE_CMD[@]}" ps -q backend 2>/dev/null | head -n 1 || true)"; cid="$(trim "$cid")"
    if [[ -z "$cid" ]]; then fail_mode "could not resolve backend container id (docker compose ps -q backend)"; continue; fi
    inspect_out="$(docker inspect --format '{{.Config.Image}}|{{.HostConfig.Memory}}|{{.HostConfig.NanoCpus}}' "$cid" 2>/dev/null || true)"
    image=""; mem_bytes=""; nano_cpus=""; IFS='|' read -r image mem_bytes nano_cpus <<< "$inspect_out"
    image="$(trim "$image")"; mem_bytes="$(trim "$mem_bytes")"; nano_cpus="$(trim "$nano_cpus")"
    printf 'epoch_ms,vmrss_kb,vmhwm_kb\n' > "$mode_dir/rss_samples.csv"
    SAMPLER_STOP="$RUN_DIR/.rss_stop_$$"; rm -f "$SAMPLER_STOP"
    rss_sampler "$cid" "$mode_dir/rss_samples.csv" "$SAMPLER_STOP" & SAMPLER_PID=$!
  fi
  summary_file="$mode_dir/k6_raw_summary.json"; k6_summary_path="$(to_k6_path "$summary_file")"
  echo "==> [$mode] k6 run (endpoint=$ENDPOINT quick=$QUICK_FLAG label=$mode)"
  k6_start="$(epoch_ms)"
  set +e
  "$K6_BIN" run \
    -e "BASE_URL=$TARGET_URL" -e "SUMMARY_PATH=$k6_summary_path" -e "QUICK=$QUICK_FLAG" \
    -e "ENDPOINT=$ENDPOINT" -e "BATCH_SIZE=$EFFECTIVE_BATCH_SIZE" -e "RUN_LABEL=$mode" \
    infra-eval/k6/load_test.js 2>&1 | tee "$mode_dir/k6_stdout.log"
  k6_exit="${PIPESTATUS[0]}"; set -e
  k6_end="$(epoch_ms)"; stop_sampler
  if [[ ! -f "$summary_file" ]]; then err="k6 raw summary missing at $summary_file (k6 exit $k6_exit)"
  else
    case "$k6_exit" in 0) status="ok" ;; 99) status="thresholds_failed" ;; 97) status="cloud_failed" ;; *) err="k6 exited with code $k6_exit" ;; esac
  fi
  finalize_mode
done

if [[ "$EXTERNAL" != "1" ]]; then
  if [[ "$KEEP_UP" == "1" ]]; then echo "reminder: --keep-up left the bench backend running; run 'make up' to restore the normal local stack."
  else echo "reminder: bench backend stopped; run 'make up' to start the normal local stack."; fi
fi

# --- Merge, publish, summary -----------------------------------------------------
MERGE_OK=0; MERGE_STATUS="skipped (--no-merge)"
if [[ "$NO_MERGE" != "1" ]]; then
  echo ""
  if [[ ! -f "$REPO_ROOT/infra-eval/k6/merge_k6.py" ]]; then
    MERGE_STATUS="failed (infra-eval/k6/merge_k6.py not found)"; echo "ERROR: $MERGE_STATUS" >&2
  else
    MERGE_ARGS=(infra-eval/k6/merge_k6.py --run-dir "$RUN_DIR" --out "$RUN_DIR/k6_summary.json")
    if [[ "$EXTERNAL" == "1" ]]; then MERGE_ARGS+=(--allow-missing-rss); fi
    echo "==> merge: $PYTHON_BIN ${MERGE_ARGS[*]}"
    set +e; "$PYTHON_BIN" "${MERGE_ARGS[@]}"; merge_rc=$?; set -e
    if [[ "$merge_rc" -eq 0 ]]; then MERGE_OK=1; MERGE_STATUS="ok"
    else MERGE_STATUS="failed (exit $merge_rc)"; echo "ERROR: merge_k6.py failed with exit code $merge_rc" >&2; fi
  fi
fi
PUBLISH_STATUS="not requested"
if [[ "$PUBLISH" == "1" ]]; then
  if [[ "$MERGE_OK" == "1" ]]; then
    mkdir -p artifacts/reports; cp "$RUN_DIR/k6_summary.json" artifacts/reports/k6_summary.json
    PUBLISH_STATUS="copied to artifacts/reports/k6_summary.json"; echo "==> published artifacts/reports/k6_summary.json"
  else
    PUBLISH_STATUS="skipped (merge did not succeed)"; echo "ERROR: --publish skipped because the merge did not succeed" >&2
  fi
fi
echo ""
printf '%-22s %-18s %-8s %s\n' "MODE" "STATUS" "K6_EXIT" "NOTES"
for i in "${!MODE_NAMES[@]}"; do printf '%-22s %-18s %-8s %s\n' "${MODE_NAMES[$i]}" "${MODE_STATUSES[$i]}" "${MODE_EXITS[$i]:--}" "${MODE_NOTES[$i]:-}"; done
echo ""; echo "merge: $MERGE_STATUS"
if [[ "$PUBLISH" == "1" ]]; then echo "publish: $PUBLISH_STATUS"; fi
echo "run dir: $RUN_DIR"
usable=0
for st in "${MODE_STATUSES[@]+"${MODE_STATUSES[@]}"}"; do case "$st" in ok|thresholds_failed|cloud_failed) usable=$((usable + 1)) ;; esac; done
if [[ "$usable" -ge 1 && ( "$NO_MERGE" == "1" || "$MERGE_OK" == "1" ) ]]; then exit 0; fi
exit 1
