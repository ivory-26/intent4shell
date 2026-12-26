#!/usr/bin/env bash
# run_modal_sanity.sh - Modal sanity load check for IntentFit / intent4shell (issue #21).
#
# Purpose: one warm k6 phase (constant-arrival-rate, POST /v1/route only) plus an
# optional cold-candidate probe against a Modal URL supplied at runtime. It never
# runs 1x/10x/50x VU stages and never writes feedback. The Modal URL is never
# written to any output file: meta.json and the summary record base_url
# "redacted"; the k6 raw summary is redacted unless RECORD_HOST=1 is set.
#
# Usage:
#   infra-eval/k6/run_modal_sanity.sh --base-url URL [--rate N] [--duration D]
#     [--cold-idle-s S] [--cold-samples N] [--out-dir DIR] [--allow-http]
#     [-h|--help]
#
# Options:
#   --base-url URL     Required. Modal URL (https://...); trailing slashes stripped.
#                      http:// requires --allow-http (local mock smoke only).
#   --rate N           Arrival rate req/s (integer 1..100, default 20).
#   --duration D       Warm duration: <int>s|<int>m, default 60s, max 5m.
#   --cold-idle-s S    Idle seconds before cold probe (integer >= 0, default 0 = skip).
#   --cold-samples N   Sequential cold POST /v1/route samples (>= 1, default 3).
#   --out-dir DIR      Output dir (default artifacts/reports/modal_sanity/<UTC ts>/).
#   --allow-http       Allow http:// base URL (local mock smoke only).
#   -h, --help         Show this help and exit.
#
# Safety caps (validated before any request or file write; bad args exit 2):
#   --rate is 1..100 req/s: the project Modal-sanity ceiling, kept below Modal's
#   default ~200 req/s per-function cap; 50x is never run against Modal. The k6
#   script caps VUs at 50 (max_vus) and duration at 5m (300s). Only GET /healthz
#   and POST /v1/route are called; no feedback is written. Request bodies use
#   hardcoded synthetic phrases (not BANKING77, not customer text). Cold curl
#   samples time out after 180 s; /healthz after 60 s.
#
# Outputs (OUT_DIR; default under artifacts/reports/, gitignored, never commit):
#   healthz.json, cold.json (only when --cold-idle-s > 0), k6_raw_summary.json
#   ("intent4shell-modal-sanity-raw/1"), meta.json ("intent4shell-modal-sanity-run/1"),
#   modal_sanity_summary.json ("intent4shell-modal-sanity/1", provenance measured only for an https target with a usable warm phase, else illustrative,
#   not a contract report). The first cold sample is labelled a "cold candidate":
#   a true cold start requires the app to have scaled to zero (min_containers=0
#   and an idle period longer than Modal's scale-down window).
#
# Environment: K6 (default k6; v2.x with handleSummary), PYTHON (otherwise the
#   first working of python3/python checked with `-c 'import sys'`; stdlib only),
#   RECORD_HOST=1 (optional opt-in: lets modal_sanity.js record the base URL in
#   the raw summary only; meta.json always says "redacted"; default raw redacted).
#
# Exit codes: 0 warm summary produced with k6 exit 0 or 99 (thresholds_failed);
#   1 runtime/setup/target failure, k6 other exit, or missing/invalid raw summary;
#   2 bad arguments.
#
# Windows (Git Bash / MSYS2): run with `C:\Program Files\Git\bin\bash.exe`, not
#   WSL bash. k6.exe is native, so SUMMARY_PATH (and script/Python/curl paths) are
#   converted with `cygpath -w`; on Linux/macOS cygpath is absent (no-op).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODAL_SANITY_JS="$SCRIPT_DIR/modal_sanity.js"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
IS_MSYS=0
case "$(uname -s 2>/dev/null || true)" in
  MINGW*|MSYS*|CYGWIN*) IS_MSYS=1 ;;
esac

usage() { awk 'NR > 1 && /^set -euo pipefail$/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }
die_usage() { echo "run_modal_sanity.sh: error: $*" >&2; echo "Try 'infra-eval/k6/run_modal_sanity.sh --help' for usage." >&2; exit 2; }
die() { echo "run_modal_sanity.sh: error: $*" >&2; exit 1; }
is_uint() { case "${1:-}" in ''|*[!0-9]*) return 1 ;; *) return 0 ;; esac; }

# k6.exe on Windows is a native binary: convert MSYS paths for env vars/args.
to_native_path() {
  local p="$1"
  if [ "$IS_MSYS" = "1" ] && command -v cygpath >/dev/null 2>&1; then
    cygpath -w "$p" 2>/dev/null || printf '%s\n' "$p"
  else
    printf '%s\n' "$p"
  fi
}

# --- Arguments ---------------------------------------------------------------
BASE_URL_ARG="" RATE_RAW="20" DURATION_RAW="60s" COLD_IDLE_RAW="0"
COLD_SAMPLES_RAW="3" OUT_DIR="" ALLOW_HTTP=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --base-url) [ "$#" -ge 2 ] || die_usage "--base-url requires a value"; BASE_URL_ARG="$2"; shift 2 ;;
    --rate) [ "$#" -ge 2 ] || die_usage "--rate requires a value"; RATE_RAW="$2"; shift 2 ;;
    --duration) [ "$#" -ge 2 ] || die_usage "--duration requires a value"; DURATION_RAW="$2"; shift 2 ;;
    --cold-idle-s) [ "$#" -ge 2 ] || die_usage "--cold-idle-s requires a value"; COLD_IDLE_RAW="$2"; shift 2 ;;
    --cold-samples) [ "$#" -ge 2 ] || die_usage "--cold-samples requires a value"; COLD_SAMPLES_RAW="$2"; shift 2 ;;
    --out-dir) [ "$#" -ge 2 ] || die_usage "--out-dir requires a value"; [ -n "$2" ] || die_usage "--out-dir must not be empty"; OUT_DIR="$2"; shift 2
      case "$OUT_DIR" in /|//|/.|/./) die_usage "--out-dir must not be the filesystem root" ;; esac
      case "${OUT_DIR%/}" in ""|artifacts|artifacts/reports|*/artifacts|*/artifacts/reports) die_usage "--out-dir must be a dedicated run directory, not $OUT_DIR" ;; esac ;;
    --allow-http) ALLOW_HTTP=1; shift ;;
    *) die_usage "unknown argument: $1" ;;
  esac
done

# --- Validation (all before any network call or file write) ------------------
RATE_CAP_MSG="the project Modal-sanity ceiling is 100 req/s, kept below Modal's default ~200 req/s per-function cap; 50x is never run against Modal"
is_uint "$RATE_RAW" || die_usage "--rate must be an integer in 1..100 (got: $RATE_RAW)"
[ "${#RATE_RAW}" -le 6 ] || die_usage "--rate $RATE_RAW refused: $RATE_CAP_MSG"
RATE=$((10#$RATE_RAW))
[ "$RATE" -ge 1 ] || die_usage "--rate must be at least 1 req/s (got: $RATE_RAW; $RATE_CAP_MSG)"
[ "$RATE" -le 100 ] || die_usage "--rate $RATE_RAW refused: $RATE_CAP_MSG"

case "$DURATION_RAW" in
  *s) DUR_NUM="${DURATION_RAW%s}"; DUR_MULT=1 ;;
  *m) DUR_NUM="${DURATION_RAW%m}"; DUR_MULT=60 ;;
  *) DUR_NUM="" ;;
esac
if ! is_uint "$DUR_NUM" || [ "${#DUR_NUM}" -gt 6 ]; then
  die_usage "--duration must look like <int>s or <int>m (max 5m); got: $DURATION_RAW"
fi
DURATION_S=$((10#$DUR_NUM * DUR_MULT))
if [ "$DURATION_S" -lt 1 ] || [ "$DURATION_S" -gt 300 ]; then
  die_usage "--duration $DURATION_RAW is out of range: must be > 0 and at most 5m (300s)"
fi

if ! is_uint "$COLD_IDLE_RAW" || [ "${#COLD_IDLE_RAW}" -gt 9 ]; then
  die_usage "--cold-idle-s must be a non-negative integer (got: $COLD_IDLE_RAW)"
fi
COLD_IDLE_S=$((10#$COLD_IDLE_RAW))

if ! is_uint "$COLD_SAMPLES_RAW" || [ "${#COLD_SAMPLES_RAW}" -gt 6 ]; then
  die_usage "--cold-samples must be an integer >= 1 (got: $COLD_SAMPLES_RAW)"
fi
COLD_SAMPLES=$((10#$COLD_SAMPLES_RAW))
[ "$COLD_SAMPLES" -ge 1 ] || die_usage "--cold-samples must be an integer >= 1 (got: $COLD_SAMPLES_RAW)"

[ -n "$BASE_URL_ARG" ] || die_usage "--base-url is required (pass the Modal deployment URL at runtime; never commit it)"
case "$BASE_URL_ARG" in
  *[[:space:]]*) die_usage "--base-url must not contain whitespace" ;;
  http://?*)
    [ "$ALLOW_HTTP" -eq 1 ] || die_usage "--base-url uses http://; Modal must be https:// (use --allow-http only for a local mock)" ;;
  https://?*) ;;
  *) die_usage "--base-url must start with https:// (or http:// with --allow-http)" ;;
esac
URL_HOST="${BASE_URL_ARG#*://}"
BASE_URL="$BASE_URL_ARG"
while [ "${BASE_URL%/}" != "$BASE_URL" ]; do BASE_URL="${BASE_URL%/}"; done
URL_HOST="${URL_HOST%%/*}"
[ -n "$URL_HOST" ] || die_usage "--base-url must include a host"

# --- Tool discovery / setup ---------------------------------------------------
PY=""
if [ -n "${PYTHON:-}" ]; then
  "$PYTHON" -c 'import sys' >/dev/null 2>&1 || die "PYTHON=$PYTHON is not a working Python interpreter"
  PY="$PYTHON"
else
  for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys' >/dev/null 2>&1; then PY="$cand"; break; fi
  done
  [ -n "$PY" ] || die "no working Python found (tried python3, python); set PYTHON=/path/to/python"
fi

K6_BIN="${K6:-k6}"
command -v "$K6_BIN" >/dev/null 2>&1 || die "k6 not found ($K6_BIN); install k6 v2.x or set K6=/path/to/k6"
[ -f "$MODAL_SANITY_JS" ] || die "missing $MODAL_SANITY_JS"
K6_VERSION="$("$K6_BIN" version 2>/dev/null | head -n 1 || true)"
[ -n "$K6_VERSION" ] || K6_VERSION="unknown"

UTC_TS="$(date -u +%Y%m%dT%H%M%SZ)"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [ -z "$OUT_DIR" ]; then RUN_DIR="$REPO_ROOT/artifacts/reports/modal_sanity/$UTC_TS"; else RUN_DIR="$OUT_DIR"; fi
mkdir -p "$RUN_DIR"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
GIT_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)"
[ -n "$GIT_SHA" ] || GIT_SHA="unknown"

# Remove stale outputs of our own names so a failed run cannot leave old data.
rm -f "$RUN_DIR/k6_raw_summary.json" "$RUN_DIR/cold.json" "$RUN_DIR/meta.json" "$RUN_DIR/modal_sanity_summary.json"
TMP_COLD_TSV="$RUN_DIR/.cold_samples.tsv"
TMP_COLD_BODY="$RUN_DIR/.cold_response.json"
# shellcheck disable=SC2329  # invoked via trap
cleanup() { rm -f "$TMP_COLD_TSV" "$TMP_COLD_BODY"; }
trap cleanup EXIT

echo "run_modal_sanity: target=redacted rate=${RATE} req/s duration=${DURATION_S}s max_vus=50 git_sha=${GIT_SHA}"
echo "run_modal_sanity: k6=${K6_VERSION}"

# --- Step 1: GET /healthz -----------------------------------------------------
HEALTHZ_FILE="$RUN_DIR/healthz.json"
echo "[1/3] GET /healthz"
if ! HEALTHZ_CODE="$(curl -sS --max-time 60 -o "$HEALTHZ_FILE" -w '%{http_code}' "$BASE_URL/healthz")"; then
  die "GET /healthz failed (curl could not complete the request)"
fi
[ "$HEALTHZ_CODE" = "200" ] || die "GET /healthz returned HTTP ${HEALTHZ_CODE:-000} (expected 200)"
echo "healthz: HTTP $HEALTHZ_CODE; saved healthz.json"

"$PY" - "$(to_native_path "$HEALTHZ_FILE")" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    try:
        data = json.load(fh)
    except Exception as exc:  # noqa: BLE001
        print("WARNING: /healthz was not valid JSON (%s); healthz fields will be null in the summary." % type(exc).__name__, file=sys.stderr)
        sys.exit(0)
if not isinstance(data, dict):
    print("WARNING: /healthz JSON is not an object; healthz fields will be null in the summary.", file=sys.stderr)
    sys.exit(0)
print("healthz: runtime_mode=%r active_precision=%r feedback_storage=%r micro_batching=%r commit_sha=%r" % (
    data.get("runtime_mode"), data.get("active_precision"), data.get("feedback_storage"),
    data.get("micro_batching"), data.get("commit_sha")))
if data.get("feedback_storage") != "disabled":
    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!", file=sys.stderr)
    print(
        "WARNING: /healthz reports feedback_storage=%r (expected 'disabled'). This sanity run only calls "
        "GET /healthz and POST /v1/route and never writes feedback, so it continues; the warning is "
        "recorded in meta.json." % (data.get("feedback_storage"),),
        file=sys.stderr,
    )
    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!", file=sys.stderr)
PY

# --- Step 2: optional cold-candidate probe ------------------------------------
COLD_RAN=0
if [ "$COLD_IDLE_S" -gt 0 ]; then
  COLD_RAN=1
  echo "[2/3] Cold candidate: idling ${COLD_IDLE_S}s before ${COLD_SAMPLES} sequential POST /v1/route sample(s)"
  COLD_ELAPSED=0
  while [ "$COLD_ELAPSED" -lt "$COLD_IDLE_S" ]; do
    COLD_STEP=5
    COLD_LEFT=$((COLD_IDLE_S - COLD_ELAPSED))
    if [ "$COLD_LEFT" -lt "$COLD_STEP" ]; then COLD_STEP="$COLD_LEFT"; fi
    sleep "$COLD_STEP"
    COLD_ELAPSED=$((COLD_ELAPSED + COLD_STEP))
    echo "cold: idled ${COLD_ELAPSED}/${COLD_IDLE_S}s"
  done

  printf 'i\thttp_code\ttime_connect_s\tttfb_s\ttotal_s\n' > "$TMP_COLD_TSV"
  # Synthetic phrase only; not BANKING77 text and not customer data.
  COLD_PAYLOAD='{"text":"My card was declined at the corner shop this morning.","model":"tuned"}'
  COLD_I=1
  while [ "$COLD_I" -le "$COLD_SAMPLES" ]; do
    COLD_RC=0
    COLD_OUT=""
    if COLD_OUT="$(curl -sS --max-time 180 -o "$TMP_COLD_BODY" \
        -w '%{http_code} %{time_connect} %{time_starttransfer} %{time_total}' \
        -X POST "$BASE_URL/v1/route" -H 'Content-Type: application/json' \
        --data-binary "$COLD_PAYLOAD")"; then
      COLD_RC=0
    else
      COLD_RC=$?
    fi
    [ -n "$COLD_OUT" ] || COLD_OUT="000 0 0 0"
    read -r COLD_CODE COLD_CONNECT COLD_TTFB COLD_TOTAL _ <<< "$COLD_OUT"
    COLD_CODE="${COLD_CODE:-000}"; COLD_CONNECT="${COLD_CONNECT:-0}"; COLD_TTFB="${COLD_TTFB:-0}"; COLD_TOTAL="${COLD_TOTAL:-0}"
    printf '%s\t%s\t%s\t%s\t%s\n' "$COLD_I" "$COLD_CODE" "$COLD_CONNECT" "$COLD_TTFB" "$COLD_TOTAL" >> "$TMP_COLD_TSV"
    echo "cold: sample $COLD_I http_code=$COLD_CODE ttfb_s=$COLD_TTFB total_s=$COLD_TOTAL (curl exit $COLD_RC)"
    if [ "$COLD_RC" -ne 0 ]; then
      echo "cold: WARNING sample $COLD_I curl exited $COLD_RC; recorded with its reported/zero timings" >&2
    fi
    COLD_I=$((COLD_I + 1))
  done

  "$PY" - "$(to_native_path "$TMP_COLD_TSV")" "$(to_native_path "$RUN_DIR/cold.json")" "$COLD_IDLE_S" <<'PY'
import json
import os
import statistics
import sys

tsv_path, out_path, idle_raw = sys.argv[1], sys.argv[2], sys.argv[3]
samples = []
with open(tsv_path, "r", encoding="utf-8") as fh:
    fh.readline()
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 5:
            continue
        i, code, connect_s, ttfb_s, total_s = parts
        samples.append({
            "i": int(i),
            "http_code": int(code),
            "time_connect_s": float(connect_s),
            "ttfb_s": float(ttfb_s),
            "total_s": float(total_s),
        })
rest = [s["total_s"] for s in samples[1:]]
doc = {
    "idle_s": int(idle_raw),
    "samples": samples,
    "first_total_s": samples[0]["total_s"] if samples else None,
    "rest_median_total_s": statistics.median(rest) if rest else None,
}
tmp_path = out_path + ".tmp"
with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(doc, fh, indent=2)
    fh.write("\n")
os.replace(tmp_path, out_path)
PY
  echo "cold: wrote cold.json (first sample is a cold candidate, not a guaranteed cold start)"
else
  echo "[2/3] Cold candidate: skipped (--cold-idle-s 0)"
fi

# --- Step 3: warm k6 phase -----------------------------------------------------
echo "[3/3] Warm k6 phase: rate=${RATE} req/s duration=${DURATION_S}s max_vus=50 (synthetic POST /v1/route; base URL redacted)"
ALLOW_HTTP_ENV="0"; if [ "$ALLOW_HTTP" -eq 1 ]; then ALLOW_HTTP_ENV="1"; fi
RECORD_HOST_ENV="0"; if [ "${RECORD_HOST:-0}" = "1" ]; then RECORD_HOST_ENV="1"; fi
SUMMARY_NATIVE="$(to_native_path "$RUN_DIR/k6_raw_summary.json")"
SCRIPT_NATIVE="$(to_native_path "$MODAL_SANITY_JS")"
K6_EXIT=0
if "$K6_BIN" run --no-color --no-usage-report --quiet \
    -e "BASE_URL=$BASE_URL" -e "ALLOW_HTTP=$ALLOW_HTTP_ENV" -e "RATE=$RATE" \
    -e "DURATION=${DURATION_S}s" -e "MAX_VUS=50" -e "PRE_VUS=10" -e "MODEL=tuned" \
    -e "REQUEST_TIMEOUT=30s" -e "SUMMARY_PATH=$SUMMARY_NATIVE" -e "RECORD_HOST=$RECORD_HOST_ENV" \
    "$SCRIPT_NATIVE"; then
  K6_EXIT=0
else
  K6_EXIT=$?
fi
case "$K6_EXIT" in
  0) K6_STATUS="ok" ;;
  99) K6_STATUS="thresholds_failed" ;;
  *) K6_STATUS="failed" ;;
esac
echo "k6: exit=$K6_EXIT status=$K6_STATUS"

# --- Step 4: meta.json and modal_sanity_summary.json --------------------------
GENERATED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if ! "$PY" - "$(to_native_path "$RUN_DIR")" "$STARTED_AT" "$GENERATED_AT" "$GIT_SHA" \
    "$K6_VERSION" "$RATE" "$DURATION_S" "$COLD_IDLE_S" "$COLD_SAMPLES" "$COLD_RAN" \
    "$K6_EXIT" "$HEALTHZ_CODE" "$ALLOW_HTTP" "${BASE_URL%%://*}" <<'PY'
import json
import os
import sys

(run_dir, started_at, generated_at, git_sha, k6_version, rate_raw, duration_raw,
 cold_idle_raw, cold_samples_raw, cold_ran_raw, k6_exit_raw, healthz_code_raw, allow_http_raw, base_url_scheme) = sys.argv[1:15]
run_dir = os.path.abspath(run_dir)
rate, duration_s = int(rate_raw), int(duration_raw)
cold_idle_s, cold_samples = int(cold_idle_raw), int(cold_samples_raw)
cold_ran = cold_ran_raw == "1"
k6_exit_code, healthz_http_status = int(k6_exit_raw), int(healthz_code_raw)
k6_status = "ok" if k6_exit_code == 0 else ("thresholds_failed" if k6_exit_code == 99 else "failed")


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh), None
    except FileNotFoundError:
        return None, "missing"
    except Exception as exc:  # noqa: BLE001
        return None, "%s: %s" % (type(exc).__name__, exc)


def write_json(path, doc):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


healthz_raw, _ = read_json(os.path.join(run_dir, "healthz.json"))
healthz_fields = ["status", "runtime_mode", "active_precision", "feedback_storage", "micro_batching", "commit_sha"]
healthz_block = {"http_status": healthz_http_status}
for key in healthz_fields:
    healthz_block[key] = healthz_raw.get(key) if isinstance(healthz_raw, dict) else None

feedback_storage = healthz_block["feedback_storage"]
feedback_warning = None
if feedback_storage != "disabled":
    feedback_warning = (
        "healthz reported feedback_storage=%r (expected 'disabled'); this sanity run "
        "only calls GET /healthz and POST /v1/route and never writes feedback." % (feedback_storage,)
    )
    print("WARNING: " + feedback_warning, file=sys.stderr)

cold_block = None
if cold_ran:
    cold_doc, cold_err = read_json(os.path.join(run_dir, "cold.json"))
    if isinstance(cold_doc, dict):
        cold_block = {
            "label": "cold_candidate",
            "idle_s": cold_doc.get("idle_s"),
            "samples": cold_doc.get("samples"),
            "first_total_s": cold_doc.get("first_total_s"),
            "rest_median_total_s": cold_doc.get("rest_median_total_s"),
        }
    else:
        print("WARNING: cold.json unreadable (%s); cold block is null." % cold_err, file=sys.stderr)

meta = {
    "format": "intent4shell-modal-sanity-run/1",
    "runner_version": "run-modal-sanity-1.0.0",
    "script_version": "modal-sanity-1.0.0",
    "started_at": started_at,
    "git_sha": git_sha,
    "k6_version": k6_version,
    "rate": rate,
    "duration_s": duration_s,
    "max_vus": 50,
    "cold": {"enabled": cold_ran, "idle_s": cold_idle_s, "samples": cold_samples},
    "cold_note": (
        "The first cold-phase sample is a 'cold candidate' only: a true cold start requires the app "
        "to have scaled to zero (min_containers=0 and an idle period longer than Modal's scale-down window)."
    ),
    "feedback_storage": feedback_storage,
    "feedback_storage_warning": feedback_warning,
    "notes": "This sanity run only calls GET /healthz and POST /v1/route; it never writes feedback.",
    "k6_exit_code": k6_exit_code,
    "k6_status": k6_status,
    "base_url": "redacted",
}
write_json(os.path.join(run_dir, "meta.json"), meta)
print("wrote meta.json (k6 exit=%d status=%s)" % (k6_exit_code, k6_status))

raw, raw_err = read_json(os.path.join(run_dir, "k6_raw_summary.json"))
if not isinstance(raw, dict) or raw.get("format") != "intent4shell-modal-sanity-raw/1":
    detail = raw_err or ("unexpected format %r" % (raw.get("format") if isinstance(raw, dict) else None,))
    print("ERROR: warm phase did not produce a valid k6 raw summary (%s); modal_sanity_summary.json not written." % detail, file=sys.stderr)
    sys.exit(1)

raw_warm = raw.get("warm")
if not isinstance(raw_warm, dict):
    raw_warm = {}
    print("WARNING: raw summary has no warm block.", file=sys.stderr)

status_counts = raw_warm.get("status_counts")
if isinstance(status_counts, dict):
    status_counts = {str(code): int(count) for code, count in status_counts.items()}

warm = {
    "script_version": raw.get("script_version"),
    "rate": raw.get("rate"),
    "duration_s": raw.get("duration_s"),
    "max_vus": raw.get("max_vus"),
    "http_req_duration_ms": raw_warm.get("http_req_duration_ms"),
    "requests": raw_warm.get("requests"),
    "achieved_rps": raw_warm.get("achieved_rps"),
    "http_req_failed_rate": raw_warm.get("http_req_failed_rate"),
    "error_rate": raw_warm.get("error_rate"),
    "dropped_iterations": raw_warm.get("dropped_iterations"),
    "status_counts": status_counts,
    "thresholds_failed": raw.get("thresholds_failed"),
    "test_run_duration_ms": raw.get("test_run_duration_ms"),
}

# A local mock (--allow-http) or a failed warm phase is never a Modal measurement.
target = "local_mock" if allow_http_raw == "1" and base_url_scheme == "http" else "modal"
provenance = "measured" if target == "modal" and k6_status != "failed" else "illustrative"

summary = {
    "format": "intent4shell-modal-sanity/1",
    "provenance": provenance,
    "generated_at": generated_at,
    "git_sha": git_sha,
    "target": target,
    "healthz": healthz_block,
    "cold": cold_block,
    "warm": warm,
    "caps": {"max_rate_rps": 100, "modal_default_cap_rps": 200, "max_vus": 50},
    "notes": "Not a contract report; never 50x on Modal; local Compose numbers live in k6_summary.json",
}
write_json(os.path.join(run_dir, "modal_sanity_summary.json"), summary)
print("wrote modal_sanity_summary.json")
PY
then
  die "warm phase did not produce a valid k6 raw summary; k6 exit was $K6_EXIT"
fi

[ "$K6_STATUS" != "failed" ] || die "k6 exited with $K6_EXIT (status failed)"
echo "run_modal_sanity: ok (k6 status=$K6_STATUS; summary written under the out dir)"
exit 0
