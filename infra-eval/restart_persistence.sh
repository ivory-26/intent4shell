#!/usr/bin/env bash
# executable: yes (git update-index --chmod=+x infra-eval/restart_persistence.sh)
# Prove that feedback persists across a backend restart (acceptance criterion:
# "batch + feedback persist across container restart").
#
# Usage: infra-eval/restart_persistence.sh --target compose|modal|manual \
#          --base-url URL [--app NAME] [-h]
#
# Steps: read /v1/feedback/stats (T0) -> POST /v1/route -> POST /v1/feedback
# confirm -> stats must be T0+1 (T1) -> restart the backend -> poll /readyz
# until 200 -> stats (T2) must be >= T1 (== T1 when there is no other traffic).
#
# Targets:
#   compose  docker compose -f infra-eval/docker-compose.yml restart backend;
#            SQLite lives on the sqlite_data named volume.
#   modal    stop every running container of --app with `modal container stop <id>
#            --yes` so the next request cold-starts a fresh container against the
#            same feedback Volume. Feedback writes are committed to the Volume by
#            the app's after-write hook (immediate for feedback), so a stopped
#            container must not lose them. Never uses `modal app stop`, which
#            undeploys the app.
#   manual   print instructions and wait for Enter (e.g. letting Modal scale to
#            zero, or restarting a local server process yourself).
#
# Environment:
#   PYTHON           Python interpreter (default: python3, then python)
#   MODAL_BIN        Modal CLI executable for --target modal (default: modal)
#   RESTART_TIMEOUT  Seconds to wait for /readyz after restart (default: 300)
#
# Exit codes: 0 PASS, 1 FAIL, 2 usage error.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

TARGET=""
BASE_URL=""
APP="intentfit"
MODAL_BIN="${MODAL_BIN:-modal}"
RESTART_TIMEOUT="${RESTART_TIMEOUT:-300}"

usage() {
  cat <<'EOF'
Usage: restart_persistence.sh --target compose|modal|manual --base-url URL [--app NAME] [-h]

Prove that feedback survives a backend restart: write a prediction, confirm it,
check that /v1/feedback/stats total_feedback increments, restart the backend,
wait for /readyz, and verify total_feedback did not go backwards.

Options:
  --target compose|modal|manual  How to restart the backend (required)
  --base-url URL                 Backend base URL, e.g. http://localhost:3000 (required)
  --app NAME                     Modal app name for --target modal (default: intentfit)
  -h, --help                     Show this help and exit

Targets:
  compose  docker compose -f infra-eval/docker-compose.yml restart backend
           (SQLite is stored on the sqlite_data named volume).
  modal    stop all running containers of --app with `modal container stop <id> --yes`;
           the next request cold-starts a new container on the same feedback Volume.
           Feedback writes are committed to the Volume by the app's after-write hook
           (immediate for feedback), so a stopped container must not lose them.
           Never uses `modal app stop`, which undeploys the app.
  manual   print instructions and wait for Enter (e.g. letting Modal scale to zero).

Environment:
  PYTHON           Python interpreter (default: python3, then python)
  MODAL_BIN        Modal CLI executable for --target modal (default: modal)
  RESTART_TIMEOUT  Seconds to wait for /readyz after restart (default: 300)

Exit codes: 0 PASS, 1 FAIL, 2 usage error.
EOF
}

usage_error() {
  echo "restart_persistence: error: $*" >&2
  usage >&2
  exit 2
}

fail() {
  echo "restart_persistence: FAIL: $*" >&2
  exit 1
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --target)
      [ "$#" -ge 2 ] || usage_error "missing value for --target"
      TARGET="$2"
      shift 2
      ;;
    --target=*)
      TARGET="${1#*=}"
      shift
      ;;
    --base-url)
      [ "$#" -ge 2 ] || usage_error "missing value for --base-url"
      BASE_URL="$2"
      shift 2
      ;;
    --base-url=*)
      BASE_URL="${1#*=}"
      shift
      ;;
    --app)
      [ "$#" -ge 2 ] || usage_error "missing value for --app"
      APP="$2"
      shift 2
      ;;
    --app=*)
      APP="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      usage_error "unknown argument: $1"
      ;;
  esac
done

case "$TARGET" in
  compose|modal|manual) ;;
  "") usage_error "--target is required" ;;
  *) usage_error "--target must be compose, modal, or manual (got '$TARGET')" ;;
esac
[ -n "$BASE_URL" ] || usage_error "--base-url is required"
BASE_URL="${BASE_URL%/}"
[ -n "$APP" ] || usage_error "--app must not be empty"
case "$RESTART_TIMEOUT" in
  ''|*[!0-9]*) usage_error "RESTART_TIMEOUT must be a whole number of seconds" ;;
esac

if [ -z "${PYTHON:-}" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
  elif command -v python >/dev/null 2>&1; then
    PYTHON="python"
  else
    fail "no python3/python found; set PYTHON to a Python 3 interpreter"
  fi
fi

TMP_DIR="$(mktemp -d)"
cleanup() {
  if [ -n "${TMP_DIR:-}" ] && [ -d "$TMP_DIR" ]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

RID_EPOCH="$(date +%s)"
RID_SEQ=0
REQUEST_ID="restart-${RID_EPOCH}-0"

new_request_id() {
  RID_SEQ=$((RID_SEQ + 1))
  REQUEST_ID="restart-${RID_EPOCH}-${RID_SEQ}"
}

HTTP_STATUS=""
HTTP_BODY=""

curl_error() {
  if [ -s "$TMP_DIR/curl.err" ]; then
    tr '\n' ' ' < "$TMP_DIR/curl.err"
  else
    printf 'curl failed'
  fi
}

# api_request METHOD PATH [JSON_BODY]: sets HTTP_STATUS and HTTP_BODY.
api_request() {
  local method="$1"
  local path="$2"
  local data="${3:-}"
  local out="$TMP_DIR/response.json"
  local err="$TMP_DIR/curl.err"
  local args=()
  new_request_id
  rm -f "$out" "$err"
  args=(-sS --max-time 30 -o "$out" -w '%{http_code}' -X "$method"
        -H "X-Request-ID: $REQUEST_ID")
  if [ -n "$data" ]; then
    args+=(-H 'Content-Type: application/json' --data-binary "$data")
  fi
  if ! HTTP_STATUS="$(curl "${args[@]}" "$BASE_URL$path" 2>"$err")"; then
    HTTP_BODY=""
    return 1
  fi
  HTTP_BODY="$(cat "$out" 2>/dev/null || true)"
  return 0
}

# json_field JSON DOTTED_KEY
json_field() {
  printf '%s' "$1" | "$PYTHON" -c '
import json
import sys

data = json.load(sys.stdin)
for key in sys.argv[1].split("."):
    data = data[key]
print(data)
' "$2"
}

fetch_stats_total() {
  local label="$1"
  local total
  if ! api_request GET /v1/feedback/stats; then
    fail "GET /v1/feedback/stats failed at $label: $(curl_error)"
  fi
  if [ "$HTTP_STATUS" != "200" ]; then
    fail "GET /v1/feedback/stats returned HTTP $HTTP_STATUS at $label"
  fi
  if ! total="$(json_field "$HTTP_BODY" total_feedback)"; then
    fail "could not parse total_feedback from /v1/feedback/stats at $label"
  fi
  case "$total" in
    ''|*[!0-9]*) fail "unexpected total_feedback '$total' at $label" ;;
  esac
  printf '%s' "$total"
}

restart_modal() {
  local ids=""
  local id=""
  local stopped=0
  local list_json=""

  if ! command -v "$MODAL_BIN" >/dev/null 2>&1; then
    fail "modal CLI not found: MODAL_BIN=$MODAL_BIN"
  fi
  if ! list_json="$("$MODAL_BIN" container list --json 2>"$TMP_DIR/modal.err")"; then
    fail "modal container list failed: $(tr '\n' ' ' < "$TMP_DIR/modal.err" 2>/dev/null || true)"
  fi
  if ! ids="$(printf '%s' "$list_json" | "$PYTHON" -c '
import json
import sys

app = sys.argv[1]
try:
    items = json.load(sys.stdin)
except ValueError as exc:
    sys.exit(f"invalid JSON: {exc}")
if not isinstance(items, list):
    sys.exit("expected a JSON array from modal container list --json")
for item in items:
    if isinstance(item, dict) and item.get("app_name") == app and item.get("container_id"):
        print(item["container_id"])
' "$APP")"; then
    fail "could not parse 'modal container list --json' output"
  fi
  if [ -z "$ids" ]; then
    echo "restart: no running containers for Modal app '$APP' (already stopped or scaled to zero)"
    return 0
  fi
  # Feedback writes were already committed to the Volume by the app's after-write
  # hook (immediate for feedback), so stopping these containers keeps the rows.
  while IFS= read -r id; do
    [ -n "$id" ] || continue
    echo "restart: stopping Modal container $id (app $APP)"
    if ! "$MODAL_BIN" container stop "$id" --yes >/dev/null; then
      fail "modal container stop $id failed"
    fi
    stopped=$((stopped + 1))
  done <<< "$ids"
  echo "restart: stopped $stopped container(s); the next request cold-starts a new one"
}

do_restart() {
  case "$TARGET" in
    compose)
      if ! command -v docker >/dev/null 2>&1; then
        fail "docker CLI not found; cannot restart the Compose backend"
      fi
      echo "restart: docker compose -f infra-eval/docker-compose.yml restart backend"
      if ! ( cd "$REPO_ROOT" && docker compose -f infra-eval/docker-compose.yml restart backend ); then
        fail "docker compose restart backend failed"
      fi
      ;;
    modal)
      restart_modal
      ;;
    manual)
      echo "Manual restart for $BASE_URL:"
      echo "  - Compose: docker compose -f infra-eval/docker-compose.yml restart backend"
      echo "  - Modal:   modal container stop <container-id> --yes   (never 'modal app stop')"
      echo "             or let the deployment scale to zero (min_containers=0)"
      echo "  - Keep the same SQLite database / feedback Volume across the restart."
      printf 'Press Enter once the backend restart is complete... '
      read -r _ || true
      echo
      ;;
  esac
}

wait_for_ready() {
  local start=""
  local now=""
  local code=""
  start="$(date +%s)"
  echo "restart: waiting up to ${RESTART_TIMEOUT}s for $BASE_URL/readyz"
  while :; do
    new_request_id
    code="$(curl -sS --max-time 5 -o /dev/null -w '%{http_code}' \
      -H "X-Request-ID: $REQUEST_ID" "$BASE_URL/readyz" 2>/dev/null || true)"
    if [ "$code" = "200" ]; then
      echo "restart: /readyz is ready"
      return 0
    fi
    now="$(date +%s)"
    if [ $((now - start)) -ge "$RESTART_TIMEOUT" ]; then
      fail "/readyz did not return 200 within ${RESTART_TIMEOUT}s (last status: ${code:-none})"
    fi
    sleep 2
  done
}

echo "restart_persistence: target=$TARGET base_url=$BASE_URL"

T0="$(fetch_stats_total T0)"
echo "stats: T0 total_feedback=$T0"

if ! api_request POST /v1/route '{"text":"my card was swallowed by an ATM"}'; then
  fail "POST /v1/route failed: $(curl_error)"
fi
if [ "$HTTP_STATUS" != "200" ]; then
  fail "POST /v1/route returned HTTP $HTTP_STATUS"
fi
if ! PREDICTION_REQUEST_ID="$(json_field "$HTTP_BODY" request_id)"; then
  fail "could not parse request_id from POST /v1/route"
fi
if [[ ! "$PREDICTION_REQUEST_ID" =~ ^req_[0-9a-f]{16}$ ]]; then
  fail "unexpected request_id from POST /v1/route: $PREDICTION_REQUEST_ID"
fi
echo "route: request_id=$PREDICTION_REQUEST_ID"

FEEDBACK_PAYLOAD="$(printf '{"request_id":"%s","feedback_type":"confirm"}' "$PREDICTION_REQUEST_ID")"
if ! api_request POST /v1/feedback "$FEEDBACK_PAYLOAD"; then
  fail "POST /v1/feedback failed: $(curl_error)"
fi
if [ "$HTTP_STATUS" != "200" ]; then
  fail "POST /v1/feedback returned HTTP $HTTP_STATUS (feedback storage must be sqlite and enabled)"
fi
if [ "$(json_field "$HTTP_BODY" persisted)" != "True" ]; then
  fail "POST /v1/feedback did not report persisted=true"
fi
echo "feedback: confirmed request_id=$PREDICTION_REQUEST_ID"

T1="$(fetch_stats_total T1)"
echo "stats: T1 total_feedback=$T1 (expected $((T0 + 1)))"
if [ "$T1" -ne $((T0 + 1)) ]; then
  fail "feedback did not increment total_feedback: T0=$T0 T1=$T1"
fi

do_restart
wait_for_ready

T2="$(fetch_stats_total T2)"
echo "stats: T2 total_feedback=$T2 (T1=$T1)"
if [ "$T2" -lt "$T1" ]; then
  fail "feedback was lost across restart: T0=$T0 T1=$T1 T2=$T2"
fi
if [ "$T2" -eq "$T1" ]; then
  echo "restart_persistence: PASS (target=$TARGET total_feedback T0=$T0 T1=$T1 T2=$T2 persisted across restart)"
else
  echo "restart_persistence: PASS (target=$TARGET total_feedback T0=$T0 T1=$T1 T2=$T2; T2 > T1 from concurrent traffic, nothing lost)"
fi
