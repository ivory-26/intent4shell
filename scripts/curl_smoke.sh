#!/bin/sh
# Quick curl smoke script for a running IntentFit backend (local or deployed).
# Usage: sh scripts/curl_smoke.sh [BASE_URL]
set -eu

BASE_URL="${1:-http://127.0.0.1:8000}"

echo "smoke: target=$BASE_URL"

echo "1) GET /healthz"
curl -sf "$BASE_URL/healthz" | grep -q '"contract_version":"1.1.0"'

echo "2) GET /readyz"
curl -sf "$BASE_URL/readyz" | grep -q '"status":"ready"'

echo "3) POST /v1/route"
curl -sf -X POST "$BASE_URL/v1/route" \
  -H "Content-Type: application/json" \
  -d '{"text":"My card was swallowed by the ATM"}' | grep -q '"review_recommendation"'

echo "4) POST /v1/compare"
curl -sf -X POST "$BASE_URL/v1/compare" \
  -H "Content-Type: application/json" \
  -d '{"text":"Where is my refund?"}' | grep -q '"delta_flags"'

echo "5) POST /v1/route/batch"
curl -sf -X POST "$BASE_URL/v1/route/batch" \
  -H "Content-Type: application/json" \
  -d '{"items":[{"id":"s1","text":"card not working"}]}' | grep -q '"summary"'

echo "6) GET /v1/policy"
curl -sf "$BASE_URL/v1/policy?model=tuned" | grep -q '"policy_overridden"'

echo "7) GET /v1/reports/__proto__ (expect 404)"
CODE="$(curl -s -o /dev/null -w '%{http_code}' "$BASE_URL/v1/reports/__proto__")"
test "$CODE" = "404"

echo "8) GET /metrics"
curl -sf "$BASE_URL/metrics" | grep -q 'intentfit_http_requests_total'

echo "smoke: OK"
