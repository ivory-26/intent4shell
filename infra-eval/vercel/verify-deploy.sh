#!/usr/bin/env bash
# verify-deploy.sh — post-deploy checks for the IntentFit Vercel frontend: headers/
# CSP, SPA rewrite, asset caching, JSON contracts, optional live API-origin wiring
# (CSP meta tag + baked bundle), and JS/HTML scans for ribbons and secret patterns.
# Exit: 0 all checks passed, 1 any FAIL, 2 bad CLI usage; needs bash 4.4+ and curl.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash infra-eval/vercel/verify-deploy.sh --url <base-url> [options]

  --url <base-url>  Deployed origin, e.g. https://<project>.vercel.app
  --api-base <url>  Expected API base URL (e.g. https://<workspace>--<app>.modal.run);
                    its origin (scheme+host[:port], path stripped) must appear in
                    the CSP connect-src and, with --expect-live, in the JS bundle
  --dist <path>     Scan a local built dist/ for ribbons/secrets instead of
                    downloading index.html + JS assets from the deployment
  --expect-live     Require the CSP meta tag, reject the mock-mode ribbon strings,
                    and require the API origin in the JS bundle (use with --api-base)
  -h, --help        Show this help

Each check prints PASS|FAIL <name>; a summary is printed at the end. Checks:
home.* headers/CSP/cache, deeplink.* (/triage), asset.* (hashed assets, immutable
cache, nosniff), assets.missing.* (404 not SPA), contracts.* (label_map.json JSON
+ no-cache), index-meta-csp.* (injected CSP meta), bundle.* (mock ribbons, secret
patterns, API origin baked in). Secret patterns: PEM private keys, Modal ak-/as-,
sk-, GitHub ghp_/github_pat_, AWS AKIA, Slack xox?-, ADMIN_TOKEN, MODAL_TOKEN,
VERCEL_TOKEN, TEXT_HASH_SALT. JSON validation uses node (preferred) or python3.
EOF
}

PASS_COUNT=0; FAIL_COUNT=0; SKIP_COUNT=0; WARN_COUNT=0
pass() { PASS_COUNT=$((PASS_COUNT + 1)); printf 'PASS %s\n' "$1"; }
fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1)); printf 'FAIL %s\n' "$1"; shift || true
  local line
  for line in "$@"; do if [ -n "$line" ]; then printf '  %s\n' "$line"; fi; done
}
skip() { SKIP_COUNT=$((SKIP_COUNT + 1)); printf 'SKIP %s\n' "$1"; }
warn() { WARN_COUNT=$((WARN_COUNT + 1)); printf 'WARN %s\n' "$1"; }

lower() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }

http_head() { # $1=url $2=headers file; prints HTTP status (000 on failure)
  local code; : > "$2"
  code="$(curl -sS -I --max-time 20 -D "$2" -o /dev/null -w '%{http_code}' "$1" 2>/dev/null)" || true
  printf '%s' "${code:-000}"
}

http_get() { # $1=url $2=headers file $3=body file; prints HTTP status (000 on failure)
  local code; : > "$2"; : > "$3"
  code="$(curl -sS --max-time 30 -D "$2" -o "$3" -w '%{http_code}' "$1" 2>/dev/null)" || true
  printf '%s' "${code:-000}"
}

hdr_value() { # $1=headers file $2=header name (case-insensitive); last value, trimmed
  local line
  line="$(grep -i "^$2:" "$1" 2>/dev/null | tail -n 1)" || true
  printf '%s' "${line#*:}" | tr -d '\r' | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//'
}

check_eq() { if [ "$2" = "$3" ]; then pass "$1"; else fail "$1" "$4 (got: ${2:-<empty>})"; fi; }
check_nonempty() { if [ -n "$2" ]; then pass "$1"; else fail "$1" "$3"; fi; }
check_match() { if grep -Eqi -- "$3" <<< "$2"; then pass "$1"; else fail "$1" "$4 (got: ${2:-<empty>})"; fi; }
# NB: grep -Fqi aborts on MSYS/Git Bash; lowercase both sides and use plain -Fq.
check_not_contains() { # PASS only when value is present and literal is absent
  if [ -z "$2" ]; then fail "$1" "$4 (value missing)"
  elif grep -Fq -- "$(lower "$3")" <<< "$(lower "$2")"; then fail "$1" "$4"
  else pass "$1"; fi
}
check_header_eq() { # $1=name $2=header $3=headers file $4=expected (case-insensitive)
  local actual; actual="$(hdr_value "$3" "$2")"
  if [ "$(lower "$actual")" = "$(lower "$4")" ]; then pass "$1"; else fail "$1" "expected $2: $4 (got: ${actual:-<missing>})"; fi
}
check_header_present() { # $1=name $2=header $3=headers file
  local actual; actual="$(hdr_value "$3" "$2")"
  if [ -n "$actual" ]; then pass "$1"; else fail "$1" "missing $2 header"; fi
}

csp_directive() { # $1=csp value $2=directive name; prints directive value (may be empty)
  tr ';' '\n' <<< "$1" | awk -v want="$(lower "$2")" '
    { sub(/^[ \t]+/, ""); n = split($0, p, /[ \t]+/);
      if (!f && n > 0 && tolower(p[1]) == want) { f = 1; o = ""; for (i = 2; i <= n; i++) o = o (i > 2 ? " " : "") p[i] } }
    END { if (f) print o }'
}

has_token() { # $1=space-separated list $2=token (case-insensitive); succeeds if present
  local -a tokens=(); local item want; want="$(lower "$2")"
  read -r -a tokens <<< "$1" || true
  for item in "${tokens[@]}"; do if [ "$(lower "$item")" = "$want" ]; then return 0; fi; done
  return 1
}

json_valid() {
  if command -v node >/dev/null 2>&1; then
    node -e 'JSON.parse(require("fs").readFileSync(process.argv[1], "utf8"))' "$1" >/dev/null 2>&1
  elif command -v python3 >/dev/null 2>&1; then
    python3 -I -c 'import json,sys; json.load(open(sys.argv[1], encoding="utf-8"))' "$1" >/dev/null 2>&1
  else
    return 2
  fi
}

scan_pattern() { # $1=check name $2=ERE; scans SCAN_FILES, prints up to 10 truncated hits
  local name="$1" pat="$2" file hit; local -a details=()
  if [ "${#SCAN_FILES[@]}" -eq 0 ]; then fail "$name" "no JS/HTML files were available to scan"; return; fi
  for file in "${SCAN_FILES[@]}"; do
    while IFS= read -r hit; do
      if [ -n "$hit" ] && [ "${#details[@]}" -lt 10 ]; then details+=("${file}:${hit}"); fi
    done < <(grep -nEoI -- "$pat" "$file" 2>/dev/null | awk 'NR <= 5' | cut -c1-200 || true)
    if [ "${#details[@]}" -ge 10 ]; then break; fi
  done
  if [ "${#details[@]}" -gt 0 ]; then fail "$name" "${details[@]}"; else pass "$name"; fi
}

# ------------------------------------------------------------------ CLI arguments
BASE_URL=""; API_BASE=""; API_ORIGIN=""; DIST_DIR=""; EXPECT_LIVE=0
need_value() { if [ "$2" -lt 2 ]; then echo "error: $1 needs a value" >&2; exit 2; fi; }
while [ "$#" -gt 0 ]; do
  case "$1" in
    --url) need_value "$1" "$#"; BASE_URL="$2"; shift 2 ;;
    --url=*) BASE_URL="${1#*=}"; shift ;;
    --api-base) need_value "$1" "$#"; API_BASE="$2"; shift 2 ;;
    --api-base=*) API_BASE="${1#*=}"; shift ;;
    --dist) need_value "$1" "$#"; DIST_DIR="$2"; shift 2 ;;
    --dist=*) DIST_DIR="${1#*=}"; shift ;;
    --expect-live) EXPECT_LIVE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[ -n "$BASE_URL" ] || { echo "error: --url is required" >&2; usage >&2; exit 2; }
grep -Eq '^https?://[^/?#]+' <<< "$BASE_URL" || { echo "error: --url must be an http:// or https:// origin" >&2; exit 2; }
BASE_URL="$(printf '%s' "$BASE_URL" | sed -E 's#/+$##')"
if [ -n "$API_BASE" ]; then
  grep -Eq '^https?://[^/?#]+' <<< "$API_BASE" || { echo "error: --api-base must start with http:// or https://" >&2; exit 2; }
  API_ORIGIN="$(printf '%s' "$API_BASE" | sed -E 's#^([A-Za-z][A-Za-z0-9+.-]*://[^/?#]+).*#\1#')"
fi
if [ -n "$DIST_DIR" ] && [ ! -d "$DIST_DIR" ]; then echo "error: --dist directory not found: $DIST_DIR" >&2; exit 2; fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/intentfit-verify.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

# ------------------------------------------------------------------ (a) home page
HOME_HDR="$TMP_DIR/home.headers"
HOME_CODE="$(http_head "${BASE_URL}/" "$HOME_HDR")"
check_eq "home.status" "$HOME_CODE" "200" "expected HTTP 200 from HEAD /"
check_match "home.content-type" "$(hdr_value "$HOME_HDR" "Content-Type")" '^text/html' "expected text/html"
for spec in "x-content-type-options|X-Content-Type-Options|nosniff" \
            "x-frame-options|X-Frame-Options|DENY" \
            "referrer-policy|Referrer-Policy|strict-origin-when-cross-origin" \
            "cross-origin-opener-policy|Cross-Origin-Opener-Policy|same-origin"; do
  IFS='|' read -r label header expected <<< "$spec"
  check_header_eq "home.$label" "$header" "$HOME_HDR" "$expected"
done
check_header_present "home.permissions-policy" "Permissions-Policy" "$HOME_HDR"
if grep -qi '^https://' <<< "$BASE_URL"; then
  check_header_present "home.strict-transport-security" "Strict-Transport-Security" "$HOME_HDR"
else
  warn "home.strict-transport-security skipped (non-https URL; required only for https deployments)"
fi
HOME_CSP="$(hdr_value "$HOME_HDR" "Content-Security-Policy")"
check_nonempty "home.csp.present" "$HOME_CSP" "missing Content-Security-Policy header"
check_match "home.csp.frame-ancestors" "$HOME_CSP" "(^|;)[[:space:]]*frame-ancestors[[:space:]][^;]*'none'" "CSP must include frame-ancestors 'none'"
check_match "home.csp.script-src" "$HOME_CSP" "(^|;)[[:space:]]*script-src[[:space:]][^;]*'self'" "CSP must include script-src 'self'"
check_not_contains "home.csp.no-unsafe-eval" "$HOME_CSP" "'unsafe-eval'" "CSP must not contain 'unsafe-eval'"
HOME_CONNECT="$(csp_directive "$HOME_CSP" "connect-src")"
CONNECT_OK=0
if has_token "$HOME_CONNECT" "https://*.modal.run"; then CONNECT_OK=1; fi
if [ -n "$API_ORIGIN" ] && has_token "$HOME_CONNECT" "$API_ORIGIN"; then CONNECT_OK=1; fi
if [ "$CONNECT_OK" -eq 1 ]; then
  pass "home.csp.connect-src"
else
  fail "home.csp.connect-src" "connect-src must include https://*.modal.run${API_ORIGIN:+ or $API_ORIGIN} (got: ${HOME_CONNECT:-<no connect-src directive>})"
fi
check_match "home.cache-control" "$(hdr_value "$HOME_HDR" "Cache-Control")" 'no-cache' "expected Cache-Control containing no-cache on /"

# ------------------------------------------------------------------ (b) SPA deep link
DEEP_HDR="$TMP_DIR/deeplink.headers"
DEEP_CODE="$(http_head "${BASE_URL}/triage" "$DEEP_HDR")"
check_eq "deeplink.status" "$DEEP_CODE" "200" "expected HTTP 200 from HEAD /triage"
check_match "deeplink.content-type" "$(hdr_value "$DEEP_HDR" "Content-Type")" '^text/html' "expected text/html from /triage"

# ------------------------------------------------------------------ index body + (c) assets
INDEX_HDR="$TMP_DIR/index-get.headers"
INDEX_BODY="$TMP_DIR/index.html"
INDEX_CODE="$(http_get "${BASE_URL}/" "$INDEX_HDR" "$INDEX_BODY")"
if [ "$INDEX_CODE" = "200" ] && [ -s "$INDEX_BODY" ]; then pass "index.fetch"
else fail "index.fetch" "GET / returned HTTP $INDEX_CODE (expected 200 with a non-empty body)"; fi

ASSETS=()
if [ -s "$INDEX_BODY" ]; then
  while IFS= read -r asset; do
    if [ -n "$asset" ]; then ASSETS+=("$asset"); fi
  done < <(grep -oE '(src|href)="/assets/[A-Za-z0-9._-]+\.(js|css)"' "$INDEX_BODY" | sed -E 's/^[a-z]+="//; s/"$//' | sort -u || true)
fi
if [ "${#ASSETS[@]}" -eq 0 ]; then fail "assets.discovered" "no /assets/*.js or *.css references found in index.html"
else pass "assets.discovered (${#ASSETS[@]} files)"; fi

for asset in "${ASSETS[@]}"; do
  ASSET_HDR="$TMP_DIR/asset.headers"
  ASSET_CODE="$(http_head "${BASE_URL}${asset}" "$ASSET_HDR")"
  check_eq "asset.status ${asset}" "$ASSET_CODE" "200" "expected HTTP 200 for ${asset}"
  check_match "asset.cache-control ${asset}" "$(hdr_value "$ASSET_HDR" "Cache-Control")" 'immutable' "expected Cache-Control immutable for ${asset}"
  check_header_eq "asset.x-content-type-options ${asset}" "X-Content-Type-Options" "$ASSET_HDR" "nosniff"
done

# ------------------------------------------------------------------ (d) missing asset -> 404
MISSING_HDR="$TMP_DIR/missing.headers"; MISSING_BODY="$TMP_DIR/missing.body"
MISSING_URL="${BASE_URL}/assets/does-not-exist-${RANDOM}${RANDOM}${RANDOM}.js"
MISSING_CODE="$(http_get "$MISSING_URL" "$MISSING_HDR" "$MISSING_BODY")"
check_eq "assets.missing.status" "$MISSING_CODE" "404" "expected HTTP 404 for $MISSING_URL"
if [ "$MISSING_CODE" != "404" ]; then
  fail "assets.missing.not-html-fallback" "expected HTTP 404 (not SPA fallback), got HTTP $MISSING_CODE"
elif grep -q 'id="root"' "$MISSING_BODY" 2>/dev/null; then
  fail "assets.missing.not-html-fallback" "missing asset returned the SPA index.html"
else
  pass "assets.missing.not-html-fallback"
fi

# ------------------------------------------------------------------ (e) contracts JSON
CONTRACT_HDR="$TMP_DIR/contract.headers"; CONTRACT_BODY="$TMP_DIR/contract.json"
CONTRACT_CODE="$(http_get "${BASE_URL}/contracts/label_map.json" "$CONTRACT_HDR" "$CONTRACT_BODY")"
check_eq "contracts.status" "$CONTRACT_CODE" "200" "expected HTTP 200 for /contracts/label_map.json"
check_match "contracts.content-type" "$(hdr_value "$CONTRACT_HDR" "Content-Type")" '^application/json' "expected application/json"
if json_valid "$CONTRACT_BODY"; then pass "contracts.json-valid"; else fail "contracts.json-valid" "response body is not valid JSON"; fi
check_match "contracts.cache-control" "$(hdr_value "$CONTRACT_HDR" "Cache-Control")" 'no-cache' "expected Cache-Control containing no-cache"

# ------------------------------------------------------------------ (f) injected CSP meta tag
META_TAG=""; META_CONNECT=""
if [ -s "$INDEX_BODY" ]; then
  INDEX_FLAT="$(tr '\n' ' ' < "$INDEX_BODY")"
  META_TAG="$(grep -oiE "<meta[^>]*http-equiv=(\"Content-Security-Policy\"|'Content-Security-Policy'|Content-Security-Policy)[^>]*>" <<< "$INDEX_FLAT" | awk 'NR == 1')" || true
  if [ -n "$META_TAG" ]; then
    META_CONTENT="$(grep -oiE "content=(\"[^\"]*\"|'[^']*')" <<< "$META_TAG" | awk 'NR == 1' | sed -E "s/^[^=]*=//; s/^[\"']//; s/[\"']\$//")" || true
    META_CONNECT="$(csp_directive "$META_CONTENT" "connect-src")"
  fi
fi
if [ -n "$API_BASE" ]; then
  if [ -n "$META_TAG" ] && [ -n "$META_CONNECT" ] && has_token "$META_CONNECT" "$API_ORIGIN"; then
    pass "index-meta-csp.api-origin"
  else
    detail="expected CSP <meta> connect-src to include exact API origin $API_ORIGIN"
    if [ -z "$META_TAG" ]; then detail="$detail (no CSP meta tag found in index.html)"
    else detail="$detail (got: ${META_CONNECT:-<none>})"; fi
    fail "index-meta-csp.api-origin" "$detail"
  fi
elif [ "$EXPECT_LIVE" -eq 1 ]; then
  if [ -n "$META_TAG" ] && grep -qE 'https://[^[:space:]]+' <<< "$META_CONNECT"; then pass "index-meta-csp.present"
  else fail "index-meta-csp.present" "--expect-live requires a CSP <meta> in index.html with an https API origin in connect-src"; fi
else
  skip "index-meta-csp (pass --api-base and/or --expect-live to require the injected CSP meta tag)"
fi

# ------------------------------------------------------------------ (g) bundle scan
SCAN_FILES=()
if [ -n "$DIST_DIR" ]; then
  while IFS= read -r f; do if [ -n "$f" ]; then SCAN_FILES+=("$f"); fi; done \
    < <(find "$DIST_DIR" -type f \( -name '*.js' -o -name '*.mjs' -o -name '*.cjs' -o -name '*.html' -o -name '*.htm' \) | sort)
  if [ "${#SCAN_FILES[@]}" -eq 0 ]; then fail "bundle.scan-files" "no JS/HTML files found under $DIST_DIR"
  else pass "bundle.scan-files (${#SCAN_FILES[@]} files from --dist)"; fi
else
  REMOTE_DIR="$TMP_DIR/remote"; mkdir -p "$REMOTE_DIR/assets"
  if [ -s "$INDEX_BODY" ]; then cp "$INDEX_BODY" "$REMOTE_DIR/index.html"; SCAN_FILES+=("$REMOTE_DIR/index.html"); fi
  for asset in "${ASSETS[@]}"; do
    case "$asset" in *.js) ;; *) continue ;; esac
    dest="$REMOTE_DIR/assets/$(basename "$asset")"
    if curl -sS --max-time 30 -f -o "$dest" "${BASE_URL}${asset}" 2>/dev/null; then SCAN_FILES+=("$dest")
    else fail "bundle.download ${asset}" "failed to download JS asset from ${BASE_URL}${asset}"; fi
  done
  if [ "${#SCAN_FILES[@]}" -eq 0 ]; then fail "bundle.scan-files" "nothing downloaded to scan (index.html and JS assets unavailable)"
  else pass "bundle.scan-files (${#SCAN_FILES[@]} files downloaded)"; fi
fi

if [ "$EXPECT_LIVE" -eq 1 ]; then
  scan_pattern "bundle.no-mock-ribbon" 'Mock mode \(illustrative data\)|Mock mode - illustrative data|Mock mode — illustrative data'
fi
scan_pattern "bundle.no-private-key" '-----BEGIN [A-Z ]*PRIVATE KEY'
scan_pattern "bundle.no-modal-token" '(^|[^A-Za-z0-9])(ak|as)-[A-Za-z0-9]{16,}'
scan_pattern "bundle.no-sk-key" '(^|[^A-Za-z0-9])sk-[A-Za-z0-9]{20,}'
scan_pattern "bundle.no-github-token" 'ghp_[A-Za-z0-9]{30,}|github_pat_'
scan_pattern "bundle.no-aws-key" 'AKIA[0-9A-Z]{16}'
scan_pattern "bundle.no-slack-token" 'xox[baprs]-'
scan_pattern "bundle.no-env-secret-names" 'ADMIN_TOKEN|MODAL_TOKEN|VERCEL_TOKEN|TEXT_HASH_SALT'

if [ "$EXPECT_LIVE" -eq 1 ] && [ -n "$API_BASE" ]; then
  BAKED=0
  for file in "${SCAN_FILES[@]}"; do
    case "$file" in
      *.js|*.mjs|*.cjs) if grep -Fq -- "$API_ORIGIN" "$file" 2>/dev/null; then BAKED=1; break; fi ;;
    esac
  done
  if [ "$BAKED" -eq 1 ]; then pass "bundle.api-origin-baked"
  else fail "bundle.api-origin-baked" "expected $API_ORIGIN in a JS bundle file (VITE_API_BASE_URL baked in?)"; fi
fi

printf '\nSummary: %d PASS, %d FAIL, %d SKIP, %d WARN\n' "$PASS_COUNT" "$FAIL_COUNT" "$SKIP_COUNT" "$WARN_COUNT"
if [ "$FAIL_COUNT" -gt 0 ]; then printf 'RESULT: FAIL\n'; exit 1; fi
printf 'RESULT: PASS\n'
