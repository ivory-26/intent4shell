#!/usr/bin/env bash
# Deterministic, no-secret checks for PR review. Writes checks.md with lines:
#   - <name>: PASS | FAIL (...) | NOT RUN (...) | SKIP (<reason>)
# FAIL and NOT RUN block the bot's READY gate; SKIP means the subsystem does
# not exist in this checkout yet. Use `--quick` only for local smoke tests.
set -uo pipefail

OUT="${1:-${RUNNER_TEMP:-/tmp}/pr-checks}"
mkdir -p "$OUT"
CHECKS="$OUT/checks.md"
: > "$CHECKS"
echo "## Automated checks" >> "$CHECKS"

FAILED=0

record() {
  local name="$1" status="$2"
  printf -- '- %s: %s\n' "$name" "$status" >> "$CHECKS"
  case "$status" in
    FAIL*|"NOT RUN"*) FAILED=1 ;;
  esac
}

skip() {
  printf -- '- %s: SKIP (%s)\n' "$1" "$2" >> "$CHECKS"
}

run() {
  local name="$1"
  shift
  local log="$OUT/check-${name}.log"
  if "$@" >"$log" 2>&1; then
    record "$name" "PASS"
    return 0
  else
    local code=$?
    record "$name" "FAIL (exit ${code})"
    {
      echo
      echo "<details><summary>${name} output (tail)</summary>"
      echo
      echo '```text'
      tail -60 "$log"
      echo '```'
      echo '</details>'
    } >> "$CHECKS"
    return 1
  fi
}

# --- 1. Repository hook and docs checks (always present) ---------------------
if [ -f .githooks/pre-commit ] && [ -f scripts/install-hooks.sh ]; then
  run hook-check bash -c '
    set -euo pipefail
    sh -n .githooks/pre-commit
    sh -n scripts/install-hooks.sh
    bash scripts/install-hooks.sh >/dev/null
    test "$(git config --get core.hooksPath)" = ".githooks"
  '
else
  record hook-check "FAIL (missing .githooks/pre-commit or scripts/install-hooks.sh)"
fi

if [ -f scripts/docs-check.sh ]; then
  run docs-check bash scripts/docs-check.sh
else
  record docs-check "FAIL (scripts/docs-check.sh missing)"
fi

if [ -f .github/scripts/extract-review.test.mjs ]; then
  run review-scripts node --test .github/scripts/extract-review.test.mjs
else
  record review-scripts "FAIL (.github/scripts/extract-review.test.mjs missing)"
fi

# --- 2. Contracts ------------------------------------------------------------
if [ -f scripts/check_contracts.py ]; then
  run contracts-check python scripts/check_contracts.py
elif [ -f contracts/openapi.yaml ] || [ -d contracts/schemas ]; then
  record contracts-check "NOT RUN (contracts exist but scripts/check_contracts.py is missing)"
else
  skip contracts-check "contracts not authored yet"
fi

# --- 3. Backend tests --------------------------------------------------------
if [ -d backend/tests ]; then
  backend_install_ok=1
  if [ -f backend/requirements.prod.txt ]; then
    run backend-install python -m pip install --quiet -r backend/requirements.prod.txt || backend_install_ok=0
  fi
  if [ -f backend/requirements.dev.txt ]; then
    run backend-dev-install python -m pip install --quiet -r backend/requirements.dev.txt || backend_install_ok=0
  fi
  if [ "$backend_install_ok" = "1" ]; then
    run backend-tests python -m pytest backend/tests -q || true
  else
    record backend-tests "NOT RUN (dependency install failed)"
  fi
elif [ -d backend ]; then
  record backend-tests "NOT RUN (backend/ exists but backend/tests/ is missing)"
else
  skip backend-tests "backend not present yet"
fi

# --- 4. ML tests -------------------------------------------------------------
if [ -d ml/tests ]; then
  ml_install_ok=1
  if [ -f ml/requirements-test.txt ]; then
    run ml-test-install python -m pip install --quiet -r ml/requirements-test.txt || ml_install_ok=0
  fi
  if [ "$ml_install_ok" = "1" ]; then
    run ml-tests python -m pytest ml/tests -q || true
  else
    record ml-tests "NOT RUN (test dependency install failed)"
  fi
elif [ -d ml ]; then
  record ml-tests "NOT RUN (ml/ exists but ml/tests/ is missing)"
else
  skip ml-tests "ML lane not present yet"
fi

# --- 5. Frontend checks ------------------------------------------------------
if [ -f frontend/package.json ]; then
  (
    set -uo pipefail
    cd frontend || exit 1
    frontend_install_ok=1
    if [ -f package-lock.json ]; then
      run frontend-install npm ci --no-audit --no-fund || frontend_install_ok=0
    else
      run frontend-install npm install --no-audit --no-fund || frontend_install_ok=0
    fi
    if [ "$frontend_install_ok" = "0" ]; then
      record frontend-typecheck "NOT RUN (install failed)"
      record frontend-build "NOT RUN (install failed)"
      record frontend-tests "NOT RUN (install failed)"
    else
      has_script() { node -e "const p=require('./package.json'); process.exit(p.scripts && p.scripts['$1'] ? 0 : 1)"; }
      if has_script typecheck; then run frontend-typecheck npm run typecheck || true; else record frontend-typecheck "NOT RUN (no typecheck script)"; fi
      if has_script build; then run frontend-build npm run build || true; else record frontend-build "NOT RUN (no build script)"; fi
      if has_script test; then run frontend-tests env CI=true npm test || true; else record frontend-tests "NOT RUN (no test script)"; fi
    fi
    exit "$FAILED"
  )
  # Subshell records its own named lines; only propagate the aggregate outcome.
  if [ $? -ne 0 ]; then FAILED=1; fi
elif [ -d frontend ]; then
  record frontend-typecheck "NOT RUN (frontend/ exists but package.json is missing)"
  record frontend-build "NOT RUN (frontend/ exists but package.json is missing)"
  record frontend-tests "NOT RUN (frontend/ exists but package.json is missing)"
else
  skip frontend-checks "frontend not present yet"
fi

cat "$CHECKS"
if [ "$FAILED" -ne 0 ]; then
  echo "::error::One or more automated checks failed or could not run."
  exit 1
fi
exit 0
