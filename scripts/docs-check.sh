#!/usr/bin/env bash
# Validate that required docs exist and relative Markdown links resolve.
# No network access; safe to run in CI.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

required=(
  README.md
  LICENSE
  NOTICE.md
  GLOSSARY.md
  AGENTS.md
  docs/README.md
  docs/PROJECT_OVERVIEW.md
  docs/ARCHITECTURE.md
  docs/CONTRACTS.md
  docs/EVALUATION.md
  docs/MODEL_CARD.md
  docs/DECISIONS.md
  docs/LIMITATIONS_AND_FAILURES.md
  docs/RUNBOOK.md
  docs/CI.md
  docs/EVENT_DAY_DATA.md
  docs/SECURITY_PRIVACY.md
  docs/API_EXAMPLES.md
  docs/FAQ.md
  docs/DEMO_SCRIPT.md
  docs/SUBMISSION_CHECKLIST.md
  docs/ROADMAP.md
  docs/assets/README.md
)

missing=0
for f in "${required[@]}"; do
  if [ ! -f "$f" ]; then
    echo "MISSING: $f" >&2
    missing=1
  fi
done

if [ ! -d docs/adr ]; then
  echo "MISSING: docs/adr/" >&2
  missing=1
fi

# Check relative markdown links [text](path) or [text](path#anchor)
broken=0
checked=0
while IFS= read -r line; do
  file="${line%%:*}"
  rest="${line#*:}"
  # Extract targets between ]( and )
  while IFS= read -r target; do
    [ -z "$target" ] && continue
    case "$target" in
      http://*|https://*|mailto:*|'#'*) continue ;;
    esac
    path="${target%%#*}"
    [ -z "$path" ] && continue
    checked=$((checked + 1))
    dir="$(dirname "$file")"
    if [ ! -e "$dir/$path" ] && [ ! -e "$path" ]; then
      echo "BROKEN LINK in $file -> $target" >&2
      broken=1
    fi
  done < <(printf '%s\n' "$rest" | grep -oE '\]\([^)]+\)' | sed -E 's/^\]\(//; s/\)$//' || true)
done < <(grep -rnE '\]\([^)]+\)' --include='*.md' . \
  --exclude-dir=.git --exclude-dir=node_modules --exclude-dir=.venv --exclude-dir=dist || true)

if [ "$missing" -ne 0 ] || [ "$broken" -ne 0 ]; then
  echo "docs-check: FAILED" >&2
  exit 1
fi

echo "docs-check: ok (${#required[@]} required files, ${checked} relative links checked)"
