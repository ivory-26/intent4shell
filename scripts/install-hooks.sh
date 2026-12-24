#!/bin/sh
# Install the repository's versioned git hooks for every clone, human or agent.
# Works in Git Bash (Windows), macOS, and Linux. Safe to re-run.
set -eu

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

if [ ! -f .githooks/pre-commit ]; then
  echo "Missing .githooks/pre-commit in $ROOT" >&2
  exit 1
fi

git config core.hooksPath .githooks
chmod +x .githooks/pre-commit 2>/dev/null || true
chmod +x scripts/*.sh 2>/dev/null || true

echo "Hooks installed: core.hooksPath=$(git config --get core.hooksPath)"
echo "The bulk-commit guard is now active for commits from any tool or person."
echo "Bypass only deliberately: ALLOW_BULK_COMMIT=1 git commit ... -- and explain in the message."
