#!/usr/bin/env bash
# Package verified artifacts into the release tarball (Issue #20 helper for #25).
# Executable bit is tracked via `git update-index --chmod=+x`.
#
# Usage: package_artifacts.sh [--out DIR]
#   --out DIR  Output directory (default: ${OUT:-tmp/release}, relative to repo root).
#
# Environment:
#   ARTIFACTS_DIR  Artifact root to package (default: <repo>/artifacts).
#   OUT            Default output directory when --out is not given (default: tmp/release).
#   ARTIFACTS_TAG  Tag printed in the manual gh commands (default: v1.0-freeze).
#   ARTIFACTS_REPO GitHub owner/repo printed in the manual gh commands
#                  (default: ivory-26/intent4shell).
#   PYTHON         Python interpreter (default: python3, falling back to python).
#
# Verifies the artifact root with verify_artifacts.py --layout --strict, then writes
# <out>/artifacts.tar.gz (sorted members relative to the artifacts root, includes
# MANIFEST.sha256, GNU tar owners normalized to 0/0 when supported) and copies
# MANIFEST.sha256 next to it. It prints the `gh release` commands to run manually and
# never calls gh or publishes anything. dist/ must never be committed.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

OUT_DIR="${OUT:-tmp/release}"
ARTIFACTS_ROOT="${ARTIFACTS_DIR:-$REPO_ROOT/artifacts}"
TMP_DIR=""
TMP_OUT=""
MANIFEST_TMP=""

usage() {
  cat <<'EOF'
Usage: package_artifacts.sh [--out DIR]

Verifies the artifacts tree, writes <out>/artifacts.tar.gz and <out>/MANIFEST.sha256,
and prints the manual `gh release` commands for publishing (issue #25).

  --out DIR  Output directory (default: ${OUT:-tmp/release}, relative to repo root).

Environment: ARTIFACTS_DIR, OUT, ARTIFACTS_TAG, ARTIFACTS_REPO, PYTHON.
EOF
}

usage_error() {
  echo "package_artifacts: FAIL: $*" >&2
  echo "Try: package_artifacts.sh --help" >&2
  exit 2
}

cleanup() {
  local rc=$?
  trap - EXIT
  if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
    rm -rf "$TMP_DIR"
  fi
  if [ -n "$TMP_OUT" ] && [ -e "$TMP_OUT" ]; then
    rm -f "$TMP_OUT"
  fi
  if [ -n "$MANIFEST_TMP" ] && [ -e "$MANIFEST_TMP" ]; then
    rm -f "$MANIFEST_TMP"
  fi
  exit "$rc"
}
trap cleanup EXIT

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out)
      [ "$#" -ge 2 ] || usage_error "--out requires a value"
      [ -n "$2" ] || usage_error "--out must not be empty"
      OUT_DIR="$2"
      shift 2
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

case "$OUT_DIR" in
  /*|[A-Za-z]:[\\/]*) ;;
  *) OUT_DIR="${REPO_ROOT}/${OUT_DIR}" ;;
esac
case "$ARTIFACTS_ROOT" in
  /*|[A-Za-z]:[\\/]*) ;;
  *) ARTIFACTS_ROOT="${REPO_ROOT}/${ARTIFACTS_ROOT}" ;;
esac

# Git Bash / MSYS: GNU tar misreads "C:/..." as a remote host; use "/c/..." instead.
normalize_path() {
  local p="$1" drive rest
  case "$(uname -s 2>/dev/null || true)" in
    MINGW*|MSYS*|CYGWIN*)
      case "$p" in
        [A-Za-z]:[\\/]*)
          drive="$(printf '%s' "${p:0:1}" | tr '[:upper:]' '[:lower:]')"
          rest="${p:2}"
          rest="${rest//\\//}"
          p="/${drive}${rest}"
          ;;
      esac
      ;;
  esac
  printf '%s\n' "$p"
}
OUT_DIR="$(normalize_path "$OUT_DIR")"
ARTIFACTS_ROOT="$(normalize_path "$ARTIFACTS_ROOT")"

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "package_artifacts: FAIL: required command not found: $1" >&2
    exit 1
  fi
}
need_cmd tar

if [ -n "${PYTHON:-}" ]; then
  PYTHON_BIN="$PYTHON"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "package_artifacts: FAIL: PYTHON is not executable: ${PYTHON}" >&2
    exit 1
  fi
else
  PYTHON_BIN="python3"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
  fi
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "package_artifacts: FAIL: python interpreter not found (set PYTHON)" >&2
    exit 1
  fi
fi

if ! "$PYTHON_BIN" "$SCRIPT_DIR/verify_artifacts.py" --root "$ARTIFACTS_ROOT" --layout --strict; then
  echo "package_artifacts: FAIL: artifacts did not verify; refusing to package" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/intentfit-package.XXXXXX")"
LIST_FILE="$TMP_DIR/members.txt"

"$PYTHON_BIN" - "$ARTIFACTS_ROOT/MANIFEST.sha256" "$LIST_FILE" <<'PY'
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
out = Path(sys.argv[2])
members = ["MANIFEST.sha256"]
for line in manifest.read_text(encoding="utf-8").splitlines():
    if line.strip():
        members.append(line.split("  ", 1)[1])
out.write_bytes(("\n".join(sorted(set(members))) + "\n").encode("utf-8"))
PY

TAR_VERSION="$(tar --version 2>/dev/null || true)"
TAR_OPTS=""
case "$TAR_VERSION" in
  *"GNU tar"*)
    TAR_OPTS="--owner=0 --group=0 --numeric-owner"
    ;;
esac

mkdir -p "$OUT_DIR"
TMP_OUT="$(mktemp "$OUT_DIR/.artifacts.tar.gz.XXXXXX")"

# Member order comes from the sorted list file; owners/group are normalized on GNU tar.
# shellcheck disable=SC2086
if ! tar -czf "$TMP_OUT" $TAR_OPTS -C "$ARTIFACTS_ROOT" --files-from "$LIST_FILE"; then
  echo "package_artifacts: FAIL: tar failed while writing ${OUT_DIR}/artifacts.tar.gz" >&2
  exit 1
fi
mv "$TMP_OUT" "${OUT_DIR}/artifacts.tar.gz"
TMP_OUT=""

MANIFEST_TMP="$(mktemp "$OUT_DIR/.MANIFEST.sha256.XXXXXX")"
cp "$ARTIFACTS_ROOT/MANIFEST.sha256" "$MANIFEST_TMP"
mv "$MANIFEST_TMP" "${OUT_DIR}/MANIFEST.sha256"
MANIFEST_TMP=""

MEMBER_COUNT="$(wc -l < "$LIST_FILE" | tr -d '[:space:]')"

TAG="${ARTIFACTS_TAG:-v1.0-freeze}"
REPO="${ARTIFACTS_REPO:-ivory-26/intent4shell}"

echo "package_artifacts: OK ${OUT_DIR}/artifacts.tar.gz (${MEMBER_COUNT} archive members incl. MANIFEST.sha256)"
echo "package_artifacts: OK ${OUT_DIR}/MANIFEST.sha256"
cat <<EOF
Next step (manual, issue #25; never commit dist/):
  gh release create --repo ${REPO} ${TAG} "${OUT_DIR}/artifacts.tar.gz" "${OUT_DIR}/MANIFEST.sha256" --title "${TAG}-artifacts"
  # or, if the release already exists:
  gh release upload --repo ${REPO} ${TAG} "${OUT_DIR}/artifacts.tar.gz" "${OUT_DIR}/MANIFEST.sha256" --clobber
  # fetch_artifacts.sh defaults: ARTIFACTS_TAG=${TAG} ARTIFACTS_ASSET=artifacts.tar.gz
EOF
