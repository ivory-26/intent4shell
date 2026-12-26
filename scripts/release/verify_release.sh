#!/usr/bin/env bash
# Post-publish verification for the frozen GitHub Release (Issue #25). Read-only.
#
# Usage: verify_release.sh [--tag TAG] [--repo OWNER/REPO] [--expect-commit SHA]
#
# Checks the remote annotated tag, that its peeled commit is on origin/main (and
# matches --expect-commit when given), the published release title/assets, then
# freshly downloads and verifies the assets with fetch_artifacts.sh.
#
# Environment:
#   GH                  gh CLI (default: gh)
#   GIT                 git CLI (default: git)
#   PYTHON              Python interpreter (default: python3, falling back to python)
#   ARTIFACTS_BASE_URL  Passed through to fetch_artifacts.sh (e.g. file://... in tests).
#
# Exit codes: 0 ok, 1 verification failure, 2 usage error.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
FETCH_SCRIPT="$REPO_ROOT/infra-eval/deploy/fetch_artifacts.sh"

GH="${GH:-gh}"
GIT="${GIT:-git}"
TAG="v1.0-freeze"
REPO="ivory-26/intent4shell"
EXPECT_COMMIT=""
TMP_DIR=""
KEPT_DIR=""

usage() {
  cat <<'EOF'
Usage: verify_release.sh [--tag TAG] [--repo OWNER/REPO] [--expect-commit SHA]

Verifies a published frozen release and prints SHA-256 hashes of both assets for the
release checklist. Read-only; prints PASS/FAIL lines and a final VERIFY_RELEASE line.

  --tag TAG            Release tag (default: v1.0-freeze).
  --repo REPO          GitHub owner/repo (default: ivory-26/intent4shell).
  --expect-commit SHA  Fail unless the peeled tag commit equals this commit.

Environment: GH, GIT, PYTHON, ARTIFACTS_BASE_URL.
EOF
}

usage_error() {
  echo "verify_release: FAIL: $*" >&2
  echo "Try: verify_release.sh --help" >&2
  exit 2
}

fail_check() {
  echo "verify_release: FAIL $1: $2" >&2
  echo "VERIFY_RELEASE: FAIL"
  exit 1
}

pass() {
  echo "verify_release: PASS $*"
}

cleanup() {
  local rc=$?
  trap - EXIT
  if [ -n "$KEPT_DIR" ] && [ -d "$KEPT_DIR" ]; then
    rm -rf "$KEPT_DIR"
  fi
  if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
    rm -rf "$TMP_DIR"
  fi
  exit "$rc"
}
trap cleanup EXIT

while [ "$#" -gt 0 ]; do
  case "$1" in
    --tag)
      [ "$#" -ge 2 ] || usage_error "--tag requires a value"
      [ -n "$2" ] || usage_error "--tag must not be empty"
      TAG="$2"
      shift 2
      ;;
    --repo)
      [ "$#" -ge 2 ] || usage_error "--repo requires a value"
      [ -n "$2" ] || usage_error "--repo must not be empty"
      REPO="$2"
      shift 2
      ;;
    --expect-commit)
      [ "$#" -ge 2 ] || usage_error "--expect-commit requires a value"
      [ -n "$2" ] || usage_error "--expect-commit must not be empty"
      EXPECT_COMMIT="$2"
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

TITLE="${TAG}-artifacts"

if [ -n "${PYTHON:-}" ]; then
  PYTHON_BIN="$PYTHON"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "verify_release: FAIL: PYTHON is not executable: ${PYTHON}" >&2
    exit 1
  fi
else
  PYTHON_BIN="python3"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
  fi
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "verify_release: FAIL: python interpreter not found (set PYTHON)" >&2
    exit 1
  fi
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/intentfit-verify.XXXXXX")"

sha256_file() {
  "$PYTHON_BIN" - "$1" <<'PY'
import hashlib
import sys

digest = hashlib.sha256()
with open(sys.argv[1], "rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
print(digest.hexdigest())
PY
}

# 1. Remote tag exists and is annotated.
if ! TAGS="$("$GIT" ls-remote origin "refs/tags/${TAG}" "refs/tags/${TAG}^{}" 2>&1)"; then
  fail_check "tag" "git ls-remote origin failed: ${TAGS}"
fi
TAG_OBJ=""
PEELED=""
while read -r sha ref; do
  case "${ref:-}" in
    "refs/tags/${TAG}") TAG_OBJ="${sha:-}" ;;
    "refs/tags/${TAG}^{}") PEELED="${sha:-}" ;;
  esac
done <<< "$TAGS"
[ -n "$TAG_OBJ" ] || fail_check "tag" "remote tag ${TAG} not found on origin"
[ -n "$PEELED" ] || fail_check "tag" "remote tag ${TAG} is lightweight; an annotated tag is required"
pass "remote tag ${TAG} is annotated (commit ${PEELED})"

# 2. Peeled commit is on origin/main and matches --expect-commit when given.
if ! MAIN_OUT="$("$GIT" ls-remote origin refs/heads/main 2>&1)"; then
  fail_check "main" "git ls-remote origin refs/heads/main failed: ${MAIN_OUT}"
fi
MAIN_SHA="${MAIN_OUT%%[[:space:]]*}"
[ -n "$MAIN_SHA" ] || fail_check "main" "origin/main not found on origin"
# ls-remote does not download objects; fetch them into a private namespace (no local tag or branch is changed).
if ! FETCH_ERR="$("$GIT" fetch --quiet --no-tags origin "+refs/heads/main:refs/intentfit-verify/main" "+refs/tags/${TAG}:refs/intentfit-verify/tag" 2>&1)"; then
  "$GIT" update-ref -d refs/intentfit-verify/main >/dev/null 2>&1 || true
  "$GIT" update-ref -d refs/intentfit-verify/tag >/dev/null 2>&1 || true
  fail_check "main" "git fetch of origin main and ${TAG} failed: ${FETCH_ERR}"
fi
"$GIT" update-ref -d refs/intentfit-verify/main >/dev/null 2>&1 || true
"$GIT" update-ref -d refs/intentfit-verify/tag >/dev/null 2>&1 || true
if ! "$GIT" merge-base --is-ancestor "$PEELED" "$MAIN_SHA" 2>/dev/null; then
  fail_check "main" "tag commit ${PEELED} is not on origin/main (${MAIN_SHA})"
fi
pass "tag commit ${PEELED} is on origin/main"
if [ -n "$EXPECT_COMMIT" ]; then
  EXPECT_FULL="$("$GIT" rev-parse --verify --quiet "${EXPECT_COMMIT}^{commit}" 2>/dev/null || true)"
  [ -n "$EXPECT_FULL" ] || EXPECT_FULL="$(printf '%s' "$EXPECT_COMMIT" | tr '[:upper:]' '[:lower:]')"
  [ "$EXPECT_FULL" = "$PEELED" ] || fail_check "expect-commit" "tag commit is ${PEELED}, expected ${EXPECT_COMMIT}"
  pass "tag commit matches --expect-commit ${EXPECT_FULL}"
fi

# 3. Release is published (not draft) with the expected title and both assets.
if ! "$GH" release view "$TAG" --repo "$REPO" --json isDraft,title,assets > "$TMP_DIR/release.json" 2> "$TMP_DIR/gh.err"; then
  fail_check "release" "gh release view failed: $(tr '\n' ' ' < "$TMP_DIR/gh.err")"
fi
if ! RELEASE_PROBLEM="$("$PYTHON_BIN" - "$TMP_DIR/release.json" "$TITLE" <<'PY'
import json
import sys

try:
    data = json.loads(open(sys.argv[1], encoding="utf-8").read())
except Exception as exc:  # noqa: BLE001
    print(f"invalid release JSON: {exc}")
    raise SystemExit(1)
title = sys.argv[2]
problems = []
if data.get("isDraft") is not False:
    problems.append("release is still a draft" if data.get("isDraft") is True else "isDraft is not false")
if data.get("title") != title:
    problems.append(f"title {data.get('title')!r} != {title!r}")
names = {a.get("name") for a in (data.get("assets") or []) if isinstance(a, dict)}
for asset in ("artifacts.tar.gz", "MANIFEST.sha256"):
    if asset not in names:
        problems.append(f"missing asset {asset}")
if problems:
    print("; ".join(problems))
    raise SystemExit(1)
PY
)"; then
  fail_check "release" "${RELEASE_PROBLEM}"
fi
pass "release ${TAG} is published as '${TITLE}' with assets artifacts.tar.gz and MANIFEST.sha256"

# 4. Fresh download + SHA-256/layout verification through fetch_artifacts.sh.
DEST="$TMP_DIR/artifacts"
if ! ARTIFACTS_TAG="$TAG" ARTIFACTS_REPO="$REPO" bash "$FETCH_SCRIPT" --dest "$DEST" --keep-archive > "$TMP_DIR/fetch.log" 2>&1; then
  fail_check "fetch" "fetch_artifacts.sh failed: $(tail -n 3 "$TMP_DIR/fetch.log" | tr '\n' ' ')"
fi
KEPT_DIR="$(sed -n 's/^fetch_artifacts: kept downloaded files in //p' "$TMP_DIR/fetch.log" | tail -n 1)"
[ -n "$KEPT_DIR" ] || fail_check "fetch" "fetch_artifacts.sh did not report the kept download directory"
[ -f "$KEPT_DIR/artifacts.tar.gz" ] || fail_check "fetch" "missing downloaded artifacts.tar.gz"
[ -f "$KEPT_DIR/MANIFEST.sha256" ] || fail_check "fetch" "missing downloaded MANIFEST.sha256"
TGZ_SHA="$(sha256_file "$KEPT_DIR/artifacts.tar.gz")"
MANIFEST_SHA="$(sha256_file "$KEPT_DIR/MANIFEST.sha256")"
pass "fetch_artifacts.sh freshly downloaded and verified ${TAG} into a temp directory"
echo "verify_release: artifacts.tar.gz sha256=${TGZ_SHA}"
echo "verify_release: MANIFEST.sha256 sha256=${MANIFEST_SHA}"
echo "VERIFY_RELEASE: PASS"
