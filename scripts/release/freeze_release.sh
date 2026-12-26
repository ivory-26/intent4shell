#!/usr/bin/env bash
# Precheck, tag, and publish the frozen release (Issue #25).
#
# Usage: freeze_release.sh [--commit SHA] [--tag TAG] [--assets-dir DIR]
#                          [--repo OWNER/REPO] [--skip-ci-check] [--execute]
#
# Without --execute this is a dry run: prechecks run (read-only git/gh queries;
# the default commit resolution fetches origin/main) and the tag + release steps
# are printed without creating anything.
#
# Environment:
#   GH              gh CLI (default: gh)
#   GIT             git CLI (default: git)
#   PYTHON          Python interpreter (default: python3, falling back to python)
#   FREEZE_CONFIRM  Set to the tag name to skip the interactive --execute prompt.
#
# Exit codes: 0 ok, 1 precheck/step failure, 2 usage error.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERIFY_ARTIFACTS="$SCRIPT_DIR/../../infra-eval/deploy/verify_artifacts.py"

GH="${GH:-gh}"
GIT="${GIT:-git}"
TAG="v1.0-freeze"
REPO="ivory-26/intent4shell"
ASSETS_DIR="tmp/release"
COMMIT_OPT=""
SKIP_CI_CHECK=0
EXECUTE=0
REQUIRED_CHECKS="contracts backend ml-unit frontend"
TMP_DIR=""

usage() {
  cat <<'EOF'
Usage: freeze_release.sh [--commit SHA] [--tag TAG] [--assets-dir DIR]
                         [--repo OWNER/REPO] [--skip-ci-check] [--execute]

Runs the release prechecks and prints (default) or executes (--execute) the steps
that tag the frozen commit and publish the GitHub Release (assets artifacts.tar.gz
and MANIFEST.sha256, title <tag>-artifacts).

  --commit SHA      Commit to tag (default: origin/main after `git fetch origin main --tags`).
  --tag TAG         Release tag (default: v1.0-freeze).
  --assets-dir DIR  Directory with artifacts.tar.gz and MANIFEST.sha256 (default: tmp/release).
  --repo REPO       GitHub owner/repo (default: ivory-26/intent4shell).
  --skip-ci-check   Do not require the required CI check-runs to be green.
  --execute         Create/push the annotated tag and create/publish the release.
                    Requires typing the tag name unless FREEZE_CONFIRM=<tag> is set.

Environment: GH, GIT, PYTHON, FREEZE_CONFIRM.
EOF
}

usage_error() {
  echo "freeze_release: FAIL: $*" >&2
  echo "Try: freeze_release.sh --help" >&2
  exit 2
}

fail_check() {
  echo "freeze_release: FAIL $1: $2" >&2
  exit 1
}

pass() {
  echo "freeze_release: PASS $*"
}

cleanup() {
  local rc=$?
  trap - EXIT
  if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
    rm -rf "$TMP_DIR"
  fi
  exit "$rc"
}
trap cleanup EXIT

while [ "$#" -gt 0 ]; do
  case "$1" in
    --commit)
      [ "$#" -ge 2 ] || usage_error "--commit requires a value"
      [ -n "$2" ] || usage_error "--commit must not be empty"
      COMMIT_OPT="$2"
      shift 2
      ;;
    --tag)
      [ "$#" -ge 2 ] || usage_error "--tag requires a value"
      [ -n "$2" ] || usage_error "--tag must not be empty"
      TAG="$2"
      shift 2
      ;;
    --assets-dir)
      [ "$#" -ge 2 ] || usage_error "--assets-dir requires a value"
      [ -n "$2" ] || usage_error "--assets-dir must not be empty"
      ASSETS_DIR="$2"
      shift 2
      ;;
    --repo)
      [ "$#" -ge 2 ] || usage_error "--repo requires a value"
      [ -n "$2" ] || usage_error "--repo must not be empty"
      REPO="$2"
      shift 2
      ;;
    --skip-ci-check)
      SKIP_CI_CHECK=1
      shift
      ;;
    --execute)
      EXECUTE=1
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

TITLE="${TAG}-artifacts"
case "$ASSETS_DIR" in
  /*|[A-Za-z]:[\\/]*) ;;
  *) ASSETS_DIR="$(pwd)/${ASSETS_DIR}" ;;
esac

# Git Bash / MSYS: GNU tar misreads "C:/..." as a remote host; use "/c/..." instead.
msys_path() {
  local p="$1"
  case "$(uname -s 2>/dev/null || true)" in
    MINGW*|MSYS*|CYGWIN*)
      if command -v cygpath >/dev/null 2>&1; then
        cygpath -u "$p" 2>/dev/null || printf '%s\n' "$p"
        return 0
      fi
      ;;
  esac
  printf '%s\n' "$p"
}

if ! command -v tar >/dev/null 2>&1; then
  echo "freeze_release: FAIL: required command not found: tar" >&2
  exit 1
fi
if [ -n "${PYTHON:-}" ]; then
  PYTHON_BIN="$PYTHON"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "freeze_release: FAIL: PYTHON is not executable: ${PYTHON}" >&2
    exit 1
  fi
else
  PYTHON_BIN="python3"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
  fi
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "freeze_release: FAIL: python interpreter not found (set PYTHON)" >&2
    exit 1
  fi
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/intentfit-freeze.XXXXXX")"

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

# 1. Working tree clean.
if ! STATUS="$("$GIT" status --porcelain 2>&1)"; then
  fail_check "working-tree" "git status failed: ${STATUS}"
fi
if [ -n "$STATUS" ]; then
  fail_check "working-tree" "working tree is dirty; commit or discard changes first"
fi
pass "working tree clean"

# 2. Commit is an ancestor of (or equal to) origin/main.
if ! FETCH_OUT="$("$GIT" fetch origin main --tags 2>&1)"; then
  fail_check "fetch" "git fetch origin main --tags failed: ${FETCH_OUT}"
fi
MAIN_SHA="$("$GIT" rev-parse --verify --quiet "refs/remotes/origin/main^{commit}" 2>/dev/null || true)"
[ -n "$MAIN_SHA" ] || fail_check "origin-main" "refs/remotes/origin/main not found after fetch"
if [ -n "$COMMIT_OPT" ]; then
  COMMIT="$("$GIT" rev-parse --verify --quiet "${COMMIT_OPT}^{commit}" 2>/dev/null || true)"
  [ -n "$COMMIT" ] || fail_check "commit" "commit not found: ${COMMIT_OPT}"
else
  COMMIT="$MAIN_SHA"
fi
if ! "$GIT" merge-base --is-ancestor "$COMMIT" "$MAIN_SHA" 2>/dev/null; then
  fail_check "commit" "${COMMIT} is not on origin/main (${MAIN_SHA})"
fi
pass "commit ${COMMIT} is on origin/main"

# 3. Tag absent, or already present as an annotated tag at the commit.
LOCAL_TAG_SHA="$("$GIT" rev-parse --verify --quiet "refs/tags/${TAG}" 2>/dev/null || true)"
if ! REMOTE_TAGS="$("$GIT" ls-remote --tags origin "refs/tags/${TAG}" "refs/tags/${TAG}^{}" 2>&1)"; then
  fail_check "tag" "git ls-remote failed: ${REMOTE_TAGS}"
fi
REMOTE_TAG_SHA=""
REMOTE_PEELED=""
while read -r sha ref; do
  case "${ref:-}" in
    "refs/tags/${TAG}") REMOTE_TAG_SHA="${sha:-}" ;;
    "refs/tags/${TAG}^{}") REMOTE_PEELED="${sha:-}" ;;
  esac
done <<< "$REMOTE_TAGS"
NEED_TAG=1
NEED_PUSH=1
if [ -n "$REMOTE_TAG_SHA" ] || [ -n "$LOCAL_TAG_SHA" ]; then
  if [ -n "$REMOTE_TAG_SHA" ]; then
    [ -n "$REMOTE_PEELED" ] || fail_check "tag" "remote tag ${TAG} is lightweight; an annotated tag is required"
    [ "$REMOTE_PEELED" = "$COMMIT" ] || fail_check "tag" "remote tag ${TAG} points at ${REMOTE_PEELED}, not ${COMMIT}"
  fi
  if [ -n "$LOCAL_TAG_SHA" ]; then
    LOCAL_TYPE="$("$GIT" cat-file -t "$LOCAL_TAG_SHA" 2>/dev/null || true)"
    [ "$LOCAL_TYPE" = "tag" ] || fail_check "tag" "local tag ${TAG} is lightweight; an annotated tag is required"
    LOCAL_COMMIT="$("$GIT" rev-parse --verify --quiet "${LOCAL_TAG_SHA}^{commit}" 2>/dev/null || true)"
    [ "$LOCAL_COMMIT" = "$COMMIT" ] || fail_check "tag" "local tag ${TAG} points at ${LOCAL_COMMIT}, not ${COMMIT}"
  fi
  NEED_TAG=0
  if [ -n "$REMOTE_TAG_SHA" ]; then
    NEED_PUSH=0
    pass "tag ${TAG} already-tagged (annotated at ${COMMIT}); skipping tag creation and push"
  else
    pass "tag ${TAG} exists locally (annotated at ${COMMIT}); skipping tag creation, will push"
  fi
else
  pass "tag ${TAG} absent locally and remotely (will create annotated tag)"
fi

# 4. CI green for the commit (unless --skip-ci-check).
if [ "$SKIP_CI_CHECK" -eq 1 ]; then
  echo "freeze_release: SKIP CI check (--skip-ci-check)"
else
  if ! "$GH" api "repos/${REPO}/commits/${COMMIT}/check-runs" > "$TMP_DIR/check-runs.json" 2> "$TMP_DIR/gh.err"; then
    fail_check "ci" "gh api check-runs failed: $(tr '\n' ' ' < "$TMP_DIR/gh.err")"
  fi
  if ! CI_PROBLEM="$("$PYTHON_BIN" - "$TMP_DIR/check-runs.json" "$REQUIRED_CHECKS" <<'PY'
import json
import sys

required = sys.argv[2].split()
try:
    payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
except Exception as exc:  # noqa: BLE001
    print(f"invalid check-runs JSON: {exc}")
    raise SystemExit(1)
latest = {}
for run in payload.get("check_runs") or []:
    name = run.get("name")
    if name in required and (name not in latest or run.get("id", 0) >= latest[name].get("id", 0)):
        latest[name] = run
problems = []
for name in required:
    run = latest.get(name)
    if run is None:
        problems.append(f"{name}=missing")
    elif run.get("conclusion") != "success" or run.get("status", "completed") != "completed":
        problems.append(f"{name}={run.get('conclusion') or run.get('status')}")
if problems:
    print("; ".join(problems))
    raise SystemExit(1)
PY
)"; then
    fail_check "ci" "required check-runs not green: ${CI_PROBLEM}"
  fi
  pass "CI green (${REQUIRED_CHECKS})"
fi

# 5. Assets dir holds artifacts.tar.gz + MANIFEST.sha256, matching and layout-valid.
ASSETS_TGZ="${ASSETS_DIR}/artifacts.tar.gz"
ASSETS_MANIFEST="${ASSETS_DIR}/MANIFEST.sha256"
[ -f "$ASSETS_TGZ" ] || fail_check "assets" "missing ${ASSETS_TGZ} (run infra-eval/deploy/package_artifacts.sh)"
[ -f "$ASSETS_MANIFEST" ] || fail_check "assets" "missing ${ASSETS_MANIFEST} (run infra-eval/deploy/package_artifacts.sh)"
EXTRACT_DIR="$TMP_DIR/extracted"
mkdir -p "$EXTRACT_DIR"
if ! TAR_ERR="$(tar -xzf "$(msys_path "$ASSETS_TGZ")" -C "$(msys_path "$EXTRACT_DIR")" --no-same-owner --no-same-permissions 2>&1)"; then
  fail_check "assets" "cannot extract artifacts.tar.gz: ${TAR_ERR}"
fi
[ -f "$EXTRACT_DIR/MANIFEST.sha256" ] || fail_check "assets" "artifacts.tar.gz has no MANIFEST.sha256 member"
if ! "$PYTHON_BIN" - "$EXTRACT_DIR/MANIFEST.sha256" "$ASSETS_MANIFEST" <<'PY'
import sys
from pathlib import Path

archived, standalone = Path(sys.argv[1]), Path(sys.argv[2])
if archived.is_symlink() or standalone.is_symlink() or archived.read_bytes() != standalone.read_bytes():
    raise SystemExit(1)
PY
then
  fail_check "assets" "MANIFEST.sha256 inside artifacts.tar.gz differs from the standalone file"
fi
if ! VERIFY_OUT="$("$PYTHON_BIN" "$VERIFY_ARTIFACTS" --root "$EXTRACT_DIR" --layout --strict 2>&1)"; then
  fail_check "assets" "verify_artifacts failed: ${VERIFY_OUT}"
fi
pass "assets verified (artifacts.tar.gz + MANIFEST.sha256; ${VERIFY_OUT})"

# 6. Existing release state (draft vs none/published), read-only.
RELEASE_STATE="none"
if "$GH" release view "$TAG" --repo "$REPO" --json isDraft > "$TMP_DIR/release.json" 2>/dev/null; then
  RELEASE_STATE="$("$PYTHON_BIN" - "$TMP_DIR/release.json" <<'PY'
import json
import sys

try:
    data = json.loads(open(sys.argv[1], encoding="utf-8").read())
except Exception:  # noqa: BLE001
    raise SystemExit(1)
print("draft" if data.get("isDraft") is True else "published")
PY
)" || fail_check "release" "cannot parse gh release view output for ${TAG}"
fi
case "$RELEASE_STATE" in
  none) pass "release state: no existing release for ${TAG} (will create and publish)" ;;
  draft) pass "release state: draft release ${TAG} exists (will upload assets and publish)" ;;
  *) pass "release state: release ${TAG} already exists (will upload assets with --clobber and keep it published)" ;;
esac

TGZ_SHA="$(sha256_file "$ASSETS_TGZ")"
MANIFEST_SHA="$(sha256_file "$ASSETS_MANIFEST")"
NOTES_FILE="$TMP_DIR/release-notes.md"
cat > "$NOTES_FILE" <<EOF
# ${TITLE}

Frozen IntentFit artifacts for commit \`${COMMIT}\` (tag \`${TAG}\`).

- \`artifacts.tar.gz\` sha256: \`${TGZ_SHA}\`
- \`MANIFEST.sha256\` sha256: \`${MANIFEST_SHA}\`

Fetch and verify:

    ARTIFACTS_TAG=${TAG} infra-eval/deploy/fetch_artifacts.sh
EOF

TAG_MESSAGE="IntentFit ${TAG}: frozen release artifacts for ${COMMIT}"

print_step() {
  local out="" arg first="$1"
  shift
  # Show the canonical tool name even when GH/GIT point at an override (tests, wrappers).
  case "$first" in
    "$GH") out="gh " ;;
    "$GIT") out="git " ;;
    *) out="$(printf '%q ' "$first")" ;;
  esac
  for arg in "$@"; do
    out+="$(printf '%q ' "$arg")"
  done
  echo "  ${out% }"
}

run() {
  if [ "$EXECUTE" -eq 0 ]; then
    print_step "$@"
    return 0
  fi
  echo "freeze_release: RUN $*"
  if ! "$@"; then
    echo "freeze_release: FAIL step failed: $*" >&2
    exit 1
  fi
}

if [ "$EXECUTE" -eq 0 ]; then
  echo "freeze_release: DRY RUN — no changes made; re-run with --execute to apply"
  echo "freeze_release: release notes (${NOTES_FILE}):"
  sed 's/^/    /' "$NOTES_FILE"
else
  if [ -n "${FREEZE_CONFIRM:-}" ]; then
    if [ "$FREEZE_CONFIRM" != "$TAG" ]; then
      echo "freeze_release: FAIL confirmation: FREEZE_CONFIRM does not match tag ${TAG}" >&2
      exit 1
    fi
  else
    printf "freeze_release: type the tag name '%s' to confirm: " "$TAG"
    ANSWER=""
    if ! IFS= read -r ANSWER; then
      echo "freeze_release: FAIL confirmation: no input; aborting" >&2
      exit 1
    fi
    ANSWER="${ANSWER%$'\r'}"
    if [ "$ANSWER" != "$TAG" ]; then
      echo "freeze_release: FAIL confirmation: expected '${TAG}', got '${ANSWER}'; aborting" >&2
      exit 1
    fi
  fi
  echo "freeze_release: executing steps"
fi

if [ "$NEED_TAG" -eq 1 ]; then
  run "$GIT" tag -a "$TAG" "$COMMIT" -m "$TAG_MESSAGE"
fi
if [ "$NEED_PUSH" -eq 1 ]; then
  run "$GIT" push origin "refs/tags/${TAG}"
fi
if [ "$RELEASE_STATE" = "none" ]; then
  run "$GH" release create "$TAG" "$ASSETS_TGZ" "$ASSETS_MANIFEST" --repo "$REPO" --verify-tag --title "$TITLE" --notes-file "$NOTES_FILE"
else
  run "$GH" release upload "$TAG" "$ASSETS_TGZ" "$ASSETS_MANIFEST" --repo "$REPO" --clobber
  run "$GH" release edit "$TAG" --repo "$REPO" --draft=false --title "$TITLE"
fi

if [ "$EXECUTE" -eq 1 ]; then
  echo "freeze_release: OK ${TAG} published from ${COMMIT}; verify with scripts/release/verify_release.sh"
else
  echo "freeze_release: OK dry run complete; nothing changed"
fi
