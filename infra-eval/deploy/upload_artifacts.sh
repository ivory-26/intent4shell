#!/usr/bin/env bash
# Upload the local artifacts bundle to the Modal Volume that the deployed app
# mounts read-only at /artifacts (Issue #20).
# Executable bit is tracked via `git update-index --chmod=+x`.
#
# Usage: upload_artifacts.sh [--force] [--dry-run] [--artifacts DIR]
#
# The volume ROOT holds models/, policy/, reports/ (optional configs/) and
# MANIFEST.sha256, so the container sees /artifacts/models/... when the volume
# is mounted at /artifacts. docs/RUNBOOK.md section 7 wrote `/artifacts` for
# that mount path; it is not a directory inside the volume.
#
# Real modal 1.7.1 CLI behaviour relied on here (modal/cli/volume.py):
#   - `volume put VOL LOCAL [REMOTE]`: if REMOTE ends with "/", modal appends
#     basename(LOCAL) to REMOTE; put_directory() then uploads the CONTENTS of
#     LOCAL under that path. `volume put VOL ./artifacts /` therefore lands at
#     /artifacts/... on the volume (seen by the container under
#     /artifacts/artifacts/...), not at the volume root. This script uploads
#     each top-level entry of --artifacts to its own name instead
#     (`volume put VOL <dir>/models models`) and MANIFEST.sha256 last.
#   - `volume put` without --force fails if any target already exists; --force
#     overwrites existing files but never deletes stale remote files.
#   - `volume get VOL REMOTE LOCAL` without --force fails if LOCAL exists.
#   - `volume ls VOL [PATH] --json` prints a JSON array of objects with keys
#     filename, type, created_modified, size; paths are relative to the volume
#     root (e.g. "models/baseline").
#   - `volume list --json` prints [{"name", "created_at", "created_by"}].
#   - `profile current` only prints the locally configured profile name; it
#     does not contact the API. The authenticated check is `volume list --json`.
#
# Remote paths are passed volume-root-relative (no leading "/") because Git
# Bash / MSYS on Windows rewrites arguments that start with "/" when launching
# native programs such as modal.exe ("/MANIFEST.sha256" would arrive as
# "C:/Program Files/Git/MANIFEST.sha256").
#
# Ordering and residual risks: every top-level entry is uploaded before
# MANIFEST.sha256 is written by its own final `volume put`, so an interrupted
# upload never leaves a new manifest next to a half-uploaded tree (the remote
# manifest stays absent or old and the next run is not "up to date").
# Residual risks: an interruption after some entries were written leaves mixed
# files on the volume (re-run with --force); rolling back to a previous
# manifest after such an interruption could look "up to date" without
# rewriting the mixed files; --force never deletes stale remote files
# (unexpected top-level entries are reported as warnings, stale files nested
# under expected directories are not detected); concurrent uploads are not
# coordinated.
#
# Environment:
#   ARTIFACTS_VOLUME  Modal Volume name (default: banking77-artifacts).
#   MODAL_BIN         Modal CLI executable (default: modal).
#   PYTHON            Python interpreter (default: python3, falling back to python).
#   VERIFY_ARTIFACTS  Verifier script (default: verify_artifacts.py next to
#                     this script; run with `--root DIR --layout --strict`).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

VOL="${ARTIFACTS_VOLUME:-banking77-artifacts}"
MODAL_BIN="${MODAL_BIN:-modal}"
ARTIFACTS_DIR="$REPO_ROOT/artifacts"
FORCE=0
DRY_RUN=0
TMP_DIR=""
LOCAL_TOP=()

usage() {
  cat <<'EOF'
Usage: upload_artifacts.sh [--force] [--dry-run] [--artifacts DIR]

Verifies the local artifacts bundle (Git LFS pointer scan, then
verify_artifacts.py --layout --strict), then uploads it to the Modal Volume
mounted read-only at /artifacts. The volume root receives models/, policy/,
reports/ (and configs/ if present) plus MANIFEST.sha256, written last.

  --force       Replace a volume whose MANIFEST.sha256 differs from the local
                one. Overwrites existing remote files; never deletes stale
                remote files (unexpected top-level entries are warned about).
  --dry-run     Run all local checks and print the modal commands that would
                run. Calls the Modal CLI only for `--version`: no auth check,
                no volume list/get/put/ls/create calls, no changes.
  --artifacts DIR
                Local artifact root (default: <repo>/artifacts).
  -h, --help    Show this message and exit.

Environment: ARTIFACTS_VOLUME (default banking77-artifacts), MODAL_BIN (default
modal), PYTHON, VERIFY_ARTIFACTS (default infra-eval/deploy/verify_artifacts.py).

Exit status: 0 on success or when the volume is already up to date; 1 on
failure; 2 on usage errors.
EOF
}

usage_error() {
  echo "upload_artifacts: FAIL: $*" >&2
  echo "Try: upload_artifacts.sh --help" >&2
  exit 2
}

fail() {
  echo "upload_artifacts: FAIL: $*" >&2
  exit 1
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
    --force)
      FORCE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --artifacts)
      [ "$#" -ge 2 ] || usage_error "--artifacts requires a value"
      [ -n "$2" ] || usage_error "--artifacts must not be empty"
      ARTIFACTS_DIR="$2"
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

if [ -n "${PYTHON:-}" ]; then
  PYTHON_BIN="$PYTHON"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    fail "PYTHON is not executable: ${PYTHON}"
  fi
else
  PYTHON_BIN="python3"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
  fi
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    fail "python interpreter not found (set PYTHON)"
  fi
fi

# Print KEY from each object of a JSON array on stdin, one value per line.
# Leading "/" is stripped from "filename" values (modal volume ls paths).
json_array_values() {
  local key="$1"
  "$PYTHON_BIN" -c '
import json
import sys

sys.stdout.reconfigure(newline="\n")  # no CRLF on Windows pipes
key = sys.argv[1]
try:
    data = json.load(sys.stdin)
except json.JSONDecodeError as exc:
    print(f"upload_artifacts: invalid JSON from modal CLI: {exc}", file=sys.stderr)
    raise SystemExit(2)
if not isinstance(data, list):
    print("upload_artifacts: unexpected JSON from modal CLI: expected a list", file=sys.stderr)
    raise SystemExit(2)
for row in data:
    if not isinstance(row, dict):
        continue
    value = row.get(key)
    if isinstance(value, str):
        print(value.lstrip("/") if key == "filename" else value)
' "$key"
}

list_contains() {
  local list="$1" wanted="$2"
  [ -n "$wanted" ] || return 1
  grep -Fxq -- "$wanted" <<< "$list"
}

# Reject Git LFS pointer files anywhere under the artifact root. Only files
# smaller than 1 KiB can be pointers; the check reads at most 1 KiB per file.
check_lfs_pointers() {
  "$PYTHON_BIN" - "$1" <<'PY'
import os
import sys
from pathlib import Path

PREFIX = b"version https://git-lfs.github.com/spec/v1"
root = Path(sys.argv[1])
bad: list[str] = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames.sort()
    for name in sorted(filenames):
        path = Path(dirpath) / name
        if path.is_symlink() or not path.is_file():
            continue
        try:
            if path.stat().st_size >= 1024:
                continue
            with path.open("rb") as handle:
                head = handle.read(1024)
        except OSError:
            continue
        first = head.split(b"\n", 1)[0].rstrip(b"\r")
        if first == PREFIX:
            bad.append(path.relative_to(root).as_posix())
for rel in bad:
    print(f"upload_artifacts: Git LFS pointer file rejected: {rel}", file=sys.stderr)
sys.exit(1 if bad else 0)
PY
}

quote_cmd() {
  local out="" arg
  for arg in "$@"; do
    out+="$(printf '%q' "$arg") "
  done
  printf '%s' "${out% }"
}

describe_put() {
  local local_path="$1" remote_path="$2"
  if [ "$FORCE" -eq 1 ]; then
    quote_cmd "$MODAL_BIN" volume put --force "$VOL" "$local_path" "$remote_path"
  else
    quote_cmd "$MODAL_BIN" volume put "$VOL" "$local_path" "$remote_path"
  fi
}

modal_put() {
  local local_path="$1" remote_path="$2"
  if [ "$FORCE" -eq 1 ]; then
    "$MODAL_BIN" volume put --force "$VOL" "$local_path" "$remote_path"
  else
    "$MODAL_BIN" volume put "$VOL" "$local_path" "$remote_path"
  fi
}

# 1. Modal CLI present (in --dry-run this is the only modal invocation).
if ! MODAL_VERSION="$("$MODAL_BIN" --version 2>&1)"; then
  fail "modal CLI not usable: '${MODAL_BIN} --version' failed (${MODAL_VERSION}); install modal or set MODAL_BIN"
fi

# 2. Local artifact checks, before any network call or mutation.
while [ "${#ARTIFACTS_DIR}" -gt 1 ] && [ "${ARTIFACTS_DIR%/}" != "$ARTIFACTS_DIR" ]; do
  ARTIFACTS_DIR="${ARTIFACTS_DIR%/}"
done
[ -d "$ARTIFACTS_DIR" ] || fail "artifacts directory not found: ${ARTIFACTS_DIR} (build artifacts first or pass --artifacts DIR)"
ARTIFACTS_DIR="$(cd "$ARTIFACTS_DIR" && pwd)"
LOCAL_MANIFEST="${ARTIFACTS_DIR}/MANIFEST.sha256"
[ -f "$LOCAL_MANIFEST" ] || fail "MANIFEST.sha256 not found in ${ARTIFACTS_DIR}"

echo "upload_artifacts: scanning ${ARTIFACTS_DIR} for Git LFS pointer files"
if ! check_lfs_pointers "$ARTIFACTS_DIR"; then
  fail "Git LFS pointer file(s) found in artifacts; refusing to upload (fetch the real artifacts first)"
fi

VERIFY_SCRIPT="${VERIFY_ARTIFACTS:-$SCRIPT_DIR/verify_artifacts.py}"
if [ ! -f "$VERIFY_SCRIPT" ]; then
  resolved="$(command -v -- "$VERIFY_SCRIPT" 2>/dev/null || true)"
  if [ -n "$resolved" ] && [ -f "$resolved" ]; then
    VERIFY_SCRIPT="$resolved"
  else
    fail "verifier script not found: ${VERIFY_SCRIPT} (set VERIFY_ARTIFACTS)"
  fi
fi
run_verify() {
  case "$VERIFY_SCRIPT" in
    *.py) "$PYTHON_BIN" "$VERIFY_SCRIPT" "$@" ;;
    *) "$VERIFY_SCRIPT" "$@" ;;
  esac
}
echo "upload_artifacts: verifying local artifacts (layout, strict)"
if ! run_verify --root "$ARTIFACTS_DIR" --layout --strict; then
  fail "local artifacts failed verification; nothing uploaded"
fi

for entry in "$ARTIFACTS_DIR"/*; do
  [ -e "$entry" ] || continue
  name="${entry##*/}"
  if [ "$name" = "MANIFEST.sha256" ]; then
    continue
  fi
  LOCAL_TOP+=("$name")
done
[ "${#LOCAL_TOP[@]}" -gt 0 ] || fail "no top-level artifact entries found in ${ARTIFACTS_DIR}"

# 3. Dry run: print the plan without contacting the Modal API.
if [ "$DRY_RUN" -eq 1 ]; then
  echo "upload_artifacts: dry-run: artifacts verified: ${ARTIFACTS_DIR}"
  echo "upload_artifacts: dry-run: modal CLI: ${MODAL_VERSION}"
  echo "upload_artifacts: dry-run: modal is NOT contacted (only '--version' ran; no auth check, no reads, no writes)"
  echo "upload_artifacts: dry-run: commands that would run:"
  echo "  $(quote_cmd "$MODAL_BIN" profile current)"
  echo "  $(quote_cmd "$MODAL_BIN" volume list --json)"
  echo "  $(quote_cmd "$MODAL_BIN" volume create "$VOL")  # only if the volume does not exist"
  echo "  $(quote_cmd "$MODAL_BIN" volume get "$VOL" MANIFEST.sha256 "TMP/remote_MANIFEST.sha256")  # stop with 'up to date' if byte-identical; refuse if different without --force"
  for name in ${LOCAL_TOP[@]+"${LOCAL_TOP[@]}"}; do
    echo "  $(describe_put "${ARTIFACTS_DIR}/${name}" "$name")"
  done
  echo "  $(describe_put "$LOCAL_MANIFEST" "MANIFEST.sha256")  # always last"
  echo "  $(quote_cmd "$MODAL_BIN" volume ls "$VOL" --json)"
  echo "  $(quote_cmd "$MODAL_BIN" volume ls "$VOL" models --json)"
  echo "  $(quote_cmd "$MODAL_BIN" volume get "$VOL" MANIFEST.sha256 "TMP/after_MANIFEST.sha256")  # must match local"
  echo "upload_artifacts: dry-run: OK (no changes made)"
  exit 0
fi

# 4. Authentication: `profile current` is a local config check only; the real
# authenticated API check is the read-only `volume list --json` below.
if ! PROFILE="$("$MODAL_BIN" profile current 2>&1)"; then
  echo "upload_artifacts: FAIL: modal profile check failed: ${PROFILE}" >&2
  echo "upload_artifacts: hint: run 'modal setup' (or 'modal token new') to authenticate" >&2
  exit 1
fi
echo "upload_artifacts: modal profile: ${PROFILE}"

if ! VOLUMES_JSON="$("$MODAL_BIN" volume list --json)"; then
  echo "upload_artifacts: FAIL: not authenticated to Modal (or the Modal API is unreachable): 'modal volume list --json' failed" >&2
  echo "upload_artifacts: hint: run 'modal setup' (or 'modal token new') and retry" >&2
  exit 1
fi
VOLUME_NAMES="$(json_array_values name <<< "$VOLUMES_JSON")" || fail "could not parse 'modal volume list --json' output"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/intentfit-upload.XXXXXX")"

if list_contains "$VOLUME_NAMES" "$VOL"; then
  echo "upload_artifacts: volume '${VOL}' exists"
else
  echo "upload_artifacts: volume '${VOL}' not found; creating it"
  if ! "$MODAL_BIN" volume create "$VOL"; then
    fail "could not create Modal Volume '${VOL}'"
  fi
fi

# 5. Idempotency: compare the remote MANIFEST.sha256 with the local one.
REMOTE_MANIFEST="${TMP_DIR}/remote_MANIFEST.sha256"
# Output is silenced: a missing remote manifest is the normal new-volume case.
if "$MODAL_BIN" volume get "$VOL" "MANIFEST.sha256" "$REMOTE_MANIFEST" >/dev/null 2>&1 \
  && [ -f "$REMOTE_MANIFEST" ]; then
  if cmp -s "$REMOTE_MANIFEST" "$LOCAL_MANIFEST"; then
    echo "upload_artifacts: up to date (volume '${VOL}' MANIFEST.sha256 matches local)"
    exit 0
  fi
  if [ "$FORCE" -ne 1 ]; then
    fail "volume '${VOL}' already has a different MANIFEST.sha256; re-run with --force to replace it"
  fi
  echo "upload_artifacts: volume '${VOL}' has a different MANIFEST.sha256; replacing it (--force)"
else
  echo "upload_artifacts: no remote MANIFEST.sha256 in volume '${VOL}' (new volume or interrupted upload)"
fi

# 6. Upload every top-level entry, then the manifest LAST (see header).
for name in ${LOCAL_TOP[@]+"${LOCAL_TOP[@]}"}; do
  echo "upload_artifacts: uploading ${name}"
  if ! modal_put "${ARTIFACTS_DIR}/${name}" "$name"; then
    fail "upload of '${name}' failed (re-run with --force if files from an interrupted upload exist on the volume); remote MANIFEST.sha256 was not updated"
  fi
done
echo "upload_artifacts: uploading MANIFEST.sha256"
if ! modal_put "$LOCAL_MANIFEST" "MANIFEST.sha256"; then
  fail "upload of MANIFEST.sha256 failed"
fi

# 7. Post-upload layout assertions and manifest round-trip.
if ! ROOT_JSON="$("$MODAL_BIN" volume ls "$VOL" --json)"; then
  fail "could not list volume '${VOL}' after upload"
fi
ROOT_NAMES="$(json_array_values filename <<< "$ROOT_JSON")" || fail "could not parse 'modal volume ls' output"
for required in models policy reports MANIFEST.sha256; do
  if ! list_contains "$ROOT_NAMES" "$required"; then
    fail "layout check failed: volume '${VOL}' root is missing '${required}'"
  fi
done
for name in ${LOCAL_TOP[@]+"${LOCAL_TOP[@]}"}; do
  if ! list_contains "$ROOT_NAMES" "$name"; then
    fail "layout check failed: volume '${VOL}' root is missing '${name}'"
  fi
done

unexpected=""
while IFS= read -r remote_name; do
  [ -n "$remote_name" ] || continue
  case "$remote_name" in
    */*) continue ;;
  esac
  if [ "$remote_name" = "MANIFEST.sha256" ]; then
    continue
  fi
  found=0
  for local_name in ${LOCAL_TOP[@]+"${LOCAL_TOP[@]}"}; do
    if [ "$remote_name" = "$local_name" ]; then
      found=1
      break
    fi
  done
  if [ "$found" -eq 0 ]; then
    unexpected="${unexpected} ${remote_name}"
  fi
done <<< "$ROOT_NAMES"
if [ -n "$unexpected" ]; then
  echo "upload_artifacts: WARNING: volume '${VOL}' has top-level entries not in the local bundle:${unexpected}" >&2
  echo "upload_artifacts: WARNING: --force overwrites files but does not delete stale remote files; remove them with 'modal volume rm ${VOL} <path>'" >&2
fi

if ! MODELS_JSON="$("$MODAL_BIN" volume ls "$VOL" models --json)"; then
  fail "could not list path 'models' of volume '${VOL}' after upload"
fi
MODELS_NAMES="$(json_array_values filename <<< "$MODELS_JSON")" || fail "could not parse 'modal volume ls models' output"
for role in baseline tuned; do
  if ! list_contains "$MODELS_NAMES" "models/${role}" && ! list_contains "$MODELS_NAMES" "${role}"; then
    fail "layout check failed: volume '${VOL}' /models is missing '${role}'"
  fi
done

AFTER_MANIFEST="${TMP_DIR}/after_MANIFEST.sha256"
if ! "$MODAL_BIN" volume get "$VOL" "MANIFEST.sha256" "$AFTER_MANIFEST"; then
  fail "could not download MANIFEST.sha256 from volume '${VOL}' after upload"
fi
if [ ! -f "$AFTER_MANIFEST" ] || ! cmp -s "$AFTER_MANIFEST" "$LOCAL_MANIFEST"; then
  fail "MANIFEST.sha256 on volume '${VOL}' does not match the local MANIFEST.sha256 after upload"
fi

echo "upload_artifacts: OK uploaded to volume '${VOL}' (root: models/ policy/ reports/ MANIFEST.sha256)"
