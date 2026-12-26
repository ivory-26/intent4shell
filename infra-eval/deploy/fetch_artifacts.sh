#!/usr/bin/env bash
# Fetch the frozen artifacts from the GitHub Release and verify SHA-256 (Issue #20).
# Executable bit is tracked via `git update-index --chmod=+x`.
#
# Usage: fetch_artifacts.sh [--force] [--dest DIR] [--keep-archive]
#   --force         Replace an existing differing --dest; old dest is moved to
#                   <dest>.bak.<UTC timestamp> (never deleted).
#   --dest DIR      Destination directory (default: <repo>/artifacts).
#   --keep-archive  Keep the downloaded archive and manifest in the temp dir
#                   (path is printed on exit).
#
# Environment:
#   ARTIFACTS_REPO      GitHub owner/repo (default: ivory-26/intent4shell).
#   ARTIFACTS_TAG       Release tag (default: v1.0-freeze).
#   ARTIFACTS_ASSET     Release tarball asset name (default: artifacts.tar.gz).
#   ARTIFACTS_BASE_URL  Base URL serving MANIFEST.sha256 and the asset; any curl URL
#                       including file:// (default: https://github.com/<repo>/releases/download/<tag>).
#   PYTHON              Python interpreter (default: python3, falling back to python).
#
# Release layout: MANIFEST.sha256 plus a gzip tar whose members are relative to the
# artifacts root (models/, policy/, reports/, optional configs/, MANIFEST.sha256).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

ARTIFACTS_REPO="${ARTIFACTS_REPO:-ivory-26/intent4shell}"
ARTIFACTS_TAG="${ARTIFACTS_TAG:-v1.0-freeze}"
ARTIFACTS_ASSET="${ARTIFACTS_ASSET:-artifacts.tar.gz}"
ARTIFACTS_BASE_URL="${ARTIFACTS_BASE_URL:-https://github.com/${ARTIFACTS_REPO}/releases/download/${ARTIFACTS_TAG}}"
ARTIFACTS_BASE_URL="${ARTIFACTS_BASE_URL%/}"

DEST="$REPO_ROOT/artifacts"
FORCE=0
KEEP_ARCHIVE=0
TMP_DIR=""
STAGING_DIR=""
BACKUP_PATH=""

usage() {
  cat <<'EOF'
Usage: fetch_artifacts.sh [--force] [--dest DIR] [--keep-archive]

Downloads MANIFEST.sha256 and the release tarball, verifies SHA-256 and layout,
then installs the artifacts into --dest (default: <repo>/artifacts).

  --force         Replace an existing differing --dest; the old dest is moved to
                  <dest>.bak.<UTC timestamp>.
  --dest DIR      Destination directory (default: <repo>/artifacts).
  --keep-archive  Keep the downloaded archive and manifest in the temp dir.

Environment: ARTIFACTS_REPO, ARTIFACTS_TAG, ARTIFACTS_ASSET, ARTIFACTS_BASE_URL, PYTHON.
EOF
}

usage_error() {
  echo "fetch_artifacts: FAIL: $*" >&2
  echo "Try: fetch_artifacts.sh --help" >&2
  exit 2
}

cleanup() {
  local rc=$?
  trap - EXIT
  if [ -n "$STAGING_DIR" ] && [ -e "$STAGING_DIR" ]; then
    rm -rf "$STAGING_DIR"
  fi
  if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
    if [ "$KEEP_ARCHIVE" -eq 1 ]; then
      echo "fetch_artifacts: kept downloaded files in ${TMP_DIR}"
    else
      rm -rf "$TMP_DIR"
    fi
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
    --keep-archive)
      KEEP_ARCHIVE=1
      shift
      ;;
    --dest)
      [ "$#" -ge 2 ] || usage_error "--dest requires a value"
      [ -n "$2" ] || usage_error "--dest must not be empty"
      DEST="$2"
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

case "$ARTIFACTS_ASSET" in
  ""|*/*|*\\*|.|..)
    usage_error "invalid ARTIFACTS_ASSET: ${ARTIFACTS_ASSET}"
    ;;
esac

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "fetch_artifacts: FAIL: required command not found: $1" >&2
    exit 1
  fi
}
need_cmd curl
need_cmd tar

if [ -n "${PYTHON:-}" ]; then
  PYTHON_BIN="$PYTHON"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "fetch_artifacts: FAIL: PYTHON is not executable: ${PYTHON}" >&2
    exit 1
  fi
else
  PYTHON_BIN="python3"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
  fi
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "fetch_artifacts: FAIL: python interpreter not found (set PYTHON)" >&2
    exit 1
  fi
fi

# Git Bash / MSYS: normalize "C:/..." to "/c/..." so tar/mktemp never see a drive colon.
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

DEST="$(normalize_path "$DEST")"
while [ "${#DEST}" -gt 1 ] && [ "${DEST%/}" != "$DEST" ]; do
  DEST="${DEST%/}"
done
[ -n "$DEST" ] || usage_error "--dest must not be empty"
if [ "$DEST" = "/" ]; then
  usage_error "--dest must not be the filesystem root"
fi

abs_dir_path() {
  local p="$1" dir base
  if [ -d "$p" ]; then
    (cd "$p" && pwd)
    return 0
  fi
  dir="$(dirname "$p")"
  base="$(basename "$p")"
  if [ "$base" = "." ] || [ "$base" = ".." ]; then
    (cd "$dir" && pwd)
    return 0
  fi
  mkdir -p "$dir"
  dir="$(cd "$dir" && pwd)"
  printf '%s/%s\n' "$dir" "$base"
}

DEST="$(abs_dir_path "$DEST")"
if [ "$DEST" = "/" ]; then
  usage_error "--dest must not be the filesystem root"
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/intentfit-fetch.XXXXXX")"

manifest_count() {
  "$PYTHON_BIN" - "$1" <<'PY'
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
print(sum(1 for line in lines if line.strip()))
PY
}

fail_download() {
  local label="$1" url="$2"
  echo "fetch_artifacts: FAIL: failed to download ${label} from ${url}" >&2
  echo "fetch_artifacts: hint: check that release tag '${ARTIFACTS_TAG}' is published with asset '${ARTIFACTS_ASSET}'" >&2
  exit 1
}

fetch_url() {
  local url="$1" out="$2" label="$3"
  rm -f "$out"
  if ! curl -fsSL --retry 3 -o "$out" "$url"; then
    fail_download "$label" "$url"
  fi
  # Some curl builds (e.g. 8.14 with --retry on file:// URLs) return 0 after a failed
  # open, so require a non-empty download before continuing.
  if [ ! -s "$out" ]; then
    fail_download "$label" "$url"
  fi
}

MANIFEST_URL="${ARTIFACTS_BASE_URL}/MANIFEST.sha256"
ASSET_URL="${ARTIFACTS_BASE_URL}/${ARTIFACTS_ASSET}"
DOWNLOADED_MANIFEST="$TMP_DIR/MANIFEST.sha256"
DOWNLOADED_ASSET="$TMP_DIR/$ARTIFACTS_ASSET"

echo "fetch_artifacts: downloading ${ARTIFACTS_TAG} assets from ${ARTIFACTS_BASE_URL}"
fetch_url "$MANIFEST_URL" "$DOWNLOADED_MANIFEST" "MANIFEST.sha256"
fetch_url "$ASSET_URL" "$DOWNLOADED_ASSET" "$ARTIFACTS_ASSET"

# Idempotent: an already-verified destination matching the released manifest is left untouched.
if "$PYTHON_BIN" "$SCRIPT_DIR/verify_artifacts.py" \
  --root "$DEST" --manifest "$DOWNLOADED_MANIFEST" --layout --quiet >/dev/null 2>&1; then
  COUNT="$(manifest_count "$DOWNLOADED_MANIFEST")"
  echo "fetch_artifacts: up-to-date (${DEST} already matches ${ARTIFACTS_TAG})"
  echo "fetch_artifacts: OK tag=${ARTIFACTS_TAG} asset=${ARTIFACTS_ASSET} files=${COUNT} dest=${DEST} state=up-to-date"
  exit 0
fi

echo "fetch_artifacts: checking archive members"
if ! "$PYTHON_BIN" - "$DOWNLOADED_ASSET" <<'PY'
import sys
import tarfile

ALLOWED_TOP_DIRS = {"models", "policy", "reports", "configs"}
ALLOWED_TOP_FILES = {"MANIFEST.sha256"}
EXCLUDED_COMPONENT_NAMES = {"pytorch_ref", "__pycache__"}


def fail(message: str) -> None:
    print(f"unsafe archive: {message}", file=sys.stderr)
    raise SystemExit(1)


def normalize_member(raw: str) -> str:
    if not raw or "\x00" in raw:
        fail(f"invalid member name: {raw!r}")
    if "\\" in raw or raw.startswith("/"):
        fail(f"absolute or backslash member path: {raw!r}")
    name = raw
    while name.startswith("./"):
        name = name[2:]
    if name in ("", "."):
        return ""
    if name.endswith("/"):
        name = name[:-1]
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts):
        fail(f"unsafe member path: {raw!r}")
    if any(":" in p for p in parts):
        fail(f"drive letter or colon in member path: {raw!r}")
    return name


def check_archive(path: str) -> int:
    seen: set[str] = set()
    regular_files = 0
    try:
        try:
            archive = tarfile.open(path, mode="r:gz")
        except (tarfile.TarError, OSError, EOFError) as exc:
            fail(f"cannot open archive: {exc}")
        with archive:
            for member in archive:
                raw = member.name
                if member.issym() or member.islnk():
                    fail(f"link member rejected: {raw!r}")
                if not (member.isreg() or member.isdir()):
                    fail(f"unsupported member type (device/special) rejected: {raw!r}")
                name = normalize_member(raw)
                if name == "":
                    if not member.isdir():
                        fail(f"unexpected root file member: {raw!r}")
                    continue
                parts = name.split("/")
                top = parts[0]
                if top in ALLOWED_TOP_FILES:
                    if len(parts) != 1 or not member.isreg():
                        fail(f"invalid manifest member: {raw!r}")
                elif top in ALLOWED_TOP_DIRS:
                    if len(parts) == 1 and not member.isdir():
                        fail(f"top-level artifact entry must be a directory: {raw!r}")
                else:
                    fail(f"member outside allowed top-level names: {raw!r}")
                if any(
                    p in EXCLUDED_COMPONENT_NAMES or p.startswith(".") or p.startswith("_synth")
                    for p in parts
                ):
                    fail(f"excluded local-only member rejected: {raw!r}")
                if name in seen:
                    fail(f"duplicate member: {raw!r}")
                seen.add(name)
                if member.isreg():
                    regular_files += 1
    except (tarfile.TarError, OSError, EOFError) as exc:
        fail(f"cannot read archive: {exc}")
    if "MANIFEST.sha256" not in seen:
        fail("archive is missing MANIFEST.sha256")
    return regular_files


count = check_archive(sys.argv[1])
print(f"fetch_artifacts: archive members ok ({count} files)")
PY
then
  echo "fetch_artifacts: FAIL: archive failed safety checks; nothing extracted" >&2
  exit 1
fi

STAGING_DIR="$(mktemp -d "${DEST}.staging.XXXXXX")"
chmod 755 "$STAGING_DIR" 2>/dev/null || true

echo "fetch_artifacts: extracting into staging directory"
if ! tar -xzf "$DOWNLOADED_ASSET" -C "$STAGING_DIR" --no-same-owner --no-same-permissions; then
  echo "fetch_artifacts: FAIL: tar extraction failed; destination untouched" >&2
  exit 1
fi

if ! "$PYTHON_BIN" - "$STAGING_DIR/MANIFEST.sha256" "$DOWNLOADED_MANIFEST" <<'PY'
import sys
from pathlib import Path

archived = Path(sys.argv[1])
downloaded = Path(sys.argv[2])
if archived.is_symlink() or not archived.is_file():
    sys.exit(1)
if archived.read_bytes() != downloaded.read_bytes():
    sys.exit(1)
PY
then
  echo "fetch_artifacts: FAIL: archive MANIFEST.sha256 does not match the downloaded MANIFEST.sha256" >&2
  exit 1
fi

if ! "$PYTHON_BIN" "$SCRIPT_DIR/verify_artifacts.py" --root "$STAGING_DIR" --layout --strict; then
  echo "fetch_artifacts: FAIL: extracted artifacts failed verification; destination untouched" >&2
  exit 1
fi

COUNT="$(manifest_count "$DOWNLOADED_MANIFEST")"

if [ -e "$DEST" ] || [ -L "$DEST" ]; then
  if [ -d "$DEST" ] && [ ! -L "$DEST" ] && [ -z "$(ls -A "$DEST")" ]; then
    rmdir "$DEST"
  elif [ "$FORCE" -eq 1 ]; then
    TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
    BACKUP_PATH="${DEST}.bak.${TIMESTAMP}"
    if [ -e "$BACKUP_PATH" ] || [ -L "$BACKUP_PATH" ]; then
      BACKUP_PATH="${BACKUP_PATH}.$$"
    fi
    if [ -e "$BACKUP_PATH" ] || [ -L "$BACKUP_PATH" ]; then
      echo "fetch_artifacts: FAIL: backup path already exists: ${BACKUP_PATH}" >&2
      exit 1
    fi
    mv "$DEST" "$BACKUP_PATH"
  else
    echo "fetch_artifacts: FAIL: destination exists and differs: ${DEST}" >&2
    echo "fetch_artifacts: hint: re-run with --force to replace it (old dest is moved to ${DEST}.bak.<timestamp>)" >&2
    exit 1
  fi
fi

if ! mv "$STAGING_DIR" "$DEST"; then
  echo "fetch_artifacts: FAIL: could not move staging directory into place" >&2
  if [ -n "$BACKUP_PATH" ] && [ -e "$BACKUP_PATH" ] && [ ! -e "$DEST" ]; then
    mv "$BACKUP_PATH" "$DEST" || true
  fi
  exit 1
fi
STAGING_DIR=""

echo "fetch_artifacts: OK tag=${ARTIFACTS_TAG} asset=${ARTIFACTS_ASSET} files=${COUNT} dest=${DEST}"
if [ -n "$BACKUP_PATH" ]; then
  echo "fetch_artifacts: previous destination moved to ${BACKUP_PATH}"
fi
