#!/usr/bin/env python3
"""Release hygiene audit for intent4shell (Python 3.11+, stdlib only).

Usage: python scripts/release/hygiene_audit.py [--repo DIR] [--rev-range RANGE]
       [--skip-status] [--skip-hooks] [--max-file-mb N] [--json]

Prints ``PASS|FAIL|WARN|SKIP <check> - <detail>`` lines and ``HYGIENE: PASS|FAIL``.
Exit codes: 0 pass (warnings allowed), 1 any FAIL, 2 usage or git error. --json
emits one JSON document (schema ``hygiene_audit.v1``) instead of the text report.
Checks: forbidden_paths (.env/DB/weights/artifacts/research/tmp/caches tracked),
large_files (blobs > --max-file-mb, default 5 MB), secrets (file:line and rule
only, never the value), git_status (--skip-status), hooks (--skip-hooks),
commit_messages (--rev-range, default all of HEAD: no AI co-author trailers or
generated-with-AI tags), artifacts (WARN on files besides README/.gitkeep). All
git calls go through run_git() with cwd set to the root from `git rev-parse
--show-toplevel`; the secret scan reads working-tree content of tracked files.
"""

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

SECRET_SCAN_MAX_BYTES = 2 * 1024 * 1024
TEXT_LIST_CAP = 20
ARTIFACTS_ALLOWED = {"README", "README.md", ".gitkeep"}

# Forbidden tracked paths, mirroring .gitignore. .env.example is the only exception.
FORBIDDEN_DIRS = {
    "research": "research dump", "tmp": "temporary directory", "logs": "log directory",
    "data": "data directory (raw/event-day data)", "feedback": "feedback data directory",
    ".cache": "cache directory", ".modal": "Modal local state",
    ".claude": "local agent/editor state", ".codex": "local agent/editor state",
    ".cursor": "local agent/editor state", ".idea": "local editor state",
    ".vscode": "local editor state", ".pytest_cache": "Python cache",
    ".ruff_cache": "Python cache", ".mypy_cache": "Python cache",
    "__pycache__": "Python cache", "node_modules": "vendored dependencies",
    ".venv": "virtualenv", "venv": "virtualenv", "htmlcov": "coverage output",
    "coverage": "coverage output", "pytorch_ref": "generated pytorch reference artifact",
}
FORBIDDEN_SUFFIXES = (
    (".db", "database file"), (".db-shm", "database file"), (".db-wal", "database file"),
    (".sqlite", "database file"), (".sqlite3", "database file"),
    (".onnx", "model weight file"), (".safetensors", "model weight file"),
    (".pt", "model weight file"), (".pth", "model weight file"),
    (".bin", "model weight file"), (".ckpt", "model weight file"),
    (".arrow", "data cache file"), (".parquet", "data cache file"),
    (".pem", "key/certificate file"), (".key", "key/certificate file"),
    (".log", "log file"), (".tmp", "temporary file"), (".pyc", "Python bytecode"),
    (".pyo", "Python bytecode"), (".tsbuildinfo", "build cache"),
)
FORBIDDEN_BASENAMES = {".coverage", ".ds_store", "thumbs.db"}
ARTIFACTS_FORBIDDEN_PREFIXES = ("artifacts/models/", "artifacts/policy/", "artifacts/reports/")
ARTIFACTS_FORBIDDEN_FILES = {"artifacts/MANIFEST.sha256", "artifacts/splits.json"}


def forbidden_reason(path: str) -> str | None:
    """Return why a tracked path is forbidden, or None when it is allowed."""
    path_lower = path.lower()
    lower = path_lower.split("/")
    base, dirs = lower[-1], lower[:-1]
    forbidden_files = {p.lower() for p in ARTIFACTS_FORBIDDEN_FILES}
    if path_lower in forbidden_files or path_lower.startswith(ARTIFACTS_FORBIDDEN_PREFIXES):
        return "generated artifact (published via Release + MANIFEST)"
    if path_lower.startswith(("frontend/dist/", "frontend/.vite/")):
        return "generated frontend build"
    for directory in dirs:
        if directory in FORBIDDEN_DIRS:
            return FORBIDDEN_DIRS[directory]
    if base == ".env" or (base.startswith(".env.") and base != ".env.example"):
        return "environment file"
    if base.startswith(".aider"):
        return "local agent/editor state"
    if base in FORBIDDEN_BASENAMES:
        return "local/generated file"
    if ".sqlite" in base:
        return "database file"
    return next((reason for suffix, reason in FORBIDDEN_SUFFIXES if base.endswith(suffix)), None)


# Secret patterns. Prefixes are split across literals so this file never matches
# its own rules; the runtime patterns are the documented ones.
SECRET_RULES = [
    ("private_key", re.compile("-----BE" "GIN " + r"[A-Z0-9 ]*" + "PRIVATE " + "KEY-----")),
    ("github_token", re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}")),
    ("github_pat", re.compile("github_" + r"pat_[A-Za-z0-9_]{20,}")),
    ("aws_access_key_id", re.compile("AK" + r"IA[0-9A-Z]{16}(?![0-9A-Z])")),
    ("slack_token", re.compile(r"(?<![A-Za-z0-9])xo" + r"x[baprs]-[A-Za-z0-9-]{10,}")),
    ("openai_key", re.compile(r"(?<![A-Za-z0-9])s" + r"k-[A-Za-z0-9_-]{32,}")),
    ("modal_token", re.compile(r"(?<![A-Za-z0-9])a" + r"[ks]-[A-Za-z0-9]{20,}")),
]
GENERIC_SECRET_RE = re.compile(
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]([^'\"]{16,})['\"]"
)
PLACEHOLDER_MARKERS = (
    "changeme", "change-me", "change_me", "example", "placeholder", "dummy", "redacted",
    "xxx", "your_", "your-", "replace_me", "replace-me", "sample", "fake", "notasecret",
    "not-a-secret", "insecure",
)
TEMPLATE_MARKERS = ("<", ">", "${", "{{", "%(", "$(")


def is_placeholder(value: str) -> bool:
    """True for obvious non-secret values such as changeme/example/<...>/${...}."""
    stripped = value.strip()
    if not stripped or any(m in stripped for m in TEMPLATE_MARKERS):
        return True
    lowered = stripped.lower()
    if any(m in lowered for m in PLACEHOLDER_MARKERS):
        return True
    return "test" in re.split(r"[^a-z0-9]+", lowered)


# AI attribution in commit messages: tool names, trailer and generated-by tags.
AI_TERM_RE = re.compile(
    r"(?i)\b(claude|anthropic|copilot|openai|chatgpt|codex|cursor|gemini|deepseek|kiro"
    r"|opencode|aider|devin|ai)\b"
)
CO_AUTHOR_RE = re.compile(r"(?i)^\s*co-authored-by\s*:\s*(.+?)\s*$")
GENERATED_RE = re.compile(r"(?i)\bgenerated\s+(?:with|by)\b.{0,80}")
AI_GENERATED_RE = re.compile(r"(?i)\b(?:ai|llm)[- ]generated\b")


def ai_attribution_reasons(message: str) -> list[str]:
    """Return the reasons a commit message carries AI-tool attribution."""
    reasons: set[str] = set()
    for line in message.splitlines():
        trailer = CO_AUTHOR_RE.match(line)
        generated = GENERATED_RE.search(line)
        if trailer and AI_TERM_RE.search(trailer.group(1)):
            reasons.add("co-authored-by trailer names an AI tool")
        elif AI_GENERATED_RE.search(line):
            reasons.add("AI-generated tag")
        elif generated and AI_TERM_RE.search(generated.group(0)):
            reasons.add("generated with/by AI tag")
    return sorted(reasons)


class GitError(RuntimeError):
    """Raised when a git command fails or the repository cannot be resolved."""


def run_git(root, args, *, check=True, input_bytes=None):
    """Single git entry point; every command runs with cwd=root (the repo root)."""
    try:
        proc = subprocess.run(["git", *args], cwd=str(root), input=input_bytes, check=False,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        raise GitError(f"cannot run git: {exc}") from exc
    if check and proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "replace").strip() or f"exit {proc.returncode}"
        raise GitError(f"git {' '.join(args)} failed: {msg}")
    return proc


def resolve_root(repo_arg):
    """Resolve the repository root with `git rev-parse --show-toplevel`."""
    start = Path(repo_arg)
    if not start.is_dir():
        raise GitError(f"--repo is not a directory: {repo_arg}")
    proc = run_git(start, ["rev-parse", "--show-toplevel"], check=False)
    top = proc.stdout.decode("utf-8", "replace").strip()
    if proc.returncode != 0 or not top:
        raise GitError(f"--repo is not inside a git work tree: {repo_arg}")
    return Path(top).resolve()


def make_result(name, status, detail, items=()):
    return {"name": name, "status": status, "detail": detail, "items": list(items)}


def verdict(name, bad, fail_detail, ok_detail, bad_status="FAIL"):
    """Build a FAIL/WARN result when `bad` is non-empty, else PASS."""
    if bad:
        return make_result(name, bad_status, fail_detail, bad)
    return make_result(name, "PASS", ok_detail)


def format_size(num_bytes):
    for unit, factor in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10), ("B", 1)):
        if num_bytes >= factor or unit == "B":
            value = num_bytes / factor
            return f"{value:.0f} B" if unit == "B" else f"{value:.1f} {unit}"
    return f"{num_bytes} B"


def check_forbidden_paths(tracked):
    offending = [f"{p} ({reason})" for p in tracked if (reason := forbidden_reason(p))]
    return verdict(
        "forbidden_paths", offending, f"{len(offending)} forbidden tracked path(s):",
        f"no forbidden tracked paths ({len(tracked)} tracked file(s))",
    )


def check_large_files(root, max_mb):
    out = run_git(root, ["ls-files", "-s", "-z"]).stdout.decode("utf-8", "replace")
    entries = []
    for record in out.split("\0"):
        meta, _, path = record.partition("\t")
        fields = meta.split()
        if len(fields) == 3:
            entries.append((path, fields[1], fields[0]))
    blobs = [(p, obj) for p, obj, mode in entries if mode != "160000"]
    sizes = {}
    if blobs:
        batch = run_git(
            root, ["cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
            input_bytes=("\n".join(sorted({o for _, o in blobs})) + "\n").encode("utf-8"),
        )
        for line in batch.stdout.decode("utf-8", "replace").splitlines():
            fields = line.split()
            if len(fields) == 3 and fields[1] == "blob":
                sizes[fields[0]] = int(fields[2])
    sized = sorted(((sizes[o], p) for p, o in blobs if o in sizes), reverse=True)
    limit_bytes = max_mb * 1024 * 1024
    oversized = [f"{p} ({format_size(s)})" for s, p in sized if s > limit_bytes]
    largest = f"; largest: {format_size(sized[0][0])}, {sized[0][1]}" if sized else ""
    return verdict(
        "large_files", oversized, f"{len(oversized)} tracked file(s) larger than {max_mb:g} MB:",
        f"no tracked file larger than {max_mb:g} MB{largest}",
    )


def scan_secrets(root, tracked):
    findings, scanned, skipped = [], 0, 0
    for rel in tracked:
        path = root / rel
        try:
            readable = not path.is_symlink() and path.is_file()
            too_big = readable and path.stat().st_size > SECRET_SCAN_MAX_BYTES
            data = path.read_bytes() if readable and not too_big else None
        except OSError:
            data = None
        if data is None or b"\x00" in data[:8192]:
            skipped += 1
            continue
        scanned += 1
        for lineno, line in enumerate(data.decode("utf-8", "replace").splitlines(), start=1):
            findings += [f"{rel}:{lineno} [{rule}]" for rule, rx in SECRET_RULES if rx.search(line)]
            if any(not is_placeholder(m.group(2)) for m in GENERIC_SECRET_RE.finditer(line)):
                findings.append(f"{rel}:{lineno} [generic_secret]")
    return verdict(
        "secrets", findings,
        f"{len(findings)} potential secret(s) in tracked files (values not shown):",
        f"no secret patterns in {scanned} scanned tracked text file(s) ({skipped} skipped)",
    )


def check_git_status(root):
    out = run_git(root, ["status", "--porcelain"]).stdout.decode("utf-8", "replace")
    entries = [line for line in out.splitlines() if line.strip()]
    return verdict(
        "git_status", entries,
        f"{len(entries)} uncommitted path(s) (commit or clean before release):",
        "working tree clean",
    )


def check_hooks(root):
    proc = run_git(root, ["config", "--get", "core.hooksPath"], check=False)
    value = proc.stdout.decode("utf-8", "replace").strip() if proc.returncode == 0 else ""
    problems = []
    if not value:
        problems.append("core.hooksPath is not set (run: bash scripts/install-hooks.sh)")
    elif value != ".githooks":
        problems.append(f"core.hooksPath is {value!r}, expected '.githooks'")
    if not (root / ".githooks" / "pre-commit").is_file():
        problems.append(".githooks/pre-commit is missing")
    return verdict(
        "hooks", problems, "; ".join(problems),
        "core.hooksPath=.githooks and .githooks/pre-commit exists",
    )


def check_commit_messages(root, rev_range):
    if rev_range:
        rev_args = [rev_range]
    elif run_git(root, ["rev-parse", "--verify", "-q", "HEAD"], check=False).returncode != 0:
        return make_result("commit_messages", "PASS", "no commits (HEAD is unborn)")
    else:
        rev_args = ["HEAD"]
    out = run_git(root, ["log", "--format=%x1e%H%x00%h%x00%B", *rev_args])
    total, offending = 0, []
    for record in out.stdout.decode("utf-8", "replace").split("\x1e"):
        parts = record.split("\x00", 2)
        if len(parts) != 3:
            continue
        _, short_sha, body = parts
        total += 1
        subject = body.strip().splitlines()[0].strip() if body.strip() else "(no subject)"
        if ai_attribution_reasons(body):
            offending.append(f"{short_sha} {subject}")
    return verdict(
        "commit_messages", offending,
        f"{len(offending)} commit message(s) with AI attribution:",
        f"{total} commit message(s) free of AI attribution",
    )


def check_artifacts(tracked):
    allowed = {name.lower() for name in ARTIFACTS_ALLOWED}
    unexpected = []
    for path in tracked:
        lower = path.lower()
        if lower.startswith("artifacts/") and lower[len("artifacts/"):] not in allowed:
            unexpected.append(path)
    return verdict(
        "artifacts", unexpected,
        f"{len(unexpected)} tracked file(s) under artifacts/ besides README/.gitkeep:",
        "no unexpected tracked files under artifacts/", bad_status="WARN",
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=".", help="repository path (default: current directory)")
    parser.add_argument("--rev-range", default=None,
                        help="git revision range for commit-message checks (default: all of HEAD)")
    parser.add_argument("--skip-status", action="store_true", help="skip the git status check")
    parser.add_argument("--skip-hooks", action="store_true", help="skip the hooks check")
    parser.add_argument("--max-file-mb", type=float, default=5.0, metavar="N",
                        help="largest allowed tracked blob in MB (default: 5)")
    parser.add_argument("--json", action="store_true", help="emit a single JSON document")
    return parser


def print_result(result):
    print(f"{result['status']} {result['name']} - {result['detail']}")
    items = result["items"]
    for item in items[:TEXT_LIST_CAP]:
        print(f"  - {item}")
    if len(items) > TEXT_LIST_CAP:
        print(f"  ... and {len(items) - TEXT_LIST_CAP} more")


def run_checks(args, root):
    ls_out = run_git(root, ["ls-files", "-z"]).stdout.decode("utf-8", "replace")
    tracked = [entry for entry in ls_out.split("\0") if entry]
    skip = lambda name, flag: make_result(name, "SKIP", f"skipped ({flag})")  # noqa: E731
    return [
        check_forbidden_paths(tracked),
        check_large_files(root, args.max_file_mb),
        scan_secrets(root, tracked),
        skip("git_status", "--skip-status") if args.skip_status else check_git_status(root),
        skip("hooks", "--skip-hooks") if args.skip_hooks else check_hooks(root),
        check_commit_messages(root, args.rev_range),
        check_artifacts(tracked),
    ]


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_file_mb) or args.max_file_mb < 0:
        parser.error("--max-file-mb must be a non-negative finite number")
    if args.rev_range is not None and args.rev_range.startswith("-"):
        parser.error("--rev-range must not start with '-'")
    try:
        root = resolve_root(args.repo)
        results = run_checks(args, root)
    except GitError as exc:
        print(f"hygiene_audit: error: {exc}", file=sys.stderr)
        return 2
    overall = "FAIL" if any(r["status"] == "FAIL" for r in results) else "PASS"
    if args.json:
        doc = {"schema": "hygiene_audit.v1", "repo": str(root), "status": overall,
               "rev_range": args.rev_range or "HEAD", "max_file_mb": args.max_file_mb,
               "checks": results}
        print(json.dumps(doc, indent=2))
    else:
        for result in results:
            print_result(result)
        print(f"HYGIENE: {overall}")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
