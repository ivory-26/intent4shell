#!/usr/bin/env python3
"""Verify the live deployment matches the freeze commit (Issue #25).

Stdlib only, read-only HTTP GET + local git/file reads. Exit: 0 PASS, 1 FAIL, 2 usage.
    python scripts/release/check_live_sha.py --api-url https://<modal-url> \\
        --frontend-url https://<app>.vercel.app --manifest artifacts/MANIFEST.sha256
API URLs may also be supplied via the comma-separated API_URLS env var.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_TAG = "v1.0-freeze"
USER_AGENT = "intent4shell-release-check/1.0"
RETRY_STATUS = frozenset({502, 503, 504})
HEX_DIGITS = re.compile(r"^[0-9a-f]+$")
HEX_SHA = re.compile(r"^[0-9a-f]{7,40}$")
FREEZE_COMMIT = re.compile(r"Freeze commit:\s*`?([0-9a-fA-F]{7,40})`?")
MANIFEST_LINE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")
SCRIPT_TAG = re.compile(r"<script\b[^>]*>", re.IGNORECASE)
HTML_ATTR = re.compile(r"""([a-zA-Z-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")
ONNX_MODEL = re.compile(r"^models/([^/]+)/")


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(["git", *args], 1, "", str(exc))


def resolve_tag(tag: str) -> tuple[str | None, str | None, str | None]:
    """Return (commit_sha, object_type, error) for a git tag in the current repo."""
    res = _git("rev-parse", "--verify", "--quiet", f"{tag}^{{commit}}")
    sha = res.stdout.strip().lower()
    if res.returncode != 0 or not sha:
        lines = (res.stderr or "").strip().splitlines()
        reason = lines[0] if lines else f"tag {tag!r} not found"
        return None, None, f"git rev-parse {tag}^{{commit}} failed: {reason}"
    kind = _git("cat-file", "-t", tag)
    return sha, (kind.stdout.strip() if kind.returncode == 0 else None), None


def _urlsplit(url: str) -> urllib.parse.SplitResult | None:
    """urlsplit, returning None for malformed URLs (e.g. an unclosed IPv6 bracket)."""
    try:
        return urllib.parse.urlsplit(url)
    except ValueError:
        return None


def sha_matches(live: str, expected: str) -> bool:
    """True if live equals expected, is a >=10-char prefix of expected, or starts with expected.

    ``expected`` may itself be a short git prefix (>=7 chars, e.g. from --expect-sha);
    a truncated ``live`` value must be at least 10 chars before it is trusted.
    """
    live, expected = live.strip().lower(), expected.strip().lower()
    if not HEX_DIGITS.fullmatch(live) or not HEX_DIGITS.fullmatch(expected) or len(live) > 40 or len(expected) > 40:
        return False
    if live == expected:
        return True
    if len(live) < len(expected):
        return len(live) >= 10 and expected.startswith(live)
    return len(expected) >= 7 and live.startswith(expected)


def http_get(url: str, timeout: float, retries: int, delay: float) -> dict[str, Any]:
    """GET url, retrying transport errors and 502/503/504 with exponential backoff."""
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    result: dict[str, Any] = {"status": None, "body": b"", "content_type": "", "error": "no attempt", "attempts": 0}
    for attempt in range(1, retries + 2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                return {"status": resp.status, "body": body, "content_type": resp.headers.get("Content-Type", ""), "error": None, "attempts": attempt}
        except urllib.error.HTTPError as exc:
            result = {"status": exc.code, "body": b"", "content_type": exc.headers.get("Content-Type", "") if exc.headers else "", "error": f"HTTP {exc.code} {exc.reason}", "attempts": attempt}
            exc.close()
            if exc.code not in RETRY_STATUS:
                return result
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            result = {"status": None, "body": b"", "content_type": "", "error": f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}", "attempts": attempt}
        if attempt <= retries and delay > 0:
            time.sleep(min(delay * (2 ** (attempt - 1)), 15.0))
    return result


def load_manifest(path: str) -> tuple[list[tuple[str, str, str]], str | None]:
    """Parse MANIFEST.sha256; return ([(model, relpath, sha256)] for .onnx entries, error)."""
    p = Path(path)
    if not p.is_file():
        return [], f"manifest not found: {p}"
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [], f"cannot read manifest {p}: {exc}"
    entries: list[tuple[str, str, str]] = []
    bad: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        match = MANIFEST_LINE.match(line.strip())
        if not match:
            bad.append(str(lineno))
            continue
        sha, rel = match.group(1).lower(), match.group(2).strip()
        if rel.lower().endswith(".onnx"):
            model = ONNX_MODEL.match(rel)
            entries.append((model.group(1) if model else rel, rel, sha))
    if bad:
        return [], f"malformed manifest line(s): {', '.join(bad)}"
    if not entries:
        return [], "manifest lists no .onnx entries"
    return entries, None


def check_readme(path: Path, expected: str) -> dict[str, Any]:
    info: dict[str, Any] = {"path": str(path), "status": "FAIL", "detail": "", "recorded_sha": None}
    if not path.is_file():
        info["detail"] = f"{path} not found; expected line 'Freeze commit: `<sha>`'"
        return info
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        info["detail"] = f"cannot read {path}: {exc}"
        return info
    found = [m.group(1).lower() for m in FREEZE_COMMIT.finditer(text)]
    if not found:
        info["detail"] = f"{path} has no 'Freeze commit: `<sha>`' line"
    elif any(sha_matches(sha, expected) for sha in found):
        info.update(status="PASS", recorded_sha=next(s for s in found if sha_matches(s, expected)))
        info["detail"] = f"{path} records Freeze commit {info['recorded_sha']}"
    else:
        info.update(recorded_sha=found[0], detail=f"{path} records Freeze commit {', '.join(found)}; expected {expected}")
    return info


def find_module_scripts(html: str) -> list[str]:
    srcs: list[str] = []
    for tag in SCRIPT_TAG.finditer(html):
        attrs: dict[str, str] = {}
        for match in HTML_ATTR.finditer(tag.group(0)):
            attrs[match.group(1).lower()] = next(g for g in match.groups()[1:] if g is not None)
        if attrs.get("type", "").lower() == "module" and attrs.get("src"):
            srcs.append(attrs["src"])
    return srcs


def check_api(base_url: str, expected: str, timeout: float, retries: int, delay: float,
              manifest: list[tuple[str, str, str]] | None) -> tuple[dict[str, Any], list[dict[str, str]]]:
    name = f"api[{base_url}]"
    checks: list[dict[str, str]] = []
    info: dict[str, Any] = {"url": base_url, "healthz_url": None, "status": "FAIL", "http_status": None, "attempts": 0,
                            "commit_sha": None, "ui_header_sha": None, "artifact_sha256": None, "manifest_models": []}

    def fail(detail: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
        checks.append({"status": "FAIL", "check": name, "detail": detail})
        return info, checks

    parts = _urlsplit(base_url)
    if parts is None or parts.scheme not in ("http", "https") or not parts.netloc:
        return fail(f"invalid URL (need http/https): {base_url}")
    healthz = base_url.rstrip("/")
    healthz = healthz if healthz.endswith("/healthz") else healthz + "/healthz"
    info["healthz_url"] = healthz
    res = http_get(healthz, timeout, retries, delay)
    info["http_status"], info["attempts"] = res["status"], res["attempts"]
    if res["status"] != 200:
        return fail(f"{healthz}: {res['error'] or 'no HTTP status'} after {res['attempts']} attempt(s)")
    try:
        payload = json.loads(res["body"].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        return fail(f"{healthz}: 200 but body is not JSON ({exc})")
    if not isinstance(payload, dict):
        return fail(f"{healthz}: 200 but JSON body is not an object")
    live, art = payload.get("commit_sha"), payload.get("artifact_sha256")
    info["artifact_sha256"] = art if isinstance(art, str) else None
    if not isinstance(live, str) or not live.strip():
        checks.append({"status": "FAIL", "check": name, "detail": f"{healthz}: JSON has no string commit_sha (got {live!r})"})
    else:
        live = live.strip()
        info["commit_sha"], info["ui_header_sha"] = live, live[:10]
        if sha_matches(live, expected):
            kind = "full" if live.lower() == expected.lower() else "prefix"
            checks.append({"status": "PASS", "check": name, "detail": f"{healthz}: commit_sha={live} ({kind} match; UI header shows {live[:10]}) expected {expected}"})
        else:
            hint = " (built without COMMIT_SHA?)" if live.lower() in ("dev", "unknown") else ""
            checks.append({"status": "FAIL", "check": name, "detail": f"{healthz}: commit_sha={live!r} (UI header shows {live[:10]}) does not match expected {expected}{hint}"})
    if manifest is not None:
        art_name = f"artifact[{base_url}]"
        art_sha = (info["artifact_sha256"] or "").strip().lower()
        matches = [(m, r) for m, r, s in manifest if s == art_sha] if art_sha else []
        if not art_sha:
            checks.append({"status": "FAIL", "check": art_name, "detail": "healthz artifact_sha256 is null/empty (stub runtime or no model loaded)"})
        elif matches:
            info["manifest_models"] = [m for m, _ in matches]
            desc = ", ".join(f"{m} ({r})" for m, r in matches)
            checks.append({"status": "PASS", "check": art_name, "detail": f"artifact_sha256={art_sha} matches manifest ONNX entry for {desc}"})
        else:
            listed = ", ".join(f"{m}={s[:10]}... ({r})" for m, r, s in manifest)
            checks.append({"status": "FAIL", "check": art_name, "detail": f"artifact_sha256={art!r} matches no manifest ONNX entry ({listed})"})
    info["status"] = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS"
    return info, checks


def check_frontend(url: str, api_urls: list[str], timeout: float, retries: int, delay: float) -> tuple[dict[str, Any], list[dict[str, str]]]:
    checks: list[dict[str, str]] = []
    info: dict[str, Any] = {"url": url, "status": "FAIL", "content_type": None, "bundle_url": None, "bundle_status": "SKIPPED", "hosts": []}

    def fail(detail: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
        checks.append({"status": "FAIL", "check": "frontend", "detail": detail})
        return info, checks

    parts = _urlsplit(url)
    if parts is None or parts.scheme not in ("http", "https") or not parts.netloc:
        return fail(f"invalid URL (need http/https): {url}")
    res = http_get(url, timeout, retries, delay)
    ctype = res["content_type"].split(";")[0].strip().lower()
    info["content_type"] = ctype or None
    if res["status"] != 200:
        return fail(f"{url}: {res['error'] or 'no HTTP status'} after {res['attempts']} attempt(s)")
    if ctype != "text/html":
        return fail(f"{url}: 200 but Content-Type {ctype or 'missing'!r} is not text/html")
    info["status"] = "PASS"
    checks.append({"status": "PASS", "check": "frontend", "detail": f"{url}: 200 text/html"})
    if not api_urls:
        return info, checks
    srcs = find_module_scripts(res["body"].decode("utf-8", errors="replace"))
    if not srcs:
        info["bundle_status"] = "WARN"
        checks.append({"status": "WARN", "check": "bundle", "detail": f"no <script type=module src=...> found in {url}; API base not verified"})
        return info, checks
    bundle_url = urllib.parse.urljoin(url, srcs[0])
    info["bundle_url"] = bundle_url
    bres = http_get(bundle_url, timeout, retries, delay)
    if bres["status"] != 200:
        info["bundle_status"] = "WARN"
        checks.append({"status": "WARN", "check": "bundle", "detail": f"could not fetch {bundle_url}: {bres['error'] or 'no HTTP status'}"})
        return info, checks
    bundle = bres["body"].decode("utf-8", errors="replace").lower()
    missing = False
    for api in api_urls:
        api_parts = _urlsplit(api)
        host = api_parts.netloc.lower() if api_parts is not None else ""
        found = bool(host) and host in bundle
        missing = missing or not found
        info["hosts"].append({"host": host, "found": found})
        if found:
            checks.append({"status": "PASS", "check": f"bundle-host[{host}]", "detail": f"{bundle_url} references {host}"})
        else:
            checks.append({"status": "WARN", "check": f"bundle-host[{host}]", "detail": f"{host or api} not found in {bundle_url}; VITE_API_BASE_URL may target another API"})
    info["bundle_status"] = "WARN" if missing else "OK"
    return info, checks


def check_tag(tag_name: str, expected_hint: str | None) -> tuple[str | None, dict[str, Any], dict[str, str]]:
    """Resolve a freeze tag; return (expected_sha, tag_info, check)."""
    sha, kind, err = resolve_tag(tag_name)
    if err:
        return expected_hint, {"name": tag_name, "sha": None, "annotated": None, "object_type": None, "error": err}, {
            "status": "FAIL", "check": f"tag[{tag_name}]", "detail": err}
    info = {"name": tag_name, "sha": sha, "annotated": kind == "tag", "object_type": kind}
    if expected_hint is not None and not sha_matches(sha, expected_hint):
        return expected_hint, info, {"status": "FAIL", "check": f"tag[{tag_name}]",
                                     "detail": f"{tag_name} resolves to {sha} (object type {kind!r}) but --expect-sha is {expected_hint}"}
    expected = expected_hint if expected_hint is not None else sha
    if kind == "tag":
        check = {"status": "PASS", "check": f"tag[{tag_name}]", "detail": f"annotated tag resolves to {sha}"}
    else:
        check = {"status": "WARN", "check": f"tag[{tag_name}]", "detail": f"{tag_name} is lightweight (object type {kind!r}, not annotated 'tag'); resolves to {sha}"}
    return expected, info, check


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_live_sha.py",
        description="Verify a live deployment matches the freeze commit (read-only HTTP GET checks).",
        epilog=("API URLs may also be supplied via the comma-separated API_URLS env var. Exit codes: 0 PASS, "
                "1 FAIL, 2 usage error. A lightweight freeze tag is reported as WARN (freeze requires an annotated tag)."),
    )
    parser.add_argument("--tag", default=None, help=f"Git tag (default: {DEFAULT_TAG} when --expect-sha is omitted; with --expect-sha, checked only if passed).")
    parser.add_argument("--expect-sha", default=None, help="Expected commit sha (7-40 hex chars); overrides the tag for the expected sha.")
    parser.add_argument("--api-url", action="append", default=[], metavar="URL", help="API base URL to GET at /healthz (repeatable; API_URLS env also accepted).")
    parser.add_argument("--frontend-url", default=None, metavar="URL", help="Static frontend URL; checks index.html and best-effort JS bundle for API hosts.")
    parser.add_argument("--readme", default=None, metavar="PATH", help="README to check for a 'Freeze commit: `<sha>`' line (default: repo root README.md).")
    parser.add_argument("--manifest", default=None, metavar="PATH", help="MANIFEST.sha256; require /healthz artifact_sha256 to match an ONNX entry.")
    parser.add_argument("--timeout", type=float, default=20.0, help="Per-request timeout in seconds (default: 20).")
    parser.add_argument("--retries", type=int, default=4, help="Extra attempts on cold start / transient 502-504 (default: 4).")
    parser.add_argument("--retry-delay", type=float, default=2.0, help="Initial backoff seconds, doubled per retry up to 15 (default: 2).")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable JSON summary instead of PASS/FAIL lines.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.retries < 0 or args.retry_delay < 0:
        parser.error("--timeout must be > 0; --retries and --retry-delay must be >= 0")
    expect_sha = args.expect_sha.strip().lower() if args.expect_sha is not None else None
    if expect_sha is not None and not HEX_SHA.fullmatch(expect_sha):
        parser.error("--expect-sha must be 7-40 hex characters")
    if args.tag is not None and (not args.tag.strip() or args.tag.strip().startswith("-")):
        parser.error("--tag must be a non-empty tag name")
    api_urls: list[str] = []
    for raw in [*args.api_url, *os.environ.get("API_URLS", "").split(",")]:
        url = raw.strip()
        if url and url not in api_urls:
            api_urls.append(url)
    if args.manifest and not api_urls:
        parser.error("--manifest requires at least one --api-url or API_URLS entry")

    checks: list[dict[str, str]] = []
    tag_info: dict[str, Any] | None = None
    expected: str | None = expect_sha
    if expect_sha is None or args.tag is not None:
        expected, tag_info, tag_check = check_tag(args.tag.strip() if args.tag else DEFAULT_TAG, expect_sha)
        checks.append(tag_check)
    manifest_info: dict[str, Any] | None = None
    readme_info: dict[str, Any] | None = None
    frontend_info: dict[str, Any] | None = None
    api_infos: list[dict[str, Any]] = []
    if expected is not None:
        entries: list[tuple[str, str, str]] | None = None
        if args.manifest:
            entries, err = load_manifest(args.manifest)
            manifest_info = {"path": str(Path(args.manifest)), "ok": err is None, "error": err,
                             "onnx_entries": [{"model": m, "path": r, "sha256": s} for m, r, s in entries]}
            if err:
                checks.append({"status": "FAIL", "check": "manifest", "detail": f"{args.manifest}: {err}"})
                entries = None
            else:
                models = ", ".join(sorted({m for m, _, _ in entries}))
                checks.append({"status": "PASS", "check": "manifest", "detail": f"{args.manifest}: {len(entries)} ONNX entries ({models})"})
        for url in api_urls:
            info, api_checks = check_api(url, expected, args.timeout, args.retries, args.retry_delay, entries)
            api_infos.append(info)
            checks.extend(api_checks)
        if args.frontend_url:
            frontend_info, frontend_checks = check_frontend(args.frontend_url, api_urls, args.timeout, args.retries, args.retry_delay)
            checks.extend(frontend_checks)
        readme_path = Path(args.readme) if args.readme else Path(__file__).resolve().parents[2] / "README.md"
        readme_info = check_readme(readme_path, expected)
        checks.append({"status": readme_info["status"], "check": "readme", "detail": readme_info["detail"]})

    verdict = "FAIL" if any(check["status"] == "FAIL" for check in checks) else "PASS"
    if args.json:
        summary = {"verdict": verdict, "expected_sha": expected, "expected_ui_header_sha": expected[:10] if expected else None,
                   "tag": tag_info, "manifest": manifest_info, "api": api_infos, "frontend": frontend_info,
                   "readme": readme_info, "checks": checks}
        print(json.dumps(summary, indent=2))
    else:
        for check in checks:
            print(f"{check['status']} {check['check']} - {check['detail']}")
        print(f"LIVE_SHA: {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
