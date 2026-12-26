#!/usr/bin/env python3
"""Fake ``gh`` CLI for scripts/release tests (Issue #25).

State JSON (``$FAKE_GH_STATE``): ``{"api": {endpoint: payload}, "release": null | {...}}``.
Every invocation's argv is appended as one JSON line to ``$FAKE_GH_LOG``; when
``--notes-file`` is passed the notes file content is recorded as ``notes``.
``release create/upload/edit`` update the stored release so tests can assert the
published result. ``api`` returns the canned payload for the endpoint or fails.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

VALUE_FLAGS = {"--repo", "--title", "--notes-file", "--json", "--target", "--body"}


def _log(argv: list[str]) -> None:
    entry: dict[str, object] = {"argv": argv}
    if "--notes-file" in argv:
        idx = argv.index("--notes-file")
        path = Path(argv[idx + 1]) if idx + 1 < len(argv) else None
        entry["notes"] = path.read_text(encoding="utf-8") if path and path.is_file() else None
    log_path = os.environ.get("FAKE_GH_LOG")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")


def _opt(argv: list[str], flag: str) -> str | None:
    if flag not in argv:
        return None
    idx = argv.index(flag)
    return argv[idx + 1] if idx + 1 < len(argv) else None


def _positionals(argv: list[str]) -> list[str]:
    out: list[str] = []
    skip = False
    for arg in argv:
        if skip:
            skip = False
        elif arg in VALUE_FLAGS:
            skip = True
        elif not arg.startswith("-"):
            out.append(arg)
    return out


def _fail(message: str) -> int:
    print(f"fake_gh: {message}", file=sys.stderr)
    return 1


def main(argv: list[str]) -> int:
    _log(argv)
    state_path = Path(os.environ["FAKE_GH_STATE"])
    state = json.loads(state_path.read_text(encoding="utf-8"))

    def save() -> None:
        state_path.write_text(json.dumps(state), encoding="utf-8")

    if argv[:1] == ["api"] and len(argv) >= 2:
        payload = (state.get("api") or {}).get(argv[1])
        if payload is None:
            return _fail(f"endpoint not found: {argv[1]}")
        print(json.dumps(payload))
        return 0
    if argv[:2] == ["release", "view"]:
        release = state.get("release")
        if not release:
            return _fail("release not found")
        fields = (_opt(argv, "--json") or "").split(",")
        known = {"apiUrl", "assets", "author", "body", "createdAt", "databaseId", "id", "isDraft", "isImmutable",
                 "isPrerelease", "name", "publishedAt", "tagName", "tarballUrl", "targetCommitish", "uploadUrl", "url", "zipballUrl"}
        unknown = [f for f in fields if f and f not in known]
        if unknown:  # mirror real gh, which rejects unknown --json fields
            return _fail(f'Unknown JSON field: "{unknown[0]}"')
        print(json.dumps({f: release.get(f) for f in fields if f}))
        return 0
    if argv[:2] == ["release", "create"]:
        pos = _positionals(argv[2:])
        if len(pos) < 2:
            return _fail("release create requires a tag and asset files")
        state["release"] = {
            "isDraft": "--draft" in argv,
            "name": _opt(argv, "--title"),
            "tagName": pos[0],
            "assets": [{"name": Path(f).name} for f in pos[1:]],
        }
        save()
        return 0
    if argv[:2] == ["release", "upload"]:
        pos = _positionals(argv[2:])
        release = state.get("release")
        if not release:
            return _fail("release not found")
        names = {a["name"] for a in release.get("assets", [])} | {Path(f).name for f in pos[1:]}
        release["assets"] = [{"name": name} for name in sorted(names)]
        save()
        return 0
    if argv[:2] == ["release", "edit"]:
        release = state.get("release")
        if not release:
            return _fail("release not found")
        title = _opt(argv, "--title")
        if title is not None:
            release["name"] = title
        if "--draft=false" in argv:
            release["isDraft"] = False
        save()
        return 0
    if argv[:2] == ["release", "download"]:
        release = state.get("release")
        if not release:
            return _fail("release not found")
        dest = Path(_opt(argv, "--dir") or ".")
        dest.mkdir(parents=True, exist_ok=True)
        for name, src in (release.get("asset_files") or {}).items():
            (dest / name).write_bytes(Path(src).read_bytes())
        return 0
    return _fail(f"unsupported command: {' '.join(argv)}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
