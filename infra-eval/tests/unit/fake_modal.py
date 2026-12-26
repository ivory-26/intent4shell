#!/usr/bin/env python3
"""Fake ``modal`` CLI for upload_artifacts.sh unit tests (Issue #20).

Emulates the subset of the Modal 1.7.1 CLI used by the upload script:

- ``modal --version``
- ``modal profile current``
- ``modal volume list --json``
- ``modal volume create NAME``
- ``modal volume get VOL REMOTE [LOCAL] [--force]``
- ``modal volume put [-f|--force] VOL LOCAL [REMOTE]``
- ``modal volume ls VOL [PATH] [--json]``

State: ``$FAKE_MODAL_ROOT/volumes/<name>/`` holds each volume's files. Every
invocation's argv is appended as one JSON line to ``$FAKE_MODAL_LOG``.
``FAKE_MODAL_UNAUTH=1`` makes the auth/API commands fail.

Mirrored 1.7.1 semantics: a REMOTE_PATH ending in "/" gets basename(LOCAL)
appended before uploading (so ``put VOL ./artifacts /`` targets ``/artifacts``
on the volume, not the root); directories upload their CONTENTS under the
remote path; a put without ``--force`` fails atomically if any target already
exists; ``--force`` never deletes other remote files; ``get`` of a missing
remote path fails non-zero and refuses to overwrite an existing local path
without ``--force``; ``ls --json`` uses the real JSON keys (filename, type,
created_modified, size) with paths relative to the volume root.
"""

from __future__ import annotations

import json
import os
import posixpath
import shutil
import sys
from pathlib import Path

VERSION_TEXT = "modal client version: 1.7.1"
TIMESTAMP = "2026-01-01 00:00:00+00:00"


def _log(argv: list[str]) -> None:
    log_path = os.environ.get("FAKE_MODAL_LOG")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(argv) + "\n")


def _err(message: str) -> int:
    print(f"Error: {message}", file=sys.stderr)
    return 1


def _unauth() -> bool:
    return os.environ.get("FAKE_MODAL_UNAUTH", "") not in ("", "0")


def _volumes_root() -> Path:
    root = os.environ.get("FAKE_MODAL_ROOT")
    if not root:
        raise SystemExit(_err("fake_modal: FAKE_MODAL_ROOT is not set"))
    return Path(root) / "volumes"


def _volume_dir(name: str) -> Path:
    return _volumes_root() / name


def _normalize_remote(remote: str) -> str:
    """Return the volume-root-relative POSIX path for a remote path argument."""
    norm = posixpath.normpath(posixpath.join("/", remote.replace("\\", "/")))
    return "" if norm == "/" else norm.lstrip("/")


def _split_options(args: list[str], flags: dict[str, str]) -> tuple[list[str], set[str]]:
    """Split argv into positionals and recognised option names."""
    positionals: list[str] = []
    seen: set[str] = set()
    for arg in args:
        if arg in flags:
            seen.add(flags[arg])
        elif arg.startswith("-") and arg != "-":
            raise ValueError(arg)
        else:
            positionals.append(arg)
    return positionals, seen


def _cmd_list(args: list[str]) -> int:
    try:
        positionals, seen = _split_options(args, {"--json": "json"})
    except ValueError as exc:
        return _err(f"unexpected option for volume list: {exc}")
    if positionals:
        return _err(f"unexpected argument for volume list: {positionals[0]}")
    root = _volumes_root()
    names = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if "json" in seen:
        rows = [{"name": n, "created_at": TIMESTAMP, "created_by": "fake"} for n in names]
        print(json.dumps(rows))
    else:
        for name in names:
            print(name)
    return 0


def _cmd_create(args: list[str]) -> int:
    if len(args) != 1 or args[0].startswith("-"):
        return _err("Usage: modal volume create [OPTIONS] NAME")
    name = args[0]
    volume = _volume_dir(name)
    if volume.exists():
        return _err(f"Volume '{name}' already exists")
    _volumes_root().mkdir(parents=True, exist_ok=True)
    volume.mkdir()
    print(f"Created Volume '{name}' in environment 'main'.")
    return 0


def _cmd_get(args: list[str]) -> int:
    try:
        positionals, seen = _split_options(args, {"-f": "force", "--force": "force"})
    except ValueError as exc:
        return _err(f"unexpected option for volume get: {exc}")
    if not 2 <= len(positionals) <= 3:
        return _err("Usage: modal volume get [OPTIONS] VOLUME_NAME REMOTE_PATH [LOCAL_DESTINATION]")
    volume_name, remote_arg = positionals[0], positionals[1]
    local_arg = positionals[2] if len(positionals) == 3 else "."
    volume = _volume_dir(volume_name)
    if not volume.is_dir():
        return _err(f"Volume '{volume_name}' not found")
    rel = _normalize_remote(remote_arg)
    source = volume / rel if rel else volume
    if not rel or not source.is_file():
        return _err(f"Remote file not found in volume '{volume_name}': {remote_arg}")
    destination = Path(local_arg)
    target = destination / posixpath.basename(rel) if destination.is_dir() else destination
    if target.exists() and "force" not in seen:
        return _err(f"Output path '{target}' already exists. Use --force to overwrite")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print("Finished downloading files to local!")
    return 0


def _cmd_put(args: list[str]) -> int:
    try:
        positionals, seen = _split_options(
            args, {"-f": "force", "--force": "force"}
        )
    except ValueError as exc:
        return _err(f"unexpected option for volume put: {exc}")
    if not 2 <= len(positionals) <= 3:
        return _err("Usage: modal volume put [OPTIONS] VOLUME_NAME LOCAL_PATH [REMOTE_PATH]")
    volume_name, local_arg = positionals[0], positionals[1]
    remote_arg = positionals[2] if len(positionals) == 3 else "/"
    volume = _volume_dir(volume_name)
    if not volume.is_dir():
        return _err(f"Volume '{volume_name}' not found")
    local = Path(local_arg)
    if not local.exists():
        return _err(f"Local path does not exist: {local_arg}")
    # modal 1.7.1 (modal/cli/volume.py, put): a REMOTE_PATH ending in "/"
    # gets basename(LOCAL_PATH) appended before uploading.
    if remote_arg.endswith("/"):
        remote_arg = remote_arg + os.path.basename(local_arg)
    uploads: list[tuple[Path, str]] = []
    if local.is_dir():
        remote_root = _normalize_remote(remote_arg)
        for sub in sorted(local.rglob("*")):
            if not sub.is_file():
                continue
            rel_local = sub.relative_to(local).as_posix()
            target = f"{remote_root}/{rel_local}" if remote_root else rel_local
            uploads.append((sub, target))
    else:
        target = _normalize_remote(remote_arg)
        if not target:
            return _err("remote path for a file upload must name a file")
        uploads.append((local, target))
    existing = sorted(t for _, t in uploads if (volume / t).exists())
    if existing and "force" not in seen:
        return _err("Duplicate file or directory: " + ", ".join(existing))
    for source, target in uploads:
        dest = volume / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    kind = "directory" if local.is_dir() else "file"
    print(f"Uploaded {kind} '{local_arg}' to '{remote_arg}'")
    return 0


def _cmd_ls(args: list[str]) -> int:
    try:
        positionals, seen = _split_options(args, {"--json": "json"})
    except ValueError as exc:
        return _err(f"unexpected option for volume ls: {exc}")
    if not 1 <= len(positionals) <= 2:
        return _err("Usage: modal volume ls [OPTIONS] VOLUME_NAME [PATH]")
    volume_name = positionals[0]
    path_arg = positionals[1] if len(positionals) == 2 else "/"
    volume = _volume_dir(volume_name)
    if not volume.is_dir():
        return _err(f"Volume '{volume_name}' not found")
    rel_dir = _normalize_remote(path_arg)
    base = volume / rel_dir if rel_dir else volume
    if not base.is_dir():
        return _err(f"Path not found in volume '{volume_name}': {path_arg}")
    entries = []
    for child in sorted(base.iterdir(), key=lambda p: p.name):
        rel = f"{rel_dir}/{child.name}" if rel_dir else child.name
        is_dir = child.is_dir()
        entries.append(
            {
                "filename": rel,
                "type": "dir" if is_dir else "file",
                "created_modified": TIMESTAMP,
                "size": 0 if is_dir else child.stat().st_size,
            }
        )
    if "json" in seen:
        print(json.dumps(entries))
    else:
        for entry in entries:
            print(entry["filename"])
    return 0


def main(argv: list[str]) -> int:
    _log(argv)
    if argv in (["--version"], ["-V"]):
        print(VERSION_TEXT)
        return 0
    if argv == ["profile", "current"]:
        if _unauth():
            return _err("No Modal profile configured. Run `modal setup` to get started.")
        print("default")
        return 0
    if argv[:1] == ["volume"] and len(argv) >= 2:
        if _unauth():
            return _err("Token missing or invalid. Run `modal setup` to authenticate.")
        handlers = {
            "list": _cmd_list,
            "create": _cmd_create,
            "get": _cmd_get,
            "put": _cmd_put,
            "ls": _cmd_ls,
        }
        handler = handlers.get(argv[1])
        if handler is None:
            return _err(f"unknown volume subcommand: {argv[1]}")
        return handler(argv[2:])
    return _err(f"fake_modal: unsupported command: {' '.join(argv)}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
