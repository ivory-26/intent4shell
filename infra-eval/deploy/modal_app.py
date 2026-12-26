"""Modal deployment wrapper for the IntentFit routing API (thin wrapper only).

All application logic lives in ``backend/app/``; this module only builds the Modal
image/function, mounts Volumes and attaches the feedback Volume commit hook. This is
the only place in the repository that imports ``modal`` (never ``backend/app/``).

Deploy from any directory, after the artifacts Volume has been populated::

    infra-eval/deploy/upload_artifacts.sh
    modal deploy infra-eval/deploy/modal_app.py

Notes:
- ``banking77-artifacts`` is mounted read-only and never created here, so deploy
  fails loudly if artifacts were not uploaded first. ``banking77-feedback`` is
  mounted read-write and created if missing.
- ``CORS_ORIGINS`` must contain the exact Vercel production origin (scheme + host,
  no trailing slash, no ``*``), e.g.
  ``CORS_ORIGINS="https://<app>.vercel.app" modal deploy infra-eval/deploy/modal_app.py``.
  Defaults to the local dev origins when unset.
- ``max_containers=1`` is fixed for single-writer SQLite safety. ``min_containers``
  is 0 by default; flip it for the Saturday evaluation window with
  ``MODAL_MIN_CONTAINERS=1 modal deploy infra-eval/deploy/modal_app.py`` (09:00 IST)
  and redeploy with ``MODAL_MIN_CONTAINERS=0`` after 14:50 IST.
- Optional deploy-time env: ``MODAL_APP_NAME`` (default ``intentfit``),
  ``ARTIFACTS_VOLUME`` / ``FEEDBACK_VOLUME`` (default ``banking77-artifacts`` /
  ``banking77-feedback``), ``COMMIT_SHA`` (default: git HEAD of the repo, else
  ``unknown``), and ``MODAL_SECRET_NAME`` (attach an existing Modal Secret holding
  ``ADMIN_TOKEN`` / ``TEXT_HASH_SALT``; never put secrets in plain env).
"""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import modal

def resolve_repo_root(module_file: str | Path) -> Path:
    """Repo root two levels above ``infra-eval/deploy/``; inside the container the module
    sits at ``/root/modal_app.py`` (too shallow), where local paths are unused anyway."""
    here = Path(module_file).resolve()
    return here.parents[2] if len(here.parents) > 2 else here.parent


REPO_ROOT = resolve_repo_root(__file__)

APP_NAME = (os.environ.get("MODAL_APP_NAME") or "").strip() or "intentfit"

ARTIFACTS_MOUNT = "/artifacts"
FEEDBACK_MOUNT = "/feedback"
CONTRACTS_REMOTE = "/root/contracts"
BACKEND_REMOTE = "/root/backend"
DEFAULT_ARTIFACTS_VOLUME = "banking77-artifacts"
DEFAULT_FEEDBACK_VOLUME = "banking77-feedback"
DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://localhost:5173"
MIN_CONTAINERS_DEFAULT = 0
MAX_CONTAINERS = 1
SCALEDOWN_WINDOW = 300
TIMEOUT_SECONDS = 300
CPU = 2.0
MEMORY_MIB = 4096
MAX_INPUTS = 32
TARGET_INPUTS = 20
# Modal uses dockerignore-style (moby) patterns anchored at the local dir root,
# so nested files need "**/" patterns: `__pycache__` alone would only match root.
BACKEND_IGNORE = ["tests", "**/__pycache__", "Dockerfile*", "requirements*", ".dockerignore", "**/*.pyc"]

_LOGGER = logging.getLogger("intentfit.modal")


def normalize_cors_origins(raw: str | None) -> str:
    """Validate/normalize CORS_ORIGINS: explicit http(s) origins, no '*', no trailing slash."""
    value = (raw or "").strip() or DEFAULT_CORS_ORIGINS
    origins: list[str] = []
    for part in value.split(","):
        candidate = part.strip()
        if not candidate:
            continue
        if "*" in candidate:
            raise ValueError("CORS_ORIGINS must list explicit origins; '*' is not allowed.")
        candidate = candidate.rstrip("/")
        parsed = urlsplit(candidate)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise ValueError(
                f"CORS_ORIGINS entry must be an explicit http(s) origin: {part.strip()!r}"
            )
        if parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise ValueError(
                f"CORS_ORIGINS entry must be scheme://host[:port] with no path: {part.strip()!r}"
            )
        origin = f"{parsed.scheme.lower()}://{parsed.netloc}"
        if origin not in origins:
            origins.append(origin)
    if not origins:
        raise ValueError("CORS_ORIGINS must contain at least one explicit http(s) origin.")
    return ",".join(origins)


def parse_min_containers(raw: str | None) -> int:
    """Return ``MODAL_MIN_CONTAINERS`` (only 0 or 1); ``max_containers`` is fixed at 1."""
    value = (raw or "").strip()
    if not value:
        return MIN_CONTAINERS_DEFAULT
    if value not in {"0", "1"}:
        raise ValueError(
            f"MODAL_MIN_CONTAINERS must be '0' or '1' (got {raw!r}); "
            f"max_containers is fixed at {MAX_CONTAINERS} for single-writer SQLite safety."
        )
    return int(value)


def _volume_name(env_key: str, default: str, environ: Mapping[str, str]) -> str:
    return (environ.get(env_key) or "").strip() or default


def resolve_commit_sha(environ: Mapping[str, str] | None = None) -> str:
    """Return ``COMMIT_SHA`` from env, else full git HEAD of ``REPO_ROOT``, else ``unknown``."""
    src = os.environ if environ is None else environ
    explicit = (src.get("COMMIT_SHA") or "").strip()
    if explicit:
        return explicit
    if not modal.is_local():
        return "unknown"
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "unknown"


def build_container_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build the non-secret container env, reading the deploying shell env first."""
    src = os.environ if environ is None else environ
    return {
        "INFERENCE_STUB": "false",
        "RUNTIME_MODE": "auto",
        "ARTIFACTS_DIR": ARTIFACTS_MOUNT,
        "CONTRACTS_DIR": CONTRACTS_REMOTE,
        "FEEDBACK_STORAGE": "sqlite",
        "SQLITE_PATH": f"{FEEDBACK_MOUNT}/feedback.db",
        "SQLITE_JOURNAL_MODE": "DELETE",
        "STORE_TEXT": "false",
        "RATE_LIMIT_ENABLED": "true",
        "TRUST_PROXY_HEADERS": "false",
        "OTEL_ENABLED": "false",
        "DOCS_ENABLED": "true",
        "CORS_ORIGINS": normalize_cors_origins(src.get("CORS_ORIGINS")),
        "COMMIT_SHA": resolve_commit_sha(src),
        # Keep in-container Volume.from_name(...) aligned with the mounted volumes.
        "ARTIFACTS_VOLUME": _volume_name("ARTIFACTS_VOLUME", DEFAULT_ARTIFACTS_VOLUME, src),
        "FEEDBACK_VOLUME": _volume_name("FEEDBACK_VOLUME", DEFAULT_FEEDBACK_VOLUME, src),
    }


ARTIFACTS_VOLUME_NAME = _volume_name("ARTIFACTS_VOLUME", DEFAULT_ARTIFACTS_VOLUME, os.environ)
FEEDBACK_VOLUME_NAME = _volume_name("FEEDBACK_VOLUME", DEFAULT_FEEDBACK_VOLUME, os.environ)
MIN_CONTAINERS = parse_min_containers(os.environ.get("MODAL_MIN_CONTAINERS"))
CONTAINER_ENV = build_container_env()
SECRET_NAME = (os.environ.get("MODAL_SECRET_NAME") or "").strip() or None

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(requirements=[str(REPO_ROOT / "backend" / "requirements.prod.txt")])
    .env(CONTAINER_ENV)
    # add_local_* must stay last: Modal mounts local dirs when the container starts.
    .add_local_dir(REPO_ROOT / "backend", remote_path=BACKEND_REMOTE, ignore=BACKEND_IGNORE)
    .add_local_dir(REPO_ROOT / "contracts", remote_path=CONTRACTS_REMOTE)
)

# Artifacts Volume is read-only and never created here: deploy fails if it is missing.
artifacts_volume = modal.Volume.from_name(ARTIFACTS_VOLUME_NAME).read_only()
feedback_volume = modal.Volume.from_name(FEEDBACK_VOLUME_NAME, create_if_missing=True)

_SECRETS = [modal.Secret.from_name(SECRET_NAME)] if SECRET_NAME else []


def install_volume_commit_hook(web_app: Any, commit: Callable[[], Awaitable[None]]) -> None:
    """Wrap ``web_app.router.lifespan_context`` to commit the feedback Volume.

    After the backend lifespan startup has created ``app.state.prediction_store``,
    register the async after-write callback via ``store.register_after_write(...)``;
    also commit once on shutdown, after the original lifespan has flushed and closed
    SQLite. Commit errors are logged and swallowed; a missing store is a no-op.
    Plain function (no modal dependency) so it can be unit-tested.
    """
    if getattr(web_app, "_volume_commit_hook_installed", False):
        return
    original_lifespan = web_app.router.lifespan_context

    @asynccontextmanager
    async def lifespan_with_volume_commit(application: Any) -> AsyncIterator[Any]:
        commit_cb: Callable[[], Awaitable[None]] | None = None
        try:
            async with original_lifespan(application) as state:
                store = getattr(application.state, "prediction_store", None)
                if store is not None:

                    async def _commit() -> None:
                        try:
                            await commit()
                        except Exception:
                            _LOGGER.warning("feedback Volume commit failed", exc_info=True)

                    # Runs on the lifespan's running loop, so PredictionStore binds to
                    # this loop and schedules the async commit without blocking it.
                    store.register_after_write(_commit)
                    commit_cb = _commit
                yield state
        finally:
            if commit_cb is not None:
                await commit_cb()

    web_app.router.lifespan_context = lifespan_with_volume_commit
    web_app._volume_commit_hook_installed = True


def create_web_app() -> Any:
    """Return the backend ASGI app with the feedback Volume commit hook installed.

    Uses the module-level ``backend.app.main.app`` (already built by ``create_app()``)
    instead of calling ``create_app()`` again so only one InferenceEngine exists; the
    import stays lazy so this module imports with only ``modal`` installed.
    """
    from backend.app.main import app as web_app

    install_volume_commit_hook(web_app, feedback_volume.commit.aio)
    return web_app


@app.function(
    image=image,
    volumes={ARTIFACTS_MOUNT: artifacts_volume, FEEDBACK_MOUNT: feedback_volume},
    cpu=CPU,
    memory=MEMORY_MIB,
    max_containers=MAX_CONTAINERS,
    min_containers=MIN_CONTAINERS,
    scaledown_window=SCALEDOWN_WINDOW,
    timeout=TIMEOUT_SECONDS,
    secrets=_SECRETS,
)
@modal.concurrent(max_inputs=MAX_INPUTS, target_inputs=TARGET_INPUTS)
@modal.asgi_app()
def api() -> Any:
    """ASGI factory invoked by Modal inside the container; returns the FastAPI app."""
    return create_web_app()
