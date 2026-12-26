"""Unit tests for the Modal deployment wrapper (no network, no Modal credentials)."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import inspect
import logging
import shlex
import socket
import subprocess
import sys
import types
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

modal = pytest.importorskip("modal")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from modal_proto import api_pb2  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
MODAL_APP_PATH = REPO_ROOT / "infra-eval" / "deploy" / "modal_app.py"
BACKEND_APP_DIR = REPO_ROOT / "backend" / "app"
_ENV_KEYS = (
    "MODAL_APP_NAME",
    "MODAL_MIN_CONTAINERS",
    "CORS_ORIGINS",
    "COMMIT_SHA",
    "ARTIFACTS_VOLUME",
    "FEEDBACK_VOLUME",
    "MODAL_SECRET_NAME",
)
_FORBIDDEN_ROOTS = frozenset({"modal", "torch", "transformers"})


def _load_modal_app(monkeypatch: pytest.MonkeyPatch, **env: str | None) -> types.ModuleType:
    """Import modal_app.py by file path under a clean, controlled environment."""
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        if value is not None:
            monkeypatch.setenv(key, value)
    spec = importlib.util.spec_from_file_location("modal_app_under_test", MODAL_APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _unwrap(obj: Any) -> Any:
    """Unwrap synchronicity-wrapped Modal objects to the underlying SDK object."""
    for key, value in vars(obj).items():
        if key.startswith("_sync_original_"):
            return value
    return obj


def _closure_vars(func: Any) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for name, cell in zip(func.__code__.co_freevars, func.__closure__ or ()):
        try:
            values[name] = cell.cell_contents
        except ValueError:
            pass
    return values


def _autoscaler_settings(fn: Any) -> Any:
    """Modal 1.7.1 keeps min/max_containers and scaledown_window in the _load closure."""
    return _closure_vars(_unwrap(fn)._load)["autoscaler_settings"]


def _image_layers(fn: Any) -> list[dict[str, Any]]:
    """Return loader-closure vars for the image chain, outermost layer first."""
    layers: list[dict[str, Any]] = []
    current = _unwrap(_unwrap(fn)._spec.image)
    while True:
        layer = _closure_vars(current._load)
        layers.append(layer)
        if "mount" in layer:
            current = _unwrap(layer["base_image"])
            continue
        base_images = layer.get("base_images") or {}
        if not base_images:
            return layers
        current = _unwrap(next(iter(base_images.values())))


def _dockerfile(layer: dict[str, Any]) -> Any:
    return layer["dockerfile_function"]("2025.06")


def _test_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    return _load_modal_app(monkeypatch, COMMIT_SHA="testsha01")


def test_module_imports_without_network_or_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_ENVIRONMENT"):
        monkeypatch.delenv(key, raising=False)

    def _no_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("modal_app import must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    module = _load_modal_app(monkeypatch)
    assert module.REPO_ROOT == REPO_ROOT
    assert module.app.name == "intentfit"
    renamed = _load_modal_app(monkeypatch, MODAL_APP_NAME="intentfit-staging")
    assert renamed.app.name == "intentfit-staging"


def test_function_spec_options(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _test_module(monkeypatch)
    raw = _unwrap(module.api)
    info = raw._function_info
    assert raw._raw_f.__name__ == "api" and raw._tag == "api"
    assert (info.cpu, info.memory_mib, info.timeout) == (2.0, 4096, 300)
    assert info.nonpreemptible is False and info.regions is None
    assert info.concurrency_info.max_inputs == 32
    assert info.concurrency_info.target_inputs == 20
    assert info.secrets == []
    assert raw._webhook_config.type == api_pb2.WEBHOOK_TYPE_ASGI_APP
    settings = _autoscaler_settings(module.api)
    assert settings.min_containers == 0
    assert settings.max_containers == 1
    assert settings.scaledown_window == 300
    local_state = _unwrap(module.app)._local_state
    assert list(local_state.functions) == ["api"]
    assert local_state.web_endpoints == ["api"]


def test_volume_mounts_read_only_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    original_from_name = modal.Volume.from_name

    def _record(name: str, **kwargs: Any) -> Any:
        calls.append((name, kwargs))
        return original_from_name(name, **kwargs)

    monkeypatch.setattr(modal.Volume, "from_name", staticmethod(_record))
    module = _test_module(monkeypatch)
    volumes = _unwrap(module.api)._function_info.volumes
    assert set(volumes) == {"/artifacts", "/feedback"}
    assert (volumes["/artifacts"].name, volumes["/artifacts"].read_only) == (
        "banking77-artifacts",
        True,
    )
    assert (volumes["/feedback"].name, volumes["/feedback"].read_only) == (
        "banking77-feedback",
        False,
    )
    lookup = dict(calls)
    assert lookup["banking77-artifacts"] == {}  # no create_if_missing: fail loudly
    assert lookup["banking77-feedback"] == {"create_if_missing": True}

    custom = _load_modal_app(
        monkeypatch,
        COMMIT_SHA="testsha01",
        ARTIFACTS_VOLUME="custom-artifacts",
        FEEDBACK_VOLUME="custom-feedback",
    )
    custom_volumes = _unwrap(custom.api)._function_info.volumes
    assert custom_volumes["/artifacts"].name == "custom-artifacts"
    assert custom_volumes["/feedback"].name == "custom-feedback"
    assert custom.CONTAINER_ENV["FEEDBACK_VOLUME"] == "custom-feedback"


def test_container_env_values_and_image_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _test_module(monkeypatch)
    env = module.CONTAINER_ENV
    expected = {
        "INFERENCE_STUB": "false",
        "RUNTIME_MODE": "auto",
        "ARTIFACTS_DIR": "/artifacts",
        "CONTRACTS_DIR": "/root/contracts",
        "FEEDBACK_STORAGE": "sqlite",
        "SQLITE_PATH": "/feedback/feedback.db",
        "SQLITE_JOURNAL_MODE": "DELETE",
        "STORE_TEXT": "false",
        "RATE_LIMIT_ENABLED": "true",
        "TRUST_PROXY_HEADERS": "false",
        "OTEL_ENABLED": "false",
        "DOCS_ENABLED": "true",
        "CORS_ORIGINS": "http://localhost:3000,http://localhost:5173",
        "COMMIT_SHA": "testsha01",
    }
    for key, value in expected.items():
        assert env[key] == value
    assert "ADMIN_TOKEN" not in env and "TEXT_HASH_SALT" not in env

    parsed_env: dict[str, str] = {}
    for layer in _image_layers(module.api):
        if "dockerfile_function" not in layer:
            continue
        for command in _dockerfile(layer).commands:
            if command.startswith("ENV "):
                tokens = shlex.split(command)
                key, value = tokens[1].split("=", 1)
                parsed_env[key] = value
    assert parsed_env == env


def test_image_mounts_ignore_and_pinned_requirements(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _test_module(monkeypatch)
    layers = _image_layers(module.api)
    # add_local_* must be the last image steps: the two outermost layers are mounts.
    assert "mount" in layers[0] and "mount" in layers[1]
    assert all("mount" not in layer for layer in layers[2:])
    mounts = {str(layer["mount"]._entries[0].remote_path): layer["mount"]._entries[0]
              for layer in layers if "mount" in layer}
    assert set(mounts) == {"/root/backend", "/root/contracts"}

    backend_entry = mounts["/root/backend"]
    assert Path(backend_entry.local_dir).resolve() == (REPO_ROOT / "backend").resolve()
    assert backend_entry.remote_path == PurePosixPath("/root/backend")
    ignore = backend_entry.ignore
    for excluded in (
        "tests/test_app.py",
        "app/__pycache__/main.cpython-311.pyc",
        "Dockerfile",
        "Dockerfile.bench",
        "requirements.prod.txt",
        "requirements.dev.txt",
        ".dockerignore",
        "app/main.pyc",
    ):
        assert ignore(Path(excluded)) is True, excluded
    assert ignore(Path("app/main.py")) is False
    assert ignore(Path("__init__.py")) is False

    contracts_entry = mounts["/root/contracts"]
    assert Path(contracts_entry.local_dir).resolve() == (REPO_ROOT / "contracts").resolve()
    assert contracts_entry.remote_path == PurePosixPath("/root/contracts")

    req_path = REPO_ROOT / "backend" / "requirements.prod.txt"
    assert req_path.is_file()
    assert any(c.startswith("ENV ") for c in _dockerfile(layers[2]).commands)
    pip_layers = [
        layer for layer in layers
        if "dockerfile_function" in layer
        and any("--requirements" in c for c in _dockerfile(layer).commands)
    ]
    assert len(pip_layers) == 1
    pip_spec = _dockerfile(pip_layers[0])
    assert list(pip_spec.context_files.values()) == [str(req_path)]
    assert not any("torch" in c or "transformers" in c for c in pip_spec.commands)
    assert any(
        c.startswith("FROM python:3.11")
        for layer in layers if "dockerfile_function" in layer
        for c in _dockerfile(layer).commands
    )


def test_normalize_cors_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _test_module(monkeypatch)
    default = "http://localhost:3000,http://localhost:5173"
    assert module.normalize_cors_origins(None) == default
    assert module.normalize_cors_origins("") == default
    assert module.normalize_cors_origins(" https://intentfit.vercel.app/ ") == "https://intentfit.vercel.app"
    assert (
        module.normalize_cors_origins(
            "https://a.vercel.app/, http://localhost:5173/, https://a.vercel.app"
        )
        == "https://a.vercel.app,http://localhost:5173"
    )
    once = module.normalize_cors_origins("https://intentfit.vercel.app/")
    assert module.normalize_cors_origins(once) == once  # idempotent re-normalization
    for bad in (
        "*", "https://a.vercel.app, *", "https://*.vercel.app", "ftp://example.com",
        "https://a.vercel.app/path", "not-an-origin", ",",
    ):
        with pytest.raises(ValueError):
            module.normalize_cors_origins(bad)


def test_cors_env_override_rejection_and_reevaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_modal_app(
        monkeypatch, COMMIT_SHA="testsha01", CORS_ORIGINS="https://intentfit.vercel.app/"
    )
    assert module.CONTAINER_ENV["CORS_ORIGINS"] == "https://intentfit.vercel.app"
    # Re-evaluating inside the container (env already normalized) yields identical values.
    again = _load_modal_app(
        monkeypatch, COMMIT_SHA="testsha01", CORS_ORIGINS=module.CONTAINER_ENV["CORS_ORIGINS"]
    )
    assert again.CONTAINER_ENV == module.CONTAINER_ENV
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        _load_modal_app(monkeypatch, COMMIT_SHA="testsha01", CORS_ORIGINS="*")


def test_min_containers_override_and_hard_max(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_modal_app(monkeypatch, COMMIT_SHA="testsha01", MODAL_MIN_CONTAINERS="1")
    settings = _autoscaler_settings(module.api)
    assert settings.min_containers == 1 and settings.max_containers == 1
    assert module.parse_min_containers("0") == 0
    assert module.parse_min_containers(None) == 0
    assert module.parse_min_containers("") == 0

    # max_containers is hard-coded, never read from an env var.
    module = _load_modal_app(
        monkeypatch, COMMIT_SHA="testsha01", MODAL_MAX_CONTAINERS="10", MAX_CONTAINERS="10"
    )
    assert _autoscaler_settings(module.api).max_containers == 1
    assert module.MAX_CONTAINERS == 1


@pytest.mark.parametrize("raw", ["2", "-1", "yes", "1.0", "true"])
def test_invalid_min_containers_rejected_at_import(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    with pytest.raises(ValueError, match="MODAL_MIN_CONTAINERS"):
        _load_modal_app(monkeypatch, COMMIT_SHA="testsha01", MODAL_MIN_CONTAINERS=raw)


def test_commit_sha_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _test_module(monkeypatch)
    assert module.resolve_commit_sha({"COMMIT_SHA": "  abc123  "}) == "abc123"
    assert module.CONTAINER_ENV["COMMIT_SHA"] == "testsha01"

    def _is_sha_or_unknown(value: str) -> bool:
        return value == "unknown" or (
            len(value) == 40 and all(ch in "0123456789abcdef" for ch in value)
        )

    assert _is_sha_or_unknown(module.resolve_commit_sha({}))
    assert _is_sha_or_unknown(_load_modal_app(monkeypatch).CONTAINER_ENV["COMMIT_SHA"])
    failed = subprocess.CompletedProcess(args=[], returncode=128, stdout="", stderr="no git")
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: failed)
    assert module.resolve_commit_sha({}) == "unknown"
    ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="deadbeef\n", stderr="")
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: ok)
    assert module.resolve_commit_sha({}) == "deadbeef"

    def _raise(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(module.subprocess, "run", _raise)
    assert module.resolve_commit_sha({}) == "unknown"
    # Outside a local Modal process (inside the container) git is never invoked.
    monkeypatch.setattr(modal, "is_local", lambda: False)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("git ran"))
    assert module.resolve_commit_sha({}) == "unknown"


def test_secret_attached_only_when_env_set(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _test_module(monkeypatch)
    assert _unwrap(module.api)._function_info.secrets == []
    assert module.SECRET_NAME is None
    module = _load_modal_app(
        monkeypatch, COMMIT_SHA="testsha01", MODAL_SECRET_NAME="intentfit-modal-secrets"
    )
    assert module.SECRET_NAME == "intentfit-modal-secrets"
    secrets = _unwrap(module.api)._function_info.secrets
    assert len(secrets) == 1 and "intentfit-modal-secrets" in secrets[0]
    assert "ADMIN_TOKEN" not in module.CONTAINER_ENV


def test_module_load_does_not_import_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    tree = ast.parse(MODAL_APP_PATH.read_text(encoding="utf-8"))
    top_level_imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.append(node.module)
    assert not any(n == "backend" or n.startswith("backend.") for n in top_level_imports)

    for name in ("backend", "backend.app", "backend.app.main"):
        monkeypatch.setitem(sys.modules, name, None)  # any import now raises ImportError
    module = _test_module(monkeypatch)
    assert callable(module.create_web_app)


class _FakeStore:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.callbacks: list[Any] = []

    def register_after_write(self, callback: Any) -> None:
        self.events.append("register")
        self.callbacks.append(callback)


def _tiny_app(store: Any, events: list[str]) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        events.append("startup")
        application.state.prediction_store = store
        try:
            yield
        finally:
            events.append("shutdown")

    app = FastAPI(lifespan=lifespan)

    @app.get("/ping")
    def ping() -> dict[str, bool]:
        return {"ok": True}

    return app


def test_install_volume_commit_hook_registers_and_commits(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _test_module(monkeypatch)
    events: list[str] = []

    async def fake_commit() -> None:
        events.append("commit")

    store = _FakeStore(events)
    app = _tiny_app(store, events)
    module.install_volume_commit_hook(app, fake_commit)
    assert store.callbacks == []
    with TestClient(app) as client:
        assert client.get("/ping").status_code == 200
        assert len(store.callbacks) == 1
        callback = store.callbacks[0]
        assert inspect.iscoroutinefunction(callback)
        asyncio.run(callback())
        assert events.count("commit") == 1
    # Final best-effort commit runs after the original lifespan shut down.
    assert events[-2:] == ["shutdown", "commit"]
    assert app._volume_commit_hook_installed is True
    module.install_volume_commit_hook(app, fake_commit)  # idempotent: no stacked wrapper
    with TestClient(app) as client:
        assert client.get("/ping").status_code == 200
        assert len(store.callbacks) == 2  # one registration per startup


def test_install_volume_commit_hook_swallows_commit_errors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    module = _test_module(monkeypatch)
    events: list[str] = []

    async def failing_commit() -> None:
        events.append("commit-attempt")
        raise RuntimeError("volume unavailable")

    store = _FakeStore(events)
    app = _tiny_app(store, events)
    module.install_volume_commit_hook(app, failing_commit)
    with caplog.at_level(logging.WARNING, logger="intentfit.modal"):
        with TestClient(app) as client:
            assert client.get("/ping").status_code == 200
            asyncio.run(store.callbacks[0]())
    assert events.count("commit-attempt") == 2  # after-write callback + shutdown commit
    assert any("commit failed" in record.getMessage() for record in caplog.records)


def test_install_volume_commit_hook_noop_without_store(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _test_module(monkeypatch)
    events: list[str] = []

    async def fake_commit() -> None:
        events.append("commit")

    app = _tiny_app(None, events)
    module.install_volume_commit_hook(app, fake_commit)
    with TestClient(app) as client:
        assert client.get("/ping").status_code == 200
    assert events == ["startup", "shutdown"]


def test_create_web_app_returns_module_level_backend_app(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _test_module(monkeypatch)
    events: list[str] = []
    fake_app = _tiny_app(None, events)
    fake_main = types.ModuleType("backend.app.main")
    fake_main.app = fake_app  # type: ignore[attr-defined]
    for name in ("backend", "backend.app"):
        pkg = types.ModuleType(name)
        pkg.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, pkg)
    monkeypatch.setitem(sys.modules, "backend.app.main", fake_main)

    web_app = module.create_web_app()
    assert web_app is fake_app
    assert fake_app._volume_commit_hook_installed is True
    with TestClient(web_app):
        pass
    assert events == ["startup", "shutdown"]


def test_backend_app_never_imports_modal_or_torch() -> None:
    violations: list[str] = []
    for py_file in sorted(BACKEND_APP_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name.split(".", 1)[0] in _FORBIDDEN_ROOTS:
                    violations.append(f"{py_file.name}:{node.lineno}: {name}")
    assert violations == []


def test_resolve_repo_root_handles_shallow_container_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = _load_modal_app(monkeypatch)
    deep = tmp_path / "repo" / "infra-eval" / "deploy" / "modal_app.py"
    assert module.resolve_repo_root(deep) == (tmp_path / "repo").resolve()
    # Modal places the wrapper at /root/modal_app.py; parents[2] would raise IndexError.
    shallow = Path(Path.cwd().anchor) / "modal_app.py"
    assert module.resolve_repo_root(shallow) == shallow.resolve().parent