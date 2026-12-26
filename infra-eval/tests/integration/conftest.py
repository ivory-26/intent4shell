"""Shared fixtures for the infra-eval integration smoke tests (issue #20).

By default the fixtures start a local stub backend (uvicorn subprocess with
SQLite feedback storage in a temporary directory). Set ``SMOKE_BASE_URL`` to
run the same tests against an already-running local (Compose) or Modal target.
"""

from __future__ import annotations

import importlib.util
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
READY_TIMEOUT_S = 30.0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _backend_deps_importable() -> bool:
    """Return True when this interpreter can run ``python -m uvicorn backend.app.main:app``."""
    if not (REPO_ROOT / "backend" / "app" / "main.py").is_file():
        return False
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("uvicorn", "fastapi", "starlette", "pydantic")
    )


@dataclass
class StubServer:
    """Local stub backend subprocess backed by a SQLite file on disk."""

    repo_root: Path
    sqlite_path: Path
    log_path: Path
    port: int = field(default_factory=_free_port)
    process: subprocess.Popen[bytes] | None = None
    _log_handle: BinaryIO | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            {
                "INFERENCE_STUB": "true",
                "FEEDBACK_STORAGE": "sqlite",
                "SQLITE_PATH": str(self.sqlite_path),
                "CORS_ORIGINS": "http://localhost:3000",
                "RATE_LIMIT_ENABLED": "false",
                "DOCS_ENABLED": "true",
                "ADMIN_TOKEN": "",
            }
        )
        return env

    def _log_tail(self) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return text[-2000:]

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        self._log_handle = open(self.log_path, "ab")
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--log-level",
            "info",
        ]
        self.process = subprocess.Popen(
            cmd,
            cwd=str(self.repo_root),
            env=self._env(),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
        )
        try:
            self._wait_ready()
        except Exception:
            self.stop()
            raise

    def _wait_ready(self, timeout: float = READY_TIMEOUT_S) -> None:
        deadline = time.monotonic() + timeout
        last = "no response"
        while time.monotonic() < deadline:
            proc = self.process
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(
                    f"stub backend exited early with code {proc.returncode}; "
                    f"log tail:\n{self._log_tail()}"
                )
            try:
                # A fresh client closes its connection first, keeping the server
                # port free of TIME_WAIT entries so restart can rebind the same port.
                with httpx.Client(timeout=2.0, trust_env=False) as client:
                    resp = client.get(f"{self.base_url}/readyz")
                if resp.status_code == 200:
                    return
                last = f"HTTP {resp.status_code}"
            except httpx.HTTPError as exc:
                last = type(exc).__name__
            time.sleep(0.2)
        raise RuntimeError(
            f"stub backend at {self.base_url} not ready after {timeout:.0f}s ({last}); "
            f"log tail:\n{self._log_tail()}"
        )

    def stop(self) -> None:
        proc = self.process
        self.process = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def restart(self) -> None:
        """Stop and start the process again, keeping the same port and SQLITE_PATH."""
        self.stop()
        self.start()


@pytest.fixture(scope="session")
def remote_base_url() -> str:
    """``SMOKE_BASE_URL`` (no trailing slash) or an empty string for local stub mode."""
    return os.environ.get("SMOKE_BASE_URL", "").strip().rstrip("/")


@pytest.fixture(scope="session")
def _local_stub_server(
    remote_base_url: str, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[StubServer | None]:
    if remote_base_url or not _backend_deps_importable():
        yield None
        return
    tmp_dir = tmp_path_factory.mktemp("stub_backend")
    server = StubServer(
        repo_root=REPO_ROOT,
        sqlite_path=tmp_dir / "feedback.db",
        log_path=tmp_dir / "stub_backend.log",
    )
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture(scope="session")
def stub_server(
    remote_base_url: str, _local_stub_server: StubServer | None
) -> StubServer:
    """Local stub server controller; skipped when a remote target is configured."""
    if remote_base_url:
        pytest.skip(f"SMOKE_BASE_URL={remote_base_url} is set; local stub server is not used")
    if _local_stub_server is None:
        pytest.skip("backend dependencies (uvicorn/fastapi) are not importable")
    return _local_stub_server


@pytest.fixture(scope="session")
def base_url(remote_base_url: str, _local_stub_server: StubServer | None) -> str:
    """Target base URL without a trailing slash (remote if SMOKE_BASE_URL is set)."""
    if remote_base_url:
        return remote_base_url
    if _local_stub_server is None:
        pytest.skip("backend dependencies (uvicorn/fastapi) are not importable")
    return _local_stub_server.base_url


@pytest.fixture(scope="session")
def restart_stub_server(stub_server: StubServer) -> Callable[[], None]:
    """Callable that restarts the local stub backend keeping the same SQLITE_PATH."""
    return stub_server.restart


@pytest.fixture(scope="session")
def is_stub(base_url: str) -> bool:
    """True when the target reports ``runtime_mode == "stub"`` on ``/healthz``."""
    with httpx.Client(timeout=10.0, trust_env=False) as client:
        response = client.get(f"{base_url}/healthz")
    response.raise_for_status()
    return response.json().get("runtime_mode") == "stub"


@pytest.fixture(scope="session")
def smoke_origin() -> str:
    """Origin used for CORS checks: ``SMOKE_ORIGIN`` or ``http://localhost:3000``."""
    return os.environ.get("SMOKE_ORIGIN", "").strip() or "http://localhost:3000"
