"""Integration tests for infra-eval/preflight.sh (Issue #20)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "infra-eval" / "preflight.sh"
WINDOWS_SYSTEM_BASH = os.path.normcase(r"C:\Windows\System32\bash.exe")
PREFLIGHT_TIMEOUT_S = 180


def _is_wsl_bash(candidate: str) -> bool:
    """Reject the WSL launcher at C:\\Windows\\System32\\bash.exe."""
    return os.path.normcase(os.path.abspath(candidate)) == WINDOWS_SYSTEM_BASH


def _find_bash() -> str | None:
    candidates: list[str] = []
    env_bash = os.environ.get("BASH", "").strip()
    if env_bash:
        candidates.append(env_bash)
    candidates.append(r"C:\Program Files\Git\bin\bash.exe")
    which = shutil.which("bash")
    if which:
        candidates.append(which)
    for candidate in candidates:
        if _is_wsl_bash(candidate):
            continue
        if Path(candidate).is_file():
            return candidate
    return None


@pytest.fixture(scope="module")
def bash_bin() -> str:
    bash = _find_bash()
    if bash is None:
        pytest.skip("bash not found (set BASH or install Git Bash)")
    return bash


def _run_preflight(
    bash: str, *args: str, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("MODAL_URL", None)
    env.pop("VERCEL_ORIGIN", None)
    env["PYTHON"] = sys.executable
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [bash, SCRIPT.as_posix(), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=PREFLIGHT_TIMEOUT_S,
    )


def test_script_syntax_ok(bash_bin: str) -> None:
    result = subprocess.run(
        [bash_bin, "-n", SCRIPT.as_posix()], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


def test_preflight_passes_against_backend(bash_bin: str, base_url: str, is_stub: bool) -> None:
    args = ["--target", "local", "--base-url", base_url, "--skip-artifacts"]
    if is_stub:
        args.append("--allow-stub")
    result = _run_preflight(bash_bin, *args)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "PREFLIGHT: PASS" in result.stdout
    assert not [line for line in result.stdout.splitlines() if line.startswith("FAIL ")], output
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines and lines[-1].startswith("PREFLIGHT: PASS ("), output


def test_modal_target_without_base_url_exits_2(bash_bin: str) -> None:
    result = _run_preflight(bash_bin, "--target", "modal")
    assert result.returncode == 2
    assert "--base-url" in result.stderr or "MODAL_URL" in result.stderr


def test_modal_target_without_origin_exits_2(bash_bin: str) -> None:
    result = _run_preflight(
        bash_bin, "--target", "modal", "--base-url", "http://127.0.0.1:9", "--skip-artifacts"
    )
    assert result.returncode == 2
    assert "--origin" in result.stderr and "VERCEL_ORIGIN" in result.stderr
    assert result.stdout == ""


def test_modal_target_accepts_origin_from_env(
    bash_bin: str, base_url: str, is_stub: bool
) -> None:
    if not is_stub:
        pytest.skip("requires the local stub backend")
    # --allow-missing-k6 keeps this independent of any local artifacts/reports.
    args = [
        "--target", "modal", "--base-url", base_url, "--skip-artifacts", "--allow-stub",
        "--allow-missing-k6",
    ]
    result = _run_preflight(
        bash_bin, *args, extra_env={"VERCEL_ORIGIN": "http://localhost:3000"}
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "PASS cors - origin http://localhost:3000 allowed exactly" in result.stdout


class _ReportsFakeHandler(BaseHTTPRequestHandler):
    """Fake backend serving a valid /healthz and a configurable set of reports."""

    reports: dict[str, bytes] = {}

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path == "/healthz":
            payload = {
                "status": "ok",
                "contract_version": "1.1.0",
                "runtime_mode": "onnx_int8",
                "active_precision": "onnx_fp32",
                "artifact_sha256": "a" * 64,
                "feedback_storage": "sqlite",
                "commit_sha": "0000000",
            }
            self._send(200, json.dumps(payload).encode("utf-8"))
            return
        prefix = "/v1/reports/"
        if self.path.startswith(prefix) and self.path[len(prefix):] in self.reports:
            self._send(200, self.reports[self.path[len(prefix):]])
        else:
            self._send(404, b'{"error": {"code": "not_found"}}')

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length") or 0)
        if length > 0:
            self.rfile.read(length)
        self.do_GET()

    def _send(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@contextmanager
def _fake_backend(reports: dict[str, bytes]) -> Iterator[str]:
    handler = type("_BoundReportsFakeHandler", (_ReportsFakeHandler,), {"reports": reports})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


REPORT = b'{"contract_version": "1.1.0"}'


def _reports_line(output: str) -> str:
    lines = [
        line for line in output.splitlines()
        if line.startswith(("PASS reports - ", "FAIL reports - ", "SKIP reports - "))
    ]
    assert len(lines) == 1, output
    return lines[0]


@pytest.mark.parametrize(
    ("reports", "target", "extra_args", "expected_prefix"),
    [
        (
            {"eval_summary": REPORT},
            "modal",
            [],
            "FAIL reports - k6_summary missing status=404",
        ),
        (
            {"eval_summary": REPORT},
            "modal",
            ["--allow-missing-k6"],
            "SKIP reports - k6_summary absent (allowed by --allow-missing-k6)",
        ),
        (
            {"eval_summary": REPORT},
            "local",
            [],
            "SKIP reports - k6_summary absent (not required for --target local)",
        ),
        (
            {"eval_summary": REPORT, "k6_summary": REPORT},
            "modal",
            [],
            "PASS reports - eval_summary json keys=1; k6_summary json keys=1",
        ),
        (
            {},
            "modal",
            [],
            "FAIL reports - eval_summary missing status=404",
        ),
        (
            {},
            "modal",
            ["--allow-missing-addendum"],
            "SKIP reports - eval_summary and k6_summary absent (allowed with "
            "--allow-missing-addendum)",
        ),
        (
            {"k6_summary": REPORT},
            "modal",
            ["--allow-missing-addendum"],
            "SKIP reports - eval_summary absent (allowed with --allow-missing-addendum)",
        ),
    ],
)
def test_reports_check_k6_and_eval_summary_states(
    bash_bin: str,
    reports: dict[str, bytes],
    target: str,
    extra_args: list[str],
    expected_prefix: str,
) -> None:
    with _fake_backend(reports) as base_url:
        result = _run_preflight(
            bash_bin, "--target", target, "--base-url", base_url,
            "--origin", "http://localhost:3000", "--skip-artifacts", *extra_args,
        )
    line = _reports_line(result.stdout)
    assert line.startswith(expected_prefix), result.stdout
    # Other endpoints return 404 on the fake backend, so the run exits 1; the
    # reports line itself carries the PASS/FAIL/SKIP verdict under test.
    assert result.returncode == 1
