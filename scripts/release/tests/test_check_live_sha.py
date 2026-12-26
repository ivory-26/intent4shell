"""Tests for scripts/release/check_live_sha.py (Issue #25)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "release" / "check_live_sha.py"
_spec = importlib.util.spec_from_file_location("check_live_sha_under_test", SCRIPT)
assert _spec is not None and _spec.loader is not None
cls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cls)

SHA_A = "a1b2c3d4e5" * 4  # 40 hex chars; the UI header shows SHA_A[:10]
SHA_B = "b" * 40
ONNX_TUNED = hashlib.sha256(b"tuned-onnx").hexdigest()
ONNX_BASE = hashlib.sha256(b"baseline-onnx").hexdigest()
POLICY_SHA = hashlib.sha256(b"policy-json").hexdigest()
MANIFEST_TEXT = (
    f"{POLICY_SHA}  policy/routing_policy.tuned.json\n"
    f"{ONNX_TUNED}  models/tuned/onnx/model_fp32.onnx\n"
    f"{ONNX_BASE}  models/baseline/onnx/model_fp32.onnx\n"
)
README_OK = f"# Demo\n\nFreeze commit: `{SHA_A}`\n"

class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        state = self.server.state  # type: ignore[attr-defined]
        with state["lock"]:
            state["paths"].append(self.path)
            queue = state["routes"].get(self.path)
            if queue is None:
                resp = {"status": 404, "body": "not found", "content_type": "text/plain"}
            else:
                resp = queue.pop(0) if len(queue) > 1 else queue[0]
        body = resp["body"] if isinstance(resp["body"], bytes) else resp["body"].encode("utf-8")
        self.send_response(resp["status"])
        self.send_header("Content-Type", resp.get("content_type", "application/json"))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass

@pytest.fixture
def serve():
    servers: list[tuple[ThreadingHTTPServer, threading.Thread]] = []

    def _serve(routes: dict[str, list[dict]]) -> tuple[str, dict]:
        state = {"routes": {key: list(value) for key, value in routes.items()}, "paths": [], "lock": threading.Lock()}
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        httpd.state = state  # type: ignore[attr-defined]
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        servers.append((httpd, thread))
        return f"http://127.0.0.1:{httpd.server_address[1]}", state

    yield _serve
    for httpd, thread in servers:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)

@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_URLS", raising=False)
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})

def resp(body: str = "", status: int = 200, content_type: str = "application/json") -> dict:
    return {"status": status, "body": body, "content_type": content_type}

def ok(payload: dict) -> dict:
    return resp(json.dumps(payload))

def run(capsys, *args: str) -> tuple[int, str, str]:
    code = cls.main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err

def run_json(capsys, *args: str) -> tuple[int, dict, str]:
    code, out, err = run(capsys, *args, "--json")
    return code, json.loads(out), err

def readme(tmp_path: Path, text: str | None = README_OK) -> str:
    path = tmp_path / "README.md"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    return str(path)

def readme_for(tmp_path: Path, sha: str) -> str:
    return readme(tmp_path, f"# Demo\n\nFreeze commit: `{sha}`\n")

def write_manifest(tmp_path: Path, text: str) -> str:
    path = tmp_path / "MANIFEST.sha256"
    path.write_text(text, encoding="utf-8")
    return str(path)

@pytest.fixture
def tag_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    work = tmp_path / "repo"
    work.mkdir()

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=work, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.email", "release-test@example.invalid")
    git("config", "user.name", "Release Test")
    git("config", "commit.gpgsign", "false")
    git("config", "tag.gpgsign", "false")
    (work / "file.txt").write_text("fixture\n", encoding="utf-8")
    git("add", "file.txt")
    git("commit", "-q", "-m", "init")
    monkeypatch.chdir(work)
    return work, git("rev-parse", "HEAD")

def test_full_match_text_output_and_json_summary(serve, tmp_path, capsys) -> None:
    url, state = serve({"/healthz": [ok({"commit_sha": SHA_A, "artifact_sha256": None})]})
    code, out, err = run(capsys, "--expect-sha", SHA_A, "--api-url", url + "/", "--readme", readme(tmp_path))
    lines = out.strip().splitlines()
    assert code == 0 and err == "" and lines[-1] == "LIVE_SHA: PASS"
    assert lines[0].startswith(f"PASS api[{url}/] - ") and f"UI header shows {SHA_A[:10]}" in lines[0]
    assert lines[1].startswith("PASS readme - ")
    code, summary, _ = run_json(capsys, "--expect-sha", SHA_A, "--api-url", url + "/", "--readme", readme(tmp_path))
    assert code == 0 and summary["verdict"] == "PASS" and summary["expected_ui_header_sha"] == SHA_A[:10]
    assert summary["expected_sha"] == SHA_A and summary["tag"] is None and summary["frontend"] is None
    api = summary["api"][0]
    assert api["status"] == "PASS" and api["healthz_url"] == url + "/healthz" and api["http_status"] == 200
    assert api["commit_sha"] == SHA_A and api["ui_header_sha"] == SHA_A[:10] and api["attempts"] == 1
    assert summary["readme"]["status"] == "PASS" and state["paths"] == ["/healthz"] * 2

@pytest.mark.parametrize(("live", "code", "needle"), [
    (SHA_A, 0, "full match"), (SHA_A[:10], 0, "prefix match"), (SHA_B, 1, "does not match"),
    (SHA_B[:10], 1, "does not match"), (SHA_A[:9], 1, "does not match"), (SHA_A + "0", 1, "does not match"), ("dev", 1, "COMMIT_SHA"),
    ("unknown", 1, "COMMIT_SHA"), ("", 1, "no string commit_sha"), (None, 1, "no string commit_sha")])
def test_commit_sha_outcomes(serve, tmp_path, capsys, live, code, needle) -> None:
    url, _ = serve({"/healthz": [ok({"commit_sha": live})]})
    got, out, _ = run(capsys, "--expect-sha", SHA_A, "--api-url", url, "--readme", readme(tmp_path))
    assert got == code and needle in out
    if code == 0:
        assert f"UI header shows {SHA_A[:10]}" in out and out.strip().splitlines()[-1] == "LIVE_SHA: PASS"
    else:
        assert out.strip().splitlines()[-1] == "LIVE_SHA: FAIL" and f"FAIL api[{url}] - " in out and "PASS api" not in out

def test_ten_char_expected_prefix_matches_full_live(serve, tmp_path, capsys) -> None:
    url, _ = serve({"/healthz": [ok({"commit_sha": SHA_A})]})
    code, summary, _ = run_json(capsys, "--expect-sha", SHA_A[:10], "--api-url", url, "--readme", readme(tmp_path))
    assert code == 0 and summary["expected_sha"] == SHA_A[:10] and "prefix match" in summary["checks"][0]["detail"]

@pytest.mark.parametrize(("routes", "needle"), [
    ({"/healthz": [resp(body="<html>oops</html>", content_type="text/html")]}, "not JSON"),
    ({"/healthz": [resp(body="nope", status=404, content_type="text/plain")]}, "HTTP 404"),
    ({"/healthz": [resp(body="[1, 2]")]}, "not an object")])
def test_healthz_bad_status_or_body_fails(serve, tmp_path, capsys, routes, needle) -> None:
    url, _ = serve(routes)
    code, out, _ = run(capsys, "--expect-sha", SHA_A, "--api-url", url, "--readme", readme(tmp_path), "--retries", "0")
    assert code == 1 and f"FAIL api[{url}] - " in out and needle in out

def test_cold_start_retries_until_healthy(serve, tmp_path, capsys, monkeypatch) -> None:
    url, state = serve({"/healthz": [resp(status=503, body="cold"), resp(status=502), ok({"commit_sha": SHA_A})]})
    sleeps: list[float] = []
    monkeypatch.setattr(cls, "time", SimpleNamespace(sleep=sleeps.append))
    code, summary, _ = run_json(capsys, "--expect-sha", SHA_A, "--api-url", url, "--readme", readme(tmp_path),
                                "--retries", "4", "--retry-delay", "0.25")
    assert code == 0 and summary["api"][0]["attempts"] == 3 and summary["api"][0]["http_status"] == 200
    assert state["paths"] == ["/healthz"] * 3 and sleeps == [0.25, 0.5]

def test_healthz_retries_exhausted_fails(serve, tmp_path, capsys) -> None:
    url, state = serve({"/healthz": [resp(status=503, body="cold")]})
    code, out, _ = run(capsys, "--expect-sha", SHA_A, "--api-url", url, "--readme", readme(tmp_path),
                       "--retries", "2", "--retry-delay", "0")
    assert code == 1 and state["paths"] == ["/healthz"] * 3 and out.strip().splitlines()[-1] == "LIVE_SHA: FAIL"
    assert f"FAIL api[{url}] - " in out and "HTTP 503" in out and "after 3 attempt(s)" in out

@pytest.mark.parametrize(("artifact", "model"), [(ONNX_TUNED, "tuned"), (ONNX_BASE, "baseline")])
def test_manifest_match_reports_model(serve, tmp_path, capsys, artifact, model) -> None:
    url, _ = serve({"/healthz": [ok({"commit_sha": SHA_A, "artifact_sha256": artifact})]})
    manifest = write_manifest(tmp_path, MANIFEST_TEXT)
    code, summary, _ = run_json(capsys, "--expect-sha", SHA_A, "--api-url", url, "--readme", readme(tmp_path), "--manifest", manifest)
    assert code == 0 and summary["verdict"] == "PASS" and summary["manifest"]["ok"] is True
    art = next(c for c in summary["checks"] if c["check"] == f"artifact[{url}]")
    assert art["status"] == "PASS" and model in art["detail"] and f"models/{model}/onnx/model_fp32.onnx" in art["detail"]
    assert summary["api"][0]["manifest_models"] == [model]
    assert [entry["model"] for entry in summary["manifest"]["onnx_entries"]] == ["tuned", "baseline"]

@pytest.mark.parametrize(("manifest_text", "artifact", "needle", "artifact_checked"), [
    (MANIFEST_TEXT, POLICY_SHA, "matches no manifest ONNX entry", True),  # matches a non-ONNX (policy) line only
    (MANIFEST_TEXT, None, "null/empty", True),
    (MANIFEST_TEXT, "not-a-sha", "matches no manifest ONNX entry", True),
    ("not a manifest line\n", ONNX_TUNED, "malformed manifest line(s): 1", False),
    (f"{POLICY_SHA}  policy/routing_policy.tuned.json\n", ONNX_TUNED, "no .onnx entries", False)])
def test_manifest_failures(serve, tmp_path, capsys, manifest_text, artifact, needle, artifact_checked) -> None:
    manifest = write_manifest(tmp_path, manifest_text)
    url, _ = serve({"/healthz": [ok({"commit_sha": SHA_A, "artifact_sha256": artifact})]})
    code, out, _ = run(capsys, "--expect-sha", SHA_A, "--api-url", url, "--readme", readme(tmp_path), "--manifest", manifest)
    assert code == 1 and needle in out and out.strip().splitlines()[-1] == "LIVE_SHA: FAIL"
    assert (f"FAIL artifact[{url}] - " in out) is artifact_checked
    if not artifact_checked:
        assert "FAIL manifest - " in out

@pytest.mark.parametrize(("content", "ok_expected"), [
    (None, False), ("# Demo\n\nNo freeze line here.\n", False), (f"Freeze commit: `{SHA_B}`\n", False),
    (f"Freeze commit: `{SHA_A[:9]}`\n", False), (f"Freeze commit: `{SHA_A[:10]}`\n", True),
    (f"Freeze commit: `{SHA_A.upper()}`\n", True)])
def test_readme_freeze_commit_line(tmp_path, capsys, content, ok_expected) -> None:
    path = readme(tmp_path, content)
    code, summary, _ = run_json(capsys, "--expect-sha", SHA_A, "--readme", path)
    rm = summary["readme"]
    assert (code == 0) is ok_expected and (summary["verdict"] == "PASS") is ok_expected and str(path) in rm["detail"]
    if ok_expected:
        assert rm["status"] == "PASS" and rm["recorded_sha"].lower().startswith(SHA_A[:10])
    else:
        assert rm["status"] == "FAIL" and rm["recorded_sha"] != SHA_A
        assert any(word in rm["detail"] for word in ("not found", "expected", "has no"))

def test_missing_tag_fails(tag_repo, tmp_path, capsys) -> None:
    work, head = tag_repo
    code, summary, _ = run_json(capsys, "--readme", readme_for(tmp_path, head))
    assert code == 1 and summary["verdict"] == "FAIL" and summary["expected_sha"] is None and summary["readme"] is None
    assert summary["tag"]["name"] == "v1.0-freeze" and summary["tag"]["sha"] is None and "not found" in summary["tag"]["error"]
    assert summary["checks"] == [{"status": "FAIL", "check": "tag[v1.0-freeze]", "detail": summary["tag"]["error"]}]

@pytest.mark.parametrize(("tag_args", "status", "annotated", "kind", "needle"), [
    (["v1.0-freeze"], "WARN", False, "commit", "lightweight"),
    (["-a", "v1.0-freeze", "-m", "freeze"], "PASS", True, "tag", "annotated")])
def test_tag_kind_reported(tag_repo, tmp_path, capsys, serve, tag_args, status, annotated, kind, needle) -> None:
    work, head = tag_repo
    subprocess.run(["git", "tag", *tag_args], cwd=work, check=True)
    url, _ = serve({"/healthz": [ok({"commit_sha": head})]})
    code, summary, _ = run_json(capsys, "--api-url", url, "--readme", readme_for(tmp_path, head))
    assert code == 0 and summary["verdict"] == "PASS" and summary["expected_sha"] == head
    tag_check = summary["checks"][0]
    assert tag_check["check"] == "tag[v1.0-freeze]" and tag_check["status"] == status and needle in tag_check["detail"]
    assert summary["tag"] == {"name": "v1.0-freeze", "sha": head, "annotated": annotated, "object_type": kind}

def test_annotated_tag_with_short_expect_sha_and_tag_mismatch(tag_repo, tmp_path, capsys) -> None:
    work, head = tag_repo
    subprocess.run(["git", "tag", "-a", "v1.0-freeze", "-m", "freeze"], cwd=work, check=True)
    code, summary, _ = run_json(capsys, "--tag", "v1.0-freeze", "--expect-sha", head[:7], "--readme", readme_for(tmp_path, head))
    assert code == 0 and summary["verdict"] == "PASS" and summary["expected_sha"] == head[:7] and summary["readme"]["status"] == "PASS"
    assert summary["tag"]["sha"] == head and summary["checks"][0]["status"] == "PASS" and "annotated" in summary["checks"][0]["detail"]
    code, summary, _ = run_json(capsys, "--expect-sha", SHA_B, "--tag", "v1.0-freeze", "--readme", readme_for(tmp_path, head))
    assert code == 1 and summary["expected_sha"] == SHA_B and summary["tag"]["sha"] == head
    tag_check = summary["checks"][0]
    assert tag_check["status"] == "FAIL" and tag_check["check"] == "tag[v1.0-freeze]" and "--expect-sha is" in tag_check["detail"]

@pytest.mark.parametrize("html", [
    '<script type="module" crossorigin src="/assets/index-abc.js"></script>',
    "<script src='/assets/index-abc.js' type='module'></script>"])
def test_frontend_bundle_host_found(serve, tmp_path, capsys, html) -> None:
    api_url, _ = serve({"/healthz": [ok({"commit_sha": SHA_A})]})
    bundle = f'const API="{api_url}";fetch(API+"/healthz")'
    front_url, _ = serve({"/": [resp(body=html, content_type="text/html; charset=utf-8")],
                          "/assets/index-abc.js": [resp(body=bundle, content_type="text/javascript")]})
    code, summary, _ = run_json(capsys, "--expect-sha", SHA_A, "--api-url", api_url, "--frontend-url", front_url, "--readme", readme(tmp_path))
    fe, host = summary["frontend"], api_url.split("//", 1)[1]
    assert code == 0 and summary["verdict"] == "PASS" and fe["content_type"] == "text/html" and fe["bundle_status"] == "OK"
    assert fe["bundle_url"] == front_url + "/assets/index-abc.js" and fe["hosts"] == [{"host": host, "found": True}]
    assert any(c["status"] == "PASS" and c["check"] == f"bundle-host[{host}]" and host in c["detail"] for c in summary["checks"])

@pytest.mark.parametrize(("routes", "needle", "level"), [
    ({"/": [resp(body="<html>plain</html>", content_type="text/html")]}, "no <script type=module", "WARN"),
    ({"/": [resp(body='<script type="module" src="/assets/app.js"></script>', content_type="text/html")],
      "/assets/app.js": [resp(body='const API="https://other.example.test";', content_type="text/javascript")]}, "not found", "WARN"),
    ({"/": [resp(body="{}", content_type="application/json")]}, "is not text/html", "FAIL"),
    ({"/": [resp(body="down", content_type="text/plain", status=503)]}, "HTTP 503", "FAIL"),
    ({}, "HTTP 404", "FAIL")])
def test_frontend_outcomes(serve, tmp_path, capsys, routes, needle, level) -> None:
    api_url, _ = serve({"/healthz": [ok({"commit_sha": SHA_A})]})
    front_url, _ = serve(routes)
    code, summary, _ = run_json(capsys, "--expect-sha", SHA_A, "--api-url", api_url, "--frontend-url", front_url,
                                "--readme", readme(tmp_path), "--retries", "0")
    fe = summary["frontend"]
    assert (code, fe["status"], summary["verdict"]) == ((1, "FAIL", "FAIL") if level == "FAIL" else (0, "PASS", "PASS"))
    if level == "FAIL":
        assert any(c["status"] == "FAIL" and c["check"] == "frontend" and needle in c["detail"] for c in summary["checks"])
    else:
        assert fe["bundle_status"] == "WARN" and any(c["status"] == "WARN" and needle in c["detail"] for c in summary["checks"])
        if needle == "not found":
            assert fe["hosts"] == [{"host": api_url.split("//", 1)[1], "found": False}]

def test_api_urls_env_and_multiple_apis(serve, tmp_path, capsys, monkeypatch) -> None:
    good_url, _ = serve({"/healthz": [ok({"commit_sha": SHA_A})]})
    bad_url, _ = serve({"/healthz": [ok({"commit_sha": SHA_B})]})
    monkeypatch.setenv("API_URLS", f" {good_url} , {good_url} ")
    code, summary, _ = run_json(capsys, "--expect-sha", SHA_A, "--readme", readme(tmp_path))
    assert code == 0 and [a["url"] for a in summary["api"]] == [good_url]
    monkeypatch.setenv("API_URLS", f"{good_url},{bad_url}")
    code, summary, _ = run_json(capsys, "--expect-sha", SHA_A, "--readme", readme(tmp_path))
    assert code == 1 and [a["status"] for a in summary["api"]] == ["PASS", "FAIL"]
    assert any(c["status"] == "FAIL" and c["check"] == f"api[{bad_url}]" for c in summary["checks"])

@pytest.mark.parametrize(("flag", "bad_url"), [
    ("--api-url", "ftp://example.test"), ("--api-url", "http://[::1"), ("--api-url", "not-a-url"), ("--frontend-url", "http://[::1")])
def test_invalid_url_reports_fail(tmp_path, capsys, flag, bad_url) -> None:
    code, out, _ = run(capsys, "--expect-sha", SHA_A, flag, bad_url, "--readme", readme(tmp_path))
    expected = f"FAIL api[{bad_url}] - invalid URL" if flag == "--api-url" else "FAIL frontend - invalid URL"
    assert code == 1 and expected in out and out.strip().splitlines()[-1] == "LIVE_SHA: FAIL"

@pytest.mark.parametrize(("args", "needle"), [
    (["--expect-sha", "xyz"], "7-40 hex"), (["--expect-sha", SHA_A[:6]], "7-40 hex"),
    (["--expect-sha", SHA_A, "--timeout", "0"], "--timeout must be > 0"),
    (["--expect-sha", SHA_A, "--retries", "-1"], "--retries and --retry-delay"),
    (["--expect-sha", SHA_A, "--retry-delay", "-1"], "--retries and --retry-delay"),
    (["--expect-sha", SHA_A, "--manifest", "MANIFEST.sha256"], "--manifest requires"),
    (["--expect-sha", SHA_A, "--tag", "  "], "--tag must be"), (["--expect-sha", SHA_A, "--tag", " -bad"], "--tag must be"),
    (["--bogus"], "unrecognized arguments")])
def test_usage_errors_exit_2(capsys, args, needle) -> None:
    with pytest.raises(SystemExit) as exc:
        cls.main(args)
    assert exc.value.code == 2 and needle in capsys.readouterr().err
