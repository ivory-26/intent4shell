"""End-to-end HTTP smoke tests for the IntentFit routing API (issue #20).

Run against the local stub backend by default, or set ``SMOKE_BASE_URL`` (and
``SMOKE_ORIGIN`` when the CORS origin differs from ``http://localhost:3000``)
to run the same checks against Compose or Modal.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

REQUEST_ID_RE = re.compile(r"^req_[0-9a-f]{16}$")
ACTIONS = {"AUTO_ROUTE", "AGENT_ASSIST", "HUMAN_ESCALATE"}
ERROR_CODES = {
    "VALIDATION_ERROR",
    "LIMIT_EXCEEDED",
    "NOT_FOUND",
    "CONFLICT",
    "PAYLOAD_TOO_LARGE",
    "RATE_LIMITED",
    "NOT_READY",
    "OVERLOADED",
    "STORAGE_UNAVAILABLE",
    "INTERNAL_ERROR",
    "UNAUTHORIZED",
}
SAMPLE_TEXT = "My card was swallowed by the ATM"


@pytest.fixture()
def client(base_url: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=base_url, timeout=30.0, trust_env=False) as http:
        yield http


def _assert_request_id(value: Any) -> None:
    assert isinstance(value, str) and REQUEST_ID_RE.match(value), f"bad request_id: {value!r}"


def _assert_route_payload(data: dict[str, Any], *, model: str | None = None) -> None:
    _assert_request_id(data["request_id"])
    if model is not None:
        assert data["model"] == model
    assert isinstance(data["predicted_intent"], str) and data["predicted_intent"]
    confidence = data["confidence"]
    assert isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
    assert 0.0 <= float(confidence) <= 1.0
    assert data["review_recommendation"] in ACTIONS
    assert isinstance(data["needs_review"], bool)
    assert data["needs_review"] == (data["review_recommendation"] != "AUTO_ROUTE")
    assert data["contract_version"] == "1.2.0"


def _assert_error_envelope(resp: httpx.Response) -> dict[str, Any]:
    error = resp.json()["error"]
    assert error["code"] in ERROR_CODES
    assert isinstance(error["message"], str)
    assert isinstance(error["details"], dict)
    _assert_request_id(error["request_id"])
    return error


def _stats(client: httpx.Client) -> dict[str, Any]:
    resp = client.get("/v1/feedback/stats")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    for key in ("total_predictions", "total_feedback", "confirms", "overrides"):
        assert isinstance(data[key], int) and data[key] >= 0
    return data


def test_healthz(client: httpx.Client, is_stub: bool) -> None:
    resp = client.get("/healthz")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["contract_version"] == "1.2.0"
    assert data["status"] in {"ok", "degraded"}
    if not is_stub:
        assert data["runtime_mode"] != "stub"


def test_readyz(client: httpx.Client) -> None:
    resp = client.get("/readyz")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "ready"
    assert isinstance(data["checks"], dict)


def test_route(client: httpx.Client) -> None:
    resp = client.post("/v1/route", json={"text": SAMPLE_TEXT})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    _assert_route_payload(data, model="tuned")
    assert resp.headers.get("x-request-id") == data["request_id"]


def test_compare(client: httpx.Client) -> None:
    resp = client.post("/v1/compare", json={"text": "Where is my refund?"})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    _assert_route_payload(data["baseline"], model="baseline")
    _assert_route_payload(data["tuned"], model="tuned")
    assert isinstance(data["delta_flags"], list)


def test_batch_json_unlabeled(client: httpx.Client) -> None:
    payload = {
        "items": [
            {"id": "s1", "text": "card not working"},
            {"id": "s2", "text": "Where is my refund?"},
        ]
    }
    resp = client.post("/v1/route/batch", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["contract_version"] == "1.2.0"
    _assert_request_id(data["request_id"])
    results = data["results"]
    assert [item["id"] for item in results] == ["s1", "s2"]
    assert all(item["ok"] for item in results)
    summary = data["summary"]
    assert summary["n"] == len(results) == 2
    assert summary["ok"] == 2
    assert summary["errors"] == 0
    assert summary["scored"] is None
    assert sum(summary["actions"].values()) == summary["ok"]
    assert sum(summary["tiers"].values()) == summary["ok"]
    assert sum(summary["queues"].values()) == summary["ok"]


def test_batch_json_labeled(client: httpx.Client) -> None:
    payload = {
        "items": [
            {"id": "l1", "text": SAMPLE_TEXT, "label": "card_swallowed"},
            {"id": "l2", "text": "card not working", "label": "card_not_working"},
        ]
    }
    resp = client.post("/v1/route/batch", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    results = data["results"]
    assert [item["id"] for item in results] == ["l1", "l2"]
    assert all(item["ok"] for item in results)
    for item in results:
        assert item["label_valid"] is True
        assert item["label_match"] == item["label"]
    summary = data["summary"]
    assert summary["n"] == len(results) == 2
    assert summary["ok"] == 2
    assert summary["errors"] == 0
    scored = summary["scored"]
    assert isinstance(scored, dict)
    for key in ("accuracy_top1", "accuracy_top3", "macro_f1", "weighted_f1", "ece15"):
        assert 0.0 <= scored[key] <= 1.0


def test_batch_csv_unlabeled(client: httpx.Client) -> None:
    csv_body = b"id,text\nc1,card not working\nc2,Where is my refund?\n"
    resp = client.post(
        "/v1/route/batch",
        files={"file": ("tickets.csv", csv_body, "text/csv")},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    results = data["results"]
    assert [item["id"] for item in results] == ["c1", "c2"]
    assert all(item["ok"] for item in results)
    summary = data["summary"]
    assert summary["n"] == len(results) == 2
    assert summary["ok"] == 2
    assert summary["errors"] == 0
    assert summary["scored"] is None


def test_batch_csv_labeled(client: httpx.Client) -> None:
    csv_body = (
        b"id,text,label\n"
        b"c1,card not working,card_not_working\n"
        b"c2,My card was swallowed by the ATM,card_swallowed\n"
    )
    resp = client.post(
        "/v1/route/batch",
        files={"file": ("tickets.csv", csv_body, "text/csv")},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    results = data["results"]
    assert [item["id"] for item in results] == ["c1", "c2"]
    assert all(item["ok"] for item in results)
    assert all(item["label_valid"] is True for item in results)
    summary = data["summary"]
    assert summary["n"] == len(results) == 2
    assert summary["ok"] == 2
    assert summary["errors"] == 0
    scored = summary["scored"]
    assert isinstance(scored, dict)
    for key in ("accuracy_top1", "accuracy_top3", "macro_f1", "weighted_f1", "ece15"):
        assert 0.0 <= scored[key] <= 1.0


def test_feedback_roundtrip(client: httpx.Client) -> None:
    before = _stats(client)
    route = client.post("/v1/route", json={"text": SAMPLE_TEXT})
    assert route.status_code == 200, route.text
    request_id = route.json()["request_id"]
    feedback = client.post(
        "/v1/feedback",
        json={"request_id": request_id, "feedback_type": "confirm"},
    )
    assert feedback.status_code == 200, feedback.text
    fb_data = feedback.json()
    assert fb_data["request_id"] == request_id
    assert fb_data["feedback_type"] == "confirm"
    assert fb_data["persisted"] is True
    assert isinstance(fb_data["feedback_id"], str) and fb_data["feedback_id"]
    after = _stats(client)
    assert after["total_feedback"] == before["total_feedback"] + 1
    assert after["confirms"] == before["confirms"] + 1
    assert after["overrides"] == before["overrides"]


def test_policy_get(client: httpx.Client) -> None:
    resp = client.get("/v1/policy", params={"model": "tuned"})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["model"] == "tuned"
    assert data["policy_overridden"] is False
    # Loaded v1.0-freeze policy artifacts carry 1.1.0; template/new policies carry 1.2.0.
    assert data["policy"]["contract_version"] in ("1.1.0", "1.2.0")
    baseline = client.get("/v1/policy", params={"model": "baseline"})
    assert baseline.status_code == 200, baseline.text
    assert baseline.json()["model"] == "baseline"


def test_policy_overlay_roundtrip_local_stub(
    client: httpx.Client, stub_server: Any
) -> None:
    # Depending on stub_server skips this test when SMOKE_BASE_URL is set:
    # never mutate shared live policy state.
    del stub_server
    put = client.put(
        "/v1/policy",
        json={"model": "tuned", "cross_queue_check": {"enabled": False}},
    )
    assert put.status_code == 200, put.text
    updated = put.json()
    assert updated["policy_overridden"] is True
    assert updated["overlay_version"] != updated["base_version"]
    mid = client.get("/v1/policy", params={"model": "tuned"})
    assert mid.status_code == 200
    assert mid.json()["policy_overridden"] is True
    reset = client.delete("/v1/policy", params={"model": "tuned"})
    assert reset.status_code == 204, reset.text
    final = client.get("/v1/policy", params={"model": "tuned"})
    assert final.status_code == 200
    assert final.json()["policy_overridden"] is False


def test_eval_summary_report(client: httpx.Client, is_stub: bool) -> None:
    resp = client.get("/v1/reports/eval_summary")
    if is_stub and resp.status_code == 404:
        pytest.skip("stub target without artifacts: eval_summary report is not installed")
    assert resp.status_code == 200, resp.text
    assert isinstance(resp.json(), dict)


def test_unknown_report_404(client: httpx.Client) -> None:
    for name in ("does_not_exist", "__proto__"):
        resp = client.get(f"/v1/reports/{name}")
        assert resp.status_code == 404, (name, resp.text)
        error = _assert_error_envelope(resp)
        assert error["code"] == "NOT_FOUND"


def test_metrics(client: httpx.Client) -> None:
    resp = client.get("/metrics")
    assert resp.status_code == 200, resp.text
    assert "# HELP" in resp.text
    assert "# TYPE" in resp.text


def test_docs(client: httpx.Client) -> None:
    resp = client.get("/docs")
    assert resp.status_code == 200, resp.text
    assert "text/html" in resp.headers.get("content-type", "")


def test_cors_preflight(client: httpx.Client, smoke_origin: str) -> None:
    allowed = client.options(
        "/v1/route",
        headers={
            "Origin": smoke_origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert allowed.status_code == 200, allowed.text
    assert allowed.headers.get("access-control-allow-origin") == smoke_origin
    assert "POST" in allowed.headers.get("access-control-allow-methods", "")

    evil_origin = "https://evil.example"
    evil = client.options(
        "/v1/route",
        headers={
            "Origin": evil_origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert evil.status_code in {200, 400}
    for value in evil.headers.values():
        assert evil_origin not in value


def test_security_headers(client: httpx.Client) -> None:
    resp = client.get("/healthz")
    assert resp.status_code == 200, resp.text
    _assert_request_id(resp.headers.get("x-request-id"))
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.headers.get("referrer-policy")
    csp = resp.headers.get("content-security-policy", "")
    assert "default-src 'none'" in csp
    assert "frame-ancestors 'none'" in csp


def test_overlong_text_rejected_without_echo(client: httpx.Client) -> None:
    marker = "DO-NOT-ECHO-THIS-MARKER-42"
    text = "x" * (2001 - len(marker)) + marker
    assert len(text) == 2001
    resp = client.post("/v1/route", json={"text": text})
    assert 400 <= resp.status_code < 500, resp.text
    assert marker not in resp.text
    _assert_error_envelope(resp)
