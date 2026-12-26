"""Tests for explicit deny-by-default RBAC, feedback ownership, ADMIN_TOKEN fallback, and auditability."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.cli_clients import main as cli_main
from backend.app.clients_store import ApiClientStore
from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.rbac import (
    has_permission,
    normalize_metric_role,
    permissions_for_role,
    resolve_route_permission,
)
from backend.app.schemas import ErrorEnvelope
from backend.app.telemetry import _JsonLogFormatter

PEPPER = "unit-test-rbac-pepper-value-32by"
ADMIN_TOK = "unit-test-admin-tok-value-32byt"


def _rbac_settings(stub_settings: Settings, tmp_path: Path, **overrides: object) -> Settings:
    reports_dir = stub_settings.artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / "eval_summary.json"
    if not report_file.exists():
        report_file.write_text(json.dumps({"provenance": "illustrative"}), encoding="utf-8")
    data: dict[str, object] = {
        "feedback_storage": "sqlite",
        "sqlite_path": tmp_path / "rbac.db",
        "auth_enabled": True,
        "api_key_pepper": PEPPER,
        "admin_token": ADMIN_TOK,
        "rate_limit_enabled": False,
    }
    data.update(overrides)
    return stub_settings.model_copy(update=data)


def test_rbac_unit_matrix_and_route_resolution() -> None:
    assert "policy:write" in permissions_for_role("admin")
    assert "client:manage" in permissions_for_role("admin")
    assert "route:invoke" in permissions_for_role("member")
    assert "policy:write" not in permissions_for_role("member")
    assert "metrics:read" not in permissions_for_role("member")
    assert "metrics:read" in permissions_for_role("viewer")
    assert "route:invoke" not in permissions_for_role("viewer")
    assert "feedback:write" not in permissions_for_role("viewer")
    assert permissions_for_role("client") == frozenset()
    assert permissions_for_role(None) == frozenset()

    assert has_permission("admin", "policy:write") is True
    assert has_permission("member", "policy:write") is False
    assert has_permission("admin", None) is False

    assert normalize_metric_role("admin") == "admin"
    assert normalize_metric_role("member") == "member"
    assert normalize_metric_role("viewer") == "viewer"
    assert normalize_metric_role("client") == "unknown"
    assert normalize_metric_role(None) == "unknown"

    assert resolve_route_permission("POST", "/v1/route") == ("route:invoke", "/v1/route")
    assert resolve_route_permission("POST", "/v1/compare") == ("route:invoke", "/v1/compare")
    assert resolve_route_permission("POST", "/v1/route/batch") == (
        "route:invoke",
        "/v1/route/batch",
    )
    assert resolve_route_permission("POST", "/v1/feedback") == ("feedback:write", "/v1/feedback")
    assert resolve_route_permission("GET", "/v1/feedback/stats") == (
        "feedback:read",
        "/v1/feedback/stats",
    )
    assert resolve_route_permission("GET", "/v1/policy") == ("policy:read", "/v1/policy")
    assert resolve_route_permission("PUT", "/v1/policy") == ("policy:write", "/v1/policy")
    assert resolve_route_permission("DELETE", "/v1/policy") == ("policy:write", "/v1/policy")
    assert resolve_route_permission("GET", "/v1/reports/eval_summary") == (
        "report:read",
        "/v1/reports/{name}",
    )
    assert resolve_route_permission("GET", "/metrics") == ("metrics:read", "/metrics")
    assert "feedback:write:any" in permissions_for_role("admin")
    assert "feedback:write:any" not in permissions_for_role("member")
    assert resolve_route_permission("POST", "/v1/route/") == ("route:invoke", "/v1/route")
    assert resolve_route_permission("GET", "/v1/policy/") == ("policy:read", "/v1/policy")
    assert resolve_route_permission("GET", "/v1/unknown") == (None, "unmatched")


def test_role_route_authorization_matrix_and_audit_metrics(
    stub_settings: Settings,
    tmp_path: Path,
) -> None:
    cfg = _rbac_settings(stub_settings, tmp_path)
    app = create_app(cfg)
    formatter = _JsonLogFormatter()
    captured: list[dict[str, object]] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(json.loads(formatter.format(record)))

    handler = _CaptureHandler()
    backend_logger = logging.getLogger("intentfit.backend")
    backend_logger.addHandler(handler)
    try:
        with TestClient(app) as client:
            cstore: ApiClientStore = app.state.client_store
            admin_rec, admin_key = cstore.create_client(name="Admin", role="admin", pepper=PEPPER)
            member_rec, member_key = cstore.create_client(
                name="Member", role="member", pepper=PEPPER
            )
            viewer_rec, viewer_key = cstore.create_client(
                name="Viewer", role="viewer", pepper=PEPPER
            )
            legacy_rec, legacy_key = cstore.create_client(
                name="Legacy", role="client", pepper=PEPPER
            )

            # Public paths remain anonymous.
            for pub in ("/healthz", "/readyz", "/docs", "/openapi.json"):
                assert client.get(pub).status_code == 200

            # Unauthenticated protected calls -> 401.
            r_unauth = client.post("/v1/route", json={"text": "card lost"})
            assert r_unauth.status_code == 401
            assert r_unauth.headers.get("WWW-Authenticate") == "Bearer"

            # Route x role matrix.
            cases = [
                ("POST", "/v1/route", {"text": "card lost"}, {"admin": 200, "member": 200, "viewer": 403, "legacy": 403}),
                ("POST", "/v1/compare", {"text": "card lost"}, {"admin": 200, "member": 200, "viewer": 403, "legacy": 403}),
                ("POST", "/v1/route/batch", {"items": [{"text": "card lost"}]}, {"admin": 200, "member": 200, "viewer": 403, "legacy": 403}),
                ("GET", "/v1/feedback/stats", None, {"admin": 200, "member": 200, "viewer": 200, "legacy": 403}),
                ("GET", "/v1/policy", None, {"admin": 200, "member": 200, "viewer": 200, "legacy": 403}),
                ("PUT", "/v1/policy", {"model": "tuned", "tier_thresholds": {"HIGH": {"auto_min_p1": 0.91}}}, {"admin": 200, "member": 403, "viewer": 403, "legacy": 403}),
                ("DELETE", "/v1/policy?model=tuned", None, {"admin": 204, "member": 403, "viewer": 403, "legacy": 403}),
                ("GET", "/v1/reports/eval_summary", None, {"admin": 200, "member": 200, "viewer": 200, "legacy": 403}),
                ("GET", "/metrics", None, {"admin": 200, "member": 403, "viewer": 200, "legacy": 403}),
                ("GET", "/v1/unmapped_endpoint", None, {"admin": 403, "member": 403, "viewer": 403, "legacy": 403}),
            ]
            keys = {
                "admin": admin_key,
                "member": member_key,
                "viewer": viewer_key,
                "legacy": legacy_key,
            }
            for method, path, body, expected_map in cases:
                for role_name, expected_status in expected_map.items():
                    headers = {"X-API-Key": keys[role_name]}
                    resp = client.request(method, path, json=body, headers=headers)
                    assert resp.status_code == expected_status, (
                        f"{method} {path} as {role_name}: got {resp.status_code}, expected {expected_status}"
                    )
                    if expected_status == 403:
                        env = ErrorEnvelope.model_validate(resp.json())
                        assert env.error.code == "FORBIDDEN"
                        assert env.error.request_id == resp.headers["x-request-id"]
                        assert resp.headers.get("x-content-type-options") == "nosniff"

            # Verify audit logs for denials and admin policy mutations, zero secrets leaked.
            denials = [ev for ev in captured if ev.get("message") == "authz.denied"]
            assert len(denials) > 0
            assert any(ev.get("client_id") == viewer_rec.client_id for ev in denials)
            assert any(ev.get("client_id") == legacy_rec.client_id for ev in denials)
            mut_logs = [
                ev
                for ev in captured
                if ev.get("message") in ("policy.overlay_applied", "policy.overlay_reset")
            ]
            assert len(mut_logs) == 2
            assert all(ev.get("client_id") == admin_rec.client_id for ev in mut_logs)
            assert all(ev.get("key_prefix") == admin_rec.key_prefix for ev in mut_logs)

            raw_logs = json.dumps(captured)
            for secret_val in (admin_key, member_key, viewer_key, legacy_key, ADMIN_TOK, PEPPER):
                assert secret_val not in raw_logs

            # Verify low-cardinality denial metric (no client IDs in labels, unknown collapsed).
            metrics_text = client.get("/metrics", headers={"X-API-Key": admin_key}).text
            assert 'intentfit_authz_denials_total{role="viewer",route="/v1/route"}' in metrics_text
            assert 'intentfit_authz_denials_total{role="member",route="/v1/policy"}' in metrics_text
            assert 'intentfit_authz_denials_total{role="unknown",route="/v1/route"}' in metrics_text
            assert admin_rec.client_id not in metrics_text
            assert member_rec.client_id not in metrics_text
            assert viewer_rec.client_id not in metrics_text
            assert legacy_rec.client_id not in metrics_text
    finally:
        backend_logger.removeHandler(handler)


def test_feedback_ownership_and_admin_token_fallback(
    stub_settings: Settings,
    tmp_path: Path,
) -> None:
    cfg = _rbac_settings(stub_settings, tmp_path)
    app = create_app(cfg)
    with TestClient(app) as client:
        cstore: ApiClientStore = app.state.client_store
        _, admin_key = cstore.create_client(name="Admin", role="admin", pepper=PEPPER)
        _, member_a_key = cstore.create_client(name="Member A", role="member", pepper=PEPPER)
        _, member_b_key = cstore.create_client(name="Member B", role="member", pepper=PEPPER)
        _, viewer_key = cstore.create_client(name="Viewer", role="viewer", pepper=PEPPER)

        # Member A creates a prediction.
        r_a = client.post(
            "/v1/route",
            json={"text": "pin blocked"},
            headers={"X-API-Key": member_a_key},
        )
        assert r_a.status_code == 200
        rid_a = r_a.json()["request_id"]

        # Member B cannot submit feedback on Member A's prediction.
        # Returns 404 (matching nonexistent IDs) to avoid an existence oracle,
        # while still recording the authz denial metric.
        r_b_fb = client.post(
            "/v1/feedback",
            json={"request_id": rid_a, "feedback_type": "confirm"},
            headers={"X-API-Key": member_b_key},
        )
        assert r_b_fb.status_code == 404
        env_b = ErrorEnvelope.model_validate(r_b_fb.json())
        assert env_b.error.code == "NOT_FOUND"
        assert env_b.error.request_id == r_b_fb.headers["x-request-id"]
        metrics_after_b = client.get("/metrics", headers={"X-API-Key": admin_key}).text
        assert 'intentfit_authz_denials_total{role="member",route="/v1/feedback"} 1.0' in metrics_after_b

        # Member A submitting feedback on nonexistent request_id gets 404 (no existence leak).
        r_missing = client.post(
            "/v1/feedback",
            json={"request_id": "req_0000000000000000", "feedback_type": "confirm"},
            headers={"X-API-Key": member_a_key},
        )
        assert r_missing.status_code == 404

        # Member A can submit feedback on its own prediction.
        r_a_fb = client.post(
            "/v1/feedback",
            json={"request_id": rid_a, "feedback_type": "confirm"},
            headers={"X-API-Key": member_a_key},
        )
        assert r_a_fb.status_code in (200, 201)

        # Admin can submit feedback on Member A's prediction (idempotent confirm).
        r_admin_fb = client.post(
            "/v1/feedback",
            json={"request_id": rid_a, "feedback_type": "confirm"},
            headers={"X-API-Key": admin_key},
        )
        assert r_admin_fb.status_code in (200, 201)

        # Viewer cannot submit feedback -> 403.
        r_viewer_fb = client.post(
            "/v1/feedback",
            json={"request_id": rid_a, "feedback_type": "confirm"},
            headers={"X-API-Key": viewer_key},
        )
        assert r_viewer_fb.status_code == 403

        # ADMIN_TOKEN fallback authenticates as admin on admin operations and protected routes.
        assert (
            client.put(
                "/v1/policy",
                headers={"X-Admin-Token": ADMIN_TOK},
                json={"model": "tuned", "tier_thresholds": {"HIGH": {"auto_min_p1": 0.90}}},
            ).status_code
            == 200
        )
        assert (
            client.delete(
                "/v1/policy?model=tuned",
                headers={"Authorization": f"Bearer {ADMIN_TOK}"},
            ).status_code
            == 204
        )
        assert (
            client.put(
                "/v1/policy",
                headers={"X-Admin-Token": "wrong-token"},
                json={"model": "tuned", "tier_thresholds": {"HIGH": {"auto_min_p1": 0.90}}},
            ).status_code
            == 401
        )


def test_auth_disabled_passthrough_and_cli_audit_logs(
    stub_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Auth disabled keeps anonymous routing/policy behavior intact.
    with TestClient(create_app(stub_settings)) as client:
        assert client.post("/v1/route", json={"text": "card lost"}).status_code == 200
        assert client.get("/v1/policy").status_code == 200
        assert client.get("/metrics").status_code == 200

    # CLI emits structured audit events for create/rotate/revoke without secrets.
    from backend.app.store import PredictionStore

    monkeypatch.setenv("API_KEY_PEPPER", PEPPER)
    db_path = tmp_path / "cli_audit.db"
    formatter = _JsonLogFormatter()
    captured: list[dict[str, object]] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(json.loads(formatter.format(record)))

    handler = _CaptureHandler()
    backend_logger = logging.getLogger("intentfit.backend")
    backend_logger.addHandler(handler)
    try:
        assert cli_main(["--db", str(db_path), "create", "--name", "Audit Bot", "--role", "member"]) == 0
        st = PredictionStore(db_path)
        st.initialize()
        try:
            cid = ApiClientStore(st).list_clients()[0].client_id
        finally:
            st.close()
        assert cli_main(["--db", str(db_path), "rotate", "--client-id", cid]) == 0
        assert cli_main(["--db", str(db_path), "revoke", "--client-id", cid]) == 0
    finally:
        backend_logger.removeHandler(handler)

    msgs = [ev.get("message") for ev in captured]
    assert "client.created" in msgs
    assert "client.rotated" in msgs
    assert "client.revoked" in msgs
    raw_logs = json.dumps(captured)
    assert "ifk_" not in raw_logs
    assert PEPPER not in raw_logs
