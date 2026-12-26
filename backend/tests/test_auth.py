"""Tests for opt-in API-key auth, hashed key storage, CLI lifecycle, and token hygiene."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.auth import (
    generate_api_key,
    hash_api_key_secret,
    parse_api_key,
    verify_api_key_hash,
)
from backend.app.cli_clients import main as cli_main
from backend.app.clients_store import ApiClientStore, ClientNotFoundError, ClientRevokedError
from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.schemas import ErrorEnvelope
from backend.app.store import PredictionStore, SCHEMA_VERSION
from backend.app.telemetry import _JsonLogFormatter

PEPPER = "unit-test-api-key-pepper-value-32b"


def _auth_settings(stub_settings: Settings, **overrides: object) -> Settings:
    data: dict[str, object] = {
        "feedback_storage": "sqlite",
        "auth_enabled": True,
        "api_key_pepper": PEPPER,
    }
    data.update(overrides)
    return stub_settings.model_copy(update=data)


def test_auth_config_defaults_and_fail_fast_validation(stub_settings: Settings) -> None:
    default_cfg = Settings.from_env({})
    assert default_cfg.auth_enabled is False
    assert default_cfg.api_key_pepper is None

    with pytest.raises(ValueError, match="API_KEY_PEPPER"):
        Settings.from_env({"AUTH_ENABLED": "true"})

    with pytest.raises(ValueError, match="API_KEY_PEPPER"):
        Settings.from_env({"AUTH_ENABLED": "true", "API_KEY_PEPPER": "   "})

    # Enabling auth without SQLite storage must fail fast at startup.
    no_db_cfg = stub_settings.model_copy(
        update={"auth_enabled": True, "api_key_pepper": PEPPER, "feedback_storage": "disabled"}
    )
    with pytest.raises(RuntimeError, match="FEEDBACK_STORAGE=sqlite"):
        with TestClient(create_app(no_db_cfg)):
            pass


def test_key_generation_hashing_and_constant_time_verification() -> None:
    full_key, prefix, secret = generate_api_key()
    assert re.match(r"^ifk_[0-9a-f]{12}_[A-Za-z0-9_-]{43}$", full_key)
    parsed = parse_api_key(full_key)
    assert parsed is not None
    assert parsed.prefix == prefix
    assert parsed.secret == secret

    digest = hash_api_key_secret(secret, PEPPER)
    assert digest != secret
    assert len(digest) == 64
    assert verify_api_key_hash(secret, digest, PEPPER) is True
    assert verify_api_key_hash(secret, digest, "wrong-pepper") is False
    assert verify_api_key_hash("wrong-secret", digest, PEPPER) is False
    assert parse_api_key("not-a-key") is None
    assert parse_api_key("ifk_abc_short") is None
    assert parse_api_key("ifk_" + "a" * 12 + "_tökén" + "x" * 40) is None


def test_auth_disabled_passthrough_stays_anonymous(stub_settings: Settings) -> None:
    cfg = stub_settings.model_copy(update={"feedback_storage": "sqlite", "auth_enabled": False})
    with TestClient(create_app(cfg)) as client:
        r_route = client.post("/v1/route", json={"text": "card not working"})
        assert r_route.status_code == 200
        rid = r_route.json()["request_id"]
        assert client.get("/v1/policy").status_code == 200
        assert client.get("/metrics").status_code == 200

    conn = sqlite3.connect(str(cfg.sqlite_path))
    try:
        client_id = conn.execute(
            "SELECT client_id FROM feedback_predictions WHERE request_id = ?;", (rid,)
        ).fetchone()[0]
    finally:
        conn.close()
    assert client_id is None


def test_auth_enabled_allowlist_401_headers_and_client_id_tracking(
    stub_settings: Settings, caplog: object
) -> None:
    cfg = _auth_settings(stub_settings)
    with TestClient(create_app(cfg)) as client:
        # Public endpoints remain anonymous when AUTH_ENABLED=true.
        for pub in ("/healthz", "/readyz", "/docs", "/openapi.json"):
            assert client.get(pub).status_code == 200

        # Protected endpoints reject missing keys with 401 + WWW-Authenticate: Bearer.
        for method, path, kwargs in (
            ("POST", "/v1/route", {"json": {"text": "hello"}}),
            ("POST", "/v1/compare", {"json": {"text": "hello"}}),
            ("POST", "/v1/route/batch", {"json": {"items": [{"id": "1", "text": "hi"}]}}),
            ("GET", "/v1/feedback/stats", {}),
            ("GET", "/v1/policy", {}),
            ("GET", "/v1/reports/eval_summary", {}),
            ("GET", "/metrics", {}),
        ):
            resp = client.request(method, path, **kwargs)
            assert resp.status_code == 401, f"{method} {path}"
            assert resp.headers["WWW-Authenticate"] == "Bearer"
            assert ErrorEnvelope.model_validate(resp.json()).error.code == "UNAUTHORIZED"

        # Provision client via store (shares the live DB).
        cstore: ApiClientStore = client.app.state.client_store  # type: ignore[attr-defined]
        rec, api_key = cstore.create_client(name="Partner One", role="client", pepper=PEPPER)
        secret_part = api_key.split("_", 2)[2]

        # Malformed/wrong key returns 401 and never echoes key material.
        bad_key = "ifk_000000000000_" + "B" * 43
        with caplog.at_level(logging.INFO, logger="intentfit.backend"):  # type: ignore[attr-defined]
            r_bad = client.post(
                "/v1/route",
                headers={"Authorization": f"Bearer {bad_key}"},
                json={"text": "bad key attempt"},
            )
            assert r_bad.status_code == 401
            assert bad_key not in r_bad.text
            assert bad_key not in caplog.text  # type: ignore[attr-defined]

            # Valid key via Authorization: Bearer works and persists client_id.
            r_ok_bearer = client.post(
                "/v1/route",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"text": "Where is my refund?"},
            )
            assert r_ok_bearer.status_code == 200
            rid_bearer = r_ok_bearer.json()["request_id"]

            # Valid key via X-API-Key works for /v1/compare and persists client_id on tuned row.
            r_ok_header = client.post(
                "/v1/compare",
                headers={"X-API-Key": api_key},
                json={"text": "Card swallowed by ATM"},
            )
            assert r_ok_header.status_code == 200
            rid_tuned = r_ok_header.json()["tuned"]["request_id"]

            # Metrics and logs must contain zero key material.
            metrics_body = client.get("/metrics", headers={"X-API-Key": api_key}).text
            assert api_key not in metrics_body
            assert secret_part not in metrics_body
            assert api_key not in caplog.text  # type: ignore[attr-defined]
            assert secret_part not in caplog.text  # type: ignore[attr-defined]

        # Rotate key: old key immediately returns 401, new key succeeds.
        rotated_rec, new_key = cstore.rotate_client_key(rec.client_id, pepper=PEPPER)
        assert rotated_rec.rotated_at is not None
        assert rotated_rec.key_prefix != rec.key_prefix
        assert (
            client.post(
                "/v1/route",
                headers={"X-API-Key": api_key},
                json={"text": "old key"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/v1/route",
                headers={"X-API-Key": new_key},
                json={"text": "new key"},
            ).status_code
            == 200
        )

        # Revoke client: new key immediately returns 401 and rotation is rejected.
        revoked = cstore.revoke_client(rec.client_id)
        assert revoked.revoked_at is not None
        assert (
            client.post(
                "/v1/route",
                headers={"X-API-Key": new_key},
                json={"text": "revoked key"},
            ).status_code
            == 401
        )
        with pytest.raises(ClientRevokedError):
            cstore.rotate_client_key(rec.client_id, pepper=PEPPER)
        with pytest.raises(ClientNotFoundError):
            cstore.revoke_client("cli_doesnotexist00")

    # Verify DB stores client_id on predictions and NO plaintext key/secret anywhere at rest.
    raw_db = cfg.sqlite_path.read_bytes()
    assert api_key.encode("utf-8") not in raw_db
    assert secret_part.encode("utf-8") not in raw_db
    assert new_key.encode("utf-8") not in raw_db
    assert b"ifk_" not in raw_db

    conn = sqlite3.connect(str(cfg.sqlite_path))
    try:
        for req_id in (rid_bearer, rid_tuned):
            stored_cid = conn.execute(
                "SELECT client_id FROM feedback_predictions WHERE request_id = ?;",
                (req_id,),
            ).fetchone()[0]
            assert stored_cid == rec.client_id
    finally:
        conn.close()


def test_v1_to_v2_migration_is_idempotent_and_preserves_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE feedback_predictions (
                request_id TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                predicted_intent TEXT NOT NULL,
                queue_id TEXT NOT NULL,
                risk_tier TEXT NOT NULL,
                action TEXT NOT NULL,
                p1 REAL NOT NULL,
                margin REAL NOT NULL,
                entropy_norm REAL NOT NULL,
                energy_score REAL NOT NULL,
                oos_flagged INTEGER NOT NULL,
                cross_queue_conflict INTEGER NOT NULL,
                runtime_used TEXT NOT NULL,
                model_version TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                policy_overridden INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                text_sha256 TEXT NULL,
                text_len INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            INSERT INTO feedback_predictions VALUES (
                'req_0000000000000001', 'tuned', 'card_swallowed', 'atm_cash', 'MEDIUM',
                'AUTO_ROUTE', 0.9, 0.8, 0.1, -8.0, 0, 0, 'stub', 'tuned-stub',
                'template-v1.0.0', 0, 5.0, NULL, 12, '2026-12-24T00:00:00+00:00'
            );
            """
        )
        conn.execute("PRAGMA user_version=1;")
        conn.commit()
    finally:
        conn.close()

    # Run initialize twice to verify idempotency.
    for _ in range(2):
        store = PredictionStore(db_path)
        store.initialize()
        store.close()

    conn = sqlite3.connect(str(db_path))
    try:
        assert conn.execute("PRAGMA user_version;").fetchone()[0] == SCHEMA_VERSION
        cols = {row[1] for row in conn.execute("PRAGMA table_info(feedback_predictions);")}
        assert "client_id" in cols
        row = conn.execute(
            "SELECT request_id, client_id FROM feedback_predictions;"
        ).fetchone()
        assert row == ("req_0000000000000001", None)
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';")
        }
        assert "api_clients" in tables
    finally:
        conn.close()


def test_cli_client_lifecycle_and_log_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli_clients.db"
    monkeypatch.setenv("API_KEY_PEPPER", PEPPER)

    assert cli_main(["--db", str(db_path), "create", "--name", "CI Bot", "--role", "reader"]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["api_key"].startswith("ifk_")
    cid = created["client_id"]

    assert cli_main(["--db", str(db_path), "list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 1
    assert listed[0]["client_id"] == cid
    assert "api_key" not in listed[0]
    assert "key_hash" not in listed[0]

    assert cli_main(["--db", str(db_path), "rotate", "--client-id", cid]) == 0
    rotated = json.loads(capsys.readouterr().out)
    assert rotated["api_key"] != created["api_key"]
    assert rotated["rotated_at"] is not None

    assert cli_main(["--db", str(db_path), "revoke", "--client-id", cid]) == 0
    revoked = json.loads(capsys.readouterr().out)
    assert revoked["revoked_at"] is not None

    # Verify forbidden auth keys are stripped from structured JSON logs.
    formatter = _JsonLogFormatter()
    rec = logging.LogRecord(
        name="intentfit.backend",
        level=logging.INFO,
        pathname="x.py",
        lineno=1,
        msg="auth.test",
        args=(),
        exc_info=None,
    )
    rec.fields = {
        "client_id": cid,
        "x-api-key": "SECRET_KEY_VALUE",
        "api_key": "SECRET_KEY_VALUE",
        "key_hash": "SECRET_HASH_VALUE",
        "api_key_pepper": "SECRET_PEPPER_VALUE",
        "authorization": "Bearer SECRET_BEARER",
    }
    logged = json.loads(formatter.format(rec))
    assert logged["client_id"] == cid
    for forbidden in ("x-api-key", "api_key", "key_hash", "api_key_pepper", "authorization"):
        assert forbidden not in logged


def test_rate_limit_precedes_auth_and_blocks_floods(
    stub_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _auth_settings(
        stub_settings,
        rate_limit_enabled=True,
        rate_limit_per_ip_rps=0.001,
        rate_limit_per_ip_burst=2,
        rate_limit_global_rps=100.0,
        rate_limit_global_burst=100,
    )
    app = create_app(cfg)
    calls: list[str] = []
    real_to_thread = __import__("asyncio").to_thread

    async def _tracking_to_thread(func: object, *args: object, **kwargs: object) -> object:
        calls.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("backend.app.main.asyncio.to_thread", _tracking_to_thread)

    with TestClient(app) as client:
        # First two bad-key requests hit auth (via threadpool) and count against limiter.
        r1 = client.post(
            "/v1/route",
            json={"text": "card blocked", "model": "tuned"},
            headers={"X-API-Key": "ifk_deadbeef0000_invalidsecret"},
        )
        assert r1.status_code == 401
        r2 = client.get(
            "/v1/feedback/stats",
            headers={"X-API-Key": "ifk_deadbeef0000_invalidsecret"},
        )
        assert r2.status_code == 401
        assert calls == ["verify_api_key", "verify_api_key"]

        # Third request is rate-limited before touching SQLite or threadpool.
        r3 = client.get(
            "/v1/feedback/stats",
            headers={"X-API-Key": "ifk_deadbeef0000_invalidsecret"},
        )
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers
        assert ErrorEnvelope.model_validate(r3.json()).error.code == "RATE_LIMITED"
        assert len(calls) == 2

        # Missing header returns 401 immediately without invoking verify_api_key.
        app2_cfg = _auth_settings(stub_settings, rate_limit_enabled=False)
        calls.clear()
        with TestClient(create_app(app2_cfg)) as client2:
            r_missing = client2.get("/v1/feedback/stats")
            assert r_missing.status_code == 401
            assert r_missing.headers.get("WWW-Authenticate") == "Bearer"
            assert calls == []


def test_auth_storage_and_verify_errors_fail_closed_with_envelope(
    stub_settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = _auth_settings(stub_settings)
    app = create_app(cfg)
    probe_key = "ifk_0123456789ab_ProbeKeyValueThatMustNeverLeak123456"

    with TestClient(app) as client:
        cstore: ApiClientStore = app.state.client_store

        def _raise_sqlite(*args: object, **kwargs: object) -> None:
            raise sqlite3.OperationalError(f"database is locked near {probe_key}")

        orig_verify = cstore.verify_api_key
        cstore.verify_api_key = _raise_sqlite  # type: ignore[method-assign]
        with caplog.at_level(logging.INFO, logger="intentfit.backend"):
            r_db = client.get("/v1/feedback/stats", headers={"X-API-Key": probe_key})
        assert r_db.status_code == 503
        assert "X-Request-ID" in r_db.headers
        assert r_db.headers.get("X-Content-Type-Options") == "nosniff"
        env_db = ErrorEnvelope.model_validate(r_db.json())
        assert env_db.error.code == "STORAGE_UNAVAILABLE"
        assert probe_key not in r_db.text
        assert probe_key not in caplog.text

        def _raise_unexpected(*args: object, **kwargs: object) -> None:
            raise RuntimeError(f"unexpected failure {probe_key}")

        cstore.verify_api_key = _raise_unexpected  # type: ignore[method-assign]
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="intentfit.backend"):
            r_err = client.get("/v1/feedback/stats", headers={"X-API-Key": probe_key})
        assert r_err.status_code == 500
        assert "X-Request-ID" in r_err.headers
        assert r_err.headers.get("X-Content-Type-Options") == "nosniff"
        env_err = ErrorEnvelope.model_validate(r_err.json())
        assert env_err.error.code == "INTERNAL_ERROR"
        assert probe_key not in r_err.text
        assert probe_key not in caplog.text

        cstore.verify_api_key = orig_verify  # type: ignore[method-assign]


def test_cors_preflight_allows_x_api_key(stub_settings: Settings) -> None:
    cfg = _auth_settings(stub_settings, cors_origins=("http://localhost:5173",))
    with TestClient(create_app(cfg)) as client:
        resp = client.options(
            "/v1/route",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type, X-API-Key",
            },
        )
        assert resp.status_code == 200
        allowed = resp.headers.get("Access-Control-Allow-Headers", "").lower()
        assert "x-api-key" in allowed


def test_revoke_client_triggers_after_write_only_once(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path / "revoke_hook.db")
    store.initialize()
    hook_calls: list[int] = []
    store.register_after_write(lambda: hook_calls.append(1))
    cstore = ApiClientStore(store)

    rec, _ = cstore.create_client(name="Once", pepper=PEPPER)
    hook_calls.clear()

    first = cstore.revoke_client(rec.client_id)
    assert first.revoked_at is not None
    assert len(hook_calls) == 1

    second = cstore.revoke_client(rec.client_id)
    assert second.revoked_at == first.revoked_at
    assert len(hook_calls) == 1
    store.close()
