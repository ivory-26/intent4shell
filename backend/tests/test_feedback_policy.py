"""Tests for feedback DB, privacy defaults, after_write hooks, retention, reset, and /v1/policy."""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.schemas import (
    ErrorEnvelope,
    FeedbackDisabledResponse,
    FeedbackResponse,
    FeedbackStatsResponse,
    PolicyResponse,
)
from backend.app.store import PredictionStore, SCHEMA_VERSION, sanitize_feedback_note
from scripts.demo_reset import reset_sqlite_db


def _sqlite_settings(stub_settings: Settings, **overrides: object) -> Settings:
    data = {"feedback_storage": "sqlite"}
    data.update(overrides)
    return stub_settings.model_copy(update=data)


def test_store_migration_user_version_and_restart_persistence(stub_settings: Settings) -> None:
    cfg = _sqlite_settings(stub_settings)
    db_path = cfg.sqlite_path

    # App session 1: route + confirm feedback.
    with TestClient(create_app(cfg)) as client1:
        r_route = client1.post("/v1/route", json={"text": "card stuck inside atm"})
        assert r_route.status_code == 200
        rid = r_route.json()["request_id"]
        pred_intent = r_route.json()["predicted_intent"]

        r_fb = client1.post(
            "/v1/feedback",
            json={"request_id": rid, "feedback_type": "confirm", "note": "looks\x00good\n"},
        )
        assert r_fb.status_code == 200
        fb = FeedbackResponse.model_validate(r_fb.json())
        assert fb.persisted is True
        assert fb.request_id == rid

    # Verify schema version and journal mode pragmas directly.
    conn = sqlite3.connect(str(db_path))
    try:
        user_ver = conn.execute("PRAGMA user_version;").fetchone()[0]
        jmode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        note_row = conn.execute(
            "SELECT note FROM feedback_events WHERE request_id = ?;", (rid,)
        ).fetchone()[0]
        assert user_ver == SCHEMA_VERSION
        assert jmode.lower() == "delete"
        assert "\x00" not in note_row and "\n" not in note_row
    finally:
        conn.close()

    # App session 2 (simulated restart): feedback stats & idempotent replay persist.
    with TestClient(create_app(cfg)) as client2:
        r_stats = client2.get("/v1/feedback/stats")
        assert r_stats.status_code == 200
        stats = FeedbackStatsResponse.model_validate(r_stats.json())
        assert stats.total_predictions == 1
        assert stats.total_feedback == 1
        assert stats.confirms == 1
        assert stats.overrides == 0
        assert stats.confirmation_rate == 1.0
        assert stats.override_rate == 0.0
        assert stats.by_predicted_intent == {pred_intent: 1}

        # Idempotent replay returns same feedback_id with 200.
        r_replay = client2.post(
            "/v1/feedback",
            json={"request_id": rid, "feedback_type": "confirm", "note": "looks\x00good\n"},
        )
        assert r_replay.status_code == 200
        assert r_replay.json()["feedback_id"] == fb.feedback_id


def test_feedback_404_409_422_and_store_note_false(stub_settings: Settings) -> None:
    cfg = _sqlite_settings(stub_settings, store_feedback_note=False)
    with TestClient(create_app(cfg)) as client:
        # Unknown request_id -> 404.
        r_404 = client.post(
            "/v1/feedback",
            json={"request_id": "req_deadbeefdeadbeef", "feedback_type": "confirm"},
        )
        assert r_404.status_code == 404
        assert ErrorEnvelope.model_validate(r_404.json()).error.code == "NOT_FOUND"

        r_route = client.post("/v1/route", json={"text": "where is my refund"})
        rid = r_route.json()["request_id"]
        pred = r_route.json()["predicted_intent"]
        other = "card_swallowed" if pred != "card_swallowed" else "exchange_rate"

        # Override missing corrected_intent -> 422.
        r_missing = client.post(
            "/v1/feedback",
            json={"request_id": rid, "feedback_type": "override"},
        )
        assert r_missing.status_code == 422

        # Override equal to predicted_intent -> 422.
        r_same = client.post(
            "/v1/feedback",
            json={"request_id": rid, "feedback_type": "override", "corrected_intent": pred},
        )
        assert r_same.status_code == 422

        # Confirm carrying conflicting corrected_intent -> 409.
        r_conflict_confirm = client.post(
            "/v1/feedback",
            json={"request_id": rid, "feedback_type": "confirm", "corrected_intent": other},
        )
        assert r_conflict_confirm.status_code == 409

        # Valid override succeeds; STORE_FEEDBACK_NOTE=false stores NULL note.
        r_ok = client.post(
            "/v1/feedback",
            json={
                "request_id": rid,
                "feedback_type": "override",
                "corrected_intent": other,
                "note": "private note should not persist",
            },
        )
        assert r_ok.status_code == 200

        # Conflicting second feedback on same request_id -> 409.
        r_dup_conflict = client.post(
            "/v1/feedback",
            json={"request_id": rid, "feedback_type": "confirm"},
        )
        assert r_dup_conflict.status_code == 409

    db_bytes = cfg.sqlite_path.read_bytes()
    assert b"private note should not persist" not in db_bytes
    assert b"where is my refund" not in db_bytes
    assert sanitize_feedback_note("a\x00\x07b" + "x" * 600, store_note=True) is not None
    assert len(sanitize_feedback_note("x" * 600, store_note=True) or "") == 500


def test_feedback_disabled_returns_202_and_storage_failure_returns_503(
    stub_settings: Settings,
) -> None:
    # Disabled mode: 202 persisted=False and empty stats 200.
    with TestClient(create_app(stub_settings)) as client:
        r_fb = client.post(
            "/v1/feedback",
            json={"request_id": "req_0123456789abcdef", "feedback_type": "confirm"},
        )
        assert r_fb.status_code == 202
        dis = FeedbackDisabledResponse.model_validate(r_fb.json())
        assert dis.persisted is False

        r_stats = client.get("/v1/feedback/stats")
        assert r_stats.status_code == 200
        assert r_stats.json()["total_feedback"] == 0

    # Storage unavailable: feedback returns 503 while routing stays 200 (fail-open).
    bad_dir = stub_settings.sqlite_path.parent / "dir_not_db"
    bad_dir.mkdir(parents=True, exist_ok=True)
    bad_cfg = _sqlite_settings(stub_settings, sqlite_path=bad_dir)
    with TestClient(create_app(bad_cfg)) as client:
        assert client.post("/v1/route", json={"text": "still works"}).status_code == 200
        r_503 = client.post(
            "/v1/feedback",
            json={"request_id": "req_0123456789abcdef", "feedback_type": "confirm"},
        )
        assert r_503.status_code == 503
        assert ErrorEnvelope.model_validate(r_503.json()).error.code == "STORAGE_UNAVAILABLE"


def test_after_write_hook_coalesced_immediate_shutdown_and_fail_safe(
    stub_settings: Settings,
) -> None:
    db_path = stub_settings.sqlite_path
    store = PredictionStore(db_path, coalesce_seconds=5.0)
    store.initialize()
    calls: list[float] = []

    def _cb() -> None:
        calls.append(time.monotonic())

    def _failing_cb() -> None:
        raise RuntimeError("volume commit transient failure")

    store.register_after_write(_cb)
    store.register_after_write(_failing_cb)

    # Create two sample responses using stub app with disabled storage.
    with TestClient(create_app(stub_settings)) as client:
        r1 = client.post("/v1/route", json={"text": "msg one"}).json()
        r2 = client.post("/v1/route", json={"text": "msg two"}).json()

    from backend.app.schemas import RouteResponse

    resp1 = RouteResponse.model_validate(r1)
    resp2 = RouteResponse.model_validate(r2)

    # First prediction fires immediately (no recent commit); second is coalesced.
    store.record_prediction(resp1, text_len=7)
    store.record_prediction(resp2, text_len=7)
    assert len(calls) == 1

    # Feedback triggers an immediate callback (never raises despite _failing_cb).
    store.record_feedback(request_id=resp1.request_id, feedback_type="confirm")
    assert len(calls) == 2

    # Another prediction marks dirty; close() flushes on shutdown.
    store.record_prediction(resp2, text_len=7)
    assert len(calls) == 2
    store.close()
    assert len(calls) == 3


def test_retention_purge_and_demo_reset_script(stub_settings: Settings) -> None:
    cfg = _sqlite_settings(stub_settings)
    with TestClient(create_app(cfg)) as client:
        r_old = client.post("/v1/route", json={"text": "old message"})
        r_new = client.post("/v1/route", json={"text": "new message"})
        old_id = r_old.json()["request_id"]
        new_id = r_new.json()["request_id"]
        client.post("/v1/feedback", json={"request_id": old_id, "feedback_type": "confirm"})

    # Backdate old_id by 35 days.
    old_ts = (datetime.now(timezone.utc) - timedelta(days=35)).isoformat()
    conn = sqlite3.connect(str(cfg.sqlite_path))
    try:
        conn.execute(
            "UPDATE feedback_predictions SET created_at = ? WHERE request_id = ?;",
            (old_ts, old_id),
        )
        conn.commit()
    finally:
        conn.close()

    # Re-opening store runs retention purge automatically, cascading feedback_events.
    store = PredictionStore(cfg.sqlite_path, retention_days=30)
    store.initialize()
    assert store.count_predictions() == 1
    assert store.get_feedback_stats().total_feedback == 0
    store.close()

    # demo_reset clears remaining rows cleanly.
    existed, deleted = reset_sqlite_db(cfg.sqlite_path)
    assert existed is True
    assert deleted == 1
    assert new_id  # referenced for clarity


def test_policy_endpoints_overlay_bounds_reset_and_admin_token(
    stub_settings: Settings,
) -> None:
    with TestClient(create_app(stub_settings)) as client:
        r_get = client.get("/v1/policy?model=tuned")
        assert r_get.status_code == 200
        base_resp = PolicyResponse.model_validate(r_get.json())
        assert base_resp.policy_overridden is False
        base_oof = base_resp.policy.reported_oof_metrics_per_tier

        # Invalid overlay (empty) -> 422.
        assert client.put("/v1/policy", json={"model": "tuned"}).status_code == 422
        # Out-of-bounds temperature -> 422.
        assert (
            client.put("/v1/policy", json={"model": "tuned", "calibration": {"temperature": 99}})
            .status_code
            == 422
        )

        # Valid overlay bumps version and never mutates baseline or base OOF metrics.
        r_put = client.put(
            "/v1/policy",
            json={"model": "tuned", "tier_thresholds": {"LOW": {"auto_min_p1": 0.77}}},
        )
        assert r_put.status_code == 200
        over = PolicyResponse.model_validate(r_put.json())
        assert over.policy_overridden is True
        assert over.overlay_version == "overlay-1"
        assert over.policy.tier_thresholds.LOW.auto_min_p1 == 0.77
        assert over.policy.reported_oof_metrics_per_tier == base_oof
        assert client.get("/v1/policy?model=baseline").json()["policy_overridden"] is False

        # DELETE resets overlay.
        assert client.delete("/v1/policy?model=tuned").status_code == 204
        assert client.get("/v1/policy?model=tuned").json()["policy_overridden"] is False

    # With ADMIN_TOKEN configured, PUT/DELETE require matching token (GET stays public).
    token_cfg = stub_settings.model_copy(update={"admin_token": "tok-123"})
    with TestClient(create_app(token_cfg)) as client:
        assert client.get("/v1/policy").status_code == 200
        assert (
            client.put("/v1/policy", json={"model": "tuned", "calibration": {"temperature": 1.2}})
            .status_code
            == 401
        )
        assert client.delete("/v1/policy?model=both").status_code == 401
        assert (
            client.put(
                "/v1/policy",
                headers={"X-Admin-Token": "tok-123"},
                json={"model": "tuned", "calibration": {"temperature": 1.2}},
            ).status_code
            == 200
        )
        assert (
            client.delete(
                "/v1/policy?model=both",
                headers={"Authorization": "Bearer tok-123"},
            ).status_code
            == 204
        )


def test_no_raw_text_or_note_in_logs_or_sqlite(
    stub_settings: Settings, caplog: object
) -> None:
    cfg = _sqlite_settings(stub_settings)
    private_msg = "my private account message 771122"
    private_note = "call customer back privately"
    with TestClient(create_app(cfg)) as client:
        with caplog.at_level(logging.INFO, logger="intentfit.backend"):  # type: ignore[attr-defined]
            r = client.post("/v1/route", json={"text": private_msg})
            rid = r.json()["request_id"]
            client.post(
                "/v1/feedback",
                json={"request_id": rid, "feedback_type": "confirm", "note": private_note},
            )
    log_text = caplog.text  # type: ignore[attr-defined]
    assert private_msg not in log_text
    assert private_note not in log_text
    assert private_msg.encode("utf-8") not in cfg.sqlite_path.read_bytes()
