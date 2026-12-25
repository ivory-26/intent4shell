"""Tests for POST /v1/route, /v1/compare, and /v1/route/batch (JSON + CSV/TSV)."""

from __future__ import annotations

import hashlib
import hmac
import math
import re
import sqlite3
import time
from typing import Any

from fastapi.testclient import TestClient

from backend.app.batch import BATCH_CHUNK_SIZE, ParsedBatchRow, _compute_scored_metrics, run_batch
from backend.app.config import Settings
from backend.app.inference import InferenceEngine, load_and_validate_contracts
from backend.app.main import create_app
from backend.app.router import PolicyManager
from backend.app.schemas import (
    BatchResponse,
    CompareResponse,
    ErrorEnvelope,
    RouteResponse,
)

REQ_ID_RE = re.compile(r"^req_[0-9a-f]{16}$")


def test_route_single_judged_fields_and_recorder_fail_open(stub_settings: Settings) -> None:
    app = create_app(stub_settings)
    recorded: list[tuple[RouteResponse, int]] = []

    with TestClient(app) as client:
        app.state.prediction_recorder = (
            lambda resp, *, text_len, text_sha256=None: recorded.append((resp, text_len))
        )
        r = client.post("/v1/route", json={"text": "My card was swallowed by the ATM"})
        assert r.status_code == 200
        parsed = RouteResponse.model_validate(r.json())
        assert parsed.model == "tuned"
        assert parsed.runtime_used == "stub"
        assert parsed.contract_version == "1.1.0"
        assert parsed.predicted_intent == parsed.top3[0].intent
        assert parsed.confidence == parsed.signals.p1
        assert parsed.review_recommendation == parsed.action
        assert parsed.needs_review == (parsed.action != "AUTO_ROUTE")
        assert parsed.latency_ms >= 0.0
        assert REQ_ID_RE.match(parsed.request_id)
        assert r.headers["X-Request-ID"] == parsed.request_id
        assert len(recorded) == 1
        assert recorded[0][0].request_id == parsed.request_id
        assert recorded[0][1] == len("My card was swallowed by the ATM")

        # Recorder failure must fail open without breaking routing.
        def _boom(_resp: RouteResponse, *, text_len: int, text_sha256: str | None = None) -> None:
            del text_len, text_sha256
            raise RuntimeError("sqlite unavailable")

        app.state.prediction_recorder = _boom
        r2 = client.post("/v1/route", json={"text": "another test", "model": "baseline"})
        assert r2.status_code == 200
        assert RouteResponse.model_validate(r2.json()).model == "baseline"


def test_route_validation_no_echo_and_extra_key_sanitized(stub_settings: Settings) -> None:
    app = create_app(stub_settings)
    extra_key = "disallowed_extra_key"
    with TestClient(app) as client:
        r_blank = client.post("/v1/route", json={"text": "   "})
        assert r_blank.status_code == 422
        assert ErrorEnvelope.model_validate(r_blank.json()).error.code == "VALIDATION_ERROR"

        r_extra = client.post("/v1/route", json={"text": "hello", extra_key: "value"})
        assert r_extra.status_code == 422
        assert extra_key not in r_extra.text
        err = ErrorEnvelope.model_validate(r_extra.json())
        assert err.error.details["errors"][0]["loc"][-1] == "<extra>"

        r_long = client.post("/v1/route", json={"text": "x" * 2001})
        assert r_long.status_code == 422
        assert "xxxxx" not in r_long.text


def test_route_and_compare_return_503_before_warmup(stub_settings: Settings) -> None:
    app = create_app(stub_settings)
    client = TestClient(app)
    for path in ("/v1/route", "/v1/compare"):
        r = client.post(path, json={"text": "hello"})
        assert r.status_code == 503
        assert ErrorEnvelope.model_validate(r.json()).error.code == "NOT_READY"


def test_compare_runs_both_models_and_persists_only_tuned(stub_settings: Settings) -> None:
    app = create_app(stub_settings)
    recorded: list[RouteResponse] = []
    with TestClient(app) as client:
        app.state.prediction_recorder = (
            lambda resp, *, text_len, text_sha256=None: recorded.append(resp)
        )
        r = client.post("/v1/compare", json={"text": "I lost my card yesterday"})
        assert r.status_code == 200
        parsed = CompareResponse.model_validate(r.json())
        assert parsed.baseline.model == "baseline"
        assert parsed.tuned.model == "tuned"
        assert r.headers["X-Request-ID"] == parsed.tuned.request_id
        assert parsed.baseline.request_id != parsed.tuned.request_id
        assert len(recorded) == 1
        assert recorded[0].model == "tuned"
        assert recorded[0].request_id == parsed.tuned.request_id


def test_sqlite_store_persists_anonymized_route_and_tuned_only_compare(
    stub_settings: Settings,
) -> None:
    db_path = stub_settings.sqlite_path
    sqlite_settings = stub_settings.model_copy(update={"feedback_storage": "sqlite"})
    app = create_app(sqlite_settings)
    private_msg = "my unique private banking query 8844"
    with TestClient(app) as client:
        r_route = client.post("/v1/route", json={"text": private_msg})
        assert r_route.status_code == 200
        route_id = r_route.json()["request_id"]

        r_cmp = client.post("/v1/compare", json={"text": "compare both models now"})
        assert r_cmp.status_code == 200
        cmp_data = r_cmp.json()
        tuned_id = cmp_data["tuned"]["request_id"]
        baseline_id = cmp_data["baseline"]["request_id"]

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT request_id, model, text_len, text_sha256 FROM feedback_predictions").fetchall()
        cols = [col[1] for col in conn.execute("PRAGMA table_info(feedback_predictions)").fetchall()]
    finally:
        conn.close()

    ids = {row[0] for row in rows}
    hashes_by_id = {row[0]: row[3] for row in rows}
    assert ids == {route_id, tuned_id}
    assert baseline_id not in ids
    # Without TEXT_HASH_SALT, text_sha256 must stay NULL (no unsalted digest stored).
    assert hashes_by_id[route_id] is None
    assert hashes_by_id[tuned_id] is None
    assert "text" not in cols and "raw_text" not in cols
    assert private_msg.encode("utf-8") not in db_path.read_bytes()

    # With TEXT_HASH_SALT configured, store a keyed HMAC-SHA256 distinct from plain SHA-256.
    salted_db = db_path.with_name("salted.db")
    salt_val = "unit-test-hmac-salt"
    salted_settings = stub_settings.model_copy(
        update={"feedback_storage": "sqlite", "sqlite_path": salted_db, "text_hash_salt": salt_val}
    )
    with TestClient(create_app(salted_settings)) as client:
        r_salted = client.post("/v1/route", json={"text": private_msg})
        assert r_salted.status_code == 200
        salted_id = r_salted.json()["request_id"]
    sconn = sqlite3.connect(str(salted_db))
    try:
        stored_hash = sconn.execute(
            "SELECT text_sha256 FROM feedback_predictions WHERE request_id = ?",
            (salted_id,),
        ).fetchone()[0]
    finally:
        sconn.close()
    expected_hmac = hmac.new(
        salt_val.encode("utf-8"), private_msg.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    plain_sha = hashlib.sha256(private_msg.encode("utf-8")).hexdigest()
    assert stored_hash == expected_hmac
    assert stored_hash != plain_sha


def test_batch_json_labeled_unlabeled_unknown_label_and_per_item_errors(
    stub_settings: Settings,
) -> None:
    app = create_app(stub_settings)
    with TestClient(app) as client:
        # Unlabeled batch -> summary.scored is None.
        r_unlabeled = client.post(
            "/v1/route/batch",
            json={
                "items": [
                    {"id": "t1", "text": "card not working"},
                    {"id": "t2", "text": "transfer failed"},
                ]
            },
        )
        assert r_unlabeled.status_code == 200
        b1 = BatchResponse.model_validate(r_unlabeled.json())
        assert b1.summary.n == 2
        assert b1.summary.ok == 2
        assert b1.summary.errors == 0
        assert b1.summary.scored is None
        assert "label_valid" not in r_unlabeled.json()["results"][0]
        assert b1.results[0].label_valid is None

        # Mixed valid, unknown label, normalized quirky label, and per-item errors.
        r_mixed = client.post(
            "/v1/route/batch",
            json={
                "model": "tuned",
                "items": [
                    {"id": "ok1", "text": "refund missing", "label": "Refund_not_showing_up"},
                    {"id": "ok2", "text": "reverted charge", "label": "reverted_card_payment?"},
                    {"id": "unk", "text": "weird ticket", "label": "refund_not_showing_up"},
                    {"id": "bad_empty", "text": "   "},
                    {"id": "bad_extra", "text": "hi", "extra_field": 1},
                ],
            },
        )
        assert r_mixed.status_code == 200
        raw_by_id = {item["id"]: item for item in r_mixed.json()["results"]}
        assert "label_valid" not in raw_by_id["bad_empty"]
        assert "label_valid" not in raw_by_id["bad_extra"]
        assert raw_by_id["ok1"]["label_match"] == "Refund_not_showing_up"
        assert raw_by_id["ok2"]["label_match"] == "reverted_card_payment?"
        b2 = BatchResponse.model_validate(r_mixed.json())
        by_id = {item.id: item for item in b2.results}
        assert by_id["ok1"].ok is True and by_id["ok1"].label_valid is True
        assert by_id["ok2"].ok is True and by_id["ok2"].label_valid is True
        assert by_id["unk"].ok is True and by_id["unk"].label_valid is False
        assert by_id["unk"].label_match is None
        assert by_id["bad_empty"].ok is False and by_id["bad_empty"].error is not None
        assert by_id["bad_extra"].ok is False and by_id["bad_extra"].error is not None
        assert b2.summary.n == 5
        assert b2.summary.ok == 3
        assert b2.summary.errors == 2
        assert b2.summary.scored is not None


def test_store_init_failure_marks_readyz_503_while_routing_fails_open(
    stub_settings: Settings,
) -> None:
    # Passing an existing directory as sqlite_path forces sqlite3.connect to fail.
    bad_db = stub_settings.sqlite_path.parent / "db_is_a_dir"
    bad_db.mkdir(parents=True, exist_ok=True)
    bad_settings = stub_settings.model_copy(
        update={"feedback_storage": "sqlite", "sqlite_path": bad_db}
    )
    with TestClient(create_app(bad_settings)) as client:
        r_ready = client.get("/readyz")
        assert r_ready.status_code == 503
        err = ErrorEnvelope.model_validate(r_ready.json())
        assert err.error.code == "NOT_READY"
        assert "feedback_storage_unavailable" in err.error.details["reasons"]

        # Inference routing must stay fail-open.
        r_route = client.post("/v1/route", json={"text": "card not working"})
        assert r_route.status_code == 200
        assert RouteResponse.model_validate(r_route.json()).model == "tuned"


def test_batch_csv_aliases_rfc4180_bom_tsv_and_error_cases(stub_settings: Settings) -> None:
    app = create_app(stub_settings)
    with TestClient(app) as client:
        # UTF-8 BOM, aliased headers, quoted comma & newline, quirky label.
        csv_body = (
            "\ufeffticket_id,message,intent\r\n"
            'T-1,"My card, swallowed\nby ATM",card_swallowed\r\n'
            'T-2,"Where is my ""refund""?",Refund_not_showing_up\r\n'
            "T-3,unknown label row,not_a_real_label\r\n"
        ).encode("utf-8")
        r_csv = client.post(
            "/v1/route/batch",
            files={"file": ("tickets.csv", csv_body, "text/csv")},
            data={"model": "baseline"},
        )
        assert r_csv.status_code == 200
        parsed = BatchResponse.model_validate(r_csv.json())
        assert parsed.model == "baseline"
        assert parsed.summary.n == 3
        assert parsed.summary.ok == 3
        assert parsed.summary.scored is not None
        assert parsed.results[0].id == "T-1"
        assert parsed.results[2].label_valid is False

        # TSV upload.
        tsv_body = b"id\tquery\tlabel\nA1\thello world\tactivate_my_card\n"
        r_tsv = client.post(
            "/v1/route/batch",
            files={"file": ("tickets.tsv", tsv_body, "text/tab-separated-values")},
        )
        assert r_tsv.status_code == 200
        assert BatchResponse.model_validate(r_tsv.json()).summary.ok == 1

        # Semicolon-delimited CSV with documented ingest aliases and auto-padded row ID.
        for alias in ("intent_name", "label_name", "true_intent"):
            semi_body = f"query;{alias}\nmy card expired;card_about_to_expire\n".encode("utf-8")
            r_semi = client.post(
                "/v1/route/batch",
                files={"file": ("semi.csv", semi_body, "text/csv")},
            )
            assert r_semi.status_code == 200
            semi_parsed = BatchResponse.model_validate(r_semi.json())
            assert semi_parsed.results[0].id == "row_0001"
            assert semi_parsed.results[0].label_valid is True
            assert semi_parsed.results[0].label_match == "card_about_to_expire"

        # Missing text column -> 422.
        r_no_col = client.post(
            "/v1/route/batch",
            files={"file": ("bad.csv", b"foo,bar\n1,2\n", "text/csv")},
        )
        assert r_no_col.status_code == 422
        assert ErrorEnvelope.model_validate(r_no_col.json()).error.code == "VALIDATION_ERROR"

        # Malformed RFC 4180 quote -> 422.
        r_bad_quote = client.post(
            "/v1/route/batch",
            files={"file": ("bad.csv", b'text\n"unclosed quote\n', "text/csv")},
        )
        assert r_bad_quote.status_code == 422

        # Invalid UTF-8 -> 422.
        r_bad_utf8 = client.post(
            "/v1/route/batch",
            files={"file": ("bad.csv", b"text\n\xff\xfe\n", "text/csv")},
        )
        assert r_bad_utf8.status_code == 422

        # Ambiguous header with multiple text aliases -> 422.
        r_ambig = client.post(
            "/v1/route/batch",
            files={"file": ("ambig.csv", b"text,message\nhi,there\n", "text/csv")},
        )
        assert r_ambig.status_code == 422
        assert "Ambiguous" in r_ambig.json()["error"]["message"]

        # Single oversized CSV field (> 128 KiB default csv.field_size_limit) -> LIMIT_EXCEEDED.
        oversized_field = b"text\n" + (b"a" * 140_000) + b"\n"
        r_big_field = client.post(
            "/v1/route/batch",
            files={"file": ("big_field.csv", oversized_field, "text/csv")},
        )
        assert r_big_field.status_code == 422
        assert ErrorEnvelope.model_validate(r_big_field.json()).error.code == "LIMIT_EXCEEDED"


def test_batch_limits_and_payload_too_large(stub_settings: Settings) -> None:
    tight = stub_settings.model_copy(update={"max_batch_items": 3, "max_csv_bytes": 1024})
    with TestClient(create_app(tight)) as client:
        r_over_json = client.post(
            "/v1/route/batch",
            json={"items": [{"id": str(i), "text": "hi"} for i in range(4)]},
        )
        assert r_over_json.status_code == 422
        assert ErrorEnvelope.model_validate(r_over_json.json()).error.code == "LIMIT_EXCEEDED"

        over_csv = ("text\n" + "hello\n" * 4).encode("utf-8")
        r_over_csv = client.post(
            "/v1/route/batch",
            files={"file": ("many.csv", over_csv, "text/csv")},
        )
        assert r_over_csv.status_code == 422
        assert ErrorEnvelope.model_validate(r_over_csv.json()).error.code == "LIMIT_EXCEEDED"

        huge_csv = b"text\n" + b"a" * 2048
        r_huge = client.post(
            "/v1/route/batch",
            files={"file": ("huge.csv", huge_csv, "text/csv")},
        )
        assert r_huge.status_code == 413
        assert ErrorEnvelope.model_validate(r_huge.json()).error.code == "PAYLOAD_TOO_LARGE"

        # File exactly at max_csv_bytes must pass despite multipart framing overhead.
        prefix = b"text\nhello\n"
        exact_csv = prefix + b" " * (1024 - len(prefix))
        assert len(exact_csv) == 1024
        r_exact = client.post(
            "/v1/route/batch",
            files={"file": ("exact.csv", exact_csv, "text/csv")},
        )
        assert r_exact.status_code == 200


def test_scored_metrics_math_and_chunked_cpu_timing(stub_settings: Settings) -> None:
    engine = InferenceEngine(stub_settings)
    engine.initialize()
    try:
        contracts = engine.contracts
        assert contracts is not None
        snap = PolicyManager(engine.policies).snapshot("tuned")

        # Verify chunking splits calls into chunks <= BATCH_CHUNK_SIZE.
        chunk_sizes: list[int] = []
        orig_predict = engine.predict_logits

        def _spy_predict(texts: Any, model: Any = "tuned") -> Any:
            chunk_sizes.append(len(texts))
            return orig_predict(texts, model=model)

        engine.predict_logits = _spy_predict  # type: ignore[method-assign]
        rows = [ParsedBatchRow(id=f"r{i}", text=f"sample msg {i}", label=None) for i in range(100)]
        resp = run_batch(
            rows,
            model="tuned",
            batch_request_id="req_0123456789abcdef",
            engine=engine,
            contracts=contracts,
            snapshot=snap,
            settings=stub_settings,
            request_id_factory=lambda: "req_0123456789abcdef",
        )
        assert resp.summary.ok == 100
        assert all(sz <= BATCH_CHUNK_SIZE for sz in chunk_sizes)
        assert len(chunk_sizes) == math.ceil(100 / BATCH_CHUNK_SIZE)

        # Timing sanity: 1,000 stub rows across two contract-max 500-row batches on CPU.
        engine.predict_logits = orig_predict  # type: ignore[method-assign]
        t0 = time.perf_counter()
        total_ok = 0
        for batch_idx in range(2):
            chunk_rows = [
                ParsedBatchRow(id=f"b{batch_idx}_{i}", text=f"msg {batch_idx}_{i}", label=None)
                for i in range(500)
            ]
            chunk_resp = run_batch(
                chunk_rows,
                model="tuned",
                batch_request_id="req_0123456789abcdef",
                engine=engine,
                contracts=contracts,
                snapshot=snap,
                settings=stub_settings,
                request_id_factory=lambda: "req_0123456789abcdef",
            )
            total_ok += chunk_resp.summary.ok
        elapsed = time.perf_counter() - t0
        assert total_ok == 1000
        assert elapsed < 10.0

        # Exact scored-metrics check: 2 hits with confidence 1.0 -> top1=1, f1=1, ece15=0.
        sample_resp = resp.results[0].prediction
        assert sample_resp is not None
        perfect_pair = sample_resp.model_copy(update={"confidence": 1.0})
        scored = _compute_scored_metrics([(perfect_pair.predicted_intent, perfect_pair)])
        assert scored is not None
        assert scored.accuracy_top1 == 1.0
        assert scored.accuracy_top3 == 1.0
        assert scored.macro_f1 == 1.0
        assert scored.weighted_f1 == 1.0
        assert scored.ece15 == 0.0

        # Macro-F1 must include false-positive classes appearing only in y_pred (sklearn parity).
        pred_a = sample_resp.model_copy(update={"predicted_intent": "card_swallowed", "confidence": 0.9})
        pred_b = sample_resp.model_copy(update={"predicted_intent": "exchange_rate", "confidence": 0.8})
        # True: [card_swallowed, card_swallowed]; Pred: [card_swallowed, exchange_rate]
        # F1(card_swallowed) = 2*1/(2+0+1) = 2/3; F1(exchange_rate) = 0.0
        # macro_f1 = (2/3 + 0) / 2 = 1/3; weighted_f1 = 2/3
        fp_scored = _compute_scored_metrics(
            [("card_swallowed", pred_a), ("card_swallowed", pred_b)]
        )
        assert fp_scored is not None
        assert math.isclose(fp_scored.macro_f1, 1.0 / 3.0, rel_tol=1e-9)
        assert math.isclose(fp_scored.weighted_f1, 2.0 / 3.0, rel_tol=1e-9)
        assert math.isclose(fp_scored.accuracy_top1, 0.5, rel_tol=1e-9)
    finally:
        engine.close()


def test_label_map_loaded_for_batch_helper() -> None:
    bundle = load_and_validate_contracts(
        __import__("pathlib").Path(__file__).resolve().parents[2] / "contracts"
    )
    assert "Refund_not_showing_up" in bundle.label2id
