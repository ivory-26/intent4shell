"""FastAPI application scaffold for IntentFit / intent4shell."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.batch import (
    BatchInputError,
    parse_csv_or_tsv_batch,
    rows_from_json_items,
    run_batch,
)
from backend.app.config import Settings
from backend.app.inference import InferenceEngine
from backend.app.router import PolicyManager, compute_delta_flags, route_logits
from backend.app.routes_feedback_policy import router as feedback_policy_router
from backend.app.store import PredictionStore, hash_text
from backend.app.schemas import (
    BatchResponse,
    CompareRequest,
    CompareResponse,
    ErrorBody,
    ErrorCode,
    ErrorEnvelope,
    HealthResponse,
    ModelName,
    ReadyResponse,
    RouteRequest,
    RouteResponse,
)
from backend.app.telemetry import (
    MetricsRegistry,
    REQUEST_ID_PATTERN,
    configure_logging,
    generate_request_id,
    get_request_id,
    log_event,
    reset_request_id,
    set_request_id,
)


def _error_response(
    status_code: int,
    code: ErrorCode,
    message: str,
    *,
    details: dict[str, Any] | None = None,
    request_id: str | None = None,
) -> JSONResponse:
    rid = request_id or get_request_id() or generate_request_id()
    envelope = ErrorEnvelope(
        error=ErrorBody(
            code=code,
            message=message,
            details={} if details is None else details,
            request_id=rid,
        )
    )
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(mode="json"),
        headers={"X-Request-ID": rid},
    )


def _sanitize_validation_errors(exc: RequestValidationError | ValidationError) -> list[dict[str, Any]]:
    """Strip user input values and extra key names so raw text is never echoed."""
    sanitized: list[dict[str, Any]] = []
    for err in exc.errors():
        err_type = str(err.get("type", "value_error"))
        raw_loc = [str(part) for part in err.get("loc", ())]
        if err_type == "extra_forbidden" and raw_loc:
            raw_loc[-1] = "<extra>"
        sanitized.append(
            {
                "loc": raw_loc,
                "type": err_type,
                "msg": str(err.get("msg", "Invalid input")),
            }
        )
    return sanitized


def _record_prediction_safe(
    application: FastAPI,
    response: RouteResponse,
    *,
    text_len: int,
    text_sha256: str | None = None,
    logger: Any,
) -> None:
    """Invoke the anonymized prediction recorder hook; fail open on errors."""
    recorder = getattr(application.state, "prediction_recorder", None)
    if recorder is None:
        return
    try:
        recorder(response, text_len=text_len, text_sha256=text_sha256)
    except Exception as exc:
        log_event(
            logger,
            "prediction_recorder.failed",
            request_id=response.request_id,
            exc_type=type(exc).__name__,
        )


async def _read_body_capped(request: Request, max_bytes: int) -> bytes | None:
    """Stream request body up to ``max_bytes``; return ``None`` if exceeded."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                return None
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


_MULTIPART_OVERHEAD_BYTES = 64 * 1024


def _replay_request(request: Request, body: bytes) -> Request:
    """Build a Request that replays already-bounded body bytes without mutating private attrs."""
    sent = False

    async def _receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    return Request(request.scope, receive=_receive)


def _require_ready(application: FastAPI) -> JSONResponse | None:
    """Check inference readiness for routing endpoints (storage failures fail open)."""
    engine: InferenceEngine = application.state.engine
    policy_manager: PolicyManager | None = application.state.policy_manager
    if not engine.warm or engine.contracts is None or policy_manager is None:
        reasons = list(application.state.readiness_reasons) or ["models_not_warm"]
        return _error_response(
            status_code=503,
            code="NOT_READY",
            message="Service is not ready.",
            details={"reasons": reasons},
        )
    return None


def _status_to_error_code(status_code: int) -> ErrorCode:
    mapping: dict[int, ErrorCode] = {
        401: "UNAUTHORIZED",
        403: "UNAUTHORIZED",
        404: "NOT_FOUND",
        409: "CONFLICT",
        413: "PAYLOAD_TOO_LARGE",
        422: "VALIDATION_ERROR",
        429: "RATE_LIMITED",
        503: "NOT_READY",
    }
    return mapping.get(status_code, "INTERNAL_ERROR")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a configured, platform-agnostic FastAPI application."""
    cfg = settings if settings is not None else Settings.from_env()
    logger = configure_logging()
    metrics = MetricsRegistry()
    engine = InferenceEngine(cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.ready = False
        application.state.readiness_reasons = ["starting"]
        log_event(
            logger,
            "startup.begin",
            inference_stub=cfg.inference_stub,
            runtime_mode=cfg.runtime_mode,
            feedback_storage=cfg.feedback_storage,
        )
        try:
            engine.initialize()
        except Exception as exc:
            application.state.ready = False
            application.state.readiness_reasons = [str(exc)]
            metrics.service_ready.set(0)
            log_event(logger, "startup.failed", exc_type=type(exc).__name__)
            raise

        application.state.policy_manager = PolicyManager(engine.policies)
        store: PredictionStore | None = None
        readiness_reasons: list[str] = []
        storage_ready = True
        if cfg.feedback_storage == "sqlite":
            store = PredictionStore(
                cfg.sqlite_path,
                journal_mode=cfg.sqlite_journal_mode,
                retention_days=cfg.feedback_retention_days,
            )
            try:
                store.initialize()
                application.state.prediction_store = store
                application.state.prediction_recorder = store.record_prediction
            except Exception as exc:
                # Routing fails open, while /readyz reports 503 until storage initializes.
                log_event(logger, "store.init_failed", exc_type=type(exc).__name__)
                application.state.prediction_store = None
                application.state.prediction_recorder = None
                storage_ready = False
                readiness_reasons.append("feedback_storage_unavailable")
        else:
            application.state.prediction_store = None
            application.state.prediction_recorder = None
        application.state.storage_ready = storage_ready
        application.state.ready = not readiness_reasons
        application.state.readiness_reasons = readiness_reasons
        metrics.service_ready.set(1 if application.state.ready else 0)
        metrics.startup_models_loaded.set(len(engine.models))
        log_event(
            logger,
            "startup.ready",
            models_loaded=sorted(engine.models.keys()),
            runtime_mode="stub" if cfg.inference_stub else cfg.runtime_mode,
        )
        try:
            yield
        finally:
            application.state.ready = False
            application.state.readiness_reasons = ["shutting_down"]
            metrics.service_ready.set(0)
            if store is not None:
                store.close()
            engine.close()
            log_event(logger, "shutdown.complete")

    application = FastAPI(
        title="IntentFit Routing API",
        version="1.1.0",
        docs_url="/docs" if cfg.docs_enabled else None,
        openapi_url="/openapi.json" if cfg.docs_enabled else None,
        redoc_url=None,
        lifespan=lifespan,
    )

    application.state.settings = cfg
    application.state.logger = logger
    application.state.engine = engine
    application.state.policy_manager = None
    application.state.prediction_store = None
    application.state.prediction_recorder = None
    application.state.storage_ready = False
    application.state.metrics = metrics
    application.state.ready = False
    application.state.readiness_reasons = ["starting"]

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", "X-Request-ID", "Authorization"],
        expose_headers=["X-Request-ID"],
    )

    @application.middleware("http")
    async def request_id_middleware(
        request: Request, call_next: Callable[[Request], Any]
    ) -> Response:
        incoming = request.headers.get("X-Request-ID", "").strip()
        rid = incoming if REQUEST_ID_PATTERN.match(incoming) else generate_request_id()
        token = set_request_id(rid)
        try:
            response: Response = await call_next(request)
        finally:
            reset_request_id(token)
        response.headers["X-Request-ID"] = rid
        route = request.scope.get("route")
        route_path = getattr(route, "path", "unmatched") if route is not None else "unmatched"
        metrics.http_requests_total.labels(
            method=request.method,
            route=route_path,
            status=str(response.status_code),
        ).inc()
        return response

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del request
        return _error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            details={"errors": _sanitize_validation_errors(exc)},
        )

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        del request
        code = _status_to_error_code(exc.status_code)
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return _error_response(status_code=exc.status_code, code=code, message=detail)

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        del request
        log_event(logger, "request.unhandled_error", exc_type=type(exc).__name__)
        return _error_response(
            status_code=500,
            code="INTERNAL_ERROR",
            message="Internal server error.",
        )

    @application.get("/healthz", response_model=HealthResponse, tags=["health"])
    def healthz() -> HealthResponse:
        return HealthResponse.model_validate(engine.health_metadata())

    @application.get(
        "/readyz",
        response_model=ReadyResponse,
        responses={503: {"model": ErrorEnvelope}},
        tags=["health"],
    )
    def readyz() -> ReadyResponse | JSONResponse:
        reasons: list[str] = list(application.state.readiness_reasons)
        if not application.state.ready or not engine.warm:
            if not reasons:
                reasons = ["models_not_warm"]
            return _error_response(
                status_code=503,
                code="NOT_READY",
                message="Service is not ready.",
                details={"reasons": reasons},
            )
        checks = {
            "contracts": engine.contracts is not None,
            "models_warm": engine.warm,
            "models_loaded": sorted(engine.models.keys()),
            "policies_loaded": sorted(engine.policies.keys()),
            "feedback_storage": cfg.feedback_storage,
            "storage_ready": bool(application.state.storage_ready),
        }
        return ReadyResponse(status="ready", checks=checks)

    @application.post(
        "/v1/route",
        response_model=RouteResponse,
        responses={
            422: {"model": ErrorEnvelope},
            503: {"model": ErrorEnvelope},
        },
        tags=["routing"],
    )
    def route_single(body: RouteRequest) -> RouteResponse | JSONResponse:
        not_ready = _require_ready(application)
        if not_ready is not None:
            return not_ready
        if not body.text.strip():
            return _error_response(
                status_code=422,
                code="VALIDATION_ERROR",
                message="Message text must not be empty.",
            )
        if len(body.text) > cfg.max_text_len:
            return _error_response(
                status_code=422,
                code="LIMIT_EXCEEDED",
                message=f"Message text exceeds MAX_TEXT_LEN={cfg.max_text_len}.",
            )

        policy_manager: PolicyManager = application.state.policy_manager
        snapshot = policy_manager.snapshot(body.model)
        assert engine.contracts is not None
        rid = get_request_id() or generate_request_id()

        t0 = time.perf_counter()
        inference_result = engine.predict_logits([body.text], model=body.model)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        resp = route_logits(
            inference_result.logits[0],
            model=body.model,
            request_id=rid,
            latency_ms=latency_ms,
            runtime_used=inference_result.runtime_used,
            model_version=inference_result.model_version,
            contracts=engine.contracts,
            snapshot=snapshot,
        )
        _record_prediction_safe(
            application,
            resp,
            text_len=len(body.text),
            text_sha256=hash_text(body.text, cfg.text_hash_salt),
            logger=logger,
        )
        log_event(
            logger,
            "route.ok",
            request_id=rid,
            model=body.model,
            action=resp.action,
            risk_tier=resp.risk_tier,
            latency_ms=round(resp.latency_ms, 3),
        )
        return resp

    @application.post(
        "/v1/compare",
        response_model=CompareResponse,
        responses={
            422: {"model": ErrorEnvelope},
            503: {"model": ErrorEnvelope},
        },
        tags=["routing"],
    )
    def compare_models(body: CompareRequest) -> CompareResponse | JSONResponse:
        not_ready = _require_ready(application)
        if not_ready is not None:
            return not_ready
        if not body.text.strip():
            return _error_response(
                status_code=422,
                code="VALIDATION_ERROR",
                message="Message text must not be empty.",
            )
        if len(body.text) > cfg.max_text_len:
            return _error_response(
                status_code=422,
                code="LIMIT_EXCEEDED",
                message=f"Message text exceeds MAX_TEXT_LEN={cfg.max_text_len}.",
            )

        policy_manager: PolicyManager = application.state.policy_manager
        assert engine.contracts is not None
        tuned_rid = get_request_id() or generate_request_id()
        baseline_rid = generate_request_id()

        base_snap = policy_manager.snapshot("baseline")
        t0 = time.perf_counter()
        base_inf = engine.predict_logits([body.text], model="baseline")
        base_ms = (time.perf_counter() - t0) * 1000.0
        baseline_resp = route_logits(
            base_inf.logits[0],
            model="baseline",
            request_id=baseline_rid,
            latency_ms=base_ms,
            runtime_used=base_inf.runtime_used,
            model_version=base_inf.model_version,
            contracts=engine.contracts,
            snapshot=base_snap,
        )

        tuned_snap = policy_manager.snapshot("tuned")
        t1 = time.perf_counter()
        tuned_inf = engine.predict_logits([body.text], model="tuned")
        tuned_ms = (time.perf_counter() - t1) * 1000.0
        tuned_resp = route_logits(
            tuned_inf.logits[0],
            model="tuned",
            request_id=tuned_rid,
            latency_ms=tuned_ms,
            runtime_used=tuned_inf.runtime_used,
            model_version=tuned_inf.model_version,
            contracts=engine.contracts,
            snapshot=tuned_snap,
        )

        # Per docs/CONTRACTS.md §3.2, persist only the tuned prediction for feedback.
        _record_prediction_safe(
            application,
            tuned_resp,
            text_len=len(body.text),
            text_sha256=hash_text(body.text, cfg.text_hash_salt),
            logger=logger,
        )
        delta_flags = compute_delta_flags(baseline_resp, tuned_resp)
        log_event(
            logger,
            "compare.ok",
            request_id=tuned_rid,
            delta_flags=delta_flags,
            baseline_action=baseline_resp.action,
            tuned_action=tuned_resp.action,
        )
        return CompareResponse(
            baseline=baseline_resp,
            tuned=tuned_resp,
            delta_flags=delta_flags,
        )

    @application.post(
        "/v1/route/batch",
        response_model=BatchResponse,
        responses={
            413: {"model": ErrorEnvelope},
            422: {"model": ErrorEnvelope},
            503: {"model": ErrorEnvelope},
        },
        tags=["routing"],
    )
    async def route_batch(request: Request) -> BatchResponse | JSONResponse:
        not_ready = _require_ready(application)
        if not_ready is not None:
            return not_ready
        assert engine.contracts is not None
        policy_manager: PolicyManager = application.state.policy_manager
        batch_rid = get_request_id() or generate_request_id()
        content_type = request.headers.get("content-type", "").lower()

        try:
            if content_type.startswith("multipart/form-data"):
                raw_body = await _read_body_capped(
                    request, cfg.max_csv_bytes + _MULTIPART_OVERHEAD_BYTES
                )
                if raw_body is None:
                    return _error_response(
                        status_code=413,
                        code="PAYLOAD_TOO_LARGE",
                        message=f"Upload exceeds MAX_CSV_BYTES={cfg.max_csv_bytes}.",
                    )
                form = await _replay_request(request, raw_body).form()
                try:
                    upload = form.get("file")
                    if upload is None or not hasattr(upload, "read"):
                        return _error_response(
                            status_code=422,
                            code="VALIDATION_ERROR",
                            message="Multipart request must include a 'file' upload.",
                        )
                    raw_model = str(form.get("model") or "tuned").strip()
                    if raw_model not in {"tuned", "baseline"}:
                        return _error_response(
                            status_code=422,
                            code="VALIDATION_ERROR",
                            message="Model must be 'tuned' or 'baseline'.",
                        )
                    model_name: ModelName = raw_model  # type: ignore[assignment]
                    file_bytes = await upload.read()  # type: ignore[union-attr]
                    if len(file_bytes) > cfg.max_csv_bytes:
                        return _error_response(
                            status_code=413,
                            code="PAYLOAD_TOO_LARGE",
                            message=f"File exceeds MAX_CSV_BYTES={cfg.max_csv_bytes}.",
                        )
                    rows = parse_csv_or_tsv_batch(
                        file_bytes,
                        filename=getattr(upload, "filename", None),
                        content_type=getattr(upload, "content_type", None),
                        max_items=cfg.max_batch_items,
                    )
                finally:
                    await form.close()
            else:
                raw_body = await _read_body_capped(request, cfg.max_body_bytes)
                if raw_body is None:
                    return _error_response(
                        status_code=413,
                        code="PAYLOAD_TOO_LARGE",
                        message=f"Request body exceeds MAX_BODY_BYTES={cfg.max_body_bytes}.",
                    )
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return _error_response(
                        status_code=422,
                        code="VALIDATION_ERROR",
                        message="Invalid UTF-8 JSON body.",
                    )
                if not isinstance(payload, dict):
                    return _error_response(
                        status_code=422,
                        code="VALIDATION_ERROR",
                        message="JSON batch body must be an object.",
                    )
                unknown_keys = set(payload.keys()) - {"items", "model"}
                if unknown_keys:
                    return _error_response(
                        status_code=422,
                        code="VALIDATION_ERROR",
                        message="Unexpected field in batch request body.",
                    )
                raw_items = payload.get("items")
                if not isinstance(raw_items, list) or not raw_items:
                    return _error_response(
                        status_code=422,
                        code="VALIDATION_ERROR",
                        message="Batch 'items' must be a non-empty list.",
                    )
                if len(raw_items) > cfg.max_batch_items:
                    return _error_response(
                        status_code=422,
                        code="LIMIT_EXCEEDED",
                        message=(
                            f"Batch has {len(raw_items)} items, exceeding "
                            f"MAX_BATCH_ITEMS={cfg.max_batch_items}."
                        ),
                    )
                raw_model_val = payload.get("model", "tuned")
                if raw_model_val not in {"tuned", "baseline"}:
                    return _error_response(
                        status_code=422,
                        code="VALIDATION_ERROR",
                        message="Model must be 'tuned' or 'baseline'.",
                    )
                model_name = raw_model_val
                rows = rows_from_json_items(raw_items, max_items=cfg.max_batch_items)
        except BatchInputError as exc:
            return _error_response(
                status_code=exc.status_code,
                code=exc.code,  # type: ignore[arg-type]
                message=str(exc),
            )

        snapshot = policy_manager.snapshot(model_name)
        resp = run_batch(
            rows,
            model=model_name,
            batch_request_id=batch_rid,
            engine=engine,
            contracts=engine.contracts,
            snapshot=snapshot,
            settings=cfg,
            request_id_factory=generate_request_id,
        )
        log_event(
            logger,
            "batch.ok",
            request_id=batch_rid,
            model=model_name,
            n=resp.summary.n,
            ok=resp.summary.ok,
            errors=resp.summary.errors,
        )
        return resp

    application.include_router(feedback_policy_router)

    return application


app = create_app()
