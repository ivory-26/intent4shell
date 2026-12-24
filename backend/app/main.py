"""FastAPI application scaffold for IntentFit / intent4shell."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.config import Settings
from backend.app.inference import InferenceEngine
from backend.app.schemas import ErrorBody, ErrorCode, ErrorEnvelope, HealthResponse, ReadyResponse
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


def _sanitize_validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    """Strip user input values from 422 errors so raw text is never echoed."""
    sanitized: list[dict[str, Any]] = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", ())]
        sanitized.append(
            {
                "loc": loc,
                "type": str(err.get("type", "value_error")),
                "msg": str(err.get("msg", "Invalid input")),
            }
        )
    return sanitized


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

        application.state.ready = True
        application.state.readiness_reasons = []
        metrics.service_ready.set(1)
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
    application.state.engine = engine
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
        }
        return ReadyResponse(status="ready", checks=checks)

    return application


app = create_app()
