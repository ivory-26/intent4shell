"""FastAPI application scaffold for IntentFit / intent4shell."""

from __future__ import annotations

import asyncio
import json
import sqlite3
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

from backend.app.auth import extract_api_key, is_public_path
from backend.app.batch import (
    BatchInputError,
    parse_csv_or_tsv_batch,
    rows_from_json_items,
    run_batch,
)
from backend.app.clients_store import ApiClientStore
from backend.app.config import CONTRACT_VERSION, Settings
from backend.app.http_cache import (
    if_none_match_matches,
    not_modified_response,
)
from backend.app.inference import InferenceEngine
from backend.app.rbac import has_permission, resolve_route_permission
from backend.app.response_cache import (
    ResponseCache,
    resolve_cache_secret,
    should_bypass_cache,
)
from backend.app.router import PolicyManager, compute_delta_flags, route_logits, verify_admin_token
from backend.app.middleware import (
    InFlightLimiter,
    JsonBodyLimitMiddleware,
    RateLimitDecision,
    RateLimiter,
    apply_rate_limit_headers,
    apply_security_headers,
    extract_client_ip,
    read_body_capped,
    replay_request,
)
from backend.app.reports import ReportStore
from backend.app.routes_feedback_policy import router as feedback_policy_router
from backend.app.services.input_guard import (
    GUARD_REASON_HEADER,
    HANDLING_MODE_HEADER,
    evaluate_input_guard,
    guard_headers,
)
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
    extra_headers: dict[str, str] | None = None,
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
    headers = {"X-Request-ID": rid}
    if extra_headers:
        headers.update(extra_headers)
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(mode="json"),
        headers=headers,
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
    client_id: str | None = None,
    logger: Any,
) -> None:
    """Invoke the anonymized prediction recorder hook; fail open on errors."""
    recorder = getattr(application.state, "prediction_recorder", None)
    if recorder is None:
        return
    try:
        if client_id is not None:
            recorder(
                response,
                text_len=text_len,
                text_sha256=text_sha256,
                client_id=client_id,
            )
        else:
            recorder(response, text_len=text_len, text_sha256=text_sha256)
    except Exception as exc:
        log_event(
            logger,
            "prediction_recorder.failed",
            request_id=response.request_id,
            exc_type=type(exc).__name__,
        )


_MULTIPART_OVERHEAD_BYTES = 64 * 1024
_RATE_LIMITED_PATHS: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/v1/route"),
        ("POST", "/v1/compare"),
        ("POST", "/v1/route/batch"),
        ("POST", "/v1/feedback"),
        ("PUT", "/v1/policy"),
    }
)
_SMALL_JSON_CAP_PATHS: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/v1/route"),
        ("POST", "/v1/compare"),
        ("POST", "/v1/feedback"),
        ("PUT", "/v1/policy"),
    }
)
_INFERENCE_PATHS: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/v1/route"),
        ("POST", "/v1/compare"),
        ("POST", "/v1/route/batch"),
    }
)


def _accepts_gzip(header: str) -> bool:
    """Parse HTTP Accept-Encoding q-values so ``gzip;q=0`` disables gzip and ``*`` enables it."""
    if not header:
        return False
    wildcard_q: float | None = None
    for part in header.split(","):
        token_parts = [p.strip().lower() for p in part.split(";") if p.strip()]
        if not token_parts:
            continue
        encoding = token_parts[0]
        if encoding not in {"gzip", "*"}:
            continue
        q_val = 1.0
        for param in token_parts[1:]:
            if param.startswith("q="):
                try:
                    q_val = float(param[2:].strip())
                except ValueError:
                    q_val = 0.0
                break
        if encoding == "gzip":
            return q_val > 0.0
        wildcard_q = q_val
    return wildcard_q is not None and wildcard_q > 0.0


def _finalize_response(
    response: Response,
    *,
    request: Request,
    rid: str,
    started: float,
    metrics: MetricsRegistry,
    logger: Any,
) -> Response:
    elapsed_s = max(0.0, time.perf_counter() - started)
    response.headers["X-Request-ID"] = rid
    apply_security_headers(response, path=request.url.path)
    route = request.scope.get("route")
    if route is not None:
        route_path = getattr(route, "path", "unmatched")
    elif (request.method, request.url.path) in _RATE_LIMITED_PATHS:
        route_path = request.url.path
    else:
        route_path = "unmatched"
    metrics.http_requests_total.labels(
        method=request.method,
        route=route_path,
        status=str(response.status_code),
    ).inc()
    metrics.http_request_duration_seconds.labels(
        method=request.method,
        route=route_path,
    ).observe(elapsed_s)
    log_fields: dict[str, Any] = {
        "method": request.method,
        "route": route_path,
        "status": response.status_code,
        "latency_ms": round(elapsed_s * 1000.0, 3),
    }
    log_model = getattr(request.state, "log_model", None)
    log_action = getattr(request.state, "log_action", None)
    if log_model is not None:
        log_fields["model"] = log_model
    if log_action is not None:
        log_fields["action"] = log_action
    log_event(logger, "http.request", request_id=rid, **log_fields)
    return response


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
        405: "VALIDATION_ERROR",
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
        report_store = ReportStore()
        report_store.load(cfg.artifacts_dir / "reports")
        application.state.report_store = report_store

        store: PredictionStore | None = None
        client_store: ApiClientStore | None = None
        readiness_reasons: list[str] = []
        storage_ready = True
        if cfg.auth_enabled and cfg.feedback_storage != "sqlite":
            raise RuntimeError(
                "AUTH_ENABLED=true requires FEEDBACK_STORAGE=sqlite to verify API keys."
            )
        if cfg.feedback_storage == "sqlite":
            store = PredictionStore(
                cfg.sqlite_path,
                journal_mode=cfg.sqlite_journal_mode,
                retention_days=cfg.feedback_retention_days,
            )
            try:
                store.initialize()
                client_store = ApiClientStore(store)
                application.state.prediction_store = store
                application.state.client_store = client_store
                application.state.prediction_recorder = store.record_prediction
            except Exception as exc:
                if cfg.auth_enabled:
                    metrics.store_errors_total.labels(operation="initialize").inc()
                    log_event(logger, "store.init_failed", exc_type=type(exc).__name__)
                    raise RuntimeError(
                        "AUTH_ENABLED=true failed to initialize SQLite API key store."
                    ) from exc
                # Routing fails open, while /readyz reports 503 until storage initializes.
                metrics.store_errors_total.labels(operation="initialize").inc()
                log_event(logger, "store.init_failed", exc_type=type(exc).__name__)
                application.state.prediction_store = None
                application.state.client_store = None
                application.state.prediction_recorder = None
                storage_ready = False
                readiness_reasons.append("feedback_storage_unavailable")
        else:
            application.state.prediction_store = None
            application.state.client_store = None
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
            reports_loaded=report_store.loaded_names(),
            runtime_mode="stub" if cfg.inference_stub else cfg.runtime_mode,
        )

        stop_lag_monitor = asyncio.Event()

        async def _monitor_event_loop_lag() -> None:
            interval = 0.25
            loop = asyncio.get_running_loop()
            while not stop_lag_monitor.is_set():
                expected = loop.time() + interval
                try:
                    await asyncio.wait_for(stop_lag_monitor.wait(), timeout=interval)
                    break
                except asyncio.TimeoutError:
                    lag = max(0.0, loop.time() - expected)
                    metrics.event_loop_lag_seconds.set(lag)

        lag_task = asyncio.create_task(_monitor_event_loop_lag())
        try:
            yield
        finally:
            stop_lag_monitor.set()
            lag_task.cancel()
            try:
                await lag_task
            except asyncio.CancelledError:
                pass
            application.state.ready = False
            application.state.readiness_reasons = ["shutting_down"]
            metrics.service_ready.set(0)
            if store is not None:
                store.close()
            engine.close()
            log_event(logger, "shutdown.complete")

    application = FastAPI(
        title="IntentFit Routing API",
        version="1.2.0",
        docs_url="/docs" if cfg.docs_enabled else None,
        openapi_url="/openapi.json" if cfg.docs_enabled else None,
        redoc_url=None,
        lifespan=lifespan,
    )

    rate_limiter = RateLimiter(
        enabled=cfg.rate_limit_enabled,
        per_ip_rps=cfg.rate_limit_per_ip_rps,
        per_ip_burst=cfg.rate_limit_per_ip_burst,
        global_rps=cfg.rate_limit_global_rps,
        global_burst=cfg.rate_limit_global_burst,
        client_rps=cfg.rate_limit_client_rps,
        client_burst=cfg.rate_limit_client_burst,
        admin_rps=cfg.rate_limit_admin_rps,
        admin_burst=cfg.rate_limit_admin_burst,
        viewer_rps=cfg.rate_limit_viewer_rps,
        viewer_burst=cfg.rate_limit_viewer_burst,
    )
    in_flight_limiter = InFlightLimiter(max_in_flight=cfg.max_in_flight_requests)
    application.state.rate_limiter = rate_limiter
    application.state.in_flight_limiter = in_flight_limiter
    application.state.report_store = ReportStore()
    cache_secret, cache_secret_source = resolve_cache_secret(
        response_cache_secret=cfg.response_cache_secret,
        text_hash_salt=cfg.text_hash_salt,
    )
    response_cache = ResponseCache(
        enabled=cfg.response_cache_enabled,
        max_entries=cfg.response_cache_max_entries,
        ttl_seconds=cfg.response_cache_ttl_seconds,
        secret=cache_secret,
        secret_source=cache_secret_source,
    )
    application.state.response_cache = response_cache
    application.state.settings = cfg
    application.state.logger = logger
    application.state.engine = engine
    application.state.policy_manager = None
    application.state.prediction_store = None
    application.state.client_store = None
    application.state.prediction_recorder = None
    application.state.storage_ready = False
    application.state.metrics = metrics
    application.state.ready = False
    application.state.readiness_reasons = ["starting"]

    application.add_middleware(
        JsonBodyLimitMiddleware,
        paths=_SMALL_JSON_CAP_PATHS,
        max_bytes=cfg.json_body_bytes_default,
    )

    @application.middleware("http")
    async def request_guard_middleware(
        request: Request, call_next: Callable[[Request], Any]
    ) -> Response:
        incoming = request.headers.get("X-Request-ID", "").strip()
        rid = incoming if REQUEST_ID_PATTERN.match(incoming) else generate_request_id()
        token = set_request_id(rid)
        t_start = time.perf_counter()
        request.state.request_started = t_start
        request.state.principal = None
        route_key = (request.method, request.url.path)
        acquired_slot = False
        rl_decision: RateLimitDecision | None = None
        response: Response

        try:
            auth_required = cfg.auth_enabled and not is_public_path(
                request.url.path, request.method
            )
            client_ip = (
                extract_client_ip(request, trust_proxy=cfg.trust_proxy_headers)
                if (route_key in _RATE_LIMITED_PATHS or auth_required)
                else ""
            )

            # For auth-required routes, peek IP/global before touching SQLite so
            # unauthenticated floods are blocked without double-charging valid clients.
            # Identity is unknown pre-auth, so rejections emit role="anonymous".
            if auth_required:
                peek_dec = rate_limiter.peek_ip_and_global(client_ip)
                if not peek_dec.allowed:
                    metrics.record_rate_limit_rejection(peek_dec.scope, None)
                    response = _error_response(
                        status_code=429,
                        code="RATE_LIMITED",
                        message="Rate limit exceeded. Retry later.",
                        request_id=rid,
                    )
                    apply_rate_limit_headers(response, peek_dec)
                    return _finalize_response(
                        response,
                        request=request,
                        rid=rid,
                        started=t_start,
                        metrics=metrics,
                        logger=logger,
                    )
            elif route_key in _RATE_LIMITED_PATHS:
                rl_decision = rate_limiter.check(client_ip)
                if not rl_decision.allowed:
                    metrics.record_rate_limit_rejection(rl_decision.scope, None)
                    response = _error_response(
                        status_code=429,
                        code="RATE_LIMITED",
                        message="Rate limit exceeded. Retry later.",
                        request_id=rid,
                    )
                    apply_rate_limit_headers(response, rl_decision)
                    return _finalize_response(
                        response,
                        request=request,
                        rid=rid,
                        started=t_start,
                        metrics=metrics,
                        logger=logger,
                    )

            if auth_required:
                principal: dict[str, str] | None = None
                # Backward-compatible ADMIN_TOKEN fallback (only when explicitly configured).
                if cfg.admin_token:
                    admin_candidate = request.headers.get("X-Admin-Token", "").strip()
                    if not admin_candidate:
                        auth_hdr = request.headers.get("Authorization", "").strip()
                        if auth_hdr.lower().startswith("bearer "):
                            admin_candidate = auth_hdr[7:].strip()
                    if admin_candidate and verify_admin_token(admin_candidate, cfg.admin_token):
                        principal = {
                            "client_id": "admin_token",
                            "role": "admin",
                            "key_prefix": "admin_token",
                        }

                if principal is None:
                    cstore: ApiClientStore | None = application.state.client_store
                    if cstore is None:
                        response = _error_response(
                            status_code=503,
                            code="STORAGE_UNAVAILABLE",
                            message="Authentication store unavailable.",
                            request_id=rid,
                        )
                        return _finalize_response(
                            response,
                            request=request,
                            rid=rid,
                            started=t_start,
                            metrics=metrics,
                            logger=logger,
                        )
                    raw_key = extract_api_key(request)
                    if raw_key is not None:
                        try:
                            principal = await asyncio.to_thread(
                                cstore.verify_api_key,
                                raw_key,
                                pepper=cfg.api_key_pepper or "",
                            )
                        except (sqlite3.Error, OSError) as exc:
                            log_event(
                                logger,
                                "auth.storage_error",
                                request_id=rid,
                                exc_type=type(exc).__name__,
                            )
                            response = _error_response(
                                status_code=503,
                                code="STORAGE_UNAVAILABLE",
                                message="Authentication store unavailable.",
                                request_id=rid,
                            )
                            return _finalize_response(
                                response,
                                request=request,
                                rid=rid,
                                started=t_start,
                                metrics=metrics,
                                logger=logger,
                            )
                        except Exception as exc:
                            log_event(
                                logger,
                                "auth.verify_error",
                                request_id=rid,
                                exc_type=type(exc).__name__,
                            )
                            response = _error_response(
                                status_code=500,
                                code="INTERNAL_ERROR",
                                message="Authentication error.",
                                request_id=rid,
                            )
                            return _finalize_response(
                                response,
                                request=request,
                                rid=rid,
                                started=t_start,
                                metrics=metrics,
                                logger=logger,
                            )
                if principal is None:
                    # Count failed auth attempts against IP/global buckets.
                    fail_dec = rate_limiter.check(client_ip)
                    if not fail_dec.allowed:
                        metrics.record_rate_limit_rejection(fail_dec.scope, None)
                        response = _error_response(
                            status_code=429,
                            code="RATE_LIMITED",
                            message="Rate limit exceeded. Retry later.",
                            request_id=rid,
                        )
                        apply_rate_limit_headers(response, fail_dec)
                        return _finalize_response(
                            response,
                            request=request,
                            rid=rid,
                            started=t_start,
                            metrics=metrics,
                            logger=logger,
                        )
                    response = _error_response(
                        status_code=401,
                        code="UNAUTHORIZED",
                        message="Valid API key required.",
                        request_id=rid,
                    )
                    response.headers["WWW-Authenticate"] = "Bearer"
                    apply_rate_limit_headers(response, fail_dec)
                    return _finalize_response(
                        response,
                        request=request,
                        rid=rid,
                        started=t_start,
                        metrics=metrics,
                        logger=logger,
                    )
                request.state.principal = principal

                # Consume composite per-client + global quota once per authenticated request
                # (per-IP is checked via non-consuming pre-auth peek only).
                rl_decision = rate_limiter.check(
                    client_ip,
                    client_id=principal.get("client_id"),
                    role=principal.get("role"),
                )
                if not rl_decision.allowed:
                    metrics.record_rate_limit_rejection(rl_decision.scope, principal.get("role"))
                    response = _error_response(
                        status_code=429,
                        code="RATE_LIMITED",
                        message="Rate limit exceeded. Retry later.",
                        request_id=rid,
                    )
                    apply_rate_limit_headers(response, rl_decision)
                    return _finalize_response(
                        response,
                        request=request,
                        rid=rid,
                        started=t_start,
                        metrics=metrics,
                        logger=logger,
                    )

                required_perm, route_label = resolve_route_permission(
                    request.method, request.url.path
                )
                if not has_permission(principal.get("role"), required_perm):
                    metrics.record_authz_denial(principal.get("role"), route_label)
                    log_event(
                        logger,
                        "authz.denied",
                        request_id=rid,
                        client_id=principal.get("client_id"),
                        key_prefix=principal.get("key_prefix"),
                        role=principal.get("role"),
                        permission=required_perm or "unmapped",
                        route=route_label,
                        method=request.method,
                    )
                    response = _error_response(
                        status_code=403,
                        code="FORBIDDEN",
                        message="Insufficient permissions for this operation.",
                        request_id=rid,
                    )
                    if rl_decision is not None:
                        apply_rate_limit_headers(response, rl_decision)
                    return _finalize_response(
                        response,
                        request=request,
                        rid=rid,
                        started=t_start,
                        metrics=metrics,
                        logger=logger,
                    )

            if route_key in _INFERENCE_PATHS:
                if not in_flight_limiter.acquire():
                    response = _error_response(
                        status_code=503,
                        code="OVERLOADED",
                        message="Server busy; try again shortly.",
                        request_id=rid,
                    )
                    if rl_decision is not None:
                        apply_rate_limit_headers(response, rl_decision)
                    return _finalize_response(
                        response,
                        request=request,
                        rid=rid,
                        started=t_start,
                        metrics=metrics,
                        logger=logger,
                    )
                acquired_slot = True

            try:
                response = await call_next(request)
            except Exception:
                # Handle unexpected exceptions inside the middleware so X-Request-ID,
                # security headers, metrics, and sanitized traceback logs are always emitted.
                logger.error("request.unhandled_error", exc_info=True, extra={"request_id": rid})
                response = _error_response(
                    status_code=500,
                    code="INTERNAL_ERROR",
                    message="Internal server error.",
                    request_id=rid,
                )
            if rl_decision is not None:
                apply_rate_limit_headers(response, rl_decision)
            return _finalize_response(
                response,
                request=request,
                rid=rid,
                started=t_start,
                metrics=metrics,
                logger=logger,
            )
        finally:
            if acquired_slot:
                in_flight_limiter.release()
            reset_request_id(token)

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        extra_headers: dict[str, str] | None = None
        if request.url.path in ("/v1/route", "/v1/compare"):
            extra_headers = {
                HANDLING_MODE_HEADER: "deterministic_negated",
                GUARD_REASON_HEADER: "validation_error",
            }
        return _error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            details={"errors": _sanitize_validation_errors(exc)},
            extra_headers=extra_headers,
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
    def healthz(response: Response) -> HealthResponse:
        response.headers["Cache-Control"] = "no-store"
        return HealthResponse.model_validate(engine.health_metadata())

    @application.get(
        "/readyz",
        response_model=ReadyResponse,
        responses={503: {"model": ErrorEnvelope}},
        tags=["health"],
    )
    def readyz(response: Response) -> ReadyResponse | JSONResponse:
        reasons: list[str] = list(application.state.readiness_reasons)
        if not application.state.ready or not engine.warm:
            if not reasons:
                reasons = ["models_not_warm"]
            err_resp = _error_response(
                status_code=503,
                code="NOT_READY",
                message="Service is not ready.",
                details={"reasons": reasons},
            )
            err_resp.headers["Cache-Control"] = "no-store"
            return err_resp
        checks = {
            "contracts": engine.contracts is not None,
            "models_warm": engine.warm,
            "models_loaded": sorted(engine.models.keys()),
            "policies_loaded": sorted(engine.policies.keys()),
            "feedback_storage": cfg.feedback_storage,
            "storage_ready": bool(application.state.storage_ready),
        }
        response.headers["Cache-Control"] = "no-store"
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
    def route_single(
        body: RouteRequest,
        request: Request,
        response: Response,
    ) -> RouteResponse | JSONResponse:
        not_ready = _require_ready(application)
        if not_ready is not None:
            return not_ready
        # Enforce length cap before guard regexes so over-length junk returns LIMIT_EXCEEDED.
        if len(body.text) > cfg.max_text_len:
            return _error_response(
                status_code=422,
                code="LIMIT_EXCEEDED",
                message=f"Message text exceeds MAX_TEXT_LEN={cfg.max_text_len}.",
                extra_headers={
                    HANDLING_MODE_HEADER: "deterministic_negated",
                    GUARD_REASON_HEADER: "limit_exceeded",
                },
            )
        guard = evaluate_input_guard(body.text)
        if guard.blocked:
            return _error_response(
                status_code=422,
                code="VALIDATION_ERROR",
                message=guard.message,
                details={"handling_mode": guard.handling_mode, "guard_reason": guard.guard_reason},
                extra_headers=guard_headers(guard),
            )
        response.headers.update(guard_headers(guard))

        policy_manager: PolicyManager = application.state.policy_manager
        snapshot = policy_manager.snapshot(body.model)
        assert engine.contracts is not None
        rid = get_request_id() or generate_request_id()
        cache_ref: ResponseCache = application.state.response_cache
        cache_key: str | None = None
        cache_epoch: int | None = None
        cache_result: str | None = None
        resp: RouteResponse | None = None

        if cache_ref.enabled:
            if should_bypass_cache(request.headers.get("cache-control")):
                cache_result = "bypass"
                metrics.response_cache_requests_total.labels(
                    endpoint="route", result="bypass"
                ).inc()
                response.headers["X-Cache"] = "BYPASS"
            else:
                runner = engine.models[body.model]
                cache_epoch = cache_ref.epoch
                cache_key = cache_ref.build_route_key(
                    contract_version=CONTRACT_VERSION,
                    model=body.model,
                    model_version=runner.model_version,
                    policy_version=snapshot.policy_version,
                    runtime_mode=cfg.runtime_mode,
                    text=body.text,
                )
                t_lookup = time.perf_counter()
                cached_payload = cache_ref.get(cache_key)
                if cached_payload is not None:
                    hit_latency_ms = max(0.0, (time.perf_counter() - t_lookup) * 1000.0)
                    cached_payload["request_id"] = rid
                    cached_payload["latency_ms"] = hit_latency_ms
                    resp = RouteResponse.model_validate(cached_payload)
                    cache_result = "hit"
                    metrics.response_cache_requests_total.labels(
                        endpoint="route", result="hit"
                    ).inc()
                    response.headers["X-Cache"] = "HIT"
                else:
                    cache_result = "miss"
                    metrics.response_cache_requests_total.labels(
                        endpoint="route", result="miss"
                    ).inc()
                    response.headers["X-Cache"] = "MISS"

        if resp is None:
            t0 = time.perf_counter()
            wait_s = max(0.0, t0 - getattr(request.state, "request_started", t0))
            inference_result = engine.predict_logits([body.text], model=body.model)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            metrics.record_inference_call(body.model, batch_size=1, wait_s=wait_s)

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
            if cache_key is not None:
                stored = resp.model_dump(mode="json")
                stored.pop("request_id", None)
                stored.pop("latency_ms", None)
                evictions = cache_ref.set(cache_key, stored, expected_epoch=cache_epoch)
                if evictions:
                    metrics.response_cache_evictions_total.inc(evictions)

        principal = getattr(request.state, "principal", None)
        _record_prediction_safe(
            application,
            resp,
            text_len=len(body.text),
            text_sha256=hash_text(body.text, cfg.text_hash_salt),
            client_id=principal["client_id"] if isinstance(principal, dict) else None,
            logger=logger,
        )
        metrics.record_routing(body.model, resp)
        request.state.log_model = body.model
        request.state.log_action = resp.action
        log_fields: dict[str, Any] = {
            "model": body.model,
            "action": resp.action,
            "risk_tier": resp.risk_tier,
            "latency_ms": round(resp.latency_ms, 3),
        }
        if cache_result is not None:
            log_fields["cache_status"] = cache_result
        log_event(logger, "route.ok", request_id=rid, **log_fields)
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
    def compare_models(
        body: CompareRequest,
        request: Request,
        response: Response,
    ) -> CompareResponse | JSONResponse:
        not_ready = _require_ready(application)
        if not_ready is not None:
            return not_ready
        # Enforce length cap before guard regexes so over-length junk returns LIMIT_EXCEEDED.
        if len(body.text) > cfg.max_text_len:
            return _error_response(
                status_code=422,
                code="LIMIT_EXCEEDED",
                message=f"Message text exceeds MAX_TEXT_LEN={cfg.max_text_len}.",
                extra_headers={
                    HANDLING_MODE_HEADER: "deterministic_negated",
                    GUARD_REASON_HEADER: "limit_exceeded",
                },
            )
        guard = evaluate_input_guard(body.text)
        if guard.blocked:
            return _error_response(
                status_code=422,
                code="VALIDATION_ERROR",
                message=guard.message,
                details={"handling_mode": guard.handling_mode, "guard_reason": guard.guard_reason},
                extra_headers=guard_headers(guard),
            )
        response.headers.update(guard_headers(guard))

        policy_manager: PolicyManager = application.state.policy_manager
        assert engine.contracts is not None
        tuned_rid = get_request_id() or generate_request_id()
        baseline_rid = generate_request_id()

        base_snap = policy_manager.snapshot("baseline")
        tuned_snap = policy_manager.snapshot("tuned")
        cache_ref: ResponseCache = application.state.response_cache
        cache_key: str | None = None
        cache_epoch: int | None = None
        cache_result: str | None = None
        baseline_resp: RouteResponse | None = None
        tuned_resp: RouteResponse | None = None

        if cache_ref.enabled:
            if should_bypass_cache(request.headers.get("cache-control")):
                cache_result = "bypass"
                metrics.response_cache_requests_total.labels(
                    endpoint="compare", result="bypass"
                ).inc()
                response.headers["X-Cache"] = "BYPASS"
            else:
                base_runner = engine.models["baseline"]
                tuned_runner = engine.models["tuned"]
                cache_epoch = cache_ref.epoch
                cache_key = cache_ref.build_compare_key(
                    contract_version=CONTRACT_VERSION,
                    baseline_model_version=base_runner.model_version,
                    baseline_policy_version=base_snap.policy_version,
                    tuned_model_version=tuned_runner.model_version,
                    tuned_policy_version=tuned_snap.policy_version,
                    runtime_mode=cfg.runtime_mode,
                    text=body.text,
                )
                t_lookup = time.perf_counter()
                cached_payload = cache_ref.get(cache_key)
                if cached_payload is not None:
                    lookup_ms = max(0.0, (time.perf_counter() - t_lookup) * 1000.0)
                    base_data = dict(cached_payload["baseline"])
                    base_data["request_id"] = baseline_rid
                    base_data["latency_ms"] = lookup_ms
                    tuned_data = dict(cached_payload["tuned"])
                    tuned_data["request_id"] = tuned_rid
                    tuned_data["latency_ms"] = lookup_ms
                    baseline_resp = RouteResponse.model_validate(base_data)
                    tuned_resp = RouteResponse.model_validate(tuned_data)
                    cache_result = "hit"
                    metrics.response_cache_requests_total.labels(
                        endpoint="compare", result="hit"
                    ).inc()
                    response.headers["X-Cache"] = "HIT"
                else:
                    cache_result = "miss"
                    metrics.response_cache_requests_total.labels(
                        endpoint="compare", result="miss"
                    ).inc()
                    response.headers["X-Cache"] = "MISS"

        if baseline_resp is None or tuned_resp is None:
            t0 = time.perf_counter()
            base_wait_s = max(0.0, t0 - getattr(request.state, "request_started", t0))
            base_inf = engine.predict_logits([body.text], model="baseline")
            base_ms = (time.perf_counter() - t0) * 1000.0
            metrics.record_inference_call("baseline", batch_size=1, wait_s=base_wait_s)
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

            t1 = time.perf_counter()
            # Time before tuned inference begins (includes baseline call on this compare request).
            tuned_wait_s = max(0.0, t1 - t0)
            tuned_inf = engine.predict_logits([body.text], model="tuned")
            tuned_ms = (time.perf_counter() - t1) * 1000.0
            metrics.record_inference_call("tuned", batch_size=1, wait_s=tuned_wait_s)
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
            if cache_key is not None:
                base_stored = baseline_resp.model_dump(mode="json")
                base_stored.pop("request_id", None)
                base_stored.pop("latency_ms", None)
                tuned_stored = tuned_resp.model_dump(mode="json")
                tuned_stored.pop("request_id", None)
                tuned_stored.pop("latency_ms", None)
                evictions = cache_ref.set(
                    cache_key,
                    {"baseline": base_stored, "tuned": tuned_stored},
                    expected_epoch=cache_epoch,
                )
                if evictions:
                    metrics.response_cache_evictions_total.inc(evictions)

        # Per docs/CONTRACTS.md §3.2, persist only the tuned prediction for feedback.
        principal = getattr(request.state, "principal", None)
        _record_prediction_safe(
            application,
            tuned_resp,
            text_len=len(body.text),
            text_sha256=hash_text(body.text, cfg.text_hash_salt),
            client_id=principal["client_id"] if isinstance(principal, dict) else None,
            logger=logger,
        )
        metrics.record_routing("baseline", baseline_resp)
        metrics.record_routing("tuned", tuned_resp)
        request.state.log_model = "tuned"
        request.state.log_action = tuned_resp.action
        delta_flags = compute_delta_flags(baseline_resp, tuned_resp)
        log_fields: dict[str, Any] = {
            "delta_flags": delta_flags,
            "baseline_action": baseline_resp.action,
            "tuned_action": tuned_resp.action,
        }
        if cache_result is not None:
            log_fields["cache_status"] = cache_result
        log_event(logger, "compare.ok", request_id=tuned_rid, **log_fields)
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
                raw_body = await read_body_capped(
                    request, cfg.max_csv_bytes + _MULTIPART_OVERHEAD_BYTES
                )
                if raw_body is None:
                    return _error_response(
                        status_code=413,
                        code="PAYLOAD_TOO_LARGE",
                        message=f"Upload exceeds MAX_CSV_BYTES={cfg.max_csv_bytes}.",
                    )
                try:
                    form = await replay_request(request, raw_body).form(max_files=1, max_fields=4)
                except Exception:
                    return _error_response(
                        status_code=422,
                        code="VALIDATION_ERROR",
                        message="Invalid multipart upload (max 1 file and 4 fields).",
                    )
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
                raw_body = await read_body_capped(request, cfg.max_body_bytes)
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
            request_started=getattr(request.state, "request_started", None),
            on_inference_chunk=lambda size, wait_s: metrics.record_inference_call(
                model_name, batch_size=size, wait_s=wait_s
            ),
        )
        for item in resp.results:
            if item.ok and item.prediction is not None:
                metrics.record_routing(model_name, item.prediction)
        request.state.log_model = model_name
        request.state.log_action = "batch"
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

    @application.get(
        "/v1/reports/{name}",
        responses={
            304: {"description": "Not Modified"},
            404: {"model": ErrorEnvelope},
        },
        tags=["reports"],
    )
    def get_report(name: str, request: Request) -> Response:
        store_ref: ReportStore = application.state.report_store
        cached = store_ref.get(name)
        if cached is None:
            return _error_response(
                status_code=404,
                code="NOT_FOUND",
                message="Report not found.",
            )
        cache_control = f"public, max-age={cfg.report_cache_max_age_seconds}"
        use_gzip = _accepts_gzip(request.headers.get("accept-encoding", ""))
        etag = cached.gzip_etag if use_gzip else cached.raw_etag
        if if_none_match_matches(request.headers.get("if-none-match"), etag):
            return not_modified_response(
                etag=etag,
                cache_control=cache_control,
                vary="Accept-Encoding",
            )
        if use_gzip:
            return Response(
                content=cached.gzip_bytes,
                media_type="application/json",
                headers={
                    "Content-Encoding": "gzip",
                    "Vary": "Accept-Encoding",
                    "ETag": etag,
                    "Cache-Control": cache_control,
                },
            )
        return Response(
            content=cached.raw_bytes,
            media_type="application/json",
            headers={
                "Vary": "Accept-Encoding",
                "ETag": etag,
                "Cache-Control": cache_control,
            },
        )

    @application.get("/metrics", tags=["observability"])
    def prometheus_metrics() -> Response:
        payload, content_type = metrics.render()
        return Response(content=payload, media_type=content_type)

    application.include_router(feedback_policy_router)

    # Register CORSMiddleware LAST so it is outermost (LIFO) and wraps 429/413/503/500 responses.
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=[
            "Content-Type",
            "X-Request-ID",
            "Authorization",
            "X-API-Key",
            "X-Admin-Token",
            "Cache-Control",
            "If-None-Match",
        ],
        expose_headers=[
            "X-Request-ID",
            "Retry-After",
            "RateLimit-Limit",
            "RateLimit-Remaining",
            "RateLimit-Reset",
            "X-Cache",
            "ETag",
            HANDLING_MODE_HEADER,
            GUARD_REASON_HEADER,
        ],
    )

    return application


app = create_app()
