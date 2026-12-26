"""Feedback persistence and policy overlay FastAPI routes (Issue #11)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse

from backend.app.config import Settings
from backend.app.http_cache import (
    compute_etag,
    if_none_match_matches,
    not_modified_response,
)
from backend.app.rbac import has_permission, resolve_route_permission
from backend.app.router import PolicyManager, PolicyValidationError, verify_admin_token
from backend.app.schemas import (
    ErrorBody,
    ErrorCode,
    ErrorEnvelope,
    FeedbackDisabledResponse,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackStatsResponse,
    ModelName,
    PolicyOverlayRequest,
    PolicyResponse,
)
from backend.app.store import (
    FeedbackConflictError,
    FeedbackNotFoundError,
    FeedbackValidationError,
    PredictionStore,
)
from backend.app.telemetry import generate_request_id, get_request_id, log_event

router = APIRouter()


def _error_response(
    status_code: int,
    code: ErrorCode,
    message: str,
    *,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    rid = get_request_id() or generate_request_id()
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


def _extract_admin_token(request: Request) -> str | None:
    header_token = request.headers.get("X-Admin-Token")
    if header_token:
        return header_token.strip()
    auth = request.headers.get("Authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def _principal_audit_fields(request: Request) -> dict[str, str]:
    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, dict):
        return {}
    fields: dict[str, str] = {}
    for key in ("client_id", "key_prefix", "role"):
        val = principal.get(key)
        if isinstance(val, str) and val:
            fields[key] = val
    return fields


def _check_admin_auth(request: Request, cfg: Settings) -> JSONResponse | None:
    if cfg.auth_enabled:
        principal = getattr(request.state, "principal", None)
        if isinstance(principal, dict) and has_permission(
            principal.get("role"), "policy:write"
        ):
            return None
        # Defense-in-depth if called directly outside middleware; use bounded route label.
        _, route_label = resolve_route_permission(request.method, request.url.path)
        if isinstance(principal, dict):
            request.app.state.metrics.record_authz_denial(principal.get("role"), route_label)
            log_event(
                request.app.state.logger,
                "authz.denied",
                permission="policy:write",
                route=route_label,
                method=request.method,
                **_principal_audit_fields(request),
            )
            return _error_response(
                status_code=403,
                code="UNAUTHORIZED",
                message="Insufficient permissions for this operation.",
            )
        return _error_response(
            status_code=401,
            code="UNAUTHORIZED",
            message="Valid admin credential required for this operation.",
        )
    if not verify_admin_token(_extract_admin_token(request), cfg.admin_token):
        return _error_response(
            status_code=401,
            code="UNAUTHORIZED",
            message="Valid admin token required for this operation.",
        )
    return None


def _require_policy_manager(request: Request) -> tuple[PolicyManager | None, JSONResponse | None]:
    policy_manager: PolicyManager | None = request.app.state.policy_manager
    if policy_manager is None:
        reasons = list(request.app.state.readiness_reasons) or ["models_not_warm"]
        return None, _error_response(
            status_code=503,
            code="NOT_READY",
            message="Service is not ready.",
            details={"reasons": reasons},
        )
    return policy_manager, None


@router.post(
    "/v1/feedback",
    response_model=FeedbackResponse,
    responses={
        202: {"model": FeedbackDisabledResponse},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
    },
    tags=["feedback"],
)
def submit_feedback(body: FeedbackRequest, request: Request) -> FeedbackResponse | JSONResponse:
    cfg: Settings = request.app.state.settings
    logger = request.app.state.logger
    if cfg.feedback_storage == "disabled":
        disabled = FeedbackDisabledResponse(
            request_id=body.request_id,
            persisted=False,
            feedback_type=body.feedback_type,
            feedback_id=None,
        )
        return JSONResponse(status_code=202, content=disabled.model_dump(mode="json"))

    store: PredictionStore | None = request.app.state.prediction_store
    if store is None or not request.app.state.storage_ready:
        return _error_response(
            status_code=503,
            code="STORAGE_UNAVAILABLE",
            message="Feedback storage is currently unavailable.",
        )

    principal = getattr(request.state, "principal", None)
    if (
        cfg.auth_enabled
        and isinstance(principal, dict)
        and not has_permission(principal.get("role"), "feedback:write:any")
    ):
        try:
            exists, owner_id = store.get_prediction_owner(body.request_id)
        except Exception as exc:
            request.app.state.metrics.store_errors_total.labels(
                operation="get_prediction_owner"
            ).inc()
            log_event(
                logger,
                "feedback.storage_error",
                request_id=body.request_id,
                exc_type=type(exc).__name__,
            )
            return _error_response(
                status_code=503,
                code="STORAGE_UNAVAILABLE",
                message="Feedback storage is currently unavailable.",
            )
        if exists and owner_id != principal.get("client_id"):
            request.app.state.metrics.record_authz_denial(
                principal.get("role"), "/v1/feedback"
            )
            log_event(
                logger,
                "authz.denied",
                request_id=body.request_id,
                permission="feedback:write:any",
                reason="ownership_mismatch",
                route="/v1/feedback",
                method=request.method,
                **_principal_audit_fields(request),
            )
            # Return 404 (matching nonexistent IDs) to avoid an existence oracle.
            return _error_response(
                status_code=404,
                code="NOT_FOUND",
                message="Prediction not found for request_id.",
            )

    try:
        saved = store.record_feedback(
            request_id=body.request_id,
            feedback_type=body.feedback_type,
            corrected_intent=body.corrected_intent,
            note=body.note,
            store_note=cfg.store_feedback_note,
        )
    except FeedbackNotFoundError:
        return _error_response(
            status_code=404,
            code="NOT_FOUND",
            message="Prediction not found for request_id.",
        )
    except FeedbackConflictError as exc:
        return _error_response(
            status_code=409,
            code="CONFLICT",
            message=str(exc),
        )
    except FeedbackValidationError as exc:
        return _error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message=str(exc),
        )
    except Exception as exc:
        request.app.state.metrics.store_errors_total.labels(operation="record_feedback").inc()
        log_event(
            logger,
            "feedback.storage_error",
            request_id=body.request_id,
            exc_type=type(exc).__name__,
        )
        return _error_response(
            status_code=503,
            code="STORAGE_UNAVAILABLE",
            message="Feedback storage failed to persist feedback.",
        )

    if not saved.idempotent_replay:
        request.app.state.metrics.feedback_events_total.labels(
            feedback_type=saved.feedback_type
        ).inc()
    log_event(
        logger,
        "feedback.saved",
        request_id=body.request_id,
        feedback_type=saved.feedback_type,
        idempotent_replay=saved.idempotent_replay,
    )
    return FeedbackResponse(
        feedback_id=saved.feedback_id,
        request_id=saved.request_id,
        persisted=True,
        feedback_type=saved.feedback_type,
    )


@router.get(
    "/v1/feedback/stats",
    response_model=FeedbackStatsResponse,
    responses={503: {"model": ErrorEnvelope}},
    tags=["feedback"],
)
def feedback_stats(request: Request) -> FeedbackStatsResponse | JSONResponse:
    cfg: Settings = request.app.state.settings
    logger = request.app.state.logger
    if cfg.feedback_storage == "disabled":
        return FeedbackStatsResponse(
            total_predictions=0,
            total_feedback=0,
            confirms=0,
            overrides=0,
            confirmation_rate=0.0,
            override_rate=0.0,
            by_predicted_intent={},
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

    store: PredictionStore | None = request.app.state.prediction_store
    if store is None or not request.app.state.storage_ready:
        return _error_response(
            status_code=503,
            code="STORAGE_UNAVAILABLE",
            message="Feedback storage is currently unavailable.",
        )

    try:
        return store.get_feedback_stats()
    except Exception as exc:
        request.app.state.metrics.store_errors_total.labels(operation="get_feedback_stats").inc()
        log_event(logger, "feedback.stats_error", exc_type=type(exc).__name__)
        return _error_response(
            status_code=503,
            code="STORAGE_UNAVAILABLE",
            message="Feedback storage failed to read statistics.",
        )


@router.get(
    "/v1/policy",
    response_model=PolicyResponse,
    responses={304: {"description": "Not Modified"}, 503: {"model": ErrorEnvelope}},
    tags=["policy"],
)
def get_policy(
    request: Request,
    model: ModelName = Query(default="tuned"),
) -> Response:
    policy_manager, err = _require_policy_manager(request)
    if err is not None:
        return err
    assert policy_manager is not None
    policy_resp = policy_manager.to_response(model)
    payload = json.dumps(
        policy_resp.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    etag = compute_etag(payload)
    cache_control = "no-cache"
    if if_none_match_matches(request.headers.get("if-none-match"), etag):
        return not_modified_response(etag=etag, cache_control=cache_control)
    return Response(
        content=payload,
        media_type="application/json",
        headers={
            "ETag": etag,
            "Cache-Control": cache_control,
        },
    )


@router.put(
    "/v1/policy",
    response_model=PolicyResponse,
    responses={
        401: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
    },
    tags=["policy"],
)
def update_policy(body: PolicyOverlayRequest, request: Request) -> PolicyResponse | JSONResponse:
    cfg: Settings = request.app.state.settings
    auth_err = _check_admin_auth(request, cfg)
    if auth_err is not None:
        return auth_err
    policy_manager, err = _require_policy_manager(request)
    if err is not None:
        return err
    assert policy_manager is not None
    try:
        policy_manager.apply_overlay(body)
    except PolicyValidationError:
        return _error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message="Policy overlay failed validation.",
        )
    response_cache = getattr(request.app.state, "response_cache", None)
    if response_cache is not None:
        response_cache.invalidate()
    log_event(
        request.app.state.logger,
        "policy.overlay_applied",
        model=body.model,
        **_principal_audit_fields(request),
    )
    return policy_manager.to_response(body.model)


@router.delete(
    "/v1/policy",
    status_code=204,
    responses={
        401: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
    },
    tags=["policy"],
)
def reset_policy(
    request: Request,
    model: Literal["tuned", "baseline", "both"] = Query(default="tuned"),
) -> Response:
    cfg: Settings = request.app.state.settings
    auth_err = _check_admin_auth(request, cfg)
    if auth_err is not None:
        return auth_err
    policy_manager, err = _require_policy_manager(request)
    if err is not None:
        return err
    assert policy_manager is not None
    policy_manager.reset(model)
    response_cache = getattr(request.app.state, "response_cache", None)
    if response_cache is not None:
        response_cache.invalidate()
    log_event(
        request.app.state.logger,
        "policy.overlay_reset",
        model=model,
        **_principal_audit_fields(request),
    )
    return Response(status_code=204)
