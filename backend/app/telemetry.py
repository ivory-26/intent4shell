"""Structured no-PII logging, sanitized tracebacks, request IDs, and Prometheus catalog."""

from __future__ import annotations

import json
import logging
import re
import secrets
import traceback
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REQUEST_ID_PATTERN = re.compile(r"^req_[0-9a-f]{16}$")

_request_id_var: ContextVar[str | None] = ContextVar("intentfit_request_id", default=None)

# Fields explicitly blocked from structured logs so raw text/notes/secrets never leak.
_FORBIDDEN_LOG_KEYS = frozenset(
    {
        "text",
        "message_text",
        "raw_text",
        "note",
        "feedback_note",
        "user_text",
        "authorization",
        "x-admin-token",
        "admin_token",
        "x-api-key",
        "api_key",
        "key_hash",
        "api_key_pepper",
        "response_cache_secret",
    }
)


def generate_request_id() -> str:
    """Return a contract-valid correlation ID matching ``^req_[0-9a-f]{16}$``."""
    return f"req_{secrets.token_hex(8)}"


def get_request_id() -> str | None:
    return _request_id_var.get()


def set_request_id(request_id: str) -> object:
    return _request_id_var.set(request_id)


def reset_request_id(token: object) -> None:
    _request_id_var.reset(token)  # type: ignore[arg-type]


def sanitize_traceback(exc: BaseException) -> list[str]:
    """Return frame locations only (``file:line:func``) without locals or source text."""
    frames: list[str] = []
    tb = exc.__traceback__
    for summary in traceback.extract_tb(tb):
        frames.append(f"{Path(summary.filename).name}:{summary.lineno}:{summary.name}")
    return frames


class _JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None) or get_request_id()
        if request_id:
            payload["request_id"] = request_id
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            for key, value in fields.items():
                if key.lower() in _FORBIDDEN_LOG_KEYS:
                    continue
                payload[key] = value
        if record.exc_info and record.exc_info[1] is not None:
            payload["exc_type"] = type(record.exc_info[1]).__name__
            payload["frames"] = sanitize_traceback(record.exc_info[1])
        try:
            return json.dumps(payload, separators=(",", ":"), default=str)
        except (TypeError, ValueError):
            fallback = {
                "ts": payload["ts"],
                "level": payload["level"],
                "logger": payload["logger"],
                "message": "log.serialization_failed",
            }
            if request_id:
                fallback["request_id"] = request_id
            return json.dumps(fallback, separators=(",", ":"))


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the ``intentfit.backend`` JSON logger once."""
    logger = logging.getLogger("intentfit.backend")
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonLogFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    request_id: str | None = None,
    **fields: Any,
) -> None:
    """Emit a structured log record while stripping any forbidden PII keys."""
    safe_fields = {k: v for k, v in fields.items() if k.lower() not in _FORBIDDEN_LOG_KEYS}
    extra: dict[str, Any] = {"fields": safe_fields}
    if request_id is not None:
        extra["request_id"] = request_id
    logger.log(level, event, extra=extra)


class MetricsRegistry:
    """Single-worker Prometheus registry with strictly low-cardinality labels."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        self.service_ready = Gauge(
            "intentfit_service_ready",
            "1 when models are warm and readiness checks pass, else 0.",
            registry=self.registry,
        )
        self.startup_models_loaded = Gauge(
            "intentfit_models_loaded",
            "Number of models loaded at startup.",
            registry=self.registry,
        )
        self.http_requests_total = Counter(
            "intentfit_http_requests_total",
            "Total HTTP requests handled by path template and status code.",
            labelnames=("method", "route", "status"),
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "intentfit_http_request_duration_seconds",
            "HTTP request latency in seconds by method and route template.",
            labelnames=("method", "route"),
            registry=self.registry,
        )
        self.routing_actions_total = Counter(
            "intentfit_routing_actions_total",
            "Routing decisions by model, action, risk tier, and predicted queue.",
            labelnames=("model", "action", "risk_tier", "queue_id"),
            registry=self.registry,
        )
        self.oos_flags_total = Counter(
            "intentfit_oos_flags_total",
            "Total energy-based OOS flags raised by model.",
            labelnames=("model",),
            registry=self.registry,
        )
        self.cross_queue_conflicts_total = Counter(
            "intentfit_cross_queue_conflicts_total",
            "Total cross-queue dual-intent conflicts detected by model.",
            labelnames=("model",),
            registry=self.registry,
        )
        self.feedback_events_total = Counter(
            "intentfit_feedback_events_total",
            "Total feedback submissions accepted by type.",
            labelnames=("feedback_type",),
            registry=self.registry,
        )
        self.store_errors_total = Counter(
            "intentfit_store_errors_total",
            "Total SQLite store errors by operation.",
            labelnames=("operation",),
            registry=self.registry,
        )
        self.inference_batch_size = Histogram(
            "intentfit_inference_batch_size",
            "Number of texts scored per inference call.",
            labelnames=("model",),
            buckets=(1, 2, 4, 8, 16, 24, 32, 64, 100),
            registry=self.registry,
        )
        self.inference_queue_wait_seconds = Histogram(
            "intentfit_inference_queue_wait_seconds",
            "Wait time before inference execution begins.",
            labelnames=("model",),
            registry=self.registry,
        )
        self.event_loop_lag_seconds = Gauge(
            "intentfit_event_loop_lag_seconds",
            "Observed asyncio event-loop scheduling lag in seconds.",
            registry=self.registry,
        )
        self.authz_denials_total = Counter(
            "intentfit_authz_denials_total",
            "Total RBAC authorization denials by normalized role and route template.",
            labelnames=("role", "route"),
            registry=self.registry,
        )
        self.rate_limit_rejections_total = Counter(
            "intentfit_rate_limit_rejections_total",
            "Total rate-limit rejections by scope (client, ip, global) and normalized role.",
            labelnames=("scope", "role"),
            registry=self.registry,
        )
        self.response_cache_requests_total = Counter(
            "intentfit_response_cache_requests_total",
            "Response cache lookups by endpoint and result (hit, miss, bypass).",
            labelnames=("endpoint", "result"),
            registry=self.registry,
        )
        self.response_cache_evictions_total = Counter(
            "intentfit_response_cache_evictions_total",
            "Total LRU evictions performed by the response cache.",
            registry=self.registry,
        )
        self.service_ready.set(0)
        self.startup_models_loaded.set(0)
        self.event_loop_lag_seconds.set(0)

    def record_routing(self, model: str, response: Any) -> None:
        self.routing_actions_total.labels(
            model=model,
            action=response.action,
            risk_tier=response.risk_tier,
            queue_id=response.queue.id,
        ).inc()
        if response.signals.oos_flagged:
            self.oos_flags_total.labels(model=model).inc()
        if response.signals.cross_queue_conflict:
            self.cross_queue_conflicts_total.labels(model=model).inc()

    def record_inference_call(self, model: str, *, batch_size: int, wait_s: float) -> None:
        self.inference_batch_size.labels(model=model).observe(batch_size)
        self.inference_queue_wait_seconds.labels(model=model).observe(max(0.0, wait_s))

    def record_authz_denial(self, role: str | None, route: str) -> None:
        from backend.app.rbac import normalize_metric_role

        self.authz_denials_total.labels(
            role=normalize_metric_role(role),
            route=route,
        ).inc()

    def record_rate_limit_rejection(self, scope: str, role: str | None) -> None:
        from backend.app.rbac import normalize_metric_role

        metric_role = "anonymous" if role is None else normalize_metric_role(role)
        self.rate_limit_rejections_total.labels(
            scope=scope,
            role=metric_role,
        ).inc()

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
