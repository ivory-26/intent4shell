"""Structured no-PII logging, request ID correlation, and Prometheus registry."""

from __future__ import annotations

import json
import logging
import re
import secrets
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge

REQUEST_ID_PATTERN = re.compile(r"^req_[0-9a-f]{16}$")

_request_id_var: ContextVar[str | None] = ContextVar("intentfit_request_id", default=None)

# Fields explicitly blocked from structured logs so raw text/notes/secrets never leak.
_FORBIDDEN_LOG_KEYS = frozenset(
    {"text", "message_text", "raw_text", "note", "feedback_note", "user_text", "authorization"}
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
        if record.exc_info:
            payload["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else "Exception"
        return json.dumps(payload, separators=(",", ":"), default=str)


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
    """Single-worker Prometheus registry with low-cardinality labels."""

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
        self.service_ready.set(0)
        self.startup_models_loaded.set(0)
