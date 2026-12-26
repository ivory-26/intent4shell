"""Strict Pydantic v2 runtime configuration for the IntentFit backend."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONTRACT_VERSION: Literal["1.2.0"] = "1.2.0"
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:3000",
    "http://localhost:5173",
)
RuntimeMode = Literal["auto", "onnx_int8", "onnx_fp32", "pytorch"]
FeedbackStorageMode = Literal["sqlite", "disabled"]


def _parse_bool(value: str | bool, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{field_name} must be a boolean string, got {value!r}")


def _parse_cors_origins(value: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
    else:
        items = [part.strip() for part in value if part.strip()]
    for origin in items:
        if origin == "*":
            raise ValueError("CORS_ORIGINS must use explicit origins, not '*'")
        if not (origin.startswith("http://") or origin.startswith("https://")):
            raise ValueError(f"CORS origin must start with http:// or https://, got {origin!r}")
    return tuple(items)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseModel):
    """Runtime settings parsed from environment variables."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    inference_stub: bool = False
    runtime_mode: RuntimeMode = "auto"
    artifacts_dir: Path = Field(default_factory=lambda: _repo_root() / "artifacts")
    contracts_dir: Path = Field(default_factory=lambda: _repo_root() / "contracts")
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    feedback_storage: FeedbackStorageMode = "sqlite"
    sqlite_path: Path = Field(default_factory=lambda: _repo_root() / "data" / "feedback.db")
    sqlite_journal_mode: Literal["DELETE", "WAL"] = "DELETE"
    feedback_retention_days: int = Field(default=30, ge=1, le=365)
    store_text: bool = False
    store_feedback_note: bool = True
    text_hash_salt: str | None = None
    micro_batch_enabled: bool = False
    micro_batch_window_ms: int = Field(default=15, ge=1, le=500)
    micro_batch_max_size: int = Field(default=24, ge=1, le=256)
    max_text_len: int = Field(default=2000, ge=1, le=10000)
    max_batch_items: int = Field(default=500, ge=1, le=5000)
    max_body_bytes: int = Field(default=5_242_880, ge=1024, le=52_428_800)
    max_csv_bytes: int = Field(default=5_242_880, ge=1024, le=52_428_800)
    json_body_bytes_default: int = Field(default=65_536, ge=1024, le=5_242_880)
    rate_limit_enabled: bool = True
    rate_limit_per_ip_rps: float = Field(default=10.0, gt=0.0, le=1000.0)
    rate_limit_per_ip_burst: int = Field(default=20, ge=1, le=5000)
    rate_limit_global_rps: float = Field(default=50.0, gt=0.0, le=5000.0)
    rate_limit_global_burst: int = Field(default=100, ge=1, le=10000)
    # Role-tiered authenticated quotas sized strictly below global (50 rps / 100 burst).
    rate_limit_client_rps: float = Field(default=10.0, gt=0.0, le=5000.0)
    rate_limit_client_burst: int = Field(default=20, ge=1, le=10000)
    rate_limit_admin_rps: float = Field(default=25.0, gt=0.0, le=5000.0)
    rate_limit_admin_burst: int = Field(default=50, ge=1, le=10000)
    rate_limit_viewer_rps: float = Field(default=5.0, gt=0.0, le=5000.0)
    rate_limit_viewer_burst: int = Field(default=10, ge=1, le=10000)
    max_in_flight_requests: int = Field(default=32, ge=1, le=512)
    trust_proxy_headers: bool = False
    report_cache_max_age_seconds: int = Field(default=300, ge=0, le=86400)
    otel_enabled: bool = False
    docs_enabled: bool = True
    admin_token: str | None = None
    auth_enabled: bool = False
    api_key_pepper: str | None = None
    response_cache_enabled: bool = False
    response_cache_max_entries: int = Field(default=1024, ge=1, le=100_000)
    response_cache_ttl_seconds: float = Field(default=300.0, gt=0.0, le=86400.0)
    response_cache_secret: str | None = None
    commit_sha: str = "dev"
    base_model: str = "distilbert/distilbert-base-uncased"
    dataset: str = "PolyAI/banking77"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _validate_cors(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, (str, list, tuple)):
            return _parse_cors_origins(value)
        raise ValueError("cors_origins must be a comma-separated string or sequence of origins")

    @field_validator("sqlite_journal_mode", mode="before")
    @classmethod
    def _normalize_journal_mode(cls, value: object) -> str:
        if isinstance(value, str):
            return value.strip().upper()
        raise ValueError("SQLITE_JOURNAL_MODE must be 'DELETE' or 'WAL'")

    @field_validator(
        "admin_token",
        "text_hash_salt",
        "api_key_pepper",
        "response_cache_secret",
        mode="before",
    )
    @classmethod
    def _normalize_optional_secret(cls, value: object) -> str | None:
        if value is None:
            return None
        token = str(value).strip()
        return token or None

    @model_validator(mode="after")
    def _validate_auth_settings(self) -> Settings:
        if self.auth_enabled and not self.api_key_pepper:
            raise ValueError("API_KEY_PEPPER must be set and non-empty when AUTH_ENABLED=true")
        return self

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build validated Settings from an environment mapping (defaults to ``os.environ``)."""
        src = os.environ if env is None else env
        kwargs: dict[str, object] = {}

        bool_fields = (
            ("INFERENCE_STUB", "inference_stub"),
            ("STORE_TEXT", "store_text"),
            ("STORE_FEEDBACK_NOTE", "store_feedback_note"),
            ("MICRO_BATCH_ENABLED", "micro_batch_enabled"),
            ("RATE_LIMIT_ENABLED", "rate_limit_enabled"),
            ("TRUST_PROXY_HEADERS", "trust_proxy_headers"),
            ("AUTH_ENABLED", "auth_enabled"),
            ("RESPONSE_CACHE_ENABLED", "response_cache_enabled"),
            ("OTEL_ENABLED", "otel_enabled"),
            ("DOCS_ENABLED", "docs_enabled"),
        )
        for env_key, field_name in bool_fields:
            if env_key in src and src[env_key].strip() != "":
                kwargs[field_name] = _parse_bool(src[env_key], env_key)

        str_fields = (
            ("RUNTIME_MODE", "runtime_mode"),
            ("FEEDBACK_STORAGE", "feedback_storage"),
            ("SQLITE_JOURNAL_MODE", "sqlite_journal_mode"),
            ("CORS_ORIGINS", "cors_origins"),
            ("ADMIN_TOKEN", "admin_token"),
            ("API_KEY_PEPPER", "api_key_pepper"),
            ("RESPONSE_CACHE_SECRET", "response_cache_secret"),
            ("TEXT_HASH_SALT", "text_hash_salt"),
            ("COMMIT_SHA", "commit_sha"),
            ("BASE_MODEL_ID", "base_model"),
            ("DATASET_ID", "dataset"),
        )
        for env_key, field_name in str_fields:
            if env_key in src and src[env_key].strip() != "":
                kwargs[field_name] = src[env_key].strip()

        path_fields = (
            ("ARTIFACTS_DIR", "artifacts_dir"),
            ("CONTRACTS_DIR", "contracts_dir"),
            ("SQLITE_PATH", "sqlite_path"),
        )
        for env_key, field_name in path_fields:
            if env_key in src and src[env_key].strip() != "":
                kwargs[field_name] = Path(src[env_key].strip())

        int_fields = (
            ("FEEDBACK_RETENTION_DAYS", "feedback_retention_days"),
            ("MICRO_BATCH_WINDOW_MS", "micro_batch_window_ms"),
            ("MICRO_BATCH_MAX_SIZE", "micro_batch_max_size"),
            ("MAX_TEXT_LEN", "max_text_len"),
            ("MAX_BATCH_ITEMS", "max_batch_items"),
            ("MAX_BODY_BYTES", "max_body_bytes"),
            ("MAX_CSV_BYTES", "max_csv_bytes"),
            ("JSON_BODY_BYTES_DEFAULT", "json_body_bytes_default"),
            ("RATE_LIMIT_PER_IP_BURST", "rate_limit_per_ip_burst"),
            ("RATE_LIMIT_GLOBAL_BURST", "rate_limit_global_burst"),
            ("RATE_LIMIT_CLIENT_BURST", "rate_limit_client_burst"),
            ("RATE_LIMIT_ADMIN_BURST", "rate_limit_admin_burst"),
            ("RATE_LIMIT_VIEWER_BURST", "rate_limit_viewer_burst"),
            ("MAX_IN_FLIGHT_REQUESTS", "max_in_flight_requests"),
            ("RESPONSE_CACHE_MAX_ENTRIES", "response_cache_max_entries"),
            ("REPORT_CACHE_MAX_AGE_SECONDS", "report_cache_max_age_seconds"),
        )
        for env_key, field_name in int_fields:
            if env_key in src and src[env_key].strip() != "":
                try:
                    kwargs[field_name] = int(src[env_key].strip())
                except ValueError as exc:
                    raise ValueError(f"{env_key} must be an integer, got {src[env_key]!r}") from exc

        float_fields = (
            ("RATE_LIMIT_PER_IP_RPS", "rate_limit_per_ip_rps"),
            ("RATE_LIMIT_GLOBAL_RPS", "rate_limit_global_rps"),
            ("RATE_LIMIT_CLIENT_RPS", "rate_limit_client_rps"),
            ("RATE_LIMIT_ADMIN_RPS", "rate_limit_admin_rps"),
            ("RATE_LIMIT_VIEWER_RPS", "rate_limit_viewer_rps"),
            ("RESPONSE_CACHE_TTL_SECONDS", "response_cache_ttl_seconds"),
        )
        for env_key, field_name in float_fields:
            if env_key in src and src[env_key].strip() != "":
                try:
                    kwargs[field_name] = float(src[env_key].strip())
                except ValueError as exc:
                    raise ValueError(f"{env_key} must be a number, got {src[env_key]!r}") from exc

        return cls.model_validate(kwargs)
