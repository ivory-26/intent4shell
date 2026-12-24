"""Strict Pydantic v2 runtime configuration for the IntentFit backend."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

CONTRACT_VERSION: Literal["1.1.0"] = "1.1.0"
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
    rate_limit_enabled: bool = True
    otel_enabled: bool = False
    docs_enabled: bool = True
    admin_token: str | None = None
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

    @field_validator("admin_token", "text_hash_salt", mode="before")
    @classmethod
    def _normalize_optional_secret(cls, value: object) -> str | None:
        if value is None:
            return None
        token = str(value).strip()
        return token or None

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
        )
        for env_key, field_name in int_fields:
            if env_key in src and src[env_key].strip() != "":
                try:
                    kwargs[field_name] = int(src[env_key].strip())
                except ValueError as exc:
                    raise ValueError(f"{env_key} must be an integer, got {src[env_key]!r}") from exc

        return cls.model_validate(kwargs)
