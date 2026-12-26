"""Deterministic offline pre-inference input guard (zero FastAPI or network imports).

Hard-negates only true junk, control-character payloads, or explicit prompt/script
injection attempts before local ONNX/DistilBERT inference. Real, ambiguous, slangy,
typo-heavy, greeting, or off-topic banking queries always pass through so the local
model keeps populating ``predicted_intent``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

HandlingMode = Literal["model_routed", "deterministic_negated"]

# Reject ASCII control chars except horizontal tab (\t), LF (\n), and CR (\r).
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Narrow injection signatures avoid false positives on banking prose such as
# "ignore the pending transfer" or "check my card script".
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\breveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions?)\b", re.IGNORECASE),
    re.compile(r"\bprint\s+(?:your\s+)?system\s+prompt\b", re.IGNORECASE),
    re.compile(r"<\s*script\b", re.IGNORECASE),
    re.compile(r"\bjavascript\s*:", re.IGNORECASE),
    re.compile(r"\b(?:drop\s+table|union\s+select)\b", re.IGNORECASE),
)

# Match only a whole single token made of one repeated char (e.g. "aaaaaaaaaaaa"),
# so elongated real words like "helloooooooooo" or "pleaseeeeeeeee" reach inference.
_REPEATED_CHAR_RE = re.compile(r"^(.)\1{9,}$", re.DOTALL)

HANDLING_MODE_HEADER = "X-IntentFit-Handling-Mode"
GUARD_REASON_HEADER = "X-IntentFit-Guard-Reason"


@dataclass(frozen=True)
class GuardVerdict:
    """Result of deterministic offline screening for a single raw customer message."""

    blocked: bool
    handling_mode: HandlingMode
    guard_reason: str
    message: str


def evaluate_input_guard(text: str) -> GuardVerdict:
    """Screen raw text offline before invoking local ONNX/DistilBERT inference.

    Never echoes user input inside ``message`` to preserve privacy invariants
    (``docs/SECURITY_PRIVACY.md`` §3).
    """
    if not isinstance(text, str):
        return GuardVerdict(
            blocked=True,
            handling_mode="deterministic_negated",
            guard_reason="invalid_type",
            message="Message text must be a valid string.",
        )

    stripped = text.strip()
    if not stripped:
        return GuardVerdict(
            blocked=True,
            handling_mode="deterministic_negated",
            guard_reason="empty_or_whitespace",
            message="Message text must not be empty.",
        )

    if _CONTROL_CHAR_RE.search(text):
        return GuardVerdict(
            blocked=True,
            handling_mode="deterministic_negated",
            guard_reason="control_characters",
            message="Message contains unsupported control characters. Please send plain text.",
        )

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(stripped):
            return GuardVerdict(
                blocked=True,
                handling_mode="deterministic_negated",
                guard_reason="prompt_injection",
                message="I can only help with banking support questions. Please rephrase your request.",
            )

    # Require at least one alphanumeric character so "???" or "!@#$%" skips inference.
    if not any(ch.isalnum() for ch in stripped):
        return GuardVerdict(
            blocked=True,
            handling_mode="deterministic_negated",
            guard_reason="gibberish_symbols",
            message="Please enter a short banking question using words so I can help route it.",
        )

    if len(stripped.split()) == 1 and _REPEATED_CHAR_RE.search(stripped):
        return GuardVerdict(
            blocked=True,
            handling_mode="deterministic_negated",
            guard_reason="gibberish_repeated",
            message="I could not read that message. Please describe your banking issue briefly.",
        )

    return GuardVerdict(
        blocked=False,
        handling_mode="model_routed",
        guard_reason="ok",
        message="",
    )


def guard_headers(verdict: GuardVerdict) -> dict[str, str]:
    """Build additive HTTP provenance headers valid under frozen OpenAPI schemas."""
    return {
        HANDLING_MODE_HEADER: verdict.handling_mode,
        GUARD_REASON_HEADER: verdict.guard_reason,
    }
