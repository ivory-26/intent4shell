"""Regression tests for generate_offline_review_html() input_digest validation (Stage 3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.src.nl_dw_audit import NLDWAuditError, generate_offline_review_html

_VALID_DIGEST = "0acd52fbd85840fecbe27c6989027d52d641ac5803f9515a8100276e3691c92e"
_SAMPLE_CANDS = [
    {
        "rank": 1,
        "sample_id": "synthetic:0001",
        "fold": 0,
        "risk_tier": "LOW",
        "true_intent": "card_arrival",
        "predicted_intent": "card_delivery_estimate",
        "oof_loss": 2.5,
        "class_z_score": 1.8,
    }
]
_SAMPLE_TEXTS = {"synthetic:0001": "Synthetic test message without customer data."}


def test_offline_html_accepts_valid_hex64_and_json_encodes_digest(tmp_path: Path) -> None:
    out_p = tmp_path / "review.html"
    res = generate_offline_review_html(
        _SAMPLE_CANDS,
        _SAMPLE_TEXTS,
        out_path=out_p,
        input_digest=_VALID_DIGEST,
    )
    assert res == out_p and out_p.is_file()
    html_txt = out_p.read_text(encoding="utf-8")
    assert f"input_digest:{json.dumps(_VALID_DIGEST)}" in html_txt
    assert f"<code>{_VALID_DIGEST}</code>" in html_txt


@pytest.mark.parametrize(
    "bad_digest",
    [
        "",
        "abc123",  # too short
        "a" * 63,  # too short by 1
        "a" * 65,  # too long by 1
        "g" * 64,  # non-hex char
        "0" * 20 + "</script><script>alert(1)</script>",  # script breakout attempt
        None,
        12345,
    ],
)
def test_offline_html_rejects_invalid_digest_before_writing(
    tmp_path: Path, bad_digest: object
) -> None:
    out_p = tmp_path / "must_not_exist.html"
    with pytest.raises(NLDWAuditError, match="64-character hexadecimal"):
        generate_offline_review_html(
            _SAMPLE_CANDS,
            _SAMPLE_TEXTS,
            out_path=out_p,
            input_digest=bad_digest,  # type: ignore[arg-type]
        )
    assert not out_p.exists()

    # Also verify an existing file is NOT replaced when validation fails.
    existing = tmp_path / "existing.html"
    existing.write_text("KEEP_ME", encoding="utf-8")
    with pytest.raises(NLDWAuditError, match="64-character hexadecimal"):
        generate_offline_review_html(
            _SAMPLE_CANDS,
            _SAMPLE_TEXTS,
            out_path=existing,
            input_digest=bad_digest,  # type: ignore[arg-type]
        )
    assert existing.read_text(encoding="utf-8") == "KEEP_ME"
