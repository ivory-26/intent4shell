"""Batch JSON and RFC 4180 CSV/TSV parsing, chunked inference, and scored metrics.

Never stores or echoes raw message text in error details. Unknown labels mark the
row ``label_valid=False`` without crashing the batch.
"""

from __future__ import annotations

import csv
import io
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from backend.app.config import Settings
from backend.app.inference import ContractBundle, InferenceEngine
from backend.app.router import PolicySnapshot, route_logits
from backend.app.schemas import (
    BatchActions,
    BatchItemInput,
    BatchItemResult,
    BatchResponse,
    BatchScored,
    BatchSummary,
    BatchTiers,
    ErrorDetail,
    ModelName,
    RouteResponse,
)

BATCH_CHUNK_SIZE = 32

TEXT_COLUMN_ALIASES: tuple[str, ...] = (
    "text",
    "message",
    "query",
    "utterance",
    "prompt",
    "body",
    "ticket_text",
    "customer_message",
    "input",
    "content",
)
ID_COLUMN_ALIASES: tuple[str, ...] = (
    "id",
    "ticket_id",
    "row_id",
    "item_id",
    "message_id",
    "uid",
)
LABEL_COLUMN_ALIASES: tuple[str, ...] = (
    "label",
    "intent",
    "intent_name",
    "label_name",
    "true_intent",
    "true_label",
    "ground_truth",
    "category",
    "expected_intent",
    "gold_label",
    "class",
)


class BatchInputError(ValueError):
    """Raised when an entire batch payload cannot be parsed or exceeds limits."""

    def __init__(self, message: str, *, status_code: int = 422, code: str = "VALIDATION_ERROR"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


@dataclass(frozen=True)
class ParsedBatchRow:
    id: str
    text: str | None
    label: str | None
    error: ErrorDetail | None = None


def _normalize_header(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _find_matching_column_indices(headers: Sequence[str], aliases: tuple[str, ...]) -> list[int]:
    matches: list[int] = []
    for idx, header in enumerate(headers):
        if header is None:
            continue
        if _normalize_header(header) in aliases:
            matches.append(idx)
    return matches


def _find_column_index(headers: Sequence[str], aliases: tuple[str, ...]) -> int | None:
    normalized = {_normalize_header(h): idx for idx, h in enumerate(headers) if h is not None}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


def _detect_delimiter(text: str, filename: str | None, content_type: str | None) -> str:
    fname = (filename or "").lower()
    ctype = (content_type or "").lower()
    if fname.endswith(".tsv") or "tab-separated-values" in ctype:
        return "\t"
    first_line = text.splitlines()[0] if text.splitlines() else ""
    comma_count = first_line.count(",")
    semi_count = first_line.count(";")
    tab_count = first_line.count("\t")
    if tab_count > 0 and comma_count == 0 and semi_count == 0:
        return "\t"
    if semi_count > comma_count and semi_count > 0:
        return ";"
    return ","


def parse_csv_or_tsv_batch(
    payload: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
    max_items: int = 500,
) -> list[ParsedBatchRow]:
    """Parse RFC 4180 CSV/TSV bytes into ``ParsedBatchRow`` entries using column aliases."""
    if not payload:
        raise BatchInputError("Uploaded CSV/TSV file is empty.")
    try:
        decoded = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BatchInputError("CSV/TSV file must be valid UTF-8.") from exc

    if not decoded.strip():
        raise BatchInputError("Uploaded CSV/TSV file is empty.")

    delimiter = _detect_delimiter(decoded, filename, content_type)
    reader = csv.reader(io.StringIO(decoded, newline=""), delimiter=delimiter, strict=True)
    try:
        headers = next(reader, None)
    except csv.Error as exc:
        if "field larger than field limit" in str(exc).lower():
            raise BatchInputError(
                "CSV/TSV header field exceeds maximum allowed length.",
                status_code=422,
                code="LIMIT_EXCEEDED",
            ) from exc
        raise BatchInputError("Malformed CSV/TSV syntax (expected RFC 4180).") from exc

    if not headers:
        raise BatchInputError("Uploaded CSV/TSV file has no header row.")

    text_matches = _find_matching_column_indices(headers, TEXT_COLUMN_ALIASES)
    if not text_matches:
        raise BatchInputError(
            "Missing required text column. Supported aliases: "
            + ", ".join(TEXT_COLUMN_ALIASES)
            + "."
        )
    if len(text_matches) > 1:
        raise BatchInputError(
            "Ambiguous CSV/TSV header: multiple text column aliases matched "
            "(expected exactly one)."
        )
    text_idx = text_matches[0]
    id_idx = _find_column_index(headers, ID_COLUMN_ALIASES)
    label_idx = _find_column_index(headers, LABEL_COLUMN_ALIASES)

    # Stream rows bounded by max_items so memory never scales with upload size.
    data_rows: list[list[str]] = []
    try:
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            if len(data_rows) >= max_items:
                raise BatchInputError(
                    f"Batch exceeds MAX_BATCH_ITEMS={max_items}.",
                    status_code=422,
                    code="LIMIT_EXCEEDED",
                )
            data_rows.append(row)
    except csv.Error as exc:
        if "field larger than field limit" in str(exc).lower():
            raise BatchInputError(
                "CSV/TSV field exceeds maximum allowed length.",
                status_code=422,
                code="LIMIT_EXCEEDED",
            ) from exc
        raise BatchInputError("Malformed CSV/TSV syntax (expected RFC 4180).") from exc

    if not data_rows:
        raise BatchInputError("CSV/TSV file contains no data rows.")

    parsed: list[ParsedBatchRow] = []
    for row_num, row in enumerate(data_rows, start=1):
        row_id = f"row_{row_num:04d}"
        if id_idx is not None and id_idx < len(row) and row[id_idx].strip():
            row_id = row[id_idx].strip()

        raw_label: str | None = None
        if label_idx is not None and label_idx < len(row):
            stripped_label = row[label_idx].strip()
            raw_label = stripped_label if stripped_label else None

        if text_idx >= len(row):
            parsed.append(
                ParsedBatchRow(
                    id=row_id,
                    text=None,
                    label=raw_label,
                    error=ErrorDetail(code="VALIDATION_ERROR", message="Missing text column value."),
                )
            )
            continue

        parsed.append(ParsedBatchRow(id=row_id, text=row[text_idx], label=raw_label))

    return parsed


def rows_from_json_items(items: Sequence[object], *, max_items: int) -> list[ParsedBatchRow]:
    if not items:
        raise BatchInputError("Batch items list must not be empty.")
    if len(items) > max_items:
        raise BatchInputError(
            f"Batch has {len(items)} items, exceeding MAX_BATCH_ITEMS={max_items}.",
            status_code=422,
            code="LIMIT_EXCEEDED",
        )
    parsed: list[ParsedBatchRow] = []
    for idx, item in enumerate(items, start=1):
        if isinstance(item, BatchItemInput):
            parsed.append(ParsedBatchRow(id=item.id, text=item.text, label=item.label))
            continue
        if not isinstance(item, dict):
            parsed.append(
                ParsedBatchRow(
                    id=f"row_{idx:04d}",
                    text=None,
                    label=None,
                    error=ErrorDetail(code="VALIDATION_ERROR", message="Item must be an object."),
                )
            )
            continue
        item_id = item.get("id")
        row_id = item_id if isinstance(item_id, str) and item_id.strip() else f"row_{idx:04d}"
        unknown_keys = set(item.keys()) - {"id", "text", "label"}
        if unknown_keys:
            parsed.append(
                ParsedBatchRow(
                    id=row_id,
                    text=None,
                    label=None,
                    error=ErrorDetail(code="VALIDATION_ERROR", message="Unexpected item field."),
                )
            )
            continue
        if not isinstance(item_id, str) or not item_id.strip():
            parsed.append(
                ParsedBatchRow(
                    id=row_id,
                    text=None,
                    label=None,
                    error=ErrorDetail(code="VALIDATION_ERROR", message="Item 'id' must be a string."),
                )
            )
            continue
        raw_text = item.get("text")
        raw_label = item.get("label")
        label_val: str | None = raw_label if isinstance(raw_label, str) else None
        if raw_label is not None and not isinstance(raw_label, str):
            parsed.append(
                ParsedBatchRow(
                    id=row_id,
                    text=None,
                    label=None,
                    error=ErrorDetail(
                        code="VALIDATION_ERROR", message="Item 'label' must be a string or null."
                    ),
                )
            )
            continue
        if not isinstance(raw_text, str):
            parsed.append(
                ParsedBatchRow(
                    id=row_id,
                    text=None,
                    label=label_val,
                    error=ErrorDetail(
                        code="VALIDATION_ERROR", message="Item 'text' must be a string."
                    ),
                )
            )
            continue
        parsed.append(ParsedBatchRow(id=row_id, text=raw_text, label=label_val))
    return parsed


def _compute_ece15(confidences: Sequence[float], correct: Sequence[int]) -> float:
    n = len(confidences)
    if n == 0:
        return 0.0
    num_bins = 15
    ece = 0.0
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        indices = [
            i
            for i, c in enumerate(confidences)
            if (low <= c < high) or (b == num_bins - 1 and c == high)
        ]
        if not indices:
            continue
        bin_acc = sum(correct[i] for i in indices) / len(indices)
        bin_conf = sum(confidences[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(bin_acc - bin_conf)
    return min(1.0, max(0.0, ece))


def _compute_scored_metrics(
    labeled_pairs: Sequence[tuple[str, RouteResponse]],
) -> BatchScored | None:
    if not labeled_pairs:
        return None
    n = len(labeled_pairs)
    top1_hits = 0
    top3_hits = 0
    y_true: list[str] = []
    y_pred: list[str] = []
    confidences: list[float] = []
    correct_flags: list[int] = []

    for true_label, pred in labeled_pairs:
        y_true.append(true_label)
        y_pred.append(pred.predicted_intent)
        confidences.append(pred.confidence)
        is_hit = pred.predicted_intent == true_label
        if is_hit:
            top1_hits += 1
        correct_flags.append(1 if is_hit else 0)
        if true_label in {item.intent for item in pred.top3}:
            top3_hits += 1

    support_by_class = Counter(y_true)
    pred_by_class = Counter(y_pred)
    tp_by_class: Counter[str] = Counter()
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp_by_class[t] += 1

    f1_scores: dict[str, float] = {}
    # Match sklearn macro-F1: evaluate over the union of y_true and y_pred.
    all_classes = set(support_by_class.keys()) | set(pred_by_class.keys())
    for cls in all_classes:
        tp = tp_by_class[cls]
        fp = pred_by_class[cls] - tp
        fn = support_by_class[cls] - tp
        denom = (2 * tp) + fp + fn
        f1_scores[cls] = (2 * tp) / denom if denom > 0 else 0.0

    macro_f1 = sum(f1_scores.values()) / len(f1_scores)
    weighted_f1 = sum(f1_scores[cls] * support_by_class[cls] for cls in support_by_class) / n
    ece15 = _compute_ece15(confidences, correct_flags)

    return BatchScored(
        accuracy_top1=top1_hits / n,
        accuracy_top3=top3_hits / n,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        ece15=ece15,
    )


def run_batch(
    rows: Sequence[ParsedBatchRow],
    *,
    model: ModelName,
    batch_request_id: str,
    engine: InferenceEngine,
    contracts: ContractBundle,
    snapshot: PolicySnapshot,
    settings: Settings,
    request_id_factory: Callable[[], str],
    chunk_size: int = BATCH_CHUNK_SIZE,
    request_started: float | None = None,
    on_inference_chunk: Callable[[int, float], None] | None = None,
) -> BatchResponse:
    """Validate each row, run chunked inference, and aggregate summary + scored metrics."""
    results: list[BatchItemResult | None] = [None] * len(rows)
    valid_entries: list[tuple[int, ParsedBatchRow]] = []

    for idx, row in enumerate(rows):
        if row.error is not None:
            results[idx] = BatchItemResult(id=row.id, ok=False, error=row.error, label=row.label)
            continue
        if row.text is None or not row.text.strip():
            results[idx] = BatchItemResult(
                id=row.id,
                ok=False,
                error=ErrorDetail(code="VALIDATION_ERROR", message="Text must not be empty."),
                label=row.label,
            )
            continue
        if len(row.text) > settings.max_text_len:
            results[idx] = BatchItemResult(
                id=row.id,
                ok=False,
                error=ErrorDetail(
                    code="LIMIT_EXCEEDED",
                    message=f"Text exceeds MAX_TEXT_LEN={settings.max_text_len}.",
                ),
                label=row.label,
            )
            continue
        valid_entries.append((idx, row))

    action_counts = {"AUTO_ROUTE": 0, "AGENT_ASSIST": 0, "HUMAN_ESCALATE": 0}
    tier_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    queue_counts: Counter[str] = Counter()
    labeled_pairs: list[tuple[str, RouteResponse]] = []

    batch_enqueued_at = request_started if request_started is not None else time.perf_counter()
    step = max(1, chunk_size)
    for start in range(0, len(valid_entries), step):
        chunk = valid_entries[start : start + step]
        texts = [entry[1].text or "" for entry in chunk]
        t0 = time.perf_counter()
        # Real wait from request arrival (or batch start) until this chunk enters inference.
        wait_s = max(0.0, t0 - batch_enqueued_at)
        inference_result = engine.predict_logits(texts, model=model)
        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / len(chunk)
        if on_inference_chunk is not None:
            on_inference_chunk(len(chunk), wait_s)

        for local_i, (orig_idx, row) in enumerate(chunk):
            pred = route_logits(
                inference_result.logits[local_i],
                model=model,
                request_id=request_id_factory(),
                latency_ms=per_item_ms,
                runtime_used=inference_result.runtime_used,
                model_version=inference_result.model_version,
                contracts=contracts,
                snapshot=snapshot,
            )
            action_counts[pred.action] += 1
            tier_counts[pred.risk_tier] += 1
            queue_counts[pred.queue.id] += 1

            label_valid: bool | None = None
            label_match: str | None = None
            if row.label is not None and row.label != "":
                if row.label in contracts.label2id:
                    label_valid = True
                    # Match contracts/mocks/batch_response.sample.json: canonical label string.
                    label_match = row.label
                    labeled_pairs.append((row.label, pred))
                else:
                    label_valid = False
                    label_match = None

            results[orig_idx] = BatchItemResult(
                id=row.id,
                ok=True,
                prediction=pred,
                label=row.label if (row.label is not None and row.label != "") else None,
                label_valid=label_valid,
                label_match=label_match,
            )

    final_results = [r for r in results if r is not None]
    ok_count = sum(1 for r in final_results if r.ok)
    err_count = len(final_results) - ok_count
    summary = BatchSummary(
        n=len(final_results),
        ok=ok_count,
        errors=err_count,
        actions=BatchActions(**action_counts),
        tiers=BatchTiers(**tier_counts),
        queues=dict(sorted(queue_counts.items())),
        scored=_compute_scored_metrics(labeled_pairs),
    )
    return BatchResponse(
        results=final_results,
        summary=summary,
        request_id=batch_request_id,
        model=model,
        contract_version="1.1.0",
    )
