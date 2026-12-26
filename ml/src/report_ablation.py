"""Reusable v1.2.0 schema-validated ablation_table.json writer (Issue #6).

Never fabricates scores, never marks individual rung rows 'illustrative', and keeps
Rung 5 as status='not_run' with null metrics. Supports injected clock for reproducibility.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

if __package__ in (None, ""):
    from contracts_io import CONTRACT_VERSION, atomic_write_text, load_json
else:
    from .contracts_io import CONTRACT_VERSION, atomic_write_text, load_json

REQUIRED_METRICS = (
    "accuracy_top1",
    "accuracy_top3",
    "macro_f1",
    "weighted_f1",
    "ece15",
    "nll",
)
VALID_ROW_STATUSES = frozenset({"measured", "not_run", "pending"})


class ReportValidationError(ValueError):
    """Raised when a report input violates contract schema or consistency invariants."""


def _assert_finite_json_value(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ReportValidationError(f"Non-finite float at {path}: {obj!r}")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_finite_json_value(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite_json_value(v, f"{path}[{i}]")


def _validate_against_schema(doc: Mapping[str, Any], schema_path: Path | str, name: str) -> None:
    _assert_finite_json_value(doc)
    schema = load_json(schema_path)
    errors = sorted(Draft202012Validator(schema).iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        raise ReportValidationError(
            f"{name} schema error at {list(errors[0].path)}: {errors[0].message}"
        )
    # Also ensure strict JSON dumps reject NaN/Infinity.
    try:
        json.dumps(doc, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ReportValidationError(f"Report document is not strict finite JSON: {exc}") from exc


def build_ablation_table(
    *,
    rows_input: Sequence[Mapping[str, Any]],
    generated_at: str,
    git_sha: str,
    split: Mapping[str, Any],
    config_sha256: str,
    seed: int,
    provenance: str,
    schema_path: Path | str,
    baseline: Mapping[str, Any] | None = None,
    tuned: Mapping[str, Any] | None = None,
    winner: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and schema-validate canonical 6-row ablation_table.json (rungs 0..5)."""
    if provenance not in ("measured", "projected", "illustrative"):
        raise ReportValidationError(f"Invalid provenance: {provenance!r}")
    seen_rungs: set[int] = set()
    rows_out: list[dict[str, Any]] = []
    for raw in rows_input:
        rung = raw.get("rung")
        if isinstance(rung, bool) or not isinstance(rung, int) or not (0 <= rung <= 5):
            raise ReportValidationError(f"Invalid rung index: {rung!r}")
        if rung in seen_rungs:
            raise ReportValidationError(f"Duplicate rung row: {rung}")
        seen_rungs.add(rung)

        status = raw.get("status")
        if status not in VALID_ROW_STATUSES:
            raise ReportValidationError(
                f"Invalid rung {rung} status {status!r}; allowed: {sorted(VALID_ROW_STATUSES)}."
            )
        metrics_in = raw.get("metrics") or {}
        metrics_out: dict[str, float | None] = {}
        for mkey in REQUIRED_METRICS:
            val = metrics_in.get(mkey)
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ReportValidationError(
                        f"Rung {rung} metric {mkey!r} must be numeric or null."
                    )
                fval = float(val)
                if not math.isfinite(fval):
                    raise ReportValidationError(f"Rung {rung} metric {mkey!r} is non-finite.")
                metrics_out[mkey] = fval
            else:
                metrics_out[mkey] = None

        if rung == 5:
            if status != "not_run":
                raise ReportValidationError("Rung 5 (SupCon) must remain status='not_run'.")
            if any(v is not None for v in metrics_out.values()):
                raise ReportValidationError("Rung 5 (not_run) must have null metrics only.")
        if status == "measured" and any(metrics_out[k] is None for k in REQUIRED_METRICS):
            raise ReportValidationError(f"Measured rung {rung} is missing required metric values.")
        if status in ("not_run", "pending") and provenance == "measured" and rung != 5:
            raise ReportValidationError(
                f"Measured ablation_table cannot contain non-measured rung {rung} (status={status!r})."
            )

        row_obj: dict[str, Any] = {
            "rung": rung,
            "name": str(raw["name"]),
            "additions": [str(x) for x in raw.get("additions", ())],
            "config_path": str(raw["config_path"]),
            "config_sha256": raw.get("config_sha256"),
            "status": str(status),
            "split": str(raw["split"]),
            "metrics": metrics_out,
        }
        if "samples" in raw and raw["samples"] is not None:
            row_obj["samples"] = dict(raw["samples"])
        if raw.get("notes"):
            row_obj["notes"] = str(raw["notes"])
        rows_out.append(row_obj)

    if seen_rungs != {0, 1, 2, 3, 4, 5}:
        raise ReportValidationError(
            f"ablation_table requires exact canonical rungs 0..5, got {sorted(seen_rungs)}."
        )
    rows_out.sort(key=lambda r: r["rung"])

    doc: dict[str, Any] = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "generated_at": generated_at,
        "git_sha": git_sha,
        "split": dict(split),
        "config_sha256": config_sha256,
        "seed": int(seed),
        "provenance": provenance,
        "rows": rows_out,
    }
    if baseline is not None:
        doc["baseline"] = dict(baseline)
    if tuned is not None:
        doc["tuned"] = dict(tuned)
    if winner is not None:
        doc["winner"] = dict(winner)
    _validate_against_schema(doc, schema_path, "ablation_table")
    return doc


def write_ablation_table(
    doc: Mapping[str, Any], out_path: Path | str, schema_path: Path | str
) -> Path:
    """Validate and atomically write ablation_table.json with canonical sorted formatting."""
    _validate_against_schema(doc, schema_path, "ablation_table")
    target = Path(out_path)
    try:
        serialized = json.dumps(doc, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ReportValidationError(f"Failed to serialize ablation report {target}: {exc}") from exc
    try:
        atomic_write_text(target, serialized)
    except OSError as exc:
        raise OSError(f"Failed to write ablation report {target}: {exc}") from exc
    return target
