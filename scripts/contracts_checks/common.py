#!/usr/bin/env python3
"""Frozen v1.2.0 contract checks for intent4shell.

Stdlib only. Run from the repo root or any cwd:
    python scripts/check_contracts.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _mini_yaml import YamlError, load_yaml  # noqa: E402

CONTRACTS = ROOT / "contracts"

REPORT_NAMES = [
    "ablation_table",
    "eval_summary",
    "validation_logits",
    "error_taxonomy",
    "noisy_train_audit",
    "k6_summary",
    "training_log",
    "augmentation_report",
    "event_input_summary",
]

REPORT_MOCK_NAMES = REPORT_NAMES + ["active_model"]

CONTRACT_SCHEMAS = {
    "contracts/label_map.json": "contracts/schemas/label_map.schema.json",
    "contracts/queue_map.json": "contracts/schemas/queue_map.schema.json",
    "contracts/splits.json": "contracts/splits.schema.json",
    "contracts/routing_policy.json": "contracts/schemas/routing_policy.schema.json",
}

REASON_CODES = [
    "AUTO_ROUTE_GATES_PASSED",
    "AGENT_ASSIST_CROSS_QUEUE_CONFLICT",
    "AGENT_ASSIST_LOW_MARGIN",
    "AGENT_ASSIST_HIGH_ENTROPY",
    "AGENT_ASSIST_P1_BELOW_AUTO_FLOOR",
    "HUMAN_ESCALATE_OOS_HIGH_ENERGY",
    "HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK",
    "HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR",
    "HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR",
]

REQUIRED_PATH_METHODS = [
    ("/healthz", "get"),
    ("/readyz", "get"),
    ("/v1/route", "post"),
    ("/v1/compare", "post"),
    ("/v1/route/batch", "post"),
    ("/v1/feedback", "post"),
    ("/v1/feedback/stats", "get"),
    ("/v1/policy", "get"),
    ("/v1/policy", "put"),
    ("/v1/policy", "delete"),
    ("/v1/reports/{name}", "get"),
    ("/metrics", "get"),
    ("/docs", "get"),
    ("/openapi.json", "get"),
]

REQUIRED_COMPONENTS = [
    "ErrorEnvelope", "ErrorDetail", "RouteRequest", "RouteResponse",
    "CompareRequest", "CompareResponse", "DeltaFlag", "BatchJsonRequest",
    "BatchItemResult", "BatchSummary", "BatchResponse", "FeedbackRequest",
    "FeedbackResponse", "FeedbackDisabledResponse", "FeedbackStatsResponse",
    "PolicyResponse", "PolicyOverlayRequest", "RoutingPolicy", "HealthResponse",
    "ReadyResponse", "QueueRef", "Top3Item", "Signals", "ReasonCode",
    "IntentLabel", "RouteAction", "RiskTier", "ModelName", "RuntimeUsed",
]

ROUTE_RESPONSE_REQUIRED = [
    "request_id", "model", "predicted_intent", "confidence",
    "review_recommendation", "needs_review", "action", "queue", "risk_tier",
    "top3", "signals", "reason_codes", "explanation", "latency_ms",
    "runtime_used", "model_version", "policy_version", "policy_overridden",
    "contract_version",
]

SIGNAL_FIELDS = [
    "p1", "p2", "margin", "entropy_norm", "energy_score", "oos_flagged",
    "cross_queue_conflict",
]

X_LIMITS = {
    "max_text_len": 2000,
    "max_batch_items": 500,
    "max_csv_bytes": 5242880,
    "max_body_bytes": 5242880,
    "json_body_bytes_default": 65536,
    "feedback_note_max_chars": 500,
    "micro_batch_window_ms": 15,
    "micro_batch_max_size": 24,
    "rate_limit_status": 429,
}

ERROR_CODES = {
    "LIMIT_EXCEEDED", "NOT_READY", "OVERLOADED", "VALIDATION_ERROR",
    "NOT_FOUND", "CONFLICT", "PAYLOAD_TOO_LARGE", "RATE_LIMITED",
    "STORAGE_UNAVAILABLE", "INTERNAL_ERROR", "UNAUTHORIZED",
}

REQUIRED_PRECEDENCE_TAGS = {
    "oos", "oos_boundary_equal", "cross_queue_high", "cross_queue_non_high",
    "assist_floor_cross_queue", "assist_floor_same_queue", "tie_cross_queue",
    "tie_same_queue", "gate_p1_boundary", "gate_margin_boundary",
    "gate_entropy_boundary", "margin_conflict_boundary",
    "reason_code_combination", "oos_disabled", "cross_queue_disabled",
}

ACTIONS = {"AUTO_ROUTE", "AGENT_ASSIST", "HUMAN_ESCALATE"}
_MISSING = object()

def resolve_pointer(doc, ref: str):
    """Resolve a local JSON pointer (#/a/b or /a/b); returns _MISSING if absent."""
    if not isinstance(ref, str):
        return _MISSING
    if ref.startswith("#"):
        ptr = ref[1:]
    elif ref.startswith("/"):
        ptr = ref
    else:
        return _MISSING
    if ptr == "":
        return doc
    if not ptr.startswith("/"):
        return _MISSING
    cur = doc
    for raw in ptr[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict):
            if token not in cur:
                return _MISSING
            cur = cur[token]
        elif isinstance(cur, list):
            if not token.isdigit():
                return _MISSING
            idx = int(token)
            if idx >= len(cur):
                return _MISSING
            cur = cur[idx]
        else:
            return _MISSING
    return cur


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _type_name(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return type(v).__name__


def _type_matches(v, t: str) -> bool:
    if t == "null":
        return v is None
    if t == "boolean":
        return isinstance(v, bool)
    if t == "integer":
        if isinstance(v, bool):
            return False
        if isinstance(v, int):
            return True
        return isinstance(v, float) and math.isfinite(v) and v.is_integer()
    if t == "number":
        return _is_number(v) and math.isfinite(float(v))
    if t == "string":
        return isinstance(v, str)
    if t == "array":
        return isinstance(v, list)
    if t == "object":
        return isinstance(v, dict)
    return True


def _ecma_pattern(pattern: str) -> str:
    """Rewrite the supported ECMA-262 regex subset for Python `re`.

    Converts `$` outside character classes to `\\Z` (so it never matches before a trailing
    `\\n`) and handles JS empty classes `[]` (never matches) and `[^]` (matches any char).
    Named groups and Unicode property escapes are outside the schemas' supported subset.
    """
    out: list[str] = []
    in_class = False
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if not in_class and pattern.startswith("[]", i):
            out.append("(?!)")
            i += 2
            continue
        if not in_class and pattern.startswith("[^]", i):
            out.append(r"[\s\S]")
            i += 3
            continue
        if ch == "\\" and i + 1 < len(pattern):
            out.append(pattern[i : i + 2])
            i += 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
            out.append(ch)
            i += 1
            continue
        if ch == "[":
            in_class = True
            out.append(ch)
            i += 1
            continue
        out.append(r"\Z" if ch == "$" else ch)
        i += 1
    return "".join(out)


def _json_equals(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_number(a) and _is_number(b):
        return float(a) == float(b)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equals(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equals(a[k], b[k]) for k in a)
    return a == b


def _reject_json_constant(name: str):
    raise ValueError(f"non-standard JSON constant {name!r}")


def get_json(ctx: dict, rel: str):
    """Load a repo-relative JSON file once; returns (ok, value, error)."""
    cache = ctx.setdefault("json", {})
    if rel in cache:
        return cache[rel]
    path = ROOT / rel
    try:
        text = path.read_text(encoding="utf-8")
        value = json.loads(text, parse_constant=_reject_json_constant)
        result = (True, value, "")
    except FileNotFoundError:
        result = (False, None, f"missing file: {rel}")
    except json.JSONDecodeError as exc:
        result = (False, None, f"invalid JSON in {rel}: {exc}")
    except (OSError, ValueError) as exc:
        result = (False, None, f"cannot load {rel}: {exc}")
    cache[rel] = result
    return result


def _resolve(doc, node, seen=None):
    """Follow chained local $ref pointers; returns node unchanged if not resolvable."""
    if seen is None:
        seen = set()
    while isinstance(node, dict) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#") or ref in seen:
            break
        target = resolve_pointer(doc, ref)
        if target is _MISSING:
            break
        seen.add(ref)
        node = target
    return node


def _prop_schema(doc, schema, prop: str):
    schema = _resolve(doc, schema)
    if not isinstance(schema, dict):
        return None
    props = schema.get("properties")
    if not isinstance(props, dict) or prop not in props:
        return None
    return _resolve(doc, props[prop])


def validate(instance, schema, root_schema=None, path="$"):
    """Validate instance against the supported JSON Schema 2020-12 subset."""
    if root_schema is None:
        root_schema = schema
    errors: list[str] = []
    _validate(instance, schema, root_schema, path, errors, frozenset())
    return errors


def _sub_errors(inst, sub, root, path, refs):
    errs: list[str] = []
    _validate(inst, sub, root, path, errs, refs)
    return errs


def _validate(inst, schema, root, path, errors, refs):
    if schema is True:
        return
    if schema is False:
        errors.append(f"{path}: value is not allowed by false schema")
        return
    if not isinstance(schema, dict):
        errors.append(f"{path}: invalid schema node {type(schema).__name__}")
        return

    if "$ref" in schema:
        ref = schema["$ref"]
        if isinstance(ref, str) and ref.startswith("#"):
            target = resolve_pointer(root, ref)
            if target is _MISSING:
                errors.append(f"{path}: unresolved $ref {ref!r}")
            elif (ref, path) not in refs:
                _validate(inst, target, root, path, errors, refs | {(ref, path)})
        else:
            errors.append(f"{path}: unsupported $ref {ref!r}")

    if "type" in schema:
        types = schema["type"]
        if isinstance(types, str):
            types = [types]
        if isinstance(types, list) and types:
            if not any(_type_matches(inst, t) for t in types):
                expected = " or ".join(str(t) for t in types)
                errors.append(
                    f"{path}: expected type {expected}, got {_type_name(inst)}"
                )

    if "enum" in schema and isinstance(schema["enum"], list):
        if not any(_json_equals(inst, opt) for opt in schema["enum"]):
            errors.append(f"{path}: value {inst!r} is not one of the enum values")
    if "const" in schema:
        if not _json_equals(inst, schema["const"]):
            errors.append(
                f"{path}: expected const {schema['const']!r}, got {inst!r}"
            )

    if isinstance(inst, str):
        pat = schema.get("pattern")
        if isinstance(pat, str):
            try:
                if re.search(_ecma_pattern(pat), inst, re.ASCII) is None:
                    errors.append(f"{path}: string does not match pattern {pat!r}")
            except re.error as exc:
                errors.append(f"{path}: invalid pattern regex {pat!r}: {exc}")
        if _is_number(schema.get("minLength")) and len(inst) < schema["minLength"]:
            errors.append(
                f"{path}: string length {len(inst)} < minLength {schema['minLength']}"
            )
        if _is_number(schema.get("maxLength")) and len(inst) > schema["maxLength"]:
            errors.append(
                f"{path}: string length {len(inst)} > maxLength {schema['maxLength']}"
            )

    if _is_number(inst) and math.isfinite(float(inst)):
        if _is_number(schema.get("minimum")) and inst < schema["minimum"]:
            errors.append(f"{path}: {inst} < minimum {schema['minimum']}")
        if _is_number(schema.get("maximum")) and inst > schema["maximum"]:
            errors.append(f"{path}: {inst} > maximum {schema['maximum']}")
        ex_min = schema.get("exclusiveMinimum")
        if _is_number(ex_min) and inst <= ex_min:
            errors.append(f"{path}: {inst} <= exclusiveMinimum {ex_min}")
        elif ex_min is True and _is_number(schema.get("minimum")):
            if inst <= schema["minimum"]:
                errors.append(
                    f"{path}: {inst} <= minimum {schema['minimum']} (exclusive)"
                )
        ex_max = schema.get("exclusiveMaximum")
        if _is_number(ex_max) and inst >= ex_max:
            errors.append(f"{path}: {inst} >= exclusiveMaximum {ex_max}")
        elif ex_max is True and _is_number(schema.get("maximum")):
            if inst >= schema["maximum"]:
                errors.append(
                    f"{path}: {inst} >= maximum {schema['maximum']} (exclusive)"
                )

    if isinstance(inst, list):
        if _is_number(schema.get("minItems")) and len(inst) < schema["minItems"]:
            errors.append(
                f"{path}: array length {len(inst)} < minItems {schema['minItems']}"
            )
        if _is_number(schema.get("maxItems")) and len(inst) > schema["maxItems"]:
            errors.append(
                f"{path}: array length {len(inst)} > maxItems {schema['maxItems']}"
            )
        if schema.get("uniqueItems") is True:
            seen: list[int] = []
            dups = []
            for i, item in enumerate(inst):
                for j in seen:
                    if _json_equals(inst[j], item):
                        dups.append((j, i))
                        break
                else:
                    seen.append(i)
            if dups:
                errors.append(f"{path}: array items are not unique (duplicate indices {dups[:5]})")
        if "items" in schema:
            item_schema = schema["items"]
            if isinstance(item_schema, list):
                for i, sub in enumerate(item_schema):
                    if i < len(inst):
                        _validate(inst[i], sub, root, f"{path}[{i}]", errors, refs)
            else:
                for i, item in enumerate(inst):
                    _validate(item, item_schema, root, f"{path}[{i}]", errors, refs)

    if isinstance(inst, dict):
        props = schema.get("properties")
        if not isinstance(props, dict):
            props = {}
        required = schema.get("required")
        if isinstance(required, list):
            for prop in required:
                if isinstance(prop, str) and prop not in inst:
                    errors.append(f"{path}: missing required property {prop!r}")
        for prop, subschema in props.items():
            if prop in inst:
                _validate(
                    inst[prop], subschema, root, f"{path}.{prop}", errors, refs
                )
        if "additionalProperties" in schema:
            addl = schema["additionalProperties"]
            for key in inst:
                if key in props:
                    continue
                if addl is False:
                    errors.append(f"{path}: unexpected additional property {key!r}")
                elif isinstance(addl, dict):
                    _validate(inst[key], addl, root, f"{path}.{key}", errors, refs)
        if _is_number(schema.get("minProperties")) and len(inst) < schema["minProperties"]:
            errors.append(
                f"{path}: object has {len(inst)} properties < minProperties {schema['minProperties']}"
            )
        if _is_number(schema.get("maxProperties")) and len(inst) > schema["maxProperties"]:
            errors.append(
                f"{path}: object has {len(inst)} properties > maxProperties {schema['maxProperties']}"
            )

    if isinstance(schema.get("allOf"), list):
        for sub in schema["allOf"]:
            _validate(inst, sub, root, path, errors, refs)
    if isinstance(schema.get("anyOf"), list):
        subs = schema["anyOf"]
        if subs and not any(not _sub_errors(inst, sub, root, path, refs) for sub in subs):
            errors.append(
                f"{path}: value does not match any schema in anyOf ({len(subs)} tried)"
            )
    if isinstance(schema.get("oneOf"), list):
        subs = schema["oneOf"]
        matches = sum(
            1 for sub in subs if not _sub_errors(inst, sub, root, path, refs)
        )
        if matches != 1:
            errors.append(
                f"{path}: value must match exactly one schema in oneOf, matched {matches}"
            )
    if "not" in schema:
        if not _sub_errors(inst, schema["not"], root, path, refs):
            errors.append(f"{path}: value must not match the 'not' schema")


def _numeric_bounds(doc, schema, seen=None) -> dict:
    out: dict = {}
    if seen is None:
        seen = set()
    schema = _resolve(doc, schema)
    if not isinstance(schema, dict) or id(schema) in seen:
        return out
    seen.add(id(schema))
    for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if key in schema and _is_number(schema[key]):
            out[key] = schema[key]
    if isinstance(schema.get("allOf"), list):
        for sub in schema["allOf"]:
            for key, val in _numeric_bounds(doc, sub, seen).items():
                out.setdefault(key, val)
    return out

__all__ = [
    name for name in globals()
    if not (name.startswith("__") and name.endswith("__"))
]
