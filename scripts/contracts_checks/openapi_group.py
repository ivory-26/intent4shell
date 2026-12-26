"""OpenAPI checks for contracts v1.2.0 (stdlib only)."""
from __future__ import annotations

from .common import *  # noqa: F401,F403

def _get_operation(doc, paths, path: str, method: str):
    pitem = paths.get(path)
    if pitem is None:
        return None, f"missing path {path}"
    pitem = _resolve(doc, pitem)
    if not isinstance(pitem, dict):
        return None, f"path {path} is not an object"
    op = pitem.get(method)
    if op is None:
        return None, f"missing {method.upper()} {path}"
    op = _resolve(doc, op)
    if not isinstance(op, dict):
        return None, f"operation {method.upper()} {path} is not an object"
    return op, None


def _collect_local_refs(node, path="#", out=None):
    if out is None:
        out = []
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#"):
            out.append((ref, path))
        for key, val in node.items():
            if key != "$ref":
                _collect_local_refs(val, f"{path}.{key}", out)
    elif isinstance(node, list):
        for i, val in enumerate(node):
            _collect_local_refs(val, f"{path}[{i}]", out)
    return out


def _enum_of(doc, schema):
    schema = _resolve(doc, schema)
    if not isinstance(schema, dict):
        return None
    if isinstance(schema.get("enum"), list):
        return schema["enum"]
    if isinstance(schema.get("allOf"), list):
        for sub in schema["allOf"]:
            vals = _enum_of(doc, sub)
            if vals is not None:
                return vals
    return None


def _schema_keyword(doc, schema, keyword: str, seen=None):
    if seen is None:
        seen = set()
    schema = _resolve(doc, schema)
    if not isinstance(schema, dict) or id(schema) in seen:
        return None
    seen.add(id(schema))
    if keyword in schema:
        return schema[keyword]
    if isinstance(schema.get("allOf"), list):
        for sub in schema["allOf"]:
            val = _schema_keyword(doc, sub, keyword, seen)
            if val is not None:
                return val
    return None


def group_openapi(ctx):
    errors: list[str] = []
    yaml_path = CONTRACTS / "openapi.yaml"
    doc = None
    try:
        text = yaml_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        errors.append("missing file: contracts/openapi.yaml")
    except OSError as exc:
        errors.append(f"cannot read contracts/openapi.yaml: {exc}")
    else:
        ctx["openapi_text"] = text
        try:
            doc = load_yaml(text)
            ctx["openapi_doc"] = doc
        except YamlError as exc:
            errors.append(f"contracts/openapi.yaml: YAML parse error: {exc}")
        except Exception as exc:
            errors.append(
                f"contracts/openapi.yaml: parser error: {type(exc).__name__}: {exc}"
            )
    if doc is None:
        return errors, ""
    if not isinstance(doc, dict):
        errors.append("contracts/openapi.yaml root must be a mapping")
        return errors, ""

    version = doc.get("openapi")
    version_text = str(version) if version is not None else ""
    if not version_text.startswith("3.1"):
        errors.append(f"openapi must start with '3.1', got {version!r}")
    info = doc.get("info")
    info_version = info.get("version") if isinstance(info, dict) else None
    if info_version != "1.2.0":
        errors.append(f"info.version must be '1.2.0', got {info_version!r}")

    paths = doc.get("paths")
    if not isinstance(paths, dict):
        errors.append("paths must be an object")
        paths = {}
    for path, method in REQUIRED_PATH_METHODS:
        _, op_err = _get_operation(doc, paths, path, method)
        if op_err:
            errors.append(op_err)

    batch_op, batch_err = _get_operation(doc, paths, "/v1/route/batch", "post")
    if batch_op is not None:
        rb = _resolve(doc, batch_op.get("requestBody"))
        if not isinstance(rb, dict):
            errors.append("POST /v1/route/batch requestBody missing or not an object")
        else:
            content = rb.get("content")
            if not isinstance(content, dict):
                errors.append("POST /v1/route/batch requestBody.content must be an object")
            else:
                for mt in ("application/json", "multipart/form-data"):
                    if mt not in content:
                        errors.append(
                            f"POST /v1/route/batch requestBody.content missing {mt}"
                        )

    limits = doc.get("x-limits")
    if not isinstance(limits, dict):
        errors.append("x-limits must exist at document root as an object")
    else:
        for key, expected in X_LIMITS.items():
            val = limits.get(key)
            if not _is_number(val) or float(val) != float(expected):
                errors.append(f"x-limits.{key} must be {expected}, got {val!r}")

    allow = doc.get("x-report-allowlist")
    if isinstance(allow, dict):
        allow_names = list(allow.keys())
    elif isinstance(allow, list):
        allow_names = allow
    else:
        allow_names = None
    if allow_names is None:
        errors.append("x-report-allowlist must exist as a list of report names")
    else:
        allow_set = set(allow_names)
        if allow_set != set(REPORT_NAMES) or len(allow_names) != len(REPORT_NAMES):
            errors.append(
                f"x-report-allowlist mismatch: missing={sorted(set(REPORT_NAMES) - allow_set)}, "
                f"extra={sorted(allow_set - set(REPORT_NAMES))}, count={len(allow_names)}"
            )

    components = doc.get("components")
    schemas = components.get("schemas") if isinstance(components, dict) else None
    if not isinstance(schemas, dict):
        errors.append("components.schemas must exist as an object")
        schemas = {}
    missing_components = [name for name in REQUIRED_COMPONENTS if name not in schemas]
    if missing_components:
        errors.append(f"components.schemas missing required schemas: {missing_components}")

    rr = _resolve(doc, schemas.get("RouteResponse")) if "RouteResponse" in schemas else None
    if not isinstance(rr, dict):
        errors.append("RouteResponse schema missing or not an object")
    else:
        rr_props = rr.get("properties") if isinstance(rr.get("properties"), dict) else {}
        req = rr.get("required")
        if not isinstance(req, list):
            errors.append("RouteResponse.required must be a list")
        else:
            missing_req = [f for f in ROUTE_RESPONSE_REQUIRED if f not in req]
            extra_req = [f for f in req if f not in ROUTE_RESPONSE_REQUIRED]
            if missing_req or extra_req:
                errors.append(
                    f"RouteResponse.required mismatch: missing={missing_req}, extra={extra_req}"
                )
            elif len(req) != len(ROUTE_RESPONSE_REQUIRED):
                errors.append("RouteResponse.required contains duplicate entries")
        for field in ("predicted_intent", "confidence", "review_recommendation", "needs_review"):
            if field not in rr_props:
                errors.append(f"RouteResponse.properties missing judged field {field}")
        sig = _resolve(doc, rr_props.get("signals")) if "signals" in rr_props else None
        if not isinstance(sig, dict):
            errors.append("RouteResponse.properties.signals must resolve to an object schema")
        else:
            sig_props = sig.get("properties") if isinstance(sig.get("properties"), dict) else {}
            missing_sig = [p for p in SIGNAL_FIELDS if p not in sig_props]
            if missing_sig:
                errors.append(f"Signals schema missing properties: {missing_sig}")
        top3 = _resolve(doc, rr_props.get("top3")) if "top3" in rr_props else None
        if not isinstance(top3, dict):
            errors.append("RouteResponse.properties.top3 must resolve to an array schema")
        else:
            items = _resolve(doc, top3.get("items")) if isinstance(top3.get("items"), dict) else None
            if not isinstance(items, dict):
                errors.append("RouteResponse top3 items schema must be an object")
            else:
                item_req = items.get("required") if isinstance(items.get("required"), list) else []
                item_props = items.get("properties") if isinstance(items.get("properties"), dict) else {}
                for field in ("intent", "probability", "queue_id", "risk_tier"):
                    if field not in item_req:
                        errors.append(f"top3 item required missing {field}")
                    if field not in item_props:
                        errors.append(f"top3 item properties missing {field}")
        cv = _prop_schema(doc, rr, "contract_version")
        const_val = _schema_keyword(doc, cv, "const")
        if const_val != "1.2.0":
            errors.append(
                f"RouteResponse contract_version must have const '1.2.0', got {const_val!r}"
            )
        conf = _prop_schema(doc, rr, "confidence")
        bounds = _numeric_bounds(doc, conf)
        if bounds.get("minimum") != 0 or bounds.get("maximum") != 1:
            errors.append(
                f"RouteResponse confidence must have minimum 0 and maximum 1, got {bounds}"
            )

    rc = _resolve(doc, schemas.get("ReasonCode")) if "ReasonCode" in schemas else None
    if not isinstance(rc, dict):
        errors.append("ReasonCode schema missing or not an object")
    else:
        enum_vals = _enum_of(doc, rc)
        if not isinstance(enum_vals, list):
            errors.append("ReasonCode schema must have an enum list")
        else:
            enum_set = set(enum_vals)
            if enum_set != set(REASON_CODES) or len(enum_vals) != len(REASON_CODES):
                errors.append(
                    f"ReasonCode enum mismatch: missing={sorted(set(REASON_CODES) - enum_set)}, "
                    f"extra={sorted(enum_set - set(REASON_CODES))}"
                )

    error_detail = None
    ee = _resolve(doc, schemas.get("ErrorEnvelope")) if "ErrorEnvelope" in schemas else None
    if not isinstance(ee, dict):
        errors.append("ErrorEnvelope schema missing or not an object")
    else:
        ee_req = ee.get("required") if isinstance(ee.get("required"), list) else []
        if "error" not in ee_req:
            errors.append("ErrorEnvelope.required must include 'error'")
        err_schema = _prop_schema(doc, ee, "error")
        if not isinstance(err_schema, dict):
            errors.append("ErrorEnvelope.properties.error must resolve to an object schema")
        else:
            error_detail = err_schema
            ed_req = err_schema.get("required") if isinstance(err_schema.get("required"), list) else []
            missing_ed = [f for f in ("code", "message", "details", "request_id") if f not in ed_req]
            if missing_ed:
                errors.append(
                    f"ErrorEnvelope error object required missing: {missing_ed}"
                )

    found_codes: set[str] = set()
    ec = _resolve(doc, schemas.get("ErrorCode")) if "ErrorCode" in schemas else None
    ec_enum = _enum_of(doc, ec)
    if isinstance(ec_enum, list):
        found_codes.update(str(x) for x in ec_enum)
    if error_detail is not None:
        code_schema = _prop_schema(doc, error_detail, "code")
        code_enum = _enum_of(doc, code_schema)
        if isinstance(code_enum, list):
            found_codes.update(str(x) for x in code_enum)

    def walk_enums(node, acc):
        if isinstance(node, dict):
            vals = node.get("enum")
            if isinstance(vals, list):
                for x in vals:
                    if isinstance(x, str):
                        acc.add(x)
            for v in node.values():
                walk_enums(v, acc)
        elif isinstance(node, list):
            for v in node:
                walk_enums(v, acc)

    walk_enums(doc, found_codes)
    if not ERROR_CODES <= found_codes:
        missing_codes = sorted(ERROR_CODES - found_codes)
        if found_codes:
            still_missing = missing_codes
        else:
            raw_text = ctx.get("openapi_text", "")
            still_missing = [c for c in missing_codes if c not in raw_text]
        if still_missing:
            errors.append(f"ErrorCode enum missing required codes: {still_missing}")

    pitem = paths.get("/v1/reports/{name}")
    if isinstance(pitem, dict):
        pitem_r = _resolve(doc, pitem)
        if isinstance(pitem_r, dict):
            params = []
            if isinstance(pitem_r.get("parameters"), list):
                params.extend(pitem_r["parameters"])
            rget = _resolve(doc, pitem_r.get("get"))
            if isinstance(rget, dict) and isinstance(rget.get("parameters"), list):
                params.extend(rget["parameters"])
            name_param = None
            for param in params:
                pr = _resolve(doc, param)
                if (
                    isinstance(pr, dict)
                    and pr.get("name") == "name"
                    and pr.get("in") == "path"
                ):
                    name_param = pr
                    break
            if name_param is None:
                errors.append("/v1/reports/{name} GET is missing path parameter 'name'")
            else:
                pschema = _resolve(doc, name_param.get("schema"))
                p_enum = _enum_of(doc, pschema)
                if not isinstance(p_enum, list):
                    errors.append(
                        "/v1/reports/{name} path parameter schema must have an enum of report names"
                    )
                else:
                    pset = set(p_enum)
                    if pset != set(REPORT_NAMES) or len(p_enum) != len(REPORT_NAMES):
                        errors.append(
                            "/v1/reports/{name} enum mismatch: "
                            f"missing={sorted(set(REPORT_NAMES) - pset)}, "
                            f"extra={sorted(pset - set(REPORT_NAMES))}"
                        )

    refs = _collect_local_refs(doc)
    for ref, where in refs:
        if resolve_pointer(doc, ref) is _MISSING:
            errors.append(f"unresolved local $ref {ref!r} at {where}")

    sample_specs = [
        ("contracts/mocks/route_response.sample.json", "RouteResponse"),
        ("contracts/mocks/compare_response.sample.json", "CompareResponse"),
        ("contracts/mocks/batch_response.sample.json", "BatchResponse"),
        ("contracts/mocks/healthz.sample.json", "HealthResponse"),
    ]
    samples = {}
    for rel, comp in sample_specs:
        ok, obj, err = get_json(ctx, rel)
        if not ok:
            errors.append(err)
            continue
        samples[rel] = obj
        schema = schemas.get(comp)
        if not isinstance(schema, dict):
            errors.append(f"cannot validate {rel}: component schema {comp} missing")
            continue
        for e in validate(obj, schema, root_schema=doc):
            errors.append(f"{rel} vs {comp}: {e}")

    rr_sample = samples.get("contracts/mocks/route_response.sample.json")
    if rr_sample is not None:
        for e in _check_route_invariants(ctx, rr_sample):
            errors.append(f"route_response.sample.json: {e}")

    cmp_sample = samples.get("contracts/mocks/compare_response.sample.json")
    if cmp_sample is not None:
        if not isinstance(cmp_sample, dict):
            errors.append("compare_response.sample.json root must be an object")
        else:
            rr_schema = schemas.get("RouteResponse")
            if isinstance(rr_schema, dict):
                for side in ("baseline", "tuned"):
                    if side not in cmp_sample:
                        errors.append(f"compare_response.sample.json: missing {side}")
                        continue
                    for e in validate(cmp_sample[side], rr_schema, root_schema=doc):
                        errors.append(
                            f"compare_response.sample.json.{side} vs RouteResponse: {e}"
                        )
            else:
                errors.append("compare_response.sample.json: RouteResponse schema missing")
            delta_schema = _resolve(doc, schemas.get("DeltaFlag")) if "DeltaFlag" in schemas else None
            delta_enum = _enum_of(doc, delta_schema)
            if not isinstance(delta_enum, list):
                errors.append("DeltaFlag schema must have an enum list")
            else:
                dfs = cmp_sample.get("delta_flags")
                if not isinstance(dfs, list):
                    errors.append("compare_response.sample.json: delta_flags must be a list")
                else:
                    bad = [d for d in dfs if d not in delta_enum]
                    if bad:
                        errors.append(
                            f"compare_response.sample.json: delta_flags contains invalid values: {bad}"
                        )

    hz = samples.get("contracts/mocks/healthz.sample.json")
    if hz is not None:
        if not isinstance(hz, dict):
            errors.append("healthz.sample.json root must be an object")
        else:
            if hz.get("contract_version") != "1.2.0":
                errors.append(
                    f"healthz.sample.json: contract_version must be '1.2.0', got {hz.get('contract_version')!r}"
                )
            if hz.get("feedback_storage") not in ("sqlite", "disabled"):
                errors.append(
                    f"healthz.sample.json: feedback_storage must be 'sqlite' or 'disabled', got {hz.get('feedback_storage')!r}"
                )
            rm = hz.get("runtime_mode")
            valid_rm = None
            if "HealthResponse" in schemas:
                hsch = _resolve(doc, schemas["HealthResponse"])
                rm_schema = _prop_schema(doc, hsch, "runtime_mode") if isinstance(hsch, dict) else None
                rm_enum = _enum_of(doc, rm_schema)
                if isinstance(rm_enum, list):
                    valid_rm = set(rm_enum)
            if valid_rm is None:
                valid_rm = {"auto", "onnx_int8", "onnx_fp32", "pytorch", "stub"}
            if rm not in valid_rm:
                errors.append(
                    f"healthz.sample.json: runtime_mode {rm!r} not in valid set {sorted(valid_rm)}"
                )

    detail = (
        f"{len(paths)} paths, {len(schemas)} component schemas, "
        f"{len(refs)} local $refs resolved, 4 sample mocks checked"
    )
    return errors, detail


def _check_route_invariants(ctx, obj):
    errs: list[str] = []

    def err(msg: str):
        errs.append(msg)

    if not isinstance(obj, dict):
        return ["response must be a JSON object"]
    top3 = obj.get("top3")
    signals = obj.get("signals")
    action = obj.get("action")
    if not isinstance(top3, list) or not top3:
        err("top3 must be a non-empty list")
        top3 = []
    if not isinstance(signals, dict):
        err("signals must be an object")
        signals = {}

    if top3 and isinstance(top3[0], dict):
        if obj.get("predicted_intent") != top3[0].get("intent"):
            err(
                f"predicted_intent {obj.get('predicted_intent')!r} != "
                f"top3[0].intent {top3[0].get('intent')!r}"
            )
    else:
        err("top3[0] must be an object")

    conf = obj.get("confidence")
    p1 = signals.get("p1")
    if not (_is_number(conf) and _is_number(p1) and float(conf) == float(p1)):
        err(f"confidence {conf!r} must equal signals.p1 {p1!r}")
    if obj.get("review_recommendation") != action:
        err(
            f"review_recommendation {obj.get('review_recommendation')!r} "
            f"must equal action {action!r}"
        )
    expected_needs = action != "AUTO_ROUTE"
    if obj.get("needs_review") is not expected_needs:
        err(
            f"needs_review {obj.get('needs_review')!r} must be {expected_needs} "
            f"for action {action!r}"
        )

    probs = []
    for i, item in enumerate(top3):
        if not isinstance(item, dict):
            err(f"top3[{i}] must be an object")
            continue
        prob = item.get("probability")
        if not _is_number(prob):
            err(f"top3[{i}].probability must be a number, got {prob!r}")
        else:
            probs.append(prob)
    for i in range(1, len(probs)):
        if probs[i - 1] < probs[i]:
            err(
                f"top3 probabilities must be descending/equal "
                f"(index {i - 1}={probs[i - 1]} < index {i}={probs[i]})"
            )

    qm_ok, qm, _ = get_json(ctx, "contracts/queue_map.json")
    lm_ok, lm, _ = get_json(ctx, "contracts/label_map.json")
    if qm_ok and isinstance(qm, dict):
        queues = qm.get("queues") if isinstance(qm.get("queues"), list) else []
        queue_tiers = {}
        queue_names = {}
        for q in queues:
            if isinstance(q, dict) and isinstance(q.get("id"), str):
                queue_tiers[q["id"]] = q.get("risk_tier")
                queue_names[q["id"]] = q.get("name")
        itq = qm.get("intent_to_queue") if isinstance(qm.get("intent_to_queue"), dict) else {}
        q = obj.get("queue")
        if not isinstance(q, dict) or not isinstance(q.get("id"), str):
            err("queue must be an object with a string id")
        else:
            qid = q["id"]
            if qid not in queue_tiers:
                err(f"queue.id {qid!r} is not a valid queue from queue_map")
            else:
                if obj.get("risk_tier") != queue_tiers[qid]:
                    err(
                        f"risk_tier {obj.get('risk_tier')!r} must equal queue_map tier "
                        f"{queue_tiers[qid]!r} for {qid}"
                    )
                if (
                    isinstance(q.get("name"), str)
                    and queue_names.get(qid)
                    and q["name"] != queue_names[qid]
                ):
                    err(
                        f"queue.name {q['name']!r} does not match queue_map name "
                        f"{queue_names[qid]!r}"
                    )
                pred = obj.get("predicted_intent")
                if isinstance(pred, str) and pred in itq and itq[pred] != qid:
                    err(
                        f"queue.id {qid!r} does not match intent_to_queue[{pred!r}]="
                        f"{itq[pred]!r}"
                    )
        for i, item in enumerate(top3):
            if not isinstance(item, dict):
                continue
            qid = item.get("queue_id")
            if qid not in queue_tiers:
                err(f"top3[{i}].queue_id {qid!r} not a valid queue")
            else:
                if item.get("risk_tier") != queue_tiers[qid]:
                    err(
                        f"top3[{i}].risk_tier {item.get('risk_tier')!r} != tier for queue {qid!r}"
                    )
                intent = item.get("intent")
                if isinstance(intent, str) and intent in itq and itq[intent] != qid:
                    err(
                        f"top3[{i}].queue_id {qid!r} does not match intent_to_queue[{intent!r}]="
                        f"{itq[intent]!r}"
                    )
    else:
        err("cannot verify queue/risk_tier: queue_map unavailable")

    if lm_ok and isinstance(lm, dict) and isinstance(lm.get("id2label"), dict):
        labels = set(lm["id2label"].values())
        pred = obj.get("predicted_intent")
        if pred not in labels:
            err(f"predicted_intent {pred!r} is not a valid label_map label")
        for i, item in enumerate(top3):
            if isinstance(item, dict) and item.get("intent") not in labels:
                err(f"top3[{i}].intent {item.get('intent')!r} is not a valid label_map label")
    else:
        err("cannot verify intents: label_map unavailable")

    rc = obj.get("reason_codes")
    if not isinstance(rc, list) or not rc:
        err("reason_codes must be a non-empty list")
    else:
        bad = [c for c in rc if c not in REASON_CODES]
        if bad:
            err(f"reason_codes contains invalid codes: {bad}")
    return errs
