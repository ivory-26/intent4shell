"""Label/queue/split/policy schema group checks for contracts v1.1.0 (stdlib only)."""
from __future__ import annotations

from .common import *  # noqa: F401,F403

def group_json_files_schemas(ctx):
    errors: list[str] = []

    def add(msg: str):
        if msg not in errors:
            errors.append(msg)

    referenced = set()
    loaded_contracts = 0
    loaded_mocks = 0
    failed_schema_files = set()

    for rel_json, rel_schema in CONTRACT_SCHEMAS.items():
        referenced.add(rel_schema)
        ok, obj, err = get_json(ctx, rel_json)
        if not ok:
            add(err)
            continue
        loaded_contracts += 1
        ok_s, schema, err_s = get_json(ctx, rel_schema)
        if not ok_s:
            add(f"schema for {rel_json}: {err_s}")
            failed_schema_files.add(rel_schema)
            continue
        if not isinstance(schema, dict):
            add(f"{rel_schema}: schema root must be an object")
            failed_schema_files.add(rel_schema)
            continue
        try:
            for e in validate(obj, schema, root_schema=schema):
                add(f"{rel_json}: {e}")
        except (KeyError, TypeError, ValueError) as exc:
            add(f"{rel_json}: validation error ({type(exc).__name__}: {exc})")

    mock_names = list(REPORT_MOCK_NAMES)
    mocks_dir = CONTRACTS / "mocks"
    if mocks_dir.is_dir():
        for p in sorted(mocks_dir.glob("*.mock.json")):
            name = p.name[: -len(".mock.json")]
            if name not in mock_names:
                mock_names.append(name)

    for name in mock_names:
        rel_mock = f"contracts/mocks/{name}.mock.json"
        rel_schema = f"contracts/schemas/{name}.schema.json"
        referenced.add(rel_schema)
        ok, obj, err = get_json(ctx, rel_mock)
        if not ok:
            add(err)
            continue
        loaded_mocks += 1
        ok_s, schema, err_s = get_json(ctx, rel_schema)
        if not ok_s:
            add(f"schema for {rel_mock}: {err_s}")
            failed_schema_files.add(rel_schema)
            continue
        if not isinstance(schema, dict):
            add(f"{rel_schema}: schema root must be an object")
            failed_schema_files.add(rel_schema)
            continue
        try:
            for e in validate(obj, schema, root_schema=schema):
                add(f"{rel_mock}: {e}")
        except (KeyError, TypeError, ValueError) as exc:
            add(f"{rel_mock}: validation error ({type(exc).__name__}: {exc})")

    schemas_dir = CONTRACTS / "schemas"
    if not schemas_dir.is_dir():
        add("missing directory: contracts/schemas")
    else:
        for p in sorted(schemas_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            ok, _, err = get_json(ctx, rel)
            if not ok and rel not in failed_schema_files:
                add(err)
            if rel not in referenced:
                add(f"orphan schema file (not referenced by any validation): {rel}")

    detail = (
        f"{loaded_contracts} contract files, {loaded_mocks} report mocks, "
        f"{len(referenced)} schemas referenced"
    )
    return errors, detail


def group_label_map(ctx):
    errors: list[str] = []

    def check(cond, msg):
        if not cond:
            errors.append(msg)

    ok, lm, err = get_json(ctx, "contracts/label_map.json")
    if not ok:
        return [f"cannot check label map: {err}"], ""
    if not isinstance(lm, dict):
        return ["contracts/label_map.json root must be an object"], ""

    id2label = lm.get("id2label")
    label2id = lm.get("label2id")
    num_labels = lm.get("num_labels")
    check(
        num_labels == 77 and not isinstance(num_labels, bool),
        f"num_labels must be 77, got {num_labels!r}",
    )
    if not isinstance(id2label, dict):
        errors.append("id2label must be an object")
        id2label = {}
    if not isinstance(label2id, dict):
        errors.append("label2id must be an object")
        label2id = {}

    expected_keys = {str(i) for i in range(77)}
    check(
        set(id2label.keys()) == expected_keys,
        f"id2label keys must be exactly '0'..'76' (missing={sorted(expected_keys - set(id2label))[:5]}, "
        f"extra={sorted(set(id2label) - expected_keys)[:5]})",
    )
    check(len(id2label) == 77, f"len(id2label) must be 77, got {len(id2label)}")
    check(len(label2id) == 77, f"len(label2id) must be 77, got {len(label2id)}")

    values = list(id2label.values())
    non_strings = [v for v in values if not isinstance(v, str)]
    if non_strings:
        errors.append(f"id2label values must all be strings; bad: {non_strings[:5]}")
    seen = set()
    dups = []
    for v in values:
        if v in seen and v not in dups:
            dups.append(v)
        seen.add(v)
    if dups:
        errors.append(f"duplicate label values in id2label: {dups}")
    check(
        set(label2id.keys()) == set(values),
        "label2id keys must equal the set of id2label values exactly",
    )

    for k, v in id2label.items():
        back = label2id.get(v)
        if back != int(k) or isinstance(back, bool):
            errors.append(
                f"round-trip mismatch: id2label[{k!r}]={v!r} but label2id[{v!r}]={back!r}"
            )
    for label, idx in label2id.items():
        if not isinstance(idx, int) or isinstance(idx, bool):
            errors.append(f"label2id[{label!r}] must be an integer, got {idx!r}")
            continue
        if id2label.get(str(idx)) != label:
            errors.append(
                f"round-trip mismatch: label2id[{label!r}]={idx} but "
                f"id2label[{str(idx)!r}]={id2label.get(str(idx))!r}"
            )

    check(
        id2label.get("51") == "Refund_not_showing_up",
        f"id2label['51'] must be 'Refund_not_showing_up', got {id2label.get('51')!r}",
    )
    check(
        id2label.get("53") == "reverted_card_payment?",
        f"id2label['53'] must be 'reverted_card_payment?', got {id2label.get('53')!r}",
    )
    check(
        id2label.get("0") == "activate_my_card",
        f"id2label['0'] must be 'activate_my_card', got {id2label.get('0')!r}",
    )
    check(
        id2label.get("76") == "wrong_exchange_rate_for_cash_withdrawal",
        f"id2label['76'] must be 'wrong_exchange_rate_for_cash_withdrawal', got {id2label.get('76')!r}",
    )
    check(lm.get("dataset") == "PolyAI/banking77", f"dataset must be 'PolyAI/banking77', got {lm.get('dataset')!r}")
    check(
        lm.get("dataset_revision") == "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
        f"dataset_revision mismatch: {lm.get('dataset_revision')!r}",
    )
    check(lm.get("contract_version") == "1.1.0", f"contract_version must be '1.1.0', got {lm.get('contract_version')!r}")

    stored_hash = lm.get("label_map_sha256")
    if not isinstance(stored_hash, str) or not stored_hash:
        errors.append("label_map_sha256 must be a non-empty string")
    else:
        canonical = json.dumps(
            id2label, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        calc = hashlib.sha256(canonical).hexdigest()
        if calc != stored_hash:
            errors.append(
                f"label_map_sha256 mismatch: stored {stored_hash!r}, recomputed {calc!r}"
            )

    return errors, f"{len(id2label)} labels, 77-id bijection, quirky labels, sha256 verified"


def group_queue_map(ctx):
    errors: list[str] = []

    def check(cond, msg):
        if not cond:
            errors.append(msg)

    ok, qm, err = get_json(ctx, "contracts/queue_map.json")
    if not ok:
        return [f"cannot check queue map: {err}"], ""
    if not isinstance(qm, dict):
        return ["contracts/queue_map.json root must be an object"], ""

    check(qm.get("contract_version") == "1.1.0", f"contract_version must be '1.1.0', got {qm.get('contract_version')!r}")
    risk_tiers = qm.get("risk_tiers")
    check(
        isinstance(risk_tiers, list)
        and len(risk_tiers) == 3
        and set(risk_tiers) == {"HIGH", "MEDIUM", "LOW"},
        f"risk_tiers must be exactly ['HIGH','MEDIUM','LOW'], got {risk_tiers!r}",
    )

    queues = qm.get("queues")
    if not isinstance(queues, list):
        errors.append("queues must be a list")
        queues = []
    check(len(queues) == 8, f"queues must have exactly 8 entries, got {len(queues)}")

    ids: list[str] = []
    names: list[str] = []
    queue_by_id: dict[str, dict] = {}
    for i, q in enumerate(queues):
        if not isinstance(q, dict):
            errors.append(f"queues[{i}] must be an object")
            continue
        qid = q.get("id")
        if not isinstance(qid, str) or qid.strip() == "":
            errors.append(f"queues[{i}].id must be a non-empty string, got {qid!r}")
        else:
            ids.append(qid)
            queue_by_id[qid] = q
        name = q.get("name")
        if not isinstance(name, str) or name.strip() == "":
            errors.append(f"queues[{i}].name must be a non-empty string, got {name!r}")
        else:
            names.append(name)
        tier = q.get("risk_tier")
        if tier not in {"HIGH", "MEDIUM", "LOW"}:
            errors.append(f"queue {qid!r}: risk_tier {tier!r} not in HIGH/MEDIUM/LOW")

    if len(set(ids)) != len(ids):
        dupes = sorted({x for x in ids if ids.count(x) > 1})
        errors.append(f"queue ids must be unique; duplicates: {dupes}")
    if len(set(names)) != len(names):
        dupes = sorted({x for x in names if names.count(x) > 1})
        errors.append(f"queue names must be unique; duplicates: {dupes}")

    itq = qm.get("intent_to_queue")
    if not isinstance(itq, dict):
        errors.append("intent_to_queue must be an object")
        itq = {}
    check(len(itq) == 77, f"intent_to_queue must have 77 entries, got {len(itq)}")

    lm_ok, lm, _ = get_json(ctx, "contracts/label_map.json")
    if not lm_ok or not isinstance(lm, dict):
        errors.append("cannot cross-check intent_to_queue against label_map (label_map unavailable)")
    else:
        id2label = lm.get("id2label") if isinstance(lm.get("id2label"), dict) else {}
        label2id = lm.get("label2id") if isinstance(lm.get("label2id"), dict) else {}
        vals = set(id2label.values())
        l2k = set(label2id.keys())
        itq_keys = set(itq.keys())
        if not (len(vals) == 77 and len(l2k) == 77 and len(itq_keys) == 77):
            errors.append(
                "77/77/77 label-set cardinality failed: "
                f"id2label values={len(vals)}, label2id keys={len(l2k)}, intent_to_queue={len(itq_keys)}"
            )
        if not (vals == l2k == itq_keys):
            errors.append(
                "77/77/77 set equality failed: "
                f"itq-id2label missing={sorted(vals - itq_keys)[:5]} extra={sorted(itq_keys - vals)[:5]}; "
                f"itq-label2id missing={sorted(l2k - itq_keys)[:5]} extra={sorted(itq_keys - l2k)[:5]}"
            )

    queue_ids = set(ids)
    bad_targets = sorted({str(v) for v in itq.values() if not isinstance(v, str) or v not in queue_ids})
    if bad_targets:
        errors.append(f"intent_to_queue values reference unknown queue ids: {bad_targets[:10]}")

    counts = {qid: 0 for qid in ids}
    for target in itq.values():
        if isinstance(target, str) and target in counts:
            counts[target] += 1
    empty_queues = sorted(qid for qid, n in counts.items() if n == 0)
    if empty_queues:
        errors.append(f"queues with no intents: {empty_queues}")

    stored_hash = qm.get("queue_map_sha256")
    if not isinstance(stored_hash, str) or not stored_hash:
        errors.append("queue_map_sha256 field is required and must be a non-empty string")
    else:
        canonical = {
            "intent_to_queue": itq,
            "queues": sorted(
                queues,
                key=lambda q: q.get("id", "") if isinstance(q, dict) else "",
            ),
        }
        calc = hashlib.sha256(
            json.dumps(
                canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()
        if calc != stored_hash:
            errors.append(
                f"queue_map_sha256 mismatch: stored {stored_hash!r}, recomputed {calc!r}"
            )

    expected_assignments = {
        "card_swallowed": "atm_cash",
        "card_not_working": "atm_cash",
        "declined_card_payment": "card_payments",
        "card_payment_not_recognised": "fraud_card_security",
        "transfer_not_received_by_recipient": "transfers_delays",
    }
    for intent, expected_queue in expected_assignments.items():
        if itq.get(intent) != expected_queue:
            errors.append(f"expected {intent} -> {expected_queue}, got {itq.get(intent)!r}")
    for qid in ("fraud_card_security", "account_access_security"):
        q = queue_by_id.get(qid)
        if q is None:
            errors.append(f"required HIGH queue missing: {qid}")
        elif q.get("risk_tier") != "HIGH":
            errors.append(f"queue {qid} must have risk_tier HIGH, got {q.get('risk_tier')!r}")
    for intent, qid in (("card_swallowed", "atm_cash"), ("declined_card_payment", "card_payments")):
        q = queue_by_id.get(qid)
        if q is None:
            errors.append(f"queue missing for {intent}: {qid}")
        elif q.get("risk_tier") != "MEDIUM":
            errors.append(f"queue {qid} ({intent}) must have risk_tier MEDIUM, got {q.get('risk_tier')!r}")

    return errors, f"{len(queues)} queues, 77 intent mappings, sha256 verified, semantic assignments ok"
