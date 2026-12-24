"""Precedence fixture checks for contracts v1.0.0 (stdlib only)."""
from __future__ import annotations

from .common import *  # noqa: F401,F403

def _merge_policy(base: dict, override) -> dict:
    merged = copy.deepcopy(base)
    if override:
        for key, value in override.items():
            merged[key] = copy.deepcopy(value)
    return merged


def evaluate_case(case: dict, policy: dict, queue_tiers: dict, intent_to_queue: dict):
    p1 = case["p1"]
    p2 = case["p2"]
    margin = p1 - p2
    entropy_norm = case["entropy_norm"]
    energy_score = case["energy_score"]
    top1 = case["top1"]
    top2 = case["top2"]

    oos_cfg = policy.get("oos_guardrail") or {}
    oos_flag = bool(oos_cfg.get("enabled")) and energy_score > oos_cfg["energy_threshold"]

    cq_cfg = policy.get("cross_queue_check") or {}
    q1 = intent_to_queue[top1]
    q2 = intent_to_queue[top2]
    tier1 = queue_tiers[q1]
    tier2 = queue_tiers[q2]
    cross_queue = (
        bool(cq_cfg.get("enabled"))
        and q1 != q2
        and margin <= cq_cfg["max_margin_for_dual_intent_flag"]
    )

    if oos_flag:
        return "HUMAN_ESCALATE", ["HUMAN_ESCALATE_OOS_HIGH_ENERGY"]

    if cross_queue:
        tier_cfg = policy["tier_thresholds"][tier1]
        if p1 < tier_cfg["assist_min_p1"]:
            return "HUMAN_ESCALATE", ["HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR"]
        if cq_cfg.get("escalate_if_either_queue_high_risk") and (
            tier1 == "HIGH" or tier2 == "HIGH"
        ):
            return "HUMAN_ESCALATE", ["HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK"]
        return "AGENT_ASSIST", ["AGENT_ASSIST_CROSS_QUEUE_CONFLICT"]

    tier_cfg = policy["tier_thresholds"][tier1]
    auto_min_p1 = tier_cfg["auto_min_p1"]
    auto_min_margin = tier_cfg["auto_min_margin"]
    auto_max_entropy = tier_cfg["auto_max_entropy"]
    assist_min_p1 = tier_cfg["assist_min_p1"]

    gates_ok = (
        p1 >= auto_min_p1
        and margin >= auto_min_margin
        and entropy_norm <= auto_max_entropy
    )
    if gates_ok:
        return "AUTO_ROUTE", ["AUTO_ROUTE_GATES_PASSED"]
    if p1 >= assist_min_p1:
        codes = []
        if margin < auto_min_margin:
            codes.append("AGENT_ASSIST_LOW_MARGIN")
        if entropy_norm > auto_max_entropy:
            codes.append("AGENT_ASSIST_HIGH_ENTROPY")
        if p1 < auto_min_p1:
            codes.append("AGENT_ASSIST_P1_BELOW_AUTO_FLOOR")
        return "AGENT_ASSIST", codes
    return "HUMAN_ESCALATE", ["HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR"]


def group_precedence(ctx):
    errors: list[str] = []
    ok, data, err = get_json(ctx, "contracts/mocks/precedence_cases.json")
    if not ok:
        return [f"cannot check precedence cases: {err}"], ""
    ok_p, base_policy, perr = get_json(ctx, "contracts/routing_policy.json")
    if not ok_p:
        errors.append(f"cannot evaluate precedence cases: {perr}")
    ok_q, qm, qerr = get_json(ctx, "contracts/queue_map.json")
    if not ok_q:
        errors.append(f"cannot evaluate precedence cases: {qerr}")
    ok_l, lm, lerr = get_json(ctx, "contracts/label_map.json")
    if not ok_l:
        errors.append(f"cannot evaluate precedence cases: {lerr}")
    if not (ok_p and ok_q and ok_l):
        return errors, ""
    if not isinstance(data, dict):
        return errors + ["contracts/mocks/precedence_cases.json root must be an object"], ""
    if data.get("contract_version") != "1.0.0":
        errors.append(
            f"precedence contract_version must be '1.0.0', got {data.get('contract_version')!r}"
        )
    cases = data.get("cases")
    if not isinstance(cases, list):
        errors.append("precedence cases must be a list")
        cases = []
    if len(cases) < 25:
        errors.append(f"precedence cases must have at least 25 entries, got {len(cases)}")
    if not isinstance(base_policy, dict):
        errors.append("routing_policy.json root must be an object for precedence evaluator")
        return errors, ""

    labels = set(lm["id2label"].values()) if isinstance(lm.get("id2label"), dict) else set()
    itq = qm.get("intent_to_queue") if isinstance(qm.get("intent_to_queue"), dict) else {}
    queue_tiers = {}
    if isinstance(qm.get("queues"), list):
        for q in qm["queues"]:
            if isinstance(q, dict) and isinstance(q.get("id"), str):
                queue_tiers[q["id"]] = q.get("risk_tier")

    seen_ids = set()
    all_tags = set()
    expected_codes_seen = set()
    evaluated = 0

    for idx, case in enumerate(cases):
        if not isinstance(case, dict):
            errors.append(f"case[{idx}]: must be an object")
            continue
        cid = case.get("id")
        label = f"case[{idx}]" + (f" ({cid})" if isinstance(cid, str) and cid else "")
        if not isinstance(cid, str) or not cid:
            errors.append(f"{label}: id must be a non-empty string")
        elif cid in seen_ids:
            errors.append(f"{label}: duplicate case id {cid!r}")
        else:
            seen_ids.add(cid)

        tags = case.get("tags", [])
        if tags is None:
            tags = []
        if not isinstance(tags, list):
            errors.append(f"{label}: tags must be a list")
        else:
            for tag in tags:
                if isinstance(tag, str):
                    all_tags.add(tag)

        top1 = case.get("top1")
        top2 = case.get("top2")
        if top1 not in labels:
            errors.append(f"{label}: top1 {top1!r} is not an exact label_map label")
        if top2 not in labels:
            errors.append(f"{label}: top2 {top2!r} is not an exact label_map label")

        p1 = case.get("p1")
        p2 = case.get("p2")
        numeric_ok = True
        for name, val in (("p1", p1), ("p2", p2)):
            if not _is_number(val) or not (0.0 <= float(val) <= 1.0):
                errors.append(f"{label}: {name} must be a number in [0,1], got {val!r}")
                numeric_ok = False
        if numeric_ok and p1 < p2:
            errors.append(f"{label}: p1 ({p1}) must be >= p2 ({p2})")

        entropy_norm = case.get("entropy_norm")
        if not _is_number(entropy_norm) or not (0.0 <= float(entropy_norm) <= 1.0):
            errors.append(
                f"{label}: entropy_norm must be a number in [0,1], got {entropy_norm!r}"
            )
        energy_score = case.get("energy_score")
        if not _is_number(energy_score) or not math.isfinite(float(energy_score)):
            errors.append(f"{label}: energy_score must be a finite number, got {energy_score!r}")

        expected = case.get("expected")
        exp_action = None
        exp_codes = None
        if not isinstance(expected, dict):
            errors.append(f"{label}: expected must be an object")
        else:
            exp_action = expected.get("action")
            exp_codes = expected.get("reason_codes")
            if exp_action not in ACTIONS:
                errors.append(f"{label}: expected.action {exp_action!r} not in {sorted(ACTIONS)}")
            if not isinstance(exp_codes, list) or not exp_codes:
                errors.append(f"{label}: expected.reason_codes must be a non-empty list")
            else:
                bad_codes = [c for c in exp_codes if c not in REASON_CODES]
                if bad_codes:
                    errors.append(f"{label}: expected.reason_codes has invalid codes {bad_codes}")
                if isinstance(exp_action, str):
                    prefix = {
                        "AUTO_ROUTE": "AUTO_ROUTE_",
                        "AGENT_ASSIST": "AGENT_ASSIST_",
                        "HUMAN_ESCALATE": "HUMAN_ESCALATE_",
                    }.get(exp_action)
                    if prefix:
                        wrong = [
                            c for c in exp_codes
                            if not (isinstance(c, str) and c.startswith(prefix))
                        ]
                        if wrong:
                            errors.append(
                                f"{label}: reason codes {wrong} incompatible with action {exp_action}"
                            )
                for code in exp_codes:
                    if isinstance(code, str):
                        expected_codes_seen.add(code)

        override = case.get("policy_override")
        if override is not None and not isinstance(override, dict):
            errors.append(f"{label}: policy_override must be an object when present")
            override = None

        basic_ok = (
            isinstance(top1, str)
            and isinstance(top2, str)
            and top1 in labels
            and top2 in labels
            and numeric_ok
            and _is_number(entropy_norm)
            and _is_number(energy_score)
            and isinstance(exp_action, str)
            and isinstance(exp_codes, list)
            and bool(exp_codes)
        )
        if basic_ok:
            try:
                merged = _merge_policy(base_policy, override)
                cmp_action, cmp_codes = evaluate_case(case, merged, queue_tiers, itq)
                evaluated += 1
                if cmp_action != exp_action or cmp_codes != exp_codes:
                    errors.append(
                        f"{label}: expected action={exp_action!r} reason_codes={exp_codes!r}, "
                        f"computed action={cmp_action!r} reason_codes={cmp_codes!r}"
                    )
            except Exception as exc:  # missing policy keys etc.
                errors.append(f"{label}: evaluator error: {type(exc).__name__}: {exc}")

    valid_expected_codes = expected_codes_seen & set(REASON_CODES)
    missing_codes = sorted(set(REASON_CODES) - valid_expected_codes)
    if missing_codes:
        errors.append(
            f"precedence cases do not cover all 9 ReasonCode values; missing: {missing_codes}"
        )
    missing_tags = sorted(REQUIRED_PRECEDENCE_TAGS - all_tags)
    if missing_tags:
        errors.append(f"precedence cases missing required tags: {missing_tags}")

    detail = (
        f"{len(cases)} cases evaluated ({evaluated} parity checks), "
        f"{len(valid_expected_codes)}/9 reason codes, "
        f"{len(all_tags & REQUIRED_PRECEDENCE_TAGS)}/{len(REQUIRED_PRECEDENCE_TAGS)} tags"
    )
    return errors, detail
