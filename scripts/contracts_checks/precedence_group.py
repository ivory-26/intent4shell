"""Precedence fixture checks for contracts v1.2.0 (stdlib only)."""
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
        if tier1 == "HIGH" or tier2 == "HIGH":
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


TIER_FIELDS = ("auto_min_p1", "auto_min_margin", "auto_max_entropy", "assist_min_p1")
POLICY_TIERS = ("HIGH", "MEDIUM", "LOW")


def _validate_policy_section(name: str, section, label: str, errors: list[str]):
    if not isinstance(section, dict):
        errors.append(f"{label}: {name} must be an object")
        return
    if name == "tier_thresholds":
        if set(section) != set(POLICY_TIERS):
            errors.append(
                f"{label}: {name} must contain exactly tiers {list(POLICY_TIERS)}, "
                f"got {sorted(section)}"
            )
        for tier in POLICY_TIERS:
            cfg = section.get(tier)
            if not isinstance(cfg, dict):
                errors.append(f"{label}: {name}.{tier} must be an object")
                continue
            if set(cfg) != set(TIER_FIELDS):
                errors.append(
                    f"{label}: {name}.{tier} must have fields {list(TIER_FIELDS)}, "
                    f"got {sorted(cfg)}"
                )
            vals = {}
            for field in TIER_FIELDS:
                val = cfg.get(field)
                if not _is_number(val) or not (0.0 <= float(val) <= 1.0):
                    errors.append(
                        f"{label}: {name}.{tier}.{field} must be a number in [0,1], got {val!r}"
                    )
                else:
                    vals[field] = float(val)
            if vals.get("assist_min_p1", 0.0) > vals.get("auto_min_p1", 1.0):
                errors.append(
                    f"{label}: {name}.{tier} assist_min_p1 must be <= auto_min_p1"
                )
    elif name == "cross_queue_check":
        required = ("enabled", "max_margin_for_dual_intent_flag", "escalate_if_either_queue_high_risk")
        if set(section) != set(required):
            errors.append(
                f"{label}: {name} must have fields {list(required)}, got {sorted(section)}"
            )
        if not isinstance(section.get("enabled"), bool):
            errors.append(f"{label}: {name}.enabled must be a boolean")
        margin = section.get("max_margin_for_dual_intent_flag")
        if not _is_number(margin) or not (0.0 <= float(margin) <= 1.0):
            errors.append(
                f"{label}: {name}.max_margin_for_dual_intent_flag must be a number in [0,1], "
                f"got {margin!r}"
            )
        if not isinstance(section.get("escalate_if_either_queue_high_risk"), bool):
            errors.append(f"{label}: {name}.escalate_if_either_queue_high_risk must be a boolean")
    elif name == "oos_guardrail":
        required = ("enabled", "energy_threshold")
        if set(section) != set(required):
            errors.append(
                f"{label}: {name} must have fields {list(required)}, got {sorted(section)}"
            )
        if not isinstance(section.get("enabled"), bool):
            errors.append(f"{label}: {name}.enabled must be a boolean")
        energy = section.get("energy_threshold")
        if not _is_number(energy) or not math.isfinite(float(energy)):
            errors.append(f"{label}: {name}.energy_threshold must be a finite number, got {energy!r}")


def group_precedence(ctx):
    errors: list[str] = []
    ok, data, err = get_json(ctx, "contracts/mocks/precedence_cases.json")
    if not ok:
        return [f"cannot check precedence cases: {err}"], ""
    ok_q, qm, qerr = get_json(ctx, "contracts/queue_map.json")
    if not ok_q:
        errors.append(f"cannot evaluate precedence cases: {qerr}")
    ok_l, lm, lerr = get_json(ctx, "contracts/label_map.json")
    if not ok_l:
        errors.append(f"cannot evaluate precedence cases: {lerr}")
    if not (ok_q and ok_l):
        return errors, ""
    if not isinstance(data, dict):
        return errors + ["contracts/mocks/precedence_cases.json root must be an object"], ""
    if data.get("contract_version") != "1.2.0":
        errors.append(
            f"precedence contract_version must be '1.2.0', got {data.get('contract_version')!r}"
        )
    cases = data.get("cases")
    if not isinstance(cases, list):
        errors.append("precedence cases must be a list")
        cases = []
    if len(cases) < 25:
        errors.append(f"precedence cases must have at least 25 entries, got {len(cases)}")
    base_policy = data.get("policy")
    if not isinstance(base_policy, dict):
        return errors + ["precedence fixture policy must be an object"], ""
    policy_sections = ("tier_thresholds", "cross_queue_check", "oos_guardrail")
    extra_sections = sorted(set(base_policy) - set(policy_sections))
    if extra_sections:
        errors.append(f"precedence fixture policy has unknown sections: {extra_sections}")
    bad_sections = [s for s in policy_sections if not isinstance(base_policy.get(s), dict)]
    if bad_sections:
        errors.append(f"precedence fixture policy missing object sections: {bad_sections}")
        return errors, ""
    for section_name in policy_sections:
        _validate_policy_section(section_name, base_policy.get(section_name), "precedence fixture policy", errors)

    ok_p, routing_policy, perr = get_json(ctx, "contracts/routing_policy.json")
    if not ok_p:
        errors.append(f"cannot cross-check precedence policy: {perr}")
    elif isinstance(routing_policy, dict):
        for section_name in ("tier_thresholds", "cross_queue_check"):
            if not _json_equals(base_policy.get(section_name), routing_policy.get(section_name)):
                errors.append(
                    f"precedence fixture policy.{section_name} drifts from "
                    "contracts/routing_policy.json"
                )
        oos_fixture = base_policy.get("oos_guardrail")
        oos_policy = routing_policy.get("oos_guardrail")
        if isinstance(oos_fixture, dict):
            if not isinstance(oos_policy, dict):
                errors.append(
                    "contracts/routing_policy.json missing object oos_guardrail "
                    "for precedence cross-check"
                )
            else:
                drift = sorted(
                    key for key, value in oos_fixture.items()
                    if key not in oos_policy or not _json_equals(value, oos_policy[key])
                )
                if drift:
                    errors.append(
                        "precedence fixture policy.oos_guardrail fields drift from "
                        f"contracts/routing_policy.json: {drift}"
                    )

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
        elif isinstance(override, dict):
            unknown = sorted(set(override) - set(policy_sections))
            if unknown:
                errors.append(
                    f"{label}: policy_override has unknown policy sections {unknown}"
                )
            non_objects = sorted(
                key for key, value in override.items() if not isinstance(value, dict)
            )
            if non_objects:
                errors.append(
                    f"{label}: policy_override sections must be objects: {non_objects}"
                )
            for section_name, section in override.items():
                if section_name in policy_sections:
                    _validate_policy_section(
                        section_name, section, f"{label} policy_override", errors
                    )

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
