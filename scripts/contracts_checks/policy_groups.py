"""Routing policy group checks for contracts v1.2.0 (stdlib only)."""
from __future__ import annotations

import json
import re

from .common import _is_number, get_json

def group_splits(ctx):
    errors: list[str] = []
    ok, sp, err = get_json(ctx, "contracts/splits.json")
    note = (
        "note: splits.json tracks the deterministic recipe and expected SHA-256 hashes; "
        "the complete ID manifest is regenerated at artifacts/splits.json (gitignored) "
        "(expected hashes filled by ML data audit issue #2; placeholders allowed while status=pending_data_audit)"
    )
    print(f"[note] {note[len('note: '):]}")
    if not ok:
        return [f"cannot check splits: {err}"], ""
    if not isinstance(sp, dict):
        return ["contracts/splits.json root must be an object"], ""

    def check(cond, msg):
        if not cond:
            errors.append(msg)

    # splits.json stays pinned at 1.1.0 so ADR-0018 split_manifest_sha256 remains verifiable.
    check(sp.get("contract_version") == "1.1.0", f"contract_version must be '1.1.0', got {sp.get('contract_version')!r}")
    check(sp.get("seed") == 42 and not isinstance(sp.get("seed"), bool), f"seed must be 42, got {sp.get('seed')!r}")

    protocol = sp.get("protocol") if isinstance(sp.get("protocol"), dict) else None
    split_obj = sp.get("split") if isinstance(sp.get("split"), dict) else None

    method_texts = []
    for d in (protocol, split_obj, sp):
        if isinstance(d, dict):
            for key in ("method", "strategy", "protocol", "name", "description", "type", "split_method"):
                val = d.get(key)
                if isinstance(val, str):
                    method_texts.append(val)
            if d in (protocol, split_obj):
                try:
                    method_texts.append(json.dumps(d, ensure_ascii=False))
                except (TypeError, ValueError) as exc:
                    errors.append(f"splits protocol serialization error ({type(exc).__name__}: {exc})")
    if not any("stratified" in t.lower() for t in method_texts):
        errors.append("splits protocol/method must mention 'stratified'")

    fraction_candidates: list[tuple[str, str, float]] = []

    def collect_fractions(d, path):
        if not isinstance(d, dict):
            return
        for k, v in d.items():
            kl = str(k).lower()
            if isinstance(v, dict) and kl in (
                "fractions", "ratios", "proportions", "split_fractions", "split_ratios"
            ):
                for kk, vv in v.items():
                    if _is_number(vv):
                        fraction_candidates.append((f"{path}.{k}.{kk}", str(kk).lower(), float(vv)))
            elif _is_number(v) and any(
                w in kl for w in ("fraction", "ratio", "proportion", "share", "pct", "percent")
            ):
                fraction_candidates.append((f"{path}.{k}", kl, float(v)))

    collect_fractions(protocol, "protocol")
    collect_fractions(split_obj, "split")
    collect_fractions(sp, "splits")
    train_vals = [v for _, k, v in fraction_candidates if "train" in k and "val" not in k and "test" not in k]
    val_vals = [v for _, k, v in fraction_candidates if "val" in k and "test" not in k]
    if not train_vals:
        errors.append("could not find train fraction (~0.9) in splits protocol")
    elif not any(abs(v - 0.9) <= 1e-9 for v in train_vals):
        errors.append(f"train fraction must be 0.9, found {train_vals}")
    if not val_vals:
        errors.append("could not find val fraction (~0.1) in splits protocol")
    elif not any(abs(v - 0.1) <= 1e-9 for v in val_vals):
        errors.append(f"val fraction must be 0.1, found {val_vals}")

    roles = None
    holders = [("splits", sp), ("protocol", protocol), ("split", split_obj)]
    for holder_name, holder in holders:
        if not isinstance(holder, dict):
            continue
        for key in ("roles", "splits", "split_roles"):
            cand = holder.get(key)
            if isinstance(cand, dict) and all(r in cand for r in ("val", "train_fit", "test")):
                roles = cand
                break
        if roles is not None:
            break
    if roles is None:
        errors.append("roles must include val, train_fit, and test")
    else:
        test_role = roles.get("test")
        forbidden_texts: list[str] = []
        forbidden_found = False
        if isinstance(test_role, dict):
            for k, v in test_role.items():
                kl = str(k).lower()
                if any(
                    w in kl for w in (
                        "forbid", "disallow", "prohibit", "not_allowed",
                        "never", "excluded", "denied", "blocked",
                    )
                ):
                    forbidden_found = True
                    if isinstance(v, str):
                        forbidden_texts.append(v)
                    elif isinstance(v, list):
                        forbidden_texts.extend(str(x) for x in v)
                    elif isinstance(v, dict):
                        forbidden_texts.extend(str(x) for x in v.keys())
                        forbidden_texts.extend(str(x) for x in v.values() if isinstance(x, str))
        if not forbidden_found or not forbidden_texts:
            errors.append("test role must declare forbidden uses (e.g. forbidden_uses list)")
        else:
            ftext = " | ".join(forbidden_texts).lower()
            required_groups = [
                ("training", ("train", "fit")),
                ("early stopping", ("early", "stopping", "patience")),
                ("model/soup selection", ("model_select", "model select", "soup", "selection", "checkpoint")),
                ("calibration", ("calibrat",)),
                ("threshold/OOS threshold", ("threshold", "oos")),
                ("augmentation", ("augment",)),
                ("preset selection", ("preset",)),
            ]
            missing = [
                label for label, kws in required_groups
                if not any(kw in ftext for kw in kws)
            ]
            if missing:
                errors.append(f"test role forbidden uses missing required categories: {missing}")

    folds = sp.get("folds")
    if folds is None and isinstance(protocol, dict):
        folds = protocol.get("folds")
    if folds is None and isinstance(sp.get("cv"), dict):
        folds = sp.get("cv")
    if isinstance(folds, dict):
        n_folds = folds.get("n_folds", folds.get("k", folds.get("num_folds")))
        check(
            n_folds == 5 and not isinstance(n_folds, bool),
            f"folds.n_folds must be 5, got {n_folds!r}",
        )
        fmethod = folds.get("method", folds.get("strategy", folds.get("type")))
        method_ok = (
            isinstance(fmethod, str)
            and "stratified" in fmethod.lower()
            and "fold" in fmethod.lower()
        )
        if not method_ok:
            errors.append(f"folds.method must be StratifiedKFold, got {fmethod!r}")
        fseed = folds.get("seed", folds.get("random_state"))
        if not (fseed == 42 and not isinstance(fseed, bool)):
            errors.append(f"folds.seed must be 42, got {fseed!r}")
    elif isinstance(folds, list):
        check(len(folds) == 5, f"folds must have 5 entries, got {len(folds)}")
        fseed_vals = []
        fmethod_texts = []
        for f in folds:
            if isinstance(f, dict):
                fseed_vals.append(f.get("seed", f.get("random_state")))
                fm = f.get("method", f.get("strategy"))
                if isinstance(fm, str):
                    fmethod_texts.append(fm)
        if isinstance(protocol, dict):
            fseed_vals.append(protocol.get("seed"))
            fm = protocol.get("folds_method", protocol.get("method"))
            if isinstance(fm, str):
                fmethod_texts.append(fm)
        fseed_vals.append(sp.get("seed"))
        if not any(v == 42 and not isinstance(v, bool) for v in fseed_vals):
            errors.append("folds seed must be 42")
        if not any("stratified" in t.lower() and "fold" in t.lower() for t in fmethod_texts):
            errors.append("folds method must be StratifiedKFold")
    else:
        errors.append("folds configuration is missing (expected n_folds=5, method=StratifiedKFold, seed=42)")

    status = sp.get("status")
    normalized_status = status.strip().lower() if isinstance(status, str) else None
    if normalized_status not in ("pending_data_audit", "complete"):
        errors.append(f"status must be 'pending_data_audit' or 'complete', got {status!r}")
    elif normalized_status == "complete":
        hash_fields: list[tuple[str, object]] = []

        def collect_hashes(node, path):
            if isinstance(node, dict):
                for k, v in node.items():
                    kl = str(k).lower()
                    if kl.endswith("_sha256") or kl in ("hash", "sha256"):
                        hash_fields.append((f"{path}.{k}", v))
                    if isinstance(v, (dict, list)):
                        collect_hashes(v, f"{path}.{k}")
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    if isinstance(v, (dict, list)):
                        collect_hashes(v, f"{path}[{i}]")

        collect_hashes(sp, "splits")
        if not hash_fields:
            errors.append(
                "status is complete but no split expected SHA-256 hash fields were found"
            )
        else:
            bad_fields = [
                p for p, v in hash_fields
                if not isinstance(v, str) or re.fullmatch(r"[0-9a-f]{64}", v) is None
            ]
            if bad_fields:
                errors.append(
                    f"status is complete but split expected hashes are null/empty/invalid: {bad_fields[:10]}"
                )
        delivery = sp.get("delivery")
        if not isinstance(delivery, dict):
            errors.append("status is complete but delivery metadata is missing")
        elif delivery.get("mode") != "deterministic_regeneration":
            errors.append(
                "status is complete but delivery.mode must be 'deterministic_regeneration'"
            )

    detail = f"seed=42, stratified 0.9/0.1, 5 folds StratifiedKFold, status={status}"
    return errors, detail


def group_routing_policy(ctx):
    errors: list[str] = []

    def check(cond, msg):
        if not cond:
            errors.append(msg)

    ok, rp, err = get_json(ctx, "contracts/routing_policy.json")
    if not ok:
        return [f"cannot check routing policy: {err}"], ""
    if not isinstance(rp, dict):
        return ["contracts/routing_policy.json root must be an object"], ""

    check(rp.get("contract_version") == "1.2.0", f"contract_version must be '1.2.0', got {rp.get('contract_version')!r}")

    cm = rp.get("cost_matrix")
    if not isinstance(cm, dict):
        errors.append("cost_matrix must be an object")
        cm = {}
    war = cm.get("wrong_auto_route")
    if not isinstance(war, dict):
        errors.append("cost_matrix.wrong_auto_route must be an object")
    else:
        for tier, expected in (("HIGH", 10.0), ("MEDIUM", 3.0), ("LOW", 1.0)):
            val = war.get(tier)
            if not _is_number(val) or float(val) != expected:
                errors.append(f"cost_matrix.wrong_auto_route.{tier} must be {expected}, got {val!r}")
    for key, expected in (
        ("missed_oos_auto_route", 8.0),
        ("unnecessary_agent_assist", 0.5),
        ("unnecessary_human_escalate", 1.0),
    ):
        val = cm.get(key)
        if not _is_number(val) or float(val) != expected:
            errors.append(f"cost_matrix.{key} must be {expected}, got {val!r}")

    tiers = rp.get("tier_thresholds")
    if not isinstance(tiers, dict):
        errors.append("tier_thresholds must be an object")
        tiers = {}
    for tier in ("HIGH", "MEDIUM", "LOW"):
        if tier not in tiers:
            errors.append(f"tier_thresholds missing tier {tier}")
    for tier, cfg in tiers.items():
        if not isinstance(cfg, dict):
            errors.append(f"tier_thresholds.{tier} must be an object")
            continue
        vals = {}
        for field in ("auto_min_p1", "auto_min_margin", "auto_max_entropy", "assist_min_p1"):
            v = cfg.get(field)
            if not _is_number(v) or not (0.0 <= float(v) <= 1.0):
                errors.append(
                    f"tier_thresholds.{tier}.{field} must be a number in [0,1], got {v!r}"
                )
            else:
                vals[field] = float(v)
        if "assist_min_p1" in vals and "auto_min_p1" in vals:
            if vals["assist_min_p1"] > vals["auto_min_p1"]:
                errors.append(
                    f"tier_thresholds.{tier}: assist_min_p1 ({vals['assist_min_p1']}) "
                    f"> auto_min_p1 ({vals['auto_min_p1']})"
                )

    check(
        rp.get("cost_tier_source") == "true_queue",
        f"cost_tier_source must be 'true_queue', got {rp.get('cost_tier_source')!r}",
    )
    check(
        rp.get("threshold_tier_source") == "predicted_top1_queue",
        f"threshold_tier_source must be 'predicted_top1_queue', got {rp.get('threshold_tier_source')!r}",
    )

    og = rp.get("oos_guardrail")
    if not isinstance(og, dict):
        errors.append("oos_guardrail must be an object")
    else:
        for key in ("energy_threshold", "threshold_quantile"):
            if key not in og or og.get(key) is None:
                errors.append(f"oos_guardrail.{key} must be present (non-null)")
        et = og.get("energy_threshold")
        if et is not None and not _is_number(et):
            errors.append(f"oos_guardrail.energy_threshold must be numeric, got {et!r}")
        tq = og.get("threshold_quantile")
        if _is_number(tq) and not (0.0 < float(tq) < 1.0):
            errors.append(f"oos_guardrail.threshold_quantile must be in (0,1), got {tq!r}")

    cal = rp.get("calibration")
    if not isinstance(cal, dict):
        errors.append("calibration must be an object")
    else:
        check(
            cal.get("fit_split") == "train_fit",
            f"calibration.fit_split must be 'train_fit', got {cal.get('fit_split')!r}",
        )

    rmetrics = rp.get("reported_oof_metrics_per_tier")
    if not isinstance(rmetrics, dict):
        errors.append("reported_oof_metrics_per_tier must be an object")
    else:
        for tier in ("HIGH", "MEDIUM", "LOW"):
            if tier not in rmetrics:
                errors.append(f"reported_oof_metrics_per_tier missing tier {tier}")
                continue
            tm = rmetrics[tier]
            if not isinstance(tm, dict):
                errors.append(f"reported_oof_metrics_per_tier.{tier} must be an object")
                continue
            for key in ("precision", "coverage", "expected_cost"):
                if key not in tm:
                    errors.append(f"reported_oof_metrics_per_tier.{tier} missing key {key}")

    return errors, "cost matrix defaults, 3 tier thresholds, sources, oos guardrail, calibration fit_split"
