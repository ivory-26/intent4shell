"""Canonical naming checks for contracts v1.1.0 (stdlib only)."""
from __future__ import annotations

from .common import *  # noqa: F401,F403

def _scan_contracts_forbidden():
    errors: list[str] = []
    if not CONTRACTS.is_dir():
        return ["missing contracts directory"]
    patterns = [
        ("retired ambiguous naming", re.compile(r"option\s+b\b", re.IGNORECASE), None),
        ("standin.yaml", None, "standin.yaml"),
        ("organizer.yaml", None, "organizer.yaml"),
        ("baseline_mock/", None, "baseline_mock/"),
        ("stand-in checkpoint", None, "stand-in checkpoint"),
    ]
    for path in sorted(CONTRACTS.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        except OSError as exc:
            errors.append(f"cannot read {rel}: {exc}")
            continue
        seen_hits = set()
        for lineno, line in enumerate(text.splitlines(), 1):
            low = line.lower()
            for display, rx, needle in patterns:
                hit = rx.search(line) if rx is not None else (needle in low)
                if hit and (display, lineno) not in seen_hits:
                    seen_hits.add((display, lineno))
                    errors.append(f"forbidden phrase {display!r} in {rel}:{lineno}")
    return errors


def group_naming(ctx):
    errors = _scan_contracts_forbidden()

    doc = ctx.get("openapi_doc")
    if isinstance(doc, dict):
        components = doc.get("components")
        schemas = components.get("schemas") if isinstance(components, dict) else {}
        if not isinstance(schemas, dict):
            schemas = {}
        rr = _resolve(doc, schemas.get("RouteResponse")) if "RouteResponse" in schemas else None
        rr_props = rr.get("properties") if isinstance(rr, dict) and isinstance(rr.get("properties"), dict) else {}
        for field in ("predicted_intent", "confidence", "review_recommendation", "needs_review"):
            if field not in rr_props:
                errors.append(f"canonical: openapi RouteResponse.properties missing {field}")
        allow = doc.get("x-report-allowlist")
        if isinstance(allow, dict):
            allow_names = set(allow.keys())
        elif isinstance(allow, list):
            allow_names = set(allow)
        else:
            allow_names = set()
        if "k6_summary" not in allow_names:
            errors.append("canonical: x-report-allowlist missing k6_summary")
    else:
        errors.append("canonical: openapi document unavailable for canonical string checks")

    ok, rp, err = get_json(ctx, "contracts/routing_policy.json")
    if ok and isinstance(rp, dict):
        cm = rp.get("cost_matrix")
        war = cm.get("wrong_auto_route") if isinstance(cm, dict) else None
        if not isinstance(war, dict) or not {"HIGH", "MEDIUM", "LOW"} <= set(war):
            errors.append("canonical: routing_policy.json cost_matrix missing HIGH/MEDIUM/LOW cost tiers")
    else:
        errors.append(f"canonical: routing policy unavailable ({err})")

    readme_required = [
        "NL-DW", "CM-TO", "k6_summary", "active_model.json",
        "routing_policy.tuned.json", "routing_policy.baseline.json",
        "predicted_intent", "confidence", "review_recommendation", "needs_review",
        "Vanilla fine-tune (Rung 0, raw softmax)", "INFERENCE_STUB=true",
    ]
    readme_path = CONTRACTS / "README.md"
    if not readme_path.is_file():
        errors.append("missing file: contracts/README.md")
    else:
        try:
            readme_text = readme_path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"cannot read contracts/README.md: {exc}")
            readme_text = ""
        missing_readme = [s for s in readme_required if s not in readme_text]
        if missing_readme:
            errors.append(f"contracts/README.md missing required canonical strings: {missing_readme}")

    changelog_path = CONTRACTS / "CHANGELOG.md"
    if not changelog_path.is_file():
        errors.append("missing file: contracts/CHANGELOG.md")
    else:
        try:
            changelog_text = changelog_path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"cannot read contracts/CHANGELOG.md: {exc}")
            changelog_text = ""
        if "1.1.0" not in changelog_text:
            errors.append("contracts/CHANGELOG.md missing version 1.1.0")

    detail = "no forbidden phrases in contracts/, canonical strings present"
    return errors, detail
