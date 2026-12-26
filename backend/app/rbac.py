"""Explicit, deny-by-default RBAC role and permission model (Issue #57).

Role x Permission Matrix:
    - ``admin``:  route:invoke, feedback:write (any request_id), feedback:read,
                  policy:read, policy:write, report:read, metrics:read, client:manage
    - ``member``: route:invoke, feedback:write (own request_id only), feedback:read,
                  policy:read, report:read
    - ``viewer``: feedback:read, policy:read, report:read, metrics:read

Unknown or legacy roles receive an empty permission set (default deny).
"""

from __future__ import annotations

from typing import Final

VALID_ROLES: Final[frozenset[str]] = frozenset({"admin", "member", "viewer"})

ROLE_PERMISSIONS: Final[dict[str, frozenset[str]]] = {
    "admin": frozenset(
        {
            "route:invoke",
            "feedback:write",
            "feedback:write:any",
            "feedback:read",
            "policy:read",
            "policy:write",
            "report:read",
            "metrics:read",
            "client:manage",
        }
    ),
    "member": frozenset(
        {
            "route:invoke",
            "feedback:write",
            "feedback:read",
            "policy:read",
            "report:read",
        }
    ),
    "viewer": frozenset(
        {
            "feedback:read",
            "policy:read",
            "report:read",
            "metrics:read",
        }
    ),
}

_EXACT_ROUTE_PERMISSIONS: Final[dict[tuple[str, str], str]] = {
    ("POST", "/v1/route"): "route:invoke",
    ("POST", "/v1/compare"): "route:invoke",
    ("POST", "/v1/route/batch"): "route:invoke",
    ("POST", "/v1/feedback"): "feedback:write",
    ("GET", "/v1/feedback/stats"): "feedback:read",
    ("GET", "/v1/policy"): "policy:read",
    ("PUT", "/v1/policy"): "policy:write",
    ("DELETE", "/v1/policy"): "policy:write",
    ("GET", "/metrics"): "metrics:read",
}


def permissions_for_role(role: str | None) -> frozenset[str]:
    """Return the permission set for ``role`` (empty set for unknown roles)."""
    if not role:
        return frozenset()
    return ROLE_PERMISSIONS.get(role, frozenset())


def has_permission(role: str | None, permission: str | None) -> bool:
    """Default-deny permission check."""
    if not permission:
        return False
    return permission in permissions_for_role(role)


def normalize_metric_role(role: str | None) -> str:
    """Collapse unknown role strings to ``'unknown'`` to keep Prometheus labels bounded."""
    if role in VALID_ROLES:
        return str(role)
    return "unknown"


def resolve_route_permission(method: str, path: str) -> tuple[str | None, str]:
    """Return ``(required_permission, bounded_route_label)`` for a protected request.

    Unmapped routes return ``(None, 'unmatched')`` so callers deny by default.
    """
    upper_method = method.upper()
    norm_path = path.rstrip("/") or "/"
    key = (upper_method, norm_path)
    if key in _EXACT_ROUTE_PERMISSIONS:
        return _EXACT_ROUTE_PERMISSIONS[key], norm_path
    if upper_method == "GET" and norm_path.startswith("/v1/reports/"):
        return "report:read", "/v1/reports/{name}"
    return None, "unmatched"
