"""Static scan ensuring backend/app/ never imports modal, torch, or transformers."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_ROOTS = frozenset({"modal", "torch", "transformers"})
APP_DIR = Path(__file__).resolve().parents[1] / "app"


def _find_forbidden_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_ROOTS:
                    violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in FORBIDDEN_ROOTS:
                violations.append(f"{py_file.name}:{node.lineno}: from {node.module} import ...")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "__import__" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if arg0.value.split(".", 1)[0] in FORBIDDEN_ROOTS:
                        violations.append(f"{py_file.name}:{node.lineno}: __import__({arg0.value!r})")
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and node.args
            ):
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if arg0.value.split(".", 1)[0] in FORBIDDEN_ROOTS:
                        violations.append(
                            f"{py_file.name}:{node.lineno}: import_module({arg0.value!r})"
                        )
    return violations


def test_backend_app_has_no_forbidden_imports() -> None:
    py_files = sorted(APP_DIR.rglob("*.py"))
    assert py_files, f"No Python files found in {APP_DIR}"
    violations: list[str] = []
    for py_file in py_files:
        violations.extend(_find_forbidden_imports(py_file))
    assert violations == [], f"Forbidden imports detected in backend/app/: {violations}"


def test_prod_requirements_exclude_forbidden_packages() -> None:
    req_path = Path(__file__).resolve().parents[1] / "requirements.prod.txt"
    packages = []
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pkg = line.split("==", 1)[0].split("[", 1)[0].strip().lower()
        packages.append(pkg)
    forbidden = [pkg for pkg in packages if pkg in FORBIDDEN_ROOTS]
    assert forbidden == [], f"Forbidden packages in requirements.prod.txt: {forbidden}"
