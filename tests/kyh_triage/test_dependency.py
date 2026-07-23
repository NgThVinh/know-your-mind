import ast
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parents[2] / "kyh_triage"
# apps → kernels → core (CLAUDE.md invariant 2)
_ALLOWED_LOCAL = {"kym", "kyh_triage", "kym_kernels"}


def _imported_roots() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for py in sorted(_PKG.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.extend((py.name, alias.name.split(".")[0]) for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.append((py.name, node.module.split(".")[0]))
    return found


def test_kyh_triage_imports_only_kym_and_stdlib() -> None:
    stdlib = sys.stdlib_module_names
    disallowed = [
        f"{fname}: {root}"
        for fname, root in _imported_roots()
        if root not in _ALLOWED_LOCAL and root not in stdlib
    ]
    assert not disallowed, f"kyh_triage may import only kym/stdlib; found: {disallowed}"
