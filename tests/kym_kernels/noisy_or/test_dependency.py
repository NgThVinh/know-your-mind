import ast
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parents[3] / "kym_kernels" / "noisy_or"
_ALLOWED_LOCAL_PREFIXES = ("kym.kernel.base", "kym.model", "kym.storage")


def _imported_modules() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for py in sorted(_PKG.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.append((py.name, node.module))
            elif isinstance(node, ast.Import):
                found.extend((py.name, alias.name) for alias in node.names)
    return found


def test_noisy_or_imports_only_the_allowed_kym_submodules_and_stdlib() -> None:
    stdlib = sys.stdlib_module_names
    disallowed = [
        f"{fname}: {module}"
        for fname, module in _imported_modules()
        if not (
            module.split(".")[0] in stdlib
            or module.startswith("kym_kernels.noisy_or")
            or any(module == p or module.startswith(p + ".") for p in _ALLOWED_LOCAL_PREFIXES)
        )
    ]
    assert not disallowed, (
        f"kym_kernels/noisy_or may import only kym.kernel.base/kym.model/kym.storage "
        f"and stdlib; found: {disallowed}"
    )
