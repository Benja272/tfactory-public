"""AST import guard for the pure carry core and the HAC module.

Allowed imports: dataclasses, enum, typing, math, numpy, pandas, plus ``src.carry.*`` for carry modules.
Relative imports are rejected. This also enforces no scipy, no I/O modules, no ``src.core.validation`` and
no ``src.core.cache`` inside the pure core.
"""

import ast
from pathlib import Path
from typing import List

import pytest

ROOT = Path(__file__).resolve().parents[2]
CARRY_DIR = ROOT / "src" / "carry"
HAC_FILE = ROOT / "src" / "simulation" / "hac_inference.py"
STDLIB_AND_NUMERIC = {"dataclasses", "enum", "typing", "math", "numpy", "pandas"}


def _carry_files() -> List[Path]:
    return sorted(CARRY_DIR.glob("*.py"))


def _imported_modules(path: Path) -> List[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: relative import is not allowed"
            assert node.module is not None
            modules.append(node.module)
    return modules


def _is_allowed(module: str, allow_carry: bool) -> bool:
    root = module.split(".")[0]
    if root in STDLIB_AND_NUMERIC:
        return True
    return allow_carry and (module == "src.carry" or module.startswith("src.carry."))


def test_carry_package_exists_with_errors_module():
    assert (CARRY_DIR / "__init__.py").is_file()
    assert (CARRY_DIR / "errors.py").is_file()


def test_carry_init_is_docstring_only():
    tree = ast.parse((CARRY_DIR / "__init__.py").read_text(encoding="utf-8"))
    assert len(tree.body) == 1
    assert isinstance(tree.body[0], ast.Expr)


@pytest.mark.parametrize("path", _carry_files(), ids=lambda p: p.name)
def test_carry_module_imports_are_pure(path):
    for module in _imported_modules(path):
        assert _is_allowed(module, allow_carry=True), f"{path.name} imports forbidden module {module}"


def test_hac_module_imports_are_pure():
    assert HAC_FILE.is_file()
    for module in _imported_modules(HAC_FILE):
        assert _is_allowed(module, allow_carry=False), f"hac_inference imports forbidden module {module}"
