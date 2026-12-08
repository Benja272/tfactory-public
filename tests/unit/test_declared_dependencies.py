"""Guard: every top-level third-party import in src/ and strategies/ is declared.

CI installs ``requirements.txt`` and nothing else, so an import that only resolves in a
developer venv (e.g. ``vectorbt``) breaks test collection there.
"""

import ast
import re
import sys
from pathlib import Path
from typing import Iterator, List, Set

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCANNED_DIRS = ("src", "strategies")
FIRST_PARTY = {"src", "strategies", "tests", "cache", "examples"}

# Distribution name (normalised) -> import name, where they differ.
DISTRIBUTION_TO_IMPORT = {
    "scikit_learn": "sklearn",
    "scikit_optimize": "skopt",
    "pyyaml": "yaml",
    "python_dateutil": "dateutil",
    "pillow": "PIL",
    "beautifulsoup4": "bs4",
    "pyviz_comms": "pyviz_comms",
    "uc_micro_py": "uc_micro",
    "websocket_client": "websocket",
    "pytest_cov": "pytest_cov",
    "pytest_xdist": "xdist",
    "pre_commit": "pre_commit",
}

# Optional accelerators the codebase imports at module top inside ``try/except ImportError``
# (see src/simulation/gpu_backend.py). They are deliberately NOT in requirements.txt: CI has no
# GPU and every consumer degrades to the CPU path. Only this guarded pattern is tolerated.
OPTIONAL_ACCELERATORS = {"cupy"}


def _declared_import_names() -> Set[str]:
    names = set()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", line)
        if not match:
            continue
        distribution = re.sub(r"[-.]+", "_", match.group(1)).lower()
        names.add(DISTRIBUTION_TO_IMPORT.get(distribution, distribution))
    return names


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _catches_import_error(node: ast.Try) -> bool:
    for handler in node.handlers:
        caught = handler.type
        names = caught.elts if isinstance(caught, ast.Tuple) else [caught]
        if any(isinstance(n, ast.Name) and n.id in {"ImportError", "ModuleNotFoundError"} for n in names):
            return True
    return False


def _module_level_imports(statements: List[ast.stmt], guarded: bool = False) -> Iterator[tuple]:
    """Yield (top_level_name, guarded_by_import_error) for imports that run at import time."""
    for node in statements:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], guarded
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                yield node.module.split(".")[0], guarded
        elif isinstance(node, ast.Try):
            inner_guard = guarded or _catches_import_error(node)
            yield from _module_level_imports(node.body, inner_guard)
            for handler in node.handlers:
                yield from _module_level_imports(handler.body, guarded)
            yield from _module_level_imports(node.orelse, guarded)
            yield from _module_level_imports(node.finalbody, guarded)
        elif isinstance(node, ast.If):
            if _is_type_checking(node.test):
                yield from _module_level_imports(node.orelse, guarded)
            else:
                yield from _module_level_imports(node.body, guarded)
                yield from _module_level_imports(node.orelse, guarded)


def _python_files() -> List[Path]:
    return sorted(
        path
        for directory in SCANNED_DIRS
        for path in (ROOT / directory).rglob("*.py")
        if "__pycache__" not in path.parts
    )


def test_every_top_level_import_is_stdlib_first_party_or_declared():
    allowed = set(sys.stdlib_module_names) | FIRST_PARTY | _declared_import_names()
    offenders = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for name, guarded in _module_level_imports(tree.body):
            if name in allowed or (guarded and name in OPTIONAL_ACCELERATORS):
                continue
            offenders.append(f"{path.relative_to(ROOT)}: {name}")
    assert not offenders, "Undeclared third-party imports (add to requirements.txt or remove):\n" + "\n".join(
        sorted(set(offenders))
    )


def test_optional_accelerators_are_never_imported_unguarded():
    unguarded = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for name, guarded in _module_level_imports(tree.body):
            if name in OPTIONAL_ACCELERATORS and not guarded:
                unguarded.append(f"{path.relative_to(ROOT)}: {name}")
    assert not unguarded, "Optional accelerator imported without try/except ImportError:\n" + "\n".join(unguarded)


@pytest.mark.parametrize("name", sorted(OPTIONAL_ACCELERATORS))
def test_optional_accelerators_are_not_declared_in_requirements(name):
    assert name not in _declared_import_names()
