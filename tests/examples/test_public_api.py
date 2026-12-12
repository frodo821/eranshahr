"""P2c completion condition: the examples use only eranshahr's public API, and the core
never depends on them.

Public means: imported from an ``eranshahr`` module by a name in that module's
``__all__`` (or, for a module without ``__all__``, a name without a leading underscore),
or a public submodule; and no ``_private`` attribute is read off anything imported from
``eranshahr``. The core (``src/eranshahr``) and the gmsh plugin must not import
``examples``.
"""

import ast
import importlib
import importlib.util
from pathlib import Path

import pytest

import eranshahr

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
USERS = sorted([*(ROOT / "scenarios").glob("*.py"), *(ROOT / "scripts").glob("*.py")])
"""Scenario packages and scripts: held to the same rule as the examples."""
CORE = sorted(Path(eranshahr.__file__).parent.rglob("*.py"))
PLUGINS = sorted((ROOT / "plugins").rglob("src/**/*.py"))


def _is_private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _public_name(module: str, name: str) -> bool:
    if _is_private(name):
        return False
    mod = importlib.import_module(module)
    exported = getattr(mod, "__all__", None)
    if exported is not None and name in exported:
        return True
    if hasattr(mod, "__path__") and importlib.util.find_spec(f"{module}.{name}") is not None:
        return True  # a public submodule
    return exported is None and hasattr(mod, name)


def _violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    bound: set[str] = set()  # local names bound to something from eranshahr
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] != "eranshahr":
                continue
            if any(_is_private(part) for part in node.module.split(".")):
                out.append(f"{path.name}:{node.lineno}: private module {node.module}")
            for alias in node.names:
                if not _public_name(node.module, alias.name):
                    out.append(f"{path.name}:{node.lineno}: {node.module}.{alias.name}")
                bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] != "eranshahr":
                    continue
                if any(_is_private(part) for part in alias.name.split(".")):
                    out.append(f"{path.name}:{node.lineno}: private module {alias.name}")
                bound.add(alias.asname or alias.name.split(".")[0])
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _is_private(node.attr):
            base = node.value
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name) and base.id in bound:
                out.append(f"{path.name}:{node.lineno}: {ast.unparse(node)}")
    return out


def _imports_examples(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            a.name.split(".")[0] == "examples" for a in node.names
        ):
            return True
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and node.module.split(".")[0] == "examples"
        ):
            return True
    return False


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_examples_use_only_the_public_api(path: Path) -> None:
    assert _violations(path) == []


@pytest.mark.parametrize("path", USERS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_scenarios_and_scripts_use_only_the_public_api(path: Path) -> None:
    assert _violations(path) == []


def test_the_checker_catches_private_use(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text(
        "from eranshahr.space.routing import _MIN_ACCESS_REL\n"
        "from eranshahr.features.topology import TopologyError, _line_crossings\n"
        "from eranshahr import plugins\n"
        "import eranshahr.mesh.spec\n"
        "x = plugins._BUILTINS\n"
        "y = eranshahr.mesh.spec._ring\n",
        encoding="utf-8",
    )
    assert len(_violations(bad)) == 4


def test_the_core_and_plugins_never_import_examples() -> None:
    assert len(CORE) > 20
    assert PLUGINS
    assert [p for p in (*CORE, *PLUGINS) if _imports_examples(p)] == []
