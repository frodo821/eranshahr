"""The MIT core must never import GPL or non-free mesh generators."""

import pkgutil
import subprocess
import sys

import eranshahr


def test_core_never_imports_gmsh_or_triangle() -> None:
    modules = [m.name for m in pkgutil.walk_packages(eranshahr.__path__, "eranshahr.")]
    code = (
        "import importlib, sys\n"
        f"for name in {modules!r}:\n"
        "    importlib.import_module(name)\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('gmsh', 'triangle')))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "[]"
    assert len(modules) > 20
