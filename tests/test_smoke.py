from importlib.metadata import entry_points

import eranshahr


def test_version_is_exposed() -> None:
    assert eranshahr.__version__ == "0.0.1"


def test_gmsh_plugin_is_discoverable_via_entry_points() -> None:
    names = {ep.name for ep in entry_points(group="eranshahr.mesh_backends")}
    assert "gmsh" in names
