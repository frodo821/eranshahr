import eranshahr_gmsh
from eranshahr import plugins
from eranshahr.mesh.backend import MeshBackend, get_backend


def test_backend_name() -> None:
    assert eranshahr_gmsh.BACKEND_NAME == "gmsh"


def test_entry_point_resolves_to_a_backend() -> None:
    backend = get_backend("gmsh")
    assert isinstance(backend, MeshBackend)
    assert isinstance(backend, eranshahr_gmsh.GmshBackend)
    assert backend.name == "gmsh"
    assert backend.capabilities.interior_constraints
    info = {i.name: i for i in plugins.describe(plugins.MESH_BACKENDS)}["gmsh"]
    assert info.origin == "entry point"
    assert info.distribution == "eranshahr-gmsh"
