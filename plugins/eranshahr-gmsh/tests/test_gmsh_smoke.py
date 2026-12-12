import eranshahr_gmsh


def test_backend_name() -> None:
    assert eranshahr_gmsh.BACKEND_NAME == "gmsh"
