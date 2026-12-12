"""Backend discovery, capability checks and output verification (no real meshing)."""

import numpy as np
import pytest

from eranshahr import plugins
from eranshahr.mesh.backend import (
    BackendCapabilities,
    MeshBackend,
    UnsupportedSpec,
    available_backends,
    check_supported,
    generate_mesh,
    get_backend,
)
from eranshahr.mesh.builtin import BuiltinBackend
from eranshahr.mesh.spec import (
    ConstraintCurve,
    Mesh,
    MeshSpec,
    NonConformingMeshError,
    rectangle_mesh,
)

SQUARE = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]


class RectangleBackend:
    """A fake backend for the square domain, to exercise generate_mesh."""

    name = "fake"
    capabilities = BackendCapabilities(interior_constraints=False, size_field=False, holes=False)

    def __init__(self, bounds: tuple[float, float, float, float] = (0.0, 0.0, 4.0, 4.0)) -> None:
        self.bounds = bounds

    def generate(self, spec: MeshSpec) -> Mesh:
        n = round(4.0 / float(spec.size))  # type: ignore[arg-type]
        return rectangle_mesh(self.bounds, n, n, crs=spec.crs)


def test_builtin_is_always_available() -> None:
    assert "builtin" in available_backends()
    backend = get_backend()
    assert isinstance(backend, BuiltinBackend)
    assert isinstance(backend, MeshBackend)
    assert backend.name == "builtin"
    assert not backend.capabilities.interior_constraints
    assert not backend.capabilities.size_field


def test_check_supported_explains_what_is_missing() -> None:
    backend = BuiltinBackend()
    check_supported(backend, MeshSpec(SQUARE, size=1.0))
    river = ConstraintCurve("river", [(1.0, 1.0), (3.0, 3.0)])
    with pytest.raises(UnsupportedSpec, match="interior constraints \\['river'\\]"):
        check_supported(backend, MeshSpec(SQUARE, constraints=(river,), size=1.0))
    graded = MeshSpec(SQUARE, size=lambda p: 1.0 + p[:, 0], min_size=1.0, max_size=2.0)
    with pytest.raises(UnsupportedSpec, match="size function"):
        check_supported(backend, graded)
    with pytest.raises(UnsupportedSpec, match="holes"):
        check_supported(
            RectangleBackend(),
            MeshSpec(SQUARE, holes=[[(1, 1), (2, 1), (2, 2)]], size=1.0),
        )


def test_generate_mesh_verifies_the_result() -> None:
    spec = MeshSpec(SQUARE, size=0.5, crs="+proj=laea +lat_0=33 +lon_0=50")
    mesh = generate_mesh(spec, RectangleBackend())
    assert mesh.crs == spec.crs
    assert mesh.area == pytest.approx(16.0)
    with pytest.raises(NonConformingMeshError):
        generate_mesh(spec, RectangleBackend((0.0, 0.0, 4.0, 3.0)))


def test_generate_mesh_by_name_uses_plugins() -> None:
    with plugins.registered(plugins.MESH_BACKENDS, "fake", RectangleBackend):
        mesh = generate_mesh(MeshSpec(SQUARE, size=1.0), "fake")
    assert mesh.n_triangles == 32
    with (
        plugins.registered(plugins.MESH_BACKENDS, "not-a-backend", object),
        pytest.raises(TypeError, match="not a MeshBackend"),
    ):
        get_backend("not-a-backend")


def test_crs_must_be_preserved() -> None:
    class Forgetful(RectangleBackend):
        def generate(self, spec: MeshSpec) -> Mesh:
            m = super().generate(spec)
            return Mesh(m.nodes, m.triangles)

    with pytest.raises(NonConformingMeshError, match="crs"):
        generate_mesh(MeshSpec(SQUARE, size=1.0, crs="+proj=laea"), Forgetful())
    assert np.isfinite(generate_mesh(MeshSpec(SQUARE, size=1.0), Forgetful()).area)
