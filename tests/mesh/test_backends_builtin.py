"""The ``builtin`` backend specifically: what it refuses, and its documented layout.

The behaviour every backend shares is in ``test_backends.py``.
"""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eranshahr.mesh.backend import UnsupportedSpec, generate_mesh
from eranshahr.mesh.builtin import BuiltinBackend
from eranshahr.mesh.spec import ConstraintCurve, MeshSpec, check_conforms

SIDE = 100_000.0
SQUARE = [(0.0, 0.0), (SIDE, 0.0), (SIDE, SIDE), (0.0, SIDE)]


def test_interior_constraints_are_refused() -> None:
    river = ConstraintCurve("river", [(10_000.0, 10_000.0), (60_000.0, 50_000.0)])
    coast = ConstraintCurve("coast", [(20_000.0, 80_000.0), (80_000.0, 70_000.0)])
    spec = MeshSpec(SQUARE, constraints=(river, coast), size=10_000.0)
    with pytest.raises(UnsupportedSpec, match=r"interior constraints \['coast', 'river'\]"):
        BuiltinBackend().generate(spec)
    with pytest.raises(UnsupportedSpec, match=r"spec\.without_constraints\(\)"):
        generate_mesh(spec, "builtin")
    check_conforms(generate_mesh(spec.without_constraints()), spec, constraints=False)


def test_size_functions_are_refused_not_silently_made_uniform() -> None:
    spec = MeshSpec(SQUARE, size=lambda p: 5_000.0 + 0.1 * p[:, 0], min_size=5e3, max_size=15e3)
    with pytest.raises(UnsupportedSpec, match=r"size function \(use spec\.with_uniform_size"):
        BuiltinBackend().generate(spec)
    with pytest.raises(UnsupportedSpec):
        generate_mesh(spec)
    mesh = generate_mesh(spec.with_uniform_size(10_000.0))
    assert np.median(mesh.edge_lengths) == pytest.approx(10_000.0, rel=0.05)


def test_boundary_nodes_come_first_in_ring_order() -> None:
    spec = MeshSpec(SQUARE, holes=[[(40e3, 40e3), (60e3, 40e3), (50e3, 60e3)]], size=10_000.0)
    mesh = BuiltinBackend().generate(spec)
    # the outer ring is sampled from its first vertex, 10 pieces per side
    np.testing.assert_array_equal(mesh.nodes[0], spec.outer[0])
    np.testing.assert_array_equal(mesh.nodes[10], spec.outer[1])
    np.testing.assert_array_equal(mesh.nodes[40], spec.holes[0][0])
    n_boundary = len(mesh.boundary_nodes)
    np.testing.assert_array_equal(mesh.boundary_nodes, np.arange(n_boundary))
    # triangles are in canonical order: smallest node first, rows sorted
    tris = mesh.triangles
    assert np.all(tris[:, 0] < tris[:, 1:].min(axis=1))
    assert np.all(np.diff(tris[:, 0]) >= 0)


def test_ring_segments_are_split_into_near_h_pieces() -> None:
    # sides of 1.4 h stay whole, sides of 1.5 h are halved (geometric rounding at sqrt 2)
    h = 10_000.0
    spec = MeshSpec([(0, 0), (14_000, 0), (14_000, 15_000), (0, 15_000)], size=h)
    mesh = BuiltinBackend().generate(spec)
    lengths = np.sort(mesh.edge_lengths[mesh.boundary_edges])
    np.testing.assert_allclose(lengths, [7_500.0] * 4 + [14_000.0] * 2)


def test_tiny_and_thin_domains() -> None:
    # smaller than one element: just the ring vertices
    tiny = MeshSpec([(0, 0), (10, 0), (0, 10)], size=1_000.0)
    mesh = generate_mesh(tiny)
    assert mesh.n_triangles == 1
    # a strip narrower than h has no lattice points, only boundary samples
    strip = MeshSpec([(0, 0), (SIDE, 0), (SIDE, 2_000), (0, 2_000)], size=5_000.0)
    mesh = generate_mesh(strip)
    assert mesh.n_nodes == len(mesh.boundary_nodes)


def test_crs_is_copied() -> None:
    mesh = BuiltinBackend().generate(MeshSpec(SQUARE, size=20_000.0, crs="EPSG:3035"))
    assert mesh.crs == "EPSG:3035"


@given(
    width=st.integers(1, 200).map(float),
    height=st.integers(1, 200).map(float),
    h=st.integers(5, 60).map(float),
)
def test_rectangles_of_any_aspect(width: float, height: float, h: float) -> None:
    spec = MeshSpec([(0, 0), (width, 0), (width, height), (0, height)], size=h)
    mesh = generate_mesh(spec)
    assert mesh.area == pytest.approx(width * height, rel=1e-12)
