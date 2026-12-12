"""The backend-agnostic mesh suite: every discoverable backend (``builtin`` and, when
installed, ``gmsh``) must pass these.

What every backend must deliver (``eranshahr.mesh.backend.MeshBackend``): a valid ``Mesh``
(invariants checked on construction) that honours the spec (``check_conforms``: exact
boundary with holes, constraints as tagged edge chains), keeps the ``crs``, is
deterministic, follows ``spec.size_at`` within a factor of about 1.5, and has a minimum
angle of at least 10 degrees on reasonable domains. A backend that lacks a capability
must refuse the spec with ``UnsupportedSpec`` instead of silently ignoring it.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import shapely
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from eranshahr.mesh.backend import UnsupportedSpec, generate_mesh, get_backend
from eranshahr.mesh.io import read_mesh, write_mesh
from eranshahr.mesh.spec import (
    BOUNDARY_TAG,
    ConstraintCurve,
    Mesh,
    MeshSpec,
    check_conforms,
)

MIN_ANGLE_FLOOR = 10.0
"""Contract: every backend's minimum angle on the suite's domains (degrees)."""

CRS = "+proj=laea +lat_0=33 +lon_0=50 +ellps=WGS84 +units=m"
ORIGIN = np.array([3_200_000.0, -1_100_000.0])
"""Offset of the 'projected' test domains: realistic coordinate magnitudes."""


def _circle(center: tuple[float, float], radius: float, n: int) -> NDArray[np.float64]:
    t = 2 * np.pi * np.arange(n) / n
    return np.column_stack([center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)])


def _square(h: float) -> MeshSpec:
    side = 100_000.0
    return MeshSpec([(0, 0), (side, 0), (side, side), (0, side)], size=h, crs=CRS)


def _l_shape_with_hole(h: float) -> MeshSpec:
    s = 200_000.0
    outer = np.array([(0, 0), (s, 0), (s, s / 2), (s / 2, s / 2), (s / 2, s), (0, s)])
    hole = np.array([(30_000, 30_000), (70_000, 25_000), (50_000, 75_000)])
    return MeshSpec(outer + ORIGIN, holes=[hole + ORIGIN], size=h, crs=CRS)


def _disc_with_two_holes(h: float) -> MeshSpec:
    return MeshSpec(
        _circle((0.0, 0.0), 60_000.0, 64),
        holes=[_circle((-20_000.0, 0.0), 12_000.0, 24), _circle((25_000.0, 10_000.0), 9_000.0, 7)],
        size=h,
    )


SPECS: dict[str, Callable[[float], MeshSpec]] = {
    "square": _square,
    "l_shape_with_hole": _l_shape_with_hole,
    "disc_with_two_holes": _disc_with_two_holes,
}
SIZES = {"square": 5_000.0, "l_shape_with_hole": 8_000.0, "disc_with_two_holes": 4_000.0}


def min_angle_deg(mesh: Mesh) -> float:
    p = mesh.nodes[mesh.triangles]
    angles = []
    for k in range(3):
        u = p[:, (k + 1) % 3] - p[:, k]
        v = p[:, (k + 2) % 3] - p[:, k]
        cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        angles.append(np.degrees(np.arctan2(cross, (u * v).sum(axis=1))))
    return float(np.min(angles))


def size_ratios(mesh: Mesh, spec: MeshSpec) -> NDArray[np.float64]:
    """Edge length over the target size at the edge midpoint."""
    mid = mesh.nodes[mesh.edges].mean(axis=1)
    out: NDArray[np.float64] = mesh.edge_lengths / spec.size_at(mid)
    return out


def assert_same_mesh(a: Mesh, b: Mesh) -> None:
    np.testing.assert_array_equal(a.nodes, b.nodes)
    np.testing.assert_array_equal(a.triangles, b.triangles)
    assert a.crs == b.crs
    assert set(a.tags) == set(b.tags)
    for tag in a.tags:
        np.testing.assert_array_equal(a.tags[tag], b.tags[tag])


def _graded_spec() -> MeshSpec:
    """The L-shape graded from 3 km in the south-west to 12 km in the north-east."""
    base = _l_shape_with_hole(1.0)

    def h(p: NDArray[np.float64]) -> NDArray[np.float64]:
        d = (p - ORIGIN).sum(axis=1)
        out: NDArray[np.float64] = 3_000.0 + 0.04 * d
        return out

    return MeshSpec(base.outer, holes=base.holes, size=h, min_size=3_000.0, max_size=12_000.0)


def _river_spec() -> MeshSpec:
    """The square with a river from a boundary vertex inland and a closed lake shore."""
    side = 100_000.0
    outer = [(0, 0), (side, 0), (side, 40_000), (side, side), (0, side)]
    river = ConstraintCurve(
        "river", [(side, 40_000), (70_000, 45_000), (50_000, 38_000), (30_000, 55_000)]
    )
    lake = ConstraintCurve("lake", _circle((30_000.0, 25_000.0), 10_000.0, 12), closed=True)
    return MeshSpec(outer, constraints=(river, lake), size=5_000.0, crs=CRS)


# -- conformance, invariants, quality ------------------------------------------------------


@pytest.mark.parametrize("name", sorted(SPECS))
def test_mesh_honours_the_spec(mesh_backend_name: str, name: str) -> None:
    spec = SPECS[name](SIZES[name])
    mesh = generate_mesh(spec, mesh_backend_name)  # runs check_conforms and the crs check
    check_conforms(mesh, spec)
    assert mesh.crs == spec.crs
    assert mesh.area == pytest.approx(spec.polygon.area, rel=1e-9)
    # one outer loop (CCW) plus one loop per hole (CW)
    loops = mesh.boundary_loops
    assert len(loops) == 1 + len(spec.holes)
    assert sum(bool(shapely.LinearRing(mesh.nodes[lp]).is_ccw) for lp in loops) == 1
    # every domain vertex is a node, bit for bit
    node_set = {tuple(p) for p in mesh.nodes.tolist()}
    for ring in (spec.outer, *spec.holes):
        assert all(tuple(p) in node_set for p in ring.tolist())
    assert mesh.tag_names == (BOUNDARY_TAG,)


@pytest.mark.parametrize("name", sorted(SPECS))
def test_min_angle_floor(mesh_backend_name: str, name: str) -> None:
    mesh = generate_mesh(SPECS[name](SIZES[name]), mesh_backend_name)
    assert min_angle_deg(mesh) >= MIN_ANGLE_FLOOR


def test_square_fixture_meshes_at_several_sizes(make_square_mesh: Callable[[float], Mesh]) -> None:
    for h in (20_000.0, 10_000.0, 5_000.0):
        mesh = make_square_mesh(h)
        assert mesh.area == pytest.approx(1e10, rel=1e-12)
        assert min_angle_deg(mesh) >= MIN_ANGLE_FLOOR


# -- size ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(SPECS))
def test_uniform_size_is_roughly_honoured(mesh_backend_name: str, name: str) -> None:
    spec = SPECS[name](SIZES[name])
    r = size_ratios(generate_mesh(spec, mesh_backend_name), spec)
    assert 0.85 <= np.median(r) <= 1.2
    lo, hi = np.percentile(r, [5, 95])
    assert lo >= 1 / 1.5
    assert hi <= 1.5
    assert r.min() >= 0.4  # the disc's 7-gon hole has segments of 1.9 h
    assert r.max() <= 2.0


@pytest.mark.parametrize(
    ("size", "min_size", "max_size", "expected"),
    [
        (5_000.0, 100.0, 20_000.0, 5_000.0),  # wider (unused) bounds: the constant wins
        (5_000.0, 1_000.0, 3_000.0, 3_000.0),  # constant above max_size: clipped down
        (5_000.0, 7_000.0, 9_000.0, 7_000.0),  # constant below min_size: clipped up
    ],
)
def test_a_uniform_spec_meshes_at_its_clipped_constant(
    mesh_backend_name: str, size: float, min_size: float, max_size: float, expected: float
) -> None:
    # regression: gmsh meshed a uniform spec at max_size, builtin at the unclipped size
    spec = MeshSpec(_square(size).outer, size=size, min_size=min_size, max_size=max_size)
    assert spec.is_uniform
    assert spec.size_at(spec.outer[:1])[0] == expected
    mesh = generate_mesh(spec, mesh_backend_name)
    assert np.median(mesh.edge_lengths) == pytest.approx(expected, rel=0.1)
    r = size_ratios(mesh, spec)
    assert 0.85 <= np.median(r) <= 1.2


def test_halving_the_size_quadruples_the_triangles(mesh_backend_name: str) -> None:
    coarse = generate_mesh(_l_shape_with_hole(10_000.0), mesh_backend_name)
    fine = generate_mesh(_l_shape_with_hole(5_000.0), mesh_backend_name)
    assert 3.3 <= fine.n_triangles / coarse.n_triangles <= 4.7


def test_size_function_is_followed_or_refused(mesh_backend_name: str) -> None:
    spec = _graded_spec()
    backend = get_backend(mesh_backend_name)
    if not backend.capabilities.size_field:
        with pytest.raises(UnsupportedSpec, match="size function"):
            generate_mesh(spec, backend)
        with pytest.raises(UnsupportedSpec, match="size function"):
            backend.generate(spec)
        mesh = generate_mesh(spec.with_uniform_size(8_000.0), backend)
        assert mesh.area == pytest.approx(spec.polygon.area, rel=1e-9)
        return
    mesh = generate_mesh(spec, backend)
    r = size_ratios(mesh, spec)
    assert 0.8 <= np.median(r) <= 1.2
    lo, hi = np.percentile(r, [5, 95])
    assert lo >= 1 / 1.6
    assert hi <= 1.5
    # graded for real: edges in the fine corner are much shorter than in the coarse one
    mid = mesh.nodes[mesh.edges].mean(axis=1) - ORIGIN
    fine = mesh.edge_lengths[mid.sum(axis=1) < 40_000].mean()
    coarse = mesh.edge_lengths[mid.sum(axis=1) > 200_000].mean()
    assert coarse > 2.5 * fine
    assert min_angle_deg(mesh) >= MIN_ANGLE_FLOOR


# -- constraints ---------------------------------------------------------------------------


def test_constraints_are_embedded_or_refused(mesh_backend_name: str) -> None:
    spec = _river_spec()
    backend = get_backend(mesh_backend_name)
    if not backend.capabilities.interior_constraints:
        with pytest.raises(UnsupportedSpec, match=r"interior constraints \['lake', 'river'\]"):
            generate_mesh(spec, backend)
        with pytest.raises(UnsupportedSpec, match="without_constraints"):
            backend.generate(spec)
        mesh = generate_mesh(spec.without_constraints(), backend)
        assert mesh.tag_names == (BOUNDARY_TAG,)
        return
    mesh = generate_mesh(spec, backend)
    check_conforms(mesh, spec)
    assert mesh.tag_names == ("boundary", "lake", "river")
    node_set = {tuple(p) for p in mesh.nodes.tolist()}
    for c in spec.constraints:
        assert all(tuple(p) in node_set for p in c.points.tolist())
    # the lake shore is a closed chain: every node on it has exactly two lake edges
    lake = mesh.tags["lake"]
    assert np.all(np.bincount(lake.ravel())[np.unique(lake)] == 2)
    # the river is one open chain from the boundary vertex to its source
    river = mesh.tags["river"]
    deg = np.bincount(river.ravel())[np.unique(river)]
    assert sorted(deg.tolist()).count(1) == 2
    assert set(deg.tolist()) <= {1, 2}
    assert min_angle_deg(mesh) >= MIN_ANGLE_FLOOR


# -- determinism and I/O -------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(SPECS))
def test_generation_is_deterministic(mesh_backend_name: str, name: str) -> None:
    spec = SPECS[name](SIZES[name])
    a = generate_mesh(spec, mesh_backend_name)
    b = get_backend(mesh_backend_name).generate(SPECS[name](SIZES[name]))
    assert_same_mesh(a, b)


def test_generated_meshes_round_trip_through_msh(mesh_backend_name: str, tmp_path: Path) -> None:
    backend = get_backend(mesh_backend_name)
    spec = _river_spec()
    if not backend.capabilities.interior_constraints:
        spec = spec.without_constraints()
    mesh = generate_mesh(spec, backend)
    path = tmp_path / f"{mesh_backend_name}.msh"
    write_mesh(mesh, path)
    back = read_mesh(path)
    assert_same_mesh(mesh, back)
    check_conforms(back, spec, constraints=backend.capabilities.interior_constraints)


# -- properties ----------------------------------------------------------------------------


@st.composite
def star_polygons(draw: st.DrawFn) -> MeshSpec:
    """A star-shaped polygon (vertices sorted by angle around the origin), integer
    coordinates in km-ish units, meshed at 6-25 km."""
    degrees = draw(st.lists(st.integers(0, 359), min_size=3, max_size=12, unique=True))
    radii = draw(st.lists(st.integers(20, 100), min_size=len(degrees), max_size=len(degrees)))
    t = np.radians(np.sort(np.array(degrees, dtype=np.float64)))
    r = np.array(radii, dtype=np.float64) * 1_000.0
    ring = np.rint(np.column_stack([r * np.cos(t), r * np.sin(t)]))
    h = float(draw(st.integers(6, 25))) * 1_000.0
    try:
        return MeshSpec(ring, size=h)
    except ValueError:
        assume(False)
        raise  # unreachable


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(spec=star_polygons())
def test_any_simple_polygon_is_meshed_conformingly(mesh_backend_name: str, spec: MeshSpec) -> None:
    mesh = generate_mesh(spec, mesh_backend_name)
    assert mesh.area == pytest.approx(spec.polygon.area, rel=1e-9)
    assert len(mesh.boundary_loops) == 1
