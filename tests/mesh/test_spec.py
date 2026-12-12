"""MeshSpec and Mesh: validation, derived topology, tags, point location, conformance."""

import time

import numpy as np
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st

from eranshahr.mesh.spec import (
    BOUNDARY_TAG,
    ConstraintCurve,
    Mesh,
    MeshSpec,
    NonConformingMeshError,
    check_conforms,
    rectangle_mesh,
)

SQUARE = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]


# -- rectangle_mesh and derived topology --------------------------------------------------


@pytest.mark.parametrize("diagonal", ["right", "left", "alternate"])
def test_rectangle_mesh_topology(diagonal: str) -> None:
    nx, ny = 5, 3
    m = rectangle_mesh((0.0, 0.0, 10.0, 6.0), nx, ny, diagonal=diagonal)  # type: ignore[arg-type]
    assert m.n_nodes == (nx + 1) * (ny + 1)
    assert m.n_triangles == 2 * nx * ny
    assert m.area == pytest.approx(60.0)
    assert len(m.edges) == (nx + 1) * ny + nx * (ny + 1) + nx * ny
    assert len(m.boundary_edges) == 2 * (nx + ny)
    assert np.all(m.edges[:, 0] < m.edges[:, 1])
    assert np.all(np.diff(m.edges[:, 0] * m.n_nodes + m.edges[:, 1]) > 0)
    np.testing.assert_allclose(m.triangle_areas, 2.0)  # 2 x 2 cells
    # node (i, j) has index j * (nx + 1) + i
    np.testing.assert_array_equal(m.nodes[2 * (nx + 1) + 3], [6.0, 4.0])


def test_edge_conventions() -> None:
    m = rectangle_mesh((0.0, 0.0, 3.0, 2.0), 3, 2)
    tris = m.triangles
    for t in range(m.n_triangles):
        for k in range(3):
            e = m.triangle_edges[t, k]
            assert set(m.edges[e]) == {tris[t, k], tris[t, (k + 1) % 3]}
    for e, (i, j) in enumerate(m.edges):
        left, right = m.edge_triangles[e]
        assert left >= 0 or right >= 0
        if left >= 0:  # i -> j occurs in CCW order in the left triangle
            row = list(tris[left])
            assert row[(row.index(i) + 1) % 3] == j
        if right >= 0:
            row = list(tris[right])
            assert row[(row.index(j) + 1) % 3] == i
    assert set(np.flatnonzero((m.edge_triangles < 0).any(axis=1))) == set(m.boundary_edges)


def test_boundary_loops_and_holes() -> None:
    full = rectangle_mesh((0.0, 0.0, 3.0, 3.0), 3, 3, diagonal="right")
    (loop,) = full.boundary_loops
    assert shapely.LinearRing(full.nodes[loop]).is_ccw
    # drop the two triangles of the centre cell: a mesh with a hole
    centroids = full.centroids
    keep = ~(
        (centroids[:, 0] > 1)
        & (centroids[:, 0] < 2)
        & (centroids[:, 1] > 1)
        & (centroids[:, 1] < 2)
    )
    holed = Mesh(full.nodes, full.triangles[keep])
    outer, hole = holed.boundary_loops
    assert shapely.LinearRing(holed.nodes[outer]).is_ccw
    assert not shapely.LinearRing(holed.nodes[hole]).is_ccw
    assert holed.area == pytest.approx(8.0)
    assert len(holed.boundary_nodes) == 16


def test_arrays_are_read_only_and_mesh_hashable() -> None:
    m = rectangle_mesh((0.0, 0.0, 1.0, 1.0), 2, 2)
    with pytest.raises(ValueError, match="read-only"):
        m.nodes[0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        m.edges[0, 0] = 1
    assert len({m, m}) == 1
    assert m != rectangle_mesh((0.0, 0.0, 1.0, 1.0), 2, 2)  # identity equality


def test_metrics() -> None:
    m = rectangle_mesh((0.0, 0.0, 4.0, 2.0), 4, 2, crs="+proj=laea")
    assert m.crs == "+proj=laea"
    assert m.bounds == (0.0, 0.0, 4.0, 2.0)
    assert m.median_edge_length == pytest.approx(1.0)
    np.testing.assert_allclose(m.centroids.mean(axis=0), [2.0, 1.0])


# -- validation ---------------------------------------------------------------------------


def test_rejects_bad_shapes_and_indices() -> None:
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="shape"):
        Mesh(nodes[:, :1], np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="M >= 1"):
        Mesh(nodes, np.zeros((0, 3), dtype=int))
    with pytest.raises(ValueError, match="integer"):
        Mesh(nodes, np.array([[0.0, 1.0, 2.0]]))
    with pytest.raises(ValueError, match="out of range"):
        Mesh(nodes, np.array([[0, 1, 3]]))
    with pytest.raises(ValueError, match="finite"):
        Mesh(np.array([[0.0, 0.0], [1.0, np.nan], [0.0, 1.0]]), np.array([[0, 1, 2]]))


def test_rejects_unused_nodes_clockwise_and_degenerate() -> None:
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
    with pytest.raises(ValueError, match="every node"):
        Mesh(nodes, np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="counter-clockwise"):
        Mesh(nodes[:3], np.array([[0, 2, 1]]))
    flat = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1e-12]])
    with pytest.raises(ValueError, match="degenerate"):
        Mesh(flat, np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="repeats"):
        Mesh(nodes[:3], np.array([[0, 1, 1], [0, 1, 2]]))


def test_rejects_overlapping_and_nonconforming_meshes() -> None:
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="occurs twice"):  # same triangle twice
        Mesh(sq, np.array([[0, 1, 2], [0, 1, 2], [0, 2, 3]]))
    hanging = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="cross or overlap"):
        Mesh(hanging, np.array([[0, 1, 2], [1, 3, 4], [4, 3, 2]]))
    # a fan winding twice around its centre: angles sum to 4 pi
    ang = np.deg2rad(144.0 * np.arange(5))
    star = np.vstack([[0.0, 0.0], np.column_stack([np.cos(ang), np.sin(ang)])])
    fan = np.array([[0, 1 + k, 1 + (k + 1) % 5] for k in range(5)])
    with pytest.raises(ValueError, match=r"2 pi|cross"):
        Mesh(star, fan)


# -- tags ----------------------------------------------------------------------------------


def test_tags_are_normalised_and_checked() -> None:
    m = rectangle_mesh((0.0, 0.0, 2.0, 2.0), 2, 2, diagonal="right")
    mid = [[4, 3], [4, 5], [5, 4]]  # the horizontal middle line, given in any order
    tagged = m.with_tags({"river": mid})
    np.testing.assert_array_equal(tagged.tag_edges("river"), [[3, 4], [4, 5]])
    assert tagged.tag_names == ("boundary", "river")
    ids = tagged.tag_edge_ids("river")
    np.testing.assert_array_equal(tagged.edges[ids], [[3, 4], [4, 5]])
    assert len(tagged.tag_edges(BOUNDARY_TAG)) == 8
    with pytest.raises(KeyError, match="no tag"):
        tagged.tag_edges("coast")
    with pytest.raises(ValueError, match="not in the mesh"):
        m.with_tags({"river": [[0, 8]]})
    with pytest.raises(ValueError, match="reserved"):
        m.with_tags({BOUNDARY_TAG: [[0, 1]]})
    with pytest.raises(ValueError, match="read-only"):
        tagged.tags["river"][0, 0] = 9


# -- point location --------------------------------------------------------------------------


def test_locate_nodes_centroids_and_outside() -> None:
    m = rectangle_mesh((0.0, 0.0, 3.0, 3.0), 3, 3)
    np.testing.assert_array_equal(m.locate(m.centroids), np.arange(m.n_triangles))
    tri = m.locate(m.nodes)
    assert np.all(tri >= 0)
    for node, t in enumerate(tri):  # lowest-indexed triangle containing the node
        assert t == np.flatnonzero((m.triangles == node).any(axis=1)).min()
    outside = m.locate([[-0.1, 1.0], [1.0, 3.0001], [10.0, 10.0]])
    np.testing.assert_array_equal(outside, [-1, -1, -1])
    tri, bary = m.barycentric([[5.0, 5.0]])
    assert tri[0] == -1
    assert np.all(np.isnan(bary))
    assert m.locate(np.zeros((0, 2))).shape == (0,)


@given(st.lists(st.tuples(st.floats(-0.5, 3.5), st.floats(-0.5, 3.5)), min_size=1, max_size=50))
def test_barycentric_reconstructs_points(pts: list[tuple[float, float]]) -> None:
    m = rectangle_mesh((0.0, 0.0, 3.0, 3.0), 3, 3)
    p = np.array(pts)
    tri, bary = m.barycentric(p)
    atol = m.locate_tol  # points this close to the mesh count as on it
    dist = np.hypot(*np.maximum(np.maximum(-p, p - 3.0), 0.0).T)
    inside = dist <= 0.5 * atol
    np.testing.assert_array_equal(tri[inside] >= 0, True)
    np.testing.assert_array_equal(tri[dist > 2 * atol], -1)
    inside = tri >= 0
    rec = np.einsum("nk,nkd->nd", bary[inside], m.nodes[m.triangles[tri[inside]]])
    np.testing.assert_allclose(rec, p[inside], atol=1e-12)
    assert np.all(bary[inside] >= -1e-8)
    np.testing.assert_allclose(bary[inside].sum(axis=1), 1.0)


def test_locate_is_fast() -> None:
    m = rectangle_mesh((0.0, 0.0, 2.0e6, 2.0e6), 160, 160)  # 51,200 triangles
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.0e5, 2.1e6, size=(100_000, 2))
    start = time.perf_counter()
    tri = m.locate(pts)  # includes building the STRtree
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"locate took {elapsed:.2f} s"
    inside = (pts >= 0).all(axis=1) & (pts <= 2.0e6).all(axis=1)
    np.testing.assert_array_equal(tri >= 0, inside)


def test_nearest_node() -> None:
    m = rectangle_mesh((0.0, 0.0, 2.0, 2.0), 2, 2)
    np.testing.assert_array_equal(m.nearest_node([[0.1, 0.1], [1.9, 1.2], [5.0, 5.0]]), [0, 5, 8])


# -- MeshSpec --------------------------------------------------------------------------------


def test_spec_normalises_rings_and_sizes() -> None:
    cw = [*SQUARE[::-1], SQUARE[-1]]  # clockwise, closing point repeated
    spec = MeshSpec(cw, holes=[[(1, 1), (2, 1), (2, 2), (1, 2)]], size=0.5)
    assert len(spec.outer) == 4
    assert shapely.LinearRing(spec.outer).is_ccw
    assert not shapely.LinearRing(spec.holes[0]).is_ccw
    assert spec.polygon.area == pytest.approx(15.0)
    assert spec.is_uniform
    assert spec.min_size == spec.max_size == 0.5
    np.testing.assert_allclose(spec.size_at([[0.0, 0.0], [1.0, 3.0]]), [0.5, 0.5])
    with pytest.raises(ValueError, match="read-only"):
        spec.outer[0, 0] = 1.0


def test_spec_size_function() -> None:
    spec = MeshSpec(SQUARE, size=lambda p: p[:, 0], min_size=0.5, max_size=3.0)
    assert not spec.is_uniform
    np.testing.assert_allclose(spec.size_at([[0.25, 0], [1.0, 0], [4.0, 0]]), [0.5, 1.0, 3.0])
    uniform = spec.with_uniform_size(2.0)
    assert uniform.is_uniform
    assert uniform.min_size == 2.0
    with pytest.raises(ValueError, match="min_size and max_size"):
        MeshSpec(SQUARE, size=lambda p: p[:, 0])
    with pytest.raises(ValueError, match="positive"):
        MeshSpec(SQUARE, size=lambda p: -p[:, 0], min_size=1, max_size=2).size_at([[1.0, 1.0]])
    with pytest.raises(ValueError, match="min_size <= max_size"):
        MeshSpec(SQUARE, size=1.0, min_size=2.0)
    with pytest.raises(ValueError, match="size must be positive"):
        MeshSpec(SQUARE, size=0.0)


def test_spec_rejects_invalid_domains() -> None:
    with pytest.raises(ValueError, match="invalid domain"):
        MeshSpec([(0, 0), (1, 1), (1, 0), (0, 1)], size=0.1)  # bow tie
    with pytest.raises(ValueError, match="at least 3"):
        MeshSpec([(0, 0), (1, 1)], size=0.1)


def test_constraint_curve_validation() -> None:
    with pytest.raises(ValueError, match="reserved"):
        ConstraintCurve(BOUNDARY_TAG, [(0, 0), (1, 1)])
    with pytest.raises(ValueError, match="intersects itself"):
        ConstraintCurve("river", [(0, 0), (2, 2), (2, 0), (0, 2)])
    ring = ConstraintCurve("coast", [(1, 1), (2, 1), (2, 2), (1, 1)], closed=True)
    assert len(ring.points) == 3  # closing point dropped
    assert ring.segments.shape == (3, 2, 2)


def test_spec_constraint_rules() -> None:
    river = ConstraintCurve("river", [(0.0, 2.0), (2.0, 2.0), (4.0, 2.0)])
    spec = MeshSpec(
        [(0, 0), (4, 0), (4, 2), (4, 4), (0, 4), (0, 2)],
        constraints=(river, ConstraintCurve("ridge", [(2.0, 2.0), (2.0, 3.0)])),
        size=0.5,
    )
    assert spec.constraint_tags == ("ridge", "river")
    assert spec.without_constraints().constraints == ()

    with pytest.raises(ValueError, match="not a vertex of the domain"):
        MeshSpec(SQUARE, constraints=(river,), size=0.5)
    with pytest.raises(ValueError, match="leaves the domain"):
        MeshSpec(SQUARE, constraints=(ConstraintCurve("r", [(1, 1), (5, 1)]),), size=0.5)
    with pytest.raises(ValueError, match="along the domain boundary"):
        MeshSpec(SQUARE, constraints=(ConstraintCurve("r", [(0, 0), (4, 0)]),), size=0.5)
    crossing = (
        ConstraintCurve("a", [(1, 1), (3, 3)]),
        ConstraintCurve("b", [(1, 3), (3, 1)]),
    )
    with pytest.raises(ValueError, match="not a shared vertex"):
        MeshSpec(SQUARE, constraints=crossing, size=0.5)
    touching = (
        ConstraintCurve("a", [(1, 1), (2, 2), (3, 3)]),
        ConstraintCurve("b", [(1, 3), (2, 2), (3, 1)]),
    )
    MeshSpec(SQUARE, constraints=touching, size=0.5)  # meeting at a shared vertex is fine
    with pytest.raises(ValueError, match="overlap"):
        MeshSpec(
            SQUARE,
            constraints=(
                ConstraintCurve("a", [(1, 1), (3, 1)]),
                ConstraintCurve("b", [(2, 1), (3.5, 1)]),
            ),
            size=0.5,
        )


def test_spec_dedupes_ring_vertices_and_rejects_touching_rings() -> None:
    spec = MeshSpec([(0, 0), (4, 0), (4, 0), (4, 4), (0, 4), (0, 0)], size=0.5)
    assert len(spec.outer) == 4
    with pytest.raises(ValueError, match="touches the outer ring"):
        MeshSpec(SQUARE, holes=[[(0, 0), (1, 1), (1, 2)]], size=0.5)
    with pytest.raises(ValueError, match="touches hole 0"):
        MeshSpec(SQUARE, holes=[[(1, 1), (2, 1), (2, 2)], [(2, 2), (3, 2), (3, 3)]], size=0.25)


@pytest.mark.parametrize(
    "constraints",
    [
        # a river ending 1e-6 m off the boundary, not at a vertex
        [ConstraintCurve("river", [(2.0, 2.0), (2.0, 1e-6)])],
        # (size 0.5 m, so the smallest feature is 0.5 mm) two constraints 0.1 mm apart
        [
            ConstraintCurve("a", [(1.0, 1.0), (3.0, 1.0)]),
            ConstraintCurve("b", [(1.0, 1.0001), (3.0, 1.0001)]),
        ],
        # consecutive constraint vertices 0.1 mm apart
        [ConstraintCurve("coast", [(1.0, 1.0), (1.0001, 1.0), (3.0, 1.0)])],
        # a T-junction that misses by 1e-7 m
        [
            ConstraintCurve("a", [(1.0, 1.0), (3.0, 1.0)]),
            ConstraintCurve("b", [(2.0, 3.0), (2.0, 1.0 + 1e-7)]),
        ],
    ],
)
def test_spec_rejects_features_too_small_to_mesh(constraints: list[ConstraintCurve]) -> None:
    with pytest.raises(ValueError, match=r"smallest feature|cannot be meshed"):
        MeshSpec(SQUARE, constraints=constraints, size=0.5)


def test_spec_accepts_exactly_shared_vertices() -> None:
    t_junction = (
        ConstraintCurve("a", [(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]),
        ConstraintCurve("b", [(2.0, 3.0), (2.0, 1.0)]),
    )
    assert MeshSpec(SQUARE, constraints=t_junction, size=0.5).feature_tol == pytest.approx(5e-4)


def test_mesh_rejects_pinched_and_disconnected_meshes() -> None:
    nodes = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (5, 5), (6, 5), (6, 6)]
    with pytest.raises(ValueError, match="pinches"):
        Mesh(nodes[:5], [[0, 1, 2], [2, 3, 4]])  # bow tie: two triangles share node 2
    with pytest.raises(ValueError, match="disconnected"):
        Mesh(nodes[:3] + nodes[5:], [[0, 1, 2], [3, 4, 5]])


def test_points_on_a_far_rotated_boundary_are_located() -> None:
    """At ~1.2e6 m with 10 m triangles, boundary points computed in floating point must
    not be lost (a barycentric tolerance of 1e-12 would lose some)."""
    base = rectangle_mesh((0.0, 0.0, 200.0, 100.0), 20, 10)
    c, s_ = np.cos(0.5), np.sin(0.5)
    nodes = base.nodes @ np.array([[c, s_], [-s_, c]]) + np.array([1.2e6, 3.4e5])
    m = Mesh(nodes, base.triangles)
    bnd = m.edges[m.boundary_edges]
    t = np.random.default_rng(1).random((len(bnd), 1))
    pts = m.nodes[bnd[:, 0]] * (1 - t) + m.nodes[bnd[:, 1]] * t
    assert np.all(m.locate(pts) >= 0)
    outward = m.locate(m.centroids.mean(axis=0) + 10 * (pts - m.centroids.mean(axis=0)))
    assert np.all(outward == -1)


# -- conformance -------------------------------------------------------------------------------


def test_check_conforms() -> None:
    m = rectangle_mesh((0.0, 0.0, 4.0, 4.0), 4, 4)
    spec = MeshSpec(SQUARE, size=1.0)
    check_conforms(m, spec)

    smaller = MeshSpec([(0, 0), (3, 0), (3, 4), (0, 4)], size=1.0)
    with pytest.raises(NonConformingMeshError):
        check_conforms(m, smaller)

    river = ConstraintCurve("river", [(1.0, 2.0), (3.0, 2.0)])
    with_river = MeshSpec(SQUARE, constraints=(river,), size=1.0)
    with pytest.raises(NonConformingMeshError, match="no tag"):
        check_conforms(m, with_river)
    check_conforms(m, with_river, constraints=False)
    row = 2 * 5  # nodes on y = 2 are 10..14
    tagged = m.with_tags({"river": [[row + 1, row + 2], [row + 2, row + 3]]})
    check_conforms(tagged, with_river)
    short = m.with_tags({"river": [[row + 1, row + 2]]})
    with pytest.raises(NonConformingMeshError, match="length"):
        check_conforms(short, with_river)
    off = m.with_tags({"river": [[row + 1, row + 2], [row + 2, row + 3], [0, 1]]})
    with pytest.raises(NonConformingMeshError, match="off the curve"):
        check_conforms(off, with_river)
    diagonal = MeshSpec(
        SQUARE, constraints=(ConstraintCurve("river", [(0.5, 0.5), (3.0, 2.0)]),), size=1.0
    )
    with pytest.raises(NonConformingMeshError, match="not a mesh node"):
        check_conforms(tagged, diagonal)
