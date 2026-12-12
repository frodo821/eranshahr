"""Tests for ``PartitionLayer`` edits: control points, vertices, split, merge, snapping,
properties and history records."""

import numpy as np
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.features.base import FeatureHistory
from eranshahr.features.ids import FeatureId, derived_id, feature_id, geometry_salt
from eranshahr.features.partition import Face, PartitionEdge, PartitionLayer
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.features.topology import TopologyError
from eranshahr.mesh.backend import generate_mesh
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import MeshSpec, rectangle_mesh

MESH = rectangle_mesh((0.0, 0.0, 100.0, 100.0), 10, 10)
TOL = 0.01
A = feature_id("polity", "a")
FIELD = MeshField.from_function(MESH, lambda p: 2.0 + np.sin(p[:, 0] / 17.0) + p[:, 1] / 50.0)
WHOLE = float((MESH.triangle_areas * FIELD.values[MESH.triangles].mean(axis=1)).sum())
SOURCE = Source(SourceKind.MODEL, "test")


def _snapshot(layer: PartitionLayer) -> tuple[object, ...]:
    """Everything observable about a layer, to check that a failed edit changed nothing."""
    return (
        layer.ids,
        dict(layer.vertices),
        {
            k: (e.start, e.end, e.snapped, e.curve.control_points.tobytes())
            for k, e in layer.edges.items()
        },
        dict(layer.faces),
        {f: shapely.to_wkb(layer.geometry(f)) for f in layer.ids},
        {f: dict(layer.properties(f)) for f in layer.ids},
    )


def _three_faces() -> PartitionLayer:
    """The 100 m square split by a north-south spline, the western part split again by a
    spline ending at the first one's middle control point."""
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    layer = layer.split_face(
        A, [(30.0, 0.0), (35.0, 25.0), (40.0, 50.0), (50.0, 75.0), (60.0, 100.0)]
    )
    west = layer.ids[layer.locate([(1.0, 50.0)])[0]]
    return layer.split_face(west, [(0.0, 50.0), (20.0, 40.0), (40.0, 50.0)])


def _totals(layer: PartitionLayer) -> tuple[float, float]:
    return sum(layer.area(f) for f in layer.ids), sum(layer.integrate(FIELD).values())


def _face_at(layer: PartitionLayer, xy: tuple[float, float]) -> FeatureId:
    return layer.ids[int(layer.locate([xy])[0])]


BASE = _three_faces()
SPLINE_EDGES = sorted(e for e, edge in BASE.edges.items() if edge.snapped is None)


def test_fixture_shape() -> None:
    assert len(BASE.ids) == 3
    assert len(SPLINE_EDGES) == 3
    assert (40.0, 50.0) in BASE.vertices.values()  # the spline was split at a control point
    area, integral = _totals(BASE)
    assert area == pytest.approx(MESH.area, rel=1e-13)
    assert integral == pytest.approx(WHOLE, rel=1e-12)


# --------------------------------------------------------------- control-point moves

coord = st.integers(-30, 130).map(float)


@given(
    st.lists(
        st.tuples(st.sampled_from(SPLINE_EDGES), st.integers(1, 10), coord, coord),
        min_size=1,
        max_size=4,
    )
)
def test_random_control_point_moves_preserve_totals(
    moves: list[tuple[int, int, float, float]],
) -> None:
    """Completion condition: random interior control-point moves either succeed and keep
    the total area and total integral, or raise ``TopologyError`` and change nothing."""
    layer = BASE
    for eid, raw_index, x, y in moves:
        n = len(layer.edges[eid].curve.control_points)
        if n < 3:
            continue
        index = 1 + (raw_index - 1) % (n - 2)
        before = _snapshot(layer)
        try:
            moved = layer.move_control_point(eid, index, (x, y))
        except TopologyError:
            assert _snapshot(layer) == before
            continue
        assert _snapshot(layer) == before  # the old layer is untouched
        np.testing.assert_array_equal(moved.edges[eid].curve.control_points[index], [x, y])
        area, integral = _totals(moved)
        assert area == pytest.approx(MESH.area, rel=1e-12)
        assert integral == pytest.approx(WHOLE, rel=1e-10)
        for fid in moved.ids:
            assert moved.geometry(fid).is_valid
        layer = moved


@given(
    st.sampled_from(SPLINE_EDGES),
    st.integers(1, 10),
    coord,
    coord,
)
def test_random_insert_and_remove_preserve_totals(eid: int, raw: int, x: float, y: float) -> None:
    n = len(BASE.edges[eid].curve.control_points)
    index = 1 + (raw - 1) % (n - 1)
    try:
        layer = BASE.insert_control_point(eid, index, (x, y))
    except TopologyError:
        return
    assert len(layer.edges[eid].curve.control_points) == n + 1
    assert _totals(layer)[0] == pytest.approx(MESH.area, rel=1e-12)
    back = layer.remove_control_point(eid, index)
    np.testing.assert_array_equal(
        back.edges[eid].curve.control_points, BASE.edges[eid].curve.control_points
    )
    assert _totals(back)[1] == pytest.approx(WHOLE, rel=1e-10)


def test_crossing_move_raises_and_leaves_layer_unchanged() -> None:
    """Completion condition: self-intersecting / crossing edits raise ``TopologyError``
    and the original layer is unchanged."""
    before = _snapshot(BASE)
    long_edge = max(SPLINE_EDGES, key=lambda e: len(BASE.edges[e].curve.control_points))
    with pytest.raises(TopologyError, match="intersect"):  # through the other spline
        BASE.move_control_point(long_edge, 1, (5.0, 45.0))
    with pytest.raises(TopologyError, match="intersect"):  # out of the domain
        BASE.move_control_point(long_edge, 1, (35.0, -5.0))
    pts = BASE.edges[long_edge].curve.control_points
    with pytest.raises(TopologyError):  # coincides with its neighbour
        BASE.move_control_point(long_edge, 1, pts[0])
    assert _snapshot(BASE) == before


@pytest.mark.parametrize("touch", [(10.0, 2.0), (10.0, 5.0)])
def test_an_edge_touching_another_off_a_vertex_is_rejected(touch: tuple[float, float]) -> None:
    """Regression: only the edge-crossing check catches a hole pulled onto the outer
    boundary (the polygons stay valid, a hole may touch its shell at one point)."""
    outer = PartitionEdge(Polyline([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]), 0, 0, "boundary")
    inner = PartitionEdge(Polyline([(2, 2), (4, 2), (4, 4), (2, 4), (2, 2)]), 1, 1)
    w, e = feature_id("polity", "w"), feature_id("polity", "e")
    layer = PartitionLayer(
        {0: (0, 0), 1: (2, 2)},
        {1: outer, 2: inner},
        {w: Face(((1,), (-2,))), e: Face(((2,),))},
        tol=1e-3,
    )
    before = _snapshot(layer)
    with pytest.raises(TopologyError, match=r"edges \d+ and \d+ intersect at"):
        layer.move_control_point(2, 1, touch)
    assert _snapshot(layer) == before


def test_self_intersecting_edge_raises() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    layer = layer.split_face(A, [(50.0, 0.0), (50.0, 30.0), (50.0, 60.0), (50.0, 100.0)])
    eid = max(layer.edges)
    before = _snapshot(layer)
    with pytest.raises(TopologyError, match="itself"):  # folds back along x = 50
        layer.move_control_point(eid, 2, (50.0, 10.0))
    with pytest.raises(TopologyError, match="itself"):  # a loop: 30 -> (70,60) -> (30,40)
        layer.insert_control_point(eid, 2, (70.0, 60.0)).insert_control_point(
            eid, 3, (20.0, 45.0)
        ).insert_control_point(eid, 4, (60.0, 20.0))
    assert _snapshot(layer) == before


def test_control_point_index_and_snapped_errors() -> None:
    eid = SPLINE_EDGES[0]
    n = len(BASE.edges[eid].curve.control_points)
    for bad in (0, n - 1, n, -1):
        with pytest.raises(ValueError, match="interior"):
            BASE.move_control_point(eid, bad, (1.0, 1.0))
    with pytest.raises(ValueError, match="interior"):
        BASE.remove_control_point(eid, 0)
    with pytest.raises(ValueError, match="cannot insert"):
        BASE.insert_control_point(eid, 0, (1.0, 1.0))
    with pytest.raises(ValueError, match="finite"):
        BASE.move_control_point(eid, 1, (np.nan, 1.0))
    with pytest.raises(KeyError):
        BASE.move_control_point(999, 1, (1.0, 1.0))
    boundary = BASE.boundary_edges()[0]
    with pytest.raises(TopologyError, match="snapped"):
        BASE.move_control_point(boundary, 1, (1.0, 1.0))


def test_neighbour_is_unaffected_by_a_move() -> None:
    eid = SPLINE_EDGES[0]
    left, right = BASE.edge_faces(eid)
    others = [f for f in BASE.ids if f not in (left, right)]
    pts = BASE.edges[eid].curve.control_points
    mid = (pts[0] + pts[-1]) / 2.0
    moved = BASE.move_control_point(eid, 1, mid + np.array([0.5, 0.5]))
    for fid in others:
        assert moved.geometry(fid) is BASE.geometry(fid)  # reused, not rebuilt


# --------------------------------------------------------------------- move_vertex


def test_move_interior_vertex() -> None:
    [vid] = [v for v, xy in BASE.vertices.items() if xy == (40.0, 50.0)]
    moved = BASE.move_vertex(vid, (43.0, 52.0))
    assert moved.vertices[vid] == (43.0, 52.0)
    for edge in moved.edges.values():
        if edge.start == vid:
            np.testing.assert_array_equal(edge.curve.control_points[0], (43.0, 52.0))
        if edge.end == vid:
            np.testing.assert_array_equal(edge.curve.control_points[-1], (43.0, 52.0))
    area, integral = _totals(moved)
    assert area == pytest.approx(MESH.area, rel=1e-12)
    assert integral == pytest.approx(WHOLE, rel=1e-10)
    before = _snapshot(BASE)
    with pytest.raises(TopologyError):  # across the boundary
        BASE.move_vertex(vid, (120.0, 50.0))
    with pytest.raises(TopologyError):  # onto another edge
        BASE.move_vertex(vid, (0.0, 50.0))
    assert _snapshot(BASE) == before
    with pytest.raises(KeyError):
        BASE.move_vertex(999, (1.0, 1.0))


def _boundary_coords(layer: PartitionLayer) -> np.ndarray:
    pts = np.concatenate([layer.edge_polyline(e) for e in layer.boundary_edges()])
    return np.unique(pts, axis=0)


def test_boundary_vertex_slides_to_the_nearest_boundary_node() -> None:
    [vid] = [v for v, xy in BASE.vertices.items() if xy == (30.0, 0.0)]
    moved = BASE.move_vertex(vid, (52.0, 0.004))
    assert moved.vertices[vid] == (50.0, 0.0)
    # the domain is unchanged exactly: the same boundary points, the same area
    np.testing.assert_array_equal(_boundary_coords(moved), _boundary_coords(BASE))
    assert moved.domain().equals(BASE.domain())
    area, integral = _totals(moved)
    assert area == pytest.approx(MESH.area, rel=1e-13)
    assert integral == pytest.approx(WHOLE, rel=1e-10)
    # sliding back
    back = moved.move_vertex(vid, (30.0, 0.0))
    assert back.vertices[vid] == (30.0, 0.0)
    for fid in BASE.ids:
        assert back.area(fid) == pytest.approx(BASE.area(fid), rel=1e-12)


def test_boundary_vertex_slides_around_a_corner() -> None:
    [vid] = [v for v, xy in BASE.vertices.items() if xy == (60.0, 100.0)]
    moved = BASE.move_vertex(vid, (0.004, 97.0))
    assert moved.vertices[vid] == (0.0, 100.0)
    assert _totals(moved)[0] == pytest.approx(MESH.area, rel=1e-13)


def test_boundary_vertex_cannot_leave_or_pass_another_vertex() -> None:
    [vid] = [v for v, xy in BASE.vertices.items() if xy == (30.0, 0.0)]
    before = _snapshot(BASE)
    with pytest.raises(ValueError, match="boundary"):
        BASE.move_vertex(vid, (30.0, 5.0))
    with pytest.raises(TopologyError, match="past the next vertex"):
        BASE.move_vertex(vid, (0.0, 70.0))  # beyond the vertex at (0, 50)
    assert _snapshot(BASE) == before


def test_single_vertex_loop_slides_by_rotation() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    moved = layer.move_vertex(0, (70.0, 0.0))
    assert moved.vertices == {0: (70.0, 0.0)}
    assert moved.geometry(A).equals(layer.geometry(A))
    np.testing.assert_array_equal(_boundary_coords(moved), _boundary_coords(layer))


# -------------------------------------------------------------------------- split


def test_split_at_spline_control_point_keeps_neighbour_exactly() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    layer = layer.split_face(A, [(30.0, 0.0), (35.0, 25.0), (40.0, 50.0), (60.0, 100.0)])
    east = _face_at(layer, (95.0, 50.0))
    west = _face_at(layer, (5.0, 50.0))
    split = layer.split_face(west, [(0.0, 20.0), (35.0, 25.0)])
    assert split.area(east) == layer.area(east)
    assert split.geometry(east).equals(layer.geometry(east))
    assert len(split.ids) == 3


def test_split_on_polyline_inserts_a_vertex() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    out = layer.split_face(A, [(33.3, 0.0), (66.6, 100.0)])
    assert (33.3, 0.0) in out.vertices.values()
    assert (66.6, 100.0) in out.vertices.values()
    assert _totals(out)[0] == pytest.approx(MESH.area, rel=1e-12)


def test_split_snaps_ends_within_tol() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    out = layer.split_face(A, [(30.004, -0.003), (60.0, 100.006)])
    assert {(30.0, 0.0), (60.0, 100.0)} <= set(out.vertices.values())
    edge = out.edges[max(out.edges)]
    np.testing.assert_array_equal(edge.curve.control_points[[0, -1]], [(30, 0), (60, 100)])


def test_split_errors() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    before = _snapshot(layer)
    with pytest.raises(ValueError, match="not within"):
        layer.split_face(A, [(30.0, 5.0), (60.0, 100.0)])
    with pytest.raises(TopologyError):  # leaves the face
        layer.split_face(A, [(30.0, 0.0), (50.0, -20.0), (60.0, 0.0)])
    with pytest.raises(TopologyError):  # both ends on the same vertex
        layer.split_face(A, [(0.0, 0.0), (50.0, 50.0), (0.0, 0.0)])
    with pytest.raises(TopologyError):  # crosses the boundary
        layer.split_face(A, [(30.0, 0.0), (50.0, 120.0), (60.0, 0.0)])
    with pytest.raises(ValueError, match="path must have shape"):
        layer.split_face(A, [(30.0, 0.0)])
    with pytest.raises(KeyError):
        layer.split_face(feature_id("polity", "z"), [(30.0, 0.0), (60.0, 100.0)])
    with pytest.raises(ValueError, match="differ"):
        layer.split_face(A, [(30.0, 0.0), (60.0, 100.0)], ids=(A, A))
    assert _snapshot(layer) == before
    # crossing an existing interior edge
    with pytest.raises(TopologyError, match="intersect"):
        BASE.split_face(_face_at(BASE, (95.0, 50.0)), [(100.0, 10.0), (20.0, 60.0), (100.0, 90.0)])


def test_split_with_explicit_ids_and_properties() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL).with_properties(A, {"pop": 5.0})
    left, right = feature_id("polity", "l"), feature_id("polity", "r")
    out = layer.split_face(A, [(30.0, 0.0), (60.0, 100.0)], ids=(left, right))
    assert out.ids == (left, right)
    assert out.properties(left) == out.properties(right) == {"pop": 5.0}
    assert out.locate([(1.0, 50.0)])[0] == out.ids.index(left)
    out2 = layer.split_face(
        A, [(30.0, 0.0), (60.0, 100.0)], ids=(left, right), properties=({"pop": 1}, {})
    )
    assert out2.properties(left) == {"pop": 1.0}
    assert out2.properties(right) == {}
    with pytest.raises(ValueError, match="exists"):
        out.split_face(left, [(0.0, 50.0), (31.0, 3.3)], ids=(right, A))


# ---------------------------------------------------------------- holes and merging


def _ring_world() -> tuple[PartitionLayer, dict[str, FeatureId]]:
    """The square split at x = 50 into w and e; then a rectangle-ish loop is cut out of
    each against x = 50 (c from e, d from w), leaving es and ws, which together surround
    c and d. Splines round the loops' corners."""
    ids = {k: feature_id("polity", k) for k in ("w", "e", "c", "d", "ws", "es")}
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    layer = layer.split_face(
        A, [(50.0, 0.0), (50.0, 30.0), (50.0, 70.0), (50.0, 100.0)], ids=(ids["w"], ids["e"])
    )
    layer = layer.split_face(
        ids["e"],
        [(50.0, 30.0), (80.0, 30.0), (80.0, 70.0), (50.0, 70.0)],
        ids=(ids["c"], ids["es"]),
    )
    layer = layer.split_face(
        ids["w"],
        [(50.0, 30.0), (20.0, 30.0), (20.0, 70.0), (50.0, 70.0)],
        ids=(ids["ws"], ids["d"]),
    )
    return layer, ids


def test_merge_creates_a_hole_and_merging_it_away() -> None:
    layer, ids = _ring_world()
    assert set(layer.ids) == {ids["c"], ids["d"], ids["es"], ids["ws"]}
    assert layer.area(ids["c"]) == pytest.approx(layer.area(ids["d"]), rel=1e-12)  # mirror
    assert 900 < layer.area(ids["c"]) < 1500
    inner = layer.area(ids["c"]) + layer.area(ids["d"])
    ring = layer.merge_faces(ids["ws"], ids["es"])
    surround = derived_id((ids["ws"], ids["es"]), "merge")
    assert set(ring.ids) == {ids["c"], ids["d"], surround}
    assert len(ring.faces[surround].rings) == 2  # outer ring + the hole around c and d
    assert ring.area(surround) == pytest.approx(10_000 - inner, rel=1e-12)
    assert ring.geometry(surround).interiors[0].is_ccw is False
    assert _totals(ring)[1] == pytest.approx(WHOLE, rel=1e-10)
    island = ring.merge_faces(ids["c"], ids["d"], new_id=feature_id("polity", "island"))
    assert island.adjacency()[feature_id("polity", "island")] == frozenset({surround})
    everything = island.merge_faces(surround, feature_id("polity", "island"))
    [fid] = everything.ids
    assert len(everything.faces[fid].rings) == 1
    assert everything.area(fid) == pytest.approx(10_000.0)
    assert everything.geometry(fid).equals(shapely.box(0, 0, 100, 100))
    assert everything.boundary_edges() == tuple(sorted(everything.edges))
    # vertices left without edges are removed; degree-2 vertices on the boundary stay
    used = {v for e in everything.edges.values() for v in (e.start, e.end)}
    assert set(everything.vertices) == used


def test_split_between_two_points_of_a_hole() -> None:
    layer, ids = _ring_world()
    ring = layer.merge_faces(ids["ws"], ids["es"], new_id=feature_id("polity", "s"))
    s = feature_id("polity", "s")
    # (20, 30) and (80, 30) are interior control points of the hole's spline edges
    cup = ring.split_face(s, [(20.0, 30.0), (30.0, 15.0), (70.0, 15.0), (80.0, 30.0)])
    assert len(cup.ids) == 4
    small = cup.ids[cup.locate([(50.0, 22.0)])[0]]
    big = cup.ids[cup.locate([(5.0, 5.0)])[0]]
    assert len(cup.faces[small].rings) == 1
    assert len(cup.faces[big].rings) == 2
    assert _totals(cup)[0] == pytest.approx(10_000.0, rel=1e-12)
    assert _totals(cup)[1] == pytest.approx(WHOLE, rel=1e-10)
    with pytest.raises(TopologyError, match="different rings"):
        ring.split_face(s, [(20.0, 30.0), (0.0, 50.0)])


def test_merge_where_the_faces_also_touch_at_a_vertex_gives_a_pinched_hole() -> None:
    """Regression: the merged boundary passes (50, 0) twice (outer ring and the hole
    around c touch there); it is split into a shell and a hole, a valid polygon."""
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    layer = layer.split_face(A, [(50.0, 0.0), (50.0, 100.0)])
    east = _face_at(layer, (90.0, 50.0))
    [cut] = [e for e, edge in layer.edges.items() if edge.snapped is None]
    layer = layer.insert_control_point(cut, 1, (50.0, 30.0))
    layer = layer.split_face(east, [(50.0, 0.0), (70.0, 15.0), (50.0, 30.0)])
    c, w, e = (_face_at(layer, xy) for xy in [(55.0, 15.0), (10.0, 90.0), (90.0, 90.0)])
    merged = layer.merge_faces(w, e)
    m = derived_id((w, e), "merge")
    assert set(merged.ids) == {c, m}
    assert len(merged.faces[m].rings) == 2
    geom = merged.geometry(m)
    assert geom.is_valid
    assert geom.equals(shapely.box(0, 0, 100, 100).difference(merged.geometry(c)))
    assert merged.adjacency()[m] == frozenset({c})
    assert _totals(merged)[0] == pytest.approx(10_000.0, rel=1e-12)
    assert _totals(merged)[1] == pytest.approx(WHOLE, rel=1e-10)


def test_merge_back_restores_the_face() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    split = layer.split_face(A, [(30.0, 0.0), (40.0, 50.0), (60.0, 100.0)])
    merged = split.merge_faces(*split.ids, new_id=A)
    assert merged.ids == (A,)
    assert merged.geometry(A).equals(layer.geometry(A))
    assert merged.area(A) == pytest.approx(layer.area(A), rel=1e-14)


LAKE_MESH = generate_mesh(
    MeshSpec(
        [(0, 0), (100, 0), (100, 100), (0, 100)],
        holes=[[(40, 40), (60, 40), (60, 60), (40, 60)]],
        size=10.0,
    )
)


def test_cut_face_divides_an_annulus_around_a_mesh_hole() -> None:
    """Regression: no single split joins the outer ring to a hole; two paths at once
    leave the lake bordered by two faces that both reach the outer boundary."""
    layer = PartitionLayer.from_mesh(LAKE_MESH, A, tol=TOL)
    with pytest.raises(TopologyError, match="cut_face"):
        layer.split_face(A, [(50.0, 0.0), (50.0, 40.0)])
    paths = [[(50.0, 0.0), (50.0, 40.0)], [(50.0, 60.0), (50.0, 80.0), (50.0, 100.0)]]
    out = layer.cut_face(A, paths)
    salt = "|".join(geometry_salt(np.array(p, dtype=float)) for p in paths)
    left, right = (derived_id(A, "cut", k, salt=salt) for k in (0, 1))
    assert out.ids == tuple(sorted((left, right)))
    assert _face_at(out, (10.0, 50.0)) == left  # left of the first, northbound path
    assert _face_at(out, (90.0, 50.0)) == right
    for f in out.ids:
        assert len(out.faces[f].rings) == 1  # each wraps half the lake into its outer ring
        assert out.geometry(f).is_valid
        assert out.adjacency()[f] == frozenset(set(out.ids) - {f})
    lake = shapely.box(40, 40, 60, 60)
    assert out.geometry(left).equals(shapely.box(0, 0, 50, 100).difference(lake))
    assert out.area(left) == pytest.approx(4800.0, rel=1e-12)
    assert sum(out.area(f) for f in out.ids) == pytest.approx(9600.0, rel=1e-12)
    assert out.domain().equals(layer.domain())
    # and merging the halves restores the annulus
    back = out.merge_faces(left, right, new_id=A)
    assert len(back.faces[A].rings) == 2
    assert back.geometry(A).equals(layer.geometry(A))


def test_cut_face_with_one_path_matches_split_face() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    path = [(30.0, 0.0), (40.0, 50.0), (60.0, 100.0)]
    ids = (feature_id("polity", "l"), feature_id("polity", "r"))
    cut = layer.cut_face(A, [path], ids=ids, properties=({"pop": 1.0}, {}))
    split = layer.split_face(A, path, ids=ids, properties=({"pop": 1.0}, {}))
    assert {f: face.edge_ids for f, face in cut.faces.items()} == {
        f: face.edge_ids for f, face in split.faces.items()
    }
    assert cut.properties(ids[0]) == {"pop": 1.0}
    for f in ids:
        assert cut.geometry(f).equals(split.geometry(f))


def test_cut_face_errors() -> None:
    layer = PartitionLayer.from_mesh(LAKE_MESH, A, tol=TOL)
    before = _snapshot(layer)
    with pytest.raises(ValueError, match="at least one path"):
        layer.cut_face(A, [])
    with pytest.raises(ValueError, match="path 1 must have shape"):
        layer.cut_face(A, [[(50.0, 0.0), (50.0, 40.0)], [(50.0, 60.0)]])
    with pytest.raises(ValueError, match="not within"):
        layer.cut_face(A, [[(50.0, 5.0), (50.0, 40.0)]])
    with pytest.raises(TopologyError, match="slit"):  # one outer-to-hole path: no split
        layer.cut_face(A, [[(50.0, 0.0), (50.0, 40.0)]])
    with pytest.raises(TopologyError, match="same vertex"):
        layer.cut_face(A, [[(0.0, 0.0), (20.0, 20.0), (0.0, 0.0)]])
    with pytest.raises(TopologyError, match="cross"):  # the two paths cross
        layer.cut_face(A, [[(30.0, 0.0), (60.0, 50.0)], [(70.0, 0.0), (40.0, 50.0)]])
    with pytest.raises(TopologyError):  # three parts
        layer.cut_face(
            A,
            [
                [(50.0, 0.0), (50.0, 40.0)],
                [(50.0, 60.0), (50.0, 100.0)],
                [(0.0, 10.0), (10.0, 0.0)],
            ],
        )
    with pytest.raises(KeyError):
        layer.cut_face(feature_id("polity", "z"), [[(50.0, 0.0), (50.0, 40.0)]])
    assert _snapshot(layer) == before


def test_merge_errors() -> None:
    layer, ids = _ring_world()
    before = _snapshot(layer)
    with pytest.raises(ValueError, match="itself"):
        layer.merge_faces(ids["c"], ids["c"])
    with pytest.raises(KeyError):
        layer.merge_faces(ids["c"], feature_id("polity", "zz"))
    with pytest.raises(ValueError, match="exists"):
        layer.merge_faces(ids["c"], ids["d"], new_id=ids["ws"])
    ring = layer.merge_faces(ids["ws"], ids["es"], new_id=feature_id("polity", "s"))
    island = ring.merge_faces(ids["c"], ids["d"])
    with pytest.raises(TopologyError, match="share no edge"):  # touch at vertices only
        layer.merge_faces(ids["c"], ids["ws"])
    assert island is not ring
    assert _snapshot(layer) == before


def test_merge_keeps_properties_of_first() -> None:
    layer, ids = _ring_world()
    layer = layer.with_properties(ids["c"], {"pop": 1.0}).with_properties(ids["d"], {"pop": 2.0})
    merged = layer.merge_faces(ids["d"], ids["c"])
    assert merged.properties(derived_id((ids["c"], ids["d"]), "merge")) == {"pop": 2.0}


# --------------------------------------------------------------------------- snap


RIVER = np.array([(j * 11 + 5, (j + 1) * 11 + 5) for j in range(10)])  # the line x = 50
TAGGED = MESH.with_tags({"river": RIVER, "pond": [(25, 26), (26, 37), (36, 37), (25, 36)]})


def test_snap_edge_to_a_river() -> None:
    layer = PartitionLayer.from_mesh(TAGGED, A, tol=TOL)
    layer = layer.split_face(A, [(48.0, 0.0), (53.0, 50.0), (49.0, 100.0)])
    eid = max(layer.edges)
    snapped = layer.snap_edge(eid, TAGGED, "river")
    edge = snapped.edges[eid]
    assert edge.snapped == "river"
    assert isinstance(edge.curve, Polyline)
    np.testing.assert_array_equal(edge.curve.control_points[:, 0], 50.0)
    assert snapped.vertices[edge.start] == (50.0, 0.0)
    assert snapped.vertices[edge.end] == (50.0, 100.0)
    for fid in snapped.ids:
        assert snapped.area(fid) == pytest.approx(5_000.0)
    assert _totals(snapped)[1] == pytest.approx(
        float((TAGGED.triangle_areas * FIELD.values[TAGGED.triangles].mean(axis=1)).sum()),
        rel=1e-10,
    )
    with pytest.raises(TopologyError, match="snapped"):
        snapped.move_control_point(eid, 1, (40.0, 10.0))
    with pytest.raises(TopologyError, match="snapped"):
        snapped.move_vertex(edge.start, (40.0, 0.0))


def test_snap_loop_edge_to_a_closed_tag() -> None:
    lake = feature_id("polity", "lake")
    outer = PartitionLayer.from_mesh(TAGGED, A, tol=TOL)
    loop = CatmullRom([(31.0, 21.0), (39.0, 21.0), (39.0, 29.0), (31.0, 29.0), (31.0, 21.0)])
    from eranshahr.features.partition import Face, PartitionEdge

    vertices = {**outer.vertices, 1: (31.0, 21.0)}
    edges = {**outer.edges, 2: PartitionEdge(loop, 1, 1)}
    layer = PartitionLayer(vertices, edges, {A: Face(((1,), (-2,))), lake: Face(((2,),))}, tol=TOL)
    snapped = layer.snap_edge(2, TAGGED, "pond")
    assert snapped.area(lake) == pytest.approx(100.0)
    assert snapped.edge_faces(2) == (lake, A)
    assert snapped.vertices[1] == (30.0, 20.0)


def test_snap_errors() -> None:
    layer = PartitionLayer.from_mesh(TAGGED, A, tol=TOL)
    with pytest.raises(TopologyError, match="boundary"):
        layer.snap_edge(1, TAGGED, "river")
    split = layer.split_face(A, [(48.0, 0.0), (53.0, 50.0), (49.0, 100.0)])
    eid = max(split.edges)
    with pytest.raises(KeyError):
        split.snap_edge(eid, TAGGED, "canal")
    with pytest.raises(KeyError):
        split.snap_edge(999, TAGGED, "river")
    broken = TAGGED.with_tags({"river": RIVER[[0, 1, 2, 7, 8, 9]]})
    with pytest.raises(TopologyError, match="no chain"):
        split.snap_edge(eid, broken, "river")
    # a tag that ends inside the domain cannot hold a boundary vertex
    short = TAGGED.with_tags({"river": RIVER[2:]})
    with pytest.raises((TopologyError, ValueError)):
        split.snap_edge(eid, short, "river")


# ----------------------------------------------------------- properties and history


def test_with_properties() -> None:
    out = BASE.with_properties(BASE.ids[0], {"pop": 7})
    assert out.properties(BASE.ids[0]) == {"pop": 7.0}
    assert BASE.properties(BASE.ids[0]) == {}
    assert out.with_properties(BASE.ids[0], {}).properties(BASE.ids[0]) == {}
    with pytest.raises(KeyError):
        BASE.with_properties(feature_id("polity", "zz"), {})
    with pytest.raises(ValueError, match="finite"):
        BASE.with_properties(BASE.ids[0], {"pop": float("nan")})


def test_history_records_edits() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    history = FeatureHistory.start(0.0, layer, SOURCE)
    split = layer.split_face(A, [(30.0, 0.0), (40.0, 50.0), (60.0, 100.0)])
    history = history.record_edit(split, 10.0, SOURCE, "split")
    change = history.changes[-1]
    assert set(change.added) == set(split.ids)
    assert change.removed == (A,)
    vid = next(v for v, xy in split.vertices.items() if xy == (30.0, 0.0))
    moved = split.move_vertex(vid, (40.0, 0.0))
    history = history.record_edit(moved, 20.0, SOURCE, "move_vertex")
    assert history.changes[-1].modified == split.ids  # both neighbours changed
    eid = max(moved.edges)
    bent = moved.move_control_point(eid, 1, (45.0, 50.0))
    history = history.record_edit(bent, 30.0, SOURCE, "move_control_point")
    assert history.changes[-1].modified == moved.ids
    renamed = bent.with_properties(bent.ids[0], {"pop": 1.0})
    history = history.record_edit(renamed, 40.0, SOURCE, "properties")
    assert history.changes[-1].modified == (bent.ids[0],)
    assert history.at(15.0) is split
    assert [c.operation for c in history.changes_of(bent.ids[0])] == [
        "split",
        "move_vertex",
        "move_control_point",
        "properties",
    ]


def test_edits_are_deterministic() -> None:
    a, b = _three_faces(), _three_faces()
    assert a.ids == b.ids
    assert dict(a.vertices) == dict(b.vertices)
    for fid in a.ids:
        assert shapely.to_wkb(a.geometry(fid)) == shapely.to_wkb(b.geometry(fid))
