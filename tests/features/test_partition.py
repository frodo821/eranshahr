"""Tests for ``eranshahr.features.partition``: construction, validation and queries.

Edits (moves, splits, merges, snapping, history) are in ``test_partition_edits.py``.
"""

from collections.abc import Callable

import numpy as np
import pytest
import shapely

from eranshahr.features.base import FeatureLayer, feature_kind
from eranshahr.features.cut import cut_weights
from eranshahr.features.ids import FeatureId, derived_id, feature_id, geometry_salt
from eranshahr.features.partition import Face, PartitionEdge, PartitionLayer
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.features.topology import TopologyError
from eranshahr.mesh.backend import generate_mesh
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh, MeshSpec, rectangle_mesh

MESH = rectangle_mesh((0.0, 0.0, 100.0, 100.0), 10, 10)
TOL = 0.01
A = feature_id("polity", "a")
W = feature_id("polity", "west")
E = feature_id("polity", "east")


def _two_halves(
    *,
    middle: tuple[float, float] = (5.0, 5.0),
    east_snapped: str | None = "boundary",
    faces: dict[FeatureId, Face] | None = None,
) -> PartitionLayer:
    """The square [0, 10]² cut by a spline from (5, 0) to (5, 10): W (left) and E."""
    v = {0: (5.0, 0.0), 1: (5.0, 10.0)}
    edges = {
        1: PartitionEdge(
            Polyline([(5, 0), (10, 0), (10, 10), (5, 10)]), 0, 1, snapped=east_snapped
        ),
        2: PartitionEdge(Polyline([(5, 10), (0, 10), (0, 0), (5, 0)]), 1, 0, snapped="boundary"),
        3: PartitionEdge(CatmullRom([(5, 0), middle, (5, 10)]), 0, 1),
    }
    if faces is None:
        faces = {W: Face(((2, 3),)), E: Face(((1, -3),))}
    return PartitionLayer(v, edges, faces, tol=1e-3)


# ---------------------------------------------------------------------- construction


def test_from_mesh_single_face() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    assert layer.ids == (A,)
    assert layer.kind == "partition"
    assert layer.tol == TOL
    assert dict(layer.vertices) == {0: (0.0, 0.0)}  # node 0 is the loop's lowest index
    [(eid, edge)] = layer.edges.items()
    assert eid == 1
    assert (edge.start, edge.end, edge.snapped) == (0, 0, "boundary")
    assert isinstance(edge.curve, Polyline)
    assert len(edge.curve.control_points) == 41  # 40 boundary nodes + the repeated vertex
    assert layer.faces[A] == Face(((1,),))
    assert layer.area(A) == pytest.approx(MESH.area, rel=1e-15)
    assert layer.perimeter(A) == pytest.approx(400.0)
    assert layer.boundary_edges() == (1,)
    assert layer.edge_faces(1) == (A, None)
    assert dict(layer.adjacency()) == {A: frozenset()}
    assert layer.domain().equals(shapely.box(0, 0, 100, 100))
    assert layer.properties(A) == {}


def test_from_mesh_with_holes(mesh_backend_name: str) -> None:
    hole = [(4e4, 4e4), (6e4, 4e4), (6e4, 6e4), (4e4, 6e4)]
    spec = MeshSpec([(0, 0), (1e5, 0), (1e5, 1e5), (0, 1e5)], holes=[hole], size=1e4)
    mesh = generate_mesh(spec, mesh_backend_name)
    layer = PartitionLayer.from_mesh(mesh, A, tol=1.0)
    face = layer.faces[A]
    assert len(face.rings) == 2
    assert layer.boundary_edges() == (1, 2)
    assert layer.area(A) == pytest.approx(mesh.area, rel=1e-12)
    assert layer.geometry(A).equals(spec.polygon)
    for k, loop in enumerate(mesh.boundary_loops):
        assert layer.vertices[k] == tuple(mesh.nodes[loop.min()])


def test_from_ring_any_orientation() -> None:
    cw = [(0.0, 0.0), (0.0, 3.0), (4.0, 3.0), (4.0, 0.0)]
    for ring in (cw, cw[::-1], [*cw, cw[0]]):
        layer = PartitionLayer.from_ring(ring, A, tol=1e-3)
        assert layer.area(A) == pytest.approx(12.0)
        assert layer.vertices[0] == ring[0]
        assert layer.edges[1].snapped == "boundary"
    with pytest.raises(ValueError, match="at least 3"):
        PartitionLayer.from_ring([(0, 0), (1, 0)], A, tol=1e-3)


def test_hand_built_layer_queries() -> None:
    layer = _two_halves()
    assert layer.ids == (E, W)
    assert layer.area(W) == pytest.approx(50.0)
    assert layer.area(E) == pytest.approx(50.0)
    assert layer.edge_faces(3) == (W, E)
    assert layer.edge_faces(1) == (E, None)
    assert layer.edge_faces(2) == (W, None)
    assert layer.boundary_edges() == (1, 2)
    assert layer.shared_edges(W, E) == (3,) == layer.shared_edges(E, W)
    assert dict(layer.adjacency()) == {W: frozenset({E}), E: frozenset({W})}
    assert layer.perimeter(W) == pytest.approx(30.0)
    assert layer.domain().equals(shapely.box(0, 0, 10, 10))
    np.testing.assert_array_equal(layer.edge_polyline(3)[[0, -1]], [(5, 0), (5, 10)])
    # on the shared edge: the face with the lower index (E is ids[0])
    np.testing.assert_array_equal(
        layer.locate([(2, 2), (8, 8), (5, 5), (11, 5), (5, 0)]), [1, 0, 0, -1, 0]
    )
    assert layer.locate(np.empty((0, 2))).shape == (0,)


def test_curved_edge_polygons_share_the_edge_polyline_exactly() -> None:
    layer = _two_halves(middle=(7.0, 5.0))
    line = layer.edge_polyline(3)
    assert len(line) > 3
    west = shapely.get_coordinates(layer.geometry(W).exterior)
    east = shapely.get_coordinates(layer.geometry(E).exterior)
    for p in line:
        assert np.any(np.all(west == p, axis=1))
        assert np.any(np.all(east == p, axis=1))
    assert layer.area(W) + layer.area(E) == pytest.approx(100.0, rel=1e-14)
    assert not shapely.relate_pattern(layer.geometry(W), layer.geometry(E), "T********")
    assert not line.flags.writeable


def test_is_a_feature_layer_and_registered_kind() -> None:
    layer = _two_halves()
    assert isinstance(layer, FeatureLayer)
    assert feature_kind("partition").layer_type is PartitionLayer
    assert shapely.get_type_id(layer.geometry(W)) == 3


def test_unknown_ids_raise_key_error() -> None:
    layer = _two_halves()
    missing = feature_id("polity", "nowhere")
    for call in (
        lambda: layer.geometry(missing),
        lambda: layer.properties(missing),
        lambda: layer.area(missing),
        lambda: layer.perimeter(missing),
        lambda: layer.shared_edges(W, missing),
        lambda: layer.edge_faces(99),
        lambda: layer.edge_polyline(99),
    ):
        with pytest.raises(KeyError):
            call()


def test_read_access_is_read_only() -> None:
    layer = _two_halves()
    with pytest.raises(TypeError):
        layer.faces[W] = Face(((1,),))  # type: ignore[index]
    with pytest.raises(TypeError):
        layer.edges[9] = layer.edges[1]  # type: ignore[index]
    with pytest.raises(TypeError):
        layer.vertices[5] = (0.0, 0.0)  # type: ignore[index]


# ------------------------------------------------------------------------ validation


def test_gap_is_rejected() -> None:
    with pytest.raises(TopologyError, match="gap"):
        _two_halves(east_snapped=None)


def test_crossing_edge_is_rejected() -> None:
    with pytest.raises(TopologyError, match="intersect"):
        _two_halves(middle=(12.0, 5.0))


def test_ring_errors_are_rejected() -> None:
    with pytest.raises(TopologyError):  # same direction twice
        _two_halves(faces={W: Face(((2, 3),)), E: Face(((1, 3),))})
    with pytest.raises(TopologyError, match="does not end"):
        _two_halves(faces={W: Face(((2, 3),)), E: Face(((1,), (-3,)))})
    with pytest.raises(TopologyError, match="missing edge"):
        _two_halves(faces={W: Face(((2, 3),)), E: Face(((1, -9),))})
    with pytest.raises(TopologyError, match="not used"):
        _two_halves(faces={W: Face(((2, 3),))})
    with pytest.raises(TopologyError, match="counter-clockwise"):
        _two_halves(faces={W: Face(((-3, -2),)), E: Face(((3, -1),))})


def test_overlapping_faces_are_rejected() -> None:
    outer = PartitionEdge(Polyline([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]), 0, 0, "boundary")
    inner = PartitionEdge(Polyline([(2, 2), (4, 2), (4, 4), (2, 4), (2, 2)]), 1, 1, "boundary")
    with pytest.raises(TopologyError, match="overlap"):
        PartitionLayer(
            {0: (0, 0), 1: (2, 2)},
            {1: outer, 2: inner},
            {W: Face(((1,),)), E: Face(((2,),))},
            tol=1e-3,
        )
    # as a hole it is fine: the island face fills it
    layer = PartitionLayer(
        {0: (0, 0), 1: (2, 2)},
        {1: outer, 2: PartitionEdge(inner.curve, 1, 1)},
        {W: Face(((1,), (-2,))), E: Face(((2,),))},
        tol=1e-3,
    )
    assert layer.area(W) == pytest.approx(96.0)
    assert layer.edge_faces(2) == (E, W)


def test_bad_ids_and_references_are_rejected() -> None:
    good = _two_halves()
    v, e, f = dict(good.vertices), dict(good.edges), dict(good.faces)
    with pytest.raises(TopologyError):
        PartitionLayer({**v, -1: (3.0, 3.0)}, e, f, tol=1e-3)
    with pytest.raises(TopologyError):
        PartitionLayer(v, {0 if k == 3 else k: x for k, x in e.items()}, f, tol=1e-3)
    with pytest.raises(TopologyError, match="not the end of any edge"):
        PartitionLayer({**v, 7: (3.0, 3.0)}, e, f, tol=1e-3)
    with pytest.raises(TopologyError, match="same coordinates"):
        PartitionLayer({**v, 7: (5.0, 0.0)}, e, f, tol=1e-3)
    with pytest.raises(TopologyError, match="does not exist"):
        PartitionLayer({0: v[0]}, e, f, tol=1e-3)
    moved = {0: (5.0, 0.5), 1: v[1]}
    with pytest.raises(TopologyError, match="exactly at vertex"):
        PartitionLayer(moved, e, f, tol=1e-3)
    with pytest.raises(ValueError, match="invalid feature id"):
        PartitionLayer(v, e, {FeatureId("not an id"): f[W], E: f[E]}, tol=1e-3)
    with pytest.raises(ValueError, match="tol must be positive"):
        PartitionLayer(v, e, f, tol=0.0)
    with pytest.raises(ValueError, match="unknown face"):
        PartitionLayer(v, e, f, tol=1e-3, properties={A: {"x": 1.0}})


def test_properties_are_frozen() -> None:
    good = _two_halves()
    layer = PartitionLayer(
        good.vertices, good.edges, good.faces, tol=1e-3, properties={W: {"pop": 3}}
    )
    assert layer.properties(W) == {"pop": 3.0}
    assert layer.properties(E) == {}
    with pytest.raises(TypeError):
        layer.properties(W)["pop"] = 4.0  # type: ignore[index]


# -------------------------------------------------------------------- integration


def _whole(field: MeshField) -> float:
    mesh = field.mesh
    return float((mesh.triangle_areas * field.values[mesh.triangles].mean(axis=1)).sum())


def test_integrate_matches_cut_weights_per_face() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    layer = layer.split_face(A, [(30.0, 0.0), (45.0, 55.0), (60.0, 100.0)])
    field = MeshField.from_function(MESH, lambda p: 1.0 + np.sin(p[:, 0] / 13.0) * p[:, 1])
    got = layer.integrate(field)
    assert tuple(got) == layer.ids
    for fid in layer.ids:
        want = float(cut_weights(MESH, layer.geometry(fid)) @ field.values)
        assert got[fid] == pytest.approx(want, rel=1e-13)


def test_sum_of_face_integrals_equals_whole_mesh_integral(
    make_square_mesh: Callable[[float], Mesh],
) -> None:
    """Completion condition: ``from_mesh`` + several ``split_face`` give face integrals
    summing to ``field.integrate()`` (relative 1e-10), on every backend."""
    mesh = make_square_mesh(7_000.0)
    layer = PartitionLayer.from_mesh(mesh, A, tol=1.0)
    layer = layer.split_face(A, [(31_000.0, 0.0), (45_000.0, 52_000.0), (61_000.0, 1e5)])
    west = layer.ids[layer.locate([(1.0, 50_000.0)])[0]]
    layer = layer.split_face(west, [(0.0, 40_000.0), (20_000.0, 30_000.0), (45_000.0, 52_000.0)])
    east = layer.ids[layer.locate([(99_000.0, 50_000.0)])[0]]
    layer = layer.split_face(
        east, [(45_000.0, 52_000.0), (70_000.0, 60_000.0), (85_000.0, 45_000.0), (1e5, 47_123.0)]
    )
    corner = layer.ids[layer.locate([(99_000.0, 99_000.0)])[0]]
    layer = layer.split_face(corner, [(80_000.0, 1e5), (90_000.0, 80_000.0), (1e5, 70_000.0)])
    assert len(layer.ids) == 5
    assert sum(layer.area(f) for f in layer.ids) == pytest.approx(mesh.area, rel=1e-12)
    for fn in (
        lambda p: np.ones(len(p)),
        lambda p: 3.0 + 1e-4 * p[:, 0] - 2e-5 * p[:, 1],
        lambda p: np.cos(p[:, 0] / 9_000.0) * np.exp(p[:, 1] / 50_000.0),
    ):
        field = MeshField.from_function(mesh, fn)
        total = sum(layer.integrate(field).values())
        assert total == pytest.approx(field.integrate(), rel=1e-10)
        assert total == pytest.approx(_whole(field), rel=1e-10)


def test_integrate_is_cached_per_mesh_and_deterministic() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL).split_face(A, [(0, 30), (100, 70)])
    field = MeshField.from_function(MESH, lambda p: p[:, 1])
    first = dict(layer.integrate(field))
    second = dict(layer.integrate(field.with_values(field.values)))
    assert first == second
    assert sum(first.values()) == pytest.approx(_whole(field), rel=1e-12)


def test_split_ids_follow_the_contract() -> None:
    layer = PartitionLayer.from_mesh(MESH, A, tol=TOL)
    path = np.array([(30.0, 0.0), (40.0, 50.0), (60.0, 100.0)])
    out = layer.split_face(A, path)
    left = derived_id(A, "split", 0, salt=geometry_salt(path))
    right = derived_id(A, "split", 1, salt=geometry_salt(path))
    assert set(out.ids) == {left, right}
    # left of the path walking north = the western part
    assert out.locate([(5.0, 50.0)])[0] == out.ids.index(left)
    assert out.locate([(95.0, 50.0)])[0] == out.ids.index(right)
