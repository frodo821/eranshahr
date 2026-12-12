"""NetworkLayer: planar road networks whose crossings become shared nodes."""

import itertools

import numpy as np
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.features.base import FeatureHistory, FeatureLayer
from eranshahr.features.ids import FeatureId, derived_id, feature_id
from eranshahr.features.network import COST_FACTOR, NetworkEdge, NetworkLayer
from eranshahr.features.spline import CatmullRom, HermiteCurve, Polyline
from eranshahr.features.topology import TopologyError

TOL = 0.01


def town(key: str) -> FeatureId:
    return feature_id("town", key)


def road(key: str) -> FeatureId:
    return feature_id("road", key)


A, B, C, D, E = (town(k) for k in "abcde")


def four_towns() -> NetworkLayer:
    return NetworkLayer(
        {A: (0.0, 0.0), B: (100.0, 0.0), C: (50.0, -50.0), D: (50.0, 50.0)}, tol=TOL
    )


def assert_planar(net: NetworkLayer) -> None:
    """Edges meet only at nodes they share; every edge ends on its nodes."""
    for e in net.ids:
        edge = net.edges[e]
        pts = shapely.get_coordinates(net.geometry(e))
        np.testing.assert_array_equal(pts[0], net.nodes[edge.start])
        np.testing.assert_array_equal(pts[-1], net.nodes[edge.end])
    for a, b in itertools.combinations(net.ids, 2):
        ea, eb = net.edges[a], net.edges[b]
        shared = {ea.start, ea.end} & {eb.start, eb.end}
        inter = shapely.intersection(net.geometry(a), net.geometry(b))
        allowed = shapely.multipoints([net.nodes[n] for n in sorted(shared)]) if shared else None
        if allowed is None:
            assert inter.is_empty, (a, b, inter)
        else:
            assert shapely.difference(inter, allowed).is_empty, (a, b, inter)


def max_deviation(
    original: CatmullRom | HermiteCurve | Polyline, pieces: list[NetworkEdge]
) -> float:
    """Largest distance from points sampled on the pieces to the original curve."""
    fine = shapely.LineString(original.polyline(1e-7))
    worst = 0.0
    for edge in pieces:
        c = edge.curve
        n = len(c.control_points) - 1
        u = np.linspace(0.0, n, 64 * n + 1)
        if isinstance(c, Polyline):
            pts = np.vstack(
                [c.points[:-1] + s * np.diff(c.points, axis=0) for s in np.linspace(0, 1, 9)]
            )
        else:
            pts = c.evaluate(u)
        worst = max(worst, float(shapely.distance(fine, shapely.points(pts)).max()))
    return worst


# ----------------------------------------------------------------------- construction


def test_layer_basics_and_protocol() -> None:
    net = four_towns().add_edge(road("ab"), A, B, via=[(50.0, 10.0)], properties={COST_FACTOR: 0.2})
    assert isinstance(net, FeatureLayer)
    assert net.kind == "network"
    assert net.ids == (road("ab"),)
    assert net.tol == TOL
    geom = net.geometry(road("ab"))
    assert geom.geom_type == "LineString"
    assert net.properties(road("ab"))[COST_FACTOR] == 0.2
    assert geom.length <= net.length(road("ab")) <= geom.length * (1 + 1e-4)  # chords are shorter
    assert net.edges_at(A) == (road("ab"),)
    assert net.edges_at(C) == ()
    assert net.origin(road("ab")) == road("ab")
    assert net.pieces(road("ab")) == (road("ab"),)
    assert list(net.nodes) == sorted(net.nodes)
    for bad in (
        lambda: net.geometry(road("zz")),
        lambda: net.properties(road("zz")),
        lambda: net.edges_at(town("zz")),
        lambda: net.origin(road("zz")),
        lambda: net.pieces(road("zz")),
    ):
        with pytest.raises(KeyError):
            bad()


def test_constructor_validates() -> None:
    nodes = {A: (0.0, 0.0), B: (10.0, 0.0), C: (5.0, -5.0), D: (5.0, 5.0)}
    ab = NetworkEdge(Polyline([(0.0, 0.0), (10.0, 0.0)]), A, B)
    cd = NetworkEdge(Polyline([(5.0, -5.0), (5.0, 5.0)]), C, D)
    with pytest.raises(TopologyError, match="cross"):
        NetworkLayer(nodes, {road("ab"): ab, road("cd"): cd}, tol=TOL)
    with pytest.raises(TopologyError, match="does not exist"):
        NetworkLayer({A: (0.0, 0.0)}, {road("ab"): ab}, tol=TOL)
    with pytest.raises(TopologyError, match="does not end"):
        NetworkLayer({**nodes, B: (10.0, 1.0)}, {road("ab"): ab}, tol=TOL)
    with pytest.raises(TopologyError, match="within tol of each other"):
        NetworkLayer({A: (0.0, 0.0), B: (0.0, TOL / 2)}, tol=TOL)
    with pytest.raises(TopologyError, match="within tol of edge"):
        NetworkLayer({**nodes, E: (5.0, TOL / 2)}, {road("ab"): ab}, tol=TOL)
    with pytest.raises(KeyError):
        NetworkLayer(nodes, {road("ab"): ab}, tol=TOL, properties={road("zz"): {"x": 1.0}})
    with pytest.raises(KeyError):
        NetworkLayer(nodes, {road("ab"): ab}, tol=TOL, origins={road("zz"): road("ab")})
    with pytest.raises(ValueError, match="tol"):
        NetworkLayer(nodes, tol=0.0)
    with pytest.raises(TypeError):
        NetworkLayer(nodes, {road("ab"): ab.curve}, tol=TOL)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="open"):
        NetworkEdge(Polyline([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], closed=True), A, B)
    ok = NetworkLayer(nodes, {road("ab"): ab}, tol=TOL, properties={road("ab"): {COST_FACTOR: 1}})
    assert ok.ids == (road("ab"),)
    # explicit origins: pieces are chained along the road
    left = NetworkEdge(Polyline([(0.0, 0.0), (5.0, 0.0)]), A, E)
    right = NetworkEdge(Polyline([(5.0, 0.0), (10.0, 0.0)]), E, B)
    split = NetworkLayer(
        {A: (0.0, 0.0), E: (5.0, 0.0), B: (10.0, 0.0)},
        {road("z"): left, road("a"): right},
        tol=TOL,
        origins={road("z"): road("ab"), road("a"): road("ab")},
    )
    assert split.pieces(road("ab")) == (road("z"), road("a"))


# --------------------------------------------- completion condition: crossings are split


def test_crossing_roads_are_split_at_a_shared_node() -> None:
    net = four_towns().add_edge(
        road("ab"), A, B, via=[(30.0, 10.0), (70.0, -10.0)], properties={COST_FACTOR: 0.3}
    )
    original = net.edges[road("ab")].curve
    length_ab = net.length(road("ab"))
    crossed = net.add_edge(road("cd"), C, D, via=[(45.0, 0.0)], properties={COST_FACTOR: 0.5})
    new_cd = CatmullRom([(50.0, -50.0), (45.0, 0.0), (50.0, 50.0)])

    x = derived_id((road("cd"), road("ab")), "cross", 0, namespace="town")
    assert set(crossed.nodes) == {A, B, C, D, x}
    ab0, ab1 = derived_id(road("ab"), "split", 0), derived_id(road("ab"), "split", 1)
    cd0, cd1 = derived_id(road("cd"), "split", 0), derived_id(road("cd"), "split", 1)
    assert crossed.ids == tuple(sorted([ab0, ab1, cd0, cd1]))
    assert (crossed.edges[ab0].start, crossed.edges[ab0].end) == (A, x)
    assert (crossed.edges[ab1].start, crossed.edges[ab1].end) == (x, B)
    assert (crossed.edges[cd0].start, crossed.edges[cd0].end) == (C, x)
    assert (crossed.edges[cd1].start, crossed.edges[cd1].end) == (x, D)
    assert crossed.edges_at(x) == tuple(sorted([ab0, ab1, cd0, cd1]))
    # origins and pieces
    assert crossed.pieces(road("ab")) == (ab0, ab1)
    assert crossed.pieces(road("cd")) == (cd0, cd1)
    assert {crossed.origin(e) for e in (ab0, ab1)} == {road("ab")}
    assert crossed.origin(cd1) == road("cd")
    # pieces inherit properties
    assert crossed.properties(ab1)[COST_FACTOR] == 0.3
    assert crossed.properties(cd0)[COST_FACTOR] == 0.5
    # the crossing node is on both original curves
    xy = np.array(crossed.nodes[x])
    for curve in (original, new_cd):
        d = shapely.distance(shapely.LineString(curve.polyline(1e-8)), shapely.Point(xy))
        assert d < 1e-6
    # splitting does not change the geometry
    assert isinstance(crossed.edges[ab0].curve, HermiteCurve)
    assert max_deviation(original, [crossed.edges[ab0], crossed.edges[ab1]]) < 1e-6
    assert max_deviation(new_cd, [crossed.edges[cd0], crossed.edges[cd1]]) < 1e-6
    assert crossed.length(ab0) + crossed.length(ab1) == pytest.approx(length_ab, rel=1e-9)
    assert_planar(crossed)
    # the old layer is unchanged
    assert net.ids == (road("ab"),)
    assert set(net.nodes) == {A, B, C, D}


def test_several_crossings_are_numbered_along_the_new_edge() -> None:
    net = NetworkLayer(
        {town(f"s{i}"): (10.0 * i, -10.0) for i in range(1, 4)}
        | {town(f"n{i}"): (10.0 * i, 10.0) for i in range(1, 4)}
        | {A: (0.0, 0.0), B: (40.0, 0.0)},
        tol=TOL,
    )
    for i in (3, 1, 2):  # vertical roads, added out of order
        net = net.add_edge(road(f"v{i}"), town(f"s{i}"), town(f"n{i}"))
    crossed = net.add_edge(road("h"), A, B)
    xs = [
        derived_id((road("h"), road(f"v{i}")), "cross", i - 1, namespace="town") for i in (1, 2, 3)
    ]
    for i, x in enumerate(xs, start=1):
        assert crossed.nodes[x] == pytest.approx((10.0 * i, 0.0), abs=1e-9)
    hs = crossed.pieces(road("h"))
    assert hs == tuple(derived_id(road("h"), "split", i) for i in range(4))
    chain = [crossed.edges[hs[0]].start] + [crossed.edges[h].end for h in hs]
    assert chain == [A, *xs, B]
    for i in (1, 2, 3):
        assert len(crossed.pieces(road(f"v{i}"))) == 2
    assert_planar(crossed)
    assert len(crossed.ids) == 4 + 3 * 2


def test_crossing_a_polyline_and_a_split_piece() -> None:
    net = NetworkLayer({A: (0.0, 0.0), B: (100.0, 0.0), C: (20.0, -30.0), D: (20.0, 30.0)}, tol=TOL)
    poly = NetworkEdge(Polyline([(0.0, 0.0), (40.0, 5.0), (100.0, 0.0)]), A, B)
    net = NetworkLayer(net.nodes, {road("ab"): poly}, tol=TOL)
    once = net.add_edge(road("cd"), C, D)
    assert len(once.ids) == 4
    for e in once.pieces(road("ab")):
        assert isinstance(once.edges[e].curve, Polyline)
    assert max_deviation(poly.curve, [once.edges[e] for e in once.pieces(road("ab"))]) < 1e-9
    # cross a piece again: ids derive from the piece, origins still lead to road:ab
    twice = once.add_node(E, (70.0, -30.0)).add_node(town("f"), (70.0, 30.0))
    twice = twice.add_edge(road("ef"), E, town("f"))
    pieces = twice.pieces(road("ab"))
    assert len(pieces) == 3
    assert all(twice.origin(p) == road("ab") for p in pieces)
    chain = [twice.edges[pieces[0]].start] + [twice.edges[p].end for p in pieces]
    assert chain[0] == A
    assert chain[-1] == B
    assert_planar(twice)


def test_a_road_through_an_existing_node_reuses_it() -> None:
    net = four_towns().add_node(E, (50.0, 0.0))
    net = net.add_edge(road("ce"), C, E)
    passing = net.add_edge(road("ab"), A, B)  # passes exactly through E
    assert set(passing.nodes) == {A, B, C, D, E}  # no crossing node created
    assert passing.pieces(road("ce")) == (road("ce"),)  # untouched: it ends at E
    a0, a1 = passing.pieces(road("ab"))
    assert passing.edges[a0].end == E == passing.edges[a1].start
    assert_planar(passing)
    # within tol (not exactly) of a node: the piece ends are moved onto it
    near = four_towns().add_node(E, (50.0, TOL / 3)).add_edge(road("ab"), A, B)
    assert len(near.ids) == 2
    assert all(
        np.array_equal(np.asarray(near.nodes[E]), shapely.get_coordinates(near.geometry(p))[k])
        for p, k in zip(near.pieces(road("ab")), (-1, 0), strict=True)
    )


def test_add_node_splits_an_edge_it_lies_on() -> None:
    net = four_towns().add_edge(road("ab"), A, B, via=[(50.0, 10.0)], properties={COST_FACTOR: 2})
    curve = net.edges[road("ab")].curve
    assert isinstance(curve, CatmullRom)
    on = tuple(curve.evaluate([0.6])[0])
    split = net.add_node(E, on)
    p0, p1 = split.pieces(road("ab"))
    assert (split.edges[p0].end, split.edges[p1].start) == (E, E)
    assert max_deviation(curve, [split.edges[p0], split.edges[p1]]) < 1e-6
    assert split.properties(p1)[COST_FACTOR] == 2.0
    off = net.add_node(E, (50.0, 30.0))
    assert off.ids == net.ids
    with pytest.raises(TopologyError, match="already exists"):
        net.add_node(A, (5.0, 5.0))
    with pytest.raises(TopologyError, match="within tol"):
        net.add_node(E, (TOL / 2, 0.0))


def test_add_edge_rejections_leave_the_layer_unchanged() -> None:
    net = four_towns().add_edge(road("ab"), A, B)
    with pytest.raises(TopologyError, match="in use"):
        net.add_edge(road("ab"), C, D)
    split = net.add_edge(road("cd"), C, D)
    with pytest.raises(TopologyError, match="in use"):
        split.add_edge(road("ab"), C, A)  # still an origin
    with pytest.raises(TopologyError, match="itself"):
        net.add_edge(road("loop"), C, D, via=[(80.0, 20.0), (80.0, -20.0), (20.0, 20.0)])
    with pytest.raises(TopologyError, match="overlap"):
        net.add_edge(road("dup"), A, B, via=[(50.0, 0.0)])
    with pytest.raises(KeyError):
        net.add_edge(road("x"), A, town("zz"))
    with pytest.raises(ValueError, match="different nodes"):
        net.add_edge(road("x"), A, A, via=[(10.0, 10.0), (20.0, 0.0)])
    assert net.ids == (road("ab"),)
    assert set(net.nodes) == {A, B, C, D}


def test_moves_that_make_a_road_loop_raise() -> None:
    """Regression: an edit (not only ``add_edge``) that folds a road onto itself is
    rejected and leaves the layer unchanged."""
    net = NetworkLayer({A: (0.0, 0.0), B: (100.0, 0.0)}, tol=TOL).add_edge(
        road("r"), A, B, via=[(30.0, 10.0), (60.0, 10.0), (80.0, 30.0)]
    )
    before = (dict(net.nodes), net.edges[road("r")].curve.control_points.tobytes())
    with pytest.raises(TopologyError, match="itself"):
        net.move_control_point(road("r"), 1, (70.0, 20.0))
    with pytest.raises(TopologyError, match="itself"):  # the end swings back across
        net.move_node(B, (35.0, -10.0))
    assert (dict(net.nodes), net.edges[road("r")].curve.control_points.tobytes()) == before
    assert shapely.is_simple(net.geometry(road("r")))


def test_moves_that_would_cross_raise_instead_of_splitting() -> None:
    net = four_towns().add_node(E, (50.0, 20.0)).add_edge(road("ab"), A, B)
    net = net.add_edge(road("de"), D, E, via=[(40.0, 35.0)])
    with pytest.raises(TopologyError, match="cross"):
        net.move_node(E, (50.0, -20.0))
    with pytest.raises(TopologyError):
        net.move_control_point(road("de"), 1, (60.0, -40.0))
    with pytest.raises(IndexError):
        net.move_control_point(road("de"), 0, (60.0, 40.0))
    moved = net.move_node(E, (55.0, 25.0))
    assert moved.nodes[E] == (55.0, 25.0)
    np.testing.assert_array_equal(moved.edges[road("de")].curve.control_points[-1], [55.0, 25.0])
    bent = net.move_control_point(road("de"), 1, (60.0, 35.0))
    np.testing.assert_array_equal(bent.edges[road("de")].curve.control_points[1], [60.0, 35.0])
    assert net.nodes[E] == (50.0, 20.0)
    np.testing.assert_array_equal(net.edges[road("de")].curve.control_points[1], [40.0, 35.0])


def test_remove_and_properties() -> None:
    net = four_towns().add_edge(road("ab"), A, B).add_edge(road("cd"), C, D)
    piece = net.pieces(road("cd"))[0]
    removed = net.remove_edge(piece)
    assert piece not in removed.ids
    assert len(removed.pieces(road("cd"))) == 1
    x = removed.edges[removed.pieces(road("cd"))[0]].start
    assert x in removed.nodes  # nodes stay
    with pytest.raises(TopologyError, match="still used"):
        removed.remove_node(x)
    lone = removed.remove_node(C)
    assert C not in lone.nodes
    with pytest.raises(KeyError):
        net.remove_edge(road("ab"))  # split away
    with pytest.raises(KeyError):
        net.remove_node(town("zz"))
    priced = net.with_properties(piece, {COST_FACTOR: 0.1})
    assert priced.properties(piece) == {COST_FACTOR: 0.1}
    assert net.properties(piece) == {}
    with pytest.raises(KeyError):
        net.with_properties(road("zz"), {})


def test_history_records_split_pieces() -> None:
    source = Source(SourceKind.OVERRIDE, "scenario")
    net = four_towns().add_edge(road("ab"), A, B)
    h = FeatureHistory.start(400.0, net, source)
    crossed = net.add_edge(road("cd"), C, D)
    h = h.record_edit(crossed, 450.0, source, "add_edge", detail="road:cd")
    change = h.changes[-1]
    assert set(change.removed) == {road("ab")}
    assert set(change.added) == set(crossed.ids)
    assert [c.operation for c in h.changes_of(crossed.pieces(road("ab"))[0])] == ["add_edge"]


def test_edits_are_deterministic() -> None:
    def build() -> NetworkLayer:
        return (
            four_towns()
            .add_edge(road("ab"), A, B, via=[(50.0, 7.0)])
            .add_edge(road("cd"), C, D, via=[(40.0, 0.0)])
        )

    one, two = build(), build()
    assert one.ids == two.ids
    assert dict(one.nodes) == dict(two.nodes)
    for e in one.ids:
        assert shapely.equals_exact(one.geometry(e), two.geometry(e), 0.0)


@given(
    segments=st.lists(
        st.tuples(*(st.integers(-50, 50).map(float) for _ in range(4))), min_size=1, max_size=7
    )
)
def test_random_roads_stay_planar(segments: list[tuple[float, float, float, float]]) -> None:
    net = NetworkLayer(tol=1e-3)
    for k, (x0, y0, x1, y1) in enumerate(segments):
        s, e = town(f"{k}s"), town(f"{k}e")
        try:
            step = net.add_node(s, (x0, y0)).add_node(e, (x1, y1))
            step = step.add_edge(road(str(k)), s, e, via=[(0.5 * (x0 + x1) + 3.0, 0.5 * (y0 + y1))])
        except (TopologyError, ValueError):
            continue
        net = step
    assert_planar(net)
    origins = {net.origin(e) for e in net.ids}
    for o in origins:
        pieces = net.pieces(o)
        assert all(net.origin(p) == o for p in pieces)
        for p, q in itertools.pairwise(pieces):
            assert net.edges[p].end == net.edges[q].start
