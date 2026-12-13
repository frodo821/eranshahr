"""RiverLayer: a downstream-directed DAG of centrelines with width (and discharge)
profiles, a variable-width band, and history."""

import numpy as np
import pytest
import shapely

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.features.base import RIVER, FeatureHistory, FeatureLayer, feature_kind
from eranshahr.features.ids import FeatureId, derived_id, feature_id
from eranshahr.features.network import NetworkEdge, NetworkLayer
from eranshahr.features.river import HYDRAULICS, RiverLayer, RiverProfile
from eranshahr.features.spline import Polyline
from eranshahr.features.topology import TopologyError


def node(key: str) -> FeatureId:
    return feature_id("node", key)


def reach(key: str) -> FeatureId:
    return feature_id("river", key)


A, B, C, D, E, F = (node(k) for k in "abcdef")
EUPHRATES = reach("euphrates")


def straight(widths: list[float], discharge: list[float] | None = None) -> RiverLayer:
    """A straight Polyline river along y = 0 from x = 0 to 1000 m, control points at
    x = 0, 400, 1000."""
    curve = Polyline([(0.0, 0.0), (400.0, 0.0), (1000.0, 0.0)])
    return RiverLayer(
        {A: (0.0, 0.0), B: (1000.0, 0.0)},
        {EUPHRATES: NetworkEdge(curve, A, B)},
        tol=0.01,
        widths={EUPHRATES: widths},
        discharges=None if discharge is None else {EUPHRATES: discharge},
    )


def delta() -> RiverLayer:
    """a -> c <- b (confluence), c -> d and c -> e (distributaries), d -> f <- e (rejoin):
    a DAG with an anabranch, not a tree."""
    layer = RiverLayer(
        {
            A: (0.0, 1000.0),
            B: (0.0, -1000.0),
            C: (1000.0, 0.0),
            D: (2000.0, 500.0),
            E: (2000.0, -500.0),
            F: (3000.0, 0.0),
        },
        tol=0.01,
        widths={},
    )
    for key, (s, t) in {"1": (A, C), "2": (B, C), "3": (C, D), "4": (C, E)}.items():
        layer = layer.add_edge(reach(key), s, t, width=100.0)
    layer = layer.add_edge(reach("5"), D, F, width=60.0)
    return layer.add_edge(reach("6"), E, F, width=40.0, discharge=12.0)


# ------------------------------------------------------------------ profiles and queries


def test_width_is_linear_in_arc_length_between_control_points() -> None:
    layer = straight([100.0, 200.0, 400.0], discharge=[10.0, 10.0, 30.0])
    assert layer.kind == RIVER
    assert isinstance(layer, FeatureLayer)
    np.testing.assert_allclose(layer.stations(EUPHRATES), [0.0, 400.0, 1000.0])
    np.testing.assert_allclose(
        layer.width(EUPHRATES, [0.0, 200.0, 400.0, 700.0, 1000.0]),
        [100.0, 150.0, 200.0, 300.0, 400.0],
    )
    np.testing.assert_allclose(layer.discharge(EUPHRATES, [700.0]), [20.0])
    with pytest.raises(ValueError, match="outside"):
        layer.width(EUPHRATES, [1001.0])
    with pytest.raises(ValueError, match="no discharge"):
        straight([1.0, 1.0, 1.0]).discharge(EUPHRATES, [0.0])
    # at a point: the width at the nearest centreline position
    pos = layer.nearest([[700.0, 50.0], [-30.0, -40.0]])
    np.testing.assert_allclose(pos.s, [700.0, 0.0])
    np.testing.assert_allclose(pos.distance, [50.0, 50.0])
    np.testing.assert_allclose(pos.xy, [[700.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(pos.tangent, [[1.0, 0.0], [1.0, 0.0]])  # downstream
    np.testing.assert_allclose(layer.width_at([[700.0, 50.0], [-30.0, -40.0]]), [300.0, 100.0])


def test_arc_length_follows_the_curve_not_the_parameter() -> None:
    layer = RiverLayer({A: (0.0, 0.0), B: (3000.0, 0.0)}, tol=0.01, widths={})
    layer = layer.add_edge(EUPHRATES, A, B, via=[(500.0, 400.0), (2000.0, -300.0)], width=50.0)
    stations = layer.stations(EUPHRATES)
    assert stations[-1] == pytest.approx(layer.length(EUPHRATES), rel=1e-12)
    pts, s = layer.centreline(EUPHRATES)
    chord = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    np.testing.assert_allclose(s, chord, rtol=1e-4)  # polyline at 1 cm: nearly the curve
    assert np.all(np.diff(s) > 0)
    np.testing.assert_allclose(layer.width(EUPHRATES, s), 50.0)


def test_profiles_are_validated() -> None:
    with pytest.raises(ValueError, match="no width"):
        RiverLayer(
            {A: (0, 0), B: (1, 0)},
            {EUPHRATES: NetworkEdge(Polyline([(0, 0), (1, 0)]), A, B)},
            tol=0.01,
            widths={},
        )
    with pytest.raises(KeyError, match="unknown"):
        RiverLayer({A: (0, 0)}, tol=0.01, widths={EUPHRATES: 1.0})
    with pytest.raises(ValueError, match="one per control point"):
        straight([1.0, 2.0])
    with pytest.raises(ValueError, match="positive"):
        straight([1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="discharge"):
        straight([1.0, 1.0, 1.0], discharge=[1.0, -1.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        RiverProfile(np.array([1.0, np.nan]))


# ------------------------------------------------------------------------- the DAG


def test_confluences_distributaries_and_anabranches_are_allowed() -> None:
    layer = delta()
    assert layer.inflows(C) == (reach("1"), reach("2"))
    assert layer.outflows(C) == (reach("3"), reach("4"))
    assert layer.inflows(F) == (reach("5"), reach("6"))
    order = layer.downstream_order()
    assert set(order) == set(layer.ids)
    for e in layer.ids:  # every edge after the edges flowing into its start
        for up in layer.inflows(layer.edges[e].start):
            assert order.index(up) < order.index(e)
    assert order == tuple(reach(k) for k in "123456")


def test_downstream_order_breaks_ties_by_smallest_ready_id() -> None:
    """Kahn's algorithm with a heap: among the edges whose upstream edges are all placed,
    the smallest id first. Here that differs from sorted ids (b, c, y), first-in-first-out
    (c, y, b) and last-in-first-out (y, c, b)."""
    layer = RiverLayer(
        {A: (0.0, 0.0), B: (100.0, 0.0), C: (200.0, 0.0), D: (0.0, 50.0), E: (100.0, 50.0)},
        tol=0.01,
        widths={},
    )
    layer = layer.add_edge(reach("b"), B, C, width=10.0)  # after c
    layer = layer.add_edge(reach("c"), A, B, width=10.0)
    layer = layer.add_edge(reach("y"), D, E, width=10.0)  # independent
    assert layer.downstream_order() == (reach("c"), reach("b"), reach("y"))


def test_cycles_are_rejected_and_the_layer_is_unchanged() -> None:
    layer = delta()
    with pytest.raises(TopologyError, match="cycle"):
        layer.add_edge(reach("back"), F, A, via=[(3000.0, 2000.0), (0.0, 2000.0)], width=10.0)
    with pytest.raises(TopologyError, match="cycle"):
        layer.add_edge(reach("loop"), D, C, via=[(1500.0, 900.0)], width=10.0)
    assert len(layer.ids) == 6
    assert layer.downstream_order() == tuple(reach(k) for k in "123456")
    # the same check on construction
    edges = {
        reach("x"): NetworkEdge(Polyline([(0, 0), (10, 0)]), A, B),
        reach("y"): NetworkEdge(Polyline([(10, 0), (10, 10), (0, 0)]), B, A),
    }
    with pytest.raises(TopologyError, match="cycle"):
        RiverLayer({A: (0, 0), B: (10, 0)}, edges, tol=0.01, widths={e: 1.0 for e in edges})


# ------------------------------------------------------------- edits carry the profiles


def test_splitting_divides_the_profile_continuously() -> None:
    layer = RiverLayer({A: (0.0, 0.0), B: (1000.0, 0.0)}, tol=0.01, widths={})
    layer = layer.add_edge(EUPHRATES, A, B, width=[100.0, 300.0], discharge=[0.0, 50.0])
    split = layer.add_node(C, (250.0, 0.0))
    p0, p1 = derived_id(EUPHRATES, "split", 0), derived_id(EUPHRATES, "split", 1)
    assert split.ids == (p0, p1)
    assert split.pieces(EUPHRATES) == (p0, p1)
    assert (split.edges[p0].end, split.edges[p1].start) == (C, C)  # still downstream
    np.testing.assert_allclose(split.profile(p0).width, [100.0, 150.0])
    np.testing.assert_allclose(split.profile(p1).width, [150.0, 300.0])
    np.testing.assert_allclose(split.width(p1, [375.0]), [225.0])  # x = 625 m
    q = split.profile(p1).discharge
    assert q is not None
    np.testing.assert_allclose(q, [12.5, 50.0])
    # a crossing river splits both, each keeping its own profile
    crossing = layer.add_node(D, (500.0, -500.0)).add_node(E, (500.0, 500.0))
    crossing = crossing.add_edge(reach("canal"), D, E, width=20.0)
    assert len(crossing.ids) == 4
    for e in crossing.ids:
        prof = crossing.profile(e).width
        if crossing.origin(e) == EUPHRATES:
            assert prof.min() >= 100.0
            assert prof.max() <= 300.0
        else:
            np.testing.assert_allclose(prof, 20.0)
    at_crossing = crossing.width_at([[500.0, 0.0]])[0]  # either river's width there
    assert at_crossing == pytest.approx(200.0) or at_crossing == pytest.approx(20.0)


def test_other_edits_keep_profiles_and_validate() -> None:
    layer = RiverLayer({A: (0.0, 0.0), B: (1000.0, 0.0)}, tol=0.01, widths={})
    layer = layer.add_edge(EUPHRATES, A, B, via=[(500.0, 100.0)], width=[10.0, 20.0, 30.0])
    bent = layer.move_control_point(EUPHRATES, 1, (500.0, 300.0))
    np.testing.assert_array_equal(bent.profile(EUPHRATES).width, [10.0, 20.0, 30.0])
    moved = bent.move_node(B, (1200.0, 0.0))
    assert moved.length(EUPHRATES) > bent.length(EUPHRATES)
    wider = moved.with_profile(EUPHRATES, 50.0)
    np.testing.assert_array_equal(wider.profile(EUPHRATES).width, [50.0, 50.0, 50.0])
    assert moved.with_properties(EUPHRATES, {"silt": 2.0}).properties(EUPHRATES) == {"silt": 2.0}
    gone = moved.remove_edge(EUPHRATES)
    assert gone.ids == ()
    assert gone.band().is_empty
    with pytest.raises(ValueError, match="no edges"):
        gone.nearest([[0.0, 0.0]])
    assert gone.remove_node(B).nodes.keys() == {A}
    with pytest.raises(KeyError):
        layer.with_profile(reach("nope"), 1.0)


def test_of_wraps_a_network() -> None:
    net = NetworkLayer({A: (0.0, 0.0), B: (100.0, 0.0)}, tol=0.01).add_edge(EUPHRATES, A, B)
    layer = RiverLayer.of(net, {EUPHRATES: 5.0})
    assert layer.network is net
    np.testing.assert_array_equal(layer.profile(EUPHRATES).width, [5.0, 5.0])


# ------------------------------------------------------------------------------ band


def test_band_area_of_a_straight_constant_width_reach_is_width_times_length() -> None:
    w = 120.0
    layer = RiverLayer({A: (0.0, 0.0), B: (10_000.0, 0.0)}, tol=0.01, widths={})
    layer = layer.add_edge(EUPHRATES, A, B, via=[(3_000.0, 0.0), (7_000.0, 0.0)], width=w)
    band = layer.band(EUPHRATES)
    assert band.geom_type == "Polygon"
    assert band.area == pytest.approx(w * 10_000.0, rel=1e-9)
    assert layer.band().area == pytest.approx(band.area, rel=1e-12)
    # a linear profile gives a trapezoid
    taper = straight([100.0, 200.0, 400.0])
    assert taper.band().area == pytest.approx(400 * 150.0 + 600 * 300.0, rel=1e-9)
    assert shapely.covers(taper.band(), shapely.Point(999.0, 199.0))
    assert not shapely.covers(taper.band(), shapely.Point(1.0, 52.0))


def test_band_of_a_bend_and_of_a_junction() -> None:
    layer = RiverLayer({A: (0.0, 0.0), B: (20_000.0, 0.0)}, tol=0.1, widths={})
    layer = layer.add_edge(EUPHRATES, A, B, via=[(10_000.0, 3_000.0)], width=200.0)
    band = layer.band()
    assert band.is_valid
    assert band.area == pytest.approx(200.0 * layer.length(EUPHRATES), rel=1e-3)
    joined = delta().band()
    assert joined.is_valid
    assert joined.geom_type == "Polygon"  # the junction disks close the gaps
    parts = sum(delta().band(e).area for e in delta().ids)
    assert joined.area <= parts * (1 + 1e-9)


# --------------------------------------------------------------------------- history


def test_history_records_width_changes_and_avulsions() -> None:
    chronicle = Source(SourceKind.HISTORICAL, "chronicle")
    layer = straight([100.0, 100.0, 100.0])
    history = FeatureHistory.start(600.0, layer, chronicle)
    history = history.record_edit(layer.with_profile(EUPHRATES, 80.0), 650.0, chronicle, "silting")
    assert history.changes[-1].modified == (EUPHRATES,)
    # the Euphrates avulses: the old course goes, a new one takes the flow
    new_course = reach("euphrates_new")
    avulsed = history.latest.remove_edge(EUPHRATES).add_edge(
        new_course, A, B, via=[(500.0, 300.0)], width=90.0
    )
    history = history.record_edit(avulsed, 700.0, chronicle, "avulsion")
    change = history.changes[-1]
    assert (change.added, change.removed) == ((new_course,), (EUPHRATES,))
    assert [c.operation for c in history.changes_of(EUPHRATES)] == ["create", "silting", "avulsion"]
    assert history.at(660.0).width(EUPHRATES, [0.0])[0] == 80.0


def test_river_is_a_builtin_feature_kind() -> None:
    kind = feature_kind("river")
    assert kind.layer_type is RiverLayer
    assert kind.kind == RIVER


def test_depth_without_a_profile_uses_the_discharge() -> None:
    """Regression (P4.1 review): an edge with width and discharge but no depth profile
    gets its depth and velocity by the continuity split of both, not from the width
    alone (w = 400 m carrying Q = 100 m³/s is 0.43 m deep, not navigable)."""
    layer = RiverLayer({A: (0.0, 0.0), B: (1000.0, 0.0)}, tol=0.01, widths={})
    layer = layer.add_edge(EUPHRATES, A, B, width=400.0, discharge=100.0)
    edited = layer.with_profile(EUPHRATES, 400.0, discharge=100.0)
    for lay in (layer, edited):
        s = np.array([0.0, 500.0])
        d, v = lay.depth(EUPHRATES, s), lay.velocity(EUPHRATES, s)
        np.testing.assert_allclose(d, HYDRAULICS.split(400.0, 100.0)[0])
        np.testing.assert_allclose(d, 0.43, atol=0.01)
        np.testing.assert_allclose(400.0 * d * v, 100.0, rtol=1e-12)
    # with the width alone the hydraulic geometry supplies the discharge too
    bare = layer.with_profile(EUPHRATES, 400.0)
    np.testing.assert_allclose(bare.depth(EUPHRATES, [0.0]), HYDRAULICS.from_width(400.0)[0])
