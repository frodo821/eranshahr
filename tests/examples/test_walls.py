"""P2c walls: a plugin feature kind and an effect that cut routes, with gates."""

from collections.abc import Sequence

import numpy as np
import pytest
import shapely

from eranshahr import plugins
from eranshahr.core.provenance import Source, SourceKind
from eranshahr.features.base import (
    Effect,
    EffectContext,
    EffectOrderError,
    FeatureHistory,
    FeatureLayer,
    apply_routing_effects,
    feature_kind,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.network import COST_FACTOR, NetworkLayer, RoadEffect
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.features.topology import TopologyError
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.routing import Route, RoutingGraph
from examples.walls import CUT_AFTER, PENALTY, WALL, Gate, Wall, WallEffect, WallLayer, wall_kind

SIDE = 100_000.0
H = 5_000.0  # mesh spacing: 20 x 20 cells
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 20, 20)
T = 600.0
A, B = (20_000.0, 50_000.0), (80_000.0, 50_000.0)
BASE = 60_000.0  # A -> B along mesh edges at unit cost
WALL_X = 52_500.0  # between two mesh columns, so no node lies on the wall
LIMES = feature_id("wall", "limes")
TOL = 1.0


def graph() -> RoutingGraph:
    return RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))


def frontier(*gates: Gate, **props: float) -> WallLayer:
    """A straight north-south wall across the whole domain at ``WALL_X``."""
    wall = Wall(Polyline([(WALL_X, -1_000.0), (WALL_X, SIDE + 1_000.0)]), gates)
    return WallLayer({LIMES: wall}, tol=TOL, properties={LIMES: props} if props else None)


def road() -> NetworkLayer:
    a, b = feature_id("town", "a"), feature_id("town", "b")
    net = NetworkLayer({a: A, b: B}, tol=TOL)
    return net.add_edge(feature_id("road", "ab"), a, b, properties={COST_FACTOR: 0.2})


def context(**features: FeatureLayer) -> EffectContext:
    return EffectContext(T, MESH, features)


def route(effects: Sequence[Effect | str], **features: FeatureLayer) -> Route:
    g = apply_routing_effects(effects, graph(), context(**features))
    return g.shortest_path(A, B)


def crossing_heights(r: Route) -> list[float]:
    """Where the route crosses the line x = WALL_X (y of each crossing)."""
    out = []
    for (x0, y0), (x1, y1) in zip(r.coords[:-1], r.coords[1:], strict=True):
        if (x0 - WALL_X) * (x1 - WALL_X) < 0:
            out.append(y0 + (WALL_X - x0) / (x1 - x0) * (y1 - y0))
    return out


# ---------------------------------------------------------------- driven by plugin name


def test_wall_blocks_routes_by_plugin_name() -> None:
    # registered in-process here; tests/examples/test_compose.py installs entry points
    with (
        plugins.registered(plugins.FEATURES, WALL, wall_kind),
        plugins.registered(plugins.EFFECTS, "walls", WallEffect),
    ):
        kind = feature_kind(WALL)
        assert kind.layer_type is WallLayer
        line = Polyline([(WALL_X, -1e3), (WALL_X, SIDE + 1e3)])
        walls = kind.layer_type({LIMES: Wall(line)}, tol=1.0)
        assert walls.kind == WALL
        assert route([], walls=walls).cost == pytest.approx(BASE)
        assert not route(["walls"], walls=walls).reachable
        # routes on one side of the wall are untouched
        g = apply_routing_effects(["walls"], graph(), context(walls=walls))
        west = (10_000.0, 10_000.0), (40_000.0, 90_000.0)
        assert g.shortest_path(*west).cost == pytest.approx(graph().shortest_path(*west).cost)
    with pytest.raises(plugins.PluginError):
        feature_kind(WALL)


# ---------------------------------------------------------------------------- gates


def test_a_gate_lets_the_route_through_with_a_detour() -> None:
    gate = Gate((WALL_X, 90_000.0), 12_000.0)
    r = route([WallEffect()], walls=frontier(gate))
    assert r.reachable
    assert r.cost > 1.5 * BASE  # A -> gate -> B is ~103 km
    heights = crossing_heights(r)
    assert len(heights) == 1
    assert 84_000.0 <= heights[0] <= 96_000.0


def test_gate_geometry_is_cut_out_of_the_wall() -> None:
    walls = frontier(Gate((WALL_X + 300.0, 50_000.0), 4_000.0))  # xy need not be on the wall
    solid = walls.geometry(LIMES)
    assert solid.geom_type == "MultiLineString"
    assert solid.length == pytest.approx(SIDE + 2_000.0 - 4_000.0)
    gates = walls.gate_geometry(LIMES)
    assert gates.length == pytest.approx(4_000.0)
    np.testing.assert_allclose(shapely.get_coordinates(gates)[:, 1], [48_000.0, 52_000.0])
    assert walls.line(LIMES).length == pytest.approx(SIDE + 2_000.0)
    assert frontier().gate_geometry(LIMES).is_empty


def test_a_gate_can_admit_roads_only() -> None:
    gate = Gate((WALL_X, 50_000.0), 4_000.0)
    roads_only = WallEffect(gate_labels=("roads",))
    # the gate is closed to cross-country travel...
    assert not route([roads_only], walls=frontier(gate)).reachable
    # ...but open to the road, which makes the trip cheap
    by_road = route([RoadEffect(), roads_only], walls=frontier(gate), roads=road())
    assert by_road.reachable
    assert by_road.cost < 0.3 * BASE
    # an ordinary gate lets everything through: the straight line along y = 50 km is open
    assert route([WallEffect()], walls=frontier(gate)).cost == pytest.approx(BASE)


class Way(RoadEffect):
    """The roads effect under a name that sorts after ``"walls"``."""

    name = "way"


def test_walls_cut_the_roads_they_run_after_whatever_the_input_order() -> None:
    walls, roads = frontier(), road()
    for effects in (
        [RoadEffect(), WallEffect()],  # default after=CUT_AFTER names "roads"
        [WallEffect(), RoadEffect()],
        [RoadEffect(), WallEffect(depends_on=("roads",))],
        [WallEffect(depends_on=("roads",)), RoadEffect()],
        [Way(), WallEffect(after=("way",))],
        [WallEffect(after=("way",)), Way()],
        [Way(), WallEffect(depends_on=("way",))],
    ):
        assert not route(effects, walls=walls, roads=roads).reachable
    # without a declaration, ties go by name: "way" runs after "walls" and is not cut
    for effects in ([Way(), WallEffect()], [WallEffect(), Way()]):
        later = route(effects, walls=walls, roads=roads)
        assert later.reachable
        assert later.cost < 0.3 * BASE
    assert WallEffect().after == CUT_AFTER == ("canals", "rivers", "roads")
    # soft: absent effects are ignored; hard: a missing dependency is an error
    assert not route([WallEffect()], walls=walls).reachable
    with pytest.raises(EffectOrderError, match="roads"):
        route([WallEffect(depends_on=("roads",))], walls=walls)


# ------------------------------------------------------------------------- penalties


def test_a_penalty_wall_makes_crossing_much_dearer() -> None:
    effect_default = route([WallEffect(penalty=50.0)], walls=frontier())
    by_property = route([WallEffect()], walls=frontier(**{PENALTY: 50.0}))
    for r in (effect_default, by_property):
        assert r.reachable
        # one crossing edge (>= 5 km at cost 1) now costs 50 times as much
        assert r.cost >= BASE + 49 * H - 1e-6
        assert len(crossing_heights(r)) == 1
    assert by_property.cost == pytest.approx(effect_default.cost)


def test_penalised_edges_keep_their_ids_and_the_rest_is_untouched() -> None:
    g0 = graph()
    effect = WallEffect(penalty=10.0)
    factors = effect.crossing_factors(g0, frontier())
    g1 = effect.routing(g0, context(walls=frontier()))
    hit = factors > 1
    assert hit.sum() == len(g0.arcs_crossing([(WALL_X, -1e3), (WALL_X, SIDE + 1e3)]))
    np.testing.assert_array_equal(g1.arcs, g0.arcs)
    np.testing.assert_allclose(g1.weights[hit], 10.0 * g0.weights[hit])
    np.testing.assert_array_equal(g1.weights[~hit], g0.weights[~hit])


# ------------------------------------------------------------------------ ring walls

CITY = feature_id("wall", "city")
RING = [(37_500.0, 37_500.0), (62_500.0, 37_500.0), (62_500.0, 62_500.0), (37_500.0, 62_500.0)]
CENTRE, OUTSIDE = (50_000.0, 50_000.0), (10_000.0, 50_000.0)


def city_wall(*gates: Gate) -> WallLayer:
    return WallLayer({CITY: Wall(Polyline(RING, closed=True), gates)}, tol=TOL)


@pytest.mark.parametrize("gate_at", [(37_500.0, 50_000.0), (37_500.0, 37_500.0)])
def test_a_ring_wall_encloses_its_city_until_a_gate_opens(gate_at: tuple[float, float]) -> None:
    closed = apply_routing_effects([WallEffect()], graph(), context(walls=city_wall()))
    assert not closed.shortest_path(CENTRE, OUTSIDE).reachable
    walls = city_wall(Gate(gate_at, 6_000.0))
    solid = walls.geometry(CITY)
    # wherever the gate is, even across the ring's start, the rest of the ring is one piece
    assert solid.geom_type == "LineString"
    assert solid.length == pytest.approx(100_000.0 - 6_000.0)
    opened = apply_routing_effects([WallEffect()], graph(), context(walls=walls))
    assert opened.shortest_path(CENTRE, OUTSIDE).reachable


# ------------------------------------------------------------------- layer contract


def test_wall_layer_is_a_feature_layer_value() -> None:
    walls = frontier()
    assert isinstance(walls, FeatureLayer)
    assert walls.ids == (LIMES,)
    assert dict(walls.properties(LIMES)) == {}
    gated = walls.with_gate(LIMES, Gate((WALL_X, 50_000.0), 2_000.0))
    assert walls.geometry(LIMES).geom_type == "LineString"  # unchanged
    assert gated.geometry(LIMES).geom_type == "MultiLineString"
    two = gated.add(feature_id("wall", "b"), Wall(CatmullRom([(0, 0), (1e4, 5e3), (2e4, 0)])))
    assert two.ids == (feature_id("wall", "b"), LIMES)
    assert two.remove(LIMES).ids == (feature_id("wall", "b"),)
    assert dict(two.with_properties(LIMES, {PENALTY: 3}).properties(LIMES)) == {PENALTY: 3.0}


def test_wall_layer_validation() -> None:
    with pytest.raises(TopologyError, match="intersects itself"):
        WallLayer({LIMES: Wall(Polyline([(0, 0), (10, 10), (10, 0), (0, 10)]))}, tol=TOL)
    with pytest.raises(ValueError, match="farther than width/2"):
        frontier(Gate((WALL_X + 5_000.0, 0.0), 2_000.0))
    with pytest.raises(TopologyError, match="whole wall"):
        frontier(Gate((WALL_X, 50_000.0), 1e6))
    with pytest.raises(ValueError, match="penalty"):
        frontier(**{PENALTY: 0.5})
    with pytest.raises(ValueError, match="width"):
        Gate((0.0, 0.0), 0.0)
    with pytest.raises(KeyError):
        frontier().geometry(feature_id("wall", "nope"))
    with pytest.raises(KeyError):
        WallLayer({}, tol=TOL, properties={LIMES: {}})
    with pytest.raises(TopologyError, match="in use"):
        frontier().add(LIMES, Wall(Polyline([(0, 0), (1, 1)])))
    with pytest.raises(TypeError, match="not a WallLayer"):
        WallEffect().routing(graph(), context(walls=road()))
    with pytest.raises(ValueError, match="penalty"):
        WallEffect(penalty=0.5)


def test_wall_history_explains_when_the_gate_opened() -> None:
    source = Source(SourceKind.HISTORICAL, "chronicle")
    history = FeatureHistory.start(T, frontier(), source)
    gated = history.latest.with_gate(LIMES, Gate((WALL_X, 50_000.0), 4_000.0))
    history = history.record_edit(gated, T + 20, source, "open_gate")
    assert history.changes_of(LIMES)[-1].operation == "open_gate"
    assert history.changes[-1].modified == (LIMES,)
    before = apply_routing_effects([WallEffect()], graph(), context(walls=history.at(T + 10)))
    after = apply_routing_effects([WallEffect()], graph(), context(walls=history.at(T + 30)))
    assert not before.shortest_path(A, B).reachable
    assert after.shortest_path(A, B).cost == pytest.approx(BASE)
