"""The built-in ``rivers`` effect: directed boat travel priced by speed and current,
depth-gated navigability, width-dependent crossings (one crossing, never two or none)
on embedded and feature-only reaches, bridges."""

import numpy as np
import pytest

from eranshahr.features.base import (
    EffectContext,
    FeatureLayer,
    OrderEdge,
    apply_routing_effects,
    effect_order_graph,
    order_effects,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.network import COST_FACTOR, NetworkLayer, RoadEffect
from eranshahr.features.river import (
    BRIDGE_FACTOR,
    HYDRAULICS,
    RIVER_TAG,
    Boats,
    RiverEffect,
    RiverLayer,
    crossing_distance,
)
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh, rectangle_mesh
from eranshahr.space.routing import MESH_LABEL, RoutingGraph

SIDE = 100_000.0
N = 20
H = SIDE / N  # 5 km mesh
PLAIN = rectangle_mesh((0.0, 0.0, SIDE, SIDE), N, N)
STEM_X = 50_000.0  # a mesh column: the embedded river runs along it
FREE_X = 52_500.0  # between two columns: a feature-only river
T = 600.0
WEST, EAST = (20_000.0, 50_000.0), (80_000.0, 50_000.0)
BANK = (20_000.0, 10_000.0), (20_000.0, 90_000.0)
SRC, MOUTH = feature_id("node", "source"), feature_id("node", "mouth")
RIVER = feature_id("river", "euphrates")
BOATS = Boats()
NAVIGABLE_WIDTH = HYDRAULICS.a * (BOATS.draft / HYDRAULICS.c) ** (
    (HYDRAULICS.f + HYDRAULICS.m) / HYDRAULICS.f
)
"""The width whose hydraulic-geometry depth is the default draft (38.6 m)."""


def per_metre(width: float) -> tuple[float, float]:
    """Downstream and upstream boat cost per metre on a channel ``width`` metres wide
    (velocity from the hydraulic geometry of its width)."""
    down, up = BOATS.cost_per_metre(HYDRAULICS.from_width(width)[1])
    return float(down), float(up)


DOWN200, UP200 = per_metre(200.0)


def embedded_mesh() -> Mesh:
    """``PLAIN`` with the column x = 50 km tagged as a river (a constraint curve)."""
    col = [j * (N + 1) + N // 2 for j in range(N + 1)]
    return PLAIN.with_tags({RIVER_TAG: np.column_stack([col[:-1], col[1:]])})


def south_flowing(x: float, width: float | list[float]) -> RiverLayer:
    """A straight river along ``x``, flowing south across the whole domain."""
    layer = RiverLayer({SRC: (x, SIDE), MOUTH: (x, 0.0)}, tol=1.0, widths={})
    return layer.add_edge(RIVER, SRC, MOUTH, width=width)


def graph(mesh: Mesh) -> RoutingGraph:
    return RoutingGraph.from_mesh(MeshField(mesh, np.ones(mesh.n_nodes)))


def with_rivers(mesh: Mesh, **features: FeatureLayer) -> RoutingGraph:
    effects = [RiverEffect()] if "roads" not in features else ["roads", "rivers"]
    return apply_routing_effects(effects, graph(mesh), EffectContext(T, mesh, features))


def cost(g: RoutingGraph, a: tuple[float, float], b: tuple[float, float]) -> float:
    return g.shortest_path(a, b).cost


@pytest.fixture(params=["embedded", "feature-only"])
def setup(request: pytest.FixtureRequest) -> tuple[Mesh, float]:
    """The mesh and the river's x for each way of representing it."""
    if request.param == "embedded":
        return embedded_mesh(), STEM_X
    return PLAIN, FREE_X


# ------------------------------------------------------------------ one crossing, exactly


@pytest.mark.parametrize("width", [30.0, 200.0, 1_000.0])
def test_crossing_costs_exactly_one_width_dependent_crossing(
    setup: tuple[Mesh, float], width: float
) -> None:
    mesh, x = setup
    g = with_rivers(mesh, rivers=south_flowing(x, width))
    extra = cost(g, WEST, EAST) - cost(graph(mesh), WEST, EAST)
    assert extra == pytest.approx(float(crossing_distance(width)), rel=1e-9)  # not 0, not 2x
    back = cost(g, EAST, WEST) - cost(graph(mesh), EAST, WEST)
    assert back == pytest.approx(extra, rel=1e-9)  # crossing is the same both ways


@pytest.mark.parametrize("width", [NAVIGABLE_WIDTH / 2, 300.0])
def test_walking_along_the_bank_costs_nothing_extra(
    setup: tuple[Mesh, float], width: float
) -> None:
    mesh, x = setup
    g = with_rivers(mesh, rivers=south_flowing(x, width))
    base = graph(mesh)
    east_bank = (70_000.0, 5_000.0), (80_000.0, 95_000.0)
    hops = [
        ((45_000.0, 30_000.0), (45_000.0, 40_000.0)),
        ((55_000.0, 70_000.0), (60_000.0, 60_000.0)),
    ]
    for a, b in [BANK, east_bank, *hops]:
        for p, q in ((a, b), (b, a)):
            if width < NAVIGABLE_WIDTH or (p, q) in hops or (q, p) in hops:
                # no boat to take (or not worth a crossing): exactly the walk
                assert cost(g, p, q) == pytest.approx(cost(base, p, q), rel=1e-12)
            else:  # a long trip may take the boat, never paying more than the walk
                assert cost(g, p, q) <= cost(base, p, q) * (1 + 1e-12)


def test_crossing_cost_uses_the_local_width() -> None:
    narrowing = south_flowing(FREE_X, [400.0, 100.0])  # 400 m at the source, 100 at the mouth
    g = with_rivers(PLAIN, rivers=narrowing)
    north = (20_000.0, 90_000.0), (80_000.0, 90_000.0)
    south = (20_000.0, 10_000.0), (80_000.0, 10_000.0)
    base = cost(graph(PLAIN), *north)
    # 10 km and 90 km downstream of the source
    assert cost(g, *north) - base == pytest.approx(float(crossing_distance(370.0)), rel=1e-9)
    assert cost(g, *south) - base == pytest.approx(float(crossing_distance(130.0)), rel=1e-9)


# ------------------------------------------------------------------- directed boat travel


def test_downstream_is_cheaper_than_upstream_on_an_embedded_stem() -> None:
    g = with_rivers(embedded_mesh(), rivers=south_flowing(STEM_X, 200.0))
    upper, lower = (STEM_X, 90_000.0), (STEM_X, 10_000.0)  # both river nodes
    down, up = cost(g, upper, lower), cost(g, lower, upper)
    assert down == pytest.approx(DOWN200 * 80_000.0, rel=1e-12)
    assert up == pytest.approx(UP200 * 80_000.0, rel=1e-12)
    boats = g.arcs_labelled("rivers")
    assert len(boats) == 2 * N  # two arcs per tagged mesh edge
    south = np.diff(g.coords[g.arcs[boats]][:, :, 1], axis=1).ravel() < 0
    np.testing.assert_allclose(g.weights[boats][south] / g.weights[boats][~south], DOWN200 / UP200)
    # travel time: freight * u_walk / (u_b + v) down, / max(u_b - v, u_tow) up
    v = float(HYDRAULICS.from_width(200.0)[1])
    assert pytest.approx(BOATS.freight * BOATS.walk_speed / (BOATS.boat_speed + v)) == DOWN200
    assert (
        pytest.approx(BOATS.freight * BOATS.walk_speed / max(BOATS.boat_speed - v, BOATS.tow_speed))
        == UP200
    )


def test_downstream_is_cheaper_than_upstream_on_a_feature_only_reach() -> None:
    g = with_rivers(PLAIN, rivers=south_flowing(FREE_X, 200.0))
    upper, lower = (FREE_X, 90_000.0), (FREE_X, 10_000.0)
    down, up = cost(g, upper, lower), cost(g, lower, upper)
    walk = cost(graph(PLAIN), upper, lower)
    # boarding and alighting cost one crossing in all; then 80 km by boat
    boat = float(crossing_distance(200.0))
    assert down < up < walk
    assert down == pytest.approx(boat + DOWN200 * 80_000.0 + 2 * H / 2, rel=0.05)
    assert up - down == pytest.approx((UP200 - DOWN200) * 80_000.0, rel=0.02)
    assert {g.label_of(int(k)) for k in range(g.n_arcs)} >= {"rivers", "rivers.access"}


def test_a_narrow_reach_has_no_boats_but_still_costs_to_cross(setup: tuple[Mesh, float]) -> None:
    mesh, x = setup
    width = NAVIGABLE_WIDTH / 2
    g = with_rivers(mesh, rivers=south_flowing(x, width))
    assert g.arcs_labelled("rivers").size == 0
    assert g.arcs_labelled("rivers.access").size == 0
    assert g.n_nodes == mesh.n_nodes
    upper, lower = (x, 90_000.0), (x, 10_000.0)
    assert cost(g, upper, lower) == pytest.approx(cost(g, lower, upper))
    extra = cost(g, WEST, EAST) - cost(graph(mesh), WEST, EAST)
    assert extra == pytest.approx(float(crossing_distance(width)), rel=1e-9)
    # 10 m at the source, 100 m at the mouth: deep enough (38.6 m wide) from 31.8 km
    widening = with_rivers(mesh, rivers=south_flowing(x, [10.0, 100.0]))
    boats = widening.arcs_labelled("rivers")
    assert 0 < len(boats) < 2 * N
    boat_y = widening.coords[widening.arcs[boats]][:, :, 1]
    first = SIDE - (NAVIGABLE_WIDTH - 10.0) / 90.0 * SIDE  # y where the depth reaches the draft
    assert boat_y.max() <= first + 1e-6
    assert boat_y.max() > first - H - 1e-6  # the first step fully deep enough


# ------------------------------------------------------------------------------ bridges


def road(y: float) -> NetworkLayer:
    a, b = feature_id("town", "a"), feature_id("town", "b")
    net = NetworkLayer({a: (20_000.0, y), b: (80_000.0, y)}, tol=1.0)
    return net.add_edge(feature_id("road", "ab"), a, b, properties={COST_FACTOR: 0.2})


def test_a_road_bridges_the_river(setup: tuple[Mesh, float]) -> None:
    mesh, x = setup
    width = 400.0
    full = float(crossing_distance(width))
    ctx = EffectContext(T, mesh, {"rivers": south_flowing(x, width), "roads": road(50_000.0)})
    roads_only = apply_routing_effects(["roads"], graph(mesh), ctx)
    g = apply_routing_effects(["rivers", "roads"], graph(mesh), ctx)  # rivers after roads
    by_road = cost(g, WEST, EAST) - cost(roads_only, WEST, EAST)
    assert by_road == pytest.approx(BRIDGE_FACTOR * full, rel=1e-9)
    bridge = g.arcs_labelled("rivers.bridge")
    # the road segment over the river, both ways; on the stem a road vertex lies in the
    # water, so the two segments meeting there pay half a (bridged) crossing each
    assert len(bridge) == (4 if x == STEM_X else 2)
    assert g.arcs_labelled("roads").size == roads_only.arcs_labelled("roads").size - len(bridge)
    # away from the road, crossing costs in full
    north = (20_000.0, 90_000.0), (80_000.0, 90_000.0)
    assert cost(g, *north) - cost(roads_only, *north) == pytest.approx(full, rel=1e-9)


def test_an_embedded_bridge_lowers_the_crossing_at_its_river_node() -> None:
    mesh = embedded_mesh()
    width = 400.0
    full = float(crossing_distance(width))
    ctx = EffectContext(T, mesh, {"rivers": south_flowing(STEM_X, width), "roads": road(50_000.0)})
    g = apply_routing_effects(["roads", "rivers"], graph(mesh), ctx)
    bridge_node = int(g.nearest_nodes([[STEM_X, 50_000.0]])[0])
    plain = graph(mesh)
    entering = (g.arcs[:, 1] == bridge_node) & (g.arc_mesh >= 0)
    entering &= g.arcs[:, 0] != bridge_node - (N + 1)  # not along the river
    entering &= g.arcs[:, 0] != bridge_node + (N + 1)
    extra = g.weights[entering] - plain.weights[g.arc_mesh[entering] * 2]
    np.testing.assert_allclose(extra, BRIDGE_FACTOR * full / 2)
    leaving = (g.arcs[:, 0] == bridge_node) & (g.arc_mesh >= 0)
    leaving &= g.arcs[:, 1] != bridge_node - (N + 1)
    leaving &= g.arcs[:, 1] != bridge_node + (N + 1)
    extra = g.weights[leaving] - plain.weights[g.arc_mesh[leaving] * 2]
    np.testing.assert_allclose(extra, BRIDGE_FACTOR * full / 2)
    assert entering.sum() == leaving.sum() > 0
    # cross-country, just off the road, travellers use the bridge
    a, b = (40_000.0, 50_000.0), (60_000.0, 50_000.0)
    no_road = with_rivers(mesh, rivers=south_flowing(STEM_X, width))
    assert cost(no_road, a, b) - cost(plain, a, b) == pytest.approx(full)
    assert cost(g, a, b) < cost(plain, a, b) + full / 2


# ------------------------------------------------------------- labels, names and errors


def test_raised_arcs_are_relabelled_and_keep_their_mesh_edge(setup: tuple[Mesh, float]) -> None:
    mesh, x = setup
    g0 = graph(mesh)
    g = with_rivers(mesh, rivers=south_flowing(x, 100.0))
    raised = g.arcs_labelled("rivers.crossing")
    assert len(raised) > 0
    np.testing.assert_array_equal(g.arcs[raised], g0.arcs[raised])  # same arcs, same order
    np.testing.assert_array_equal(g.arc_mesh[: g0.n_arcs], g0.arc_mesh)
    assert np.all(g.weights[raised] > g0.weights[raised])
    untouched = g.arcs_labelled(MESH_LABEL)
    np.testing.assert_array_equal(g.weights[untouched], g0.weights[untouched])


def test_rivers_run_after_roads_if_present() -> None:
    ctx = EffectContext(T, PLAIN, {"rivers": south_flowing(FREE_X, 100.0), "roads": road(5e4)})
    g = apply_routing_effects(["rivers", "roads"], graph(PLAIN), ctx)
    assert {"roads", "rivers", "rivers.bridge"} <= set(g.labels)
    assert [e.name for e in order_effects(["rivers", "roads"])] == ["roads", "rivers"]
    order = effect_order_graph(["rivers", "roads"])
    assert order.edges == (OrderEdge("roads", "rivers", "after", "rivers"),)
    # a soft constraint: rivers alone (by name too) run fine
    for alone in (apply_routing_effects(["rivers"], graph(PLAIN), ctx),):
        assert "roads" not in alone.labels
        assert "rivers.crossing" in alone.labels
    assert effect_order_graph(["rivers"]).edges == ()
    # roads without rivers still work, and rivers ignore other effects' arcs
    assert apply_routing_effects([RoadEffect()], graph(PLAIN), ctx).labels[1] == "roads"


def test_river_effect_errors() -> None:
    mesh = embedded_mesh()
    g = graph(mesh)
    with pytest.raises(ValueError, match="tagged 'river'"):
        RiverEffect().routing(g, EffectContext(T, mesh, {"rivers": south_flowing(80_000.0, 100.0)}))
    with pytest.raises(TypeError, match="not a RiverLayer"):
        RiverEffect().routing(g, EffectContext(T, mesh, {"rivers": road(5e4)}))
    with pytest.raises(ValueError, match="mesh nodes"):
        RiverEffect().routing(
            graph(rectangle_mesh((0, 0, 1, 1), 2, 2)),
            EffectContext(T, mesh, {"rivers": south_flowing(STEM_X, 100.0)}),
        )
    with pytest.raises(ValueError, match="access_spacing"):
        RiverEffect(access_spacing=0.0)
    empty = RiverLayer({SRC: (0.0, 0.0)}, tol=1.0, widths={})
    assert RiverEffect().routing(g, EffectContext(T, mesh, {"rivers": empty})) is g


# ------------------------------------------------- one rule for every arc (review findings)


def arc(g: RoutingGraph, p: tuple[float, float], q: tuple[float, float]) -> int:
    """The index of the mesh arc from the node at ``p`` to the node at ``q``."""
    a, b = (int(k) for k in g.nearest_nodes([p, q]))
    hits = np.flatnonzero((g.arcs[:, 0] == a) & (g.arcs[:, 1] == b) & (g.arc_mesh >= 0))
    assert len(hits) == 1
    return int(hits[0])


def test_road_access_arcs_pay_the_crossing_and_are_no_bridges() -> None:
    """Finding 1: an access arc from a road vertex to a mesh node across an embedded stem
    paid nothing; now it pays the crossing in full (it is not a road arc)."""
    nodes = [
        (0, 0), (10_000, 0), (20_000, 0), (5_000, -1_500), (15_000, -1_500), (0, -3_000),
        (10_000, -3_000), (20_000, -3_000), (0, 4_000), (10_000, 4_000), (20_000, 4_000),
    ]  # fmt: skip
    r0, r1, r2, s0, s1, b0, b1, b2, n0, n1, n2 = range(11)
    tris = [
        (r0, s0, r1), (r1, s1, r2), (r0, b0, s0), (b0, b1, s0), (s0, b1, r1), (r1, b1, s1),
        (b1, b2, s1), (s1, b2, r2), (r0, r1, n0), (r1, n1, n0), (r1, r2, n1), (r2, n2, n1),
    ]  # fmt: skip
    mesh = Mesh(nodes, tris, tags={RIVER_TAG: [(r0, r1), (r1, r2)]})
    src, mouth = feature_id("node", "src"), feature_id("node", "mouth")
    river = RiverLayer({src: (0, 0), mouth: (20_000, 0)}, tol=1.0, widths={})
    river = river.add_edge(feature_id("river", "r"), src, mouth, width=300.0)
    a, b = feature_id("town", "a"), feature_id("town", "b")
    north_road = NetworkLayer({a: (5_000, 300), b: (5_000, 3_800)}, tol=1.0).add_edge(
        feature_id("road", "ab"), a, b, properties={COST_FACTOR: 1.0}
    )
    ctx = EffectContext(T, mesh, {"rivers": river, "roads": north_road})
    base = graph(mesh)
    g = apply_routing_effects(["roads", "rivers"], base, ctx)
    full = float(crossing_distance(300.0))
    p, q = nodes[n0], nodes[s0]
    assert cost(g, p, q) == pytest.approx(cost(base, p, q) + full, rel=1e-12)
    # the access arc from the road's south end to s0 crosses the stem: a full crossing
    roads_only = apply_routing_effects(["roads"], base, ctx)
    access = roads_only.arcs_labelled("roads.access")
    crossing = access[roads_only.coords[roads_only.arcs[access]][:, :, 1].min(axis=1) < 0]
    assert len(crossing) == 2  # both ways
    np.testing.assert_allclose(g.weights[crossing] - roads_only.weights[crossing], full)
    assert set(g.arcs_labelled("roads.access")) >= set(crossing.tolist())  # label kept


def test_two_parallel_stems_cost_two_crossings() -> None:
    """Finding 2: the mesh edge between river nodes of two stems was free."""
    cols = []
    for i in (N // 2, N // 2 + 1):
        col = [j * (N + 1) + i for j in range(N + 1)]
        cols.append(np.column_stack([col[:-1], col[1:]]))
    mesh = PLAIN.with_tags({RIVER_TAG: np.concatenate(cols)})
    n = feature_id
    layer = RiverLayer(
        {n("node", "a"): (STEM_X, SIDE), n("node", "b"): (STEM_X, 0.0),
         n("node", "c"): (STEM_X + H, SIDE), n("node", "d"): (STEM_X + H, 0.0)},
        tol=1.0, widths={},
    )  # fmt: skip
    layer = layer.add_edge(n("river", "tigris"), n("node", "a"), n("node", "b"), width=500.0)
    layer = layer.add_edge(n("river", "euphrates"), n("node", "c"), n("node", "d"), width=500.0)
    g = with_rivers(mesh, rivers=layer)
    w, e = (40_000.0, 50_000.0), (65_000.0, 50_000.0)
    two = 2 * float(crossing_distance(500.0))
    assert cost(g, w, e) - cost(graph(mesh), w, e) == pytest.approx(two, rel=1e-12)
    assert cost(g, e, w) - cost(graph(mesh), e, w) == pytest.approx(two, rel=1e-12)
    between = arc(g, (STEM_X, 50_000.0), (STEM_X + H, 50_000.0))  # leave one, enter the other
    assert g.weights[between] - graph(mesh).weights[between] == pytest.approx(two / 2)


def confluence(tributary: float = 30.0) -> RiverLayer:
    """The 300 m stem along x = 50 km, joined at (50 km, 50 km) by a tributary (its id
    sorts before the stem's pieces)."""
    c, src = feature_id("node", "confluence"), feature_id("node", "trib_src")
    layer = south_flowing(STEM_X, 300.0).add_node(c, (STEM_X, 50_000.0))
    layer = layer.add_node(src, (20_000.0, 80_000.0))
    return layer.add_edge(feature_id("river", "diyala"), src, c, width=tributary)


@pytest.mark.parametrize("tributary", [30.0, 1_000.0])
def test_a_confluence_node_has_the_widest_lines_width(tributary: float) -> None:
    """Finding 4: the nearest-segment tie-break gave the confluence node the tributary's
    width: boats stopped there and crossing it was cheap. Now the widest line wins,
    whichever it is."""
    mesh = embedded_mesh()
    main = with_rivers(mesh, rivers=south_flowing(STEM_X, 300.0))
    joined = with_rivers(mesh, rivers=confluence(tributary))
    boats = joined.arcs[joined.arcs_labelled("rivers")]
    on_stem = (boats < mesh.n_nodes).all(axis=1)  # the tributary's own boats aside
    assert on_stem.sum() == len(main.arcs_labelled("rivers")) == 2 * N
    up, low = (STEM_X, 90_000.0), (STEM_X, 10_000.0)
    down300 = per_metre(300.0)[0] * 80_000.0
    if tributary < 300.0:
        assert cost(joined, up, low) == pytest.approx(down300, rel=1e-12)
    else:  # the confluence node has the wider (faster) line's current: a little cheaper
        assert down300 * 0.95 < cost(joined, up, low) < down300
    widest = float(crossing_distance(max(300.0, tributary)))
    node, g0 = (STEM_X, 50_000.0), graph(mesh)
    for p in ((STEM_X - H, 50_000.0), (STEM_X + H, 50_000.0)):  # arriving and leaving
        for a, b in ((p, node), (node, p)):
            i = arc(joined, a, b)
            assert joined.weights[i] - g0.weights[i] == pytest.approx(widest / 2)
    if tributary < 300.0:  # crossing the stem right there is the cheapest
        w, e = (45_000.0, 50_000.0), (55_000.0, 50_000.0)
        assert cost(joined, w, e) - cost(g0, w, e) == pytest.approx(widest)


def test_a_node_shared_by_several_edges_counts_once() -> None:
    """Finding 5: an arc through a river node where two pieces meet paid one crossing per
    piece."""
    landing = feature_id("node", "landing")
    lay = south_flowing(FREE_X, 300.0).add_node(landing, (FREE_X, 50_000.0))
    assert len(lay.ids) == 2
    g = with_rivers(PLAIN, rivers=lay)
    full = float(crossing_distance(300.0))
    assert cost(g, WEST, EAST) - cost(graph(PLAIN), WEST, EAST) == pytest.approx(full)
    through = arc(g, (STEM_X, 50_000.0), (STEM_X + H, 50_000.0))
    assert g.weights[through] - graph(PLAIN).weights[through] == pytest.approx(full)
    # the same with the shared node on a mesh node: half arriving, half leaving
    on_node = south_flowing(STEM_X, 300.0).add_node(landing, (STEM_X, 50_000.0))
    g = with_rivers(PLAIN, rivers=on_node)
    assert cost(g, WEST, EAST) - cost(graph(PLAIN), WEST, EAST) == pytest.approx(full)
    arriving = arc(g, (STEM_X - H, 50_000.0), (STEM_X, 50_000.0))
    assert g.weights[arriving] - graph(PLAIN).weights[arriving] == pytest.approx(full / 2)


@pytest.mark.parametrize("dx", [0.0, 5e-6, -5e-6, 1e-3, -0.5, 0.5, 40.0])
def test_a_line_near_a_mesh_node_costs_one_crossing_both_ways(dx: float) -> None:
    """Finding 6: within float noise of a mesh node, crossing was free one way."""
    g = with_rivers(PLAIN, rivers=south_flowing(STEM_X + dx, 30.0))
    full = float(crossing_distance(30.0))
    for p, q in ((WEST, EAST), (EAST, WEST)):
        assert cost(g, p, q) - cost(graph(PLAIN), p, q) == pytest.approx(full, rel=1e-12)


def test_walking_along_a_line_costs_nothing() -> None:
    """Arcs lying along a centreline (in the water all the way) pay nothing, both ways."""
    g = with_rivers(PLAIN, rivers=south_flowing(STEM_X, 30.0))  # narrow: no boats
    g0 = graph(PLAIN)
    along = (g.coords[g.arcs[: g0.n_arcs], 0] == STEM_X).all(axis=1)
    assert along.sum() == 2 * N
    np.testing.assert_array_equal(g.weights[: g0.n_arcs][along], g0.weights[along])
    p, q = (STEM_X, 90_000.0), (STEM_X, 10_000.0)
    assert cost(g, p, q) == pytest.approx(cost(g0, p, q))
    assert cost(g, q, p) == pytest.approx(cost(g0, q, p))


def test_arcs_touching_a_stem_node_pay_for_feature_only_reaches() -> None:
    """Finding 7: arcs with an embedded river node at one end never paid for the
    feature-only reaches they crossed."""
    mesh = embedded_mesh()
    reach_src, reach_end = feature_id("node", "r0"), feature_id("node", "r1")
    rivers = south_flowing(STEM_X, 300.0).add_node(reach_src, (STEM_X + H / 2, 60_000.0))
    rivers = rivers.add_node(reach_end, (STEM_X + H / 2, 40_000.0))
    rivers = rivers.add_edge(feature_id("river", "wadi"), reach_src, reach_end, width=30.0)
    g = with_rivers(mesh, rivers=rivers)
    w, e = (40_000.0, 50_000.0), (60_000.0, 50_000.0)
    both = float(crossing_distance(300.0) + crossing_distance(30.0))
    assert cost(g, w, e) - cost(graph(mesh), w, e) == pytest.approx(both)
    leaving = arc(g, (STEM_X, 50_000.0), (STEM_X + H, 50_000.0))  # half the stem, the wadi
    extra = g.weights[leaving] - graph(mesh).weights[leaving]
    assert extra == pytest.approx(
        float(crossing_distance(300.0)) / 2 + float(crossing_distance(30.0))
    )


# ---------------------------------------------------------------- non-uniform terrain


def sloped(mesh: Mesh) -> RoutingGraph:
    """Terrain cost per metre rising from 1 (south-west) to 3 (north-east)."""
    c = 1.0 + mesh.nodes[:, 0] / SIDE + mesh.nodes[:, 1] / SIDE
    return RoutingGraph.from_mesh(MeshField(mesh, c))


def test_halves_use_their_own_ends_cost_and_interior_crossings_interpolate() -> None:
    mesh = embedded_mesh()
    full = float(crossing_distance(200.0))
    ctx = EffectContext(T, mesh, {"rivers": south_flowing(STEM_X, 200.0)})
    g0 = sloped(mesh)
    g = apply_routing_effects(["rivers"], g0, ctx)
    c = g0.node_costs
    west, node, east = (STEM_X - H, 50_000.0), (STEM_X, 50_000.0), (STEM_X + H, 50_000.0)
    kw, kn, ke = (int(k) for k in g0.nearest_nodes([west, node, east]))
    for p, q, k in ((west, node, kn), (node, west, kn), (node, east, kn), (east, node, kn)):
        i = arc(g, p, q)
        assert g.weights[i] - g0.weights[i] == pytest.approx(0.5 * full * c[k], rel=1e-12)
    assert c[kw] != c[kn] != c[ke]
    # an interior crossing at a fifth of the arc: the cost interpolated there
    free = apply_routing_effects(
        ["rivers"],
        sloped(PLAIN),
        EffectContext(T, PLAIN, {"rivers": south_flowing(STEM_X + H / 5, 200.0)}),
    )
    for p, q, t in ((node, east, 0.2), (east, node, 0.8)):
        i = arc(free, p, q)
        a, b = free.arcs[i]
        expected = full * ((1 - t) * c[a] + t * c[b])
        assert free.weights[i] - sloped(PLAIN).weights[i] == pytest.approx(expected, rel=1e-9)


def test_boat_arcs_cost_travel_time_whatever_the_banks() -> None:
    mesh = embedded_mesh()
    g0 = sloped(mesh)
    g = apply_routing_effects(
        ["rivers"], g0, EffectContext(T, mesh, {"rivers": south_flowing(STEM_X, 200.0)})
    )
    boats = g.arcs_labelled("rivers")
    ends = g.arcs[boats]
    south = g.coords[ends[:, 1], 1] < g.coords[ends[:, 0], 1]
    factor = np.where(south, DOWN200, UP200)
    np.testing.assert_allclose(g.weights[boats], H * factor, rtol=1e-12)


def test_navigability_follows_depth_and_boats_follow_the_current() -> None:
    """Depth and velocity profiles, not width: a wide shallow river has no boats; a
    faster current makes the trip downstream cheaper and upstream dearer."""
    mesh = embedded_mesh()

    def river(depth: float, velocity: float) -> RiverLayer:
        layer = RiverLayer({SRC: (STEM_X, SIDE), MOUTH: (STEM_X, 0.0)}, tol=1.0, widths={})
        return layer.add_edge(RIVER, SRC, MOUTH, width=500.0, depth=depth, velocity=velocity)

    shallow = with_rivers(mesh, rivers=river(0.6, 0.5))
    assert shallow.arcs_labelled("rivers").size == 0
    upper, lower = (STEM_X, 90_000.0), (STEM_X, 10_000.0)
    slow = with_rivers(mesh, rivers=river(3.0, 0.3))
    fast = with_rivers(mesh, rivers=river(3.0, 1.2))
    assert cost(fast, upper, lower) < cost(slow, upper, lower)
    assert cost(fast, lower, upper) > cost(slow, lower, upper)
    d, u = BOATS.cost_per_metre(1.2)
    assert cost(fast, upper, lower) == pytest.approx(float(d) * 80_000.0, rel=1e-12)
    assert cost(fast, lower, upper) == pytest.approx(float(u) * 80_000.0, rel=1e-12)
    # deeper boats: the draft is a parameter of the effect
    ctx = EffectContext(T, mesh, {"rivers": river(3.0, 0.3)})
    deep = apply_routing_effects([RiverEffect(boats=Boats(draft=4.0))], graph(mesh), ctx)
    assert deep.arcs_labelled("rivers").size == 0


def test_boarding_from_a_wet_mesh_node_pays_no_second_half() -> None:
    """A feature-only reach along a mesh column: its boat stops' nearest mesh nodes are in
    the water, so their access arcs carry no surcharge (arriving there paid it)."""
    g = with_rivers(PLAIN, rivers=south_flowing(STEM_X, 200.0))
    access = g.arcs_labelled("rivers.access")
    assert len(access) > 0
    trip = cost(g, (STEM_X - H, 90_000.0), (STEM_X - H, 10_000.0))
    walk_in_and_out = 2 * H
    expected = float(crossing_distance(200.0)) + DOWN200 * 80_000.0 + walk_in_and_out
    assert trip == pytest.approx(expected, rel=1e-6)


def test_wetness_is_decided_by_distance_not_by_the_buffer_polygon() -> None:
    """A mesh node within ``eps`` of a river's end, where the buffer polygon (round cap
    approximated by chords) misses it: it is in the water all the same."""
    eps = 0.01 * H + 1.0  # EMBED_DISTANCE_REL * median edge + tol
    phi, d = np.pi / 64, 0.9995 * eps
    src = (STEM_X - d * np.sin(phi), 50_000.0 - d * np.cos(phi))
    layer = RiverLayer({SRC: src, MOUTH: (src[0], 0.0)}, tol=1.0, widths={})
    layer = layer.add_edge(RIVER, SRC, MOUTH, width=100.0)
    g = with_rivers(PLAIN, rivers=layer)
    half = float(crossing_distance(100.0)) / 2
    for p, q in (
        ((STEM_X - H, 50_000.0), (STEM_X, 50_000.0)),
        ((STEM_X, 50_000.0), (STEM_X + H, 50_000.0)),
    ):
        for a, b in ((p, q), (q, p)):
            i = arc(g, a, b)
            assert g.weights[i] - graph(PLAIN).weights[i] == pytest.approx(half)


def test_rivers_with_centrelines_of_different_lengths() -> None:
    """Regression: the water zone is built from every centreline at once; centrelines
    with different numbers of points must not break it."""
    a, b, c = feature_id("node", "a"), feature_id("node", "b"), feature_id("node", "c")
    layer = RiverLayer(
        {a: (30_000.0, SIDE), b: (30_000.0, 0.0), c: (70_000.0, SIDE)}, tol=1.0, widths={}
    )
    layer = layer.add_edge(feature_id("river", "straight"), a, b, width=300.0)
    d = feature_id("node", "d")
    layer = layer.add_node(d, (75_000.0, 0.0))
    via = [(60_000.0, 70_000.0), (80_000.0, 30_000.0)]
    layer = layer.add_edge(feature_id("river", "bendy"), c, d, via, width=300.0)
    lengths = {len(layer.centreline(e)[0]) for e in layer.ids}
    assert len(lengths) == 2
    g = with_rivers(PLAIN, rivers=layer)
    west, middle = (10_000.0, 50_000.0), (50_000.0, 50_000.0)
    assert cost(g, west, middle) > cost(graph(PLAIN), west, middle)  # a crossing
