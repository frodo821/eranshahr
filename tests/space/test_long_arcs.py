"""Long arcs of the routing graph (``RoutingGraph.from_mesh(cost, rings=2)``): metric
accuracy, exact pricing, and the routing effects acting on them as on edge arcs."""

import numpy as np
import pytest
import shapely
from scipy.sparse.csgraph import dijkstra

from eranshahr.features.base import EffectContext, apply_routing_effects
from eranshahr.features.ids import feature_id
from eranshahr.features.network import COST_FACTOR, NetworkLayer, RoadEffect
from eranshahr.features.river import RIVER_TAG, RiverEffect, RiverLayer, crossing_distance
from eranshahr.features.spline import Polyline
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh, rectangle_mesh
from eranshahr.space.routing import LONG_LABEL, MESH_LABEL, RoutingGraph
from eranshahr.systems.movement import mesh_edge_costs
from examples.walls import Gate, Wall, WallEffect, WallLayer

SIDE = 100_000.0
N = 20
LATTICE = rectangle_mesh((0.0, 0.0, SIDE, SIDE), N, N)


def graded() -> Mesh:
    nodes = LATTICE.nodes.copy()
    nodes[:, 0] = SIDE * (nodes[:, 0] / SIDE) ** 1.6
    nodes[:, 1] = SIDE * (nodes[:, 1] / SIDE) ** 1.3
    return Mesh(nodes, LATTICE.triangles)


def uniform(mesh: Mesh, rings: int) -> RoutingGraph:
    return RoutingGraph.from_mesh(MeshField(mesh, np.ones(mesh.n_nodes)), rings=rings)


def ratios(mesh: Mesh, rings: int) -> np.ndarray:
    p = mesh.nodes
    straight = np.linalg.norm(p[:, None] - p[None], axis=2)
    far = straight > 30_000.0
    return np.asarray(dijkstra(uniform(mesh, rings).to_csgraph())[far] / straight[far])


@pytest.mark.parametrize(
    ("mesh", "edge_max", "long_max", "long_median"),
    [(LATTICE, 1.09, 1.03, 1.015), (graded(), 1.16, 1.065, 1.01)],
    ids=["lattice", "graded"],
)
def test_long_arcs_bring_paths_close_to_the_straight_line(
    mesh: Mesh, edge_max: float, long_max: float, long_median: float
) -> None:
    edge, long = ratios(mesh, 1), ratios(mesh, 2)
    assert edge.max() < edge_max
    assert np.median(edge) > 1.04  # the distortion the long arcs remove
    assert long.min() >= 1.0 - 1e-12  # never shorter than the straight line
    assert long.max() < long_max
    assert np.median(long) < long_median


def test_long_arcs_are_the_two_ring_and_priced_by_the_exact_cost_integral() -> None:
    a, b = 1.0, 2.0 / SIDE  # cost 1 + 2 x / SIDE: linear, so P1-exact
    cost = MeshField(LATTICE, a + b * LATTICE.nodes[:, 0] + 0.5 * b * LATTICE.nodes[:, 1])
    g = RoutingGraph.from_mesh(cost, rings=2)
    base = RoutingGraph.from_mesh(cost)
    assert g.labels == (MESH_LABEL, LONG_LABEL)
    assert np.array_equal(g.arcs[: base.n_arcs], base.arcs)
    assert np.array_equal(g.weights[: base.n_arcs], base.weights)
    long = g.arcs_labelled(LONG_LABEL)
    assert np.all(g.arc_mesh[long] == -1)
    p0, p1 = g.coords[g.arcs[long, 0]], g.coords[g.arcs[long, 1]]
    mid = 0.5 * (p0 + p1)
    exact = np.linalg.norm(p1 - p0, axis=1) * (a + b * mid[:, 0] + 0.5 * b * mid[:, 1])
    np.testing.assert_allclose(g.weights[long], exact, rtol=1e-12)
    # two ways, same weight; no pair is also a mesh edge; hop distance exactly 2
    pairs = {tuple(x) for x in g.arcs[long].tolist()}
    assert all((k, i) in pairs for i, k in pairs)
    edges = {tuple(sorted(e)) for e in LATTICE.edges.tolist()}
    assert not any(tuple(sorted(p)) in edges for p in pairs)
    hops = dijkstra(base.to_csgraph(), unweighted=True)
    assert all(hops[i, k] == 2 for i, k in pairs)
    # every 2-hop pair of the convex lattice is there
    assert len(pairs) == int((hops == 2).sum())
    # deterministic
    again = RoutingGraph.from_mesh(cost, rings=2)
    assert np.array_equal(again.arcs, g.arcs)
    assert np.array_equal(again.weights, g.weights)
    with pytest.raises(ValueError, match="rings"):
        RoutingGraph.from_mesh(cost, rings=0)


def test_a_long_arc_never_leaves_the_domain() -> None:
    """An L-shaped mesh: no long arc cuts across the missing quadrant."""
    keep = LATTICE.centroids[:, 0] < SIDE / 2
    keep |= LATTICE.centroids[:, 1] < SIDE / 2
    tri = LATTICE.triangles[keep]
    used = np.unique(tri)
    renum = np.full(LATTICE.n_nodes, -1)
    renum[used] = np.arange(len(used))
    mesh = Mesh(LATTICE.nodes[used], renum[tri])
    g = uniform(mesh, 2)
    notch = shapely.box(SIDE / 2, SIDE / 2, SIDE, SIDE).buffer(-1.0)
    segs = shapely.linestrings(g.coords[g.arcs])
    assert not shapely.intersects(segs, notch).any()
    # but the long arcs along the notch's edges are there
    corner = int(np.flatnonzero(np.all(np.isclose(mesh.nodes, [SIDE / 2, SIDE / 2]), axis=1))[0])
    assert (g.arcs[g.arcs_labelled(LONG_LABEL), 0] == corner).sum() > 0


WALL_X = 52_500.0  # between two node columns


@pytest.mark.parametrize("gate", [False, True])
def test_a_long_arc_never_jumps_a_wall(gate: bool) -> None:
    gates = (Gate((WALL_X, 50_000.0), 2_000.0),) if gate else ()
    wall = Wall(Polyline([(WALL_X, -1_000.0), (WALL_X, SIDE + 1_000.0)]), gates)
    walls = WallLayer({feature_id("wall", "w"): wall}, tol=1.0)
    ctx = EffectContext(0.0, LATTICE, {"walls": walls})
    g = apply_routing_effects([WallEffect()], uniform(LATTICE, 2), ctx)
    x0, x1 = g.coords[g.arcs[:, 0], 0], g.coords[g.arcs[:, 1], 0]
    across = (x0 - WALL_X) * (x1 - WALL_X) < 0
    if not gate:
        assert not across.any()
        assert not g.shortest_path((20_000.0, 50_000.0), (80_000.0, 50_000.0)).reachable
    else:
        # only through the gate (2 km wide at y = 50 km)
        y = g.coords[g.arcs[across, 0], 1] + (WALL_X - x0[across]) / (x1[across] - x0[across]) * (
            g.coords[g.arcs[across, 1], 1] - g.coords[g.arcs[across, 0], 1]
        )
        assert across.any()
        assert np.all(np.abs(y - 50_000.0) <= 1_000.0 + 1e-6)
    # a penalising wall multiplies long arcs as it does edge arcs
    soft = WallEffect(penalty=5.0)
    base = uniform(LATTICE, 2)
    pen = apply_routing_effects([soft], base, ctx)
    bx0, bx1 = base.coords[base.arcs[:, 0], 0], base.coords[base.arcs[:, 1], 0]
    hit = (bx0 - WALL_X) * (bx1 - WALL_X) < 0
    long = base.arc_label == base.labels.index(LONG_LABEL)
    if not gate:
        assert (hit & long).any()
        np.testing.assert_allclose(pen.weights[hit], 5.0 * base.weights[hit])


RIVER_X = 52_500.0


def feature_river(width: float = 300.0) -> RiverLayer:
    """A feature-only south-flowing river between two node columns."""
    src, mouth = feature_id("node", "s"), feature_id("node", "m")
    river = RiverLayer({src: (RIVER_X, SIDE + 1.0), mouth: (RIVER_X, -1.0)}, tol=1.0, widths={})
    return river.add_edge(feature_id("river", "r"), src, mouth, width=width)


def test_a_long_arc_crossing_a_river_pays_the_crossing() -> None:
    base = uniform(LATTICE, 2)
    ctx = EffectContext(0.0, LATTICE, {"rivers": feature_river()})
    g = apply_routing_effects([RiverEffect()], base, ctx)
    full = float(crossing_distance(300.0))
    x0, x1 = base.coords[base.arcs[:, 0], 0], base.coords[base.arcs[:, 1], 0]
    across = (x0 - RIVER_X) * (x1 - RIVER_X) < 0
    long = base.arc_label == base.labels.index(LONG_LABEL)
    assert (across & long).any()
    n = base.n_arcs
    np.testing.assert_allclose(g.weights[:n][across], base.weights[across] + full)
    np.testing.assert_allclose(g.weights[:n][~across], base.weights[~across])
    # long arcs keep their label (so exchange can leave them out)
    assert np.all(g.arc_label[:n][long] == g.labels.index(LONG_LABEL))
    # a route across costs at least the straight line plus one crossing, and only one
    a, b = (20_000.0, 50_000.0), (80_000.0, 50_000.0)
    r = g.shortest_path(a, b)
    assert 60_000.0 + full - 1e-6 <= r.cost <= 60_000.0 * 1.03 + full


def embedded_river_mesh() -> tuple[Mesh, RiverLayer]:
    col = [j * (N + 1) + N // 2 for j in range(N + 1)]
    mesh = LATTICE.with_tags({RIVER_TAG: np.column_stack([col[:-1], col[1:]])})
    src, mouth = feature_id("node", "s"), feature_id("node", "m")
    river = RiverLayer({src: (SIDE / 2, SIDE), mouth: (SIDE / 2, 0.0)}, tol=1.0, widths={})
    return mesh, river.add_edge(feature_id("river", "r"), src, mouth, width=300.0)


def test_long_arcs_along_a_river_or_road_are_no_shortcut() -> None:
    mesh, river = embedded_river_mesh()
    ctx = EffectContext(0.0, mesh, {"rivers": river})
    short = apply_routing_effects([RiverEffect()], uniform(mesh, 1), ctx)
    long = apply_routing_effects([RiverEffect()], uniform(mesh, 2), ctx)
    # long arcs between river nodes walk (terrain price, no boat discount, no crossing)
    la = long.arcs_labelled(LONG_LABEL)
    on = np.isclose(long.coords[long.arcs[la], 0], SIDE / 2).all(axis=1)
    assert on.any()
    lengths = np.linalg.norm(np.diff(long.coords[long.arcs[la[on]]], axis=1)[:, 0], axis=1)
    np.testing.assert_allclose(long.weights[la[on]], lengths)
    # boat trips are unchanged; long arcs can only help where they should
    top, bottom = (SIDE / 2, SIDE), (SIDE / 2, 0.0)
    assert long.shortest_path(top, bottom).cost == pytest.approx(
        short.shortest_path(top, bottom).cost
    )
    assert long.shortest_path(bottom, top).cost == pytest.approx(
        short.shortest_path(bottom, top).cost
    )
    # crossing the embedded river still costs one crossing on either graph
    full = float(crossing_distance(300.0))
    west, east = (20_000.0, 50_000.0), (80_000.0, 50_000.0)
    assert long.shortest_path(west, east).cost >= 60_000.0 + full - 1e-6
    # a road: long arcs do not undercut it
    a, b = feature_id("t", "a"), feature_id("t", "b")
    net = NetworkLayer({a: (10_000.0, 20_000.0), b: (90_000.0, 20_000.0)}, tol=1.0)
    net = net.add_edge(feature_id("road", "ab"), a, b, properties={COST_FACTOR: 0.2})
    rctx = EffectContext(0.0, LATTICE, {"roads": net})
    r1 = apply_routing_effects([RoadEffect()], uniform(LATTICE, 1), rctx)
    r2 = apply_routing_effects([RoadEffect()], uniform(LATTICE, 2), rctx)
    p, q = (10_000.0, 20_000.0), (90_000.0, 20_000.0)
    assert r2.shortest_path(p, q).cost == pytest.approx(r1.shortest_path(p, q).cost)
    assert r2.shortest_path(p, q).cost == pytest.approx(0.2 * 80_000.0)


@pytest.mark.parametrize("with_river", [False, True])
def test_exchange_costs_ignore_long_arcs(with_river: bool) -> None:
    mesh, river = embedded_river_mesh()
    effects = [RiverEffect()] if with_river else []
    ctx = EffectContext(0.0, mesh, {"rivers": river})
    cost = MeshField(mesh, 1.0 + np.random.default_rng(1).random(mesh.n_nodes))
    one = apply_routing_effects(effects, RoutingGraph.from_mesh(cost), ctx)
    two = apply_routing_effects(effects, RoutingGraph.from_mesh(cost, rings=2), ctx)
    a, b = mesh_edge_costs(one, mesh), mesh_edge_costs(two, mesh)
    np.testing.assert_array_equal(a.forward, b.forward)
    np.testing.assert_array_equal(a.backward, b.backward)
