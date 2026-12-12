"""RoutingGraph: construction from a cost field, routes, road overlays, wall crossings."""

import numpy as np
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st

from eranshahr.features.ids import feature_id
from eranshahr.features.network import COST_FACTOR, ONE_WAY, NetworkLayer
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh, rectangle_mesh
from eranshahr.space.routing import MESH_LABEL, RoutingGraph

SIDE = 100_000.0
N_CELLS = 20  # 5 km cells


def square_mesh(n: int = N_CELLS) -> Mesh:
    return rectangle_mesh((0.0, 0.0, SIDE, SIDE), n, n)


def uniform_graph(mesh: Mesh, cost: float = 1.0) -> RoutingGraph:
    return RoutingGraph.from_mesh(MeshField(mesh, np.full(mesh.n_nodes, cost)))


def road_network(points: list[tuple[float, float]], cost_factor: float) -> NetworkLayer:
    """A single road through ``points`` (straight segments: a Polyline-like CatmullRom
    would bend, so the road is made of collinear control points only when needed)."""
    a, b = feature_id("town", "a"), feature_id("town", "b")
    net = NetworkLayer({a: points[0], b: points[-1]}, tol=1.0)
    return net.add_edge(
        feature_id("road", "ab"), a, b, via=points[1:-1], properties={COST_FACTOR: cost_factor}
    )


def test_from_mesh_weights_and_bookkeeping() -> None:
    mesh = rectangle_mesh((0.0, 0.0, 3.0, 2.0), 3, 2)
    values = 1.0 + mesh.nodes[:, 0]  # cost grows eastward
    g = RoutingGraph.from_mesh(MeshField(mesh, values))
    n_edges = len(mesh.edges)
    assert (g.n_nodes, g.n_mesh_nodes, g.n_arcs) == (mesh.n_nodes, mesh.n_nodes, 2 * n_edges)
    np.testing.assert_array_equal(g.coords, mesh.nodes)
    np.testing.assert_array_equal(g.arcs[0::2], mesh.edges)  # arc 2e: i -> j
    np.testing.assert_array_equal(g.arcs[1::2], mesh.edges[:, ::-1])  # arc 2e + 1: j -> i
    np.testing.assert_array_equal(g.node_costs, values)
    np.testing.assert_array_equal(g.arc_mesh, np.repeat(np.arange(n_edges), 2))
    np.testing.assert_array_equal(g.arcs_labelled(MESH_LABEL), np.arange(2 * n_edges))
    np.testing.assert_array_equal(g.arcs_of_mesh_edges([3]), [6, 7])
    i, j = mesh.edges.T
    expected = mesh.edge_lengths * (values[i] + values[j]) / 2
    np.testing.assert_allclose(g.weights[0::2], expected, rtol=1e-15)
    np.testing.assert_array_equal(g.weights[1::2], g.weights[0::2])
    m = g.to_csgraph().toarray()
    np.testing.assert_array_equal(m, m.T)  # a terrain-only graph is symmetric
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            RoutingGraph.from_mesh(MeshField(mesh, np.where(mesh.nodes[:, 0] > 2, bad, 1.0)))


def test_csgraph_is_directed_and_keeps_the_cheapest_parallel_arc() -> None:
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    g = RoutingGraph(
        coords,
        3,
        [[0, 1], [1, 2], [1, 0], [0, 1], [2, 1]],
        [5.0, 1.0, 2.0, 3.0, 4.0],
        node_costs=np.ones(3),
    )
    m = g.to_csgraph().toarray()
    assert m[0, 1] == 3.0  # min of the parallel arcs, not their sum
    assert m[1, 0] == 2.0  # the other direction has its own weight
    assert m[1, 2] == 1.0
    assert m[2, 1] == 4.0
    assert m[0, 2] == 0.0
    assert g.to_csgraph() is g.to_csgraph()  # cached
    assert g.shortest_path([0, 0], [2, 0]).cost == 4.0
    assert g.shortest_path([2, 0], [0, 0]).cost == 6.0
    one_way = g.without_arcs([2, 4])  # nothing leads back west
    assert not one_way.shortest_path([2, 0], [0, 0]).reachable
    assert one_way.shortest_path([0, 0], [2, 0]).cost == 4.0


def test_shortest_path_on_a_uniform_grid() -> None:
    mesh = square_mesh()
    g = uniform_graph(mesh, cost=2.0)
    h = SIDE / N_CELLS
    route = g.shortest_path([0.0, 0.0], [10 * h, 0.0])
    assert route.reachable
    assert route.cost == pytest.approx(2.0 * 10 * h, rel=1e-12)  # straight along mesh edges
    assert route.length == pytest.approx(10 * h, rel=1e-12)
    np.testing.assert_array_equal(route.nodes[[0, -1]], [0, 10])
    np.testing.assert_array_equal(route.coords, mesh.nodes[route.nodes])
    # snapping to the nearest mesh node
    near = g.shortest_path([0.3 * h, 0.2 * h], [10.4 * h, -0.1 * h])
    np.testing.assert_array_equal(near.nodes, route.nodes)
    # a diagonal costs more than the straight line, but within the mesh's overestimate
    diag = g.shortest_path([0.0, 0.0], [SIDE, SIDE / 2])
    straight = 2.0 * np.hypot(SIDE, SIDE / 2)
    assert straight < diag.cost <= 1.15 * straight
    same = g.shortest_path([0.0, 0.0], [1.0, 1.0])
    assert same.cost == 0.0
    np.testing.assert_array_equal(same.nodes, [0])


def test_unreachable_route_is_empty() -> None:
    mesh = square_mesh(4)
    g = uniform_graph(mesh)
    wall = np.array([[SIDE / 2 + 1.0, -1.0], [SIDE / 2 + 1.0, SIDE + 1.0]])
    cut = g.without_arcs(g.arcs_crossing(wall))
    route = cut.shortest_path([0.0, 0.0], [SIDE, SIDE])
    assert not route.reachable
    assert route.cost == float("inf")
    assert route.nodes.shape == (0,)
    assert route.coords.shape == (0, 2)
    c = cut.costs([[0.0, 0.0], [SIDE, 0.0]], [[0.0, SIDE], [SIDE, SIDE]])
    assert np.all(np.isfinite(np.diag(c)))
    assert np.all(np.isinf([c[0, 1], c[1, 0]]))


def test_costs_matrix_matches_shortest_paths() -> None:
    mesh = square_mesh(8)
    values = 1.0 + (mesh.nodes[:, 0] / SIDE) ** 2 + mesh.nodes[:, 1] / SIDE
    g = RoutingGraph.from_mesh(MeshField(mesh, values))
    sources = np.array([[0.0, 0.0], [SIDE, SIDE], [0.0, 0.0]])  # repeated source
    targets = np.array([[SIDE / 2, SIDE / 4], [SIDE, 0.0]])
    c = g.costs(sources, targets)
    assert c.shape == (3, 2)
    for s in range(3):
        for t in range(2):
            assert c[s, t] == pytest.approx(g.shortest_path(sources[s], targets[t]).cost)
    np.testing.assert_array_equal(c[0], c[2])
    assert g.costs(np.zeros((0, 2)), targets).shape == (0, 2)


def test_nearest_nodes() -> None:
    mesh = square_mesh(2)
    g, idx = uniform_graph(mesh).with_nodes([[SIDE / 4, SIDE / 4]])
    p = [[SIDE / 4 + 1.0, SIDE / 4]]
    assert g.nearest_nodes(p)[0] < g.n_mesh_nodes
    np.testing.assert_array_equal(g.nearest_nodes(p, mesh_only=False), idx)


def test_arcs_crossing_matches_brute_force() -> None:
    mesh = square_mesh(6)
    g = uniform_graph(mesh)
    line = np.array([[1000.0, 2000.0], [61_000.0, 77_000.0], [90_000.0, 10_000.0]])
    hits = g.arcs_crossing(line)
    segs = shapely.linestrings(g.coords[g.arcs])
    expected = np.flatnonzero(shapely.intersects(segs, shapely.LineString(line)))
    np.testing.assert_array_equal(hits, expected)
    assert np.all(np.diff(hits) > 0)
    ring = np.array([[10_000.0, 10_000.0], [40_000.0, 10_000.0], [40_000.0, 40_000.0]])
    closed = g.arcs_crossing(ring, closed=True)
    expected_ring = np.flatnonzero(shapely.intersects(segs, shapely.LinearRing(ring)))
    np.testing.assert_array_equal(closed, expected_ring)
    assert len(closed) > len(g.arcs_crossing(ring))
    # touching a node counts
    node = mesh.nodes[7]
    other = node + np.array([1.0, 0.3])
    touching = g.arcs_crossing([node, other])
    np.testing.assert_array_equal(
        touching,
        np.flatnonzero(
            (g.arcs == 7).any(axis=1) | shapely.intersects(segs, shapely.LineString([node, other]))
        ),
    )


def test_with_network_structure() -> None:
    mesh = square_mesh(10)  # 10 km cells
    g = uniform_graph(mesh, cost=3.0)
    net = road_network([(12_000.0, 31_000.0), (88_000.0, 31_000.0)], cost_factor=0.5)
    spacing = 4_000.0
    g2 = g.with_network(net, access_spacing=spacing)
    assert g2.labels == (MESH_LABEL, "roads", "roads.access")
    assert g2.n_mesh_nodes == g.n_mesh_nodes
    np.testing.assert_array_equal(g2.arcs[: g.n_arcs], g.arcs)
    new = np.arange(g.n_nodes, g2.n_nodes)
    # 76 km at <= 4 km spacing: 19 segments, 20 points, 2 of them the network nodes
    assert len(new) == 20
    roads = g2.arcs_labelled("roads")
    access = g2.arcs_labelled("roads.access")
    assert len(roads) == 2 * 19  # both ways
    assert len(access) == 2 * 20
    np.testing.assert_array_equal(g2.arcs[roads[1::2]], g2.arcs[roads[0::2]][:, ::-1])
    seg = np.hypot(*(g2.coords[g2.arcs[roads, 1]] - g2.coords[g2.arcs[roads, 0]]).T)
    assert seg.max() <= spacing + 1e-9
    np.testing.assert_allclose(g2.weights[roads], seg * 0.5, rtol=1e-12)
    np.testing.assert_allclose(seg[0::2].sum(), 76_000.0, rtol=1e-12)
    # every new node has access arcs to and from its nearest mesh node, weighed by its cost
    a, m = g2.arcs[access[0::2]].T
    np.testing.assert_array_equal(g2.arcs[access[1::2]], np.column_stack([m, a]))
    np.testing.assert_array_equal(np.sort(a), new)
    np.testing.assert_array_equal(m, g.nearest_nodes(g2.coords[a]))
    dist = np.hypot(*(g2.coords[a] - g2.coords[m]).T)
    np.testing.assert_allclose(g2.weights[access[0::2]], dist * 3.0, rtol=1e-12)
    np.testing.assert_allclose(g2.weights[access[1::2]], dist * 3.0, rtol=1e-12)
    np.testing.assert_array_equal(g2.node_costs[new], 3.0)
    assert np.all(g2.arc_mesh[g.n_arcs :] == -1)
    # the network nodes come first, sorted by id
    np.testing.assert_array_equal(g2.coords[new[:2]], [[12_000.0, 31_000.0], [88_000.0, 31_000.0]])


def test_with_network_shares_junction_nodes_and_floors_access_weights() -> None:
    mesh = square_mesh(10)
    g = uniform_graph(mesh)
    a, b, c = (feature_id("town", k) for k in "abc")
    net = NetworkLayer(
        {a: (10_000.0, 10_000.0), b: (50_000.0, 50_000.0), c: (90_000.0, 10_000.0)}, tol=1.0
    )
    net = net.add_edge(feature_id("road", "1"), a, b, properties={COST_FACTOR: 0.1})
    net = net.add_edge(feature_id("road", "2"), b, c, properties={COST_FACTOR: 0.1})
    g2 = g.with_network(net, access_spacing=1e6, label="tracks")
    assert g2.labels == (MESH_LABEL, "tracks", "tracks.access")
    assert g2.n_nodes == g.n_nodes + 3  # a, b, c only: segments shorter than the spacing
    assert len(g2.arcs_labelled("tracks")) == 4
    access = g2.arcs_labelled("tracks.access")
    # towns sit exactly on mesh nodes: the access weight is floored, never zero
    floor = 1e-9 * mesh.median_edge_length
    np.testing.assert_allclose(g2.weights[access], floor, rtol=1e-12)
    route = g2.shortest_path([10_000.0, 10_000.0], [90_000.0, 10_000.0])
    road_len = 2 * np.hypot(40_000.0, 40_000.0)
    assert route.cost == pytest.approx(0.1 * road_len + 2 * floor, rel=1e-9)


def test_with_network_rejects_bad_input() -> None:
    g = uniform_graph(square_mesh(4))
    net = road_network([(1_000.0, 1_000.0), (9_000.0, 1_000.0)], cost_factor=1.0)
    no_cost = net.with_properties(net.ids[0], {})
    with pytest.raises(ValueError, match="cost_factor"):
        g.with_network(no_cost, access_spacing=1000.0)
    with pytest.raises(ValueError, match="cost_factor"):
        g.with_network(net.with_properties(net.ids[0], {COST_FACTOR: 0.0}), access_spacing=1e3)
    for spacing in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError, match="access_spacing"):
            g.with_network(net, access_spacing=spacing)
    with pytest.raises(ValueError, match="label"):
        g.with_network(net, access_spacing=1e3, label=" roads")
    with pytest.raises(ValueError, match="access_spacing is required"):
        g.with_network(net)
    with pytest.raises(ValueError, match="access must be"):
        g.with_network(net, access_spacing=1e3, access="everywhere")  # type: ignore[arg-type]


def test_with_network_boards_only_at_network_nodes_with_access_nodes() -> None:
    mesh = square_mesh(10)
    g = uniform_graph(mesh, cost=3.0)
    net = road_network([(12_000.0, 31_000.0), (88_000.0, 31_000.0)], cost_factor=0.5)
    g2 = g.with_network(net, access_spacing=4_000.0, label="rail", access="nodes")
    assert g2.labels == (MESH_LABEL, "rail", "rail.access")
    assert g2.n_nodes == g.n_nodes + 20  # resampled as with access="points" ...
    assert len(g2.arcs_labelled("rail")) == 2 * 19
    access = g2.arcs_labelled("rail.access")
    a, m = g2.arcs[access[0::2]].T
    np.testing.assert_array_equal(a, [g.n_nodes, g.n_nodes + 1])  # ... boarding at the ends
    np.testing.assert_array_equal(m, g.nearest_nodes(g2.coords[a]))
    # without a spacing the polyline's own vertices are used: a straight edge, 2 nodes
    g3 = g.with_network(net, label="rail", access="nodes")
    assert g3.n_nodes == g.n_nodes + 2
    # halfway along there is no stop: the network does not help from there
    mid = (50_000.0, 30_000.0)
    end = (88_000.0, 31_000.0)
    walk = g.shortest_path(mid, end).cost
    assert g3.shortest_path(mid, end).cost == pytest.approx(walk)
    roads = g.with_network(net, access_spacing=4_000.0)
    assert roads.shortest_path(mid, end).cost < 0.5 * walk


def test_one_way_network_edges_get_one_arc_per_segment() -> None:
    mesh = square_mesh(10)
    g = uniform_graph(mesh)
    a_pt, b_pt = (12_000.0, 31_000.0), (88_000.0, 31_000.0)
    net = road_network([a_pt, b_pt], cost_factor=0.1)
    one_way = net.with_properties(net.ids[0], {COST_FACTOR: 0.1, ONE_WAY: 1.0})
    two = g.with_network(net, access_spacing=4_000.0)
    one = g.with_network(one_way, access_spacing=4_000.0)
    roads = one.arcs_labelled("roads")
    assert len(roads) == 19
    # every road arc points from the edge's start (west) towards its end (east)
    assert np.all(np.diff(one.coords[one.arcs[roads]][:, :, 0], axis=1) > 0)
    east = one.shortest_path(a_pt, b_pt).cost
    assert east == pytest.approx(two.shortest_path(a_pt, b_pt).cost)
    assert east == pytest.approx(two.shortest_path(b_pt, a_pt).cost)
    west = one.shortest_path(b_pt, a_pt).cost
    assert west > 5 * east  # back west only over the terrain
    assert west == pytest.approx(g.shortest_path(b_pt, a_pt).cost, rel=1e-9)
    assert two.shortest_path(b_pt, a_pt).cost == pytest.approx(east)


def test_property_constants_match_routing() -> None:
    from eranshahr.space import routing

    assert routing._COST_FACTOR == COST_FACTOR
    assert routing._ONE_WAY == ONE_WAY


# ------------------------------------------------- completion condition: roads lower costs


def test_road_lowers_route_cost_along_it_and_not_elsewhere() -> None:
    """A road with ``cost_factor`` at most half the terrain's makes travel along it cheaper
    by far more than the mesh routes' ~15% overestimate; two far-away points are not
    affected."""
    mesh = square_mesh()
    terrain = 1.0
    g = uniform_graph(mesh, cost=terrain)
    a_pt, b_pt = np.array([10_000.0, 20_000.0]), np.array([90_000.0, 20_000.0])
    far_a, far_b = np.array([10_000.0, 90_000.0]), np.array([90_000.0, 90_000.0])
    before = g.costs([a_pt, far_a], [b_pt, far_b])
    straight = float(np.hypot(*(b_pt - a_pt)))
    assert before[0, 0] >= terrain * straight * (1 - 1e-12)

    net = road_network([tuple(a_pt), (50_000.0, 23_000.0), tuple(b_pt)], cost_factor=0.4)
    with_road = g.with_network(net, access_spacing=mesh.median_edge_length)
    after = with_road.costs([a_pt, far_a], [b_pt, far_b])
    road_len = net.length(net.ids[0])
    assert after[0, 0] <= 0.4 * road_len * (1 + 1e-9) + 1e-3  # access edges ~0 at A and B
    # the improvement dwarfs the mesh's 15% overestimate
    assert after[0, 0] < 0.5 * before[0, 0] / 1.15
    assert after[1, 1] == pytest.approx(before[1, 1], rel=1e-12)
    # the road graph routes along the road
    route = with_road.shortest_path(a_pt, b_pt)
    assert set(route.nodes[1:-1]) >= set(range(g.n_nodes, g.n_nodes + 3))


@given(
    x0=st.integers(1, 30).map(lambda k: k * 1000.0),
    x1=st.integers(70, 99).map(lambda k: k * 1000.0),
    y=st.integers(1, 99).map(lambda k: k * 1000.0),
    factor=st.sampled_from([0.1, 0.25, 0.5]),
)
def test_a_road_never_raises_costs(x0: float, x1: float, y: float, factor: float) -> None:
    mesh = square_mesh(10)
    g = uniform_graph(mesh)
    net = road_network([(x0, y), (x1, y)], cost_factor=factor)
    g2 = g.with_network(net, access_spacing=5_000.0)
    pts = mesh.nodes[::7]
    before = g.costs(pts, pts)
    after = g2.costs(pts, pts)
    assert np.all(after <= before * (1 + 1e-12))
    i = g.nearest_nodes([[x0, y]])[0]
    j = g.nearest_nodes([[x1, y]])[0]
    via_road = g2.costs(mesh.nodes[[i]], mesh.nodes[[j]])[0, 0]
    assert via_road <= g.costs(mesh.nodes[[i]], mesh.nodes[[j]])[0, 0]
