"""RoutingGraph structure: validation, bookkeeping and the structural transformations."""

import numpy as np
import pytest

from eranshahr.space.routing import MESH_LABEL, Route, RoutingGraph, densify


def square_graph() -> RoutingGraph:
    """A directed 4-cycle 0 -> 1 -> 2 -> 3 -> 0 (one arc per side)."""
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    arcs = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    return RoutingGraph(
        coords, 4, arcs, np.ones(4), node_costs=[1.0, 2.0, 3.0, 4.0], arc_mesh=[0, 1, 2, 3]
    )


def test_validation() -> None:
    g = square_graph()
    assert (g.n_nodes, g.n_arcs) == (4, 4)
    assert g.labels == (MESH_LABEL,)
    c = g.node_costs
    with pytest.raises(ValueError, match="positive"):
        RoutingGraph(g.coords, 4, g.arcs, np.zeros(4), node_costs=c)
    with pytest.raises(ValueError, match="weights"):
        RoutingGraph(g.coords, 4, g.arcs, np.ones(3), node_costs=c)
    with pytest.raises(ValueError, match="self-loop"):
        RoutingGraph(g.coords, 4, [[1, 1]], [1.0], node_costs=c)
    with pytest.raises(ValueError, match="out of range"):
        RoutingGraph(g.coords, 4, [[0, 9]], [1.0], node_costs=c)
    with pytest.raises(ValueError, match="n_mesh_nodes"):
        RoutingGraph(g.coords, 5, g.arcs, g.weights, node_costs=c)
    with pytest.raises(ValueError, match="node_costs"):
        RoutingGraph(g.coords, 4, g.arcs, g.weights, node_costs=[1.0, 1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="labels"):
        RoutingGraph(g.coords, 4, g.arcs, g.weights, node_costs=c, labels=("roads",))
    with pytest.raises(ValueError, match="arc_label"):
        RoutingGraph(g.coords, 4, g.arcs, g.weights, node_costs=c, arc_label=[0, 0, 0, 1])
    with pytest.raises(ValueError, match="read-only"):
        g.weights[0] = 2.0


def test_arcs_are_directed() -> None:
    g = square_graph()
    # 0 -> 1 is one arc; 1 -> 0 goes the long way round
    assert g.shortest_path([0, 0], [1, 0]).cost == 1.0
    back = g.shortest_path([1, 0], [0, 0])
    assert back.cost == 3.0
    np.testing.assert_array_equal(back.nodes, [1, 2, 3, 0])
    c = g.costs([[0, 0], [1, 0]], [[0, 0], [1, 0]])
    np.testing.assert_array_equal(c, [[0.0, 1.0], [3.0, 0.0]])
    m = g.to_csgraph().toarray()
    assert m[0, 1] == 1.0
    assert m[1, 0] == 0.0  # no arc


def test_structural_transformations_return_new_graphs() -> None:
    g = square_graph()
    g2, idx = g.with_nodes([[2.0, 0.5], [0.1, 0.9]])
    np.testing.assert_array_equal(idx, [4, 5])
    assert g.n_nodes == 4
    assert g2.n_nodes == 6
    assert g2.n_mesh_nodes == 4
    np.testing.assert_array_equal(g2.node_costs[4:], [2.0, 4.0])  # nearest mesh nodes 1, 3
    g2b, _ = g.with_nodes([[5.0, 5.0]], costs=0.5)
    assert g2b.node_costs[-1] == 0.5
    g3 = g2.with_edges([[1, 4], [2, 4]], [0.5, 0.25], label="canals", reverse_weights=[2.0, 1.0])
    assert g3.n_arcs == 8
    assert g3.labels == (MESH_LABEL, "canals")
    # two-way connections become consecutive (forward, backward) arc pairs
    np.testing.assert_array_equal(g3.arcs[4:], [[1, 4], [4, 1], [2, 4], [4, 2]])
    np.testing.assert_array_equal(g3.weights[4:], [0.5, 2.0, 0.25, 1.0])
    np.testing.assert_array_equal(g3.arcs_labelled("canals"), [4, 5, 6, 7])
    np.testing.assert_array_equal(g3.arc_mesh, [0, 1, 2, 3, -1, -1, -1, -1])
    assert g3.label_of(5) == "canals"
    g3b = g3.with_arcs([[5, 0]], [0.1], label="ferry")
    assert g3b.arcs[-1].tolist() == [5, 0]
    assert g3b.labels == (MESH_LABEL, "canals", "ferry")
    g4 = g3.without_arcs([0, 5])
    np.testing.assert_array_equal(g4.arcs[:4], [[1, 2], [2, 3], [3, 0], [1, 4]])
    np.testing.assert_array_equal(g4.arc_mesh, [1, 2, 3, -1, -1, -1])
    np.testing.assert_array_equal(g4.arcs_labelled("canals"), [3, 4, 5])
    np.testing.assert_array_equal(g4.arcs_of_mesh_edges([0, 2, 3]), [1, 2])
    assert g4.arcs_labelled("walls").size == 0
    g5 = g4.with_weights(g4.weights * 10)
    np.testing.assert_allclose(g5.weights, [10, 10, 10, 5, 2.5, 10])
    assert g5.labels == g4.labels
    assert g4.weights[0] == 1.0
    with pytest.raises(ValueError, match="label"):
        g.with_arcs([[0, 2]], [1.0], label="")
    with pytest.raises(ValueError, match="reverse weights"):
        g.with_edges([[0, 2]], [1.0], label="x", reverse_weights=[1.0, 2.0])


def test_with_access_joins_nodes_both_ways_with_a_surcharge() -> None:
    g, idx = square_graph().with_nodes([[0.4, -0.5], [1.0, 1.0]])
    g2 = g.with_access(idx, label="ferry.access", extra=[0.0, 7.0])
    a = g2.arcs_labelled("ferry.access")
    np.testing.assert_array_equal(g2.arcs[a], [[4, 0], [0, 4], [5, 2], [2, 5]])
    floor = 1e-9 * 1.0  # median mesh edge length 1 m
    np.testing.assert_allclose(g2.weights[a], [np.hypot(0.4, 0.5)] * 2 + [floor * 3 + 7.0] * 2)
    with pytest.raises(ValueError, match="surcharges"):
        g.with_access(idx, label="x", extra=-1.0)


def test_densify_keeps_vertices() -> None:
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 1.0]])
    out = densify(pts, 3.0)
    np.testing.assert_array_equal(out[[0, 4, 5]], pts)
    assert np.hypot(*np.diff(out, axis=0).T).max() <= 3.0
    with pytest.raises(ValueError, match="spacing"):
        densify(pts, 0.0)


def test_route_properties() -> None:
    r = Route(3.0, np.array([0, 1, 2]), np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 5.0]]))
    assert r.reachable
    assert r.length == pytest.approx(6.0)
    none = Route(float("inf"), np.zeros(0, dtype=np.intp), np.zeros((0, 2)))
    assert not none.reachable
    assert none.length == 0.0
