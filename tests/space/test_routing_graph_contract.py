"""RoutingGraph structure: validation, bookkeeping and the implemented transformations."""

import numpy as np
import pytest

from eranshahr.space.routing import MESH_LABEL, Route, RoutingGraph


def square_graph() -> RoutingGraph:
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    return RoutingGraph(
        coords, 4, edges, np.ones(4), node_costs=[1.0, 2.0, 3.0, 4.0], edge_mesh=[0, 1, 2, 3]
    )


def test_validation() -> None:
    g = square_graph()
    assert (g.n_nodes, g.n_edges) == (4, 4)
    assert g.labels == (MESH_LABEL,)
    c = g.node_costs
    with pytest.raises(ValueError, match="positive"):
        RoutingGraph(g.coords, 4, g.edges, np.zeros(4), node_costs=c)
    with pytest.raises(ValueError, match="weights"):
        RoutingGraph(g.coords, 4, g.edges, np.ones(3), node_costs=c)
    with pytest.raises(ValueError, match="self-loop"):
        RoutingGraph(g.coords, 4, [[1, 1]], [1.0], node_costs=c)
    with pytest.raises(ValueError, match="out of range"):
        RoutingGraph(g.coords, 4, [[0, 9]], [1.0], node_costs=c)
    with pytest.raises(ValueError, match="n_mesh_nodes"):
        RoutingGraph(g.coords, 5, g.edges, g.weights, node_costs=c)
    with pytest.raises(ValueError, match="node_costs"):
        RoutingGraph(g.coords, 4, g.edges, g.weights, node_costs=[1.0, 1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="labels"):
        RoutingGraph(g.coords, 4, g.edges, g.weights, node_costs=c, labels=("roads",))
    with pytest.raises(ValueError, match="edge_label"):
        RoutingGraph(g.coords, 4, g.edges, g.weights, node_costs=c, edge_label=[0, 0, 0, 1])
    with pytest.raises(ValueError, match="read-only"):
        g.weights[0] = 2.0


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
    g3 = g2.with_edges([[1, 4], [2, 4]], [0.5, 0.5], label="canals")
    assert g3.n_edges == 6
    assert g3.labels == (MESH_LABEL, "canals")
    np.testing.assert_array_equal(g3.edges_labelled("canals"), [4, 5])
    np.testing.assert_array_equal(g3.edge_mesh, [0, 1, 2, 3, -1, -1])
    assert g3.label_of(5) == "canals"
    g4 = g3.without_edges([0, 5])
    np.testing.assert_array_equal(g4.edges, [[1, 2], [2, 3], [3, 0], [1, 4]])
    np.testing.assert_array_equal(g4.edge_mesh, [1, 2, 3, -1])
    np.testing.assert_array_equal(g4.edges_labelled("canals"), [3])
    np.testing.assert_array_equal(g4.edges_of_mesh_edges([0, 2, 3]), [1, 2])
    assert g4.edges_labelled("walls").size == 0
    g5 = g4.with_weights(g4.weights * 10)
    np.testing.assert_allclose(g5.weights, [10, 10, 10, 5])
    assert g5.labels == g4.labels
    assert g4.weights[0] == 1.0
    with pytest.raises(ValueError, match="label"):
        g.with_edges([[0, 2]], [1.0], label="")


def test_route_properties() -> None:
    r = Route(3.0, np.array([0, 1, 2]), np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 5.0]]))
    assert r.reachable
    assert r.length == pytest.approx(6.0)
    none = Route(float("inf"), np.zeros(0, dtype=np.intp), np.zeros((0, 2)))
    assert not none.reachable
    assert none.length == 0.0
