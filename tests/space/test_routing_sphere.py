"""G1: routing graphs on sphere meshes: great-circle arc lengths and long arcs."""

from __future__ import annotations

import numpy as np
import pytest

from eranshahr.mesh.backend import generate_mesh
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh, MeshSpec
from eranshahr.mesh.sphere import icosphere, lift_mesh
from eranshahr.space.projection import laea
from eranshahr.space.routing import LONG_LABEL, MESH_LABEL, RoutingGraph
from eranshahr.space.sphere import arc_length, lonlat_to_unit


@pytest.fixture(scope="module")
def patch() -> Mesh:
    half = 1_000_000.0
    square = [(-half, -half), (half, -half), (half, half), (-half, half)]
    return lift_mesh(generate_mesh(MeshSpec(square, size=80_000.0)), laea(50.0, 33.0))


def _uniform(mesh: Mesh, rings: int) -> RoutingGraph:
    return RoutingGraph.from_mesh(MeshField(mesh, np.ones(mesh.n_nodes)), rings=rings)


def test_mesh_arcs_weigh_great_circle_lengths(patch: Mesh) -> None:
    g = _uniform(patch, 1)
    assert g.is_sphere
    assert g.chart is patch.chart
    arcs = g.arcs_labelled(MESH_LABEL)
    i, j = g.arcs[arcs].T
    expected = arc_length(patch.nodes[i], patch.nodes[j], radius=patch.radius)
    assert np.allclose(g.weights[arcs], expected, rtol=1e-12)
    assert np.allclose(patch.edge_lengths[g.arc_mesh[arcs]], expected, rtol=1e-12)
    # the graph's coordinates are the chart plane (the patch's planar working system)
    assert np.allclose(g.coords[: patch.n_nodes], patch.xy)


def test_long_arcs_weigh_great_circle_lengths(patch: Mesh) -> None:
    g = _uniform(patch, 2)
    long = g.arcs_labelled(LONG_LABEL)
    assert len(long) > 0
    i, j = g.arcs[long].T
    expected = arc_length(patch.nodes[i], patch.nodes[j], radius=patch.radius)
    # chart-plane straight segments are geodesics, so a uniform cost integrates to the
    # great-circle length
    assert np.allclose(g.weights[long], expected, rtol=1e-9)


def test_route_lengths_approach_the_great_circle(patch: Mesh) -> None:
    g = _uniform(patch, 2)
    a, b = lonlat_to_unit([[42.0, 27.0], [58.0, 39.0]])
    assert patch.chart is not None
    xa, xb = patch.chart.to_plane(np.array([a, b]))
    route = g.shortest_path(xa, xb)
    assert route.reachable
    na, nb = patch.nodes[route.nodes[0]], patch.nodes[route.nodes[-1]]
    gc = float(arc_length(na, nb, radius=patch.radius))
    assert route.length == pytest.approx(route.cost, rel=1e-12)  # uniform unit cost
    assert gc <= route.length <= 1.05 * gc
    assert route.length == pytest.approx(
        float(g.segment_lengths(route.coords[:-1], route.coords[1:]).sum()), rel=1e-12
    )


def test_routing_on_a_closed_sphere() -> None:
    mesh = icosphere(3)
    g = _uniform(mesh, 2)
    assert g.is_sphere
    assert g.chart is None
    assert g.coords.shape == (mesh.n_nodes, 3)
    long = g.arcs_labelled(LONG_LABEL)
    i, j = g.arcs[long].T
    assert np.allclose(g.weights[long], arc_length(mesh.nodes[i], mesh.nodes[j]), rtol=1e-9)
    # around the sphere: the route between two far points is near the great circle
    a, b = lonlat_to_unit([[-170.0, 10.0], [160.0, -5.0]])  # across the antimeridian
    route = g.shortest_path(a, b)
    gc = float(arc_length(mesh.nodes[route.nodes[0]], mesh.nodes[route.nodes[-1]]))
    assert gc <= route.length <= 1.1 * gc
