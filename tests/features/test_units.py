"""The administrative units generator (P6b): cost-distance cells of settlement seeds."""

from __future__ import annotations

import numpy as np
import pytest
import shapely

from eranshahr.features.ids import feature_id
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.features.units import thin_seeds, units_from_seeds
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.routing import RoutingGraph
from eranshahr.state.polity import Membership, UnitShares

MESH = rectangle_mesh((0.0, 0.0, 100_000.0, 80_000.0), 25, 20)
X, Y = MESH.nodes[:, 0], MESH.nodes[:, 1]
DOMAIN = 100_000.0 * 80_000.0


def graph(cost: np.ndarray | None = None) -> RoutingGraph:
    return RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes) if cost is None else cost))


SEEDS = [(20_000.0, 20_000.0), (25_000.0, 60_000.0), (80_000.0, 40_000.0), (60_000.0, 10_000.0)]


def test_thin_seeds_keeps_points_apart_in_priority_order() -> None:
    pts = np.array([[0.0, 0.0], [1000.0, 0.0], [5000.0, 0.0], [5500.0, 0.0]])
    assert thin_seeds(pts, 2000.0).tolist() == [0, 2]
    assert thin_seeds(pts, 2000.0, priority=[0.0, 1.0, 0.0, 5.0]).tolist() == [3, 1]
    with pytest.raises(ValueError, match="positive"):
        thin_seeds(pts, 0.0)


@pytest.mark.parametrize("simplify", [None, 3000.0])
def test_units_tile_the_domain_deterministically(simplify: float | None) -> None:
    g = graph()
    u = units_from_seeds(MESH, g, SEEDS, tol=1.0, simplify=simplify)
    assert u.ids == tuple(feature_id("unit", str(k)) for k in range(4))
    assert sum(u.area(f) for f in u.ids) == pytest.approx(DOMAIN, rel=1e-12)
    for f in u.ids:
        assert shapely.is_valid(u.geometry(f))
    for k, f in enumerate(u.ids):  # each seed lies in its own unit
        assert u.geometry(f).covers(shapely.Point(SEEDS[k]))
    kinds = {type(e.curve) for e in u.edges.values()}
    if simplify is None:
        assert kinds == {Polyline}
    else:
        assert CatmullRom in kinds
    # the shares cut by the units sum to the nodes' mass: a partition of unity
    w = UnitShares.of(u, MESH).weights
    mass = np.asarray(lumped_mass_vector(MESH))
    assert np.allclose(np.asarray(w.sum(axis=0)).reshape(-1), mass, rtol=1e-12, atol=0)
    again = units_from_seeds(MESH, g, SEEDS, tol=1.0, simplify=simplify)
    assert again.ids == u.ids
    assert sorted(again.edges) == sorted(u.edges)
    for e in u.edges:
        assert np.array_equal(again.edge_polyline(e), u.edge_polyline(e))
    named = units_from_seeds(
        MESH, g, SEEDS, tol=1.0, ids=[feature_id("sat", k) for k in "abcd"], simplify=simplify
    )
    assert named.ids == tuple(feature_id("sat", k) for k in "abcd")


def test_exact_units_cover_every_node_once() -> None:
    """Without simplification the units are unions of median-dual cells: together they
    cover each node's hat function exactly once, and every node has a main unit."""
    u = units_from_seeds(MESH, graph(), SEEDS, tol=1e-3)
    w = UnitShares.of(u, MESH).weights.toarray()
    mass = np.asarray(lumped_mass_vector(MESH))
    assert np.allclose((w / mass).sum(axis=0), 1.0, atol=1e-12)
    assert (Membership(u, MESH).main >= 0).all()


def test_travel_cost_not_distance_decides() -> None:
    """A costly strip at x = 50 km keeps the nodes west of it with the western seed
    although the eastern seed is nearer in a straight line."""
    seeds = [(30_000.0, 40_000.0), (60_000.0, 40_000.0)]
    flat = units_from_seeds(MESH, graph(), seeds, tol=1.0)
    cost = np.where(np.abs(X - 50_000.0) < 2500.0, 50.0, 1.0)
    walled = units_from_seeds(MESH, graph(cost), seeds, tol=1.0)
    probe = shapely.Point(47_000.0, 40_000.0)  # 17 km from the west seed, 13 km from the east
    west, east = (feature_id("unit", k) for k in "01")
    assert flat.geometry(east).covers(probe)
    assert walled.geometry(west).covers(probe)
    assert walled.area(west) > flat.area(west)


def test_water_bodies_and_islands() -> None:
    water = (X >= 40_000.0) & (X <= 56_000.0)  # a channel from south to north
    seeds = [(20_000.0, 40_000.0), (30_000.0, 10_000.0)]  # both west of the channel
    u = units_from_seeds(MESH, graph(), seeds, tol=1.0, water=water)
    wet = feature_id("unit", "water0")
    assert wet in u.ids
    assert u.properties(wet)["water"] == 1.0
    # the east bank is reached by no seed over land: it goes to the nearest seed and,
    # being cut off, is a face of its own with a suffixed id
    extra = [f for f in u.ids if "." in f]
    assert extra
    assert sum(u.area(f) for f in u.ids) == pytest.approx(DOMAIN, rel=1e-12)
    with pytest.raises(ValueError, match="water"):
        units_from_seeds(MESH, graph(), [(48_000.0, 40_000.0)], tol=1.0, water=water)


def test_bad_seeds_are_rejected() -> None:
    with pytest.raises(ValueError, match="share mesh nodes"):
        units_from_seeds(MESH, graph(), [(0.0, 0.0), (1.0, 1.0)], tol=1.0)
    with pytest.raises(ValueError, match="at least one"):
        units_from_seeds(MESH, graph(), np.zeros((0, 2)), tol=1.0)
    with pytest.raises(ValueError, match="one distinct id"):
        units_from_seeds(MESH, graph(), SEEDS, tol=1.0, ids=[feature_id("a", "b")] * 4)
