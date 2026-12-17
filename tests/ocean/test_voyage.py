"""Voyage times through a current field (``docs/ocean-currents.md`` §3 ④): still water,
with and against the current, the cross-current limit, one-way legs, land along a long
leg, undetermined water; the in-cell flow; a directed sea-route graph."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eranshahr.ocean import Boundary, CorrectionOperator, PlanarGeometry, build_water_grid
from eranshahr.ocean.voyage import LegStatus, face_flow, geodesic_length, voyage
from eranshahr.ocean.watergrid import SphericalGeometry
from eranshahr.space.routing import RoutingGraph

DX = 1_000.0
GEO = PlanarGeometry(DX, DX)
V = 1.0  # boat speed through the water, m/s
SHAPE = (20, 60)


def _uniform(u: float, v: float, water: np.ndarray | None = None):  # type: ignore[no-untyped-def]
    w = np.ones(SHAPE, dtype=bool) if water is None else water
    return face_flow(np.full(SHAPE, u), np.full(SHAPE, v), w, GEO)


A = (2_500.0, 10_000.0)
B = (57_500.0, 10_000.0)
D = 55_000.0


def test_still_water_is_distance_over_speed() -> None:
    f = _uniform(0.0, 0.0)
    r = voyage(f, [A, B], V)
    assert r.status is LegStatus.OK
    assert r.time_s == pytest.approx(D / V, rel=1e-12)
    diag = voyage(f, [(1_000.0, 1_000.0), (41_000.0, 19_000.0)], 0.5)
    assert diag.time_s == pytest.approx(math.hypot(40_000, 18_000) / 0.5, rel=1e-12)
    # no flow at all: the same, by geometry alone
    assert voyage(None, [A, B], V, geometry=GEO).time_s == pytest.approx(D / V)


@pytest.mark.parametrize("u", [0.3, 0.9])
def test_with_and_against_the_current(u: float) -> None:
    f = _uniform(u, 0.0)
    assert voyage(f, [A, B], V).time_s == pytest.approx(D / (V + u), rel=1e-12)
    assert voyage(f, [B, A], V).time_s == pytest.approx(D / (V - u), rel=1e-12)
    # still_water keeps the geometry but drops the current
    assert voyage(f, [B, A], V, still_water=True).time_s == pytest.approx(D / V)


def test_cross_current_limit() -> None:
    slow = voyage(_uniform(0.0, 0.6), [A, B], V)
    assert slow.status is LegStatus.OK
    assert slow.time_s == pytest.approx(D / math.sqrt(V**2 - 0.6**2), rel=1e-12)
    fast = voyage(_uniform(0.0, 1.2), [A, B], V)
    assert fast.status is LegStatus.CROSS_CURRENT
    assert math.isnan(fast.time_s)


def test_one_way_leg() -> None:
    f = _uniform(1.5, 0.0)  # faster than the boat
    down = voyage(f, [A, B], V)
    up = voyage(f, [B, A], V)
    assert down.status is LegStatus.OK
    assert down.time_s == pytest.approx(D / (V + 1.5))
    assert up.status is LegStatus.ADVERSE


def test_land_along_a_long_leg_blocks_it() -> None:
    water = np.ones(SHAPE, dtype=bool)
    water[5:15, 30] = False  # a 1 km wide island across the middle of the leg
    f = _uniform(0.0, 0.0, water)
    for pts in ([A, B], [B, A]):
        r = voyage(f, pts, V)
        assert r.status is LegStatus.LAND
        assert r.where is not None
        assert 30_000.0 <= r.where[0] <= 31_000.0
    # the end points alone are both at sea
    assert f.velocity(*np.array([A, B]).T)[2].tolist() == [1, 1]
    # a route around the island is open
    around = voyage(f, [A, (25_000.0, 17_500.0), (35_000.0, 17_500.0), B], V)
    assert around.status is LegStatus.OK
    assert len(around.legs) == 3


def test_missing_values_are_undetermined() -> None:
    water = np.ones(SHAPE, dtype=bool)
    und = np.zeros(SHAPE, dtype=bool)
    water[:, 40:45] = False
    und[:, 40:45] = True  # water, but no reference value
    f = face_flow(np.zeros(SHAPE), np.zeros(SHAPE), water, GEO, undetermined=und)
    r = voyage(f, [A, B], V)
    assert r.status is LegStatus.UNDETERMINED
    assert voyage(f, [A, (35_000.0, 10_000.0)], V).status is LegStatus.OK


def test_in_cell_flow_keeps_the_coast_and_stays_on_its_side() -> None:
    water = np.ones((10, 30), dtype=bool)
    water[:, 15] = False  # a wall: two basins
    u0 = np.where(np.arange(30)[None, :] < 15, 0.4, -0.7) * np.ones((10, 30))
    v0 = np.zeros((10, 30))
    g = build_water_grid(water, GEO, boundary=Boundary(west="coast", east="coast"))
    c = CorrectionOperator(g, 5_000.0).solve(u0, v0)
    f = face_flow(u0, v0, water, GEO, boundary=g.boundary, correction=c)
    # face values: zero on the coast, the corrected opening velocities elsewhere
    assert np.all(f.ux[:, 15] == 0.0)
    assert np.all(f.ux[:, 16] == 0.0)
    assert np.all(f.ux[:, 0] == 0.0)
    op = g.openings
    xs = op.axis == 0
    r, cm = np.divmod(g.openings.face_minus[op.face_open == np.flatnonzero(xs)[0]][0], 30)
    assert f.ux[r, cm + 1] == pytest.approx(c.opening_qn[np.flatnonzero(xs)[0]])
    # approaching the wall the normal flow goes to zero, linearly within the cell
    for s in (0.9, 0.99, 0.999):
        u, _v, _st = f.velocity([(14 + s) * DX], [5_500.0])
        assert abs(u[0]) <= (1 - s) * 0.5 + 1e-12
    # changing the other basin changes nothing in this one
    u1 = u0.copy()
    u1[:, 16:] = 5.0
    c1 = CorrectionOperator(g, 5_000.0).solve(u1, v0)
    f1 = face_flow(u1, v0, water, GEO, boundary=g.boundary, correction=c1)
    np.testing.assert_array_equal(f1.ux[:, :16], f.ux[:, :16])
    # uncorrected: the reference crosses the coast
    f0 = face_flow(u0, v0, water, GEO, boundary=g.boundary)
    assert f0.ux[0, 15] == pytest.approx(0.4)


def test_uniform_flow_is_reproduced_inside_cells() -> None:
    f = _uniform(0.3, -0.2)
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 60_000, 200), rng.uniform(0, 20_000, 200)
    u, v, _st = f.velocity(x, y)
    np.testing.assert_allclose(u, 0.3, atol=1e-15)
    np.testing.assert_allclose(v, -0.2, atol=1e-15)


def test_great_circle_leg_in_still_water() -> None:
    geo = SphericalGeometry(40.0, 10.0, 0.05, 0.05)
    water = np.ones((80, 120), dtype=bool)
    f = face_flow(np.zeros(water.shape), np.zeros(water.shape), water, geo)
    p0, p1 = (40.5, 10.5), (45.5, 13.5)
    r = voyage(f, [p0, p1], 2.0, step=200.0)
    assert r.status is LegStatus.OK
    assert r.distance_m == pytest.approx(geodesic_length(geo, p0, p1), rel=1e-12)
    assert r.time_s == pytest.approx(r.distance_m / 2.0, rel=1e-12)
    # an eastward current helps an eastward leg along the equator-near parallel
    fe = face_flow(np.full(water.shape, 0.5), np.zeros(water.shape), water, geo)
    east = voyage(fe, [(40.5, 12.0), (45.5, 12.0)], 2.0)
    assert east.time_s < r.time_s * east.distance_m / r.distance_m


def test_directed_sea_route_graph() -> None:
    """A sea-route graph (``space.routing``, directed arcs, seconds; separate from the
    land graph). An eastward jet (0.8 m/s, rows 8-11) over still water: going west the
    router leaves the jet and goes round; arcs that are not passable are left out, so no
    uncorrected parallel arc remains."""
    u0 = np.zeros(SHAPE)
    u0[8:12, :] = 0.8
    f = face_flow(u0, np.zeros(SHAPE), np.ones(SHAPE, dtype=bool), GEO)
    nodes = np.array([A, B, (55_000.0, 2_000.0), (5_000.0, 2_000.0)])
    arcs, weights, refused = [], [], []
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i == j:
                continue
            r = voyage(f, [nodes[i], nodes[j]], V)
            if r.status is LegStatus.OK:
                arcs.append((i, j))
                weights.append(r.time_s)
            else:
                refused.append((i, j, r.status))
    g = RoutingGraph(nodes, len(nodes), arcs, weights, node_costs=np.ones(len(nodes)))
    there = g.shortest_path(A, B)
    back = g.shortest_path(B, A)
    assert there.cost == pytest.approx(D / (V + 0.8))
    direct_back = weights[arcs.index((1, 0))]
    assert direct_back == pytest.approx(D / (V - 0.8))
    assert back.cost < direct_back
    assert back.nodes.tolist() == [1, 2, 3, 0]  # out of the jet and round
    assert len(g.arcs) == len(arcs)
    # the same graph with a jet faster than the boat: the direct westward arc is gone
    f2 = face_flow(u0 * 1.5 / 0.8, np.zeros(SHAPE), np.ones(SHAPE, dtype=bool), GEO)
    assert voyage(f2, [B, A], V).status is LegStatus.ADVERSE
