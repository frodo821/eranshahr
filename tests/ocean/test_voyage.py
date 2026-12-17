"""Voyage times through a current field (``docs/ocean-currents.md`` §3 ④): still water,
with and against the current, the cross-current limit, one-way legs, land along a long
leg, undetermined water; the in-cell flow; a directed sea-route graph."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from eranshahr.ocean import Boundary, CorrectionOperator, PlanarGeometry, build_water_grid
from eranshahr.ocean.voyage import LegStatus, face_flow, geodesic_length, leg_cells, voyage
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


# --- passability by cell traversal (owner instructions 2026-12-18, §6.2-6.3) ---

KM = PlanarGeometry(1_000.0, 1_000.0)  # a 1 km grid


def _mask_flow(water: Any, und: Any = None, geo: Any = KM) -> Any:
    z = np.zeros(water.shape)
    return face_flow(z, z, water, geo, undetermined=und)


def _sampled_states(f: Any, p0: Any, p1: Any, step: float) -> Any:
    """The superseded check: cell states at the midpoints of `step`-metre pieces."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, math.ceil(np.hypot(*(p1 - p0)) / step))
    fm = (np.arange(n) + 0.5) / n
    pts = p0 + fm[:, None] * (p1 - p0)
    return f.velocity(pts[:, 0], pts[:, 1])[2]


def _cells(f: Any, p0: Any, p1: Any) -> set[tuple[int, ...]]:
    return {tuple(c) for c in leg_cells(f.geometry, f.state, p0, p1).all_cells()}


def test_sea_only_leg_lists_exactly_its_cells() -> None:
    water = np.ones((20, 30), dtype=bool)
    f = _mask_flow(water)
    p0, p1 = (1_300.0, 2_700.0), (27_400.0, 15_100.0)
    r = voyage(f, [p0, p1], 1.0)
    assert r.status is LegStatus.OK
    # a dense reference: 0.1 mm samples
    n = 400_000
    t = (np.arange(n) + 0.5) / n
    xs, ys = p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])
    dense = set(
        zip((ys // 1000).astype(int).tolist(), (xs // 1000).astype(int).tolist(), strict=True)
    )
    assert {tuple(c) for c in r.cells[0]} == dense


def test_leg_clearly_across_land() -> None:
    water = np.ones((20, 30), dtype=bool)
    water[8:12, 14:16] = False
    f = _mask_flow(water)
    r = voyage(f, [(1_000.0, 9_500.0), (29_000.0, 10_500.0)], 1.0)
    assert r.status is LegStatus.LAND
    assert r.where is not None
    assert 14_000.0 <= r.where[0] <= 16_000.0


def test_corner_clip_missed_by_50m_sampling_is_caught() -> None:
    """A leg cuts ~10 m through the corner of a 1 km land cell: 50 m samples miss it,
    1 m samples find it; the traversal finds it whatever the integration step."""
    water = np.ones((20, 20), dtype=bool)
    water[10, 10] = False  # x 10-11 km, y 10-11 km
    f = _mask_flow(water)
    # y = 10999 + 0.1 (x - 10000): inside the land cell for 10000 < x < 10010
    p0 = (2_000.0, 10_999.0 + 0.1 * (2_000.0 - 10_000.0))
    p1 = (18_000.0, 10_999.0 + 0.1 * (18_000.0 - 10_000.0))
    assert (_sampled_states(f, p0, p1, 50.0) == 1).all()  # the old check: all water
    assert (_sampled_states(f, p0, p1, 1.0) == 0).any()  # 1 m samples see the land
    assert (10, 10) in _cells(f, p0, p1)
    for step in (1_000.0, 100.0, 50.0, 1.0):
        assert voyage(f, [p0, p1], 1.0, step=step).status is LegStatus.LAND
        assert voyage(f, [p1, p0], 1.0, step=step).status is LegStatus.LAND
    lc = leg_cells(KM, f.state, p0, p1)
    k = int(np.flatnonzero(np.all(lc.cells == (10, 10), axis=1))[0])
    clip = (lc.f1[k] - lc.f0[k]) * math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    assert clip == pytest.approx(math.hypot(10.0, 1.0), rel=1e-6)


def test_along_a_grid_line_counts_both_sides() -> None:
    water = np.ones((10, 20), dtype=bool)
    water[:5, 8] = False  # land just south of y = 5 km at x 8-9 km
    f = _mask_flow(water)
    on_line = [(500.0, 5_000.0), (19_500.0, 5_000.0)]  # along y = 5 km
    assert voyage(f, on_line, 1.0).status is LegStatus.LAND
    assert {(4, 8), (5, 8)} <= _cells(f, *on_line)
    # the same line where both sides are water: passable, and both rows are listed
    clear = [(500.0, 7_000.0), (19_500.0, 7_000.0)]
    r = voyage(f, clear, 1.0)
    assert r.status is LegStatus.OK
    assert {(6, 3), (7, 3)} <= {tuple(c) for c in r.cells[0]}
    assert r.time_s == pytest.approx(19_000.0)
    # along a meridian grid line on the sphere
    geo = SphericalGeometry(40.0, 10.0, 0.25, 0.25)
    w2 = np.ones((12, 12), dtype=bool)
    w2[5, 3] = False  # lon 40.75-41.0
    f2 = _mask_flow(w2, geo=geo)
    assert voyage(f2, [(41.0, 10.1), (41.0, 12.9)], 1.0).status is LegStatus.LAND
    assert voyage(f2, [(42.0, 10.1), (42.0, 12.9)], 1.0).status is LegStatus.OK


def test_vertex_passes() -> None:
    """Rule: a leg through a vertex, from one cell to the diagonal one, also counts the
    better of the two side cells (water before undetermined before land): it passes a
    vertex where two land cells meet only if one side is water."""
    leg = [(500.0, 500.0), (3_500.0, 3_500.0)]  # through the vertices (1, 1), (2, 2), (3, 3)
    water = np.ones((5, 5), dtype=bool)
    f = _mask_flow(water)
    assert voyage(f, leg, 1.0).status is LegStatus.OK
    assert voyage(f, leg, 1.0).time_s == pytest.approx(3_000.0 * math.sqrt(2))
    one_side = water.copy()
    one_side[1, 2] = False  # side cell of vertex (2, 2)
    assert voyage(_mask_flow(one_side), leg, 1.0).status is LegStatus.OK
    pinch = one_side.copy()
    pinch[2, 1] = False  # both side cells land: a land-land corner
    for pts in (leg, leg[::-1]):
        assert voyage(_mask_flow(pinch), pts, 1.0).status is LegStatus.LAND
    und = np.zeros_like(water)
    und_side = one_side.copy()
    und_side[2, 1] = False
    und[2, 1] = True  # the other side: water without a value
    assert voyage(_mask_flow(und_side, und), leg, 1.0).status is LegStatus.UNDETERMINED
    # ending exactly at a land cell's corner: the land cell is only touched at a point
    corner = water.copy()
    corner[3, 3] = False
    to_corner = [(500.0, 500.0), (3_000.0, 3_000.0)]
    assert (3, 3) not in _cells(_mask_flow(corner), *to_corner)
    assert voyage(_mask_flow(corner), to_corner, 1.0).status is LegStatus.OK
    assert voyage(_mask_flow(corner), to_corner[::-1], 1.0).status is LegStatus.OK


def test_undetermined_cells_on_the_way() -> None:
    water = np.ones((10, 20), dtype=bool)
    und = np.zeros_like(water)
    water[4:6, 9] = False
    und[4:6, 9] = True
    f = _mask_flow(water, und)
    pts = [(500.0, 5_200.0), (19_500.0, 4_800.0)]
    assert voyage(f, pts, 1.0).status is LegStatus.UNDETERMINED
    assert voyage(f, pts[::-1], 1.0).status is LegStatus.UNDETERMINED
    water2 = water.copy()
    water2[4:6, 15] = False  # land too: land wins
    assert voyage(_mask_flow(water2, und), pts, 1.0).status is LegStatus.LAND


def test_end_points_on_land() -> None:
    water = np.ones((10, 10), dtype=bool)
    water[2, 2] = False
    f = _mask_flow(water)
    sea = (7_500.0, 7_500.0)
    land = (2_500.0, 2_500.0)
    assert voyage(f, [land, sea], 1.0).status is LegStatus.LAND
    assert voyage(f, [sea, land], 1.0).status is LegStatus.LAND
    # outside the grid counts as land
    assert voyage(f, [sea, (12_000.0, 7_500.0)], 1.0).status is LegStatus.LAND
    # an end point exactly on the coast edge, leaving into the sea: only entered cells count
    on_edge = (3_000.0, 2_500.0)
    assert voyage(f, [on_edge, sea], 1.0).status is LegStatus.OK
    assert voyage(f, [sea, on_edge], 1.0).status is LegStatus.OK


def test_reversed_legs_and_step_independence() -> None:
    rng = np.random.default_rng(7)
    water = rng.random((30, 40)) > 0.08
    f = _mask_flow(water)
    for _ in range(300):
        p0 = rng.uniform([0, 0], [40_000, 30_000]).tolist()
        p1 = rng.uniform([0, 0], [40_000, 30_000]).tolist()
        fwd = _cells(f, p0, p1)
        assert fwd == _cells(f, p1, p0)
        statuses = {voyage(f, [p0, p1], 1.0, step=s).status for s in (5_000.0, 50.0, 1.0)}
        statuses |= {voyage(f, [p1, p0], 1.0, step=s).status for s in (5_000.0, 50.0)}
        assert len(statuses) == 1


def test_great_circle_cells_match_dense_sampling() -> None:
    geo = SphericalGeometry(100.0, -20.0, 1.0 / 12, 1.0 / 12)
    water = np.ones((240, 360), dtype=bool)
    f = _mask_flow(water, geo=geo)
    rng = np.random.default_rng(3)
    from eranshahr.ocean.voyage import _Leg

    for _ in range(20):
        p0 = (rng.uniform(100.5, 129.5), rng.uniform(-19.5, -0.5))
        p1 = (rng.uniform(100.5, 129.5), rng.uniform(-19.5, -0.5))
        lc = leg_cells(geo, f.state, p0, p1)
        leg = _Leg(geo, p0, p1)
        n = 200_000
        fx, fy = leg.index((np.arange(n) + 0.5) / n)
        dense = set(
            zip(np.floor(fy).astype(int).tolist(), np.floor(fx).astype(int).tolist(), strict=True)
        )
        trav = {tuple(c) for c in lc.cells}
        assert dense <= trav
        # cells the dense samples miss are crossed for less than the sample spacing
        spacing = leg.length / n
        for k, c in enumerate(lc.cells):
            if tuple(c) not in dense:
                assert (lc.f1[k] - lc.f0[k]) * leg.length < spacing


# --- cross current and headway over the whole stretch (owner approval 2026-12-18) ---

BIG = SphericalGeometry(0.0, 44.0, 10.0, 0.3)  # one large cell: the track bends inside it
P0, P1 = (0.0, 44.24), (10.0, 44.02)  # the great circle peaks near f = 0.25


def _one_cell(uw: float, ue: float, vs: float, vn: float, geo: Any = BIG) -> Any:
    from eranshahr.ocean.voyage import FaceFlow

    return FaceFlow(
        geo,
        np.array([[uw, ue]], dtype=float),
        np.array([[vs], [vn]], dtype=float),
        np.ones((1, 1), dtype=np.int8),
    )


def _dense(f: Any, p0: Any, p1: Any, speed: float, n: int = 100_001) -> Any:
    """``(f, v_g, |Q_perp|)`` densely along the leg (the reference truth)."""
    from eranshahr.ocean.voyage import _Leg

    leg = _Leg(f.geometry, p0, p1)
    ff = np.linspace(0.0, 1.0, n)
    x, y, ex, ey = leg.at(ff)
    ny, nx = f.shape
    g = f.geometry
    fx = (x - getattr(g, "west", getattr(g, "x0", 0.0))) / getattr(g, "dlon", getattr(g, "dx", 1))
    fy = (y - getattr(g, "south", getattr(g, "y0", 0.0))) / getattr(g, "dlat", getattr(g, "dy", 1))
    c = np.clip(np.floor(fx).astype(int), 0, nx - 1)
    r = np.clip(np.floor(fy).astype(int), 0, ny - 1)
    s, t = np.clip(fx - c, 0, 1), np.clip(fy - r, 0, 1)
    u = f.ux[r, c] * (1 - s) + f.ux[r, c + 1] * s
    v = f.vy[r, c] * (1 - t) + f.vy[r + 1, c] * t
    p, q = u * ex + v * ey, u * ey - v * ex
    return ff, p + np.sqrt(np.maximum(speed**2 - q * q, 0.0)), np.abs(q)


def test_no_headway_only_mid_stretch_on_a_sphere() -> None:
    # a westward 0.8 m/s current and a northward one growing with latitude: |Q| > v
    # only near the top of the great circle (f ~ 0.25), where v_g < 0
    f = _one_cell(-0.8, -0.8, -0.25, 0.75)
    ff, vg, q = _dense(f, P0, P1, V)
    assert q.max() < V  # never a cross current
    assert vg.min() < -0.03
    worst = ff[vg.argmin()]
    assert 0.1 < worst < 0.4
    # the superseded check (stretch ends and one midpoint per piece) sees only positive v_g
    for x in (0.0, 0.5, 1.0):
        assert vg[round(x * (ff.size - 1))] > 0.03
    for step in (1e9, 1e5, 1e3, 1.0):
        r = voyage(f, [P0, P1], V, step=step)
        assert r.status is LegStatus.ADVERSE
        assert r.where is not None
        u, v, _ = f.velocity(np.array([r.where[0]]), np.array([r.where[1]]))
        assert u[0] ** 2 + v[0] ** 2 > V**2  # a real failing point
    # the other direction is helped by the westward current
    assert voyage(f, [P1, P0], V).status is LegStatus.OK


def test_cross_current_only_mid_stretch_on_a_sphere() -> None:
    f = _one_cell(0.3, 0.3, -0.7, 1.3)
    ff, _vg, q = _dense(f, P0, P1, V)
    assert q.max() > 1.07 * V
    assert 0.1 < ff[q.argmax()] < 0.4
    for x in (0.0, 0.5, 1.0):
        assert q[round(x * (ff.size - 1))] < 0.91 * V
    for step in (1e9, 1e3, 1.0):
        assert voyage(f, [P0, P1], V, step=step).status is LegStatus.CROSS_CURRENT
    # just slower: the bound certifies the leg
    assert voyage(f, [P0, P1], 1.2 * V).status is LegStatus.OK


def test_plane_extremes_are_at_stretch_ends() -> None:
    # affine flow along a straight stretch: v_g is concave and |Q_perp| convex, so the
    # ends decide; the check never needs more points (compare with dense sampling)
    rng = np.random.default_rng(7)
    geo = PlanarGeometry(1_000.0, 1_000.0)
    agree = 0
    for _ in range(300):
        uw, ue, vs, vn = rng.uniform(-1.5, 1.5, 4)
        f = _one_cell(uw, ue, vs, vn, geo)
        p0, p1 = rng.uniform(0.0, 1_000.0, 2), rng.uniform(0.0, 1_000.0, 2)
        if np.hypot(*(p1 - p0)) < 1.0:
            continue
        _ff, vg, q = _dense(f, p0, p1, V, n=20_001)
        ends_vg = min(vg[0], vg[-1])
        ends_q = max(q[0], q[-1])
        assert q.max() <= ends_q + 1e-12
        if (q <= V).all():
            assert vg.min() >= ends_vg - 1e-12
        truth = (
            LegStatus.CROSS_CURRENT
            if (q > V).any()
            else LegStatus.ADVERSE
            if (vg <= 0).any()
            else LegStatus.OK
        )
        assert voyage(f, [tuple(p0), tuple(p1)], V, step=1e9).status is truth
        agree += 1
    assert agree > 250


@pytest.mark.parametrize("lat0", [0.0, 35.0, 62.0, -78.0])
def test_sphere_status_matches_dense_sampling(lat0: float) -> None:
    # random affine cell flows on a 3 x 3 grid of 0.5 degree cells and random legs
    # through it: wherever the dense samples are clear of the limits by 1e-4 m/s, the
    # status must be theirs
    rng = np.random.default_rng(int(abs(lat0)) + 1)
    geo = SphericalGeometry(10.0, lat0, 0.5, 0.5)
    seen: dict[LegStatus, int] = {}
    for _ in range(160):
        ux = rng.uniform(-1.3, 1.3, (3, 4))
        vy = rng.uniform(-1.3, 1.3, (4, 3))
        from eranshahr.ocean.voyage import FaceFlow

        f = FaceFlow(geo, ux, vy, np.ones((3, 3), dtype=np.int8))
        p0 = (10.0 + rng.uniform(0.01, 1.49), lat0 + rng.uniform(0.01, 1.49))
        p1 = (10.0 + rng.uniform(0.01, 1.49), lat0 + rng.uniform(0.01, 1.49))
        _ff, vg, q = _dense(f, p0, p1, V, n=50_001)
        if np.abs(q - V).min() < 1e-4 or np.abs(vg).min() < 1e-4:
            continue
        truth = (
            LegStatus.CROSS_CURRENT
            if (q > V).any()
            else LegStatus.ADVERSE
            if (vg <= 0).any()
            else LegStatus.OK
        )
        assert voyage(f, [p0, p1], V, step=1e9).status is truth
        seen[truth] = seen.get(truth, 0) + 1
    assert sum(seen.values()) > 60
    assert len(seen) == 3
