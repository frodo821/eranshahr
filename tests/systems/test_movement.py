"""Movement on the routing graph: exact mass conservation, non-negativity, and
geography (barriers slow exchange, roads speed it, rivers make it directional);
migration; the FEM diffusion option."""

from typing import Any

import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg
from hypothesis import given
from hypothesis import strategies as st
from systems_support import make_world, run

from eranshahr.features.base import EffectContext, apply_routing_effects
from eranshahr.features.ids import feature_id
from eranshahr.features.network import NetworkEdge, NetworkLayer, RoadEffect
from eranshahr.features.river import RIVER_TAG, RiverEffect, RiverLayer
from eranshahr.features.spline import Polyline
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.routing import RoutingGraph
from eranshahr.systems import (
    Diffusion,
    LocalExchange,
    LocalExchangeParams,
    Migration,
    MigrationParams,
)
from eranshahr.systems.movement import ExchangeSolve, exchange_step, mesh_edge_costs

SIDE = 100_000.0
N = 20
PLAIN = rectangle_mesh((0.0, 0.0, SIDE, SIDE), N, N)
X = PLAIN.nodes[:, 0]
Y = PLAIN.nodes[:, 1]


def graph(cost: np.ndarray | None = None) -> RoutingGraph:
    c = np.ones(PLAIN.n_nodes) if cost is None else cost
    return RoutingGraph.from_mesh(MeshField(PLAIN, c))


def west_half(pop: float = 1000.0) -> np.ndarray:
    return np.where(X < SIDE / 2 - 1.0, pop, 0.0)


def crossed(p: np.ndarray) -> float:
    """Persons east of the middle column."""
    return float(p[X > SIDE / 2 + 1.0].sum())


K = np.full(PLAIN.n_nodes, 2000.0)


COSTS = mesh_edge_costs(graph(np.linspace(0.5, 5.0, PLAIN.n_nodes)), PLAIN)


@given(st.integers(0, 2**32 - 1), st.floats(0.1, 1000.0), st.floats(0.0, 0.9))
def test_exchange_conserves_mass_and_stays_non_negative(seed: int, dt: float, empty: float) -> None:
    rng = np.random.default_rng(seed)
    p = rng.lognormal(5.0, 3.0, PLAIN.n_nodes) * (rng.random(PLAIN.n_nodes) > empty)
    cap = rng.lognormal(6.0, 2.0, PLAIN.n_nodes) * (rng.random(PLAIN.n_nodes) > empty / 2)
    out = exchange_step(p, cap, COSTS, 1e8, dt)
    assert out.sum() == pytest.approx(p.sum(), rel=1e-9, abs=1e-6)
    assert out.min() >= 0.0


def exchange_reference(p: np.ndarray, k: np.ndarray, costs: Any, mobility: float, dt: float) -> Any:
    """The step as assembled before the conjugate gradients: ``(I + dt L diag(1/K)) P_new =
    P`` solved by a general sparse LU."""
    n = len(p)
    i, j = costs.edges[:, 0], costs.edges[:, 1]
    ok = (k[i] >= 1.0) & (k[j] >= 1.0)
    kh = np.where(ok, 2.0 * k[i] * k[j] / np.maximum(k[i] + k[j], 1e-300), 0.0)
    safe = np.where(k >= 1.0, k, 1.0)
    u = p / safe
    c = np.where(u[i] >= u[j], costs.forward, costs.backward)
    g = np.where(ok & np.isfinite(c), mobility * kh / np.maximum(c, 1e-300) ** 2, 0.0)
    inv = 1.0 / safe
    rows = np.concatenate([i, j, i, j])
    cols = np.concatenate([i, j, j, i])
    vals = np.concatenate([g * inv[i], g * inv[j], -g * inv[j], -g * inv[i]])
    a = scipy.sparse.csc_matrix((vals * dt, (rows, cols)), shape=(n, n))
    return scipy.sparse.linalg.spsolve(scipy.sparse.identity(n, format="csc") + a, p)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_exchange_solvers_match_the_direct_solve(seed: int) -> None:
    """Conjugate gradients and the symmetric LU give the general LU's step (to the CG
    tolerance), conserve the total to 1e-12, stay non-negative and are deterministic;
    CG that cannot converge falls back to the LU."""
    rng = np.random.default_rng(seed)
    p = rng.lognormal(5.0, 3.0, PLAIN.n_nodes) * (rng.random(PLAIN.n_nodes) > 0.2)
    cap = rng.lognormal(6.0, 2.0, PLAIN.n_nodes) * (rng.random(PLAIN.n_nodes) > 0.1)
    ref = exchange_reference(p, cap, COSTS, 1e8, 1.0)
    for solver in ("cg", "direct"):
        info: list[ExchangeSolve] = []
        out = exchange_step(p, cap, COSTS, 1e8, 1.0, solver=solver, info=info)
        np.testing.assert_allclose(out, ref, rtol=0.0, atol=1e-8 * ref.max())
        assert abs(out.sum() - p.sum()) <= 1e-12 * p.sum()
        assert out.min() >= 0.0
        np.testing.assert_array_equal(out, exchange_step(p, cap, COSTS, 1e8, 1.0, solver=solver))
        assert info[0].method == solver
        assert info[0].mass_correction < 1e-8
    assert info[0].iterations == 0
    info = []
    out = exchange_step(p, cap, COSTS, 1e8, 1.0, max_iterations=1, info=info)
    assert info[0].fallback
    assert info[0].method == "direct"
    np.testing.assert_allclose(out, ref, rtol=0.0, atol=1e-9 * ref.max())
    with pytest.raises(ValueError, match="solver"):
        exchange_step(p, cap, COSTS, 1e8, 1.0, solver="gmres")


def test_exchange_moves_from_high_to_low_pressure_and_equalises() -> None:
    costs = mesh_edge_costs(graph(), PLAIN)
    p = west_half()
    one = exchange_step(p, K, costs, 1e7, 1.0)
    assert 0 < crossed(one) < crossed(exchange_step(p, K, costs, 1e7, 10.0))
    settled = exchange_step(p, K, costs, 1e7, 1e9)
    np.testing.assert_allclose(settled / K, p.sum() / K.sum(), rtol=1e-6)
    # pressure, not density: twice the capacity in the east holds twice the people
    k2 = np.where(X > SIDE / 2, 2 * K, K)
    settled = exchange_step(p, k2, costs, 1e7, 1e9)
    np.testing.assert_allclose(settled / k2, settled[0] / k2[0], rtol=1e-6)


def test_a_mountain_barrier_slows_exchange() -> None:
    ridge = np.where(np.abs(X - SIDE / 2) < 3000.0, 10.0, 1.0)
    flat = exchange_step(west_half(), K, mesh_edge_costs(graph(), PLAIN), 1e7, 1.0)
    walled = exchange_step(west_half(), K, mesh_edge_costs(graph(ridge), PLAIN), 1e7, 1.0)
    assert crossed(walled) < 0.2 * crossed(flat)


def test_no_exchange_with_nodes_that_support_nobody() -> None:
    sea = np.where(np.abs(X - SIDE / 2) < 3000.0, 0.0, 2000.0)
    out = exchange_step(west_half(), sea, mesh_edge_costs(graph(), PLAIN), 1e7, 100.0)
    assert crossed(out) == 0.0
    assert out[sea == 0].sum() == 0.0


def test_a_road_speeds_exchange() -> None:
    a, b = feature_id("road", "a"), feature_id("road", "b")
    road = NetworkLayer(
        {a: (20_000.0, 50_000.0), b: (80_000.0, 50_000.0)},
        {
            feature_id("road", "ab"): NetworkEdge(
                Polyline([(20_000.0, 50_000.0), (80_000.0, 50_000.0)]), a, b
            )
        },
        tol=1.0,
        properties={feature_id("road", "ab"): {"cost_factor": 0.2}},
    )
    g = apply_routing_effects([RoadEffect()], graph(), EffectContext(0.0, PLAIN, {"roads": road}))
    plain = exchange_step(west_half(), K, mesh_edge_costs(graph(), PLAIN), 1e7, 1.0)
    paved = exchange_step(west_half(), K, mesh_edge_costs(g, PLAIN), 1e7, 1.0)
    assert crossed(paved) > 1.5 * crossed(plain)
    assert paved.sum() == pytest.approx(plain.sum())


def test_rivers_make_exchange_directional() -> None:
    """Boats along a south-flowing river: people move downstream more easily than up."""
    col = [j * (N + 1) + N // 2 for j in range(N + 1)]
    mesh = PLAIN.with_tags({RIVER_TAG: np.column_stack([col[:-1], col[1:]])})
    src, mouth = feature_id("node", "source"), feature_id("node", "mouth")
    river = RiverLayer({src: (SIDE / 2, SIDE), mouth: (SIDE / 2, 0.0)}, tol=1.0, widths={})
    river = river.add_edge(feature_id("river", "r"), src, mouth, width=300.0)
    base = RoutingGraph.from_mesh(MeshField(mesh, np.ones(mesh.n_nodes)))
    g = apply_routing_effects([RiverEffect()], base, EffectContext(0.0, mesh, {"rivers": river}))
    costs = mesh_edge_costs(g, mesh)
    on_river = np.isclose(mesh.nodes[:, 0], SIDE / 2)
    north = on_river & (mesh.nodes[:, 1] > SIDE / 2 + 1)
    south = on_river & (mesh.nodes[:, 1] < SIDE / 2 - 1)
    k = np.full(mesh.n_nodes, 2000.0)
    down = exchange_step(np.where(north, 1000.0, 0.0), k, costs, 1e7, 1.0)
    up = exchange_step(np.where(south, 1000.0, 0.0), k, costs, 1e7, 1.0)
    # boarding and alighting dominate between neighbours 5 km apart, so the asymmetry is
    # smaller than the boats' 0.1 / 0.4 cost factors
    assert down[south].sum() > 1.3 * up[north].sum()


def test_local_exchange_system_conserves_population() -> None:
    w = make_world(PLAIN)
    pop = west_half()
    sim = run(
        w,
        [LocalExchange(LocalExchangeParams(mobility=1e8), after=())],
        {"population": pop, "food_capacity": K},
        years=5.0,
    )
    new = sim.state["population"].value
    assert new.sum() == pytest.approx(pop.sum(), rel=1e-12)
    assert crossed(new) > 0
    assert new.min() >= 0


def test_migration_conserves_population_and_follows_room_and_cost() -> None:
    w = make_world(PLAIN)
    n = PLAIN.n_nodes
    pop = np.full(n, 500.0)
    phi = np.where(X < 20_000.0, 0.3, 2.0)  # famine in the west
    k = np.where(X > 80_000.0, 5000.0, 600.0)  # room in the east
    params = MigrationParams(distance_scale=50_000.0, cutoff=4.0, min_migrants=1.0)
    sim = run(
        w,
        [Migration(params, after=())],
        {"population": pop, "food_capacity": k, "food_ratio": phi},
    )
    new = sim.state["population"].value
    assert new.sum() == pytest.approx(pop.sum(), rel=1e-12)
    assert new.min() >= 0
    assert new[X < 20_000.0].mean() < 500.0
    gain = new - pop
    east, middle = gain[X > 80_000.0].sum(), gain[(X > 40_000.0) & (X < 60_000.0)].sum()
    assert east > middle > 0
    (row,) = sim.recorder.rows("migration")
    rate = 0.5 * (1 - 0.3 / 0.8)  # the shared famine threshold
    assert row["migrants"] == pytest.approx((X < 20_000.0).sum() * 500.0 * (1 - np.exp(-rate)))


def test_fem_diffusion_option_conserves_population() -> None:
    w = make_world(PLAIN)
    pop = west_half()
    sim = run(w, [Diffusion(after=())], {"population": pop}, years=3.0)
    new = sim.state["population"].value
    assert new.sum() == pytest.approx(pop.sum(), rel=1e-9)
    assert crossed(new) > 0


class GraphProbe(LocalExchange):
    """Local exchange that also records the total arc weight of the graph it saw."""

    def run(self, ctx):  # type: ignore[no-untyped-def]
        ctx.record("graph", weight=float(ctx.graph.weights.sum()))
        return super().run(ctx)


def test_a_movement_cost_intervention_reaches_the_graph_from_its_time() -> None:
    """Regression: the graph used to be built from the layers at t0, so a later
    intervention on ``movement_cost`` never reached it."""
    from eranshahr.engine import LayerIntervention
    from eranshahr.layers import ConstantLayer, Override

    w = make_world(PLAIN, layers=[ConstantLayer("movement_cost", 1.0)])
    iv = LayerIntervention(2.0, "movement_cost", Override.scale("blockade", 10.0))

    def go(interventions: list[LayerIntervention]) -> object:
        return run(
            w,
            [GraphProbe(LocalExchangeParams(mobility=1e7), after=())],
            {"population": west_half(), "food_capacity": K},
            years=4.0,
            interventions=interventions,
        )

    free, blocked = go([]), go([iv])
    wf = [r["weight"] for r in free.recorder.rows("graph")]  # type: ignore[attr-defined]
    wb = [r["weight"] for r in blocked.recorder.rows("graph")]  # type: ignore[attr-defined]
    assert wb[:2] == wf[:2]
    np.testing.assert_allclose(wb[2:], [10 * x for x in wf[2:]])
    moved_f = [r["net_moved"] for r in free.recorder.rows("local_exchange")]  # type: ignore[attr-defined]
    moved_b = [r["net_moved"] for r in blocked.recorder.rows("local_exchange")]  # type: ignore[attr-defined]
    assert moved_b[:2] == moved_f[:2]
    assert moved_b[2] < 0.5 * moved_f[2]


def test_fem_diffusion_stays_non_negative_on_an_obtuse_mesh() -> None:
    """Regression: on a sheared mesh (obtuse angles) the P1 step undershoots; the system
    clips and rescales, conserving the total."""
    from eranshahr.mesh.spec import Mesh

    nodes = PLAIN.nodes.copy()
    nodes[:, 0] += 3.0 * nodes[:, 1]
    sheared = Mesh(nodes, PLAIN.triangles)
    w = make_world(sheared)
    pop = np.zeros(sheared.n_nodes)
    pop[220] = 1e6
    sim = run(w, [Diffusion(after=())], {"population": pop}, years=1.0)
    new = sim.state["population"].value
    assert new.min() >= 0.0
    assert new.sum() == pytest.approx(1e6, rel=1e-12)
    assert sim.recorder.rows("diffusion")[0]["clipped"] > 0  # the guard did act


def _brute_edge_costs(g: RoutingGraph, mesh: object) -> tuple[np.ndarray, np.ndarray]:
    import scipy.sparse.csgraph

    e = np.asarray(PLAIN.edges)
    i, j = e[:, 0], e[:, 1]
    d = scipy.sparse.csgraph.dijkstra(g.to_csgraph(), directed=True)
    terrain = PLAIN.edge_lengths * 0.5 * (g.node_costs[i] + g.node_costs[j])
    out = []
    for a, b in ((i, j), (j, i)):
        direct = np.asarray(g.to_csgraph()[a, b]).ravel()
        direct = np.where(direct > 0, direct, np.inf)
        limit = np.where(np.isfinite(direct), direct, terrain)
        best = d[a, b]
        out.append(np.where(best <= limit * (1 + 1e-12), best, np.inf))
    return out[0], out[1]


@pytest.mark.parametrize("chunk", [1, 7, 10_000])
@pytest.mark.parametrize("extra_node", [False, True])
def test_wall_detours_do_not_depend_on_chunking_or_extra_nodes(
    monkeypatch: pytest.MonkeyPatch, chunk: int, extra_node: bool
) -> None:
    """Regression: a wall edge's detour used to be searched up to the maximum limit of
    its chunk of sources (so chunking changed results) and not at all without extra
    (road) nodes. Now: the cheapest path no dearer than the edge's terrain cost."""
    import eranshahr.systems.movement as movement

    rng = np.random.default_rng(3)
    g = graph(rng.uniform(0.5, 3.0, PLAIN.n_nodes))
    # a wall between two node columns cutting the mesh arcs that cross it, except at the top
    xw = SIDE / 2 + SIDE / (4 * N)
    mid = (g.coords[g.arcs[:, 0], 0] - xw) * (g.coords[g.arcs[:, 1], 0] - xw) < 0
    low = np.maximum(g.coords[g.arcs[:, 0], 1], g.coords[g.arcs[:, 1], 1]) < 0.9 * SIDE
    g = g.without_arcs(np.flatnonzero(mid & low))
    if extra_node:
        g, _ = g.with_nodes([[SIDE / 3, SIDE / 3]])
    monkeypatch.setattr(movement, "_CHUNK", chunk)
    costs = mesh_edge_costs(g, PLAIN)
    fwd, bwd = _brute_edge_costs(g, PLAIN)
    np.testing.assert_allclose(costs.forward, fwd, rtol=1e-12)
    np.testing.assert_allclose(costs.backward, bwd, rtol=1e-12)
    walled = (PLAIN.nodes[PLAIN.edges[:, 0], 0] - xw) * (PLAIN.nodes[PLAIN.edges[:, 1], 0] - xw) < 0
    assert np.isinf(costs.forward[walled]).any()  # far from the gap: closed
