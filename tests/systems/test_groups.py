"""Population groups and the organisation degree O (P7-5, ``docs/p7-groups.md``): the
operator's analytic cases, basins, persistence merging, mass, the exact O solution and
its dimensions, tracking of splits and mergers, determinism, and that the system only
records."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pytest
from systems_support import make_world, run, uniform_population

from eranshahr.engine import System, SystemContext
from eranshahr.mesh.spec import Mesh, rectangle_mesh
from eranshahr.mesh.sphere import icosphere
from eranshahr.systems import (
    DemographyParams,
    DemographySystem,
    GroupsParams,
    GroupsSystem,
    LocalExchange,
    ProductionParams,
    ProductionSystem,
)
from eranshahr.systems.common import POPULATION, VITAL
from eranshahr.systems.groups import (
    GroupTracker,
    PhiOperator,
    advance_organisation,
    basins,
    dual_edge_lengths,
    isotropic_weights,
    polity_neighbour_mean,
)

STRIP = rectangle_mesh((0.0, 0.0, 1_000_000.0, 200_000.0), 100, 20)
"""10 km spacing, 1000 x 200 km."""
L_STRIP = 20_000.0


def _operator(mesh: Mesh, land: np.ndarray | None = None, length: float = L_STRIP) -> PhiOperator:
    from eranshahr.mesh.assembly import lumped_mass_vector

    land = np.ones(mesh.n_nodes, dtype=bool) if land is None else land
    area = lumped_mass_vector(mesh)
    return PhiOperator(mesh, land, area, isotropic_weights(mesh, length))


def _bump(mesh: Mesh, x0: float, y0: float, sigma: float, peak: float) -> np.ndarray:
    from eranshahr.mesh.assembly import lumped_mass_vector

    xy = mesh.nodes
    dens = peak * np.exp(-((xy[:, 0] - x0) ** 2 + (xy[:, 1] - y0) ** 2) / (2 * sigma**2))
    out: np.ndarray = dens * lumped_mass_vector(mesh)
    return out


def _groups(op: PhiOperator, pop: np.ndarray, **kw: float) -> Any:
    phi = op.solve(pop)
    inhabited = op.land & (phi >= kw.pop("phi_min", 1e-9))
    return phi, basins(
        op.mesh,
        phi,
        pop,
        inhabited,
        op.edge_ids,
        persistence=kw.get("persistence", 0.1),
        n_min=kw.get("n_min", 25.0),
    )


# -- geometry and the operator -------------------------------------------------------


def test_dual_lengths_tile_the_plane() -> None:
    """``Σ ℓ* d / 2`` is the domain's area (the circumcentric dual tiles it, signed), and
    on a structured mesh every dual length is non-negative (diagonals of right
    triangles: 0)."""
    dual = dual_edge_lengths(STRIP)
    assert dual.min() >= -1e-6
    assert float(np.sum(dual * STRIP.edge_lengths) / 2) == pytest.approx(STRIP.area, rel=1e-12)


def test_dual_lengths_on_the_sphere() -> None:
    mesh = icosphere(3)
    dual = dual_edge_lengths(mesh)
    assert dual.min() > 0
    # the spherical Voronoi cells tile the sphere (the flat-area formula: within 1e-3)
    assert float(np.sum(dual * mesh.edge_lengths) / 2) == pytest.approx(mesh.area, rel=2e-3)


@pytest.mark.parametrize("sphere", [False, True])
def test_uniform_density_is_its_own_smoothing(sphere: bool) -> None:
    """Uniform ``n`` gives ``Φ = n`` (``L_D`` of a constant is 0, any land set)."""
    from eranshahr.mesh.assembly import lumped_mass_vector

    mesh = icosphere(3) if sphere else STRIP
    rng = np.random.default_rng(1)
    land = rng.random(mesh.n_nodes) < 0.7
    op = _operator(mesh, land, length=500_000.0 if sphere else L_STRIP)
    pop = 3e-6 * lumped_mass_vector(mesh)
    phi = op.solve(pop)
    np.testing.assert_allclose(phi[land], 3e-6, rtol=1e-10)
    assert np.all(phi[~land] == 0)


def test_mass_is_kept_per_component() -> None:
    """``Σ A Φ = Σ P`` on each land component; ``Φ >= 0``; persons off land are left out."""
    land = np.ones(STRIP.n_nodes, dtype=bool)
    land[STRIP.nodes[:, 0] == 500_000.0] = False  # a strait: two components
    op = _operator(STRIP, land)
    rng = np.random.default_rng(2)
    pop = rng.random(STRIP.n_nodes) * 100.0
    phi = op.solve(pop)
    assert len(np.unique(op.components)) == 2
    assert op.mass_error(phi, pop) < 1e-12
    assert phi.min() >= 0.0
    for c in (0, 1):
        nodes = op.nodes[op.components == c]
        assert float(np.sum(op.area[op.components == c] * phi[nodes])) == pytest.approx(
            float(pop[nodes].sum()), rel=1e-11
        )


def test_the_operator_matches_a_continuum_kernel() -> None:
    """Dimensions: ``L`` is a length. The smoothing of a point mass decays as
    ``exp(-r/L)`` in 1-D (the Green's function of ``1 - L² d²/dx²``): along the strip,
    away from the source, ``Φ(x + L) / Φ(x) ≈ e^{-1}``."""
    pop = np.zeros(STRIP.n_nodes)
    row = 10  # the middle row
    nx = 101
    src = row * nx + 30
    # a line source across the strip (1-D problem)
    pop[np.arange(21) * nx + 30] = 1e6
    op = _operator(STRIP, length=50_000.0)
    phi = op.solve(pop)
    x = row * nx + np.array([50, 55])  # 200 and 250 km from the source: 1 L apart
    ratio = phi[x[1]] / phi[x[0]]
    assert ratio == pytest.approx(np.exp(-1.0), rel=0.05)
    assert phi[src] > phi[x[0]]


# -- basins --------------------------------------------------------------------------


def test_one_bump_one_group() -> None:
    op = _operator(STRIP)
    pop = _bump(STRIP, 400_000.0, 100_000.0, 60_000.0, 1e-5)
    phi, bs = _groups(op, pop)
    assert bs.n == 1
    assert int(bs.peaks[0]) == int(np.argmax(phi))
    inside = bs.labels >= 0
    # every person is in the group or on an uninhabited node
    assert float(bs.population.sum() + pop[~inside].sum()) == pytest.approx(float(pop.sum()))


def test_two_bumps_two_groups_and_a_ripple_is_merged() -> None:
    """Two separate bumps: two groups sharing a border (``W`` of each is the other's
    ``N``). A small ripple on one bump (a local maximum below the persistence) is merged
    into it, as is a tiny maximum below ``N_min``."""
    op = _operator(STRIP)
    a = _bump(STRIP, 250_000.0, 100_000.0, 60_000.0, 1e-5)
    b = _bump(STRIP, 750_000.0, 100_000.0, 60_000.0, 2e-5)
    phi, bs = _groups(op, a + b)
    assert bs.n == 2
    assert bs.raw == 2
    w, cnt = bs.neighbour_mean()
    np.testing.assert_array_equal(cnt, [1, 1])
    assert w[0] == pytest.approx(bs.population[1])
    assert w[1] == pytest.approx(bs.population[0])
    # the higher peak is group 0
    assert phi[bs.peaks[0]] > phi[bs.peaks[1]]
    ripple = _bump(STRIP, 430_000.0, 100_000.0, 15_000.0, 0.2e-5)
    _, merged = _groups(op, a + b + ripple, persistence=0.1)
    assert merged.raw == 3
    assert merged.n == 2
    _, kept = _groups(op, a + b + ripple, persistence=0.0)
    assert kept.n == 3
    # N_min: with no persistence but a large minimum population the ripple goes too
    ripple_pop = float(ripple.sum())
    _, small = _groups(op, a + b + ripple, persistence=0.0, n_min=10 * ripple_pop)
    assert small.n == 2


def test_islands_are_separate_groups() -> None:
    """No sea contact: a strait splits a bump into two groups that are not neighbours."""
    land = np.ones(STRIP.n_nodes, dtype=bool)
    land[STRIP.nodes[:, 0] == 500_000.0] = False
    op = _operator(STRIP, land)
    pop = _bump(STRIP, 500_000.0, 100_000.0, 100_000.0, 1e-5)
    pop[~land] = 0.0
    _, bs = _groups(op, pop)
    assert bs.n == 2
    assert len(bs.pairs) == 0
    w, _cnt = bs.neighbour_mean()
    np.testing.assert_array_equal(w, [0.0, 0.0])


def test_ties_are_broken_by_index() -> None:
    """A plateau (uniform density) is one group whose peak is its lowest node index."""
    op = _operator(STRIP)
    pop = uniform_population(make_world(STRIP), 1e-6)
    phi, bs = _groups(op, pop)
    assert bs.n == 1
    # rounding makes Φ not exactly flat; the peak is a maximum of Φ, ties to the index
    top = np.flatnonzero(phi == phi.max())
    assert int(bs.peaks[0]) == int(top.min())


def test_uninhabited_land_is_in_no_group() -> None:
    op = _operator(STRIP)
    pop = _bump(STRIP, 100_000.0, 100_000.0, 30_000.0, 1e-5)
    phi, bs = _groups(op, pop, phi_min=1e-8)
    far = STRIP.nodes[:, 0] > 600_000.0
    assert np.all(bs.labels[far] == -1)
    assert np.all(phi[bs.labels == -1] < 1e-8)


# -- O ---------------------------------------------------------------------------------


def _ode(
    o: float, a: float, b: float, n: float, dt: float, steps: int = 20000
) -> tuple[float, float]:
    """RK4 of ``N dO/dt = (1-O)A - O B`` and the trapezoid integral of ``O``."""
    h = dt / steps
    f: Callable[[float], float] = lambda x: ((1 - x) * a - x * b) / n  # noqa: E731
    integral = 0.0
    for _ in range(steps):
        k1 = f(o)
        k2 = f(o + h * k1 / 2)
        k3 = f(o + h * k2 / 2)
        k4 = f(o + h * k3)
        new = o + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        integral += h * (o + new) / 2
        o = new
    return o, integral


@pytest.mark.parametrize(
    ("o", "a", "b", "n"),
    [(0.0, 10.0, 50.0, 100.0), (0.9, 0.1, 6.0, 1e4), (0.3, 40.0, 6.0, 20.0), (1.0, 0.0, 6.0, 5.0)],
)
def test_the_exact_solution(o: float, a: float, b: float, n: float) -> None:
    new, integral, star = advance_organisation(
        np.array([o]), np.array([a]), np.array([b]), np.array([n]), 1.0
    )
    ref, ref_int = _ode(o, a, b, n, 1.0)
    assert float(new[0]) == pytest.approx(ref, abs=1e-9)
    assert float(integral[0]) == pytest.approx(ref_int, abs=1e-7)
    assert float(star[0]) == pytest.approx(a / (a + b))


def test_o_stays_in_the_unit_interval() -> None:
    rng = np.random.default_rng(3)
    k = 10_000
    o = rng.random(k)
    a = rng.random(k) * 10 ** rng.uniform(-3, 6, k)
    b = 6.0 + rng.random(k) * 10 ** rng.uniform(-3, 6, k)
    n = 10 ** rng.uniform(-2, 8, k)
    for _ in range(50):
        o, integral, _ = advance_organisation(o, a, b, n, 1.0)
        assert np.all((o >= 0) & (o <= 1))
        assert np.all((integral >= 0) & (integral <= 1.0 + 1e-12))
    z, zi, zs = advance_organisation(
        np.array([0.5]), np.array([1.0]), np.array([3.0]), np.array([0.0]), 1.0
    )
    assert float(z[0]) == float(zs[0]) == 0.25
    assert float(zi[0]) == 0.25


def test_dimensions_of_o() -> None:
    """``A, B, N`` are persons (a year): scaling every person count (``S, W, Ṅ_in, λ,
    N``) by ``k`` leaves ``O`` unchanged; scaling the rates (``gamma, φ`` and the persons per
    year) by ``k`` and the time step by ``1/k`` too (``O`` is dimensionless, ``τ`` a
    time)."""
    o, a, b, n = np.array([0.2]), np.array([3.0]), np.array([20.0]), np.array([400.0])
    base, bi, _ = advance_organisation(o, a, b, n, 1.0)
    persons, pi, _ = advance_organisation(o, 7 * a, 7 * b, 7 * n, 1.0)
    time_, ti, _ = advance_organisation(o, 4 * a, 4 * b, n, 0.25)
    np.testing.assert_allclose(persons, base, rtol=1e-12)
    np.testing.assert_allclose(pi, bi, rtol=1e-12)
    np.testing.assert_allclose(time_, base, rtol=1e-12)
    np.testing.assert_allclose(4 * ti, bi, rtol=1e-12)


def test_the_design_prediction_for_hunter_gatherers() -> None:
    """``docs/p7-design.md`` §8.4 4: no surplus, ``W = N``, births ``b0 N``: ``O* ≈
    φ/(φ + δ b0)`` ≈ 0.09 and ~9 births per 10⁵ years with ``τ`` 1000 years."""
    p = GroupsParams()
    n = 1e4
    a = np.array([float(p.phi) * n])  # type: ignore[arg-type]
    b = np.array([float(p.delta) * 0.04 * n + float(p.lam)])  # type: ignore[arg-type]
    o = np.zeros(1)
    for _ in range(2000):
        o, _, _star = advance_organisation(o, a, b, np.array([n]), 1.0)
    # λ adds 6/(0.044 N) to the denominator: 0.0897 at N = 10⁴ (0.0909 for large N)
    assert float(o[0]) == pytest.approx(0.004 / 0.044, abs=2e-3)
    assert 1e5 * float(o[0]) / float(p.tau) == pytest.approx(9.0, abs=0.2)  # type: ignore[arg-type]


# -- tracking ------------------------------------------------------------------------


def test_tracker_inherits_by_mutual_maximal_overlap() -> None:
    tr = GroupTracker(0.1)
    lab0 = np.array([0, 0, 0, 1, 1, 1])
    ids, ev = tr.assign(lab0, 2)
    assert ids.tolist() == [0, 1]
    assert ev == []
    tr.labels, tr.ids, tr.population = lab0, ids, np.array([10, 10, 10, 1, 1, 30.0])
    # group 0 splits into two; group 1 keeps its biggest node in a new group 2
    lab1 = np.array([0, 0, 1, 2, -1, 2])
    ids1, ev1 = tr.assign(lab1, 3)
    assert ids1[0] == 0  # the larger child keeps the id (20 > 10)
    assert ids1[2] == 1
    assert ids1[1] == 2  # new id
    kinds = sorted(e[0] for e in ev1)
    assert kinds == ["split"]
    split = next(e for e in ev1 if e[0] == "split")
    assert split[1] == 0
    assert set(split[2]) == {0, 2}


class Driver(System):
    """Writes a scripted population (and births/deaths) each year, after the groups
    system (named as the demography so the groups system runs first)."""

    def __init__(self, pops: list[np.ndarray]) -> None:
        self.name = "demography"
        self.outputs = (POPULATION, VITAL)
        self.lagged = (POPULATION,)
        self.pops = pops
        self.k = 0

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        self.k += 1
        new = self.pops[min(self.k, len(self.pops) - 1)]
        z = np.zeros_like(new)
        return {POPULATION: new, VITAL: {"births": 0.04 * new, "deaths": 0.04 * new + z}}


def _scripted(pops: list[np.ndarray], params: GroupsParams | None = None, seed: int = 0) -> Any:
    world = make_world(STRIP)
    # a trade gain T gives O something to grow on (no production here)
    groups = GroupsSystem(params or GroupsParams(length=L_STRIP, trade=2_000.0))
    sim = run(world, [groups, Driver(pops)], {POPULATION: pops[0]}, years=len(pops), seed=seed)
    return sim, groups


class _Cols:
    """A table's columns as numpy arrays (``t.N``); ``t[mask]`` selects rows."""

    def __init__(self, cols: Mapping[str, np.ndarray]) -> None:
        self.cols = dict(cols)

    def __getattr__(self, name: str) -> np.ndarray:
        try:
            out: np.ndarray = self.__dict__["cols"][name]
        except KeyError:
            raise AttributeError(name) from None
        return out

    def __getitem__(self, mask: np.ndarray) -> _Cols:
        return _Cols({k: v[mask] for k, v in self.cols.items()})

    def __len__(self) -> int:
        return len(next(iter(self.cols.values())))


def _table(sim: Any, name: str) -> _Cols:
    tab = sim.recorder.table(name)
    return _Cols({c: np.asarray(tab.column(c).to_pylist()) for c in tab.column_names})


def _same(a: Any, b: Any) -> bool:
    """Two Arrow tables equal by value, NaN equal to NaN."""
    if a.column_names != b.column_names or a.num_rows != b.num_rows:
        return False
    for c in a.column_names:
        x = np.asarray(a.column(c).to_pylist())
        y = np.asarray(b.column(c).to_pylist())
        if x.dtype.kind == "f":
            if not np.array_equal(x, y, equal_nan=True):
                return False
        elif not np.array_equal(x, y):
            return False
    return True


def test_a_split_copies_o_and_a_merger_takes_the_weighted_mean() -> None:
    # a wide bump: every node is in the one group, so the children's nodes all were
    one = _bump(STRIP, 500_000.0, 100_000.0, 150_000.0, 1e-5)
    two = _bump(STRIP, 300_000.0, 100_000.0, 40_000.0, 1e-5) + _bump(
        STRIP, 700_000.0, 100_000.0, 40_000.0, 2e-5
    )
    # split: one group (t 0, 1, 2) then two (t 3)
    sim, _ = _scripted([one, one, one, two, two])
    g = _table(sim, "groups")
    t2 = g[g.t == 2.0]
    t3 = g[g.t == 3.0]
    assert len(t2) == 1
    assert len(t3) == 2
    parent_o = float(t2.O_end[0])
    assert parent_o > 0
    np.testing.assert_allclose(t3.O, parent_o, rtol=1e-12)
    ev = _table(sim, "group_events")
    assert "split" in set(ev[ev.t == 3.0].kind.tolist())
    # merger: two groups with different O, then one: the population-weighted mean of the
    # previous year's population and o
    sim, _ = _scripted([two, two, two, one, one])
    g = _table(sim, "groups")
    t2 = g[g.t == 2.0]
    t2 = t2[np.argsort(t2.group)]
    t3 = g[g.t == 3.0]
    assert len(t2) == 2
    assert len(t3) == 1
    assert abs(float(t2.O_end[0]) - float(t2.O_end[1])) > 1e-6
    # the new group covers every node (the weights are last year's people; those then on
    # uninhabited nodes bring O = 0)
    y2 = _table(sim, "groups_year")
    y2 = y2[y2.t == 2.0]
    expect = float((t2.N * t2.O_end).sum() / (t2.N.sum() + y2.uninhabited[0]))
    assert float(t3.O[0]) == pytest.approx(expect, rel=1e-9)
    ev = _table(sim, "group_events")
    assert "merge" in set(ev[ev.t == 3.0].kind.tolist())


def test_records_and_determinism() -> None:
    one = _bump(STRIP, 500_000.0, 100_000.0, 60_000.0, 1e-5)
    two = _bump(STRIP, 300_000.0, 100_000.0, 40_000.0, 1e-5) + _bump(
        STRIP, 700_000.0, 100_000.0, 40_000.0, 2e-5
    )
    pops = [one, one, two, two, one]
    a, ga = _scripted(pops, seed=4)
    b, _ = _scripted(pops, seed=4)
    for name in ("groups", "groups_year", "group_events"):
        assert _same(a.recorder.table(name), b.recorder.table(name))
    g = _table(a, "groups")
    assert np.all((g.O >= 0) & (g.O <= 1) & (g.O_end >= 0) & (g.O_end <= 1))
    assert np.all((g.prob >= 0) & (g.prob <= 1))
    # the first year is not advanced; later ones are drawn
    assert np.isnan(g[g.t == 0.0].draw).all()
    assert not np.isnan(g[g.t > 0].draw).any()
    y = _table(a, "groups_year")
    # N over the groups + the uninhabited + off land = the population
    np.testing.assert_allclose(y.in_groups + y.uninhabited + y.off_land, y.population, rtol=1e-12)
    assert np.all(y.mass_error < 1e-12)
    assert y.operator_built.tolist() == [True] + [False] * (len(y) - 1)
    assert ga.builds == [0.0]
    # Ṅ_in = ΔN + deaths on the group's nodes; the driver's deaths are 4 % of the people
    t1 = g[g.t == 1.0]
    assert float(t1.inflow[0]) == pytest.approx(float(t1.deaths[0]), rel=1e-9)


def test_a_land_change_refactorises() -> None:
    one = _bump(STRIP, 500_000.0, 100_000.0, 60_000.0, 1e-5)
    world = make_world(STRIP)
    k = {"n": 0}

    def land(ctx: SystemContext) -> np.ndarray:
        mask = np.ones(ctx.mesh.n_nodes, dtype=bool)
        if ctx.t >= 2:
            mask[ctx.mesh.nodes[:, 0] > 900_000.0] = False
        k["n"] += 1
        return mask

    groups = GroupsSystem(GroupsParams(length=L_STRIP), land=land)
    run(world, [groups, Driver([one] * 4)], {POPULATION: one}, years=4)
    assert groups.builds == [0.0, 2.0]
    groups.invalidate()
    assert groups._op is None


def test_the_system_only_records() -> None:
    """With production and demography, adding the groups system (and the demography's
    ``vital`` record) leaves the population bit-identical."""
    world = make_world(STRIP)
    pop = uniform_population(world, 2e-5) + _bump(STRIP, 300_000.0, 100_000.0, 50_000.0, 3e-5)

    def systems(on: bool) -> list[System]:
        out: list[System] = [
            ProductionSystem(ProductionParams()),
            DemographySystem(DemographyParams(vital_state=on)),
            LocalExchange(),
        ]
        if on:
            out.append(GroupsSystem(GroupsParams(length=L_STRIP)))
        return out

    off = run(world, systems(False), {POPULATION: pop}, years=4)
    on = run(world, systems(True), {POPULATION: pop}, years=4)
    np.testing.assert_array_equal(off.state[POPULATION].value, on.state[POPULATION].value)
    for name in ("production", "demography"):
        assert _same(off.recorder.table(name), on.recorder.table(name))
    g = _table(on, "groups")
    assert len(g) > 0
    assert not np.isnan(g.S).any()
    v = on.state[VITAL].value
    # births - deaths is the demography's change of the population
    assert np.all(np.isfinite(v["births"]))
    assert np.all(v["deaths"] >= -1e-9)


def test_vital_record_balances() -> None:
    world = make_world(STRIP)
    pop = uniform_population(world, 2e-5)
    sim = run(
        world,
        [
            ProductionSystem(ProductionParams()),
            DemographySystem(DemographyParams(vital_state=True)),
        ],
        {POPULATION: pop},
        years=1,
    )
    v = sim.state[VITAL].value
    new = sim.state[POPULATION].value
    np.testing.assert_allclose(pop + v["births"] - v["deaths"], new, rtol=1e-12)


def test_w_with_neighbouring_polities() -> None:
    """``polity_neighbours``: a neighbour mostly in another polity counts as that polity
    (its population), once per polity; a neighbour of the group's own polity or mostly
    unowned counts as itself. Persons in, persons out."""
    from eranshahr.systems.groups import Basins

    # groups 0-3: 0 unowned, 1 and 2 in polity 0 (majority), 3 in polity 1 at 0.4 only
    pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2]], dtype=np.intp)
    pop = np.array([100.0, 200.0, 300.0, 50.0])
    bs = Basins(np.zeros(1, dtype=np.intp), np.arange(4), pop, pairs, 4)
    polity = np.array([-1, 0, 0, 1], dtype=np.intp)
    share = np.array([np.nan, 0.9, 0.6, 0.4])
    w, cnt = polity_neighbour_mean(bs, polity, share, np.array([5_000.0, 800.0]))
    # group 0: polity 0 once (5000) and group 3 as itself (50)
    assert w[0] == pytest.approx((5_000.0 + 50.0) / 2)
    assert cnt[0] == 2
    # groups 1 and 2 share polity 0: each other as groups; group 0 is unowned
    assert w[1] == pytest.approx((100.0 + 300.0) / 2)
    assert w[2] == pytest.approx((100.0 + 200.0) / 2)
    # group 3 (no majority polity): its one neighbour, the unowned group 0, as itself
    assert w[3] == pytest.approx(100.0)
    plain, _ = bs.neighbour_mean()
    assert plain[0] == pytest.approx((200 + 300 + 50) / 3)


# -- the era coast: Φ never crosses a strait (review finding #2, docs/p7-integ.md) -----


def _strait_coast() -> Any:
    """An era coast on ``STRIP``: all land, one S0 component at levels -1..1; a walk
    table whose pairs straddling x = 505 km are wet at -1 and 0 m (a strait), dry at
    +1 m. The sea level is ``t - 1`` m."""
    from eranshahr.sealevel.runtime import EraCoast
    from eranshahr.sealevel.tables import SeaLevelTable
    from eranshahr.sealevel.walk import WalkTable, hop_pairs, walk_components

    mesh = STRIP
    n = mesh.n_nodes
    x = mesh.nodes[:, 0]
    levels = np.arange(-1, 2)
    zero = np.zeros((len(levels), n), np.float32)
    comp = np.zeros((len(levels), n), np.int32)
    table = SeaLevelTable(levels, zero, zero.copy(), zero.copy(), zero.copy(), comp,
                          np.zeros(len(levels)))  # fmt: skip
    pairs = hop_pairs(np.asarray(mesh.edges), n, 2)
    lo = np.minimum(x[pairs[:, 0]], x[pairs[:, 1]])
    hi = np.maximum(x[pairs[:, 0]], x[pairs[:, 1]])
    straddle = (lo < 505_000) & (hi > 505_000)
    e = np.sort(np.asarray(mesh.edges), axis=1)
    is_edge = np.isin(pairs[:, 0] * n + pairs[:, 1], e[:, 0] * n + e[:, 1])
    gap = np.zeros((len(levels), len(pairs)), np.float32)
    gap[levels < 1] = np.where(straddle, 2_000.0, 0.0)
    wcomp = np.stack([walk_components(n, pairs[is_edge], gap[k, is_edge] <= 0,
                                      np.ones(n, dtype=bool), comp[k])
                      for k in range(len(levels))])  # fmt: skip
    walk = WalkTable(levels, pairs, is_edge, gap, wcomp)
    return EraCoast(mesh, table, lambda t: t - 1.0, walk=walk)


def test_phi_does_not_cross_a_strait_and_the_check_sees_a_leak() -> None:
    from eranshahr.mesh.assembly import lumped_mass_vector

    coast = _strait_coast()
    mesh = STRIP
    x = mesh.nodes[:, 0]
    comp = coast.components(-1)
    src = int(np.argmin(np.abs(x - 500_000) + np.abs(mesh.nodes[:, 1] - 100_000)))
    assert comp[src] != comp[int(np.argmax(x))]
    pop = np.zeros(mesh.n_nodes)
    pop[src] = 1000.0
    land = np.ones(mesh.n_nodes, dtype=bool)
    area = lumped_mass_vector(mesh)
    w = isotropic_weights(mesh, 150_000.0)
    east = comp != comp[src]
    # every land edge (the old definition): Φ leaks across the strait, and the check on
    # the operator's own components cannot see it; on the coast's components it does
    old = PhiOperator(mesh, land, area, w)
    phi = old.solve(pop)
    assert (area * phi)[east].sum() > 100.0
    assert old.mass_error(phi, pop) < 1e-12
    assert old.mass_error(phi, pop, comp) > 0.1
    # the walked edges: nothing crosses
    e = mesh.edges
    op = PhiOperator(mesh, land, area, w, coast.walkable(-1, e[:, 0], e[:, 1]))
    phi = op.solve(pop)
    assert (area * phi)[east].sum() == 0.0
    assert op.mass_error(phi, pop, comp) < 1e-12


def test_groups_on_the_coast_rebuild_when_the_walked_edges_change() -> None:
    from eranshahr.sealevel.runtime import land_components, walked_edges

    coast = _strait_coast()
    world = make_world(STRIP)
    one = _bump(STRIP, 480_000.0, 100_000.0, 60_000.0, 1e-5)
    groups = GroupsSystem(GroupsParams(length=L_STRIP), edges=walked_edges(coast),
                          components=land_components(coast))  # fmt: skip
    sim = run(world, [groups, Driver([one] * 4)], {POPULATION: one}, years=4)
    assert groups.builds == [0.0, 2.0]  # -1 and 0 m: the strait; +1 m: dry
    t = _table(sim, "groups_year")
    assert np.all(t.mass_error < 1e-12)
