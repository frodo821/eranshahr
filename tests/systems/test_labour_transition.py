"""Gradual transitions between livelihoods (P4.5): labour shares conserved and
non-negative, converging to the equal-marginal-product allocation, against a reference
solution; the lag after a step change in water; new livelihoods entering; the food
capacity; the diagnostic subsistence population; the land potential cache;
determinism."""

import dataclasses
import itertools
import math
from typing import Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from systems_support import make_world, run, uniform_population

from eranshahr.core.time import Interval
from eranshahr.core.uncertain import Uniform
from eranshahr.layers import FunctionLayer, Override
from eranshahr.systems import ProductionParams, ProductionSystem
from eranshahr.systems.livelihoods import REGIONAL_LIVELIHOODS
from eranshahr.systems.production import (
    NAMES,
    allocate,
    factor_shares,
    food_capacity,
    labour_transition,
    output,
    subsistence_population,
)

RAIN, CANAL = NAMES.index("rain"), NAMES.index("canal")
QUIET: dict[str, Any] = {
    "harvest_sd": 0.0,
    "pastoral_offtake": 0.0,
    "extraction_efficiency": 0.0,
    "stream_efficiency": 0.0,
    "fish_yield": 0.0,
    "river_fish_yield": 0.0,
}


def random_case(seed: int = 3, k: int = 4, n: int = 50) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    lam = rng.uniform(10.0, 1000.0, (k, n))
    ref = rng.uniform(0.5, 5.0, (k, n))
    lam[2, :10] = 0.0  # ten nodes without the third livelihood
    alpha = np.array([0.7, 0.6, 0.5, 0.85])[:k]
    labour = rng.uniform(1.0, 50.0, n)
    rates = 1.0 / np.array([2.0, 10.0, 4.0, 5.0])[:k]
    s0 = rng.dirichlet(np.ones(k), n).T
    return {"lam": lam, "ref": ref, "alpha": alpha, "labour": labour, "rates": rates, "s0": s0}


def test_shares_are_conserved_and_non_negative() -> None:
    """Shares stay on the livelihoods a node has, non-negative and summing to 1, also
    from a start with shares on a missing livelihood and with long steps; a node with
    no livelihood has none."""
    c = random_case()
    s0 = c["s0"].copy()
    s0[:, -1] = 0.0  # a node whose shares were all elsewhere starts from m
    lam = c["lam"].copy()
    lam[:, -2] = 0.0  # a node with no livelihood at all
    s = s0
    for dt in (1.0, 5.0, 20.0):
        s, n = labour_transition(s, lam, c["ref"], c["alpha"], c["labour"], c["rates"], 0.01, dt)
        assert 1 <= n <= 64
        assert np.all(s >= 0.0)
        np.testing.assert_allclose(s[:, :-2].sum(axis=0), 1.0, rtol=1e-12)
        np.testing.assert_allclose(s[:, -1].sum(), 1.0, rtol=1e-12)
        assert np.all(s[:, -2] == 0.0)
        assert np.all(s[2, :10] == 0.0)


def test_shares_converge_to_the_equal_marginal_product_allocation() -> None:
    """Without entry, from any interior start, the shares go to ``allocate``'s (where
    the marginal products are equal), with uniform and with livelihood rates."""
    c = random_case()
    h_eq, _ = allocate(c["lam"], c["ref"], c["alpha"], c["labour"])
    target = h_eq / c["labour"][None, :]
    for rates in (np.full(4, 0.2), c["rates"]):
        for seed in (1, 2):
            s = np.random.default_rng(seed).dirichlet(np.ones(4), 50).T
            for _ in range(300):
                s, _ = labour_transition(
                    s, c["lam"], c["ref"], c["alpha"], c["labour"], rates, 0.0, 1.0
                )
            np.testing.assert_allclose(s, target, atol=1e-6)
    # with entry the stationary shares sit within ~ε/r of it
    s = target.copy()
    for _ in range(300):
        s, _ = labour_transition(
            s, c["lam"], c["ref"], c["alpha"], c["labour"], c["rates"], 1e-3, 1.0
        )
    assert np.abs(s - target).max() < 0.01


def test_uniform_rates_give_the_replicator_equation() -> None:
    """With one rate ``r`` the right-hand side is ``r s_k (MP_k - w̄) / w̄`` (and
    ``σ_k = s_k MP_k / w̄``)."""
    c = random_case()
    s = c["s0"]
    lam, ref, a, h = c["lam"], c["ref"], c["alpha"], c["labour"]
    s = np.where(lam > 0, s, 0.0)
    s = s / s.sum(axis=0)
    y = output(lam, ref, a, s * h)
    mp = np.where(s > 0, (1.0 - a)[:, None] * y / np.where(s > 0, s * h, 1.0), 0.0)
    wbar = (s * mp).sum(axis=0)
    np.testing.assert_allclose(factor_shares(lam, ref, a, s, h), s * mp / wbar, rtol=1e-10)
    dt = 1e-7
    s1, _ = labour_transition(s, lam, ref, a, h, np.full(4, 0.3), 0.0, dt)
    np.testing.assert_allclose((s1 - s) / dt, 0.3 * s * (mp - wbar) / wbar, atol=1e-6)


def test_the_integration_matches_a_reference_solution() -> None:
    """Yearly steps against an implicit (Radau) solution with tight tolerances, from
    shares far from the equilibrium (one livelihood at 1e-4 of its share)."""
    c = random_case()
    lam, ref, a, h, rates = c["lam"], c["ref"], c["alpha"], c["labour"], c["rates"]
    eps = 1e-3
    avail = (lam > 0) & (ref > 0)
    s0 = np.where(avail, c["s0"], 0.0)
    s0[1] *= 1e-4
    s0 = s0 / s0.sum(axis=0)
    m = np.where(avail, ref, 0.0)
    m = m / m.sum(axis=0)
    k_n, n_n = lam.shape
    j, k = np.triu_indices(k_n, 1)

    def f(_t: float, y: np.ndarray) -> np.ndarray:
        x = y.reshape(k_n, n_n)
        sig = factor_shares(lam, ref, a, x, h)
        fl = sig[k] * x[j] - sig[j] * x[k]
        fl = np.where(fl > 0, rates[k][:, None], rates[j][:, None]) * fl
        d = np.zeros_like(x)
        np.add.at(d, k, fl)
        np.add.at(d, j, -fl)
        out: np.ndarray = (d + eps * (m - x)).ravel()
        return out

    # the O(K) right-hand side (livelihoods sorted by MP) is the pairwise one
    s1, _ = labour_transition(s0, lam, ref, a, h, rates, eps, 1e-7)
    np.testing.assert_allclose((s1 - s0) / 1e-7, f(0.0, s0.ravel()).reshape(k_n, n_n), atol=1e-5)
    for years in (1, 10):
        exact = solve_ivp(f, (0, years), s0.ravel(), method="Radau", rtol=1e-10, atol=1e-12)
        s = s0
        for _ in range(years):
            s, _ = labour_transition(s, lam, ref, a, h, rates, eps, 1.0)
        # a stress case (random shares, far from the equilibrium)
        assert np.abs(s - exact.y[:, -1].reshape(k_n, n_n)).max() < 2e-4


def two_livelihoods(**override: Any) -> Any:
    """Half the cropland irrigated from the river, half rain-fed (the canal livelihood
    pays more per hand); ``override`` changes the irrigation supply."""
    w = make_world(irrigated_fraction=0.25, irrigation_supply=1.0, precipitation=400.0)
    for name, ov in override.items():
        w = type(w)(w.mesh, w.layers.override(name, ov))
    return w


def canal_share(sim: Any) -> list[float]:
    return [
        r["labour_canal"] / (r["labour_canal"] + r["labour_rain"])
        for r in sim.recorder.rows("production")
    ]


def test_labour_follows_a_cut_in_canal_water_with_a_lag() -> None:
    """The canal water falls to a fifth at year 5 and comes back at year 20: the labour
    leaves the canals at the pace of the rain-fed fields it goes to (``T = 2`` years),
    not at once, and comes back at the pace of the canals (``T = 10``); near the
    equilibrium a gap closes as ``exp(-a t / T)`` (``a`` the land elasticity, 0.6-0.7
    here). Reallocating every year (``reallocate_each_year``) jumps at once."""
    cut = Override.scale("drought", 0.2, when=Interval(5.0, 20.0))
    w = two_livelihoods(irrigation_supply=cut)
    pop = {"population": uniform_population(w, 1e-6)}
    slow = canal_share(run(w, [ProductionSystem(ProductionParams(**QUIET))], pop, years=80.0))
    fast = canal_share(
        run(
            w,
            [ProductionSystem(ProductionParams(**QUIET, reallocate_each_year=True))],
            pop,
            years=80.0,
        )
    )
    before, during, after = fast[4], fast[10], fast[30]
    assert during < 0.5 * before
    assert after == pytest.approx(before, rel=1e-6)
    assert slow[4] == pytest.approx(before, rel=0.02)  # starts at the equilibrium
    assert slow[5] == pytest.approx(slow[4], rel=1e-3)  # this year's shares were set last year
    # leaving: most of the way after a few years (T_rain = 2), done within the drought
    gap = slow[4] - during
    assert 0.3 * gap < slow[4] - slow[7] < 0.9 * gap
    assert slow[19] == pytest.approx(during, abs=0.03 * gap)
    # coming back at the canals' pace: ~1 - exp(-0.6 t / 10)
    back = [(slow[21 + y] - slow[19]) / (slow[4] - slow[19]) for y in (2, 10, 25, 55)]
    assert back[0] < 0.3
    assert 0.3 < back[1] < 0.7
    assert 0.6 < back[2] < 0.95
    assert back[3] == pytest.approx(1.0, abs=0.05)


def test_a_new_livelihood_enters_from_nothing() -> None:
    """No canal water until year 3 (no canal livelihood, share 0); then the entry term
    seeds the canals and they grow to their equilibrium share."""
    dry = Override.scale("no_canal", 0.0, when=Interval(0.0, 3.0))
    w = two_livelihoods(irrigation_supply=dry)
    sim = run(
        w,
        [ProductionSystem(ProductionParams(**QUIET))],
        {"population": uniform_population(w, 1e-6)},
        years=60.0,
    )
    share = canal_share(sim)
    assert share[0] == share[3] == 0.0
    assert 0.0 < share[4] < 0.1  # seeded, and growing fast from there
    assert all(b >= a for a, b in itertools.pairwise(share[4:]))
    eq = canal_share(
        run(
            two_livelihoods(),
            [ProductionSystem(ProductionParams(**QUIET, reallocate_each_year=True))],
            {"population": uniform_population(w, 1e-6)},
        )
    )[0]
    assert share[-1] == pytest.approx(eq, rel=0.02)


def test_runs_are_deterministic_and_the_shares_are_state() -> None:
    """The same seed gives the same shares; they are a state variable with the
    provenance of the year that set them (the drought's override while it lasts, not
    after: the food inherits it for one year)."""
    cut = Override.scale("drought", 0.2, when=Interval(2.0, 4.0))
    w = two_livelihoods(irrigation_supply=cut)
    pop = {"population": uniform_population(w, 1e-6)}
    params = ProductionParams(harvest_sd=0.2, harvest_cell=20_000.0)
    a = run(w, [ProductionSystem(params)], pop, years=8.0, seed=4)
    b = run(w, [ProductionSystem(params)], pop, years=8.0, seed=4)
    sa, sb = a.state["labour_shares"], b.state["labour_shares"]
    np.testing.assert_array_equal(sa.value, sb.value)
    assert sa.value.shape == (w.n_nodes, len(NAMES))
    after = sa.provenance_at(0)
    assert after is not None
    assert not any(s.name == "drought" for s in after.chain)
    during = run(w, [ProductionSystem(params)], pop, years=4.0, seed=4)
    held = during.state["labour_shares"].provenance_at(0)
    assert held is not None
    assert any(s.name == "drought" for s in held.chain)
    food = during.state["food"].provenance_at(0)
    assert food is not None
    assert any(s.name == "drought" for s in food.chain)
    # uncertain transition times are drawn per livelihood
    years = [lv.transition_years for lv in REGIONAL_LIVELIHOODS]
    years[CANAL] = Uniform(5.0, 20.0)
    c = run(w, [ProductionSystem(ProductionParams(transition_years=tuple(years)))], pop, seed=4)
    drawn = c.params["production.transition_years[1]"]
    assert 5.0 <= drawn <= 20.0
    # or in the table itself (a row's own stream)
    table = list(REGIONAL_LIVELIHOODS)
    table[CANAL] = dataclasses.replace(table[CANAL], transition_years=Uniform(5.0, 20.0))
    c = run(w, [ProductionSystem(ProductionParams(livelihoods=tuple(table)))], pop, seed=4)
    drawn = c.params["production.livelihoods[canal].transition_years"]
    assert 5.0 <= drawn <= 20.0


def test_food_capacity() -> None:
    """``K_f``: for one livelihood the subsistence population in closed form, from any
    population (three Newton steps), also an empty node; at ``P = K*`` with two
    livelihoods, ``K*``; one step from below, short of ``K*``; a node without land feeds
    its imports."""
    lam, ref, a, need, sigma, theta = 1e5, 2.0, 0.6, 250.0, 0.1, 0.3
    one = (np.array([[lam] * 3]), np.array([[ref] * 3]), [a], np.ones((1, 3)))
    pops = np.array([0.0, 50.0, 5000.0])
    k = food_capacity(*one, pops, need, rent_share=theta, nonfarm=sigma)
    h = ((1 - theta) * lam * ref ** (a - 1) / need) ** (1 / a)
    np.testing.assert_allclose(k, h / (1 - sigma), rtol=1e-4)
    one_step = food_capacity(*one, pops, need, rent_share=theta, nonfarm=sigma, steps=1)
    assert np.all(one_step <= k * (1 + 1e-9))
    two = (np.array([[lam], [3 * lam]]), np.array([[ref], [2 * ref]]), [a, 0.8])
    k_star = subsistence_population(*two, need, rent_share=theta, nonfarm=sigma)
    h_eq, _ = allocate(*two, (1 - sigma) * k_star)
    shares = h_eq / h_eq.sum(axis=0)
    kf = food_capacity(*two, shares, k_star, need, rent_share=theta, nonfarm=sigma)
    np.testing.assert_allclose(kf, k_star, rtol=1e-6)
    kf2 = food_capacity(*two, shares, 3 * k_star, need, rent_share=theta, nonfarm=sigma)
    assert kf2[0] == pytest.approx(k_star[0], rel=1e-4)
    none = food_capacity(
        np.zeros((1, 1)),
        np.zeros((1, 1)),
        [a],
        np.zeros((1, 1)),
        np.array([10.0]),
        need,
        300 * need,
    )
    assert none[0] == pytest.approx(300.0)


def test_the_subsistence_population_is_a_diagnostic_every_interval() -> None:
    """``carrying_capacity`` is written at ``t0`` and every ``capacity_interval`` years;
    the production table has it only then; ``food_capacity`` every year."""
    w = two_livelihoods()
    sim = run(
        w,
        [ProductionSystem(ProductionParams(**QUIET, capacity_interval=5.0))],
        {"population": uniform_population(w, 1e-6)},
        years=12.0,
    )
    assert sim.state["carrying_capacity"].t == 10.0
    rows = sim.recorder.rows("production")
    have = [r["t"] for r in rows if not math.isnan(r["capacity"])]
    assert have == [0.0, 5.0, 10.0]
    assert all(r["food_capacity"] > 0 for r in rows)


def test_the_land_potential_is_reused_within_the_tolerance() -> None:
    """Precipitation creeping up 1 mm a year: the land potential is recomputed only when
    it has moved by more than ``land_change`` (of 150 mm: 3 mm), and the
    food stays within that of recomputing every year; any change of another input (the
    irrigation supply) recomputes at once."""
    rain = FunctionLayer("precipitation", lambda t, p: np.full(len(p), 400.0 + t))
    cut = Override.scale("drought", 0.9, when=Interval(30.0, 31.0))
    w = make_world(layers=[rain], irrigated_fraction=0.25, irrigation_supply=1.0)
    w = type(w)(w.mesh, w.layers.override("irrigation_supply", cut))
    pop = {"population": uniform_population(w, 1e-6)}
    cached_p = ProductionSystem(ProductionParams(**QUIET, land_change=0.02))
    fresh_p = ProductionSystem(ProductionParams(**QUIET, land_change=None))
    cached = run(w, [cached_p], pop, years=40.0)
    fresh = run(w, [fresh_p], pop, years=40.0)
    assert len(fresh_p.land_computed) == 40
    # every 4 years (3 mm), and at 30 and 31 (the supply)
    assert 8 <= len(cached_p.land_computed) <= 12
    assert {30.0, 31.0} <= set(cached_p.land_computed)
    fa = [r["food"] for r in cached.recorder.rows("production")]
    fb = [r["food"] for r in fresh.recorder.rows("production")]
    np.testing.assert_allclose(fa, fb, rtol=0.02)
