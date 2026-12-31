"""docs/p7-scale.md step 3: the low-input cap wired into production (ProductionParams.labour_cap,
docs/p7-returns-design.md §3.2-§3.4), checked against the pure functions of
eranshahr.systems.returns and the design's worked example (a = 1/2, H° = 100, q = 2, b = 4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from eranshahr.systems import returns as rt
from eranshahr.systems.production import (
    allocate,
    factor_shares,
    food_capacity,
    labour_transition,
    labour_weights,
    low_cap,
    output,
    subsistence_population,
)

A = 0.5
REF = 100.0
Q = 2.0
B = 4.0
LAM = Q * REF


def one(*cols: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(1, N)`` potentials and reference labour and ``(1,)`` alpha of the example row."""
    n = len(cols) or 1
    return np.full((1, n), LAM), np.full((1, n), REF), np.array([A])


def test_low_cap_is_b_from_the_ratio() -> None:
    lam, ref, _ = one(0.0, 0.0)
    b = low_cap(lam, ref, np.array([B / Q]))
    assert np.allclose(b, B)
    assert np.isinf(low_cap(lam, ref, np.array([np.inf]))).all()
    assert np.isinf(low_cap(np.zeros((1, 1)), np.ones((1, 1)), np.array([2.0]))).all()


def test_output_and_weights_match_the_pure_functions() -> None:
    h = np.array([[0.0, 4.0, 25.0, 100.0, 300.0]])
    lam, ref, a = one(*h[0])
    b = np.full_like(h, B)
    y = output(lam, ref, a, h, low=b)
    assert y[0].tolist() == pytest.approx([0.0, 16.0, 100.0, 200.0, 200.0 * np.sqrt(3.0)])
    assert np.allclose(y, rt.capped_output(lam, ref, A, h, B))
    w = labour_weights(lam, ref, a, h, b)
    assert np.allclose(w, rt.labour_weight(lam, ref, A, h, B))
    assert w[0, 1] == pytest.approx(16.0)
    assert w[0, 3] == pytest.approx(100.0)


def test_no_finite_cap_is_bit_identical() -> None:
    rng = np.random.default_rng(0)
    lam = rng.uniform(0.0, 5e5, (5, 40))
    lam[1, :5] = 0.0
    ref = rng.uniform(0.0, 300.0, (5, 40))
    a = np.full(5, 0.85)
    s = rng.dirichlet(np.ones(5), 40).T
    h = rng.uniform(1.0, 2000.0, 40)
    inf = np.full_like(lam, np.inf)
    lab = s * h[None, :]
    assert np.array_equal(output(lam, ref, a, lab), output(lam, ref, a, lab, low=inf))
    assert np.array_equal(
        factor_shares(lam, ref, a, s, h), factor_shares(lam, ref, a, s, h, low=inf)
    )
    rates = np.full(5, 0.2)
    x0, n0 = labour_transition(s, lam, ref, a, h, rates, 0.001, 1.0)
    x1, n1 = labour_transition(s, lam, ref, a, h, rates, 0.001, 1.0, low=inf)
    assert n0 == n1
    assert np.array_equal(x0, x1)


def test_factor_shares_use_the_labour_weights() -> None:
    # two rows: the example row (capped, H = 4: W = Y = 16) and an uncapped one
    lam = np.array([[LAM], [LAM]])
    ref = np.array([[REF], [REF]])
    a = np.array([A, A])
    s = np.array([[4.0 / 104.0], [100.0 / 104.0]])
    h = np.array([104.0])
    low = np.array([[B], [np.inf]])
    sig = factor_shares(lam, ref, a, s, h, low=low)
    w = np.array([16.0, 0.5 * 200.0])
    assert sig[:, 0] == pytest.approx(w / w.sum())


@pytest.mark.parametrize(("total", "expect"), [(10.0, (5.0, 5.0)), (30.0, (15.0, 15.0))])
def test_allocate_shares_the_jump_by_the_kink(total: float, expect: tuple[float, float]) -> None:
    lam = np.array([[LAM], [LAM]])
    ref = np.array([[REF], [REF]])
    a = np.array([A, A])
    low = np.full((2, 1), B)
    lab, w = allocate(lam, ref, a, np.array([total]), low=low)
    assert lab[:, 0] == pytest.approx(expect, rel=1e-9)
    assert w[0] == pytest.approx(B, rel=1e-6)


@pytest.mark.parametrize("total", [3.0, 60.0, 250.0, 1000.0])
def test_allocate_matches_the_price_allocation(total: float) -> None:
    lam = np.array([[LAM], [3.0 * LAM], [50.0]])
    ref = np.array([[REF], [REF], [10.0]])
    a = np.array([A, 0.85, 0.85])
    b = np.array([B, 1.5 * 3.0 * LAM / REF, np.inf])
    lab, w = allocate(lam, ref, a, np.array([total]), low=b[:, None])
    want, w_want = rt.allocate_at_price(lam[:, 0], ref[:, 0], a, b, total)
    assert lab[:, 0] == pytest.approx(want, rel=1e-7, abs=1e-9)
    assert lab.sum() == pytest.approx(total, rel=1e-12)
    assert w[0] == pytest.approx(w_want, rel=1e-6)


@pytest.mark.parametrize(("need", "k"), [(5.0, 0.0), (4.0, 25.0), (2.0, 100.0)])
def test_capacities_are_the_upper_end(need: float, k: float) -> None:
    lam, ref, a = one(0.0)
    low = np.full((1, 1), B)
    k_f = food_capacity(lam, ref, a, np.ones((1, 1)), np.array([10.0]), need, low=low)
    k_s = subsistence_population(lam, ref, a, need, low=low)
    assert k_f[0] == pytest.approx(k, rel=1e-8, abs=1e-8)
    assert k_s[0] == pytest.approx(k, rel=1e-8, abs=1e-8)


def test_capacity_low_agrees_with_newton_where_nothing_binds() -> None:
    rng = np.random.default_rng(1)
    lam = rng.uniform(1e4, 5e5, (3, 20))
    ref = rng.uniform(10.0, 300.0, (3, 20))
    a = np.full(3, 0.85)
    s = rng.dirichlet(np.ones(3), 20).T
    inf = np.full_like(lam, np.inf)
    pop = rng.uniform(10.0, 1000.0, 20)
    k_new = food_capacity(lam, ref, a, s, pop, 250.0, low=inf)
    k_old = food_capacity(lam, ref, a, s, pop, 250.0, steps=40)
    assert k_new == pytest.approx(k_old, rel=1e-8)
    ks_new = subsistence_population(lam, ref, a, 250.0, low=inf)
    ks_old = subsistence_population(lam, ref, a, 250.0)
    assert ks_new == pytest.approx(ks_old, rel=1e-6)


def test_transition_near_the_kink_is_stable_under_half_steps() -> None:
    # a herd row just below its kink and a hunting row: one year against two half years
    lam = np.array([[LAM], [5.0 * LAM]])
    ref = np.array([[REF], [10.0 * REF]])
    a = np.array([A, 0.85])
    low = np.array([[B], [np.inf]])
    h = np.array([1000.0])
    hs = rt.kink(LAM, REF, A, B)
    s = np.array([[0.9 * hs / 1000.0], [1.0 - 0.9 * hs / 1000.0]])
    rates = np.array([0.2, 0.2])
    one_year, _ = labour_transition(s, lam, ref, a, h, rates, 0.0, 1.0, low=low)
    half, _ = labour_transition(s, lam, ref, a, h, rates, 0.0, 0.5, low=low)
    two_halves, _ = labour_transition(half, lam, ref, a, h, rates, 0.0, 0.5, low=low)
    assert one_year.sum() == pytest.approx(1.0)
    assert np.abs(one_year - two_halves).max() < 1e-3


# -- the production system with the cap (a p7_ret settlement) -------------------------------

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT / "scripts"))


def _herd_site(cap: dict[str, float] | None) -> tuple[object, dict[str, object]]:
    import dataclasses

    import p7_ret as ret

    base = ret.ne_settlement(True)

    class Capped(ret.Settlement):
        def params(self) -> object:
            return dataclasses.replace(super().params(), labour_cap=cap)

    site = Capped(("winter_cereals", "livestock"), farm=400.0, land_km2=1000.0,
                  budget=base.budget, climate=base.climate, t0=-7049.0)  # fmt: skip
    a = np.zeros(len(ret.NAMES))
    a[ret.NAMES.index("hunter")] = 0.999
    a[ret.NAMES.index("pastoral")] = 0.001
    return site, site.virgin(a, (0.1, 0.1))


def test_system_reads_one_function_for_output_and_wage() -> None:
    from eranshahr.systems.common import LIVELIHOODS

    site, st = _herd_site({"pastoral": 10.0, "transhumant": 10.0, "hunter": 10.0})
    new, _ = site.step(st, -7049.0)  # type: ignore[attr-defined]
    lv = new[LIVELIHOODS]
    ratio = np.array([10.0 if nm in ("pastoral", "transhumant", "hunter") else np.inf
                      for nm in lv.names])  # fmt: skip
    low = low_cap(lv.potential, lv.reference, ratio)
    y = output(lv.potential, lv.reference, lv.alpha, lv.labour, low=low)
    assert np.allclose(lv.output, y, rtol=1e-12)
    farm = lv.labour.sum(axis=0)
    w = labour_weights(lv.potential, lv.reference, lv.alpha, lv.labour, low).sum(axis=0) / farm
    assert np.allclose(lv.wage, w, rtol=1e-12)
    k = lv.names.index("pastoral")
    assert (y[k] < output(lv.potential, lv.reference, lv.alpha, lv.labour)[k]).all()


def test_empty_cap_moves_the_shares_as_without() -> None:
    from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS

    site0, st = _herd_site(None)
    site1, _ = _herd_site({})
    new0, _ = site0.step(st, -7049.0)  # type: ignore[attr-defined]
    new1, _ = site1.step(st, -7049.0)  # type: ignore[attr-defined]
    assert np.array_equal(new0[LABOUR_SHARES], new1[LABOUR_SHARES])
    assert np.array_equal(new0[LIVELIHOODS].output, new1[LIVELIHOODS].output)


def test_seasonal_capacity_reads_the_cap() -> None:
    from eranshahr.systems.production import seasonal_subsistence

    rng = np.random.default_rng(2)
    win = rng.uniform(1e4, 5e5, (3, 10))
    summ = rng.uniform(1e4, 5e5, (3, 10))
    ref = rng.uniform(10.0, 300.0, (3, 10))
    a = np.full(3, 0.85)
    free = seasonal_subsistence(win, summ, ref, a, 250.0)
    none = seasonal_subsistence(win, summ, ref, a, 250.0, low_ratio=np.full(3, np.inf))
    assert none == pytest.approx(free, rel=1e-6)
    # one row, need 5 x (2 q): without the cap labour below H° feeds it; with b = q it cannot
    lam, r1 = np.full((1, 1), 1e4), np.full((1, 1), 100.0)
    a1 = np.array([0.85])
    free1 = seasonal_subsistence(lam, lam, r1, a1, 1000.0)
    capped1 = seasonal_subsistence(lam, lam, r1, a1, 1000.0, low_ratio=np.array([1.0]))
    assert free1[0] > 1.0
    assert capped1[0] < 1e-6 * free1[0]


# -- docs/p7-scale-review.md §1: towns split the population interval ------------------------

REV_REF = np.array([[168.0]])
REV_A = np.array([0.85])
REV_KW: dict[str, Any] = dict(nonfarm=0.1, town=100.0, town_farmers=0.2, rent_share=0.25)


def _brute(
    lam: np.ndarray, ref: np.ndarray, alpha: np.ndarray, need: float, *,
    shares: Any = None, imports: float = 0.0, **kw: Any,
) -> float:  # fmt: skip
    """The largest feasible ``P`` on a dense grid (the review's food balance, one node)."""
    from eranshahr.systems.production import farm_labour

    pops = np.linspace(1e-3, 2_000.0, 400_001)
    h = farm_labour(pops, kw["nonfarm"], kw["town"], kw["town_farmers"])
    lam_n = np.repeat(lam, len(pops), axis=1)
    ref_n = np.repeat(ref, len(pops), axis=1)
    low = np.repeat(kw["low"], len(pops), axis=1)
    if shares is None:
        lab, _ = allocate(lam_n, ref_n, alpha, h, low=low)
    else:
        lab = np.asarray(shares, dtype=float)[:, None] * h[None, :]
    y = output(lam_n, ref_n, alpha, lab, low=low).sum(axis=0)
    tau = kw["rent_share"]
    fed = (1 - tau) * y + np.minimum(tau * y, need * (pops - h)) + imports
    ok = fed >= need * pops * (1 - 1e-12)
    return float(pops[ok].max()) if ok.any() else 0.0


def test_review_counterexample_finds_the_mid_domain_interval() -> None:
    """The review's case: feasible only on about 254.55..269.98 persons."""
    kw: dict[str, Any] = dict(REV_KW, low=np.array([[400.0]]))
    k_f = food_capacity(400 * REV_REF, REV_REF, REV_A, np.ones_like(REV_REF), np.array([260.0]),
                        250.0, **kw)  # fmt: skip
    k_s = subsistence_population(400 * REV_REF, REV_REF, REV_A, 250.0, **kw)
    assert k_f[0] == pytest.approx(269.98111542, rel=1e-9)
    assert k_s[0] == pytest.approx(269.98111542, rel=1e-9)
    assert k_f[0] == pytest.approx(_brute(400 * REV_REF, REV_REF, REV_A, 250.0, **kw), abs=0.01)


def test_capacity_without_town_is_unchanged_by_the_split() -> None:
    kw: dict[str, Any] = dict(REV_KW, town=0.0, low=np.array([[400.0]]))
    k_f = food_capacity(400 * REV_REF, REV_REF, REV_A, np.ones_like(REV_REF), np.array([1.0]),
                        250.0, **kw)  # fmt: skip
    k_s = subsistence_population(400 * REV_REF, REV_REF, REV_A, 250.0, **kw)
    ref = _brute(400 * REV_REF, REV_REF, REV_A, 250.0, **kw)
    assert ref > 0
    assert k_f[0] == pytest.approx(ref, abs=0.01)
    assert k_s[0] == pytest.approx(k_f[0], rel=1e-9)


def test_capacity_infeasible_everywhere_is_zero() -> None:
    kw: dict[str, Any] = dict(REV_KW, low=np.array([[400.0]]))
    k_f = food_capacity(400 * REV_REF, REV_REF, REV_A, np.ones_like(REV_REF), np.array([1.0]),
                        1_000.0, **kw)  # fmt: skip
    k_s = subsistence_population(400 * REV_REF, REV_REF, REV_A, 1_000.0, **kw)
    assert k_f[0] == 0.0
    assert k_s[0] == 0.0


def test_capacity_two_livelihoods_with_town_matches_the_dense_grid() -> None:
    """Two rows at a common price (one capped, one not) with a town: the upper end equals the
    dense grid's largest feasible population, for the allocation and for fixed shares."""
    lam = np.array([[40_000.0], [30_000.0]])
    ref = np.array([[120.0], [90.0]])
    alpha = np.array([0.85, 0.5])
    kw: dict[str, Any] = dict(REV_KW, low=np.array([[300.0], [np.inf]]))
    for need in (150.0, 250.0, 330.0):
        k_s = subsistence_population(lam, ref, alpha, need, **kw)
        assert k_s[0] == pytest.approx(_brute(lam, ref, alpha, need, **kw), abs=0.02)
        sh = np.array([0.6, 0.4])
        k_f = food_capacity(lam, ref, alpha, sh[:, None], np.array([1.0]), need, **kw)
        assert k_f[0] == pytest.approx(_brute(lam, ref, alpha, need, shares=sh, **kw), abs=0.02)


def test_seasonal_capacity_with_town_finds_the_interval() -> None:
    """The two-season K* with the cap: half the potential in each season, the same labour
    in both, equals the one-season review case."""
    from eranshahr.systems.production import seasonal_subsistence

    half = 200 * REV_REF
    k = seasonal_subsistence(half, half, REV_REF, REV_A, 250.0, low_ratio=np.array([1.0]),
                             **REV_KW)  # fmt: skip
    one_season = subsistence_population(400 * REV_REF, REV_REF, REV_A, 250.0,
                                        low=low_cap(400 * REV_REF, REV_REF, np.array([1.0])),
                                        **REV_KW)  # fmt: skip
    assert one_season[0] > 0
    assert k[0] == pytest.approx(one_season[0], rel=1e-9)
