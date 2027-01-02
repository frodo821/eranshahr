"""docs/p7-flow.md: the diagnostic recorder and substep factor of labour_transition (off by
default, results unchanged), and the default capacity's interval with towns (§7)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from eranshahr.systems.production import (
    farm_labour,
    labour_transition,
    low_cap,
    seasonal_subsistence,
    subsistence_population,
)


class Rec:
    """Integrates the recorder's flows for every node (as scripts/p7_flow.py)."""

    def __init__(self, n: int, k: int) -> None:
        self.mask = np.ones(n, dtype=bool)
        self.flow = np.zeros((n, k, k))
        self.ein = np.zeros((n, k))
        self.eout = np.zeros((n, k))
        self.clip = np.zeros((n, k))
        self.subs = 0

    def begin(self, shares: Any, s: Any) -> None:
        self.given, self.start = np.array(shares), np.array(s)

    def substep(self, nodes: Any, h: float, stages: Any, x_new: Any, x_clip: Any) -> None:
        self.subs += 1
        for w, (f, ei, eo) in zip((1 / 6, 1 / 6, 2 / 3), stages, strict=True):
            self.flow[nodes] += h * w * f
            self.ein[nodes] += h * w * ei
            self.eout[nodes] += h * w * eo
        self.clip[nodes] += x_clip - x_new

    def end(self, raw: Any, out: Any) -> None:
        self.renorm = np.array(out) - np.array(raw)


def _case(seed: int = 0) -> tuple[Any, ...]:
    rng = np.random.default_rng(seed)
    k, n = 6, 5
    lam = rng.uniform(10, 1_000, (k, n))
    lam[2, 1] = 0.0  # a row a node does not have
    ref = rng.uniform(5, 50, (k, n))
    alpha = rng.uniform(0.3, 0.9, k)
    shares = rng.dirichlet(np.ones(k), n).T
    shares[:, 3] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0][:k]  # one node far from equilibrium
    farm = rng.uniform(20, 200, n)
    rates = rng.uniform(0.05, 0.5, k)
    return shares, lam, ref, alpha, farm, rates


@pytest.mark.parametrize("capped", [False, True])
def test_recorder_changes_nothing_and_its_flows_add_up(capped: bool) -> None:
    shares, lam, ref, alpha, farm, rates = _case()
    low = low_cap(lam, ref, np.full(len(alpha), 2.0)) if capped else None
    plain, n0 = labour_transition(shares, lam, ref, alpha, farm, rates, 0.02, 1.0, low=low)
    rec = Rec(lam.shape[1], lam.shape[0])
    got, n1 = labour_transition(shares, lam, ref, alpha, farm, rates, 0.02, 1.0, low=low,
                                recorder=rec)  # fmt: skip
    assert n0 == n1
    assert np.array_equal(plain, got)
    net = rec.flow.sum(axis=1) - rec.flow.sum(axis=2) + rec.ein - rec.eout + rec.clip
    total = rec.start + net.T + rec.renorm
    assert np.allclose(total, got, atol=1e-12, rtol=0)
    assert rec.subs > 0
    assert (rec.flow >= -1e-15).all()  # each pair flows from the lower to the higher row


def test_substep_factor_one_is_identical_and_two_is_close() -> None:
    shares, lam, ref, alpha, farm, rates = _case(1)
    plain, n0 = labour_transition(shares, lam, ref, alpha, farm, rates, 0.02, 1.0)
    one, _ = labour_transition(shares, lam, ref, alpha, farm, rates, 0.02, 1.0, substep_factor=1)
    assert np.array_equal(plain, one)
    runs = {f: labour_transition(shares, lam, ref, alpha, farm, rates, 0.02, 1.0,
                                 substep_factor=f) for f in (2, 4, 16)}  # fmt: skip
    assert runs[2][1] == 2 * n0
    fine = runs[16][0]
    err = [np.abs(x - fine).max() for x in (plain, runs[2][0], runs[4][0])]
    assert err[0] > err[1] > err[2]  # the substeps converge


@pytest.mark.parametrize("bad", [0, -1, 1.5, 2.0, True, "2", None])
def test_substep_factor_rejects_anything_but_a_positive_integer(bad: Any) -> None:
    shares, lam, ref, alpha, farm, rates = _case(1)
    with pytest.raises(ValueError, match="substep_factor"):
        labour_transition(shares, lam, ref, alpha, farm, rates, 0.02, 1.0, substep_factor=bad)
    with pytest.raises(ValueError, match="substep_factor"):  # also where nothing would move
        labour_transition(shares, lam, ref, alpha, farm, rates * 0, 0.0, 1.0, substep_factor=bad)


def test_substep_factor_accepts_numpy_integers() -> None:
    shares, lam, ref, alpha, farm, rates = _case(1)
    a = labour_transition(shares, lam, ref, alpha, farm, rates, 0.02, 1.0, substep_factor=2)
    b = labour_transition(shares, lam, ref, alpha, farm, rates, 0.02, 1.0,
                          substep_factor=np.int64(2))  # fmt: skip
    assert np.array_equal(a[0], b[0])
    assert a[1] == b[1]


# -- §7: the default path's capacity with towns (not changed in this stage) -----------------

K_TOWN = 30.0
TOWN_LAM = np.array([[15_000.0 * K_TOWN]])
TOWN_REF = np.array([[20.0 * K_TOWN]])
TOWN_A = np.array([0.2])
TOWN_KW: dict[str, Any] = dict(nonfarm=0.1, town=40.0 * K_TOWN, town_farmers=0.2, rent_share=0.2)


def _town_upper() -> tuple[float, list[float]]:
    """The dense grid's feasible set of the town case (one row, so the allocation is all of H)."""
    pops = np.geomspace(1.0, 1e6, 2_000_001)
    h = farm_labour(pops, 0.1, TOWN_KW["town"], 0.2)
    y = TOWN_LAM[0, 0] * (h / TOWN_REF[0, 0]) ** (1 - TOWN_A[0])
    fed = 0.8 * y + np.minimum(0.2 * y, 250.0 * (pops - h))
    ok = fed >= 250.0 * pops
    edges = pops[np.flatnonzero(np.diff(ok.astype(int)))]
    return float(pops[ok].max()), [float(e) for e in edges]


def test_town_case_has_two_intervals() -> None:
    top, edges = _town_upper()
    assert len(edges) == 3  # feasible on (0, e0] and [e1, e2]
    assert edges[0] == pytest.approx(233.28, rel=1e-3)
    assert top == pytest.approx(54_017.35, rel=1e-3)


@pytest.mark.xfail(strict=True, reason="default K* bisection assumes feasibility from 0 "
                   "(docs/p7-flow.md §7; not changed in this stage)")  # fmt: skip
def test_default_subsistence_finds_the_upper_interval_with_towns() -> None:
    top, _ = _town_upper()
    k = subsistence_population(TOWN_LAM, TOWN_REF, TOWN_A, 250.0, **TOWN_KW)
    assert k[0] == pytest.approx(top, rel=1e-3)


@pytest.mark.xfail(strict=True, reason="default two-season K* bisection assumes feasibility "
                   "from 0 (docs/p7-flow.md §7; not changed in this stage)")  # fmt: skip
def test_default_seasonal_subsistence_finds_the_upper_interval_with_towns() -> None:
    top, _ = _town_upper()
    k = seasonal_subsistence(0.5 * TOWN_LAM, 0.5 * TOWN_LAM, TOWN_REF, TOWN_A, 250.0, **TOWN_KW)
    assert k[0] == pytest.approx(top, rel=1e-3)


def test_default_town_case_returns_the_lower_end() -> None:
    """What the default returns now (the record of §7): the lower interval's end."""
    k1 = subsistence_population(TOWN_LAM, TOWN_REF, TOWN_A, 250.0, **TOWN_KW)
    k2 = seasonal_subsistence(0.5 * TOWN_LAM, 0.5 * TOWN_LAM, TOWN_REF, TOWN_A, 250.0, **TOWN_KW)
    assert k1[0] == pytest.approx(233.28, rel=1e-6)
    assert k2[0] == pytest.approx(233.28, rel=1e-6)
