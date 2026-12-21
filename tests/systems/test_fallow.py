"""Fallow, vegetation and burning (``eranshahr.systems.fallow``, docs/p7-burn.md)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from eranshahr.systems.cropland import stock_step
from eranshahr.systems.fallow import (
    RegrowthParams,
    chi,
    crop_sigma,
    cropped_share,
    fallow_step,
    intensity_step,
    regrowth_rate,
    vegetation_step,
)


def _ode_fallow(
    p0: float, f0: float, c1: float, tp: float, tf: float, dt: float = 1.0
) -> np.ndarray:
    c0 = p0 + f0
    cd = (c1 - c0) / dt

    def rhs(t: float, y: np.ndarray) -> list[float]:
        p, f, _ = y
        c = c0 + cd * t
        plus, minus = max(cd, 0.0), max(-cd, 0.0)
        pc = p / c if c > 0 else 0.0
        fc = f / c if c > 0 else 0.0
        return [plus - pc * minus - p / tp + f / tf, p / tp - fc * minus - f / tf, f / tf]

    sol = solve_ivp(rhs, (0, dt), [p0, f0, 0.0], rtol=1e-11, atol=1e-13)
    out: np.ndarray = np.asarray(sol.y[:, -1], dtype=np.float64)
    return out


@pytest.mark.parametrize(
    ("p0", "f0", "c1"),
    [(0.1, 0.3, 0.6), (0.3, 0.1, 0.2), (0.0, 0.0, 0.5), (0.2, 0.2, 0.4), (0.05, 0.5, 0.01)],
)
def test_fallow_step_matches_the_ode(p0: float, f0: float, c1: float) -> None:
    p, f, back = fallow_step(np.array([p0]), np.array([f0]), np.array([c1]), 2.0, 20.0)
    ref = _ode_fallow(p0, f0, c1, 2.0, 20.0)
    assert p[0] == pytest.approx(ref[0], abs=1e-9)
    assert f[0] == pytest.approx(ref[1], abs=1e-9)
    assert back[0] == pytest.approx(ref[2], abs=1e-9)


def test_fallow_invariant_and_positivity() -> None:
    rng = np.random.default_rng(1)
    p0, f0, c1 = rng.uniform(0, 0.5, 200), rng.uniform(0, 0.5, 200), rng.uniform(0, 1, 200)
    p, f, back = fallow_step(p0, f0, c1, rng.uniform(1, 3, 200), rng.uniform(0, 40, 200))
    assert np.allclose(p + f, c1)
    assert (p >= 0).all()
    assert (f >= 0).all()
    assert (back >= 0).all()


def test_fallow_steady_state_is_ruthenberg_r() -> None:
    p, f = np.array([0.5]), np.array([0.0])
    for _ in range(2000):
        p, f, _ = fallow_step(p, f, np.array([0.5]), 2.0, 25.0)
    assert p[0] / 0.5 == pytest.approx(2.0 / 27.0, rel=1e-9)


def test_cropped_share_is_the_fallow_steady_state() -> None:
    """docs/p7-choice.md: ``φ = τ_p/(τ_p + τ_f)`` is the steady state of the fallow
    equations; 1 without fallow."""
    phi = cropped_share(np.array([2.0, 2.0, 3.0]), np.array([25.0, 0.0, -1.0]))
    assert phi[0] == pytest.approx(2.0 / 27.0, rel=1e-15)
    assert phi[1] == 1.0
    assert phi[2] == 1.0
    p, f = np.array([0.4]), np.array([0.0])
    for _ in range(2000):
        p, f, _ = fallow_step(p, f, np.array([0.4]), 2.0, 25.0)
    assert p[0] / 0.4 == pytest.approx(float(cropped_share(2.0, 25.0)), rel=1e-9)


def test_fallow_limits() -> None:
    # τ_f = 0: P = c
    p, f, back = fallow_step(np.array([0.1]), np.array([0.2]), np.array([0.4]), 2.0, 0.0)
    assert (p[0], f[0], back[0]) == (0.4, 0.0, 0.0)
    # c → 0: nothing left
    p, f, _ = fallow_step(np.array([0.1]), np.array([0.2]), np.array([0.0]), 2.0, 20.0)
    assert p[0] == 0.0
    assert f[0] == 0.0
    # from nothing: new land enters cropped
    p, f, _ = fallow_step(np.array([0.0]), np.array([0.0]), np.array([1e-6]), 2.0, 20.0)
    assert p[0] > f[0] > 0


def test_chi() -> None:
    assert chi(0.5, 0.5) == 0.0
    assert chi(0.8, 0.05) == pytest.approx(np.log(0.8 * 0.95 / (0.05 * 0.2)))
    # only logarithmic in x_0, divergent as x_0 → 0
    assert chi(0.8, 1e-6) > chi(0.8, 1e-3) > chi(0.8, 0.05)
    assert chi(0.8, 1e-12) - chi(0.8, 1e-6) == pytest.approx(np.log(1e6), rel=1e-5)
    for bad in ((0.8, 0.0), (1.0, 0.1), (0.1, 0.2)):
        with pytest.raises(ValueError, match="need 0 < x_0"):
            chi(*bad)


def test_chi_is_the_logistic_regrowth_time() -> None:
    rho, x0, xt = 0.07, 0.05, 0.8
    t = chi(xt, x0) / rho
    x = vegetation_step(np.array([x0]), np.array([1.0]), np.array([rho]), np.array([0.0]), t)
    assert x[0] == pytest.approx(xt, rel=1e-9)


def test_vegetation_matches_the_ode_and_stays_under_u() -> None:
    for x0, u, rho, lam in [(0.2, 0.9, 0.05, 0.01), (0.6, 0.6, 0.1, 0.3), (0.01, 0.5, 0.2, 0.0)]:
        sol = solve_ivp(
            lambda t, y, rho=rho, u=u, lam=lam: [rho * y[0] * (1 - y[0] / u) - lam * y[0]],
            (0, 1.0), [x0], rtol=1e-12, atol=1e-14,
        )  # fmt: skip
        x = vegetation_step(np.array([x0]), np.array([u]), np.array([rho]), np.array([lam]))
        assert x[0] == pytest.approx(sol.y[0, -1], rel=1e-8)
        assert x[0] <= u


def test_vegetation_fixed_lambda_steady_state() -> None:
    rho, lam, u = 0.1, 0.04, 0.8
    x = np.array([0.1])
    for _ in range(3000):
        x = vegetation_step(x, np.array([u]), np.array([rho]), np.array([lam]))
    assert x[0] == pytest.approx(u * (1 - lam / rho), rel=1e-9)


def test_vegetation_limits() -> None:
    # x is capped by u first; u = 0: no vegetation; no people (λ = 0): x → u
    x = vegetation_step(np.array([0.9, 0.5, 0.3]), np.array([0.4, 0.0, 1.0]), 0.1, 0.0)
    assert x[0] <= 0.4
    assert x[1] == 0.0
    y = np.array([0.3])
    for _ in range(2000):
        y = vegetation_step(y, np.array([1.0]), np.array([0.1]), np.array([0.0]))
    assert y[0] == pytest.approx(1.0, rel=1e-9)
    # λ > ρ: the vegetation dies out
    z = np.array([0.5])
    for _ in range(2000):
        z = vegetation_step(z, np.array([1.0]), np.array([0.1]), np.array([0.2]))
    assert z[0] < 1e-6


def test_intensity_step_without_fertility_is_stock_step() -> None:
    n = np.array([0.0, 10.0, 400.0, 1000.0])
    a0 = np.array([0.5, 0.0, 1.2, 3.0])
    args = (0.0165, 165.0, 1.0 / (165.0 * 25.0))
    got = intensity_step(a0, n, *args, np.zeros(4))
    assert np.allclose(got, stock_step(a0, n, *args), rtol=1e-10, atol=1e-14)


def test_intensity_step_matches_the_ode_and_fixed_point() -> None:
    eff, d, rev = 0.0165, 165.0, 1.0 / (165.0 * 25.0)
    for a0, n, th in [(0.1, 50.0, 0.02), (2.0, 5.0, 0.01), (0.0, 0.0, 0.03), (0.5, 0.0, 0.0)]:
        a, b = eff * n / d, rev * d
        sol = solve_ivp(
            lambda t, y, a=a, b=b, th=th: [a / y[0] + th - b * y[0]],
            (0, 1.0), [max(a0, 1e-9)], rtol=1e-11, atol=1e-13,
        )  # fmt: skip
        got = intensity_step(np.array([a0]), np.array([n]), eff, d, rev, np.array([th]))
        if a0 > 0:
            assert got[0] == pytest.approx(sol.y[0, -1], rel=1e-6)
        x = np.array([a0])
        for _ in range(3000):
            x = intensity_step(x, np.array([n]), eff, d, rev, np.array([th]))
        assert x[0] == pytest.approx(
            (th + np.sqrt(th**2 + 4 * a * b)) / (2 * b), rel=1e-6, abs=1e-12
        )


def test_crop_sigma_width() -> None:
    a = np.linspace(0.0, 3.0, 301)
    # off: σ(A - g)
    assert np.array_equal(crop_sigma(a, 0.33, False), np.clip(a - 0.33, 0, 1))
    # g < 1: h = 1 - g, full at A = 1
    assert np.allclose(crop_sigma(a, 0.66, True), np.clip((a - 0.66) / 0.34, 0, 1))
    assert crop_sigma(np.array([1.0]), 0.66, True)[0] == pytest.approx(1.0)
    # g = 0 unchanged
    assert np.array_equal(crop_sigma(a, 0.0, True), np.clip(a, 0, 1))
    # g = 1: a step
    assert np.array_equal(crop_sigma(a, 1.0, True), (a >= 1.0).astype(float))
    # g > 1: starts at g, full at 2g - 1
    s = crop_sigma(np.array([1.5, 1.75, 2.0, 2.5]), 1.5, True)
    assert np.allclose(s, [0.0, 0.5, 1.0, 1.0])


def test_regrowth_rate() -> None:
    q = RegrowthParams(rate=0.1, precip=(1000.0, 2000.0), dry=0.5, temp=(0.0, 20.0), cold=0.25)
    r = regrowth_rate(q, np.array([3000.0, 500.0, 1500.0]), np.array([25.0, 25.0, 10.0]))
    assert np.allclose(r, [0.1, 0.05, 0.1 * 0.75 * 0.625])
