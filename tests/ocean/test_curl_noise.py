"""Curl noise (``eranshahr.ocean.curlnoise``, docs/p7-seafaring.md §15): analytic
derivatives, the calibration constants, divergence, coasts, mean drift, no accumulation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eranshahr.ocean.curlnoise import (
    NOISE_LENGTH,
    NOISE_SIGMA,
    NOISE_TIME,
    CoastRamp,
    CurlNoise,
    SumField,
    coast_ramp,
    improved_noise,
)
from eranshahr.ocean.drift import DAY, DriftParams, MaskGrid, destination, drift

R = 6_371_000.0


def noise(sigma: float, length: float, time: float, coast: CoastRamp | None, seed: int,
          lat0: float = 27.5) -> CurlNoise:  # fmt: skip
    return CurlNoise.make(sigma, length, time, coast, np.random.default_rng(seed),
                          lat0=lat0, lon0=127.0, radius=R)  # fmt: skip


def test_analytic_derivatives() -> None:
    rng = np.random.default_rng(0)
    p = rng.permutation(256)
    x, y, z = (rng.uniform(0, 256, 5000) for _ in range(3))
    _n, nx, ny, nz = improved_noise(p, x, y, z)
    h = 1e-6
    for d, g in (((h, 0, 0), nx), ((0, h, 0), ny), ((0, 0, h), nz)):
        a = improved_noise(p, x + d[0], y + d[1], z + d[2])[0]
        b = improved_noise(p, x - d[0], y - d[1], z - d[2])[0]
        assert np.abs((a - b) / (2 * h) - g).max() < 1e-6


def test_noise_constants() -> None:
    # re-measure the constants fixed in the module (256 permutations x 40,000 points
    # there; here 32 x 20,000: the tolerances are ~3.5 standard errors, the time integral
    # varying most between permutations, sd 9 %)
    rng = np.random.default_rng(7)
    rs = np.linspace(0.0, 2.0, 21)
    v = []
    f = []
    t = []
    for _ in range(32):
        p = rng.permutation(256)
        x, y, z = (rng.uniform(0, 256, 20_000) for _ in range(3))
        _, nx, ny, _ = improved_noise(p, x, y, z)
        v.append([np.mean(nx**2), np.mean(ny**2)])
        f.append([np.mean(ny * improved_noise(p, x + r, y, z)[2]) for r in rs])
        t.append([np.mean(ny * improved_noise(p, x, y, z + r)[2]) for r in rs])
    var = np.mean(v, axis=0)
    assert np.sqrt(var) == pytest.approx([NOISE_SIGMA, NOISE_SIGMA], rel=0.02)
    assert np.trapezoid(np.mean(f, 0) / var[1], rs) == pytest.approx(NOISE_LENGTH, rel=0.03)
    assert np.trapezoid(np.mean(t, 0) / var[1], rs) == pytest.approx(NOISE_TIME, rel=0.06)


def test_field_hits_its_targets() -> None:
    # sigma_u, L (longitudinal integral length, metres) and T (integral time) of the
    # field itself, over 24 realizations, 24.5-30.5°N (the length scale is l cos(phi)/c0:
    # its mean over the band is l to 0.1 %)
    sig, ell, tl = 0.152, 33_400.0, 2.5 * DAY
    rng = np.random.default_rng(3)
    dk = np.linspace(0.0, 2.0 * ell / NOISE_LENGTH, 21)  # metres east
    dt = np.linspace(0.0, 2.0 * tl / NOISE_TIME, 21)
    u2, f, t = [], [], []
    for s in range(24):
        fld = noise(sig, ell, tl, None, 100 + s)
        lon = 127.0 + rng.uniform(-6, 6, 15_000)
        lat = 27.5 + rng.uniform(-3, 3, 15_000)
        u0, _ = fld(lon, lat, 0.0)
        u2.append(np.mean(u0**2))
        scale = R * np.cos(np.radians(27.5))
        f.append([np.mean(u0 * fld(lon + np.degrees(d / scale), lat, 0.0)[0]) for d in dk])
        t.append([np.mean(u0 * fld(lon, lat, s_)[0]) for s_ in dt])
    var = np.mean(u2)
    assert math.sqrt(var) == pytest.approx(sig, rel=0.03)
    assert np.trapezoid(np.mean(f, 0) / var, dk) == pytest.approx(ell, rel=0.06)
    assert np.trapezoid(np.mean(t, 0) / var, dt) == pytest.approx(tl, rel=0.08)


def island(n: int = 120, d: float = 0.02) -> tuple[np.ndarray, CoastRamp]:
    water = np.ones((n, n), dtype=bool)
    water[50:70, 40:75] = False  # an island
    water[20:24, 90:93] = False  # an islet
    return water, coast_ramp(water, 126.0, 26.5, d, 20_000.0, R)


def test_divergence_is_zero() -> None:
    _water, cr = island()
    fld = noise(0.3, 20_000.0, DAY, cr, 5)
    rng = np.random.default_rng(1)
    lon = rng.uniform(126.1, 128.3, 4000)
    lat = rng.uniform(26.6, 28.8, 4000)
    h = 1e-5  # degrees
    phi = np.radians(lat)
    ue = (fld(lon + h, lat, 0.0)[0] - fld(lon - h, lat, 0.0)[0]) / np.radians(2 * h)
    vc = (
        fld(lon, lat + h, 0.0)[1] * np.cos(np.radians(lat + h))
        - fld(lon, lat - h, 0.0)[1] * np.cos(np.radians(lat - h))
    ) / np.radians(2 * h)
    div = (ue + vc) / (R * np.cos(phi))
    scale = 0.3 / 20_000.0  # sigma_u / L
    # away from the ramp's grid lines (cell centres: its derivatives jump there)
    gx = (lon - 126.0) / 0.02 - 0.5
    gy = (lat - 26.5) / 0.02 - 0.5
    off = (np.abs(gx - np.round(gx)) > 0.01) & (np.abs(gy - np.round(gy)) > 0.01)
    assert off.sum() > 3500
    assert np.abs(div[off]).max() < 1e-6 * scale
    # across the grid lines too: the net flux out of small squares is 0
    n = 2000
    s = (np.arange(n) + 0.5) / n
    for _ in range(30):
        w0, s0 = rng.uniform(126.2, 128.1), rng.uniform(26.7, 28.6)
        a = 0.07  # degrees, several ramp cells
        flux = 0.0
        tot = 0.0

        for lo, la, sign, comp, dl in (
            (np.full(n, w0 + a), s0 + a * s, 1, 0, np.radians(a / n) * R),  # east side
            (np.full(n, w0), s0 + a * s, -1, 0, np.radians(a / n) * R),  # west side
            (w0 + a * s, np.full(n, s0 + a), 1, 1, None),  # north
            (w0 + a * s, np.full(n, s0), -1, 1, None),  # south
        ):
            uv = fld(lo, la, 0.0)[comp]
            ds = dl if dl is not None else np.radians(a / n) * R * np.cos(np.radians(la))
            flux += sign * float(np.sum(uv * ds))
            tot += float(np.sum(np.abs(uv) * ds))

        assert abs(flux) <= 1e-4 * tot  # quadrature error at the ramp kinks


def test_zero_velocity_on_land_and_its_boundary() -> None:
    water, cr = island()
    fld = noise(0.3, 20_000.0, DAY, cr, 6)
    d = 0.02
    rr, cc = np.nonzero(~water)
    rng = np.random.default_rng(2)
    # points inside land cells and on their edges
    s = rng.uniform(0, 1, rr.size)
    for lon, lat in (
        (126.0 + (cc + s) * d, 26.5 + (rr + rng.uniform(0, 1, rr.size)) * d),
        (126.0 + cc * d, 26.5 + (rr + s) * d),  # west edges
        (126.0 + (cc + 1) * d, 26.5 + (rr + s) * d),  # east edges
        (126.0 + (cc + s) * d, 26.5 + rr * d),  # south edges
        (126.0 + (cc + s) * d, 26.5 + (rr + 1) * d),  # north edges
    ):
        u, v = fld(lon, lat, 0.3 * DAY)
        assert np.all(u == 0.0)
        assert np.all(v == 0.0)
    # and the field is not zero in open water
    u, v = fld(np.array([126.3, 127.9]), np.array([28.6, 28.6]), 0.0)
    assert np.all(np.hypot(u, v) > 0)


def test_combined_with_face_flow_no_flux() -> None:
    # SumField adds the two; both are 0 on land, so the sum is too
    water, cr = island()
    fld = SumField(noise(0.3, 20_000.0, DAY, cr, 8), noise(0.1, 40_000.0, DAY, cr, 9))
    rr, cc = np.nonzero(~water)
    u, v = fld(126.0 + (cc + 0.5) * 0.02, 26.5 + (rr + 0.5) * 0.02, 0.0)
    assert np.all(u == 0.0)
    assert np.all(v == 0.0)


def uniform(u0: float, v0: float):  # type: ignore[no-untyped-def]
    def f(lon: np.ndarray, lat: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        return np.full(np.shape(lon), u0), np.full(np.shape(lon), v0)

    return f


def test_cloud_centre_moves_with_the_mean_flow() -> None:
    mask = MaskGrid(np.ones((2400, 3600), bool), 100.0, 0.0, 1 / 60, periodic=False)
    p = DriftParams(dt_s=3600.0, t_store_s=5 * DAY, radius_m=R)
    rng = np.random.default_rng(4)
    shifts = []
    for s in range(4):
        lon0 = rng.uniform(121.0, 127.0, 1500)
        lat0 = rng.uniform(17.0, 23.0, 1500)
        fld = SumField(uniform(0.5, 0.0), noise(0.152, 33_400.0, 2.5 * DAY, None, 20 + s, 20.0))
        r = drift(lon0, lat0, None, fld, mask, p)
        assert not r.landed.any()
        x = np.radians(r.lon - lon0) * R * np.cos(np.radians(lat0))
        y = np.radians(r.lat - lat0) * R
        shifts.append([x.mean(), y.mean()])
    sx, sy = np.mean(shifts, axis=0)
    assert sx == pytest.approx(0.5 * 5 * DAY, rel=0.05)
    assert abs(sy) < 0.05 * 0.5 * 5 * DAY


def dispersion_index(lon: np.ndarray, lat: np.ndarray, water: np.ndarray, d: float) -> float:
    """Variance / mean of the counts in 0.2° bins that are all water (1 for uniform)."""
    nb = 6
    w = water.reshape(nb, water.shape[0] // nb, nb, water.shape[1] // nb).all(axis=(1, 3))
    h, _, _ = np.histogram2d(lat, lon, bins=nb, range=[[26.5, 26.5 + nb * 0.2], [126.0, 127.2]])
    c = h[w]
    return float(c.var() / c.mean())


def midpoint(fld, lon: np.ndarray, lat: np.ndarray, dt: float, steps: int):  # type: ignore[no-untyped-def]
    """Explicit midpoint steps of ``fld`` (no land)."""
    lon, lat = lon.copy(), lat.copy()
    for k in range(steps):
        u, v = fld(lon, lat, k * dt)
        mx, my = destination(lon, lat, 0.5 * u * dt, 0.5 * v * dt, R)
        u, v = fld(mx, my, (k + 0.5) * dt)
        lon, lat = destination(lon, lat, u * dt, v * dt, R)
    return lon, lat


def test_no_accumulation_with_varying_amplitude() -> None:
    # a closed basin with an island: the ramp makes the amplitude vary in space. Curl noise
    # keeps a uniform cloud uniform; modulating the velocity instead (not divergence-free)
    # does not. Midpoint steps of 900 s (Euler steps spiral out of eddies and gather
    # particles at their edges: an integration error, docs §15)
    d = 0.02
    n = 60
    water = np.zeros((n, n), dtype=bool)
    water[3:-3, 3:-3] = True
    water[25:35, 25:35] = False
    cr = coast_ramp(water, 126.0, 26.5, d, 25_000.0, R)
    mask = MaskGrid(water, 126.0, 26.5, d, periodic=False)
    good = noise(0.5, 15_000.0, DAY, cr, 11)
    free = noise(0.5, 15_000.0, DAY, None, 11)

    def bad(lon: np.ndarray, lat: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        u, v = free(lon, lat, t)
        r = cr(lon, lat)[0]
        return r * u, r * v

    rng = np.random.default_rng(12)
    m = 12_000
    lon0 = rng.uniform(126.0, 127.2, 3 * m)
    lat0 = rng.uniform(26.5, 27.7, 3 * m)
    keep = mask(lon0, lat0)
    lon0, lat0 = lon0[keep][:m], lat0[keep][:m]
    start = dispersion_index(lon0, lat0, water, d)
    gl, ga = midpoint(good, lon0, lat0, 900.0, 4 * 96)
    bl, ba = midpoint(bad, lon0, lat0, 900.0, 4 * 96)
    assert mask(gl, ga).all()
    end_good = dispersion_index(gl, ga, water, d)
    end_bad = dispersion_index(bl, ba, water, d)
    assert end_good < 1.5 * max(start, 1.0)
    assert end_bad > 2.0 * end_good
