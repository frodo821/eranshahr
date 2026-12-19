"""Global curl noise (docs/p7-seafaring.md §16.5 items 1-3): the latitude bands keep the
statistics of §15 (sigma_u, L, T) at every latitude and the field divergence-free; no
seam at 180°; the tiled coast ramp equals the ramp of the whole mask; midpoint steps."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eranshahr.ocean.curlnoise import (
    NOISE_LENGTH,
    NOISE_TIME,
    BandedCurlNoise,
    TiledCoastRamp,
    band_centres,
    coast_ramp,
)
from eranshahr.ocean.drift import DAY, DriftParams, MaskGrid, destination, drift

R = 6_371_000.0
SIG, ELL, TL = 0.152, 33_400.0, 2.5 * DAY


def field(seed: int, coast=None) -> BandedCurlNoise:  # type: ignore[no-untyped-def]
    return BandedCurlNoise.make(SIG, ELL, TL, coast, np.random.default_rng(seed), radius=R)


def test_band_centres() -> None:
    c = band_centres(ELL / NOISE_LENGTH, R)
    assert c[0] == pytest.approx(-75.0)
    assert c[-1] == pytest.approx(75.0)
    assert np.all(np.diff(c) > 0)
    assert np.allclose(c, -c[::-1])
    # bands at least 5 lattice lengths wide
    n = np.radians(c[c >= 0])
    y = np.log(np.tan(np.pi / 4 + n / 2))
    width = R * np.cos(n[1:]) * np.diff(y)
    assert np.all(width[:-1] >= 5 * ELL / NOISE_LENGTH * 0.999)  # the last step meets the cap


@pytest.mark.parametrize("lat0", [0.0, 27.5, 45.0, 60.0, 70.0, 74.0])
def test_statistics_unchanged_at_every_latitude(lat0: float) -> None:
    # the targets of §15 (sigma_u, longitudinal integral length east and north,
    # integral time) with the same tolerances as tests/ocean/test_curl_noise.py
    rng = np.random.default_rng(int(lat0 * 10) + 1)
    dk = np.linspace(0.0, 2.0 * ELL / NOISE_LENGTH, 21)
    dt = np.linspace(0.0, 2.0 * TL / NOISE_TIME, 21)
    u2, v2, fe, fn = [], [], [], []
    for s in range(10):
        fld = field(200 + s)
        lon = rng.uniform(-180, 180, 8000)
        lat = lat0 + rng.uniform(-1.5, 1.5, 8000)
        u0, v0 = fld(lon, lat, 0.0)
        u2.append(np.mean(u0**2))
        v2.append(np.mean(v0**2))
        scale = R * np.cos(np.radians(lat))
        fe.append([np.mean(u0 * fld(lon + np.degrees(d / scale), lat, 0.0)[0]) for d in dk])
        fn.append([np.mean(v0 * fld(lon, lat + np.degrees(d / R), 0.0)[1]) for d in dk])
    # the integral time of one realization in a 3° band scatters by ~20 %: more of them
    tt = []
    for s in range(40):
        fld = field(300 + s)
        lon = rng.uniform(-180, 180, 2000)
        lat = lat0 + rng.uniform(-1.5, 1.5, 2000)
        u0 = fld(lon, lat, 0.0)[0]
        tt.append([np.mean(u0 * fld(lon, lat, x)[0]) for x in dt])
    vu, vv = np.mean(u2), np.mean(v2)
    assert math.sqrt(vu) == pytest.approx(SIG, rel=0.04)
    assert math.sqrt(vv) == pytest.approx(SIG, rel=0.04)
    assert np.trapezoid(np.mean(fe, 0) / vu, dk) == pytest.approx(ELL, rel=0.07)
    assert np.trapezoid(np.mean(fn, 0) / vv, dk) == pytest.approx(ELL, rel=0.07)
    tm = np.mean(tt, 0)
    assert np.trapezoid(tm / tm[0], dt) == pytest.approx(TL, rel=0.10)


def synthetic_world(d: float = 0.1) -> np.ndarray:
    ny, nx = round(180 / d), round(360 / d)
    water = np.ones((ny, nx), dtype=bool)
    water[: round(8 / d)] = False  # a southern continent
    lon = -180 + (np.arange(nx) + 0.5) * d
    lat = -90 + (np.arange(ny) + 0.5) * d
    lo, la = np.meshgrid(lon, lat)
    for cx, cy, rad in ((179.6, -17.0, 0.6), (-179.7, 5.0, 0.4), (125.0, 25.0, 0.9),
                        (130.02, 30.0, 0.5), (10.0, 60.0, 1.5)):  # fmt: skip
        dlon = (lo - cx + 180) % 360 - 180
        water &= np.hypot(dlon * np.cos(np.radians(la)), la - cy) > rad
    return water


def test_tiled_ramp_equals_the_whole_mask() -> None:
    d = 0.25
    water = synthetic_world(d)
    whole = coast_ramp(water, -180.0, -90.0, d, 33_400.0, R, edge=False)
    tiled = TiledCoastRamp(water, d, 33_400.0, R)
    rng = np.random.default_rng(5)
    lon = rng.uniform(-179.8, 179.8, 6000)  # the whole grid's reading stops at its edges
    lat = rng.uniform(-80, 80, 6000)
    # points near islands, tile edges and 180°
    lon[:1000] = 179.6 + rng.uniform(-1, 0.25, 1000)
    lat[:1000] = -17.0 + rng.uniform(-1, 1, 1000)
    lon[1000:2000] = 130.0 + rng.uniform(-0.8, 0.8, 1000)
    lat[1000:2000] = 30.0 + rng.uniform(-0.8, 0.8, 1000)
    a = whole(lon, lat)
    b = tiled(lon, lat)
    for x, y in zip(a, b, strict=True):
        assert np.allclose(x, y, rtol=1e-12, atol=1e-12)  # origin rounding only
    assert (a[0] < 1).sum() > 500  # the ramp is exercised


def test_divergence_zero_with_bands_ramp_and_dateline() -> None:
    water = synthetic_world()
    fld = field(7, TiledCoastRamp(water, 0.1, 33_400.0, R))
    rng = np.random.default_rng(8)
    lon = np.concatenate([rng.uniform(-180, 180, 3000), rng.uniform(179.0, 181.0, 1000)])
    lat = np.concatenate([rng.uniform(-74, 80, 3000), rng.uniform(-18.5, -15.5, 1000)])
    # avoid the ramp's grid lines (its derivatives jump there)
    g = (lon + 180) / 0.1 - 0.5
    gy = (lat + 90) / 0.1 - 0.5
    keep = (np.abs(g - np.round(g)) > 0.02) & (np.abs(gy - np.round(gy)) > 0.02)
    lon, lat = lon[keep], lat[keep]
    h = 1e-5
    ue = (fld(lon + h, lat, 0.0)[0] - fld(lon - h, lat, 0.0)[0]) / np.radians(2 * h)
    vc = (
        fld(lon, lat + h, 0.0)[1] * np.cos(np.radians(lat + h))
        - fld(lon, lat - h, 0.0)[1] * np.cos(np.radians(lat - h))
    ) / np.radians(2 * h)
    div = (ue + vc) / (R * np.cos(np.radians(lat)))
    assert np.abs(div).max() < 1e-6 * SIG / ELL


def test_no_seam_at_180() -> None:
    fld = field(9)
    lat = np.linspace(-70, 70, 200)
    e = 1e-9
    a = fld(np.full(200, 180.0 - e), lat, 3600.0)
    b = fld(np.full(200, -180.0 + e), lat, 3600.0)
    c = fld(np.full(200, 180.0), lat, 3600.0)
    d = fld(np.full(200, -180.0), lat, 3600.0)
    assert np.allclose(a[0], b[0], rtol=0, atol=1e-8)
    assert np.allclose(a[1], b[1], rtol=0, atol=1e-8)
    assert np.array_equal(c[0], d[0])


def test_zero_on_land() -> None:
    water = synthetic_world()
    fld = field(10, TiledCoastRamp(water, 0.1, 33_400.0, R))
    rr, cc = np.nonzero(~water[100:1600])
    pick = np.random.default_rng(1).choice(rr.size, min(3000, rr.size), replace=False)
    lon = -180 + (cc[pick] + 0.5) * 0.1
    lat = -90 + (rr[pick] + 100 + 0.5) * 0.1
    u, v = fld(lon, lat, 0.0)
    assert np.all(u == 0.0)
    assert np.all(v == 0.0)


def test_ensemble_realizations_are_independent_with_the_same_statistics() -> None:
    # §17: one realization per particle of a task, differing by lattice offsets
    ens = BandedCurlNoise.make(SIG, ELL, TL, None, np.random.default_rng(12), radius=R,
                               realizations=100)  # fmt: skip
    rng = np.random.default_rng(13)
    n = 40_000
    lon = rng.uniform(-180, 180, n)
    lat = rng.uniform(-60, 60, n)
    r = rng.integers(0, 100, n)
    u, v = ens.ensemble(lon, lat, 0.0, r)
    assert math.sqrt(np.mean(u**2)) == pytest.approx(SIG, rel=0.04)
    assert math.sqrt(np.mean(v**2)) == pytest.approx(SIG, rel=0.04)
    # the same points in two realizations are uncorrelated
    u2, _ = ens.ensemble(lon, lat, 0.0, (r + 1) % 100)
    assert abs(np.mean(u * u2)) / np.mean(u**2) < 0.03
    # one realization is a field like any other: continuous, no seam at 180°
    a = ens.ensemble(np.full(50, 180.0 - 1e-9), np.linspace(-60, 60, 50), 0.0, np.full(50, 7))
    b = ens.ensemble(np.full(50, -180.0 + 1e-9), np.linspace(-60, 60, 50), 0.0, np.full(50, 7))
    assert np.allclose(a[0], b[0], rtol=0, atol=1e-8)
    with pytest.raises(ValueError, match="ensemble"):
        ens(lon, lat, 0.0)


def test_midpoint_steps() -> None:
    fld = field(11)
    mask = MaskGrid(np.ones((180, 360), bool), -180.0, -90.0, 1.0)
    p = DriftParams(dt_s=3600.0, t_store_s=DAY, radius_m=R, midpoint=True)
    rng = np.random.default_rng(2)
    lon0, lat0 = rng.uniform(100, 140, 200), rng.uniform(0, 40, 200)
    r = drift(lon0, lat0, None, fld, mask, p)
    lon, lat = lon0.copy(), lat0.copy()
    for k in range(24):
        u, v = fld(lon, lat, k * 3600.0)
        mx, my = destination(lon, lat, 0.5 * u * 3600.0, 0.5 * v * 3600.0, R)
        u, v = fld(mx, my, (k + 0.5) * 3600.0)
        lon, lat = destination(lon, lat, u * 3600.0, v * 3600.0, R)
    assert np.allclose(r.lon, lon, rtol=0, atol=1e-12)
    assert np.allclose(r.lat, lat, rtol=0, atol=1e-12)
    # Euler is unchanged when midpoint is off (the default)
    e = drift(lon0, lat0, None, fld, mask, DriftParams(dt_s=3600.0, t_store_s=DAY, radius_m=R))
    assert not np.allclose(e.lon, r.lon, rtol=0, atol=1e-9)
