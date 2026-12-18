"""The drift tracker on synthetic flows (``eranshahr.ocean.drift``; docs/p7-seafaring.md §10)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eranshahr.ocean.drift import (
    DAY,
    DriftParams,
    GridField,
    MaskGrid,
    bearing,
    destination,
    drift,
    great_circle_m,
    paddle_share_of_step,
    zero_field,
)

R = 6_371_000.0
DEG = math.pi * R / 180.0  # metres per degree on the equator


def all_water(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    return np.ones(np.shape(lon), dtype=bool)


def uniform(u0: float, v0: float):  # type: ignore[no-untyped-def]
    def f(lon: np.ndarray, lat: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        return np.full(np.shape(lon), u0), np.full(np.shape(lon), v0)

    return f


def test_destination_and_bearing_round_trip() -> None:
    lon, lat = np.array([10.0, -170.0, 120.0]), np.array([0.0, 30.0, -45.0])
    de, dn = np.array([1e5, -2e5, 5e4]), np.array([0.0, 1e5, -3e4])
    lo2, la2 = destination(lon, lat, de, dn, R)
    d = great_circle_m(lon, lat, lo2, la2, R)
    assert np.allclose(d, np.hypot(de, dn), rtol=1e-9)
    e, n = bearing(lon, lat, lo2, la2)
    assert np.allclose(e * np.hypot(de, dn), de, atol=1e-3)
    assert np.allclose(n * np.hypot(de, dn), dn, atol=1e-3)


def test_uniform_flow_along_the_equator_is_exact() -> None:
    p = DriftParams(dt_s=3600.0, t_store_s=2 * DAY, radius_m=R)
    res = drift(np.zeros(3), np.zeros(3), None, uniform(0.5, 0.0), all_water, p)
    assert not res.landed.any()
    assert np.allclose(res.lon, 0.5 * 2 * DAY / DEG, rtol=1e-12)
    assert np.allclose(res.lat, 0.0, atol=1e-12)


def test_uniform_northward_flow() -> None:
    p = DriftParams(dt_s=1800.0, t_store_s=1 * DAY, radius_m=R)
    res = drift([30.0], [-10.0], None, uniform(0.0, 1.0), all_water, p)
    assert res.lat[0] == pytest.approx(-10.0 + DAY / DEG, rel=1e-10)
    assert res.lon[0] == pytest.approx(30.0, abs=1e-12)


def test_jet_moves_each_particle_at_its_own_speed() -> None:
    u0, width = 1.2, 50_000.0

    def jet(lon: np.ndarray, lat: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(lat) * DEG
        return u0 * np.exp(-((y / width) ** 2)), np.zeros(np.shape(lon))

    y0 = np.array([0.0, 25_000.0, 50_000.0, 100_000.0])
    lat0 = y0 / DEG
    p = DriftParams(dt_s=3600.0, t_store_s=3 * DAY, radius_m=R)
    res = drift(np.zeros(4), lat0, None, jet, all_water, p)
    # along a parallel the step is a great circle, so latitude drifts slightly; the
    # distance travelled is the jet speed times the time
    d = great_circle_m(0.0, lat0, res.lon, res.lat, R)
    want = u0 * np.exp(-((y0 / width) ** 2)) * 3 * DAY
    assert np.allclose(d, want, rtol=2e-3)
    assert np.all(np.abs(res.lat - lat0) < 0.02)


def test_diffusion_only_spread_matches_2kt() -> None:
    k_diff, t = 1000.0, 2 * DAY
    n_tasks, per = 40, 250
    rngs = [np.random.default_rng(1000 + g) for g in range(n_tasks)]
    group = np.repeat(np.arange(n_tasks), per)
    p = DriftParams(dt_s=3600.0, t_store_s=t, diffusivity=k_diff, radius_m=R)
    n = n_tasks * per
    res = drift(np.zeros(n), np.zeros(n), None, zero_field, all_water, p, rngs, group=group)
    x = res.lon * DEG
    y = res.lat * DEG
    var = 2 * k_diff * t
    # the sample variance of n normals has relative standard error sqrt(2 / n)
    tol = 4 * math.sqrt(2 / n)
    assert np.var(x) / var == pytest.approx(1.0, abs=tol)
    assert np.var(y) / var == pytest.approx(1.0, abs=tol)
    assert abs(np.mean(x)) < 4 * math.sqrt(var / n)


def test_results_do_not_depend_on_batching() -> None:
    p = DriftParams(dt_s=3600.0, t_store_s=DAY, diffusivity=500.0, radius_m=R)
    seeds = [7, 8, 9]
    lon0 = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    lat0 = np.zeros(6)
    together = drift(
        lon0, lat0, None, uniform(0.3, 0.1), all_water, p,
        [np.random.default_rng(s) for s in seeds], group=[0, 0, 1, 1, 2, 2],
    )  # fmt: skip
    alone = drift(
        lon0[2:4], lat0[2:4], None, uniform(0.3, 0.1), all_water, p,
        [np.random.default_rng(8)], group=[0, 0],
    )  # fmt: skip
    assert np.array_equal(together.lon[2:4], alone.lon)
    assert np.array_equal(together.lat[2:4], alone.lat)


def test_landfall_time_on_a_coast() -> None:
    # land east of 1 degree: a 0.5 m/s eastward flow lands after DEG / 0.5 s
    mask = MaskGrid(np.array([[True] * 200 + [False] * 100]), -1.0, -1.0, 0.01, periodic=False)

    def water(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        return mask(lon, np.zeros(np.shape(lat)) - 0.995)

    p = DriftParams(dt_s=600.0, t_store_s=5 * DAY, radius_m=R)
    res = drift([0.0], [0.0], None, uniform(0.5, 0.0), water, p)
    assert res.landed[0]
    want = DEG / 0.5
    assert abs(res.t_land[0] - want) <= p.dt_s / 2 + 1e-9
    lost = drift(
        [0.0], [0.0], None, uniform(-0.5, 0.0), water, DriftParams(t_store_s=DAY, radius_m=R)
    )
    assert not lost.landed[0]
    assert math.isinf(lost.t_land[0])


def test_start_on_land_lands_at_once() -> None:
    res = drift([0.0], [0.0], None, zero_field, lambda x, y: np.zeros(np.shape(x), bool),
                DriftParams())  # fmt: skip
    assert res.landed[0]
    assert res.t_land[0] == 0.0


def test_paddling_reaches_the_target_at_the_paddled_speed() -> None:
    # still water, target 100 km north; land beyond 99 km: arrival when 99 km paddled
    def water(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        return np.asarray(lat) * DEG < 99_000.0

    target = (np.array([0.0]), np.array([100_000.0 / DEG]))
    for share, speed in ((1.0, 0.5), (0.8, 0.25)):
        p = DriftParams(
            dt_s=600.0, t_store_s=10 * DAY, paddle_speed=speed, paddle_share=share, radius_m=R
        )
        res = drift([0.0], [0.0], target, zero_field, water, p)
        assert res.landed[0]
        # paddling time needed, then the wall-clock time with the rests of the cycle
        need = 99_000.0 / speed
        on = share * DAY
        k, r = divmod(need, on)
        want = k * DAY + r if r > 0 else k * DAY - (DAY - on)
        assert abs(res.t_land[0] - want) <= p.dt_s + 1e-6


def test_paddle_share_of_step_averages_to_d() -> None:
    dt, per = 3600.0, DAY
    shares = [paddle_share_of_step(k * dt, dt, 0.8, per) for k in range(24)]
    assert sum(shares) / 24 == pytest.approx(0.8)
    assert shares[0] == 1.0
    assert shares[-1] == 0.0
    assert shares[19] == pytest.approx(0.2)


def test_windage_adds_alpha_w() -> None:
    p = DriftParams(dt_s=3600.0, t_store_s=DAY, windage=0.04, radius_m=R)
    res = drift([0.0], [0.0], None, uniform(0.1, 0.0), all_water, p, wind=uniform(10.0, 0.0))
    assert res.lon[0] == pytest.approx((0.1 + 0.4) * DAY / DEG, rel=1e-12)


def test_gridfield_bilinear_and_missing_cells() -> None:
    u = np.array([[0.0, 1.0], [2.0, np.nan]])
    v = np.zeros((2, 2))
    f = GridField(u, v, 0.0, 0.0, 1.0, periodic=False)
    # at a cell centre: that cell's value
    uu, _ = f(np.array([0.5]), np.array([0.5]), 0.0)
    assert uu[0] == pytest.approx(0.0)
    # in the middle of the four centres: the mean of the three valid ones
    uu, _ = f(np.array([1.0]), np.array([1.0]), 0.0)
    assert uu[0] == pytest.approx(1.0)
    # periodic wrap in longitude
    g = GridField(np.array([[1.0, 3.0]]), np.zeros((1, 2)), 0.0, 0.0, 180.0)
    uu, _ = g(np.array([0.0]), np.array([90.0]), 0.0)
    assert uu[0] == pytest.approx(2.0)


def test_gridfield_times_piecewise_constant() -> None:
    u = np.stack([np.ones((1, 1)), 2 * np.ones((1, 1))])
    f = GridField(u, np.zeros_like(u), 0.0, 0.0, 1.0, times_s=(0.0, 100.0))
    assert f(np.array([0.5]), np.array([0.5]), 50.0)[0][0] == 1.0
    assert f(np.array([0.5]), np.array([0.5]), 100.0)[0][0] == 2.0


def test_params_validate() -> None:
    with pytest.raises(ValueError, match="positive"):
        DriftParams(dt_s=0.0)
    with pytest.raises(ValueError, match="paddle_share"):
        DriftParams(paddle_share=1.5)
    with pytest.raises(ValueError, match="target"):
        drift([0.0], [0.0], None, zero_field, all_water, DriftParams(paddle_speed=0.5))
    with pytest.raises(ValueError, match="generators"):
        drift([0.0], [0.0], None, zero_field, all_water, DriftParams(diffusivity=1.0))
    with pytest.raises(ValueError, match="wind"):
        drift([0.0], [0.0], None, zero_field, all_water, DriftParams(windage=0.02))
