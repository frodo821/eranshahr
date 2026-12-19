"""The random-flight (Ornstein-Uhlenbeck velocity) option of the drift tracker and the
crossing definitions of the drifter comparison (docs/p7-seafaring.md §12)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eranshahr.ocean.drift import DAY, DriftParams, OUStep, drift, zero_field
from eranshahr.ocean.drifter_check import (
    OFFSHORE_REGION,
    in_polygon,
    kuroshio_rows,
    offshore_of_core,
    offshore_of_edge,
    offshore_of_line,
)

R = 6_371_000.0
DEG = math.pi * R / 180.0


def all_water(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    return np.ones(np.shape(lon), dtype=bool)


def uniform(u0: float, v0: float):  # type: ignore[no-untyped-def]
    def f(lon: np.ndarray, lat: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        return np.full(np.shape(lon), u0), np.full(np.shape(lon), v0)

    return f


def taylor(t: float, k: float, t_l: float) -> float:
    """Taylor (1921): the single-particle displacement variance per axis."""
    s2 = k / t_l
    return 2 * s2 * t_l * (t - t_l * (1 - math.exp(-t / t_l)))


def cloud(k: float, t_l: float, t: float, dt: float, n_tasks: int = 40, per: int = 250,
          seed: int = 0) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    rngs = [np.random.default_rng(seed + g) for g in range(n_tasks)]
    group = np.repeat(np.arange(n_tasks), per)
    p = DriftParams(dt_s=dt, t_store_s=t, diffusivity=k, lagrangian_time_s=t_l, radius_m=R)
    n = n_tasks * per
    res = drift(np.zeros(n), np.zeros(n), None, zero_field, all_water, p, rngs, group=group)
    return res.lon * DEG, res.lat * DEG


# ---------------------------------------------------------------------- the exact step


def test_ou_step_moments() -> None:
    s2, t_l = 0.04, 2 * DAY
    for dt in (60.0, 3600.0, 10 * DAY):
        o = OUStep.make(dt, t_l, s2)
        mu = math.exp(-dt / t_l)
        assert o.mu == pytest.approx(mu, rel=1e-14)
        assert o.s_u**2 == pytest.approx(s2 * (1 - mu * mu), rel=1e-12)
        var_y = s2 * t_l**2 * (2 * dt / t_l - 3 + 4 * mu - mu * mu)
        assert o.k_n1**2 + o.k_n2**2 == pytest.approx(var_y, rel=1e-6)
        assert o.s_u * o.k_n1 == pytest.approx(s2 * t_l * (1 - mu) ** 2, rel=1e-12)
    # small steps: the integral's conditional variance is (2/3) σ² dt³ / T_L
    o = OUStep.make(1.0, t_l, s2)
    assert o.k_n1**2 + o.k_n2**2 == pytest.approx(2 / 3 * s2 / t_l, rel=1e-4)


def test_ou_step_is_stationary_with_exponential_memory() -> None:
    rng = np.random.default_rng(3)
    s2, t_l, dt = 0.04, DAY, 3600.0
    o = OUStep.make(dt, t_l, s2)
    n = 200_000
    u0 = math.sqrt(s2) * rng.standard_normal(n)
    u = u0.copy()
    for _ in range(24):
        u, _y = o.advance(u, rng.standard_normal(n), rng.standard_normal(n))
    assert np.var(u) == pytest.approx(s2, rel=4 * math.sqrt(2 / n))
    corr = float(np.mean(u * u0) / s2)
    assert corr == pytest.approx(math.exp(-1.0), abs=4 / math.sqrt(n))


# ---------------------------------------------------------------------- dispersion limits


@pytest.mark.parametrize("dt", [3600.0, 6 * 3600.0])
def test_dispersion_follows_taylor_at_all_times(dt: float) -> None:
    k, t_l = 1000.0, DAY
    n = 40 * 250
    tol = 4 * math.sqrt(2 / n)
    for t in (0.25 * DAY, 2 * DAY, 10 * DAY):
        x, y = cloud(k, t_l, t, dt, seed=int(t))
        want = taylor(t, k, t_l)
        assert np.var(x) / want == pytest.approx(1.0, abs=tol)
        assert np.var(y) / want == pytest.approx(1.0, abs=tol)


def test_ballistic_limit_for_short_times() -> None:
    # t << T_L: the displacement is u'(0) t, variance σ² t² (not 2 K t)
    k, t_l, t = 5000.0, 2.5 * DAY, 3600.0
    x, _y = cloud(k, t_l, t, 3600.0)
    s2 = k / t_l
    n = len(x)
    assert np.var(x) / (s2 * t * t) == pytest.approx(1.0, abs=4 * math.sqrt(2 / n) + 0.01)
    assert np.var(x) < 0.03 * 2 * k * t


def test_diffusive_limit_for_long_times() -> None:
    # t >> T_L: variance 2 K (t - T_L) -> 2 K t
    k, t_l, t = 1000.0, 0.1 * DAY, 20 * DAY
    x, y = cloud(k, t_l, t, 3600.0)
    n = len(x)
    want = 2 * k * t
    assert np.var(x) / want == pytest.approx(1.0, abs=4 * math.sqrt(2 / n) + t_l / t)
    assert np.var(y) / want == pytest.approx(1.0, abs=4 * math.sqrt(2 / n) + t_l / t)


def test_short_memory_matches_the_random_walk() -> None:
    # T_L << dt: the random flight's step variance is the walk's 2 K dt (minus 2 K T_L)
    k, t = 1000.0, 2 * DAY
    xf, _ = cloud(k, 1.0, t, 3600.0)
    walk = DriftParams(dt_s=3600.0, t_store_s=t, diffusivity=k, radius_m=R)
    rngs = [np.random.default_rng(g) for g in range(40)]
    group = np.repeat(np.arange(40), 250)
    res = drift(np.zeros(10_000), np.zeros(10_000), None, zero_field, all_water, walk, rngs,
                group=group)  # fmt: skip
    xw = res.lon * DEG
    tol = 8 * math.sqrt(2 / 10_000)
    assert np.var(xf) / np.var(xw) == pytest.approx(1.0, abs=tol)


def test_uniform_flow_is_carried_and_k_zero_is_deterministic() -> None:
    t = 2 * DAY
    p0 = DriftParams(dt_s=3600.0, t_store_s=t, radius_m=R)
    p1 = DriftParams(dt_s=3600.0, t_store_s=t, lagrangian_time_s=DAY, radius_m=R)
    a = drift(np.zeros(3), np.zeros(3), None, uniform(0.5, 0.0), all_water, p0)
    b = drift(np.zeros(3), np.zeros(3), None, uniform(0.5, 0.0), all_water, p1)
    assert np.array_equal(a.lon, b.lon)
    assert np.array_equal(a.lat, b.lat)
    # with noise the cloud's centre moves with the flow
    k = 1000.0
    p2 = DriftParams(dt_s=3600.0, t_store_s=t, diffusivity=k, lagrangian_time_s=DAY,
                     radius_m=R)  # fmt: skip
    n = 4000
    rngs = [np.random.default_rng(g) for g in range(16)]
    res = drift(np.zeros(n), np.zeros(n), None, uniform(0.5, 0.0), all_water, p2, rngs,
                group=np.repeat(np.arange(16), n // 16))  # fmt: skip
    mean_x = float(np.mean(res.lon * DEG))
    assert mean_x == pytest.approx(0.5 * t, abs=4 * math.sqrt(taylor(t, k, DAY) / n))


def test_random_flight_does_not_depend_on_batching() -> None:
    p = DriftParams(dt_s=3600.0, t_store_s=DAY, diffusivity=500.0, lagrangian_time_s=DAY,
                    radius_m=R)  # fmt: skip
    lon0 = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    lat0 = np.zeros(6)
    together = drift(
        lon0, lat0, None, uniform(0.3, 0.1), all_water, p,
        [np.random.default_rng(s) for s in (7, 8, 9)], group=[0, 0, 1, 1, 2, 2],
    )  # fmt: skip
    alone = drift(
        lon0[2:4], lat0[2:4], None, uniform(0.3, 0.1), all_water, p,
        [np.random.default_rng(8)], group=[0, 0],
    )  # fmt: skip
    assert np.array_equal(together.lon[2:4], alone.lon)
    assert np.array_equal(together.lat[2:4], alone.lat)


def test_flight_params_validate() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        DriftParams(lagrangian_time_s=-1.0)
    with pytest.raises(ValueError, match="positive"):
        OUStep.make(0.0, DAY, 0.01)


# ---------------------------------------------------------------------- crossing definitions


def test_in_polygon_square() -> None:
    sq = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    got = in_polygon([0.5, 1.5, -0.1, 0.5], [0.5, 0.5, 0.5, 1.2], sq)
    assert got.tolist() == [True, False, False, False]


def test_offshore_region_geography() -> None:
    pts = {
        "release off Hualien": (121.7, 23.9, False),
        "Kuroshio core east of Taiwan": (122.2, 23.5, False),
        "beyond 100 km east of Taiwan": (123.2, 23.0, True),
        "Yonaguni Depression": (122.7, 24.7, False),
        "Okinawa Trough": (126.0, 27.0, False),
        "Pacific south-east of Okinawa": (128.5, 25.5, True),
        "south of Miyako": (125.3, 24.3, True),
        "North Ryukyu (Tokara)": (129.8, 29.5, False),
        "south of Japan": (133.0, 32.0, False),
        "East China Sea shelf": (123.0, 28.0, False),
    }
    lon = np.array([v[0] for v in pts.values()])
    lat = np.array([v[1] for v in pts.values()])
    want = [v[2] for v in pts.values()]
    assert offshore_of_line(lon, lat).tolist() == want
    assert len(OFFSHORE_REGION) == 15


def test_kuroshio_rows_edge_and_core() -> None:
    d = 0.25
    u = np.full((720, 1440), np.nan)
    v = np.full((720, 1440), np.nan)
    r = int((24.0 + 90) / d)
    c = int((122.0 + 180) / d)  # cells 122.0-122.25, 122.25-122.5, 122.5-122.75
    v[r, c : c + 3] = [0.6, 0.9, 0.55]
    u[r, c : c + 3] = 0.0
    rows = kuroshio_rows(u, v, (119.0, 20.0, 135.0, 35.0), 0.5, d)
    assert rows.east_edge[r] == pytest.approx(122.75)
    assert rows.core[r] == pytest.approx(122.375)
    assert np.isnan(rows.east_edge[r + 1])
    assert np.isnan(rows.core[r + 1])
    lat = np.full(4, 24.1)
    lon = np.array([122.7, 123.0, 122.8, 122.9])
    assert offshore_of_edge(lon, lat, rows).tolist() == [False, True, False, False]
    # 50 km east of the core at 24.1°N is 0.4924° of longitude
    east_m = (lon - 122.375) * 111_195.0 * math.cos(math.radians(24.1))
    assert offshore_of_core(lon, lat, rows, 50_000.0).tolist() == (east_m >= 50_000).tolist()
    assert not offshore_of_core([123.0], [30.0], rows, 50_000.0)[0]
