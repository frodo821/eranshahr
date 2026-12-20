"""The drift tracker reading the fine face flow (``FaceFlowField``, docs/p7-seafaring.md
§14): zero normal flow on a coast face, a uniform flow reproduced, the voyage flow."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eranshahr.ocean.correction import correction_from_phi
from eranshahr.ocean.drift import DAY, DriftParams, FaceFlowField, MaskGrid, drift
from eranshahr.ocean.voyage import face_flow
from eranshahr.ocean.watergrid import SphericalGeometry, build_water_grid

R = 6_371_000.0
D = 0.01  # cell size (degrees)
GEO = SphericalGeometry(0.0, -0.05, D, D, R)


def uniform(u0: float, v0: float):  # type: ignore[no-untyped-def]
    def f(lon: np.ndarray, lat: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        return np.full(np.shape(lon), u0), np.full(np.shape(lon), v0)

    return f


def coast_flow(u0: float = 0.5):  # type: ignore[no-untyped-def]
    """10 x 40 cells, land in the last 10 columns, a uniform eastward reference, corrected
    (phi 0): the coast face at lon 0.30 has zero normal flow."""
    water = np.ones((10, 40), dtype=bool)
    water[:, 30:] = False
    u = np.where(water, u0, 0.0)
    v = np.zeros_like(u)
    grid = build_water_grid(water, GEO, factor=10)
    corr = correction_from_phi(grid, 200_000.0, np.zeros(grid.n), u, v)
    return face_flow(u, v, water, GEO, correction=corr), water


def test_zero_normal_flow_on_a_coast_face() -> None:
    flow, _ = coast_flow()
    f = FaceFlowField(flow)
    assert np.all(flow.ux[:, 30] == 0.0)
    lat = np.zeros(5)
    for eps in (1e-3, 1e-6, 1e-9):
        u, _v = f(np.full(5, 0.30 - eps * D), lat, 0.0)
        assert np.all(np.abs(u) <= 1.01 * eps * np.nanmax(np.abs(flow.ux)))
    u_land, v_land = f(np.array([0.35]), np.array([0.0]), 0.0)
    assert u_land[0] == 0.0
    assert v_land[0] == 0.0


def test_no_landfall_through_a_zero_flux_coast() -> None:
    # the same eastward flow lands with cell values, never with the face flow (the
    # normal velocity falls linearly to zero inside the last cell)
    flow, water = coast_flow()
    mask = MaskGrid(water, 0.0, -0.05, D, periodic=False)
    p = DriftParams(dt_s=600.0, t_store_s=2 * DAY, radius_m=R)
    lon0, lat0 = np.array([0.05, 0.15]), np.array([0.0, 0.0])
    walk = drift(lon0, lat0, None, uniform(0.5, 0.0), mask, p)
    face = drift(lon0, lat0, None, FaceFlowField(flow), mask, p)
    assert walk.landed.all()
    assert not face.landed.any()
    assert np.all((face.lon > 0.29) & (face.lon < 0.30))


def test_uniform_flow_is_reproduced() -> None:
    water = np.ones((10, 40), dtype=bool)
    u = np.full(water.shape, 0.4)
    v = np.full(water.shape, -0.2)
    flow = face_flow(u, v, water, GEO)
    f = FaceFlowField(flow)
    rng = np.random.default_rng(1)
    lon = rng.uniform(0.001, 0.399, 200)
    lat = rng.uniform(-0.049, 0.049, 200)
    fu, fv = f(lon, lat, 0.0)
    assert np.allclose(fu, 0.4, atol=1e-15)
    assert np.allclose(fv, -0.2, atol=1e-15)
    mask = MaskGrid(water, 0.0, -0.05, D, periodic=False)
    p = DriftParams(dt_s=600.0, t_store_s=0.2 * DAY, radius_m=R)
    a = drift([0.05], [0.0], None, f, mask, p)
    b = drift([0.05], [0.0], None, uniform(0.4, -0.2), mask, p)
    assert a.lon[0] == pytest.approx(b.lon[0], abs=1e-12)
    assert a.lat[0] == pytest.approx(b.lat[0], abs=1e-12)


def test_matches_the_voyage_flow_at_sample_points() -> None:
    # a non-uniform face flow: FaceFlowField is the Raviart-Thomas flow the voyages use
    # (east component linear between the west and east faces, north between south/north)
    rng = np.random.default_rng(2)
    water = np.ones((10, 40), dtype=bool)
    water[3:5, 10:14] = False
    u = rng.normal(0.0, 0.5, water.shape)
    v = rng.normal(0.0, 0.5, water.shape)
    flow = face_flow(np.where(water, u, 0.0), np.where(water, v, 0.0), water, GEO)
    f = FaceFlowField(flow)
    lon = rng.uniform(0.0005, 0.3995, 500)
    lat = rng.uniform(-0.0495, 0.0495, 500)
    fu, fv = f(lon, lat, 0.0)
    vu, vv, st = flow.velocity(lon, lat)
    wet = st == 1
    assert np.array_equal(fu[wet], vu[wet])
    assert np.array_equal(fv[wet], vv[wet])
    assert np.all(fu[~wet] == 0.0)
    # by hand: the RT0 formula
    fx = (lon - GEO.west) / D
    fy = (lat - GEO.south) / D
    c, r = np.floor(fx).astype(int), np.floor(fy).astype(int)
    s, t = fx - c, fy - r
    hu = flow.ux[r, c] * (1 - s) + flow.ux[r, c + 1] * s
    hv = flow.vy[r, c] * (1 - t) + flow.vy[r + 1, c] * t
    assert np.allclose(fu[wet], hu[wet], rtol=0, atol=1e-14)
    assert np.allclose(fv[wet], hv[wet], rtol=0, atol=1e-14)
    assert math.isfinite(float(np.sum(fu)))
