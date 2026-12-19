"""The tiled face flow (``TiledFaceField``, docs/p7-seafaring.md §16): tiles of one face
flow read as the whole, built lazily, least recently used dropped, fallback outside."""

from __future__ import annotations

import numpy as np

from eranshahr.ocean.drift import (
    DAY,
    DriftParams,
    FaceFlowField,
    MaskGrid,
    TiledFaceField,
    drift,
)
from eranshahr.ocean.voyage import FaceFlow, face_flow
from eranshahr.ocean.watergrid import SphericalGeometry

R = 6_371_000.0
D = 0.01  # fine cell (degrees)
N = 100  # fine cells per tile side: tiles of 1 degree
GEO = SphericalGeometry(120.0, 20.0, D, D, R)


def whole() -> tuple[FaceFlow, np.ndarray]:
    rng = np.random.default_rng(0)
    water = np.ones((3 * N, 4 * N), dtype=bool)
    water[120:170, 90:160] = False  # an island across tile edges
    u = np.where(water, 0.6 + rng.normal(0, 0.2, water.shape), 0.0)
    v = np.where(water, rng.normal(0, 0.3, water.shape), 0.0)
    return face_flow(u, v, water, GEO), water


def crop(flow: FaceFlow, ty: int, tx: int, skip_west: int = 0) -> FaceFlow | None:
    ny, nx = flow.shape
    if not (0 <= ty < ny // N and 0 <= tx < nx // N):
        return None
    r0, c0 = ty * N, tx * N + skip_west
    g = SphericalGeometry(GEO.west + c0 * D, GEO.south + r0 * D, D, D, R)
    return FaceFlow(
        g,
        flow.ux[r0 : r0 + N, c0 : tx * N + N + 1].copy(),
        flow.vy[r0 : r0 + N + 1, c0 : tx * N + N].copy(),
        flow.state[r0 : r0 + N, c0 : tx * N + N].copy(),
    )


def test_tiles_read_as_the_whole() -> None:
    flow, _ = whole()
    one = FaceFlowField(flow)
    tiled = TiledFaceField(lambda ty, tx: crop(flow, ty, tx), 1.0, west=120.0, south=20.0)
    rng = np.random.default_rng(1)
    lon = rng.uniform(120.0, 124.0, 20_000)
    lat = rng.uniform(20.0, 23.0, 20_000)
    # and points exactly on tile edges
    lon[:500] = 121.0
    lat[500:1000] = 22.0
    a = one(lon, lat, 0.0)
    b = tiled(lon, lat, 0.0)
    # equal up to rounding: a tile locates points from its own corner
    assert np.allclose(a[0], b[0], rtol=0, atol=1e-12)
    assert np.allclose(a[1], b[1], rtol=0, atol=1e-12)
    assert tiled.builds == 12


def test_least_recently_used_tiles_are_dropped() -> None:
    flow, _ = whole()
    calls: list[tuple[int, int]] = []

    def build(ty: int, tx: int) -> FaceFlow | None:
        calls.append((ty, tx))
        return crop(flow, ty, tx)

    tiled = TiledFaceField(build, 1.0, west=120.0, south=20.0, max_tiles=2)
    pts = {k: (np.array([120.5 + k]), np.array([20.5])) for k in range(3)}
    for k in (0, 1, 0, 2, 0, 1):
        tiled(*pts[k], 0.0)
    # 0, 1 built; 0 reused; 2 built (drops 1); 0 reused; 1 rebuilt (drops 2)
    assert calls == [(0, 0), (0, 1), (0, 2), (0, 1)]
    assert tiled.builds == 4


def test_fallback_outside_the_built_extent() -> None:
    flow, _ = whole()

    def fallback(lon: np.ndarray, lat: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        return np.full(lon.shape, 9.0), np.full(lon.shape, -9.0)

    # tile column 0 leaves out its first 10 fine columns (as a window at the grid edge)
    tiled = TiledFaceField(
        lambda ty, tx: crop(flow, ty, tx, skip_west=10 if tx == 0 else 0),
        1.0,
        west=120.0,
        south=20.0,
        fallback=fallback,
    )
    lon = np.array([120.05, 120.15, 121.5, 125.0])
    lat = np.array([20.5, 20.5, 20.5, 20.5])  # the last is in a tile without water
    u, v = tiled(lon, lat, 0.0)
    one_u, one_v = FaceFlowField(flow)(lon[1:3], lat[1:3], 0.0)
    assert u[0] == 9.0
    assert v[0] == -9.0
    assert np.allclose(u[1:3], one_u, rtol=0, atol=1e-12)
    assert np.allclose(v[1:3], one_v, rtol=0, atol=1e-12)
    assert u[3] == 0.0
    assert v[3] == 0.0


def test_drift_across_tiles_is_unchanged() -> None:
    flow, water = whole()
    mask = MaskGrid(water, 120.0, 20.0, D, periodic=False)
    p = DriftParams(dt_s=1800.0, t_store_s=2 * DAY, radius_m=R)
    rng = np.random.default_rng(3)
    lon0 = rng.uniform(120.1, 121.5, 300)
    lat0 = rng.uniform(20.1, 22.9, 300)
    keep = mask(lon0, lat0)
    lon0, lat0 = lon0[keep], lat0[keep]
    a = drift(lon0, lat0, None, FaceFlowField(flow), mask, p)
    tiled = TiledFaceField(lambda ty, tx: crop(flow, ty, tx), 1.0, west=120.0, south=20.0)
    b = drift(lon0, lat0, None, tiled, mask, p)
    assert np.allclose(a.lon, b.lon, rtol=0, atol=1e-9)
    assert np.allclose(a.lat, b.lat, rtol=0, atol=1e-9)
    assert np.array_equal(a.landed, b.landed)
    assert tiled.builds >= 4
