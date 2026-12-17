"""Era sea domains and the filled reference flow (``docs/ocean-currents.md`` §3 ②)."""

from __future__ import annotations

import numpy as np
import pytest

from eranshahr.data.grid import GridSpec
from eranshahr.ocean import (
    Boundary,
    CorrectionOperator,
    PlanarGeometry,
    SphericalGeometry,
    build_water_grid,
)
from eranshahr.ocean.domain import Surface, block_mean_sea, sea_domain
from eranshahr.ocean.fill import Q0Class, east_north_to_xyz, fill_reference, xyz_to_east_north

GRID = GridSpec(0.0, 0.0, 0.01, 0.01, 16, 8)
GEO = PlanarGeometry(1e3, 1e3)


def _strait(sill: float) -> np.ndarray:
    """An ocean (west, columns 0-3) and an inner sea (east, columns 12-15), 200 m deep,
    joined along row 3 by a 1-cell channel 80 m deep with one cell at ``sill``."""
    z = np.full((8, 16), 100.0)
    z[:, :4] = -200.0
    z[:, 12:] = -200.0
    z[3, 4:12] = -80.0
    z[3, 8] = sill
    return z


def test_sea_level_opens_and_closes_a_one_cell_channel() -> None:
    z = _strait(sill=-40.0)
    for level, inner in ((0.0, Surface.SEA), (-50.0, Surface.LAKE), (-300.0, None)):
        if inner is None:
            with pytest.raises(ValueError, match="seed"):
                sea_domain(GRID, z, level, (0.005, 0.005))
            continue
        d = sea_domain(GRID, z, level, (0.005, 0.005))
        assert d.surface[0, 15] == inner
        assert d.surface[0, 0] == Surface.SEA
        assert d.surface[0, 7] == Surface.LAND


def test_block_means_close_what_the_fine_grid_keeps_open() -> None:
    z = _strait(sill=-80.0)
    fine = sea_domain(GRID, z, 0.0, (0.005, 0.005))
    assert fine.surface[0, 15] == Surface.SEA
    coarse = block_mean_sea(GRID, z, 0.0, (0.005, 0.005), 4)
    # the channel's 4x4 blocks average to (12 * 100 - 4 * 80) / 16 > 0: land, so the
    # inner sea becomes a lake
    assert coarse.surface[0, 3] == Surface.LAKE
    # the water grid at the same factor keeps the opening
    g = build_water_grid(fine.sea, GEO, factor=4)
    assert g.connectivity_preserved()
    b = g.coarse_bodies()
    assert b[g.component[0, 0]] == b[g.component[0, 15]]


def test_isthmus_with_equal_end_openings_is_closed() -> None:
    z = _strait(sill=-80.0)
    z[3, 8] = 5.0  # a 1-cell isthmus: same openings at both channel ends
    d = sea_domain(GRID, z, 0.0, (0.005, 0.005))
    assert d.surface[0, 15] == Surface.LAKE
    assert d.surface[3, 9] == Surface.LAKE  # the channel's east part belongs to the lake


def test_connectivity_is_decided_before_cutting() -> None:
    z = np.full((8, 16), 100.0)
    z[:, :3] = -100.0  # ocean
    z[0, :] = -100.0  # a passage along the south edge
    z[3:6, 10:14] = -100.0  # a bay joined to the passage by column 12
    z[1:3, 12] = -100.0
    wide = sea_domain(GRID, z, 0.0, (0.005, 0.045))
    cut = wide.cut((0.09, 0.01, 0.16, 0.08))  # drops the passage row
    assert cut.surface[2, 1] == Surface.SEA  # still sea: decided on the wide area
    alone = sea_domain(cut.grid, z[1:, 9:], 0.0, (0.125, 0.045))
    assert alone.counts()["sea"] == int((z[1:, 9:] < 0).sum())  # the cut alone has no ocean


def test_dateline_wrap() -> None:
    grid = GridSpec(-180.0, -10.0, 10.0, 10.0, 36, 2)
    z = np.full((2, 36), 100.0)
    z[0, :] = -50.0
    z[0, 18] = 100.0  # land at 0..10 E: the ocean continues only across 180
    z[1, 0] = z[1, 35] = -50.0
    plain = sea_domain(grid, z, 0.0, (5.0 + 10, -5.0))
    wrap = sea_domain(grid, z, 0.0, (5.0 + 10, -5.0), periodic_x=True)
    assert plain.surface[0, 0] == Surface.LAKE
    assert wrap.surface[0, 0] == Surface.SEA
    assert wrap.surface[1, 0] == wrap.surface[1, 35] == Surface.SEA


def test_fill_classes_and_harmonic_values() -> None:
    water = np.zeros((3, 12), dtype=bool)
    water[1, :5] = True  # body A: a channel
    water[1, 7:] = True  # body B: no reference at all
    modern = water.copy()
    modern[1, 3] = False  # land now, sea in the era
    u = np.full(water.shape, np.nan)
    v = np.full(water.shape, np.nan)
    valid = np.zeros(water.shape, dtype=bool)
    u[1, 0], v[1, 0], valid[1, 0] = 1.0, 0.0, True
    u[1, 4], v[1, 4], valid[1, 4] = 3.0, 2.0, True
    g = build_water_grid(water, GEO)
    f = fill_reference(g, u, v, valid, modern)
    cls = f.cls[1]
    assert cls[0] == cls[4] == Q0Class.REFERENCE
    assert cls[1] == cls[2] == Q0Class.MISSING
    assert cls[3] == Q0Class.NEW_SEA
    assert np.all(cls[7:] == Q0Class.UNRESOLVED)
    assert np.all(f.cls[0] == Q0Class.LAND)
    # harmonic on a uniform channel = linear between the two known ends
    np.testing.assert_allclose(f.u[1, :5], [1.0, 1.5, 2.0, 2.5, 3.0])
    np.testing.assert_allclose(f.v[1, :5], [0.0, 0.5, 1.0, 1.5, 2.0])
    assert np.isnan(f.u[1, 7:]).all()  # nothing crossed the land
    shares = f.area_shares(np.full(3, 1e6))
    assert shares["unresolved"] == pytest.approx(5 / 10)
    # a valid value on today's land is not kept
    valid2 = valid.copy()
    u[1, 3], v[1, 3], valid2[1, 3] = 9.0, 9.0, True
    assert fill_reference(g, u, v, valid2, modern).u[1, 3] == pytest.approx(2.5)


def test_filled_reference_can_be_solved_after_dropping_unresolved() -> None:
    water = np.zeros((4, 12), dtype=bool)
    water[:, :5] = True
    water[:, 8:] = True  # unresolved body
    u = np.where(water, 0.2, np.nan)
    v = np.zeros(water.shape)
    valid = np.zeros(water.shape, dtype=bool)
    valid[:, :2] = True
    g = build_water_grid(water, GEO, factor=2)
    f = fill_reference(g, u, v, valid)
    g2 = build_water_grid(f.resolved_water, GEO, factor=2)
    c = CorrectionOperator(g2, 5e3).solve(np.nan_to_num(f.u), np.nan_to_num(f.v))
    assert c.relative_residual() < 1e-10


def test_tangent_vectors_round_trip_and_projection() -> None:
    rng = np.random.default_rng(1)
    lon, lat = rng.uniform(-180, 180, 50), rng.uniform(-89, 89, 50)
    u, v = rng.normal(size=50), rng.normal(size=50)
    w = east_north_to_xyz(u, v, lon, lat)
    pos = np.stack(
        [
            np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
            np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
            np.sin(np.radians(lat)),
        ],
        axis=-1,
    )
    np.testing.assert_allclose((w * pos).sum(axis=-1), 0.0, atol=1e-12)  # tangent
    u2, v2 = xyz_to_east_north(w + 5.0 * pos, lon, lat)  # a radial part is dropped
    np.testing.assert_allclose(u2, u, atol=1e-12)
    np.testing.assert_allclose(v2, v, atol=1e-12)


def test_spherical_fill_across_the_antimeridian() -> None:
    """An eastward 1 m/s band along the equator around the globe, missing across 180:
    the 3-D extension, projected back, stays eastward (no frame jump at 180)."""
    geo = SphericalGeometry(-180.0, -1.0, 1.0, 1.0)
    water = np.ones((2, 360), dtype=bool)
    u = np.ones(water.shape)
    v = np.zeros(water.shape)
    valid = np.ones(water.shape, dtype=bool)
    valid[:, :10] = False
    valid[:, -10:] = False
    g = build_water_grid(water, geo, boundary=Boundary(periodic_x=True))
    f = fill_reference(g, u, v, valid)
    gap = ~valid
    assert np.all(f.cls[gap] == Q0Class.MISSING)
    # the 3-D extension runs along the chord between the end vectors (10.5 degrees on
    # either side of the gap's middle), so |u| dips to about cos(10.5 degrees)
    assert f.u[gap].min() > np.cos(np.radians(11.0))
    assert f.u[gap].max() <= 1.0
    # the chord leaves the sphere inward; off the equator (rows at +-0.5 degrees) that
    # radial part shows as a tiny north component, opposite in the two rows
    assert np.abs(f.v[gap]).max() < 1e-4
    np.testing.assert_allclose(f.v[0], -f.v[1], atol=1e-15)


def test_component_gradient_follows_the_analytic_correction() -> None:
    ell, u0, m = 50e3, 0.3, 16
    dx = ell / m
    nx = 20 * m
    g = build_water_grid(
        np.ones((1, nx), dtype=bool), PlanarGeometry(dx, dx), boundary=Boundary(west="coast")
    )
    c = CorrectionOperator(g, ell).solve(np.full((1, nx), u0), np.zeros((1, nx)))
    gx, gy = c.component_gradient()
    x = (np.arange(nx) + 0.5) * dx
    assert np.abs(gx - (-u0 * np.exp(-x / ell))).max() < 0.01 * u0
    assert np.all(gy == 0.0)


def test_reference_filler_serves_every_month() -> None:
    from eranshahr.ocean.fill import ReferenceFiller

    rng = np.random.default_rng(5)
    water = rng.random((12, 12)) < 0.8
    valid = water & (rng.random((12, 12)) < 0.5)
    g = build_water_grid(water, GEO, factor=3)
    filler = ReferenceFiller(g, valid)
    for _month in range(3):
        u = np.where(valid, rng.normal(size=water.shape), np.nan)
        v = np.where(valid, rng.normal(size=water.shape), np.nan)
        a, b = filler.fill(u, v), fill_reference(g, u, v, valid)
        np.testing.assert_array_equal(a.u, b.u)
        np.testing.assert_array_equal(a.cls, b.cls)
