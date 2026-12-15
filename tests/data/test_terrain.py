"""``subgrid_terrain`` (G2, ``docs/global.md`` §3.2) on a synthetic global ETOPO file
whose slopes are known: a ramp in latitude, 0.1 m/m north of the equator (above sea
level) and 0.01 m/m south of it (below sea level)."""

import math
from pathlib import Path

import numpy as np
import pytest

from eranshahr.data import DataPaths, GridProjector
from eranshahr.data.sources import Etopo2022, base
from eranshahr.data.synthetic import write_etopo_global
from eranshahr.data.terrain import (
    ABOVE_SEA,
    QUANTILES,
    elevation_quantile_name,
    land_slope_fraction_name,
    load_subgrid_terrain,
    slope_fraction_name,
    subgrid_terrain,
    subgrid_terrain_layers,
)
from eranshahr.mesh.sphere import icosphere
from eranshahr.space.sphere import R_Q, unit_to_lonlat

RES = 0.25
STEEP, GENTLE = 0.1, 0.01


def _height(lat: np.ndarray) -> np.ndarray:
    y = R_Q * np.radians(lat)
    return np.where(lat >= 0, STEEP * y, GENTLE * y)


def _write(paths: DataPaths) -> None:
    lat = 90.0 - RES * (np.arange(round(180 / RES)) + 0.5)
    z = np.repeat(_height(lat)[:, None], round(360 / RES), axis=1)
    write_etopo_global(paths, z)


def test_block_statistics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = DataPaths.under(tmp_path)
    with pytest.raises(FileNotFoundError, match="60s"):
        subgrid_terrain(paths, block=4)
    with pytest.raises(ValueError, match="60s"):
        subgrid_terrain(paths, block=4, source=Etopo2022())
    _write(paths)
    product = subgrid_terrain(paths, block=4)
    t = load_subgrid_terrain(product)
    assert (t.grid.nx, t.grid.ny) == (360, 180)
    assert t.grid.bounds == pytest.approx((-180, -90, 180, 90))
    lat = t.grid.south + t.grid.dlat * (np.arange(180) + 0.5)
    north, south = lat > 2, lat < -2
    # slope 0.1 in the north, 0.01 in the south
    assert np.all(t.flat[0][north] == 0.0)
    assert np.all(t.flat[0][south] == 1.0)
    assert np.all(t.flat[1] == 1.0)
    # the north is above sea level, the south below
    assert np.all(t.above_sea[north] == 1.0)
    assert np.all(t.above_sea[south] == 0.0)
    assert np.all(t.flat_land[0][north | south] == 0.0)
    assert np.all(t.flat_land[1][north] == 1.0)
    assert np.all(t.flat_land[1][south] == 0.0)
    # the quantiles of a linear ramp across the block
    edges = t.grid.south + t.grid.dlat * np.arange(181)
    lo, hi = _height(edges[:-1] + RES / 2), _height(edges[1:] - RES / 2)
    k = 140  # a northern block row
    np.testing.assert_allclose(t.elevation[2, k], (lo[k] + hi[k]) / 2, rtol=1e-6)
    assert np.all(t.elevation[0] <= t.elevation[2])
    assert np.all(t.elevation[2] <= t.elevation[4])
    # strips of any size give the same bytes
    monkeypatch.setattr(base, "STRIP_CELLS", 5 * 4 * 1440)
    other = DataPaths.under(tmp_path / "other")
    _write(other)
    again = subgrid_terrain(other, block=4)
    assert again.key == product.key
    assert again.path.read_bytes() == product.path.read_bytes()
    # served from the cache without the raw file
    for f in (tmp_path / "raw" / "etopo").iterdir():
        f.unlink()
    assert subgrid_terrain(paths, block=4).path == product.path


def test_windows_across_the_antimeridian_and_regional(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    _write(paths)
    across = load_subgrid_terrain(subgrid_terrain(paths, (170.0, 10.0, 190.0, 30.0), block=4))
    assert across.grid.bounds == pytest.approx((170, 10, 190, 30))
    assert np.all(across.flat[0] == 0.0)
    assert np.all(across.flat[1] == 1.0)
    regional = load_subgrid_terrain(subgrid_terrain(paths, (38.0, 25.0, 62.0, 40.0), block=4))
    assert regional.grid.bounds == pytest.approx((38, 25, 62, 40))
    np.testing.assert_array_equal(regional.flat[0], 0.0)


def test_layers_on_a_sphere_mesh(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    _write(paths)
    product = subgrid_terrain(paths, block=4)
    t = load_subgrid_terrain(product)
    mesh = icosphere(3)
    projector = GridProjector.build(mesh, None, t.grid, method="centres")  # type: ignore[arg-type]
    layers = {layer.name: layer for layer in subgrid_terrain_layers(product, projector)}
    assert set(layers) == {
        slope_fraction_name(0.05),
        slope_fraction_name(0.15),
        land_slope_fraction_name(0.05),
        land_slope_fraction_name(0.15),
        ABOVE_SEA,
        *(elevation_quantile_name(q) for q in QUANTILES),
    }
    assert slope_fraction_name(0.05) == "slope_fraction_below[0.05]"
    lat = unit_to_lonlat(mesh.nodes)[:, 1]
    far_north, far_south = lat > 15, lat < -15
    flat = layers["slope_fraction_below[0.05]"].field_at(0.0).values
    np.testing.assert_allclose(flat[far_north], 0.0, atol=1e-12)
    np.testing.assert_allclose(flat[far_south], 1.0, atol=1e-12)
    above = layers[ABOVE_SEA].field_at(0.0).values
    assert 0.0 < above[np.abs(lat) < 1e-9].min() < 1.0  # equatorial nodes straddle the coast
    q10, q50, q90 = (
        layers[elevation_quantile_name(q)].field_at(0.0).values for q in (0.1, 0.5, 0.9)
    )
    assert np.all(q10 <= q50)
    assert np.all(q50 <= q90)
    # a northern node: its median elevation is near the ramp's height at its latitude
    i = int(np.argmin(np.abs(lat - 45.0)))
    assert q50[i] == pytest.approx(float(_height(np.array([lat[i]]))[0]), rel=0.05)
    assert layers["elevation_quantile[0.5]"].unit == "m"
    assert layers[ABOVE_SEA].licences[0].spdx == "CC0-1.0"
    assert not math.isnan(q90.sum())


def test_land_below_sea_level_counts_as_land(tmp_path: Path) -> None:
    # G3: the south of the synthetic globe is below 0 m; inside the land polygons it is
    # land (a depression such as the Caspian lowland), outside it stays sea
    import shapely

    from eranshahr.data.sources import NaturalEarth
    from eranshahr.data.synthetic import write_naturalearth

    paths = DataPaths.under(tmp_path)
    _write(paths)
    boxes = [shapely.box(-30, -40, 30, -10), shapely.box(170, -30, 180, -10)]
    boxes.append(shapely.box(-180, -30, -170, -10))  # the same land across 180
    write_naturalearth(paths, coastline=[], land=boxes)
    land = NaturalEarth().extract(paths, "land", (-180.0, -90.0, 180.0, 90.0))
    plain = subgrid_terrain(paths, block=4)
    with_land = subgrid_terrain(paths, block=4, land=land)
    assert with_land.key != plain.key
    assert subgrid_terrain(paths, block=4).key == plain.key  # unchanged without land
    t = load_subgrid_terrain(with_land)
    lon = t.grid.west + t.grid.dlon * (np.arange(t.grid.nx) + 0.5)
    lat = t.grid.south + t.grid.dlat * (np.arange(t.grid.ny) + 0.5)
    glon, glat = np.meshgrid(lon, lat)
    inside = (np.abs(glon) < 29) & (glat > -39) & (glat < -11)
    outside = (np.abs(glon) > 31) & (np.abs(glon) < 169) & (glat < -2)
    assert np.all(t.above_sea[inside] == 1.0)
    assert np.all(t.flat_land[0][inside] == 1.0)  # gentle slope, now land
    assert np.all(t.above_sea[outside] == 0.0)
    np.testing.assert_array_equal(t.above_sea[glat > 2], 1.0)
    across = load_subgrid_terrain(
        subgrid_terrain(paths, (160.0, -40.0, 200.0, 0.0), block=4, land=land)
    )
    alon = across.grid.west + across.grid.dlon * (np.arange(across.grid.nx) + 0.5)
    alat = across.grid.south + across.grid.dlat * (np.arange(across.grid.ny) + 0.5)
    glon, glat = np.meshgrid(alon, alat)
    in_box = (glon > 171) & (glon < 189) & (glat > -29) & (glat < -11)
    assert np.all(across.above_sea[in_box] == 1.0)
    assert np.all(across.above_sea[(glon < 169) & (glat < -2)] == 0.0)


def test_land_fraction_raster(tmp_path: Path) -> None:
    import shapely

    from eranshahr.data.landmask import land_fraction_raster
    from eranshahr.data.sources.base import load_raster
    from eranshahr.data.synthetic import write_naturalearth

    paths = DataPaths.under(tmp_path)
    write_naturalearth(paths, coastline=[], land=[shapely.box(10.0, 0.0, 20.04, 10.0)])
    product = land_fraction_raster(paths, res_arcmin=6.0, block=5)  # 0.5 deg cells
    r = load_raster(product)
    assert (r.grid.nx, r.grid.ny) == (720, 360)
    lon = -180.0 + 0.5 * (np.arange(720) + 0.5)
    lat = -90.0 + 0.5 * (np.arange(360) + 0.5)
    row = r.values[0][np.searchsorted(lat, 5.0)]
    assert row[np.searchsorted(lon, 15.0)] == 1.0
    assert row[np.searchsorted(lon, 25.0)] == 0.0
    assert row[np.searchsorted(lon, 20.25)] == 0.0  # 0.04 deg: no fine-cell centre
    assert r.values[0].sum() * 0.25 == pytest.approx(10 * 10, rel=0.02)
    assert land_fraction_raster(paths, res_arcmin=6.0, block=5).path == product.path
