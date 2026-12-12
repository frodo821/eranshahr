"""The built-in raster and point sources on synthetic files: time and tile mapping, unit
conversion, cropping, caching."""

from pathlib import Path

import numpy as np
import pytest

from eranshahr.data import DataPaths
from eranshahr.data.cache import verify_product
from eranshahr.data.grid import cell_areas
from eranshahr.data.source import ManualDownloadRequired
from eranshahr.data.sources import (
    ChelsaTrace21k,
    Etopo2022,
    Grwl,
    Hyde35,
    chelsa,
    etopo,
    grwl,
    hyde,
)
from eranshahr.data.sources.base import decode_times, load_raster, load_vector
from eranshahr.data.sources.hyde import hyde_year
from eranshahr.data.synthetic import write_chelsa, write_etopo_tile, write_grwl, write_hyde

BBOX = (44.0, 30.0, 46.0, 32.0)


# ------------------------------------------------------------------ CHELSA-TraCE21k


def test_chelsa_time_ids() -> None:
    assert chelsa.time_id(0) == 1
    assert chelsa.time_id(99.9) == 1
    assert chelsa.time_id(200) == 3
    assert chelsa.time_id(300) == 4
    assert chelsa.time_id(799) == 8
    assert chelsa.time_id(-1) == 0
    assert chelsa.time_id(-100) == 0
    assert chelsa.time_id(-101) == -1
    assert chelsa.time_id_span(3) == (200, 299)
    assert chelsa.time_id_span(0) == (-100, -1)
    assert chelsa.time_id_span(20) == (1900, 1990)
    assert chelsa.snapshot_year(3) == 250.0
    assert chelsa.snapshot_year(8) == 750.0
    assert chelsa.snapshot_year(20) == 1945.0
    assert chelsa.time_ids([200, 700]) == (3, 4, 5, 6, 7, 8)
    with pytest.raises(ValueError, match="outside"):
        chelsa.time_id(2100)
    files = ChelsaTrace21k().remote_files("bio12", [200, 700])
    assert [f.filename for f in files][:2] == [
        "CHELSA_TraCE21k_bio12_3_V1.0.tif",
        "CHELSA_TraCE21k_bio12_4_V1.0.tif",
    ]
    assert files[0].url.endswith("/chelsa_trace/bio/CHELSA_TraCE21k_bio12_3_V1.0.tif")


def _chelsa_files(paths: DataPaths) -> None:
    lon = 43.0 + 0.05 * (np.arange(100) + 0.5)
    lat = 33.0 - 0.05 * (np.arange(80) + 0.5)  # north-up rows
    glon, glat = np.meshgrid(lon, lat)
    for n in (3, 4, 5):
        write_chelsa(paths, "bio01", n, glat + n, west=43.0, north=33.0, res=0.05)
        write_chelsa(paths, "bio12", n, 100 * n + glon, west=43.0, north=33.0, res=0.05)


def test_chelsa_extract_crops_dates_and_caches(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    src = ChelsaTrace21k()
    with pytest.raises(FileNotFoundError, match="fetch"):
        src.extract(paths, "bio01", BBOX, [200, 400])
    _chelsa_files(paths)
    product = src.extract(paths, "bio01", BBOX, [200, 400], aggregate=2)
    raster = load_raster(product)
    assert raster.times == (250.0, 350.0, 450.0)
    assert raster.units == "degC"
    assert raster.grid.dlon == pytest.approx(0.1)
    assert raster.grid.bounds == pytest.approx((44.0, 30.0, 46.0, 32.0))
    # bio01 = lat + timeID: the aggregated cell (j=0) is centred at 30.05N
    assert raster.values[0, 0, 0] == pytest.approx(30.05 + 3, abs=1e-5)
    assert raster.values[2, -1, 0] == pytest.approx(31.95 + 5, abs=1e-5)
    assert product.meta["attrs"]["time_ids"] == [3, 4, 5]
    assert "CHELSA-TraCE21k" in product.provenance
    assert product.licence.spdx == "CC-BY-SA-4.0"
    assert verify_product(product)
    # same inputs: same key and bytes; a new request reads the cache (raw files gone)
    again = src.extract(paths, "bio01", BBOX, [200, 400], aggregate=2)
    assert again.key == product.key
    assert again.path == product.path
    first = product.path.read_bytes()
    for f in (tmp_path / "raw" / "chelsa").iterdir():
        f.unlink()
    assert src.extract(paths, "bio01", BBOX, [200, 400], aggregate=2).path.read_bytes() == first
    other = DataPaths.under(tmp_path / "other")
    _chelsa_files(other)
    assert src.extract(other, "bio01", BBOX, [200, 400], aggregate=2).path.read_bytes() == first


# ------------------------------------------------------------------ ETOPO 2022


def test_etopo_tiles() -> None:
    assert etopo.tiles_for((38, 25, 62, 40)) == (
        "N45E030",
        "N45E045",
        "N45E060",
        "N30E030",
        "N30E045",
        "N30E060",
    )
    assert etopo.tiles_for((44, 31, 46, 44)) == ("N45E030", "N45E045")
    assert etopo.tiles_for((-10, -20, -5, -16)) == ("S15W015",)
    assert etopo.tile_name(30, 45) == "N45E030"


def test_etopo_mosaic_across_tiles(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    src = Etopo2022()
    res = 15.0 / 180  # 5' synthetic tiles
    for tile in etopo.tiles_for(BBOX):
        lat_n = int(tile[1:3])
        lon_w = int(tile[4:7])
        lon = lon_w + res * (np.arange(180) + 0.5)
        lat = lat_n - res * (np.arange(180) + 0.5)
        glon, glat = np.meshgrid(lon, lat)
        values = 1000 * glon + glat
        values[0, 0] = -99999.0  # nodata
        write_etopo_tile(paths, tile, values)
    with pytest.raises(ValueError, match="bbox"):
        src.fetch(paths)
    product = src.extract(paths, "elevation", BBOX, aggregate=2)
    r = load_raster(product)
    assert r.times is None
    assert r.units == "m"
    assert r.grid.bounds == pytest.approx(BBOX)
    lon_c = r.grid.west + r.grid.dlon * (np.arange(r.grid.nx) + 0.5)
    lat_c = r.grid.south + r.grid.dlat * (np.arange(r.grid.ny) + 0.5)
    expected = 1000 * lon_c[None, :] + lat_c[:, None]
    np.testing.assert_allclose(r.values[0], expected, rtol=1e-6)  # continuous across tiles
    assert product.meta["attrs"]["tiles"] == [
        f"ETOPO_2022_v1_15s_{t}_surface.tif" for t in etopo.tiles_for(BBOX)
    ]


# ------------------------------------------------------------------ HYDE 3.5


def test_time_units() -> None:
    assert decode_times([200, 300], "years since 0000-01-01 00:00:00") == [200.0, 300.0]
    assert decode_times([-1000, 0], "years") == [-1000.0, 0.0]
    assert decode_times([365.2425], "days since 1700-01-01") == [1701.0]


def test_hyde_time_axis_decodes_without_calendar_drift() -> None:
    # HYDE 3.5 files: label Y stored as (Y - 1) * 365 days since 1-5-1, calendar 365_day.
    labels = [-10000, -1000, 0, 100, 300, 700, 1700, 2023]
    raw = [(y - 1) * 365 for y in labels]
    decoded = decode_times(raw, "days since 1-5-1 00:00:00", "365_day")
    assert [hyde_year(t) for t in decoded] == [
        -9999.0,
        -999.0,
        0.0,
        100.0,
        300.0,
        700.0,
        1700.0,
        2023.0,
    ]
    assert decode_times([365.0], "days since 1-1-1", "noleap") == [2.0]
    with pytest.raises(ValueError, match="unsupported"):
        decode_times([1], "fortnights since 1-1-1")
    assert hyde.select_times([-1000, 0, 100, 200, 300, 400], [150, 250]) == (2, 3, 4)
    assert hyde.select_times([0, 100, 200], [100, 100]) == (1,)
    with pytest.raises(ValueError, match="outside"):
        hyde.select_times([0, 100], [50, 150])


def _hyde_grid() -> tuple[np.ndarray, np.ndarray]:
    res = 1 / 12
    lon = 43.0 + res * (np.arange(48) + 0.5)
    lat = 33.0 - res * (np.arange(36) + 0.5)
    return np.meshgrid(lon, lat)


def test_hyde_population_is_converted_to_persons_per_m2(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    glon, _glat = _hyde_grid()
    years = [0, 100, 200, 300, 400]
    base = np.stack([(10 + y / 100) * (glon - 42) for y in years])  # inhabitants/km2
    base[:, 0, 0] = np.nan  # sea
    write_hyde(
        paths,
        "base",
        "population_density",
        years,
        base,
        west=43.0,
        north=33.0,
        res=1 / 12,
        units="inhabitants/km2",
    )
    product = Hyde35("base").extract(paths, "population_density", BBOX, [200, 300])
    r = load_raster(product)
    assert r.times == (200.0, 300.0)
    assert r.units == "m-2"
    assert r.grid.bounds == pytest.approx(BBOX)
    lon_c = r.grid.west + r.grid.dlon * (np.arange(r.grid.nx) + 0.5)
    np.testing.assert_allclose(r.values[1, 5, :], 13 * (lon_c - 42) * 1e-6, rtol=1e-5)
    assert product.meta["attrs"]["file_units"] == "inhabitants/km2"
    assert "HYDE 3.5 base" in product.provenance
    assert product.licence.spdx == "CC-BY-4.0"


def test_hyde_areas_become_fractions_and_bad_units_are_refused(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    glon, _glat = _hyde_grid()
    res = 1 / 12
    lat_rows = 33.0 - res * np.arange(1, 37)  # southern edge of each north-up row
    areas = np.array([cell_areas(s, res, 1, res)[0] / 1e6 for s in lat_rows])
    crop = np.stack([0.25 * areas[:, None] * np.ones_like(glon)] * 2)  # a quarter of each cell
    write_hyde(
        paths, "base", "cropland", [200, 300], crop, west=43.0, north=33.0, res=res, units="km2"
    )
    r = load_raster(Hyde35().extract(paths, "cropland", BBOX, [200, 300]))
    assert r.units == "1"
    np.testing.assert_allclose(r.values, 0.25, rtol=1e-5)
    write_hyde(
        paths,
        "base",
        "total_irrigated",
        [200, 300],
        crop,
        west=43.0,
        north=33.0,
        res=res,
        units="furlongs",
    )
    with pytest.raises(ValueError, match="unsupported units"):
        Hyde35().extract(paths, "total_irrigated", BBOX, [200, 300])


def test_hyde_variants() -> None:
    assert Hyde35("upper").required_files(DataPaths("r", "c"), "population_density")[0] == (
        Path("r/hyde35/upper/population_density.nc")
    )
    with pytest.raises(ValueError, match="variant"):
        Hyde35("middle")
    assert set(Hyde35().variants()) == {"base", "lower", "upper"}


# ------------------------------------------------------------------ GRWL


def test_grwl_tiles() -> None:
    assert grwl.tile_bounds("NH38") == (42.0, 28.0, 48.0, 32.0)
    assert grwl.tile_bounds("SA01") == (-180.0, -4.0, -174.0, 0.0)
    assert "NH38" in grwl.tiles_for((38, 25, 62, 40))
    assert grwl.tiles_for((43, 29, 47, 31.5)) == ("NH38",)
    assert grwl.tiles_for((44, 31, 50, 33)) == ("NH38", "NH39", "NI38", "NI39")
    assert len(grwl.tiles_for((38, 25, 62, 40))) == 20


def test_grwl_extract(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    src = Grwl()
    with pytest.raises(FileNotFoundError, match="fetch"):
        src.extract(paths, "centrelines", BBOX)
    write_grwl(
        paths,
        BBOX,
        lon=[44.5, 45.5, 47.0],
        lat=[31.0, 31.5, 31.0],
        width_m=[200, 300, 50],
        lake_flag=[0, 1, 0],
    )
    table = load_vector(src.extract(paths, "centrelines", BBOX))
    assert len(table) == 2  # the point outside the bbox is dropped
    np.testing.assert_array_equal(table["width_m"], [200, 300])
    np.testing.assert_array_equal(table["lakeFlag"], [0, 1])
    assert src.fetch(paths, bbox=BBOX)[0].name == "NH38.npz"  # already there: no download


def test_hyde_35_density_units_as_written_in_the_files() -> None:
    from eranshahr.data.grid import GridSpec
    from eranshahr.data.sources.hyde import convert_units

    grid = GridSpec(west=44.0, south=30.0, dlon=1 / 12, dlat=1 / 12, nx=2, ny=2)
    v = np.full((1, 2, 2), 250.0, dtype=np.float32)
    out = convert_units("population_density", v, "capita_per_km**2", grid)
    np.testing.assert_allclose(out, 250e-6)


def test_float32_grid_offsets_do_not_add_sliver_cells() -> None:
    from eranshahr.data.grid import GridSpec

    d = 1 / 12
    exact = GridSpec(west=-180.0, south=-90.0, dlon=d, dlat=d, nx=4320, ny=2160)
    off = GridSpec(west=-180.0 - 8.4e-5, south=-90.0 - 4.8e-5, dlon=d, dlat=d, nx=4320, ny=2160)
    bbox = (38.0, 25.0, 62.0, 40.0)
    i0, j0, i1, j1 = off.window(bbox)
    assert (i1 - i0, j1 - j0) == (288, 180)
    assert exact.window(bbox) == (i0, j0, i1, j1)
    # A real partial overlap (a fifth of a cell) is still covered.
    assert exact.window((38.0, 25.0, 62.0 + d / 5, 40.0))[2] == i1 + 1


def test_hyde_extract_is_served_from_the_cache_after_the_raw_files_are_deleted(
    tmp_path: Path,
) -> None:
    paths = DataPaths.under(tmp_path)
    glon, _glat = _hyde_grid()
    years = [100, 200, 300, 400]
    values = np.stack([np.full_like(glon, 5.0 + y) for y in years])
    write_hyde(
        paths, "base", "population_density", years, values,
        west=43.0, north=33.0, res=1 / 12, units="inhabitants/km2",
    )  # fmt: skip
    first = Hyde35("base").extract(paths, "population_density", BBOX, [200, 300])
    for raw in (paths.raw / "hyde35").rglob("*.nc"):
        raw.unlink()
    again = Hyde35("base").extract(paths, "population_density", BBOX, [200, 300])
    assert again.key == first.key
    np.testing.assert_array_equal(load_raster(again).values, load_raster(first).values)
    with pytest.raises(ManualDownloadRequired):
        Hyde35("base").extract(paths, "population_density", BBOX, [100, 400])
