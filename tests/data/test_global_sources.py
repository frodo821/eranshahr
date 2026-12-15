"""G2 (``docs/global.md`` §3, §6 G2): the sources read the globe and windows across the
antimeridian, on synthetic files whose answers are known."""

from pathlib import Path

import numpy as np
import pytest
import shapely

from eranshahr.data import DataPaths
from eranshahr.data.cache import cache_key
from eranshahr.data.grid import GeoRaster, GridSpec, block_mean, lon_pieces
from eranshahr.data.source import ManualDownloadRequired
from eranshahr.data.sources import (
    ChelsaTrace21k,
    Etopo2022,
    Hyde35,
    HydroRivers,
    NaturalEarth,
    Pleiades,
    base,
    chelsa,
    etopo,
    hyde,
)
from eranshahr.data.sources.base import (
    load_raster,
    load_vector,
    read_geotiff,
    read_geotiff_blocks,
)
from eranshahr.data.sources.hydrorivers import HYDRORIVERS_REGIONS
from eranshahr.data.synthetic import (
    SyntheticReach,
    write_chelsa,
    write_etopo_global,
    write_etopo_tile,
    write_geotiff,
    write_hyde,
    write_hydrorivers,
    write_naturalearth,
    write_naturalearth_lakes,
)

WORLD = (-180.0, -90.0, 180.0, 90.0)
ACROSS = (170.0, -10.0, 190.0, 10.0)
"""A window across the antimeridian (east of 180 written as 180..190)."""


def _lon_field(res: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre lon/lat of a global grid at ``res`` degrees, north-up."""
    lon = -180.0 + res * (np.arange(round(360 / res)) + 0.5)
    lat = 90.0 - res * (np.arange(round(180 / res)) + 0.5)
    return np.meshgrid(lon, lat)


def _wrapped(lon: np.ndarray) -> np.ndarray:
    """A smooth function of longitude continuous across the antimeridian."""
    return np.cos(np.radians(lon)) * 100.0 + 1000.0


# ------------------------------------------------------------------ the machinery


def test_lon_pieces() -> None:
    assert lon_pieces((10, 0, 20, 5)) == (((10.0, 0.0, 20.0, 5.0), 0.0),)
    assert lon_pieces(ACROSS) == (
        ((170.0, -10.0, 180.0, 10.0), 0.0),
        ((-180.0, -10.0, -170.0, 10.0), 360.0),
    )
    assert lon_pieces((185, 0, 190, 5)) == (((-175.0, 0.0, -170.0, 5.0), 360.0),)
    assert lon_pieces(WORLD) == ((WORLD, 0.0),)


def test_grid_windows_continue_across_the_antimeridian() -> None:
    g = GridSpec(-180.0, -90.0, 1.0, 1.0, 360, 180)
    assert g.wraps
    full, pieces = g.windows(ACROSS)
    assert pieces == ((350, 80, 360, 100), (0, 80, 10, 100))
    assert full.bounds == pytest.approx(ACROSS)
    # inside the grid: exactly window()
    assert g.windows((10, 0, 20, 5))[1] == (g.window((10, 0, 20, 5)),)
    # wholly east of 180: shifted
    full, pieces = g.windows((185, 0, 190, 5))
    assert pieces == ((5, 90, 10, 95),)
    assert full.bounds == pytest.approx((185, 0, 190, 5))
    # a regional (non-global) grid never wraps
    regional = GridSpec(38.0, 25.0, 0.5, 0.5, 48, 30)
    assert not regional.wraps
    assert regional.windows((40, 26, 50, 30))[1] == (regional.window((40, 26, 50, 30)),)
    # HYDE's float32 offsets: the globe is one window of the whole grid
    d = 1 / 12
    hyde_grid = GridSpec(-180.0 - 8.4e-5, -90.0 - 4.8e-5, d, d, 4320, 2160)
    assert hyde_grid.wraps
    assert hyde_grid.windows(WORLD)[1] == ((0, 0, 4320, 2160),)
    # aligned to blocks across the seam
    full, pieces = g.windows((171.5, 0, 188.5, 5), align=4)
    assert pieces == ((348, 88, 360, 96), (0, 88, 12, 96))
    assert full.nx % 4 == 0


def test_raster_crop_across_the_antimeridian() -> None:
    glon, _glat = _lon_field(1.0)
    r = GeoRaster.from_north_up(_wrapped(glon), west=-180.0, north=90.0, dlon=1.0, dlat=1.0)
    c = r.crop(ACROSS)
    assert c.grid.bounds == pytest.approx(ACROSS)
    lon_c = c.grid.west + np.arange(c.grid.nx) + 0.5
    np.testing.assert_allclose(c.values[0, 0], _wrapped(lon_c), rtol=1e-6)


def test_geotiff_window_across_the_antimeridian(tmp_path: Path) -> None:
    glon, _glat = _lon_field(0.5)
    path = write_geotiff(
        tmp_path / "g.tif", _wrapped(glon), west=-180.0, north=90.0, dlon=0.5, dlat=0.5
    )
    grid, values = read_geotiff(path, ACROSS)
    assert grid.bounds == pytest.approx(ACROSS)
    lon_c = grid.west + 0.5 * (np.arange(grid.nx) + 0.5)
    np.testing.assert_allclose(values[0], _wrapped(lon_c), rtol=1e-6)


@pytest.mark.parametrize("bbox", [WORLD, ACROSS, (10.3, -33.0, 47.9, 12.2)])
def test_block_reads_in_strips_give_the_same_bytes(
    bbox: tuple[float, float, float, float], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(3)
    values = rng.normal(15.0, 8.0, size=(360, 720)).astype(np.float32)
    values[rng.random(values.shape) < 0.05] = -9999.0  # nodata
    values[:4, :4] = -9999.0  # an all-nodata block
    path = write_geotiff(
        tmp_path / "g.tif", values, west=-180.0, north=90.0, dlon=0.5, dlat=0.5, nodata=-9999.0
    )
    whole_grid, whole = read_geotiff(path, bbox, align=4)
    expected = GeoRaster(whole_grid, whole).aggregate(4)
    monkeypatch.setattr(base, "STRIP_CELLS", 7 * 720)  # strips of a few block rows
    grid, blocks = read_geotiff_blocks(path, bbox, 4)
    assert grid == expected.grid
    assert blocks.tobytes() == expected.values[0].tobytes()
    assert block_mean(whole, 4).tobytes() == blocks.tobytes()
    if bbox == WORLD:
        assert np.isnan(blocks[-1, 0])  # the all-nodata block (north-west corner)


# ------------------------------------------------------------------ ETOPO 60"


def test_etopo_60s_is_one_global_file_with_its_own_key(tmp_path: Path) -> None:
    src = Etopo2022("60s")
    assert src.version == "2022v1-60s-surface"
    (remote,) = src.remote_files()
    assert remote.filename == "ETOPO_2022_v1_60s_N90W180_surface.tif"
    assert remote.url.endswith("/60s/60s_surface_elev_gtif/ETOPO_2022_v1_60s_N90W180_surface.tif")
    assert remote.size == 465_969_062
    assert Etopo2022().version == "2022v1-15s-surface"
    with pytest.raises(ValueError, match="resolution"):
        Etopo2022("30s")
    s15 = Etopo2022().spec("elevation", WORLD, None, {"aggregate": 5})
    s60 = src.spec("elevation", WORLD, None, {"aggregate": 5})
    assert cache_key(s15) != cache_key(s60)


def test_etopo_60s_global_extract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = DataPaths.under(tmp_path)
    src = Etopo2022("60s")
    with pytest.raises(FileNotFoundError, match="fetch"):
        src.extract(paths, "elevation", WORLD, aggregate=2)
    glon, glat = _lon_field(0.25)
    write_etopo_global(paths, _wrapped(glon) + glat)
    monkeypatch.setattr(base, "STRIP_CELLS", 10_000)
    r = load_raster(src.extract(paths, "elevation", WORLD, aggregate=2))
    assert r.grid.bounds == pytest.approx(WORLD)
    assert (r.grid.nx, r.grid.ny) == (720, 360)
    lon_c = -180 + 0.5 * (np.arange(720) + 0.5)
    lat_c = -90 + 0.5 * (np.arange(360) + 0.5)
    expected = _wrapped(lon_c)[None, :] + lat_c[:, None]
    np.testing.assert_allclose(r.values[0], expected, rtol=1e-4)  # block means of a smooth field
    across = load_raster(src.extract(paths, "elevation", ACROSS, aggregate=2))
    assert across.grid.bounds == pytest.approx(ACROSS)
    lon_a = 170 + 0.5 * (np.arange(across.grid.nx) + 0.5)
    np.testing.assert_allclose(across.values[0, 0], _wrapped(lon_a) - 9.75, rtol=1e-4)


def test_etopo_15s_tiles_across_the_antimeridian(tmp_path: Path) -> None:
    assert etopo.tiles_for(ACROSS) == ("N15E165", "N15W180", "N00E165", "N00W180")
    paths = DataPaths.under(tmp_path)
    res = 15.0 / 30
    for tile in etopo.tiles_for(ACROSS):
        lat_n = int(tile[1:3])
        lon_w = int(tile[4:7]) * (1 if tile[3] == "E" else -1)
        lon = lon_w + res * (np.arange(30) + 0.5)
        lat = lat_n - res * (np.arange(30) + 0.5)
        glon, _glat = np.meshgrid(lon, lat)
        write_etopo_tile(paths, tile, _wrapped(glon))
    r = load_raster(Etopo2022().extract(paths, "elevation", ACROSS))
    assert r.grid.bounds == pytest.approx(ACROSS)
    assert not np.isnan(r.values).any()
    lon_c = r.grid.west + res * (np.arange(r.grid.nx) + 0.5)
    np.testing.assert_allclose(r.values[0, 3], _wrapped(lon_c), rtol=1e-6)


# ------------------------------------------------------------------ CHELSA


def test_chelsa_seasonal_precipitation_variables() -> None:
    src = ChelsaTrace21k()
    assert src.variables == ("bio01", "bio12", "bio18", "bio19")
    assert src.units["bio18"] == src.units["bio19"] == "kg m-2 quarter-1"
    (f,) = src.remote_files("bio19", [0.0, 50.0])
    assert f.filename == "CHELSA_TraCE21k_bio19_1_V1.0.tif"
    assert f.url.endswith("/chelsa_trace/bio/CHELSA_TraCE21k_bio19_1_V1.0.tif")


def test_chelsa_global_extract_is_read_in_strips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = DataPaths.under(tmp_path)
    glon, glat = _lon_field(0.5)
    for var in ("bio01", "bio18"):
        write_chelsa(paths, var, 1, _wrapped(glon) + glat, west=-180.0, north=90.0, res=0.5)
    src = ChelsaTrace21k()
    in_memory = load_raster(src.extract(paths, "bio18", WORLD, [0.0, 50.0], aggregate=4))
    monkeypatch.setattr(chelsa, "BLOCK_READ_CELLS", 1000)
    monkeypatch.setattr(base, "STRIP_CELLS", 20 * 720)
    product = src.extract(paths, "bio01", WORLD, [0.0, 50.0], aggregate=4)
    strips = load_raster(product)
    assert strips.units == "degC"
    assert strips.times == (50.0,)
    assert strips.grid == in_memory.grid
    assert (strips.grid.nx, strips.grid.ny) == (180, 90)
    assert strips.values.tobytes() == in_memory.values.tobytes()  # same file contents
    across = load_raster(src.extract(paths, "bio01", ACROSS, [0.0, 50.0], aggregate=4))
    assert across.grid.bounds == pytest.approx(ACROSS)
    assert in_memory.units == "kg m-2 quarter-1"


# ------------------------------------------------------------------ HYDE


def _hyde_world(paths: DataPaths, variant: str, source: str | None) -> None:
    glon, _glat = _lon_field(1.0)
    years = [0, 100, 200]
    values = np.stack([(1.0 + y / 100) * (_wrapped(glon) / 100) for y in years])
    values[:, :10, :] = np.nan  # no data at the north pole
    write_hyde(
        paths,
        variant,
        "population_density",
        years,
        values,
        west=-180.0,
        north=90.0,
        res=1.0,
        units="inhabitants/km2",
        source=source,
    )


def test_hyde_global_extract_and_manual_download(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    with pytest.raises(ManualDownloadRequired) as err:
        Hyde35("base").extract(paths, "population_density", WORLD, [0.0, 200.0])
    message = str(err.value)
    assert "https://doi.org/10.24416/UU01-F45D44" in message
    assert str(paths.raw / "hyde35" / "base") in message
    assert "population_density.nc" in message
    assert "_base" in message  # how to tell base, lower and upper apart
    _hyde_world(paths, "base", "gbc2025_7apr_base")
    r = load_raster(Hyde35("base").extract(paths, "population_density", WORLD, [0.0, 200.0]))
    assert r.grid.bounds == pytest.approx(WORLD)
    assert r.times == (0.0, 100.0, 200.0)
    lon_c = -179.5 + np.arange(360)
    np.testing.assert_allclose(r.values[2, 100], 3.0 * _wrapped(lon_c) / 100 * 1e-6, rtol=1e-5)
    across = load_raster(Hyde35("base").extract(paths, "population_density", ACROSS, [0.0, 0.0]))
    assert across.grid.bounds == pytest.approx(ACROSS)
    lon_a = 170.5 + np.arange(20)
    np.testing.assert_allclose(across.values[0, 0], _wrapped(lon_a) / 100 * 1e-6, rtol=1e-5)


def test_hyde_global_extracts_are_cached_apart(tmp_path: Path) -> None:
    # cache/hyde35 keeps the regional extracts only (docs/global.md §6 G2)
    paths = DataPaths.under(tmp_path)
    _hyde_world(paths, "base", "gbc2025_7apr_base")
    src = Hyde35("base")
    world = src.extract(paths, "population_density", WORLD, [0.0, 0.0])
    across = src.extract(paths, "population_density", ACROSS, [0.0, 0.0])
    regional = src.extract(paths, "population_density", (38.0, 25.0, 62.0, 40.0), [0.0, 0.0])
    assert world.path.parent == paths.cache / hyde.HYDE_GLOBAL_CACHE
    assert across.path.parent == paths.cache / hyde.HYDE_GLOBAL_CACHE
    assert regional.path.parent == paths.cache / "hyde35"
    assert sorted(p.name for p in (paths.cache / "hyde35").iterdir()) == sorted(
        [regional.path.name, regional.sidecar.name]
    )
    assert world.key == cache_key(world.meta["spec"])  # the directory is not in the key


def test_hyde_refuses_a_file_of_another_variant(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    _hyde_world(paths, "lower", "gbc2025_7apr_upper")  # the upper file in lower/
    with pytest.raises(ValueError, match="'upper' estimate"):
        Hyde35("lower").extract(paths, "population_density", WORLD, [0.0, 0.0])
    _hyde_world(paths, "upper", "gbc2025_7apr_upper")
    assert hyde.file_variant(paths.raw_dir("hyde35", "upper", "population_density.nc")) == "upper"
    Hyde35("upper").extract(paths, "population_density", WORLD, [0.0, 0.0])


def test_hyde_files_are_compared_with_the_pinned_version(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    assert hyde.check_files(paths) == {}  # nothing in place
    _hyde_world(paths, "base", None)
    problems = hyde.check_files(paths)
    assert list(problems) == ["base/population_density.nc"]
    assert problems["base/population_density.nc"].startswith("size ")
    assert set(hyde.HYDE_FILES) == {
        "base/population_density.nc",
        "base/cropland.nc",
        "base/total_irrigated.nc",
        "lower/population_density.nc",
        "upper/population_density.nc",
    }


# ------------------------------------------------------------------ HydroRIVERS


def _reach(i: int, coords: list[tuple[float, float]], upland: float = 5000.0) -> SyntheticReach:
    return SyntheticReach(i, 0, coords, upland, 10.0)


def test_hydrorivers_regions(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    assert HydroRivers().regions == ("eu",)
    world = HydroRivers(HYDRORIVERS_REGIONS)
    assert len(world.remote_files()) == 9
    assert world.remote_files()[0].url.endswith("/HydroRIVERS_v10_af_shp.zip")
    with pytest.raises(ValueError, match="unknown"):
        HydroRivers(("eu", "xx"))
    with pytest.raises(ValueError, match="several"):
        _ = world.filename
    write_hydrorivers(paths, [_reach(10, [(10, 10), (11, 10)])], region="af")
    write_hydrorivers(
        paths,
        [
            _reach(50, [(175, 60), (179.5, 61)]),
            _reach(51, [(-179.5, 61), (-175, 62)]),
            _reach(52, [(100, 60), (101, 60)], upland=10.0),  # too small
        ],
        region="si",
    )
    src = HydroRivers(("af", "si"))
    with pytest.raises(FileNotFoundError):
        HydroRivers(("af", "si", "sa")).extract(paths, "reaches", WORLD)
    product = src.extract(paths, "reaches", WORLD)
    assert product.meta["spec"]["options"]["region"] == ["af", "si"]
    table = load_vector(product)
    assert table["HYRIV_ID"].tolist() == [10, 50, 51]  # region order, then file order
    assert "af,si" in product.provenance
    across = load_vector(src.extract(paths, "reaches", (170.0, 50.0, 190.0, 70.0)))
    assert across["HYRIV_ID"].tolist() == [50, 51]
    xs = shapely.get_coordinates(across.geometries[1])[:, 0]
    np.testing.assert_allclose(xs, [180.5, 185.0])  # east of 180, shifted by 360


# ------------------------------------------------------------------ Natural Earth


def test_natural_earth_lakes_without_reservoirs(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    lakes = [shapely.box(30, 0, 31, 1), shapely.box(32, 22, 33, 23), shapely.box(-179, 0, -178, 1)]
    write_naturalearth_lakes(paths, lakes, ["Lake", "Reservoir", "Alkaline Lake"])
    src = NaturalEarth()
    assert "lakes" in src.variables
    product = src.extract(paths, "lakes", WORLD)
    table = load_vector(product)
    assert len(table) == 2  # the reservoir (Lake Nasser's place) is left out
    assert table["scalerank"].tolist() == [0, 2]
    assert "Reservoir" in product.provenance
    across = load_vector(src.extract(paths, "lakes", ACROSS))
    assert len(across) == 1
    assert across.geometries[0].bounds == pytest.approx((181, 0, 182, 1))


def test_natural_earth_land_across_the_antimeridian(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    write_naturalearth(
        paths,
        coastline=[shapely.LineString([(160, 0), (180, 0)])],
        land=[shapely.box(160, -5, 180, 5), shapely.box(-180, -5, -160, 5)],
    )
    land = load_vector(NaturalEarth().extract(paths, "land", ACROSS))
    assert shapely.union_all(land.geometries).equals(shapely.box(170, -5, 190, 5))
    # the coastline and land of a regional box read as before (no columns, clipped)
    regional = NaturalEarth().extract(paths, "land", (150.0, -10.0, 175.0, 10.0))
    assert set(regional.arrays()) == {"wkb", "wkb_offsets"}


# ------------------------------------------------------------------ Pleiades


def test_pleiades_across_the_antimeridian(tmp_path: Path) -> None:
    import csv
    import gzip
    import io

    paths = DataPaths.under(tmp_path)
    raw = paths.raw_dir("pleiades")
    raw.mkdir(parents=True)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "title", "reprLong", "reprLat", "minDate", "maxDate"])
    w.writerows([["1", "west", "179", "0", "", ""], ["2", "east", "-179", "0", "", ""]])
    w.writerow(["3", "far", "0", "0", "", ""])
    with gzip.open(raw / "pleiades-places-20000101.csv.gz", "wt", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    table = load_vector(Pleiades("20000101").extract(paths, "places", ACROSS))
    assert table["id"].tolist() == [1, 2]
    assert [g.x for g in table.geometries] == [179.0, 181.0]


def test_grid_windows_with_offset_origins() -> None:
    # CHELSA's 30" grid starts half an arc-second west of -180
    d = 1 / 120
    chelsa_grid = GridSpec(-180.0 - d / 60, -90.0 - d / 60, d, d, 43200, 20880)
    full, pieces = chelsa_grid.windows(WORLD, align=10)
    assert pieces == ((0, 0, 43200, 20880),)
    assert full == chelsa_grid
    full, pieces = chelsa_grid.windows(ACROSS)
    assert pieces[0][2] == 43200
    assert pieces[1][0] == 0
    assert full.bounds[0] == pytest.approx(170.0, abs=d)
    assert full.bounds[2] == pytest.approx(190.0, abs=d)
