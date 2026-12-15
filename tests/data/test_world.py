"""The global products (G2 done criterion, ``docs/global.md`` §6 G2): built from
synthetic global raw files, then again from the cache alone after the raw files are
deleted; HYDE missing raises ``ManualDownloadRequired`` or is recorded with
``missing="skip"``."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import shapely

from eranshahr.data import DataPaths
from eranshahr.data.source import ManualDownloadRequired
from eranshahr.data.sources.base import load_raster, load_vector
from eranshahr.data.sources.hydrorivers import HYDRORIVERS_REGIONS
from eranshahr.data.sources.reba import city_meta
from eranshahr.data.synthetic import (
    SyntheticCity,
    SyntheticReach,
    write_chelsa,
    write_etopo_global,
    write_hyde,
    write_hydrorivers,
    write_naturalearth,
    write_naturalearth_lakes,
    write_reba,
)
from eranshahr.data.world import HYDE_LAYERS, GlobalDataConfig, build_global_products


def _grid(res: float) -> tuple[np.ndarray, np.ndarray]:
    lon = -180.0 + res * (np.arange(round(360 / res)) + 0.5)
    lat = 90.0 - res * (np.arange(round(180 / res)) + 0.5)
    return np.meshgrid(lon, lat)


def _write_scriptable(paths: DataPaths) -> None:
    glon, glat = _grid(0.25)
    write_etopo_global(paths, 1000.0 * np.cos(np.radians(glat)) * np.sin(np.radians(glon)))
    glon, glat = _grid(0.5)
    for n in (1, 2, 3):
        for var, values in (
            ("bio01", 27.0 - 0.4 * np.abs(glat)),
            ("bio12", 1000.0 + 0 * glat),
            ("bio18", 300.0 + 0 * glat),
            ("bio19", 100.0 + 0 * glat),
        ):
            write_chelsa(paths, var, n, values + n, west=-180.0, north=90.0, res=0.5)
    for k, region in enumerate(HYDRORIVERS_REGIONS):
        x = -170.0 + 35.0 * k
        reach = SyntheticReach(k + 1, 0, [(x, 10.0), (x + 1.0, 10.0)], 5000.0, 10.0)
        write_hydrorivers(paths, [reach], region=region)
    write_naturalearth(
        paths,
        coastline=[shapely.LineString([(0, 0), (10, 0)])],
        land=[shapely.box(0, 0, 10, 10), shapely.box(-180, -90, 180, -80)],
    )
    write_naturalearth_lakes(paths, [shapely.box(2, 2, 3, 3)], ["Lake"])
    write_reba(paths, "chandler", [SyntheticCity("Luoyang", 112.45, 34.62, {"AD_100": 420000})])
    write_reba(paths, "modelski_ancient", [SyntheticCity("Rome", 12.48, 41.89, {"AD_1": 450000})])


def _write_hyde(paths: DataPaths) -> None:
    _glon, glat = _grid(1.0)
    years = [0, 100, 200, 300]
    dens = np.stack([np.where(np.abs(glat) < 60, 10.0 + y / 100, np.nan) for y in years])
    for variant in ("base", "lower", "upper"):
        write_hyde(
            paths, variant, "population_density", years, dens, west=-180.0, north=90.0,
            res=1.0, units="inhabitants/km2", source=f"gbc2025_7apr_{variant}",
        )  # fmt: skip
    for var in ("cropland", "total_irrigated"):
        write_hyde(
            paths, "base", var, years, 0 * dens + 0.1, west=-180.0, north=90.0, res=1.0,
            units="1",
        )  # fmt: skip


CONFIG = GlobalDataConfig(period=(0.0, 200.0))


def test_global_products_build_from_the_cache_alone(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    _write_scriptable(paths)
    _write_hyde(paths)
    built = build_global_products(paths, CONFIG)
    assert built.missing == {}
    assert set(built.products) == {
        "elevation",
        "subgrid_terrain",
        "temperature",
        "precipitation",
        "precipitation_warmest_quarter",
        "precipitation_coldest_quarter",
        *(name for name, _v, _var in HYDE_LAYERS),
        "rivers",
        "coastline",
        "land",
        "lakes",
        "land_fraction",
        "cities",
    }
    temp = load_raster(built.products["temperature"])
    assert temp.grid.bounds == pytest.approx((-180, -90, 180, 90))
    assert temp.times == (50.0, 150.0, 250.0)
    assert temp.grid.dlon == pytest.approx(5.0)  # 0.5 deg x 10 in the synthetic files
    pop = load_raster(built.products["population_density"])
    assert pop.times == (0.0, 100.0, 200.0)
    assert len(load_vector(built.products["rivers"])) == 9
    elevation = load_raster(built.products["elevation"])
    assert elevation.grid.dlon == pytest.approx(1.25)
    assert [m["name"] for m in city_meta(built.products["cities"])] == ["Luoyang", "Rome"]
    # the raw files go; everything comes back from the cache, with the same keys
    shutil.rmtree(paths.raw)
    again = build_global_products(paths, CONFIG)
    assert again.missing == {}
    assert again.keys() == built.keys()
    for name, product in again.products.items():
        assert product.path == built.products[name].path


def test_missing_hyde_needs_the_manual_download(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    _write_scriptable(paths)
    with pytest.raises(ManualDownloadRequired) as err:
        build_global_products(paths, CONFIG)
    assert "doi.org/10.24416/UU01-F45D44" in str(err.value)
    partial = build_global_products(paths, CONFIG, missing="skip")
    assert set(partial.missing) == {name for name, _v, _var in HYDE_LAYERS}
    assert "hyde35/lower" in partial.missing["population_density_lower"]
    assert "temperature" in partial.products
