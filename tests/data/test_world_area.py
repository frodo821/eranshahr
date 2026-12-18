"""The global study area (G3 done criterion, ``docs/global.md`` §6 G3) on synthetic global
data: the graded closed mesh, the layers (CHELSA extended to the poles, HYDE totals kept),
"the precipitation at x in year t", the cache, the routing graph."""

import json
import shutil

import numpy as np
import pytest
import shapely

from eranshahr.data import DataPaths
from eranshahr.data.grid import GeoRaster, GridSpec, cell_areas
from eranshahr.data.sources.base import load_raster
from eranshahr.data.sources.hydrorivers import HYDRORIVERS_REGIONS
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
from eranshahr.data.world import build_global_products
from eranshahr.data.world_area import (
    WORLD,
    WorldAreaConfig,
    build_world_area,
    extend_to_poles,
    world_routing_graph,
)
from eranshahr.mesh.scvt import HEX_AREA

CONTINENT = shapely.box(0.0, 0.0, 40.0, 40.0)
CONFIG = WorldAreaConfig(
    land_size=800e3,
    sea_size=1600e3,
    transition=1000e3,
    quadrature_level=6,
    iterations=40,
    period=(0.0, 200.0),
)


def _grid(res: float, north: float = 90.0) -> tuple[np.ndarray, np.ndarray]:
    lon = -180.0 + res * (np.arange(round(360 / res)) + 0.5)
    lat = north - res * (np.arange(round((north + 90) / res)) + 0.5)
    return np.meshgrid(lon, lat)


def _write(paths: DataPaths) -> None:
    glon, glat = _grid(0.25)
    on = (glon > 0) & (glon < 40) & (glat > 0) & (glat < 40)
    write_etopo_global(paths, np.where(on, 500.0 + 10 * glat, -3000.0))
    _clon, clat = _grid(0.5, north=84.0)  # CHELSA stops at 84 N
    for n in (1, 2, 3):
        for var, values in (
            ("bio01", 20.0 - 0.3 * np.abs(clat)),
            ("bio12", 1000.0 + n + 0 * clat),
            ("bio18", 300.0 + 0 * clat),
            ("bio19", 100.0 + 0 * clat),
        ):
            write_chelsa(paths, var, n, values, west=-180.0, north=84.0, res=0.5)
    for k, region in enumerate(HYDRORIVERS_REGIONS):
        x = -170.0 + 35.0 * k
        reach = SyntheticReach(k + 1, 0, [(x, 10.0), (x + 1.0, 10.0)], 5000.0, 10.0)
        write_hydrorivers(paths, [reach], region=region)
    write_naturalearth(paths, coastline=[CONTINENT.exterior], land=[CONTINENT])
    write_naturalearth_lakes(paths, [shapely.box(20, 20, 21, 21)], ["Lake"])
    write_reba(paths, "chandler", [SyntheticCity("A", 20.0, 20.0, {"AD_100": 10000})])
    write_reba(paths, "modelski_ancient", [SyntheticCity("B", 30.0, 30.0, {"AD_1": 5000})])
    hlon, hlat = _grid(1.0)
    land = (hlon > 0) & (hlon < 40) & (hlat > 0) & (hlat < 40)
    years = [0, 100, 200, 300]
    dens = np.stack([np.where(land, 10.0 + y / 100, np.nan) for y in years])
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


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    paths = DataPaths.under(tmp_path_factory.mktemp("world"))
    _write(paths)
    return paths, build_world_area(CONFIG, paths)


def test_world_defaults() -> None:
    assert (WORLD.land_size, WORLD.sea_size) == (100e3, 400e3)
    assert WORLD.period == (0.0, 200.0)
    with pytest.raises(ValueError, match="land_size"):
        WorldAreaConfig(land_size=500e3, sea_size=100e3)


def test_graded_closed_mesh(built) -> None:  # type: ignore[no-untyped-def]
    _paths, area = built
    mesh = area.mesh
    assert mesh.is_sphere
    assert mesh.chart is None
    assert mesh.n_nodes - len(mesh.edges) + mesh.n_triangles == 2
    meta = json.loads(area.mesh_path.with_suffix(".json").read_text())
    assert meta["nodes"] == mesh.n_nodes == meta["target_nodes"]
    lower = 4 * np.pi * mesh.radius**2 / (HEX_AREA * CONFIG.sea_size**2)
    assert mesh.n_nodes > lower  # finer than the sea size alone
    assert meta["quality"]["min_angle_deg"] > 20.0
    land = area.layers["land_fraction"].values(0.0, mesh.nodes)
    e = mesh.edges
    cos = np.einsum("ij,ij->i", mesh.nodes[e[:, 0]], mesh.nodes[e[:, 1]])
    length = mesh.radius * np.arccos(cos)
    on_land = (land[e[:, 0]] > 0.9) & (land[e[:, 1]] > 0.9)
    at_sea = (land[e[:, 0]] == 0) & (land[e[:, 1]] == 0)
    assert np.median(length[on_land]) < 0.75 * np.median(length[at_sea])


def test_precipitation_at_a_point_and_year(built) -> None:  # type: ignore[no-untyped-def]
    _paths, area = built
    pts = [(20.0, 20.0), (-120.0, -40.0), (10.0, 89.5)]  # land, sea, north of CHELSA
    # centuries 1 and 2 (dated 50 and 150 CE) hold 1001 and 1002 mm: year 100 is between
    np.testing.assert_allclose(area.sample("precipitation", 100.0, pts), 1001.5, rtol=1e-6)
    np.testing.assert_allclose(area.sample("precipitation", 50.0, pts), 1001.0, rtol=1e-6)
    # north of 84 N the columns hold their northernmost CHELSA value (20 - 0.3 * 83.75):
    # a node there averages that and the rows below it (the mesh is coarse here)
    pole = area.sample("temperature", 100.0, [(0.0, 89.9)])[0]
    assert -5.125 <= pole < 20.0 - 0.3 * 70.0
    assert "temperature" in area.layers
    assert area.layers["elevation"].values(0.0, area.mesh.nodes).max() > 500.0
    for name in ("population_density", "cropland_fraction", "irrigated_fraction",
                 "precipitation_warmest_quarter", "slope_fraction_below[0.05]",
                 "elevation_quantile[0.5]"):  # fmt: skip
        assert name in area.layers


def test_population_totals_are_kept(built) -> None:  # type: ignore[no-untyped-def]
    paths, area = built
    products = build_global_products(paths, CONFIG.data_config()).products
    for layer, product in (
        ("population_density", "population_density"),
        ("population_density_upper", "population_density_upper"),
    ):
        r = load_raster(products[product])
        assert r.times is not None
        k = r.times.index(100.0)
        vals = np.nan_to_num(r.values[k].astype(np.float64))
        areas = cell_areas(r.grid.south, r.grid.dlat, r.grid.ny, r.grid.dlon)[:, None]
        total = float((vals * areas).sum())
        assert area.layers[layer].integrate(100.0) == pytest.approx(total, rel=1e-9)


def test_from_the_cache_alone(built) -> None:  # type: ignore[no-untyped-def]
    paths, area = built
    again = build_world_area(CONFIG, paths)
    assert again.mesh_path == area.mesh_path
    assert np.array_equal(again.mesh.nodes, area.mesh.nodes)
    shutil.rmtree(paths.raw)
    cached = build_world_area(CONFIG, paths)
    assert np.array_equal(cached.mesh.triangles, area.mesh.triangles)
    np.testing.assert_array_equal(
        cached.sample("precipitation", 120.0, [(5.0, 5.0)]),
        area.sample("precipitation", 120.0, [(5.0, 5.0)]),
    )
    assert cached.products == area.products


def test_routing_graph(built) -> None:  # type: ignore[no-untyped-def]
    _paths, area = built
    graph = world_routing_graph(area, 100.0)
    assert graph.is_sphere
    assert graph.n_nodes == area.mesh.n_nodes
    cost = graph.costs(area.mesh.nodes[:1], area.mesh.nodes)
    assert np.isfinite(cost).all()


def test_extend_to_poles() -> None:
    grid = GridSpec(-180.0, -60.0, 60.0, 30.0, 6, 4)  # -60 .. 60
    vals = np.arange(24, dtype=np.float32).reshape(4, 6)
    vals[3, 2] = np.nan  # the northernmost row has a gap: the column's next value is used
    r = extend_to_poles(GeoRaster(grid, vals, None, "x"))
    assert r.grid.south == -90.0
    assert r.grid.ny == 6
    assert r.grid.south + r.grid.ny * r.grid.dlat == 90.0
    np.testing.assert_array_equal(r.values[0, 0], vals[0])
    np.testing.assert_array_equal(r.values[0, 1:5], vals)
    expected_top = vals[3].copy()
    expected_top[2] = vals[2, 2]
    np.testing.assert_array_equal(r.values[0, 5], expected_top)
    # CHELSA-like: edges a sliver off the round values; never past the poles
    off = GridSpec(-180.0, -60.0 - 1e-4, 60.0, 30.0, 6, 4)
    r = extend_to_poles(GeoRaster(off, vals, None, "x"))
    assert r.grid.ny == 6
    assert r.grid.south + r.grid.ny * r.grid.dlat <= 90.0
    assert r.grid.south >= -90.0 - 1e-3
    full = GeoRaster(GridSpec(-180.0, -90.0, 60.0, 30.0, 6, 6), np.zeros((6, 6)), None)
    assert extend_to_poles(full) is full


def test_p7_land_candidates_refine_the_shelf(tmp_path_factory: pytest.TempPathFactory) -> None:
    """``fine_below`` (the P7 mesh, S0) meshes the shelf above it at land size; without it
    the mesh and its key are as before."""
    import dataclasses

    from eranshahr.data.cache import cache_key
    from eranshahr.data.world_area import MESH_GENERATOR, P7_WORLD
    from eranshahr.space.sphere import R_Q

    assert P7_WORLD.fine_below == -150.0
    assert WORLD.fine_below is None
    paths = DataPaths.under(tmp_path_factory.mktemp("p7"))
    _write(paths)
    glon, glat = _grid(0.25)
    on = (glon > 0) & (glon < 40) & (glat > 0) & (glat < 40)
    shelf = (glon >= 40) & (glon < 60) & (glat > 0) & (glat < 40)
    write_etopo_global(paths, np.where(on, 500.0, np.where(shelf, -100.0, -3000.0)))
    plain = build_world_area(CONFIG, paths)
    products = build_global_products(paths, CONFIG.data_config())
    old_spec = {
        "name": CONFIG.name, "generator": MESH_GENERATOR,
        "land_fraction": products.products["land_fraction"].key,
        "land": products.products["land"].key, "land_size": CONFIG.land_size,
        "sea_size": CONFIG.sea_size, "transition": CONFIG.transition,
        "coarse_south": CONFIG.coarse_south, "coarse_greenland": CONFIG.coarse_greenland,
        "quadrature_level": CONFIG.quadrature_level, "iterations": CONFIG.iterations,
        "tol": CONFIG.tol, "seed": CONFIG.seed, "radius": R_Q,
    }  # fmt: skip
    assert plain.mesh_path.stem == f"{CONFIG.name}-{cache_key(old_spec)}"
    p7 = build_world_area(dataclasses.replace(CONFIG, name="p7t", fine_below=-150.0), paths)
    assert p7.mesh.n_nodes > plain.mesh.n_nodes
    lonlat = np.degrees(
        np.stack(
            [np.arctan2(p7.mesh.nodes[:, 1], p7.mesh.nodes[:, 0]), np.arcsin(p7.mesh.nodes[:, 2])],
            1,
        )
    )

    def on_shelf(ll: np.ndarray) -> np.ndarray:
        return (ll[:, 0] > 42) & (ll[:, 0] < 58) & (ll[:, 1] > 2) & (ll[:, 1] < 38)

    pl = plain.mesh.nodes
    ll_plain = np.degrees(np.stack([np.arctan2(pl[:, 1], pl[:, 0]), np.arcsin(pl[:, 2])], 1))
    assert on_shelf(lonlat).sum() > 1.5 * on_shelf(ll_plain).sum()
    with pytest.raises(ValueError, match="fine_below"):
        WorldAreaConfig(fine_below=float("nan"))
