"""Checks against the real downloaded datasets (marker ``data``; deselected by default).

Run with ``uv run pytest -m data`` after placing the raw files under
``$ERANSHAHR_DATA_DIR/raw`` (default ``./data/raw``; see docs/p3-data.md). A test whose
files are absent is skipped with the reason, never silently passed.
"""

from pathlib import Path

import numpy as np
import pytest

from eranshahr.data import DataPaths, ManualDownloadRequired, build_river_network
from eranshahr.data.grid import cell_areas
from eranshahr.data.sources import (
    ChelsaTrace21k,
    Etopo2022,
    Hyde35,
    HydroRivers,
    NaturalEarth,
    Reba2016,
)
from eranshahr.data.sources.base import load_raster, load_vector
from eranshahr.data.sources.reba import city_meta
from eranshahr.space.projection import SASANIAN_LONLAT_BOUNDS, sasanian_laea

pytestmark = pytest.mark.data

BBOX = SASANIAN_LONLAT_BOUNDS
CTESIPHON = (44.58, 33.09)
PERSEPOLIS = (52.89, 29.93)
SHATT_AL_ARAB = 20791150
"""HYRIV_ID of the Shatt al-Arab reach entering the Persian Gulf."""


@pytest.fixture(scope="module")
def paths() -> DataPaths:
    return DataPaths.default()


def _need(*files: Path) -> None:
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        pytest.skip(f"raw files missing: {missing}")


def test_hydrorivers_dag_drains_to_the_shatt_al_arab(paths: DataPaths) -> None:
    src = HydroRivers()
    _need(*src.required_files(paths, "reaches"))
    reaches = load_vector(src.extract(paths, "reaches", BBOX, min_upland_km2=1000))
    data = build_river_network(reaches, sasanian_laea(), bbox=BBOX)
    layer = data.layer
    # a DAG: a downstream order exists and every edge runs downstream (the drained
    # area grows along it and from each edge to the next)
    order = layer.downstream_order()
    assert len(order) == len(layer.ids)
    pos = {e: k for k, e in enumerate(order)}
    for e in layer.ids:
        props = layer.properties(e)
        for down in layer.outflows(layer.edges[e].end):
            assert pos[down] > pos[e]
            assert layer.properties(down)["upland_km2"] >= props["upland_km2"]
    # the Tigris-Euphrates system ends in the Shatt al-Arab, the largest outlet
    shatt = next(e for e in layer.ids if SHATT_AL_ARAB in data.reaches[e])
    assert data.reaches[shatt][-1] == SHATT_AL_ARAB
    assert layer.outflows(layer.edges[shatt].end) == ()
    assert layer.edges[shatt].end in data.outlets
    assert (
        max(layer.properties(e)["upland_km2"] for e in layer.ids)
        == (layer.properties(shatt)["upland_km2"])
    )
    mouth = sasanian_laea().inverse(np.array(layer.nodes[layer.edges[shatt].end]))[0]
    assert mouth == pytest.approx((48.46, 29.99), abs=0.1)
    upstream = {shatt}
    frontier = [layer.edges[shatt].start]
    while frontier:
        for e in layer.inflows(frontier.pop()):
            upstream.add(e)
            frontier.append(layer.edges[e].start)
    assert len(upstream) > 20  # Tigris, Euphrates, Karun, Diyala, Zab, ... all reach it


def test_etopo_relief(paths: DataPaths) -> None:
    src = Etopo2022()
    _need(*src.required_files(paths, "elevation", bbox=BBOX))
    r = load_raster(src.extract(paths, "elevation", BBOX, aggregate=4))
    assert r.grid.bounds == pytest.approx(BBOX)
    ctes, pers, damavand, gulf = r.sample([CTESIPHON, PERSEPOLIS, (52.11, 35.95), (51.0, 27.0)])
    assert 20 < ctes < 80  # the Mesopotamian floodplain
    assert 1500 < pers < 1800  # Marvdasht plain
    assert damavand > 3500  # 4' cells smooth the summit (5610 m)
    assert gulf < 0


def test_chelsa_period_files(paths: DataPaths) -> None:
    src = ChelsaTrace21k()
    for var in ("bio01", "bio12"):
        _need(*src.required_files(paths, var, [200.0, 700.0]))
    t = load_raster(src.extract(paths, "bio01", BBOX, [200.0, 700.0], aggregate=2))
    p = load_raster(src.extract(paths, "bio12", BBOX, [200.0, 700.0], aggregate=2))
    assert t.times == p.times == (250.0, 350.0, 450.0, 550.0, 650.0, 750.0)
    t_ctes, t_pers = t.sample([CTESIPHON, PERSEPOLIS], index=1)  # 350 CE
    p_ctes, p_pers = p.sample([CTESIPHON, PERSEPOLIS], index=1)
    assert 20 < t_ctes < 27
    assert 12 < t_pers < 20
    assert 50 < p_ctes < 400  # mm/yr
    assert 150 < p_pers < 600


def test_hyde_population_mass_is_conserved(paths: DataPaths) -> None:
    from eranshahr.data import GridProjector
    from eranshahr.mesh.backend import generate_mesh
    from eranshahr.mesh.spec import MeshSpec
    from eranshahr.space.projection import lonlat_box

    src = Hyde35()
    try:
        product = src.extract(paths, "population_density", BBOX, [300.0, 300.0])
    except ManualDownloadRequired as exc:
        pytest.skip(str(exc).splitlines()[0])
    r = load_raster(product)
    proj = sasanian_laea()
    mesh = generate_mesh(MeshSpec(lonlat_box(proj, BBOX, points_per_side=129), size=25_000.0))
    k = r.times.index(300.0) if r.times else 0
    values = np.nan_to_num(r.values[k].astype(np.float64))
    areas = cell_areas(r.grid.south, r.grid.dlat, r.grid.ny, r.grid.dlon)[:, None]
    persons = float((values * areas).sum())  # everything in the bbox = the domain
    field = GridProjector.build(mesh, proj, r.grid).project(values, density=True, fill=0.0)
    assert field.integrate() == pytest.approx(persons, rel=1e-3)
    assert 2e6 < persons < 5e7  # HYDE's 300 CE population of the box


def test_natural_earth_land(paths: DataPaths) -> None:
    src = NaturalEarth()
    _need(*src.required_files(paths, "land"))
    import shapely

    land = shapely.union_all(load_vector(src.extract(paths, "land", BBOX)).geometries)
    for site in (CTESIPHON, PERSEPOLIS, (45.0, 38.0)):  # Urmia counts as land
        assert land.contains(shapely.Point(site))
    for sea in ((51.0, 39.0), (51.0, 27.0), (57.0, 25.3)):  # Caspian, Gulf, Gulf of Oman
        assert not land.contains(shapely.Point(sea))


# ------------------------------------------------------------------ G2: the globe

WORLD = (-180.0, -90.0, 180.0, 90.0)


def test_etopo_60s_global_relief(paths: DataPaths) -> None:
    src = Etopo2022("60s")
    _need(*src.required_files(paths, "elevation", bbox=WORLD))
    r = load_raster(src.extract(paths, "elevation", WORLD, aggregate=5))
    assert r.grid.bounds == pytest.approx(WORLD, abs=1e-6)
    assert (r.grid.nx, r.grid.ny) == (4320, 2160)
    tibet, atlantic, ctes, pers, fiji_east = r.sample(
        [(88.0, 33.0), (-30.0, 30.0), CTESIPHON, PERSEPOLIS, (-179.5, -17.0)]
    )
    assert tibet > 4000
    assert atlantic < -2000
    assert 0 < ctes < 100
    assert 1200 < pers < 2200  # 5' cells mix the plain with the hills
    assert np.isfinite(fiji_east)
    across = load_raster(src.extract(paths, "elevation", (175.0, -20.0, 185.0, -15.0)))
    assert across.grid.bounds == pytest.approx((175.0, -20.0, 185.0, -15.0), abs=1e-6)
    assert not np.isnan(across.values).any()


def test_subgrid_terrain_from_etopo_60s(paths: DataPaths) -> None:
    from eranshahr.data.terrain import load_subgrid_terrain, subgrid_terrain

    src = Etopo2022("60s")
    _need(*src.required_files(paths, "elevation", bbox=WORLD))
    t = load_subgrid_terrain(subgrid_terrain(paths, WORLD, block=10))
    assert (t.grid.nx, t.grid.ny) == (2160, 1080)

    def at(lon: float, lat: float) -> tuple[float, float]:
        i = int((lon - t.grid.west) / t.grid.dlon)
        j = int((lat - t.grid.south) / t.grid.dlat)
        return float(t.flat_land[0][j, i]), float(t.above_sea[j, i])

    sawad, sawad_land = at(44.5, 32.5)  # the Mesopotamian alluvium
    zagros, _ = at(47.5, 33.5)  # the Zagros folds
    assert sawad > 0.95
    assert sawad_land == 1.0
    assert zagros < 0.75  # 60" cells (1.8 km) smooth the folds: 0.58 measured
    assert at(-30.0, 30.0)[1] == 0.0  # the Atlantic


def test_chelsa_global_mean_temperature_is_plausible(paths: DataPaths) -> None:
    src = ChelsaTrace21k()
    _need(*src.required_files(paths, "bio01", [0.0, 99.0]))
    r = load_raster(src.extract(paths, "bio01", WORLD, [0.0, 99.0], aggregate=10))
    assert r.times == (50.0,)
    g = r.grid
    w = cell_areas(g.south, g.dlat, g.ny, g.dlon)[:, None] * np.isfinite(r.values[0])
    mean = float(np.nansum(r.values[0] * w) / w.sum())
    covered = float(w.sum() / (4 * np.pi * 6_371_007.2**2))
    assert covered > 0.95  # CHELSA's grid stops at 84 N
    assert 12.0 < mean < 16.0  # pre-industrial global mean surface air temperature ~13.7 C
    for var in ("bio12", "bio18", "bio19"):
        _need(*src.required_files(paths, var, [0.0, 99.0]))
    p = load_raster(src.extract(paths, "bio12", WORLD, [0.0, 99.0], aggregate=10)).values[0]
    warm = load_raster(src.extract(paths, "bio18", WORLD, [0.0, 99.0], aggregate=10)).values[0]
    cold = load_raster(src.extract(paths, "bio19", WORLD, [0.0, 99.0], aggregate=10)).values[0]
    ok = np.isfinite(p) & np.isfinite(warm) & np.isfinite(cold)
    assert np.all(warm[ok] >= 0)
    # a quarter holds at most the year's rain, except in a few hyper-arid cells where the
    # CHELSA files disagree (measured: bio18 > bio12 in 0.13% of the 5' cells, median
    # bio12 20 mm; bio19 in 0.005%); the warmest and coldest quarters may also overlap
    assert np.mean(warm[ok] > p[ok] * 1.001 + 1.0) < 0.005
    assert np.mean(cold[ok] > p[ok] * 1.001 + 1.0) < 0.005
    assert np.mean(warm[ok] + cold[ok] > p[ok] * 1.001 + 1.0) < 0.01
    beijing, rome = (116.0, 40.0), (12.5, 41.9)
    as_raster = load_raster(src.extract(paths, "bio18", WORLD, [0.0, 99.0], aggregate=10))
    cold_r = load_raster(src.extract(paths, "bio19", WORLD, [0.0, 99.0], aggregate=10))
    assert as_raster.sample([beijing])[0] > 5 * cold_r.sample([beijing])[0]  # summer monsoon
    assert cold_r.sample([rome])[0] > as_raster.sample([rome])[0]  # winter rains


def test_hydrorivers_global(paths: DataPaths) -> None:
    from eranshahr.data.sources.hydrorivers import HYDRORIVERS_REGIONS

    src = HydroRivers(HYDRORIVERS_REGIONS)
    _need(*src.required_files(paths, "reaches"))
    table = load_vector(src.extract(paths, "reaches", WORLD, min_upland_km2=1000.0))
    ids = table["HYRIV_ID"]
    assert len(np.unique(ids)) == len(ids)
    assert table["UPLAND_SKM"].max() > 5.5e6  # the Amazon's outlet
    assert len(table) > 100_000


def test_natural_earth_lakes(paths: DataPaths) -> None:
    import shapely

    src = NaturalEarth()
    _need(*src.required_files(paths, "lakes"))
    lakes = shapely.union_all(load_vector(src.extract(paths, "lakes", WORLD)).geometries)
    assert lakes.contains(shapely.Point(33.0, -1.0))  # Lake Victoria
    assert lakes.contains(shapely.Point(45.5, 37.7))  # Lake Urmia (alkaline)
    assert not lakes.contains(shapely.Point(32.6, 22.6))  # Lake Nasser is a reservoir


def test_hyde_world_population_year_0_is_conserved_on_a_global_mesh(paths: DataPaths) -> None:
    from eranshahr.data import GridProjector
    from eranshahr.mesh.sphere import icosphere

    src = Hyde35()
    try:
        product = src.extract(paths, "population_density", WORLD, [0.0, 200.0])
    except ManualDownloadRequired as exc:
        pytest.skip(str(exc).splitlines()[0])
    r = load_raster(product)
    assert r.times is not None
    values = np.nan_to_num(r.values[r.times.index(0.0)].astype(np.float64))
    areas = cell_areas(r.grid.south, r.grid.dlat, r.grid.ny, r.grid.dlon)[:, None]
    persons = float((values * areas).sum())
    mesh = icosphere(6)  # 40,962 nodes, ~120 km
    projector = GridProjector.build(mesh, None, r.grid, method="centres")  # type: ignore[arg-type]
    field = projector.project(values, density=True, fill=0.0)
    assert field.integrate() == pytest.approx(persons, rel=1e-3)
    assert 1e8 < persons < 4e8  # HYDE's world population at "0 AD"


def test_reba_city_seeds_year_1(paths: DataPaths) -> None:
    src = Reba2016()
    _need(*src.required_files(paths, "city_seeds"))
    product = src.extract(paths, "city_seeds", (-180.0, -90.0, 180.0, 90.0), (0.0, 200.0))
    table = load_vector(product)
    names = {m["name"] for m in city_meta(product)}
    # measured: 49 seeds (21 Chandler, 28 Modelski; 13 same-name duplicates dropped), 8 east
    # of 90 E; Seleucia and Ctesiphon (5 km apart) both kept
    assert 40 <= len(table) <= 60
    assert {"Rome", "Luoyang", "Alexandria", "Seleucia", "Ctesiphon"} <= names
    assert sum(g.x > 90.0 for g in table.geometries) >= 5
    assert table["population"].min() > 0
