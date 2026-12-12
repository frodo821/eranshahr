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
from eranshahr.data.sources import ChelsaTrace21k, Etopo2022, Hyde35, HydroRivers, NaturalEarth
from eranshahr.data.sources.base import load_raster, load_vector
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
