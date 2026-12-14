"""The study-area builder end to end on a synthetic world: Natural Earth coast and land,
HydroRIVERS + GRWL rivers, ETOPO, CHELSA and HYDE, on both mesh backends."""

import warnings
from pathlib import Path

import numpy as np
import pytest
import shapely

from eranshahr.data import (
    DataPaths,
    HistoricalLayer,
    ManualDownloadRequired,
    RestrictedDataWarning,
    StudyAreaConfig,
    blend_layers,
    build_study_area,
    check_export,
)
from eranshahr.data.coast import COAST_TAG, land_fraction_field, sanitize_constraints
from eranshahr.data.grid import cell_areas
from eranshahr.data.sources import etopo
from eranshahr.data.study_area import POPULATION_LOWER, POPULATION_UPPER
from eranshahr.data.synthetic import (
    SyntheticReach,
    write_chelsa,
    write_etopo_tile,
    write_grwl,
    write_hyde,
    write_hydrorivers,
    write_naturalearth,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.river import RIVER_TAG
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import ConstraintCurve, rectangle_mesh
from eranshahr.space.projection import laea

BBOX = (44.0, 29.0, 48.0, 33.0)
PROJ = laea(46.0, 31.0)
SEA = shapely.Polygon([(45.5, 28.0), (49.0, 28.0), (49.0, 31.5)])  # the south-east corner
HYDE_RES = 1 / 12
HYDE_YEARS = [100, 200, 300, 400]

REACHES = [
    SyntheticReach(1, 3, [(44.2, 32.8), (44.8, 32.2), (45.5, 31.5)], 20_000, 100.0),
    SyntheticReach(2, 3, [(45.0, 32.9), (45.3, 32.2), (45.5, 31.5)], 15_000, 50.0),
    SyntheticReach(3, 4, [(45.5, 31.5), (45.8, 31.3), (46.0, 31.0)], 40_000, 160.0),
    SyntheticReach(4, 0, [(46.0, 31.0), (46.5, 30.5), (47.0, 29.9)], 41_000, 170.0),
]


def _population(lon: np.ndarray, lat: np.ndarray, year: float) -> np.ndarray:
    return (1 + year / 100) * (5 + 20 * np.exp(-((lon - 45.5) ** 2 + (lat - 31.5) ** 2)))


def _world(root: Path, *, hyde: bool = True) -> DataPaths:
    paths = DataPaths.under(root)
    land = shapely.box(42.0, 27.0, 50.0, 35.0).difference(SEA)
    coast = shapely.LineString([(45.5, 28.0), (49.0, 31.5)])
    write_naturalearth(paths, coastline=[coast], land=[land])
    write_hydrorivers(paths, REACHES)
    t = np.linspace(0, 1, 100)
    write_grwl(paths, BBOX, lon=46.0 + 1.0 * t, lat=31.0 - 1.1 * t, width_m=np.full(100, 400.0))
    res = 15.0 / 180
    for tile in etopo.tiles_for(BBOX):
        lat_n, lon_w = int(tile[1:3]), int(tile[4:7])
        lon = lon_w + res * (np.arange(180) + 0.5)
        lat = lat_n - res * (np.arange(180) + 0.5)
        glon, glat = np.meshgrid(lon, lat)
        write_etopo_tile(paths, tile, 100.0 * (glat - 29.0) + 10.0 * (glon - 44.0))
    lon = 43.0 + 0.05 * (np.arange(120) + 0.5)
    lat = 34.0 - 0.05 * (np.arange(120) + 0.5)
    glon, glat = np.meshgrid(lon, lat)
    for n in (2, 3, 4, 5):
        write_chelsa(paths, "bio01", n, 30.0 - (glat - 29.0) + n, west=43.0, north=34.0, res=0.05)
        write_chelsa(paths, "bio12", n, 100.0 * (glat - 28.0) + n, west=43.0, north=34.0, res=0.05)
    if hyde:
        lon = 43.0 + HYDE_RES * (np.arange(72) + 0.5)
        lat = 34.0 - HYDE_RES * (np.arange(72) + 0.5)
        glon, glat = np.meshgrid(lon, lat)
        rows_south = 34.0 - HYDE_RES * np.arange(1, 73)
        cell_km2 = np.array([cell_areas(s, HYDE_RES, 1, HYDE_RES)[0] for s in rows_south]) / 1e6
        for variant, factor in (("base", 1.0), ("lower", 0.5), ("upper", 2.0)):
            pop = np.stack([factor * _population(glon, glat, y) for y in HYDE_YEARS])
            write_hyde(
                paths,
                variant,
                "population_density",
                HYDE_YEARS,
                pop,
                west=43.0,
                north=34.0,
                res=HYDE_RES,
                units="inhabitants/km2",
            )
            frac = np.stack([np.full_like(glon, 0.1 + y / 4000) for y in HYDE_YEARS])
            write_hyde(
                paths,
                variant,
                "cropland",
                HYDE_YEARS,
                frac * cell_km2[:, None],
                west=43.0,
                north=34.0,
                res=HYDE_RES,
                units="km2",
            )
            write_hyde(
                paths,
                variant,
                "total_irrigated",
                HYDE_YEARS,
                0.5 * frac * cell_km2[:, None],
                west=43.0,
                north=34.0,
                res=HYDE_RES,
                units="km2",
            )
    return paths


def _config(backend: str) -> StudyAreaConfig:
    return StudyAreaConfig(
        name=f"synthetic-{backend}",
        bbox=BBOX,
        projection=PROJ,
        period=(200.0, 300.0),
        backend=backend,
        fine_size=8_000.0,
        coarse_size=30_000.0,
        transition=40_000.0,
        builtin_size=20_000.0,
        boundary_points_per_side=33,
        river_min_upland_km2=10_000,
        river_constraint_upland_km2=30_000,
        coast_simplify=1_000.0,
        coast_min_length=20_000.0,
        chelsa_aggregate=2,
        etopo_aggregate=2,
    )


@pytest.mark.parametrize("backend", ["builtin", "gmsh"])
def test_build_study_area(backend: str, tmp_path: Path) -> None:
    if backend == "gmsh":
        pytest.importorskip("eranshahr_gmsh")
    paths = _world(tmp_path)
    config = _config(backend)
    area = build_study_area(config, paths)
    mesh = area.mesh
    tags = [c.tag for c in area.spec.constraints]
    if backend == "gmsh":
        assert COAST_TAG in tags
        assert RIVER_TAG in tags
        assert not any("dropped" in n for n in area.notes)
        # the embedded coast passes through mesh nodes; the mesh is finer there
        coast = next(c for c in area.spec.constraints if c.tag == COAST_TAG)
        d = np.min(np.linalg.norm(mesh.nodes[:, None] - coast.points[None, ::5], axis=2), axis=0)
        assert np.max(d) < 1e-6
    else:
        assert tags == []
        assert any("builtin" in n and "constraints" in n for n in area.notes)
    assert set(area.layers) >= {
        "elevation",
        "temperature",
        "precipitation",
        "population_density",
        POPULATION_LOWER,
        POPULATION_UPPER,
        "cropland_fraction",
        "irrigated_fraction",
        "land_fraction",
    }
    lonlat = PROJ.inverse(mesh.nodes)
    # elevation: linear in lon/lat, reproduced at the nodes (degrees -> metres done right)
    elev = area.layers["elevation"].sample(250.0, mesh.nodes).values
    expected = 100.0 * (lonlat[:, 1] - 29.0) + 10.0 * (lonlat[:, 0] - 44.0)
    inner = (
        (lonlat[:, 0] > 44.3)
        & (lonlat[:, 0] < 47.7)
        & (lonlat[:, 1] > 29.3)
        & (lonlat[:, 1] < 32.7)
    )
    assert np.max(np.abs(elev - expected)[inner]) < 5.0
    # CHELSA: IDs 3, 4 (200-399) dated mid-century; earlier times hold the 250 snapshot
    prec = area.layers["precipitation"]
    assert isinstance(prec, HistoricalLayer)
    assert tuple(prec.times) == (250.0, 350.0)
    np.testing.assert_array_equal(
        prec.sample(200.0, mesh.nodes).values, prec.sample(250.0, mesh.nodes).values
    )
    p250 = prec.sample(250.0, mesh.nodes).values
    np.testing.assert_allclose(p250[inner], 100.0 * (lonlat[inner, 1] - 28.0) + 3, atol=4.0)
    # HYDE: mass conservation of the population density (persons inside the domain)
    pop = area.layers["population_density"]
    assert isinstance(pop, HistoricalLayer)
    assert pop.unit == "m-2"
    domain = shapely.Polygon(area.spec.outer)
    lon = 43.0 + HYDE_RES * (np.arange(72) + 0.5)
    lat = 34.0 - HYDE_RES * (np.arange(72) + 0.5)
    glon, glat = np.meshgrid(lon, lat)
    xy = PROJ.forward(np.column_stack([glon.ravel(), glat.ravel()]))
    inside = shapely.contains_xy(domain, xy[:, 0], xy[:, 1]).reshape(glon.shape)
    km2 = (
        np.array(
            [cell_areas(34.0 - HYDE_RES * (j + 1), HYDE_RES, 1, HYDE_RES)[0] for j in range(72)]
        )
        / 1e6
    )
    for year in (200.0, 300.0):
        persons = float((_population(glon, glat, year) * km2[:, None])[inside].sum())
        total = MeshField.from_layer(pop, mesh, year).integrate()
        assert total == pytest.approx(persons, rel=5e-3)
    with pytest.raises(ValueError, match="outside"):
        pop.sample(50.0, mesh.nodes[:1])  # HYDE never extrapolates
    # cropland fraction: an area share of each cell, a fraction on the mesh
    crop = area.layers["cropland_fraction"].sample(300.0, mesh.nodes).values
    np.testing.assert_allclose(crop, 0.1 + 300 / 4000, rtol=2e-3)
    # land fraction: 0 in the sea, 1 inland; integral = land area
    lf_layer = area.layers["land_fraction"]
    lf = lf_layer.sample(250.0, mesh.nodes).values
    assert MeshField.from_layer(lf_layer, mesh, 250.0).integrate() == pytest.approx(
        area.land.area, rel=1e-9
    )
    coast_xy = shapely.LineString(PROJ.forward(np.array(SEA.exterior.coords)))
    far = shapely.distance(coast_xy, shapely.points(mesh.nodes)) > 1.5 * config.builtin_size
    sea_nodes = shapely.contains_xy(SEA, lonlat[:, 0], lonlat[:, 1])
    assert np.any(far & sea_nodes)
    np.testing.assert_allclose(lf[far & sea_nodes], 0.0, atol=1e-5)
    np.testing.assert_allclose(lf[far & ~sea_nodes], 1.0, atol=1e-5)  # cut round-off
    # rivers: modern network, GRWL width on the main stem, hydraulic elsewhere
    rivers = area.features["rivers"]
    assert len(rivers.ids) == 3
    data = area.feature_data["rivers"]
    main = feature_id("river", "4")
    from_grwl = data.width_from_grwl[main]  # reaches 3 + 4; GRWL covers reach 4
    assert from_grwl.any()
    assert not from_grwl.all()
    np.testing.assert_allclose(data.layer.profile(main).width[from_grwl], 400.0)
    # provenance carries the licence of each layer
    prov = area.layers["population_density"].sample(250.0, mesh.nodes[:1]).provenance_at(0)
    assert "licence CC-BY-4.0" in prov.origin.detail
    assert "HYDE 3.5 base" in prov.origin.detail
    spdx = {lic.spdx for lic in area.licences}
    assert spdx == {
        "CC0-1.0",
        "CC-BY-SA-4.0",
        "CC-BY-4.0",
        "LicenseRef-HydroSHEDS-v1",
        "LicenseRef-PublicDomain-NaturalEarth",
    }
    with pytest.warns(RestrictedDataWarning):
        check_export({"rivers": data})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_export({"layers": area.layers})
    # second build: same mesh from the cache, same fields
    again = build_study_area(config, paths)
    assert again.mesh_path == area.mesh_path
    np.testing.assert_array_equal(again.mesh.nodes, mesh.nodes)
    np.testing.assert_array_equal(
        again.layers["precipitation"].sample(300.0, mesh.nodes).values,
        prec.sample(300.0, mesh.nodes).values,
    )
    lower, upper = area.layers[POPULATION_LOWER], area.layers[POPULATION_UPPER]
    assert isinstance(lower, HistoricalLayer)
    assert isinstance(upper, HistoricalLayer)
    mid = blend_layers("population_density", lower, upper, 0.5)
    np.testing.assert_allclose(
        mid.sample(300.0, mesh.nodes).values,
        1.25 * pop.sample(300.0, mesh.nodes).values,
        rtol=1e-6,
    )


def test_missing_hyde(tmp_path: Path) -> None:
    paths = _world(tmp_path, hyde=False)
    config = _config("builtin")
    with pytest.raises(ManualDownloadRequired, match=r"10\.24416/UU01-F45D44"):
        build_study_area(config, paths)
    area = build_study_area(config, paths, missing="skip")
    assert "population_density" not in area.layers
    assert "elevation" in area.layers
    assert any(m.startswith("population_density") for m in area.missing)


def test_land_fraction_and_sanitize() -> None:
    mesh = rectangle_mesh((0.0, 0.0, 4.0, 4.0), 8, 8)
    land = shapely.box(0.0, 0.0, 2.0, 4.0)
    frac = land_fraction_field(mesh, land)
    assert frac.integrate() == pytest.approx(8.0)
    assert np.all((frac.values >= 0) & (frac.values <= 1))
    np.testing.assert_allclose(frac.values[mesh.nodes[:, 0] < 1.5], 1.0, rtol=1e-12)
    np.testing.assert_allclose(frac.values[mesh.nodes[:, 0] > 2.5], 0.0, atol=1e-12)
    outer = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    a = ConstraintCurve("a", [(1.0, 1.0), (9.0, 9.0)])
    b = ConstraintCurve("b", [(1.0, 9.0), (9.0, 1.0)])  # crosses a
    c = ConstraintCurve("c", [(2.0, 1.0), (4.0, 1.0)])
    kept, notes = sanitize_constraints([a, b, c], outer, min_size=0.5)
    assert [k.tag for k in kept] == ["a", "c"]
    assert len(notes) == 1
    assert "b" in notes[0]


def test_build_study_area_on_a_sphere_patch(tmp_path: Path) -> None:
    """G1: the same study area lifted onto the sphere: the same triangles, layers
    projected onto the patch under their own cache keys, totals as on the plane."""
    from dataclasses import replace

    from eranshahr.mesh.fields import MeshField

    paths = _world(tmp_path)
    config = _config("builtin")
    plane = build_study_area(config, paths)
    sphere = build_study_area(replace(config, geometry="sphere"), paths)
    assert sphere.mesh.is_sphere
    assert sphere.mesh.chart is not None
    assert np.array_equal(sphere.mesh.triangles, plane.mesh.triangles)
    assert sphere.projection is not config.projection
    assert sphere.projection.crs == sphere.mesh.crs
    assert plane.projection is config.projection
    # the same source products; the projected fields are cached under the lifted mesh's
    # key, so a planar rebuild still finds (and equals) its own
    assert sphere.products == plane.products
    assert sphere.mesh_path == plane.mesh_path
    rebuilt = build_study_area(config, paths)
    for name in plane.layers:
        a = plane.layers[name].values(250.0, plane.mesh.nodes)
        assert np.array_equal(rebuilt.layers[name].values(250.0, rebuilt.mesh.nodes), a), name
    for name in ("population_density", "cropland_fraction", "land_fraction"):
        ip = MeshField(plane.mesh, plane.layers[name].values(250.0, plane.mesh.nodes)).integrate()
        sm = sphere.mesh
        vs = sphere.layers[name].values(250.0, sm.sample_points)
        assert MeshField(sm, vs).integrate() == pytest.approx(ip, rel=1e-4), name
    with pytest.raises(ValueError, match="geometry"):
        replace(config, geometry="torus")  # type: ignore[arg-type]
