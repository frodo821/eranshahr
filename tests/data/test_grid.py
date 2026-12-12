"""Lon/lat rasters and their projection onto planar meshes."""

import numpy as np
import pyproj
import pytest

from eranshahr.data import GeoRaster, GridProjector, GridSpec
from eranshahr.data.grid import cell_areas
from eranshahr.mesh.backend import generate_mesh
from eranshahr.mesh.spec import Mesh, MeshSpec
from eranshahr.space.projection import ProjProjection, laea, lonlat_box

BOX = (44.0, 30.0, 46.0, 32.0)
LAEA = laea(45.0, 31.0)
GRID = GridSpec(43.5, 29.5, 0.1, 0.1, 30, 30)
FINE = GridSpec(43.5, 29.5, 0.02, 0.02, 150, 150)
"""Cells much smaller than the 15 km mesh, as the centre rule needs."""


def _mesh(projection: ProjProjection, h: float = 15_000.0) -> Mesh:
    return generate_mesh(MeshSpec(lonlat_box(projection, BOX, points_per_side=81), size=h))


def _cell_centres(grid: GridSpec) -> tuple[np.ndarray, np.ndarray]:
    lon = grid.west + grid.dlon * (np.arange(grid.nx) + 0.5)
    lat = grid.south + grid.dlat * (np.arange(grid.ny) + 0.5)
    return np.meshgrid(lon, lat)


def test_geo_raster_orientation_crop_and_aggregate() -> None:
    north_up = np.arange(12, dtype=np.float32).reshape(3, 4)  # row 0 is the north
    r = GeoRaster.from_north_up(north_up, west=10.0, north=3.0, dlon=1.0, dlat=1.0)
    assert r.grid == GridSpec(10.0, 0.0, 1.0, 1.0, 4, 3)
    assert r.sample([(10.5, 2.5)])[0] == 0.0  # north-west cell
    assert r.sample([(10.5, 0.5)])[0] == 8.0  # south-west cell
    assert np.isnan(r.sample([(9.0, 0.5)])[0])
    c = r.crop((11.2, 0.2, 12.8, 1.8))
    assert c.grid == GridSpec(11.0, 0.0, 1.0, 1.0, 2, 2)
    np.testing.assert_array_equal(c.values[0], [[9, 10], [5, 6]])
    a = r.crop((10.0, 0.0, 14.0, 2.0)).aggregate(2)
    assert a.grid == GridSpec(10.0, 0.0, 2.0, 2.0, 2, 1)
    np.testing.assert_allclose(a.values[0], [[(8 + 9 + 4 + 5) / 4, (10 + 11 + 6 + 7) / 4]])
    with_nan = GeoRaster(GridSpec(0, 0, 1, 1, 2, 2), [[1.0, np.nan], [np.nan, np.nan]])
    assert with_nan.aggregate(2).values[0, 0, 0] == 1.0
    # window alignment widens to whole blocks counted from the grid origin
    assert GridSpec(0, 0, 1, 1, 10, 10).window((3.5, 3.5, 4.5, 4.5), align=2) == (2, 2, 6, 6)


def test_cell_areas_are_ellipsoidal() -> None:
    geod = pyproj.Geod(ellps="WGS84")
    areas = cell_areas(30.0, 0.5, 4, 0.25)
    for j, a in enumerate(areas):
        s = 30.0 + 0.5 * j
        exact, _ = geod.polygon_area_perimeter([0, 0.25, 0.25, 0], [s, s, s + 0.5, s + 0.5])
        # Geod's polygon has geodesic (not parallel) edges: equal to ~4e-7
        assert a == pytest.approx(abs(exact), rel=2e-6)


@pytest.mark.parametrize("method", ["exact", "centres"])
def test_constant_and_linear_fields_survive_projection(method: str) -> None:
    mesh = _mesh(LAEA)
    proj = GridProjector.build(mesh, LAEA, FINE, method=method)  # type: ignore[arg-type]
    assert proj.method == method
    const = proj.project(np.full((150, 150), 7.5), density=False)
    np.testing.assert_allclose(const.values, 7.5, rtol=1e-12)
    # a field equal to latitude: degrees are not metres, so nodes must get their own
    # (inverse-projected) latitude, to within the cell size and the hat-function width
    _lon, lat = _cell_centres(FINE)
    field = proj.project(lat, density=False)
    node_lat = LAEA.inverse(mesh.nodes)[:, 1]
    error = np.abs(field.values - node_lat)
    # lumped projection: O(h) bias at the boundary (one-sided hats), small inside
    assert np.max(error) < 0.1
    assert np.max(np.delete(error, mesh.boundary_nodes)) < 0.02


@pytest.mark.parametrize("method", ["exact", "centres"])
@pytest.mark.parametrize("projection", ["laea", "plate_carree"])
def test_density_projection_conserves_totals(method: str, projection: str) -> None:
    proj = LAEA if projection == "laea" else ProjProjection("+proj=eqc +lon_0=45 +units=m")
    mesh = _mesh(proj)
    lon, lat = _cell_centres(FINE)
    density = 1e-4 * (1 + np.sin(lon * 3) * np.cos(lat * 2)) ** 2  # persons per m²
    true = cell_areas(FINE.south, FINE.dlat, FINE.ny, FINE.dlon)[:, None]
    inside = (lon > BOX[0]) & (lon < BOX[2]) & (lat > BOX[1]) & (lat < BOX[3])
    expected = float((density * true)[inside].sum())
    gp = GridProjector.build(mesh, proj, FINE, method=method)  # type: ignore[arg-type]
    field = gp.project(density, density=True, fill=0.0)
    assert field.integrate() == pytest.approx(expected, rel=2e-4)
    assert np.all(field.values >= 0)


def test_missing_data() -> None:
    mesh = _mesh(LAEA)
    gp = GridProjector.build(mesh, LAEA, GRID)
    vals = np.full((30, 30), 3.0)
    vals[:, :15] = np.nan  # no data in the west half
    with pytest.raises(ValueError, match="fill"):
        gp.project(vals, density=False)
    field = gp.project(vals, density=False, fill=-1.0)
    lon = LAEA.inverse(mesh.nodes)[:, 0]
    np.testing.assert_array_equal(field.values[lon < 44.75], -1.0)  # no data under the hat
    np.testing.assert_allclose(field.values[lon > 45.05], 3.0)  # the mean of the data there
    with pytest.raises(ValueError, match="fill"):
        gp.project(vals, density=True)
    total = gp.project(vals, density=True, fill=0.0).integrate()
    assert total > 0


def test_auto_method_and_mismatched_grid() -> None:
    mesh = _mesh(LAEA, h=30_000.0)
    assert GridProjector.build(mesh, LAEA, GRID).method == "exact"
    with pytest.raises(ValueError, match="slice"):
        GridProjector.build(mesh, LAEA, GRID).project(np.zeros((3, 3)), density=False)
