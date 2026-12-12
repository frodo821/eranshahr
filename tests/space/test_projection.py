"""LAEA projection: round trip, centring, and exact areas."""

import numpy as np
import pyproj
import pytest
import shapely
from numpy.typing import ArrayLike

from eranshahr.layers.base import Points, as_points
from eranshahr.space.projection import (
    SASANIAN_CENTER,
    SASANIAN_LONLAT_BOUNDS,
    Projection,
    ProjProjection,
    laea,
    lonlat_box,
    sasanian_laea,
)


def test_centre_maps_to_origin() -> None:
    proj = sasanian_laea()
    assert isinstance(proj, Projection)
    np.testing.assert_allclose(proj.forward(SASANIAN_CENTER), [[0.0, 0.0]], atol=1e-6)
    assert sasanian_laea() is proj


def test_round_trip_over_the_study_area() -> None:
    proj = sasanian_laea()
    rng = np.random.default_rng(0)
    lon0, lat0, lon1, lat1 = SASANIAN_LONLAT_BOUNDS
    ll = np.column_stack([rng.uniform(lon0, lon1, 1000), rng.uniform(lat0, lat1, 1000)])
    xy = proj.forward(ll)
    assert xy.shape == (1000, 2)
    np.testing.assert_allclose(proj.inverse(xy), ll, atol=1e-9)
    # x grows east, y grows north
    east = proj.forward([[51.0, 33.0]])[0]
    north = proj.forward([[50.0, 34.0]])[0]
    assert east[0] > 0
    assert abs(east[1]) < 2e3
    assert north[1] > 0
    assert abs(north[0]) < 1e-6


class Identity:
    """Records the lon/lat ring lonlat_box builds, without projecting it."""

    crs = "identity"

    def forward(self, lonlat: ArrayLike) -> Points:
        return as_points(lonlat)

    def inverse(self, xy: ArrayLike) -> Points:
        return as_points(xy)


def test_areas_are_exact() -> None:
    proj = sasanian_laea()
    geod = pyproj.Geod(ellps="WGS84")
    for box in [(44.0, 33.0, 45.0, 34.0), (38.0, 25.0, 40.0, 27.0), (60.0, 38.0, 62.0, 40.0)]:
        ring_ll = lonlat_box(Identity(), box, points_per_side=200)
        area_geod, _ = geod.polygon_area_perimeter(ring_ll[:, 0], ring_ll[:, 1])
        area_xy = shapely.Polygon(lonlat_box(proj, box, points_per_side=200)).area
        assert area_xy == pytest.approx(abs(area_geod), rel=1e-6)


def test_lonlat_box_is_a_ccw_ring() -> None:
    ring = lonlat_box(sasanian_laea(), points_per_side=8)
    assert len(ring) == 4 * 7
    poly = shapely.Polygon(ring)
    assert poly.is_valid
    assert poly.exterior.is_ccw
    # roughly 2200 km x 1700 km
    xmin, ymin, xmax, ymax = poly.bounds
    assert 2.0e6 < xmax - xmin < 2.5e6
    assert 1.5e6 < ymax - ymin < 1.8e6


def test_validation() -> None:
    with pytest.raises(ValueError, match="not a projected"):
        ProjProjection("EPSG:4326")
    with pytest.raises(ValueError, match="metres"):
        ProjProjection("+proj=laea +lat_0=33 +lon_0=50 +units=ft")
    with pytest.raises(ValueError, match="latitude"):
        sasanian_laea().forward([[50.0, 95.0]])
    with pytest.raises(ValueError, match="centre"):
        laea(200.0, 0.0)
    with pytest.raises(ValueError, match="bounds"):
        lonlat_box(sasanian_laea(), (40.0, 30.0, 39.0, 31.0))


def test_crs_round_trips_through_its_definition() -> None:
    proj = sasanian_laea()
    again = ProjProjection(proj.crs)
    np.testing.assert_array_equal(again.forward([[45.0, 30.0]]), proj.forward([[45.0, 30.0]]))
    assert again == proj
