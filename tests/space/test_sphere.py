"""G1: the authalic sphere (``space.sphere``) and the gnomonic charts (``space.chart``)."""

from __future__ import annotations

import math

import numpy as np
import pyproj
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eranshahr.space.chart import (
    CUBE_FACES,
    ChartProjection,
    CubeAtlas,
    GnomonicChart,
    PlaneAtlas,
)
from eranshahr.space.sphere import (
    R_Q,
    arc_length,
    authalic_latitude,
    central_angle,
    geodetic_latitude,
    lonlat_to_unit,
    spherical_polygon_area,
    spherical_triangle_area,
    unit_to_lonlat,
)

# -- authalic sphere ---------------------------------------------------------------------


def test_authalic_radius_matches_proj() -> None:
    """R_Q is the WGS 84 authalic radius: the sphere with the ellipsoid's surface area
    (510,065,621.724 km²), whose radius PROJ's ``+R_A`` uses."""
    assert 4 * math.pi * R_Q**2 == pytest.approx(510_065_621.724e6, rel=1e-11)
    # with +R_A, one radian of longitude on the equator is R_Q metres
    t = pyproj.Transformer.from_crs(
        "EPSG:4326", "+proj=eqc +ellps=WGS84 +R_A +units=m", always_xy=True
    )
    x, _ = t.transform(math.degrees(1.0), 0.0)
    assert x == pytest.approx(R_Q, rel=1e-10)  # (PROJ: a series for R_A)


def test_authalic_latitude_is_equal_area() -> None:
    """A latitude band's area on the ellipsoid equals the authalic band's on R_Q."""
    geod = pyproj.Geod(ellps="WGS84")
    for lo, hi in [(0.0, 10.0), (25.0, 40.0), (60.0, 89.0), (-45.0, -30.0)]:
        # edges along the parallels (dense, so the geodesics between points follow them)
        t = np.linspace(0.0, 1.0, 1001)
        lons = np.concatenate([t, t[::-1]])
        lats = np.concatenate([np.full_like(t, lo), np.full_like(t, hi)])
        true = abs(geod.polygon_area_perimeter(lons, lats)[0])
        b0, b1 = np.radians(authalic_latitude([lo, hi]))
        sphere = R_Q**2 * math.radians(1.0) * (math.sin(b1) - math.sin(b0))
        assert sphere == pytest.approx(true, rel=1e-7)


@given(st.floats(-90.0, 90.0))
def test_authalic_latitude_round_trip(lat: float) -> None:
    back = geodetic_latitude(authalic_latitude(lat))
    assert float(back) == pytest.approx(lat, abs=1e-9)


def test_authalic_latitude_near_the_poles() -> None:
    """The conversions work in colatitude near the poles: the round trip holds to
    round-off up to 90° (the latitude form lost ~2e-7° at 89.999999°), β is strictly
    inside (-90, 90) for every latitude that is."""
    lat = np.concatenate([90.0 - np.logspace(-13, 0, 2000), [89.999999, 89.9999999]])
    for sign in (1.0, -1.0):
        x = sign * lat
        beta = authalic_latitude(x)
        assert np.all(np.abs(beta) < 90.0)
        assert np.abs(geodetic_latitude(beta) - x).max() < 1e-12
    assert authalic_latitude(90.0) == 90.0
    assert geodetic_latitude(-90.0) == -90.0


def test_authalic_latitude_unchanged_below_45() -> None:
    """Below 45° the original latitude form is kept bit for bit (values recorded from it)."""
    assert float(authalic_latitude(30.0)) == 29.888997034459564
    assert float(geodetic_latitude(29.888997034459564)) == pytest.approx(30.0, abs=1e-12)
    assert float(authalic_latitude(-44.0)) == -43.87178954435672


def test_authalic_latitude_fixed_points() -> None:
    assert np.allclose(authalic_latitude([-90.0, 0.0, 90.0]), [-90.0, 0.0, 90.0], atol=1e-12)


@given(st.floats(-180.0, 180.0, exclude_max=True), st.floats(-89.9, 89.9))
def test_lonlat_unit_round_trip(lon: float, lat: float) -> None:
    u = lonlat_to_unit([[lon, lat]])
    assert np.linalg.norm(u[0]) == pytest.approx(1.0, abs=1e-15)
    back = unit_to_lonlat(u)[0]
    assert back[1] == pytest.approx(lat, abs=1e-9)
    assert (back[0] - lon + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=1e-9)


def test_central_angle_and_arc_length() -> None:
    a = lonlat_to_unit([[0.0, 0.0]], authalic=False)
    b = lonlat_to_unit([[90.0, 0.0]], authalic=False)
    assert float(central_angle(a, b)[0]) == pytest.approx(math.pi / 2)
    assert float(arc_length(a, -a)[0]) == pytest.approx(math.pi * R_Q)
    # tiny angles keep their precision (atan2 form)
    c = lonlat_to_unit([[1e-7, 0.0]], authalic=False)
    assert float(arc_length(a, c)[0]) == pytest.approx(math.radians(1e-7) * R_Q, rel=1e-9)


def test_spherical_areas() -> None:
    x, y, z = np.eye(3)
    octant = spherical_triangle_area(x[None], y[None], z[None])[0]
    assert octant == pytest.approx(math.pi / 2)
    ring = np.array([[x, y, z]])
    assert spherical_polygon_area(ring)[0] == pytest.approx(math.pi / 2)
    # clockwise is negative
    assert spherical_polygon_area(ring[:, ::-1])[0] == pytest.approx(-math.pi / 2)


# -- gnomonic charts ---------------------------------------------------------------------


@given(st.floats(-180.0, 180.0), st.floats(-89.0, 89.0), st.floats(0.0, 55.0), st.floats(0, 360))
def test_gnomonic_round_trip(lon: float, lat: float, theta: float, azimuth: float) -> None:
    """from_plane(to_plane(p)) = p for every point the chart covers."""
    chart = GnomonicChart.tangent((lon, lat))
    c = chart.centre_vector
    e, n = chart.basis[0], chart.basis[1]
    t, a = math.radians(theta), math.radians(azimuth)
    p = math.cos(t) * c + math.sin(t) * (math.cos(a) * e + math.sin(a) * n)
    xy = chart.to_plane(p[None])
    assert np.hypot(*xy[0]) == pytest.approx(R_Q * math.tan(t), rel=1e-9, abs=1e-6)
    assert np.allclose(chart.from_plane(xy)[0], p, atol=1e-14)


def test_gnomonic_outside_the_cover_raises() -> None:
    chart = GnomonicChart.face(0)
    inside = lonlat_to_unit([[59.0, 0.0]], authalic=False)
    outside = lonlat_to_unit([[61.0, 0.0], [0.0, 70.0]], authalic=False)
    assert chart.covers(inside).all()
    assert not chart.covers(outside).any()
    with pytest.raises(ValueError, match="outside the chart"):
        chart.to_plane(outside)
    with pytest.raises(ValueError, match="cube faces"):
        GnomonicChart.face(6)


def test_gnomonic_straight_lines_are_geodesics() -> None:
    chart = GnomonicChart.tangent((50.0, 33.0))
    a, b = lonlat_to_unit([[40.0, 25.0], [60.0, 40.0]])
    normal = np.cross(a, b)
    xa, xb = chart.to_plane(np.array([a, b]))
    line = xa + np.linspace(0, 1, 11)[:, None] * (xb - xa)
    assert np.abs(chart.from_plane(line) @ normal).max() < 1e-14


def test_gnomonic_scale_and_area_density() -> None:
    chart = GnomonicChart.tangent((10.0, 20.0))
    rng = np.random.default_rng(1)
    xy = rng.uniform(-3e6, 3e6, (50, 2))
    r = np.hypot(*xy.T)
    theta = np.arctan(r / R_Q)
    s = chart.scale(xy)
    assert np.allclose(s[:, 0], 1 / np.cos(theta))
    assert np.allclose(s[:, 1], 1 / np.cos(theta) ** 2)
    assert np.allclose(chart.area_density(xy), (1 + (r / R_Q) ** 2) ** -1.5)
    # the area density is the sphere's area per unit plane area
    assert np.allclose(chart.area_density(xy), 1 / (s[:, 0] * s[:, 1]))


def test_gnomonic_keys() -> None:
    assert GnomonicChart.face(3).key == "gnomonic:face3"
    assert GnomonicChart.tangent((50.0, 30.0), authalic=False).key == "gnomonic:50.000000,30.000000"


def test_seam_points_coincide() -> None:
    """A point on the seam of two cube faces maps through either face's chart back to
    the same global point; the two charts' images of a shared seam are straight lines."""
    atlas = CubeAtlas()
    rng = np.random.default_rng(2)
    for i in range(6):
        for j in range(i + 1, 6):
            ci, cj = np.array(CUBE_FACES[i][0]), np.array(CUBE_FACES[j][0])
            if ci @ cj != 0:  # opposite faces share no seam
                continue
            # seam: the plane equidistant from both centres, inside both cubes' faces
            axis = np.cross(ci, cj)
            t = rng.uniform(-0.9, 0.9, 20)
            p = (ci + cj)[None, :] + t[:, None] * axis[None, :]
            p /= np.linalg.norm(p, axis=1)[:, None]
            fi, fj = atlas.faces[i], atlas.faces[j]
            back_i = fi.from_plane(fi.to_plane(p))
            back_j = fj.from_plane(fj.to_plane(p))
            assert np.abs(back_i - back_j).max() < 1e-15
            assert np.abs(back_i - p).max() < 1e-15
            # on a seam the face cosines are equal
            assert np.allclose(fi.cos_from_centre(p), fj.cos_from_centre(p), atol=1e-15)


def test_cube_atlas_chart_for() -> None:
    atlas = CubeAtlas()
    # a small cluster inside face 0
    pts = lonlat_to_unit([[5.0, 5.0], [10.0, -3.0]], authalic=False)
    assert atlas.chart_for(pts).key == "gnomonic:face0"
    # straddling the 0/1 seam (lon 45) within both covers: the nearest face
    pts = lonlat_to_unit([[40.0, 0.0], [52.0, 0.0]], authalic=False)
    assert atlas.chart_for(pts).key == "gnomonic:face1"
    # wider than any face's cover: a tangent chart at the rounded mean
    pts = lonlat_to_unit([[-20.0, 10.0], [70.0, 10.0]], authalic=False)
    chart = atlas.chart_for(pts)
    assert chart.key.startswith("gnomonic:")
    assert "face" not in chart.key
    assert chart.covers(pts).all()
    assert atlas.chart(chart.key).key == chart.key
    assert atlas.chart("gnomonic:face4") == atlas.faces[4]
    # deterministic
    assert atlas.chart_for(pts).key == chart.key
    with pytest.raises(ValueError, match="hemisphere"):
        atlas.chart_for(lonlat_to_unit([[0.0, 0.0], [180.0, 0.0]], authalic=False))
    with pytest.raises(ValueError, match="not a cube atlas chart"):
        atlas.chart("identity:")


def test_cube_atlas_face_of_is_the_nearest_centre() -> None:
    atlas = CubeAtlas()
    rng = np.random.default_rng(3)
    u = rng.normal(size=(1000, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    centres = np.array([c for c, _ in CUBE_FACES], dtype=float)
    assert np.array_equal(atlas.face_of(u), np.argmax(u @ centres.T, axis=1))


def test_chart_projection_and_plane_atlas() -> None:
    chart = GnomonicChart.tangent((50.0, 33.0))
    proj = ChartProjection(chart)
    ll = np.array([[45.0, 30.0], [55.0, 36.0]])
    xy = proj.forward(ll)
    assert np.allclose(proj.inverse(xy), ll, atol=1e-9)
    assert np.allclose(xy, chart.to_plane(lonlat_to_unit(ll)))
    atlas = PlaneAtlas(chart)
    plane = atlas.chart_for(xy)
    assert plane.to_plane(xy) is not None
    assert np.array_equal(plane.to_plane(xy), xy)
    assert np.allclose(plane.scale(xy), chart.scale(xy))
    assert np.allclose(plane.area_density(xy), chart.area_density(xy))
