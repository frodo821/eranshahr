"""Tests for ``eranshahr.features.cut``: exact integration of P1 fields over polygons."""

from collections.abc import Callable

import numpy as np
import pytest
import scipy.sparse
import shapely
from hypothesis import given
from hypothesis import strategies as st

from eranshahr.features.cut import cut_matrix, cut_weights, integrate_p1
from eranshahr.mesh.spec import Mesh, rectangle_mesh

BOX = (0.0, 0.0, 1000.0, 600.0)
MESH = rectangle_mesh(BOX, 9, 7)  # non-square cells, alternating diagonals
DOMAIN = shapely.box(*BOX)


def _lumped(mesh: Mesh) -> np.ndarray:
    out = np.zeros(mesh.n_nodes)
    np.add.at(out, mesh.triangles.ravel(), np.repeat(mesh.triangle_areas / 3.0, 3))
    return out


def _linear_integral(poly: object, a: float, b: float, c: float) -> float:
    """``∫ (a + b x + c y) dA`` over a polygon: area times the value at its centroid."""
    if shapely.is_empty(poly):
        return 0.0
    area = shapely.area(poly)
    cx, cy = shapely.get_coordinates(shapely.centroid(poly))[0]
    return float(area * (a + b * cx + c * cy))


@st.composite
def star_polygons(draw: st.DrawFn) -> shapely.Polygon:
    """Star-shaped (hence simple) polygons with integer-ish coordinates; may stick out of
    the mesh."""
    k = draw(st.integers(3, 12))
    cx = draw(st.integers(-200, 1200))
    cy = draw(st.integers(-200, 800))
    radii = draw(st.lists(st.integers(5, 700), min_size=k, max_size=k))
    ang = 2 * np.pi * np.arange(k) / k
    pts = np.column_stack([cx + np.round(np.cos(ang) * radii), cy + np.round(np.sin(ang) * radii)])
    poly = shapely.Polygon(pts)
    if not poly.is_valid:
        poly = shapely.convex_hull(poly)
    return poly


linear_coeffs = st.tuples(
    st.integers(-100, 100).map(float),
    st.integers(-100, 100).map(lambda v: v / 100.0),
    st.integers(-100, 100).map(lambda v: v / 100.0),
)


# ------------------------------------------------------------- completion condition


@given(star_polygons(), linear_coeffs)
def test_cut_is_exact_for_linear_fields_on_random_polygons(
    poly: shapely.Polygon, coeffs: tuple[float, float, float]
) -> None:
    a, b, c = coeffs
    values = a + b * MESH.nodes[:, 0] + c * MESH.nodes[:, 1]
    got = integrate_p1(MESH, values, poly)
    want = _linear_integral(shapely.intersection(poly, DOMAIN), a, b, c)
    scale = DOMAIN.area * (abs(a) + 1000 * (abs(b) + abs(c)))
    assert got == pytest.approx(want, rel=1e-10, abs=1e-12 * scale)
    w = cut_weights(MESH, poly)
    assert w.sum() == pytest.approx(shapely.intersection(poly, DOMAIN).area, rel=1e-10, abs=1e-6)
    assert np.all(w >= -1e-9 * DOMAIN.area)


@given(star_polygons(), star_polygons(), linear_coeffs)
def test_cut_is_exact_with_holes_and_multipolygons(
    outer: shapely.Polygon, other: shapely.Polygon, coeffs: tuple[float, float, float]
) -> None:
    a, b, c = coeffs
    values = a + b * MESH.nodes[:, 0] + c * MESH.nodes[:, 1]
    for geom in (shapely.difference(outer, other), shapely.symmetric_difference(outer, other)):
        if geom.is_empty or shapely.get_type_id(geom) not in (3, 6):
            continue
        want = _linear_integral(shapely.intersection(geom, DOMAIN), a, b, c)
        scale = DOMAIN.area * (abs(a) + 1000 * (abs(b) + abs(c)))
        assert integrate_p1(MESH, values, geom) == pytest.approx(want, rel=1e-9, abs=1e-12 * scale)


# --------------------------------------------------------------------- consequences


def test_weights_over_a_partition_sum_to_the_lumped_mass() -> None:
    seeds = np.random.default_rng(7).uniform(0, 1, (30, 2)) * [1000.0, 600.0]
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.MultiPoint(seeds), extend_to=DOMAIN))
    polys = [shapely.intersection(cell, DOMAIN) for cell in cells]
    w = cut_matrix(MESH, polys)
    np.testing.assert_allclose(np.asarray(w.sum(axis=0)).ravel(), _lumped(MESH), rtol=1e-12)
    values = np.sin(MESH.nodes[:, 0] / 97.0) + MESH.nodes[:, 1] ** 2 / 1e4
    whole = float(_lumped(MESH) @ values)
    assert float((w @ values).sum()) == pytest.approx(whole, rel=1e-12)


def test_interior_triangles_get_a_third_of_their_area() -> None:
    w = cut_weights(MESH, DOMAIN.buffer(10.0))
    np.testing.assert_allclose(w, _lumped(MESH), rtol=1e-13)
    tri = MESH.triangles[0]
    single = cut_weights(MESH, shapely.Polygon(MESH.nodes[tri]))
    expected = np.zeros(MESH.n_nodes)
    expected[tri] = MESH.triangle_areas[0] / 3.0
    np.testing.assert_allclose(single, expected, rtol=1e-13, atol=1e-12)


def test_polygon_outside_or_touching_only_gives_zeros() -> None:
    assert not cut_weights(MESH, shapely.box(2000, 2000, 3000, 3000)).any()
    np.testing.assert_allclose(cut_weights(MESH, shapely.box(1000, 0, 1100, 600)), 0.0, atol=1e-9)
    assert not cut_weights(MESH, shapely.Polygon()).any()


def test_cut_matrix_rows_match_cut_weights_and_shapes() -> None:
    polys = [shapely.box(100, 100, 400, 300), shapely.box(-50, 200, 120, 900), DOMAIN]
    w = cut_matrix(MESH, polys)
    assert isinstance(w, scipy.sparse.csr_matrix)
    assert w.shape == (3, MESH.n_nodes)
    for r, p in enumerate(polys):
        np.testing.assert_array_equal(w[r].toarray()[0], cut_weights(MESH, p))
    fields = np.column_stack([np.ones(MESH.n_nodes), MESH.nodes[:, 0]])
    out = w @ fields
    assert out.shape == (3, 2)
    assert out[0, 0] == pytest.approx(300 * 200)
    assert out[0, 1] == pytest.approx(300 * 200 * 250)
    assert cut_matrix(MESH, []).shape == (0, MESH.n_nodes)


def test_cut_is_deterministic() -> None:
    poly = shapely.Polygon([(13, 7), (811, 90), (530, 577), (40, 410)])
    w1, w2 = cut_weights(MESH, poly), cut_weights(MESH, poly)
    np.testing.assert_array_equal(w1, w2)


def test_cut_rejects_bad_input() -> None:
    with pytest.raises(TypeError):
        cut_weights(MESH, shapely.LineString([(0, 0), (1, 1)]))
    with pytest.raises(TypeError):
        cut_weights(MESH, [(0, 0), (1, 0), (1, 1)])
    with pytest.raises(ValueError, match="invalid"):
        cut_weights(MESH, shapely.Polygon([(0, 0), (100, 100), (100, 0), (0, 100)]))
    with pytest.raises(ValueError, match="nodal values"):
        integrate_p1(MESH, np.ones(3), DOMAIN)


def test_cut_on_backend_meshes(make_square_mesh: Callable[[float], Mesh]) -> None:
    mesh = make_square_mesh(10_000.0)
    poly = shapely.Polygon([(-5e3, 2e4), (6e4, -1e4), (9.5e4, 7e4), (3e4, 1.2e5)])
    values = 3.0 - 2e-5 * mesh.nodes[:, 0] + 4e-5 * mesh.nodes[:, 1]
    clipped = shapely.intersection(poly, shapely.box(0, 0, 1e5, 1e5))
    want = _linear_integral(clipped, 3.0, -2e-5, 4e-5)
    assert integrate_p1(mesh, values, poly) == pytest.approx(want, rel=1e-11)


def test_cut_meets_the_performance_target() -> None:
    import time

    mesh = rectangle_mesh((0.0, 0.0, 1e5, 1e5), 160, 160)  # 51 200 triangles
    seeds = np.random.default_rng(3).uniform(0, 1e5, (50, 2))
    box = shapely.box(0, 0, 1e5, 1e5)
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.MultiPoint(seeds), extend_to=box))
    polys = [shapely.intersection(c, box) for c in cells]
    mesh.triangle_tree  # noqa: B018  (build the tree outside the timing)
    t0 = time.perf_counter()
    cut_matrix(mesh, polys)
    assert time.perf_counter() - t0 < 2.0  # target 1 s; slack for slow CI machines
