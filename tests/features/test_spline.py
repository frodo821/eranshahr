"""Centripetal Catmull-Rom curves: interpolation, no cusps or loops, tolerance, length,
and exact cutting (phantom points, Hermite pieces)."""

import numpy as np
import pytest
import shapely
from hypothesis import assume, given
from hypothesis import strategies as st
from numpy.typing import NDArray

from eranshahr.features.spline import CatmullRom, Curve, HermiteCurve, Polyline


def barry_goldman(
    q: NDArray[np.float64], s: NDArray[np.float64], alpha: float = 0.5
) -> NDArray[np.float64]:
    """Reference: the pyramidal Barry-Goldman evaluation of one segment q[1] -> q[2]."""
    t0 = 0.0
    t1 = t0 + float(np.linalg.norm(q[1] - q[0])) ** alpha
    t2 = t1 + float(np.linalg.norm(q[2] - q[1])) ** alpha
    t3 = t2 + float(np.linalg.norm(q[3] - q[2])) ** alpha
    t = (t1 + s * (t2 - t1))[:, None]
    a1 = (t1 - t) / (t1 - t0) * q[0] + (t - t0) / (t1 - t0) * q[1]
    a2 = (t2 - t) / (t2 - t1) * q[1] + (t - t1) / (t2 - t1) * q[2]
    a3 = (t3 - t) / (t3 - t2) * q[2] + (t - t2) / (t3 - t2) * q[3]
    b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
    b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
    out: NDArray[np.float64] = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
    return out


def extended(points: NDArray[np.float64], closed: bool) -> NDArray[np.float64]:
    if closed:
        return np.concatenate([points[-1:], points, points[:2]])
    return np.concatenate([2 * points[:1] - points[1:2], points, 2 * points[-1:] - points[-2:-1]])


coord = st.integers(-1000, 1000).map(float)
point = st.tuples(coord, coord)


@st.composite
def control_points(draw: st.DrawFn, min_size: int = 2) -> NDArray[np.float64]:
    pts = np.array(draw(st.lists(point, min_size=min_size, max_size=8)), dtype=np.float64)
    return pts


def valid(points: NDArray[np.float64], closed: bool) -> bool:
    nxt = np.roll(points, -1, axis=0) if closed else points[1:]
    cur = points if closed else points[:-1]
    return bool(np.all(np.any(cur != nxt, axis=1)))


# -- deterministic tests ---------------------------------------------------------------


def test_matches_barry_goldman_reference() -> None:
    rng = np.random.default_rng(0)
    for closed in (False, True):
        pts = rng.normal(size=(6, 2)) * 1e4
        curve = CatmullRom(pts, closed=closed)
        q = extended(pts, closed)
        s = np.linspace(0.0, 1.0, 33)
        for i in range(curve.n_segments):
            np.testing.assert_allclose(
                curve.evaluate(i + s), barry_goldman(q[i : i + 4], s), rtol=0, atol=1e-9
            )


def test_two_points_make_a_straight_segment() -> None:
    curve = CatmullRom([[0.0, 0.0], [10.0, 0.0]])
    u = np.linspace(0, 1, 11)
    np.testing.assert_allclose(curve.evaluate(u), np.column_stack([10 * u, 0 * u]), atol=1e-12)
    assert curve.length() == pytest.approx(10.0, rel=1e-12)
    np.testing.assert_array_equal(curve.polyline(0.1), [[0.0, 0.0], [10.0, 0.0]])


def unit(v: NDArray[np.float64]) -> NDArray[np.float64]:
    out: NDArray[np.float64] = v / np.linalg.norm(v)
    return out


def test_closed_curve_is_g1_at_the_seam() -> None:
    curve = CatmullRom([[0, 0], [4, 0], [5, 3], [1, 4]], closed=True)
    assert curve.n_segments == 4
    np.testing.assert_allclose(curve.evaluate([0.0]), curve.evaluate([4.0]), atol=1e-12)
    np.testing.assert_allclose(
        unit(curve.derivative([0.0])[0]), unit(curve.derivative([4.0])[0]), atol=1e-12
    )
    ring = curve.polyline(1e-3)
    assert not np.array_equal(ring[0], ring[-1])
    assert shapely.Polygon(ring).is_valid


def test_open_curve_is_c1_in_the_knot_parameter() -> None:
    pts = np.array([[0, 0], [3, 1], [4, 5], [8, 4]], dtype=float)
    curve = CatmullRom(pts)
    knot = np.linalg.norm(np.diff(pts, axis=0), axis=1) ** 0.5  # dt of each segment
    for i in (1, 2):
        left = curve._eval(np.array([i - 1]), np.array([1.0]))
        np.testing.assert_allclose(left, curve.evaluate([float(i)]), atol=1e-12)
        c = curve._coeffs[i - 1]
        d_left = (3 * c[0] + 2 * c[1] + c[2]) / knot[i - 1]
        d_right = curve.derivative([float(i)])[0] / knot[i]
        np.testing.assert_allclose(d_left, d_right, atol=1e-9)


def test_circle_like_curve_length_and_area() -> None:
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    r = 1000.0
    curve = CatmullRom(np.column_stack([r * np.cos(angles), r * np.sin(angles)]), closed=True)
    assert curve.length() == pytest.approx(2 * np.pi * r, rel=1e-3)
    area = shapely.Polygon(curve.polyline(0.01)).area
    assert area == pytest.approx(np.pi * r**2, rel=1e-3)


def test_validation() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        CatmullRom([[0.0, 0.0]])
    with pytest.raises(ValueError, match="at least 3"):
        CatmullRom([[0.0, 0.0], [1.0, 0.0]], closed=True)
    with pytest.raises(ValueError, match="coincide"):
        CatmullRom([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="coincide"):
        CatmullRom([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], closed=True)
    with pytest.raises(ValueError, match="alpha"):
        CatmullRom([[0.0, 0.0], [1.0, 0.0]], alpha=1.5)
    with pytest.raises(ValueError, match="parameters"):
        CatmullRom([[0.0, 0.0], [1.0, 0.0]]).evaluate([1.5])
    with pytest.raises(ValueError, match="tol"):
        CatmullRom([[0.0, 0.0], [1.0, 0.0]]).polyline(0.0)
    with pytest.raises(ValueError, match="phantom"):
        CatmullRom([[0.0, 0.0], [1.0, 0.0]], start_phantom=(0.0, 0.0))
    with pytest.raises(ValueError, match="phantom"):
        CatmullRom([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], closed=True, end_phantom=(5.0, 5.0))
    with pytest.raises(ValueError, match="shape"):
        HermiteCurve([[0.0, 0.0], [1.0, 0.0]], np.zeros((2, 2, 2)))


def test_tolerance_below_round_off_is_rejected_not_looped_on() -> None:
    """At Sasanian-plateau coordinates (~1.2e6 m) a sub-nanometre tol is pure noise."""
    pts = np.array([[1.2e6, 3e5], [1.23e6, 3.1e5], [1.25e6, 2.9e5], [1.29e6, 3.2e5]])
    curve = CatmullRom(pts)
    with pytest.raises(ValueError, match="noise"):
        curve.polyline(1e-11)
    assert len(curve.polyline(1.0)) < 2000
    tiny = CatmullRom(pts * 1e-6)  # the same shape near the origin: small tol is fine
    assert len(tiny.polyline(1e-7)) > 10


def test_edits_return_new_curves() -> None:
    curve = CatmullRom([[0, 0], [1, 1], [2, 0], [3, 1]])
    moved = curve.moved(1, (1, 2))
    assert moved is not curve
    np.testing.assert_array_equal(curve.points[1], [1, 1])
    np.testing.assert_array_equal(moved.points[1], [1, 2])
    assert len(curve.inserted(2, (1.5, 0.5)).points) == 5
    assert len(curve.removed(0).points) == 3
    np.testing.assert_array_equal(curve.reversed().points, curve.points[::-1])
    a, b = curve.split(2)
    np.testing.assert_array_equal(a.points[-1], b.points[0])
    assert len(a.points) + len(b.points) == len(curve.points) + 1
    with pytest.raises(IndexError):
        curve.split(0)
    with pytest.raises(ValueError, match="read-only"):
        curve.points[0, 0] = 5.0


def test_closed_reversed_and_opened() -> None:
    ring = CatmullRom([[0, 0], [2, 0], [2, 2], [0, 2]], closed=True)
    rev = ring.reversed()
    np.testing.assert_array_equal(rev.points[0], ring.points[0])
    a_fwd = shapely.Polygon(ring.polyline(1e-3)).exterior.is_ccw
    a_rev = shapely.Polygon(rev.polyline(1e-3)).exterior.is_ccw
    assert a_fwd != a_rev
    opened = ring.opened(2)
    assert not opened.closed
    np.testing.assert_array_equal(opened.points[0], opened.points[-1])
    np.testing.assert_array_equal(opened.points[0], ring.points[2])


def test_polyline_class() -> None:
    line = Polyline([[0, 0], [3, 4], [3, 10]])
    assert line.length() == pytest.approx(11.0)
    assert line.polyline(1.0) is line.points
    ring = Polyline([[0, 0], [1, 0], [1, 1]], closed=True)
    assert ring.length() == pytest.approx(2 + np.sqrt(2))
    assert isinstance(line, Curve)
    assert isinstance(CatmullRom([[0, 0], [1, 0]]), Curve)
    assert len(ring.opened(1).points) == 4


# -- property tests (hypothesis) ---------------------------------------------------------


@given(control_points(), st.booleans())
def test_passes_through_every_control_point(pts: NDArray[np.float64], closed: bool) -> None:
    assume(len(pts) >= (3 if closed else 2) and valid(pts, closed))
    curve = CatmullRom(pts, closed=closed)
    at_cp = curve.evaluate(np.arange(len(pts), dtype=float))
    np.testing.assert_allclose(at_cp, pts, rtol=0, atol=1e-9)
    poly, params = curve.polyline_with_params(1.0)
    # every control point appears bit-for-bit, in order, at its integer parameter
    at = np.flatnonzero(params == np.round(params))
    np.testing.assert_array_equal(params[at], np.arange(len(at)))
    np.testing.assert_array_equal(poly[at][: len(pts)], pts)
    if not closed:
        np.testing.assert_array_equal(poly[0], pts[0])
        np.testing.assert_array_equal(poly[-1], pts[-1])


@given(control_points(), st.booleans())
def test_no_cusp_or_self_loop_within_a_segment(pts: NDArray[np.float64], closed: bool) -> None:
    assume(len(pts) >= (3 if closed else 2) and valid(pts, closed))
    curve = CatmullRom(pts, closed=closed)
    s = np.linspace(0.0, 1.0, 401)[1:-1]
    for i in range(curve.n_segments):
        chord = float(np.linalg.norm(curve.evaluate([i + 1.0]) - curve.evaluate([float(i)])))
        speed = np.linalg.norm(curve.derivative(i + s), axis=1)
        assert speed.min() > 1e-9 * chord, f"cusp in segment {i}"
        seg = shapely.LineString(curve.evaluate(i + np.linspace(0.0, 1.0, 801)))
        assert seg.is_simple, f"self-loop in segment {i}"


@given(control_points(), st.booleans(), st.sampled_from([0.5, 5.0, 50.0]))
def test_polyline_is_within_tolerance(pts: NDArray[np.float64], closed: bool, tol: float) -> None:
    assume(len(pts) >= (3 if closed else 2) and valid(pts, closed))
    curve = CatmullRom(pts, closed=closed)
    poly, params = curve.polyline_with_params(tol)
    assert np.all(np.diff(params) > 0)
    np.testing.assert_allclose(curve.evaluate(params), poly, atol=1e-9)
    line = shapely.LinearRing(poly) if closed else shapely.LineString(poly)
    dense = curve.evaluate(np.linspace(0.0, curve.n_segments, 50 * curve.n_segments + 1))
    dist = shapely.distance(shapely.points(dense), line)
    assert dist.max() <= tol * 1.001


@given(control_points(), st.booleans())
def test_length_matches_a_fine_polyline(pts: NDArray[np.float64], closed: bool) -> None:
    assume(len(pts) >= (3 if closed else 2) and valid(pts, closed))
    curve = CatmullRom(pts, closed=closed)
    fine = curve.evaluate(np.linspace(0.0, curve.n_segments, 4000 * curve.n_segments + 1))
    ref = float(np.linalg.norm(np.diff(fine, axis=0), axis=1).sum())
    assert curve.length() == pytest.approx(ref, rel=1e-5)
    chords = Polyline(pts, closed=closed).length()
    assert curve.length() >= chords * (1 - 1e-12)


# -- exact cutting ------------------------------------------------------------------------


def assert_same_geometry(
    curve: CatmullRom | HermiteCurve, piece: Curve, u0: float, u1: float
) -> None:
    """``piece`` traces ``curve`` on ``[u0, u1]`` (each piece segment maps linearly)."""
    assert isinstance(piece, (CatmullRom, HermiteCurve))
    scale = float(np.abs(curve.points).max()) + 1.0
    n = piece.n_segments
    v = np.linspace(0.0, n, 64 * n + 1)
    # map piece parameters to the curve: segments are whole except the cut ones
    knots = np.concatenate([[u0], np.arange(np.floor(u0) + 1, np.ceil(u1)), [u1]])
    assert len(knots) == n + 1
    seg = np.minimum(np.floor(v).astype(int), n - 1)
    u = knots[seg] + (v - seg) * (knots[seg + 1] - knots[seg])
    np.testing.assert_allclose(piece.evaluate(v), curve.evaluate(u), rtol=0, atol=1e-9 * scale)


@given(control_points(min_size=3), st.data())
def test_split_at_control_point_is_exact(pts: NDArray[np.float64], data: st.DataObject) -> None:
    assume(valid(pts, False))
    curve = CatmullRom(pts)
    i = data.draw(st.integers(1, len(pts) - 2))
    a, b = curve.split(i)
    assert isinstance(a, CatmullRom)
    assert isinstance(b, CatmullRom)
    assert_same_geometry(curve, a, 0.0, float(i))
    assert_same_geometry(curve, b, float(i), float(len(pts) - 1))


@given(control_points(min_size=3), st.data())
def test_opened_is_exact(pts: NDArray[np.float64], data: st.DataObject) -> None:
    assume(valid(pts, True))
    ring = CatmullRom(pts, closed=True)
    i = data.draw(st.integers(0, len(pts) - 1))
    opened = ring.opened(i)
    v = np.linspace(0.0, opened.n_segments, 50 * opened.n_segments + 1)
    u = (v + i) % ring.n_segments
    scale = float(np.abs(pts).max()) + 1.0
    np.testing.assert_allclose(opened.evaluate(v), ring.evaluate(u), rtol=0, atol=1e-9 * scale)


@given(control_points(), st.floats(0.01, 0.99), st.floats(0.01, 0.99))
def test_split_at_any_parameter_is_exact(pts: NDArray[np.float64], f: float, g: float) -> None:
    assume(valid(pts, False))
    curve = CatmullRom(pts)
    u = f * curve.n_segments
    a, b = curve.split_at(u)
    np.testing.assert_array_equal(a.points[-1], b.points[0])
    np.testing.assert_array_equal(a.points[0], pts[0])
    np.testing.assert_array_equal(b.points[-1], pts[-1])
    assert_same_geometry(curve, a, 0.0, u)
    assert_same_geometry(curve, b, u, float(curve.n_segments))
    # a Hermite piece can be cut again, still exactly
    w = g * b.n_segments
    c, d = b.split_at(w)
    assert_same_geometry(b, c, 0.0, w)
    assert_same_geometry(b, d, w, float(b.n_segments))


@given(control_points(), st.booleans())
def test_hermite_copy_and_reversal(pts: NDArray[np.float64], closed: bool) -> None:
    assume(len(pts) >= (3 if closed else 2) and valid(pts, closed))
    curve = CatmullRom(pts, closed=closed)
    herm = curve.to_hermite()
    assert isinstance(herm, Curve)
    u = np.linspace(0.0, curve.n_segments, 20 * curve.n_segments + 1)
    np.testing.assert_allclose(herm.evaluate(u), curve.evaluate(u), atol=1e-9)
    rev = herm.reversed()
    np.testing.assert_array_equal(rev.points[0], pts[0] if closed else pts[-1])
    np.testing.assert_allclose(rev.evaluate(curve.n_segments - u), herm.evaluate(u), atol=1e-9)
    poly = herm.polyline(1.0)
    assert len(poly) >= len(pts)
    moved = herm.moved(0, pts[0] + 0.5)
    np.testing.assert_array_equal(moved.tangents, herm.tangents)


def test_phantoms_survive_edits_and_reversal() -> None:
    curve = CatmullRom([[0, 0], [10, 0], [20, 5]], start_phantom=(-5, -5), end_phantom=(30, 0))
    rev = curve.reversed()
    assert rev.start_phantom is not None
    assert rev.end_phantom is not None
    np.testing.assert_array_equal(rev.start_phantom, [30, 0])
    np.testing.assert_array_equal(rev.end_phantom, [-5, -5])
    moved = curve.moved(1, (10, 1))
    assert moved.start_phantom is not None
    np.testing.assert_array_equal(moved.start_phantom, [-5, -5])
    # the explicit phantom changes the end tangent compared with the extrapolated default
    plain = CatmullRom(curve.points)
    assert not np.allclose(plain.derivative([0.0]), curve.derivative([0.0]))
