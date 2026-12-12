"""Tests for ``eranshahr.features.topology``: simplicity and crossing checks."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eranshahr.features.topology import (
    TopologyError,
    check_noncrossing,
    crossings,
    is_simple,
)

coord = st.integers(-50, 50).map(float)


# --------------------------------------------------------------------------- is_simple


def test_is_simple_open() -> None:
    assert is_simple(np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]), closed=False)
    zigzag = np.array([(0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 2.0)])
    assert not is_simple(zigzag, closed=False)


def test_is_simple_open_with_coinciding_ends_is_not_simple() -> None:
    pts = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)])
    assert not is_simple(pts, closed=False)
    assert is_simple(pts[:-1], closed=True)


def test_is_simple_fold_back_is_not_simple() -> None:
    assert not is_simple(np.array([(0.0, 0.0), (2.0, 0.0), (1.0, 0.0)]), closed=False)


def test_is_simple_ring() -> None:
    square = np.array([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
    assert is_simple(square, closed=True)
    assert is_simple(square[::-1], closed=True)
    bowtie = np.array([(0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 2.0)])
    assert not is_simple(bowtie, closed=True)
    collinear = np.array([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])
    assert not is_simple(collinear, closed=True)


def test_is_simple_ring_touching_itself_at_a_vertex() -> None:
    # figure-of-eight through a repeated (non-consecutive) vertex
    ring = np.array([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (2.0, 2.0), (1.0, 1.0), (0.0, 2.0)])
    assert not is_simple(ring, closed=True)


def test_is_simple_rejects_consecutive_duplicates() -> None:
    with pytest.raises(ValueError, match="coincide"):
        is_simple(np.array([(0.0, 0.0), (0.0, 0.0), (1.0, 0.0)]), closed=False)
    with pytest.raises(ValueError, match="coincide"):  # closing duplicate of a ring
        is_simple(np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)]), closed=True)


def test_is_simple_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        is_simple(np.array([(0.0, 0.0)]), closed=False)
    with pytest.raises(ValueError, match="at least 3"):
        is_simple(np.array([(0.0, 0.0), (1.0, 0.0)]), closed=True)
    with pytest.raises(ValueError, match="shape"):
        is_simple(np.zeros((3, 3)), closed=False)


@given(st.lists(st.tuples(coord, coord), min_size=2, max_size=8, unique=True))
def test_is_simple_matches_pairwise_segment_test(points: list[tuple[float, float]]) -> None:
    """Brute force: an open polyline is simple iff non-adjacent segments do not meet and
    adjacent ones only share their common vertex."""
    pts = np.array(points)
    if np.any(np.all(pts[1:] == pts[:-1], axis=1)):
        return
    n = len(pts) - 1
    simple = not np.array_equal(pts[0], pts[-1])
    for i in range(n):
        for j in range(i + 1, n):
            a, b = pts[i], pts[i + 1]
            c, d = pts[j], pts[j + 1]
            if j == i + 1:
                # adjacent: they share b == c; they overlap iff the turn is a full reversal
                u, v = b - a, d - c
                if u[0] * v[1] - u[1] * v[0] == 0 and float(u @ v) < 0:
                    simple = False
            elif _segments_meet(a, b, c, d):
                simple = False
    assert is_simple(pts, closed=False) == simple


def _segments_meet(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> bool:  # exact on integer coordinates
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    def on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return bool(
            min(p[0], q[0]) <= r[0] <= max(p[0], q[0])
            and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])
        )

    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    return (
        (o1 == 0 and on_seg(a, b, c))
        or (o2 == 0 and on_seg(a, b, d))
        or (o3 == 0 and on_seg(c, d, a))
        or (o4 == 0 and on_seg(c, d, b))
    )


# --------------------------------------------------------------------------- crossings


def _pl(*pts: tuple[float, float]) -> np.ndarray:
    return np.array(pts, dtype=np.float64)


def test_crossings_shared_endpoint_is_exempt_only_with_endpoints() -> None:
    lines = {1: _pl((0, 0), (1, 1)), 2: _pl((1, 1), (2, 0))}
    assert crossings(lines, endpoints={1: (10, 11), 2: (11, 12)}) == []
    found = crossings(lines)
    assert len(found) == 1
    a, b, p = found[0]
    assert (a, b) == (1, 2)
    np.testing.assert_array_equal(p, [1.0, 1.0])
    # same coordinates but different vertex ids: still a crossing
    assert len(crossings(lines, endpoints={1: (10, 11), 2: (13, 12)})) == 1


def test_crossings_reports_x_and_t_junctions() -> None:
    lines = {
        "road:a": _pl((0, 0), (4, 4)),
        "road:b": _pl((0, 4), (4, 0)),
        "road:c": _pl((2, 2), (2, 9)),  # starts on the interior of both a and b
    }
    ends = {"road:a": ("n:0", "n:1"), "road:b": ("n:2", "n:3"), "road:c": ("n:4", "n:5")}
    found = crossings(lines, endpoints=ends)
    assert [(a, b) for a, b, _ in found] == [
        ("road:a", "road:b"),
        ("road:a", "road:c"),
        ("road:b", "road:c"),
    ]
    for _, _, p in found:
        np.testing.assert_allclose(p, [2.0, 2.0])


def test_crossings_collinear_overlap_reports_first_point_of_overlap() -> None:
    lines = {1: _pl((0, 0), (10, 0)), 2: _pl((7, 0), (3, 0))}
    [(a, b, p)] = crossings(lines, endpoints={1: (0, 1), 2: (2, 3)})
    assert (a, b) == (1, 2)
    np.testing.assert_array_equal(p, [3.0, 0.0])  # first along polyline 1


def test_crossings_overlap_from_a_shared_vertex_is_reported() -> None:
    lines = {1: _pl((0, 0), (10, 0)), 2: _pl((0, 0), (5, 0), (5, 5))}
    [(_, _, p)] = crossings(lines, endpoints={1: (0, 1), 2: (0, 2)})
    np.testing.assert_array_equal(p, [0.0, 0.0])


def test_crossings_lens_between_two_shared_vertices_is_fine() -> None:
    lines = {1: _pl((0, 0), (1, 1), (2, 0)), 2: _pl((0, 0), (1, -1), (2, 0))}
    assert crossings(lines, endpoints={1: (0, 1), 2: (0, 1)}) == []


def test_crossings_sorted_along_first_polyline() -> None:
    zig = _pl((0, 0), (10, 0))
    wave = _pl((9, -1), (9, 1), (5, 1), (5, -1), (1, -1), (1, 1))
    found = crossings({1: zig, 2: wave})
    np.testing.assert_allclose([p[0] for _, _, p in found], [1.0, 5.0, 9.0])


def test_crossings_candidates_restrict_pairs() -> None:
    lines = {1: _pl((0, 0), (2, 2)), 2: _pl((0, 2), (2, 0)), 3: _pl((1, -1), (1, 3))}
    assert len(crossings(lines)) == 3
    only = crossings(lines, candidates=[(3, 1)])
    assert [(a, b) for a, b, _ in only] == [(1, 3)]
    assert crossings(lines, candidates=[]) == []


def test_crossings_loop_polyline_touching_its_vertex() -> None:
    loop = _pl((0, 0), (4, 0), (4, 4), (0, 0))
    spoke = _pl((0, 0), (-3, -3))
    assert crossings({1: loop, 2: spoke}, endpoints={1: (0, 0), 2: (0, 1)}) == []
    inner = _pl((0, 0), (5, 1))  # leaves the loop's vertex and crosses its side
    assert len(crossings({1: loop, 2: inner}, endpoints={1: (0, 0), 2: (0, 1)})) == 1


def test_crossings_deterministic_and_read_only() -> None:
    rng = np.random.default_rng(1)
    lines = {k: rng.integers(0, 20, (5, 2)).astype(float) for k in range(1, 12)}
    first = crossings(lines)
    second = crossings(dict(reversed(list(lines.items()))))
    assert len(first) == len(second) > 0
    for (a1, b1, p1), (a2, b2, p2) in zip(first, second, strict=True):
        assert (a1, b1) == (a2, b2)
        np.testing.assert_array_equal(p1, p2)
        assert a1 < b1
        assert not p1.flags.writeable


# ------------------------------------------------------------------- check_noncrossing


def test_check_noncrossing_ok_and_crossing() -> None:
    lines = {1: _pl((0, 0), (1, 1)), 2: _pl((1, 1), (2, 0))}
    check_noncrossing(lines, endpoints={1: (0, 1), 2: (1, 2)})
    with pytest.raises(TopologyError, match=r"1 and 2"):
        check_noncrossing(lines)


def test_check_noncrossing_self_intersection_names_the_key() -> None:
    lines = {"road:x": _pl((0, 0), (2, 2), (2, 0), (0, 2))}
    with pytest.raises(TopologyError, match="road:x"):
        check_noncrossing(lines)


def test_check_noncrossing_closed_rings_with_or_without_repeat() -> None:
    square = _pl((0, 0), (4, 0), (4, 4), (0, 4))
    repeated = np.concatenate([square, square[:1]])
    for ring in (square, repeated):
        check_noncrossing({1: ring}, closed={1: True})
    # the closing side (0,4)->(0,0) is checked against the other polylines
    poke = _pl((-1, 2), (1, 2))
    with pytest.raises(TopologyError):
        check_noncrossing({1: square, 2: poke}, closed={1: True})
    bowtie = _pl((0, 0), (2, 2), (2, 0), (0, 2))
    with pytest.raises(TopologyError, match="itself"):
        check_noncrossing({1: bowtie}, closed={1: True})


def test_check_noncrossing_degenerate_is_topology_error() -> None:
    with pytest.raises(TopologyError):
        check_noncrossing({1: _pl((0, 0), (0, 0), (1, 1))})


def test_topology_error_is_value_error() -> None:
    assert issubclass(TopologyError, ValueError)
