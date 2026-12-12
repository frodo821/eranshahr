"""Topology checks shared by the feature layers.

Owner: impl-partition (``TopologyError`` is a shared contract and must not change).

All functions work on polylines (``(k, 2)`` metres) produced by ``Curve.polyline(tol)``,
so geometric checks are made at the layer's tolerance. They are pure: they report or
raise, they never repair.

Geometric predicates are exact on the given vertices (GEOS's robust predicates via
shapely): "simple" and "intersect" mean exactly that for the polylines, with no extra
distance tolerance. The tolerance enters only through the polygonisation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray

from eranshahr.layers.base import Points

__all__ = [
    "Crossing",
    "TopologyError",
    "check_noncrossing",
    "crossings",
    "is_simple",
]


class TopologyError(ValueError):
    """An edit would break a feature layer's topology (crossing edges, self-intersection,
    overlapping areas, a gap or overlap in a partition, a dangling reference, ...).

    Raised *instead of* returning a new layer, so the original layer is never affected.
    """


type Crossing[K: (int, str)] = tuple[K, K, NDArray[np.float64]]
"""``(key_a, key_b, point (2,))``: polylines ``key_a < key_b`` meet at ``point``.

Keys are partition edge ids (``int``) or network edge ids (``FeatureId``, a ``str``)."""


def _as_polyline(points: Points, what: str = "polyline") -> NDArray[np.float64]:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{what}: points must have shape (k, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{what}: points must be finite")
    return arr


def is_simple(points: Points, *, closed: bool) -> bool:
    """Whether the polyline (or ring, if ``closed``) has no self-intersection.

    An open polyline whose two ends coincide is not simple (pass ``closed=True`` for a
    ring). A partition loop edge (``start == end``, polyline ending at its first point)
    is checked as a ring: drop the repeated last point and pass ``closed=True``.
    Consecutive duplicate vertices raise ``ValueError``.

    An open polyline needs at least 2 vertices and a ring at least 3 (``ValueError``
    otherwise); a ring with no area (all vertices collinear) is not simple.
    """
    arr = _as_polyline(points)
    need = 3 if closed else 2
    if len(arr) < need:
        kind = "ring" if closed else "open polyline"
        raise ValueError(f"a {kind} needs at least {need} vertices, got {len(arr)}")
    nxt = np.roll(arr, -1, axis=0) if closed else arr[1:]
    cur = arr if closed else arr[:-1]
    same = np.all(cur == nxt, axis=1)
    if same.any():
        i = int(np.flatnonzero(same)[0])
        raise ValueError(f"consecutive vertices {i} and {(i + 1) % len(arr)} coincide")
    if closed:
        return bool(shapely.is_simple(shapely.linearrings(arr)))
    if np.array_equal(arr[0], arr[-1]):
        return False
    return bool(shapely.is_simple(shapely.linestrings(arr)))


def _candidate_pairs[K: (int, str)](keys: Sequence[K], lines: NDArray[Any]) -> list[tuple[K, K]]:
    """Pairs ``(a, b)``, ``a < b``, whose lines intersect (STRtree + exact predicate)."""
    if len(keys) < 2:
        return []
    tree = shapely.STRtree(lines)
    left, right = tree.query(lines, predicate="intersects")
    keep = left < right
    pairs = zip(left[keep].tolist(), right[keep].tolist(), strict=True)
    return sorted((keys[i], keys[j]) for i, j in pairs)


def _shared_end_points[K: (int, str), V: (int, str)](
    a: K,
    b: K,
    polylines: Mapping[K, NDArray[np.float64]],
    endpoints: Mapping[K, tuple[V, V]] | None,
) -> NDArray[np.float64]:
    """Coordinates of the end vertices shared by polylines ``a`` and ``b`` (``(m, 2)``)."""
    if endpoints is None:
        return np.empty((0, 2))
    ea, eb = endpoints[a], endpoints[b]
    shared = set(ea) & set(eb)
    pa = polylines[a]
    out = []
    for v in sorted(shared):
        if ea[0] == v:
            out.append(pa[0])
        if ea[1] == v:
            out.append(pa[-1])
    return np.array(out, dtype=np.float64).reshape(-1, 2)


def _line_crossings[K: (int, str), V: (int, str)](
    polylines: Mapping[K, NDArray[np.float64]],
    lines: Mapping[K, Any],
    pairs: Sequence[tuple[K, K]],
    endpoints: Mapping[K, tuple[V, V]] | None,
) -> list[Crossing[K]]:
    """Crossings for the given pairs (each ``a < b``), sorted deterministically."""
    if not pairs:
        return []
    geom_a = np.array([lines[a] for a, _ in pairs], dtype=object)
    geom_b = np.array([lines[b] for _, b in pairs], dtype=object)
    inter = shapely.intersection(geom_a, geom_b)
    hit = ~shapely.is_empty(inter)
    found: list[tuple[K, K, float, NDArray[np.float64]]] = []
    for k in np.flatnonzero(hit).tolist():
        a, b = pairs[k]
        allowed = _shared_end_points(a, b, polylines, endpoints)
        parts = shapely.get_parts(shapely.get_parts(inter[k]))
        types = shapely.get_type_id(parts)
        for part, gtype in zip(parts.tolist(), types.tolist(), strict=True):
            coords = shapely.get_coordinates(part)
            if gtype == 0:  # a point: allowed only at a shared end vertex
                p = coords[0]
                if len(allowed) and np.any(np.all(allowed == p, axis=1)):
                    continue
            else:  # a collinear overlap (or a degenerate piece): report its first point
                pos = shapely.line_locate_point(lines[a], shapely.points(coords))
                p = coords[int(np.argmin(pos))]
            where = float(shapely.line_locate_point(lines[a], shapely.Point(p)))
            found.append((a, b, where, np.array(p, dtype=np.float64)))
    found.sort(key=lambda c: (c[0], c[1], c[2], float(c[3][0]), float(c[3][1])))
    out: list[Crossing[K]] = []
    for a, b, _, p in found:
        p.setflags(write=False)
        out.append((a, b, p))
    return out


def crossings[K: (int, str), V: (int, str)](
    polylines: Mapping[K, Points],
    *,
    endpoints: Mapping[K, tuple[V, V]] | None = None,
    candidates: Sequence[tuple[K, K]] | None = None,
) -> list[Crossing[K]]:
    """Every point where two different polylines intersect, except at shared endpoints.

    ``endpoints[k] = (start_vertex, end_vertex)`` names the graph vertex at each end of
    polyline ``k``; two polylines touching at an endpoint whose vertex they share is not a
    crossing. Without ``endpoints`` every contact counts. ``candidates`` restricts the
    pairs tested (keys ``a < b``); default all pairs, pruned with an STRtree.
    Collinear overlaps are reported with the first point of the overlap.
    Results are sorted by ``(key_a, key_b)`` then along polyline ``key_a``: deterministic.

    Each polyline needs at least 2 vertices. A pair in ``candidates`` given as ``(b, a)``
    is tested as ``(a, b)``; pairs of a key with itself are ignored (use
    :func:`is_simple` for self-intersections). Only touching at the shared vertex's own
    position is exempt: an overlap starting there, or a second contact, is a crossing.
    """
    keys = sorted(polylines)
    arrs = {k: _as_polyline(polylines[k], f"polyline {k!r}") for k in keys}
    for k in keys:
        if len(arrs[k]) < 2:
            raise ValueError(f"polyline {k!r} needs at least 2 vertices")
    if endpoints is not None:
        missing = [k for k in keys if k not in endpoints]
        if missing:
            raise KeyError(f"no endpoints for polylines {missing}")
    if candidates is None:
        line_arr = np.empty(len(keys), dtype=object)
        line_arr[:] = [shapely.linestrings(arrs[k]) for k in keys]
        lines = dict(zip(keys, line_arr.tolist(), strict=True))
        pairs = _candidate_pairs(keys, line_arr)
    else:
        norm: set[tuple[K, K]] = set()
        for a, b in candidates:
            if a == b:
                continue
            if a not in arrs or b not in arrs:
                raise KeyError(f"candidate pair ({a!r}, {b!r}) names an unknown polyline")
            norm.add((a, b) if a < b else (b, a))
        pairs = sorted(norm)
        used = sorted({k for pair in pairs for k in pair})
        lines = {k: shapely.linestrings(arrs[k]) for k in used}
    return _line_crossings(arrs, lines, pairs, endpoints)


def check_noncrossing[K: (int, str), V: (int, str)](
    polylines: Mapping[K, Points],
    *,
    endpoints: Mapping[K, tuple[V, V]] | None = None,
    closed: Mapping[K, bool] | None = None,
) -> None:
    """Raise :class:`TopologyError` if any polyline is not simple or two polylines cross
    (see :func:`crossings`). The message names the offending keys and a point.

    ``closed[k]`` (default ``False``) checks polyline ``k`` as a ring; it may be given
    with or without its first point repeated at the end (a partition loop edge or an
    area's outline). For the crossing test a ring is closed (its first point appended).
    A consecutive duplicate vertex is reported as a ``TopologyError`` too.
    """
    closed = closed or {}
    lines: dict[K, NDArray[np.float64]] = {}
    for k in sorted(polylines):
        arr = _as_polyline(polylines[k], f"polyline {k!r}")
        ring = bool(closed.get(k, False))
        if ring:
            if len(arr) > 1 and np.array_equal(arr[0], arr[-1]):
                arr = arr[:-1]
            body = arr
            arr = np.concatenate([arr, arr[:1]])
        else:
            body = arr
        try:
            simple = is_simple(body, closed=ring)
        except ValueError as exc:
            raise TopologyError(f"polyline {k!r} is degenerate: {exc}") from None
        if not simple:
            raise TopologyError(f"polyline {k!r} intersects itself")
        lines[k] = arr
    found = crossings(lines, endpoints=endpoints)
    if found:
        a, b, p = found[0]
        raise TopologyError(
            f"polylines {a!r} and {b!r} intersect at ({p[0]:.17g}, {p[1]:.17g})"
            + (f" (and {len(found) - 1} more crossings)" if len(found) > 1 else "")
        )
