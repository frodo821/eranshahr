"""Curves for feature geometry: centripetal Catmull-Rom splines and fixed polylines.

Coordinates are planar projected metres (see ``eranshahr.space.projection``).

Parameterisation
----------------
A curve with ``n`` control points ``P_0 .. P_{n-1}`` has ``S`` segments: ``S = n - 1`` when
open, ``S = n`` when closed (the last segment runs from ``P_{n-1}`` back to ``P_0``). Every
public method takes a *global* parameter ``u`` in ``[0, S]``: segment ``i`` covers
``[i, i + 1]`` and control point ``P_i`` sits exactly at ``u = i``. Within a segment the
curve is the centripetal Catmull-Rom curve (Barry-Goldman form with knot spacing
``|P_{k+1} - P_k| ** alpha``), rewritten as a cubic in the local parameter ``s = u - i``.
Because the global parameter is uniform per segment, ``u`` is *not* arc length.

Properties (alpha = 0.5, Yuksel et al. 2011)
--------------------------------------------
- The curve passes through every control point.
- No cusp and no self-intersection inside a segment.
- C1 continuous across control points in the knot parameter (so the tangent direction is
  continuous; ``dP/du`` itself may jump in length because ``u`` is uniform per segment).

Open curves have no neighbour before ``P_0`` or after ``P_{n-1}``; the end tangents come
from *phantom* points. By default they are extrapolated linearly: ``P_{-1} = 2 P_0 - P_1``
and ``P_n = 2 P_{n-1} - P_{n-2}`` (a two-point open curve is then the straight segment).
Explicit phantoms can be given instead; :meth:`CatmullRom.split` and
:meth:`CatmullRom.opened` use them to keep the geometry *exactly* unchanged.

Cutting a curve between control points
--------------------------------------
A Catmull-Rom curve cannot be cut at an arbitrary parameter and stay a Catmull-Rom curve.
:meth:`CatmullRom.split_at` therefore returns two :class:`HermiteCurve` pieces: piecewise
cubic Hermite curves with explicit end tangents per segment, which reproduce the original
geometry exactly (up to round-off) and can be cut again anywhere. Network edges split at
road crossings use them.

Tolerances
----------
``polyline(tol)`` needs ``tol`` above floating-point noise: below
``64 * eps * max|coordinate|`` (about 2e-8 m at 1.2e6 m) it raises ``ValueError``, and it
raises as well if the polyline would exceed ``MAX_POLYLINE_VERTICES`` vertices.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Final, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.layers.base import Points

__all__ = ["MAX_POLYLINE_VERTICES", "CatmullRom", "Curve", "HermiteCurve", "Polyline"]

MAX_POLYLINE_VERTICES: Final = 1 << 22
"""Largest polyline :meth:`CatmullRom.polyline` builds before raising ``ValueError``."""
_MIN_INTERVAL: Final = 2.0**-30
"""Parameter intervals narrower than this are never halved (round-off would dominate)."""
_NOISE_FACTOR: Final = 64 * float(np.finfo(np.float64).eps)
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(8)
_LENGTH_SUBINTERVALS = 8


@runtime_checkable
class Curve(Protocol):
    """What a feature edge or outline needs from its geometry.

    Implemented by :class:`CatmullRom` (editable smooth curves), :class:`HermiteCurve`
    (exact pieces of a cut curve) and :class:`Polyline` (fixed geometry, e.g. an edge
    snapped to the mesh). All edit methods return a new curve.
    """

    @property
    def closed(self) -> bool: ...

    @property
    def control_points(self) -> Points:
        """Read-only ``(n, 2)`` array; the curve passes through each, in order."""
        ...

    def polyline(self, tol: float) -> Points:
        """Vertices of a polyline within ``tol`` metres of the curve.

        Contains every control point exactly (bit-for-bit) and in order. Open: starts at the
        first and ends at the last control point. Closed: a ring that starts at the first
        control point and does *not* repeat it at the end.
        """
        ...

    def length(self) -> float:
        """Arc length in metres (closed curves include the closing segment)."""
        ...

    def moved(self, i: int, xy: ArrayLike) -> Self:
        """A copy with control point ``i`` moved to ``xy``."""
        ...

    def reversed(self) -> Self:
        """The same geometry traversed the other way."""
        ...


def _control_points(points: ArrayLike, closed: bool, what: str) -> Points:
    """Validate control points and return a read-only float array of shape ``(n, 2)``."""
    arr = np.array(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{what}: control points must have shape (n, 2), got {arr.shape}")
    need = 3 if closed else 2
    if len(arr) < need:
        kind = "closed" if closed else "open"
        raise ValueError(f"{what}: a {kind} curve needs at least {need} points, got {len(arr)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{what}: control points must be finite")
    nxt = np.roll(arr, -1, axis=0) if closed else arr[1:]
    cur = arr if closed else arr[:-1]
    same = np.all(cur == nxt, axis=1)
    if same.any():
        i = int(np.flatnonzero(same)[0])
        raise ValueError(
            f"{what}: consecutive control points {i} and {(i + 1) % len(arr)} coincide"
        )
    arr.setflags(write=False)
    return arr


def _check_index(i: int, n: int) -> int:
    if not -n <= i < n:
        raise IndexError(f"control point index {i} out of range for {n} points")
    return i % n


def _hermite_coeffs(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    m0: NDArray[np.float64],
    m1: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``[a, b, c, d]`` per segment (``(S, 4, 2)``) of the cubic Hermite segments from ``p0``
    (tangent ``m0``) to ``p1`` (tangent ``m1``), tangents in units of the local parameter."""
    a = 2 * p0 - 2 * p1 + m0 + m1
    b = -3 * p0 + 3 * p1 - 2 * m0 - m1
    coeffs = np.stack([a, b, m0, p0], axis=1)
    coeffs.setflags(write=False)
    return coeffs


class _PiecewiseCubic:
    """Evaluation, polygonisation and length shared by curves made of one cubic per
    segment. Subclasses provide ``points``, ``closed`` and ``_coeffs`` (``(S, 4, 2)``,
    ``P(s) = ((a s + b) s + c) s + d`` on segment ``i`` with ``s = u - i``)."""

    points: Points
    closed: bool

    @property
    def tangents(self) -> NDArray[np.float64]:
        """``(S, 2, 2)``: ``dP/du`` at the start (``[:, 0]``) and end (``[:, 1]``) of each
        segment, in metres per unit of ``u``."""
        raise NotImplementedError

    @cached_property
    def _coeffs(self) -> NDArray[np.float64]:
        """Per segment ``[a, b, c, d]`` with ``P(s) = ((a s + b) s + c) s + d``, shape (S, 4, 2)."""
        p = self.points
        nxt = np.roll(p, -1, axis=0) if self.closed else p[1:]
        cur = p if self.closed else p[:-1]
        t = self.tangents
        return _hermite_coeffs(cur, nxt, t[:, 0], t[:, 1])

    @property
    def control_points(self) -> Points:
        return self.points

    @property
    def n_segments(self) -> int:
        return len(self.points) if self.closed else len(self.points) - 1

    def _split_param(self, u: ArrayLike) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        uu = np.atleast_1d(np.asarray(u, dtype=np.float64))
        if uu.ndim != 1:
            raise ValueError(f"parameters must be a scalar or 1-D, got shape {uu.shape}")
        s = self.n_segments
        if np.any(~np.isfinite(uu)) or np.any(uu < 0) or np.any(uu > s):
            raise ValueError(f"parameters must lie in [0, {s}]")
        seg = np.minimum(np.floor(uu).astype(np.intp), s - 1)
        return seg, uu - seg

    def _eval(self, seg: NDArray[np.intp], s: NDArray[np.float64]) -> Points:
        c = self._coeffs[seg]
        t = s[:, None]
        out: Points = ((c[:, 0] * t + c[:, 1]) * t + c[:, 2]) * t + c[:, 3]
        return out

    def evaluate(self, u: ArrayLike) -> Points:
        """Points at global parameters ``u`` in ``[0, n_segments]``, shape ``(k, 2)``."""
        seg, s = self._split_param(u)
        return self._eval(seg, s)

    def derivative(self, u: ArrayLike) -> Points:
        """``dP/du`` at global parameters ``u``, shape ``(k, 2)`` (metres per unit of ``u``)."""
        seg, s = self._split_param(u)
        c = self._coeffs[seg]
        t = s[:, None]
        out: Points = (3 * c[:, 0] * t + 2 * c[:, 1]) * t + c[:, 2]
        return out

    def polyline_with_params(self, tol: float) -> tuple[Points, NDArray[np.float64]]:
        """:meth:`polyline` and the global parameter of each of its vertices.

        Adaptive, starting from one interval per segment: an interval is halved while the
        curve strays more than ``tol`` from its chord. On an interval the curve is a cubic,
        so its distance across the chord is ``s (1 - s) (a s + b)``; fitting ``a, b`` at
        ``s = 1/4, 3/4`` gives its exact maximum. Overshoot along the chord is checked at
        ``s = 1/4, 1/2, 3/4``. Control points are copied exactly.

        ``ValueError`` if ``tol`` is not above floating-point noise
        (``64 * eps * max|coordinate|``) or the result would exceed
        :data:`MAX_POLYLINE_VERTICES` vertices. Intervals narrower than ``2**-30`` in ``u``
        are not halved further.
        """
        if not tol > 0:
            raise ValueError(f"tol must be positive, got {tol}")
        floor = _NOISE_FACTOR * float(np.abs(self.points).max())
        if tol < floor:
            raise ValueError(
                f"tol={tol:g} m is below the floating-point noise of these coordinates "
                f"({floor:.3g} m)"
            )
        n_seg = self.n_segments
        seg = np.arange(n_seg, dtype=np.intp)
        lo = np.zeros(n_seg)
        hi = np.ones(n_seg)
        done_seg: list[NDArray[np.intp]] = []
        done_lo: list[NDArray[np.float64]] = []
        n_done = 0
        probes = np.array([0.25, 0.5, 0.75])
        while len(seg):
            if n_done + 2 * len(seg) > MAX_POLYLINE_VERTICES:
                raise ValueError(
                    f"tol={tol:g} m needs more than {MAX_POLYLINE_VERTICES} polyline vertices"
                )
            a = self._eval(seg, lo)
            b = self._eval(seg, hi)
            ss = lo[:, None] + (hi - lo)[:, None] * probes
            mids = self._eval(np.repeat(seg, 3), ss.ravel()).reshape(-1, 3, 2)
            dev = _point_segment_distance(mids, a[:, None, :], b[:, None, :]).max(axis=1)
            dev = np.maximum(dev, _max_cubic_offset(a, b, mids[:, 0], mids[:, 2]))
            bad = (dev > tol) & (hi - lo >= 2 * _MIN_INTERVAL)
            done_seg.append(seg[~bad])
            done_lo.append(lo[~bad])
            n_done += int((~bad).sum())
            mid = 0.5 * (lo[bad] + hi[bad])
            seg = np.concatenate([seg[bad], seg[bad]])
            lo, hi = np.concatenate([lo[bad], mid]), np.concatenate([mid, hi[bad]])
        all_seg = np.concatenate(done_seg)
        all_lo = np.concatenate(done_lo)
        order = np.lexsort((all_lo, all_seg))
        all_seg, all_lo = all_seg[order], all_lo[order]
        pts = self._eval(all_seg, all_lo)
        at_cp = all_lo == 0.0
        pts[at_cp] = self.points[all_seg[at_cp]]
        params = all_seg + all_lo
        if not self.closed:
            pts = np.concatenate([pts, self.points[-1:]])
            params = np.concatenate([params, [float(n_seg)]])
        pts.setflags(write=False)
        params.setflags(write=False)
        return pts, params

    def polyline(self, tol: float) -> Points:
        return self.polyline_with_params(tol)[0]

    def segment_lengths(self) -> NDArray[np.float64]:
        """Arc length of each segment in metres, shape ``(n_segments,)``."""
        n_seg = self.n_segments
        k = _LENGTH_SUBINTERVALS
        sub = (np.arange(k)[:, None] + 0.5 * (_GL_NODES[None, :] + 1.0)) / k  # (k, g)
        s = np.tile(sub.ravel(), n_seg)
        seg = np.repeat(np.arange(n_seg, dtype=np.intp), sub.size)
        c = self._coeffs[seg]
        t = s[:, None]
        d = (3 * c[:, 0] * t + 2 * c[:, 1]) * t + c[:, 2]
        speed = np.linalg.norm(d, axis=1).reshape(n_seg, k, -1)
        out: NDArray[np.float64] = (speed * _GL_WEIGHTS).sum(axis=(1, 2)) * (0.5 / k)
        return out

    def length(self) -> float:
        return float(self.segment_lengths().sum())

    def to_hermite(self) -> HermiteCurve:
        """The same geometry as a :class:`HermiteCurve` (explicit tangents)."""
        return HermiteCurve(self.points, self.tangents, self.closed)

    def split_at(self, u: float) -> tuple[HermiteCurve, HermiteCurve]:
        """Cut an open curve at global parameter ``0 < u < n_segments`` into two
        :class:`HermiteCurve` pieces with exactly the original geometry (up to round-off).

        The first piece ends and the second starts at ``evaluate(u)``. At an integer ``u``
        (a control point) the pieces keep the original segments as they are. ``ValueError``
        if the cut point coincides with a control point in floating point.
        """
        if self.closed:
            raise ValueError("split_at() needs an open curve; use opened() first")
        n_seg = self.n_segments
        if not 0.0 < u < n_seg:
            raise ValueError(f"u must lie strictly inside (0, {n_seg}), got {u}")
        tan = self.tangents
        k = int(np.floor(u))
        s = float(u - k)
        if s == 0.0:
            return (
                HermiteCurve(self.points[: k + 1], tan[:k]),
                HermiteCurve(self.points[k:], tan[k:]),
            )
        x = self.evaluate([u])[0]
        d = self.derivative([u])[0]
        left_tan = np.concatenate([tan[:k], [[tan[k, 0] * s, d * s]]])
        right_tan = np.concatenate([[[d * (1 - s), tan[k, 1] * (1 - s)]], tan[k + 1 :]])
        left = np.concatenate([self.points[: k + 1], [x]])
        right = np.concatenate([[x], self.points[k + 1 :]])
        return HermiteCurve(left, left_tan), HermiteCurve(right, right_tan)


def _phantom(xy: ArrayLike | None, neighbour: NDArray[np.float64], which: str) -> Points | None:
    if xy is None:
        return None
    arr = np.array(xy, dtype=np.float64).reshape(-1)
    if arr.shape != (2,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{which} phantom must be a finite (x, y) pair")
    if np.array_equal(arr, neighbour):
        raise ValueError(f"{which} phantom coincides with the end control point")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, eq=False, init=False)
class CatmullRom(_PiecewiseCubic):
    """A centripetal (``alpha = 0.5``) Catmull-Rom spline through ``points``.

    ``alpha`` is kept as a parameter for validation and comparison: ``0`` is the uniform
    and ``1`` the chordal variant; only ``0.5`` carries the no-cusp guarantee.
    Consecutive control points must differ (closed: including last-to-first).
    ``start_phantom``/``end_phantom`` (open curves only) replace the extrapolated phantom
    points that set the end tangents; they must differ from the end control point and
    are kept unchanged by every edit (:meth:`reversed` swaps them).
    Instances are immutable; equality is identity.
    """

    points: Points
    closed: bool
    alpha: float
    start_phantom: Points | None
    end_phantom: Points | None

    def __init__(
        self,
        points: ArrayLike,
        closed: bool = False,
        alpha: float = 0.5,
        *,
        start_phantom: ArrayLike | None = None,
        end_phantom: ArrayLike | None = None,
    ) -> None:
        pts = _control_points(points, closed, "spline")
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "closed", bool(closed))
        object.__setattr__(self, "alpha", float(alpha))
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")
        if closed and (start_phantom is not None or end_phantom is not None):
            raise ValueError("a closed curve has no phantom points")
        object.__setattr__(self, "start_phantom", _phantom(start_phantom, pts[0], "start"))
        object.__setattr__(self, "end_phantom", _phantom(end_phantom, pts[-1], "end"))

    @cached_property
    def tangents(self) -> NDArray[np.float64]:
        p = self.points
        if self.closed:
            q = np.concatenate([p[-1:], p, p[:2]])
        else:
            first = 2 * p[:1] - p[1:2] if self.start_phantom is None else self.start_phantom[None]
            last = 2 * p[-1:] - p[-2:-1] if self.end_phantom is None else self.end_phantom[None]
            q = np.concatenate([first, p, last])
        s = self.n_segments
        q0, q1, q2, q3 = q[:s], q[1 : s + 1], q[2 : s + 2], q[3 : s + 3]
        dt0 = np.linalg.norm(q1 - q0, axis=1, keepdims=True) ** self.alpha
        dt1 = np.linalg.norm(q2 - q1, axis=1, keepdims=True) ** self.alpha
        dt2 = np.linalg.norm(q3 - q2, axis=1, keepdims=True) ** self.alpha
        m1 = dt1 * ((q1 - q0) / dt0 - (q2 - q0) / (dt0 + dt1) + (q2 - q1) / dt1)
        m2 = dt1 * ((q2 - q1) / dt1 - (q3 - q1) / (dt1 + dt2) + (q3 - q2) / dt2)
        out = np.stack([m1, m2], axis=1)
        out.setflags(write=False)
        return out

    def _with_points(
        self,
        points: ArrayLike,
        closed: bool | None = None,
        phantoms: tuple[ArrayLike | None, ArrayLike | None] | None = None,
    ) -> CatmullRom:
        closed = self.closed if closed is None else closed
        if phantoms is None:
            phantoms = (self.start_phantom, self.end_phantom)
        start, end = (None, None) if closed else phantoms
        return CatmullRom(points, closed, self.alpha, start_phantom=start, end_phantom=end)

    def moved(self, i: int, xy: ArrayLike) -> CatmullRom:
        i = _check_index(i, len(self.points))
        pts = self.points.copy()
        pts[i] = np.asarray(xy, dtype=np.float64)
        return self._with_points(pts)

    def inserted(self, i: int, xy: ArrayLike) -> CatmullRom:
        """A copy with a new control point inserted before index ``i`` (``0 <= i <= n``)."""
        if not 0 <= i <= len(self.points):
            raise IndexError(f"insertion index {i} out of range for {len(self.points)} points")
        return self._with_points(np.insert(self.points, i, np.asarray(xy, np.float64), axis=0))

    def removed(self, i: int) -> CatmullRom:
        i = _check_index(i, len(self.points))
        return self._with_points(np.delete(self.points, i, axis=0))

    def reversed(self) -> CatmullRom:
        pts = self.points[::-1]
        if self.closed:
            pts = np.roll(pts, 1, axis=0)  # keep P_0 first
        return self._with_points(pts, phantoms=(self.end_phantom, self.start_phantom))

    def split(self, i: int) -> tuple[CatmullRom, CatmullRom]:
        """Split an open curve at interior control point ``i`` into ``P_0..P_i`` and ``P_i..``.

        Exact: the halves take the neighbouring control points (``P_{i+1}`` and
        ``P_{i-1}``) as phantoms, so together they trace exactly the original curve.
        """
        if self.closed:
            raise ValueError("split() needs an open curve; use opened() first")
        if not 0 < i < len(self.points) - 1:
            raise IndexError(f"can only split at an interior control point, got {i}")
        p = self.points
        first = self._with_points(p[: i + 1], phantoms=(self.start_phantom, p[i + 1]))
        second = self._with_points(p[i:], phantoms=(p[i - 1], self.end_phantom))
        return first, second

    def opened(self, i: int = 0) -> CatmullRom:
        """The closed curve cut open at control point ``i``: an open curve from ``P_i`` back
        to ``P_i`` (``n + 1`` points). Exact: ``P_{i-1}`` and ``P_{i+1}`` become the
        phantoms, so the geometry is unchanged."""
        if not self.closed:
            raise ValueError("opened() needs a closed curve")
        i = _check_index(i, len(self.points))
        pts = np.roll(self.points, -i, axis=0)
        return self._with_points(
            np.concatenate([pts, pts[:1]]), closed=False, phantoms=(pts[-1], pts[1])
        )


@dataclass(frozen=True, eq=False, init=False)
class HermiteCurve(_PiecewiseCubic):
    """A piecewise cubic Hermite curve: through ``points``, with explicit tangents.

    ``tangents`` has shape ``(S, 2, 2)``: ``dP/du`` at the start and at the end of each
    segment (metres per unit of the global parameter ``u``, which is uniform per segment
    as for :class:`CatmullRom`). Produced by :meth:`CatmullRom.split_at` and
    :meth:`CatmullRom.to_hermite`; it can be cut anywhere without changing its geometry.

    Edits keep the tangents: :meth:`moved` moves a control point and bends only its two
    adjacent segments. The no-cusp guarantee of Catmull-Rom curves does *not* carry over
    to edited Hermite curves; feature layers re-validate (simplicity) after every edit.
    """

    points: Points
    closed: bool
    hermite_tangents: NDArray[np.float64]

    def __init__(self, points: ArrayLike, tangents: ArrayLike, closed: bool = False) -> None:
        pts = _control_points(points, closed, "hermite curve")
        n_seg = len(pts) if closed else len(pts) - 1
        tan = np.array(tangents, dtype=np.float64)
        if tan.shape != (n_seg, 2, 2):
            raise ValueError(f"tangents must have shape ({n_seg}, 2, 2), got {tan.shape}")
        if not np.all(np.isfinite(tan)):
            raise ValueError("tangents must be finite")
        tan.setflags(write=False)
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "closed", bool(closed))
        object.__setattr__(self, "hermite_tangents", tan)

    @property
    def tangents(self) -> NDArray[np.float64]:
        return self.hermite_tangents

    def moved(self, i: int, xy: ArrayLike) -> HermiteCurve:
        i = _check_index(i, len(self.points))
        pts = self.points.copy()
        pts[i] = np.asarray(xy, dtype=np.float64)
        return HermiteCurve(pts, self.hermite_tangents, self.closed)

    def reversed(self) -> HermiteCurve:
        pts = self.points[::-1]
        tan = -self.hermite_tangents[::-1, ::-1]
        if self.closed:
            pts = np.roll(pts, 1, axis=0)  # keep P_0 first
        return HermiteCurve(pts, tan, self.closed)

    def split(self, i: int) -> tuple[HermiteCurve, HermiteCurve]:
        """Split an open curve at interior control point ``i`` (exact)."""
        if not 0 < i < len(self.points) - 1:
            raise IndexError(f"can only split at an interior control point, got {i}")
        return self.split_at(float(i))


@dataclass(frozen=True, eq=False, init=False)
class Polyline:
    """A fixed piecewise-linear curve, e.g. an edge snapped to mesh edges.

    Same interface as :class:`CatmullRom`; ``polyline(tol)`` returns the vertices as-is.
    """

    points: Points
    closed: bool

    def __init__(self, points: ArrayLike, closed: bool = False) -> None:
        object.__setattr__(self, "points", _control_points(points, closed, "polyline"))
        object.__setattr__(self, "closed", bool(closed))

    @property
    def control_points(self) -> Points:
        return self.points

    @property
    def n_segments(self) -> int:
        return len(self.points) if self.closed else len(self.points) - 1

    def polyline(self, tol: float) -> Points:
        if not tol > 0:
            raise ValueError(f"tol must be positive, got {tol}")
        return self.points

    def segment_lengths(self) -> NDArray[np.float64]:
        nxt = np.roll(self.points, -1, axis=0) if self.closed else self.points[1:]
        cur = self.points if self.closed else self.points[:-1]
        out: NDArray[np.float64] = np.linalg.norm(nxt - cur, axis=1)
        return out

    def length(self) -> float:
        return float(self.segment_lengths().sum())

    def moved(self, i: int, xy: ArrayLike) -> Polyline:
        i = _check_index(i, len(self.points))
        pts = self.points.copy()
        pts[i] = np.asarray(xy, dtype=np.float64)
        return Polyline(pts, self.closed)

    def inserted(self, i: int, xy: ArrayLike) -> Polyline:
        if not 0 <= i <= len(self.points):
            raise IndexError(f"insertion index {i} out of range for {len(self.points)} points")
        return Polyline(np.insert(self.points, i, np.asarray(xy, np.float64), axis=0), self.closed)

    def removed(self, i: int) -> Polyline:
        i = _check_index(i, len(self.points))
        return Polyline(np.delete(self.points, i, axis=0), self.closed)

    def reversed(self) -> Polyline:
        pts = self.points[::-1]
        if self.closed:
            pts = np.roll(pts, 1, axis=0)
        return Polyline(pts, self.closed)

    def split(self, i: int) -> tuple[Polyline, Polyline]:
        if self.closed:
            raise ValueError("split() needs an open polyline; use opened() first")
        if not 0 < i < len(self.points) - 1:
            raise IndexError(f"can only split at an interior vertex, got {i}")
        return Polyline(self.points[: i + 1]), Polyline(self.points[i:])

    def opened(self, i: int = 0) -> Polyline:
        if not self.closed:
            raise ValueError("opened() needs a closed polyline")
        i = _check_index(i, len(self.points))
        pts = np.roll(self.points, -i, axis=0)
        return Polyline(np.concatenate([pts, pts[:1]]))


def _max_cubic_offset(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    p1: NDArray[np.float64],
    p3: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Max over ``s`` in [0, 1] of the distance across chord ``a -> b`` of a cubic through
    ``a`` (s=0), ``p1`` (s=1/4), ``p3`` (s=3/4), ``b`` (s=1)."""
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    safe = np.where(length > 0, length, 1.0)
    nx, ny = -d[:, 1] / safe, d[:, 0] / safe
    f1 = (p1[:, 0] - a[:, 0]) * nx + (p1[:, 1] - a[:, 1]) * ny
    f3 = (p3[:, 0] - a[:, 0]) * nx + (p3[:, 1] - a[:, 1]) * ny
    # f(s) = s (1 - s) (al s + be) = -al s^3 + (al - be) s^2 + be s
    al = 32.0 * (f3 - f1) / 3.0
    be = 16.0 * f1 / 3.0 - al / 4.0
    qa, qb, qc = -3.0 * al, 2.0 * (al - be), be  # f'(s) = qa s^2 + qb s + qc
    disc = np.sqrt(np.maximum(qb * qb - 4.0 * qa * qc, 0.0))
    q = -0.5 * (qb + np.where(qb >= 0, disc, -disc))
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = np.where(qa != 0, q / qa, 0.5)
        r2 = np.where(q != 0, qc / q, 0.5)
    best = np.zeros(len(a))
    for r in (r1, r2, np.full(len(a), 0.5)):
        s = np.clip(np.nan_to_num(r, nan=0.5), 0.0, 1.0)
        best = np.maximum(best, np.abs(s * (1.0 - s) * (al * s + be)))
    return np.where(length > 0, best, np.inf)


def _point_segment_distance(
    p: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Distance from points ``p`` to segments ``[a, b]`` (broadcasting over leading axes)."""
    ab = b - a
    ap = p - a
    denom = np.sum(ab * ab, axis=-1)
    t = np.where(denom > 0, np.sum(ap * ab, axis=-1) / np.where(denom > 0, denom, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    out: NDArray[np.float64] = np.linalg.norm(ap - t[..., None] * ab, axis=-1)
    return out
