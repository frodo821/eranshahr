"""Voyage times through a corrected current field (``docs/ocean-currents.md`` §3 ④).

**Flow inside the cells.** :func:`face_flow` puts a normal velocity on every fine face of
the water grid's fine mask (rows northward):

- a face between two water cells: the mean of the two cells' reference flow normal to
  it, plus the correction ``grad phi``: ``(phi_j - phi_i) / d_ij`` on an opening between
  components, the component's estimated gradient
  (:meth:`~eranshahr.ocean.correction.Correction.component_gradient`) on a face inside
  one component (none on the fine grid itself, ``factor=1``);
- a coast face (water / land, or the grid's edge declared ``coast``): **zero** after the
  correction; without it (``correction=None``, the uncorrected reference) the sea cell's
  reference flow normal to the face;
- an artificial open edge: the sea cell's reference flow (``d phi / dn = 0``).

Inside a fine cell the flow is the lowest-order Raviart-Thomas reconstruction: the east
component varies linearly between the west and east face values, the north component
between the south and north ones. It keeps exactly the face fluxes (so zero normal flow
on the coast), reproduces a uniform flow exactly, and never uses a value from across
land: a cell's flow depends on its own four faces only.

**Voyages.** A boat keeps a constant speed ``v`` through the water and holds the track
of each leg (a geodesic between waypoints: a straight segment on a plane, a great circle
on the sphere). Passability and time are computed separately.

*Passability* does not sample the leg: :func:`leg_cells` lists every fine cell the leg
crosses, exactly. It finds all the parameters where the leg crosses a grid line (on a
plane the lines ``x = k``, ``y = j``; on the sphere the meridians, by intersecting the
great circle's plane with each meridian half-plane, and the parallels, by solving
``z(theta) = sin(lat_j)``), sorts them and takes the cell of the midpoint of each stretch
between two crossings (a traversal in the manner of Amanatides & Woo, on the leg's own
parameter). Rules for exact contacts (``ON_LINE_TOL`` = 1e-9 cell; crossings closer
than ``MERGE_TOL`` = 1e-12 of the leg are one crossing):

- a stretch of positive length inside a cell counts that cell (however short);
- a stretch that runs along a grid line counts the cells on **both** sides;
- a pass exactly through a vertex from one cell to the diagonal one also counts the
  better of the two side cells (water, else undetermined, else land): two land cells
  that meet only at a corner close the passage, as in the 4-connected water bodies of
  the water grid; one water side cell keeps it open;
- a cell touched only at a single point otherwise (a waypoint on its edge or corner, the
  leg leaving away from it) does not count: only cells the leg enters count;
- outside the grid counts as land.

A leg is ``land`` if any counted cell is land, else ``undetermined`` (未判定) if any is
water without a reference value. This does not depend on the integration step.

*Time* (only for legs whose cells are all water): each crossed stretch is cut into
pieces of at most ``step`` metres and the midpoint rule sums ``ds / v_g`` with the flow
of that stretch's own cell (the average of both cells on a grid line), where, with
``Q_par = Q . e`` along the track ``e`` and ``Q_perp`` across it,
``v_g = Q_par + sqrt(v^2 - |Q_perp|^2)``. A leg is

- ``cross_current`` if somewhere ``|Q_perp| > v`` (the boat cannot hold the track),
- ``adverse`` if somewhere ``v_g <= 0`` (no headway: e.g. against a current faster than
  ``v``; the opposite direction may still be possible: one-way legs),
- else ``ok`` with its time in seconds.

Both are decided for the **whole** of every crossed stretch, not at sample points
(:func:`_check_stretches`; ``step`` plays no part):

- *On a plane* the in-cell flow ``Q(f)`` is affine along a stretch (the east component
  is affine in the cell's ``s``, the north one in ``t``, and both are affine in ``f``)
  and ``e`` is constant, so ``Q_par`` and ``Q_perp`` are affine in ``f``. ``|Q_perp|`` is
  convex, so its maximum is at a stretch end; and ``v_g = Q_par + sqrt(v^2 - Q_perp^2)``
  is concave (``q -> sqrt(v^2 - q^2)`` is concave, composed with an affine map, plus an
  affine term), so its minimum is at a stretch end too. The two ends decide exactly.
- *On a sphere* the track turns and ``s``, ``t`` are not affine in the arc ``theta``.
  With ``phi_max`` the largest ``|latitude|`` of the stretch's cell(s), ``T = tan
  phi_max``, ``C = cos phi_max`` and the stretch's arc ``dth`` (radians), the great
  circle has ``|lat''| <= T``, ``|lon''| <= T / C`` and heading rate ``|alpha'| <= T``
  (Clairaut: ``cos(lat) sin(alpha)`` is constant). So, against ``Q_lin`` (``Q``
  interpolated linearly in ``theta`` between the stretch ends: ``Q`` at ``s_lin``,
  ``t_lin``) and the heading ``e_m`` at the stretch midpoint,
  ``|Q - Q_lin| <= eps_Q = |(du ds_max, dv dt_max)|`` with ``ds_max = dth^2/8 T/C /
  dlon``, ``dt_max = dth^2/8 T / dlat`` (``du``, ``dv``: the cell's change of ``u``
  across ``s``, of ``v`` across ``t``) and ``|e - e_m| <= T dth / 2``. Hence
  ``|Q_par - p~| , |Q_perp - q~| <= eps = eps_Q + max|Q_lin| T dth / 2`` with the affine
  ``p~ = Q_lin . e_m``, ``q~ = Q_lin x e_m``. Then ``max |Q_perp| <= max_ends |q~| +
  eps`` and ``min v_g >= min_ends (p~ - eps + sqrt(v^2 - (|q~| + eps)^2))`` (the bound is
  concave in ``theta``, so its minimum is at an end). A stretch passes when these bounds
  pass; it fails when the true flow fails at one of the points evaluated (its ends and
  midpoint); otherwise it is halved and both halves are checked again (``eps`` shrinks
  with the stretch). After ``MAX_HALVINGS`` halvings a stretch still undecided (its
  margin is then below about 1e-12 of the speeds) counts as failing. On a plane
  ``eps = 0`` and nothing is ever halved.

The bounds hold in exact arithmetic; floating-point rounding of the evaluated values
(relative ~1e-16) is not bounded separately. A leg is ``cross_current`` if any stretch
fails the cross-current test, else ``adverse`` if any fails the headway test; ``where``
is the first failing point found along the leg.

Times are seconds of sailing, a unit of their own: they are not the flat-walking
equivalent distances of the existing route costs and are never added to them.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eranshahr.ocean.correction import Correction
from eranshahr.ocean.watergrid import (
    Boundary,
    Geometry,
    PlanarGeometry,
    SphericalGeometry,
)

__all__ = [
    "CellState",
    "FaceFlow",
    "LegCells",
    "LegStatus",
    "Voyage",
    "face_flow",
    "geodesic_length",
    "leg_cells",
    "midpoint_cells",
    "voyage",
]

type FloatArray = NDArray[np.float64]


class CellState(IntEnum):
    LAND = 0
    WATER = 1
    UNDETERMINED = 2


class LegStatus(StrEnum):
    OK = "ok"
    LAND = "land"
    UNDETERMINED = "undetermined"
    CROSS_CURRENT = "cross_current"
    ADVERSE = "adverse"


@dataclass(frozen=True, slots=True)
class FaceFlow:
    """Normal velocities on the fine faces: ``ux`` (``(ny, nx+1)``, eastward, on the
    faces normal to x) and ``vy`` (``(ny+1, nx)``, northward), NaN on faces no water
    cell touches; ``state`` per cell (0 land, 1 water, 2 water without a value)."""

    geometry: Geometry
    ux: FloatArray
    vy: FloatArray
    state: NDArray[np.int8]

    @property
    def shape(self) -> tuple[int, int]:
        return self.state.shape[0], self.state.shape[1]

    def locate(self, x: Any, y: Any) -> tuple[NDArray[np.int64], NDArray[np.int64], Any, Any]:
        """Fine cell ``(row, col)`` and the position inside it ``(s, t)`` in ``[0, 1]``
        of points (metres on a plane, lon/lat on a sphere); rows/cols ``-1`` outside."""
        g = self.geometry
        if isinstance(g, PlanarGeometry):
            fx = (np.asarray(x, dtype=np.float64) - g.x0) / g.dx
            fy = (np.asarray(y, dtype=np.float64) - g.y0) / g.dy
        elif isinstance(g, SphericalGeometry):
            fx = (np.asarray(x, dtype=np.float64) - g.west) / g.dlon
            fy = (np.asarray(y, dtype=np.float64) - g.south) / g.dlat
        else:
            raise TypeError(f"unsupported geometry {type(g).__name__}")
        ny, nx = self.shape
        c = np.floor(fx).astype(np.int64)
        r = np.floor(fy).astype(np.int64)
        out = (c < 0) | (c >= nx) | (r < 0) | (r >= ny)
        c = np.where(out, -1, c)
        r = np.where(out, -1, r)
        return r, c, fx - np.floor(fx), fy - np.floor(fy)

    def velocity(self, x: Any, y: Any) -> tuple[FloatArray, FloatArray, NDArray[np.int8]]:
        """``(u, v, state)`` at points (NaN velocity where the state is not water;
        outside the grid counts as land)."""
        r, c, s, t = self.locate(x, y)
        inside = r >= 0
        rr, cc = np.where(inside, r, 0), np.where(inside, c, 0)
        state = np.where(inside, self.state[rr, cc], CellState.LAND).astype(np.int8)
        u = self.ux[rr, cc] * (1 - s) + self.ux[rr, cc + 1] * s
        v = self.vy[rr, cc] * (1 - t) + self.vy[rr + 1, cc] * t
        wet = state == CellState.WATER
        return np.where(wet, u, np.nan), np.where(wet, v, np.nan), state


def face_flow(
    u0: Any,
    v0: Any,
    water: Any,
    geometry: Geometry,
    *,
    boundary: Boundary | None = None,
    correction: Correction | None = None,
    undetermined: Any | None = None,
) -> FaceFlow:
    """Fine-face normal velocities of the reference ``(u0, v0)`` (finite on ``water``),
    corrected by ``correction`` if given (its grid must have the same fine mask), with
    ``undetermined`` water cells (no reference value) marked (see the module)."""
    w = np.asarray(water, dtype=bool)
    u = np.asarray(u0, dtype=np.float64)
    v = np.asarray(v0, dtype=np.float64)
    ny, nx = w.shape
    bnd = boundary or Boundary()
    if bnd.periodic_x:
        raise NotImplementedError("periodic grids are not supported by face_flow yet")
    if u.shape != w.shape or v.shape != w.shape:
        raise ValueError("u0, v0 and water must have the same shape")
    if not (np.isfinite(u[w]).all() and np.isfinite(v[w]).all()):
        raise ValueError("the reference flow must be finite on the water cells")
    ux = np.full((ny, nx + 1), np.nan)
    vy = np.full((ny + 1, nx), np.nan)
    uz = np.where(w, u, 0.0)
    vz = np.where(w, v, 0.0)
    corrected = correction is not None
    # interior x-faces between columns c-1 and c
    a, b = w[:, :-1], w[:, 1:]
    both = a & b
    ux[:, 1:-1] = np.where(both, 0.5 * (uz[:, :-1] + uz[:, 1:]), np.nan)
    coast_x = a ^ b
    ux[:, 1:-1] = np.where(
        coast_x, 0.0 if corrected else np.where(a, uz[:, :-1], uz[:, 1:]), ux[:, 1:-1]
    )
    a, b = w[:-1, :], w[1:, :]
    both_y = a & b
    vy[1:-1, :] = np.where(both_y, 0.5 * (vz[:-1, :] + vz[1:, :]), np.nan)
    coast_y = a ^ b
    vy[1:-1, :] = np.where(
        coast_y, 0.0 if corrected else np.where(a, vz[:-1, :], vz[1:, :]), vy[1:-1, :]
    )

    # outer edges: zero on a coast after the correction, else the edge cell's flow
    def edge(side: str, wet: Any, comp: Any) -> FloatArray:
        val = 0.0 if (side == "coast" and corrected) else comp
        return np.where(wet, val, np.nan)

    ux[:, 0] = edge(bnd.west, w[:, 0], u[:, 0])
    ux[:, nx] = edge(bnd.east, w[:, -1], u[:, -1])
    vy[0, :] = edge(bnd.south, w[0, :], v[0, :])
    vy[ny, :] = edge(bnd.north, w[-1, :], v[-1, :])
    if correction is not None:
        g = correction.grid
        if g.shape != w.shape or not np.array_equal(g.water, w):
            raise ValueError("the correction's water grid must have the same fine mask")
        comp = g.component
        gx, gy = correction.component_gradient()
        # faces inside one component: its estimated gradient
        same_x = both & (comp[:, :-1] == comp[:, 1:])
        ux[:, 1:-1] += np.where(same_x, gx[np.maximum(comp[:, :-1], 0)], 0.0)
        same_y = both_y & (comp[:-1, :] == comp[1:, :])
        vy[1:-1, :] += np.where(same_y, gy[np.maximum(comp[:-1, :], 0)], 0.0)
        # faces of openings: (phi_j - phi_i) / d
        op = g.openings
        grad = (correction.phi[op.j] - correction.phi[op.i]) / op.dist
        fg = grad[op.face_open]
        axis = op.axis[op.face_open]
        r, cm = np.divmod(op.face_minus, nx)
        xs = axis == 0
        ux[r[xs], cm[xs] + 1] += fg[xs]
        vy[r[~xs] + 1, cm[~xs]] += fg[~xs]
    state = np.where(w, CellState.WATER, CellState.LAND).astype(np.int8)
    if undetermined is not None:
        und = np.asarray(undetermined, dtype=bool)
        state[und & ~w] = CellState.UNDETERMINED
    return FaceFlow(geometry, ux, vy, state)


@dataclass(frozen=True, slots=True)
class LegCells:
    """The fine cells a leg crosses (see the module): ``cells`` ``(k, 2)`` (row, col) in
    order along the leg, ``(-1, -1)`` outside the grid; ``f0``/``f1`` the stretch of the
    leg (fraction of its length) in each; ``on_line`` the stretches that run along a grid
    line (their second cell is in ``side``); ``vertex`` the extra cells counted at exact
    vertex passes (the better side cell, see the module)."""

    cells: NDArray[np.int64]
    f0: FloatArray
    f1: FloatArray
    side: NDArray[np.int64]
    on_line: NDArray[np.bool_]
    vertex: NDArray[np.int64]
    vertex_f: FloatArray

    def all_cells(self) -> NDArray[np.int64]:
        """Every counted cell (crossed, run-along side cells and vertex cells), unique,
        in order of first appearance."""
        parts = [self.cells, self.side[self.on_line], self.vertex]
        allc = np.concatenate([p.reshape(-1, 2) for p in parts])
        _u, first = np.unique(allc, axis=0, return_index=True)
        return allc[np.sort(first)]


@dataclass(frozen=True, slots=True)
class Voyage:
    """A voyage along waypoints: overall status (the first leg that is not ``ok``
    decides), time (s, NaN unless ``ok``), distance (m), per-leg statuses, times and
    lengths, where the first problem is (a point, or ``None``) and the cells each leg
    counts (``LegCells.all_cells``; empty without a flow)."""

    status: LegStatus
    time_s: float
    distance_m: float
    legs: tuple[tuple[LegStatus, float, float], ...]
    where: tuple[float, float] | None
    cells: tuple[NDArray[np.int64], ...] = ()


def _unit(lon: float, lat: float) -> FloatArray:
    lam, phi = math.radians(lon), math.radians(lat)
    return np.array([math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)])


def _wrap180(d: Any) -> Any:
    return (np.asarray(d) + 180.0) % 360.0 - 180.0


class _Leg:
    """A leg as a function of the fraction ``f`` of its length: positions (metres or
    lon/lat), unit track direction (east, north) and continuous grid indices."""

    def __init__(self, geometry: Geometry, p0: Sequence[float], p1: Sequence[float]) -> None:
        self.geometry = geometry
        if isinstance(geometry, SphericalGeometry):
            a, b = _unit(float(p0[0]), float(p0[1])), _unit(float(p1[0]), float(p1[1]))
            self.omega = math.acos(max(-1.0, min(1.0, float(a @ b))))
            if self.omega < 1e-15:
                raise ValueError("a leg needs two different points")
            if self.omega > math.pi - 1e-9:
                raise ValueError("a leg must be shorter than half a great circle")
            n = np.cross(a, b)
            self.n = n / np.linalg.norm(n)
            self.a = a
            self.t = np.cross(self.n, a)  # unit tangent at a, towards b
            self.length = geometry.radius * self.omega
            # longitudes on one branch, starting from the grid's west edge
            self.lon0 = geometry.west + (float(p0[0]) - geometry.west) % 360.0
            self.dlon = float(_wrap180(float(p1[0]) - float(p0[0])))
            if abs(abs(self.dlon) - 180.0) < 1e-9:
                raise ValueError("a leg through a pole is not supported")
        elif isinstance(geometry, PlanarGeometry):
            self.x0, self.y0 = float(p0[0]), float(p0[1])
            self.x1, self.y1 = float(p1[0]), float(p1[1])
            self.length = math.hypot(self.x1 - self.x0, self.y1 - self.y0)
            if self.length == 0:
                raise ValueError("a leg needs two different points")
        else:
            raise TypeError(f"unsupported geometry {type(geometry).__name__}")

    def at(self, f: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """``(x, y, e_east, e_north)`` at fractions ``f``."""
        g = self.geometry
        if isinstance(g, SphericalGeometry):
            th = np.asarray(f, dtype=np.float64) * self.omega
            pts = np.cos(th)[:, None] * self.a + np.sin(th)[:, None] * self.t
            tang = -np.sin(th)[:, None] * self.a + np.cos(th)[:, None] * self.t
            raw = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
            lon = self.lon0 + _wrap180(raw - self.lon0)
            lat = np.degrees(np.arcsin(np.clip(pts[:, 2], -1.0, 1.0)))
            lam, phi = np.radians(lon), np.radians(lat)
            east = np.stack([-np.sin(lam), np.cos(lam), np.zeros_like(lam)], axis=-1)
            north = np.stack(
                [-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)], axis=-1
            )
            ee, en = (tang * east).sum(axis=1), (tang * north).sum(axis=1)
            norm = np.hypot(ee, en)
            return lon, lat, ee / norm, en / norm
        ff = np.asarray(f, dtype=np.float64)
        ex, ey = (self.x1 - self.x0) / self.length, (self.y1 - self.y0) / self.length
        return (
            self.x0 + ff * (self.x1 - self.x0),
            self.y0 + ff * (self.y1 - self.y0),
            np.full(ff.shape, ex),
            np.full(ff.shape, ey),
        )

    def index(self, f: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Continuous grid indices ``(fx, fy)`` (cell ``(floor(fy), floor(fx))``)."""
        g = self.geometry
        x, y, _e, _n = self.at(f)
        if isinstance(g, SphericalGeometry):
            return (x - g.west) / g.dlon, (y - g.south) / g.dlat
        assert isinstance(g, PlanarGeometry)
        return (x - g.x0) / g.dx, (y - g.y0) / g.dy

    def crossings(self, shape: tuple[int, int]) -> FloatArray:
        """Fractions ``0 < f < 1`` where the leg crosses a grid line of the grid
        (``x = k`` for ``0 <= k <= nx``, ``y = j`` for ``0 <= j <= ny``), sorted."""
        ny, nx = shape
        g = self.geometry
        out: list[FloatArray] = []
        if isinstance(g, PlanarGeometry):
            for c0, c1, size, origin, n in (
                (self.x0, self.x1, g.dx, g.x0, nx),
                (self.y0, self.y1, g.dy, g.y0, ny),
            ):
                i0, i1 = (c0 - origin) / size, (c1 - origin) / size
                if i0 == i1:
                    continue  # along a line or parallel to it: no crossing
                lo, hi = min(i0, i1), max(i0, i1)
                k = np.arange(max(math.ceil(lo), 0), min(math.floor(hi), n) + 1, dtype=np.float64)
                out.append((k - i0) / (i1 - i0))
        else:
            assert isinstance(g, SphericalGeometry)
            # meridians x = k: the longitude changes monotonically along a minor arc
            l0, l1 = self.lon0, self.lon0 + self.dlon
            i0, i1 = (l0 - g.west) / g.dlon, (l1 - g.west) / g.dlon
            if abs(i1 - i0) > 1e-12:
                lo, hi = min(i0, i1), max(i0, i1)
                k = np.arange(max(math.ceil(lo), 0), min(math.floor(hi), nx) + 1, dtype=np.float64)
                lam = np.radians(g.west + k * g.dlon)
                m = np.stack([-np.sin(lam), np.cos(lam), np.zeros_like(lam)], axis=-1)
                d = np.cross(self.n, m)
                dn = np.linalg.norm(d, axis=1)
                ok = dn > 1e-15
                d = d[ok] / dn[ok, None]
                lam = lam[ok]
                # the intersection on the meridian's own half (longitude lam, not lam+180)
                sgn = np.sign(d[:, 0] * np.cos(lam) + d[:, 1] * np.sin(lam))
                d = d * np.where(sgn == 0, 1.0, sgn)[:, None]
                th = np.arctan2(d @ self.t, d @ self.a)
                out.append(th / self.omega)
            # parallels y = j: z(th) = a_z cos th + t_z sin th = sin(lat_j)
            r = math.hypot(self.a[2], self.t[2])
            if r > 1e-15:
                alpha = math.atan2(self.t[2], self.a[2])
                j = np.arange(0, ny + 1, dtype=np.float64)
                sj = np.sin(np.radians(g.south + j * g.dlat)) / r
                sj = sj[np.abs(sj) <= 1.0]
                base = np.arccos(sj)
                for th in (alpha + base, alpha - base):
                    th = np.mod(th, 2 * math.pi)
                    out.append(th / self.omega)
        if not out:
            return np.zeros(0)
        f = np.concatenate(out)
        f = f[(f > 0.0) & (f < 1.0)]
        return np.unique(f)


ON_LINE_TOL = 1e-9
"""Distance (in cells) within which a point counts as exactly on a grid line."""
MERGE_TOL = 1e-12
"""Crossings closer than this (fraction of the leg) are one crossing (a vertex)."""


def _near_int(v: FloatArray) -> NDArray[np.bool_]:
    return np.asarray(np.abs(v - np.round(v)) <= ON_LINE_TOL)


def _cell_of(fx: Any, fy: Any, shape: tuple[int, int]) -> NDArray[np.int64]:
    ny, nx = shape
    c = np.floor(fx).astype(np.int64)
    r = np.floor(fy).astype(np.int64)
    out = (c < 0) | (c >= nx) | (r < 0) | (r >= ny)
    return np.stack([np.where(out, -1, r), np.where(out, -1, c)], axis=-1)


def _state_of(state: NDArray[np.int8], cells: NDArray[np.int64]) -> NDArray[np.int8]:
    inside = cells[:, 0] >= 0
    rr, cc = np.where(inside, cells[:, 0], 0), np.where(inside, cells[:, 1], 0)
    return np.where(inside, state[rr, cc], CellState.LAND).astype(np.int8)


def leg_cells(
    geometry: Geometry,
    state: NDArray[np.int8],
    p0: Sequence[float],
    p1: Sequence[float],
) -> LegCells:
    """The cells the leg ``p0 -> p1`` crosses on the grid of ``state`` (see the module;
    ``state`` decides only the vertex rule's side cell)."""
    return _leg_cells(_Leg(geometry, p0, p1), state)


def _leg_cells(leg: _Leg, state: NDArray[np.int8]) -> LegCells:
    shape = (state.shape[0], state.shape[1])
    cuts = leg.crossings(shape)
    if cuts.size:
        keep = np.concatenate([[True], np.diff(cuts) > MERGE_TOL])
        cuts = cuts[keep]
        cuts = cuts[(cuts > MERGE_TOL) & (cuts < 1.0 - MERGE_TOL)]
    bounds = np.concatenate([[0.0], cuts, [1.0]])
    f0, f1 = bounds[:-1], bounds[1:]
    fm = 0.5 * (f0 + f1)
    fx, fy = leg.index(fm)
    cells = _cell_of(fx, fy, shape)
    # stretches along a grid line: midpoint and both ends on the same line
    ex0, ey0 = leg.index(f0)
    ex1, ey1 = leg.index(f1)
    on_x = _near_int(fx) & _near_int(ex0) & _near_int(ex1)
    on_y = _near_int(fy) & _near_int(ey0) & _near_int(ey1)
    side = cells.copy()
    kx = np.round(fx).astype(np.int64)
    ky = np.round(fy).astype(np.int64)
    # the cell on the other side of the line (the floor picks the east/north one)
    side_x = _cell_of(kx - 0.5, fy, shape)
    side_y = _cell_of(fx, ky - 0.5, shape)
    cells = np.where(on_x[:, None], _cell_of(kx + 0.5, fy, shape), cells)
    cells = np.where(on_y[:, None], _cell_of(fx, ky + 0.5, shape), cells)
    side = np.where(on_x[:, None], side_x, np.where(on_y[:, None], side_y, side))
    on_line = on_x | on_y
    # exact vertex passes between two stretches
    vertex: list[NDArray[np.int64]] = []
    vertex_f: list[float] = []
    if cuts.size:
        vx, vy = leg.index(cuts)
        at_v = _near_int(vx) & _near_int(vy)
        for i in np.flatnonzero(at_v):
            before, after = cells[i], cells[i + 1]
            kx_, ky_ = round(float(vx[i])), round(float(vy[i]))
            around = np.array(
                [[ky_ - 1, kx_ - 1], [ky_ - 1, kx_], [ky_, kx_ - 1], [ky_, kx_]], dtype=np.int64
            )
            around = _cell_of(around[:, 1] + 0.5, around[:, 0] + 0.5, shape)
            used = {tuple(before), tuple(after)}
            if on_line[i] or on_line[i + 1]:
                continue  # turning onto or off a grid line: its side cells already count
            others = [c for c in around if tuple(c) not in used]
            if len(others) != 2:
                continue  # not a diagonal pass (e.g. outside the grid)
            st = _state_of(state, np.array(others))
            # the better side cell: water > undetermined > land
            rank = np.select(
                [st == CellState.WATER, st == CellState.UNDETERMINED], [2, 1], default=0
            )
            vertex.append(np.asarray(others[int(np.argmax(rank))], dtype=np.int64))
            vertex_f.append(float(cuts[i]))
    vert = np.array(vertex, dtype=np.int64).reshape(-1, 2)
    return LegCells(cells, f0, f1, side, on_line, vert, np.array(vertex_f))


def voyage(
    flow: FaceFlow | None,
    waypoints: Sequence[Sequence[float]],
    speed: float,
    *,
    geometry: Geometry | None = None,
    step: float = 100.0,
    still_water: bool = False,
) -> Voyage:
    """The voyage along ``waypoints`` at water speed ``speed`` (m/s) through ``flow``
    (see the module). ``still_water=True`` keeps the land/undetermined checks of
    ``flow`` but sets the current to zero (the no-current comparison). ``step`` (m)
    only sets the integration of the time; passability does not depend on it."""
    if not (speed > 0 and math.isfinite(speed)):
        raise ValueError(f"speed must be positive, got {speed}")
    if not (step > 0 and math.isfinite(step)):
        raise ValueError(f"step must be positive, got {step}")
    if flow is None and geometry is None:
        raise ValueError("give a flow or a geometry")
    geo = flow.geometry if flow is not None else geometry
    assert geo is not None
    if len(waypoints) < 2:
        raise ValueError("a voyage needs at least two waypoints")
    legs: list[tuple[LegStatus, float, float]] = []
    leg_cell_lists: list[NDArray[np.int64]] = []
    status, where = LegStatus.OK, None
    total_t = total_d = 0.0
    for p0, p1 in itertools.pairwise(waypoints):
        leg = _Leg(geo, p0, p1)
        leg_status, bad_f = LegStatus.OK, None
        if flow is not None:
            lc = _leg_cells(leg, flow.state)
            counted = lc.all_cells()
            leg_cell_lists.append(counted)
            st = _state_of(flow.state, counted)
            if (st == CellState.LAND).any():
                leg_status = LegStatus.LAND
            elif (st == CellState.UNDETERMINED).any():
                leg_status = LegStatus.UNDETERMINED
            if leg_status is not LegStatus.OK:
                bad = counted[int(np.argmax(st == (0 if leg_status is LegStatus.LAND else 2)))]
                hit = np.flatnonzero(
                    np.all(lc.cells == bad, axis=1) | (lc.on_line & np.all(lc.side == bad, axis=1))
                )
                if hit.size:
                    bad_f = 0.5 * (lc.f0[hit[0]] + lc.f1[hit[0]])
                else:  # only a vertex cell: where the leg passes that vertex
                    bad_f = float(lc.vertex_f[np.argmax(np.all(lc.vertex == bad, axis=1))])
        else:
            lc = LegCells(
                np.zeros((1, 2), dtype=np.int64),
                np.zeros(1),
                np.ones(1),
                np.zeros((1, 2), dtype=np.int64),
                np.zeros(1, dtype=bool),
                np.zeros((0, 2), dtype=np.int64),
                np.zeros(0),
            )
        leg_t = math.nan
        if leg_status is LegStatus.OK:
            # integrate cell by cell: each stretch is cut into pieces of at most `step`
            n = np.maximum(1, np.ceil((lc.f1 - lc.f0) * leg.length / step)).astype(np.int64)
            idx = np.repeat(np.arange(n.size), n)
            k = np.arange(idx.size) - np.repeat(np.cumsum(n) - n, n)
            fa = lc.f0[idx] + (lc.f1[idx] - lc.f0[idx]) * k / n[idx]
            fb = lc.f0[idx] + (lc.f1[idx] - lc.f0[idx]) * (k + 1) / n[idx]
            fm = 0.5 * (fa + fb)
            ds = (fb - fa) * leg.length
            if flow is None or still_water:
                vg = np.full(fm.size, speed)
            else:
                leg_status, bad_f = _check_stretches(flow, leg, lc, speed)
                u, v, ex, ey = _sample(flow, leg, lc, idx, fm)
                q_par = u * ex + v * ey
                q_perp2 = np.maximum(u * u + v * v - q_par * q_par, 0.0)
                vg = q_par + np.sqrt(np.maximum(speed * speed - q_perp2, 0.0))
                if leg_status is LegStatus.OK and (
                    (q_perp2 > speed * speed).any() or (vg <= 0).any()
                ):  # only reachable through rounding: the stretch check is exact
                    bad = (q_perp2 > speed * speed) | (vg <= 0)
                    leg_status = (
                        LegStatus.CROSS_CURRENT
                        if (q_perp2 > speed * speed).any()
                        else LegStatus.ADVERSE
                    )
                    bad_f = float(fm[np.argmax(bad)])
            if leg_status is LegStatus.OK:
                leg_t = float((ds / vg).sum())
        legs.append((leg_status, leg_t, leg.length))
        total_d += leg.length
        if leg_status is LegStatus.OK:
            total_t += leg_t
        elif status is LegStatus.OK:
            status = leg_status
            if bad_f is not None:
                bx, by, _e, _n = leg.at(np.array([bad_f]))
                where = (float(bx[0]), float(by[0]))
    return Voyage(
        status,
        total_t if status is LegStatus.OK else math.nan,
        total_d,
        tuple(legs),
        where,
        tuple(leg_cell_lists),
    )


def _cell_velocity(
    flow: FaceFlow, cells: NDArray[np.int64], fx: FloatArray, fy: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Raviart-Thomas flow of the given cells at continuous indices (the position is
    clipped into the cell, so a point on its edge uses this cell's own faces)."""
    rr, cc = cells[:, 0], cells[:, 1]
    s = np.clip(fx - cc, 0.0, 1.0)
    t = np.clip(fy - rr, 0.0, 1.0)
    u = flow.ux[rr, cc] * (1 - s) + flow.ux[rr, cc + 1] * s
    v = flow.vy[rr, cc] * (1 - t) + flow.vy[rr + 1, cc] * t
    return u, v


def _sample(
    flow: FaceFlow, leg: _Leg, lc: LegCells, sidx: NDArray[np.int64], f: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """``(u, v, e_east, e_north)`` at fractions ``f`` of the leg, each with the flow of
    its stretch ``sidx`` (the mean of both cells on a grid line)."""
    _x, _y, ex, ey = leg.at(f)
    fx, fy = leg.index(f)
    u, v = _cell_velocity(flow, lc.cells[sidx], fx, fy)
    on = lc.on_line[sidx]
    if on.any():
        us, vs = _cell_velocity(flow, lc.side[sidx][on], fx[on], fy[on])
        u[on] = 0.5 * (u[on] + us)
        v[on] = 0.5 * (v[on] + vs)
    return u, v, ex, ey


MAX_HALVINGS = 40
"""Halvings of a stretch whose bounds do not decide it before it counts as failing."""


def _slopes(flow: FaceFlow, cells: NDArray[np.int64]) -> tuple[FloatArray, FloatArray]:
    """``|du|`` across ``s`` and ``|dv|`` across ``t`` of the given cells' flow."""
    rr, cc = cells[:, 0], cells[:, 1]
    du = np.abs(flow.ux[rr, cc + 1] - flow.ux[rr, cc])
    dv = np.abs(flow.vy[rr + 1, cc] - flow.vy[rr, cc])
    return du, dv


def _stretch_eps(
    flow: FaceFlow,
    leg: _Leg,
    lc: LegCells,
    sidx: NDArray[np.int64],
    fa: FloatArray,
    fb: FloatArray,
    qmax: FloatArray,
) -> FloatArray:
    """The bound ``eps`` of the module docstring for stretches ``[fa, fb]`` of stretch
    ``sidx`` (0 on a plane); ``qmax`` is ``max |Q|`` at their ends."""
    g = flow.geometry
    if not isinstance(g, SphericalGeometry):
        return np.zeros(fa.size)
    cells = lc.cells[sidx]
    du, dv = _slopes(flow, cells)
    rlo = rhi = cells[:, 0]
    on = lc.on_line[sidx]
    if on.any():
        side = lc.side[sidx]
        dus, dvs = _slopes(flow, side[on])
        du = du.copy()
        dv = dv.copy()
        du[on] = 0.5 * (du[on] + dus)
        dv[on] = 0.5 * (dv[on] + dvs)
        rlo = np.where(on, np.minimum(cells[:, 0], side[:, 0]), rlo)
        rhi = np.where(on, np.maximum(cells[:, 0], side[:, 0]), rhi)
    lat_lo = np.radians(g.south + rlo * g.dlat)
    lat_hi = np.radians(g.south + (rhi + 1) * g.dlat)
    phi = np.minimum(np.maximum(np.abs(lat_lo), np.abs(lat_hi)), np.radians(89.999999))
    tan, cos = np.tan(phi), np.cos(phi)
    dth = (fb - fa) * leg.omega
    h2 = dth * dth / 8.0
    ds = h2 * tan / cos / math.radians(g.dlon)
    dt = h2 * tan / math.radians(g.dlat)
    eps_q = np.hypot(du * ds, dv * dt)
    out: FloatArray = eps_q + qmax * tan * dth / 2.0
    return out


def _check_stretches(
    flow: FaceFlow, leg: _Leg, lc: LegCells, speed: float
) -> tuple[LegStatus, float | None]:
    """Cross-current and headway over the whole of every crossed stretch (module
    docstring): the status and the first failing point found (fraction of the leg)."""
    v2 = speed * speed
    m = lc.cells.shape[0]
    sid = np.arange(m, dtype=np.int64)
    fa, fb = lc.f0.copy(), lc.f1.copy()
    first: dict[LegStatus, float] = {}
    for depth in range(MAX_HALVINGS + 1):
        fm = 0.5 * (fa + fb)
        k = fa.size
        pts = np.concatenate([fa, fb, fm])
        s3 = np.concatenate([sid, sid, sid])
        u, v, ex, ey = _sample(flow, leg, lc, s3, pts)
        # true values at the three points
        p = u * ex + v * ey
        q = u * ey - v * ex
        cross_t = q * q > v2
        adv_t = ~cross_t & (p + np.sqrt(np.maximum(v2 - q * q, 0.0)) <= 0)
        for status, bad in ((LegStatus.CROSS_CURRENT, cross_t), (LegStatus.ADVERSE, adv_t)):
            if bad.any():
                f_bad = float(pts[bad].min())
                first[status] = min(first.get(status, 1.0), f_bad)
        if LegStatus.CROSS_CURRENT in first:
            break  # decided: a cross current anywhere makes the leg cross_current
        failed = (cross_t | adv_t).reshape(3, k).any(axis=0)
        # bounds over the stretch from its ends and the midpoint heading
        ua, va, ub, vb = u[:k], v[:k], u[k : 2 * k], v[k : 2 * k]
        exm, eym = ex[2 * k :], ey[2 * k :]
        qmax = np.maximum(np.hypot(ua, va), np.hypot(ub, vb))
        eps = _stretch_eps(flow, leg, lc, sid, fa, fb, qmax)
        pa, pb = ua * exm + va * eym, ub * exm + vb * eym
        qa, qb = np.abs(ua * eym - va * exm), np.abs(ub * eym - vb * exm)
        cross_ok = np.maximum(qa, qb) + eps <= speed
        lb = np.minimum(
            pa - eps + np.sqrt(np.maximum(v2 - (qa + eps) ** 2, 0.0)),
            pb - eps + np.sqrt(np.maximum(v2 - (qb + eps) ** 2, 0.0)),
        )
        ok = cross_ok & (lb > 0)
        # an adverse point closes its stretch for headway, not for the cross current
        undecided = ~ok & ~(failed & cross_ok)
        if not undecided.any():
            break
        if depth == MAX_HALVINGS:
            status = LegStatus.ADVERSE if cross_ok[undecided].all() else LegStatus.CROSS_CURRENT
            first[status] = min(first.get(status, 1.0), float(fm[undecided].min()))
            break
        fa, fb, sid = (
            np.concatenate([fa[undecided], fm[undecided]]),
            np.concatenate([fm[undecided], fb[undecided]]),
            np.concatenate([sid[undecided], sid[undecided]]),
        )
    for status in (LegStatus.CROSS_CURRENT, LegStatus.ADVERSE):
        if status in first:
            return status, first[status]
    return LegStatus.OK, None


def midpoint_cells(
    geometry: Geometry,
    shape: tuple[int, int],
    p0: Sequence[float],
    p1: Sequence[float],
    step: float,
) -> set[tuple[int, int]]:
    """The cells of the midpoints of ``step``-metre pieces of the leg: the superseded
    passability check (it can miss short stretches), for comparisons only."""
    leg = _Leg(geometry, p0, p1)
    n = max(1, math.ceil(leg.length / step))
    fx, fy = leg.index((np.arange(n) + 0.5) / n)
    cells = _cell_of(fx, fy, shape)
    return {(int(r), int(c)) for r, c in cells}


def geodesic_length(geometry: Geometry, p0: Sequence[float], p1: Sequence[float]) -> float:
    """Length (m) of the leg ``p0 -> p1`` (great circle on a sphere)."""
    return _Leg(geometry, p0, p1).length
