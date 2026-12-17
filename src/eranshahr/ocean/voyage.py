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
on the sphere). With ``Q_par = Q . e`` along the track ``e`` and ``Q_perp`` across it,
the speed over ground is ``v_g = Q_par + sqrt(v^2 - |Q_perp|^2)``. The time is
``integral ds / v_g`` along the whole leg (midpoint rule, steps of ``step`` metres), not
from the end points. A leg is

- ``land`` if any sample is on land (or outside the grid),
- ``undetermined`` (未判定) if any sample is on water without a reference value,
- ``cross_current`` if somewhere ``|Q_perp| > v`` (the boat cannot hold the track),
- ``adverse`` if somewhere ``v_g <= 0`` (no headway: e.g. against a current faster than
  ``v``; the opposite direction may still be possible: one-way legs),
- else ``ok`` with its time in seconds.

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
    "LegStatus",
    "Voyage",
    "face_flow",
    "geodesic_length",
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
class Voyage:
    """A voyage along waypoints: overall status (the first leg that is not ``ok``
    decides), time (s, NaN unless ``ok``), distance (m), per-leg statuses and times, and
    where the first problem is (a point, or ``None``)."""

    status: LegStatus
    time_s: float
    distance_m: float
    legs: tuple[tuple[LegStatus, float, float], ...]
    where: tuple[float, float] | None


def _unit(lon: float, lat: float) -> FloatArray:
    lam, phi = math.radians(lon), math.radians(lat)
    return np.array([math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)])


def _leg_samples(
    geometry: Geometry, p0: Sequence[float], p1: Sequence[float], step: float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float]:
    """Midpoints of ``n`` equal pieces of the leg: ``(x, y, e_east, e_north, length)``
    with the unit track direction in local east/north components."""
    if isinstance(geometry, SphericalGeometry):
        a, b = _unit(*p0), _unit(*p1)
        omega = math.acos(max(-1.0, min(1.0, float(a @ b))))
        length = geometry.radius * omega
        n = max(1, math.ceil(length / step))
        f = (np.arange(n) + 0.5) / n
        if omega < 1e-15:
            raise ValueError("a leg needs two different points")
        sin_o = math.sin(omega)
        pts = (np.sin((1 - f) * omega)[:, None] * a + np.sin(f * omega)[:, None] * b) / sin_o
        tang = (
            -np.cos((1 - f) * omega)[:, None] * a + np.cos(f * omega)[:, None] * b
        ) / sin_o  # d pts / d(f omega)
        lon = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
        lat = np.degrees(np.arcsin(np.clip(pts[:, 2], -1.0, 1.0)))
        lam, phi = np.radians(lon), np.radians(lat)
        east = np.stack([-np.sin(lam), np.cos(lam), np.zeros_like(lam)], axis=-1)
        north = np.stack(
            [-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)], axis=-1
        )
        ee, en = (tang * east).sum(axis=1), (tang * north).sum(axis=1)
        norm = np.hypot(ee, en)
        # keep the sample's longitude on the grid's side of the antimeridian
        lon = np.where(lon < geometry.west, lon + 360.0, lon)
        return lon, lat, ee / norm, en / norm, length
    x0, y0 = (float(c) for c in p0)
    x1, y1 = (float(c) for c in p1)
    length = math.hypot(x1 - x0, y1 - y0)
    if length == 0:
        raise ValueError("a leg needs two different points")
    n = max(1, math.ceil(length / step))
    f = (np.arange(n) + 0.5) / n
    ex, ey = (x1 - x0) / length, (y1 - y0) / length
    return x0 + f * (x1 - x0), y0 + f * (y1 - y0), np.full(n, ex), np.full(n, ey), length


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
    ``flow`` but sets the current to zero (the no-current comparison)."""
    if not (speed > 0 and math.isfinite(speed)):
        raise ValueError(f"speed must be positive, got {speed}")
    if flow is None and geometry is None:
        raise ValueError("give a flow or a geometry")
    geo = flow.geometry if flow is not None else geometry
    assert geo is not None
    if len(waypoints) < 2:
        raise ValueError("a voyage needs at least two waypoints")
    legs: list[tuple[LegStatus, float, float]] = []
    status, where = LegStatus.OK, None
    total_t = total_d = 0.0
    for p0, p1 in itertools.pairwise(waypoints):
        x, y, ex, ey, length = _leg_samples(geo, p0, p1, step)
        ds = length / x.size
        if flow is None:
            u = np.zeros(x.size)
            v = np.zeros(x.size)
            state = np.full(x.size, CellState.WATER, dtype=np.int8)
        else:
            u, v, state = flow.velocity(x, y)
            if still_water:
                u, v = np.where(state == 1, 0.0, u), np.where(state == 1, 0.0, v)
        leg_status, bad = LegStatus.OK, None
        if (state == CellState.LAND).any():
            leg_status, bad = LegStatus.LAND, int(np.argmax(state == CellState.LAND))
        elif (state == CellState.UNDETERMINED).any():
            leg_status = LegStatus.UNDETERMINED
            bad = int(np.argmax(state == CellState.UNDETERMINED))
        leg_t = math.nan
        if leg_status is LegStatus.OK:
            q_par = u * ex + v * ey
            q_perp2 = np.maximum(u * u + v * v - q_par * q_par, 0.0)
            cross = q_perp2 > speed * speed
            if cross.any():
                leg_status, bad = LegStatus.CROSS_CURRENT, int(np.argmax(cross))
            else:
                vg = q_par + np.sqrt(speed * speed - q_perp2)
                if (vg <= 0).any():
                    leg_status, bad = LegStatus.ADVERSE, int(np.argmax(vg <= 0))
                else:
                    leg_t = float((ds / vg).sum())
        legs.append((leg_status, leg_t, length))
        total_d += length
        if leg_status is LegStatus.OK:
            total_t += leg_t
        elif status is LegStatus.OK:
            status = leg_status
            where = (float(x[bad]), float(y[bad])) if bad is not None else None
    return Voyage(
        status,
        total_t if status is LegStatus.OK else math.nan,
        total_d,
        tuple(legs),
        where,
    )


def geodesic_length(geometry: Geometry, p0: Sequence[float], p1: Sequence[float]) -> float:
    """Length (m) of the leg ``p0 -> p1`` (great circle on a sphere)."""
    if isinstance(geometry, SphericalGeometry):
        a, b = _unit(*p0), _unit(*p1)
        return geometry.radius * math.acos(max(-1.0, min(1.0, float(a @ b))))
    return math.hypot(float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1]))
