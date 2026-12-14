"""Local planar charts: where border geometry is computed (P6, ``docs/p6-borders.md`` §2).

Border operations (moving control points along a frontier, normals, distances,
resampling) are written as "map the local geometry to a chart's plane, compute there,
map back". Today the stored coordinates *are* planar (the study area's LAEA plane), and
the only chart is :class:`IdentityChart`, which maps every point to itself: results are
bit-identical to computing on the stored coordinates directly. The global migration
(``docs/plan.md``: 3-D unit vectors, cube-sphere gnomonic tiles) replaces the stored
coordinate type (:data:`GlobalPoints`) and adds gnomonic charts; code written against
:class:`Chart` does not change.

Contract of a chart:

- :meth:`Chart.to_plane` maps global points to the chart's plane (metres);
  points the chart does not cover are a ``ValueError`` (never silently mapped);
- :meth:`Chart.from_plane` is its inverse;
- :meth:`Chart.covers` tells which global points the chart may map;
- :meth:`Chart.scale` gives, per plane point, the (smallest, largest) ratio of plane
  length to true length (``(1, 1)`` for the identity chart): tolerances and true
  distances are converted with it;
- :meth:`Chart.area_density` is true area per plane area (1 for the identity chart; for a
  gnomonic chart of the unit sphere centred at the origin ``(1 + x² + y²)^(-3/2)``).

A :class:`ChartAtlas` picks a chart for a set of points (deterministically). A planar
regional run uses :class:`IdentityAtlas`.

Sphere (G1, ``docs/global.md`` §2.5): :class:`GnomonicChart` maps unit vectors
(:data:`~eranshahr.space.sphere.SpherePoints`) to a plane tangent to the sphere, so great
circles become straight lines; :class:`CubeAtlas` holds the six cube faces and picks one per
point set. A **sphere patch** (a regional run lifted onto the sphere) keeps its planar
working coordinates in one gnomonic chart tangent at the study area's centre; its feature
geometry lives in that plane, and :class:`PlaneChart` (identity on that plane, with the
gnomonic chart's scale) is its atlas. :class:`ChartProjection` makes a chart a
:class:`~eranshahr.space.projection.Projection` (longitude/latitude <-> chart plane).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.layers.base import Points, as_points
from eranshahr.space.sphere import (
    R_Q,
    SpherePoints,
    as_sphere_points,
    lonlat_to_unit,
    unit_to_lonlat,
)

__all__ = [
    "CUBE_FACES",
    "Chart",
    "ChartAtlas",
    "ChartProjection",
    "CubeAtlas",
    "GlobalPoints",
    "GnomonicChart",
    "IdentityAtlas",
    "IdentityChart",
    "PlaneAtlas",
    "PlaneChart",
    "is_identity",
]

type GlobalPoints = Points
"""Global coordinates. In P6 the planar projected coordinates, ``(n, 2)`` metres (the
same as :data:`~eranshahr.layers.base.Points`); after the global migration ``(n, 3)`` unit
vectors. Border code uses this alias and never assumes two columns."""


@runtime_checkable
class Chart(Protocol):
    """A local planar chart (see the module docstring)."""

    @property
    def key(self) -> str:
        """A stable string naming the chart (an edge's home chart, cache keys)."""
        ...

    def to_plane(self, pts: ArrayLike) -> Points:
        """Global points to plane coordinates (metres). ``ValueError`` outside the chart."""
        ...

    def from_plane(self, xy: ArrayLike) -> GlobalPoints:
        """Plane coordinates back to global points."""
        ...

    def covers(self, pts: ArrayLike) -> NDArray[np.bool_]:
        """Which global points the chart can map."""
        ...

    def scale(self, xy: ArrayLike) -> NDArray[np.float64]:
        """``(n, 2)``: smallest and largest plane length per true length at each plane
        point."""
        ...

    def area_density(self, xy: ArrayLike) -> NDArray[np.float64]:
        """``(n,)``: true area per plane area at each plane point."""
        ...


class ChartAtlas(Protocol):
    """Chooses charts."""

    def chart_for(self, pts: ArrayLike) -> Chart:
        """A chart covering all of ``pts`` (the same points always give the same chart)."""
        ...


@dataclass(frozen=True)
class IdentityChart:
    """The chart of a planar run: the plane is the stored coordinate system itself
    (``crs``, the mesh's PROJ definition, names it). Every method returns its input
    unchanged (as a float array), so computations through it are bit-identical to
    computations on the stored coordinates."""

    crs: str | None = None

    @property
    def key(self) -> str:
        return f"identity:{self.crs or ''}"

    def to_plane(self, pts: ArrayLike) -> Points:
        return as_points(pts)

    def from_plane(self, xy: ArrayLike) -> GlobalPoints:
        return as_points(xy)

    def covers(self, pts: ArrayLike) -> NDArray[np.bool_]:
        return np.ones(len(as_points(pts)), dtype=bool)

    def scale(self, xy: ArrayLike) -> NDArray[np.float64]:
        return np.ones((len(as_points(xy)), 2), dtype=np.float64)

    def area_density(self, xy: ArrayLike) -> NDArray[np.float64]:
        return np.ones(len(as_points(xy)), dtype=np.float64)


@dataclass(frozen=True)
class IdentityAtlas:
    """The atlas of a planar run: :class:`IdentityChart` everywhere."""

    crs: str | None = None

    def chart_for(self, pts: ArrayLike) -> Chart:
        return IdentityChart(self.crs)


def is_identity(chart: Chart) -> bool:
    """Whether ``chart`` maps points to themselves (callers may skip the mapping)."""
    return isinstance(chart, IdentityChart)


# ----------------------------------------------------------------------------- sphere

DEFAULT_COVER_DEG: Final = 60.0
"""A gnomonic chart covers the cap within this angle of its centre (``docs/global.md``
§2.5: a cube face reaches 45° at its edge midpoints and 54.7° at its corners; the margin
lets objects near a seam fit in one chart)."""

CUBE_FACES: Final = (
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
    ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
    ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
)
"""``(centre, east)`` of the six cube faces: 0-3 around the equator from 0° E eastward,
4 north, 5 south. The plane's second axis is ``centre × east``. Along every cube edge the
coordinate measured along the edge is the same on both faces up to sign: each face's plane
is the cube's face itself, scaled by ``R``."""


def _dot(u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Row-wise ``u · v`` for ``u`` ``(n, 3)`` and one vector ``v`` ``(3,)``, by explicit
    products: unlike a BLAS matrix product its rounding does not depend on the row's
    position in the array, so equal points always map to equal results (closed rings
    stay closed)."""
    out: NDArray[np.float64] = u[:, 0] * v[0] + u[:, 1] * v[1] + u[:, 2] * v[2]
    return out


def _unit(v: ArrayLike) -> NDArray[np.float64]:
    a = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if not (np.isfinite(n) and n > 0):
        raise ValueError(f"not a direction: {v!r}")
    out: NDArray[np.float64] = a / n
    return out


@dataclass(frozen=True)
class GnomonicChart:
    """The gnomonic (central) projection onto the plane tangent at ``centre`` (a unit
    vector), with plane axes ``east`` and ``north = centre × east``, scaled by ``radius``
    (metres): ``to_plane(u) = R (u·e₁, u·e₂) / (u·c)``. Great circles are straight lines.

    Covers the cap within ``cover_deg`` of the centre (``to_plane`` raises outside).
    ``scale``: ``(1/cos θ, 1/cos² θ)`` (tangential, radial) at angle ``θ`` from the
    centre; ``area_density``: ``(1 + (x² + y²)/R²)^(-3/2)``. ``name``: the key (default
    ``"gnomonic:<lon>,<lat>"``, the centre's spherical longitude and latitude). Build with
    :meth:`face` or :meth:`tangent`."""

    centre: tuple[float, float, float]
    east: tuple[float, float, float]
    radius: float = R_Q
    cover_deg: float = DEFAULT_COVER_DEG
    name: str | None = None
    _basis: NDArray[np.float64] = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        c = _unit(self.centre)
        e = np.asarray(self.east, dtype=np.float64).reshape(3)
        e = e - np.dot(e, c) * c
        e = _unit(e)
        n = np.cross(c, e)
        if not (0.0 < self.cover_deg < 90.0):
            raise ValueError(f"cover_deg must be in (0, 90), got {self.cover_deg}")
        if not (np.isfinite(self.radius) and self.radius > 0):
            raise ValueError(f"radius must be positive, got {self.radius}")
        basis = np.stack([e, n, c])
        basis.setflags(write=False)
        object.__setattr__(self, "_basis", basis)

    @classmethod
    def face(
        cls, k: int, *, radius: float = R_Q, cover_deg: float = DEFAULT_COVER_DEG
    ) -> GnomonicChart:
        """Cube face ``k`` (``0..5``, :data:`CUBE_FACES`), key ``"gnomonic:face<k>"``."""
        if not 0 <= k < 6:
            raise ValueError(f"cube faces are 0..5, got {k}")
        c, e = CUBE_FACES[k]
        return cls(c, e, radius, cover_deg, f"gnomonic:face{k}")

    @classmethod
    def tangent(
        cls,
        lonlat: tuple[float, float],
        *,
        radius: float = R_Q,
        cover_deg: float = DEFAULT_COVER_DEG,
        authalic: bool = True,
    ) -> GnomonicChart:
        """The chart tangent at ``(lon, lat)`` degrees (geodetic, mapped through the
        authalic latitude unless ``authalic=False``), first axis east (at a pole: the
        direction of longitude ``lon``), second north."""
        c = lonlat_to_unit([lonlat], authalic=authalic)[0]
        return cls._at(c, radius, cover_deg)

    @classmethod
    def at(
        cls, centre: ArrayLike, *, radius: float = R_Q, cover_deg: float = DEFAULT_COVER_DEG
    ) -> GnomonicChart:
        """The chart tangent at the unit vector ``centre`` (east-north axes)."""
        return cls._at(_unit(centre), radius, cover_deg)

    @classmethod
    def _at(cls, c: NDArray[np.float64], radius: float, cover_deg: float) -> GnomonicChart:
        east = np.cross([0.0, 0.0, 1.0], c)
        if float(np.linalg.norm(east)) < 1e-12:
            east = np.array([0.0, 1.0, 0.0])
        return cls(
            (float(c[0]), float(c[1]), float(c[2])),
            (float(east[0]), float(east[1]), float(east[2])),
            radius,
            cover_deg,
        )

    @property
    def key(self) -> str:
        if self.name is not None:
            return self.name
        c = self._basis[2]
        lon = math.degrees(math.atan2(c[1], c[0]))
        lat = math.degrees(math.atan2(c[2], math.hypot(c[0], c[1])))
        return f"gnomonic:{lon:.6f},{lat:.6f}"

    @property
    def centre_vector(self) -> NDArray[np.float64]:
        """The centre as a unit vector ``(3,)``."""
        out: NDArray[np.float64] = self._basis[2]
        return out

    @property
    def basis(self) -> NDArray[np.float64]:
        """Rows ``e₁`` (east), ``e₂`` (north), ``c`` (centre)."""
        return self._basis

    def cos_from_centre(self, pts: ArrayLike) -> NDArray[np.float64]:
        u = as_sphere_points(pts, normalise=True)
        return _dot(u, self._basis[2])

    def covers(self, pts: ArrayLike) -> NDArray[np.bool_]:
        cos_max = math.cos(math.radians(self.cover_deg))
        out: NDArray[np.bool_] = self.cos_from_centre(pts) >= cos_max - 1e-12
        return out

    def to_plane(self, pts: ArrayLike) -> Points:
        u = as_sphere_points(pts)
        b = self._basis
        local = np.column_stack([_dot(u, b[0]), _dot(u, b[1]), _dot(u, b[2])])
        cos_max = math.cos(math.radians(self.cover_deg))
        norm = np.linalg.norm(u, axis=1)
        if np.any(local[:, 2] < (cos_max - 1e-12) * norm):
            k = int(np.flatnonzero(local[:, 2] < (cos_max - 1e-12) * norm)[0])
            raise ValueError(
                f"point {k} is outside the chart {self.key!r} (more than "
                f"{self.cover_deg:g} degrees from its centre)"
            )
        out: Points = self.radius * local[:, :2] / local[:, 2:3]
        return out

    def from_plane(self, xy: ArrayLike) -> SpherePoints:
        p = as_points(xy) / self.radius
        d = p[:, 0:1] * self._basis[0] + p[:, 1:2] * self._basis[1] + self._basis[2]
        out: SpherePoints = d / np.linalg.norm(d, axis=1)[:, None]
        return out

    def scale(self, xy: ArrayLike) -> NDArray[np.float64]:
        p = as_points(xy) / self.radius
        sec2 = 1.0 + (p**2).sum(axis=1)  # 1 / cos² θ
        out: NDArray[np.float64] = np.column_stack([np.sqrt(sec2), sec2])
        return out

    def area_density(self, xy: ArrayLike) -> NDArray[np.float64]:
        p = as_points(xy) / self.radius
        out: NDArray[np.float64] = (1.0 + (p**2).sum(axis=1)) ** -1.5
        return out


@dataclass(frozen=True)
class CubeAtlas:
    """The six cube-face gnomonic charts (:data:`CUBE_FACES`) of radius ``radius``.

    :meth:`chart_for`: the face nearest to the points' mean direction if it covers them
    all; else the nearest face that covers them all; else the chart tangent at the mean
    direction rounded to :attr:`round_deg` (``"gnomonic:<lon>,<lat>"``); ``ValueError`` if
    that does not cover them either (an object wider than the cover, e.g. more than a
    hemisphere). Deterministic."""

    radius: float = R_Q
    cover_deg: float = DEFAULT_COVER_DEG
    round_deg: float = 0.001

    @property
    def faces(self) -> tuple[GnomonicChart, ...]:
        return tuple(
            GnomonicChart.face(k, radius=self.radius, cover_deg=self.cover_deg) for k in range(6)
        )

    def face_of(self, pts: ArrayLike) -> NDArray[np.intp]:
        """The cube face (``0..5``) each direction points into (largest component;
        ties: the lowest face index)."""
        u = as_sphere_points(pts)
        centres = np.array([c for c, _ in CUBE_FACES])
        dots = np.column_stack([_dot(u, c) for c in centres])
        out: NDArray[np.intp] = np.argmax(dots, axis=1).astype(np.intp)
        return out

    def chart_for(self, pts: ArrayLike) -> GnomonicChart:
        u = as_sphere_points(pts, normalise=True)
        if len(u) == 0:
            raise ValueError("no points to choose a chart for")
        mean = u.mean(axis=0)
        if float(np.linalg.norm(mean)) < 1e-12:
            raise ValueError("the points have no mean direction (wider than a hemisphere)")
        mean = mean / np.linalg.norm(mean)
        faces = self.faces
        centres = np.array([f.centre_vector for f in faces])
        order = np.argsort(-(centres @ mean), kind="stable")
        for k in order.tolist():
            face: GnomonicChart = faces[k]
            if np.all(face.covers(u)):
                return face
        ll = unit_to_lonlat(mean[None, :], authalic=False)[0]
        r = self.round_deg
        lon, lat = round(float(ll[0]) / r) * r, round(float(ll[1]) / r) * r
        chart = GnomonicChart.tangent(
            (lon, lat), radius=self.radius, cover_deg=self.cover_deg, authalic=False
        )
        if not np.all(chart.covers(u)):
            raise ValueError(
                f"no chart covers the points (wider than {2 * self.cover_deg:g} degrees)"
            )
        return chart

    def chart(self, key: str) -> GnomonicChart:
        """The chart named ``key`` (as :meth:`chart_for` makes them: ``"gnomonic:face<k>"``
        or ``"gnomonic:<lon>,<lat>"``); ``ValueError`` for another key."""
        if key.startswith("gnomonic:face"):
            return self.faces[int(key.removeprefix("gnomonic:face"))]
        if key.startswith("gnomonic:"):
            lon, lat = (float(v) for v in key.removeprefix("gnomonic:").split(","))
            return GnomonicChart.tangent(
                (lon, lat), radius=self.radius, cover_deg=self.cover_deg, authalic=False
            )
        raise ValueError(f"not a cube atlas chart: {key!r}")


@dataclass(frozen=True)
class PlaneChart:
    """The chart of a sphere patch's own plane: its stored coordinates already *are*
    ``chart``'s plane, so :meth:`to_plane`/:meth:`from_plane` return their input (as for
    :class:`IdentityChart`), but :meth:`scale` and :meth:`area_density` report ``chart``'s
    distortion, so tolerances are converted to true lengths."""

    chart: GnomonicChart

    @property
    def key(self) -> str:
        return f"plane:{self.chart.key}"

    def to_plane(self, pts: ArrayLike) -> Points:
        return as_points(pts)

    def from_plane(self, xy: ArrayLike) -> GlobalPoints:
        return as_points(xy)

    def covers(self, pts: ArrayLike) -> NDArray[np.bool_]:
        return np.ones(len(as_points(pts)), dtype=bool)

    def scale(self, xy: ArrayLike) -> NDArray[np.float64]:
        return self.chart.scale(xy)

    def area_density(self, xy: ArrayLike) -> NDArray[np.float64]:
        return self.chart.area_density(xy)


@dataclass(frozen=True)
class PlaneAtlas:
    """The atlas of a sphere patch run: :class:`PlaneChart` of its chart everywhere."""

    chart: GnomonicChart

    def chart_for(self, pts: ArrayLike) -> Chart:
        return PlaneChart(self.chart)


@dataclass(frozen=True)
class ChartProjection:
    """A gnomonic chart as a :class:`~eranshahr.space.projection.Projection`:
    longitude/latitude degrees (geodetic, WGS 84, through the authalic sphere) <-> the
    chart's plane (metres). A sphere patch's data, features and outputs go through it.
    ``crs``: ``"eranshahr:<chart key>;R=<radius>"``."""

    chart: GnomonicChart

    @property
    def crs(self) -> str:
        return f"eranshahr:{self.chart.key};R={self.chart.radius!r}"

    def forward(self, lonlat: ArrayLike) -> Points:
        return self.chart.to_plane(lonlat_to_unit(lonlat))

    def inverse(self, xy: ArrayLike) -> Points:
        out: Points = unit_to_lonlat(self.chart.from_plane(xy))
        return out
