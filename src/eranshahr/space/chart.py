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

A :class:`ChartAtlas` picks a chart for a set of points (deterministically). A regional
run uses :class:`IdentityAtlas`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.layers.base import Points, as_points

__all__ = [
    "Chart",
    "ChartAtlas",
    "GlobalPoints",
    "IdentityAtlas",
    "IdentityChart",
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
