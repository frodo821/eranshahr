"""Crop presence: which crops were known where and when (the shape of the layer, G2).

``docs/global.md`` §4.2: around 1 CE the Old World has no maize, potato or cassava and the
New World no wheat or rice. Which crops a livelihood may grow is therefore an **input
fact** (provenance ``HISTORICAL``, overridable like any layer), written from the
literature as regions on the map with dates, not fitted to any region's numbers. This
module gives its form; the ranges themselves (with their sources) come in G4.

- :class:`CropRange`: one crop grown inside a lon/lat region (a shapely
  (Multi)Polygon, degrees; longitudes past 180 allowed for regions across the
  antimeridian) from ``start`` until ``end`` (astronomical years, half-open
  ``[start, end)``; ``-inf``/``inf`` for open ends), with its source.
- :class:`CropPresence`: a set of ranges; :meth:`CropPresence.present` answers for
  points and a year.
- :func:`crop_presence_layer`: the layer ``crop_availability[<crop>]`` on a mesh, 1 at
  the nodes where the crop is present and 0 elsewhere, with snapshots at the dates where
  it changes. A layer interpolates linearly between snapshots, so a change at year ``Y``
  is a ramp from ``Y - RAMP_YEARS`` (old value) to ``Y`` (new value).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import SourceKind
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.mesh.spec import Mesh
from eranshahr.space.projection import Projection
from eranshahr.space.sphere import unit_to_lonlat

__all__ = [
    "RAMP_YEARS",
    "CropPresence",
    "CropRange",
    "crop_layer_name",
    "crop_presence_layer",
]

RAMP_YEARS: Final = 1.0
"""Length of the linear ramp before a change of presence (years)."""


def crop_layer_name(crop: str) -> str:
    """``crop_availability[<crop>]``."""
    return f"crop_availability[{crop}]"


@dataclass(frozen=True)
class CropRange:
    """``crop`` grown inside ``region`` (lon/lat degrees) during ``[start, end)``."""

    crop: str
    region: Any
    """A shapely Polygon or MultiPolygon in lon/lat degrees (longitudes up to 360)."""
    start: float = -math.inf
    end: float = math.inf
    source: str = ""
    """Where the range comes from (a citation)."""

    def __post_init__(self) -> None:
        if not self.crop or self.crop != self.crop.strip():
            raise ValueError(f"invalid crop name {self.crop!r}")
        if not isinstance(self.region, shapely.Polygon | shapely.MultiPolygon):
            raise TypeError(f"{self.crop}: region must be a (Multi)Polygon")
        if self.region.is_empty or not self.region.is_valid:
            raise ValueError(f"{self.crop}: region must be a valid, non-empty polygon")
        if math.isnan(self.start) or math.isnan(self.end) or not self.start < self.end:
            raise ValueError(f"{self.crop}: need start < end, got [{self.start}, {self.end})")
        if not self.source:
            raise ValueError(f"{self.crop}: a crop range needs its source")

    def covers(self, lonlat: ArrayLike) -> NDArray[np.bool_]:
        """Whether each ``(lon, lat)`` lies in the region (boundary included), trying the
        longitude and the longitude + 360."""
        pts = np.asarray(lonlat, dtype=np.float64).reshape(-1, 2)
        lon, lat = pts[:, 0], pts[:, 1]
        inside: NDArray[np.bool_] = shapely.intersects_xy(self.region, lon, lat)
        inside |= shapely.intersects_xy(self.region, lon + 360.0, lat)
        return inside

    def active(self, year: float) -> bool:
        return self.start <= year < self.end


@dataclass(frozen=True)
class CropPresence:
    """A set of :class:`CropRange` (the crop presence of a scenario)."""

    ranges: tuple[CropRange, ...]

    def __init__(self, ranges: Iterable[CropRange]) -> None:
        object.__setattr__(self, "ranges", tuple(ranges))

    @property
    def crops(self) -> tuple[str, ...]:
        """The crops named, sorted."""
        return tuple(sorted({r.crop for r in self.ranges}))

    def of(self, crop: str) -> tuple[CropRange, ...]:
        return tuple(r for r in self.ranges if r.crop == crop)

    def present(self, crop: str, lonlat: ArrayLike, year: float) -> NDArray[np.bool_]:
        """Whether ``crop`` is present at each ``(lon, lat)`` in ``year``."""
        pts = np.asarray(lonlat, dtype=np.float64).reshape(-1, 2)
        out = np.zeros(len(pts), dtype=bool)
        for r in self.of(crop):
            if r.active(year):
                out |= r.covers(pts)
        return out

    def changes(self, crop: str) -> tuple[float, ...]:
        """The finite years where ``crop``'s presence may change, sorted."""
        years = {y for r in self.of(crop) for y in (r.start, r.end) if math.isfinite(y)}
        return tuple(sorted(years))


def _node_lonlat(mesh: Mesh, projection: Projection | None) -> NDArray[np.float64]:
    if mesh.is_sphere:
        out: NDArray[np.float64] = unit_to_lonlat(mesh.nodes)
        return out
    if projection is None:
        raise ValueError("a plane mesh needs its projection to place the nodes")
    lonlat: NDArray[np.float64] = projection.inverse(np.asarray(mesh.nodes))
    return lonlat


def crop_presence_layer(
    presence: CropPresence,
    crop: str,
    mesh: Mesh,
    *,
    projection: Projection | None = None,
    period: Sequence[float] | None = None,
) -> MeshFieldLayer:
    """The layer ``crop_availability[<crop>]`` on ``mesh`` (module docstring): 1 where
    ``crop`` is present at a node, else 0; snapshots at each change (``Y - RAMP_YEARS``
    and ``Y``) inside ``period`` (all changes if ``None``), held constant beyond.
    Sphere meshes place their nodes by the authalic latitude; plane meshes need their
    ``projection``. Provenance ``HISTORICAL``, ``crop_availability``, with the sources."""
    ranges = presence.of(crop)
    if not ranges:
        raise ValueError(f"no range for crop {crop!r}; have {presence.crops}")
    lonlat = _node_lonlat(mesh, projection)
    changes = list(presence.changes(crop))
    if period is not None:
        lo, hi = float(period[0]), float(period[1])
        changes = [y for y in changes if lo < y <= hi]
    times: list[float] = []
    for y in changes:
        times += [y - RAMP_YEARS, y]
    times = sorted(set(times))
    if not times:  # nothing changes in the period: one snapshot of its state
        at = float(period[0]) if period is not None else 0.0
        times = [at]
    snaps = np.stack([presence.present(crop, lonlat, t).astype(np.float64) for t in times])
    sources = "; ".join(sorted({r.source for r in ranges}))
    return MeshFieldLayer(
        crop_layer_name(crop),
        mesh,
        times,
        snaps,
        kind=SourceKind.HISTORICAL,
        source="crop_availability",
        detail=f"{crop} present (1) or not (0) at the nodes; from {sources}",
        extrapolate="clamp",
        outside=0.0,
    )
