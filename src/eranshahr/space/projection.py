"""Map projections between geographic coordinates and the planar run coordinates.

Every spatial computation in eranshahr (meshes, fields, features, routing) happens in a
planar projected coordinate system measured in **metres**, with ``x`` east and ``y`` north.
A :class:`Projection` converts to and from longitude/latitude in **degrees** (WGS 84),
always in ``(lon, lat)`` order. Points are arrays of shape ``(n, 2)``, as in layers.

The default for regional studies is a Lambert azimuthal equal-area (LAEA) projection
centred on the study area: areas are exact everywhere, so integrals of densities (people
per square metre) give correct totals; distances are within about 1-2% over a 2000 km
region around the centre.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Final, Protocol, runtime_checkable

import numpy as np
import pyproj
from numpy.typing import ArrayLike

from eranshahr.layers.base import Points, as_points

__all__ = [
    "SASANIAN_CENTER",
    "SASANIAN_LONLAT_BOUNDS",
    "ProjProjection",
    "Projection",
    "laea",
    "lonlat_box",
    "sasanian_laea",
]

SASANIAN_CENTER: Final = (50.0, 33.0)
"""``(lon, lat)`` in degrees: centre of the Sasanian study area (Iranian plateau and
Mesopotamia)."""
SASANIAN_LONLAT_BOUNDS: Final = (38.0, 25.0, 62.0, 40.0)
"""``(lon_min, lat_min, lon_max, lat_max)`` in degrees of the Sasanian study area."""

_GEOGRAPHIC: Final = "EPSG:4326"


@runtime_checkable
class Projection(Protocol):
    """A bijection between ``(lon, lat)`` degrees and planar ``(x, y)`` metres."""

    @property
    def crs(self) -> str:
        """A PROJ definition identifying the projected system (stored in ``Mesh.crs``)."""
        ...

    def forward(self, lonlat: ArrayLike) -> Points:
        """``(n, 2)`` or ``(2,)`` longitude/latitude degrees -> ``(n, 2)`` metres."""
        ...

    def inverse(self, xy: ArrayLike) -> Points:
        """``(n, 2)`` or ``(2,)`` metres -> ``(n, 2)`` longitude/latitude degrees."""
        ...


@dataclass(frozen=True)
class ProjProjection:
    """A :class:`Projection` defined by any projected, metre-based PROJ/CRS definition.

    Raises ``ValueError`` at construction if the definition is not projected or not in
    metres, and from ``forward``/``inverse`` if a finite input has no finite image.
    """

    definition: str
    _to_xy: pyproj.Transformer = field(init=False, repr=False, compare=False)
    _to_lonlat: pyproj.Transformer = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        crs = pyproj.CRS.from_user_input(self.definition)
        if not crs.is_projected:
            raise ValueError(f"not a projected CRS: {self.definition!r}")
        units = {axis.unit_name for axis in crs.axis_info}
        if units != {"metre"}:
            raise ValueError(f"projected CRS must use metres, got {sorted(units)}")
        fwd = pyproj.Transformer.from_crs(_GEOGRAPHIC, crs, always_xy=True)
        inv = pyproj.Transformer.from_crs(crs, _GEOGRAPHIC, always_xy=True)
        object.__setattr__(self, "_to_xy", fwd)
        object.__setattr__(self, "_to_lonlat", inv)

    @property
    def crs(self) -> str:
        return self.definition

    def forward(self, lonlat: ArrayLike) -> Points:
        ll = as_points(lonlat)
        if np.any(np.abs(ll[:, 0]) > 360.0) or np.any(np.abs(ll[:, 1]) > 90.0):
            raise ValueError("longitude must be within [-360, 360] and latitude [-90, 90]")
        x, y = self._to_xy.transform(ll[:, 0], ll[:, 1])
        return _finite(np.column_stack([x, y]), ll, "forward")

    def inverse(self, xy: ArrayLike) -> Points:
        pts = as_points(xy)
        lon, lat = self._to_lonlat.transform(pts[:, 0], pts[:, 1])
        return _finite(np.column_stack([lon, lat]), pts, "inverse")


def _finite(out: Points, inp: Points, what: str) -> Points:
    bad = np.isfinite(inp).all(axis=1) & ~np.isfinite(out).all(axis=1)
    if bad.any():
        raise ValueError(f"{what} projection failed for {int(bad.sum())} point(s)")
    result: Points = np.asarray(out, dtype=np.float64)
    return result


def laea(lon_0: float, lat_0: float) -> ProjProjection:
    """Lambert azimuthal equal-area on the WGS 84 ellipsoid, centred at ``(lon_0, lat_0)``
    degrees; the centre maps to ``(0, 0)``."""
    if not -180.0 <= lon_0 <= 180.0 or not -90.0 <= lat_0 <= 90.0:
        raise ValueError(f"centre out of range: ({lon_0}, {lat_0})")
    return ProjProjection(
        f"+proj=laea +lat_0={lat_0:.10g} +lon_0={lon_0:.10g} +x_0=0 +y_0=0 "
        "+ellps=WGS84 +units=m +no_defs"
    )


@lru_cache(maxsize=1)
def sasanian_laea() -> ProjProjection:
    """The LAEA projection centred on :data:`SASANIAN_CENTER`, for the validation region."""
    return laea(*SASANIAN_CENTER)


def lonlat_box(
    projection: Projection,
    bounds: tuple[float, float, float, float] = SASANIAN_LONLAT_BOUNDS,
    *,
    points_per_side: int = 64,
) -> Points:
    """The projected outline of a longitude/latitude box, as a CCW ring (no repeated end).

    Each side is densified to ``points_per_side`` points, since meridians and parallels
    are curved in the projection. Handy as a ``MeshSpec`` domain.
    """
    lon0, lat0, lon1, lat1 = bounds
    if not (lon0 < lon1 and lat0 < lat1):
        raise ValueError(f"bounds must be (lon_min, lat_min, lon_max, lat_max), got {bounds}")
    if points_per_side < 2:
        raise ValueError("points_per_side must be at least 2")
    t = np.linspace(0.0, 1.0, points_per_side)[:-1]
    south = np.column_stack([lon0 + (lon1 - lon0) * t, np.full_like(t, lat0)])
    east = np.column_stack([np.full_like(t, lon1), lat0 + (lat1 - lat0) * t])
    north = np.column_stack([lon1 - (lon1 - lon0) * t, np.full_like(t, lat1)])
    west = np.column_stack([np.full_like(t, lon0), lat1 - (lat1 - lat0) * t])
    return projection.forward(np.concatenate([south, east, north, west]))
