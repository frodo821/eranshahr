"""Operational definitions of "crossed the Kuroshio" for the drifter comparison with
Kaifu et al. 2020 (``docs/p7-seafaring.md`` §10.3 and §12.4). Kaifu et al. give no line or
axis ("Five drifters traversed the Kuroshio to reach its offshore side"), so each
definition here is a candidate; the comparison uses the one the owner fixes before it is
run. All work in plain lon/lat degrees (the region is small, 119-135°E, 20-35°N).

- ``"edge"`` (the first comparison, §10.3): after being carried, the particle is at least
  one 15' cell east of the easternmost cell faster than 0.5 m/s in its 15' row of the
  month's field (:func:`offshore_of_edge`).
- ``"line"``: after being carried, the particle is inside a fixed region on the offshore
  (Philippine Sea) side of the Kuroshio: east of a line 100 km off Taiwan's east coast and
  south-east of the Central and South Ryukyu islands (:data:`OFFSHORE_REGION`,
  :func:`offshore_of_line`). It does not depend on the model's field.
- ``"core"``: after being carried, the particle is at least ``min_m`` east of the month's
  core (the fastest cell above 0.5 m/s) in its 15' row (:func:`offshore_of_core`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "CROSSING_DEFINITIONS",
    "OFFSHORE_REGION",
    "KuroshioRows",
    "in_polygon",
    "kuroshio_rows",
    "offshore_of_core",
    "offshore_of_edge",
    "offshore_of_line",
]

type FloatArray = NDArray[np.float64]

CROSSING_DEFINITIONS: Final = ("edge", "line", "core")

M_PER_DEG: Final = 111_195.0
"""Metres per degree of latitude (the tracker's sphere, R = 6,371 km to 0.01 %)."""

OFFSHORE_REGION: Final[tuple[tuple[float, float], ...]] = (
    # 100 km east of Taiwan's easternmost 60" land cell at 22.0 ... 24.0°N (0 m mask);
    # straight south of the 22°N point to 20°N
    (121.83, 20.0),
    (121.83, 22.0),
    (121.92, 22.5),
    (122.29, 23.0),
    (122.49, 23.5),
    (122.61, 24.0),
    # the land-cell centroids of Yonaguni, Iriomote, Ishigaki, Miyako, Okinawa,
    # Tokunoshima and Amami-Oshima (0 m mask)
    (122.99, 24.45),
    (123.83, 24.33),
    (124.20, 24.43),
    (125.31, 24.78),
    (127.96, 26.50),
    (128.95, 27.78),
    (129.39, 28.27),
    # then due east, and back along 20°N
    (135.0, 28.27),
    (135.0, 20.0),
)
"""The ``"line"`` definition's offshore region (lon, lat vertices, closed)."""


def in_polygon(
    lon: ArrayLike, lat: ArrayLike, poly: tuple[tuple[float, float], ...]
) -> NDArray[np.bool_]:
    """Even-odd ray casting in plain lon/lat (points exactly on an edge: either side)."""
    x = np.asarray(lon, dtype=np.float64)
    y = np.asarray(lat, dtype=np.float64)
    inside = np.zeros(np.shape(x), dtype=bool)
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if y0 == y1:
            continue
        crosses = (y0 > y) != (y1 > y)
        xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (x < xc)
    return inside


def offshore_of_line(lon: ArrayLike, lat: ArrayLike) -> NDArray[np.bool_]:
    """In :data:`OFFSHORE_REGION`."""
    return in_polygon(lon, lat, OFFSHORE_REGION)


@dataclass(frozen=True, eq=False)
class KuroshioRows:
    """Per 15' row of the global field (720 rows from 90°S): the east edge (lon of the
    eastern side of the easternmost cell faster than the threshold inside the box) and the
    core (lon of the centre of the fastest such cell); NaN where the row has none."""

    east_edge: FloatArray
    core: FloatArray


def kuroshio_rows(
    u: FloatArray,
    v: FloatArray,
    box: tuple[float, float, float, float],
    speed: float = 0.5,
    d: float = 0.25,
) -> KuroshioRows:
    """:class:`KuroshioRows` of a month's field ``u``, ``v`` (``(180/d, 360/d)``, rows
    northward from 90°S, columns from 180°W, NaN where no value)."""
    ny = u.shape[0]
    spd = np.hypot(np.nan_to_num(u), np.nan_to_num(v))
    bw, bs, be, bn = box
    cw, ce = int((bw + 180) / d), int((be + 180) / d)
    rs, rn = int((bs + 90) / d), int((bn + 90) / d)
    sub = spd[rs:rn, cw:ce]
    fast = sub > speed
    east = np.full(ny, np.nan)
    core = np.full(ny, np.nan)
    for r in range(rn - rs):
        cols = np.flatnonzero(fast[r])
        if len(cols):
            east[rs + r] = -180 + (cw + cols.max() + 1) * d
            best = cols[np.argmax(sub[r, cols])]
            core[rs + r] = -180 + (cw + best + 0.5) * d
    return KuroshioRows(east, core)


def _row(lat: FloatArray, n_rows: int, d: float) -> NDArray[np.intp]:
    return np.clip(((lat + 90) / d).astype(np.intp), 0, n_rows - 1)


def offshore_of_edge(
    lon: ArrayLike, lat: ArrayLike, rows: KuroshioRows, d: float = 0.25
) -> NDArray[np.bool_]:
    """At least one cell (``d``) east of the row's east edge (the first comparison)."""
    x = np.asarray(lon, dtype=np.float64)
    y = np.asarray(lat, dtype=np.float64)
    edge = rows.east_edge[_row(y, len(rows.east_edge), d)]
    out: NDArray[np.bool_] = np.isfinite(edge) & (x >= edge + d)
    return out


def offshore_of_core(
    lon: ArrayLike, lat: ArrayLike, rows: KuroshioRows, min_m: float, d: float = 0.25
) -> NDArray[np.bool_]:
    """At least ``min_m`` east of the row's core (distance along the parallel)."""
    x = np.asarray(lon, dtype=np.float64)
    y = np.asarray(lat, dtype=np.float64)
    core = rows.core[_row(y, len(rows.core), d)]
    east_m = (x - core) * M_PER_DEG * np.cos(np.radians(y))
    out: NDArray[np.bool_] = np.isfinite(core) & (east_m >= min_m)
    return out
