"""Monthly reference surface currents and their sampling onto a solver grid.

:class:`MonthlyCurrents` holds a regular lon/lat field of eastward ``u`` and northward
``v`` velocity (m/s) for calendar months at one depth level, NaN where the source has no
value (land in the source model, outside its domain). It is source-neutral: the GLORYS12V1
climatology reader (:func:`eranshahr.data.sources.glorys.read_currents`) builds one, and a
drifter climatology could too.

:func:`sample_reference` gives ``Q0`` on the fine cells of a water grid: the value of the
source cell containing each fine-cell centre (no interpolation, no filling), and a
validity mask. Missing water cells must be filled before
:meth:`~eranshahr.ocean.correction.CorrectionOperator.solve` (harmonic extension over
shared sea faces, ``docs/ocean-currents.md`` §3 ②; not done here): the solver refuses a
non-finite ``Q0`` on water.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["MonthlyCurrents", "sample_reference"]

type FloatArray = NDArray[np.float64]

_REGULAR_TOL = 1e-3
"""Allowed relative deviation of coordinate spacing from the mean step (float32 axes)."""


def _step(axis: FloatArray, name: str) -> float:
    if axis.ndim != 1 or axis.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D axis")
    if axis.size == 1:
        return float("nan")
    d = np.diff(axis)
    step = float(d.mean())
    if step <= 0 or np.abs(d - step).max() > _REGULAR_TOL * step:
        raise ValueError(f"{name} must be increasing and regularly spaced")
    return step


@dataclass(frozen=True, slots=True)
class MonthlyCurrents:
    """Monthly ``u``, ``v`` (m/s) on a regular lon/lat grid at one depth (see module)."""

    lon: FloatArray
    """Cell-centre longitudes (degrees east, increasing)."""
    lat: FloatArray
    """Cell-centre latitudes (degrees north, increasing)."""
    months: tuple[int, ...]
    """Calendar month (1 = January) of each slice of ``u``/``v``."""
    u: FloatArray
    """Eastward velocity, ``(len(months), lat.size, lon.size)``, NaN = missing."""
    v: FloatArray
    """Northward velocity, same shape."""
    depth: float
    """Depth (m) of the level."""
    source: str = ""
    """What the field is (dataset, version, level), for provenance."""

    def __post_init__(self) -> None:
        shape = (len(self.months), self.lat.size, self.lon.size)
        if self.u.shape != shape or self.v.shape != shape:
            raise ValueError(f"u, v must have shape {shape}")
        if sorted(self.months) != sorted(set(self.months)) or not all(
            1 <= m <= 12 for m in self.months
        ):
            raise ValueError(f"months must be distinct calendar months, got {self.months}")
        _step(self.lon, "lon")
        _step(self.lat, "lat")

    def index(self, month: int) -> int:
        """Slice index of calendar ``month`` (1-12)."""
        try:
            return self.months.index(month)
        except ValueError:
            raise KeyError(f"month {month} not in {self.months}") from None

    def valid(self, month: int) -> NDArray[np.bool_]:
        """Where both components are finite in ``month``."""
        k = self.index(month)
        out: NDArray[np.bool_] = np.isfinite(self.u[k]) & np.isfinite(self.v[k])
        return out

    def valid_count(self) -> dict[int, int]:
        """Number of valid cells per month (checked before any filling)."""
        return {m: int(self.valid(m).sum()) for m in self.months}


def sample_reference(
    ref: MonthlyCurrents,
    month: int,
    lon: Sequence[float] | FloatArray,
    lat: Sequence[float] | FloatArray,
) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
    """``(u, v, valid)`` of ``month`` at the fine-cell centres ``lon (nx,)`` x
    ``lat (ny,)`` (arrays ``(ny, nx)``, rows northward): the source cell containing each
    centre; centres outside the source grid or on missing cells are invalid (NaN)."""
    k = ref.index(month)
    lo = np.asarray(lon, dtype=np.float64)
    la = np.asarray(lat, dtype=np.float64)

    def cells(x: FloatArray, axis: FloatArray) -> tuple[Any, NDArray[np.bool_]]:
        if axis.size == 1:
            return np.zeros(x.size, dtype=np.int64), np.ones(x.size, dtype=bool)
        step = float(np.diff(axis).mean())
        idx = np.floor((x - axis[0]) / step + 0.5).astype(np.int64)
        inside = (idx >= 0) & (idx < axis.size)
        return np.clip(idx, 0, axis.size - 1), inside

    ix, okx = cells(lo, ref.lon)
    iy, oky = cells(la, ref.lat)
    u = ref.u[k][np.ix_(iy, ix)].astype(np.float64)
    v = ref.v[k][np.ix_(iy, ix)].astype(np.float64)
    inside = oky[:, None] & okx[None, :]
    valid = inside & np.isfinite(u) & np.isfinite(v)
    u[~valid] = np.nan
    v[~valid] = np.nan
    return u, v, valid
