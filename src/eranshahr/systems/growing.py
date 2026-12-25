"""The length of the growing period from monthly climate (``docs/p7-ret.md`` §2).

A month counts toward the growing period when its mean temperature is above ``t_min`` and
its precipitation, with the soil water left from earlier months, meets ``ratio`` times
the potential evapotranspiration ``PET`` (the FAO agro-ecological zones' criterion, see the
document for the sources and what was verified). ``PET`` is Thornthwaite's (1948) from the
monthly mean temperature and the day length at the latitude, the only method the model's
inputs allow (monthly mean temperature and precipitation; no radiation or humidity series
in the cache). The soil keeps up to ``storage`` mm of the surplus ``P - PET`` and spends it
when the rain falls short. The result is days a year (a month counts its days).

Used only through a node layer (``BudgetParams.season_layer``); nothing calls it by default.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["DAYS_IN_MONTH", "day_length", "growing_period", "thornthwaite_pet"]

DAYS_IN_MONTH: Final = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=float)
_MID_DAY: Final = np.cumsum(DAYS_IN_MONTH) - DAYS_IN_MONTH / 2.0


def day_length(lat_deg: ArrayLike) -> NDArray[np.float64]:
    """Mean day length (hours) of each month at ``lat_deg``, ``(12, N)``: the sunset hour
    angle of the solar declination at the month's middle day (Cooper's declination)."""
    lat = np.radians(np.atleast_1d(np.asarray(lat_deg, dtype=np.float64)))
    decl = np.radians(23.45) * np.sin(2.0 * np.pi * (284.0 + _MID_DAY) / 365.0)
    x = -np.tan(lat)[None, :] * np.tan(decl)[:, None]
    omega = np.arccos(np.clip(x, -1.0, 1.0))
    out: NDArray[np.float64] = 24.0 / np.pi * omega
    return out


def thornthwaite_pet(t_month: ArrayLike, lat_deg: ArrayLike) -> NDArray[np.float64]:
    """Thornthwaite's potential evapotranspiration (mm a month), ``(12, N)``: ``16 (10 T /
    I)^a`` mm per 30 days of 12 hours, ``I = Σ (T/5)^1.514`` over the months with ``T > 0``,
    ``a = 6.75e-7 I³ - 7.71e-5 I² + 1.792e-2 I + 0.49239``, scaled by the day length / 12
    and the days of the month / 30; 0 where ``T <= 0``."""
    t = np.asarray(t_month, dtype=np.float64)
    if t.ndim == 1:
        t = t[:, None]
    if t.shape[0] != 12:
        raise ValueError(f"need 12 months, got {t.shape}")
    tp = np.clip(t, 0.0, None)
    heat = np.power(tp / 5.0, 1.514).sum(axis=0)
    a = 6.75e-7 * heat**3 - 7.71e-5 * heat**2 + 1.792e-2 * heat + 0.49239
    safe = np.where(heat > 0, heat, 1.0)
    base = np.where(t > 0, 16.0 * np.power(10.0 * tp / safe[None, :], a[None, :]), 0.0)
    corr = day_length(lat_deg) / 12.0 * (DAYS_IN_MONTH / 30.0)[:, None]
    out: NDArray[np.float64] = base * corr
    return out


def growing_period(
    t_month: ArrayLike,
    p_month: ArrayLike,
    lat_deg: ArrayLike,
    *,
    t_min: float = 5.0,
    ratio: float = 0.5,
    storage: float = 100.0,
) -> NDArray[np.float64]:
    """Days a year in the growing period (module docstring), ``(N,)``. The soil water is
    run twice through the year (the second pass from the first pass's December store), so
    the result does not depend on where the year starts."""
    t = np.asarray(t_month, dtype=np.float64)
    p = np.asarray(p_month, dtype=np.float64)
    if t.ndim == 1:
        t, p = t[:, None], p[:, None]
    if t.shape != p.shape or t.shape[0] != 12:
        raise ValueError(f"need (12, N) temperature and precipitation, got {t.shape}, {p.shape}")
    pet = thornthwaite_pet(t, lat_deg)
    n = t.shape[1]
    soil = np.zeros(n)
    for m in range(12):  # the first pass: December's store
        soil = np.clip(soil + p[m] - pet[m], 0.0, storage)
    days = np.zeros(n)
    for m in range(12):
        water = p[m] + soil
        ok = (t[m] > t_min) & (water >= ratio * pet[m])
        days = days + np.where(ok, DAYS_IN_MONTH[m], 0.0)
        soil = np.clip(soil + p[m] - pet[m], 0.0, storage)
    out: NDArray[np.float64] = days
    return out
