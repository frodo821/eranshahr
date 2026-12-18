"""The global sea level through time, ``sea_level(t)`` (S0, ``docs/sea-level.md`` §1).

A :class:`SeaLevelCurve` is a eustatic curve: one sea level for the whole globe (no
glacial isostatic adjustment, GIA: a recorded limit), given at knots of age (years before
1950, "BP") with its uncertainty. The run's time ``t`` is the astronomical year
(``core/time.py``), so the age is ``1950 - t`` (year 0 is 1,950 years BP).

- **Interpolation**: piecewise linear in age between knots (the stack's 1 kyr steps).
  Outside the knots: ``ValueError`` (never extrapolated).
- **Record**: the Spratt & Lisiecki (2016) ``short`` stack (seven records, 0-430 ka:
  enough for 120 ka) by default; ``long`` (five records, 0-798 ka) is a switch.
- **Late Holocene** (``late_holocene``): the stack is scaled so that it is 0 at 5 ka and
  is positive after it (+3.1 to +8.5 m at 4-0 ka, within its own 1 sigma of 4.6-5.2 m),
  whereas the model's coast at 0 m is the modern topography. ``"zero"`` (default,
  provisional 【仮置】) caps the knots younger than ``zero_age_ka`` (5 ka) at 0 m;
  ``"raw"`` keeps them.
- **Uncertainty** (off by default): ``sigma_shift = z`` moves the whole curve by ``z``
  times its 1 sigma at each age (one draw per run, fully correlated in time). The 95 %
  bounds are kept (:attr:`SeaLevelCurve.lower95`, :attr:`upper95`) but not used for
  sampling (they are not symmetric about the stack). A temporally correlated draw is a
  design in ``docs/sea-level.md`` §1.4, not implemented.
- **Steps**: :func:`level_step` maps a level to the 1 m step of the per-level tables
  (``floor``: step ``k`` stands for levels in ``[k, k + 1)``), clamped to the table range.

:class:`SeaLevelLayer` serves the curve as the ``sea_level`` layer (one value at every
point), with its source and licence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.data.cache import Product
from eranshahr.data.licence import Licence
from eranshahr.layers.base import Layer, Sample, as_points
from eranshahr.layers.names import SEA_LEVEL

__all__ = [
    "BP_ZERO_YEAR",
    "SeaLevelCurve",
    "SeaLevelLayer",
    "SeaLevelOptions",
    "level_step",
    "spratt_curve",
]

BP_ZERO_YEAR: Final = 1950.0
"""Astronomical year of age 0 BP."""


@dataclass(frozen=True)
class SeaLevelOptions:
    """How a curve is read from the stack (module docstring); the defaults are the
    recommendations of ``docs/p7-design.md`` §4 (Spratt & Lisiecki, short stack)."""

    record: Literal["short", "long"] = "short"
    late_holocene: Literal["zero", "raw"] = "zero"
    zero_age_ka: float = 5.0
    """Knots younger than this (kyr BP) are capped at 0 m with ``late_holocene="zero"``."""
    sigma_shift: float = 0.0
    """``z``: the curve plus ``z`` standard deviations at every age (0: the stack)."""

    def __post_init__(self) -> None:
        if self.record not in ("short", "long"):
            raise ValueError(f"record must be 'short' or 'long', got {self.record!r}")
        if self.late_holocene not in ("zero", "raw"):
            raise ValueError(f"late_holocene must be 'zero' or 'raw', got {self.late_holocene!r}")
        if not (math.isfinite(self.zero_age_ka) and self.zero_age_ka >= 0):
            raise ValueError("zero_age_ka must be finite and >= 0")
        if not math.isfinite(self.sigma_shift):
            raise ValueError("sigma_shift must be finite")


@dataclass(frozen=True, eq=False)
class SeaLevelCurve:
    """A eustatic sea-level curve at knots of age (module docstring). Arrays: ``age``
    (years BP, increasing), ``level``, ``sigma`` (1 sigma), ``lower95``, ``upper95``
    (m above modern sea level)."""

    age: NDArray[np.float64]
    level: NDArray[np.float64]
    sigma: NDArray[np.float64]
    lower95: NDArray[np.float64]
    upper95: NDArray[np.float64]
    name: str = "sea level curve"
    licences: tuple[Licence, ...] = ()
    detail: str = ""
    spec: dict[str, object] = field(default_factory=dict)
    """What identifies the curve (source, version, options): for cache keys."""

    def __post_init__(self) -> None:
        n = len(self.age)
        arrays = (self.level, self.sigma, self.lower95, self.upper95)
        if n < 2 or any(len(a) != n for a in arrays):
            raise ValueError("need at least two knots and equal-length arrays")
        if not np.all(np.diff(self.age) > 0):
            raise ValueError("ages must increase")
        if not np.all(np.isfinite(self.level)):
            raise ValueError("levels must be finite")
        for a in (self.age, *arrays):
            a.setflags(write=False)

    @property
    def age_range(self) -> tuple[float, float]:
        return float(self.age[0]), float(self.age[-1])

    @property
    def year_range(self) -> tuple[float, float]:
        """First and last astronomical year covered."""
        return BP_ZERO_YEAR - float(self.age[-1]), BP_ZERO_YEAR - float(self.age[0])

    def _interp(self, values: NDArray[np.float64], age: ArrayLike) -> NDArray[np.float64]:
        a = np.asarray(age, dtype=np.float64)
        lo, hi = self.age_range
        if np.any(~np.isfinite(a)) or np.any(a < lo) or np.any(a > hi):
            raise ValueError(f"{self.name}: age outside the curve's {lo:g}..{hi:g} years BP")
        out: NDArray[np.float64] = np.interp(a, self.age, values)
        return out

    def at_age(self, age: ArrayLike) -> NDArray[np.float64]:
        """The level (m) at ages (years BP), linear between knots."""
        return self._interp(self.level, age)

    def sigma_at_age(self, age: ArrayLike) -> NDArray[np.float64]:
        return self._interp(self.sigma, age)

    def at_year(self, t: ArrayLike) -> NDArray[np.float64]:
        """The level (m) at astronomical years ``t``."""
        return self.at_age(BP_ZERO_YEAR - np.asarray(t, dtype=np.float64))

    def __call__(self, t: float) -> float:
        return float(self.at_year(t))

    def total_variation(self, t0: float, t1: float, *, step: float = 1.0) -> float:
        """Sum of the absolute changes of the level over the years ``t0..t1`` (sampled
        every ``step`` years): the total rise and fall."""
        years = np.arange(t0, t1 + 0.5 * step, step)
        return float(np.abs(np.diff(self.at_year(years))).sum())


def spratt_curve(product: Product, options: SeaLevelOptions | None = None) -> SeaLevelCurve:
    """The curve of the Spratt & Lisiecki (2016) ``stack`` product
    (:class:`~eranshahr.data.sources.spratt.SprattLisiecki2016`) read with ``options``."""
    opt = options or SeaLevelOptions()
    a = product.arrays()
    rec = opt.record
    age = 1000.0 * np.asarray(a["age_ka"], dtype=np.float64)
    level = np.asarray(a[f"{rec}_level"], dtype=np.float64)
    ok = np.isfinite(level)
    if not ok[0] or not np.all(ok[: int(ok.sum())]):
        raise ValueError(f"{rec} stack: missing values inside its range")
    n = int(ok.sum())
    age, level = age[:n], level[:n].copy()
    sigma = np.asarray(a[f"{rec}_sigma"], dtype=np.float64)[:n].copy()
    lower = np.asarray(a[f"{rec}_lower95"], dtype=np.float64)[:n].copy()
    upper = np.asarray(a[f"{rec}_upper95"], dtype=np.float64)[:n].copy()
    notes = [f"Spratt & Lisiecki 2016 {rec} stack"]
    if opt.late_holocene == "zero":
        young = age < 1000.0 * opt.zero_age_ka
        level[young] = np.minimum(level[young], 0.0)
        notes.append(f"knots younger than {opt.zero_age_ka:g} ka capped at 0 m")
    if opt.sigma_shift != 0.0:
        level = level + opt.sigma_shift * sigma
        notes.append(f"shifted by {opt.sigma_shift:g} sigma")
    spec: dict[str, object] = {
        "source": "spratt2016",
        "product": product.key,
        "record": rec,
        "late_holocene": opt.late_holocene,
        "zero_age_ka": opt.zero_age_ka,
        "sigma_shift": opt.sigma_shift,
    }
    return SeaLevelCurve(
        age,
        level,
        sigma,
        lower,
        upper,
        name=f"spratt2016-{rec}",
        licences=(product.licence,),
        detail="; ".join(notes),
        spec=spec,
    )


def level_step(level: ArrayLike, lo: int = -140, hi: int = 10) -> NDArray[np.int64]:
    """The 1 m table step of sea levels (``floor``, clamped to ``lo..hi``)."""
    out: NDArray[np.int64] = np.clip(np.floor(np.asarray(level, dtype=np.float64)), lo, hi).astype(
        np.int64
    )
    return out


class SeaLevelLayer(Layer):
    """The ``sea_level`` layer of a :class:`SeaLevelCurve`: the same value at every point
    (points ``(n, 2)`` or the ``(n, 3)`` nodes of a sphere mesh)."""

    def __init__(self, curve: SeaLevelCurve, name: str = SEA_LEVEL.name) -> None:
        super().__init__(name)
        self.curve = curve
        self.licences = curve.licences
        detail = curve.detail + "".join(f"; {lic.detail()}" for lic in curve.licences)
        self._provenance = Provenance.of(Source(SourceKind.HISTORICAL, curve.name, detail))

    def sample(self, t: float, points: ArrayLike) -> Sample:
        arr = np.asarray(points, dtype=np.float64)
        pts = arr if arr.ndim == 2 and arr.shape[1] == 3 else as_points(arr)
        return Sample.uniform(np.full(len(pts), self.curve(t)), self._provenance)
