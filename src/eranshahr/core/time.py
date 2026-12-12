"""Time in astronomical year numbering.

Internally every instant is a ``float`` astronomical year: 1 CE is ``1``, 1 BCE is ``0``,
2 BCE is ``-1``. There is no gap at the BCE/CE boundary, so durations are plain
subtraction. Fractions express time within a year (``-224.5`` is mid-225 BCE).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def bce(year: float) -> float:
    """Astronomical year for a year given in BCE (``bce(1) == 0``)."""
    if year < 1:
        raise ValueError(f"BCE years start at 1, got {year}")
    return 1.0 - year


def ce(year: float) -> float:
    """Astronomical year for a year given in CE (``ce(1) == 1``)."""
    if year < 1:
        raise ValueError(f"CE years start at 1, got {year}")
    return float(year)


def label(t: float) -> str:
    """Human-readable calendar year containing ``t``, e.g. ``"225 BCE"`` or ``"651 CE"``."""
    year = math.floor(t)
    return f"{year} CE" if year >= 1 else f"{1 - year} BCE"


@dataclass(frozen=True, slots=True)
class Interval:
    """Half-open time interval ``[start, end)`` in astronomical years."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if not self.start <= self.end:
            raise ValueError(f"Interval start {self.start} is after end {self.end}")

    def __contains__(self, t: float) -> bool:
        return self.start <= t < self.end

    @property
    def duration(self) -> float:
        return self.end - self.start
