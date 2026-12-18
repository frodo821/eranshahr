"""Era currents: the cached global surface currents of the sea level nearest to
``sea_level(t)`` (S0, ``docs/sea-level.md`` §5).

``ocean-4`` cached the corrected monthly currents at four sea levels only
(:data:`ERA_LEVELS`: 0, -50, -100, -120 m; 15', 12 months, ell 50/200/500 km,
``docs/ocean-currents.md`` §5). A run at sea level ``L`` uses the fields of the nearest
of the four (ties go to the higher level); fields are **not interpolated** between levels
(a limit: the sea's extent and the straits of the actual level are not those of the
fields). Nothing reads the fields unless asked to (no route-graph connection).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.sealevel.curve import SeaLevelCurve

__all__ = [
    "ERA_LEVELS",
    "EraLevelUse",
    "era_level",
    "era_level_use",
    "load_era_solution",
]

ERA_LEVELS: Final = (0.0, -50.0, -100.0, -120.0)
"""Sea levels (m) with cached global currents (``ocean-4``)."""


def era_level(level: ArrayLike, levels: tuple[float, ...] = ERA_LEVELS) -> NDArray[np.float64]:
    """The cached level nearest to each ``level`` (ties: the higher one)."""
    lv = np.asarray(sorted(levels, reverse=True), dtype=np.float64)  # higher first
    x = np.asarray(level, dtype=np.float64)
    if np.any(~np.isfinite(x)):
        raise ValueError("levels must be finite")
    d = np.abs(x[..., None] - lv)
    out: NDArray[np.float64] = lv[np.argmin(d, axis=-1)]  # argmin keeps the first: higher
    return out


@dataclass(frozen=True)
class EraLevelUse:
    """How a curve uses the cached levels over a span of years: years at each level,
    the number of switches, and the largest and mean ``|sea_level - era level|``."""

    years_at: dict[float, int]
    switches: int
    max_gap_m: float
    mean_gap_m: float


def era_level_use(
    curve: SeaLevelCurve,
    years: tuple[int, int] = (-120_000, 0),
    levels: tuple[float, ...] = ERA_LEVELS,
) -> EraLevelUse:
    t = np.arange(years[0], years[1] + 1)
    sl = curve.at_year(t)
    era = era_level(sl, levels)
    gap = np.abs(sl - era)
    return EraLevelUse(
        {float(v): int(np.sum(era == v)) for v in levels},
        int(np.sum(era[1:] != era[:-1])),
        float(gap.max()),
        float(gap.mean()),
    )


def load_era_solution(
    cache_dir: Path,
    inputs: Mapping[str, Any],
    level: float,
    *,
    month: int,
    ell: float,
    solver: Mapping[str, Any],
    factor: int = 60,
    loader: Callable[..., dict[str, NDArray[Any]]] | None = None,
) -> tuple[float, dict[str, NDArray[Any]]]:
    """The cached solution (``phi``, corrected ``u``/``v``) of the era level nearest to
    ``level``, and that era level. ``inputs``: the product inputs of the global fields
    (``scripts/ocean7_global.py``); ``loader``: :func:`~eranshahr.ocean.globalfield.load_product`
    by default."""
    if loader is None:
        from eranshahr.ocean.globalfield import load_product

        loader = load_product
    era = float(era_level(level))
    arrays = loader(
        cache_dir, "solution", inputs, level=era, factor=factor, month=month, ell=ell,
        solver=solver,
    )  # fmt: skip
    return era, arrays
