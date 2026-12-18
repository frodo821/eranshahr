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
    "ProductIndex",
    "era_field",
    "era_level",
    "era_level_use",
    "index_products",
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


@dataclass(frozen=True)
class ProductIndex:
    """The cached global products of a directory by their specs (scanned from the JSON
    sidecars): ``system[level]`` and ``solution[(level, month, ell_m)]`` file paths for one
    ``factor`` and solver, and the shared ``inputs`` (all products must agree)."""

    system: dict[float, Path]
    solution: dict[tuple[float, int, float], Path]
    inputs: dict[str, Any]
    keys: dict[str, str]
    """File stem -> product key, of every indexed product (the identity of the fields)."""


def index_products(
    cache_dir: Path, *, factor: int = 60, solver: Mapping[str, Any] | None = None
) -> ProductIndex:
    """Index the ``ocean-global-*`` products of ``cache_dir`` (``ocean-4``'s fields) for
    ``factor`` (60: 15') and ``solver`` (default ``{"method": "splu"}``)."""
    import json

    want_solver = dict(solver or {"method": "splu"})
    system: dict[float, Path] = {}
    solution: dict[tuple[float, int, float], Path] = {}
    keys: dict[str, str] = {}
    inputs: dict[str, Any] | None = None
    for side in sorted(cache_dir.glob("ocean-global-*.json")):
        meta = json.loads(side.read_text(encoding="utf-8"))
        spec = meta.get("spec", {})
        if spec.get("source") != "ocean-global-currents" or spec.get("factor") != factor:
            continue
        kind = spec.get("kind")
        if kind == "solution" and spec.get("solver") != want_solver:
            continue
        if kind not in ("system", "solution"):
            continue
        if inputs is None:
            inputs = spec["inputs"]
        elif spec["inputs"] != inputs:
            raise ValueError(f"{side.name}: inputs differ from the other products'")
        npz = side.with_suffix(".npz")
        level = float(spec["sea_level_m"])
        if kind == "system":
            system[level] = npz
        else:
            solution[(level, int(spec["month"]), float(spec["ell_m"]))] = npz
        keys[side.stem] = str(meta.get("key", ""))
    return ProductIndex(system, solution, dict(inputs or {}), keys)


def era_field(
    index: ProductIndex,
    level: float,
    *,
    nrows: int = 720,
    ncols: int = 1440,
    factor: int = 15,
) -> Any:
    """The :class:`~eranshahr.sealevel.crossings.EraField` of a cached level: per 15' cell
    its dominant component and that component's corrected velocity (``factor``: 60" bed
    cells per 15' cell). Solutions are read lazily, one ``(month, ell)`` at a time."""
    from eranshahr.data.cache import read_arrays
    from eranshahr.sealevel.crossings import EraField, era_cells

    sysa = read_arrays(index.system[float(level)])
    cells = era_cells(
        level,
        np.asarray(sysa["comp_cell"], dtype=np.int64),
        np.asarray(sysa["area"], dtype=np.float64),
        np.asarray(sysa["resolved"], dtype=bool),
        np.asarray(sysa["known"], dtype=bool),
        nrows,
        ncols,
        factor,
    )
    dom = cells.dominant
    has = dom >= 0

    def flow(month: int, ell: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        a = read_arrays(index.solution[(float(level), int(month), float(ell))])
        u = np.full(len(dom), np.nan)
        v = np.full(len(dom), np.nan)
        u[has] = np.asarray(a["u"], dtype=np.float64)[dom[has]]
        v[has] = np.asarray(a["v"], dtype=np.float64)[dom[has]]
        return u, v

    return EraField(cells, flow)
