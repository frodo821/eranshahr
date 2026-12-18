"""Coastline events: the years at which the land set or the land components change
(S0, ``docs/sea-level.md`` §4).

The sea level of year ``t`` is read from the curve and mapped to its 1 m table step
(:func:`~eranshahr.sealevel.curve.level_step`, ``floor``). The coast changes only when
the step changes. A step change is an event of kind

- ``fractions``: the land fraction of some node differs between the two steps' tables
  (the ocean depths change at every step);
- ``land_set``: the set of land nodes (land share ``> min_land``) differs;
- ``components``: the land components (which land nodes are joined by land) differ.

A run would rebuild the routing graph, the Φ matrix and the migration reach at events
(design: ``docs/sea-level.md`` §4.3); this module only finds the events.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from eranshahr.sealevel.curve import SeaLevelCurve, level_step
from eranshahr.sealevel.tables import SeaLevelTable

__all__ = [
    "CoastlineEvents",
    "StepChange",
    "coastline_events",
    "partition_key",
    "step_changes",
]


def partition_key(component: NDArray[np.int32], land: NDArray[np.bool_]) -> NDArray[np.int64]:
    """The land components of the nodes in ``land`` as canonical labels (each component
    named by its smallest node in ``land``; ``-1`` elsewhere): equal arrays mean equal
    partitions of the same set."""
    out = np.full(len(component), -1, dtype=np.int64)
    idx = np.flatnonzero(land)
    if len(idx) == 0:
        return out
    comp = component[idx].astype(np.int64)
    if np.any(comp < 0):
        raise ValueError("a land node has no land component")
    _uniq, inv = np.unique(comp, return_inverse=True)
    smallest = np.full(len(_uniq), len(component), dtype=np.int64)
    np.minimum.at(smallest, inv, idx)
    out[idx] = smallest[inv]
    return out


@dataclass(frozen=True)
class StepChange:
    """What differs between two adjacent table levels ``lower`` and ``lower + 1``."""

    lower: int
    fractions: bool
    land_set: bool
    components: bool
    land_nodes: tuple[int, int]
    """Number of land nodes at ``lower`` and ``lower + 1``."""
    n_components: tuple[int, int]


def step_changes(table: SeaLevelTable, min_land: float = 0.0) -> dict[int, StepChange]:
    """For each pair of adjacent levels of ``table``, what changes (keyed by the lower)."""
    out: dict[int, StepChange] = {}
    prev = None
    for k, level in enumerate(table.levels.tolist()):
        land = table.land_nodes(level, min_land)
        part = partition_key(table.component[k], land)
        state = (level, table.land_fraction(level), land, part)
        if prev is not None:
            lv0, lf0, land0, part0 = prev
            fr = not np.array_equal(lf0, state[1])
            ls = not np.array_equal(land0, land)
            cp = not np.array_equal(part0, part)
            out[lv0] = StepChange(
                lv0,
                fr,
                ls,
                cp,
                (int(land0.sum()), int(land.sum())),
                (len(np.unique(part0[part0 >= 0])), len(np.unique(part[part >= 0]))),
            )
        prev = state
    return out


@dataclass(frozen=True)
class CoastlineEvents:
    """Step changes over a span of years: ``year`` (the first year at the new step),
    ``step_from``, ``step_to``, and per event whether the fractions, the land set and
    the components change."""

    year: NDArray[np.int64]
    step_from: NDArray[np.int64]
    step_to: NDArray[np.int64]
    fractions: NDArray[np.bool_]
    land_set: NDArray[np.bool_]
    components: NDArray[np.bool_]

    def count(self) -> dict[str, int]:
        return {
            "step_changes": len(self.year),
            "fractions": int(self.fractions.sum()),
            "land_set": int(self.land_set.sum()),
            "components": int(self.components.sum()),
        }


def coastline_events(
    curve: SeaLevelCurve,
    table: SeaLevelTable,
    years: tuple[int, int] = (-120_000, 0),
    *,
    min_land: float = 0.0,
    changes: dict[int, StepChange] | None = None,
) -> CoastlineEvents:
    """The events of every year from ``years[0]`` to ``years[1]`` (inclusive)."""
    t = np.arange(years[0], years[1] + 1, dtype=np.int64)
    lo, hi = int(table.levels[0]), int(table.levels[-1])
    step = level_step(curve.at_year(t), lo, hi)
    at = np.flatnonzero(np.diff(step) != 0) + 1
    ch = changes if changes is not None else step_changes(table, min_land)
    frm, to = step[at - 1], step[at]
    flags = np.zeros((len(at), 3), dtype=bool)
    for k, (a, b) in enumerate(zip(frm.tolist(), to.tolist(), strict=True)):
        lower, upper = min(a, b), max(a, b)
        for low in range(lower, upper):
            c = ch[low]
            flags[k] |= (c.fractions, c.land_set, c.components)
    return CoastlineEvents(t[at], frm, to, flags[:, 0], flags[:, 1], flags[:, 2])
