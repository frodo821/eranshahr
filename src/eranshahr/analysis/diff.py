"""Differences between two runs (a counterfactual minus its baseline).

:func:`snapshot_difference` subtracts nodal snapshots (same mesh, same time);
:func:`series_difference` joins two output tables on their key columns and subtracts a
value column. Both take :class:`~eranshahr.engine.simulation.Simulation` objects after
their runs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eranshahr.engine.simulation import Simulation

__all__ = ["SeriesDiff", "series_difference", "snapshot_difference"]


def snapshot_difference(
    base: Simulation, other: Simulation, variable: str, t: float
) -> NDArray[np.float64]:
    """``other - base`` of the snapshot of ``variable`` at ``t`` (``KeyError`` if either
    run has no such snapshot; ``ValueError`` for different meshes)."""
    if base.world.mesh.n_nodes != other.world.mesh.n_nodes:
        raise ValueError("the runs have different meshes")
    a = np.asarray(base.snapshots[(variable, float(t))], dtype=np.float64)
    b = np.asarray(other.snapshots[(variable, float(t))], dtype=np.float64)
    out: NDArray[np.float64] = b - a
    return out


@dataclass(frozen=True)
class SeriesDiff:
    """Rows keyed by ``keys`` with ``base``, ``other`` and ``diff = other - base`` of one
    value column (rows present in only one run count 0 in the other)."""

    keys: tuple[str, ...]
    rows: tuple[dict[str, object], ...]


def _sort_key(key: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    """Numbers (and booleans) numerically, then everything else as strings, per column."""
    out: list[tuple[int, Any]] = []
    for x in key:
        if isinstance(x, (int, float, np.integer, np.floating)):
            out.append((0, float(x)))
        else:
            out.append((1, str(x)))
    return tuple(out)


def series_difference(
    base: Simulation, other: Simulation, table: str, keys: Sequence[str], value: str
) -> SeriesDiff:
    """Join ``table`` of both runs on ``keys`` and subtract ``value`` (see
    :class:`SeriesDiff`). Rows in key order (numeric columns numerically)."""

    def index(sim: Simulation) -> dict[tuple[object, ...], float]:
        out: dict[tuple[object, ...], float] = {}
        for row in sim.recorder.rows(table):
            k = tuple(row[c] for c in keys)
            out[k] = out.get(k, 0.0) + float(row[value])
        return out

    a, b = index(base), index(other)
    rows = []
    for k in sorted(set(a) | set(b), key=_sort_key):
        va, vb = a.get(k, 0.0), b.get(k, 0.0)
        rows.append({**dict(zip(keys, k, strict=True)), "base": va, "other": vb, "diff": vb - va})
    return SeriesDiff(tuple(keys), tuple(rows))
