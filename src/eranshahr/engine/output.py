"""Run outputs: time-series tables (Parquet) and field snapshots on the mesh (npz).

- :class:`TableRecorder`: systems append rows (``ctx.record(table, **row)``); each table
  becomes a ``pyarrow.Table`` and a Parquet file. Rows keep the order they were recorded
  in (time, then run order), so the same run writes the same tables.
- Snapshots: copies of nodal state variables at chosen times, written with
  :func:`eranshahr.data.cache.write_arrays` (uncompressed ``.npz``, byte-for-byte
  deterministic): array ``"<variable>@<t>"`` per snapshot, plus ``"<variable>.times"``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from eranshahr.data.cache import read_arrays, write_arrays

__all__ = [
    "TableRecorder",
    "read_snapshots",
    "snapshot_key",
    "write_snapshots",
]


class TableRecorder:
    """Rows by table name."""

    def __init__(self) -> None:
        self._rows: dict[str, list[dict[str, Any]]] = {}

    def record(self, table: str, row: Mapping[str, Any]) -> None:
        if not table:
            raise ValueError("a table needs a name")
        self._rows.setdefault(table, []).append(dict(row))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._rows))

    def rows(self, table: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows.get(table, [])]

    def table(self, table: str) -> pa.Table:
        """The rows of ``table`` as a ``pyarrow.Table`` (columns in first-seen order;
        a column missing from a row is null)."""
        rows = self._rows.get(table, [])
        columns: dict[str, None] = {}
        for r in rows:
            for k in r:
                columns.setdefault(k, None)
        data = {c: [r.get(c) for r in rows] for c in columns}
        return pa.table(data)

    def write_parquet(self, directory: str | Path) -> dict[str, Path]:
        """Write every table to ``<directory>/<table>.parquet``."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name in self.names:
            path = out_dir / f"{name}.parquet"
            pq.write_table(self.table(name), path)
            paths[name] = path
        return paths


def snapshot_key(variable: str, t: float) -> str:
    """The array name of a snapshot: ``variable@<repr of t>`` (exact: the shortest
    string that round-trips the float, so distinct times never collide)."""
    return f"{variable}@{float(t)!r}"


def write_snapshots(path: str | Path, snapshots: Mapping[tuple[str, float], NDArray[Any]]) -> Path:
    """Write ``{(variable, t): values}`` to one deterministic ``.npz``."""
    arrays: dict[str, NDArray[Any]] = {}
    times: dict[str, list[float]] = {}
    for (var, t), values in sorted(snapshots.items()):
        arrays[snapshot_key(var, t)] = np.asarray(values)
        times.setdefault(var, []).append(float(t))
    for var, ts in times.items():
        arrays[f"{var}.times"] = np.asarray(ts, dtype=np.float64)
    target = Path(path)
    write_arrays(target, arrays)
    return target


def read_snapshots(path: str | Path) -> dict[tuple[str, float], NDArray[Any]]:
    """The snapshots written by :func:`write_snapshots`."""
    arrays = read_arrays(path)
    out: dict[tuple[str, float], NDArray[Any]] = {}
    for key, times in arrays.items():
        if not key.endswith(".times"):
            continue
        var = key[: -len(".times")]
        for t in times.tolist():
            out[(var, float(t))] = arrays[snapshot_key(var, float(t))]
    return out
