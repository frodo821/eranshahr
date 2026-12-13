"""Run outputs: time-series tables (Parquet) and field snapshots on the mesh (npz).

- :class:`TableRecorder`: systems append rows (``ctx.record(table, **row)``); each table
  becomes a ``pyarrow.Table`` and a Parquet file. Rows keep the order they were recorded
  in (time, then run order), so the same run writes the same tables.
- :class:`TableSpec`: what a table's rows mean, declared by the system that writes it
  (``System.tables``): the key columns (a row per key and time), the value columns, and
  the value columns where a missing row means 0 (sparse tables, e.g. trade flows written
  only when positive). Written into the Parquet file's schema metadata
  (:data:`TABLE_METADATA`) so analyses of stored runs (ensembles, comparisons) know how
  to aggregate the table and fill its gaps.
- Snapshots: copies of nodal state variables at chosen times, written with
  :func:`eranshahr.data.cache.write_arrays` (uncompressed ``.npz``, byte-for-byte
  deterministic): array ``"<variable>@<t>"`` per snapshot, plus ``"<variable>.times"``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from eranshahr.data.cache import read_arrays, write_arrays

__all__ = [
    "TABLE_METADATA",
    "TableRecorder",
    "TableSpec",
    "read_snapshots",
    "read_table_spec",
    "snapshot_key",
    "write_snapshots",
]


TABLE_METADATA = b"eranshahr.table"
"""The Parquet schema metadata key holding a table's :class:`TableSpec` (JSON)."""


@dataclass(frozen=True)
class TableSpec:
    """How to read a table across runs.

    ``keys``: the columns identifying a row (``"t"`` first; rows with the same key are
    summed when aggregated); ``values``: the value columns (``None``: every numeric
    column that is not a key); ``zero``: the value columns for which a key missing from
    a run means 0 (a sparse table); for the others a missing key is missing (NaN, left
    out of statistics). Columns in neither (ids, flags) are not aggregated."""

    keys: tuple[str, ...] = ("t",)
    values: tuple[str, ...] | None = None
    zero: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.keys or self.keys[0] != "t":
            raise ValueError(f"a table's keys start with 't', got {self.keys}")
        if len(set(self.keys)) != len(self.keys):
            raise ValueError(f"duplicate key columns: {self.keys}")
        if self.values is not None:
            if set(self.values) & set(self.keys):
                raise ValueError("a column cannot be both a key and a value")
            if not set(self.zero) <= set(self.values):
                raise ValueError(f"zero-filled columns {self.zero} must be values")
        elif set(self.zero) & set(self.keys):
            raise ValueError("a key column cannot be zero-filled")

    def value_columns(self, schema: pa.Schema) -> tuple[str, ...]:
        """The value columns present in ``schema``, in schema order."""
        if self.values is not None:
            return tuple(c for c in schema.names if c in self.values)
        return tuple(
            f.name
            for f in schema
            if f.name not in self.keys
            and (pa.types.is_integer(f.type) or pa.types.is_floating(f.type))
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "keys": list(self.keys),
                "values": None if self.values is None else list(self.values),
                "zero": list(self.zero),
            }
        )

    @classmethod
    def from_json(cls, text: str | bytes) -> TableSpec:
        d = json.loads(text)
        values = d.get("values")
        return cls(
            tuple(d["keys"]),
            None if values is None else tuple(values),
            tuple(d.get("zero", ())),
        )


def read_table_spec(path: str | Path) -> TableSpec | None:
    """The :class:`TableSpec` stored in a Parquet file (``None`` if it has none)."""
    meta = pq.read_schema(path).metadata or {}
    raw = meta.get(TABLE_METADATA)
    return None if raw is None else TableSpec.from_json(raw)


class TableRecorder:
    """Rows by table name, and the tables' :class:`TableSpec` (:meth:`declare`)."""

    def __init__(self) -> None:
        self._rows: dict[str, list[dict[str, Any]]] = {}
        self._specs: dict[str, TableSpec] = {}

    def declare(self, table: str, spec: TableSpec, *, by: str = "") -> None:
        """Declare how ``table`` is read (``ValueError`` if declared differently)."""
        old = self._specs.get(table)
        if old is not None and old != spec:
            raise ValueError(f"table {table!r} declared twice differently ({by}): {old} vs {spec}")
        self._specs[table] = spec

    def spec(self, table: str) -> TableSpec | None:
        return self._specs.get(table)

    @property
    def specs(self) -> Mapping[str, TableSpec]:
        return dict(self._specs)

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
        out = pa.table(data)
        spec = self._specs.get(table)
        if spec is not None:
            out = out.replace_schema_metadata({TABLE_METADATA: spec.to_json().encode()})
        return out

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
