"""Vector data (lines, polygons, points with attributes) read with pyogrio and cached.

A :class:`VectorTable` holds shapely geometries (lon/lat degrees, WGS 84) and numeric
attribute columns of the same length. It converts to plain arrays (geometries as WKB
bytes plus offsets) for the deterministic cache (:mod:`eranshahr.data.cache`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyogrio
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.data.grid import lon_pieces

__all__ = ["VectorTable", "read_vector", "read_vector_wrapped"]


@dataclass(frozen=True, eq=False, init=False)
class VectorTable:
    """``geometries`` (object array of shapely geometries, or ``None`` for attribute-only
    rows) and
    ``columns`` (name -> numeric array of the same length), all read-only."""

    geometries: NDArray[np.object_]
    columns: Mapping[str, NDArray[Any]]

    def __init__(self, geometries: Iterable[Any], columns: Mapping[str, ArrayLike]) -> None:
        items = list(geometries)
        geoms: NDArray[np.object_] = np.empty(len(items), dtype=np.object_)
        for i, g in enumerate(items):
            geoms[i] = g
        cols: dict[str, NDArray[Any]] = {}
        for name in sorted(columns):
            arr = np.array(columns[name])
            if arr.dtype.hasobject or arr.ndim != 1 or len(arr) != len(geoms):
                raise ValueError(f"column {name!r} must be a numeric 1-D array of {len(geoms)}")
            arr.setflags(write=False)
            cols[name] = arr
        geoms.setflags(write=False)
        object.__setattr__(self, "geometries", geoms)
        object.__setattr__(self, "columns", cols)

    def __len__(self) -> int:
        return len(self.geometries)

    def __getitem__(self, name: str) -> NDArray[Any]:
        return self.columns[name]

    def select(self, mask: ArrayLike) -> VectorTable:
        """The rows where ``mask`` is true (or at the given indices)."""
        idx = np.asarray(mask)
        return VectorTable(self.geometries[idx], {n: c[idx] for n, c in self.columns.items()})

    @classmethod
    def concat(cls, tables: Sequence[VectorTable]) -> VectorTable:
        """The rows of ``tables`` one after the other (the same columns in each)."""
        if not tables:
            raise ValueError("nothing to concatenate")
        names = set(tables[0].columns)
        if any(set(t.columns) != names for t in tables):
            raise ValueError("tables to concatenate must have the same columns")
        geoms = [g for t in tables for g in t.geometries]
        return cls(geoms, {n: np.concatenate([t.columns[n] for t in tables]) for n in names})

    def shifted(self, dlon: float) -> VectorTable:
        """The same rows with every geometry moved by ``dlon`` degrees of longitude."""
        if dlon == 0.0:
            return self
        offset = np.array([dlon, 0.0])
        geoms = [
            None if g is None else shapely.transform(g, lambda xy: xy + offset)
            for g in self.geometries
        ]
        return VectorTable(geoms, self.columns)

    def to_arrays(self) -> dict[str, NDArray[Any]]:
        """Plain arrays: ``wkb`` (uint8), ``wkb_offsets`` (int64, ``len + 1``) and
        ``col.<name>`` per column."""
        blobs = [b"" if g is None else shapely.to_wkb(g, byte_order=1) for g in self.geometries]
        offsets = np.zeros(len(blobs) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(b) for b in blobs])
        out: dict[str, NDArray[Any]] = {
            "wkb": np.frombuffer(b"".join(blobs), dtype=np.uint8).copy(),
            "wkb_offsets": offsets,
        }
        for name, col in self.columns.items():
            out[f"col.{name}"] = np.asarray(col)
        return out

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, NDArray[Any]]) -> VectorTable:
        raw = np.asarray(arrays["wkb"], dtype=np.uint8).tobytes()
        off = np.asarray(arrays["wkb_offsets"], dtype=np.int64)
        geoms = [
            shapely.from_wkb(raw[a:b]) if b > a else None
            for a, b in zip(off[:-1].tolist(), off[1:].tolist(), strict=True)
        ]
        cols = {k[4:]: v for k, v in arrays.items() if k.startswith("col.")}
        return cls(geoms, cols)


def read_vector(
    path: str,
    *,
    bbox: Sequence[float] | None = None,
    where: str | None = None,
    columns: Sequence[str] | None = None,
    geometry: bool = True,
    where_columns: Sequence[str] = (),
) -> VectorTable:
    """Read a vector dataset (any GDAL path, e.g. ``/vsizip/...``) with pyogrio: features
    intersecting ``bbox`` (lon/lat), filtered by the SQL ``where``, keeping ``columns``
    (numeric). ``where_columns``: further columns the ``where`` reads (GDAL ignores the
    columns not read; text columns are allowed here), dropped from the result. The CRS
    must be geographic WGS 84 (``EPSG:4326``). Rows keep file order."""
    wanted = None if columns is None else [*columns, *where_columns]
    meta, _fids, geoms, fields = pyogrio.raw.read(
        path,
        bbox=tuple(bbox) if bbox is not None else None,
        where=where,
        columns=wanted,
        read_geometry=geometry,
    )
    if where_columns:
        kept = [k for k, n in enumerate(meta["fields"]) if str(n) not in set(where_columns)]
        meta = {**meta, "fields": [meta["fields"][k] for k in kept]}
        fields = [fields[k] for k in kept]
    crs = meta.get("crs")
    if crs not in (None, "EPSG:4326", "OGC:CRS84"):
        raise ValueError(f"{path}: expected EPSG:4326 data, got {crs}")
    names = [str(n) for n in meta["fields"]]
    n = len(fields[0]) if len(fields) else (len(geoms) if geoms is not None else 0)
    geometries = shapely.from_wkb(geoms) if geoms is not None else np.full(n, None, dtype=object)
    return VectorTable(geometries, dict(zip(names, fields, strict=True)))


def read_vector_wrapped(
    path: str,
    *,
    bbox: Sequence[float],
    where: str | None = None,
    columns: Sequence[str] | None = None,
    where_columns: Sequence[str] = (),
) -> VectorTable:
    """:func:`read_vector` over a ``bbox`` that may cross the antimeridian (east up to
    360, :func:`~eranshahr.data.grid.lon_pieces`): each piece is read from the data (in
    ``[-180, 180]``) and its geometries shifted into the box's frame (``+360`` east of
    180). Rows: piece by piece west to east, file order within. A box inside
    ``[-180, 180]`` is exactly :func:`read_vector`."""
    pieces = lon_pieces(bbox)
    tables = [
        read_vector(
            path, bbox=piece, where=where, columns=columns, where_columns=where_columns
        ).shifted(shift)
        for piece, shift in pieces
    ]
    return tables[0] if len(tables) == 1 else VectorTable.concat(tables)
