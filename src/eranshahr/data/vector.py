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

__all__ = ["VectorTable", "read_vector"]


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
) -> VectorTable:
    """Read a vector dataset (any GDAL path, e.g. ``/vsizip/...``) with pyogrio: features
    intersecting ``bbox`` (lon/lat), filtered by the SQL ``where``, keeping ``columns``
    (numeric). The CRS must be geographic WGS 84 (``EPSG:4326``). Rows keep file order."""
    meta, _fids, geoms, fields = pyogrio.raw.read(
        path,
        bbox=tuple(bbox) if bbox is not None else None,
        where=where,
        columns=list(columns) if columns is not None else None,
        read_geometry=geometry,
    )
    crs = meta.get("crs")
    if crs not in (None, "EPSG:4326", "OGC:CRS84"):
        raise ValueError(f"{path}: expected EPSG:4326 data, got {crs}")
    names = [str(n) for n in meta["fields"]]
    n = len(fields[0]) if len(fields) else (len(geoms) if geoms is not None else 0)
    geometries = shapely.from_wkb(geoms) if geoms is not None else np.full(n, None, dtype=object)
    return VectorTable(geometries, dict(zip(names, fields, strict=True)))
