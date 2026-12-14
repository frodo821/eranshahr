"""Pleiades: a gazetteer of ancient places (settlements and their dates).

The daily CSV dump of places (``pleiades-places-YYYYMMDD.csv.gz``) from
https://atlantides.org/downloads/pleiades/dumps/. The server keeps only about a week of
dated dumps, so the pinned version (:data:`PLEIADES_VERSION`, with its size and SHA-256)
eventually disappears; ``Pleiades(version="latest")`` downloads the current
``pleiades-places-latest.csv.gz`` instead (unchecked; the cache key records "latest"). A
downloaded dated file stays in ``raw/pleiades/`` and the cached extract keeps working.

Variable ``places``: every place whose representative point (``reprLong``/``reprLat``)
lies in the bbox (a bbox across the antimeridian, east up to 360, takes the points east
of 180 with +360 degrees), in id order, as a :class:`~eranshahr.data.vector.VectorTable` of points
(lon/lat) with numeric columns ``id``, ``min_date``, ``max_date`` (years; NaN if blank)
and ``precise`` (1 if ``locationPrecision`` is ``precise``), plus the array ``meta``
(UTF-8 JSON, one object per row: ``title``, ``feature_types``, ``periods``, the
``timePeriodsKeys``) read with :func:`place_meta`.

Licence: CC BY 3.0, "Copyright © Ancient World Mapping Center and Institute for the Study
of the Ancient World".
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import NDArray

from eranshahr.data.cache import Product
from eranshahr.data.grid import check_bbox
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import RemoteFile
from eranshahr.data.sources.base import ExtractResult, SourceBase
from eranshahr.data.vector import VectorTable

__all__ = [
    "PLEIADES_LICENCE",
    "PLEIADES_URL",
    "PLEIADES_VERSION",
    "Pleiades",
    "arrays_of",
    "place_meta",
]

PLEIADES_URL: Final = (
    "https://atlantides.org/downloads/pleiades/dumps/pleiades-places-{version}.csv.gz"
)
PLEIADES_VERSION: Final = "20261212"
_PINNED: Final = {
    "20261212": (6854815, "af448c0df3525e8cacf295b77430e078a5f5be477b4db7c22086172de840308a"),
}

PLEIADES_LICENCE: Final = Licence(
    spdx="CC-BY-3.0",
    attribution=(
        "Pleiades (pleiades.stoa.org). Copyright © Ancient World Mapping Center and "
        "Institute for the Study of the Ancient World"
    ),
    citation=(
        "Bagnall, R., Talbert, R., Elliott, T., Gillies, S., et al. (eds.): Pleiades: A "
        "Gazetteer of Past Places. https://pleiades.stoa.org"
    ),
    redistribution=Redistribution.FREE,
    url="https://pleiades.stoa.org/credits",
)


def _year(s: str) -> float:
    s = s.strip()
    if not s:
        return math.nan
    try:
        return float(s)
    except ValueError:
        return math.nan


def arrays_of(x: Any) -> Any:
    """The arrays of a product (or ``x`` itself if already arrays)."""
    return x.arrays() if isinstance(x, Product) else x


def place_meta(product_or_arrays: Any) -> list[dict[str, Any]]:
    """The per-row metadata (``title``, ``feature_types``, ``periods``) of a ``places``
    extract (a :class:`~eranshahr.data.cache.Product` or its arrays)."""
    arrays = arrays_of(product_or_arrays)
    raw = np.asarray(arrays["meta"], dtype=np.uint8).tobytes()
    out: list[dict[str, Any]] = json.loads(raw.decode("utf-8"))
    return out


class Pleiades(SourceBase):
    """The Pleiades places dump (variable ``places``)."""

    id = "pleiades"
    title = "Pleiades gazetteer of ancient places"
    licence = PLEIADES_LICENCE
    variables = ("places",)

    def __init__(self, version: str = PLEIADES_VERSION) -> None:
        if version != "latest" and not (version.isdigit() and len(version) == 8):
            raise ValueError(f"version must be YYYYMMDD or 'latest', got {version!r}")
        self.version = version

    def __repr__(self) -> str:
        return f"Pleiades(version={self.version!r})"

    @property
    def filename(self) -> str:
        return f"pleiades-places-{self.version}.csv.gz"

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        size, sha = _PINNED.get(self.version, (None, None))
        return (RemoteFile(PLEIADES_URL.format(version=self.version), self.filename, size, sha),)

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
    ) -> Product:
        """Places in ``bbox`` (see the module docstring). Static."""
        self.check_variable(variable)
        bbox = check_bbox(bbox)
        spec = self.spec(variable, bbox, None)

        def compute() -> ExtractResult:
            (path,) = self.require(paths)
            x0, y0, x1, y1 = bbox
            rows: list[tuple[int, float, float, float, float, float, dict[str, Any]]] = []
            with gzip.open(path, "rb") as fh:
                reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", newline=""))
                csv.field_size_limit(1 << 30)
                for r in reader:
                    lon, lat = _year(r.get("reprLong", "")), _year(r.get("reprLat", ""))
                    if x1 > 180.0 and lon < x0 and x0 <= lon + 360.0 <= x1:
                        lon += 360.0  # a box across the antimeridian: east of 180
                    if not (x0 <= lon <= x1 and y0 <= lat <= y1):
                        continue
                    try:
                        pid = int(r["id"])
                    except (KeyError, ValueError):
                        continue
                    meta = {
                        "title": r.get("title", ""),
                        "feature_types": [s for s in r.get("featureTypes", "").split(",") if s],
                        "periods": [s for s in r.get("timePeriodsKeys", "").split(",") if s],
                    }
                    rows.append(
                        (
                            pid,
                            lon,
                            lat,
                            _year(r.get("minDate", "")),
                            _year(r.get("maxDate", "")),
                            1.0 if r.get("locationPrecision") == "precise" else 0.0,
                            meta,
                        )
                    )
            rows.sort(key=lambda row: row[0])
            pts = shapely.points([(r[1], r[2]) for r in rows]) if rows else []
            table = VectorTable(
                list(pts),
                {
                    "id": np.array([r[0] for r in rows], dtype=np.int64),
                    "min_date": np.array([r[3] for r in rows], dtype=np.float64),
                    "max_date": np.array([r[4] for r in rows], dtype=np.float64),
                    "precise": np.array([r[5] for r in rows], dtype=np.float64),
                },
            )
            arrays: dict[str, NDArray[Any]] = table.to_arrays()
            blob = json.dumps([r[6] for r in rows], ensure_ascii=False, sort_keys=True)
            arrays["meta"] = np.frombuffer(blob.encode("utf-8"), dtype=np.uint8).copy()
            prov = f"Pleiades places dump {self.version}: {len(rows)} places in {bbox}"
            return ExtractResult(arrays, prov, (path,), {"count": len(rows)})

        return self.cached(paths, spec, compute)
