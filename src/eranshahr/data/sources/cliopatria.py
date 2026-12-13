"""Cliopatria: polity borders through time (Seshat Global History Databank).

One GeoJSON file (EPSG:4326) of polity polygons, each row valid over an inclusive range of
whole years (``FromYear``..``ToYear``, negative = BCE), cut whenever a border changed:
https://github.com/Seshat-Global-History-Databank/cliopatria. The pinned version
(:data:`CLIOPATRIA_VERSION`, release ``v0.2.2``) is fetched from the release's commit, so
the URL never changes; size and SHA-256 are checked.

Variable ``polities``: the rows whose geometry meets the bbox, **clipped to the bbox**
(``shapely.clip_by_rect``), in file order, optionally only those overlapping the years
``times = (first, last)`` (inclusive, astronomical years as the file's). Stored as a
:class:`~eranshahr.data.vector.VectorTable` (lon/lat) with numeric columns
``from_year``, ``to_year``, ``area_km2`` (the whole polity's area, as in the file) and
``relation`` (1 for ``Type == "RELATION"`` rows: alliances and nominal subjection, whose
geometry is the union of their members), plus the array ``meta`` (UTF-8 JSON per row:
``name``, ``type``, ``wikidata``, ``wikipedia``, ``seshat_id``, ``components`` and
``member_of`` as lists of names). :func:`cliopatria_rows` reads them back as
:class:`CliopatriaRow`.

Licence: CC BY 4.0 (``LICENSE.md`` of the repository). Cite Cioni et al. (2025).
Derived artefacts (the units' ownership, figures) must carry the attribution and say
that the data were changed (clipped, assigned to units by majority).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pyogrio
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
    "CLIOPATRIA_LICENCE",
    "CLIOPATRIA_VERSION",
    "Cliopatria",
    "CliopatriaRow",
    "cliopatria_rows",
]

CLIOPATRIA_VERSION: Final = "v0.2.2"
_PINNED: Final = {
    "v0.2.2": (
        "04b4e06bb4cce4f4834a057efbd23d4453619256",
        47151553,
        "20d8e38baf8ea958d149883bc9b8e10f72c703bfdc79cb655b4fe16534c2f003",
    ),
}
_URL: Final = (
    "https://github.com/Seshat-Global-History-Databank/cliopatria/raw/{commit}/"
    "cliopatria.geojson.zip"
)

CLIOPATRIA_LICENCE: Final = Licence(
    spdx="CC-BY-4.0",
    attribution=(
        "Cliopatria (Seshat Global History Databank), CC BY 4.0; clipped to the study "
        "area and assigned to administrative units by majority (changed)"
    ),
    citation=(
        "Cioni, E., Reddish, J., Zsambok, D., Levine, J., Cook, A., Francois, P., Hoyer, D. "
        "& Turchin, P. (2025). Cliopatria - A geospatial database of world-wide political "
        "entities from 3400BCE to 2024CE. Scientific Data 12, 247. "
        "doi:10.1038/s41597-025-04516-9"
    ),
    redistribution=Redistribution.ATTRIBUTION,
    url="https://github.com/Seshat-Global-History-Databank/cliopatria/blob/main/LICENSE.md",
)


@dataclass(frozen=True)
class CliopatriaRow:
    """One row of the ``polities`` extract (see the module docstring). ``geometry`` is in
    lon/lat, clipped to the extract's bbox; years are inclusive."""

    name: str
    type: str
    from_year: int
    to_year: int
    geometry: Any
    area_km2: float
    wikidata: str = ""
    wikipedia: str = ""
    seshat_id: str = ""
    components: tuple[str, ...] = ()
    member_of: tuple[str, ...] = ()

    @property
    def is_relation(self) -> bool:
        return self.type == "RELATION"

    def valid_in(self, year: float) -> bool:
        """Whether the row holds in ``year`` (``from_year <= year <= to_year``)."""
        return self.from_year <= year <= self.to_year


def _names(s: Any) -> list[str]:
    if s is None:
        return []
    return [x.strip() for x in str(s).split(";") if x.strip()]


def _text(s: Any) -> str:
    return "" if s is None else str(s)


def cliopatria_rows(product_or_arrays: Any) -> tuple[CliopatriaRow, ...]:
    """The rows of a ``polities`` extract (a :class:`~eranshahr.data.cache.Product` or its
    arrays), in the extract's order."""
    arrays = (
        product_or_arrays.arrays() if isinstance(product_or_arrays, Product) else product_or_arrays
    )
    table = VectorTable.from_arrays(arrays)
    meta = json.loads(np.asarray(arrays["meta"], dtype=np.uint8).tobytes().decode("utf-8"))
    out = []
    for k, m in enumerate(meta):
        out.append(
            CliopatriaRow(
                name=m["name"],
                type=m["type"],
                from_year=int(table["from_year"][k]),
                to_year=int(table["to_year"][k]),
                geometry=table.geometries[k],
                area_km2=float(table["area_km2"][k]),
                wikidata=m["wikidata"],
                wikipedia=m["wikipedia"],
                seshat_id=m["seshat_id"],
                components=tuple(m["components"]),
                member_of=tuple(m["member_of"]),
            )
        )
    return tuple(out)


class Cliopatria(SourceBase):
    """The Cliopatria polity borders (variable ``polities``)."""

    id = "cliopatria"
    title = "Cliopatria polity borders (Seshat)"
    licence = CLIOPATRIA_LICENCE
    variables = ("polities",)

    def __init__(self, version: str = CLIOPATRIA_VERSION) -> None:
        if version not in _PINNED:
            raise ValueError(f"unknown Cliopatria version {version!r}; pinned: {sorted(_PINNED)}")
        self.version = version

    def __repr__(self) -> str:
        return f"Cliopatria(version={self.version!r})"

    @property
    def filename(self) -> str:
        return f"cliopatria-{self.version}.geojson.zip"

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        commit, size, sha = _PINNED[self.version]
        return (RemoteFile(_URL.format(commit=commit), self.filename, size, sha),)

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
    ) -> Product:
        """The rows meeting ``bbox`` (and overlapping the years ``times``, if given), see
        the module docstring."""
        self.check_variable(variable)
        bbox = check_bbox(bbox)
        if times is not None and (len(times) != 2 or times[0] > times[1]):
            raise ValueError(f"times must be (first, last) years, got {times}")
        spec = self.spec(variable, bbox, times, {"clip": "bbox"})

        def compute() -> ExtractResult:
            (path,) = self.require(paths)
            meta_info, _fids, wkb, fields = pyogrio.raw.read(
                f"/vsizip/{path}/cliopatria.geojson", bbox=tuple(bbox)
            )
            if meta_info.get("crs") not in ("EPSG:4326", "OGC:CRS84"):
                raise ValueError(f"{path}: expected EPSG:4326, got {meta_info.get('crs')}")
            col = {str(n): f for n, f in zip(meta_info["fields"], fields, strict=True)}
            geoms = shapely.from_wkb(wkb)
            keep: list[int] = []
            for k in range(len(geoms)):
                if geoms[k] is None:
                    continue
                if times is not None and not (
                    int(col["FromYear"][k]) <= times[1] and int(col["ToYear"][k]) >= times[0]
                ):
                    continue
                keep.append(k)
            clipped = shapely.make_valid(shapely.clip_by_rect(geoms[keep], *bbox))
            rows = [
                (k, g)
                for k, g in zip(keep, clipped, strict=True)
                if g is not None and not g.is_empty and g.area > 0
            ]
            table = VectorTable(
                [g for _, g in rows],
                {
                    "from_year": np.array([int(col["FromYear"][k]) for k, _ in rows], np.int64),
                    "to_year": np.array([int(col["ToYear"][k]) for k, _ in rows], np.int64),
                    "area_km2": np.array([float(col["Area"][k]) for k, _ in rows], np.float64),
                    "relation": np.array(
                        [1.0 if col["Type"][k] == "RELATION" else 0.0 for k, _ in rows]
                    ),
                },
            )
            arrays: dict[str, NDArray[Any]] = table.to_arrays()
            meta = [
                {
                    "name": _text(col["Name"][k]),
                    "type": _text(col["Type"][k]),
                    "wikidata": _text(col["Wikidata"][k]),
                    "wikipedia": _text(col["Wikipedia"][k]),
                    "seshat_id": _text(col["SeshatID"][k]),
                    "components": _names(col["Components"][k]),
                    "member_of": _names(col["MemberOf"][k]),
                }
                for k, _ in rows
            ]
            blob = json.dumps(meta, ensure_ascii=False, sort_keys=True)
            arrays["meta"] = np.frombuffer(blob.encode("utf-8"), dtype=np.uint8).copy()
            prov = (
                f"Cliopatria {self.version}: {len(rows)} rows meeting {bbox}"
                + ("" if times is None else f", years {times[0]:g}-{times[1]:g}")
                + ", clipped to the bbox"
            )
            return ExtractResult(arrays, prov, (path,), {"count": len(rows)})

        return self.cached(paths, spec, compute)
