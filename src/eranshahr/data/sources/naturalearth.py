"""Natural Earth 1:10m physical vectors: coastline (lines), land and lakes (polygons).

Public domain. Version 5.1.1 (as shipped in the downloaded zips' ``VERSION.txt``). The
coastline gives the constraint curves embedded in the mesh; the land polygons give the
``land_fraction`` field (:mod:`eranshahr.data.coast`). Natural Earth's land excludes the
Caspian Sea, so it counts as water.

``lakes`` (G2, ``docs/global.md`` §2.9): the lake polygons (``ne_10m_lakes``) **without
the reservoirs** (``featurecla = 'Reservoir'``: modern dams, absent in antiquity), with
the numeric column ``scalerank``. The modern shorelines; historical levels (the Aral
Sea, Lake Chad) are scenario overrides. Natural Earth's terms note that some European
river and lake data came from the JRC under a narrower grant (to make a world base
map); see ``docs/requirements.md`` §6.

A ``bbox`` may cross the antimeridian (east up to 360): the parts east of 180 are read
from -180 on and shifted by +360 degrees.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import shapely

from eranshahr.data.cache import Product
from eranshahr.data.grid import check_bbox
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import RemoteFile
from eranshahr.data.sources.base import ExtractResult, SourceBase
from eranshahr.data.vector import VectorTable, read_vector_wrapped

__all__ = ["NATURAL_EARTH_LICENCE", "NATURAL_EARTH_URL", "NaturalEarth"]

NATURAL_EARTH_URL: Final = "https://naciscdn.org/naturalearth/10m/physical/ne_10m_{layer}.zip"

NATURAL_EARTH_LICENCE: Final = Licence(
    spdx="LicenseRef-PublicDomain-NaturalEarth",
    attribution="Made with Natural Earth. Free vector and raster map data @ naturalearthdata.com",
    citation="Natural Earth (2022): 1:10m Physical Vectors, version 5.1.1. naturalearthdata.com",
    redistribution=Redistribution.FREE,
    url="https://www.naturalearthdata.com/about/terms-of-use/",
)

_WHERE: Final = {"lakes": "featurecla <> 'Reservoir'"}
_COLUMNS: Final = {"lakes": ("scalerank",)}


class NaturalEarth(SourceBase):
    """Natural Earth 10m ``coastline``, ``land`` and ``lakes``."""

    id = "naturalearth"
    version = "5.1.1"
    title = "Natural Earth 1:10m coastline, land and lakes"
    licence = NATURAL_EARTH_LICENCE
    variables = ("coastline", "land", "lakes")

    def filename(self, layer: str) -> str:
        return f"ne_10m_{layer}.zip"

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        layers = self.variables if variable is None else (self.check_variable(variable),)
        return tuple(
            RemoteFile(NATURAL_EARTH_URL.format(layer=v), self.filename(v)) for v in layers
        )

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
    ) -> Product:
        """Geometries of ``variable`` clipped to ``bbox`` (lon/lat): coastline lines,
        land or lake polygons (lakes: no reservoirs, column ``scalerank``), file order,
        parts made valid. Static."""
        self.check_variable(variable)
        bbox = check_bbox(bbox)
        spec = self.spec(variable, bbox, None)

        def compute() -> ExtractResult:
            (zip_path,) = self.require(paths, variable)
            table = read_vector_wrapped(
                f"/vsizip/{zip_path.resolve()}/ne_10m_{variable}.shp",
                bbox=bbox,
                where=_WHERE.get(variable),
                columns=_COLUMNS.get(variable, ()),
                where_columns=("featurecla",) if variable in _WHERE else (),
            )
            box = shapely.box(*bbox)
            geoms = shapely.intersection(shapely.make_valid(table.geometries), box)
            keep = ~shapely.is_empty(geoms)
            clipped = VectorTable(geoms[keep], {n: c[keep] for n, c in table.columns.items()})
            prov = f"Natural Earth {self.version} 10m {variable}, clipped to {bbox}"
            if variable in _WHERE:
                prov += f" (where {_WHERE[variable]})"
            return ExtractResult(clipped.to_arrays(), prov, (zip_path,), {"count": len(clipped)})

        return self.cached(paths, spec, compute)
