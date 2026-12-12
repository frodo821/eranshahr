"""Natural Earth 1:10m physical vectors: coastline (lines) and land (polygons).

Public domain. Version 5.1.1 (as shipped in the downloaded zips' ``VERSION.txt``). The
coastline gives the constraint curves embedded in the mesh; the land polygons give the
``land_fraction`` field (:mod:`eranshahr.data.coast`). Natural Earth's land excludes the
Caspian Sea, so it counts as water.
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
from eranshahr.data.vector import VectorTable, read_vector

__all__ = ["NATURAL_EARTH_LICENCE", "NATURAL_EARTH_URL", "NaturalEarth"]

NATURAL_EARTH_URL: Final = "https://naciscdn.org/naturalearth/10m/physical/ne_10m_{layer}.zip"

NATURAL_EARTH_LICENCE: Final = Licence(
    spdx="LicenseRef-PublicDomain-NaturalEarth",
    attribution="Made with Natural Earth. Free vector and raster map data @ naturalearthdata.com",
    citation="Natural Earth (2022): 1:10m Physical Vectors, version 5.1.1. naturalearthdata.com",
    redistribution=Redistribution.FREE,
    url="https://www.naturalearthdata.com/about/terms-of-use/",
)


class NaturalEarth(SourceBase):
    """Natural Earth 10m ``coastline`` and ``land``."""

    id = "naturalearth"
    version = "5.1.1"
    title = "Natural Earth 1:10m coastline and land"
    licence = NATURAL_EARTH_LICENCE
    variables = ("coastline", "land")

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
        """Geometries of ``variable`` clipped to ``bbox`` (lon/lat): coastline lines or
        land polygons, file order, parts made valid. Static."""
        self.check_variable(variable)
        bbox = check_bbox(bbox)
        spec = self.spec(variable, bbox, None)

        def compute() -> ExtractResult:
            (zip_path,) = self.require(paths, variable)
            table = read_vector(
                f"/vsizip/{zip_path.resolve()}/ne_10m_{variable}.shp", bbox=bbox, columns=()
            )
            box = shapely.box(*bbox)
            geoms = shapely.intersection(shapely.make_valid(table.geometries), box)
            geoms = geoms[~shapely.is_empty(geoms)]
            clipped = VectorTable(geoms, {})
            prov = f"Natural Earth {self.version} 10m {variable}, clipped to {bbox}"
            return ExtractResult(clipped.to_arrays(), prov, (zip_path,), {"count": len(clipped)})

        return self.cached(paths, spec, compute)
