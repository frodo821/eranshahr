"""ETOPO 2022 v1 (NOAA NCEI): global relief, 15" surface elevation tiles.

Tiles are 15° x 15° GeoTIFFs named by their north-west corner (``N45E030`` covers
30-45° E, 30-45° N): float32 metres above mean sea level (EGM2008; negative at sea),
nodata -99999, horizontal CRS EPSG:9518 (WGS 84 + EGM2008 height, treated as EPSG:4326
horizontally). Public domain (CC0 1.0).

``extract`` mosaics the tiles covering a bbox and can block-average them (``aggregate=4``
gives 1' cells, enough for a 5-25 km mesh and 16 times lighter).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import rasterio

from eranshahr.data.cache import Product
from eranshahr.data.grid import GeoRaster, GridSpec, check_bbox
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import RemoteFile
from eranshahr.data.sources.base import ExtractResult, SourceBase, raster_arrays, read_geotiff

__all__ = ["ETOPO_LICENCE", "ETOPO_URL", "Etopo2022", "tile_name", "tiles_for"]

ETOPO_URL: Final = (
    "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/"
    "ETOPO_2022_v1_15s_{tile}_surface.tif"
)
TILE_DEGREES: Final = 15

ETOPO_LICENCE: Final = Licence(
    spdx="CC0-1.0",
    attribution="ETOPO 2022 15 Arc-Second Global Relief Model, NOAA NCEI",
    citation=(
        "NOAA National Centers for Environmental Information (2022): ETOPO 2022 15 "
        "Arc-Second Global Relief Model. doi:10.25921/fd45-gt74"
    ),
    redistribution=Redistribution.FREE,
    url="https://www.ncei.noaa.gov/products/etopo-global-relief-model",
)


def tile_name(lon_west: int, lat_north: int) -> str:
    """``N45E030`` style name of the tile with that north-west corner."""
    ns = "N" if lat_north >= 0 else "S"
    ew = "E" if lon_west >= 0 else "W"
    return f"{ns}{abs(lat_north):02d}{ew}{abs(lon_west):03d}"


def tiles_for(bbox: Sequence[float]) -> tuple[str, ...]:
    """Names of the tiles overlapping ``bbox`` (with positive area), north to south then
    west to east."""
    w, s, e, n = check_bbox(bbox)
    d = TILE_DEGREES
    norths = range(d * math.floor(s / d) + d, d * math.ceil(n / d) + 1, d)
    wests = range(d * math.floor(w / d), d * math.ceil(e / d), d)
    return tuple(tile_name(lon, lat) for lat in sorted(norths, reverse=True) for lon in wests)


class Etopo2022(SourceBase):
    """ETOPO 2022 15" surface elevation (variable ``elevation``, metres)."""

    id = "etopo"
    version = "2022v1-15s-surface"
    title = "ETOPO 2022 v1 global relief, 15 arc-seconds, surface elevation"
    licence = ETOPO_LICENCE
    variables = ("elevation",)

    def filename(self, tile: str) -> str:
        return f"ETOPO_2022_v1_15s_{tile}_surface.tif"

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        """Every tile of the globe (288 files); :meth:`tile_files` gives a bbox's."""
        return self.tile_files((-180.0, -90.0, 180.0, 90.0))

    def tile_files(self, bbox: Sequence[float]) -> tuple[RemoteFile, ...]:
        return tuple(
            RemoteFile(ETOPO_URL.format(tile=t), self.filename(t)) for t in tiles_for(bbox)
        )

    def required_files(
        self,
        paths: DataPaths,
        variable: str | None = None,
        times: Sequence[float] | None = None,
        *,
        bbox: Sequence[float] | None = None,
    ) -> tuple[Path, ...]:
        if bbox is None:
            raise ValueError(f"{self.id}: required files depend on the bbox")
        return tuple(paths.raw_dir(self.id, f.filename) for f in self.tile_files(bbox))

    def fetch(
        self,
        paths: DataPaths,
        variable: str | None = None,
        times: Sequence[float] | None = None,
        *,
        bbox: Sequence[float] | None = None,
    ) -> tuple[Path, ...]:
        """Download the tiles covering ``bbox`` (required: the globe is 288 tiles)."""
        from eranshahr.data.source import fetch_files

        if bbox is None:
            raise ValueError(f"{self.id}: fetch needs bbox=...")
        return fetch_files(self.id, self.tile_files(bbox), paths)

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
        *,
        aggregate: int = 1,
    ) -> Product:
        """Mosaic of the tiles over ``bbox`` (static: ``times`` is ignored), block-averaged
        by ``aggregate``."""
        self.check_variable(variable)
        bbox = check_bbox(bbox)
        spec = self.spec(variable, bbox, None, {"aggregate": aggregate})

        def compute() -> ExtractResult:
            files = self._present(paths, bbox)
            raster = _mosaic(files, bbox, aggregate).aggregate(aggregate)
            arrays, attrs = raster_arrays(raster)
            attrs["tiles"] = [p.name for p in files]
            prov = f"ETOPO 2022 v1 15s surface, tiles {[p.stem for p in files]}, x{aggregate}"
            return ExtractResult(arrays, prov, files, attrs)

        return self.cached(paths, spec, compute)

    def _present(self, paths: DataPaths, bbox: Sequence[float]) -> tuple[Path, ...]:
        files = self.required_files(paths, bbox=bbox)
        missing = [p for p in files if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"{self.id}: missing tiles {[p.name for p in missing]}; download them with "
                f"get_source({self.id!r}).fetch(paths, bbox={tuple(bbox)})"
            )
        return files


def _mosaic(files: Sequence[Path], bbox: Sequence[float], align: int) -> GeoRaster:
    """The tiles' windows over ``bbox`` placed on one grid (NaN where no tile)."""
    w, s, e, n = check_bbox(bbox)
    with rasterio.open(files[0]) as ds:
        t = ds.transform
        d_lon, d_lat = t.a, -t.e
        lon0, lat0 = t.c, t.f
    # the target grid on the tiles' lattice, covering bbox
    i0 = math.floor(round((w - lon0) / d_lon, 9))
    i1 = math.ceil(round((e - lon0) / d_lon, 9))
    j0 = math.floor(round((s - lat0) / d_lat, 9))
    j1 = math.ceil(round((n - lat0) / d_lat, 9))
    nx, ny = i1 - i0, j1 - j0
    nx += (-nx) % align
    ny += (-ny) % align
    grid = GridSpec(lon0 + i0 * d_lon, lat0 + j0 * d_lat, d_lon, d_lat, nx, ny)
    out = np.full((ny, nx), np.nan, dtype=np.float32)
    for path in files:
        try:
            g, values = read_geotiff(path, grid.bounds)
        except ValueError as exc:
            if "does not overlap" in str(exc):
                continue
            raise
        if not (math.isclose(g.dlon, d_lon) and math.isclose(g.dlat, d_lat)):
            raise ValueError(f"{path}: resolution differs from {files[0]}")
        ci = round((g.west - grid.west) / d_lon)
        cj = round((g.south - grid.south) / d_lat)
        a0, b0 = max(ci, 0), max(cj, 0)
        a1, b1 = min(ci + g.nx, nx), min(cj + g.ny, ny)
        if a0 < a1 and b0 < b1:
            block = values[b0 - cj : b1 - cj, a0 - ci : a1 - ci]
            target = out[b0:b1, a0:a1]
            np.copyto(target, block, where=np.isnan(target))
    return GeoRaster(grid, out, None, "m")
