"""ETOPO 2022 v1 (NOAA NCEI): global relief, surface elevation.

Two resolutions (``Etopo2022(resolution=...)``):

- ``"15s"`` (default, the regional runs): tiles of 15° x 15° GeoTIFFs named by their
  north-west corner (``N45E030`` covers 30-45° E, 30-45° N); 288 tiles cover the globe.
- ``"60s"`` (G2, the global runs, ``docs/global.md`` §3.1): one global GeoTIFF
  ``ETOPO_2022_v1_60s_N90W180_surface.tif`` (466 MB), enough for a 100 km mesh and for
  the sub-node terrain statistics (:mod:`eranshahr.data.terrain`).

Values: float32 metres above mean sea level (EGM2008; negative at sea), nodata -99999,
horizontal CRS EPSG:9518 (WGS 84 + EGM2008 height, treated as EPSG:4326 horizontally).
Public domain (CC0 1.0).

``extract`` mosaics the tiles (or windows the global file) covering a bbox, which may
cross the antimeridian (east up to 360), and can block-average them (``aggregate=4`` of
15" gives 1' cells, enough for a 5-25 km mesh and 16 times lighter; the 60" file is read
in strips of block rows, so a global extract never holds the whole file).

Cache keys: the 60" source has its own ``version`` (``2022v1-60s-surface``), so its
products never share a key with the 15" ones, and the 15" keys are unchanged.

Where the 15" tiles are: ``raw/etopo/`` first (the tiles fetched one by one, a real
directory), then ``raw/etopo-15s-global/`` (:data:`ETOPO_GLOBAL_DIR`: the full set of 288
tiles, a link to the external drive, ``scripts/ocean6_etopo_global.py``). The place
does not enter the cache key (only the source, version, bbox and options do). A tile in
neither place is reported missing (with a hint if the drive is not mounted); ``fetch``
still downloads into ``raw/etopo/``.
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
from eranshahr.data.sources.base import (
    ExtractResult,
    SourceBase,
    raster_arrays,
    read_geotiff,
    read_geotiff_blocks,
)

__all__ = [
    "ETOPO_60S_FILE",
    "ETOPO_60S_URL",
    "ETOPO_GLOBAL_DIR",
    "ETOPO_LICENCE",
    "ETOPO_RESOLUTIONS",
    "ETOPO_URL",
    "Etopo2022",
    "tile_name",
    "tiles_for",
]

ETOPO_URL: Final = (
    "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/"
    "ETOPO_2022_v1_15s_{tile}_surface.tif"
)
ETOPO_60S_FILE: Final = "ETOPO_2022_v1_60s_N90W180_surface.tif"
ETOPO_60S_URL: Final = (
    "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/60s_surface_elev_gtif/"
    + ETOPO_60S_FILE
)
ETOPO_60S_SIZE: Final = 465_969_062
"""Bytes of the 60" file (``Content-Length`` on 2026-12-15)."""
ETOPO_RESOLUTIONS: Final = ("15s", "60s")
TILE_DEGREES: Final = 15
ETOPO_GLOBAL_DIR: Final = "etopo-15s-global"
"""Directory under ``raw/`` with the full set of 15" tiles (a link to the external
drive); searched after ``raw/etopo/``."""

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
    # a box across the antimeridian (east beyond 180) continues with the tiles from -180
    return tuple(
        tile_name((lon + 180) % 360 - 180, lat)
        for lat in sorted(norths, reverse=True)
        for lon in wests
    )


class Etopo2022(SourceBase):
    """ETOPO 2022 surface elevation (variable ``elevation``, metres) at ``resolution``
    ``"15s"`` (tiles, default) or ``"60s"`` (one global file)."""

    id = "etopo"
    licence = ETOPO_LICENCE
    variables = ("elevation",)

    def __init__(self, resolution: str = "15s") -> None:
        if resolution not in ETOPO_RESOLUTIONS:
            raise ValueError(f"resolution must be one of {ETOPO_RESOLUTIONS}, got {resolution!r}")
        self.resolution = resolution
        self.version = f"2022v1-{resolution}-surface"
        seconds = resolution[:-1]
        self.title = f"ETOPO 2022 v1 global relief, {seconds} arc-seconds, surface elevation"

    def __repr__(self) -> str:
        return f"Etopo2022(resolution={self.resolution!r})"

    @property
    def global_file(self) -> bool:
        """Whether this resolution is one global file (``"60s"``) rather than tiles."""
        return self.resolution == "60s"

    def filename(self, tile: str) -> str:
        if self.global_file:
            return ETOPO_60S_FILE
        return f"ETOPO_2022_v1_15s_{tile}_surface.tif"

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        """Every tile of the globe (288 files at 15"; :meth:`tile_files` gives a bbox's),
        or the one 60" file."""
        return self.tile_files((-180.0, -90.0, 180.0, 90.0))

    def tile_files(self, bbox: Sequence[float]) -> tuple[RemoteFile, ...]:
        if self.global_file:
            return (RemoteFile(ETOPO_60S_URL, ETOPO_60S_FILE, ETOPO_60S_SIZE),)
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
        return tuple(self.locate(paths, f.filename) for f in self.tile_files(bbox))

    def locate(self, paths: DataPaths, filename: str) -> Path:
        """Where a raw file is: ``raw/etopo/<filename>`` if present, else (15" tiles)
        ``raw/etopo-15s-global/<filename>`` if present there; otherwise the first path
        (where ``fetch`` puts it)."""
        own = paths.raw_dir(self.id, filename)
        if self.global_file or own.is_file():
            return own
        other = paths.raw / ETOPO_GLOBAL_DIR / filename
        return other if other.is_file() else own

    def fetch(
        self,
        paths: DataPaths,
        variable: str | None = None,
        times: Sequence[float] | None = None,
        *,
        bbox: Sequence[float] | None = None,
    ) -> tuple[Path, ...]:
        """Download the tiles covering ``bbox`` (required at 15": the globe is 288
        tiles), or the 60" global file."""
        from eranshahr.data.source import fetch_files

        if bbox is None and not self.global_file:
            raise ValueError(f"{self.id}: fetch needs bbox=...")
        if bbox is None:
            bbox = (-180.0, -90.0, 180.0, 90.0)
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
        """Mosaic of the tiles (or window of the 60" file) over ``bbox`` (static:
        ``times`` is ignored), block-averaged by ``aggregate``."""
        self.check_variable(variable)
        bbox = check_bbox(bbox)
        spec = self.spec(variable, bbox, None, {"aggregate": aggregate})

        def compute_global() -> ExtractResult:
            (path,) = self._present(paths, bbox)
            grid, values = read_geotiff_blocks(path, bbox, aggregate)
            arrays, attrs = raster_arrays(GeoRaster(grid, values, None, "m"))
            attrs["tiles"] = [path.name]
            prov = f"ETOPO 2022 v1 60s surface (global file), bbox {tuple(bbox)}, x{aggregate}"
            return ExtractResult(arrays, prov, (path,), attrs)

        if self.global_file:
            return self.cached(paths, spec, compute_global)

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
            link = paths.raw / ETOPO_GLOBAL_DIR
            hint = (
                f" ({link} points to {link.resolve()}, which is not there: is the external "
                "drive mounted?)"
                if link.is_symlink() and not link.exists()
                else ""
            )
            raise FileNotFoundError(
                f"{self.id}: missing tiles {[p.name for p in missing]}{hint}; download them "
                f"with get_source({self.id!r}).fetch(paths, bbox={tuple(bbox)})"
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
    gw, gs, ge, gn = grid.bounds
    # tiles west of the antimeridian sit at their longitude; past it (east > 180), the
    # tiles from -180 on are read in their own frame and placed 360 degrees east
    shifts = (0.0, 360.0) if ge > 180.0 else (0.0,)
    for path in files:
        for shift in shifts:
            lo, hi = max(gw - shift, -180.0), min(ge - shift, 180.0)
            if lo >= hi:
                continue
            try:
                g, values = read_geotiff(path, (lo, gs, hi, gn))
            except ValueError as exc:
                if "does not overlap" in str(exc):
                    continue
                raise
            if not (math.isclose(g.dlon, d_lon) and math.isclose(g.dlat, d_lat)):
                raise ValueError(f"{path}: resolution differs from {files[0]}")
            ci = round((g.west + shift - grid.west) / d_lon)
            cj = round((g.south - grid.south) / d_lat)
            a0, b0 = max(ci, 0), max(cj, 0)
            a1, b1 = min(ci + g.nx, nx), min(cj + g.ny, ny)
            if a0 < a1 and b0 < b1:
                block = values[b0 - cj : b1 - cj, a0 - ci : a1 - ci]
                target = out[b0:b1, a0:a1]
                np.copyto(target, block, where=np.isnan(target))
    return GeoRaster(grid, out, None, "m")
