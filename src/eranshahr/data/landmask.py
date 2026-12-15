"""Land masks rasterised from longitude/latitude polygons (G3).

- :func:`rasterize_land`: the cells of a lon/lat window whose centre lies in the land
  polygons (``rasterio.features.rasterize``), for a window that may run past 180° east
  (the polygons are drawn again shifted by +360°).
- :func:`land_fraction_raster`: the land fraction of the Natural Earth 10m land on a
  coarse grid, from a fine mask (default: 1' cells, 5 x 5 per 5' cell, area-weighted),
  cached as a product of the ``naturalearth`` source (stem ``land_fraction``). The global
  mesh's ``land_fraction`` layer projects it (``docs/global.md`` §6 G3).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely
import shapely.affinity
from numpy.typing import NDArray
from rasterio.features import rasterize
from rasterio.transform import from_origin

from eranshahr.data.cache import Product
from eranshahr.data.grid import GeoRaster, GridSpec, cell_areas, check_bbox
from eranshahr.data.paths import DataPaths
from eranshahr.data.sources.base import ExtractResult, load_vector, raster_arrays
from eranshahr.data.sources.naturalearth import NaturalEarth

__all__ = ["land_fraction_raster", "rasterize_land"]


def rasterize_land(
    geometries: Sequence[Any], west: float, south: float, res: float, nx: int, ny: int
) -> NDArray[np.bool_]:
    """``(ny, nx)`` rows **northward**: True where the cell's centre is in
    ``geometries`` (lon/lat). The window starts at ``west`` (cells of ``res`` degrees) and
    may extend past 180° (polygons east of the antimeridian are drawn again at +360°)."""
    east, north = west + nx * res, south + ny * res
    shapes: list[Any] = []
    for shift in (0.0, 360.0, -360.0):
        x0, x1 = west - shift, east - shift
        if x1 <= -180.0 or x0 >= 180.0:
            continue
        for g in geometries:
            c = shapely.clip_by_rect(g, x0, south, x1, north)
            if not c.is_empty:
                shapes.append(c if shift == 0.0 else shapely.affinity.translate(c, xoff=shift))
    if not shapes:
        return np.zeros((ny, nx), dtype=bool)
    mask = rasterize(
        ((s, 1) for s in shapes),
        out_shape=(ny, nx),
        transform=from_origin(west, north, res, res),
        fill=0,
        dtype="uint8",
    )
    out: NDArray[np.bool_] = mask[::-1].astype(bool)
    return out


def land_fraction_raster(
    paths: DataPaths,
    bbox: Sequence[float] = (-180.0, -90.0, 180.0, 90.0),
    *,
    res_arcmin: float = 1.0,
    block: int = 5,
    source: NaturalEarth | None = None,
) -> Product:
    """The cached land fraction (unit ``1``) of the Natural Earth land over ``bbox`` on
    cells of ``block * res_arcmin`` minutes (module docstring). The bbox is snapped
    outward to whole coarse cells from -180°/-90°."""
    ne = source or NaturalEarth()
    bbox = check_bbox(bbox)
    land_p = ne.extract(paths, "land", bbox)
    res = res_arcmin / 60.0
    coarse = res * block
    west = -180.0 + coarse * np.floor((bbox[0] + 180.0) / coarse + 1e-9)
    south = -90.0 + coarse * np.floor((bbox[1] + 90.0) / coarse + 1e-9)
    nxc = int(np.ceil((bbox[2] - west) / coarse - 1e-9))
    nyc = int(np.ceil((bbox[3] - south) / coarse - 1e-9))
    options = {"land": land_p.key, "res_arcmin": float(res_arcmin), "block": int(block)}
    spec = ne.spec("land_fraction", bbox, None, options)

    def compute() -> ExtractResult:
        geoms = list(load_vector(land_p).geometries)
        out = np.empty((nyc, nxc), dtype=np.float32)
        strip = max(1, 600 // block)  # coarse rows per strip (10 degrees at 1')
        for r0 in range(0, nyc, strip):
            r1 = min(nyc, r0 + strip)
            s0 = south + r0 * coarse
            mask = rasterize_land(geoms, west, s0, res, nxc * block, (r1 - r0) * block)
            area = cell_areas(s0, res, (r1 - r0) * block, res)[:, None]
            w = np.broadcast_to(area, mask.shape)
            num = (mask * w).reshape(r1 - r0, block, nxc, block).sum(axis=(1, 3))
            den = w.reshape(r1 - r0, block, nxc, block).sum(axis=(1, 3))
            out[r0:r1] = (num / den).astype(np.float32)
        grid = GridSpec(float(west), float(south), coarse, coarse, nxc, nyc)
        arrays, attrs = raster_arrays(GeoRaster(grid, out, None, "1"))
        prov = (
            f"land fraction of {land_p.provenance} on {coarse * 60:g}' cells "
            f"({block}x{block} cells of {res_arcmin:g}', cell centres in the land)"
        )
        return ExtractResult(arrays, prov, (), attrs)

    return ne.cached(paths, spec, compute)
