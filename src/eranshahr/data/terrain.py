"""Sub-node terrain statistics from ETOPO 60" (``subgrid_terrain``, G2).

``docs/global.md`` §3.2, §4.2: the production system decides qanats and stream
irrigation by the node's slope (``qanat_max_slope = 0.05``, ``stream_max_slope = 0.15``),
but on a 100 km mesh the node slope is smoothed flat and loses its meaning. This module
keeps the distribution of the terrain inside a node instead:

1. :func:`subgrid_terrain` reads the 60" ETOPO file (in strips of block rows, so the
   global file never sits in memory whole) and, per **block** of ``block x block`` cells
   (default 10: 10' blocks, ~18 km), records

   - ``flat[s]``: the fraction of the block's area whose slope is below
     ``SLOPE_THRESHOLDS[s]`` (0.05 and 0.15 m/m);
   - ``flat_land[s]``: the fraction whose slope is below it **and** which is land: at or
     above 0 m, or (with ``land``, a Natural Earth land extract) below 0 m but inside the
     land polygons, so depressions such as the Caspian lowland, the Dead Sea shore or the
     Qattara count as land while the Caspian itself (water in Natural Earth) does not.
     Without ``land`` the test is the elevation alone (the G2 behaviour and cache key);
   - ``above_sea``: the land fraction by the same test;
   - ``elevation[q]``: the elevation quantiles ``QUANTILES`` of the block's cells
     (unweighted: the cells of a 10' block have the same area to 0.3 %).

   The slope is the magnitude of the elevation gradient on the authalic sphere
   (``R_Q``): central differences between neighbouring 60" cells (one-sided at the
   window's edges; across the antimeridian for a global window; near the poles the
   east-west spacing shrinks and slopes there mean little). Fractions are area-weighted
   (true cell areas); nodata cells are left out. Cached as a product of the ``etopo``
   source (stem ``subgrid_terrain``), keyed by the 60" version, the bbox and the options.
2. :func:`subgrid_terrain_layers` brings the blocks onto a mesh with a
   :class:`~eranshahr.data.grid.GridProjector` built on the blocks' grid: the fractions
   as area-weighted means (exact: a mean of fractions is the fraction of the union), and
   the node's elevation quantiles as the weighted quantiles of the pooled block quantiles
   (each block's ``len(QUANTILES)`` values share its projection weight: an approximation
   of the node's distribution, good when blocks are much smaller than nodes).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import rasterio
from numpy.typing import NDArray

from eranshahr.data.cache import Product
from eranshahr.data.grid import GridProjector, GridSpec, cell_areas, check_bbox
from eranshahr.data.landmask import rasterize_land
from eranshahr.data.layers import HistoricalLayer
from eranshahr.data.paths import DataPaths
from eranshahr.data.sources import base
from eranshahr.data.sources.base import ExtractResult, load_vector
from eranshahr.data.sources.etopo import Etopo2022
from eranshahr.space.sphere import R_Q

__all__ = [
    "ABOVE_SEA",
    "QUANTILES",
    "SLOPE_THRESHOLDS",
    "WORLD_BBOX",
    "SubgridTerrain",
    "elevation_quantile_name",
    "land_slope_fraction_name",
    "load_subgrid_terrain",
    "slope_fraction_name",
    "subgrid_terrain",
    "subgrid_terrain_layers",
]

WORLD_BBOX: Final = (-180.0, -90.0, 180.0, 90.0)
SLOPE_THRESHOLDS: Final = (0.05, 0.15)
"""Slopes (m/m) whose area fractions are kept: ``qanat_max_slope`` and
``stream_max_slope`` of the production system."""
QUANTILES: Final = (0.1, 0.25, 0.5, 0.75, 0.9)
"""Elevation quantiles kept per block and per node."""
ABOVE_SEA: Final = "above_sea_fraction"


def slope_fraction_name(threshold: float) -> str:
    """``slope_fraction_below[<t>]``: fraction of the node's area with slope below t."""
    return f"slope_fraction_below[{threshold:g}]"


def land_slope_fraction_name(threshold: float) -> str:
    """``land_slope_fraction_below[<t>]``: fraction of the node's area at or above 0 m
    with slope below t."""
    return f"land_slope_fraction_below[{threshold:g}]"


def elevation_quantile_name(q: float) -> str:
    """``elevation_quantile[<q>]``: the node's elevation quantile q (metres)."""
    return f"elevation_quantile[{q:g}]"


@dataclass(frozen=True, eq=False)
class SubgridTerrain:
    """The block statistics of :func:`subgrid_terrain` (see the module docstring); every
    array has the blocks' grid's shape ``(ny, nx)`` last, rows northward."""

    grid: GridSpec
    thresholds: tuple[float, ...]
    quantiles: tuple[float, ...]
    flat: NDArray[np.float32]
    """``(len(thresholds), ny, nx)``."""
    flat_land: NDArray[np.float32]
    """``(len(thresholds), ny, nx)``."""
    above_sea: NDArray[np.float32]
    """``(ny, nx)``."""
    elevation: NDArray[np.float32]
    """``(len(quantiles), ny, nx)``, metres."""


def subgrid_terrain(
    paths: DataPaths,
    bbox: Sequence[float] = WORLD_BBOX,
    *,
    block: int = 10,
    source: Etopo2022 | None = None,
    land: Product | None = None,
) -> Product:
    """The cached block statistics over ``bbox`` (module docstring), computed from the
    60" ETOPO file (``FileNotFoundError`` naming it if absent and not cached). ``land``:
    a Natural Earth ``land`` extract covering ``bbox``; cells below 0 m inside it count as
    land (its key enters the cache key only when given)."""
    src = source or Etopo2022("60s")
    if not src.global_file:
        raise ValueError("subgrid_terrain reads the 60s ETOPO file (Etopo2022('60s'))")
    if block < 2:
        raise ValueError(f"block must be at least 2 cells, got {block}")
    bbox = check_bbox(bbox)
    options: dict[str, object] = {
        "block": block,
        "slopes": list(SLOPE_THRESHOLDS),
        "quantiles": list(QUANTILES),
    }
    if land is not None:
        options["land"] = land.key
    spec = src.spec("subgrid_terrain", bbox, None, options)

    def compute() -> ExtractResult:
        (path,) = src.required_files(paths, bbox=bbox)
        if not path.is_file():
            raise FileNotFoundError(
                f"{src.id}: missing {path.name}; download it with "
                f"get_source('etopo') as Etopo2022('60s').fetch(paths)"
            )
        geoms = None if land is None else list(load_vector(land).geometries)
        stats = _block_statistics(path, bbox, block, geoms)
        g = stats.grid
        arrays: dict[str, NDArray[Any]] = {
            "flat": stats.flat,
            "flat_land": stats.flat_land,
            "above_sea": stats.above_sea,
            "elevation": stats.elevation,
        }
        attrs: dict[str, object] = {
            "grid": {
                "west": g.west,
                "south": g.south,
                "dlon": g.dlon,
                "dlat": g.dlat,
                "nx": g.nx,
                "ny": g.ny,
            },
            "thresholds": list(SLOPE_THRESHOLDS),
            "quantiles": list(QUANTILES),
            "block": block,
        }
        prov = (
            f"subgrid terrain of ETOPO 2022 v1 60s surface over {bbox}: per {block}x{block} "
            f"block, area fractions with slope < {list(SLOPE_THRESHOLDS)} (all, and at or "
            f"above 0 m), fraction at or above 0 m, elevation quantiles {list(QUANTILES)}"
        )
        if land is not None:
            prov += f"; cells below 0 m inside the land of {land.provenance} count as land"
        return ExtractResult(arrays, prov, (path,), attrs)

    return src.cached(paths, spec, compute)


def load_subgrid_terrain(product: Product) -> SubgridTerrain:
    """The :class:`SubgridTerrain` stored in a :func:`subgrid_terrain` product."""
    a = product.arrays()
    g = product.attrs["grid"]
    grid = GridSpec(
        float(g["west"]),
        float(g["south"]),
        float(g["dlon"]),
        float(g["dlat"]),
        int(g["nx"]),
        int(g["ny"]),
    )
    return SubgridTerrain(
        grid,
        tuple(float(t) for t in product.attrs["thresholds"]),
        tuple(float(q) for q in product.attrs["quantiles"]),
        a["flat"],
        a["flat_land"],
        a["above_sea"],
        a["elevation"],
    )


def _block_statistics(
    path: Any, bbox: Sequence[float], block: int, land: Sequence[Any] | None = None
) -> SubgridTerrain:
    """Read the file in strips of block rows (plus one halo row on each side, from the
    grid) and reduce each strip to block statistics; ``land``: lon/lat polygons whose
    cells below 0 m count as land."""
    with rasterio.open(path) as ds:
        grid, north_up = base._grid_of(ds)
        full, pieces = grid.windows(bbox, align=block)
        nyb, nxb = full.ny // block, full.nx // block
        if nyb == 0 or nxb == 0:
            raise ValueError(f"window {full.ny}x{full.nx} is smaller than one {block}-block")
        periodic = math.isclose(full.nx * full.dlon, 360.0, abs_tol=1e-6 * full.dlon)
        n_s, n_q = len(SLOPE_THRESHOLDS), len(QUANTILES)
        flat = np.empty((n_s, nyb, nxb), dtype=np.float32)
        flat_land = np.empty((n_s, nyb, nxb), dtype=np.float32)
        above = np.empty((nyb, nxb), dtype=np.float32)
        elev = np.empty((n_q, nyb, nxb), dtype=np.float32)
        step = max(1, base.STRIP_CELLS // (full.nx * block))
        j0 = pieces[0][1]
        for b0 in range(0, nyb, step):
            b1 = min(nyb, b0 + step)
            r0, r1 = j0 + b0 * block, j0 + b1 * block
            h0, h1 = max(r0 - 1, 0), min(r1 + 1, grid.ny)
            z = base._read_rows(ds, grid, north_up, pieces, (h0, h1), 1).astype(np.float64)
            lat = grid.south + grid.dlat * (np.arange(h0, h1, dtype=np.float64) + 0.5)
            slope = _slope(z, lat, full, periodic)
            z, slope = z[r0 - h0 : r1 - h0], slope[r0 - h0 : r1 - h0]
            area = cell_areas(grid.south + r0 * grid.dlat, grid.dlat, r1 - r0, grid.dlon)
            inland = (
                None
                if land is None
                else rasterize_land(
                    land, full.west, grid.south + r0 * grid.dlat, grid.dlon, full.nx, r1 - r0
                )
            )
            out = _reduce(z, slope, area, block, inland)
            flat[:, b0:b1], flat_land[:, b0:b1], above[b0:b1], elev[:, b0:b1] = out
    blocks = GridSpec(full.west, full.south, full.dlon * block, full.dlat * block, nxb, nyb)
    return SubgridTerrain(blocks, SLOPE_THRESHOLDS, QUANTILES, flat, flat_land, above, elev)


def _slope(
    z: NDArray[np.float64], lat: NDArray[np.float64], grid: GridSpec, periodic: bool
) -> NDArray[np.float64]:
    """|grad z| (m/m) on the authalic sphere of rows ``z`` at latitudes ``lat``."""
    dy = R_Q * math.radians(grid.dlat)
    dx = R_Q * math.radians(grid.dlon) * np.cos(np.radians(lat))[:, None]
    gy = np.gradient(z, axis=0) / dy if len(z) > 1 else np.zeros_like(z)
    if periodic:
        gx = (np.roll(z, -1, axis=1) - np.roll(z, 1, axis=1)) / 2.0
    else:
        gx = np.gradient(z, axis=1) if z.shape[1] > 1 else np.zeros_like(z)
    out: NDArray[np.float64] = np.hypot(gx / dx, gy)
    return out


def _reduce(
    z: NDArray[np.float64],
    slope: NDArray[np.float64],
    area: NDArray[np.float64],
    f: int,
    inland: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    rows, cols = z.shape[0] // f, z.shape[1] // f
    z = z[: rows * f, : cols * f]
    slope = slope[: rows * f, : cols * f]
    valid = np.isfinite(z) & np.isfinite(slope)
    w = np.where(valid, area[: rows * f, None], 0.0)

    def total(x: NDArray[Any]) -> NDArray[np.float64]:
        s: NDArray[np.float64] = (w * x).reshape(rows, f, cols, f).sum(axis=(1, 3))
        return s

    wsum = total(np.ones_like(z))
    with np.errstate(invalid="ignore", divide="ignore"):
        land = valid & (z >= 0.0)
        if inland is not None:
            land |= valid & inland[: rows * f, : cols * f]
        flat = np.stack([total(valid & (slope < t)) / wsum for t in SLOPE_THRESHOLDS])
        flat_land = np.stack([total(land & (slope < t)) / wsum for t in SLOPE_THRESHOLDS])
        above = total(land) / wsum
    cells = z.reshape(rows, f, cols, f).transpose(0, 2, 1, 3).reshape(rows, cols, f * f)
    if np.isnan(cells).any():
        with warnings.catch_warnings():  # all-NaN blocks: NaN quantiles
            warnings.simplefilter("ignore", RuntimeWarning)
            q = np.nanquantile(cells, QUANTILES, axis=-1)
    else:
        q = np.quantile(cells, QUANTILES, axis=-1)
    return (
        flat.astype(np.float32),
        flat_land.astype(np.float32),
        above.astype(np.float32),
        q.astype(np.float32),
    )


def subgrid_terrain_layers(
    product: Product, projector: GridProjector
) -> tuple[HistoricalLayer, ...]:
    """The sub-node terrain layers on ``projector.mesh`` (static), with ``projector``
    built on the blocks' grid (``load_subgrid_terrain(product).grid``): per threshold
    :func:`slope_fraction_name` and :func:`land_slope_fraction_name`, :data:`ABOVE_SEA`
    (unit ``1``), and per quantile :func:`elevation_quantile_name` (metres)."""
    t = load_subgrid_terrain(product)
    if projector.grid != t.grid:
        raise ValueError(f"projector grid {projector.grid} differs from the blocks' {t.grid}")
    mesh = projector.mesh
    weighted = f"area-weighted mean {projector.method} projection"

    def layer(name: str, values: NDArray[np.float64], unit: str, how: str) -> HistoricalLayer:
        return HistoricalLayer(
            name,
            mesh,
            [0.0],
            values[None],
            source="etopo",
            detail=f"{product.provenance}; {how}",
            licences=(product.licence,),
            extrapolate="clamp",
            unit=unit,
        )

    out: list[HistoricalLayer] = []
    for s, thr in enumerate(t.thresholds):
        for name, values in (
            (slope_fraction_name(thr), t.flat[s]),
            (land_slope_fraction_name(thr), t.flat_land[s]),
        ):
            out.append(layer(name, projector.project(values, density=False).values, "1", weighted))
    above = projector.project(t.above_sea, density=False).values
    out.append(layer(ABOVE_SEA, above, "1", weighted))
    quantiles = _pooled_quantiles(t.elevation, projector, t.quantiles)
    for k, q in enumerate(t.quantiles):
        how = (
            f"weighted quantile {q:g} of the block quantiles under each node's hat function "
            f"({projector.method} weights)"
        )
        out.append(layer(elevation_quantile_name(q), quantiles[k], "m", how))
    return tuple(out)


def _pooled_quantiles(
    block_q: NDArray[np.float32], projector: GridProjector, levels: Sequence[float]
) -> NDArray[np.float64]:
    """``(len(levels), N)``: per node, the weighted quantiles (inverted CDF) of the block
    quantile values under its weights (each block's values share its weight)."""
    n_q = block_q.shape[0]
    w = projector.weights.tocoo()
    flat = block_q.reshape(n_q, -1)[:, projector.cells]  # (Q, used cells)
    node = np.repeat(w.row.astype(np.int64), n_q)
    value = flat[:, w.col].T.ravel().astype(np.float64)
    weight = np.repeat(w.data / n_q, n_q)
    keep = np.isfinite(value) & (weight > 0)
    node, value, weight = node[keep], value[keep], weight[keep]
    order = np.lexsort((value, node))
    node, value, weight = node[order], value[order], weight[order]
    n_nodes = projector.mesh.n_nodes
    totals = np.bincount(node, weights=weight, minlength=n_nodes)
    cum = np.cumsum(weight)
    start = np.concatenate([[0.0], np.cumsum(totals)])[node]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = (cum - start) / totals[node]
    key = node + np.minimum(frac, 1.0)
    out = np.full((len(levels), n_nodes), np.nan)
    has = totals > 0
    nodes = np.flatnonzero(has)
    for k, p in enumerate(levels):
        idx = np.searchsorted(key, nodes + p - 1e-12, side="left")
        out[k, nodes] = value[np.minimum(idx, len(value) - 1)]
    return out
