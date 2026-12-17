"""The correction system built tile by tile (a test of the method before any global
computation; ``docs/ocean-currents.md`` §5).

:func:`~eranshahr.ocean.watergrid.build_water_grid` keeps a fine-grid component map; at
15" the globe has 3.7e9 fine cells, too many to hold. Everything the correction matrix
needs is coarse: per component its computation cell and water area, per opening its two
components, axis, width and centre distance. All of it is local to a computation cell
and its neighbours, so it can be built tile by tile:

- a tile is a block of computation cells; its fine mask is read with a halo of one
  computation cell on every side (``read_mask(row0, row1, col0, col1)``, fine rows and
  columns, clipped to the grid) and passed to ``build_water_grid`` unchanged (the halo's
  outer edges are artificial ``open`` edges, which add nothing to the matrix);
- the tile keeps the components whose computation cell is its own, identified by
  (computation cell, rank inside the cell): inside one computation cell the ranks are by
  first fine cell in row-major order, the same locally as in the whole grid;
- an opening is kept by the tile that owns its minus (west/south) component, so each is
  kept once; its width sums the same fine faces in the same order as the whole-grid build;
- afterwards the global component numbers are the per-cell offsets (cumulative counts in
  computation-cell order) plus the rank, which is the whole-grid numbering.

The result reproduces the whole-grid matrix bit for bit (tested). Not done here: the era
sea domain (water connected to an open-ocean seed) is a global connectivity question and
needs its own tiled labelling (labels per tile, joined across tile edges by a union-find
on the edge labels); the coast terms of the right-hand side, the reference fill and the
fine-face flow for voyages need the fine data again, tile by tile.
"""

from __future__ import annotations

import resource
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from eranshahr.ocean.watergrid import Boundary, PlanarGeometry, SphericalGeometry, build_water_grid

__all__ = ["CoarseSystem", "build_coarse_system", "correction_matrix"]

type IntArray = NDArray[np.int64]
type FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CoarseSystem:
    """The coarse part of a water grid: ``n`` components with their computation cell and
    area, and the openings ``(i, j, axis, width, dist)`` sorted by ``(i, j, axis)``;
    ``stats`` holds per-tile timings and sizes."""

    n: int
    comp_cell: IntArray
    area: FloatArray
    op_i: IntArray
    op_j: IntArray
    op_axis: IntArray
    op_width: FloatArray
    op_dist: FloatArray
    stats: dict[str, Any] = field(default_factory=dict)


def correction_matrix(system: Any, ell: float) -> sp.csc_matrix:
    """The matrix of :class:`~eranshahr.ocean.correction.CorrectionOperator` for a
    :class:`CoarseSystem` (the same formula and assembly order)."""
    if isinstance(system, CoarseSystem):
        n, area = system.n, system.area
        i, j, width, dist = system.op_i, system.op_j, system.op_width, system.op_dist
    else:  # a WaterGrid
        n, area = system.n, system.area
        op = system.openings
        i, j, width, dist = op.i, op.j, op.width, op.dist
    k = ell**2 * width / dist
    diag = area + np.bincount(i, weights=k, minlength=n)
    diag += np.bincount(j, weights=k, minlength=n)
    rows = np.concatenate([np.arange(n), i, j])
    cols = np.concatenate([np.arange(n), j, i])
    vals = np.concatenate([diag, -k, -k])
    return sp.csc_matrix((vals, (rows, cols)), shape=(n, n))


def _sub_geometry(geometry: Any, row0: int, col0: int) -> Any:
    if isinstance(geometry, SphericalGeometry):
        return SphericalGeometry(
            geometry.west + col0 * geometry.dlon,
            geometry.south,
            geometry.dlon,
            geometry.dlat,
            geometry.radius,
            row0=geometry.row0 + row0,
        )
    if isinstance(geometry, PlanarGeometry):
        return PlanarGeometry(
            geometry.dx,
            geometry.dy,
            geometry.x0 + col0 * geometry.dx,
            geometry.y0 + row0 * geometry.dy,
        )
    raise TypeError(f"unsupported geometry {type(geometry).__name__}")


def build_coarse_system(
    read_mask: Callable[[int, int, int, int], NDArray[Any]],
    shape: tuple[int, int],
    geometry: Any,
    factor: int | tuple[int, int],
    tile: tuple[int, int],
) -> CoarseSystem:
    """The coarse system of the fine mask of ``shape`` (read by ``read_mask``) with
    computation cells of ``factor`` fine cells, built in tiles of ``tile`` computation
    cells (rows, cols). The grid's own edges are ``open``; periodic grids are not
    supported yet."""
    ky, kx = (factor, factor) if isinstance(factor, int) else factor
    ny, nx = shape
    if ny % ky or nx % kx:
        raise ValueError(f"factor {(ky, kx)} must divide the shape {shape}")
    nyc, nxc = ny // ky, nx // kx
    ty, tx = tile
    counts = np.zeros(nyc * nxc, dtype=np.int64)
    parts: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"tiles": 0, "max_tile_fine_cells": 0, "tile_seconds": []}
    t_all = time.perf_counter()
    for r0 in range(0, nyc, ty):
        for c0 in range(0, nxc, tx):
            t0 = time.perf_counter()
            r1, c1 = min(r0 + ty, nyc), min(c0 + tx, nxc)
            hr0, hc0 = max(r0 - 1, 0), max(c0 - 1, 0)
            hr1, hc1 = min(r1 + 1, nyc), min(c1 + 1, nxc)
            mask = np.asarray(read_mask(hr0 * ky, hr1 * ky, hc0 * kx, hc1 * kx), dtype=bool)
            stats["max_tile_fine_cells"] = max(stats["max_tile_fine_cells"], mask.size)
            g = build_water_grid(
                mask,
                _sub_geometry(geometry, hr0 * ky, hc0 * kx),
                factor=(ky, kx),
                boundary=Boundary(),
            )
            # local computation cell -> global one
            lnxc = hc1 - hc0
            lr, lc = np.divmod(g.comp_cell, lnxc)
            grow, gcol = lr + hr0, lc + hc0
            gcell = grow * nxc + gcol
            own = (grow >= r0) & (grow < r1) & (gcol >= c0) & (gcol < c1)
            # rank of each component inside its computation cell (components are sorted
            # by cell, then by first fine cell)
            start = np.searchsorted(g.comp_cell, g.comp_cell, side="left")
            rank = np.arange(g.n) - start
            np.add.at(counts, gcell[own], 1)
            op = g.openings
            keep = own[op.i]
            parts.append(
                {
                    "cell": gcell,
                    "rank": rank,
                    "own": own,
                    "area": g.area[own],
                    "own_cell": gcell[own],
                    "own_rank": rank[own],
                    "op_i": op.i[keep],
                    "op_j": op.j[keep],
                    "op_axis": op.axis[keep],
                    "op_width": op.width[keep],
                    "op_dist": op.dist[keep],
                }
            )
            stats["tiles"] += 1
            stats["tile_seconds"].append(time.perf_counter() - t0)
    offset = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n = int(counts.sum())
    comp_cell = np.zeros(n, dtype=np.int64)
    area = np.zeros(n)
    oi, oj, oa, ow, od = [], [], [], [], []
    for p in parts:
        gid = offset[p["cell"]] + p["rank"]  # global number of every local component
        own_id = offset[p["own_cell"]] + p["own_rank"]
        comp_cell[own_id] = p["own_cell"]
        area[own_id] = p["area"]
        oi.append(gid[p["op_i"]])
        oj.append(gid[p["op_j"]])
        oa.append(p["op_axis"])
        ow.append(p["op_width"])
        od.append(p["op_dist"])
    op_i = np.concatenate(oi) if oi else np.zeros(0, np.int64)
    op_j = np.concatenate(oj) if oj else np.zeros(0, np.int64)
    op_a = np.concatenate(oa) if oa else np.zeros(0, np.int64)
    order = np.lexsort((op_a, op_j, op_i))
    stats["seconds"] = time.perf_counter() - t_all
    stats["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    return CoarseSystem(
        n=n,
        comp_cell=comp_cell,
        area=area,
        op_i=op_i[order],
        op_j=op_j[order],
        op_axis=op_a[order],
        op_width=np.concatenate(ow)[order] if ow else np.zeros(0),
        op_dist=np.concatenate(od)[order] if od else np.zeros(0),
        stats=stats,
    )
