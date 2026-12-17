"""Era sea domains from elevation and a sea level (``docs/ocean-currents.md`` §3 ②).

As in :mod:`eranshahr.data.water`: at sea level ``L`` the sea is the set of cells with
elevation ``z < L`` that are edge-connected (4 neighbours) to an open-ocean **seed**.
Other cells below ``L`` are **lakes** (not part of the first version's ocean, kept apart
so they are never mistaken for sea), the rest is land. The connectivity is decided on a
wide area first (:func:`sea_domain`) and only then cut to the computation domain
(:meth:`SeaDomain.cut`), so a cut never disconnects a strait from the open ocean. A grid
around the globe can be declared periodic in longitude (the antimeridian joins).

:func:`block_mean_sea` decides the same on block-averaged elevation, to show where coarse
means would close a strait that the original grid keeps open; the water grid of
:mod:`eranshahr.ocean.watergrid` avoids that by keeping the fine mask and its open widths.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
import scipy.ndimage as ndi
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from eranshahr.data.grid import GridSpec, block_mean

__all__ = ["SeaDomain", "Surface", "block_mean_sea", "sea_domain"]


class Surface(IntEnum):
    """Class of a cell at a sea level."""

    LAND = 0
    SEA = 1
    LAKE = 2
    """Below the sea level but not connected to the open-ocean seed."""


@dataclass(frozen=True, slots=True)
class SeaDomain:
    """The surface classes of a lon/lat grid at one sea level (rows northward)."""

    grid: GridSpec
    level: float
    seed: tuple[float, float]
    surface: NDArray[np.int8]
    periodic_x: bool = False

    @property
    def sea(self) -> NDArray[np.bool_]:
        out: NDArray[np.bool_] = self.surface == Surface.SEA
        return out

    def cut(self, bbox: Sequence[float]) -> SeaDomain:
        """The window of cells whose centres lie in ``bbox`` (connectivity already
        decided on this domain). The cut is not periodic."""
        w, s, e, n = (float(v) for v in bbox)
        g = self.grid
        lon = g.west + (np.arange(g.nx) + 0.5) * g.dlon
        lat = g.south + (np.arange(g.ny) + 0.5) * g.dlat
        ix = np.flatnonzero((lon > w) & (lon < e))
        iy = np.flatnonzero((lat > s) & (lat < n))
        if ix.size == 0 or iy.size == 0:
            raise ValueError(f"bbox {tuple(bbox)} holds no cell of the domain")
        sub = GridSpec(
            g.west + ix[0] * g.dlon, g.south + iy[0] * g.dlat, g.dlon, g.dlat, ix.size, iy.size
        )
        surf = self.surface[iy[0] : iy[-1] + 1, ix[0] : ix[-1] + 1].copy()
        return SeaDomain(sub, self.level, self.seed, surf, False)

    def counts(self) -> dict[str, int]:
        return {s.name.lower(): int((self.surface == s).sum()) for s in Surface}


def _seed_index(grid: GridSpec, seed: tuple[float, float]) -> tuple[int, int]:
    lon, lat = seed
    i = int(np.floor((lon - grid.west) / grid.dlon))
    j = int(np.floor((lat - grid.south) / grid.dlat))
    if not (0 <= i < grid.nx and 0 <= j < grid.ny):
        raise ValueError(f"seed {seed} outside the grid {grid.bounds}")
    return j, i


def _label(below: NDArray[np.bool_], periodic_x: bool) -> NDArray[np.int64]:
    """4-connected labels of ``below`` (0 = not below), joined across the west/east
    edge when ``periodic_x``."""
    lab, n = ndi.label(below)
    lab = lab.astype(np.int64)
    if periodic_x and n > 1:
        a, b = lab[:, -1], lab[:, 0]
        both = (a > 0) & (b > 0)
        if both.any():
            g = coo_matrix((np.ones(int(both.sum())), (a[both], b[both])), shape=(n + 1, n + 1))
            _k, merged = connected_components(g, directed=False)
            lab = np.where(lab > 0, merged[lab] + 1, 0).astype(np.int64)
    out: NDArray[np.int64] = lab
    return out


def sea_domain(
    grid: GridSpec,
    elevation: NDArray[Any],
    level: float,
    seed: tuple[float, float],
    *,
    periodic_x: bool = False,
) -> SeaDomain:
    """Land, sea and lakes of ``elevation`` (``(ny, nx)`` metres, rows northward; NaN is
    land) at sea level ``level`` (m), the sea being the cells below it connected to
    ``seed`` (lon, lat). ``ValueError`` if the seed is not below the level."""
    z = np.asarray(elevation, dtype=np.float64)
    if z.shape != (grid.ny, grid.nx):
        raise ValueError(f"elevation shape {z.shape} does not match the grid")
    below = np.isfinite(z) & (z < level)
    j, i = _seed_index(grid, seed)
    if not below[j, i]:
        raise ValueError(f"the seed {seed} is not below the sea level {level} m")
    lab = _label(below, periodic_x)
    surface = np.where(below, np.int8(Surface.LAKE), np.int8(Surface.LAND)).astype(np.int8)
    surface[lab == lab[j, i]] = Surface.SEA
    return SeaDomain(grid, float(level), seed, surface, periodic_x)


def block_mean_sea(
    grid: GridSpec,
    elevation: NDArray[Any],
    level: float,
    seed: tuple[float, float],
    factor: int,
) -> SeaDomain:
    """:func:`sea_domain` on the elevation block-averaged by ``factor`` (the grid's
    shape must be a multiple): what a coarse-mean terrain would call sea."""
    z = np.asarray(elevation, dtype=np.float64)
    if grid.ny % factor or grid.nx % factor:
        raise ValueError(f"factor {factor} must divide the grid shape {(grid.ny, grid.nx)}")
    zc = block_mean(z.astype(np.float32), factor).astype(np.float64)
    gc = GridSpec(
        grid.west,
        grid.south,
        grid.dlon * factor,
        grid.dlat * factor,
        grid.nx // factor,
        grid.ny // factor,
    )
    return sea_domain(gc, zc, level, seed)
