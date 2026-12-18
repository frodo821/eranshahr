"""The coastal fishing belt of each sea level (P7-2, ``docs/p7-land.md`` §3;
``docs/p7-design.md`` §5.1).

G4's ``fish_shelf_area`` (:mod:`eranshahr.data.world_water`) is the water within the
fishing range (15 km) of the modern coast, landed at the nearest node at least half
land. P7 needs it at every sea level: here, from the fine masks of the sea-level tables
(ETOPO 60", :func:`~eranshahr.sealevel.tables.sea_masks`), the **belt** of a level is
the sea (ocean and detached sea) whose cell centre lies within ``fish_range`` of a land
cell centre (land: neither ocean nor detached sea, so the shores of inland basins do not
count), measured by the exact Euclidean distance transform in strips of rows with the
local metric (``dy`` the cell height, ``dx = dy cos(lat)`` at the strip's middle; the
strips overlap by the range and wrap in longitude). Each belt cell's area (m², cosine of
its latitude) goes to the block it lies in (``block`` x ``block`` cells), and each
block's belt to the nearest node whose land fraction at that level is at least
``landing`` (0.5, as G4). Lake shores are not included (G4 adds them from Natural Earth's
modern lakes; the tables have no lakes): a recorded difference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from eranshahr.sealevel.tables import BedGrid

__all__ = ["FishingParams", "belt_cells", "land_belt"]


@dataclass(frozen=True)
class FishingParams:
    fish_range: float = 15_000.0
    """The fishing range off the coast (m; G4's ``WaterParams.fish_range``)."""
    landing: float = 0.5
    """A node takes belt only if its land fraction is at least this (G4's rule)."""
    strip: int = 60
    """Rows per distance-transform strip."""


def belt_cells(
    grid: BedGrid,
    water: NDArray[np.bool_],
    params: FishingParams,
    radius: float = 6_371_008.8,
) -> NDArray[np.bool_]:
    """The belt (module docstring): water cells within ``fish_range`` of land."""
    ny, nx = grid.shape
    dy = math.radians(grid.d) * radius
    halo = math.ceil(params.fish_range / dy) + 1
    lat = grid.row_lat()
    out = np.zeros((ny, nx), dtype=bool)
    for r0 in range(0, ny, params.strip):
        r1 = min(ny, r0 + params.strip)
        a0, a1 = max(0, r0 - halo), min(ny, r1 + halo)
        w = water[a0:a1]
        if w.all() or not w.any():
            continue  # all water (no land within the strip and halo) or all land
        coslat = max(1e-3, float(np.cos(np.radians(lat[r0:r1])).min()))
        dx = dy * coslat
        pad = min(nx, math.ceil(params.fish_range / dx) + 1) if grid.periodic else 0
        if pad:
            w = np.concatenate([w[:, nx - pad :], w, w[:, :pad]], axis=1)
        mid = 0.5 * (lat[r0] + lat[r1 - 1])
        dist = ndi.distance_transform_edt(w, sampling=(dy, dy * math.cos(math.radians(mid))))
        near = (dist <= params.fish_range) & w
        out[r0:r1] = near[r0 - a0 : r1 - a0, pad : pad + nx]
    return out


def land_belt(
    grid: BedGrid,
    belt: NDArray[np.bool_],
    block: int,
    nodes_unit: NDArray[np.float64],
    land_fraction: NDArray[np.float64],
    params: FishingParams,
    radius: float = 6_371_008.8,
) -> NDArray[np.float64]:
    """Per node, the belt area (m²) landed there (module docstring)."""
    ny, nx = grid.shape
    if ny % block or nx % block:
        raise ValueError("the grid must be whole blocks")
    dy = math.radians(grid.d) * radius
    w = np.cos(np.radians(grid.row_lat())) * dy * dy
    area = (belt * w[:, None]).reshape(ny // block, block, nx // block, block).sum(axis=(1, 3))
    n = len(land_fraction)
    out = np.zeros(n)
    landing = np.flatnonzero(np.asarray(land_fraction) >= params.landing)
    br, bc = np.nonzero(area > 0)
    if len(landing) == 0 or len(br) == 0:
        return out
    db = grid.d * block
    lat = np.radians(grid.south + (br + 0.5) * db)
    lon = np.radians(grid.west + (bc + 0.5) * db)
    pts = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
    _d, k = cKDTree(np.asarray(nodes_unit)[landing]).query(pts)
    np.add.at(out, landing[k], area[br, bc])
    return out
