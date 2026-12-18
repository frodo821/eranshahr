"""Per-sea-level land and water tables on a mesh (S0, ``docs/sea-level.md`` §3).

For each 1 m sea level ``L`` of :data:`TABLE_LEVELS` (-140 .. +10 m), from a bed raster
(ETOPO 2022 60": land topography and bathymetry, rows northward):

- **ocean**: the cells with ``bed < L`` 4-connected to the open-ocean seed (central
  Pacific), the raster periodic in longitude (labels joined across the antimeridian);
- **detached sea**: cells with ``bed < L`` not connected to the ocean at ``L`` but sea
  at 0 m (a sea cut off by a falling level: the Red Sea below its sill). The sea at 0 m
  is the ocean plus the seas of :data:`MARGINAL_SEAS`, joined to the ocean today through
  straits narrower than the 60" grid (the Bosporus, 0.7-3.5 km, is land on ETOPO 60":
  the Black Sea is "detached" at every level of the table; whether it is joined is the
  strait table's question, :mod:`eranshahr.sealevel.straits`). Recorded apart; by default
  it is water (a lake at the same level, 【仮置】);
- **inland basin**: the other cells with ``bed < L`` (dry depressions and endorheic
  lakes: the Caspian, the Dead Sea, Qattara). Recorded apart; they are **land** in this
  table (lakes come from :mod:`eranshahr.data.water`'s level layers, not from the sea);
- **land**: the rest, and the **land components**: land cells (not ocean, not detached)
  8-connected (the dual of the sea's 4-connectivity; periodic in longitude).

On the mesh, each fine cell belongs to the node nearest to the centre of its
``block`` x ``block`` block (5' blocks of 60" cells; the nodes are ~100 km apart), and is
weighted by its area (cosine of its latitude). Per node and level: the ocean, detached
and inland **shares** of its area, the mean ocean **depth** (``L - bed`` over the ocean
part, 0 where none) and its **land component**: the node's dominant fine land component
(the one with most land area in the node), so two nodes are in one component when their
dominant land is one connected land. A node astride a strait narrower than the mesh
belongs to the side with more land in it and does not join the two coasts. A component
is named by its smallest node index; ``-1``: no land in the node.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from eranshahr.data.cache import read_arrays, write_arrays

__all__ = [
    "MARGINAL_SEAS",
    "OCEAN_SEED",
    "TABLE_LEVELS",
    "TABLE_VERSION",
    "BedGrid",
    "NodeMap",
    "SeaLevelTable",
    "build_table",
    "land_labels",
    "sea_masks",
]

TABLE_LEVELS: Final = tuple(range(-140, 11))
"""Sea levels of the tables (m)."""
TABLE_VERSION: Final = 1
"""Version of the algorithm (in the cache key)."""
OCEAN_SEED: Final = (-150.0, 0.0)
"""The open-ocean seed (lon, lat), as ``ocean-4``'s global fields."""
MARGINAL_SEAS: Final = {
    "Black Sea": (34.0, 43.0),
    "Lake Maracaibo": (-71.6, 9.8),
}
"""Seas joined to the ocean at 0 m by straits that ETOPO 60" closes (the Bosporus; the
Tablazo strait of Lake Maracaibo): seeds (lon, lat) of the sea at 0 m (S0 tables)."""

type Progress = Callable[[str], None]
_EIGHT: Final = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True, eq=False)
class BedGrid:
    """A bed raster (m, rows northward) on a regular lon/lat grid of cell size ``d``
    degrees from (``west``, ``south``); ``periodic``: the columns wrap around the globe."""

    bed: NDArray[np.float32]
    west: float
    south: float
    d: float
    periodic: bool = True

    @property
    def shape(self) -> tuple[int, int]:
        ny, nx = self.bed.shape
        return int(ny), int(nx)

    def rc(self, lon: float, lat: float) -> tuple[int, int]:
        """Row and column of the cell containing (lon, lat)."""
        ny, nx = self.shape
        r = math.floor((lat - self.south) / self.d)
        c = math.floor((lon - self.west) / self.d)
        if self.periodic:
            c %= nx
        if not (0 <= r < ny and 0 <= c < nx):
            raise ValueError(f"({lon}, {lat}) is outside the grid")
        return r, c

    def row_lat(self) -> NDArray[np.float64]:
        ny = self.shape[0]
        out = np.asarray(self.south + (np.arange(ny) + 0.5) * self.d, dtype=np.float64)
        return out


def _join(labels: NDArray[np.int32], n: int, pairs: NDArray[np.int64]) -> NDArray[np.int64]:
    """Root (smallest joined label) of each label ``0..n`` after joining ``pairs``."""
    if len(pairs) == 0:
        return np.arange(n + 1, dtype=np.int64)
    g = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n + 1, n + 1))
    _, comp = connected_components(g, directed=False)
    # name each component by its smallest label
    root = np.full(int(comp.max()) + 1, n + 1, dtype=np.int64)
    np.minimum.at(root, comp, np.arange(n + 1))
    out: NDArray[np.int64] = root[comp]
    return out


def _wrap_pairs(lab: NDArray[np.int32], *, diagonal: bool) -> NDArray[np.int64]:
    """Label pairs touching across the antimeridian (last column to first)."""
    a, b = lab[:, -1].astype(np.int64), lab[:, 0].astype(np.int64)
    pairs = [np.stack([a, b], 1)]
    if diagonal:
        pairs.append(np.stack([a[:-1], b[1:]], 1))
        pairs.append(np.stack([a[1:], b[:-1]], 1))
    p = np.concatenate(pairs)
    p = p[(p[:, 0] > 0) & (p[:, 1] > 0)]
    out: NDArray[np.int64] = np.unique(p, axis=0) if len(p) else p.reshape(0, 2)
    return out


def sea_masks(
    grid: BedGrid,
    level: float,
    seeds: Sequence[tuple[float, float]] = (OCEAN_SEED,),
    *,
    former: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """``(ocean, detached, inland)`` at ``level`` (module docstring). ``former``: the
    ocean at 0 m (``None``: no cell counts as detached)."""
    below = grid.bed < level
    lab, n = ndi.label(below)
    lab = lab.astype(np.int32, copy=False)
    pairs = _wrap_pairs(lab, diagonal=False) if grid.periodic else np.zeros((0, 2), np.int64)
    root = _join(lab, n, pairs)
    keep = np.zeros(n + 1, dtype=bool)
    for lon, lat in seeds:
        r, c = grid.rc(lon, lat)
        if lab[r, c] > 0:
            keep[root == root[lab[r, c]]] = True
    keep[0] = False
    ocean = keep[lab]
    del lab
    detached = np.zeros_like(ocean) if former is None else below & ~ocean & former
    inland = below & ~ocean & ~detached
    return ocean, detached, inland


def land_labels(land: NDArray[np.bool_], *, periodic: bool) -> tuple[NDArray[np.int32], int]:
    """8-connected labels of ``land`` (0: not land), joined across the antimeridian if
    ``periodic``, renumbered ``1..n``."""
    lab, n = ndi.label(land, structure=_EIGHT)
    lab = lab.astype(np.int32, copy=False)
    if periodic:
        root = _join(lab, n, _wrap_pairs(lab, diagonal=True))
    else:
        root = np.arange(n + 1, dtype=np.int64)
    uniq, inv = np.unique(root[1:], return_inverse=True)
    renum = np.zeros(n + 1, dtype=np.int32)
    renum[1:] = inv + 1
    out: NDArray[np.int32] = renum[lab]
    return out, len(uniq)


@dataclass(frozen=True, eq=False)
class NodeMap:
    """Fine cells to mesh nodes (module docstring): ``node_of_block`` ``(ny/b, nx/b)``,
    ``row_weight`` per fine row (cosine of its latitude), ``node_weight`` per node (the sum
    of its cells' weights)."""

    block: int
    node_of_block: NDArray[np.int32]
    row_weight: NDArray[np.float64]
    node_weight: NDArray[np.float64]
    n_nodes: int
    strip: int = 1080
    """Fine rows processed at once (a multiple of ``block``)."""

    @classmethod
    def build(
        cls, grid: BedGrid, nodes_unit: NDArray[np.float64], block: int, *, strip: int = 1080
    ) -> NodeMap:
        """``nodes_unit``: the mesh nodes as unit vectors ``(n, 3)``."""
        ny, nx = grid.shape
        if ny % block or nx % block or strip % block:
            raise ValueError("the grid and the strip must be whole blocks")
        nby, nbx = ny // block, nx // block
        db = grid.d * block
        lat = np.radians(grid.south + (np.arange(nby) + 0.5) * db)
        lon = np.radians(grid.west + (np.arange(nbx) + 0.5) * db)
        tree = cKDTree(nodes_unit)
        out = np.empty((nby, nbx), dtype=np.int32)
        cl = np.cos(lon)
        sl = np.sin(lon)
        for j in range(nby):
            pts = np.stack(
                [np.cos(lat[j]) * cl, np.cos(lat[j]) * sl, np.full(nbx, np.sin(lat[j]))], 1
            )
            out[j] = tree.query(pts)[1]
        w = np.cos(np.radians(grid.row_lat()))
        n = len(nodes_unit)
        tmp = cls(block, out, w, np.zeros(n), n, strip)
        node_w = tmp.sums(np.ones((ny, nx), dtype=bool))
        return cls(block, out, w, node_w, n, strip)

    def _strips(self, ny: int) -> range:
        return range(0, ny, self.strip)

    def sums(
        self, mask: NDArray[np.bool_], values: NDArray[np.float32] | None = None
    ) -> NDArray[np.float64]:
        """Per node, the weighted sum over the fine cells of ``mask`` (of ``values`` if
        given, else of 1)."""
        ny, nx = mask.shape
        b = self.block
        nbx = nx // b
        acc = np.zeros(self.n_nodes)
        for r0 in self._strips(ny):
            r1 = min(ny, r0 + self.strip)
            m = mask[r0:r1]
            if values is None:
                v = m.reshape(r1 - r0, nbx, b).sum(axis=2, dtype=np.float64)
            else:
                v = (
                    np.where(m, values[r0:r1], 0)
                    .reshape(r1 - r0, nbx, b)
                    .sum(axis=2, dtype=np.float64)
                )
            v *= self.row_weight[r0:r1, None]
            vb = v.reshape((r1 - r0) // b, b, nbx).sum(axis=1)
            nodes = self.node_of_block[r0 // b : r1 // b]
            acc += np.bincount(nodes.ravel(), weights=vb.ravel(), minlength=self.n_nodes)
        return acc

    def components(self, labels: NDArray[np.int32], n_labels: int) -> NDArray[np.int32]:
        """Per node, its land component (module docstring; ``-1``: none) from fine land
        ``labels`` (``1..n_labels``, 0 not land): the node's **dominant** fine component
        (most land area in the node; ties: the smaller label), named by the smallest node
        with the same dominant component."""
        ny, _nx = labels.shape
        b = self.block
        stride = np.int64(n_labels + 1)
        keys: list[NDArray[np.int64]] = []
        weights: list[NDArray[np.float64]] = []
        for r0 in self._strips(ny):
            r1 = min(ny, r0 + self.strip)
            lab = labels[r0:r1]
            nodes = np.repeat(np.repeat(self.node_of_block[r0 // b : r1 // b], b, 0), b, 1)
            k = lab > 0
            w = np.broadcast_to(self.row_weight[r0:r1, None], lab.shape)[k]
            u, inv = np.unique(nodes[k].astype(np.int64) * stride + lab[k], return_inverse=True)
            keys.append(u)
            weights.append(np.bincount(inv, weights=w, minlength=len(u)))
        n = self.n_nodes
        out = np.full(n, -1, dtype=np.int32)
        if not keys:
            return out
        allk = np.concatenate(keys)
        pair, inv = np.unique(allk, return_inverse=True)
        wsum = np.bincount(inv, weights=np.concatenate(weights), minlength=len(pair))
        node, lab = pair // stride, pair % stride
        # per node the label of most weight (ties: the smaller label, which sorts first)
        order = np.lexsort((lab, -wsum, node))
        node_o, lab_o = node[order], lab[order]
        first = np.ones(len(order), dtype=bool)
        first[1:] = node_o[1:] != node_o[:-1]
        dom_node, dom_lab = node_o[first], lab_o[first]
        name = np.full(n_labels + 1, n, dtype=np.int64)
        np.minimum.at(name, dom_lab, dom_node)
        out[dom_node] = name[dom_lab].astype(np.int32)
        return out


@dataclass(frozen=True, eq=False)
class SeaLevelTable:
    """The tables (module docstring): arrays ``(levels, nodes)`` (float32 shares and
    depth, int32 components); ``spec``: what they were built from."""

    levels: NDArray[np.int64]
    ocean: NDArray[np.float32]
    detached: NDArray[np.float32]
    inland: NDArray[np.float32]
    depth: NDArray[np.float32]
    component: NDArray[np.int32]
    seconds: NDArray[np.float64]
    spec: dict[str, object] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return int(self.ocean.shape[1])

    def index(self, level: int) -> int:
        k = int(level) - int(self.levels[0])
        if not (0 <= k < len(self.levels)) or int(self.levels[k]) != int(level):
            raise KeyError(f"level {level} not in the table")
        return k

    def water(self, level: int, *, detached_water: bool = True) -> NDArray[np.float64]:
        """The water share of each node at ``level`` (ocean, plus the detached sea)."""
        k = self.index(level)
        w = self.ocean[k].astype(np.float64)
        if detached_water:
            w = w + self.detached[k]
        out: NDArray[np.float64] = np.clip(w, 0.0, 1.0)
        return out

    def land_fraction(self, level: int, *, detached_water: bool = True) -> NDArray[np.float64]:
        out: NDArray[np.float64] = 1.0 - self.water(level, detached_water=detached_water)
        return out

    def land_nodes(self, level: int, min_land: float = 0.0) -> NDArray[np.bool_]:
        """Nodes whose land share exceeds ``min_land``."""
        out: NDArray[np.bool_] = self.land_fraction(level) > min_land
        return out

    def save(self, path: Path) -> None:
        import json

        write_arrays(
            path,
            {
                "levels": self.levels,
                "ocean": self.ocean,
                "detached": self.detached,
                "inland": self.inland,
                "depth": self.depth,
                "component": self.component,
                "seconds": self.seconds,
                "spec": np.frombuffer(json.dumps(self.spec, sort_keys=True).encode(), np.uint8),
            },
        )

    @classmethod
    def load(cls, path: Path) -> SeaLevelTable:
        import json

        a = read_arrays(path)
        spec = json.loads(np.asarray(a["spec"], dtype=np.uint8).tobytes().decode())
        return cls(
            a["levels"],
            a["ocean"],
            a["detached"],
            a["inland"],
            a["depth"],
            a["component"],
            a["seconds"],
            spec,
        )


def build_table(
    grid: BedGrid,
    nodes: NodeMap,
    levels: Sequence[int] = TABLE_LEVELS,
    *,
    seeds: Sequence[tuple[float, float]] = (OCEAN_SEED,),
    former_seeds: Sequence[tuple[float, float]] = tuple(MARGINAL_SEAS.values()),
    spec: dict[str, object] | None = None,
    progress: Progress | None = None,
) -> SeaLevelTable:
    """The tables of ``grid`` on the mesh of ``nodes`` at ``levels`` (consecutive
    integers). The sea at 0 m: the ocean of ``seeds`` and the seas of ``former_seeds``."""
    lv = np.asarray(levels, dtype=np.int64)
    if len(lv) == 0 or np.any(np.diff(lv) != 1):
        raise ValueError("levels must be consecutive integers")
    former, _d, _i = sea_masks(grid, 0.0, (*seeds, *former_seeds))
    n = nodes.n_nodes
    shape = (len(lv), n)
    ocean = np.zeros(shape, np.float32)
    detached = np.zeros(shape, np.float32)
    inland = np.zeros(shape, np.float32)
    depth = np.zeros(shape, np.float32)
    comp = np.full(shape, -1, np.int32)
    secs = np.zeros(len(lv))
    wsum = np.maximum(nodes.node_weight, 1e-300)
    for k, level in enumerate(lv):
        t0 = time.perf_counter()
        oc, de, inl = sea_masks(grid, float(level), seeds, former=former)
        o = nodes.sums(oc)
        ocean[k] = o / wsum
        detached[k] = nodes.sums(de) / wsum
        inland[k] = nodes.sums(inl) / wsum
        bed_sum = nodes.sums(oc, grid.bed)
        depth[k] = np.where(o > 0, (float(level) * o - bed_sum) / np.maximum(o, 1e-300), 0.0)
        lab, nl = land_labels(~(oc | de), periodic=grid.periodic)
        del oc, de, inl
        comp[k] = nodes.components(lab, nl)
        del lab
        secs[k] = time.perf_counter() - t0
        if progress is not None:
            progress(f"level {int(level):+d} m: {nl} fine land components, {secs[k]:.1f} s")
    return SeaLevelTable(lv, ocean, detached, inland, depth, comp, secs, dict(spec or {}))
