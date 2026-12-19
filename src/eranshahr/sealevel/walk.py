"""Which mesh arcs are walked at each sea level: the 15" trace (P7 fix, ``docs/p7-fix.md``
§3).

Off by default: nothing reads this table unless an :class:`~eranshahr.sealevel.runtime.EraCoast`
is given one (``walk=``).

**The question.** The S0 land components (:mod:`eranshahr.sealevel.tables`) join two mesh
nodes when their dominant 60" land is one connected land. Africa, Iberia and Arabia are
one land (through Sinai), so every mesh arc between them, ~100 km long, was walked:
Gibraltar, Bab el-Mandeb and the Bosporus were crossed on foot (``docs/p7-forage.md``
§4.4). Here each arc between two mesh nodes is traced on the **15" ETOPO 2022** bed and
is **walked at level L only if no sea lies on it between land**.

**Trace** (:func:`arc_cells`). The great-circle segment between the two nodes is cut at
every 15" grid line it crosses, exactly (the traversal of
:func:`eranshahr.ocean.voyage.leg_cells`, in a window of the 15" grid around the arc);
each stretch counts the cell it lies in, with its length. A stretch that runs along a
grid line touches two cells and counts the **higher** of the two (the land side: the
dual of the voyage rule, where such a stretch is water if either side is; walking along
the shore of a channel is walking). An exact pass through a grid vertex counts no side
cell (two land cells meeting at a corner are 8-connected land, as the S0 land
components).

**Water at L.** A 15" cell is water at ``L`` if its bed is below ``L``, except in the
**inland basins at 0 m** of the 60" tables (cells below 0 m not in the sea at 0 m: the
Caspian, the Dead Sea, Qattara, Turpan...; ``inland0``), which are land at every level
(they are land in the S0 tables at every table level, where they are not detached sea).
The S0 tables find the sea at each level by 4-connectivity on the 60" grid; at 15" the
connectivity is not computed (the global 15" grid is 3.7e9 cells): a 15" cell below
``L`` inside a 60" land cell (the Bosporus, 0.7-3.5 km wide, is land at 60") counts as
water. Isolated 15" depressions smaller than a 60" cell are thus water (an
implementation property; they are few and rarely on an arc).

**Walked** (:func:`wet_gaps`). The arc is **wet** at ``L`` if water at ``L`` lies on it
between land (a cell at ``L`` or above, or inland, before it and after it), or if the
water at one of its ends reaches the arc's **midpoint**. The water at an end (a node
whose centre lies offshore) is that node's own coast as long as land comes before the
midpoint, which is where the arc leaves the end node's Voronoi cell (the mesh's own
division of the land between nodes, not a tuned length): such water does not make the
arc wet. Water from an end past the midpoint is sea between the end node and the land
of the other: it counts, with its whole length. (Version 1 let all end water pass,
so a node centred in a strait carried the walk across it: Gibraltar, Tsugaru; version 2,
``docs/p7-fix.md`` §3.2.) ``gap(L)`` is the summed length of the counted water
(metres); an arc with no land at ``L`` is all gap. With ``eff = +inf`` on inland cells
and the bed elsewhere, an interior cell ``k`` is wet water exactly for
``eff_k < L <= min(max eff before k, max eff after k)`` (one interval of levels per
cell, summed with no per-level loop); the end water is found per level from the
running maxima. Stretches shorter than :data:`VERTEX_PASS` (1 µm, against 15" cells of
~460 m) are the traversal's round-off at a grid vertex, counted as vertex passes (no
cell). There is **no threshold** on the gap: any water between land closes the walk.

**Walk components** (:attr:`WalkTable.component`). At ``L``, the land nodes (table land
fraction > 0) joined by the mesh **edges** that are dry at ``L`` **and** whose two nodes
are in one S0 land component at ``L`` (their dominant 60" lands are one land); named by
the smallest node index, ``-1`` without land. The second condition is the S0 table's own
knowledge of which land a node holds: a node whose Voronoi cell holds both shores of a
strait (the Dover node at -20 m) is dry to both sides along the lines, but S0 gives it
one shore. So the walk components refine the S0 components and never join what S0
keeps apart (version 3; version 2 used the lines alone, ``docs/p7-fix.md`` §3.2). A node
holding both shores where S0 itself joins them (the Sea of Marmara, at 60" the Bosporus
is land) still joins them: the mesh does not resolve a strait inside one node. Long arcs
(``rings`` >= 2) do not join components; a dry long arc between two components is
removed as before (P7-Z2).

**Strait arcs** (:meth:`WalkTable.strait_arcs`). A wet arc whose ends are land at ``L``
and that has no crossing arc at ``L`` in the crossing table (its 60" samples saw no
water: a channel narrower than the 60" grid) gets one, with the still-water time
``gap / v`` and the ``undetermined`` flag (the 15' current field does not resolve it):
the owner's decision 9 for arcs whose current is unknown. "Has no crossing arc" is
judged on the table's rows at ``L`` before the voyage-time cap: a pair the table holds
but finds too slow or impassable gets no strait arc (``docs/p7-integ.md`` #1).
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

from eranshahr.data.cache import read_arrays, write_arrays
from eranshahr.ocean.voyage import CellState, _Leg, _leg_cells
from eranshahr.ocean.watergrid import SphericalGeometry
from eranshahr.space.sphere import R_Q, unit_to_lonlat

__all__ = [
    "FINE",
    "WALK_VERSION",
    "Bed15",
    "WalkTable",
    "arc_cells",
    "build_walk_table",
    "compose_components",
    "hop_pairs",
    "walk_components",
    "wet_gaps",
]

WALK_VERSION: Final = 3
"""Version of the algorithm (in the cache key)."""
FINE: Final = 240
VERTEX_PASS: Final = 1e-6  # m: shorter stretches are round-off at a grid vertex
"""15" cells per degree."""

type Progress = Callable[[str], None]


class Bed15:
    """The global 15" bed, rows northward from -90, columns eastward from -180 (wrapping),
    read on demand from 15° tiles. ``tile(lon_west, lat_south)`` returns a tile's
    ``(3600, 3600)`` bed, rows northward (``NaN`` where none). ``inland0(r60, c60)``: the
    60" inland-basin mask at 0 m (rows northward from -90). Keeps ``cache`` tiles."""

    def __init__(
        self,
        tile: Callable[[int, int], NDArray[np.float32]],
        inland0: NDArray[np.bool_],
        *,
        cache: int = 16,
    ) -> None:
        self._tile = tile
        self.inland0 = inland0
        self._cache: OrderedDict[tuple[int, int], NDArray[np.float32]] = OrderedDict()
        self._size = cache

    def _get(self, lo: int, la: int) -> NDArray[np.float32]:
        key = (lo, la)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        a = self._tile(lo, la)
        self._cache[key] = a
        if len(self._cache) > self._size:
            self._cache.popitem(last=False)
        return a

    def window(
        self, r0: int, r1: int, c0: int, c1: int
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """Bed and inland flag of global rows ``r0..r1-1``, columns ``c0..c1-1`` (columns
        wrap around the globe)."""
        ny, nx = r1 - r0, c1 - c0
        bed = np.full((ny, nx), np.nan, dtype=np.float32)
        tile = 15 * FINE
        rows = np.arange(r0, r1)
        cols = np.arange(c0, c1) % (360 * FINE)
        for tr in np.unique(rows // tile):
            rsel = np.flatnonzero(rows // tile == tr)
            for tc in np.unique(cols // tile):
                csel = np.flatnonzero(cols // tile == tc)
                a = self._get(int(tc) * 15 - 180, int(tr) * 15 - 90)
                bed[np.ix_(rsel, csel)] = a[np.ix_(rows[rsel] - tr * tile, cols[csel] - tc * tile)]
        inl = self.inland0[np.ix_(rows // 4, cols // 4)]
        return bed, inl


def hop_pairs(edges: NDArray[np.int64], n: int, rings: int = 2) -> NDArray[np.int64]:
    """Every node pair ``i < j`` within ``rings`` mesh edges of each other (the arcs a
    routing graph of ``rings`` can hold), sorted."""
    e = np.asarray(edges, dtype=np.int64)
    a = sp.coo_matrix(
        (np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)
    ).tocsr()
    a.data[:] = 1.0
    reach = a.copy()
    power = a.copy()
    for _ in range(rings - 1):
        power = power @ a
        reach = reach + power
    coo = sp.triu(reach, k=1).tocoo()
    out = np.stack([coo.row, coo.col], axis=1).astype(np.int64)
    order = np.lexsort((out[:, 1], out[:, 0]))
    result: NDArray[np.int64] = out[order]
    return result


@dataclass(frozen=True)
class ArcCells:
    """The traced cells of one arc, in order: ``eff`` (bed, ``+inf`` on inland cells; m)
    and ``length`` (m) of each stretch."""

    eff: NDArray[np.float64]
    length: NDArray[np.float64]


def arc_cells(
    bed: Bed15, p0: Sequence[float], p1: Sequence[float], radius: float = R_Q
) -> ArcCells:
    """The 15" trace of the great-circle arc ``p0 -> p1`` (lon, lat degrees; module
    docstring)."""
    lon0, lat0 = float(p0[0]), float(p0[1])
    lon1 = lon0 + float((float(p1[0]) - lon0 + 180.0) % 360.0 - 180.0)
    lat1 = float(p1[1])
    # window: the arc's sampled extent plus two cells (the arc bulges poleward)
    probe = _Leg(
        SphericalGeometry(-180.0, -90.0, 1.0, 1.0, radius=radius), (lon0, lat0), (lon1, lat1)
    )
    lon, lat, _e, _n = probe.at(np.linspace(0.0, 1.0, 65))
    lon = lon0 + (lon - lon0 + 180.0) % 360.0 - 180.0
    pad = 2.0 / FINE
    c0 = math.floor((float(lon.min()) - pad + 180.0) * FINE)
    c1 = math.ceil((float(lon.max()) + pad + 180.0) * FINE)
    r0 = max(math.floor((float(lat.min()) - pad + 90.0) * FINE), 0)
    r1 = min(math.ceil((float(lat.max()) + pad + 90.0) * FINE), 180 * FINE)
    win, inl = bed.window(r0, r1, c0, c1)
    geo = SphericalGeometry(
        -180.0 + c0 / FINE, -90.0 + r0 / FINE, 1.0 / FINE, 1.0 / FINE, radius=radius
    )
    leg = _Leg(geo, (lon0, lat0), (lon1, lat1))
    # all LAND: an exact vertex pass adds no side cell (8-connected land, module docstring)
    state = np.full(win.shape, CellState.LAND, dtype=np.int8)
    lc = _leg_cells(leg, state)
    cells = lc.cells
    if np.any(cells[:, 0] < 0):
        raise ValueError(f"arc {p0} -> {p1} leaves its window")
    eff_grid = np.where(inl, np.inf, win.astype(np.float64))
    if np.any(np.isnan(eff_grid[cells[:, 0], cells[:, 1]])):
        raise ValueError(f'arc {p0} -> {p1} crosses a 15" cell without data')
    eff = eff_grid[cells[:, 0], cells[:, 1]]
    if lc.on_line.any():
        side = lc.side[lc.on_line]
        eff[lc.on_line] = np.maximum(eff[lc.on_line], eff_grid[side[:, 0], side[:, 1]])
    length = (lc.f1 - lc.f0) * leg.length
    return ArcCells(eff, length)


def wet_gaps(cells: ArcCells, levels: Sequence[int]) -> NDArray[np.float64]:
    """``gap(L)`` (m) of one arc at each integer level of ``levels`` (consecutive,
    increasing): the water between land on it, plus the water at an end that reaches the
    midpoint (module docstring)."""
    lv = np.asarray(levels, dtype=np.int64)
    if len(lv) == 0 or np.any(np.diff(lv) != 1):
        raise ValueError("levels must be consecutive integers")
    keep = cells.length >= VERTEX_PASS
    eff = cells.eff[keep]
    length = cells.length[keep]
    m = len(eff)
    out = np.zeros(len(lv) + 1, dtype=np.float64)
    if m == 0:
        return out[:-1]
    pre = np.empty(m)
    pre[0] = -np.inf
    pre[1:] = np.maximum.accumulate(eff[:-1])
    suf = np.empty(m)
    suf[-1] = -np.inf
    suf[:-1] = np.maximum.accumulate(eff[::-1][:-1])[::-1]
    hi = np.minimum(pre, suf)
    # interior water: integer L with eff < L <= hi, from floor(eff) + 1 to floor(hi)
    first = np.maximum(np.floor(eff) + 1.0, float(lv[0]))
    last = np.floor(np.minimum(hi, float(lv[-1])))
    ok = np.isfinite(eff) & (first <= last)
    if ok.any():
        a = (first[ok] - lv[0]).astype(np.int64)
        b = (last[ok] - lv[0]).astype(np.int64) + 1
        np.add.at(out, a, length[ok])
        np.add.at(out, b, -length[ok])
    gaps: NDArray[np.float64] = np.cumsum(out)[:-1]
    gaps[gaps < 0] = 0.0  # (round-off of the cumulative sum)
    # end water reaching the midpoint: no land at L in the half next to the end
    end = np.cumsum(length)
    start = end - length
    total = float(end[-1])
    mid = 0.5 * total
    h1 = float(eff[start < mid].max())  # the first half (cells starting before the mid)
    h2 = float(eff[end > mid].max())  # the second half
    lvf = lv.astype(np.float64)
    run_f = np.maximum.accumulate(eff)  # nondecreasing: first land at L by search
    run_b = np.maximum.accumulate(eff[::-1])
    f = np.searchsorted(run_f, lvf, side="left")  # first cell with eff >= L (m: none)
    g = np.searchsorted(run_b, lvf, side="left")  # the same from the far end
    none = f >= m
    lead = np.where(none, total, start[np.minimum(f, m - 1)])
    trail = np.where(none, 0.0, total - end[m - 1 - np.minimum(g, m - 1)])
    gaps += np.where(h1 < lvf, lead, 0.0) + np.where(h2 < lvf, trail, 0.0)
    return gaps


def walk_components(
    n: int,
    edges: NDArray[np.int64],
    dry: NDArray[np.bool_],
    land: NDArray[np.bool_],
    s0_component: NDArray[np.integer] | None = None,
) -> NDArray[np.int32]:
    """Components of the land nodes joined by the dry edges (both ends land and, with
    ``s0_component``, in one S0 component), named by their smallest node; ``-1`` for
    nodes without land."""
    e = np.asarray(edges, dtype=np.int64)
    use = dry & land[e[:, 0]] & land[e[:, 1]]
    if s0_component is not None:
        c = np.asarray(s0_component)
        use &= c[e[:, 0]] == c[e[:, 1]]
    g = sp.coo_matrix((np.ones(int(use.sum())), (e[use, 0], e[use, 1])), shape=(n, n))
    _k, lab = connected_components(g, directed=False)
    root = np.full(int(lab.max()) + 1, n, dtype=np.int64)
    np.minimum.at(root, lab, np.arange(n))
    out: NDArray[np.int32] = np.asarray(root[lab], dtype=np.int32)
    out[~land] = -1
    return out


@dataclass(frozen=True, eq=False)
class WalkTable:
    """Per level, which node pairs are wet and the walk components (module docstring).
    ``pairs`` ``(p, 2)`` (``i < j``, sorted), ``is_edge`` (a mesh edge), ``gap`` ``(levels,
    p)`` float32 (m; 0: dry), ``component`` ``(levels, n)``."""

    levels: NDArray[np.int64]
    pairs: NDArray[np.int64]
    is_edge: NDArray[np.bool_]
    gap: NDArray[np.float32]
    component: NDArray[np.int32]
    spec: dict[str, object] = field(default_factory=dict)

    def index(self, level: int) -> int:
        k = int(level) - int(self.levels[0])
        if not (0 <= k < len(self.levels)) or int(self.levels[k]) != int(level):
            raise KeyError(f"no walk table for level {level}")
        return k

    def wet(self, level: int) -> NDArray[np.bool_]:
        """Per pair: wet at ``level``."""
        out: NDArray[np.bool_] = self.gap[self.index(level)] > 0
        return out

    def wet_lookup(
        self, level: int, tail: NDArray[np.int64], head: NDArray[np.int64]
    ) -> NDArray[np.bool_]:
        """Whether each arc ``tail -> head`` is wet at ``level`` (pairs not in the table:
        not wet)."""
        i = np.minimum(tail, head).astype(np.int64)
        j = np.maximum(tail, head).astype(np.int64)
        n = int(self.component.shape[1])
        key = self.pairs[:, 0] * n + self.pairs[:, 1]
        q = i * n + j
        pos = np.searchsorted(key, q)
        pos = np.minimum(pos, len(key) - 1)
        found = key[pos] == q
        w = self.wet(level)
        out: NDArray[np.bool_] = found & w[pos]
        return out

    def strait_arcs(
        self, level: int, land: NDArray[np.bool_], existing: NDArray[np.int64]
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """The wet pairs at ``level`` with both ends land and no arc in ``existing``
        (``(k, 2)`` directed or not): ``(pairs (s, 2), gap (s,))``."""
        k = self.index(level)
        g = self.gap[k]
        p = self.pairs
        sel = (g > 0) & land[p[:, 0]] & land[p[:, 1]]
        if len(existing):
            n = int(self.component.shape[1])
            ex = np.sort(np.asarray(existing, dtype=np.int64), axis=1)
            have = np.isin(p[:, 0] * n + p[:, 1], ex[:, 0] * n + ex[:, 1])
            sel &= ~have
        return p[sel], g[sel].astype(np.float64)

    def save(self, path: Path) -> None:
        import json

        write_arrays(
            path,
            {
                "levels": self.levels,
                "pairs": self.pairs,
                "is_edge": self.is_edge,
                "gap": self.gap,
                "component": self.component,
                "spec": np.frombuffer(json.dumps(self.spec, sort_keys=True).encode(), np.uint8),
            },
        )

    @classmethod
    def load(cls, path: Path) -> WalkTable:
        import json

        a = read_arrays(path)
        spec = json.loads(np.asarray(a["spec"], dtype=np.uint8).tobytes().decode())
        return cls(
            np.asarray(a["levels"], dtype=np.int64),
            np.asarray(a["pairs"], dtype=np.int64),
            np.asarray(a["is_edge"], dtype=bool),
            np.asarray(a["gap"], dtype=np.float32),
            np.asarray(a["component"], dtype=np.int32),
            spec,
        )


def build_walk_table(
    nodes_unit: NDArray[np.float64],
    edges: NDArray[np.int64],
    land_fraction: NDArray[np.float64],
    levels: Sequence[int],
    bed: Bed15,
    *,
    rings: int = 2,
    progress: Progress | None = None,
    spec: dict[str, object] | None = None,
    s0_component: NDArray[np.integer] | None = None,
) -> WalkTable:
    """The walk table of a mesh (module docstring). ``land_fraction`` ``(levels, n)``: the
    S0 table's land fraction per level (a node is land where it is > 0); ``s0_component``
    ``(levels, n)`` the S0 components (the second condition of the walk components).
    Pairs are traced only if both ends are land at some level."""
    n = len(nodes_unit)
    lv = np.asarray(levels, dtype=np.int64)
    land_any = (np.asarray(land_fraction) > 0).any(axis=0)
    pairs = hop_pairs(edges, n, rings)
    pairs = pairs[land_any[pairs[:, 0]] & land_any[pairs[:, 1]]]
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    is_edge = np.isin(pairs[:, 0] * n + pairs[:, 1], e[:, 0] * n + e[:, 1])
    ll = unit_to_lonlat(nodes_unit)
    # trace in the order of the 15° tile of the first end (few tile reads)
    tile_of = (
        np.floor((ll[pairs[:, 0], 1] + 90.0) / 15.0) * 100
        + np.floor((ll[pairs[:, 0], 0] + 180.0) / 15.0)
    ).astype(np.int64)
    order = np.argsort(tile_of, kind="stable")
    gap = np.zeros((len(lv), len(pairs)), dtype=np.float32)
    t0 = time.perf_counter()
    for count, q in enumerate(order.tolist()):
        i, j = int(pairs[q, 0]), int(pairs[q, 1])
        cells = arc_cells(bed, ll[i], ll[j])
        gap[:, q] = wet_gaps(cells, lv.tolist())
        if progress is not None and (count + 1) % 20000 == 0:
            progress(
                f"walk: {count + 1}/{len(pairs)} arcs traced ({time.perf_counter() - t0:.0f}s)"
            )
    comp = compose_components(n, pairs, is_edge, gap, land_fraction, s0_component)
    return WalkTable(lv, pairs, is_edge, gap, comp, dict(spec or {}))


def compose_components(
    n: int,
    pairs: NDArray[np.int64],
    is_edge: NDArray[np.bool_],
    gap: NDArray[np.floating],
    land_fraction: NDArray[np.floating],
    s0_component: NDArray[np.integer] | None,
) -> NDArray[np.int32]:
    """The walk components ``(levels, n)`` from the gaps (module docstring)."""
    lf = np.asarray(land_fraction)
    e = pairs[is_edge]
    return np.stack(
        [
            walk_components(
                n, e, gap[k, is_edge] <= 0, lf[k] > 0,
                None if s0_component is None else s0_component[k],
            )
            for k in range(lf.shape[0])
        ]
    )  # fmt: skip
