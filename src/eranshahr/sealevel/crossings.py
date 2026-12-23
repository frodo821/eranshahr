"""Sea-crossing arcs between coastal land nodes (P7-2, ``docs/p7-land.md`` §2; the design of
``docs/sea-level.md`` §6 with the owner's decisions of 2026-12-18).

Off by default: nothing reads these arcs unless a scenario adds the
:class:`~eranshahr.sealevel.routing.SeaCrossings` effect.

**Candidate lines** (:func:`candidate_lines`, once per mesh). Every pair of mesh nodes
``(i, j)``, ``i < j``, that are land at some table level and coastal at some level (water
in the node, or a mesh neighbour with water), with great-circle distance at most
``pair_max_m``, is a straight great-circle **line** from node ``i`` to node ``j``. The line
is cut into ``n = ceil(length / sample_m)`` equal pieces; each piece is a **sample** at
its midpoint, of length ``ds = length / n``, with its fine bed cell (the 60" ETOPO raster
of the sea-level tables), its bed elevation and the line's heading there (east and north
components of the unit tangent towards ``j``).

**Arcs at a level** (:func:`level_arcs`, per 1 m table level ``L``). A sample is water if
its fine cell is ocean or detached sea at ``L`` (:func:`~eranshahr.sealevel.tables.sea_masks`;
inland basins are land, as in the tables). The line is an arc at ``L`` when both end nodes
are land at ``L`` (land fraction above ``min_land``), its water length ``gap = Σ ds`` over
water samples is in ``(0, gap_max_m]`` (``G_max``) and every land run strictly between its
first and last water sample (an islet on the way) is at most ``islet_max_m``; otherwise a
larger land lies on the way and the crossing goes through that land's own nodes. Each arc
is used in both directions (two directed arcs). Recorded per arc: ``gap`` (water length),
``land`` (the land length on the line: walked) and flags:

- ``shallow``: in the middle half of some water run (25-75 % of its length) the water is
  shallower than ``shallow_m`` (30 m) below ``L``. The cached currents are one layer at
  15.81 m (``docs/ocean-currents.md`` §5 4, rule (a)); the ends of every run touch a
  coast and are always shallow, hence the middle half 【仮置: a line-based stand-in for the
  strait-sill rule】;
- ``era_missing``: a water sample whose 15' cell holds no sea in the era field (the
  nearest cached level, :func:`~eranshahr.sealevel.currents.era_level`): the field's sea
  and the table's sea differ (S0 §6 #9);
- ``unresolved``: a water sample on an era component without a solved flow;
- ``filled``: more than ``filled_max`` (half) of the water samples on era components
  without kept reference cells (their flow was filled; rule (b));
- ``isolated``: water of a detached sea that is not joined to the ocean at ``L`` (still
  water: a lake keeps its own level and has no ocean current). The Black Sea counts as
  joined above ``black_sea_open_above`` (the Bosporus 15" closing level, S0 §7.2:
  -12.99 m; owner's decision 5: its connectivity is the 15" strait table's);
- ``undetermined`` (未判定) = ``shallow | era_missing | unresolved | filled``: the arc takes
  the still-water time ``gap / v`` (owner's decision 9) and keeps the flag.

**Times** (:func:`arc_times`). For a determined arc, boat speed ``v`` through the water,
era field of month ``m`` and ``ell``: on each water sample joined to the ocean the
current ``Q`` is the 15' cell's velocity (east/north at the cell centre of the cell's
dominant era component: the largest by area), along the heading ``e``: ``Q_par = Q . e``,
``Q_perp^2 = |Q|^2 - Q_par^2``, ground speed ``v_g = Q_par + sqrt(v^2 - Q_perp^2)``
(:mod:`eranshahr.ocean.voyage`); the sample fails if ``Q_perp^2 > v^2`` (cross current) or
``v_g <= 0`` (adverse). Isolated samples are still water (``v_g = v``). The time of a
month is ``Σ ds / v_g`` over the water samples if none fails, else the month is not
passable. The arc's time is the **minimum over the 12 departure months** (owner's
decision 3: the season is chosen) and that month is recorded; no passable month: the
directed arc does not exist. The boat keeps the line's track (no drift, S0 §6 #6 (a)),
one month for the whole crossing (#4 (a)); times over 30 days are flagged when used.
All three ``ell`` (50, 200, 500 km) and three speeds (0.5, 1.0, 1.5 m/s) are computed;
a run chooses one of each (main: 200 km, 1.0 m/s; the others are sensitivity bands,
never chosen by arrival dates).

**Implementation properties.** The per-sample flow is the 15' cell value (the
component's mean), not the fine Raviart-Thomas reconstruction of
:func:`~eranshahr.ocean.voyage.face_flow`: currents narrower than 15' are not resolved,
and a line is a fixed track, not the fastest route. Times are seconds of sailing; the
route cost is made by the effect (:mod:`eranshahr.sealevel.routing`). Everything is a
deterministic function of the inputs (no randomness, no order dependence: arcs are sorted
by ``(level, i, j)``).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from eranshahr.data.cache import read_arrays, write_arrays
from eranshahr.sealevel.currents import era_level
from eranshahr.sealevel.tables import BedGrid, SeaLevelTable, sea_masks

__all__ = [
    "BLACK_SEA_BOX",
    "CROSSINGS_VERSION",
    "FLAG_BITS",
    "CrossingLines",
    "CrossingParams",
    "CrossingTable",
    "EraField",
    "LevelArcs",
    "LineWater",
    "arc_times",
    "build_crossings",
    "build_line_water",
    "candidate_lines",
    "candidate_pairs",
    "coastal_nodes",
    "level_arcs",
    "line_checks",
    "line_gaps",
    "lines_of_pairs",
    "sample_states",
]

CROSSINGS_VERSION: Final = 1
"""Version of the algorithm (in the cache key)."""

BLACK_SEA_BOX: Final = (27.0, 40.0, 42.0, 47.5)
"""(W, S, E, N): the Black Sea and the Sea of Azov (detached in the 60" tables at every
level; joined to the ocean when the 15" Bosporus is open)."""

FLAG_BITS: Final = {
    "undetermined": 1,
    "shallow": 2,
    "era_missing": 4,
    "unresolved": 8,
    "filled": 16,
    "isolated": 32,
}
"""Bits of :attr:`LevelArcs.flags` (module docstring)."""

type Progress = Callable[[str], None]


@dataclass(frozen=True)
class CrossingParams:
    """Placeholders 【仮置】 of the crossing arcs (module docstring; S0 §6)."""

    gap_max_m: float = 100_000.0
    """``G_max``: the most water on a line (``docs/p7-design.md`` §5.3)."""
    pair_max_m: float = 250_000.0
    """Candidate node pairs at most this far apart (centre to centre): ``G_max`` plus
    the two nodes' half-widths and more (land nodes are ~100 km apart)."""
    sample_m: float = 1_000.0
    """Longest piece of a line (the 60" cells are ~1.85 km)."""
    islet_max_m: float = 10_000.0
    """Longest land run between two water runs of one arc."""
    min_land: float = 0.0
    """End nodes must have a land fraction above this at the level."""
    shallow_m: float = 30.0
    filled_max: float = 0.5
    black_sea_open_above: float = -12.99
    """The Bosporus closing level on ETOPO 15" (S0 §7.2): the Black Sea is joined to the
    ocean (has era currents) above it."""
    speeds: tuple[float, ...] = (0.5, 1.0, 1.5)
    ells_m: tuple[float, ...] = (50_000.0, 200_000.0, 500_000.0)
    months: tuple[int, ...] = tuple(range(1, 13))
    cap: str = "gap"
    """``"gap"`` (S0/P7-2): an arc has at most ``gap_max_m`` of water. ``"time"``
    (``docs/p7-land.md`` §9): the cap is on the voyage time, applied when the arcs are
    used (:meth:`CrossingTable.at`); ``gap_max_m`` and ``pair_max_m`` are then only a
    geometric pre-filter for computation (``G_pre``)."""
    time_max_s: float = 48 * 3600.0
    """``"time"`` mode: the main cap ``T_max`` 【仮置】 (48 h; band 24 and 96 h)."""
    time_store_max_s: float = 96 * 3600.0
    """``"time"`` mode: directed arcs slower than this at every ``ell`` and speed are
    not stored (the top of the band)."""
    chunk_lines: int = 0
    """``"time"`` mode: lines per chunk (0: one chunk; computation only)."""
    land_max_m: float = math.inf
    """``"time"`` mode: the most land on an arc's line (walked at its ends; owner's
    decision of 2026-12-18: 150 km in the P7 product). ``inf``: no limit."""
    islet_land: str = "any"
    """Which land between the first and last water of a line counts towards an islet
    (``islet_max_m``): ``"any"`` (all of it; the products built before
    ``docs/p7-sea.md``) or ``"foreign"`` (only land whose nearest mesh node is neither
    end of the line: the end nodes' own land, e.g. the island of a node whose centre lies
    offshore, is walked, not an islet; the land of a third node is, and the crossing goes
    through that node's own lines). Enters the spec only when not ``"any"``."""
    coast_nodes: str = "legacy"
    """Which nodes are coastal (the candidates' ends, :func:`coastal_nodes`):
    ``"legacy"`` (the extraction that depends on the edge order; the products built
    before ``docs/p7-sea.md``) or ``"all"`` (every mesh neighbour counts). Enters the
    spec only when not ``"legacy"``, so the existing products keep their keys."""

    def __post_init__(self) -> None:
        for name in ("gap_max_m", "pair_max_m", "sample_m", "shallow_m"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be positive, got {v}")
        if self.cap not in ("gap", "time"):
            raise ValueError(f"cap must be 'gap' or 'time', got {self.cap!r}")
        if not (0 < self.time_max_s <= self.time_store_max_s):
            raise ValueError("need 0 < time_max_s <= time_store_max_s")
        if self.chunk_lines < 0:
            raise ValueError("chunk_lines must be >= 0")
        if not self.land_max_m > 0:
            raise ValueError("land_max_m must be positive")
        if self.cap == "gap" and self.land_max_m != math.inf:
            raise ValueError("land_max_m is a 'time' mode parameter")
        if not self.islet_max_m >= 0:
            raise ValueError("islet_max_m must be >= 0")
        if not all(v > 0 for v in self.speeds) or not all(e > 0 for e in self.ells_m):
            raise ValueError("speeds and ells must be positive")
        if self.islet_land not in ("any", "foreign"):
            raise ValueError(f"islet_land must be 'any' or 'foreign', got {self.islet_land!r}")
        if self.coast_nodes not in ("legacy", "all"):
            raise ValueError(f"coast_nodes must be 'legacy' or 'all', got {self.coast_nodes!r}")

    def spec(self) -> dict[str, Any]:
        """The parameters as they enter a cache key: in ``"gap"`` mode without the
        ``"time"`` mode's fields, so the S0/P7-2 products keep their keys."""
        d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}
        if self.cap == "gap":
            for k in TIME_MODE_FIELDS:
                d.pop(k)
        if self.coast_nodes == "legacy":
            d.pop("coast_nodes")
        if self.islet_land == "any":
            d.pop("islet_land")
        return d


TIME_MODE_FIELDS: Final = (
    "cap",
    "time_max_s",
    "time_store_max_s",
    "chunk_lines",
    "land_max_m",
)
"""Fields of :class:`CrossingParams` left out of the spec in ``"gap"`` mode."""


# ---------------------------------------------------------------------- lines


def _unit(lon: NDArray[np.float64], lat: NDArray[np.float64]) -> NDArray[np.float64]:
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


@dataclass(frozen=True, eq=False)
class CrossingLines:
    """The candidate lines (module docstring): per line its nodes ``i < j``, length (m),
    sample count and piece length; per sample (concatenated by line, ``offset``) its
    fine bed cell (flat index ``row * nx + col``), bed (m), heading (``ex``, ``ey``) and
    whether it lies in :data:`BLACK_SEA_BOX`."""

    i: NDArray[np.int32]
    j: NDArray[np.int32]
    length: NDArray[np.float64]
    offset: NDArray[np.int64]
    ds: NDArray[np.float64]
    cell: NDArray[np.int64]
    bed: NDArray[np.float32]
    ex: NDArray[np.float32]
    ey: NDArray[np.float32]
    black_sea: NDArray[np.bool_]
    grid_shape: tuple[int, int]
    owner: NDArray[np.int32] | None = None
    """Per sample its nearest mesh node (``None``: not computed; needed for
    :attr:`CrossingParams.islet_land` ``"foreign"``)."""

    @property
    def n_lines(self) -> int:
        return len(self.i)

    @property
    def n_samples(self) -> int:
        return int(self.offset[-1])

    @property
    def line_of_sample(self) -> NDArray[np.int64]:
        counts = np.diff(self.offset)
        out: NDArray[np.int64] = np.repeat(np.arange(self.n_lines, dtype=np.int64), counts)
        return out

    def subset(self, keep: NDArray[np.bool_]) -> CrossingLines:
        """The lines where ``keep`` (per line), in order."""
        keep = np.asarray(keep, dtype=bool)
        counts = np.diff(self.offset)
        s_keep = np.repeat(keep, counts)
        offset = np.zeros(int(keep.sum()) + 1, dtype=np.int64)
        offset[1:] = np.cumsum(counts[keep])
        return CrossingLines(
            self.i[keep],
            self.j[keep],
            self.length[keep],
            offset,
            self.ds[keep],
            self.cell[s_keep],
            self.bed[s_keep],
            self.ex[s_keep],
            self.ey[s_keep],
            self.black_sea[s_keep],
            self.grid_shape,
            None if self.owner is None else self.owner[s_keep],
        )


def line_gaps(lines: CrossingLines, water: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Per line its water length (m) on the fine ``water`` mask of one level."""
    w = water.reshape(-1)[lines.cell]
    ds = np.repeat(lines.ds, np.diff(lines.offset))
    out: NDArray[np.float64] = np.bincount(
        lines.line_of_sample, weights=np.where(w, ds, 0.0), minlength=lines.n_lines
    )
    return out


def coastal_nodes(
    table: SeaLevelTable, edges: NDArray[np.int64], *, order_free: bool = False
) -> NDArray[np.bool_]:
    """Nodes that are land at some level and coastal at some level (water in the node,
    or a mesh neighbour with water).

    ``order_free=False`` (legacy, the products built before ``docs/p7-sea.md``): the
    neighbour test is a buffered fancy-index ``|=``, so a node listed in several edges
    keeps only its **last** edge's value and the set depends on the edge order (P7 mesh:
    8,753 nodes; 9,550 with every neighbour counted). ``True``: every neighbour counts
    (``np.logical_or.at``), whatever the order (:attr:`CrossingParams.coast_nodes`)."""
    land = (table.ocean + table.detached < 1.0).any(axis=0)
    wet_any = (table.ocean + table.detached > 0.0).any(axis=0)
    near = wet_any.copy()
    e = np.asarray(edges, dtype=np.int64)
    if order_free:
        np.logical_or.at(near, e[:, 0], wet_any[e[:, 1]])
        np.logical_or.at(near, e[:, 1], wet_any[e[:, 0]])
    else:
        near[e[:, 0]] |= wet_any[e[:, 1]]
        near[e[:, 1]] |= wet_any[e[:, 0]]
    out: NDArray[np.bool_] = land & near
    return out


def candidate_lines(
    nodes_unit: NDArray[np.float64],
    candidates: NDArray[np.bool_],
    grid: BedGrid,
    params: CrossingParams,
    radius: float,
    owners: cKDTree | None = None,
) -> CrossingLines:
    """The lines between candidate nodes (module docstring) on the bed ``grid``."""
    lo, hi = candidate_pairs(nodes_unit, candidates, params, radius)
    return lines_of_pairs(nodes_unit, lo, hi, grid, params, radius, owners)


def candidate_pairs(
    nodes_unit: NDArray[np.float64],
    candidates: NDArray[np.bool_],
    params: CrossingParams,
    radius: float,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """The node pairs ``(lo, hi)``, ``lo < hi``, of the candidate lines, sorted."""
    idx = np.flatnonzero(candidates)
    pts = np.asarray(nodes_unit, dtype=np.float64)[idx]
    chord = 2.0 * math.sin(min(params.pair_max_m / radius, math.pi) / 2.0)
    pairs = cKDTree(pts).query_pairs(chord, output_type="ndarray")
    if len(pairs) == 0:
        pairs = np.zeros((0, 2), dtype=np.int64)
    a, b = idx[pairs[:, 0]], idx[pairs[:, 1]]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    order = np.lexsort((hi, lo))
    return lo[order].astype(np.int32), hi[order].astype(np.int32)


def lines_of_pairs(
    nodes_unit: NDArray[np.float64],
    lo: NDArray[np.int32],
    hi: NDArray[np.int32],
    grid: BedGrid,
    params: CrossingParams,
    radius: float,
    owners: cKDTree | None = None,
) -> CrossingLines:
    """The lines (module docstring) of the node pairs ``(lo, hi)``. ``owners``: a tree
    over the mesh nodes' unit vectors; given, each sample records its nearest node
    (:attr:`CrossingLines.owner`)."""
    pa, pb = np.asarray(nodes_unit)[lo], np.asarray(nodes_unit)[hi]
    om = np.arccos(np.clip(np.einsum("ij,ij->i", pa, pb), -1.0, 1.0))
    length = om * radius
    n = np.maximum(1, np.ceil(length / params.sample_m)).astype(np.int64)
    offset = np.zeros(len(n) + 1, dtype=np.int64)
    offset[1:] = np.cumsum(n)
    line = np.repeat(np.arange(len(n)), n)
    k = np.arange(int(offset[-1])) - offset[line]
    f = (k + 0.5) / n[line]
    so = np.sin(om)[line]
    tiny = so < 1e-15
    safe = np.where(tiny, 1.0, so)
    w0 = np.where(tiny, 1.0 - f, np.sin((1.0 - f) * om[line]) / safe)
    w1 = np.where(tiny, f, np.sin(f * om[line]) / safe)
    p = w0[:, None] * pa[line] + w1[:, None] * pb[line]
    p /= np.linalg.norm(p, axis=1)[:, None]
    lon = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(p[:, 2], -1.0, 1.0)))
    # heading towards j: the tangent b - (p.b) p, in east/north
    tb = pb[line] - np.einsum("ij,ij->i", p, pb[line])[:, None] * p
    tn = np.linalg.norm(tb, axis=1)
    tb /= np.where(tn > 0, tn, 1.0)[:, None]
    lam, phi = np.radians(lon), np.radians(lat)
    east = np.stack([-np.sin(lam), np.cos(lam), np.zeros_like(lam)], -1)
    north = np.stack([-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)], -1)
    ex = np.einsum("ij,ij->i", tb, east).astype(np.float32)
    ey = np.einsum("ij,ij->i", tb, north).astype(np.float32)
    ny, nx = grid.shape
    r = np.clip(np.floor((lat - grid.south) / grid.d).astype(np.int64), 0, ny - 1)
    c = np.floor((lon - grid.west) / grid.d).astype(np.int64)
    c = np.mod(c, nx) if grid.periodic else np.clip(c, 0, nx - 1)
    cell = r * nx + c
    bed = grid.bed.reshape(-1)[cell].astype(np.float32)
    w, s, e, nn = BLACK_SEA_BOX
    black = (lon >= w) & (lon <= e) & (lat >= s) & (lat <= nn)
    owner = None if owners is None else np.asarray(owners.query(p)[1], dtype=np.int32)
    return CrossingLines(
        lo, hi, length, offset, length / n, cell, bed, ex, ey, black, (ny, nx), owner
    )


# ---------------------------------------------------------------------- levels


def sample_states(
    lines: CrossingLines,
    ocean: NDArray[np.bool_],
    detached: NDArray[np.bool_],
) -> NDArray[np.uint8]:
    """Per sample: 0 land, 1 ocean, 2 detached sea (fine masks of one level)."""
    oc = ocean.reshape(-1)[lines.cell]
    de = detached.reshape(-1)[lines.cell]
    out = np.zeros(lines.n_samples, dtype=np.uint8)
    out[oc] = 1
    out[de & ~oc] = 2
    return out


@dataclass(frozen=True, eq=False)
class EraCells:
    """Per 15' cell of an era field: whether it holds sea (a component), whether its
    dominant component's flow is solved (``resolved``) and has kept reference cells
    (``known``); the grid (``nrows`` x ``ncols`` cells of ``d`` degrees from (-180, -90)
    in the bed grid's frame, ``d`` a whole number of bed cells)."""

    level: float
    nrows: int
    ncols: int
    factor: int
    """Bed cells per era cell along each axis."""
    sea: NDArray[np.bool_]
    resolved: NDArray[np.bool_]
    known: NDArray[np.bool_]
    dominant: NDArray[np.int64]
    """Per cell its dominant component (``-1``: none)."""

    def cell_of(self, bed_cell: NDArray[np.int64], bed_nx: int) -> NDArray[np.int64]:
        r, c = np.divmod(bed_cell, bed_nx)
        out: NDArray[np.int64] = (r // self.factor) * self.ncols + (c // self.factor)
        return out


def era_cells(
    level: float,
    comp_cell: NDArray[np.int64],
    area: NDArray[np.float64],
    resolved: NDArray[np.bool_],
    known: NDArray[np.bool_],
    nrows: int,
    ncols: int,
    factor: int,
) -> EraCells:
    """:class:`EraCells` from a global system product (components' cells, areas,
    flags): each cell's dominant component is its largest by area (ties: the first)."""
    cc = np.asarray(comp_cell, dtype=np.int64)
    ar = np.asarray(area, dtype=np.float64)
    order = np.lexsort((np.arange(len(cc)), -ar, cc))
    first = np.ones(len(order), dtype=bool)
    first[1:] = cc[order][1:] != cc[order][:-1]
    dom = np.full(nrows * ncols, -1, dtype=np.int64)
    dom[cc[order][first]] = order[first]
    sea = dom >= 0
    res = np.zeros(nrows * ncols, dtype=bool)
    kn = np.zeros(nrows * ncols, dtype=bool)
    res[sea] = np.asarray(resolved, dtype=bool)[dom[sea]]
    kn[sea] = np.asarray(known, dtype=bool)[dom[sea]]
    return EraCells(float(level), nrows, ncols, factor, sea, res, kn, dom)


@dataclass(frozen=True, eq=False)
class LevelArcs:
    """The arcs of one level (module docstring): per arc its line, gap and land length
    (m), flags (:data:`FLAG_BITS`); its water runs ``(start, end)`` (sample indices,
    ``end`` exclusive) with ``run_arc`` the arc of each and ``run_current`` whether the
    run has ocean currents (else still water)."""

    level: int
    line: NDArray[np.int64]
    gap: NDArray[np.float64]
    land: NDArray[np.float64]
    flags: NDArray[np.uint8]
    run_start: NDArray[np.int64]
    run_end: NDArray[np.int64]
    run_arc: NDArray[np.int64]
    run_current: NDArray[np.bool_]

    @property
    def undetermined(self) -> NDArray[np.bool_]:
        out: NDArray[np.bool_] = (self.flags & FLAG_BITS["undetermined"]) > 0
        return out


def _runs(
    mask: NDArray[np.bool_], line_of: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Maximal runs of consecutive ``mask`` samples within one line: start, end
    (exclusive), line."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z
    ln = line_of[idx]
    brk = np.ones(len(idx), dtype=bool)
    brk[1:] = (idx[1:] != idx[:-1] + 1) | (ln[1:] != ln[:-1])
    starts = np.flatnonzero(brk)
    ends = np.r_[starts[1:], len(idx)]
    return idx[starts], idx[ends - 1] + 1, ln[starts]


def line_checks(
    lines: CrossingLines,
    states: NDArray[np.uint8],
    land_fraction: NDArray[np.float64],
    params: CrossingParams,
) -> dict[str, NDArray[Any]]:
    """Per line the quantities :func:`level_arcs` judges an arc by at one level (module
    docstring): ``gap`` and ``land`` (m), ``islet`` (the longest land run between the
    first and last water sample, m), and the tests ``has_water``, ``gap_ok``,
    ``land_ok``, ``islet_ok``, ``ends_ok`` and their conjunction ``ok`` (the line is an
    arc at the level)."""
    p = params
    line_of = lines.line_of_sample
    nl = lines.n_lines
    water = states > 0
    ds_s = lines.ds[line_of]
    gap = np.bincount(line_of, weights=np.where(water, ds_s, 0.0), minlength=nl)
    land_len = lines.length - gap
    # first and last water sample per line
    widx = np.flatnonzero(water)
    wl = line_of[widx]
    has = np.zeros(nl, dtype=bool)
    first = np.full(nl, -1, dtype=np.int64)
    last = np.full(nl, -1, dtype=np.int64)
    if len(widx):
        u, fi = np.unique(wl, return_index=True)
        has[u] = True
        first[u] = widx[fi]
        _u2, li = np.unique(wl[::-1], return_index=True)
        last[u] = widx[::-1][li]
    # land runs strictly between the first and last water: islets
    inside = (
        ~water
        & (np.arange(len(states)) > first[line_of])
        & (np.arange(len(states)) < last[line_of])
    )
    if p.islet_land == "foreign":
        if lines.owner is None:
            raise ValueError("islet_land 'foreign' needs the samples' nearest nodes")
        own = (lines.owner == lines.i[line_of]) | (lines.owner == lines.j[line_of])
        inside &= ~own
    s0, s1, sl = _runs(inside, line_of)
    islet = np.zeros(nl)
    if len(s0):
        np.maximum.at(islet, sl, (s1 - s0) * lines.ds[sl])
    lf = np.asarray(land_fraction, dtype=np.float64)
    gap_ok = gap <= p.gap_max_m * (1 + 1e-12)
    land_ok = land_len <= p.land_max_m * (1 + 1e-12)
    islet_ok = islet <= p.islet_max_m * (1 + 1e-12)
    ends_ok = (lf[lines.i] > p.min_land) & (lf[lines.j] > p.min_land)
    return {
        "gap": gap,
        "land": land_len,
        "islet": islet,
        "has_water": has,
        "gap_ok": gap_ok,
        "land_ok": land_ok,
        "islet_ok": islet_ok,
        "ends_ok": ends_ok,
        "ok": has & gap_ok & land_ok & islet_ok & ends_ok,
    }


def level_arcs(
    lines: CrossingLines,
    states: NDArray[np.uint8],
    level: int,
    land_fraction: NDArray[np.float64],
    era: EraCells | None,
    params: CrossingParams,
) -> LevelArcs:
    """The arcs at ``level`` from the samples' ``states`` (:func:`sample_states`), the
    table's land fraction and the era field's cells (``None``: no field, every arc is
    undetermined: ``era_missing``)."""
    p = params
    line_of = lines.line_of_sample
    nl = lines.n_lines
    water = states > 0
    chk = line_checks(lines, states, land_fraction, p)
    gap, land_len = chk["gap"], chk["land"]
    ok = chk["ok"]
    arc_line = np.flatnonzero(ok).astype(np.int64)
    arc_of_line = np.full(nl, -1, dtype=np.int64)
    arc_of_line[arc_line] = np.arange(len(arc_line))
    # water, split by whether the water has ocean currents at this level
    black_open = level > p.black_sea_open_above
    current = (states == 1) | ((states == 2) & lines.black_sea & black_open)
    isolated = water & ~current
    keep = ok[line_of]
    r0c, r1c, rlc = _runs(current & keep, line_of)
    r0i, r1i, rli = _runs(isolated & keep, line_of)
    run_start = np.r_[r0c, r0i]
    run_end = np.r_[r1c, r1i]
    run_line = np.r_[rlc, rli]
    run_cur = np.r_[np.ones(len(r0c), bool), np.zeros(len(r0i), bool)]
    o = np.lexsort((run_start, run_line))
    run_start, run_end, run_line, run_cur = run_start[o], run_end[o], run_line[o], run_cur[o]
    na = len(arc_line)
    flags = np.zeros(na, dtype=np.uint8)
    # isolated water on the arc
    iso_arc = np.zeros(na, dtype=bool)
    iso_arc[arc_of_line[rli]] = True
    flags[iso_arc] |= FLAG_BITS["isolated"]
    # shallow: the middle half of a water run (whole water runs, current or not)
    w0, w1, wln = _runs(water & keep, line_of)
    if len(w0):
        n = w1 - w0
        a = w0 + np.floor(0.25 * n).astype(np.int64)
        b = np.maximum(a + 1, w0 + np.ceil(0.75 * n).astype(np.int64))
        depth = np.r_[float(level) - lines.bed.astype(np.float64), np.inf]
        bounds = np.ravel(np.stack([a, b], 1))
        mins = np.minimum.reduceat(depth, bounds)[::2]
        sh = np.zeros(na, dtype=bool)
        np.logical_or.at(sh, arc_of_line[wln], mins < p.shallow_m)
        flags[sh] |= FLAG_BITS["shallow"]
    # era availability on the current water
    cur_s = current & keep
    sidx = np.flatnonzero(cur_s)
    sarc = arc_of_line[line_of[sidx]]
    if era is None:
        missing = np.zeros(na, dtype=bool)
        missing[sarc] = True
        flags[missing] |= FLAG_BITS["era_missing"]
    elif len(sidx):
        cells = era.cell_of(lines.cell[sidx], lines.grid_shape[1])
        miss = ~era.sea[cells]
        unres = era.sea[cells] & ~era.resolved[cells]
        fill = era.resolved[cells] & ~era.known[cells]
        for bit, m in (("era_missing", miss), ("unresolved", unres)):
            hit = np.zeros(na, dtype=bool)
            hit[sarc[m]] = True
            flags[hit] |= FLAG_BITS[bit]
        nfill = np.bincount(sarc, weights=fill.astype(np.float64), minlength=na)
        ncur = np.bincount(sarc, minlength=na)
        share = nfill / np.maximum(ncur, 1)
        flags[share > p.filled_max] |= FLAG_BITS["filled"]
    und = (
        flags
        & (
            FLAG_BITS["shallow"]
            | FLAG_BITS["era_missing"]
            | FLAG_BITS["unresolved"]
            | FLAG_BITS["filled"]
        )
    ) > 0
    flags[und] |= FLAG_BITS["undetermined"]
    return LevelArcs(
        int(level),
        arc_line,
        gap[arc_line],
        land_len[arc_line],
        flags,
        run_start,
        run_end,
        arc_of_line[run_line],
        run_cur,
    )


# ---------------------------------------------------------------------- times


@dataclass(frozen=True, eq=False)
class EraField:
    """An era level's cells and flows: ``flow(month, ell)`` returns the per-cell
    (``u``, ``v``) east/north velocities (m/s) of the dominant component (NaN where the
    cell has none or it is unresolved)."""

    cells: EraCells
    flow: Callable[[int, float], tuple[NDArray[np.float64], NDArray[np.float64]]]


@dataclass(frozen=True, eq=False)
class ArcTimes:
    """Per arc (of a :class:`LevelArcs`) and direction (0: ``i -> j``, 1: ``j -> i``):
    ``time`` ``(2, n_ell, n_speed, n_arc)`` seconds (the still-water time for an
    undetermined arc; ``inf``: no passable month), ``month`` the departure month of the
    minimum (0 for still water or none) and ``ok_months`` the number of passable
    months."""

    time: NDArray[np.float64]
    month: NDArray[np.int8]
    ok_months: NDArray[np.int8]


def arc_times(
    lines: CrossingLines,
    arcs: Iterable[LevelArcs],
    field_: EraField | None,
    params: CrossingParams,
) -> list[ArcTimes]:
    """Voyage times of the arcs of several levels that share one era field (module
    docstring). ``field_`` ``None``: every arc is undetermined (still water)."""
    p = params
    arcs = list(arcs)
    nsp, nel = len(p.speeds), len(p.ells_m)
    out: list[ArcTimes] = []
    for la in arcs:
        na = len(la.line)
        t = np.empty((2, nel, nsp, na))
        for s, v in enumerate(p.speeds):
            t[:, :, s, :] = (la.gap / v)[None, None, :]
        out.append(
            ArcTimes(
                t, np.zeros((2, nel, nsp, na), np.int8), np.full((2, nel, nsp, na), 12, np.int8)
            )
        )
    if field_ is None:
        return out
    # the samples on current runs of determined arcs, compressed
    ns = lines.n_samples
    mask = np.zeros(ns + 1, dtype=np.int64)
    for la in arcs:
        det = ~la.undetermined
        sel = la.run_current & det[la.run_arc]
        np.add.at(mask, la.run_start[sel], 1)
        np.add.at(mask, la.run_end[sel], -1)
    on = np.cumsum(mask[:-1]) > 0
    sidx = np.flatnonzero(on)
    cm = np.zeros(ns + 1, dtype=np.int64)
    cm[1:] = np.cumsum(on)
    line_of = lines.line_of_sample[sidx]
    ds = lines.ds[line_of]
    ex = lines.ex[sidx].astype(np.float64)
    ey = lines.ey[sidx].astype(np.float64)
    cells = field_.cells.cell_of(lines.cell[sidx], lines.grid_shape[1])
    # per level: the determined arcs' current runs in compressed positions
    plans = []
    for la in arcs:
        det = ~la.undetermined
        sel = la.run_current & det[la.run_arc]
        a, b = cm[la.run_start[sel]], cm[la.run_end[sel]]
        still = np.bincount(
            la.run_arc[~la.run_current],
            weights=(la.run_end - la.run_start)[~la.run_current].astype(np.float64),
            minlength=len(la.line),
        )
        # still-water length per arc: samples of isolated runs times their ds
        still_len = still * lines.ds[la.line]
        plans.append((det, a, b, la.run_arc[sel], still_len))
    for e, ell in enumerate(p.ells_m):
        best = [np.full((2, nsp, len(la.line)), np.inf) for la in arcs]
        bmon = [np.zeros((2, nsp, len(la.line)), np.int8) for la in arcs]
        nok = [np.zeros((2, nsp, len(la.line)), np.int8) for la in arcs]
        for m in p.months:
            u_c, v_c = field_.flow(m, ell)
            u = np.asarray(u_c, dtype=np.float64)[cells]
            vv = np.asarray(v_c, dtype=np.float64)[cells]
            if not (np.isfinite(u).all() and np.isfinite(vv).all()):
                raise ValueError("a determined current run lacks a flow (era cells mismatch)")
            q2 = u * u + vv * vv
            along = u * ex + vv * ey
            for d, sign in enumerate((1.0, -1.0)):
                q_par = sign * along
                q_perp2 = np.maximum(q2 - q_par * q_par, 0.0)
                for s, spd in enumerate(p.speeds):
                    v2 = spd * spd
                    vg = q_par + np.sqrt(np.maximum(v2 - q_perp2, 0.0))
                    fail = (q_perp2 > v2) | (vg <= 0.0)
                    contrib = np.where(fail, 0.0, ds / np.where(fail, 1.0, vg))
                    ct = np.zeros(len(sidx) + 1)
                    ct[1:] = np.cumsum(contrib)
                    cf = np.zeros(len(sidx) + 1, dtype=np.int64)
                    cf[1:] = np.cumsum(fail)
                    for k, (det, a, b, rarc, still_len) in enumerate(plans):
                        na = len(det)
                        tsum = np.bincount(rarc, weights=ct[b] - ct[a], minlength=na)
                        fsum = np.bincount(
                            rarc, weights=(cf[b] - cf[a]).astype(float), minlength=na
                        )
                        tm = tsum + still_len / spd
                        good = det & (fsum == 0)
                        cur = best[k][d, s]
                        better = good & (tm < cur)
                        cur[better] = tm[better]
                        bmon[k][d, s][better] = m
                        nok[k][d, s][good] += 1
        for k, (det, *_r) in enumerate(plans):
            at = out[k]
            at.time[:, e][:, :, det] = best[k][:, :, det]
            at.month[:, e][:, :, det] = bmon[k][:, :, det]
            at.ok_months[:, e][:, :, det] = nok[k][:, :, det]
    return out


# ---------------------------------------------------------------------- the table


@dataclass(frozen=True, eq=False)
class CrossingTable:
    """Directed crossing arcs of every table level (module docstring): rows sorted by
    ``(level, src, dst)``; ``time`` ``(rows, n_ell, n_speed)`` seconds (``inf``: not
    passable that way), ``month``/``ok_months`` likewise (int8), ``gap``/``land`` (m),
    ``flags`` (:data:`FLAG_BITS`), ``era`` the era level of the currents used; ``spec``
    what it was built from (parameters, inputs)."""

    level: NDArray[np.int16]
    src: NDArray[np.int32]
    dst: NDArray[np.int32]
    gap: NDArray[np.float32]
    land: NDArray[np.float32]
    flags: NDArray[np.uint8]
    era: NDArray[np.float32]
    time: NDArray[np.float32]
    month: NDArray[np.int8]
    ok_months: NDArray[np.int8]
    speeds: tuple[float, ...]
    ells_m: tuple[float, ...]
    spec: dict[str, Any] = field(default_factory=dict)

    def _range(self, level: int) -> tuple[int, int]:
        a = int(np.searchsorted(self.level, level, side="left"))
        b = int(np.searchsorted(self.level, level, side="right"))
        return a, b

    def index(self, ell_m: float, speed: float) -> tuple[int, int]:
        """Positions of ``ell_m`` and ``speed`` among the computed ones."""
        try:
            return self.ells_m.index(float(ell_m)), self.speeds.index(float(speed))
        except ValueError:
            raise KeyError(
                f"ell {ell_m} or speed {speed} not computed: {self.ells_m}, {self.speeds}"
            ) from None

    @property
    def cap(self) -> str:
        """``"gap"`` or ``"time"`` (:attr:`CrossingParams.cap`; tables without it: gap)."""
        return str(self.spec.get("params", {}).get("cap", "gap"))

    def time_cap(self, time_max_s: float | None = None) -> float:
        """The voyage-time cap in force: ``time_max_s`` if given, else the table's main
        cap in ``"time"`` mode and none (``inf``) in ``"gap"`` mode. A cap above what a
        ``"time"`` table stored is an error."""
        if self.cap == "time":
            prm = self.spec["params"]
            cap = float(prm["time_max_s"]) if time_max_s is None else float(time_max_s)
            if cap > float(prm["time_store_max_s"]) * (1 + 1e-12):
                raise ValueError(
                    f"cap {cap} s above the stored {prm['time_store_max_s']} s of this table"
                )
            return cap
        return math.inf if time_max_s is None else float(time_max_s)

    def at(
        self, level: int, ell_m: float, speed: float, time_max_s: float | None = None
    ) -> dict[str, NDArray[Any]]:
        """The passable directed arcs at ``level`` for one ``ell`` and speed within the
        voyage-time cap (:meth:`time_cap`): ``src``, ``dst``, ``time`` (s), ``gap``,
        ``land`` (m), ``flags``, ``month``."""
        a, b = self._range(level)
        e, s = self.index(ell_m, speed)
        t = self.time[a:b, e, s].astype(np.float64)
        ok = np.isfinite(t) & (t <= self.time_cap(time_max_s))
        return {
            "src": self.src[a:b][ok].astype(np.int64),
            "dst": self.dst[a:b][ok].astype(np.int64),
            "time": t[ok],
            "gap": self.gap[a:b][ok].astype(np.float64),
            "land": self.land[a:b][ok].astype(np.float64),
            "flags": self.flags[a:b][ok],
            "month": self.month[a:b, e, s][ok],
        }

    def pairs_at(self, level: int) -> NDArray[np.int64]:
        """``(rows, 2)`` ``(src, dst)``: every directed arc the table holds at ``level``,
        whatever its time (the pairs judged with the currents at that level)."""
        a, b = self._range(level)
        out: NDArray[np.int64] = np.stack(
            [self.src[a:b].astype(np.int64), self.dst[a:b].astype(np.int64)], axis=1
        )
        return out

    def counts(
        self, ell_m: float, speed: float, time_max_s: float | None = None
    ) -> dict[int, dict[str, int]]:
        """Per level: directed arcs computed, passable (within the cap,
        :meth:`time_cap`), undetermined, over 30 days."""
        e, s = self.index(ell_m, speed)
        cap = self.time_cap(time_max_s)
        out: dict[int, dict[str, int]] = {}
        for lv in np.unique(self.level).tolist():
            a, b = self._range(lv)
            t = self.time[a:b, e, s]
            fin = np.isfinite(t) & (t <= cap)
            und = (self.flags[a:b] & FLAG_BITS["undetermined"]) > 0
            out[int(lv)] = {
                "directed": int(b - a),
                "passable": int(fin.sum()),
                "undetermined": int((und & fin).sum()),
                "over_30_days": int((fin & (t > 30 * 86400)).sum()),
            }
        return out

    def save(self, path: Path) -> None:
        write_arrays(
            path,
            {
                "level": self.level,
                "src": self.src,
                "dst": self.dst,
                "gap": self.gap,
                "land": self.land,
                "flags": self.flags,
                "era": self.era,
                "time": self.time,
                "month": self.month,
                "ok_months": self.ok_months,
                "speeds": np.asarray(self.speeds, dtype=np.float64),
                "ells_m": np.asarray(self.ells_m, dtype=np.float64),
                "spec": np.frombuffer(json.dumps(self.spec, sort_keys=True).encode(), np.uint8),
            },
        )

    @classmethod
    def load(cls, path: Path) -> CrossingTable:
        a = read_arrays(path)
        spec = json.loads(np.asarray(a["spec"], dtype=np.uint8).tobytes().decode())
        return cls(
            a["level"],
            a["src"],
            a["dst"],
            a["gap"],
            a["land"],
            a["flags"],
            a["era"],
            a["time"],
            a["month"],
            a["ok_months"],
            tuple(float(x) for x in a["speeds"]),
            tuple(float(x) for x in a["ells_m"]),
            spec,
        )


def _assemble(
    parts: list[tuple[LevelArcs, ArcTimes, float]],
    lines: CrossingLines | None,
    params: CrossingParams,
) -> dict[str, NDArray[Any]]:
    cols: dict[str, list[NDArray[Any]]] = {
        k: [] for k in ("level", "src", "dst", "gap", "land", "flags", "era", "time", "month", "ok")
    }
    for la, at, era in parts:
        assert lines is not None
        na = len(la.line)
        for d in (0, 1):
            src = lines.i[la.line] if d == 0 else lines.j[la.line]
            dst = lines.j[la.line] if d == 0 else lines.i[la.line]
            cols["level"].append(np.full(na, la.level, np.int16))
            cols["src"].append(src.astype(np.int32))
            cols["dst"].append(dst.astype(np.int32))
            cols["gap"].append(la.gap.astype(np.float32))
            cols["land"].append(la.land.astype(np.float32))
            cols["flags"].append(la.flags)
            cols["era"].append(np.full(na, era, np.float32))
            cols["time"].append(np.moveaxis(at.time[d], -1, 0).astype(np.float32))
            cols["month"].append(np.moveaxis(at.month[d], -1, 0))
            cols["ok"].append(np.moveaxis(at.ok_months[d], -1, 0))
    nel, nsp = len(params.ells_m), len(params.speeds)
    empty: dict[str, NDArray[Any]] = {
        "level": np.zeros(0, np.int16),
        "src": np.zeros(0, np.int32),
        "dst": np.zeros(0, np.int32),
        "gap": np.zeros(0, np.float32),
        "land": np.zeros(0, np.float32),
        "flags": np.zeros(0, np.uint8),
        "era": np.zeros(0, np.float32),
        "time": np.zeros((0, nel, nsp), np.float32),
        "month": np.zeros((0, nel, nsp), np.int8),
        "ok": np.zeros((0, nel, nsp), np.int8),
    }
    out: dict[str, NDArray[Any]] = {
        k: (np.concatenate(v) if v else empty[k]) for k, v in cols.items()
    }
    order = np.lexsort((out["dst"], out["src"], out["level"]))
    return {k: v[order] for k, v in out.items()}


def _concat(
    blocks: list[dict[str, NDArray[Any]]], params: CrossingParams
) -> dict[str, NDArray[Any]]:
    if not blocks:
        return _assemble([], None, params)
    out = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    order = np.lexsort((out["dst"], out["src"], out["level"]))
    return {k: v[order] for k, v in out.items()}


def _time_mode_lines(
    grid: BedGrid,
    nodes_unit: NDArray[np.float64],
    cand: NDArray[np.bool_],
    p: CrossingParams,
    radius: float,
    levels: list[int],
    seeds: tuple[tuple[float, float], ...],
    former: NDArray[np.bool_],
    owners: cKDTree | None = None,
) -> tuple[list[CrossingLines], dict[str, Any]]:
    """The lines of ``"time"`` mode in chunks, without the lines that are an arc at no
    level: the water of a level grows with the level (ocean and detached sea both
    grow), so a line's gap is smallest at the lowest level and largest at the highest;
    a line with more than ``gap_max_m`` of water at the lowest level or none at the
    highest is never an arc; land shrinks as water grows, so neither is a line with more
    than ``land_max_m`` of land at the highest level (exact, ``docs/p7-land.md`` §9.1 5,
    §9.7)."""
    lo, hi = candidate_pairs(nodes_unit, cand, p, radius)
    if not levels:
        return [], {"pairs": len(lo)}
    oc, de, _i = sea_masks(grid, float(min(levels)), seeds, former=former)
    w_lo = oc | de
    del oc, de, _i
    oc, de, _i = sea_masks(grid, float(max(levels)), seeds, former=former)
    w_hi = oc | de
    del oc, de, _i
    size = p.chunk_lines or max(len(lo), 1)
    chunks: list[CrossingLines] = []
    for a in range(0, len(lo), size):
        lines = lines_of_pairs(
            nodes_unit, lo[a : a + size], hi[a : a + size], grid, p, radius, owners
        )
        g_hi = line_gaps(lines, w_hi)
        keep = (
            (line_gaps(lines, w_lo) <= p.gap_max_m * (1 + 1e-12))
            & (g_hi > 0)
            & (lines.length - g_hi <= p.land_max_m * (1 + 1e-12))
        )
        chunks.append(lines.subset(keep))
    return [c for c in chunks if c.n_lines], {"pairs": len(lo)}


def build_crossings(
    grid: BedGrid,
    nodes_unit: NDArray[np.float64],
    edges: NDArray[np.int64],
    table: SeaLevelTable,
    fields: Mapping[float, EraField | None],
    params: CrossingParams | None = None,
    *,
    radius: float = 6_371_008.8,
    levels: Iterable[int] | None = None,
    former: NDArray[np.bool_] | None = None,
    seeds: tuple[tuple[float, float], ...] | None = None,
    on_level: Callable[[int, NDArray[np.bool_], NDArray[np.bool_]], None] | None = None,
    spec: dict[str, Any] | None = None,
    progress: Progress | None = None,
) -> CrossingTable:
    """The crossing arcs of ``levels`` (default: every table level), their era fields
    ``fields`` keyed by the cached levels (:data:`~eranshahr.sealevel.currents.ERA_LEVELS`;
    the level of each table level is :func:`~eranshahr.sealevel.currents.era_level`).
    ``former``: the sea at 0 m (ocean and marginal seas) as in the tables; ``on_level``
    receives each level's fine ocean and detached masks (e.g. the fishing belt)."""
    from eranshahr.sealevel.tables import MARGINAL_SEAS, OCEAN_SEED

    p = params or CrossingParams()
    seeds = seeds if seeds is not None else (OCEAN_SEED,)
    if former is None:
        former, _d, _i = sea_masks(grid, 0.0, (*seeds, *MARGINAL_SEAS.values()))
    cand = coastal_nodes(table, edges, order_free=p.coast_nodes == "all")
    lv = [int(x) for x in (levels if levels is not None else table.levels.tolist())]
    t0 = time.perf_counter()
    extra: dict[str, Any] = {}
    owners = (
        cKDTree(np.asarray(nodes_unit, dtype=np.float64)) if p.islet_land == "foreign" else None
    )
    if p.cap == "gap":
        chunks = [candidate_lines(nodes_unit, cand, grid, p, radius, owners)]
    else:
        chunks, extra = _time_mode_lines(
            grid, nodes_unit, cand, p, radius, lv, seeds, former, owners
        )
    n_lines = sum(c.n_lines for c in chunks)
    n_samples = sum(c.n_samples for c in chunks)
    if progress is not None:
        progress(
            f"{int(cand.sum())} coastal nodes, {n_lines} lines, {n_samples} samples "
            f"in {len(chunks)} chunk(s) ({time.perf_counter() - t0:.1f} s)"
        )
    eras = sorted(fields, reverse=True)
    era_of = {level: float(era_level(float(level), tuple(eras))) for level in lv}
    blocks: list[dict[str, NDArray[Any]]] = []
    for era in eras:
        lv_e = [level for level in lv if era_of[level] == era]
        if not lv_e:
            continue
        f = fields[era]
        by_chunk: list[list[LevelArcs]] = [[] for _ in chunks]
        for level in lv_e:
            t1 = time.perf_counter()
            oc, de, _inl = sea_masks(grid, float(level), seeds, former=former)
            if on_level is not None:
                on_level(level, oc, de)
            lf = table.land_fraction(level)
            n_arcs = n_und = 0
            for c, lines in enumerate(chunks):
                st = sample_states(lines, oc, de)
                la = level_arcs(lines, st, level, lf, f.cells if f else None, p)
                by_chunk[c].append(la)
                n_arcs += len(la.line)
                n_und += int(la.undetermined.sum())
            del oc, de, _inl
            if progress is not None:
                progress(
                    f"level {level:+d} m: {n_arcs} arcs, {n_und} undetermined "
                    f"({time.perf_counter() - t1:.1f} s)"
                )
        t1 = time.perf_counter()
        for c, lines in enumerate(chunks):
            times = arc_times(lines, by_chunk[c], f, p)
            block = _assemble(
                [(la, at, era) for la, at in zip(by_chunk[c], times, strict=True)], lines, p
            )
            if p.cap == "time":
                fastest = block["time"].reshape(len(block["time"]), -1).min(axis=1, initial=np.inf)
                keep = fastest <= p.time_store_max_s
                block = {k: v[keep] for k, v in block.items()}
            blocks.append(block)
            by_chunk[c] = []
        if progress is not None:
            progress(
                f"era {era:+g} m: times of {len(lv_e)} levels ({time.perf_counter() - t1:.1f} s)"
            )
    cols = _concat(blocks, p)
    full_spec = {
        "kind": "sea-crossings",
        "version": CROSSINGS_VERSION,
        "params": p.spec(),
        "levels": [min(lv), max(lv)] if lv else [],
        "eras": list(eras),
        "lines": n_lines,
        "samples": n_samples,
        **extra,
        **(spec or {}),
    }
    return CrossingTable(
        cols["level"],
        cols["src"],
        cols["dst"],
        cols["gap"],
        cols["land"],
        cols["flags"],
        cols["era"],
        cols["time"],
        cols["month"],
        cols["ok"],
        tuple(float(s) for s in p.speeds),
        tuple(float(e) for e in p.ells_m),
        full_spec,
    )


# ---------------------------------------------------------------------- line water


@dataclass(frozen=True, eq=False)
class LineWater:
    """Whether the 60" line of each node pair (``pairs`` ``(p, 2)``, ``i < j``, sorted)
    has water at each level (``water`` ``(levels, p)``): the samples of
    :func:`lines_of_pairs` on the level's ocean or detached sea, as the crossing table
    sees them (``docs/p7-sea.md``). The strait arcs of the walk table are meant for the
    pairs whose 60" line sees no water (:meth:`~eranshahr.sealevel.walk.WalkTable.strait_arcs`):
    a pair whose line sees water was judged by the crossing table (an arc, or none: too
    slow, an islet of a third node, too much land)."""

    levels: NDArray[np.int64]
    pairs: NDArray[np.int64]
    water: NDArray[np.bool_]
    spec: dict[str, Any] = field(default_factory=dict)

    def index(self, level: int) -> int:
        k = int(np.searchsorted(self.levels, int(level)))
        if not (0 <= k < len(self.levels)) or int(self.levels[k]) != int(level):
            raise KeyError(f"no line water for level {level}")
        return k

    def seen(self, level: int) -> NDArray[np.int64]:
        """``(s, 2)``: the pairs whose 60" line has water at ``level``."""
        out: NDArray[np.int64] = self.pairs[self.water[self.index(level)]]
        return out

    def save(self, path: Path) -> None:
        write_arrays(
            path,
            {
                "levels": self.levels,
                "pairs": self.pairs,
                "water": np.packbits(self.water, axis=1),
                "n_pairs": np.array([len(self.pairs)], dtype=np.int64),
                "spec": np.frombuffer(json.dumps(self.spec, sort_keys=True).encode(), np.uint8),
            },
        )

    @classmethod
    def load(cls, path: Path) -> LineWater:
        a = read_arrays(path)
        spec = json.loads(np.asarray(a["spec"], dtype=np.uint8).tobytes().decode())
        n = int(a["n_pairs"][0])
        water = np.unpackbits(a["water"], axis=1, count=n).astype(bool)
        return cls(
            np.asarray(a["levels"], dtype=np.int64),
            np.asarray(a["pairs"], dtype=np.int64),
            water,
            spec,
        )


def build_line_water(
    grid: BedGrid,
    nodes_unit: NDArray[np.float64],
    pairs: NDArray[np.int64],
    levels: Iterable[int],
    params: CrossingParams | None = None,
    *,
    radius: float = 6_371_008.8,
    former: NDArray[np.bool_] | None = None,
    seeds: tuple[tuple[float, float], ...] | None = None,
    spec: dict[str, Any] | None = None,
    progress: Progress | None = None,
) -> LineWater:
    """:class:`LineWater` of ``pairs`` at ``levels``, with the sea masks of
    :func:`build_crossings` (same ``former`` and ``seeds`` defaults) and its lines
    (``params.sample_m``)."""
    from eranshahr.sealevel.tables import MARGINAL_SEAS, OCEAN_SEED

    p = params or CrossingParams()
    seeds = seeds if seeds is not None else (OCEAN_SEED,)
    if former is None:
        former, _d, _i = sea_masks(grid, 0.0, (*seeds, *MARGINAL_SEAS.values()))
    pr = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    lo, hi = np.minimum(pr[:, 0], pr[:, 1]), np.maximum(pr[:, 0], pr[:, 1])
    order = np.lexsort((hi, lo))
    lo, hi = lo[order], hi[order]
    lines = lines_of_pairs(nodes_unit, lo.astype(np.int32), hi.astype(np.int32), grid, p, radius)
    lv = [int(x) for x in levels]
    water = np.zeros((len(lv), len(lo)), dtype=bool)
    t0 = time.perf_counter()
    for k, level in enumerate(lv):
        oc, de, _inl = sea_masks(grid, float(level), seeds, former=former)
        st = sample_states(lines, oc, de)
        water[k] = np.bincount(lines.line_of_sample, weights=st > 0, minlength=len(lo)) > 0
        if progress is not None:
            progress(
                f"line water {level:+d} m: {int(water[k].sum())} of {len(lo)} "
                f"({time.perf_counter() - t0:.0f} s)"
            )
    full = {"kind": "line-water", "version": CROSSINGS_VERSION, "sample_m": p.sample_m,
            **(spec or {})}  # fmt: skip
    return LineWater(np.asarray(lv, dtype=np.int64), np.stack([lo, hi], axis=1), water, full)
