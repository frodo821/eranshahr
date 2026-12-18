"""The correction problem built tile by tile, for grids too large to hold whole
(``docs/ocean-currents.md`` §5).

At 15" the globe has 3.7e9 fine cells: no fine array of it can be held. Every step of
the correction is either local to a computation cell and its neighbours, or a coarse
(per component) problem, so the fine data is only ever read tile by tile.

**Sea domain** (:func:`label_tile`, :func:`join_tiles`, :func:`tiled_sea_domain`): the
sea is the water below the level that is 4-connected to an open-ocean seed. Each tile's
"below" mask is labelled on its own (``scipy.ndimage.label``, deterministic); labels
that touch across a tile edge (the same 4-neighbour rule, and across the antimeridian on
a periodic grid) are joined by a connected-components pass over the edge pairs
(union-find on the labels only). The sea of a tile is then its labels joined to the
seed's label. Identical to :func:`~eranshahr.ocean.domain.sea_domain` on the whole grid
(tested; it is the same graph).

**Coarse system** (:func:`build_tile_part`, :func:`assemble`, :func:`build_coarse_system`):
a tile is a block of computation cells; its fine mask is read with a halo of one
computation cell on every side (wrapping in longitude on a periodic grid) and passed to
``build_water_grid`` unchanged (the halo's outer edges are artificial ``open`` edges,
which add nothing to the matrix). The tile keeps the components whose computation cell
is its own, identified by (computation cell, rank inside the cell): inside one
computation cell the ranks are by first fine cell in row-major order, the same locally
as in the whole grid. An opening is kept by the tile owning its minus (west/south)
component, so each is kept once; its width sums the same fine faces in the same order as
the whole-grid build. The global numbers are per-cell offsets plus ranks, the whole-grid
numbering. The matrix is bit-identical to the whole-grid one (tested, also periodic).

**Reference and coast terms** (``reference=`` of :func:`build_tile_part`;
:class:`TiledReference`): what :class:`~eranshahr.ocean.fill.ReferenceFiller` and the
right-hand side of :class:`~eranshahr.ocean.correction.CorrectionOperator` need from the
fine cells is linear in the reference values of the source cells, so each tile reduces
its fine cells to per-component sums once, for every month:

- a fine cell is *kept* where it is water, modern sea and its source cell is valid (in
  the reference's month ``valid_month``): the component's count, and per (component,
  source cell) the sums of the fine cells' east and north unit vectors (3-D), so that
  the mean 3-D vector of a component's kept cells is ``sum(E u_s + N v_s) / count``;
- a coast fragment of a kept sea-side cell adds ``L n_x``, ``L n_y`` to its (component,
  source cell) pair (``L Q0 . n = L (n_x u_s + n_y v_s)``); one of a filled cell (missing
  or new sea) adds ``L (n_x east + n_y north)`` to the component's 3-vector ``G``, since
  the filled value is the component's 3-D vector projected on the cell's plane.

Per month, the components' values are the means above (the others the harmonic
extension over the openings, as in ``ReferenceFiller``) and the coast sum is
``S_c = sum_pairs (L n_x u_s + L n_y v_s) + cval_c . G_c``. These sums are the same
terms as the whole-grid ones added in another order: equal to round-off, not bit for
bit (tested to relative 1e-12 on synthetic grids; real domains in the docs). Spherical
grids only (the global problem).
"""

from __future__ import annotations

import math
import resource
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

from eranshahr.ocean.reference import MonthlyCurrents
from eranshahr.ocean.watergrid import Boundary, PlanarGeometry, SphericalGeometry, build_water_grid

__all__ = [
    "CoarseSystem",
    "ReferenceSampler",
    "ReferenceTerms",
    "TileLabels",
    "TilePart",
    "TiledReference",
    "assemble",
    "assemble_files",
    "build_coarse_system",
    "build_tile_part",
    "build_tiled_system",
    "correction_matrix",
    "join_tiles",
    "label_tile",
    "merge_parts",
    "read_window",
    "resolved_matrix",
    "tile_blocks",
    "tiled_sea_domain",
]

type IntArray = NDArray[np.int64]
type FloatArray = NDArray[np.float64]
type Reader = Callable[[int, int, int, int], NDArray[Any]]


# ---------------------------------------------------------------------- sea domain


@dataclass(frozen=True, slots=True)
class TileLabels:
    """The labels of one tile's below-level mask: their number and the labels along the
    tile's west/east columns and south/north rows (0 = not below)."""

    n: int
    west: NDArray[np.int32]
    east: NDArray[np.int32]
    south: NDArray[np.int32]
    north: NDArray[np.int32]


def label_tile(below: NDArray[Any]) -> tuple[NDArray[np.int32], TileLabels]:
    """4-connected labels of a tile's below-level mask (``scipy.ndimage.label``, so the
    same mask always gets the same labels) and its edge labels."""
    lab, n = ndi.label(np.asarray(below, dtype=bool))
    lab = lab.astype(np.int32, copy=False)
    edges = TileLabels(
        int(n), lab[:, 0].copy(), lab[:, -1].copy(), lab[0, :].copy(), lab[-1, :].copy()
    )
    return lab, edges


def join_tiles(
    edges: dict[tuple[int, int], TileLabels],
    seed: tuple[int, int, int],
    *,
    periodic_x: bool = False,
) -> dict[tuple[int, int], NDArray[np.bool_]]:
    """Which labels of each tile (``(tile row, tile col)`` keys, rows northward) are sea:
    joined to the label ``seed = (tile row, tile col, label)`` through labels that touch
    across tile edges. Returns per tile a boolean array over its labels ``0..n`` (index 0,
    not below, is false)."""
    keys = sorted(edges)
    off: dict[tuple[int, int], int] = {}
    total = 0
    for k in keys:
        off[k] = total
        total += edges[k].n
    nrow = max(k[0] for k in keys) + 1
    ncol = max(k[1] for k in keys) + 1
    a_parts: list[IntArray] = []
    b_parts: list[IntArray] = []

    def pair(k1: tuple[int, int], la: NDArray[np.int32], k2: tuple[int, int], lb: Any) -> None:
        both = (la > 0) & (lb > 0)
        if both.any():
            a_parts.append(off[k1] + la[both].astype(np.int64) - 1)
            b_parts.append(off[k2] + lb[both].astype(np.int64) - 1)

    for r, c in keys:
        e = edges[(r, c)]
        if c + 1 < ncol:
            pair((r, c), e.east, (r, c + 1), edges[(r, c + 1)].west)
        elif periodic_x and ncol > 1:
            pair((r, c), e.east, (r, 0), edges[(r, 0)].west)
        elif periodic_x:  # one tile column: the tile joins itself across the edge
            pair((r, c), e.east, (r, c), e.west)
        if r + 1 < nrow:
            pair((r, c), e.north, (r + 1, c), edges[(r + 1, c)].south)
    a = np.concatenate(a_parts) if a_parts else np.zeros(0, np.int64)
    b = np.concatenate(b_parts) if b_parts else np.zeros(0, np.int64)
    g = sp.coo_matrix((np.ones(a.size, dtype=np.int8), (a, b)), shape=(total, total))
    _n, comp = connected_components(g.tocsr(), directed=False)
    sr, sc, sl = seed
    if sl <= 0:
        raise ValueError("the seed is not below the sea level")
    target = comp[off[(sr, sc)] + sl - 1]
    out: dict[tuple[int, int], NDArray[np.bool_]] = {}
    for k in keys:
        n = edges[k].n
        mask = np.zeros(n + 1, dtype=bool)
        mask[1:] = comp[off[k] : off[k] + n] == target
        out[k] = mask
    return out


def tile_blocks(n: int, size: int) -> list[tuple[int, int]]:
    """``[start, stop)`` ranges of ``size`` covering ``0..n``."""
    return [(a, min(a + size, n)) for a in range(0, n, size)]


def tiled_sea_domain(
    read_below: Reader,
    shape: tuple[int, int],
    seed: tuple[int, int],
    tile: tuple[int, int],
    *,
    periodic_x: bool = False,
) -> NDArray[np.bool_]:
    """The sea (below-level cells 4-connected to the fine cell ``seed = (row, col)``) of a
    grid of ``shape`` whose below-level mask is read by ``read_below(r0, r1, c0, c1)``,
    decided tile by tile (``tile`` fine rows/cols). Returns the whole mask (for grids that
    fit in memory; the global run writes the tiles instead)."""
    ny, nx = shape
    rows, cols = tile_blocks(ny, tile[0]), tile_blocks(nx, tile[1])
    edges: dict[tuple[int, int], TileLabels] = {}
    seed_label = None
    for i, (r0, r1) in enumerate(rows):
        for j, (c0, c1) in enumerate(cols):
            lab, e = label_tile(read_below(r0, r1, c0, c1))
            edges[(i, j)] = e
            if r0 <= seed[0] < r1 and c0 <= seed[1] < c1:
                seed_label = (i, j, int(lab[seed[0] - r0, seed[1] - c0]))
    if seed_label is None:
        raise ValueError(f"seed {seed} outside the grid {shape}")
    sea_labels = join_tiles(edges, seed_label, periodic_x=periodic_x)
    out = np.zeros(shape, dtype=bool)
    for i, (r0, r1) in enumerate(rows):
        for j, (c0, c1) in enumerate(cols):
            lab, _e = label_tile(read_below(r0, r1, c0, c1))
            out[r0:r1, c0:c1] = sea_labels[(i, j)][lab]
    return out


# ---------------------------------------------------------------------- coarse system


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


def resolved_matrix(system: CoarseSystem, resolved: NDArray[np.bool_], ell: float) -> sp.csc_matrix:
    """:func:`correction_matrix` of the system restricted to the ``resolved`` components
    (whole water bodies: no opening joins a resolved and an unresolved component), in
    their order: the matrix of the water grid without the unresolved bodies."""
    keep = np.asarray(resolved, dtype=bool)
    new = np.cumsum(keep) - 1
    sel = keep[system.op_i]
    if not np.array_equal(sel, keep[system.op_j]):
        raise ValueError("an opening joins a resolved and an unresolved component")
    sub = CoarseSystem(
        int(keep.sum()),
        system.comp_cell[keep],
        system.area[keep],
        new[system.op_i[sel]],
        new[system.op_j[sel]],
        system.op_axis[sel],
        system.op_width[sel],
        system.op_dist[sel],
    )
    return correction_matrix(sub, ell)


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


def read_window(read: Reader, r0: int, r1: int, c0: int, c1: int, nx: int) -> NDArray[Any]:
    """``read(r0, r1, c0, c1)`` for a column range that may leave ``0..nx`` (a periodic
    grid): the pieces are read wrapped and joined west to east."""
    if c0 >= 0 and c1 <= nx:
        return np.asarray(read(r0, r1, c0, c1))
    parts = []
    c = c0
    while c < c1:
        base = math.floor(c / nx) * nx
        stop = min(c1, base + nx)
        parts.append(np.asarray(read(r0, r1, c - base, stop - base)))
        c = stop
    return np.concatenate(parts, axis=1)


@dataclass(frozen=True, slots=True)
class ReferenceSampler:
    """The source grid of a reference (``MonthlyCurrents``) as needed by the tiles: the
    axes, the valid source cells of ``valid_month`` and whether longitudes wrap (a source
    around the globe). Fine cells take the source cell containing their centre, as
    :func:`~eranshahr.ocean.reference.sample_reference` (plus the wrap when set)."""

    lon: FloatArray
    lat: FloatArray
    valid: NDArray[np.bool_]
    wrap_lon: bool = False

    @classmethod
    def of(
        cls, ref: MonthlyCurrents, valid_month: int, *, wrap_lon: bool = False
    ) -> ReferenceSampler:
        if wrap_lon:
            step = float(np.diff(ref.lon).mean())
            if abs(step * ref.lon.size - 360.0) > 1e-6 * 360.0:
                raise ValueError("wrap_lon needs a source that goes around the globe")
        return cls(ref.lon, ref.lat, ref.valid(valid_month), wrap_lon)

    def _cells(
        self, x: FloatArray, axis: FloatArray, wrap: bool
    ) -> tuple[IntArray, NDArray[np.bool_]]:
        if axis.size == 1:
            return np.zeros(x.size, dtype=np.int64), np.ones(x.size, dtype=bool)
        step = float(np.diff(axis).mean())
        idx = np.floor((x - axis[0]) / step + 0.5).astype(np.int64)
        if wrap:
            return np.mod(idx, axis.size), np.ones(x.size, dtype=bool)
        inside = (idx >= 0) & (idx < axis.size)
        return np.clip(idx, 0, axis.size - 1), inside

    def columns(self, lon: FloatArray) -> tuple[IntArray, NDArray[np.bool_]]:
        return self._cells(np.asarray(lon, dtype=np.float64), self.lon, self.wrap_lon)

    def rows(self, lat: FloatArray) -> tuple[IntArray, NDArray[np.bool_]]:
        return self._cells(np.asarray(lat, dtype=np.float64), self.lat, False)


@dataclass(frozen=True, slots=True)
class TilePart:
    """What one tile contributes (local arrays, global identifiers: computation cell and
    rank); see :func:`assemble`."""

    cell: IntArray
    rank: IntArray
    own_cell: IntArray
    own_rank: IntArray
    area: FloatArray
    op_i: IntArray
    op_j: IntArray
    op_axis: IntArray
    op_width: FloatArray
    op_dist: FloatArray
    ref: dict[str, NDArray[Any]] | None
    seconds: float
    fine_cells: int


def _basis_cols_rows(lon: FloatArray, lat: FloatArray) -> tuple[FloatArray, ...]:
    lam, phi = np.radians(lon), np.radians(lat)
    return np.sin(lam), np.cos(lam), np.sin(phi), np.cos(phi)


def build_tile_part(
    read_sea: Reader,
    shape: tuple[int, int],
    geometry: Any,
    factor: int | tuple[int, int],
    block: tuple[int, int, int, int],
    *,
    periodic_x: bool = False,
    read_modern: Reader | None = None,
    reference: ReferenceSampler | None = None,
) -> TilePart:
    """One tile: the computation cells ``block = (r0, r1, c0, c1)`` (coarse rows/cols) of
    a fine mask of ``shape`` read by ``read_sea`` (module docstring). With ``reference``
    (and ``read_modern``, the modern sea), also its reference and coast terms."""
    t0 = time.perf_counter()
    ky, kx = (factor, factor) if isinstance(factor, int) else factor
    ny, nx = shape
    nyc, nxc = ny // ky, nx // kx
    r0, r1, c0, c1 = block
    hr0, hr1 = max(r0 - 1, 0), min(r1 + 1, nyc)
    if periodic_x:
        hc0, hc1 = c0 - 1, c1 + 1
    else:
        hc0, hc1 = max(c0 - 1, 0), min(c1 + 1, nxc)
    win = (hr0 * ky, hr1 * ky, hc0 * kx, hc1 * kx)
    mask = np.asarray(read_window(read_sea, *win, nx), dtype=bool)
    sub = _sub_geometry(geometry, hr0 * ky, hc0 * kx)
    g = build_water_grid(mask, sub, factor=(ky, kx), boundary=Boundary())
    lnxc = hc1 - hc0
    lr, lc = np.divmod(g.comp_cell, lnxc)
    grow, gcol_raw = lr + hr0, lc + hc0
    gcell = grow * nxc + np.mod(gcol_raw, nxc)
    own = (grow >= r0) & (grow < r1) & (gcol_raw >= c0) & (gcol_raw < c1)
    start = np.searchsorted(g.comp_cell, g.comp_cell, side="left")
    rank = np.arange(g.n) - start
    op = g.openings
    keep = own[op.i]
    ref_terms = None
    if reference is not None:
        if not isinstance(geometry, SphericalGeometry):
            raise TypeError("the tiled reference terms need a spherical grid")
        if read_modern is None:
            raise ValueError("reference terms need read_modern (the modern sea)")
        modern = np.asarray(read_window(read_modern, *win, nx), dtype=bool)
        ref_terms = _reference_terms(g, sub, own, modern, reference)
    return TilePart(
        cell=gcell,
        rank=rank,
        own_cell=gcell[own],
        own_rank=rank[own],
        area=g.area[own],
        op_i=op.i[keep],
        op_j=op.j[keep],
        op_axis=op.axis[keep],
        op_width=op.width[keep],
        op_dist=op.dist[keep],
        ref=ref_terms,
        seconds=time.perf_counter() - t0,
        fine_cells=int(mask.size),
    )


def _pair_sums(
    comp: IntArray, src: IntArray, weights: Sequence[FloatArray], nsrc: int
) -> tuple[IntArray, IntArray, list[FloatArray]]:
    """Sums of ``weights`` per distinct ``(comp, src)`` pair."""
    if comp.size == 0:
        return comp, src, [np.zeros(0) for _ in weights]
    key = comp * nsrc + src
    uniq, inv = np.unique(key, return_inverse=True)
    inv = inv.ravel()
    sums = [np.bincount(inv, weights=w, minlength=uniq.size) for w in weights]
    return uniq // nsrc, uniq % nsrc, sums


def _reference_terms(
    g: Any,
    sub: SphericalGeometry,
    own: NDArray[np.bool_],
    modern: NDArray[np.bool_],
    ref: ReferenceSampler,
) -> dict[str, NDArray[Any]]:
    ny_l, nx_l = g.shape
    if g.n == 0:
        z, zi = np.zeros(0), np.zeros(0, np.int64)
        return {
            "count": z, "fill_comp": zi, "fill_src": zi, "fill_e": np.zeros((0, 2)),
            "fill_n": np.zeros((0, 3)), "coast_comp": zi, "coast_src": zi, "coast_x": z,
            "coast_y": z, "coast_xx": z, "coast_xy": z, "coast_yy": z, "g": np.zeros((0, 3)),
            "cl": np.zeros((0, 2)), "gx": np.zeros((0, 3)), "gy": np.zeros((0, 3)),
        }  # fmt: skip
    lon_c, lat_c = sub.centres(ny_l, nx_l)
    ix, okx = ref.columns(lon_c)
    iy, oky = ref.rows(lat_c)
    nlon = ref.lon.size
    nsrc = nlon * ref.lat.size
    sl, cl, sp_, cp = _basis_cols_rows(lon_c, lat_c)
    comp = g.component
    ownf = (comp >= 0) & own[np.maximum(comp, 0)]
    rr, cc = np.nonzero(ownf)
    valid = oky[rr] & okx[cc] & ref.valid[iy[rr], ix[cc]]
    kept_cells = valid & modern[rr, cc]
    kept = np.zeros((ny_l, nx_l), dtype=bool)
    kept[rr[kept_cells], cc[kept_cells]] = True
    rk, ck = rr[kept_cells], cc[kept_cells]
    c_k = comp[rk, ck].astype(np.int64)
    s_k = iy[rk] * nlon + ix[ck]
    # east (-sin l, cos l, 0), north (-sin p cos l, -sin p sin l, cos p)
    e0, e1 = -sl[ck], cl[ck]
    n0, n1, n2 = -sp_[rk] * cl[ck], -sp_[rk] * sl[ck], cp[rk]
    fc, fs, fsum = _pair_sums(c_k, s_k, [e0, e1, n0, n1, n2], nsrc)
    count = np.bincount(c_k, minlength=g.n).astype(np.float64)
    # coast fragments of own components
    co = g.coast
    oc = own[co.comp]
    cell, comp_c = co.cell[oc], co.comp[oc].astype(np.int64)
    length, nrm = co.length[oc], co.normal[oc]
    r_c, c_c = np.divmod(cell, nx_l)
    kc = kept[r_c, c_c]
    nx_, ny_ = nrm[:, 0], nrm[:, 1]
    lx, ly = length * nx_, length * ny_
    # second moments for the component gradient (sum of L n_a (Q0 . n) per axis a)
    lxx, lxy, lyy = lx * nx_, lx * ny_, ly * ny_
    cc_, cs_, csum = _pair_sums(
        comp_c[kc],
        iy[r_c[kc]] * nlon + ix[c_c[kc]],
        [lx[kc], ly[kc], lxx[kc], lxy[kc], lyy[kc]],
        nsrc,
    )
    f = ~kc
    rf, cf = r_c[f], c_c[f]
    ex, ey = -sl[cf], cl[cf]  # east (x, y, 0)
    nx3, ny3, nz3 = -sp_[rf] * cl[cf], -sp_[rf] * sl[cf], cp[rf]  # north

    def per_comp(a: FloatArray, b: FloatArray) -> FloatArray:
        """Per component: sum of ``a east + b north`` (3-vectors) over filled fragments."""
        w = (a * ex + b * nx3, a * ey + b * ny3, b * nz3)
        return np.stack([np.bincount(comp_c[f], weights=x, minlength=g.n) for x in w], axis=1)

    gvec = per_comp(lx[f], ly[f])
    gxv = per_comp(lxx[f], lxy[f])
    gyv = per_comp(lxy[f], lyy[f])
    clv = np.stack(
        [
            np.bincount(comp_c, weights=length * np.abs(nx_), minlength=g.n),
            np.bincount(comp_c, weights=length * np.abs(ny_), minlength=g.n),
        ],
        axis=1,
    )
    return {
        "count": count,
        "fill_comp": fc,
        "fill_src": fs,
        "fill_e": np.stack(fsum[:2], axis=1),
        "fill_n": np.stack(fsum[2:], axis=1),
        "coast_comp": cc_,
        "coast_src": cs_,
        "coast_x": csum[0],
        "coast_y": csum[1],
        "coast_xx": csum[2],
        "coast_xy": csum[3],
        "coast_yy": csum[4],
        "g": gvec,
        "cl": clv,
        "gx": gxv,
        "gy": gyv,
    }


@dataclass(frozen=True, slots=True)
class ReferenceTerms:
    """Per component (global numbering): the kept-cell ``count`` and the fill-vector
    3-vector ``g``; the (component, source cell) pairs of the kept cells' east sums
    ``fill_e`` (east-vector x, y) and north sums ``fill_n`` (x, y, z), and of the kept
    coast fragments' ``coast_x``/``coast_y`` (``L n``) and second moments
    ``coast_xx``/``coast_xy``/``coast_yy`` (``L n_a n_b``). Per component also ``cl``
    (``sum L |n_x|``, ``sum L |n_y|`` over all its coast fragments) and the filled
    fragments' 3-vectors ``gx``, ``gy`` (``sum L n_a (n_x east + n_y north)``), for the
    component gradient (:meth:`TiledReference.component_velocity`). Source cells are flat
    indices ``row * nlon + col`` of the reference grid."""

    count: FloatArray
    g: FloatArray
    fill_comp: IntArray
    fill_src: IntArray
    fill_e: FloatArray
    fill_n: FloatArray
    coast_comp: IntArray
    coast_src: IntArray
    coast_x: FloatArray
    coast_y: FloatArray
    coast_xx: FloatArray
    coast_xy: FloatArray
    coast_yy: FloatArray
    cl: FloatArray
    gx: FloatArray
    gy: FloatArray


def assemble(
    parts: Sequence[TilePart], shape: tuple[int, int], factor: Any
) -> tuple[CoarseSystem, ReferenceTerms | None]:
    """The global system (and reference terms, if the parts have them) from the tiles'
    parts (any order)."""
    ky, kx = (factor, factor) if isinstance(factor, int) else factor
    ncell = (shape[0] // ky) * (shape[1] // kx)
    counts = np.zeros(ncell, dtype=np.int64)
    for p in parts:
        np.add.at(counts, p.own_cell, 1)
    offset = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n = int(counts.sum())
    comp_cell = np.zeros(n, dtype=np.int64)
    area = np.zeros(n)
    oi, oj, oa, ow, od = [], [], [], [], []
    has_ref = bool(parts) and parts[0].ref is not None
    count = np.zeros(n)
    gvec = np.zeros((n, 3))
    gxv = np.zeros((n, 3))
    gyv = np.zeros((n, 3))
    clv = np.zeros((n, 2))
    lists: dict[str, list[NDArray[Any]]] = {
        k: []
        for k in (
            "fill_comp",
            "fill_src",
            "fill_e",
            "fill_n",
            "coast_comp",
            "coast_src",
            "coast_x",
            "coast_y",
            "coast_xx",
            "coast_xy",
            "coast_yy",
        )
    }
    for p in parts:
        gid = offset[p.cell] + p.rank
        own_id = offset[p.own_cell] + p.own_rank
        comp_cell[own_id] = p.own_cell
        area[own_id] = p.area
        oi.append(gid[p.op_i])
        oj.append(gid[p.op_j])
        oa.append(p.op_axis)
        ow.append(p.op_width)
        od.append(p.op_dist)
        if has_ref:
            assert p.ref is not None
            r = p.ref
            count += np.bincount(gid, weights=r["count"], minlength=n)
            for d in range(3):
                gvec[:, d] += np.bincount(gid, weights=r["g"][:, d], minlength=n)
                gxv[:, d] += np.bincount(gid, weights=r["gx"][:, d], minlength=n)
                gyv[:, d] += np.bincount(gid, weights=r["gy"][:, d], minlength=n)
            for d in range(2):
                clv[:, d] += np.bincount(gid, weights=r["cl"][:, d], minlength=n)
            for k in lists:
                v = r[k]
                lists[k].append(gid[v] if k in ("fill_comp", "coast_comp") else v)
    op_i = np.concatenate(oi) if oi else np.zeros(0, np.int64)
    op_j = np.concatenate(oj) if oj else np.zeros(0, np.int64)
    op_a = np.concatenate(oa) if oa else np.zeros(0, np.int64)
    order = np.lexsort((op_a, op_j, op_i))
    system = CoarseSystem(
        n=n,
        comp_cell=comp_cell,
        area=area,
        op_i=op_i[order],
        op_j=op_j[order],
        op_axis=op_a[order],
        op_width=np.concatenate(ow)[order] if ow else np.zeros(0),
        op_dist=np.concatenate(od)[order] if od else np.zeros(0),
        stats={
            "tiles": len(parts),
            "max_tile_fine_cells": max((p.fine_cells for p in parts), default=0),
            "tile_seconds": [p.seconds for p in parts],
        },
    )
    terms = None
    if has_ref:
        cat = {k: np.concatenate(v) for k, v in lists.items()}
        terms = ReferenceTerms(count=count, g=gvec, cl=clv, gx=gxv, gy=gyv, **cat)
    return system, terms


PER_COMP: tuple[str, ...] = ("count", "g", "cl", "gx", "gy")
"""Per-component reference terms of a part."""
PAIR_FILL: tuple[str, ...] = ("fill_comp", "fill_src", "fill_e", "fill_n")
PAIR_COAST: tuple[str, ...] = (
    "coast_comp", "coast_src", "coast_x", "coast_y", "coast_xx", "coast_xy", "coast_yy",
)  # fmt: skip


def merge_parts(parts: Sequence[TilePart]) -> dict[str, NDArray[Any]]:
    """Several tiles' parts as one part's flat arrays (local indices offset per part;
    reference terms prefixed ``ref_``), for :func:`assemble_files`."""
    out: dict[str, list[NDArray[Any]]] = {}
    off = 0

    def add(k: str, v: Any) -> None:
        out.setdefault(k, []).append(np.asarray(v))

    for p in parts:
        add("cell", p.cell)
        add("rank", p.rank)
        add("own_cell", p.own_cell)
        add("own_rank", p.own_rank)
        add("area", p.area)
        add("op_i", p.op_i + off)
        add("op_j", p.op_j + off)
        add("op_axis", p.op_axis)
        add("op_width", p.op_width)
        add("op_dist", p.op_dist)
        assert p.ref is not None
        for k in PER_COMP + PAIR_FILL + PAIR_COAST:
            v = p.ref[k]
            add("ref_" + k, v + off if k in ("fill_comp", "coast_comp") else v)
        off += p.cell.size
    return {k: np.concatenate(v) for k, v in out.items()}


def assemble_files(
    files: Sequence[Any], shape: tuple[int, int], factor: int
) -> tuple[CoarseSystem, ReferenceTerms]:
    """:func:`assemble` of parts stored as :func:`merge_parts` arrays (``.npz`` files,
    each with a ``.json`` of its array sizes ``{"sizes": {...}}``), read one at a time
    into preallocated arrays: no list of all parts is held. Same arithmetic as
    :func:`assemble` with the parts in the files' order."""
    import json
    from pathlib import Path

    paths = [Path(f) for f in files]
    sizes = [json.loads(f.with_suffix(".json").read_text())["sizes"] for f in paths]
    nyc, nxc = shape[0] // factor, shape[1] // factor
    counts = np.zeros(nyc * nxc, dtype=np.int64)
    for f in paths:
        with np.load(f) as z:
            np.add.at(counts, z["own_cell"], 1)
    offset = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n = int(counts.sum())
    nop = sum(s["op_i"] for s in sizes)
    nfill = sum(s["ref_fill_comp"] for s in sizes)
    ncoast = sum(s["ref_coast_comp"] for s in sizes)
    comp_cell = np.zeros(n, dtype=np.int64)
    area = np.zeros(n)
    ops: dict[str, NDArray[Any]] = {
        "op_i": np.zeros(nop, np.int64), "op_j": np.zeros(nop, np.int64),
        "op_axis": np.zeros(nop, np.int64), "op_width": np.zeros(nop), "op_dist": np.zeros(nop),
    }  # fmt: skip
    per: dict[str, NDArray[Any]] = {
        "count": np.zeros(n), "g": np.zeros((n, 3)), "cl": np.zeros((n, 2)),
        "gx": np.zeros((n, 3)), "gy": np.zeros((n, 3)),
    }  # fmt: skip
    pairs: dict[str, NDArray[Any]] = {}
    for k, total in [(k, nfill) for k in PAIR_FILL] + [(k, ncoast) for k in PAIR_COAST]:
        width = {"fill_e": 2, "fill_n": 3}.get(k)
        dtype = np.int64 if k.endswith(("comp", "src")) else np.float64
        pairs[k] = np.zeros((total, width) if width else (total,), dtype=dtype)
    po = fo = co = 0
    for f in paths:
        with np.load(f) as z:
            gid = offset[z["cell"]] + z["rank"]
            own_id = offset[z["own_cell"]] + z["own_rank"]
            comp_cell[own_id] = z["own_cell"]
            area[own_id] = z["area"]
            m = z["op_i"].size
            ops["op_i"][po : po + m] = gid[z["op_i"]]
            ops["op_j"][po : po + m] = gid[z["op_j"]]
            for k in ("op_axis", "op_width", "op_dist"):
                ops[k][po : po + m] = z[k]
            po += m
            for k in PER_COMP:
                v = z["ref_" + k]
                if v.ndim == 1:
                    per[k] += np.bincount(gid, weights=v, minlength=n)
                else:
                    for c in range(v.shape[1]):
                        per[k][:, c] += np.bincount(gid, weights=v[:, c], minlength=n)
            m2 = z["ref_fill_comp"].size
            for k in PAIR_FILL:
                v = z["ref_" + k]
                pairs[k][fo : fo + m2] = gid[v] if k == "fill_comp" else v
            fo += m2
            m3 = z["ref_coast_comp"].size
            for k in PAIR_COAST:
                v = z["ref_" + k]
                pairs[k][co : co + m3] = gid[v] if k == "coast_comp" else v
            co += m3
    order = np.lexsort((ops["op_axis"], ops["op_j"], ops["op_i"]))
    for k in ops:
        ops[k] = ops[k][order]
    system = CoarseSystem(
        n=n,
        comp_cell=comp_cell,
        area=area,
        op_i=ops["op_i"],
        op_j=ops["op_j"],
        op_axis=ops["op_axis"],
        op_width=ops["op_width"],
        op_dist=ops["op_dist"],
    )
    return system, ReferenceTerms(**per, **pairs)


def _blocks(
    shape: tuple[int, int], factor: Any, tile: tuple[int, int]
) -> list[tuple[int, int, int, int]]:
    ky, kx = (factor, factor) if isinstance(factor, int) else factor
    ny, nx = shape
    if ny % ky or nx % kx:
        raise ValueError(f"factor {(ky, kx)} must divide the shape {shape}")
    return [
        (r0, r1, c0, c1)
        for r0, r1 in tile_blocks(ny // ky, tile[0])
        for c0, c1 in tile_blocks(nx // kx, tile[1])
    ]


def build_coarse_system(
    read_mask: Reader,
    shape: tuple[int, int],
    geometry: Any,
    factor: int | tuple[int, int],
    tile: tuple[int, int],
    *,
    periodic_x: bool = False,
) -> CoarseSystem:
    """The coarse system of the fine mask of ``shape`` (read by ``read_mask``) with
    computation cells of ``factor`` fine cells, built in tiles of ``tile`` computation
    cells (rows, cols). The grid's north/south (and, unless ``periodic_x``, west/east)
    edges are ``open``."""
    t_all = time.perf_counter()
    parts = [
        build_tile_part(read_mask, shape, geometry, factor, b, periodic_x=periodic_x)
        for b in _blocks(shape, factor, tile)
    ]
    system, _ = assemble(parts, shape, factor)
    system.stats["seconds"] = time.perf_counter() - t_all
    system.stats["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    return system


def build_tiled_system(
    read_sea: Reader,
    read_modern: Reader,
    shape: tuple[int, int],
    geometry: SphericalGeometry,
    factor: int | tuple[int, int],
    tile: tuple[int, int],
    reference: ReferenceSampler,
    *,
    periodic_x: bool = False,
) -> tuple[CoarseSystem, ReferenceTerms]:
    """:func:`build_coarse_system` with the reference and coast terms (module
    docstring)."""
    t_all = time.perf_counter()
    parts = [
        build_tile_part(
            read_sea,
            shape,
            geometry,
            factor,
            b,
            periodic_x=periodic_x,
            read_modern=read_modern,
            reference=reference,
        )
        for b in _blocks(shape, factor, tile)
    ]
    system, terms = assemble(parts, shape, factor)
    assert terms is not None
    system.stats["seconds"] = time.perf_counter() - t_all
    system.stats["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    return system, terms


class TiledReference:
    """The reference fill and the coast sums of a tiled system (module docstring): the
    coarse counterpart of :class:`~eranshahr.ocean.fill.ReferenceFiller` and of the
    right-hand side of :class:`~eranshahr.ocean.correction.CorrectionOperator`."""

    def __init__(self, system: CoarseSystem, terms: ReferenceTerms) -> None:
        self.system = system
        self.terms = terms
        n = system.n
        known = terms.count > 0
        g = sp.coo_matrix(
            (np.ones(system.op_i.size, dtype=np.int8), (system.op_i, system.op_j)), shape=(n, n)
        )
        _k, bodies = connected_components(g.tocsr(), directed=False)
        body_known = np.zeros(int(bodies.max()) + 1 if n else 0, dtype=bool)
        body_known[bodies[known]] = True
        self.resolved: NDArray[np.bool_] = body_known[bodies] if n else np.zeros(0, bool)
        self.known = known
        self._kidx = np.flatnonzero(known)
        self._uidx = np.flatnonzero(self.resolved & ~known)
        self._lu: Any = None
        if self._uidx.size:
            i, j = system.op_i, system.op_j
            wgt = system.op_width / system.op_dist
            lap = sp.coo_matrix(
                (
                    np.concatenate([wgt, wgt, -wgt, -wgt]),
                    (np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i])),
                ),
                shape=(n, n),
            ).tocsr()
            rows = lap[self._uidx]
            self._lu = spla.splu(rows[:, self._uidx].tocsc())
            self._a_uk = rows[:, self._kidx]

    def fill(self, u_src: Any, v_src: Any) -> FloatArray:
        """The 3-D reference vector of every component (``(n, 3)``; NaN unresolved) for a
        month's source values (flat ``(nlat * nlon,)`` arrays)."""
        t = self.terms
        n = self.system.n
        u = np.asarray(u_src, dtype=np.float64)
        v = np.asarray(v_src, dtype=np.float64)
        uf, vf = u[t.fill_src], v[t.fill_src]
        if not (np.isfinite(uf).all() and np.isfinite(vf).all()):
            raise ValueError("a source cell marked valid has a non-finite value")
        w = [
            t.fill_e[:, 0] * uf + t.fill_n[:, 0] * vf,
            t.fill_e[:, 1] * uf + t.fill_n[:, 1] * vf,
            t.fill_n[:, 2] * vf,
        ]
        cval = np.full((n, 3), np.nan)
        k = self.known
        for d in range(3):
            s = np.bincount(t.fill_comp, weights=w[d], minlength=n)
            cval[k, d] = s[k] / t.count[k]
        if self._lu is not None:
            known_vals = cval[self._kidx]
            for d in range(3):
                cval[self._uidx, d] = self._lu.solve(-(self._a_uk @ known_vals[:, d]))
        return cval

    def coast_sum(self, u_src: Any, v_src: Any, cval: FloatArray) -> FloatArray:
        """``sum_f L_f (Q0_f . n_f)`` per component (0 on unresolved components)."""
        t = self.terms
        n = self.system.n
        u = np.asarray(u_src, dtype=np.float64)
        v = np.asarray(v_src, dtype=np.float64)
        s = np.bincount(
            t.coast_comp,
            weights=t.coast_x * u[t.coast_src] + t.coast_y * v[t.coast_src],
            minlength=n,
        )
        filled = (np.nan_to_num(cval) * t.g).sum(axis=1)
        out: FloatArray = np.where(self.resolved, s + filled, 0.0)
        return out

    def coast_moments(self, u_src: Any, v_src: Any, cval: FloatArray) -> FloatArray:
        """``sum_f L_f n_{f,a} (Q0_f . n_f)`` per component and axis ``a`` (``(n, 2)``):
        the coast part of :meth:`~eranshahr.ocean.correction.Correction.component_gradient`
        (whose coast gradient is ``-Q0 . n``)."""
        t = self.terms
        n = self.system.n
        u = np.asarray(u_src, dtype=np.float64)[t.coast_src]
        v = np.asarray(v_src, dtype=np.float64)[t.coast_src]
        c = np.nan_to_num(cval)
        out = np.zeros((n, 2))
        out[:, 0] = np.bincount(
            t.coast_comp, weights=t.coast_xx * u + t.coast_xy * v, minlength=n
        ) + (c * t.gx).sum(axis=1)
        out[:, 1] = np.bincount(
            t.coast_comp, weights=t.coast_xy * u + t.coast_yy * v, minlength=n
        ) + (c * t.gy).sum(axis=1)
        return out

    def component_gradient(
        self, phi: FloatArray, moments: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """The component gradient estimate (east, north; m/s) of
        :meth:`~eranshahr.ocean.correction.Correction.component_gradient` from ``phi`` on
        every component (``(n,)``; 0 on unresolved ones) and :meth:`coast_moments`."""
        s, t = self.system, self.terms
        n = s.n
        grad = (phi[s.op_j] - phi[s.op_i]) / s.op_dist
        out = []
        for axis in (0, 1):
            sel = s.op_axis == axis
            w = s.op_width[sel]
            num = np.zeros(n)
            den = np.zeros(n)
            for side in (s.op_i[sel], s.op_j[sel]):
                num += np.bincount(side, weights=w * grad[sel], minlength=n)
                den += np.bincount(side, weights=w, minlength=n)
            num -= moments[:, axis]
            den += t.cl[:, axis]
            out.append(np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0))
        return out[0], out[1]
