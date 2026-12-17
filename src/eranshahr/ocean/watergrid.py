"""The water grid of the current-correction solver (``docs/ocean-currents.md`` §3 ①②).

A fine land/sea mask (``water[r, c]``, rows growing **northward**, columns eastward) is
grouped into computation cells of ``ky x kx`` fine cells. Inside each computation cell
the water is split into its edge-connected (4-neighbour) components, and **each
component is one unknown** ``i``:

- ``A_i``: the summed area of its fine water cells;
- openings: for each pair of components ``(i, j)`` of edge-neighbouring computation
  cells, ``W_ij`` is the summed length of the fine faces with water on both sides
  (``W_ij = W_ji``), ``d_ij`` the distance between the computation-cell centres normal
  to the shared face;
- coast fragments ``f``: every fine face between water and land (inside a computation
  cell or on its edge, and the outer edge of the grid where it is declared ``coast``),
  with its length ``L_f``, the unit normal from sea to land and the sea-side fine cell
  (where the reference flow is read);
- outer open faces: the fine faces on an outer edge declared ``open`` (an artificial
  boundary of a small domain: ``d phi / dn = 0``, the reference flow passes through
  unchanged), recorded apart from the coast.

An opening is never counted as coast and vice versa. Two openings of one computation
cell (say on its west and east edges) are joined only if water connects them inside the
cell: a channel blocked by an isthmus inside one cell gives two components and no direct
link (:meth:`WaterGrid.connectivity_preserved` checks that the coarse water bodies are
exactly the fine ones).

Using ``W_ij / d_ij`` for partly-wet cells is an approximation (bends and narrowings of a
channel inside a cell are not seen); ``factor=1`` solves on the fine grid directly.

The metric comes from a geometry: :class:`PlanarGeometry` (metres, for the synthetic
tests) or :class:`SphericalGeometry` (a lon/lat grid on a sphere: exact cell areas,
face lengths at the face latitude, optionally periodic in longitude). Normals and
velocity components are local (east, north).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

__all__ = [
    "EARTH_RADIUS",
    "Boundary",
    "Geometry",
    "PlanarGeometry",
    "SphericalGeometry",
    "WaterGrid",
    "build_water_grid",
]

EARTH_RADIUS: Final = 6_371_008.8
"""Mean Earth radius (m), as in :mod:`eranshahr.data.water`."""

type Side = Literal["coast", "open"]
type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]


class Geometry(Protocol):
    """Metric of a fine grid of ``ny`` rows (northward) and ``nx`` columns."""

    def cell_area(self, ny: int) -> FloatArray:
        """Area (m^2) of a fine cell in each row, shape ``(ny,)``."""
        ...

    def ew_face(self, ny: int) -> FloatArray:
        """Length (m) of a face normal to x (west/east face) in each row, ``(ny,)``."""
        ...

    def ns_face(self, ny: int) -> FloatArray:
        """Length (m) of a face normal to y at each row boundary ``0..ny``, ``(ny+1,)``."""
        ...

    def coarse_dx(self, ny: int, ky: int, kx: int) -> FloatArray:
        """Distance (m) between the centres of x-neighbouring computation cells in each
        computation row, ``(ny // ky,)``."""
        ...

    def coarse_dy(self, ky: int) -> float:
        """Distance (m) between the centres of y-neighbouring computation cells."""
        ...

    def centres(self, ny: int, nx: int) -> tuple[FloatArray, FloatArray]:
        """Fine-cell centre coordinates ``(x (nx,), y (ny,))`` (metres, or lon/lat)."""
        ...


@dataclass(frozen=True, slots=True)
class PlanarGeometry:
    """A flat rectangular grid of ``dx x dy`` metre cells with origin ``(x0, y0)``."""

    dx: float
    dy: float
    x0: float = 0.0
    y0: float = 0.0

    def __post_init__(self) -> None:
        if not (self.dx > 0 and self.dy > 0 and math.isfinite(self.dx * self.dy)):
            raise ValueError(f"cell sizes must be positive, got {self.dx}, {self.dy}")

    def cell_area(self, ny: int) -> FloatArray:
        return np.full(ny, self.dx * self.dy)

    def ew_face(self, ny: int) -> FloatArray:
        return np.full(ny, self.dy)

    def ns_face(self, ny: int) -> FloatArray:
        return np.full(ny + 1, self.dx)

    def coarse_dx(self, ny: int, ky: int, kx: int) -> FloatArray:
        return np.full(ny // ky, kx * self.dx)

    def coarse_dy(self, ky: int) -> float:
        return ky * self.dy

    def centres(self, ny: int, nx: int) -> tuple[FloatArray, FloatArray]:
        x: FloatArray = self.x0 + (np.arange(nx, dtype=np.float64) + 0.5) * self.dx
        y: FloatArray = self.y0 + (np.arange(ny, dtype=np.float64) + 0.5) * self.dy
        return x, y


@dataclass(frozen=True, slots=True)
class SphericalGeometry:
    """A lon/lat grid on a sphere: cell ``(r, c)`` spans ``[west + c dlon, ...]`` x
    ``[south + r dlat, ...]`` degrees (as :class:`~eranshahr.data.grid.GridSpec`).
    ``row0`` (default 0) makes this grid the rows from ``row0`` of a parent grid with the
    same ``south``: latitudes are computed as the parent's, ``south + (row0 + r) dlat``,
    so a tile reproduces the parent's areas and lengths bit for bit."""

    west: float
    south: float
    dlon: float
    dlat: float
    radius: float = EARTH_RADIUS
    row0: int = 0

    def __post_init__(self) -> None:
        if not (self.dlon > 0 and self.dlat > 0 and self.radius > 0):
            raise ValueError(f"invalid spherical grid {self}")
        if not -90.0 <= self.south < 90.0:
            raise ValueError(f"south edge {self.south} outside [-90, 90)")

    def _edges(self, ny: int) -> FloatArray:
        lat = self.south + (self.row0 + np.arange(ny + 1)) * self.dlat
        if lat[-1] > 90.0 + 1e-9:
            raise ValueError(f"grid of {ny} rows from {self.south} passes the pole")
        out: FloatArray = np.radians(np.clip(lat, -90.0, 90.0))
        return out

    def cell_area(self, ny: int) -> FloatArray:
        s = np.sin(self._edges(ny))
        out: FloatArray = self.radius**2 * math.radians(self.dlon) * (s[1:] - s[:-1])
        return out

    def ew_face(self, ny: int) -> FloatArray:
        return np.full(ny, self.radius * math.radians(self.dlat))

    def ns_face(self, ny: int) -> FloatArray:
        out: FloatArray = np.maximum(
            self.radius * math.radians(self.dlon) * np.cos(self._edges(ny)), 0.0
        )
        return out

    def coarse_dx(self, ny: int, ky: int, kx: int) -> FloatArray:
        nyc = ny // ky
        if self.row0 % ky:
            raise ValueError(f"row0 {self.row0} is not a multiple of the factor {ky}")
        lat_c = self.south + (self.row0 // ky + np.arange(nyc) + 0.5) * ky * self.dlat
        out: FloatArray = self.radius * math.radians(kx * self.dlon) * np.cos(np.radians(lat_c))
        return out

    def coarse_dy(self, ky: int) -> float:
        return self.radius * math.radians(ky * self.dlat)

    def centres(self, ny: int, nx: int) -> tuple[FloatArray, FloatArray]:
        lon: FloatArray = self.west + (np.arange(nx, dtype=np.float64) + 0.5) * self.dlon
        rows = self.row0 + np.arange(ny, dtype=np.float64)
        lat: FloatArray = self.south + (rows + 0.5) * self.dlat
        return lon, lat


@dataclass(frozen=True, slots=True)
class Boundary:
    """Kind of each outer edge of the fine grid: ``"coast"`` (land beyond: no normal
    flow) or ``"open"`` (an artificial edge: ``d phi / dn = 0``). ``periodic_x`` joins
    the east and west edges (a grid around the globe; ``west``/``east`` are ignored)."""

    west: Side = "open"
    east: Side = "open"
    south: Side = "open"
    north: Side = "open"
    periodic_x: bool = False

    def __post_init__(self) -> None:
        for name in ("west", "east", "south", "north"):
            if getattr(self, name) not in ("coast", "open"):
                raise ValueError(f"{name} edge must be 'coast' or 'open'")


@dataclass(frozen=True, slots=True)
class FaceSet:
    """Fine faces attached to one component each (coast fragments or open outer faces):
    owning component, sea-side fine cell (flat index), length (m), unit normal (east,
    north) pointing out of the water."""

    comp: IntArray
    cell: IntArray
    length: FloatArray
    normal: FloatArray

    def __len__(self) -> int:
        return int(self.comp.size)


@dataclass(frozen=True, slots=True)
class Openings:
    """Links between components of neighbouring computation cells: component ``i`` on
    the minus side (west/south), ``j`` on the plus side, ``axis`` 0 (x) or 1 (y), open
    width ``W`` (m) and centre distance ``d`` (m); and the fine faces behind them
    (``face_open``: opening index, ``face_minus``/``face_plus``: fine cells,
    ``face_length``)."""

    i: IntArray
    j: IntArray
    axis: IntArray
    width: FloatArray
    dist: FloatArray
    face_open: IntArray
    face_minus: IntArray
    face_plus: IntArray
    face_length: FloatArray

    def __len__(self) -> int:
        return int(self.i.size)


@dataclass(frozen=True, slots=True)
class WaterGrid:
    """The water components of a fine mask grouped into computation cells
    (:func:`build_water_grid`; see the module docstring)."""

    shape: tuple[int, int]
    factor: tuple[int, int]
    geometry: Geometry
    boundary: Boundary
    component: IntArray
    """Fine ``(ny, nx)``: the component of each water cell, ``-1`` on land."""
    comp_cell: IntArray
    """Flat index ``J * nxc + I`` of the computation cell of each component."""
    area: FloatArray
    """``A_i`` (m^2)."""
    openings: Openings
    coast: FaceSet
    outer: FaceSet
    """Faces on ``open`` outer edges."""
    _fine_cell_area: FloatArray = field(repr=False)

    @property
    def n(self) -> int:
        """Number of components (unknowns)."""
        return int(self.area.size)

    @property
    def coarse_shape(self) -> tuple[int, int]:
        return self.shape[0] // self.factor[0], self.shape[1] // self.factor[1]

    @property
    def water(self) -> NDArray[np.bool_]:
        out: NDArray[np.bool_] = self.component >= 0
        return out

    def fine_bodies(self) -> IntArray:
        """Label of the fine-grid water body (4-connected, periodic in x if declared) of
        each fine cell, ``-1`` on land."""
        ny, nx = self.shape
        a, b, _len, _axis = _pairs(ny, nx, self.geometry, self.boundary.periodic_x)
        w = self.water.ravel()
        keep = w[a] & w[b]
        labels = _labels(ny * nx, a[keep], b[keep])
        out = np.where(w, labels, -1).reshape(ny, nx)
        return _compact(out)

    def coarse_bodies(self) -> IntArray:
        """Label of the water body of each component, joining components through the
        openings only."""
        return _labels(self.n, self.openings.i, self.openings.j)

    def connectivity_preserved(self) -> bool:
        """Whether two components are joined through openings exactly when their fine
        water is connected (C-3: coarsening neither closes an open channel nor opens a
        closed isthmus)."""
        fine = self.fine_bodies().ravel()
        comp = self.component.ravel()
        w = comp >= 0
        body_of_comp = np.full(self.n, -1, dtype=np.int64)
        body_of_comp[comp[w]] = fine[w]
        coarse = self.coarse_bodies()
        # the map coarse body -> fine body must be a bijection
        pairs = np.unique(np.stack([coarse, body_of_comp], axis=1), axis=0)
        return bool(
            np.unique(pairs[:, 0]).size == pairs.shape[0]
            and np.unique(pairs[:, 1]).size == pairs.shape[0]
        )

    def total_fine_water_area(self) -> float:
        """Summed area of the fine water cells (equals ``area.sum()``)."""
        return float((self._fine_cell_area[:, None] * self.water).sum())

    def summary(self) -> dict[str, Any]:
        return {
            "fine_shape": self.shape,
            "factor": self.factor,
            "components": self.n,
            "openings": len(self.openings),
            "coast_fragments": len(self.coast),
            "outer_open_faces": len(self.outer),
            "water_area_m2": float(self.area.sum()),
        }


def _labels(n: int, a: IntArray, b: IntArray) -> IntArray:
    g = sp.coo_matrix((np.ones(a.size, dtype=np.int8), (a, b)), shape=(n, n)).tocsr()
    _count, labels = connected_components(g, directed=False)
    return np.asarray(labels, dtype=np.int64)


def _compact(labels: IntArray) -> IntArray:
    """Renumber non-negative labels 0.. in order of first appearance (flat order)."""
    flat = labels.ravel()
    w = flat >= 0
    _u, first, inv = np.unique(flat[w], return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    out = np.full(flat.shape, -1, dtype=np.int64)
    out[w] = order[inv]
    return out.reshape(labels.shape)


def _pairs(
    ny: int, nx: int, geometry: Geometry, periodic_x: bool
) -> tuple[IntArray, IntArray, FloatArray, IntArray]:
    """Every interior fine face: minus-side cell, plus-side cell (flat indices), face
    length and axis (0: x, 1: y). With ``periodic_x`` the faces across the west/east
    edge are included (minus side: the last column)."""
    flat = np.arange(ny * nx, dtype=np.int64).reshape(ny, nx)
    ew, ns = geometry.ew_face(ny), geometry.ns_face(ny)
    ah, bh = flat[:, :-1], flat[:, 1:]
    lh = np.broadcast_to(ew[:, None], ah.shape)
    if periodic_x and nx > 1:
        ah = np.concatenate([ah, flat[:, -1:]], axis=1)
        bh = np.concatenate([bh, flat[:, :1]], axis=1)
        lh = np.broadcast_to(ew[:, None], ah.shape)
    av, bv = flat[:-1, :], flat[1:, :]
    lv = np.broadcast_to(ns[1:-1, None], av.shape)
    a = np.concatenate([ah.ravel(), av.ravel()])
    b = np.concatenate([bh.ravel(), bv.ravel()])
    length = np.concatenate([lh.ravel(), lv.ravel()]).astype(np.float64)
    axis = np.concatenate([np.zeros(ah.size, np.int64), np.ones(av.size, np.int64)])
    return a, b, length, axis


def build_water_grid(
    water: NDArray[Any],
    geometry: Geometry,
    *,
    factor: int | tuple[int, int] = 1,
    boundary: Boundary | None = None,
) -> WaterGrid:
    """Group the fine mask ``water`` (``(ny, nx)``, true = water, rows northward) into
    computation cells of ``factor`` fine cells (``k`` or ``(ky, kx)``; the mask's shape
    must be a multiple) and split each cell into water components (module docstring)."""
    w2 = np.asarray(water, dtype=bool)
    if w2.ndim != 2 or 0 in w2.shape:
        raise ValueError(f"water mask must be a non-empty 2-D array, got shape {w2.shape}")
    ky, kx = (factor, factor) if isinstance(factor, int) else factor
    ny, nx = w2.shape
    if ky < 1 or kx < 1 or ny % ky or nx % kx:
        raise ValueError(f"factor {(ky, kx)} must divide the mask shape {(ny, nx)}")
    bnd = boundary or Boundary()
    nxc = nx // kx
    rows = np.arange(ny)[:, None]
    coarse = ((rows // ky) * nxc + np.arange(nx)[None, :] // kx).ravel().astype(np.int64)
    w = w2.ravel()

    a, b, length, axis = _pairs(ny, nx, geometry, bnd.periodic_x)
    both = w[a] & w[b]
    same = coarse[a] == coarse[b]

    # components: water cells joined by faces inside one computation cell
    inner = both & same
    labels = _labels(ny * nx, a[inner], b[inner])
    wet = np.flatnonzero(w)
    first = np.full(ny * nx, ny * nx, dtype=np.int64)
    np.minimum.at(first, labels[wet], wet)
    used = np.unique(labels[wet])
    first_cell = first[used]
    order = np.lexsort((first_cell, coarse[first_cell]))  # by computation cell, then position
    remap = np.full(ny * nx, -1, dtype=np.int64)
    remap[used[order]] = np.arange(used.size, dtype=np.int64)
    comp = np.full(ny * nx, -1, dtype=np.int64)
    comp[wet] = remap[labels[wet]]
    n = int(used.size)

    cell_area = np.asarray(geometry.cell_area(ny), dtype=np.float64)
    fine_area = np.broadcast_to(cell_area[:, None], (ny, nx)).ravel()
    area = np.bincount(comp[wet], weights=fine_area[wet], minlength=n)
    comp_cell = coarse[first_cell[order]]

    # openings: water on both sides, different computation cells
    cross = both & ~same
    fa, fb, fl, fx = a[cross], b[cross], length[cross], axis[cross]
    ci, cj = comp[fa], comp[fb]
    keys = np.stack([ci, cj, fx], axis=1)
    if keys.shape[0]:
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.ravel()
    else:
        uniq, inv = np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    width = np.bincount(inv, weights=fl, minlength=uniq.shape[0])
    dxc = np.asarray(geometry.coarse_dx(ny, ky, kx), dtype=np.float64)
    dyc = float(geometry.coarse_dy(ky))
    rep = np.zeros(uniq.shape[0], dtype=np.int64)
    rep[inv] = np.arange(inv.size)  # one fine face per opening
    rep_row = fa[rep] // nx
    dist = np.where(uniq[:, 2] == 0, dxc[rep_row // ky], dyc).astype(np.float64)
    openings = Openings(
        i=uniq[:, 0].astype(np.int64),
        j=uniq[:, 1].astype(np.int64),
        axis=uniq[:, 2].astype(np.int64),
        width=width,
        dist=dist,
        face_open=inv.astype(np.int64),
        face_minus=fa,
        face_plus=fb,
        face_length=fl,
    )

    # coast fragments on interior faces: water on exactly one side
    unit = np.array([[1.0, 0.0], [0.0, 1.0]])
    sea_minus = w[a] & ~w[b]  # land on the plus side: normal +axis
    sea_plus = ~w[a] & w[b]
    c_cell = np.concatenate([a[sea_minus], b[sea_plus]])
    c_len = np.concatenate([length[sea_minus], length[sea_plus]])
    c_norm = np.concatenate([unit[axis[sea_minus]], -unit[axis[sea_plus]]])

    # outer edges
    flat = np.arange(ny * nx, dtype=np.int64).reshape(ny, nx)
    ew, ns = geometry.ew_face(ny), geometry.ns_face(ny)
    edges: list[tuple[Side, IntArray, FloatArray, tuple[float, float]]] = [
        (bnd.south, flat[0, :], np.full(nx, ns[0]), (0.0, -1.0)),
        (bnd.north, flat[-1, :], np.full(nx, ns[ny]), (0.0, 1.0)),
    ]
    if not bnd.periodic_x:
        edges += [
            (bnd.west, flat[:, 0], ew.copy(), (-1.0, 0.0)),
            (bnd.east, flat[:, -1], ew.copy(), (1.0, 0.0)),
        ]
    o_cell: list[IntArray] = []
    o_len: list[FloatArray] = []
    o_norm: list[FloatArray] = []
    for kind, cells, lens, nrm in edges:
        keep = w[cells] & (lens > 0)
        cells, lens = cells[keep], lens[keep]
        normals = np.tile(np.array(nrm), (cells.size, 1))
        if kind == "coast":
            c_cell = np.concatenate([c_cell, cells])
            c_len = np.concatenate([c_len, lens])
            c_norm = np.concatenate([c_norm, normals])
        else:
            o_cell.append(cells)
            o_len.append(lens)
            o_norm.append(normals)
    keep_c = c_len > 0
    coast = FaceSet(
        comp[c_cell[keep_c]], c_cell[keep_c], c_len[keep_c], c_norm[keep_c].reshape(-1, 2)
    )
    oc = np.concatenate(o_cell) if o_cell else np.zeros(0, np.int64)
    outer = FaceSet(
        comp[oc],
        oc,
        np.concatenate(o_len) if o_len else np.zeros(0),
        np.concatenate(o_norm).reshape(-1, 2) if o_norm else np.zeros((0, 2)),
    )
    return WaterGrid(
        shape=(ny, nx),
        factor=(ky, kx),
        geometry=geometry,
        boundary=bnd,
        component=comp.reshape(ny, nx),
        comp_cell=comp_cell,
        area=area,
        openings=openings,
        coast=coast,
        outer=outer,
        _fine_cell_area=cell_area,
    )
