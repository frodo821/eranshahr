"""Longitude/latitude rasters and their projection onto a planar mesh.

Data come on regular longitude/latitude grids (CHELSA 30", ETOPO 15", HYDE 5'). A
:class:`GeoRaster` holds such a grid (one or more time slices); a :class:`GridProjector`
brings it onto a :class:`~eranshahr.mesh.spec.Mesh` that lives in a planar projection
(metres). Degrees are never treated as metres: cells are carried into the projection
(their corners or centres are projected with the :class:`~eranshahr.space.projection.Projection`)
and integrated against the mesh's P1 basis there.

Two kinds of quantity, two projections (both are *lumped* L2 projections
``u_i = b_i / m_i``, so values stay within the data's range and nothing overshoots):

- **densities** (``density=True``; persons per m², cropland fraction): extensive per
  area. The load ``b_i = Σ_c r_c · A_c · w_ci`` uses each cell's **true** (ellipsoidal)
  area ``A_c`` and ``m_i = ∫ φ_i`` (the lumped mass), so ``∫ u = Σ_c r_c A_c`` over the
  cells on the mesh: totals (persons) are conserved, in any projection. NaN cells hold
  ``fill`` (e.g. 0 persons at sea).
- **intensive fields** (``density=False``; temperature, precipitation, elevation): the
  value at node ``i`` is the area-weighted mean of the cells under its hat function,
  ``u_i = Σ_c r_c w_ci / Σ_c w_ci`` over the cells with data. Where no data covers a
  node, ``fill`` is used, else ``ValueError``.

The weights ``w_ci`` (``∫_{cell c} φ_i`` in projected m²) come from one of two methods:

- ``"exact"``: each cell becomes its projected quadrilateral (edges densified) and
  :func:`~eranshahr.features.cut.cut_matrix` integrates the hat functions over it
  exactly. Use for grids not much finer than the mesh (HYDE's 5' ≈ 9 km cells on a
  5-25 km mesh).
- ``"centres"``: each cell's projected area is put at its centre, split by the
  barycentric coordinates of the containing triangle (cells whose centre is off the mesh
  are dropped). Its error is of order (cell size / mesh size); use for grids much finer
  than the mesh (1-2 km cells on a 5-25 km mesh), where the exact cut would clip
  millions of polygons.
- ``"auto"`` (default): ``"exact"`` up to :data:`AUTO_EXACT_MAX_CELLS` cells over the
  mesh, ``"centres"`` beyond.

A projector precomputes the weights once for a (mesh, projection, grid) and applies them
to every time slice and variable on that grid.

**Sphere meshes** (G1, ``docs/global.md`` §3.2): cells go to the sphere through the
authalic latitude (:func:`~eranshahr.space.sphere.lonlat_to_unit`), so a cell's area on
the authalic sphere *is* its ellipsoidal area. ``"exact"``: each cell's ring (edges
densified, joined by geodesics) is cut exactly against the flat-triangle P1 basis
(``features.cut``: in the patch's chart, ``projection`` being its
:class:`~eranshahr.space.chart.ChartProjection`; on a closed sphere across the cube tiles,
``projection`` unused); the "projected" area of a cell wholly on the mesh is its cut
weights' sum (the flat triangles' measure, so its true area is conserved exactly), of a
cell across the boundary the geodesic ring's spherical area.
``"centres"``: the cell's spherical area at its centre's unit vector, split by
barycentric coordinates; ``true_over_projected`` is then 1.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import scipy.sparse
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.features.cut import cut_matrix, cut_matrix_charts
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh
from eranshahr.space.chart import CubeAtlas
from eranshahr.space.projection import Projection
from eranshahr.space.sphere import (
    R_Q,
    lonlat_to_unit,
    spherical_polygon_area,
    unit_to_lonlat,
)

__all__ = [
    "AUTO_EXACT_MAX_CELLS",
    "WGS84_A",
    "WGS84_F",
    "BBox",
    "GeoRaster",
    "GridProjector",
    "GridSpec",
    "ProjectionMethod",
    "block_mean",
    "cell_areas",
    "check_bbox",
    "lon_pieces",
]

type BBox = tuple[float, float, float, float]
"""``(lon_min, lat_min, lon_max, lat_max)`` in degrees (WGS 84)."""
type ProjectionMethod = Literal["auto", "exact", "centres"]

AUTO_EXACT_MAX_CELLS: Final = 250_000
"""``method="auto"`` cuts cells exactly up to this many cells over the mesh."""

WGS84_A: Final = 6_378_137.0
"""WGS 84 semi-major axis (m)."""
WGS84_F: Final = 1.0 / 298.257223563
"""WGS 84 flattening."""

_GRID_DECIMALS: Final = 9
_SLIVER: Final = 0.005
"""Fraction of a cell below which an overlap with a bbox is a sliver, not coverage.
Grids whose coordinates are stored as float32 (HYDE's netCDF: west = 37.99991576 for
38°) are offset by ~1e-3 cells; without this a crop picks up a whole extra row and column
outside the bbox (0.66% of the box's population for the Sasanian study area)."""
"""Grid coordinates are rounded to this many decimals of a degree (~0.1 mm) when snapping
indices, so 1/12° steps do not drift by round-off."""


def check_bbox(bbox: Sequence[float]) -> BBox:
    """Validate a lon/lat box and return it as a tuple of floats."""
    if len(bbox) != 4:
        raise ValueError(f"bbox must be (lon_min, lat_min, lon_max, lat_max), got {bbox}")
    w, s, e, n = (float(v) for v in bbox)
    if not (w < e and s < n and w >= -180 and e <= 360 and s >= -90 and n <= 90):
        raise ValueError(f"bbox must be (lon_min, lat_min, lon_max, lat_max), got {bbox}")
    return (w, s, e, n)


def lon_pieces(bbox: Sequence[float]) -> tuple[tuple[BBox, float], ...]:
    """A lon/lat box as pieces inside ``[-180, 180]`` and the longitude shift (degrees)
    that brings each piece back into the box's frame: ``((piece, shift), ...)`` west to
    east. A box inside ``[-180, 180]`` is one piece with shift 0; a box crossing the
    antimeridian (``check_bbox`` allows east up to 360: ``(170, s, 190, n)``) is
    ``(170, s, 180, n)`` with 0 and ``(-180, s, -170, n)`` with +360; a box wholly east of
    180 is one piece shifted by +360. Vector readers use it to read the data (stored in
    ``[-180, 180]``) of a window across the antimeridian."""
    w, s, e, n = check_bbox(bbox)
    if e <= 180.0:
        return (((w, s, e, n), 0.0),)
    if w >= 180.0:
        return (((w - 360.0, s, e - 360.0, n), 360.0),)
    return (((w, s, 180.0, n), 0.0), ((-180.0, s, e - 360.0, n), 360.0))


def _authalic(lat_deg: NDArray[np.float64]) -> NDArray[np.float64]:
    """``q(φ)`` such that the ellipsoidal area between the equator and latitude φ per
    radian of longitude is ``a² (1-e²) / 2 · q(φ)``."""
    e2 = WGS84_F * (2 - WGS84_F)
    e = math.sqrt(e2)
    s = np.sin(np.radians(lat_deg))
    out: NDArray[np.float64] = s / (1 - e2 * s**2) + np.log((1 + e * s) / (1 - e * s)) / (2 * e)
    return out


def cell_areas(south: float, dlat: float, ny: int, dlon: float) -> NDArray[np.float64]:
    """True (WGS 84 ellipsoidal) area in m² of one cell of each row ``j`` of a lon/lat
    grid whose row ``j`` spans ``[south + j dlat, south + (j+1) dlat]``, ``dlon`` wide."""
    e2 = WGS84_F * (2 - WGS84_F)
    edges = south + dlat * np.arange(ny + 1)
    q = _authalic(np.clip(edges, -90.0, 90.0))
    out: NDArray[np.float64] = WGS84_A**2 * (1 - e2) / 2 * math.radians(dlon) * np.diff(q)
    return out


@dataclass(frozen=True, slots=True)
class GridSpec:
    """A regular lon/lat grid: cell ``(j, i)`` spans
    ``[west + i dlon, west + (i+1) dlon] x [south + j dlat, south + (j+1) dlat]``.
    Row ``j`` grows **northward** (as in :class:`~eranshahr.mesh.project.Raster`)."""

    west: float
    south: float
    dlon: float
    dlat: float
    nx: int
    ny: int

    def __post_init__(self) -> None:
        if not (self.dlon > 0 and self.dlat > 0 and self.nx > 0 and self.ny > 0):
            raise ValueError(f"invalid grid {self}")

    @property
    def bounds(self) -> BBox:
        return (
            self.west,
            self.south,
            self.west + self.nx * self.dlon,
            self.south + self.ny * self.dlat,
        )

    def window(self, bbox: Sequence[float], *, align: int = 1) -> tuple[int, int, int, int]:
        """``(i0, j0, i1, j1)``: the smallest index window (clipped to the grid) whose
        cells cover ``bbox`` (cells overlapping it by less than ``_SLIVER`` of a cell are
        left out), widened so that ``i0``, ``j0`` and the window's size are
        multiples of ``align`` (counted from the grid's origin) where the grid allows."""
        w, s, e, n = check_bbox(bbox)

        def lo(v: float, origin: float, step: float) -> int:
            return math.floor(round((v - origin) / step, _GRID_DECIMALS) + _SLIVER)

        def hi(v: float, origin: float, step: float) -> int:
            return math.ceil(round((v - origin) / step, _GRID_DECIMALS) - _SLIVER)

        i0, i1 = lo(w, self.west, self.dlon), hi(e, self.west, self.dlon)
        j0, j1 = lo(s, self.south, self.dlat), hi(n, self.south, self.dlat)
        if align > 1:
            i0, j0 = i0 - i0 % align, j0 - j0 % align
            i1, j1 = i1 + (-i1) % align, j1 + (-j1) % align
        i0, j0 = max(i0, 0), max(j0, 0)
        i1, j1 = min(i1, self.nx), min(j1, self.ny)
        if i0 >= i1 or j0 >= j1:
            raise ValueError(f"bbox {tuple(bbox)} does not overlap the grid {self.bounds}")
        return i0, j0, i1, j1

    @property
    def wraps(self) -> bool:
        """Whether the grid goes once around the globe in longitude (its east edge is its
        west edge, so a window can continue across it)."""
        return math.isclose(self.nx * self.dlon, 360.0, rel_tol=0.0, abs_tol=_SLIVER * self.dlon)

    def windows(
        self, bbox: Sequence[float], *, align: int = 1
    ) -> tuple[GridSpec, tuple[tuple[int, int, int, int], ...]]:
        """The index windows ``(i0, j0, i1, j1)`` covering ``bbox``, west to east, and the
        grid of their concatenation along longitude. One window (:meth:`window`) unless
        the grid :attr:`wraps` and ``bbox`` reaches past its east edge (``(170, s, 190,
        n)`` on a ``[-180, 180]`` grid; ``check_bbox`` allows east up to 360): then the
        window continues from the grid's west edge, and the result's longitudes run past
        180 as in ``bbox``. A box wholly east of the grid is shifted by 360 degrees."""
        w, s, e, n = check_bbox(bbox)
        tol = _SLIVER * self.dlon
        east = self.west + self.nx * self.dlon
        if not self.wraps or (w >= self.west - tol and e <= east + tol):
            i0, j0, i1, j1 = self.window(bbox, align=align)
            return self.sub(i0, j0, i1, j1), ((i0, j0, i1, j1),)
        if e - w >= 360.0 - tol:  # the whole circle (whatever the grid's offset): once
            _i0, j0, _i1, j1 = self.window((max(w, -180.0), s, min(e, 180.0), n), align=align)
            g = self.sub(0, j0, self.nx, j1)
            return g, ((0, j0, self.nx, j1),)
        turns = math.floor((w - self.west + tol) / 360.0)
        w, e = w - 360.0 * turns, e - 360.0 * turns
        if e <= east + tol:
            i0, j0, i1, j1 = self.window((w, s, e, n), align=align)
            g = self.sub(i0, j0, i1, j1)
            shifted = GridSpec(g.west + 360.0 * turns, g.south, g.dlon, g.dlat, g.nx, g.ny)
            return shifted, ((i0, j0, i1, j1),)
        a0, j0, a1, j1 = self.window((max(w, -180.0), s, min(east, 360.0), n), align=align)
        a1 = self.nx  # the first piece runs to the east edge
        # the rest continues from the west edge (columns counted from the grid's origin)
        b1 = math.ceil(round((e - 360.0 - self.west) / self.dlon, _GRID_DECIMALS) - _SLIVER)
        if align > 1:
            b1 += (-b1) % align
        b1 = min(max(b1, 0), a0)
        pieces = ((a0, j0, a1, j1),) + (((0, j0, b1, j1),) if b1 > 0 else ())
        west = self.west + a0 * self.dlon + 360.0 * turns
        grid = GridSpec(west, self.south + j0 * self.dlat, self.dlon, self.dlat,
                        (a1 - a0) + b1, j1 - j0)  # fmt: skip
        return grid, pieces

    def sub(self, i0: int, j0: int, i1: int, j1: int) -> GridSpec:
        return GridSpec(
            self.west + i0 * self.dlon,
            self.south + j0 * self.dlat,
            self.dlon,
            self.dlat,
            i1 - i0,
            j1 - j0,
        )

    def lon_edges(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.west + self.dlon * np.arange(self.nx + 1, dtype=np.float64)
        return out

    def lat_edges(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.south + self.dlat * np.arange(self.ny + 1, dtype=np.float64)
        return out


@dataclass(frozen=True, eq=False, init=False)
class GeoRaster:
    """Time slices of a field on a lon/lat :class:`GridSpec`.

    ``values``: ``(T, ny, nx)`` float32, read-only, NaN where there is no data, rows
    growing northward. ``times``: ``(T,)`` astronomical years of the slices, or ``None``
    for a static field (then ``T == 1``). ``units``: the values' unit string as stored.
    """

    grid: GridSpec
    values: NDArray[np.float32]
    times: tuple[float, ...] | None
    units: str

    def __init__(
        self,
        grid: GridSpec,
        values: ArrayLike,
        times: Sequence[float] | None = None,
        units: str = "",
    ) -> None:
        vals = np.array(values, dtype=np.float32)
        if vals.ndim == 2:
            vals = vals[np.newaxis]
        if vals.ndim != 3 or vals.shape[1:] != (grid.ny, grid.nx):
            raise ValueError(f"values must be (T, {grid.ny}, {grid.nx}), got {vals.shape}")
        if times is None:
            if vals.shape[0] != 1:
                raise ValueError("a static raster (times=None) has exactly one slice")
            tms: tuple[float, ...] | None = None
        else:
            tms = tuple(float(t) for t in times)
            if len(tms) != vals.shape[0]:
                raise ValueError(f"{len(tms)} times for {vals.shape[0]} slices")
            if any(b <= a for a, b in itertools.pairwise(tms)):
                raise ValueError("times must be strictly increasing")
        vals.setflags(write=False)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "values", vals)
        object.__setattr__(self, "times", tms)
        object.__setattr__(self, "units", str(units))

    @classmethod
    def from_north_up(
        cls,
        values: ArrayLike,
        *,
        west: float,
        north: float,
        dlon: float,
        dlat: float,
        times: Sequence[float] | None = None,
        units: str = "",
    ) -> GeoRaster:
        """From image-ordered slices (row 0 northernmost), as GeoTIFF/netCDF readers give."""
        vals = np.asarray(values, dtype=np.float32)
        if vals.ndim == 2:
            vals = vals[np.newaxis]
        ny, nx = vals.shape[1:]
        grid = GridSpec(west, north - ny * dlat, dlon, dlat, nx, ny)
        return cls(grid, vals[:, ::-1, :], times, units)

    def crop(self, bbox: Sequence[float], *, align: int = 1) -> GeoRaster:
        """The cells covering ``bbox`` (see :meth:`GridSpec.windows`: on a global grid a
        box across the antimeridian continues from the west edge)."""
        grid, pieces = self.grid.windows(bbox, align=align)
        values = np.concatenate([self.values[:, j0:j1, i0:i1] for i0, j0, i1, j1 in pieces], axis=2)
        return GeoRaster(grid, values, self.times, self.units)

    def aggregate(self, factor: int) -> GeoRaster:
        """Block means of ``factor x factor`` cells (NaN cells ignored; all-NaN blocks are
        NaN). Rows/columns beyond a whole number of blocks (at the north/east edges) are
        dropped; :meth:`GridSpec.window` with ``align=factor`` avoids them."""
        if factor < 1:
            raise ValueError(f"factor must be >= 1, got {factor}")
        if factor == 1:
            return self
        g = self.grid
        ny, nx = g.ny // factor, g.nx // factor
        if ny == 0 or nx == 0:
            raise ValueError(f"raster {g.ny}x{g.nx} is smaller than one {factor}x{factor} block")
        mean = block_mean(self.values, factor)
        grid = GridSpec(g.west, g.south, g.dlon * factor, g.dlat * factor, nx, ny)
        return GeoRaster(grid, mean, self.times, self.units)

    def scaled(self, factor: float, units: str) -> GeoRaster:
        """Values times ``factor``, relabelled ``units`` (a unit conversion)."""
        return GeoRaster(self.grid, self.values.astype(np.float64) * factor, self.times, units)

    def sample(self, lonlat: ArrayLike, index: int = 0) -> NDArray[np.float64]:
        """Value of the cell containing each ``(lon, lat)`` (NaN outside the grid)."""
        pts = np.asarray(lonlat, dtype=np.float64).reshape(-1, 2)
        g = self.grid
        fi = np.floor((pts[:, 0] - g.west) / g.dlon).astype(np.intp)
        fj = np.floor((pts[:, 1] - g.south) / g.dlat).astype(np.intp)
        inside = (fi >= 0) & (fi < g.nx) & (fj >= 0) & (fj < g.ny)
        out = np.full(len(pts), np.nan)
        out[inside] = self.values[index, fj[inside], fi[inside]]
        return out


def block_mean(values: ArrayLike, factor: int) -> NDArray[np.float32]:
    """Means of ``factor x factor`` blocks over the last two axes of ``values`` (NaN cells
    ignored, all-NaN blocks NaN; rows/columns beyond whole blocks dropped), computed in
    float64 and returned as float32. Each block's mean depends on its own cells only, so
    a raster aggregated in strips of whole block rows gives the same bytes."""
    arr = np.asarray(values)
    lead = arr.shape[:-2]
    ny, nx = arr.shape[-2] // factor, arr.shape[-1] // factor
    v = arr[..., : ny * factor, : nx * factor].astype(np.float64)
    blocks = v.reshape(*lead, ny, factor, nx, factor)
    valid = np.isfinite(blocks)
    count = valid.sum(axis=(-3, -1))
    total = np.where(valid, blocks, 0.0).sum(axis=(-3, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    out: NDArray[np.float32] = mean.astype(np.float32)
    return out


@dataclass(frozen=True, eq=False)
class GridProjector:
    """Precomputed weights bringing fields on ``grid`` onto ``mesh`` (see the module
    docstring). Build with :meth:`build`; apply with :meth:`project`."""

    mesh: Mesh
    grid: GridSpec
    method: Literal["exact", "centres"]
    cells: NDArray[np.intp]
    """Flat (row-major, ``j * nx + i``) indices of the grid cells that touch the mesh."""
    weights: scipy.sparse.csr_matrix
    """``(N, len(cells))``: ``∫_{cell} φ_i`` in projected m² (exact or centre rule)."""
    true_over_projected: NDArray[np.float64]
    """Per used cell, true ellipsoidal area over projected area (1 for equal-area
    projections up to round-off)."""

    @classmethod
    def build(
        cls,
        mesh: Mesh,
        projection: Projection,
        grid: GridSpec,
        *,
        method: ProjectionMethod = "auto",
        densify: int = 1,
    ) -> GridProjector:
        """Weights for ``grid`` on ``mesh`` (in ``projection``). ``densify``: points added
        inside each cell edge before projecting (``"exact"`` only; edges of meridians and
        parallels are curved in most projections). Sphere meshes: see the module
        docstring."""
        if method not in ("auto", "exact", "centres"):
            raise ValueError(f"unknown method {method!r}")
        if mesh.is_sphere:
            return cls._build_sphere(mesh, projection, grid, method, densify)
        i0, j0, i1, j1 = _mesh_window(mesh, projection, grid)
        gi, gj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1))
        ii, jj = gi.ravel(), gj.ravel()
        chosen: Literal["exact", "centres"]
        if method == "auto":
            chosen = "exact" if len(ii) <= AUTO_EXACT_MAX_CELLS else "centres"
        else:
            chosen = method
        lon_e, lat_e = grid.lon_edges(), grid.lat_edges()
        true_area = cell_areas(grid.south, grid.dlat, grid.ny, grid.dlon)[jj]
        if chosen == "exact":
            rings = _cell_rings(lon_e, lat_e, ii, jj, densify)
            xy = projection.forward(rings.reshape(-1, 2)).reshape(rings.shape)
            polys = shapely.polygons(xy)
            proj_area = shapely.area(polys)
            w = cut_matrix(mesh, list(polys)).T.tocsr()
        else:
            centres = np.column_stack(
                [(lon_e[ii] + lon_e[ii + 1]) / 2, (lat_e[jj] + lat_e[jj + 1]) / 2]
            )
            corners = np.stack(
                [
                    np.column_stack([lon_e[ii], lat_e[jj]]),
                    np.column_stack([lon_e[ii + 1], lat_e[jj]]),
                    np.column_stack([lon_e[ii + 1], lat_e[jj + 1]]),
                    np.column_stack([lon_e[ii], lat_e[jj + 1]]),
                ],
                axis=1,
            )
            cxy = projection.forward(corners.reshape(-1, 2)).reshape(-1, 4, 2)
            x, y = cxy[..., 0], cxy[..., 1]
            proj_area = 0.5 * np.abs(
                (x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(axis=1)
            )
            tri, bary = mesh.barycentric(projection.forward(centres))
            on = np.flatnonzero(tri >= 0)
            rows = mesh.triangles[tri[on]].ravel()
            cols = np.repeat(on, 3)
            data = (bary[on] * proj_area[on, None]).ravel()
            w = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(mesh.n_nodes, len(ii)))
        used = np.flatnonzero(np.asarray(abs(w).sum(axis=0)).ravel() > 0)
        w = scipy.sparse.csr_matrix(w[:, used])
        w.sort_indices()
        cells = (jj * grid.nx + ii)[used]
        ratio = true_area[used] / proj_area[used]
        cells.setflags(write=False)
        ratio.setflags(write=False)
        return cls(mesh, grid, chosen, cells, w, ratio)

    @classmethod
    def _build_sphere(
        cls,
        mesh: Mesh,
        projection: Projection | None,
        grid: GridSpec,
        method: ProjectionMethod,
        densify: int,
    ) -> GridProjector:
        if mesh.chart is not None:
            ll = unit_to_lonlat(mesh.nodes)
            margin = np.array([grid.dlon, grid.dlat]) + 0.01
            w, s = ll.min(axis=0) - margin
            e, n = ll.max(axis=0) + margin
            i0, j0, i1, j1 = grid.window(
                (max(w, -180.0), max(s, -90.0), min(e, 360.0), min(n, 90.0))
            )
        else:
            i0, j0, i1, j1 = 0, 0, grid.nx, grid.ny
        gi, gj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1))
        ii, jj = gi.ravel(), gj.ravel()
        chosen: Literal["exact", "centres"]
        if method == "auto":
            chosen = "exact" if len(ii) <= AUTO_EXACT_MAX_CELLS else "centres"
        else:
            chosen = method
        lon_e, lat_e = grid.lon_edges(), grid.lat_edges()
        true_area = cell_areas(grid.south, grid.dlat, grid.ny, grid.dlon)[jj]
        scale2 = (mesh.radius / R_Q) ** 2
        if chosen == "exact":
            rings = _cell_rings(lon_e, lat_e, ii, jj, densify)
            u = lonlat_to_unit(rings.reshape(-1, 2)).reshape(*rings.shape[:2], 3)
            sphere_area = mesh.radius**2 * spherical_polygon_area(u)
            if mesh.chart is not None:
                if projection is None:
                    raise ValueError("a sphere patch needs its chart's projection")
                xy = projection.forward(rings.reshape(-1, 2)).reshape(rings.shape)
                polys = shapely.polygons(xy)
                w = cut_matrix(mesh, list(polys)).T.tocsr()
                inside = shapely.contains_properly(mesh.domain_polygon, polys)
            else:
                atlas = CubeAtlas(mesh.radius)
                charts = [atlas.chart_for(r) for r in u]  # (the edges' home-chart rule)
                polys = [shapely.Polygon(ch.to_plane(r)) for ch, r in zip(charts, u, strict=True)]
                w = cut_matrix_charts(mesh, polys, charts, atlas=atlas).T.tocsr()
                inside = np.ones(len(polys), dtype=bool)
            # a cell wholly on the mesh is measured by its cut weights (flat triangles
            # with sigma_T: they differ from the geodesic ring's spherical area by the
            # mesh's resolution), so its true area is conserved exactly; a cell across
            # the boundary by its spherical area
            cut_area = np.asarray(w.sum(axis=0)).ravel()
            proj_area = np.where(inside, cut_area, sphere_area)
        else:
            centres = np.column_stack(
                [(lon_e[ii] + lon_e[ii + 1]) / 2, (lat_e[jj] + lat_e[jj + 1]) / 2]
            )
            proj_area = true_area * scale2
            tri, bary = mesh.barycentric(lonlat_to_unit(centres))
            on = np.flatnonzero(tri >= 0)
            rows = mesh.triangles[tri[on]].ravel()
            cols = np.repeat(on, 3)
            data = (bary[on] * proj_area[on, None]).ravel()
            w = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(mesh.n_nodes, len(ii)))
        used = np.flatnonzero(np.asarray(abs(w).sum(axis=0)).ravel() > 0)
        w = scipy.sparse.csr_matrix(w[:, used])
        w.sort_indices()
        cells = (jj * grid.nx + ii)[used]
        ratio = true_area[used] / proj_area[used]
        cells.setflags(write=False)
        ratio.setflags(write=False)
        return cls(mesh, grid, chosen, cells, w, ratio)

    def project(self, values: ArrayLike, *, density: bool, fill: float | None = None) -> MeshField:
        """One slice ``(ny, nx)`` (rows northward) onto the mesh; see the module docstring
        for ``density`` and ``fill``."""
        vals = np.asarray(values, dtype=np.float64)
        if vals.shape != (self.grid.ny, self.grid.nx):
            raise ValueError(f"expected a ({self.grid.ny}, {self.grid.nx}) slice, got {vals.shape}")
        r = vals.ravel()[self.cells]
        valid = np.isfinite(r)
        lumped = lumped_mass_vector(self.mesh)
        covered = np.asarray(self.weights @ valid.astype(np.float64)).ravel()
        footprint = np.asarray(self.weights.sum(axis=1)).ravel()
        if fill is not None and not np.isfinite(fill):
            raise ValueError(f"fill must be finite, got {fill}")
        if density:
            if fill is None and (np.any(~valid) or np.any(footprint < (1 - _COVER_RTOL) * lumped)):
                raise ValueError(
                    "density raster has no data over part of the mesh; pass fill=... "
                    "(e.g. 0.0 for population at sea)"
                )
            dens = np.where(valid, r, 0.0 if fill is None else fill) * self.true_over_projected
            load = np.asarray(self.weights @ dens).ravel()
            if fill:
                load += fill * np.clip(lumped - footprint, 0.0, None)
            return MeshField(self.mesh, load / lumped)
        load = np.asarray(self.weights @ np.where(valid, r, 0.0)).ravel()
        empty = covered <= _COVER_RTOL * lumped
        if np.any(empty) and fill is None:
            raise ValueError(
                f"raster has no data under {int(empty.sum())} mesh node(s); pass fill=... "
                f"(with method 'centres', cells must be much smaller than the mesh)"
            )
        out = np.where(empty, 0.0 if fill is None else fill, load / np.where(empty, 1.0, covered))
        return MeshField(self.mesh, out)


_COVER_RTOL: Final = 1e-6


def _cell_rings(
    lon_e: NDArray[np.float64],
    lat_e: NDArray[np.float64],
    ii: NDArray[np.intp],
    jj: NDArray[np.intp],
    densify: int,
) -> NDArray[np.float64]:
    """``(n, 4 * (densify + 1), 2)`` lon/lat rings (CCW, not closed) of the cells."""
    t = np.arange(densify + 1) / (densify + 1)
    w, e = lon_e[ii][:, None], lon_e[ii + 1][:, None]
    s, n = lat_e[jj][:, None], lat_e[jj + 1][:, None]
    one = np.ones_like(t)[None, :]
    south = np.stack([w + (e - w) * t, s * one], axis=-1)
    east = np.stack([e * one, s + (n - s) * t], axis=-1)
    north = np.stack([e - (e - w) * t, n * one], axis=-1)
    west = np.stack([w * one, n - (n - s) * t], axis=-1)
    out: NDArray[np.float64] = np.concatenate([south, east, north, west], axis=1)
    return out


def _mesh_window(mesh: Mesh, projection: Projection, grid: GridSpec) -> tuple[int, int, int, int]:
    """Index window of the grid cells that may touch the mesh (one cell of margin)."""
    edges = mesh.edges[mesh.boundary_edges]
    a, b = mesh.xy[edges[:, 0]], mesh.xy[edges[:, 1]]
    t = np.linspace(0.0, 1.0, 9)[:, None, None]
    boundary = (a[None] + (b - a)[None] * t).reshape(-1, 2)
    lonlat = projection.inverse(boundary)
    margin = np.array([grid.dlon, grid.dlat])
    w, s = lonlat.min(axis=0) - margin
    e, n = lonlat.max(axis=0) + margin
    return grid.window((max(w, -180.0), max(s, -90.0), min(e, 360.0), min(n, 90.0)))
