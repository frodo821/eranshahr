"""Global corrected monthly surface currents as a cached derived field
(``docs/ocean-currents.md`` §3 ⑤ and §5, the global stage).

Not wired into any scenario or route graph: nothing calls this unless asked to.

**The problem.** The era sea of ETOPO 2022 15" (below the sea level and 4-connected to
an open-ocean seed in the central Pacific; tiles joined across the antimeridian) on a
computation grid of ``factor`` fine cells (60 = 15', 16 = 4'), periodic in longitude.
The north edge is the pole (its faces have zero length) and the south edge is
Antarctica (land): no boundary of the global problem is artificial. The reference is
the GLORYS12V1 monthly climatology at 15.81 m (global layer), kept on the sea common to
now and the era, filled per component (component mean of the kept cells' 3-D vectors;
harmonic extension over the openings where a component has none), unresolved water
bodies dropped (:mod:`eranshahr.ocean.tiles`).

**The products** (:func:`~eranshahr.data.cache.write_product` under
:func:`global_cache_dir`), keyed by everything that determines them
(:func:`field_spec`): the data versions (GLORYS file SHA-256, ETOPO version and tile
manifest SHA-256), the terrain, the sea level and seed, the grid (fine size, factor,
origin), the boundary handling, the reference month (and the month whose valid cells
are used), the interpolation, ``ell``, the solver and :data:`GLOBAL_FIELD_VERSION`:

- ``system``: per component its computation cell, area, ``resolved`` and ``known``
  (has kept reference cells) flags; the openings;
- ``reference`` (per month): the component's reference vector, east/north at its
  computation-cell centre (float32; NaN where unresolved);
- ``solution`` (per month and ``ell``): ``phi`` (float64) and the corrected velocity
  east/north at the computation-cell centre (reference + the component gradient
  estimate of :meth:`~eranshahr.ocean.correction.Correction.component_gradient`;
  float32).

Every month is solved on its own from ``x0 = 0`` (no warm start): a product does not
depend on which months were solved before it or on which products were already cached
(tested).

**Fine flows** (:func:`window_flow`): the fine-face flow of
:func:`~eranshahr.ocean.voyage.face_flow` in a window of computation cells, from the
global ``phi``: the window plus a halo of one computation cell is read, its water grid
built, its components identified with the global ones (computation cell and rank inside
the cell, as in :mod:`eranshahr.ocean.tiles`), and the faces of the window (not the
halo) kept. Equal to the whole-grid flow (tested).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.data.paths import DataPaths
from eranshahr.ocean.correction import correction_from_phi
from eranshahr.ocean.fill import east_north_to_xyz, xyz_to_east_north
from eranshahr.ocean.tiles import CoarseSystem, ReferenceSampler, read_window
from eranshahr.ocean.voyage import CellState, FaceFlow, face_flow
from eranshahr.ocean.watergrid import Boundary, SphericalGeometry, build_water_grid

__all__ = [
    "CACHE_SUBDIR",
    "GLOBAL_FIELD_VERSION",
    "DirectSolver",
    "FieldRunner",
    "PCGSolver",
    "WindowFlow",
    "component_centres",
    "component_vectors",
    "east_north_xyz",
    "field_spec",
    "global_cache_dir",
    "load_product",
    "pcg_spec",
    "undetermined_share",
    "window_flow",
]

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]
type Reader = Callable[[int, int, int, int], NDArray[Any]]

GLOBAL_FIELD_VERSION: Final = 1
"""Version of the global field code baked into every product key."""

CACHE_SUBDIR: Final = "ocean-global"
"""``data/cache/<CACHE_SUBDIR>``: a link to the external drive (large products)."""

EXTERNAL_HINT: Final = (
    "the global ocean products live on the external drive "
    "(/Volumes/Transcend/eranshahr-data/cache/ocean-global, linked from "
    "data/cache/ocean-global): is the external drive mounted?"
)


def global_cache_dir(paths: DataPaths, *, create: bool = False) -> Path:
    """The products' directory, ``data/cache/ocean-global`` (a link to the external
    drive). Raises with a clear message if it (or the drive behind it) is missing."""
    d = paths.cache_dir(CACHE_SUBDIR)
    if d.is_symlink() and not d.resolve().is_dir():
        raise FileNotFoundError(f"{d} points to {d.resolve()}, which is missing: {EXTERNAL_HINT}")
    if not d.is_dir():
        if create and not d.is_symlink():
            d.mkdir(parents=True)
            return d
        raise FileNotFoundError(f"{d} not found: {EXTERNAL_HINT}")
    return d


def field_spec(
    kind: str,
    inputs: Mapping[str, Any],
    *,
    level: float,
    factor: int,
    month: int | None = None,
    ell: float | None = None,
    solver: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The cache-key inputs of a product (``kind`` = ``system``, ``reference`` or
    ``solution``). ``inputs`` holds the data versions, terrain, seed, grid, boundary and
    interpolation (the same for every product of a run)."""
    if kind not in ("system", "reference", "solution"):
        raise ValueError(f"unknown product kind {kind!r}")
    spec: dict[str, Any] = {
        "source": "ocean-global-currents",
        "kind": kind,
        "code_version": GLOBAL_FIELD_VERSION,
        "inputs": dict(inputs),
        "sea_level_m": float(level),
        "factor": int(factor),
    }
    if kind in ("reference", "solution"):
        if month is None or not 1 <= month <= 12:
            raise ValueError("a reference or solution needs a month 1..12")
        spec["month"] = int(month)
    if kind == "solution":
        if ell is None or not (ell > 0 and math.isfinite(ell)):
            raise ValueError("a solution needs a positive ell (m)")
        if solver is None:
            raise ValueError("a solution needs its solver")
        spec["ell_m"] = float(ell)
        spec["solver"] = dict(solver)
    return spec


def component_centres(
    comp_cell: IntArray, geometry: SphericalGeometry, factor: int, ncols: int
) -> tuple[FloatArray, FloatArray]:
    """Lon/lat of each component's computation-cell centre."""
    row, col = np.divmod(np.asarray(comp_cell, dtype=np.int64), ncols)
    lon = geometry.west + (col + 0.5) * factor * geometry.dlon
    lat = geometry.south + (geometry.row0 + (row + 0.5) * factor) * geometry.dlat
    return lon.astype(np.float64), lat.astype(np.float64)


def component_vectors(cval: FloatArray, lon: FloatArray, lat: FloatArray) -> tuple[Any, Any]:
    """East/north of the components' 3-D reference vectors at their centres (NaN rows
    stay NaN)."""
    return xyz_to_east_north(cval, lon, lat)


# ------------------------------------------------------------------ fine windows


@dataclass(frozen=True, slots=True)
class WindowFlow:
    """A window's fine flow (:func:`window_flow`): the face flow, the fine block it
    covers ``(r0, r1, c0, c1)`` in the parent's fine rows/cols, the global component of
    each resolved fine water cell (``-1`` elsewhere) and the fine reference used."""

    flow: FaceFlow
    fine_block: tuple[int, int, int, int]
    component: IntArray
    u0: FloatArray
    v0: FloatArray


def _sub_geometry(geometry: SphericalGeometry, row0: int, col0: int) -> SphericalGeometry:
    return SphericalGeometry(
        geometry.west + col0 * geometry.dlon,
        geometry.south,
        geometry.dlon,
        geometry.dlat,
        geometry.radius,
        row0=geometry.row0 + row0,
    )


def window_flow(
    read_sea: Reader,
    read_modern: Reader,
    shape: tuple[int, int],
    geometry: SphericalGeometry,
    factor: int,
    block: tuple[int, int, int, int],
    system: CoarseSystem,
    resolved: NDArray[np.bool_],
    cval: FloatArray,
    sampler: ReferenceSampler,
    u_src: FloatArray,
    v_src: FloatArray,
    *,
    phi: FloatArray | None = None,
    ell: float | None = None,
    area_rtol: float | None = None,
) -> WindowFlow:
    """The fine-face flow in the computation cells ``block = (r0, r1, c0, c1)`` of the
    global problem (module docstring): the reference filled as the global fill does
    (kept cells: their source value; other resolved water: the component's ``cval``
    on the cell's plane), corrected by the global ``phi`` (all components; ``None``: the
    uncorrected reference). Windows must not cross the grid's west/east edge.

    The window's inner components must have the global system's areas: bit for bit
    (``area_rtol`` None, the default) or within the relative ``area_rtol`` (a system
    cached on another CPU differs in the last bits, ``docs/p7-seafaring.md`` §18.2).
    The areas only enter this check."""
    ny, nx = shape
    nyc, nxc = ny // factor, nx // factor
    r0, r1, c0, c1 = block
    if not (0 <= r0 < r1 <= nyc and 1 <= c0 < c1 <= nxc - 1):
        raise ValueError(
            f"block {block} outside the computation grid {(nyc, nxc)} or touching its "
            "west/east edge (the halo must not wrap)"
        )
    hr0, hr1 = max(r0 - 1, 0), min(r1 + 1, nyc)
    hc0, hc1 = max(c0 - 1, 0), min(c1 + 1, nxc)
    win = (hr0 * factor, hr1 * factor, hc0 * factor, hc1 * factor)
    sea = np.asarray(read_window(read_sea, *win, nx), dtype=bool)
    modern = np.asarray(read_window(read_modern, *win, nx), dtype=bool)
    sub = _sub_geometry(geometry, win[0], win[2])
    g_all = build_water_grid(sea, sub, factor=factor, boundary=Boundary())
    # global ids of the window's components: computation cell and rank inside it
    lnxc = hc1 - hc0
    lr, lc = np.divmod(g_all.comp_cell, lnxc)
    gcell = (lr + hr0) * nxc + (lc + hc0)
    start = np.searchsorted(g_all.comp_cell, g_all.comp_cell, side="left")
    rank = np.arange(g_all.n) - start
    gid = np.searchsorted(system.comp_cell, gcell, side="left") + rank
    if not np.array_equal(system.comp_cell[gid], gcell):
        raise ValueError("the window's components do not match the global system")
    inner = (lr + hr0 >= r0) & (lr + hr0 < r1) & (lc + hc0 >= c0) & (lc + hc0 < c1)
    a_sys, a_win = system.area[gid[inner]], g_all.area[inner]
    same = (
        np.array_equal(a_sys, a_win)
        if area_rtol is None
        else bool(np.all(np.abs(a_win - a_sys) <= area_rtol * np.abs(a_sys)))
    )
    if not same:
        raise ValueError("the window's component areas differ from the global system's")
    comp_all = g_all.component
    wet = comp_all >= 0
    res_fine = wet & resolved[gid[np.maximum(comp_all, 0)]]
    und = wet & ~res_fine
    # the fine reference: kept cells' source values, the rest of the resolved water
    # its component's vector on the cell's own plane
    fy, fx = sea.shape
    lon_c, lat_c = sub.centres(fy, fx)
    ix, okx = sampler.columns(lon_c)
    iy, oky = sampler.rows(lat_c)
    valid = oky[:, None] & okx[None, :] & sampler.valid[iy[:, None], ix[None, :]]
    keep = res_fine & modern & valid
    src = iy[:, None] * sampler.lon.size + ix[None, :]
    u0 = np.full(sea.shape, np.nan)
    v0 = np.full(sea.shape, np.nan)
    gfine = np.where(wet, gid[np.maximum(comp_all, 0)], -1)
    fill = res_fine & ~keep
    if fill.any():
        rr, cc = np.nonzero(fill)
        fu, fv = xyz_to_east_north(cval[gfine[rr, cc]], lon_c[cc], lat_c[rr])
        u0[rr, cc], v0[rr, cc] = fu, fv
    u0[keep] = np.asarray(u_src)[src[keep]]
    v0[keep] = np.asarray(v_src)[src[keep]]
    corr = None
    if phi is not None:
        if ell is None:
            raise ValueError("a corrected window needs ell")
        g_res = build_water_grid(res_fine, sub, factor=factor, boundary=Boundary())
        # each resolved component is the same fine cells in both grids
        first = np.zeros(g_res.n, dtype=np.int64)
        cr = g_res.component.ravel()
        idx = np.flatnonzero(cr >= 0)
        first[cr[idx[::-1]]] = idx[::-1]
        phi_local = np.asarray(phi)[gfine.ravel()[first]]
        corr = correction_from_phi(
            g_res, ell, phi_local, np.where(res_fine, u0, 0.0), np.where(res_fine, v0, 0.0)
        )
    ff = face_flow(
        np.where(res_fine, u0, 0.0),
        np.where(res_fine, v0, 0.0),
        res_fine,
        sub,
        correction=corr,
        undetermined=und,
    )
    # keep the window's own cells (the halo's inner faces are complete, its outer not)
    a0, a1 = (r0 - hr0) * factor, (r1 - hr0) * factor
    b0, b1 = (c0 - hc0) * factor, (c1 - hc0) * factor
    # the window's own geometry (origin at its south-west corner, ``row0`` 0: the voyage
    # code locates points from ``west``/``south``)
    g0 = SphericalGeometry(
        geometry.west + c0 * factor * geometry.dlon,
        geometry.south + (geometry.row0 + r0 * factor) * geometry.dlat,
        geometry.dlon,
        geometry.dlat,
        geometry.radius,
    )
    crop = FaceFlow(
        g0,
        ff.ux[a0:a1, b0 : b1 + 1].copy(),
        ff.vy[a0 : a1 + 1, b0:b1].copy(),
        ff.state[a0:a1, b0:b1].copy(),
    )
    return WindowFlow(
        crop,
        (r0 * factor, r1 * factor, c0 * factor, c1 * factor),
        np.where(res_fine, gfine, -1)[a0:a1, b0:b1].astype(np.int64),
        u0[a0:a1, b0:b1],
        v0[a0:a1, b0:b1],
    )


def undetermined_share(flow: FaceFlow) -> float:
    """Share of the window's water cells without a reference value."""
    w = flow.state != CellState.LAND
    return float((flow.state[w] == CellState.UNDETERMINED).mean()) if w.any() else 0.0


def east_north_xyz(u: Any, v: Any, lon: Any, lat: Any) -> FloatArray:
    """Re-export of :func:`~eranshahr.ocean.fill.east_north_to_xyz`."""
    return east_north_to_xyz(u, v, lon, lat)


# ------------------------------------------------------------------ solving


class DirectSolver:
    """``splu`` of the matrix (the 15' default)."""

    spec: Final = {"method": "splu"}

    def __init__(self, matrix: Any) -> None:
        import scipy.sparse.linalg as spla

        self.matrix = matrix
        self.lu = spla.splu(matrix.tocsc())

    def solve(self, b: FloatArray) -> tuple[FloatArray, dict[str, Any]]:
        x = np.asarray(self.lu.solve(b), dtype=np.float64)
        r = b - self.matrix @ x
        nb = float(np.sqrt(b @ b))
        return x, {"rel_residual": float(np.sqrt(r @ r)) / nb if nb else 0.0}


class PCGSolver:
    """Two-level preconditioned CG (:mod:`eranshahr.ocean.iterative`)."""

    def __init__(
        self,
        system: CoarseSystem,
        resolved: NDArray[np.bool_],
        ell: float,
        ncols: int,
        *,
        block: int = 4,
        rtol: float = 1e-10,
    ) -> None:
        from eranshahr.ocean.iterative import (
            TwoLevelPreconditioner,
            _restricted,
            aggregates,
            system_matrix,
        )

        n, area, i, j, ax, w, d = _restricted(system, resolved)
        self.matrix = system_matrix(n, area, i, j, w, d, ell)
        line = system_matrix(n, area, i, j, w, d, ell, axis=ax, keep_axis=0)
        agg = aggregates(system.comp_cell[resolved], ncols, i, j, block)
        self.precond = TwoLevelPreconditioner(self.matrix, line, agg)
        self.rtol = rtol

    def solve(self, b: FloatArray) -> tuple[FloatArray, dict[str, Any]]:
        from eranshahr.ocean.iterative import pcg

        res = pcg(self.matrix, b, self.precond, rtol=self.rtol)
        if not res.converged:
            raise RuntimeError(f"PCG did not converge ({res.iterations} iterations)")
        return res.x, {
            "rel_residual": res.true_rel_residual,
            "iterations": res.iterations,
            "seconds": res.seconds,
        }


def pcg_spec(block: int = 4, rtol: float = 1e-10) -> dict[str, Any]:
    return {
        "method": "pcg-two-level",
        "smoother": "x-line, damped 0.7",
        "aggregate_block": block,
        "rtol": rtol,
        "x0": "zero",
    }


@dataclass
class FieldRunner:
    """Writes the products of one sea level and grid (module docstring) into
    ``cache_dir``, skipping those already there. ``source(month)`` returns the
    reference's flat ``(u, v)`` source arrays of a month."""

    cache_dir: Path
    inputs: Mapping[str, Any]
    level: float
    factor: int
    ncols: int
    geometry: SphericalGeometry
    system: CoarseSystem
    terms: Any
    source: Callable[[int], tuple[FloatArray, FloatArray]]
    licence: Any
    provenance: str
    source_files: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        from eranshahr.ocean.tiles import TiledReference

        self.tref = TiledReference(self.system, self.terms)
        self.lon, self.lat = component_centres(
            self.system.comp_cell, self.geometry, self.factor, self.ncols
        )
        self.log: list[dict[str, Any]] = []

    def _spec(self, kind: str, **kw: Any) -> dict[str, Any]:
        return field_spec(kind, self.inputs, level=self.level, factor=self.factor, **kw)

    def _write(self, kind: str, spec: dict[str, Any], arrays: dict[str, Any], **attrs: Any) -> Any:
        from eranshahr.data.cache import write_product

        return write_product(
            self.cache_dir,
            f"ocean-global-{kind}",
            spec,
            arrays,
            licence=self.licence,
            provenance=self.provenance,
            source_files=self.source_files,
            attrs=attrs,
        )

    def _cached(self, kind: str, spec: dict[str, Any]) -> bool:
        from eranshahr.data.cache import read_product

        return read_product(self.cache_dir, f"ocean-global-{kind}", spec) is not None

    def write_system(self) -> None:
        spec = self._spec("system")
        if self._cached("system", spec):
            return
        s = self.system
        self._write(
            "system",
            spec,
            {
                "comp_cell": s.comp_cell,
                "area": s.area,
                "resolved": self.tref.resolved,
                "known": self.tref.known,
                "op_i": s.op_i,
                "op_j": s.op_j,
                "op_axis": s.op_axis.astype(np.int8),
                "op_width": s.op_width,
                "op_dist": s.op_dist,
            },
            components=int(s.n),
            openings=int(s.op_i.size),
            resolved=int(self.tref.resolved.sum()),
            known=int(self.tref.known.sum()),
        )

    def _month(self, month: int) -> tuple[FloatArray, FloatArray, FloatArray]:
        u, v = self.source(month)
        cval = self.tref.fill(u, v)
        s = self.tref.coast_sum(u, v, cval)
        mom = self.tref.coast_moments(u, v, cval)
        return cval, s, mom

    def run(
        self,
        ells: tuple[float, ...],
        months: tuple[int, ...],
        make_solver: Callable[[Any, float], Any],
        solver_spec: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Solve and write every missing (ell, month) in the given orders."""
        from eranshahr.ocean.tiles import resolved_matrix

        self.write_system()
        res = self.tref.resolved
        for ell in ells:
            todo = [
                m
                for m in months
                if not self._cached(
                    "solution", self._spec("solution", month=m, ell=ell, solver=solver_spec)
                )
            ]
            if not todo:
                continue
            solver = make_solver(resolved_matrix(self.system, res, ell), ell)
            for m in todo:
                cval, s, mom = self._month(m)
                ref_spec = self._spec("reference", month=m)
                ue, vn = component_vectors(cval, self.lon, self.lat)
                if not self._cached("reference", ref_spec):
                    self._write(
                        "reference",
                        ref_spec,
                        {"u": ue.astype(np.float32), "v": vn.astype(np.float32)},
                    )
                b = -(ell**2) * s[res]
                x, info = solver.solve(b)
                phi = np.full(self.system.n, np.nan)
                phi[res] = x
                gx, gy = self.tref.component_gradient(np.where(res, phi, 0.0), mom)
                uc = np.where(res, ue + gx, np.nan)
                vc = np.where(res, vn + gy, np.nan)
                spec = self._spec("solution", month=m, ell=ell, solver=solver_spec)
                self._write(
                    "solution",
                    spec,
                    {"phi": phi, "u": uc.astype(np.float32), "v": vc.astype(np.float32)},
                    **{k: v for k, v in info.items() if k != "seconds"},
                )
                self.log.append({"ell": ell, "month": m, **info})
            del solver  # free the factorisation before the next ell
        return self.log


def load_product(
    cache_dir: Path,
    kind: str,
    inputs: Mapping[str, Any],
    *,
    level: float,
    factor: int,
    **kw: Any,
) -> dict[str, NDArray[Any]]:
    """The arrays of a cached product; raises if it is missing."""
    from eranshahr.data.cache import read_product

    spec = field_spec(kind, inputs, level=level, factor=factor, **kw)
    prod = read_product(cache_dir, f"ocean-global-{kind}", spec)
    if prod is None:
        raise FileNotFoundError(
            f"no cached {kind} product for level {level}, factor {factor}, {kw} in {cache_dir}"
        )
    return prod.arrays()
