"""Bringing data onto the mesh (rasters, Gaussian kernels) and back to grids.

Owner: impl-fields (``Raster`` and ``GaussianKernel`` are contract and implemented).

Coordinates are planar metres. Rasters are given in the run's projection (reprojecting
from lon/lat is the data-loading code's job, P3). On a sphere patch (G1) they are the
patch's chart plane (``Mesh.xy``): kernels are Gaussians in that plane, integrated over the
flat triangles (quadrature points mapped into the plane, areas spherical), so the interior
kernels' totals are still conserved exactly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.features import cut as _cut
from eranshahr.layers.base import Points, Values, as_points
from eranshahr.mesh.assembly import lumped_mass_vector, mass_matrix
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh

__all__ = ["GaussianKernel", "Raster", "project_kernels", "project_raster", "to_raster"]


@dataclass(frozen=True, eq=False, init=False)
class Raster:
    """A regular grid of cell values in projected metres.

    ``values[j, i]`` is the value of the cell spanning
    ``[x0 + i*dx, x0 + (i+1)*dx] x [y0 + j*dy, y0 + (j+1)*dy]``: row ``j`` grows
    *northward* (flip north-up image rows before constructing). ``origin = (x0, y0)`` is the
    lower-left corner of cell ``(0, 0)``; ``spacing = (dx, dy) > 0``. Values are cell
    averages (piecewise constant); NaN marks no data.
    """

    origin: tuple[float, float]
    spacing: tuple[float, float]
    values: NDArray[np.float64]

    def __init__(
        self, origin: tuple[float, float], spacing: tuple[float, float], values: ArrayLike
    ) -> None:
        vals = np.array(values, dtype=np.float64)
        if vals.ndim != 2 or vals.size == 0:
            raise ValueError(f"raster values must be a non-empty 2-D array, got {vals.shape}")
        dx, dy = (float(s) for s in spacing)
        if not (dx > 0 and dy > 0 and np.isfinite(dx) and np.isfinite(dy)):
            raise ValueError(f"spacing must be positive, got {spacing}")
        x0, y0 = (float(o) for o in origin)
        if not (np.isfinite(x0) and np.isfinite(y0)):
            raise ValueError(f"origin must be finite, got {origin}")
        vals.setflags(write=False)
        object.__setattr__(self, "values", vals)
        object.__setattr__(self, "origin", (x0, y0))
        object.__setattr__(self, "spacing", (dx, dy))

    @property
    def shape(self) -> tuple[int, int]:
        """``(ny, nx)``."""
        ny, nx = self.values.shape
        return ny, nx

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)`` of the covered area."""
        ny, nx = self.shape
        x0, y0 = self.origin
        dx, dy = self.spacing
        return x0, y0, x0 + nx * dx, y0 + ny * dy

    def cell_centers(self) -> Points:
        """``(ny * nx, 2)`` cell centres, row-major (matching ``values.ravel()``)."""
        ny, nx = self.shape
        x0, y0 = self.origin
        dx, dy = self.spacing
        gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * dx, y0 + (np.arange(ny) + 0.5) * dy)
        return np.column_stack([gx.ravel(), gy.ravel()])

    def sample(self, points: ArrayLike) -> Values:
        """Value of the cell containing each point (piecewise constant); NaN outside.
        A point on a shared cell edge belongs to the cell above/right of it, except on the
        raster's outer max edges, which belong to the last cell."""
        pts = as_points(points)
        ny, nx = self.shape
        x0, y0 = self.origin
        dx, dy = self.spacing
        fi = (pts[:, 0] - x0) / dx
        fj = (pts[:, 1] - y0) / dy
        inside = (fi >= 0) & (fi <= nx) & (fj >= 0) & (fj <= ny)
        i = np.clip(np.floor(np.where(inside, fi, 0)).astype(np.intp), 0, nx - 1)
        j = np.clip(np.floor(np.where(inside, fj, 0)).astype(np.intp), 0, ny - 1)
        out: Values = np.where(inside, self.values[j, i], np.nan)
        return out


@dataclass(frozen=True, slots=True)
class GaussianKernel:
    """An isotropic 2-D Gaussian: total ``mass`` (e.g. persons) spread around ``center``
    (metres) with standard deviation ``sigma`` (metres). Density
    ``mass / (2 pi sigma**2) * exp(-r**2 / (2 sigma**2))`` per square metre: "about N
    people here, give or take sigma metres"."""

    center: tuple[float, float]
    mass: float
    sigma: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.mass) and self.mass >= 0):
            raise ValueError(f"mass must be finite and non-negative, got {self.mass}")
        if not (np.isfinite(self.sigma) and self.sigma > 0):
            raise ValueError(f"sigma must be positive, got {self.sigma}")
        if not all(np.isfinite(c) for c in self.center):
            raise ValueError(f"center must be finite, got {self.center}")

    def density(self, points: ArrayLike) -> Values:
        pts = as_points(points)
        r2 = ((pts - np.asarray(self.center)) ** 2).sum(axis=1)
        out: Values = self.mass / (2 * np.pi * self.sigma**2) * np.exp(-0.5 * r2 / self.sigma**2)
        return out


def project_raster(
    mesh: Mesh, raster: Raster, *, lumped: bool = False, fill: float | None = None
) -> MeshField:
    """L2 projection of the piecewise-constant raster onto P1: solve ``M u = b`` with
    ``b_i = ∫ φ_i r dA`` (``M`` consistent, or lumped if ``lumped``).

    The load vector should be exact: ``b = Σ_cells r_c · cut_weights(mesh, cell_c)``
    (``eranshahr.features.cut``; one row per cell with ``cut_matrix``), so ``Σ b = ∫ r``
    over the mesh exactly and the projection conserves it with either ``M``.
    Where the mesh is not covered by the raster or the raster is NaN, ``fill`` is used if
    given (e.g. ``0.0`` for a land-only population raster on a mesh that includes sea);
    otherwise ``ValueError``.

    Choice of ``M``: consistent (default) converges as O(h²) in the L2 norm but
    overshoots, possibly below zero, at discontinuities; lumped is non-negative for
    non-negative data (use it for densities) but only O(h) on unstructured meshes.
    """
    if fill is not None and not np.isfinite(fill):
        raise ValueError(f"fill must be finite, got {fill}")
    lumped_vec = lumped_mass_vector(mesh)
    cells, data = _overlapping_cells(mesh, raster)
    if len(cells):
        weights = scipy.sparse.csr_matrix(_cut.cut_matrix(mesh, list(cells)))
        cell_area = raster.spacing[0] * raster.spacing[1]
        overlap = np.asarray(weights.sum(axis=1)).ravel()
        missing = np.isnan(data) & (overlap > _COVER_RTOL * cell_area)
        if fill is None and np.any(missing):
            raise ValueError(
                f"raster has no data (NaN) in {int(missing.sum())} cell(s) over the mesh; "
                "pass fill=... to use a value there"
            )
        data = np.where(np.isnan(data), 0.0 if fill is None else fill, data)
        load = np.asarray(weights.T @ data, dtype=np.float64).ravel()
        covered = np.asarray(weights.sum(axis=0)).ravel()
    else:
        load = np.zeros(mesh.n_nodes)
        covered = np.zeros(mesh.n_nodes)
    uncovered = lumped_vec - covered
    uncovered[np.abs(uncovered) <= _COVER_RTOL * lumped_vec] = 0.0
    if np.any(uncovered > 0):
        if fill is None:
            raise ValueError(
                f"raster does not cover the mesh ({float(uncovered.sum()):.6g} m² uncovered); "
                "pass fill=... to use a value there"
            )
        load = load + fill * uncovered
    if lumped:
        values = load / lumped_vec
    else:
        values = scipy.sparse.linalg.splu(scipy.sparse.csc_matrix(mass_matrix(mesh))).solve(load)
    return MeshField(mesh, values)


_COVER_RTOL = 1e-9
"""Relative area below which a raster cell's overlap with the mesh (or a node's
uncovered share) is round-off from the cut, not real coverage."""


def _overlapping_cells(mesh: Mesh, raster: Raster) -> tuple[NDArray[np.object_], Values]:
    """Boxes of the raster cells whose extent meets the mesh's bounding box, and their
    values (row-major order)."""
    xmin, ymin, xmax, ymax = mesh.bounds
    x0, y0 = raster.origin
    dx, dy = raster.spacing
    ny, nx = raster.shape
    i0 = max(math.floor((xmin - x0) / dx), 0)
    i1 = min(math.ceil((xmax - x0) / dx), nx)
    j0 = max(math.floor((ymin - y0) / dy), 0)
    j1 = min(math.ceil((ymax - y0) / dy), ny)
    if i0 >= i1 or j0 >= j1:
        return np.empty(0, dtype=object), np.empty(0)
    grid_i, grid_j = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1))
    gi, gj = grid_i.ravel(), grid_j.ravel()
    boxes = shapely.box(x0 + gi * dx, y0 + gj * dy, x0 + (gi + 1) * dx, y0 + (gj + 1) * dy)
    data: Values = np.array(raster.values[gj, gi], dtype=np.float64)
    return np.asarray(boxes, dtype=object), data


def project_kernels(
    mesh: Mesh, kernels: Sequence[GaussianKernel], *, background: float = 0.0
) -> MeshField:
    """Nodal density (mass per m²) whose integral equals the kernels' total mass inside
    the mesh, and which is non-negative.

    Contract: ``field.integrate() == background * mesh.area + Σ_k mass_k * inside_k`` and
    values ``>= background >= 0`` (``ValueError`` for a negative background). Each
    kernel falls in exactly one class, decided by ``h_k``, the mean edge length of the
    triangle containing (or, off the mesh, the nearest to) its centre:

    1. *narrow* (``sigma < h_k / 2``): a point mass. ``inside_k = 1`` if the centre is on
       the mesh (its mass is deposited through that triangle's barycentric weights),
       else ``0`` (dropped);
    2. *interior* (not narrow, and the disc of radius ``6 sigma`` lies inside the mesh
       domain): ``inside_k = 1``; the kernel's load vector is normalised to sum to
       ``mass_k`` exactly, so the total matches to round-off (relative 1e-12);
    3. *boundary* (otherwise): ``inside_k`` is the kernel's mass over the mesh domain;
       the load vector must match it within ``1e-4 * mass_k`` (tests compare against
       ``erf`` for a straight boundary; sub-triangulate near the kernel as needed).

    Method: lumped L2 projection ``u_i = background + b_i / (∫ φ_i dA)`` with ``b`` the
    kernels' load vector, which is non-negative and conserves ``Σ b`` exactly.

    Quadrature (classes 2 and 3): every triangle within ``KERNEL_RADIUS * sigma`` of the
    centre is split uniformly into sub-triangles no longer than ``sigma`` and
    integrated with a 7-point degree-5 rule with positive weights and interior points
    (so the load is non-negative). The mass beyond ``8 sigma`` (relative ``exp(-32)``)
    is ignored.
    """
    background = float(background)
    if not (np.isfinite(background) and background >= 0):
        raise ValueError(f"background must be finite and non-negative, got {background}")
    lumped_vec = lumped_mass_vector(mesh)
    nodes_out: list[NDArray[np.intp]] = []
    loads_out: list[NDArray[np.float64]] = []
    if kernels:
        centers = np.array([k.center for k in kernels], dtype=np.float64).reshape(-1, 2)
        tri, bary = mesh.barycentric(centers)
        home = _home_triangles(mesh, centers, tri)
        h = mesh.edge_lengths[mesh.triangle_edges[home]].mean(axis=1)
        dist = _distance_to_boundary(mesh, centers)
        for k, kernel in enumerate(kernels):
            if kernel.mass == 0:
                continue
            if kernel.sigma < h[k] / 2:
                if tri[k] >= 0:
                    lam = np.clip(bary[k], 0.0, None)
                    nodes_out.append(mesh.triangles[tri[k]])
                    loads_out.append(kernel.mass * lam / lam.sum())
                continue
            idx, load = _kernel_load(mesh, kernel)
            if tri[k] >= 0 and dist[k] >= INTERIOR_RADIUS * kernel.sigma:
                total = float(load.sum())
                load = load * (kernel.mass / total)
            nodes_out.append(idx)
            loads_out.append(load)
    if nodes_out:
        b = np.bincount(
            np.concatenate(nodes_out), weights=np.concatenate(loads_out), minlength=mesh.n_nodes
        )
    else:
        b = np.zeros(mesh.n_nodes)
    return MeshField(mesh, background + b / lumped_vec)


INTERIOR_RADIUS = 6.0
"""A kernel is *interior* when the disc of this many sigmas around it is in the domain."""
KERNEL_RADIUS = 8.0
"""Kernels are integrated over triangles within this many sigmas of their centre."""
_SUBDIVISION = 1.0
"""Sub-triangles are at most ``sigma / _SUBDIVISION`` across."""
_MAX_SUBDIVISION = 256


def _home_triangles(mesh: Mesh, centers: Points, tri: NDArray[np.intp]) -> NDArray[np.intp]:
    """The containing triangle, or for centres off the mesh the nearest one (lowest
    index among ties)."""
    home = tri.copy()
    off = np.flatnonzero(tri < 0)
    if len(off):
        pairs = mesh.triangle_tree.query_nearest(shapely.points(centers[off]), all_matches=True)
        q, t = pairs
        order = np.lexsort((t, q))
        q, t = q[order], t[order]
        first = np.ones(len(q), dtype=bool)
        first[1:] = q[1:] != q[:-1]
        home[off[q[first]]] = t[first]
    return home


def _distance_to_boundary(mesh: Mesh, points: Points) -> NDArray[np.float64]:
    """Distance (metres) from each point to the domain boundary."""
    segs = mesh.xy[mesh.edges[mesh.boundary_edges]]
    boundary = shapely.multilinestrings(shapely.linestrings(segs))
    out: NDArray[np.float64] = shapely.distance(shapely.points(points), boundary)
    return out


@cache
def _subdivided_rule(n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Quadrature on a triangle split uniformly into ``n**2`` sub-triangles:
    barycentric coordinates ``(P, 3)`` of the points in the parent, and weights ``(P,)``
    as fractions of the parent's area (positive, summing to 1)."""
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    up = ii + jj <= n - 1
    down = ii + jj <= n - 2
    iu, ju = ii[up], jj[up]
    idn, jdn = ii[down], jj[down]
    # sub-triangle corners as (l1, l2) = (i, j) / n
    corners = (
        np.concatenate(
            [
                np.stack(
                    [
                        np.column_stack([iu, ju]),
                        np.column_stack([iu + 1, ju]),
                        np.column_stack([iu, ju + 1]),
                    ],
                    axis=1,
                ),
                np.stack(
                    [
                        np.column_stack([idn + 1, jdn]),
                        np.column_stack([idn + 1, jdn + 1]),
                        np.column_stack([idn, jdn + 1]),
                    ],
                    axis=1,
                ),
            ]
        ).astype(np.float64)
        / n
    )  # (S, 3, 2)
    ref_lam, ref_w = _RADON
    pts12 = np.einsum("qc,scd->sqd", ref_lam, corners).reshape(-1, 2)
    lam = np.column_stack([1.0 - pts12.sum(axis=1), pts12])
    weights = np.tile(ref_w, len(corners)) / len(corners)
    lam.setflags(write=False)
    weights.setflags(write=False)
    return lam, weights


def _radon_rule() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Radon's 7-point degree-5 rule on a triangle (barycentric points, unit weights)."""
    r = math.sqrt(15.0)
    a, b = (6 - r) / 21, (9 + 2 * r) / 21
    c, d = (6 + r) / 21, (9 - 2 * r) / 21
    lam = np.array(
        [[1 / 3, 1 / 3, 1 / 3], [a, a, b], [a, b, a], [b, a, a], [c, c, d], [c, d, c], [d, c, c]]
    )
    w1, w2 = (155 - r) / 1200, (155 + r) / 1200
    w = np.array([9 / 40, w1, w1, w1, w2, w2, w2])
    return lam, w


_RADON = _radon_rule()


def _kernel_load(
    mesh: Mesh, kernel: GaussianKernel
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Node indices and contributions ``∫_T density · φ_i`` over the mesh triangles
    within ``KERNEL_RADIUS * sigma`` of the centre (non-negative)."""
    center = shapely.points(np.asarray(kernel.center, dtype=np.float64))
    near = np.sort(
        mesh.triangle_tree.query(center, predicate="dwithin", distance=KERNEL_RADIUS * kernel.sigma)
    )
    if len(near) == 0:
        return np.empty(0, dtype=np.intp), np.empty(0)
    longest = mesh.edge_lengths[mesh.triangle_edges[near]].max(axis=1)
    levels = np.clip(np.ceil(longest * _SUBDIVISION / kernel.sigma), 1, _MAX_SUBDIVISION).astype(
        np.intp
    )
    idx_parts: list[NDArray[np.intp]] = []
    load_parts: list[NDArray[np.float64]] = []
    for n in np.unique(levels).tolist():
        tris = near[levels == n]
        lam, w = _subdivided_rule(int(n))
        corners = mesh.nodes[mesh.triangles[tris]]  # (T, 3, 2) (sphere: (T, 3, 3))
        pts = np.einsum("qk,tkd->tqd", lam, corners)  # (T, Q, 2)
        if mesh.is_sphere:
            if mesh.chart is None:
                raise ValueError("kernels on a sphere mesh need a patch with a chart")
            flat = mesh.chart.to_plane(pts.reshape(-1, 3))
        else:
            flat = pts.reshape(-1, 2)
        dens = kernel.density(flat).reshape(len(tris), len(w))
        scaled = dens * w * mesh.triangle_areas[tris][:, None]  # (T, Q)
        contrib = scaled @ lam  # (T, 3)
        idx_parts.append(mesh.triangles[tris].ravel())
        load_parts.append(contrib.ravel())
    return np.concatenate(idx_parts), np.concatenate(load_parts)


def to_raster(
    field: MeshField,
    origin: tuple[float, float],
    spacing: tuple[float, float],
    shape: tuple[int, int],
) -> Raster:
    """Export a field to a grid: each cell takes the field's value at its centre (NaN for
    centres off the mesh). ``shape`` is ``(ny, nx)``."""
    ny, nx = (int(n) for n in shape)
    if ny < 1 or nx < 1:
        raise ValueError(f"shape must be positive (ny, nx), got {shape}")
    grid = Raster(origin, spacing, np.zeros((ny, nx)))
    values = field.evaluate(grid.cell_centers()).reshape(ny, nx)
    return Raster(grid.origin, grid.spacing, values)
