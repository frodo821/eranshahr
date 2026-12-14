"""Finite-element matrices for P1 fields, assembled with scikit-fem (plane) or numpy
(sphere, and on request the plane).

Owner: impl-fields.

Sphere meshes (G1, ``docs/global.md`` §2.3) use the flat ("chord") triangle P1 element
(Dziuk 1988) with the per-triangle area correction ``σ_T`` (``Mesh.area_correction``)
multiplied into mass and stiffness, assembled in numpy: mass ``σ_T A/12 [2 1 1; 1 2 1;
1 1 2]``, stiffness ``σ_T κ̄_T (e_i · e_j) / (4 A)`` (the cotangent formula; ``e_i`` the edge
opposite vertex ``i``, ``κ̄_T`` the mean of a P1 diffusivity over the triangle, exact for
P1 ``κ``). Plane meshes keep scikit-fem (the regional results do not change);
:func:`numpy_mass_matrix` and :func:`numpy_stiffness_matrix` assemble any mesh in numpy
(equal to scikit-fem's to round-off on a plane mesh).

All matrices are ``scipy.sparse.csr_matrix`` of shape ``(N, N)`` indexed by mesh node,
symmetric, in SI-style units of the mesh (metres):

- consistent mass ``M_ij = ∫ φ_i φ_j dA`` (m²); ``M.sum() == mesh.area``;
- lumped mass: diagonal with ``M_ii = ∫ φ_i dA`` (the consistent row sums, also
  ``sum of area/3 over triangles at node i``); positive;
- stiffness ``K_ij = ∫ κ ∇φ_i · ∇φ_j dA`` (κ dimensionless by default, or a per-node
  diffusivity field interpolated as P1); every row sums to 0.

Natural (zero-flux Neumann) boundary conditions everywhere, so diffusion conserves the
total ``1ᵀ M u``. Results may be cached per mesh (``Mesh`` is hashable by identity, e.g.
a ``weakref.WeakKeyDictionary``).
"""

from __future__ import annotations

import weakref
from typing import Any

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import skfem
from numpy.typing import NDArray
from skfem.helpers import dot, grad

from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh

__all__ = [
    "diffusion_step",
    "lumped_mass_vector",
    "mass_matrix",
    "numpy_mass_matrix",
    "numpy_stiffness_matrix",
    "stiffness_matrix",
    "to_skfem",
]


def to_skfem(mesh: Mesh) -> Any:
    """The mesh as ``skfem.MeshTri`` with the same node and triangle order (so DOF ``i``
    is node ``i`` for the P1 element ``ElementTriP1``). Plane meshes only."""
    if mesh.is_sphere:
        raise ValueError("scikit-fem's MeshTri is planar: sphere meshes assemble in numpy")
    return skfem.MeshTri(
        np.ascontiguousarray(mesh.nodes.T),
        np.ascontiguousarray(mesh.triangles.T),
        sort_t=False,
    )


class _Cache:
    """Per-mesh assembled data (weakly keyed: dropped with the mesh)."""

    def __init__(self, mesh: Mesh) -> None:
        self.mesh = mesh
        self._basis: Any = None
        self._mass: scipy.sparse.csr_matrix | None = None
        self._unit_stiffness: scipy.sparse.csr_matrix | None = None

    @property
    def basis(self) -> Any:
        if self._basis is None:
            self._basis = skfem.Basis(to_skfem(self.mesh), skfem.ElementTriP1())
        return self._basis

    @property
    def mass(self) -> scipy.sparse.csr_matrix:
        if self._mass is None:
            if self.mesh.is_sphere:
                self._mass = numpy_mass_matrix(self.mesh)
            else:
                self._mass = _symmetric_csr(_MASS.assemble(self.basis))
        return self._mass

    @property
    def unit_stiffness(self) -> scipy.sparse.csr_matrix:
        if self._unit_stiffness is None:
            if self.mesh.is_sphere:
                self._unit_stiffness = numpy_stiffness_matrix(self.mesh)
            else:
                self._unit_stiffness = _zero_row_sums(_STIFFNESS.assemble(self.basis))
        return self._unit_stiffness


_CACHE: weakref.WeakKeyDictionary[Mesh, _Cache] = weakref.WeakKeyDictionary()


def _cache(mesh: Mesh) -> _Cache:
    entry = _CACHE.get(mesh)
    if entry is None:
        entry = _CACHE[mesh] = _Cache(mesh)
    return entry


def _mass_form(u: Any, v: Any, _w: Any) -> Any:
    return u * v


def _stiffness_form(u: Any, v: Any, _w: Any) -> Any:
    return dot(grad(u), grad(v))


def _weighted_stiffness_form(u: Any, v: Any, w: Any) -> Any:
    return w["kappa"] * dot(grad(u), grad(v))


_MASS: Any = skfem.BilinearForm(_mass_form)
_STIFFNESS: Any = skfem.BilinearForm(_stiffness_form)
_WEIGHTED_STIFFNESS: Any = skfem.BilinearForm(_weighted_stiffness_form)


def _symmetric_csr(matrix: Any) -> scipy.sparse.csr_matrix:
    """``matrix`` as CSR, symmetrised exactly (assembly is symmetric up to round-off)."""
    a = scipy.sparse.csr_matrix(matrix)
    sym = scipy.sparse.csr_matrix((a + a.T) * 0.5)
    sym.sum_duplicates()
    sym.sort_indices()
    return sym


def _zero_row_sums(matrix: Any) -> scipy.sparse.csr_matrix:
    """Symmetrise, then set each diagonal to minus its row's off-diagonal sum, so every
    row (and column) sums to zero to round-off: ``K 1 = 0`` exactly as the mathematics
    says, which is what makes diffusion conserve mass."""
    k = _symmetric_csr(matrix)
    diag = k.diagonal()
    off_sums = np.asarray(k.sum(axis=1)).ravel() - diag
    k = scipy.sparse.csr_matrix(k - scipy.sparse.diags(diag + off_sums))
    k.sum_duplicates()
    k.sort_indices()
    return k


def _flat_corners(mesh: Mesh) -> NDArray[np.float64]:
    """``(M, 3, d)`` triangle corners in metres (sphere: ``radius`` times the unit
    vectors, the chord triangles)."""
    out: NDArray[np.float64] = mesh.positions[mesh.triangles]
    return out


def _local_pairs(mesh: Mesh) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    tris = mesh.triangles
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    return rows, cols


def numpy_mass_matrix(mesh: Mesh) -> scipy.sparse.csr_matrix:
    """The consistent P1 mass matrix assembled in numpy, ``σ_T`` included (see the module
    docstring); symmetric CSR."""
    area = mesh.chord_areas * mesh.area_correction
    local = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
    data = (area[:, None, None] * local[None]).ravel()
    rows, cols = _local_pairs(mesh)
    m = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))
    return _symmetric_csr(m)


def numpy_stiffness_matrix(
    mesh: Mesh, kappa: NDArray[np.float64] | None = None
) -> scipy.sparse.csr_matrix:
    """The P1 stiffness matrix ``∫ κ ∇φ_i · ∇φ_j`` assembled in numpy (cotangent formula,
    ``σ_T`` included); ``kappa``: nodal diffusivity (P1), default 1. Rows sum to zero."""
    p = _flat_corners(mesh)
    e = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)  # e_i: edge opposite vertex i
    area = mesh.chord_areas
    dots = np.einsum("mid,mjd->mij", e, e)
    scale = mesh.area_correction / (4.0 * area)
    if kappa is not None:
        scale = scale * np.asarray(kappa, dtype=np.float64)[mesh.triangles].mean(axis=1)
    data = (scale[:, None, None] * dots).ravel()
    rows, cols = _local_pairs(mesh)
    k = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))
    return _zero_row_sums(k)


def lumped_mass_vector(mesh: Mesh) -> NDArray[np.float64]:
    """``∫ φ_i dA`` per node (m²): the sum of ``area / 3`` over the triangles at node
    ``i``. Positive; sums to ``mesh.area``. Matches whole-mesh ``MeshField.integrate``
    (``integrate() == lumped_mass_vector(mesh) @ values`` up to round-off)."""
    third = np.repeat(mesh.triangle_areas / 3.0, 3)
    out: NDArray[np.float64] = np.bincount(
        mesh.triangles.ravel(), weights=third, minlength=mesh.n_nodes
    )
    return out


def mass_matrix(mesh: Mesh, *, lumped: bool = False) -> scipy.sparse.csr_matrix:
    """Consistent or lumped P1 mass matrix (see module docstring)."""
    if lumped:
        return scipy.sparse.csr_matrix(scipy.sparse.diags(lumped_mass_vector(mesh)))
    return _cache(mesh).mass.copy()


def stiffness_matrix(mesh: Mesh, diffusivity: float | MeshField = 1.0) -> scipy.sparse.csr_matrix:
    """P1 stiffness matrix ``∫ κ ∇φ_i · ∇φ_j``; ``κ`` a constant or a nodal field
    (``κ >= 0``)."""
    if isinstance(diffusivity, MeshField):
        if diffusivity.mesh is not mesh:
            raise ValueError("the diffusivity field must live on the same mesh")
        if np.any(diffusivity.values < 0):
            raise ValueError("diffusivity must be non-negative")
        if mesh.is_sphere:
            return numpy_stiffness_matrix(mesh, diffusivity.values)
        entry = _cache(mesh)
        kappa = entry.basis.interpolate(diffusivity.values)
        return _zero_row_sums(_WEIGHTED_STIFFNESS.assemble(entry.basis, kappa=kappa))
    kappa_c = float(diffusivity)
    if not (np.isfinite(kappa_c) and kappa_c >= 0):
        raise ValueError(f"diffusivity must be finite and non-negative, got {diffusivity}")
    return scipy.sparse.csr_matrix(_cache(mesh).unit_stiffness * kappa_c)


def diffusion_step(
    field: MeshField,
    dt: float,
    diffusivity: float | MeshField,
    *,
    lumped: bool = True,
) -> MeshField:
    """One backward-Euler step of ``∂u/∂t = ∇·(κ∇u)`` with zero-flux boundaries:
    solve ``(M + dt K) u₁ = M u₀`` with a sparse *direct* solver (``splu``/``spsolve``;
    an iterative solver's tolerance would show up as a loss of mass).

    Units: ``dt`` in the run's time unit (years), ``κ`` in m² per that unit. Conserves
    ``∫u = 1ᵀ M u`` for both mass variants (``1ᵀ K = 0``), to round-off (relative 1e-10
    over tens of steps).

    Non-negativity is *not* guaranteed in general: it holds with ``lumped=True`` when
    ``M + dt K`` is an M-matrix, i.e. every off-diagonal ``K_ij <= 0`` (each interior
    edge's two opposite angles sum to at most pi and each boundary edge's opposite angle
    is at most pi/2, as on ``rectangle_mesh``). Constrained or graded meshes may violate
    this and produce small negative values.
    """
    dt = float(dt)
    if not (np.isfinite(dt) and dt >= 0):
        raise ValueError(f"dt must be finite and non-negative, got {dt}")
    mesh = field.mesh
    m = mass_matrix(mesh, lumped=lumped)
    k = stiffness_matrix(mesh, diffusivity)
    system = scipy.sparse.csc_matrix(m + dt * k)
    rhs = m @ field.values
    u1 = scipy.sparse.linalg.splu(system).solve(rhs)
    return field.with_values(u1)
