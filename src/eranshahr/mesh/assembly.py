"""Finite-element matrices for P1 fields, assembled with scikit-fem.

Owner: impl-fields.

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
    "stiffness_matrix",
    "to_skfem",
]


def to_skfem(mesh: Mesh) -> Any:
    """The mesh as ``skfem.MeshTri`` with the same node and triangle order (so DOF ``i``
    is node ``i`` for the P1 element ``ElementTriP1``)."""
    return skfem.MeshTri(
        np.ascontiguousarray(mesh.nodes.T),
        np.ascontiguousarray(mesh.triangles.T),
        sort_t=False,
    )


class _Cache:
    """Per-mesh assembled data (weakly keyed: dropped with the mesh)."""

    def __init__(self, mesh: Mesh) -> None:
        self.basis = skfem.Basis(to_skfem(mesh), skfem.ElementTriP1())
        self._mass: scipy.sparse.csr_matrix | None = None
        self._unit_stiffness: scipy.sparse.csr_matrix | None = None

    @property
    def mass(self) -> scipy.sparse.csr_matrix:
        if self._mass is None:
            self._mass = _symmetric_csr(_MASS.assemble(self.basis))
        return self._mass

    @property
    def unit_stiffness(self) -> scipy.sparse.csr_matrix:
        if self._unit_stiffness is None:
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
