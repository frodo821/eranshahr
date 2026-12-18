"""An iterative solver for the correction system on grids too large for a direct
factorisation (``docs/ocean-currents.md`` §5, the global stage).

The matrix of :mod:`eranshahr.ocean.correction` is symmetric positive definite (an
M-matrix: positive diagonal ``A_i + ell^2 sum_j W_ij/d_ij``, non-positive off-diagonal
``-ell^2 W_ij/d_ij``, strictly diagonally dominant by ``A_i``), so conjugate gradients
apply. Two features of the global lon/lat grid make plain diagonal scaling slow:

- **ell >> h**: the condition number grows like ``1 + 4 ell^2 / h^2`` (about 2e4 for
  ell = 500 km at 4');
- **polar rows**: an x-opening has ``W/d ~ 1 / cos(lat)`` and a y-opening ``~ cos(lat)``,
  so near the poles the x couplings dominate by ``1 / cos^2(lat)`` (about 3e6 in the
  last 4' row at 89.97 N).

:class:`TwoLevelPreconditioner` handles both:

- a damped **line smoother** ``S = omega L^{-1}`` (``omega`` = 0.7): ``L`` is the
  matrix with only its x couplings (the diagonal is the full one), i.e. one (periodic)
  chain of components per grid row, factorised once (``splu``; nearly tridiagonal, so
  cheap). It solves the strong along-row couplings exactly, so the anisotropy of the
  polar rows does not slow the iteration. Undamped (``omega`` = 1) it does not smooth
  error that oscillates from row to row (its factor there is close to -1): on the Red
  Sea at 1' that took 275-600 iterations against 40 with ``omega`` = 0.7;
- a **coarse correction** on aggregates: the components of ``block`` x ``block``
  computation cells that are joined inside the block (connected components of the
  openings inside it: an aggregate never spans land between two water bodies), with
  piecewise-constant prolongation ``P`` and the Galerkin matrix ``P^T A P`` factorised
  directly. It removes the smooth error that the ell^2 Laplacian makes slow.

The preconditioner is the symmetric two-grid cycle ``z = S r``,
``z += P Ac^{-1} P^T (r - A z)``, ``z += S (r - A z)``: symmetric, and positive definite
because ``S^{-1} + S^{-T} - A = (2 / omega) L - A`` is (``L`` keeps the full diagonal, so
for ``omega <= 1`` the matrix has a diagonal at least that of ``A`` and off-diagonal
entries of at most the same absolute size: strictly diagonally dominant).

:func:`pcg` is the textbook preconditioned conjugate gradient from ``x0 = 0`` (no warm
start, so a solution never depends on what was solved before), stopping when
``||b - A x||_2 <= rtol ||b||_2`` (the recursively updated residual; the true residual is
returned too). All operations are deterministic for a given input.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

__all__ = [
    "JacobiPreconditioner",
    "PCGResult",
    "TwoLevelPreconditioner",
    "aggregates",
    "line_matrix",
    "pcg",
    "system_matrix",
]

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]


def system_matrix(
    n: int,
    area: FloatArray,
    op_i: IntArray,
    op_j: IntArray,
    op_width: FloatArray,
    op_dist: FloatArray,
    ell: float,
    *,
    axis: IntArray | None = None,
    keep_axis: int | None = None,
) -> sp.csr_matrix:
    """The correction matrix (CSR) of a coarse system; with ``keep_axis`` only the
    off-diagonal couplings of openings along that axis are kept (the diagonal stays the
    full one)."""
    k = ell**2 * op_width / op_dist
    diag = area + np.bincount(op_i, weights=k, minlength=n)
    diag += np.bincount(op_j, weights=k, minlength=n)
    if keep_axis is not None:
        if axis is None:
            raise ValueError("keep_axis needs the openings' axis")
        sel = axis == keep_axis
        op_i, op_j, k = op_i[sel], op_j[sel], k[sel]
    rows = np.concatenate([np.arange(n), op_i, op_j])
    cols = np.concatenate([np.arange(n), op_j, op_i])
    vals = np.concatenate([diag, -k, -k])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def line_matrix(system: Any, ell: float, resolved: NDArray[np.bool_] | None = None) -> Any:
    """:func:`system_matrix` of a ``CoarseSystem`` (restricted to ``resolved``) with only
    its x couplings: the line smoother's matrix."""
    n, area, i, j, ax, w, d = _restricted(system, resolved)
    return system_matrix(n, area, i, j, w, d, ell, axis=ax, keep_axis=0)


def _restricted(
    system: Any, resolved: NDArray[np.bool_] | None
) -> tuple[int, FloatArray, IntArray, IntArray, IntArray, FloatArray, FloatArray]:
    if resolved is None:
        return (
            int(system.n),
            system.area,
            system.op_i,
            system.op_j,
            system.op_axis,
            system.op_width,
            system.op_dist,
        )
    keep = np.asarray(resolved, dtype=bool)
    new = np.cumsum(keep) - 1
    sel = keep[system.op_i]
    return (
        int(keep.sum()),
        system.area[keep],
        new[system.op_i[sel]],
        new[system.op_j[sel]],
        system.op_axis[sel],
        system.op_width[sel],
        system.op_dist[sel],
    )


def aggregates(
    comp_cell: IntArray,
    ncols: int,
    op_i: IntArray,
    op_j: IntArray,
    block: int,
) -> IntArray:
    """Aggregate index of every component: the components of ``block x block``
    computation cells (``comp_cell`` flat ``row * ncols + col``) that the openings join
    inside the block. Numbered by first component (deterministic)."""
    n = comp_cell.size
    row, col = np.divmod(np.asarray(comp_cell, dtype=np.int64), ncols)
    nbc = -(-ncols // block)
    blk = (row // block) * nbc + col // block
    same = blk[op_i] == blk[op_j]
    g = sp.coo_matrix(
        (np.ones(int(same.sum()), dtype=np.int8), (op_i[same], op_j[same])), shape=(n, n)
    )
    _k, lab = connected_components(g.tocsr(), directed=False)
    # renumber by first appearance so the numbering does not depend on scipy's
    _u, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    out: IntArray = rank[inv.ravel()].astype(np.int64)
    return out


class TwoLevelPreconditioner:
    """The symmetric two-grid preconditioner of the module docstring for the matrix
    ``a`` with line matrix ``line`` and aggregates ``agg``."""

    def __init__(self, a: sp.csr_matrix, line: Any, agg: IntArray, omega: float = 0.7) -> None:
        if not 0 < omega <= 1:
            raise ValueError(f"omega must be in (0, 1], got {omega}")
        t = time.perf_counter()
        self.omega = float(omega)
        self.a = sp.csr_matrix(a)
        self.n = self.a.shape[0]
        self.agg = np.asarray(agg, dtype=np.int64)
        self.nagg = int(self.agg.max()) + 1 if self.n else 0
        self.line_lu = spla.splu(sp.csc_matrix(line), permc_spec="MMD_AT_PLUS_A")
        p = sp.csr_matrix(
            (np.ones(self.n), (np.arange(self.n), self.agg)), shape=(self.n, self.nagg)
        )
        ac = (p.T @ self.a @ p).tocsc()
        self.coarse_lu = spla.splu(ac)
        self.setup_s = time.perf_counter() - t
        self.line_nnz = int(self.line_lu.L.nnz + self.line_lu.U.nnz)
        self.coarse_nnz = int(self.coarse_lu.L.nnz + self.coarse_lu.U.nnz)

    def __call__(self, r: FloatArray) -> FloatArray:
        a, om = self.a, self.omega
        z = om * np.asarray(self.line_lu.solve(r), dtype=np.float64)
        rr = r - a @ z
        zc = self.coarse_lu.solve(np.bincount(self.agg, weights=rr, minlength=self.nagg))
        z += zc[self.agg]
        rr = r - a @ z
        z += om * self.line_lu.solve(rr)
        return z


class JacobiPreconditioner:
    """Diagonal scaling (for comparison)."""

    def __init__(self, a: sp.csr_matrix) -> None:
        self.inv = 1.0 / a.diagonal()

    def __call__(self, r: FloatArray) -> FloatArray:
        out: FloatArray = r * self.inv
        return out


@dataclass(frozen=True, slots=True)
class PCGResult:
    """A PCG solution: ``x``, the iterations, the recursive and true relative residuals
    ``||b - A x|| / ||b||``, whether ``rtol`` was reached, and the seconds."""

    x: FloatArray
    iterations: int
    rel_residual: float
    true_rel_residual: float
    converged: bool
    seconds: float


def pcg(
    a: Any,
    b: FloatArray,
    precond: Any,
    *,
    rtol: float = 1e-10,
    max_iter: int = 5000,
) -> PCGResult:
    """Preconditioned conjugate gradients from ``x0 = 0`` (module docstring)."""
    t0 = time.perf_counter()
    b = np.asarray(b, dtype=np.float64)
    x = np.zeros_like(b)
    bnorm = float(np.sqrt(b @ b))
    if bnorm == 0.0:
        return PCGResult(x, 0, 0.0, 0.0, True, time.perf_counter() - t0)
    r = b.copy()
    z = precond(r)
    p = z.copy()
    rz = float(r @ z)
    it = 0
    rel = 1.0
    while it < max_iter:
        ap = a @ p
        alpha = rz / float(p @ ap)
        x += alpha * p
        r -= alpha * ap
        it += 1
        rel = float(np.sqrt(r @ r)) / bnorm
        if rel <= rtol:
            break
        z = precond(r)
        rz_new = float(r @ z)
        p *= rz_new / rz
        p += z
        rz = rz_new
    res = b - a @ x
    true_rel = float(np.sqrt(res @ res)) / bnorm
    return PCGResult(x, it, rel, true_rel, rel <= rtol, time.perf_counter() - t0)
