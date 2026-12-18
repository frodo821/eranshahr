"""The finite-volume correction of a reference flow (``docs/ocean-currents.md`` §3 ①).

On a :class:`~eranshahr.ocean.watergrid.WaterGrid`, with ``ell = sqrt(b/a)`` (m):

    A_i phi_i + ell^2 sum_{j~i} W_ij/d_ij (phi_i - phi_j)
        = -ell^2 sum_{f in coast(i)} L_f (Q0_f . n_f)

The left side holds only openings, the right side only coast fragments (outer ``open``
faces contribute nothing: ``d phi / dn = 0`` there). The matrix is symmetric positive
definite and depends only on the grid and ``ell``: :class:`CorrectionOperator`
factorises it once and solves for any number of months.

The corrected flow ``Q = Q0 + grad phi`` is given as normal velocities on faces:

- openings: ``q0n + (phi_j - phi_i) / d_ij`` in the +axis direction, where ``q0n`` is
  the length-weighted mean over the opening's fine faces of ``Q0 . e_axis`` (the mean of
  the two fine cells beside each face);
- coast fragments: ``q0n + d phi / dn`` with ``d phi / dn = -q0n`` (zero by construction);
- outer open faces: ``q0n`` unchanged.

:meth:`Correction.residual` re-evaluates the discrete equation of every component from
the face fluxes (independently of the assembled matrix); with the coast normal
velocities it is check C-1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from eranshahr.ocean.watergrid import FaceSet, WaterGrid

__all__ = ["Correction", "CorrectionOperator", "correction_from_phi"]

type FloatArray = NDArray[np.float64]


def _face_normal(u: FloatArray, v: FloatArray, faces: FaceSet) -> FloatArray:
    out: FloatArray = u[faces.cell] * faces.normal[:, 0] + v[faces.cell] * faces.normal[:, 1]
    return out


@dataclass(frozen=True, slots=True)
class Correction:
    """The solution for one reference flow (see the module docstring)."""

    grid: WaterGrid
    ell: float
    phi: FloatArray
    """``phi_i`` (m^2/s) per component."""
    opening_q0n: FloatArray
    opening_qn: FloatArray
    coast_q0n: FloatArray
    coast_qn: FloatArray
    outer_q0n: FloatArray

    def residual(self) -> FloatArray:
        """``A_i phi_i - ell^2 (sum of outward gradient fluxes)`` per component (m^4/s),
        recomputed from the face values: zero up to round-off when the system is solved
        (the coast gradient is ``coast_qn - coast_q0n``)."""
        g = self.grid
        op = g.openings
        flux = op.width * (self.phi[op.j] - self.phi[op.i]) / op.dist  # out of i, into j
        out_grad = np.bincount(op.i, weights=flux, minlength=g.n) - np.bincount(
            op.j, weights=flux, minlength=g.n
        )
        coast_grad = self.coast_qn - self.coast_q0n
        out_grad += np.bincount(g.coast.comp, weights=g.coast.length * coast_grad, minlength=g.n)
        res: FloatArray = g.area * self.phi - self.ell**2 * out_grad
        return res

    def relative_residual(self) -> float:
        """``max |residual| / max(A_i |phi_i| + ell^2 sum |L_f q0n_f|)`` (0 if all zero)."""
        g = self.grid
        scale = g.area * np.abs(self.phi) + self.ell**2 * np.bincount(
            g.coast.comp, weights=g.coast.length * np.abs(self.coast_q0n), minlength=g.n
        )
        top = float(scale.max()) if scale.size else 0.0
        if top == 0.0:
            return 0.0
        return float(np.abs(self.residual()).max()) / top

    def max_coast_normal(self) -> float:
        """Largest ``|Q . n|`` (m/s) on a coast fragment after the correction (C-1)."""
        return float(np.abs(self.coast_qn).max()) if self.coast_qn.size else 0.0

    def component_gradient(self) -> tuple[FloatArray, FloatArray]:
        """A cell-level estimate of the correction ``grad phi`` (east, north; m/s) per
        component: per axis, the length-weighted mean of the face gradients on its faces
        normal to that axis (openings on either side, and coast fragments whose gradient
        is ``-Q0 . n`` along their normal). Zero on an axis with no such face. For
        diagnostics (correction against distance from the coast), not for routing."""
        g = self.grid
        op = g.openings
        grad = (self.phi[op.j] - self.phi[op.i]) / op.dist
        coast_g = self.coast_qn - self.coast_q0n
        out = []
        for axis in (0, 1):
            sel = op.axis == axis
            w = op.width[sel]
            num = np.zeros(g.n)
            den = np.zeros(g.n)
            for side in (op.i[sel], op.j[sel]):
                num += np.bincount(side, weights=w * grad[sel], minlength=g.n)
                den += np.bincount(side, weights=w, minlength=g.n)
            nrm = g.coast.normal[:, axis]
            cl = g.coast.length * np.abs(nrm)
            num += np.bincount(g.coast.comp, weights=cl * coast_g * np.sign(nrm), minlength=g.n)
            den += np.bincount(g.coast.comp, weights=cl, minlength=g.n)
            out.append(np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0))
        return out[0], out[1]

    def checks(self) -> dict[str, Any]:
        """C-1 numbers and the size of the correction."""
        corr = self.opening_qn - self.opening_q0n
        return {
            "max_coast_normal_before": float(np.abs(self.coast_q0n).max(initial=0.0)),
            "max_coast_normal_after": self.max_coast_normal(),
            "relative_residual": self.relative_residual(),
            "max_opening_correction": float(np.abs(corr).max(initial=0.0)),
        }


class CorrectionOperator:
    """The factorised system of a water grid and a correction length ``ell`` (m)."""

    def __init__(self, grid: WaterGrid, ell: float) -> None:
        if not (math.isfinite(ell) and ell > 0):
            raise ValueError(f"ell must be a positive length in metres, got {ell}")
        if grid.n == 0:
            raise ValueError("the water grid has no water")
        self.grid = grid
        self.ell = float(ell)
        op = grid.openings
        k = self.ell**2 * op.width / op.dist
        n = grid.n
        diag = grid.area + np.bincount(op.i, weights=k, minlength=n)
        diag += np.bincount(op.j, weights=k, minlength=n)
        rows = np.concatenate([np.arange(n), op.i, op.j])
        cols = np.concatenate([np.arange(n), op.j, op.i])
        vals = np.concatenate([diag, -k, -k])
        self.matrix: sp.csc_matrix = sp.csc_matrix((vals, (rows, cols)), shape=(n, n))
        self._lu = spla.splu(self.matrix)

    def rhs(self, u0: FloatArray, v0: FloatArray) -> FloatArray:
        """``-ell^2 sum_f L_f (Q0_f . n_f)`` per component."""
        u, v = self._check(u0, v0)
        q0n = _face_normal(u, v, self.grid.coast)
        out: FloatArray = -(self.ell**2) * np.bincount(
            self.grid.coast.comp, weights=self.grid.coast.length * q0n, minlength=self.grid.n
        )
        return out

    def _check(self, u0: Any, v0: Any) -> tuple[FloatArray, FloatArray]:
        u = np.asarray(u0, dtype=np.float64)
        v = np.asarray(v0, dtype=np.float64)
        shape = self.grid.shape
        if u.shape != shape or v.shape != shape:
            raise ValueError(f"reference flow must have the fine shape {shape}")
        w = self.grid.water
        bad = int((~(np.isfinite(u) & np.isfinite(v)) & w).sum())
        if bad:
            raise ValueError(
                f"reference flow is missing (non-finite) on {bad} water cells; fill it first"
            )
        return u.ravel(), v.ravel()

    def solve(self, u0: Any, v0: Any) -> Correction:
        """Correct the reference flow ``(u0, v0)`` (east, north; m/s) given on the fine
        cells (``(ny, nx)``; finite on every water cell)."""
        u, v = self._check(u0, v0)
        g = self.grid
        coast_q0n = _face_normal(u, v, g.coast)
        b = -(self.ell**2) * np.bincount(
            g.coast.comp, weights=g.coast.length * coast_q0n, minlength=g.n
        )
        phi = np.asarray(self._lu.solve(b), dtype=np.float64)
        return _correction(g, self.ell, phi, u, v, coast_q0n)


def correction_from_phi(grid: WaterGrid, ell: float, phi: Any, u0: Any, v0: Any) -> Correction:
    """The :class:`Correction` of a given ``phi`` (one value per component of ``grid``,
    e.g. taken from a larger solution) and reference ``(u0, v0)`` on the fine cells: the
    face values exactly as :meth:`CorrectionOperator.solve` computes them from its own
    ``phi``."""
    u = np.asarray(u0, dtype=np.float64)
    v = np.asarray(v0, dtype=np.float64)
    if u.shape != grid.shape or v.shape != grid.shape:
        raise ValueError(f"reference flow must have the fine shape {grid.shape}")
    w = grid.water
    if not (np.isfinite(u[w]).all() and np.isfinite(v[w]).all()):
        raise ValueError("reference flow is missing (non-finite) on water cells")
    ph = np.asarray(phi, dtype=np.float64)
    if ph.shape != (grid.n,):
        raise ValueError(f"phi must have one value per component ({grid.n})")
    uf, vf = u.ravel(), v.ravel()
    return _correction(grid, float(ell), ph, uf, vf, _face_normal(uf, vf, grid.coast))


def _correction(
    g: WaterGrid, ell: float, phi: FloatArray, u: FloatArray, v: FloatArray, coast_q0n: FloatArray
) -> Correction:
    op = g.openings
    face_q = np.where(
        g.openings.axis[op.face_open] == 0,
        0.5 * (u[op.face_minus] + u[op.face_plus]),
        0.5 * (v[op.face_minus] + v[op.face_plus]),
    )
    q0n = np.bincount(op.face_open, weights=op.face_length * face_q, minlength=len(op))
    q0n = q0n / np.where(op.width > 0, op.width, 1.0)
    qn = q0n + (phi[op.j] - phi[op.i]) / op.dist
    coast_grad = -coast_q0n  # the Neumann condition d phi / dn = -Q0 . n
    return Correction(
        grid=g,
        ell=ell,
        phi=phi,
        opening_q0n=q0n,
        opening_qn=qn,
        coast_q0n=coast_q0n,
        coast_qn=coast_q0n + coast_grad,
        outer_q0n=_face_normal(u, v, g.outer),
    )
