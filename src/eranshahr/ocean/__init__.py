"""Ocean surface currents (P7, ``docs/ocean-currents.md``).

A modern monthly reference flow ``Q0`` is corrected to an era's coastline by the
smallest change ``u = Q - Q0`` (in the sense of ``docs/ocean-currents.md`` §2) that makes
the flow tangent to the coast: ``Q = Q0 + grad phi`` with

    (I - ell^2 Laplacian) phi = 0,   d phi / dn = -Q0 . n  on the coast.

- :mod:`eranshahr.ocean.watergrid`: the independent water grid of the finite-volume
  solver, built from a fine land/sea mask: one unknown per connected water component of
  each computation cell (water area ``A_i``), the open widths ``W_ij`` between components
  of neighbouring cells, and the coast fragments (length, sea-to-land normal) and
  artificial outer-edge faces.
- :mod:`eranshahr.ocean.correction`: the sparse symmetric positive definite system
  ``A_i phi_i + ell^2 sum_j W_ij/d_ij (phi_i - phi_j) = -ell^2 sum_f L_f Q0_f . n_f``,
  factorised once per (grid, ell) and solved per month; corrected face normal velocities
  and the residual/coast checks (C-1).
- :mod:`eranshahr.ocean.reference`: a monthly reference flow (e.g. the GLORYS12V1
  climatology, :mod:`eranshahr.data.sources.glorys`) sampled onto the fine grid as ``Q0``
  with a validity mask.

Nothing here is wired into a scenario: the model is off unless called explicitly.
"""

from eranshahr.ocean.correction import Correction, CorrectionOperator
from eranshahr.ocean.reference import MonthlyCurrents, sample_reference
from eranshahr.ocean.watergrid import (
    Boundary,
    PlanarGeometry,
    SphericalGeometry,
    WaterGrid,
    build_water_grid,
)

__all__ = [
    "Boundary",
    "Correction",
    "CorrectionOperator",
    "MonthlyCurrents",
    "PlanarGeometry",
    "SphericalGeometry",
    "WaterGrid",
    "build_water_grid",
    "sample_reference",
]
