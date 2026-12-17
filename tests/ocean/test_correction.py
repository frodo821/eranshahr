"""The finite-volume correction against analytic solutions and on synthetic coasts
(``docs/ocean-currents.md`` §3 ①; checks C-1, C-3, C-4).

Tolerances: the scheme is second order in the grid step ``h`` (cell-centred differences
on a uniform grid), so the face-velocity error against the analytic solution is bounded
by ``K U (h / ell)^2``; ``K = 0.02`` holds with a margin for the cases here (measured
``~0.015``) and the error must fall by at least 3.5x per halving (4x in theory). Solver
residuals are at round-off: ``1e-10`` relative.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from eranshahr.ocean import (
    Boundary,
    CorrectionOperator,
    PlanarGeometry,
    SphericalGeometry,
    build_water_grid,
)
from eranshahr.ocean.watergrid import EARTH_RADIUS

ELL = 50_000.0
U = 0.3
K_ERR = 0.02
RES_TOL = 1e-10
STEPS = (4, 8, 16, 32)
"""Cells per ell: three halvings of the grid step."""


def _uniform(shape: tuple[int, int], u: float, v: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    return np.full(shape, u), np.full(shape, v)


def _x_faces(grid, corr, dx: float, offset: float = 0.0):  # type: ignore[no-untyped-def]
    """Positions (from the coast) and corrected velocities of the x-openings of the
    first computation row."""
    op = grid.openings
    nxc = grid.coarse_shape[1]
    sel = (op.axis == 0) & (grid.comp_cell[op.i] // nxc == 0)
    x = (grid.comp_cell[op.i[sel]] % nxc + 1) * dx - offset
    return x, corr.opening_qn[sel]


def _semi_infinite(x: np.ndarray) -> np.ndarray:
    return U * (1 - np.exp(-x / ELL))


def _finite(x: np.ndarray, d: float) -> np.ndarray:
    out: np.ndarray = U * (1 - np.sinh((d - x) / ELL) / np.sinh(d / ELL))
    return out


def test_zero_flow_is_unchanged() -> None:
    water = np.ones((6, 9), dtype=bool)
    water[2:4, 3:5] = False
    g = build_water_grid(water, PlanarGeometry(1e3, 1e3), boundary=Boundary(west="coast"))
    c = CorrectionOperator(g, ELL).solve(*_uniform(water.shape, 0.0))
    assert np.all(c.phi == 0.0)
    assert np.all(c.opening_qn == 0.0)


def test_coast_parallel_uniform_flow_is_unchanged() -> None:
    water = np.ones((10, 40), dtype=bool)
    water[0, :] = water[-1, :] = False  # straight coasts along x
    g = build_water_grid(water, PlanarGeometry(1e3, 1e3), factor=(5, 4))
    c = CorrectionOperator(g, ELL).solve(*_uniform(water.shape, U))
    assert np.all(c.phi == 0.0)
    np.testing.assert_array_equal(c.opening_qn, c.opening_q0n)
    assert c.max_coast_normal() == 0.0
    np.testing.assert_allclose(c.outer_q0n, U * c.grid.outer.normal[:, 0])


def _analytic_errors(length: float) -> list[float]:
    errs = []
    for m in STEPS:
        dx = ELL / m
        nx = round(length / dx)
        water = np.ones((3, nx), dtype=bool)
        g = build_water_grid(water, PlanarGeometry(dx, dx), boundary=Boundary(west="coast"))
        c = CorrectionOperator(g, ELL).solve(*_uniform(water.shape, U))
        assert c.relative_residual() < RES_TOL
        assert c.max_coast_normal() == 0.0
        x, q = _x_faces(g, c, dx)
        exact = _semi_infinite(x) if length > 10 * ELL else _finite(x, length)
        err = float(np.abs(q - exact).max())
        assert err <= K_ERR * U * (dx / ELL) ** 2
        errs.append(err)
    return errs


@pytest.mark.parametrize("length", [20 * ELL, 2 * ELL])
def test_converges_to_the_analytic_solutions(length: float) -> None:
    """Straight coast at x = 0, offshore reference flow U: Qx = U(1 - exp(-x/ell)) on a
    long domain (D = 20 ell, the far-side error exp(-20) is negligible), and
    U[1 - sinh((D-x)/ell)/sinh(D/ell)] with d phi/dx = 0 at x = D = 2 ell."""
    errs = _analytic_errors(length)
    for coarse, fine in itertools.pairwise(errs):
        assert coarse / fine > 3.5


def test_partly_wet_cells_converge() -> None:
    """The coast at half a computation cell: land in the first 2 of 4 fine columns."""
    k, s = 4, 2
    errs = []
    for m in STEPS:
        dxc = ELL / m
        dxf = dxc / k
        nx = round(20 * ELL / dxf)
        water = np.ones((k, nx), dtype=bool)
        water[:, :s] = False
        g = build_water_grid(
            water, PlanarGeometry(dxf, dxf), factor=k, boundary=Boundary(west="coast")
        )
        c = CorrectionOperator(g, ELL).solve(*_uniform(water.shape, U))
        assert c.relative_residual() < RES_TOL
        x, q = _x_faces(g, c, dxc, offset=s * dxf)
        errs.append(float(np.abs(q - _semi_infinite(x)).max()))
    assert all(a / b > 3.0 for a, b in itertools.pairwise(errs))
    assert errs[-1] < 1e-4 * U * 4


def test_spherical_grid_matches_the_planar_solution_near_the_equator() -> None:
    m = 8
    dlon = np.degrees(ELL / m / EARTH_RADIUS)
    nx = 20 * m
    geo = SphericalGeometry(40.0, -1.5 * dlon, dlon, dlon)
    g = build_water_grid(np.ones((3, nx), dtype=bool), geo, boundary=Boundary(west="coast"))
    c = CorrectionOperator(g, ELL).solve(*_uniform((3, nx), U))
    op = g.openings
    sel = (op.axis == 0) & (g.comp_cell[op.i] // nx == 1)
    x = (g.comp_cell[op.i[sel]] % nx + 1) * ELL / m
    assert np.abs(c.opening_qn[sel] - _semi_infinite(x)).max() <= K_ERR * U / m**2


def test_island_in_a_uniform_flow() -> None:
    n = 41
    water = np.ones((n, n), dtype=bool)
    water[18:23, 18:23] = False  # a 5 x 5 island in the middle
    dx = ELL / 4
    g = build_water_grid(water, PlanarGeometry(dx, dx))
    c = CorrectionOperator(g, ELL).solve(*_uniform(water.shape, U))
    checks = c.checks()
    assert checks["max_coast_normal_before"] == pytest.approx(U)
    assert checks["max_coast_normal_after"] == 0.0
    assert checks["relative_residual"] < RES_TOL
    phi = np.where(water, c.phi[np.maximum(g.component, 0)], np.nan)
    np.testing.assert_allclose(phi, phi[::-1, :], rtol=1e-9, atol=1e-9)  # N-S symmetric
    np.testing.assert_allclose(phi, -phi[:, ::-1], rtol=1e-9, atol=1e-9)  # odd in x
    # upstream d phi/dx = -U at the coast with phi -> 0 away: phi < 0; downstream phi > 0
    assert phi[20, 17] < 0 < phi[20, 23]
    # the correction decays away from the island (about exp(-r/ell))
    assert abs(phi[20, 2]) < 0.05 * abs(phi[20, 17])


def _two_basins(channel_open: bool) -> np.ndarray:
    water = np.zeros((12, 36), dtype=bool)
    water[:, :12] = True
    water[:, 24:] = True
    water[5, 12:24] = True
    if not channel_open:
        water[5, 18] = False  # an isthmus in the middle of the channel
    return water


@pytest.mark.parametrize("factor", [1, 2, 3, 6])
def test_no_correction_leaks_across_land(factor: int) -> None:
    """Flow onto a coast in the west basin only: with the channel closed, the east basin
    is a separate water body and its correction is exactly zero."""
    dx = 5_000.0
    u0 = np.zeros((12, 36))
    v0 = np.zeros((12, 36))
    u0[:, :12] = U  # pushes onto the west basin's east coast
    for channel_open in (True, False):
        water = _two_basins(channel_open)
        g = build_water_grid(water, PlanarGeometry(dx, dx), factor=factor)
        assert g.connectivity_preserved()
        c = CorrectionOperator(g, ELL).solve(u0, v0)
        assert c.relative_residual() < RES_TOL
        east = np.unique(g.component[:, 24:][water[:, 24:]])
        if channel_open:
            assert np.abs(c.phi[east]).max() > 0.0
        else:
            assert np.all(c.phi[east] == 0.0)


def test_operator_is_spd_and_reused_across_months() -> None:
    rng = np.random.default_rng(7)
    water = rng.random((16, 16)) < 0.75
    g = build_water_grid(water, PlanarGeometry(2e3, 2e3), factor=2)
    op = CorrectionOperator(g, ELL)
    a = op.matrix.toarray()
    np.testing.assert_array_equal(a, a.T)
    assert np.linalg.eigvalsh(a).min() > 0
    f1 = (rng.normal(size=water.shape), rng.normal(size=water.shape))
    f2 = (rng.normal(size=water.shape), rng.normal(size=water.shape))
    c1, c2 = op.solve(*f1), op.solve(*f2)
    c12 = op.solve(f1[0] + f2[0], f1[1] + f2[1])
    scale = np.abs(c1.phi).max() + np.abs(c2.phi).max()
    assert np.abs(c12.phi - c1.phi - c2.phi).max() < 1e-10 * scale
    b = op.rhs(*f1)
    assert np.abs(op.matrix @ c1.phi - b).max() < 1e-10 * np.abs(b).max()


def test_missing_reference_flow_is_refused() -> None:
    water = np.ones((4, 4), dtype=bool)
    water[0, 0] = False
    g = build_water_grid(water, PlanarGeometry(1e3, 1e3))
    op = CorrectionOperator(g, ELL)
    u, v = _uniform(water.shape, U)
    u[0, 0] = np.nan  # on land: fine
    op.solve(u, v)
    u[1, 1] = np.nan
    with pytest.raises(ValueError, match="missing"):
        op.solve(u, v)
    with pytest.raises(ValueError, match="positive"):
        CorrectionOperator(g, 0.0)
