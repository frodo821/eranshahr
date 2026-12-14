"""G1: ``GridProjector`` on sphere meshes (a patch in its chart, a closed sphere)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eranshahr.data.grid import GridProjector, GridSpec, cell_areas
from eranshahr.mesh.backend import generate_mesh
from eranshahr.mesh.spec import Mesh, MeshSpec
from eranshahr.mesh.sphere import icosphere, lift_mesh
from eranshahr.space.chart import ChartProjection, GnomonicChart
from eranshahr.space.projection import laea
from eranshahr.space.sphere import R_Q


@pytest.fixture(scope="module")
def patch() -> Mesh:
    half = 600_000.0
    square = [(-half, -half), (half, -half), (half, half), (-half, half)]
    return lift_mesh(generate_mesh(MeshSpec(square, size=50_000.0)), laea(50.0, 33.0))


def _chart(mesh: Mesh) -> GnomonicChart:
    assert mesh.chart is not None
    return mesh.chart


def _density(grid: GridSpec, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.5, 2.0, (grid.ny, grid.nx))


def test_patch_density_projection_conserves_the_total(patch: Mesh) -> None:
    method = "exact"
    grid = GridSpec(west=40.0, south=24.0, dlon=0.25, dlat=0.25, nx=80, ny=72)
    proj = ChartProjection(_chart(patch))
    gp = GridProjector.build(patch, proj, grid, method=method)  # type: ignore[arg-type]
    dens = _density(grid, 0)
    field = gp.project(dens, density=True)
    # every cell's share of the mesh, times its true density
    true_area = cell_areas(grid.south, grid.dlat, grid.ny, grid.dlon)
    share = np.asarray(gp.weights.sum(axis=0)).ravel()
    jj = gp.cells // grid.nx
    ii = gp.cells % grid.nx
    expected = float(np.sum(dens[jj, ii] * share * gp.true_over_projected))
    assert field.integrate() == pytest.approx(expected, rel=1e-12)
    # a uniform density integrates to the mesh's area
    ones = gp.project(np.ones((grid.ny, grid.nx)), density=True)
    assert ones.integrate() == pytest.approx(patch.area, rel=1e-6)
    assert np.allclose(gp.true_over_projected, 1.0, atol=1e-4)
    # cells wholly inside are cut to their own area
    inside = np.isclose(share, true_area[jj] / gp.true_over_projected, rtol=1e-4)
    assert inside.sum() > 100


def test_patch_centres_weights_are_the_true_cell_areas(patch: Mesh) -> None:
    grid = GridSpec(west=40.0, south=24.0, dlon=0.1, dlat=0.1, nx=200, ny=180)
    gp = GridProjector.build(
        patch,
        ChartProjection(_chart(patch)),
        grid,
        method="centres",
    )
    true_area = cell_areas(grid.south, grid.dlat, grid.ny, grid.dlon)
    share = np.asarray(gp.weights.sum(axis=0)).ravel()
    assert np.allclose(share, true_area[gp.cells // grid.nx], rtol=1e-12)
    assert np.array_equal(gp.true_over_projected, np.ones(len(gp.cells)))


def test_patch_matches_the_plane_projector_closely(patch: Mesh) -> None:
    """The sphere and planar projectors give the same field up to the lift's distortion
    (both are conservative, onto the same triangles)."""
    from eranshahr.mesh.backend import generate_mesh as gen

    half = 600_000.0
    square = [(-half, -half), (half, -half), (half, half), (-half, half)]
    plane = gen(MeshSpec(square, size=50_000.0))
    grid = GridSpec(west=40.0, south=24.0, dlon=0.25, dlat=0.25, nx=80, ny=72)
    dens = _density(grid, 1)
    fp = GridProjector.build(plane, laea(50.0, 33.0), grid, method="exact").project(
        dens, density=True
    )
    fs = GridProjector.build(
        patch,
        ChartProjection(_chart(patch)),
        grid,
        method="exact",
    ).project(dens, density=True)
    assert np.abs(fs.values - fp.values).max() < 0.02 * dens.max()
    assert fs.integrate() == pytest.approx(fp.integrate(), rel=1e-4)


def test_global_sphere_projection_conserves_the_total() -> None:
    mesh = icosphere(3)
    grid = GridSpec(west=-180.0, south=-90.0, dlon=10.0, dlat=10.0, nx=36, ny=18)
    dens = _density(grid, 2)
    true_area = cell_areas(grid.south, grid.dlat, grid.ny, grid.dlon)
    total = float(np.sum(dens * true_area[:, None]))
    gp = GridProjector.build(mesh, None, grid, method="exact")  # type: ignore[arg-type]
    # the whole grid's cells are cut across the cube tiles: nothing lost or doubled
    field = gp.project(dens, density=True)
    assert field.integrate() == pytest.approx(total, rel=1e-9)
    ones = gp.project(np.ones((grid.ny, grid.nx)), density=True)
    assert ones.integrate() == pytest.approx(4 * math.pi * R_Q**2, rel=1e-9)
