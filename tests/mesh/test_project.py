"""Bringing data onto the mesh: raster L2 projection, Gaussian kernels, and back to grids.

Raster projection builds its load vector with the real ``eranshahr.features.cut.cut_matrix``.
"""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import shapely

from eranshahr.mesh.assembly import lumped_mass_vector, mass_matrix
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.project import (
    GaussianKernel,
    Raster,
    project_kernels,
    project_raster,
    to_raster,
)
from eranshahr.mesh.spec import Mesh, rectangle_mesh

L = 100_000.0


# ----------------------------------------------------------------------------- helpers


def _phi(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _raster_integral_over(raster: Raster, domain: Any) -> float:
    """``∫ r`` over ``domain`` for the piecewise-constant raster (NaN cells skipped)."""
    ny, nx = raster.shape
    x0, y0 = raster.origin
    dx, dy = raster.spacing
    gi, gj = np.meshgrid(np.arange(nx), np.arange(ny))
    boxes = shapely.box(x0 + gi * dx, y0 + gj * dy, x0 + (gi + 1) * dx, y0 + (gj + 1) * dy)
    areas = shapely.area(shapely.intersection(boxes, domain))
    return float(np.nansum(raster.values * areas))


SQUARE = shapely.box(0.0, 0.0, L, L)


# ------------------------------------------------------------------------------ kernels


def test_interior_kernels_conserve_mass_to_round_off(
    make_square_mesh: Callable[[float], Mesh],
) -> None:
    """Completion condition, class 2: kernels whose 6-sigma disc is inside the domain
    keep exactly their mass (relative 1e-12)."""
    mesh = make_square_mesh(L / 20)
    h = mesh.median_edge_length
    kernels = [
        GaussianKernel((L / 2 + 123.0, L / 2 - 77.0), 1000.0, h),
        GaussianKernel((0.4 * L, 0.6 * L), 2.5e5, 0.8 * h),
        GaussianKernel((0.55 * L, 0.45 * L), 3.0, 1.3 * h),
    ]
    total = sum(k.mass for k in kernels)
    f = project_kernels(mesh, kernels)
    assert abs(f.integrate() - total) <= 1e-12 * total
    assert f.values.min() >= 0.0
    # the mass sits around the centres
    peak = mesh.nodes[np.argmax(f.values)]
    assert np.hypot(*(peak - np.array([0.4 * L, 0.6 * L]))) < 2 * h
    # ... spread as a Gaussian of the given sigma, not a point mass or a wider kernel:
    # the second moment about the centre is 2 sigma^2 mass, up to the O(h^2) error of
    # interpolating r^2 linearly
    weights = lumped_mass_vector(mesh)
    for k in kernels:
        g = project_kernels(mesh, [k])
        r2 = ((mesh.nodes - np.asarray(k.center)) ** 2).sum(axis=1)
        ratio = float(weights @ (g.values * r2)) / (2 * k.sigma**2 * k.mass)
        assert abs(ratio - 1.0) <= 0.25 * (h / k.sigma) ** 2


@pytest.mark.parametrize("offset", [-1.0, 0.0, 0.4, 1.0, 2.5])
@pytest.mark.parametrize("sigma_cells", [1.0, 2.0])
def test_boundary_kernels_keep_their_mass_inside_the_domain(
    make_square_mesh: Callable[[float], Mesh], offset: float, sigma_cells: float
) -> None:
    """Completion condition, class 3: a kernel crossing the straight edge x = 0 keeps
    ``mass * Phi(d / sigma)`` (erf) within ``1e-4 * mass``."""
    mesh = make_square_mesh(L / 20)
    sigma = sigma_cells * mesh.median_edge_length
    d = offset * sigma
    mass = 1e6
    f = project_kernels(mesh, [GaussianKernel((d, L / 2 + 311.0), mass, sigma)])
    assert abs(f.integrate() - mass * _phi(d / sigma)) <= 1e-4 * mass
    assert f.values.min() >= 0.0


def test_corner_kernel_keeps_the_product_of_both_edges(
    make_square_mesh: Callable[[float], Mesh],
) -> None:
    mesh = make_square_mesh(L / 20)
    sigma = 1.5 * mesh.median_edge_length
    dx, dy = 0.3 * sigma, -0.5 * sigma  # just inside x = L, just below y = 0
    mass = 5e4
    k = GaussianKernel((L - dx, dy), mass, sigma)
    f = project_kernels(mesh, [k])
    assert abs(f.integrate() - mass * _phi(dx / sigma) * _phi(dy / sigma)) <= 1e-4 * mass


def test_narrow_kernels_are_point_masses(make_square_mesh: Callable[[float], Mesh]) -> None:
    """Completion condition, class 1: a narrow kernel keeps all its mass if its centre is
    on the mesh and none if it is off."""
    mesh = make_square_mesh(L / 20)
    sigma = 0.05 * mesh.median_edge_length
    inside = GaussianKernel((0.37 * L, 0.61 * L), 700.0, sigma)
    on_edge = GaussianKernel((0.0, 0.25 * L), 50.0, sigma)  # on the boundary: on the mesh
    outside = GaussianKernel((-3.0 * sigma, 0.5 * L), 1e9, sigma)
    f = project_kernels(mesh, [inside, on_edge, outside])
    assert f.integrate() == pytest.approx(750.0, rel=1e-12)
    assert f.values.min() >= 0.0
    assert project_kernels(mesh, [outside]).integrate() == 0.0
    # deposited through the containing triangle's barycentric weights
    g = project_kernels(mesh, [inside])
    (tri,) = mesh.locate([inside.center])
    assert set(np.flatnonzero(g.values).tolist()) <= set(mesh.triangles[tri].tolist())


def test_kernels_with_background(make_square_mesh: Callable[[float], Mesh]) -> None:
    mesh = make_square_mesh(L / 15)
    h = mesh.median_edge_length
    kernels = [
        GaussianKernel((L / 2, L / 2), 1e4, h),  # interior
        GaussianKernel((0.2 * L, 0.0), 1e4, 1.5 * h),  # boundary: below half inside
        GaussianKernel((0.7 * L, 0.3 * L), 1e3, 0.01 * h),  # narrow
    ]
    background = 2e-6
    f = project_kernels(mesh, kernels, background=background)
    want = background * mesh.area + 1e4 + 1e4 * 0.5 * _phi(0.2 * L / (1.5 * h)) + 1e3
    assert abs(f.integrate() - want) <= 1e-4 * 1e4
    assert f.values.min() >= background
    with pytest.raises(ValueError, match="background"):
        project_kernels(mesh, kernels, background=-1.0)
    empty = project_kernels(mesh, [], background=background)
    np.testing.assert_allclose(empty.values, background)


def test_kernel_projection_on_irregular_meshes_is_deterministic() -> None:
    mesh = rectangle_mesh((0.0, 0.0, L, L), 17, 13, diagonal="right")
    ks = [
        GaussianKernel((L * i / 7, L * (i % 3) / 2), 10.0 * i, 3000.0 + 500 * i) for i in range(7)
    ]
    a, b = project_kernels(mesh, ks), project_kernels(mesh, ks)
    np.testing.assert_array_equal(a.values, b.values)


# ------------------------------------------------------------------------------- raster


@pytest.mark.parametrize("lumped", [False, True])
def test_raster_projection_conserves_the_raster_integral(
    make_square_mesh: Callable[[float], Mesh], lumped: bool
) -> None:
    mesh = make_square_mesh(L / 8)
    rng = np.random.default_rng(5)
    # cells not aligned with anything; the raster overhangs the mesh on every side
    raster = Raster((-3100.0, -4700.0), (9000.0, 7000.0), rng.uniform(0.0, 50.0, (16, 13)))
    f = project_raster(mesh, raster, lumped=lumped)
    want = _raster_integral_over(raster, SQUARE)
    assert f.integrate() == pytest.approx(want, rel=1e-10)
    if lumped:
        assert f.values.min() >= 0.0


@pytest.mark.parametrize("lumped", [False, True])
def test_raster_projection_reproduces_constants(
    make_square_mesh: Callable[[float], Mesh], lumped: bool
) -> None:
    mesh = make_square_mesh(L / 6)
    raster = Raster((-1.0, -1.0), (L / 5, L / 4), np.full((5, 6), 3.25))
    f = project_raster(mesh, raster, lumped=lumped)
    np.testing.assert_allclose(f.values, 3.25, rtol=1e-10)


def test_consistent_raster_projection_converges_at_second_order() -> None:
    """A fine raster of a smooth function's cell averages: the consistent L2 projection's
    L2 error falls as O(h²) while the raster error is negligible."""
    n_cells = 256
    dx = L / n_cells
    edges = np.arange(n_cells + 1) * dx
    # exact cell averages of sin(pi x / L) sin(pi y / L)
    avg = (np.cos(np.pi * edges[:-1] / L) - np.cos(np.pi * edges[1:] / L)) / (np.pi * dx / L)
    raster = Raster((0.0, 0.0), (dx, dx), np.outer(avg, avg))
    errors = []
    for n in (4, 8, 16):
        mesh = rectangle_mesh((0.0, 0.0, L, L), n, n)
        f = project_raster(mesh, raster)
        exact = MeshField.from_function(
            mesh, lambda p: np.sin(np.pi * p[:, 0] / L) * np.sin(np.pi * p[:, 1] / L)
        )
        e = f.values - exact.values
        errors.append(math.sqrt(e @ (mass_matrix(mesh) @ e)) / L)
    slope = np.polyfit(np.log([4.0, 8.0, 16.0]), np.log(errors), 1)[0]
    assert -slope >= 1.8, errors


def test_raster_gaps_need_a_fill() -> None:
    mesh = rectangle_mesh((0.0, 0.0, L, L), 6, 6)
    half = Raster((0.0, 0.0), (L / 4, L / 4), np.full((4, 2), 8.0))  # covers x < L/2
    with pytest.raises(ValueError, match="cover"):
        project_raster(mesh, half)
    f = project_raster(mesh, half, fill=0.0, lumped=True)
    assert f.integrate() == pytest.approx(8.0 * L * L / 2, rel=1e-12)
    assert f.values.min() >= 0.0
    g = project_raster(mesh, half, fill=2.0)
    assert g.integrate() == pytest.approx(8.0 * L * L / 2 + 2.0 * L * L / 2, rel=1e-12)

    values = np.full((4, 4), 1.0)
    values[1, 2] = np.nan  # no data over part of the mesh
    holes = Raster((0.0, 0.0), (L / 4, L / 4), values)
    with pytest.raises(ValueError, match="NaN"):
        project_raster(mesh, holes)
    h = project_raster(mesh, holes, fill=0.0)
    assert h.integrate() == pytest.approx(L * L * 15 / 16, rel=1e-12)

    # NaN cells off the mesh do not matter
    padded = np.full((6, 6), np.nan)
    padded[1:5, 1:5] = 1.0
    outer = Raster((-L / 4, -L / 4), (L / 4, L / 4), padded)
    assert project_raster(mesh, outer).integrate() == pytest.approx(L * L, rel=1e-12)


def test_raster_far_from_the_mesh() -> None:
    mesh = rectangle_mesh((0.0, 0.0, L, L), 3, 3)
    far = Raster((5 * L, 5 * L), (1.0, 1.0), np.ones((2, 2)))
    with pytest.raises(ValueError, match="cover"):
        project_raster(mesh, far)
    np.testing.assert_allclose(project_raster(mesh, far, fill=4.0).values, 4.0, rtol=1e-12)
    with pytest.raises(ValueError, match="fill"):
        project_raster(mesh, far, fill=math.nan)


# ------------------------------------------------------------------------------ to_raster


def test_to_raster_samples_cell_centres() -> None:
    mesh = rectangle_mesh((0.0, 0.0, L, L), 5, 5)
    f = MeshField.from_function(mesh, lambda p: 1.0 + p[:, 0] / L + 2.0 * p[:, 1] / L)
    r = to_raster(f, (-L / 2, 0.0), (L / 2, L / 4), (4, 3))
    assert r.shape == (4, 3)
    assert r.origin == (-L / 2, 0.0)
    assert r.spacing == (L / 2, L / 4)
    c = r.cell_centers()
    want = (1.0 + c[:, 0] / L + 2.0 * c[:, 1] / L).reshape(4, 3)
    np.testing.assert_allclose(r.values[:, 1:], want[:, 1:], rtol=1e-12)
    assert np.isnan(r.values[:, 0]).all()  # centres at x = -L/4, off the mesh
    with pytest.raises(ValueError, match="shape"):
        to_raster(f, (0.0, 0.0), (1.0, 1.0), (0, 3))
