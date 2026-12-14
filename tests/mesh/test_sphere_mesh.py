"""G1: the sphere variant of ``Mesh``, its numpy FEM assembly and ``MeshField`` on it."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from eranshahr.mesh.assembly import (
    diffusion_step,
    lumped_mass_vector,
    mass_matrix,
    numpy_mass_matrix,
    numpy_stiffness_matrix,
    stiffness_matrix,
    to_skfem,
)
from eranshahr.mesh.backend import generate_mesh
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.project import GaussianKernel, project_kernels
from eranshahr.mesh.spec import Mesh, MeshSpec
from eranshahr.mesh.sphere import icosphere, lift_mesh, patch_chart
from eranshahr.space.projection import laea
from eranshahr.space.sphere import R_Q, lonlat_to_unit

UNIT = 1.0


@pytest.fixture(scope="module")
def spheres() -> dict[int, Mesh]:
    return {k: icosphere(k, radius=UNIT) for k in range(1, 6)}


@pytest.fixture(scope="module")
def patch() -> Mesh:
    """A 1600 km square around (50E, 33N) meshed in LAEA and lifted onto the sphere."""
    half = 800_000.0
    square = [(-half, -half), (half, -half), (half, half), (-half, half)]
    plane = generate_mesh(MeshSpec(square, size=60_000.0))
    return lift_mesh(plane, laea(50.0, 33.0))


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


# -- invariants ----------------------------------------------------------------------------


def test_icosphere_invariants(spheres: dict[int, Mesh]) -> None:
    for level, mesh in spheres.items():
        assert mesh.is_sphere
        assert mesh.chart is None
        assert mesh.n_nodes == 10 * 4**level + 2
        assert mesh.n_triangles == 20 * 4**level
        # Euler characteristic of the closed sphere
        assert mesh.n_nodes - len(mesh.edges) + mesh.n_triangles == 2
        assert np.allclose(np.linalg.norm(mesh.nodes, axis=1), 1.0, atol=1e-15)
        assert len(mesh.boundary_edges) == 0


def test_sum_of_mass_is_the_sphere_area() -> None:
    mesh = icosphere(4)
    area = 4 * math.pi * R_Q**2
    assert mesh.triangle_areas.sum() == pytest.approx(area, rel=1e-13)
    assert lumped_mass_vector(mesh).sum() == pytest.approx(area, rel=1e-13)
    assert mass_matrix(mesh).sum() == pytest.approx(area, rel=1e-13)
    assert MeshField(mesh, np.ones(mesh.n_nodes)).integrate() == pytest.approx(area, rel=1e-13)


def test_invalid_sphere_meshes_are_rejected() -> None:
    mesh = icosphere(1, radius=UNIT)
    flipped = mesh.triangles.copy()
    flipped[0] = flipped[0, ::-1]
    with pytest.raises(ValueError, match="counter-clockwise"):
        Mesh(mesh.nodes, flipped, geometry="sphere", radius=UNIT)
    with pytest.raises(ValueError, match="unit vectors"):
        Mesh(mesh.nodes * 1.01, mesh.triangles, geometry="sphere", radius=UNIT)
    # a patch's boundary is checked in a chart: one wider than a hemisphere has none
    with pytest.raises(ValueError, match="hemisphere"):
        Mesh(mesh.nodes, mesh.triangles[1:], geometry="sphere", radius=UNIT)


def test_patch_invariants(patch: Mesh) -> None:
    assert patch.is_sphere
    assert patch.chart is not None
    assert patch.chart.key == "gnomonic:50.000000,32.882885"  # authalic latitude of 33N
    xy = patch.xy
    assert xy.shape == (patch.n_nodes, 2)
    assert np.allclose(patch.chart.from_plane(xy), patch.nodes, atol=1e-15)
    assert patch.sample_points is xy or np.array_equal(patch.sample_points, xy)
    # LAEA is equal-area on the ellipsoid and the lift is equal-area onto the authalic
    # sphere: the total area agrees but for the boundary's 60 km segments, straight in
    # LAEA and geodesic on the sphere (sagitta ~10 m at 800 km from the centre: ~1e-5)
    assert patch.triangle_areas.sum() == pytest.approx(1_600_000.0**2, rel=2e-5)


def test_plane_meshes_are_unchanged() -> None:
    mesh = generate_mesh(MeshSpec([(0, 0), (1e5, 0), (1e5, 1e5), (0, 1e5)], size=2e4))
    assert not mesh.is_sphere
    assert mesh.geometry == "plane"
    assert mesh.xy is mesh.nodes
    assert mesh.sample_points is mesh.nodes
    assert mesh.positions is mesh.nodes


def test_lift_round_trips_through_lonlat(patch: Mesh) -> None:
    proj = laea(50.0, 33.0)
    half = 800_000.0
    plane = generate_mesh(
        MeshSpec([(-half, -half), (half, -half), (half, half), (-half, half)], size=60_000.0)
    )
    assert np.allclose(lonlat_to_unit(proj.inverse(plane.nodes)), patch.nodes, atol=1e-15)
    assert np.array_equal(plane.triangles, patch.triangles)
    assert patch.chart is not None
    assert patch_chart(proj).key == patch.chart.key
    with pytest.raises(ValueError, match="already on the sphere"):
        lift_mesh(patch, proj)


def test_barycentric_and_evaluate_on_the_sphere(spheres: dict[int, Mesh]) -> None:
    mesh = spheres[3]
    rng = np.random.default_rng(5)
    u = rng.normal(size=(500, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    tri, bary = mesh.barycentric(u)
    assert (tri >= 0).all()
    assert np.allclose(bary.sum(axis=1), 1.0)
    assert (bary >= -1e-12).all()
    # a linear function of the position is reproduced on the flat triangles' plane
    f = MeshField(mesh, mesh.nodes @ np.array([1.0, -2.0, 0.5]))
    tri_pts = (bary[:, :, None] * mesh.nodes[mesh.triangles[tri]]).sum(axis=1)
    assert np.allclose(f.evaluate(u), tri_pts @ np.array([1.0, -2.0, 0.5]))
    # nodes map to themselves
    tri, bary = mesh.barycentric(mesh.nodes[:50])
    assert np.allclose(bary.max(axis=1), 1.0)


# -- assembly -------------------------------------------------------------------------------


def test_numpy_assembly_matches_scikit_fem_on_a_plane_mesh() -> None:
    mesh = generate_mesh(MeshSpec([(0, 0), (1e5, 0), (1e5, 7e4), (0, 7e4)], size=9e3))
    basis_mesh = to_skfem(mesh)
    assert basis_mesh is not None
    rng = np.random.default_rng(0)
    kappa = MeshField(mesh, rng.uniform(0.5, 2.0, mesh.n_nodes))
    for ours, ref in [
        (numpy_mass_matrix(mesh), mass_matrix(mesh)),
        (numpy_stiffness_matrix(mesh), stiffness_matrix(mesh)),
        (numpy_stiffness_matrix(mesh, kappa.values), stiffness_matrix(mesh, kappa)),
    ]:
        diff = abs(ours - ref).max()
        assert diff <= 1e-12 * abs(ref).max()


def test_stiffness_annihilates_constants_on_the_sphere(spheres: dict[int, Mesh]) -> None:
    k = stiffness_matrix(spheres[3])
    assert abs(k @ np.ones(k.shape[0])).max() < 1e-12 * abs(k).max()
    assert abs(k - k.T).max() == 0.0


def test_mass_is_sigma_scaled(spheres: dict[int, Mesh]) -> None:
    mesh = spheres[2]
    m = numpy_mass_matrix(mesh)
    assert m.sum() == pytest.approx(4 * math.pi, rel=1e-13)
    sigma = mesh.triangle_areas / mesh.chord_areas
    assert (sigma > 1.0).all()
    assert sigma.max() < 1.03


# -- fields ---------------------------------------------------------------------------------


def _integral_errors(spheres: dict[int, Mesh], f, exact: float) -> list[float]:  # type: ignore[no-untyped-def]
    rot = _rotation(7)
    out = []
    for level in sorted(spheres):
        mesh = spheres[level]
        x = mesh.nodes @ rot.T
        out.append(abs(MeshField(mesh, f(x)).integrate() - exact))
    return out


@pytest.mark.parametrize(
    ("f", "exact"),
    [
        # (low-degree polynomials integrate exactly: the icosphere's symmetry and
        # |x|² = 1 at the nodes; so smooth non-polynomial functions with closed forms)
        (lambda x: np.cos(3.0 * x[:, 2]), 4 * math.pi * math.sin(3.0) / 3.0),
        (lambda x: np.exp(x[:, 0]), 4 * math.pi * math.sinh(1.0)),
        (lambda x: np.exp(0.6 * x[:, 0] - 0.8 * x[:, 1]), 4 * math.pi * math.sinh(1.0)),
    ],
)
def test_integrals_converge_at_second_order(spheres: dict[int, Mesh], f, exact: float) -> None:  # type: ignore[no-untyped-def]
    err = _integral_errors(spheres, f, exact)[1:]  # (level 1 is pre-asymptotic)
    rates = [math.log2(a / b) for a, b in itertools.pairwise(err)]
    assert min(rates) > 1.75, (err, rates)
    assert rates[-1] > 1.9, (err, rates)


def test_gradient_converges(spheres: dict[int, Mesh]) -> None:
    """The surface gradient of z is e_z minus its normal part; the flat-triangle
    gradient approaches it at first order."""
    errs = []
    for level in sorted(spheres):
        mesh = spheres[level]
        g = MeshField(mesh, mesh.nodes[:, 2].copy()).gradient()
        c = mesh.centroids
        exact = np.array([0.0, 0.0, 1.0]) - c[:, 2:3] * c
        errs.append(float(np.abs(g - exact).max()))
    errs = errs[1:]  # (level 1 is pre-asymptotic)
    rates = [math.log2(a / b) for a, b in itertools.pairwise(errs)]
    assert min(rates) > 0.9, (errs, rates)
    # tangent to each flat triangle
    mesh = spheres[3]
    g = MeshField(mesh, mesh.nodes[:, 0] ** 2).gradient()
    assert np.abs(np.einsum("ij,ij->i", g, mesh.triangle_normals)).max() < 1e-12


@pytest.mark.parametrize("lumped", [True, False])
def test_diffusion_conserves_the_total_on_the_sphere(lumped: bool) -> None:
    mesh = icosphere(3)
    rng = np.random.default_rng(1)
    u = MeshField(mesh, rng.uniform(0.0, 100.0, mesh.n_nodes))
    total = u.integrate()
    kappa = mesh.median_edge_length**2
    for _ in range(30):
        u = diffusion_step(u, 1.0, kappa, lumped=lumped)
    assert abs(u.integrate() - total) <= 1e-10 * total
    assert u.values.std() < 10.0


def test_kernel_projection_conserves_totals_on_a_patch(patch: Mesh) -> None:
    kernels = [
        GaussianKernel((0.0, 0.0), 1e6, 80_000.0),  # interior
        GaussianKernel((300_000.0, -200_000.0), 5e5, 40_000.0),  # interior
        GaussianKernel((100_000.0, 250_000.0), 2e4, 1_000.0),  # narrow: a point mass
    ]
    field = project_kernels(patch, kernels)
    assert field.integrate() == pytest.approx(1e6 + 5e5 + 2e4, rel=1e-12)
    assert (field.values >= 0).all()
