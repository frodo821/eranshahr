"""P1 mass and stiffness matrices (scikit-fem) and the backward-Euler diffusion step."""

from collections.abc import Callable

import numpy as np
import pytest
import scipy.sparse
import skfem

from eranshahr.mesh.assembly import (
    diffusion_step,
    lumped_mass_vector,
    mass_matrix,
    stiffness_matrix,
    to_skfem,
)
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh, rectangle_mesh

L = 100_000.0


def _jittered_mesh(n: int) -> Mesh:
    """The 100 km square on an ``n x n`` grid with interior nodes moved deterministically
    by up to 0.2 cells."""
    mesh = rectangle_mesh((0.0, 0.0, L, L), n, n)
    nodes = mesh.nodes.copy()
    interior = np.ones(mesh.n_nodes, dtype=bool)
    interior[mesh.boundary_nodes] = False
    k = np.arange(mesh.n_nodes)
    nodes[interior, 0] += 0.2 * L / n * np.sin(1.7 * k[interior] + 0.3)
    nodes[interior, 1] += 0.2 * L / n * np.cos(2.3 * k[interior] + 1.1)
    return Mesh(nodes, mesh.triangles)


def _dense(a: scipy.sparse.csr_matrix) -> np.ndarray:
    return np.asarray(a.toarray())


def test_to_skfem_keeps_node_and_triangle_order() -> None:
    mesh = _jittered_mesh(3)
    sk = to_skfem(mesh)
    assert isinstance(sk, skfem.MeshTri)
    np.testing.assert_array_equal(sk.p.T, mesh.nodes)
    np.testing.assert_array_equal(sk.t.T, mesh.triangles)


def test_consistent_mass() -> None:
    mesh = _jittered_mesh(5)
    m = mass_matrix(mesh)
    assert isinstance(m, scipy.sparse.csr_matrix)
    assert m.shape == (mesh.n_nodes, mesh.n_nodes)
    assert m.sum() == pytest.approx(mesh.area, rel=1e-13)
    assert abs(m - m.T).max() == 0.0
    # x^T M x = ∫ x² for a P1 field (exact for P1)
    x = MeshField.from_function(mesh, lambda p: p[:, 0] / L)
    assert x.values @ (m @ x.values) == pytest.approx(L**2 / 3, rel=1e-12)
    # positive definite
    assert np.linalg.eigvalsh(_dense(m)).min() > 0


def test_lumped_mass_is_the_row_sums() -> None:
    mesh = _jittered_mesh(5)
    lumped = mass_matrix(mesh, lumped=True)
    diag = lumped.diagonal()
    assert (diag > 0).all()
    assert lumped.nnz == mesh.n_nodes
    np.testing.assert_allclose(diag, np.asarray(mass_matrix(mesh).sum(axis=1)).ravel(), rtol=1e-12)
    np.testing.assert_array_equal(diag, lumped_mass_vector(mesh))
    assert diag.sum() == pytest.approx(mesh.area, rel=1e-13)
    f = MeshField(mesh, np.arange(mesh.n_nodes, dtype=float))
    assert lumped_mass_vector(mesh) @ f.values == pytest.approx(f.integrate(), rel=1e-13)


def test_stiffness() -> None:
    mesh = _jittered_mesh(5)
    k = stiffness_matrix(mesh)
    assert isinstance(k, scipy.sparse.csr_matrix)
    assert abs(k - k.T).max() == 0.0
    rows = np.asarray(k.sum(axis=1)).ravel()
    assert np.abs(rows).max() <= 1e-14 * k.diagonal().max()
    # x^T K x = ∫ |∇x|² for a linear x (exact)
    x = MeshField.from_function(mesh, lambda p: 3.0 * p[:, 0] / L - 4.0 * p[:, 1] / L)
    assert x.values @ (k @ x.values) == pytest.approx(25.0, rel=1e-12)
    # positive semi-definite with the constants as kernel
    eig = np.linalg.eigvalsh(_dense(k))
    assert eig[0] > -1e-12 * eig[-1]
    assert eig[1] > 1e-6 * eig[-1]
    # a constant diffusivity scales; a constant nodal field gives the same matrix
    np.testing.assert_allclose(_dense(stiffness_matrix(mesh, 2.5)), 2.5 * _dense(k), rtol=1e-13)
    kappa = MeshField.from_function(mesh, lambda p: 2.5)
    np.testing.assert_allclose(
        _dense(stiffness_matrix(mesh, kappa)), 2.5 * _dense(k), rtol=1e-12, atol=1e-14
    )


def test_stiffness_with_a_varying_diffusivity() -> None:
    mesh = _jittered_mesh(6)
    kappa = MeshField.from_function(mesh, lambda p: 1.0 + p[:, 0] / L)
    k = stiffness_matrix(mesh, kappa)
    assert np.abs(np.asarray(k.sum(axis=1)).ravel()).max() <= 1e-14 * k.diagonal().max()
    # ∫ (1 + x/L) |∇(x/L)|² dA = 1.5 (P1 diffusivity integrates exactly)
    x = MeshField.from_function(mesh, lambda p: p[:, 0] / L)
    assert x.values @ (k @ x.values) == pytest.approx(1.5, rel=1e-12)


def test_invalid_diffusivity() -> None:
    mesh = _jittered_mesh(2)
    with pytest.raises(ValueError, match="non-negative"):
        stiffness_matrix(mesh, -1.0)
    with pytest.raises(ValueError, match="non-negative"):
        stiffness_matrix(mesh, MeshField.from_function(mesh, lambda p: -1.0))
    with pytest.raises(ValueError, match="same mesh"):
        stiffness_matrix(mesh, MeshField.from_function(_jittered_mesh(2), lambda p: 1.0))
    f = MeshField.from_function(mesh, lambda p: 1.0)
    with pytest.raises(ValueError, match="dt"):
        diffusion_step(f, -1.0, 1.0)


def test_cached_matrices_are_not_shared() -> None:
    mesh = _jittered_mesh(2)
    m = mass_matrix(mesh)
    m.data[:] = 0.0
    assert mass_matrix(mesh).sum() == pytest.approx(mesh.area)
    k = stiffness_matrix(mesh)
    k.data[:] = 0.0
    assert stiffness_matrix(mesh).diagonal().max() > 0


@pytest.mark.parametrize("lumped", [True, False])
def test_diffusion_conserves_mass(make_square_mesh: Callable[[float], Mesh], lumped: bool) -> None:
    """Completion condition: pure diffusion conserves ∫u to relative 1e-10 over tens of
    steps, on every backend, for both mass variants."""
    mesh = make_square_mesh(L / 12)
    rng = np.random.default_rng(42)
    u = MeshField(mesh, rng.uniform(0.0, 1000.0, mesh.n_nodes))
    total = u.integrate()
    kappa = mesh.median_edge_length**2  # m² per year: a cell per year
    for _ in range(40):
        u = diffusion_step(u, 1.0, kappa, lumped=lumped)
    assert abs(u.integrate() - total) <= 1e-10 * total
    assert u.values.std() < 0.2 * 1000.0 / np.sqrt(12)  # it did diffuse


@pytest.mark.parametrize("lumped", [True, False])
def test_diffusion_step_solves_its_documented_system(lumped: bool) -> None:
    """Regression: ``(M + dt K) u1 = M u0`` with the requested mass matrix on both sides
    (mass conservation alone cannot tell the variants apart: ``1ᵀ M_L = 1ᵀ M``)."""
    mesh = _jittered_mesh(8)
    values = np.zeros(mesh.n_nodes)
    values[[10, 40, 41]] = [1000.0, 300.0, 50.0]  # non-smooth: the variants differ
    u0 = MeshField(mesh, values)
    dt, kappa = 0.5, (L / 8) ** 2
    u1 = diffusion_step(u0, dt, kappa, lumped=lumped).values
    m = mass_matrix(mesh, lumped=lumped)
    lhs = (m + dt * stiffness_matrix(mesh, kappa)) @ u1
    rhs = m @ values
    np.testing.assert_allclose(lhs, rhs, rtol=0, atol=1e-10 * np.abs(rhs).max())
    other = diffusion_step(u0, dt, kappa, lumped=not lumped).values
    assert np.abs(other - u1).max() > 1e-3 * np.abs(u1).max()


def test_diffusion_with_a_nodal_diffusivity_conserves_mass(
    make_square_mesh: Callable[[float], Mesh],
) -> None:
    mesh = make_square_mesh(L / 10)
    rng = np.random.default_rng(7)
    u = MeshField(mesh, rng.uniform(0.0, 1.0, mesh.n_nodes))
    kappa = MeshField.from_function(mesh, lambda p: 1e7 * (1.0 + 9.0 * p[:, 0] / L))
    total = u.integrate()
    for _ in range(30):
        u = diffusion_step(u, 2.0, kappa)
    assert abs(u.integrate() - total) <= 1e-10 * total


def test_lumped_diffusion_is_non_negative_on_rectangle_meshes() -> None:
    """Non-negativity is promised only for M-matrix systems (``rectangle_mesh``)."""
    mesh = rectangle_mesh((0.0, 0.0, L, L), 20, 20, diagonal="alternate")
    values = np.zeros(mesh.n_nodes)
    values[[0, 210, 440]] = [5.0, 1000.0, 1.0]  # spikes at a corner, centre and corner
    u = MeshField(mesh, values)
    total = u.integrate()
    for dt in (0.01, 0.1, 1.0, 10.0, 100.0):
        v = u
        for _ in range(20):
            v = diffusion_step(v, dt, (L / 20) ** 2)
            assert v.values.min() >= 0.0
        assert abs(v.integrate() - total) <= 1e-10 * total


def test_diffusion_flattens_to_the_mean_and_keeps_constants() -> None:
    mesh = _jittered_mesh(8)
    c = MeshField.from_function(mesh, lambda p: 3.0)
    np.testing.assert_allclose(diffusion_step(c, 5.0, 1e9).values, 3.0, rtol=1e-12)
    u = MeshField.from_function(mesh, lambda p: p[:, 0] / L)
    mean = u.integrate() / mesh.area
    v = diffusion_step(u, 1e6, 1e9)  # far past the relaxation time
    np.testing.assert_allclose(v.values, mean, rtol=1e-6)
    assert diffusion_step(u, 0.0, 1e9).values == pytest.approx(u.values)
