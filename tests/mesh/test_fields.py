"""MeshField: evaluation, integration (whole mesh and regions), gradients.

Region integration goes through the real ``eranshahr.features.cut`` (exact P1 integration
over a polygon).
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

from eranshahr.features.base import PolygonRegion
from eranshahr.layers.base import FunctionLayer
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh, rectangle_mesh

L = 100_000.0


# ----------------------------------------------------------------------------- helpers


def _jittered_mesh(n: int) -> Mesh:
    """The 100 km square on an ``n x n`` grid with interior nodes moved deterministically
    by up to 0.2 cells (an irregular mesh without a mesh generator)."""
    mesh = rectangle_mesh((0.0, 0.0, L, L), n, n)
    nodes = mesh.nodes.copy()
    interior = np.ones(mesh.n_nodes, dtype=bool)
    interior[mesh.boundary_nodes] = False
    h = L / n
    k = np.arange(mesh.n_nodes)
    nodes[interior, 0] += 0.2 * h * np.sin(1.7 * k[interior] + 0.3)
    nodes[interior, 1] += 0.2 * h * np.cos(2.3 * k[interior] + 1.1)
    return Mesh(nodes, mesh.triangles)


def _bump(p: NDArray[np.float64]) -> NDArray[np.float64]:
    out: NDArray[np.float64] = np.sin(np.pi * p[:, 0] / L) * np.sin(np.pi * p[:, 1] / L)
    return out


BUMP_INTEGRAL = (2 * L / np.pi) ** 2


def _fitted_order(hs: list[float], errors: list[float]) -> float:
    slope = np.polyfit(np.log(hs), np.log(errors), 1)[0]
    return float(slope)


# ---------------------------------------------------------------------------- evaluate


def test_evaluate_is_exact_at_nodes_and_linear_inside() -> None:
    mesh = _jittered_mesh(6)
    f = MeshField.from_function(mesh, lambda p: 3.0 + 2e-4 * p[:, 0] - 5e-5 * p[:, 1])
    np.testing.assert_allclose(f.evaluate(mesh.nodes), f.values, rtol=1e-14)
    pts = np.column_stack([np.linspace(1.0, L - 1.0, 57), np.linspace(L - 3.0, 2.0, 57)])
    np.testing.assert_allclose(f.evaluate(pts), 3.0 + 2e-4 * pts[:, 0] - 5e-5 * pts[:, 1])
    out = f.evaluate([[-1.0, 5.0], [L / 2, L / 2], [L + 10.0, 0.0]])
    assert np.isnan(out[0])
    assert np.isnan(out[2])
    assert f.evaluate([[-1.0, 5.0]], outside=-7.0)[0] == -7.0
    assert f.evaluate(np.empty((0, 2))).shape == (0,)
    assert f.evaluate([L / 2, L / 2]).shape == (1,)


def test_evaluate_is_continuous_across_edges() -> None:
    mesh = _jittered_mesh(5)
    rng = np.random.default_rng(1)
    f = MeshField(mesh, rng.normal(size=mesh.n_nodes))
    interior = mesh.edge_triangles.min(axis=1) >= 0
    e = mesh.edges[interior]
    mid = 0.5 * (mesh.nodes[e[:, 0]] + mesh.nodes[e[:, 1]])
    want = 0.5 * (f.values[e[:, 0]] + f.values[e[:, 1]])
    np.testing.assert_allclose(f.evaluate(mid), want, rtol=1e-12, atol=1e-12)


@given(st.integers(0, 1000).map(float), st.integers(0, 1000).map(float))
def test_evaluate_reproduces_linear_functions(x: float, y: float) -> None:
    mesh = _jittered_mesh(4)
    f = MeshField.from_function(mesh, lambda p: 1.5 * p[:, 0] - 0.5 * p[:, 1] + 7.0)
    p = np.array([[x * L / 1000, y * L / 1000]])
    assert f.evaluate(p)[0] == pytest.approx(1.5 * p[0, 0] - 0.5 * p[0, 1] + 7.0, rel=1e-12)


# --------------------------------------------------------------------------- integrate


def test_integrate_is_exact_for_linear_fields() -> None:
    mesh = _jittered_mesh(7)
    f = MeshField.from_function(mesh, lambda p: 2.0 + p[:, 0] / L + 3.0 * p[:, 1] / L)
    assert f.integrate() == pytest.approx(L**2 * (2.0 + 0.5 + 1.5), rel=1e-13)
    assert MeshField.from_function(mesh, lambda p: 1.0).integrate() == pytest.approx(mesh.area)


def test_integration_converges_at_second_order(make_square_mesh: Callable[[float], Mesh]) -> None:
    """Completion condition: the integral of the nodal interpolant of a smooth function
    converges as O(h²) (log-log slope >= 1.8) on every backend."""
    hs, errors = [], []
    for divisions in (4, 8, 16, 32):
        mesh = make_square_mesh(L / divisions)
        f = MeshField.from_function(mesh, _bump)
        hs.append(mesh.median_edge_length)
        errors.append(abs(f.integrate() - BUMP_INTEGRAL) / BUMP_INTEGRAL)
    assert _fitted_order(hs, errors) >= 1.8, (hs, errors)


def test_integration_converges_at_second_order_on_irregular_meshes() -> None:
    hs, errors = [], []
    for n in (4, 8, 16, 32, 64):
        f = MeshField.from_function(_jittered_mesh(n), _bump)
        hs.append(L / n)
        errors.append(abs(f.integrate() - BUMP_INTEGRAL) / BUMP_INTEGRAL)
    assert _fitted_order(hs, errors) >= 1.8, errors


def test_region_integral_is_exact_for_polygons() -> None:
    mesh = _jittered_mesh(9)
    f = MeshField.from_function(mesh, lambda p: 1.0 + 2.0 * p[:, 0] / L - p[:, 1] / L)
    tri = shapely.Polygon([(0.1 * L, 0.1 * L), (0.9 * L, 0.2 * L), (0.3 * L, 0.8 * L)])
    region = PolygonRegion(tri)
    c = shapely.get_coordinates(tri.centroid)[0]
    want = tri.area * (1.0 + 2.0 * c[0] / L - c[1] / L)  # exact for linear f
    assert f.integrate(region) == pytest.approx(want, rel=1e-12)
    # parts outside the mesh contribute nothing; the whole square equals the mesh integral
    big = PolygonRegion(shapely.box(-L, -L, 2 * L, 2 * L))
    assert f.integrate(big) == pytest.approx(f.integrate(), rel=1e-12)
    assert f.integrate(PolygonRegion(shapely.box(2 * L, 2 * L, 3 * L, 3 * L))) == 0.0


def test_region_integrals_over_a_partition_sum_to_the_whole() -> None:
    mesh = _jittered_mesh(8)
    rng = np.random.default_rng(3)
    f = MeshField(mesh, rng.uniform(0.0, 5.0, mesh.n_nodes))
    xs = [0.0, 0.31 * L, 0.77 * L, L]
    ys = [0.0, 0.43 * L, L]
    parts = [
        PolygonRegion(shapely.box(xs[i], ys[j], xs[i + 1], ys[j + 1]))
        for i in range(3)
        for j in range(2)
    ]
    assert sum(f.integrate(r) for r in parts) == pytest.approx(f.integrate(), rel=1e-10)


class _TolRegion:
    """A region recording the ``tol`` it was asked for."""

    def __init__(self) -> None:
        self.seen: list[float | None] = []

    def polygon(self, tol: float | None = None) -> Any:
        self.seen.append(tol)
        return shapely.box(0.0, 0.0, L / 2, L)


def test_region_tol_is_passed_through_unchanged() -> None:
    mesh = _jittered_mesh(4)
    f = MeshField.from_function(mesh, lambda p: 1.0)
    region = _TolRegion()
    assert f.integrate(region, tol=12.5) == pytest.approx(L * L / 2)
    f.integrate(region)
    assert region.seen == [12.5, None]


# ---------------------------------------------------------------------------- gradient


def test_gradient_is_exact_for_linear_fields() -> None:
    mesh = _jittered_mesh(6)
    f = MeshField.from_function(mesh, lambda p: 4.0 + 3e-3 * p[:, 0] - 2e-3 * p[:, 1])
    g = f.gradient()
    assert g.shape == (mesh.n_triangles, 2)
    np.testing.assert_allclose(g, np.broadcast_to([3e-3, -2e-3], g.shape), rtol=1e-9)


def test_gradient_converges_for_smooth_fields() -> None:
    errors = []
    for n in (8, 16, 32):
        mesh = rectangle_mesh((0.0, 0.0, L, L), n, n)
        g = MeshField.from_function(mesh, _bump).gradient()
        c = mesh.centroids
        want = (np.pi / L) * np.column_stack(
            [
                np.cos(np.pi * c[:, 0] / L) * np.sin(np.pi * c[:, 1] / L),
                np.sin(np.pi * c[:, 0] / L) * np.cos(np.pi * c[:, 1] / L),
            ]
        )
        errors.append(float(np.abs(g - want).max() * L))
    # first order: halving h about halves the error (|grad| ~ pi / L here)
    assert errors[0] / errors[1] > 1.8, errors
    assert errors[1] / errors[2] > 1.8, errors
    assert errors[2] < 0.05 * np.pi


# ------------------------------------------------------------------------- from_layer


def test_from_layer_integrates_a_non_mesh_layer_at_the_nodes() -> None:
    mesh = _jittered_mesh(5)
    layer = FunctionLayer("lin", lambda t, p: t + p[:, 0] / L)
    f = MeshField.from_layer(layer, mesh, 2.0)
    assert f.integrate() == pytest.approx(L * L * 2.5, rel=1e-13)
