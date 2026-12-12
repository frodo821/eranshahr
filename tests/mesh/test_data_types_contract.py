"""Data types used by fields and projection: MeshField, Raster, GaussianKernel."""

import numpy as np
import pytest

from eranshahr.layers.base import ConstantLayer, FunctionLayer
from eranshahr.mesh.fields import MeshField, default_tol
from eranshahr.mesh.project import GaussianKernel, Raster
from eranshahr.mesh.spec import rectangle_mesh


def test_mesh_field_validation_and_constructors() -> None:
    mesh = rectangle_mesh((0.0, 0.0, 2.0, 1.0), 2, 1)
    f = MeshField.from_function(mesh, lambda p: p[:, 0] + 10 * p[:, 1])
    np.testing.assert_allclose(f.values, [0, 1, 2, 10, 11, 12])
    with pytest.raises(ValueError, match="read-only"):
        f.values[0] = 1.0
    g = f.with_values(np.zeros(6))
    assert g.mesh is mesh
    assert f.values[1] == 1.0
    with pytest.raises(ValueError, match="nodal values"):
        MeshField(mesh, np.zeros(5))
    with pytest.raises(ValueError, match="finite"):
        MeshField(mesh, np.full(6, np.nan))
    c = MeshField.from_function(mesh, lambda p: 3.0)
    np.testing.assert_allclose(c.values, 3.0)
    layer = FunctionLayer("x", lambda t, p: t + p[:, 0])
    np.testing.assert_allclose(MeshField.from_layer(layer, mesh, 5.0).values, [5, 6, 7, 5, 6, 7])
    assert default_tol(mesh) == pytest.approx(0.01)


def test_layers_cannot_integrate_by_default() -> None:
    with pytest.raises(NotImplementedError, match="cannot integrate"):
        ConstantLayer("c", 1.0).integrate(0.0)


def test_raster() -> None:
    r = Raster((10.0, 20.0), (2.0, 5.0), np.arange(6.0).reshape(2, 3))
    assert r.shape == (2, 3)
    assert r.bounds == (10.0, 20.0, 16.0, 30.0)
    np.testing.assert_allclose(r.cell_centers()[[0, 2, 3]], [[11, 22.5], [15, 22.5], [11, 27.5]])
    got = r.sample([[11.0, 21.0], [15.9, 29.9], [16.0, 30.0], [12.0, 25.0], [9.0, 25.0]])
    np.testing.assert_array_equal(got[:4], [0.0, 5.0, 5.0, 4.0])
    assert np.isnan(got[4])
    with pytest.raises(ValueError, match="spacing"):
        Raster((0.0, 0.0), (0.0, 1.0), np.ones((2, 2)))
    with pytest.raises(ValueError, match="2-D"):
        Raster((0.0, 0.0), (1.0, 1.0), np.ones(3))


def test_gaussian_kernel_integrates_to_its_mass() -> None:
    k = GaussianKernel((0.0, 0.0), mass=1000.0, sigma=2.0)
    xs = np.linspace(-20, 20, 801)
    gx, gy = np.meshgrid(xs, xs)
    dens = k.density(np.column_stack([gx.ravel(), gy.ravel()]))
    assert dens.sum() * (xs[1] - xs[0]) ** 2 == pytest.approx(1000.0, rel=1e-6)
    with pytest.raises(ValueError, match="sigma"):
        GaussianKernel((0.0, 0.0), 1.0, 0.0)
    with pytest.raises(ValueError, match="mass"):
        GaussianKernel((0.0, 0.0), -1.0, 1.0)
