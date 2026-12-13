"""The terrain cost field."""

import math

import numpy as np
import pytest

from eranshahr.layers import ConstantLayer, LayerSet
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.cost import TerrainCost, node_slopes

MESH = rectangle_mesh((0.0, 0.0, 10_000.0, 10_000.0), 10, 10)
X = MESH.nodes[:, 0]


def test_flat_dry_sea_and_mixed() -> None:
    tc = TerrainCost()
    n = MESH.n_nodes
    np.testing.assert_allclose(tc.values(MESH), 1.0)
    np.testing.assert_allclose(tc.values(MESH, land_fraction=np.zeros(n)), 0.25)
    np.testing.assert_allclose(tc.values(MESH, land_fraction=np.full(n, 0.5)), 0.625)
    np.testing.assert_allclose(tc.values(MESH, precipitation=np.zeros(n)), 1.5)
    np.testing.assert_allclose(tc.values(MESH, precipitation=np.full(n, 75.0)), 1.25)
    np.testing.assert_allclose(tc.values(MESH, precipitation=np.full(n, 400.0)), 1.0)


def test_slope_and_altitude() -> None:
    tc = TerrainCost()
    ramp = 0.1 * X  # 10% slope everywhere
    np.testing.assert_allclose(node_slopes(MeshField(MESH, ramp)), 0.1, atol=1e-12)
    np.testing.assert_allclose(tc.values(MESH, elevation=np.zeros(MESH.n_nodes)), 1.0)
    c = tc.values(MESH, elevation=ramp)
    expected = math.exp(0.35) * (1 + 0.25 * np.maximum(0.0, ramp - 1000.0) / 1000.0)
    np.testing.assert_allclose(c, expected)
    with pytest.raises(ValueError, match="sea_cost"):
        TerrainCost(sea_cost=0.0)


def test_field_from_layers() -> None:
    layers = LayerSet.of(ConstantLayer("land_fraction", 0.0))
    f = TerrainCost().field(MESH, layers, 0.0)
    np.testing.assert_allclose(f.values, 0.25)
