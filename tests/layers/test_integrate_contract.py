"""Layer.mesh / Layer.integrate defaults, and overrides keeping their base's mesh."""

import pytest
from numpy.typing import ArrayLike

from eranshahr.layers.base import ConstantLayer, Layer, Sample
from eranshahr.layers.override import Override
from eranshahr.mesh.spec import Mesh, rectangle_mesh

MESH = rectangle_mesh((0.0, 0.0, 1.0, 1.0), 2, 2)


class OnMesh(Layer):
    """A constant layer that says it lives on ``MESH``."""

    def __init__(self) -> None:
        super().__init__("on_mesh")
        self._inner = ConstantLayer("on_mesh", 2.0)

    @property
    def mesh(self) -> Mesh | None:
        return MESH

    def sample(self, t: float, points: ArrayLike) -> Sample:
        return self._inner.sample(t, points)


def test_layers_without_a_mesh_cannot_integrate() -> None:
    layer = ConstantLayer("c", 1.0)
    assert layer.mesh is None
    with pytest.raises(NotImplementedError, match="no mesh"):
        layer.integrate(0.0)
    assert layer.override(Override.scale("half", 0.5)).mesh is None


def test_overridden_layers_keep_their_base_mesh() -> None:
    stacked = OnMesh().override(Override.scale("half", 0.5)).override(Override.shift("up", 1))
    assert stacked.mesh is MESH
