"""Derived layers read their inputs from the LayerSet they are in; overrides of an input
reach them."""

from collections.abc import Mapping

import numpy as np
import pytest
from numpy.typing import ArrayLike

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.layers.base import ConstantLayer, Layer, Sample, as_points
from eranshahr.layers.derived import DerivedLayer
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.override import Override

PTS = np.array([[0.0, 0.0], [1.0, 2.0]])


class Doubled(DerivedLayer):
    def __init__(self) -> None:
        super().__init__("doubled", ("level",))

    def compute(self, t: float, points: ArrayLike, layers: Mapping[str, Layer]) -> Sample:
        v = 2.0 * layers["level"].values(t, as_points(points))
        return Sample.uniform(v, Provenance.of(Source(SourceKind.MODEL, "doubled", "")))


def test_a_derived_layer_follows_the_overrides_of_its_input() -> None:
    base = LayerSet.of(ConstantLayer("level", 3.0), Doubled())
    np.testing.assert_allclose(base["doubled"].values(0.0, PTS), 6.0)
    raised = base.override("level", Override.shift("raise", 1.0))
    np.testing.assert_allclose(raised["doubled"].values(0.0, PTS), 8.0)
    np.testing.assert_allclose(base["doubled"].values(0.0, PTS), 6.0)  # the base unchanged
    swapped = base.with_layer(ConstantLayer("level", -1.0))
    np.testing.assert_allclose(swapped["doubled"].values(0.0, PTS), -2.0)


def test_unbound_or_missing_inputs_fail_clearly() -> None:
    with pytest.raises(ValueError, match="not in a LayerSet"):
        Doubled().values(0.0, PTS)
    with pytest.raises(KeyError, match="needs layers"):
        LayerSet.of(Doubled())["doubled"].values(0.0, PTS)
