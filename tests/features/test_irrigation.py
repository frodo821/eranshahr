"""The ``irrigation`` effect: river proximity raises the irrigated fraction."""

import numpy as np
import pytest

from eranshahr import plugins
from eranshahr.core.provenance import SourceKind
from eranshahr.features.base import EffectContext, apply_effects
from eranshahr.features.ids import feature_id
from eranshahr.features.irrigation import IrrigationEffect
from eranshahr.features.river import RiverLayer
from eranshahr.layers import ConstantLayer, FunctionLayer, LayerSet, Sample
from eranshahr.mesh.spec import rectangle_mesh

SIDE = 100_000.0
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 20, 20)
X = MESH.nodes[:, 0]


def river(width: float) -> RiverLayer:
    a, b = feature_id("node", "a"), feature_id("node", "b")
    layer = RiverLayer({a: (50_000.0, SIDE), b: (50_000.0, 0.0)}, tol=1.0, widths={})
    return layer.add_edge(feature_id("river", "r"), a, b, width=width)


def layers(elevation: float | None = None) -> LayerSet:
    out = LayerSet.of(
        ConstantLayer("cropland_fraction", 0.5), ConstantLayer("irrigated_fraction", 0.02)
    )
    if elevation is not None:
        # a terrace rising east of the river
        out = out.with_layer(
            FunctionLayer("elevation", lambda t, p: np.where(p[:, 0] > 60_000, elevation, 0.0))
        )
    return out


def irrigated(rivers: RiverLayer, ls: LayerSet, effect: IrrigationEffect | None = None) -> Sample:
    ctx = EffectContext(0.0, MESH, {"rivers": rivers}, ls)
    out = apply_effects([effect or IrrigationEffect()], ctx)
    return out["irrigated_fraction"].sample(0.0, MESH.nodes)


def test_irrigation_near_a_wide_river() -> None:
    s = irrigated(river(300.0), layers())
    d = np.abs(X - 50_000.0) - 150.0
    expected = np.maximum(0.02, 0.8 * 0.5 * np.clip(1 - np.maximum(d, 0) / 20_000.0, 0, 1))
    np.testing.assert_allclose(s.values, expected, atol=1e-9)
    near = int(np.argmin(np.abs(X - 50_000.0)))
    assert any(
        src.kind is SourceKind.OVERRIDE and src.name == "irrigation.river_proximity"
        for src in s.provenance_at(near).chain
    )


def test_narrow_rivers_and_high_ground_get_nothing() -> None:
    np.testing.assert_allclose(irrigated(river(20.0), layers()).values, 0.02)
    terrace = irrigated(river(300.0), layers(elevation=100.0)).values
    assert terrace[(X > 60_000) & (X < 70_000)].max() == 0.02
    assert terrace[(X > 40_000) & (X < 50_000)].min() > 0.02


def test_builtin_and_validated() -> None:
    assert "irrigation" in plugins.names(plugins.EFFECTS)
    with pytest.raises(ValueError, match="reach"):
        IrrigationEffect(reach=0.0)
