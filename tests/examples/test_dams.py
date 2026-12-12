"""P2c dams: an effect that floods a reservoir found from the terrain, with provenance."""

import numpy as np
import pytest
import shapely
from numpy.typing import NDArray

from eranshahr import plugins
from eranshahr.core.provenance import SourceKind
from eranshahr.features.base import (
    EffectContext,
    FeatureLayer,
    PolygonRegion,
    apply_effects,
    feature_kind,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.spline import Polyline
from eranshahr.features.topology import TopologyError
from eranshahr.layers.base import Points
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import ELEVATION, WATER_AVAILABILITY
from eranshahr.mesh.fields import MeshField, MeshFieldLayer
from eranshahr.mesh.spec import rectangle_mesh
from examples.dams import (
    DAM,
    DOWNSTREAM_FACTOR,
    DOWNSTREAM_REACH,
    HEIGHT,
    RESERVOIR_FACTOR,
    DamEffect,
    DamLayer,
    dam_kind,
)

# A 20 x 10 km valley running west-east, its floor at y = 5 km rising eastward 1 m/100 m,
# its sides rising 2 m/100 m. 500 m mesh. A dam across it at x = 10.25 km.
MESH = rectangle_mesh((0.0, 0.0, 20_000.0, 10_000.0), 40, 20)
T = 600.0
DAM_X = 10_250.0
KARUN = feature_id("dam", "karun")
BED = 100.0 + 0.01 * DAM_X  # lowest point of the axis, on the valley floor
HEIGHT_M = 30.0
CREST = BED + HEIGHT_M


def elevation(points: Points) -> NDArray[np.float64]:
    x, y = points[:, 0], points[:, 1]
    out: NDArray[np.float64] = 100.0 + 0.01 * x + 0.02 * np.abs(y - 5_000.0)
    return out


def world() -> LayerSet:
    elev = MeshFieldLayer.constant(ELEVATION.name, MeshField.from_function(MESH, elevation))
    water = MeshFieldLayer.constant(
        WATER_AVAILABILITY.name, MeshField(MESH, np.ones(MESH.n_nodes)), kind=SourceKind.HISTORICAL
    )
    return LayerSet.of(elev, water)


def dams(y0: float = -500.0, y1: float = 10_500.0, **props: float) -> DamLayer:
    axis = Polyline([(DAM_X, y0), (DAM_X, y1)])
    return DamLayer({KARUN: axis}, tol=1.0, properties={KARUN: {HEIGHT: HEIGHT_M, **props}})


def context(layer: FeatureLayer | None = None) -> EffectContext:
    return EffectContext(T, MESH, {"dams": dams() if layer is None else layer}, world())


INSIDE = np.array([[11_000.0, 5_000.0], [11_600.0, 5_200.0]])  # in the reservoir
BELOW = np.array([[9_000.0, 5_000.0], [6_000.0, 5_000.0]])  # downstream, within 5 km
FAR_BELOW = np.array([[1_000.0, 5_000.0]])  # downstream, beyond the reach
DRY = np.array([[16_000.0, 5_000.0], [11_000.0, 9_000.0]])  # upstream, above the crest


# --------------------------------------------------------------------- the reservoir


def test_reservoir_is_upstream_and_below_the_crest() -> None:
    (imp,) = DamEffect().impoundments(context())
    assert imp.dam == KARUN
    assert imp.bed == pytest.approx(BED)
    assert imp.crest == pytest.approx(CREST)
    z = elevation(MESH.nodes)
    res = MESH.nodes[imp.reservoir_nodes]
    assert np.all(res[:, 0] > DAM_X)
    assert np.all(z[imp.reservoir_nodes] < CREST)
    # every upstream node below the crest is flooded (the valley is a single basin)
    upstream_low = np.flatnonzero((MESH.nodes[:, 0] > DAM_X) & (z < CREST))
    np.testing.assert_array_equal(imp.reservoir_nodes, upstream_low)
    down = MESH.nodes[imp.downstream_nodes]
    assert np.all(down[:, 0] < DAM_X)
    assert np.all(DAM_X - down[:, 0] <= 5_000.0)
    assert shapely.contains_xy(imp.reservoir, *INSIDE.T).all()
    assert not shapely.intersects_xy(imp.reservoir, *np.vstack([BELOW, DRY]).T).any()
    assert imp.reservoir_nodes.flags.writeable is False


@pytest.mark.parametrize("x", [10_000.0, 9_500.0])
def test_an_axis_through_mesh_nodes_closes_the_valley(x: float) -> None:
    """Regression: the axis runs along a mesh column; its nodes belong to the dam and
    are neither reservoir nor separate 'bodies of water'."""
    axis = Polyline([(x, -500.0), (x, 10_500.0)])
    layer = DamLayer({KARUN: axis}, tol=1.0, properties={KARUN: {HEIGHT: HEIGHT_M}})
    (imp,) = DamEffect().impoundments(context(layer))
    crest = 100.0 + 0.01 * x + HEIGHT_M
    assert imp.crest == pytest.approx(crest)
    z = elevation(MESH.nodes)
    upstream_low = np.flatnonzero((MESH.nodes[:, 0] > x) & (z < crest))
    np.testing.assert_array_equal(imp.reservoir_nodes, upstream_low)
    down = MESH.nodes[imp.downstream_nodes]
    assert len(down) > 0
    assert np.all(down[:, 0] < x)
    on_axis = np.flatnonzero(MESH.nodes[:, 0] == x)
    assert not np.isin(on_axis, imp.reservoir_nodes).any()
    assert not np.isin(on_axis, imp.downstream_nodes).any()


def test_dam_rewrites_water_with_provenance() -> None:
    ctx = context()
    after = apply_effects([DamEffect()], ctx)
    pts = np.vstack([INSIDE, BELOW, FAR_BELOW, DRY])
    sample = after[WATER_AVAILABILITY.name].sample(T, pts)
    np.testing.assert_allclose(sample.values, [4.0, 4.0, 0.5, 0.5, 1.0, 1.0, 1.0])
    names = [sample.provenance_at(i).latest.name for i in range(len(pts))]
    assert names[:2] == ["dams.dam:karun.reservoir"] * 2
    assert names[2:4] == ["dams.dam:karun.downstream"] * 2
    assert names[4:] == [WATER_AVAILABILITY.name] * 3
    for i in range(4):
        prov = sample.provenance_at(i)
        assert prov.origin.kind == SourceKind.HISTORICAL
        assert prov.latest.kind == SourceKind.OVERRIDE
        assert f"crest {CREST:.6g} m" in prov.latest.detail
    # the world before the effect is untouched, and elevation is not overridden
    np.testing.assert_array_equal(
        ctx.layers[WATER_AVAILABILITY.name].values(T, pts), np.ones(len(pts))
    )
    assert after[ELEVATION.name] is ctx.layers[ELEVATION.name]


def test_stored_water_integrates_over_the_reservoir() -> None:
    ctx = context()
    (imp,) = DamEffect().impoundments(ctx)
    after = apply_effects([DamEffect()], ctx)
    region = PolygonRegion(imp.reservoir)
    assert imp.reservoir.area > 0
    assert after[WATER_AVAILABILITY.name].integrate(T, region) == pytest.approx(
        4.0 * imp.reservoir.area
    )
    assert ctx.layers[WATER_AVAILABILITY.name].integrate(T, region) == pytest.approx(
        imp.reservoir.area
    )


def test_per_dam_properties_override_the_effect_defaults() -> None:
    layer = dams(**{RESERVOIR_FACTOR: 2.0, DOWNSTREAM_FACTOR: 0.8, DOWNSTREAM_REACH: 2_000.0})
    after = apply_effects([DamEffect()], context(layer))
    np.testing.assert_allclose(after[WATER_AVAILABILITY.name].values(T, INSIDE), [2.0, 2.0])
    np.testing.assert_allclose(
        after[WATER_AVAILABILITY.name].values(T, BELOW), [0.8, 1.0]
    )  # 6 km: beyond


def test_dams_by_plugin_name() -> None:
    with (
        plugins.registered(plugins.FEATURES, DAM, dam_kind),
        plugins.registered(plugins.EFFECTS, "dams", DamEffect),
    ):
        kind = feature_kind(DAM)
        assert kind.layer_type is DamLayer
        layer = kind.layer_type(
            {KARUN: Polyline([(DAM_X, -500.0), (DAM_X, 10_500.0)])},
            tol=1.0,
            properties={KARUN: {HEIGHT: HEIGHT_M}},
        )
        after = apply_effects(["dams"], context(layer))
    sample = after[WATER_AVAILABILITY.name].sample(T, INSIDE)
    assert sample.provenance_at(0).latest.name == "dams.dam:karun.reservoir"


# --------------------------------------------------------------------------- failures


def test_a_dam_too_short_for_its_height_spills() -> None:
    short = DamLayer(
        {KARUN: Polyline([(DAM_X, 4_000.0), (DAM_X, 6_000.0)])},
        tol=1.0,
        properties={KARUN: {HEIGHT: 60.0}},
    )
    with pytest.raises(ValueError, match="spills around"):
        apply_effects([DamEffect()], context(short))


def test_a_dam_lower_than_the_mesh_resolves_is_rejected() -> None:
    with pytest.raises(ValueError, match="resolves no water"):
        apply_effects([DamEffect()], context(dams(**{HEIGHT: 1.0})))


def test_dam_layer_validation() -> None:
    with pytest.raises(ValueError, match="height"):
        DamLayer({KARUN: Polyline([(0, 0), (1, 0)])}, tol=1.0)
    with pytest.raises(TopologyError, match="open"):
        DamLayer(
            {KARUN: Polyline([(0, 0), (1, 0), (1, 1)], closed=True)},
            tol=1.0,
            properties={KARUN: {HEIGHT: 1.0}},
        )
    with pytest.raises(KeyError):
        DamLayer({}, tol=1.0, properties={KARUN: {HEIGHT: 1.0}})
    with pytest.raises(ValueError, match="off the mesh"):
        DamEffect().impoundments(
            context(
                DamLayer(
                    {KARUN: Polyline([(-9e4, 0), (-8e4, 0)])},
                    tol=1.0,
                    properties={KARUN: {HEIGHT: 1.0}},
                )
            )
        )
    with pytest.raises(KeyError, match="no layer named 'elevation'"):
        DamEffect().impoundments(
            EffectContext(T, MESH, {"dams": dams()}, LayerSet.of(world()[WATER_AVAILABILITY.name]))
        )
    layer = dams()
    assert dict(layer.with_properties(KARUN, {HEIGHT: 5.0}).properties(KARUN)) == {HEIGHT: 5.0}
    assert layer.add(feature_id("dam", "b"), Polyline([(0, 0), (1, 0)]), {HEIGHT: 1}).ids == (
        feature_id("dam", "b"),
        KARUN,
    )
