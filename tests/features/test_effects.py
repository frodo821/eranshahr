"""apply_effects / apply_routing_effects: effects stack overrides and transform routes."""

from collections.abc import Mapping, Sequence

import numpy as np
import pytest

from eranshahr import plugins
from eranshahr.core.provenance import SourceKind
from eranshahr.features.area import AreaLayer
from eranshahr.features.base import (
    Effect,
    EffectContext,
    FeatureRegion,
    apply_effects,
    apply_routing_effects,
    region_mask,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.network import COST_FACTOR, NetworkLayer, RoadEffect
from eranshahr.features.spline import Polyline
from eranshahr.layers.base import ConstantLayer
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.override import Override
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.routing import RoutingGraph

MESH = rectangle_mesh((0.0, 0.0, 100.0, 100.0), 10, 10)
LAKE = feature_id("lake", "dam1")


class Dam(Effect):
    """Raises the water inside the ``lakes`` feature it finds in the context."""

    name = "dam"

    def __init__(self, level: float = 5.0) -> None:
        self.level = level

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        mask = region_mask(FeatureRegion(ctx.features["lakes"], LAKE))
        return {"water": [Override.set("raise", self.level, where=mask)]}


class Drought(Effect):
    name = "drought"

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        return {
            "water": [Override.scale("dry", 0.5)],
            "grain": [Override.shift("loss", -1.0), Override.scale("panic", 0.9)],
        }


def context(**features: object) -> EffectContext:
    lakes = AreaLayer(
        {LAKE: Polyline([(10, 10), (40, 10), (40, 40), (10, 40)], closed=True)}, tol=0.01
    )
    layers = LayerSet.of(ConstantLayer("water", 1.0), ConstantLayer("grain", 10.0))
    return EffectContext(t=600.0, mesh=MESH, features={"lakes": lakes, **features}, layers=layers)  # type: ignore[dict-item]


# ------------------------------------- completion condition: overrides carry the effect


def test_effect_overrides_show_up_in_sample_provenance() -> None:
    ctx = context()
    world = apply_effects([Dam()], ctx)
    pts = np.array([[20.0, 20.0], [40.0, 25.0], [80.0, 80.0]])  # inside, on the edge, outside
    sample = world["water"].sample(ctx.t, pts)
    np.testing.assert_array_equal(sample.values, [5.0, 5.0, 1.0])
    for i in (0, 1):
        prov = sample.provenance_at(i)
        assert prov.is_modified
        assert prov.latest.name == "dam.raise"
        assert prov.latest.kind == SourceKind.OVERRIDE
        assert prov.origin.name == "water"
    assert not sample.provenance_at(2).is_modified
    # the context's layers are untouched; untouched layers are shared
    assert ctx.layers["water"].values(ctx.t, pts).tolist() == [1.0, 1.0, 1.0]
    assert world["grain"] is ctx.layers["grain"]


def test_effects_apply_in_order_and_layers_in_name_order() -> None:
    ctx = context()
    world = apply_effects([Dam(), Drought()], ctx)
    inside = world["water"].sample(ctx.t, [[20.0, 20.0]])
    assert inside.values[0] == 2.5  # raised to 5, then halved
    chain = [s.name for s in inside.provenance_at(0).chain]
    assert chain == ["water", "dam.raise", "drought.dry"]
    grain = world["grain"].sample(ctx.t, [[50.0, 50.0]])
    assert grain.values[0] == pytest.approx((10.0 - 1.0) * 0.9)
    assert [s.name for s in grain.provenance_at(0).chain] == [
        "grain",
        "drought.loss",
        "drought.panic",
    ]
    other_order = apply_effects([Drought(), Dam()], ctx)
    assert other_order["water"].values(ctx.t, [[20.0, 20.0]])[0] == 5.0


def test_effects_by_plugin_name() -> None:
    ctx = context()
    with plugins.registered(plugins.EFFECTS, "dam", Dam):
        world = apply_effects(["dam"], ctx)
    assert world["water"].sample(ctx.t, [[20.0, 20.0]]).provenance_at(0).latest.name == "dam.raise"
    unchanged = apply_effects([], ctx)
    assert unchanged is not ctx.layers
    assert dict(unchanged) == dict(ctx.layers)


def test_apply_effects_errors() -> None:
    ctx = context()

    class Missing(Effect):
        name = "missing"

        def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
            return {"lava": [Override.set("x", 1.0)]}

    class Intervening(Effect):
        name = "intervening"

        def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
            return {"water": [Override.set("x", 1.0, kind=SourceKind.INTERVENTION)]}

    class Anonymous(Effect):
        pass

    with pytest.raises(KeyError, match="lava"):
        apply_effects([Missing()], ctx)
    with pytest.raises(ValueError, match="kind"):
        apply_effects([Intervening()], ctx)
    with pytest.raises(ValueError, match="empty name"):
        apply_effects([Dam(), Anonymous()], ctx)
    graph = RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))
    with pytest.raises(ValueError, match="empty name"):
        apply_routing_effects([Anonymous()], graph, ctx)
    with pytest.raises(plugins.PluginError):
        apply_effects(["no-such-effect"], ctx)


# ------------------------------------------------------------------- routing effects


class CutAt(Effect):
    """A wall along ``x = 55``: removes every edge crossing it."""

    name = "wall"

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        return graph.without_edges(graph.edges_crossing([[55.0, -1.0], [55.0, 101.0]]))


def roads() -> NetworkLayer:
    a, b = feature_id("town", "a"), feature_id("town", "b")
    net = NetworkLayer({a: (10.0, 50.0), b: (90.0, 50.0)}, tol=0.01)
    return net.add_edge(feature_id("road", "1"), a, b, properties={COST_FACTOR: 0.25})


def test_routing_effects_thread_in_order() -> None:
    ctx = context(roads=roads())
    graph = RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))
    base = graph.shortest_path([10.0, 50.0], [90.0, 50.0]).cost
    with_roads = apply_routing_effects(["roads"], graph, ctx)
    assert with_roads.labels == ("mesh", "roads", "roads.access")
    assert with_roads.shortest_path([10.0, 50.0], [90.0, 50.0]).cost < 0.5 * base
    # roads first, then the wall: the wall cuts the road too
    walled = apply_routing_effects([RoadEffect(), CutAt()], graph, ctx)
    assert not walled.shortest_path([10.0, 50.0], [90.0, 50.0]).reachable
    # the other way round, the road is added after the wall and crosses it
    leaky = apply_routing_effects([CutAt(), RoadEffect()], graph, ctx)
    assert leaky.shortest_path([10.0, 50.0], [90.0, 50.0]).reachable
    assert apply_routing_effects([], graph, ctx) is graph


def test_road_effect_options_and_errors() -> None:
    graph = RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))
    ctx = context(tracks=roads())
    coarse = RoadEffect("tracks").routing(graph, ctx)
    fine = RoadEffect("tracks", access_spacing=2.0).routing(graph, ctx)
    assert len(coarse.edges_labelled("roads")) == 8  # 80 m at the median edge length, 10 m
    assert len(fine.edges_labelled("roads")) == 40
    with pytest.raises(KeyError):
        RoadEffect("canals").routing(graph, ctx)
    with pytest.raises(TypeError, match="NetworkLayer"):
        RoadEffect("lakes").routing(graph, ctx)
