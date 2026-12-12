"""apply_effects / apply_routing_effects: effects stack overrides and transform routes, in
the order their dependencies declare."""

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from eranshahr import plugins
from eranshahr.core.provenance import SourceKind
from eranshahr.features.area import AreaLayer
from eranshahr.features.base import (
    Effect,
    EffectContext,
    EffectOrderError,
    FeatureRegion,
    OrderEdge,
    apply_effects,
    apply_routing_effects,
    effect_order_graph,
    order_effects,
    region_mask,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.network import COST_FACTOR, NetworkLayer, RoadEffect
from eranshahr.features.spline import Polyline
from eranshahr.layers.base import ConstantLayer, Points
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


def test_independent_effects_apply_in_name_order_and_layers_in_name_order() -> None:
    ctx = context()
    for effects in ([Dam(), Drought()], [Drought(), Dam()]):  # the input order is ignored
        world = apply_effects(effects, ctx)
        inside = world["water"].sample(ctx.t, [[20.0, 20.0]])
        assert inside.values[0] == 2.5  # "dam" < "drought": raised to 5, then halved
        chain = [s.name for s in inside.provenance_at(0).chain]
        assert chain == ["water", "dam.raise", "drought.dry"]
        grain = world["grain"].sample(ctx.t, [[50.0, 50.0]])
        assert grain.values[0] == pytest.approx((10.0 - 1.0) * 0.9)
        assert [s.name for s in grain.provenance_at(0).chain] == [
            "grain",
            "drought.loss",
            "drought.panic",
        ]


# --------------------------------------------------------------- ordering by depends_on


class Boost(Effect):
    """Doubles the water, after the dam (its name sorts before ``"dam"``)."""

    name = "boost"
    depends_on = ("dam",)

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        return {"water": [Override.scale("double", 2.0)]}


class Irrigate(Effect):
    """Sets the grain to ten times the water it *sees* in its context."""

    name = "irrigate"

    def __init__(self, *depends_on: str) -> None:
        self.depends_on = depends_on

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        water = ctx.layers["water"]

        def fn(t: float, points: Points, _v: Any) -> Any:
            return 10.0 * water.values(t, points)

        return {"grain": [Override("from_water", fn)]}


def names(effects: Sequence[Effect]) -> list[str]:
    return [e.name for e in effects]


def test_dependencies_come_first_whatever_the_input_order() -> None:
    effects: list[Effect] = [Boost(), Drought(), Dam(), Irrigate("boost")]
    expected = ["dam", "boost", "drought", "irrigate"]
    for perm in itertools.permutations(effects):
        assert names(order_effects(perm)) == expected
    ctx = context()
    world = apply_effects([Boost(), Dam()], ctx)
    inside = world["water"].sample(ctx.t, [[20.0, 20.0]])
    assert inside.values[0] == 10.0  # raised to 5, then doubled: not doubled then raised
    assert [s.name for s in inside.provenance_at(0).chain] == ["water", "dam.raise", "boost.double"]


def test_a_dependent_effect_sees_its_dependencies_overrides_and_nothing_else() -> None:
    ctx = context()
    inside, outside = [20.0, 20.0], [80.0, 80.0]
    # irrigate sees the dam's raised water (5 inside the lake) ...
    world = apply_effects([Irrigate("dam"), Dam()], ctx)
    assert world["grain"].values(ctx.t, [inside, outside]).tolist() == [50.0, 10.0]
    # ... and, transitively, the boost after it, but not the drought it does not depend on
    world = apply_effects([Drought(), Irrigate("boost"), Boost(), Dam()], ctx)
    grain = world["grain"].sample(ctx.t, [inside, outside])
    assert grain.values.tolist() == [100.0, 20.0]
    chain = [s.name for s in grain.provenance_at(0).chain]
    assert chain == ["grain", "drought.loss", "drought.panic", "irrigate.from_water"]
    water = world["water"].sample(ctx.t, [inside])
    assert [s.name for s in water.provenance_at(0).chain] == [
        "water",
        "dam.raise",
        "boost.double",
        "drought.dry",
    ]
    # without the dependency it sees the world before effects
    alone = apply_effects([Irrigate(), Dam()], ctx)
    assert alone["grain"].values(ctx.t, [inside, outside]).tolist() == [10.0, 10.0]
    # the context itself is never modified
    assert ctx.layers["water"].values(ctx.t, [inside])[0] == 1.0


def test_ordering_errors_name_the_effects() -> None:
    class A(Effect):
        name = "a"
        depends_on = ("b",)

    class B(Effect):
        name = "b"
        depends_on = ("c",)

    class C(Effect):
        name = "c"
        depends_on = ("a",)

    class Selfish(Effect):
        name = "selfish"
        depends_on = ("selfish",)

    class Loose(Effect):
        name = "loose"
        depends_on = "dam"  # type: ignore[assignment]

    ctx = context()
    with pytest.raises(EffectOrderError, match=r"\['a', 'b', 'c'\] form a cycle"):
        apply_effects([A(), B(), C(), Dam()], ctx)
    with pytest.raises(EffectOrderError, match="'a' depends on \\['b'\\]"):
        order_effects([A(), Dam()])
    with pytest.raises(EffectOrderError, match="'boost' depends on \\['dam'\\]"):
        apply_routing_effects([Boost()], RoutingGraph.from_mesh(MeshField(MESH, np.ones(121))), ctx)
    with pytest.raises(EffectOrderError, match="itself"):
        order_effects([Selfish()])
    with pytest.raises(EffectOrderError, match="tuple of effect names"):
        order_effects([Loose(), Dam()])
    with pytest.raises(EffectOrderError, match="two effects are named 'dam'"):
        order_effects([Dam(), Dam(level=3.0)])
    assert issubclass(EffectOrderError, ValueError)


def test_ordering_is_deterministic() -> None:
    effects: list[Effect] = [Drought(), Irrigate(), Dam(), Boost()]
    first = names(order_effects(effects))
    assert first == ["dam", "boost", "drought", "irrigate"]
    for perm in itertools.permutations(effects):
        assert names(order_effects(perm)) == first
    ctx = context()
    pts = np.array([[20.0, 20.0], [40.0, 25.0], [80.0, 80.0]])
    a = apply_effects(effects, ctx)
    b = apply_effects(effects[::-1], ctx)
    for layer in ("water", "grain"):
        sa, sb = a[layer].sample(ctx.t, pts), b[layer].sample(ctx.t, pts)
        np.testing.assert_array_equal(sa.values, sb.values)
        for i in range(len(pts)):
            assert sa.provenance_at(i) == sb.provenance_at(i)


# ------------------------------------------------------- soft ordering: after / before


class Sees(Effect):
    """Sets the grain to ten times the water it sees; ordered by keyword arguments."""

    def __init__(
        self,
        name: str,
        *,
        after: tuple[str, ...] = (),
        before: tuple[str, ...] = (),
        depends_on: tuple[str, ...] = (),
    ) -> None:
        self.name = name
        self.after, self.before, self.depends_on = after, before, depends_on

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        return Irrigate().overrides(ctx)


class EarlyDam(Dam):
    """The dam, declaring it must run before ``"sees"``."""

    before = ("sees",)


def test_after_and_before_order_present_effects_and_ignore_absent_ones() -> None:
    late = Sees("aaa", after=("dam",))  # sorts first, runs after the dam
    early = Sees("zzz", before=("dam",))  # sorts last, runs before the dam
    for perm in itertools.permutations([late, early, Dam(), Drought()]):
        assert names(order_effects(perm)) == ["drought", "zzz", "dam", "aaa"]
    # absent: no error, no edge
    assert names(order_effects([late, early, Drought()])) == ["aaa", "drought", "zzz"]
    assert effect_order_graph([late, early]).edges == ()
    order = effect_order_graph([Drought(), late, Dam(), early])
    assert order.names == ("drought", "zzz", "dam", "aaa")
    assert order.edges == (
        OrderEdge("dam", "aaa", "after", "aaa"),
        OrderEdge("zzz", "dam", "before", "zzz"),
    )
    assert order.reasons("dam", "aaa") == (OrderEdge("dam", "aaa", "after", "aaa"),)
    assert order.reasons("aaa", "dam") == ()
    assert order.ancestors("aaa") == ("zzz", "dam")
    assert order.ancestors("drought") == ()
    assert str(order.edges[0]) == "dam -> aaa (after, declared by 'aaa')"
    with pytest.raises(KeyError):
        order.ancestors("nope")
    # a hard dependency is still checked
    with pytest.raises(EffectOrderError, match="'hard' depends on \\['dam'\\]"):
        order_effects([Sees("hard", after=("dam",), depends_on=("dam",))])


def test_a_mixed_cycle_error_spells_out_the_path_and_its_declarations() -> None:
    rivers = Sees("rivers", after=("walls",))  # walls -> rivers
    canals = Sees("canals", depends_on=("rivers",), before=("walls",))  # rivers -> canals -> walls
    walls = Sees("walls")
    follower = Sees("zz", after=("walls",))  # stuck behind the cycle, not on it
    for perm in itertools.permutations([rivers, canals, walls, follower, Dam()]):
        with pytest.raises(EffectOrderError) as err:
            effect_order_graph(perm)
        msg = str(err.value)
        assert "canals -> walls -> rivers -> canals" in msg
        assert "canals -> walls (before, declared by 'canals')" in msg
        assert "walls -> rivers (after, declared by 'rivers')" in msg
        assert "rivers -> canals (depends_on, declared by 'canals')" in msg
        assert "['canals', 'rivers', 'walls', 'zz']" in msg  # all effects left unordered
        assert "dam" not in msg
    # two declarations of one precedence are both reported
    both = Sees("b", after=("a",))
    with pytest.raises(EffectOrderError) as err:
        order_effects([Sees("a", after=("b",)), both, Sees("c", before=("a",), after=("a",))])
    assert "a -> b -> a" in str(err.value)


def test_soft_ordering_errors() -> None:
    with pytest.raises(EffectOrderError, match="names itself in after"):
        order_effects([Sees("x", after=("x",))])
    with pytest.raises(EffectOrderError, match="names itself in before"):
        order_effects([Sees("x", before=("x",))])
    with pytest.raises(EffectOrderError, match="before must be a tuple of effect names"):
        order_effects([Sees("x", before="dam")])  # type: ignore[arg-type]
    with pytest.raises(EffectOrderError, match="after must be a tuple of effect names"):
        order_effects([Sees("x", after=("",))])


def test_overrides_hooks_see_their_ancestors_through_soft_edges_and_nothing_else() -> None:
    ctx = context()
    inside, outside = [20.0, 20.0], [80.0, 80.0]
    # after: sees the dam's raised water
    world = apply_effects([Sees("sees", after=("dam",)), Dam()], ctx)
    assert world["grain"].values(ctx.t, [inside, outside]).tolist() == [50.0, 10.0]
    # before, declared by the dam: the same
    world = apply_effects([Sees("sees"), EarlyDam()], ctx)
    assert world["grain"].values(ctx.t, [inside, outside]).tolist() == [50.0, 10.0]
    # transitively through mixed edges: dam -(depends_on)-> boost -(after)-> sees
    for perm in itertools.permutations([Sees("sees", after=("boost",)), Boost(), Dam()]):
        world = apply_effects(perm, ctx)
        assert world["grain"].values(ctx.t, [inside, outside]).tolist() == [100.0, 20.0]
    # applied earlier but not an ancestor ("drought" < "sees"): invisible
    world = apply_effects([Sees("sees", after=("dam",)), Dam(), Drought()], ctx)
    assert names(order_effects([Sees("sees", after=("dam",)), Dam(), Drought()])) == [
        "dam",
        "drought",
        "sees",
    ]
    grain = world["grain"].values(ctx.t, [inside, outside]).tolist()
    assert grain == [50.0, 10.0]  # the dam's water, not halved by the drought


class Probe(Effect):
    """Records, in its routing hook, the water it sees and the arc labels present."""

    def __init__(self, name: str, **order: tuple[str, ...]) -> None:
        self.name = name
        for kind, value in order.items():
            setattr(self, kind, value)
        self.water: list[float] = []
        self.labels: tuple[str, ...] = ()

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        self.water = ctx.layers["water"].values(ctx.t, [[20.0, 20.0]]).tolist()
        self.labels = graph.labels
        return graph.with_edges(np.array([[0, 1]]), np.ones(1), label=self.name)


def test_routing_hooks_see_their_ancestors_overrides() -> None:
    ctx = context()
    graph = RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))
    related = Probe("probe", after=("dam",))
    apply_routing_effects([related, Dam(), Drought()], graph, ctx)
    assert related.water == [5.0]  # the dam's override; not the drought's
    unrelated = Probe("probe")
    apply_routing_effects([unrelated, Dam()], graph, ctx)
    assert unrelated.water == [1.0]  # the world before effects
    via_before = Probe("probe")
    apply_routing_effects([via_before, EarlyDam(), Drought()], graph, ctx)
    assert via_before.water == [1.0]  # EarlyDam is before "sees", not "probe"
    # an ancestor overriding a layer the context lacks: left out of the view
    only_water = EffectContext(ctx.t, MESH, ctx.features, LayerSet.of(ConstantLayer("water", 1.0)))
    dry = Probe("probe", after=("drought",))
    apply_routing_effects([dry, Drought()], graph, only_water)
    assert dry.water == [0.5]
    with pytest.raises(KeyError, match="grain"):
        apply_effects([Drought()], only_water)  # applying the overrides themselves: an error


def test_routing_hooks_see_every_earlier_effects_arcs_ordered_by_name() -> None:
    ctx = context()
    graph = RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))
    a, z = Probe("aaa"), Probe("zzz")
    apply_routing_effects([z, a], graph, ctx)
    assert a.labels == ("mesh",)
    assert z.labels == ("mesh", "aaa")  # unrelated, but earlier by name
    a, z = Probe("aaa", after=("zzz",)), Probe("zzz")
    apply_routing_effects([a, z], graph, ctx)
    assert z.labels == ("mesh",)
    assert a.labels == ("mesh", "zzz")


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
    """A wall along ``x = 55``: removes every arc crossing it, roads' included."""

    name = "wall"
    depends_on: tuple[str, ...] = ("roads",)

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        return graph.without_arcs(graph.arcs_crossing([[55.0, -1.0], [55.0, 101.0]]))


class Bypass(RoadEffect):
    """Roads built after the wall (named ``"bypass"``, labelled ``"bypass"``)."""

    name = "bypass"
    depends_on = ("wall",)


class BareWall(CutAt):
    """The same wall, declaring no dependency."""

    depends_on = ()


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
    # the wall depends on the roads, so it cuts them whatever the input order
    for effects in ([RoadEffect(), CutAt()], [CutAt(), RoadEffect()]):
        walled = apply_routing_effects(effects, graph, ctx)
        assert not walled.shortest_path([10.0, 50.0], [90.0, 50.0]).reachable
    # a road built after the wall (it declares so) crosses it, though "bypass" < "wall"
    for effects in ([Bypass(), BareWall()], [BareWall(), Bypass()]):
        leaky = apply_routing_effects(effects, graph, ctx)
        assert leaky.shortest_path([10.0, 50.0], [90.0, 50.0]).reachable
    assert apply_routing_effects([], graph, ctx) is graph


def test_road_effect_options_and_errors() -> None:
    graph = RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))
    ctx = context(tracks=roads())
    coarse = RoadEffect("tracks").routing(graph, ctx)
    fine = RoadEffect("tracks", access_spacing=2.0).routing(graph, ctx)
    assert len(coarse.arcs_labelled("roads")) == 2 * 8  # 80 m at the median edge, 10 m
    assert len(fine.arcs_labelled("roads")) == 2 * 40
    with pytest.raises(KeyError):
        RoadEffect("canals").routing(graph, ctx)
    with pytest.raises(TypeError, match="NetworkLayer"):
        RoadEffect("lakes").routing(graph, ctx)
