"""P2c canals: cheap water transport boarded at landings, and irrigation along the canals."""

import itertools

import numpy as np
import pytest

from eranshahr import plugins
from eranshahr.core.provenance import SourceKind
from eranshahr.features.base import (
    Effect,
    EffectContext,
    FeatureLayer,
    apply_effects,
    apply_routing_effects,
    feature_kind,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.network import COST_FACTOR, NetworkLayer
from eranshahr.features.river import RIVER_TAG, RiverLayer, crossing_distance
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import CROP_YIELD
from eranshahr.mesh.fields import MeshField, MeshFieldLayer
from eranshahr.mesh.spec import Mesh, rectangle_mesh
from eranshahr.space.routing import RoutingGraph
from examples.canals import (
    CANAL,
    IRRIGATION_REACH,
    YIELD_FACTOR,
    CanalEffect,
    CanalLayer,
    canal_kind,
)
from examples.walls import WallLayer

SIDE = 100_000.0
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 20, 20)
T = 600.0
P, Q, M = (10_000.0, 20_000.0), (90_000.0, 20_000.0), (50_000.0, 20_000.0)
P_ID, Q_ID = feature_id("lock", "p"), feature_id("lock", "q")
NAHRAWAN = feature_id("canal", "nahrawan")
BOAT = 0.1  # cost per metre by boat; terrain costs 1


def graph() -> RoutingGraph:
    return RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))


def canal(**props: float) -> CanalLayer:
    layer = CanalLayer({P_ID: P, Q_ID: Q}, tol=1.0)
    return layer.add_edge(NAHRAWAN, P_ID, Q_ID, properties={COST_FACTOR: BOAT, **props})


def world() -> LayerSet:
    crops = MeshFieldLayer.constant(CROP_YIELD.name, MeshField(MESH, np.full(MESH.n_nodes, 2.0)))
    return LayerSet.of(crops)


def context(layer: FeatureLayer) -> EffectContext:
    return EffectContext(T, MESH, {"canals": layer}, world())


def cost(layer: FeatureLayer, start: tuple[float, float], end: tuple[float, float]) -> float:
    g = apply_routing_effects([CanalEffect()], graph(), context(layer))
    return g.shortest_path(start, end).cost


# --------------------------------------------------------------------------- routing


def test_canal_makes_travel_along_it_cheap() -> None:
    base = graph().shortest_path(P, Q).cost
    assert base == pytest.approx(80_000.0)
    assert cost(canal(), P, Q) == pytest.approx(BOAT * 80_000.0, rel=1e-6)
    # far from the canal nothing changes
    far = (10_000.0, 90_000.0), (90_000.0, 90_000.0)
    assert cost(canal(), *far) == pytest.approx(graph().shortest_path(*far).cost)


def test_boats_board_only_at_landings() -> None:
    # halfway along the canal there is no landing: walking is as good as it gets
    assert cost(canal(), M, Q) == pytest.approx(40_000.0)
    # a landing (a node added on the canal, which splits it) changes that
    landed = canal().add_node(feature_id("landing", "m"), M)
    assert len(landed.ids) == 2
    assert {landed.network.origin(f) for f in landed.ids} == {NAHRAWAN}
    assert cost(landed, M, Q) == pytest.approx(BOAT * 40_000.0, rel=1e-6)


def test_canal_edges_are_labelled() -> None:
    g = apply_routing_effects([CanalEffect()], graph(), context(canal()))
    assert g.n_nodes == MESH.n_nodes + 2  # straight canal: only its two ends
    assert len(g.arcs_labelled("canals")) == 2  # one segment, both ways
    landings = g.arcs_labelled("canals.access")
    assert len(landings) == 4  # on and off at both ends
    np.testing.assert_array_equal(g.arcs[landings[0::2], 1], g.nearest_nodes([P, Q]))
    np.testing.assert_array_equal(g.arcs[landings[1::2], 0], g.nearest_nodes([P, Q]))
    with pytest.raises(ValueError, match="cost_factor"):
        apply_routing_effects(
            [CanalEffect()],
            graph(),
            context(canal().with_properties(NAHRAWAN, {})),
        )


def test_a_bare_network_layer_is_accepted_and_other_layers_are_not() -> None:
    assert cost(canal().network, P, Q) == pytest.approx(BOAT * 80_000.0, rel=1e-6)
    with pytest.raises(TypeError, match="not a canal network"):
        cost(WallLayer({}, tol=1.0), P, Q)


# ------------------------------------------------------------------------ irrigation

NEAR, AWAY = (50_000.0, 21_000.0), (50_000.0, 23_000.0)
PAST_END, AT_END = (5_000.0, 20_000.0), (9_000.0, 20_000.0)


def test_irrigation_raises_yield_within_reach_with_provenance() -> None:
    ctx = context(canal())
    after = apply_effects([CanalEffect()], ctx)
    pts = np.array([NEAR, AT_END, AWAY, PAST_END])
    sample = after[CROP_YIELD.name].sample(T, pts)
    np.testing.assert_allclose(sample.values, [3.0, 3.0, 2.0, 2.0])
    for i in (0, 1):
        prov = sample.provenance_at(i)
        assert prov.latest.name == "canals.irrigation"
        assert prov.latest.kind == SourceKind.OVERRIDE
        assert prov.origin.name == CROP_YIELD.name
    assert not sample.provenance_at(2).is_modified
    np.testing.assert_array_equal(ctx.layers[CROP_YIELD.name].values(T, pts), np.full(4, 2.0))


def test_overlapping_strips_take_the_best_factor_not_the_product() -> None:
    a, b = feature_id("lock", "a"), feature_id("lock", "b")
    layer = (
        canal()
        .add_node(a, (50_000.0, 5_000.0))
        .add_node(b, (50_000.0, 40_000.0))
        .add_edge(
            feature_id("canal", "cross"),
            a,
            b,
            properties={COST_FACTOR: BOAT, IRRIGATION_REACH: 3_000.0, YIELD_FACTOR: 2.0},
        )
    )
    assert len(layer.ids) == 4  # the crossing split both canals
    after = apply_effects([CanalEffect()], context(layer))
    pts = np.array([NEAR, (52_500.0, 30_000.0), (60_000.0, 21_000.0), (53_500.0, 30_000.0)])
    np.testing.assert_allclose(after[CROP_YIELD.name].values(T, pts), [4.0, 4.0, 3.0, 2.0])


def test_per_canal_properties_and_zero_reach() -> None:
    wide = canal(**{IRRIGATION_REACH: 5_000.0, YIELD_FACTOR: 1.2})
    after = apply_effects([CanalEffect()], context(wide))
    np.testing.assert_allclose(after[CROP_YIELD.name].values(T, [AWAY]), [2.4])
    dry = canal(**{IRRIGATION_REACH: 0.0})
    assert CanalEffect().overrides(context(dry)) == {}


def test_canals_by_plugin_name() -> None:
    with (
        plugins.registered(plugins.FEATURES, CANAL, canal_kind),
        plugins.registered(plugins.EFFECTS, "canals", CanalEffect),
    ):
        kind = feature_kind(CANAL)
        assert kind.layer_type is CanalLayer
        layer = kind.layer_type({P_ID: P, Q_ID: Q}, tol=1.0).add_edge(
            NAHRAWAN, P_ID, Q_ID, properties={COST_FACTOR: BOAT}
        )
        assert layer.kind == CANAL
        ctx = context(layer)
        g = apply_routing_effects(["canals"], graph(), ctx)
        after = apply_effects(["canals"], ctx)
    assert g.shortest_path(P, Q).cost == pytest.approx(BOAT * 80_000.0, rel=1e-6)
    assert after[CROP_YIELD.name].values(T, [NEAR])[0] == pytest.approx(3.0)


def test_canal_layer_wraps_network_edits() -> None:
    layer = canal()
    assert isinstance(layer, FeatureLayer)
    assert isinstance(layer.network, NetworkLayer)
    assert layer.ids == (NAHRAWAN,)
    assert layer.tol == 1.0
    assert layer.geometry(NAHRAWAN).length == pytest.approx(80_000.0)
    assert layer.properties(NAHRAWAN)[COST_FACTOR] == BOAT
    assert layer.remove_edge(NAHRAWAN).ids == ()
    assert CanalLayer.of(layer.network).ids == layer.ids
    assert "CanalLayer" in repr(layer)


# ------------------------------------------------------- canals and the rivers effect

STEM_X = SIDE / 2
H = SIDE / 20


def stem_mesh() -> Mesh:
    """``MESH`` with the column x = 50 km tagged as an embedded river."""
    col = [j * 21 + 10 for j in range(21)]
    return MESH.with_tags({RIVER_TAG: np.column_stack([col[:-1], col[1:]])})


def stem(width: float = 300.0) -> RiverLayer:
    src, mouth = feature_id("node", "source"), feature_id("node", "mouth")
    layer = RiverLayer({src: (STEM_X, SIDE), mouth: (STEM_X, 0.0)}, tol=1.0, widths={})
    return layer.add_edge(feature_id("river", "tigris"), src, mouth, width=width)


def short_canal(start: tuple[float, float], end: tuple[float, float]) -> CanalLayer:
    a, b = feature_id("lock", "a"), feature_id("lock", "b")
    layer = CanalLayer({a: start, b: end}, tol=1.0)
    return layer.add_edge(feature_id("canal", "c"), a, b, properties={COST_FACTOR: BOAT})


def test_a_canal_landing_in_the_river_pays_the_whole_crossing() -> None:
    """Finding 3: a canal landing next to a river node paid only half a crossing (the
    landing's access arc was not charged)."""
    mesh = stem_mesh()
    g0 = RoutingGraph.from_mesh(MeshField(mesh, np.ones(mesh.n_nodes)))
    feats: dict[str, FeatureLayer] = {
        "rivers": stem(),
        "canals": short_canal((STEM_X + 100.0, 50_000.0), (70_000.0, 50_000.0)),
    }
    ctx = EffectContext(T, mesh, feats)
    w, e = (40_000.0, 50_000.0), (70_000.0, 50_000.0)
    canals_only = apply_routing_effects([CanalEffect()], g0, ctx).shortest_path(w, e)
    both = apply_routing_effects([CanalEffect(), "rivers"], g0, ctx)
    trip = both.shortest_path(w, e)
    assert trip.nodes.max() >= mesh.n_nodes  # it boards the canal at the landing
    assert trip.cost - canals_only.cost == pytest.approx(float(crossing_distance(300.0)))


def test_canal_arcs_pay_river_crossings_when_ordered_before_rivers() -> None:
    assert CanalEffect.before == ("rivers",)
    river = stem(100.0)
    ctx = EffectContext(T, MESH, {"rivers": river, "canals": short_canal(P, Q)})
    g0 = graph()
    canals_only = apply_routing_effects([CanalEffect()], g0, ctx).shortest_path(P, Q).cost
    full = float(crossing_distance(100.0))
    orders: list[list[Effect | str]] = [[CanalEffect(), "rivers"], ["rivers", CanalEffect()]]
    for effects in orders:
        charged = apply_routing_effects(effects, g0, ctx).shortest_path(P, Q).cost
        assert charged - canals_only == pytest.approx(full)

    class LateCanals(CanalEffect):
        """Canals declared after the rivers: their arcs are not charged (documented)."""

        before = ()
        after = ("rivers",)

    late = apply_routing_effects([LateCanals(), "rivers"], g0, ctx).shortest_path(P, Q).cost
    assert late == pytest.approx(canals_only)


def scenario() -> tuple[EffectContext, RoutingGraph]:
    """An embedded stem (300 m) with a confluence at (50, 50) km, where a feature-only
    tributary (30 m) joins from the north-west; a canal landing in the stem at y = 30 km;
    a road across the stem at y = 82.5 km."""
    mesh = stem_mesh()
    conf, trib = feature_id("node", "confluence"), feature_id("node", "trib")
    rivers = stem().add_node(conf, (STEM_X, 50_000.0)).add_node(trib, (20_000.0, 80_000.0))
    rivers = rivers.add_edge(feature_id("river", "diyala"), trib, conf, width=30.0)
    a, b = feature_id("town", "a"), feature_id("town", "b")
    roads = NetworkLayer({a: (30_000.0, 82_500.0), b: (70_000.0, 82_500.0)}, tol=1.0)
    roads = roads.add_edge(feature_id("road", "ab"), a, b, properties={COST_FACTOR: 0.5})
    feats: dict[str, FeatureLayer] = {
        "rivers": rivers,
        "canals": short_canal((STEM_X + 100.0, 30_000.0), (80_000.0, 30_000.0)),
        "roads": roads,
    }
    g0 = RoutingGraph.from_mesh(MeshField(mesh, 1.0 + mesh.nodes[:, 1] / SIDE))
    return EffectContext(T, mesh, feats), g0


def test_one_rule_for_stems_reaches_confluences_and_landings_in_any_input_order() -> None:
    ctx, g0 = scenario()
    effects: list[Effect | str] = ["roads", "rivers", CanalEffect()]
    results = [apply_routing_effects(perm, g0, ctx) for perm in itertools.permutations(effects)]
    first = results[0]
    for g in results[1:]:
        np.testing.assert_array_equal(g.arcs, first.arcs)
        np.testing.assert_array_equal(g.weights, first.weights)
        np.testing.assert_array_equal(g.arc_label, first.arc_label)
        assert g.labels == first.labels
    g = first
    plain = apply_routing_effects(["roads", CanalEffect()], g0, ctx)
    stem_x, trib_x = float(crossing_distance(300.0)), float(crossing_distance(30.0))
    # south of the confluence: the stem, once (the halves at y = 40 km cost 1.4 per metre)
    w, e = (40_000.0, 40_000.0), (60_000.0, 40_000.0)
    assert cost_of(g, w, e) - cost_of(plain, w, e) == pytest.approx(1.4 * stem_x)
    # across the confluence node: the widest line, once
    w, e = (45_000.0, 50_000.0), (55_000.0, 50_000.0)
    assert cost_of(g, w, e) - cost_of(plain, w, e) == pytest.approx(1.5 * stem_x)
    # across the feature-only tributary only (it runs along y = 100 km - x)
    w, e = (25_000.0, 65_000.0), (45_000.0, 65_000.0)
    extra = cost_of(g, w, e) - cost_of(plain, w, e)
    assert extra == pytest.approx(trib_x * 1.65, rel=0.1)
    # the canal landing in the stem: the trip pays the whole crossing at y = 30 km
    w, e = (40_000.0, 30_000.0), (80_000.0, 30_000.0)
    assert cost_of(g, w, e) - cost_of(plain, w, e) == pytest.approx(1.3 * stem_x)


def cost_of(g: RoutingGraph, a: tuple[float, float], b: tuple[float, float]) -> float:
    return g.shortest_path(a, b).cost
