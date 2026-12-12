"""P2c canals: cheap water transport boarded at landings, and irrigation along the canals."""

import numpy as np
import pytest

from eranshahr import plugins
from eranshahr.core.provenance import SourceKind
from eranshahr.features.base import (
    EffectContext,
    FeatureLayer,
    apply_effects,
    apply_routing_effects,
    feature_kind,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.network import COST_FACTOR, NetworkLayer
from eranshahr.layers.layerset import LayerSet
from eranshahr.mesh.fields import MeshField, MeshFieldLayer
from eranshahr.mesh.spec import rectangle_mesh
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
    crops = MeshFieldLayer.constant("yield", MeshField(MESH, np.full(MESH.n_nodes, 2.0)))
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
    assert len(g.edges_labelled("canals")) == 1
    landings = g.edges_labelled("canals.access")
    assert len(landings) == 2
    np.testing.assert_array_equal(g.edges[landings, 1], g.nearest_nodes([P, Q]))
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
    sample = after["yield"].sample(T, pts)
    np.testing.assert_allclose(sample.values, [3.0, 3.0, 2.0, 2.0])
    for i in (0, 1):
        prov = sample.provenance_at(i)
        assert prov.latest.name == "canals.irrigation"
        assert prov.latest.kind == SourceKind.OVERRIDE
        assert prov.origin.name == "yield"
    assert not sample.provenance_at(2).is_modified
    np.testing.assert_array_equal(ctx.layers["yield"].values(T, pts), np.full(4, 2.0))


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
    np.testing.assert_allclose(after["yield"].values(T, pts), [4.0, 4.0, 3.0, 2.0])


def test_per_canal_properties_and_zero_reach() -> None:
    wide = canal(**{IRRIGATION_REACH: 5_000.0, YIELD_FACTOR: 1.2})
    after = apply_effects([CanalEffect()], context(wide))
    np.testing.assert_allclose(after["yield"].values(T, [AWAY]), [2.4])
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
    assert after["yield"].values(T, [NEAR])[0] == pytest.approx(3.0)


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
