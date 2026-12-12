"""Feature base types: regions, masks, kinds, properties, histories, effect loading."""

import numpy as np
import pytest
import shapely

from eranshahr import plugins
from eranshahr.core.provenance import Source, SourceKind
from eranshahr.core.rng import RngStreams
from eranshahr.features.area import AreaLayer
from eranshahr.features.base import (
    Change,
    Effect,
    EffectContext,
    FeatureHistory,
    FeatureKind,
    FeatureLayer,
    FeatureRegion,
    PolygonRegion,
    Properties,
    Region,
    diff_layers,
    feature_kind,
    freeze_properties,
    load_effects,
    region_mask,
)
from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.features.network import NetworkLayer, RoadEffect
from eranshahr.features.partition import PartitionLayer
from eranshahr.layers.base import ConstantLayer
from eranshahr.layers.layerset import LayerSet
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.routing import RoutingGraph


class Squares:
    """A minimal FeatureLayer: unit squares at integer offsets (immutable)."""

    kind = "squares"

    def __init__(self, offsets: dict[FeatureId, float]) -> None:
        self._offsets = dict(offsets)

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        return tuple(sorted(self._offsets))

    def geometry(self, fid: FeatureId) -> shapely.Polygon:
        x = self._offsets[fid]
        return shapely.box(x, 0.0, x + 1.0, 1.0)

    def properties(self, fid: FeatureId) -> Properties:
        return freeze_properties({"x": self._offsets[fid]})

    def moved(self, fid: FeatureId, x: float) -> "Squares":
        return Squares({**self._offsets, fid: x})

    def without(self, fid: FeatureId) -> "Squares":
        return Squares({k: v for k, v in self._offsets.items() if k != fid})


A, B = feature_id("square", "a"), feature_id("square", "b")
SCENARIO = Source(SourceKind.OVERRIDE, "test-scenario")
WAR = Source(SourceKind.MODEL, "war", "front moved")


def test_regions() -> None:
    region = PolygonRegion.from_ring([(0, 0), (2, 0), (2, 2)])
    assert isinstance(region, Region)
    assert region.polygon(1.0).area == pytest.approx(2.0)
    with pytest.raises(TypeError):
        PolygonRegion(shapely.LineString([(0, 0), (1, 1)]))
    with pytest.raises(ValueError, match="invalid polygon"):
        PolygonRegion(shapely.Polygon([(0, 0), (1, 1), (1, 0), (0, 1)]))
    layer = Squares({A: 0.0, B: 3.0})
    assert isinstance(layer, FeatureLayer)
    fr = FeatureRegion(layer, B)
    assert isinstance(fr, Region)
    assert fr.polygon().bounds == (3.0, 0.0, 4.0, 1.0)
    assert fr.polygon(0.1).bounds == (3.0, 0.0, 4.0, 1.0)  # tol is ignored


def test_region_mask() -> None:
    mask = region_mask(PolygonRegion.from_ring([(0, 0), (2, 0), (2, 2), (0, 2)]))
    pts = np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
    np.testing.assert_array_equal(mask(0.0, pts), [True, True, False])  # boundary included


def test_freeze_properties() -> None:
    props = freeze_properties({"cost_factor": 1, "a": 2.5})
    assert list(props) == ["a", "cost_factor"]
    assert props["cost_factor"] == 1.0
    assert isinstance(props["cost_factor"], float)
    with pytest.raises(TypeError):
        props["a"] = 3.0  # type: ignore[index]
    with pytest.raises(ValueError, match="finite"):
        freeze_properties({"x": float("nan")})
    assert freeze_properties(None) == {}


def test_history_records_versions_and_reasons() -> None:
    v0 = Squares({A: 0.0, B: 3.0})
    h = FeatureHistory.start(300.0, v0, SCENARIO)
    assert h.at(300.0) is v0
    v1 = v0.moved(A, 1.0)
    h1 = h.record(v1, Change(350.0, WAR, "move", modified=(A,)))
    assert h.latest is v0  # immutable
    assert h1.at(349.9) is v0
    assert h1.at(350.0) is v1
    assert h1.at(1000.0) is v1
    v2 = v1.moved(B, 5.0)
    h2 = h1.record(v2, Change(350.0, WAR, "move", modified=(B,)))
    assert h2.at(350.0) is v2  # same instant: the last wins
    assert [c.operation for c in h2.changes_of(A)] == ["create", "move"]
    assert [c.source.kind for c in h2.changes_of(B)] == [SourceKind.OVERRIDE, SourceKind.MODEL]
    assert len(h2.changes_between(300.0, 350.0)) == 1
    assert h2.changes_of(feature_id("square", "zzz")) == ()
    with pytest.raises(ValueError, match="precedes the history"):
        h2.at(299.0)
    with pytest.raises(ValueError, match="precedes the latest"):
        h2.record(v0, Change(349.0, WAR, "move"))


def test_history_checks_and_computes_added_and_removed() -> None:
    v0 = Squares({A: 0.0, B: 3.0})
    h = FeatureHistory.start(0.0, v0, SCENARIO)
    v1 = v0.without(B)
    with pytest.raises(ValueError, match="lost"):
        h.record(v1, Change(1.0, WAR, "remove"))
    h1 = h.record(v1, Change(1.0, WAR, "remove", removed=(B,)))
    assert [c.operation for c in h1.changes_of(B)] == ["create", "remove"]
    v2 = v1.moved(A, 7.0).moved(B, 9.0)
    h2 = h1.record_edit(v2, 2.0, WAR, "rebuild", detail="B rebuilt, A moved")
    last = h2.changes[-1]
    assert (last.added, last.removed, last.modified) == ((B,), (), (A,))
    assert diff_layers(v2, v2) == ((), (), ())


def test_history_validates_its_fields() -> None:
    v0 = Squares({A: 0.0})
    with pytest.raises(ValueError, match="initial version"):
        FeatureHistory((), (), ())
    with pytest.raises(ValueError, match="equal lengths"):
        FeatureHistory((0.0,), (v0,), ())
    with pytest.raises(ValueError, match="is at t="):
        FeatureHistory((0.0,), (v0,), (Change(1.0, SCENARIO, "create"),))


class Nothing(Effect):
    name = "nothing"


def test_effect_hooks_default_to_no_ops() -> None:
    mesh = rectangle_mesh((0.0, 0.0, 1.0, 1.0), 1, 1)
    water = ConstantLayer("water", 1.0)
    ctx = EffectContext(t=0.0, mesh=mesh, features={}, layers=LayerSet.of(water), rng=RngStreams(7))
    assert ctx.layers["water"] is water
    assert EffectContext(t=0.0, mesh=mesh, features={}).layers == {}
    graph = RoutingGraph(
        mesh.nodes,
        mesh.n_nodes,
        mesh.edges,
        np.ones(len(mesh.edges)),
        node_costs=np.ones(mesh.n_nodes),
    )
    assert Nothing().overrides(ctx) == {}
    assert Nothing().routing(graph, ctx) is graph


def test_effects_load_by_plugin_name() -> None:
    mine = Nothing()
    with plugins.registered(plugins.EFFECTS, "nothing", Nothing):
        loaded = load_effects([mine, "nothing", "roads"])
    assert loaded[0] is mine
    assert isinstance(loaded[1], Nothing)
    assert loaded[1] is not mine
    assert isinstance(loaded[2], RoadEffect)
    with (
        plugins.registered(plugins.EFFECTS, "bogus", object),
        pytest.raises(TypeError, match="bogus"),
    ):
        load_effects(["bogus"])
    with pytest.raises(plugins.PluginError):
        load_effects(["no-such-effect"])
    with pytest.raises(TypeError):
        load_effects([42])  # type: ignore[list-item]


def test_feature_kinds_are_plugins() -> None:
    assert {"partition", "area", "network"} <= set(plugins.names(plugins.FEATURES))
    assert feature_kind("partition").layer_type is PartitionLayer
    assert feature_kind("area").layer_type is AreaLayer
    assert feature_kind("network").layer_type is NetworkLayer
    with plugins.registered(plugins.FEATURES, "squares", lambda: FeatureKind("squares", Squares)):
        assert feature_kind("squares").layer_type is Squares
    with (
        plugins.registered(plugins.FEATURES, "wrong", lambda: FeatureKind("other", Squares)),
        pytest.raises(TypeError, match="wrong"),
    ):
        feature_kind("wrong")
