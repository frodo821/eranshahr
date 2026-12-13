"""The border system and the engine's P6 hooks: the border state in the simulation state,
scheduled changes, the ``borders`` table, the membership switch, cache re-keying,
effects re-applied only when they read the borders, and keyed substreams."""

from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from systems_support import make_world, run

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.engine import Simulation
from eranshahr.engine.build import simulation
from eranshahr.engine.system import System, SystemContext
from eranshahr.features.base import Effect, EffectContext, FeatureLayer
from eranshahr.features.border_ops import displaced
from eranshahr.features.ids import feature_id
from eranshahr.features.network import NetworkEdge, NetworkLayer, RoadEffect
from eranshahr.features.partition import PartitionLayer
from eranshahr.features.spline import Polyline
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.scenario.dsl import Params, Scenario
from eranshahr.space.chart import IdentityChart
from eranshahr.space.routing import RoutingGraph
from eranshahr.state.borders import (
    CHECKPOINT_EVERY,
    POLITY_STATE,
    UNOWNED,
    BorderChange,
    EndPolity,
    GroupedMembership,
    MovePoints,
    Occupy,
    PolityRecord,
    PolityState,
    Release,
    Transfer,
)
from eranshahr.state.polity import UnitShares, War
from eranshahr.systems import BorderParams, BorderSystem, PolitySystem, WarParams, WarSystem
from eranshahr.systems.common import membership, unit_shares

SIDE = 100_000.0
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 20, 20)
W, E, ALL = (feature_id("polity", k) for k in ("w", "e", "all"))
SRC = Source(SourceKind.HISTORICAL, "test atlas", "p. 1")
PROPS = {
    "tax_rate": 0.1,
    "trade_tax_rate": 0.5,
    "mobilization": 0.01,
    "soldier_cost": 1000.0,
    "military_quality": 2.0,
}


def two_polities(
    path: tuple[tuple[float, float], ...] = (
        (50_000.0, 0.0),
        (50_000.0, 30_000.0),
        (52_000.0, 60_000.0),
        (50_000.0, SIDE),
    ),
) -> PartitionLayer:
    layer = PartitionLayer.from_mesh(MESH, ALL, tol=1.0)
    layer = layer.split_face(ALL, path, ids=(W, E))
    layer = layer.with_properties(W, PROPS)
    return layer.with_properties(E, {**PROPS, "tax_rate": 0.05})


def four_units() -> PolityState:
    """The two halves split again north-south: four units, two per polity."""
    layer = two_polities(
        (
            (50_000.0, 0.0),
            (50_000.0, 25_000.0),
            (51_000.0, 50_000.0),
            (50_000.0, 75_000.0),
            (50_000.0, SIDE),
        )
    )
    sw, nw = feature_id("unit", "sw"), feature_id("unit", "nw")
    se, ne = feature_id("unit", "se"), feature_id("unit", "ne")
    layer = layer.split_face(W, [(0.0, 50_000.0), (51_000.0, 50_000.0)], ids=(nw, sw))
    layer = layer.split_face(E, [(51_000.0, 50_000.0), (SIDE, 50_000.0)], ids=(ne, se))
    owner = {nw: W, sw: W, ne: E, se: E}
    return PolityState(layer, owner, owner, {W: PolityRecord(W, PROPS), E: PolityRecord(E, PROPS)})


def init(n: int = MESH.n_nodes) -> dict[str, Any]:
    return {
        "population": np.full(n, 100.0),
        "food": np.full(n, 10_000.0),
        "surplus": np.full(n, 5000.0),
    }


WAR = WarParams(wars=(War("w-e", 0.0, 10.0, (W, E), 0.02, 15_000.0),))


def test_border_system_with_faces_reproduces_the_p4_run_exactly() -> None:
    w = make_world(MESH, features={"polities": two_polities()})
    plain = run(w, [PolitySystem(), WarSystem(WAR)], init(), years=3.0)
    bordered = run(w, [BorderSystem(), PolitySystem(), WarSystem(WAR)], init(), years=3.0)
    assert plain.recorder.rows("polity") == bordered.recorder.rows("polity")
    assert np.array_equal(plain.state["war_pressure"].value, bordered.state["war_pressure"].value)
    assert isinstance(bordered.state[POLITY_STATE].value, PolityState)
    rows = bordered.recorder.rows("borders")
    assert {(r["t"], r["unit"], r["owner"]) for r in rows} == {
        (t, str(f), str(f)) for t in (0.0, 1.0, 2.0) for f in (E, W)
    }


def test_a_scheduled_transfer_moves_population_between_polities() -> None:
    state = four_units()
    ne = feature_id("unit", "ne")
    change = BorderChange(1.5, (Transfer((ne,), W, "conquest"),), SRC, "treaty", name="peace")
    w = make_world(MESH, features={"polities": two_polities()})
    sim = run(
        w,
        [BorderSystem(BorderParams(changes=(change,))), PolitySystem()],
        {**init(), POLITY_STATE: state},
        years=4.0,
    )
    pop = {(r["t"], r["polity"]): r["population"] for r in sim.recorder.rows("polity")}
    total = pop[(0.0, str(W))] + pop[(0.0, str(E))]
    shares = UnitShares.of(state.units, MESH)
    per_unit = dict(zip(state.units.ids, shares.shares @ init()["population"], strict=True))
    se = feature_id("unit", "se")
    assert pop[(1.0, str(E))] == pytest.approx(per_unit[ne] + per_unit[se], rel=1e-12)
    assert pop[(2.0, str(E))] == pytest.approx(per_unit[se], rel=1e-12)
    assert pop[(2.0, str(W))] + pop[(2.0, str(E))] == pytest.approx(total, rel=1e-12)
    owners = {(r["t"], r["unit"]): r["owner"] for r in sim.recorder.rows("borders")}
    assert owners[(1.0, str(ne))] == str(E)
    assert owners[(2.0, str(ne))] == str(W)
    (ev,) = [e for e in sim.log.events if e.kind == "border_change"]
    assert ev.t == 2.0
    assert "peace" in ev.summary
    assert ev.causes[0].provenance == (Provenance.of(SRC),)
    var = sim.state[POLITY_STATE]
    assert isinstance(var.provenance, Provenance)
    assert SRC in var.provenance.chain  # then the writer, the border system
    hist = next(s for s in sim.systems if isinstance(s, BorderSystem)).history
    assert hist is not None
    assert hist.at(1.0).owner[ne] == E
    assert hist.latest.owner[ne] == W


def test_occupation_moves_control_not_ownership() -> None:
    state = four_units()
    ne = feature_id("unit", "ne")
    change = BorderChange(0.5, (Occupy((ne,), W),), SRC, "war")
    w = make_world(MESH, features={"polities": two_polities()})
    sim = run(
        w,
        [BorderSystem(BorderParams(changes=(change,))), PolitySystem()],
        {**init(), POLITY_STATE: state},
        years=2.0,
    )
    last = sim.state[POLITY_STATE].value
    assert last.owner[ne] == E
    assert last.controller[ne] == W
    assert last.occupied_since == {ne: 0.5}
    rows = [r for r in sim.recorder.rows("borders") if r["t"] == 1.0 and r["unit"] == str(ne)]
    assert rows[0]["owner"] == str(E)
    assert rows[0]["controller"] == str(W)


class Probe(System):
    """Records the membership and the routing graph it sees."""

    name = "probe"
    inputs = ()
    optional = (POLITY_STATE,)
    outputs = ()
    after = ("borders",)
    step = 1.0

    def __init__(self) -> None:
        self.seen: list[Any] = []
        self.graphs: list[RoutingGraph] = []

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        self.seen.append(membership(ctx))
        self.graphs.append(ctx.graph)
        return {}


def drift_change(state: PolityState, t: float) -> tuple[BorderChange, PartitionLayer]:
    (edge,) = (
        e for e in state.units.shared_edges(feature_id("unit", "nw"), feature_id("unit", "ne"))
    )
    n = len(state.units.edges[edge].curve.control_points)
    moved = displaced(state.units, edge, np.full(n - 2, 3000.0), IdentityChart())
    xy = moved.edges[edge].curve.control_points[1:-1]
    return BorderChange(t, (MovePoints(edge, tuple(range(1, n - 1)), xy),), SRC, "drift"), moved


def road() -> NetworkLayer:
    a, b = feature_id("road", "a"), feature_id("road", "b")
    return NetworkLayer(
        {a: (10_000.0, 10_000.0), b: (90_000.0, 90_000.0)},
        {
            feature_id("road", "ab"): NetworkEdge(
                Polyline([(10_000.0, 10_000.0), (90_000.0, 90_000.0)]), a, b
            )
        },
        tol=1.0,
        properties={feature_id("road", "ab"): {"cost_factor": 0.2}},
    )


class Reader(Effect):
    """An effect that does not declare what it reads (``feature_inputs = None``)."""

    name = "reader"

    def __init__(self) -> None:
        self.calls = 0

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        self.calls += 1
        return graph


@pytest.mark.parametrize("undeclared", [False, True])
def test_geometry_changes_invalidate_memberships_but_not_the_graph(undeclared: bool) -> None:
    state = four_units()
    change, moved = drift_change(state, 1.5)
    effects: list[Effect] = [RoadEffect()]
    if undeclared:
        effects.append(Reader())
    w = make_world(MESH, features={"polities": two_polities(), "roads": road()}, effects=effects)
    probe = Probe()
    sim = run(
        w,
        [BorderSystem(BorderParams(changes=(change,))), probe],
        {**init(), POLITY_STATE: state},
        years=4.0,
    )
    m0, m1, m2, m3 = probe.seen
    assert m0 is m1  # cached on the state: no border change, no new membership
    assert m2 is not m1
    assert m2 is m3
    assert m2.state.units.geometry(feature_id("unit", "nw")).equals(
        moved.geometry(feature_id("unit", "nw"))
    )
    # the new units' shares were derived incrementally from the old ones
    shares = unit_shares(m2.state.units, MESH)
    assert shares.increments == 1
    assert m2.units is shares
    versions = sim.recorder.rows("border_versions")
    assert {(r["t"], r["version"]) for r in versions} == {(0.0, 0), (2.0, 1)}
    later = {r["unit"] for r in versions if r["t"] == 2.0}
    assert later == {"unit:nw", "unit:ne"}  # only the two units on the moved edge
    for r in versions:
        if r["t"] == 2.0:
            geom = shapely.from_wkb(r["wkb"])
            assert geom.equals(moved.geometry(feature_id(*r["unit"].split(":"))))
    assert sim.recorder.table("border_versions").num_rows == 6
    whys = [why for _, why in sim.graph_builds]
    if undeclared:  # an effect that may read the borders: re-applied, graph rebuilt
        assert whys == ["start", "polities"]
        assert probe.graphs[2] is not probe.graphs[1]
    else:  # roads only: the graph survives the border change
        assert whys == ["start"]
        assert all(g is probe.graphs[0] for g in probe.graphs)


def test_ownership_changes_keep_the_unit_shares() -> None:
    state = four_units()
    change = BorderChange(1.5, (Transfer((feature_id("unit", "ne"),), W),), SRC, "treaty")
    w = make_world(MESH, features={"polities": two_polities()})
    probe = Probe()
    run(
        w,
        [BorderSystem(BorderParams(changes=(change,))), probe],
        {**init(), POLITY_STATE: state},
        years=3.0,
    )
    m1, m2 = probe.seen[1], probe.seen[2]
    assert m1 is not m2
    assert m1.units is m2.units


def test_a_bad_change_names_itself() -> None:
    state = four_units()
    bad = BorderChange(0.5, (Transfer((feature_id("unit", "nope"),), W),), SRC, "x", name="oops")
    w = make_world(MESH, features={"polities": two_polities()})
    with pytest.raises(KeyError, match="oops"):
        run(w, [BorderSystem(BorderParams(changes=(bad,)))], {POLITY_STATE: state}, years=2.0)


class Drawer(System):
    """Draws from keyed substreams and records the first number."""

    name = "drawer"
    inputs = ()
    outputs = ()
    step = 1.0

    def __init__(self, keys: tuple[str, ...], noise: bool = False) -> None:
        self.keys = keys
        self.noise = noise

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        if self.noise:
            ctx.substream("noise", ctx.t).random(1000)
        for k in self.keys:
            ctx.record("draws", key=k, x=float(ctx.substream(k, ctx.t).random()))
        return {}


def test_substreams_are_keyed_and_independent() -> None:
    w = make_world(MESH)

    def draws(keys: tuple[str, ...], noise: bool = False, seed: int = 0) -> dict[Any, float]:
        sim = Simulation(w, [Drawer(keys, noise)], t0=0.0, t1=2.0, seed=seed).run()
        return {(r["t"], r["key"]): r["x"] for r in sim.recorder.rows("draws")}

    base = draws(("war:a", "war:b"))
    assert draws(("war:a", "war:b")) == base
    more = draws(("war:a", "war:new", "war:b"), noise=True)  # other events drawn first
    assert {k: more[k] for k in base} == base
    assert base[(0.0, "war:a")] != base[(0.0, "war:b")]
    assert base[(0.0, "war:a")] != base[(1.0, "war:a")]
    assert draws(("war:a",), seed=1)[(0.0, "war:a")] != base[(0.0, "war:a")]


class Bordered(Scenario):
    """A scenario giving its initial borders through the ``polities`` hook."""

    def systems(self, p: Params) -> Sequence[System | str]:
        return (BorderSystem(), Probe())

    def polities(self, units: FeatureLayer | None, p: Params) -> PolityState | None:
        assert units is not None
        return four_units()


def test_the_scenario_hook_sets_the_initial_borders() -> None:
    sim = simulation(
        Bordered(),
        mesh=MESH,
        layers=make_world(MESH).layers,
        features={"polities": two_polities()},
        seed=0,
        t0=0.0,
        t1=1.0,
    ).run()
    var = sim.state[POLITY_STATE]
    assert len(var.value.units.ids) == 4
    assert isinstance(var.provenance, Provenance)
    assert var.provenance.origin.kind is SourceKind.OVERRIDE


def test_border_tables_are_written(tmp_path: Path) -> None:
    w = make_world(MESH, features={"polities": two_polities()})
    sim = run(w, [BorderSystem()], {}, years=2.0)
    sim.write(tmp_path)
    versions = pq.read_table(tmp_path / "border_versions.parquet")
    assert versions.num_rows == 2
    assert versions.schema.field("wkb").type == pa.binary()
    assert pq.read_table(tmp_path / "borders.parquet").num_rows == 4


# ----------------------------------------------------------------------------- review fixes


def test_changes_before_the_start_are_rejected_by_name() -> None:
    early = BorderChange(-1.0, (Release((feature_id("unit", "ne"),)),), SRC, "x", name="early")
    w = make_world(MESH, features={"polities": two_polities()})
    with pytest.raises(ValueError, match=r"'early'.*before the run's start"):
        run(w, [BorderSystem(BorderParams(changes=(early,)))], {POLITY_STATE: four_units()})


class Handing(BorderSystem):
    """Hands in fixed changes at given steps (a model's changes)."""

    def __init__(self, plan: Mapping[float, tuple[BorderChange, ...]]) -> None:
        super().__init__()
        self.plan = plan

    def changes_due(self, ctx: SystemContext, state: PolityState) -> list[BorderChange]:
        return [*super().changes_due(ctx, state), *self.plan.get(ctx.t, ())]


def test_changes_of_a_step_apply_in_time_order_and_the_history_records_the_step() -> None:
    ne = feature_id("unit", "ne")
    occupy = BorderChange(1.2, (Occupy((ne,), W),), SRC, "war", name="raid")
    cede = BorderChange(1.7, (Transfer((ne,), W),), SRC, "treaty", name="peace")
    w = make_world(MESH, features={"polities": two_polities()})
    system = Handing({2.0: (cede, occupy)})  # handed in out of order
    run(w, [system], {POLITY_STATE: four_units()}, years=3.0)
    hist = system.history
    assert hist is not None
    assert hist.times == (0.0, 2.0, 2.0)  # applied at the step
    assert [c.name for c in hist.changes[1:] if c is not None] == ["raid", "peace"]
    assert hist.at(1.9).owner[ne] == E  # what the run used during year 1
    assert hist.latest.owner[ne] == W
    assert not hist.latest.occupied_since
    future = BorderChange(5.0, (Release((ne,)),), SRC, "x", name="soon")
    with pytest.raises(ValueError, match=r"'soon'.*due later"):
        run(w, [Handing({1.0: (future,)})], {POLITY_STATE: four_units()}, years=2.0)


def test_memory_stays_bounded_over_many_changes() -> None:
    """A change every year for 80 years: the history keeps checkpoints only, and the
    memberships and unit shares cached on superseded states and layers are freed."""
    state = four_units()
    nw, ne = feature_id("unit", "nw"), feature_id("unit", "ne")
    (edge,) = state.units.shared_edges(nw, ne)
    n = len(state.units.edges[edge].curve.control_points)
    base = state.units.edges[edge].curve.control_points[1:-1]
    changes = []
    for k in range(80):
        if k % 2:
            ops: tuple[Any, ...] = (Transfer((ne,), W if k % 4 == 1 else E),)
        else:
            shift = np.array([(500.0 if k % 4 == 0 else -500.0), 0.0])
            ops = (MovePoints(edge, tuple(range(1, n - 1)), base + shift),)
        changes.append(BorderChange(float(k) + 0.5, ops, SRC, "drift"))
    w = make_world(MESH, features={"polities": two_polities()})

    class Reader(System):
        name = "reader"
        inputs = ()
        optional = (POLITY_STATE,)
        outputs = ()
        after = ("borders",)
        step = 1.0

        def run(self, ctx: SystemContext) -> Mapping[str, Any]:
            m = membership(ctx)  # cached on the state
            assert m is not None
            m.totals(np.ones(ctx.mesh.n_nodes))
            return {}

    system = BorderSystem(BorderParams(changes=tuple(changes)))
    sim = run(w, [system, Reader()], {POLITY_STATE: state}, years=81.0)
    del changes, state
    gc.collect()

    def live(kind: type) -> int:
        return sum(1 for o in gc.get_objects() if type(o) is kind)

    assert system.history is not None
    assert len(system.history) == 81
    bound = 81 // CHECKPOINT_EVERY + 4
    assert live(PolityState) <= bound
    assert live(GroupedMembership) <= bound
    assert live(UnitShares) <= bound
    assert live(PartitionLayer) <= 2 * bound
    assert sim.state[POLITY_STATE].value.version == 80


def test_unowned_units_pay_no_tax_and_are_reported_apart() -> None:
    state = four_units()
    ne = feature_id("unit", "ne")
    owner = {**state.owner, ne: UNOWNED}
    lone = PolityState(state.units, owner, owner, state.polities)
    w = make_world(MESH, features={"polities": two_polities()})
    probe = Probe()
    sim = run(w, [BorderSystem(), PolitySystem(), probe], {**init(), POLITY_STATE: lone})
    assert {r["polity"] for r in sim.recorder.rows("polity")} == {str(W), str(E)}
    m = probe.seen[0]
    shares = unit_shares(lone.units, MESH)
    pop = init()["population"]
    total = sum(r["population"] for r in sim.recorder.rows("polity"))
    unowned = float(np.asarray(shares.shares[lone.units.ids.index(ne)] @ pop).reshape(-1)[0])
    assert total + unowned == pytest.approx(float(np.dot(shares.shares.sum(axis=0).A1, pop)))
    assert len(m.unowned_nodes()) > 0


def test_membership_of_another_layer_is_an_error() -> None:
    class Other(Probe):
        def run(self, ctx: SystemContext) -> Mapping[str, Any]:
            membership(ctx, "regions")
            return {}

    w = make_world(MESH, features={"polities": two_polities()})
    with pytest.raises(ValueError, match=r"'regions'.*replaces 'polities'"):
        run(w, [BorderSystem(), Other()], {POLITY_STATE: four_units()})


def test_a_war_stops_when_a_side_ends() -> None:
    state = four_units()
    sw, nw = feature_id("unit", "sw"), feature_id("unit", "nw")
    end = BorderChange(1.5, (Transfer((sw, nw), E), EndPolity(W)), SRC, "conquest", name="fall")
    w = make_world(MESH, features={"polities": two_polities()})
    sim = run(
        w,
        [BorderSystem(BorderParams(changes=(end,))), WarSystem(WAR)],
        {**init(), POLITY_STATE: state},
        years=4.0,
    )
    stops = [e for e in sim.log.events if e.kind == "war_stopped"]
    assert len(stops) == 1
    assert stops[0].t == 2.0
    assert not sim.state["war_pressure"].value.any()
