"""The routing graph through time: rebuilt when its inputs (the terrain cost, the river
flow) change by more than ``graph_change`` at the ``graph_quantile`` of the nodes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from eranshahr.core.time import Interval
from eranshahr.engine import LayerIntervention, Simulation
from eranshahr.engine.system import System, SystemContext
from eranshahr.features.base import Effect, EffectContext
from eranshahr.features.ids import feature_id
from eranshahr.features.river import HYDRAULICS, Boats, RiverEffect, RiverLayer
from eranshahr.layers import ConstantLayer, FunctionLayer, LayerSet, Override
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.cost import TerrainCost
from eranshahr.state.world import World

SIDE = 60_000.0
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 12, 12)
X = MESH.nodes[:, 0]
DRAFT = Boats().draft
NAVIGABLE = HYDRAULICS.a * (DRAFT / HYDRAULICS.c) ** ((HYDRAULICS.f + HYDRAULICS.m) / HYDRAULICS.f)
"""The width whose hydraulic-geometry depth is the boats' draft."""


class Walker(System):
    """Reads the routing graph every year and records what it saw."""

    name = "walker"
    inputs = ()
    outputs = ()
    step = 1.0

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        g = ctx.graph
        ctx.record(
            "graph",
            weight=float(g.weights.sum()),
            boats=len(g.arcs_labelled("rivers")) if "rivers" in g.labels else 0,
        )
        return {}


def precip(fn: Any) -> FunctionLayer:
    return FunctionLayer("precipitation", lambda t, p: np.full(len(p), float(fn(t))))


def simulate(world: World, years: float = 10.0, **kw: Any) -> Simulation:
    return Simulation(world, [Walker()], t0=0.0, t1=years, **kw).run()


def rows(sim: Simulation, key: str) -> list[float]:
    return [float(r[key]) for r in sim.recorder.rows("graph")]


def test_a_small_change_does_not_rebuild_a_large_one_does() -> None:
    """Precipitation drifting from 100 to 95 mm changes the arid cost by ~2%: no
    rebuild. A fall to 20 mm at year 5 (cost +23%) rebuilds the graph then, with an
    event naming the cost and the precipitation's provenance."""
    cost = TerrainCost()
    small = World(MESH, LayerSet.of(precip(lambda t: 100.0 - 0.5 * t)), cost=cost)
    sim = simulate(small)
    assert sim.graph_builds == [(0.0, "start")]
    assert len(set(rows(sim, "weight"))) == 1
    assert not sim.log.query(kind="routing_graph")

    big = World(MESH, LayerSet.of(precip(lambda t: 100.0 if t < 5 else 20.0)), cost=cost)
    sim = simulate(big)
    assert sim.graph_builds == [(0.0, "start"), (5.0, "movement_cost")]
    w = rows(sim, "weight")
    assert w[:5] == [w[0]] * 5
    assert w[5] == pytest.approx(w[0] * (1 + 0.5 * 130 / 150) / (1 + 0.5 * 50 / 150))
    (event,) = sim.log.query(kind="routing_graph")
    assert event.t == 5.0
    assert "movement_cost" in event.summary
    (cause,) = event.causes
    assert cause.value == pytest.approx((1 + 0.5 * 130 / 150) / (1 + 0.5 * 50 / 150) - 1)
    assert "precipitation" in cause.detail
    assert cause.provenance
    # a larger threshold keeps the old graph; None never rebuilds by time
    assert simulate(big, graph_change=0.5).graph_builds == [(0.0, "start")]
    assert simulate(big, graph_change=None).graph_builds == [(0.0, "start")]


def river_world(drought: bool) -> World:
    """A navigable river (depth 15% over the draft) across a dry plain; with
    ``drought``, precipitation and the river flow x0.7 in years [3, 6)."""
    ends = {feature_id("node", "s"): (30_500.0, SIDE), feature_id("node", "m"): (30_500.0, 0.0)}
    river = RiverLayer(ends, tol=1.0, widths={}).add_edge(
        feature_id("river", "r"),
        feature_id("node", "s"),
        feature_id("node", "m"),
        width=NAVIGABLE * 1.2,
    )
    layers = LayerSet.of(
        ConstantLayer("precipitation", 100.0), ConstantLayer("irrigation_supply", 1.0)
    )
    if drought:
        when = Interval(3.0, 6.0)
        for name in ("precipitation", "irrigation_supply"):
            layers = layers.override(name, Override.scale("drought", 0.7, when=when))
    return World(
        MESH, layers, features={"rivers": river}, effects=(RiverEffect(),), cost=TerrainCost()
    )


def test_a_drought_changes_costs_and_navigability_from_its_time() -> None:
    """The flow x0.7 scales the depth by 0.7^0.78 = 0.76: the river falls below the
    boats' draft and the boat arcs vanish from year 3 to year 6; the precipitation x0.7
    raises the arid cost at the same rebuild. Without the drought nothing changes."""
    base = simulate(river_world(False))
    assert base.graph_builds == [(0.0, "start")]
    assert min(rows(base, "boats")) > 0
    dry = simulate(river_world(True))
    assert [t for t, _ in dry.graph_builds] == [0.0, 3.0, 6.0]
    assert "irrigation_supply" in dry.graph_builds[1][1]
    boats = rows(dry, "boats")
    assert boats[:3] == rows(base, "boats")[:3]
    assert boats[3:6] == [0.0] * 3
    assert boats[6:] == rows(base, "boats")[6:]
    w, w0 = rows(dry, "weight"), rows(base, "weight")
    assert w[:3] == w0[:3]
    assert w[3] != w0[3]
    assert len(dry.log.query(kind="routing_graph")) == 2


def test_a_lake_level_change_rebuilds() -> None:
    """A lake rising from year 4 floods a strip of the plain (its land fraction goes from
    1 to 0, the water 5 m deep): the cost there falls by more than half; rebuilt once."""

    def land(t: float, p: Any) -> Any:
        shore = 10_000.0 if t < 4 else 20_000.0
        return np.where(p[:, 0] < shore, 0.0, 1.0)

    layers = LayerSet.of(
        FunctionLayer("land_fraction", land),
        ConstantLayer("water_depth", 5.0),
        ConstantLayer("precipitation", 400.0),
    )
    sim = simulate(World(MESH, layers, cost=TerrainCost()))
    assert sim.graph_builds == [(0.0, "start"), (4.0, "movement_cost")]
    (event,) = sim.log.query(kind="routing_graph")
    assert "land_fraction" in event.causes[0].detail


def test_rebuilds_are_deterministic_and_interventions_still_rebuild_at_once() -> None:
    world = river_world(True)
    a, b = simulate(world), simulate(world)
    assert a.graph_builds == b.graph_builds
    assert rows(a, "weight") == rows(b, "weight")
    assert [e.summary for e in a.log.query(kind="routing_graph")] == [
        e.summary for e in b.log.query(kind="routing_graph")
    ]
    blockade = LayerIntervention(2.0, "precipitation", Override.scale("salt", 1.01))
    sim = simulate(river_world(False), interventions=[blockade])
    assert sim.graph_builds == [(0.0, "start"), (2.0, "world")]


class Dry(Effect):
    """An upstream effect: the river flow x0.7 in years [3, 6), before the rivers."""

    name = "dry"
    before = ("rivers",)

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        return {"irrigation_supply": [Override.scale("dry", 0.7, when=Interval(3.0, 6.0))]}


def test_the_watch_sees_the_routing_input_after_upstream_effects() -> None:
    """Review 2026-12-17: the watch read the world's layer, not the one the river's
    routing hook reads (with the overrides of the effects before it), so a drought made
    by an upstream effect never rebuilt the graph."""
    world = river_world(False)
    world = replace(world, effects=(Dry(), *world.effects))
    every = simulate(world, effects_every_step=True)
    watched = simulate(world)
    assert rows(watched, "boats") == rows(every, "boats")
    assert rows(watched, "boats")[3:6] == [0.0] * 3
    assert [t for t, _ in watched.graph_builds] == [0.0, 3.0, 6.0]
    (first, _) = watched.log.query(kind="routing_graph")
    assert any("dry" in str(p) for c in first.causes for p in c.provenance)
