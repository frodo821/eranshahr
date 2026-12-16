"""Historical mode (P6c): ``HistoricalBorders`` replaying a timeline (branch point,
suppressed changes, a run starting inside the timeline), border interventions, and the
``external_strength`` column of the polity table."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import shapely
from systems_support import make_world, run

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.data.borders import HistoricalPlan, TimelineRow, ownership_timeline
from eranshahr.engine import BorderIntervention
from eranshahr.features.ids import feature_id
from eranshahr.features.partition import PartitionLayer
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.state.borders import (
    POLITY_STATE,
    BorderChange,
    PolityRecord,
    PolityState,
    Suppression,
    Transfer,
    suppress_actor,
)
from eranshahr.systems import BorderSystem, HistoricalBorders, PolitySystem

SIDE = 100_000.0
H = SIDE / 2
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 20, 20)
W, E = feature_id("polity", "w"), feature_id("polity", "e")
SW, NW, SE, NE = (feature_id("unit", k) for k in ("sw", "nw", "se", "ne"))
SRC = Source(SourceKind.HISTORICAL, "test chronicle", "fol. 2")
PROPS = {
    "tax_rate": 0.1,
    "trade_tax_rate": 0.5,
    "mobilization": 0.01,
    "soldier_cost": 1000.0,
    "military_quality": 2.0,
}


def state(external: bool = False) -> PolityState:
    all_ = feature_id("unit", "all")
    w, e = feature_id("unit", "w"), feature_id("unit", "e")
    layer = PartitionLayer.from_mesh(MESH, all_, tol=1.0)
    layer = layer.split_face(all_, [(H, 0.0), (H, H), (H, SIDE)], ids=(w, e))
    layer = layer.split_face(w, [(0.0, H), (H, H)], ids=(NW, SW))
    layer = layer.split_face(e, [(H, H), (SIDE, H)], ids=(NE, SE))
    owner = {NW: W, SW: W, NE: E, SE: E}
    east = {**PROPS, "external_strength": 5000.0} if external else PROPS
    return PolityState(
        layer,
        owner,
        owner,
        {W: PolityRecord(W, PROPS), E: PolityRecord(E, east, external=external)},
    )


def init(borders: PolityState | None = None) -> dict[str, Any]:
    n = MESH.n_nodes
    out: dict[str, Any] = {
        "population": np.full(n, 100.0),
        "food": np.full(n, 10_000.0),
        "surplus": np.full(n, 5000.0),
    }
    if borders is not None:
        out[POLITY_STATE] = borders
    return out


CHANGES = (
    BorderChange(2.0, (Transfer((NE,), W, "conquest"),), SRC, "war", name="ne falls"),
    BorderChange(4.0, (Transfer((SE,), W, "conquest"),), SRC, "war", name="se falls"),
    BorderChange(6.0, (Transfer((NE, SE), E, "cession"),), SRC, "treaty", name="peace"),
)


def owners(sim: Any) -> dict[float, dict[str, str]]:
    out: dict[float, dict[str, str]] = {}
    for r in sim.recorder.rows("borders"):
        out.setdefault(r["t"], {})[r["unit"]] = r["owner"]
    return out


def go(system: BorderSystem, years: float = 8.0, t0: float = 0.0, **kw: Any) -> Any:
    w = make_world(MESH)
    return run(w, [system, PolitySystem()], init(state()), years=years, t0=t0, **kw)


def test_historical_borders_replay_the_changes_at_their_times() -> None:
    sim = go(HistoricalBorders(CHANGES))
    o = owners(sim)
    assert o[1.0][str(NE)] == str(E)
    assert o[2.0][str(NE)] == str(W)
    assert o[4.0][str(SE)] == str(W)
    assert o[6.0] == {str(NW): str(W), str(SW): str(W), str(NE): str(E), str(SE): str(E)}
    names = [e.summary for e in sim.log.events if e.kind == "border_change"]
    assert len(names) == 3


def test_until_is_a_branch_point_and_suppress_a_counterfactual() -> None:
    o = owners(go(HistoricalBorders(CHANGES, until=4.0)))
    assert o[7.0][str(NE)] == str(W)  # the war's first change only; no peace
    assert o[7.0][str(SE)] == str(E)
    hb = HistoricalBorders(CHANGES).suppressed("se falls")
    assert hb.params.suppress == ("se falls",)
    o = owners(go(hb))
    assert o[5.0][str(SE)] == str(E)
    assert o[7.0][str(NE)] == str(E)
    with pytest.raises(ValueError, match="no border change named"):
        HistoricalBorders(CHANGES).suppressed("nothing")


def test_a_run_inside_the_timeline_catches_up() -> None:
    sim = go(HistoricalBorders(CHANGES), years=3.0, t0=5.0)
    o = owners(sim)
    assert o[5.0][str(NE)] == str(W)
    assert o[5.0][str(SE)] == str(W)
    assert o[6.0][str(SE)] == str(E)
    var = sim.state[POLITY_STATE]
    assert "2 changes before 5 applied" in str(var.provenance)
    # the plain border system refuses changes before the run's start
    with pytest.raises(ValueError, match="before the run's start"):
        go(BorderSystem(HistoricalBorders(CHANGES).params), years=1.0, t0=5.0)


def test_a_border_intervention_changes_and_suppresses() -> None:
    iv = BorderIntervention(
        3.0,
        "hold the south-east",
        BorderChange(0.0, (Transfer((SE,), E, "cession"),), SRC, "treaty"),
        suppress=("se falls",),
        detail="counterfactual",
    )
    assert iv.change is not None
    assert iv.change.t == 3.0
    assert iv.change.source.kind is SourceKind.INTERVENTION
    sim = go(HistoricalBorders(CHANGES), interventions=[iv])
    o = owners(sim)
    assert o[5.0][str(SE)] == str(E)
    assert o[5.0][str(NE)] == str(W)
    kinds = [e.kind for e in sim.log.events]
    assert "intervention" in kinds
    (logged,) = [e for e in sim.log.events if e.kind == "intervention"]
    assert "suppresses se falls" in logged.summary
    faces = make_world(MESH, features={"polities": state().units})
    with pytest.raises(ValueError, match="no border system"):
        run(faces, [PolitySystem()], init(), years=4.0, interventions=[iv])
    with pytest.raises(ValueError, match="changes and suppresses nothing"):
        BorderIntervention(1.0, "empty")


def test_external_strength_is_recorded_only_with_external_polities() -> None:
    w = make_world(MESH)
    plain = run(w, [BorderSystem(), PolitySystem()], init(state()), years=2.0)
    assert "external_strength" not in plain.recorder.rows("polity")[0]
    ext = run(w, [BorderSystem(), PolitySystem()], init(state(True)), years=2.0)
    rows = {(r["t"], r["polity"]): r for r in ext.recorder.rows("polity")}
    assert rows[(1.0, str(E))]["external_strength"] == 5000.0
    assert rows[(1.0, str(W))]["external_strength"] == 0.0
    # the soldiers of the study area are unchanged by the assumption
    base = {(r["t"], r["polity"]): r for r in plain.recorder.rows("polity")}
    assert rows[(1.0, str(E))]["military_strength"] == base[(1.0, str(E))]["military_strength"]


def quadrant_plan() -> HistoricalPlan:
    """W holds the west; E the east until 4, then W takes the north-east, and a new
    polity N the south-east from 6."""
    n = feature_id("polity", "n")
    west, east = shapely.box(0, 0, H, SIDE), shapely.box(H, 0, SIDE, SIDE)
    rows = (
        TimelineRow(W, 0, 9, west),
        TimelineRow(E, 0, 3, east),
        TimelineRow(W, 4, 9, shapely.box(H, H, SIDE, SIDE)),
        TimelineRow(E, 4, 5, shapely.box(H, 0, SIDE, H)),
        TimelineRow(n, 6, 9, shapely.box(H, 0, SIDE, H)),
    )
    units = state().units
    raw = ownership_timeline(units, MESH, rows, period=(0, 10))
    return HistoricalPlan(raw, (), units, MESH, records={W: PolityRecord(W, PROPS)})


def go_plan(system: HistoricalBorders, plan: HistoricalPlan, **kw: Any) -> Any:
    w = make_world(MESH)
    return run(w, [system, PolitySystem()], init(plan.initial()), years=9.0, **kw)


def test_a_plan_suppresses_on_the_timeline() -> None:
    plan = quadrant_plan()
    n = feature_id("polity", "n")
    for sup in sorted(plan.names()):
        o = owners(go_plan(HistoricalBorders(plan=plan, suppress=[sup]), plan))
        tl = plan.timeline([sup])
        assert o[8.0] == {str(u): str(p) for u, p in tl.owner_at(8.0).items()}
    sim = go_plan(HistoricalBorders(plan=plan, suppress=[suppress_actor(n)]), plan)
    last = sim.state[POLITY_STATE].value
    assert last.owner[SE] == E
    assert n not in last.polities
    with pytest.raises(ValueError, match="no border change named"):
        HistoricalBorders(plan=plan, suppress=["nothing"])
    with pytest.raises(ValueError, match="no border change named"):
        HistoricalBorders(CHANGES, suppress=["nothing"])
    with pytest.raises(ValueError, match="need a plan"):
        HistoricalBorders(CHANGES, suppress=[suppress_actor(n)])


def test_an_intervention_replans_from_its_time() -> None:
    plan = quadrant_plan()
    n = feature_id("polity", "n")
    iv = BorderIntervention(5.0, "no new polity", suppress=(suppress_actor(n),))
    sim = go_plan(HistoricalBorders(plan=plan), plan, interventions=[iv])
    o = owners(sim)
    assert o[4.0][str(NE)] == str(W)  # before the intervention: history
    assert o[8.0][str(SE)] == str(E)
    expected = plan.timeline([Suppression(actor=n, start=5.0)])
    assert o[8.0] == {str(u): str(p) for u, p in expected.owner_at(8.0).items()}
    bad = BorderIntervention(5.0, "typo", suppress=("cliopatria 99",))
    with pytest.raises(ValueError, match="no border change named"):
        go_plan(HistoricalBorders(plan=plan), plan, interventions=[bad])
    with pytest.raises(ValueError, match="no border change named"):
        go(HistoricalBorders(CHANGES), interventions=[bad])


def test_a_border_intervention_at_the_start_is_kept() -> None:
    # an intervention at the run's first instant counts as one a year later would
    # (border interventions reach the system after it initialises; review 2026-12-17)
    def at(t: float, t0: float = 0.0) -> dict[str, str]:
        iv = BorderIntervention(t, "switch", CHANGES[1], suppress=("ne falls",))
        sim = go(HistoricalBorders(CHANGES[:1]), years=4.0, t0=t0, interventions=[iv])
        assert sim.applied_at == [t]
        return owners(sim)[t0 + 3.0]

    first = at(0.0)
    assert first == at(1.0)
    assert (first[str(NE)], first[str(SE)]) == (str(E), str(W))
    # a run starting inside the timeline: the catch-up first, then the intervention
    late = go(
        HistoricalBorders(CHANGES),
        years=3.0,
        t0=5.0,
        interventions=[BorderIntervention(5.0, "no peace", suppress=("peace",))],
    )
    assert owners(late)[7.0][str(SE)] == str(W)
    # with a plan, an intervention at the start replans from the start
    plan = quadrant_plan()
    n = feature_id("polity", "n")
    iv = BorderIntervention(0.0, "no new polity", suppress=(suppress_actor(n),))
    o = owners(go_plan(HistoricalBorders(plan=plan), plan, interventions=[iv]))
    assert o[8.0][str(SE)] == str(E)


def test_border_interventions_at_one_time_apply_in_the_order_given() -> None:
    to_w = BorderChange(0.0, (Transfer((SE,), W, "conquest"),), SRC, "war")
    to_e = BorderChange(0.0, (Transfer((SE,), E, "cession"),), SRC, "treaty")
    for t in (0.0, 2.0):
        ivs = [BorderIntervention(t, "to w", to_w), BorderIntervention(t, "to e", to_e)]
        a = owners(go(HistoricalBorders(()), years=3.0, interventions=ivs))
        b = owners(go(HistoricalBorders(()), years=3.0, interventions=ivs[::-1]))
        assert (a[2.0][str(SE)], b[2.0][str(SE)]) == (str(E), str(W))
