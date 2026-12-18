"""The border model (P6d, ``docs/p6-borders.md`` §4, §6.4-6.6, §9): campaigns and the
contest function, fortresses, the peace rules and outcomes, external polities, keyed
draws, frontier drift (off by default), occupation efficiency, trade friction and the
flight on cession."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import shapely
from systems_support import make_world, run

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.data.cities import CityPosition, CitySpec, city_layer
from eranshahr.engine import BorderIntervention
from eranshahr.features.ids import feature_id, parse_id
from eranshahr.features.partition import PartitionLayer
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.routing import RoutingGraph
from eranshahr.state.borders import (
    POLITY_STATE,
    BorderChange,
    MergeUnits,
    Occupy,
    PolityRecord,
    PolityState,
    Relation,
    Transfer,
)
from eranshahr.state.polity import War
from eranshahr.systems import (
    BorderModel,
    BorderModelParams,
    BorderSystem,
    HistoricalBorders,
    Migration,
    MigrationParams,
    PolityParams,
    PolitySystem,
    TradeParams,
    TradeSystem,
    WarParams,
    WarSystem,
)
from eranshahr.systems.border_model import (
    capture_probability,
    client_index,
    supply_costs,
    supply_costs_from,
)
from eranshahr.systems.common import unit_shares


def NoArmies(**kw: Any) -> BorderModelParams:  # noqa: N802
    """The P6d.2 model without field armies (the per-unit contests), for (1)-(3)."""
    return BorderModelParams(**{"armies": False, **kw})


def P6d(**kw: Any) -> BorderModelParams:  # noqa: N802
    """The P6d model's parameters (without the P6d.2 mechanisms, §13), for its rules."""
    off = {
        "exhaustion": False,
        "bargaining": False,
        "cohesion": False,
        "armies": False,
        "renewal": False,
    }
    return BorderModelParams(**{**off, **kw})


SIDE = 100_000.0
H = SIDE / 2
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 20, 20)
W, E, R = (feature_id("polity", k) for k in ("w", "e", "r"))
SW, NW, SE, NE = (feature_id("unit", k) for k in ("sw", "nw", "se", "ne"))
PROPS = {
    "tax_rate": 0.1,
    "trade_tax_rate": 0.0,
    "mobilization": 0.01,
    "soldier_cost": 1000.0,
    "military_quality": 1.0,
}


def layer() -> PartitionLayer:
    """Four units; the west-east frontier has interior control points (for the drift)."""
    all_ = feature_id("unit", "all")
    w, e = feature_id("unit", "w"), feature_id("unit", "e")
    out = PartitionLayer.from_mesh(MESH, all_, tol=1.0)
    line = [(H, 0.0), (H, H / 2), (H, H), (H, 1.5 * H), (H, SIDE)]
    out = out.split_face(all_, line, ids=(w, e))
    out = out.split_face(w, [(0.0, H), (H, H)], ids=(NW, SW))
    return out.split_face(e, [(H, H), (SIDE, H)], ids=(NE, SE))


def state(west: float = 0.0, east: float = 0.0, owner: dict[Any, Any] | None = None) -> PolityState:
    """``west``/``east``: external strengths (the polities are external when > 0)."""
    own = owner or {NW: W, SW: W, NE: E, SE: E}
    recs = {}
    for pid, e in ((W, west), (E, east)):
        props = {**PROPS, "external_strength": e} if e > 0 else PROPS
        recs[pid] = PolityRecord(pid, props, external=e > 0)
    return PolityState(layer(), own, own, recs)


def init(borders: PolityState) -> dict[str, Any]:
    n = MESH.n_nodes
    return {
        "population": np.full(n, 100.0),
        "food": np.full(n, 10_000.0),
        "surplus": np.full(n, 5000.0),
        POLITY_STATE: borders,
    }


def go(systems: list[Any], borders: PolityState, years: float = 8.0, **kw: Any) -> Any:
    world = make_world(MESH, features=kw.pop("features", None))
    return run(world, systems, init(borders), years=years, **kw)


def owners(sim: Any) -> dict[float, dict[str, tuple[str, str]]]:
    out: dict[float, dict[str, tuple[str, str]]] = {}
    for r in sim.recorder.rows("borders"):
        out.setdefault(r["t"], {})[r["unit"]] = (r["owner"], r["controller"])
    return out


def events(sim: Any, kind: str) -> list[Any]:
    return [e for e in sim.log.events if e.kind == kind]


def cities(*specs: tuple[str, tuple[float, float], float]) -> Any:
    class _Identity:
        def forward(self, xy: Any) -> Any:
            return np.asarray(xy, dtype=np.float64).reshape(-1, 2)

    located = [
        CityPosition(CitySpec(k, k, None, population=p, lonlat=xy), xy, "test")
        for k, xy, p in specs
    ]
    return city_layer(located, _Identity())  # type: ignore[arg-type]


# -- the contest and the supply costs ------------------------------------------------


def test_capture_probability_is_tullock_and_monotone() -> None:
    assert capture_probability(3.0, 1.0) == pytest.approx(0.75)
    assert capture_probability(1.0, 1.0, gamma=2.0) == pytest.approx(0.5)
    assert capture_probability(3.0, 1.0, gamma=2.0) == pytest.approx(0.9)
    assert capture_probability(0.0, 0.0) == 0.0
    assert capture_probability(1.0, 0.0) == 1.0
    xs = [capture_probability(a, 1.0) for a in (0.5, 1.0, 2.0, 4.0)]
    assert xs == sorted(xs)
    ys = [capture_probability(1.0, d) for d in (0.5, 1.0, 2.0, 4.0)]
    assert ys == sorted(ys, reverse=True)
    # a fortress: at most 1 / T_siege a year, and the defender counts double (δ_f = 1)
    f = capture_probability(1e9, 1.0, fortified=True, siege_years=3.0)
    assert f == pytest.approx(1 / 3)
    assert capture_probability(1.0, 1.0, fortified=True, siege_years=3.0) == pytest.approx(
        (1 / 3) * (1 / 3)
    )


def test_supply_costs_grow_with_distance_and_crossing_cost() -> None:
    graph = RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))
    west, near, far = graph.nearest_nodes([(10_000.0, H), (60_000.0, H), (95_000.0, H)])
    c = supply_costs(graph, [int(west)])
    assert c[west] == 0.0
    assert 0 < c[near] < c[far]
    # a costly crossing of x = H (a river without a ford) raises the cost beyond it only
    crossing = graph.arcs_crossing(np.array([(H, 0.0), (H, SIDE)]))
    w = graph.weights.copy()
    w[crossing] *= 10.0
    c2 = supply_costs(graph.with_weights(w), [int(west)])
    assert c2[near] > c[near]
    assert c2[far] > c[far]
    assert c2[west] == 0.0
    # offsets: a garrison city starts dearer than the capital
    c3 = supply_costs(graph, [int(west), int(far)], [0.0, 1e9])
    assert c3[far] == pytest.approx(min(c[far], 1e9))
    assert np.all(np.isinf(supply_costs(graph, [])))


# -- campaigns, treaties, outcomes ---------------------------------------------------


def test_a_far_stronger_side_occupies_and_keeps_its_gains() -> None:
    war = War("w-e", 1.0, 6.0, (W, E))
    sim = go([BorderModel(P6d(wars=(war,))), PolitySystem()], state(east=5000.0))
    o = owners(sim)
    assert o[1.0][str(NW)] == (str(W), str(E))  # occupied, owner unchanged
    assert o[7.0][str(NW)] == (str(E), str(E))  # ceded at the peace (held 5 years)
    occ = events(sim, "occupation")
    assert {e.region for e in occ} == {str(NW), str(SW)}
    names = {c.name for c in occ[0].causes}
    assert {"pi", "draw", "D_u", "S_attacker(x_u)", "S_defender(x_u)", "war w-e"} <= names
    (treaty,) = events(sim, "treaty")
    assert treaty.t == 6.0
    assert set(treaty.caused_by) == {e.id for e in occ}
    (ended,) = events(sim, "polity_ended")
    assert ended.region == str(W)
    assert ended.caused_by == (treaty.id,)
    changes = [c for c in sim.systems[0].history.changes if c and c.operation == "treaty"]
    assert changes[0].source.kind is SourceKind.MODEL


def test_hold_years_decide_cession_or_return() -> None:
    def final(end: float, hold: float) -> tuple[str, str]:
        war = War("w-e", 1.0, end, (W, E))
        p = P6d(wars=(war,), hold_years=hold)
        sim = go([BorderModel(p)], state(east=5000.0), years=end + 1)
        return owners(sim)[end][str(NW)]

    assert final(3.0, 2.0) == (str(E), str(E))  # held 2 years: ceded
    assert final(2.0, 2.0) == (str(W), str(W))  # held 1 year: given back
    assert final(3.0, 5.0) == (str(W), str(W))


def test_historical_outcome_overrides_the_hold_rule() -> None:
    war = War("w-e", 1.0, 6.0, (W, E), outcome="a")  # the west wins, on paper
    sim = go([BorderModel(P6d(wars=(war,), outcomes=True))], state(east=5000.0))
    assert owners(sim)[7.0][str(NW)] == (str(W), str(W))  # the east gives all back
    (treaty,) = events(sim, "treaty")
    assert "historical outcome 'a'" in treaty.summary
    assert treaty.causes[0].sources[0].kind is SourceKind.HISTORICAL
    # without ``outcomes`` the field is ignored
    sim = go([BorderModel(P6d(wars=(war,)))], state(east=5000.0))
    assert owners(sim)[7.0][str(NW)] == (str(E), str(E))


def test_a_side_takes_back_its_own_units() -> None:
    war = War("w-e", 1.0, 4.0, (W, E))
    start = state(west=5000.0)
    occupied = BorderChange(0.0, (Occupy((NW,), E),), Source(SourceKind.OVERRIDE, "t"), "x")
    from eranshahr.state.borders import apply_change

    s0 = apply_change(start, occupied)
    sim = go([BorderModel(P6d(wars=(war,)))], s0, years=2.0)
    assert owners(sim)[1.0][str(NW)] == (str(W), str(W))
    assert any("retakes" in e.summary for e in events(sim, "occupation"))


def test_fortresses_hold_about_siege_years() -> None:
    forts = cities(
        ("ne_fort", (75_000.0, 75_000.0), 1000.0), ("se_fort", (75_000.0, 25_000.0), 1000.0)
    )
    war = War("w-e", 0.0, 40.0, (W, E))
    p = P6d(wars=(war,), fortresses=(feature_id("city", "ne_fort"),))
    falls_ne, falls_se = [], []
    for seed in range(60):
        sim = go(
            [BorderModel(p)],
            state(west=1e9, east=1.0),
            years=12.0,
            seed=seed,
            features={"cities": forts},
        )
        first = {e.region: e.t for e in reversed(events(sim, "occupation"))}
        falls_ne.append(first.get(str(NE), 12.0) + 1)  # years of siege, the first counted
        falls_se.append(first.get(str(SE), 12.0) + 1)
    assert np.mean(falls_se) == pytest.approx(1.0, abs=0.05)  # open country falls at once
    assert 2.3 < np.mean(falls_ne) < 3.7  # the fortress: on average T_siege = 3 years


def test_external_polity_enters_through_its_entry_units() -> None:
    war = War("r-e", 2.0, 5.0, (R, E))
    rec = PolityRecord(R, {**PROPS, "external_strength": 1e6}, external=True)
    p = P6d(wars=(war,), external=(rec,), entries=((R, (NE,)),))
    sim = go([BorderModel(p)], state(), years=6.0)
    (found,) = events(sim, "polity_founded")
    assert found.t == 2.0
    assert found.region == str(R)
    o = owners(sim)
    assert o[2.0][str(NE)][1] == str(R)
    assert o[5.0][str(NE)] == (str(R), str(R))  # held 3 years: ceded
    assert str(R) not in {v[0] for v in o[1.0].values()}


def test_draws_are_keyed_by_event_and_reproducible() -> None:
    p1 = P6d(wars=(War("w-e", 1.0, 6.0, (W, E)),))
    p2 = P6d(wars=(War("other", 1.0, 6.0, (W, R)), War("w-e", 1.0, 6.0, (W, E))))
    rec = PolityRecord(R, {**PROPS, "external_strength": 1.0}, external=True)
    p2 = P6d(wars=p2.wars, external=(rec,), entries=((R, (SE,)),))
    base = state(west=10.0, east=10.0)

    def draws(p: BorderModelParams, seed: int) -> dict[tuple[float, str], float]:
        sim = go([BorderModel(p)], base, years=6.0, seed=seed)
        out = {}
        for e in events(sim, "occupation"):
            if "w-e" in e.summary:
                out[(e.t, e.region)] = next(c.value for c in e.causes if c.name == "draw")
        return out

    a, b = draws(p1, 3), draws(p1, 3)
    assert a == b
    assert a
    c = draws(p2, 3)
    common = set(a) & set(c)
    assert common
    assert all(a[k] == c[k] for k in common)
    assert draws(p1, 4) != a


def test_no_wars_or_before_start_the_model_changes_nothing() -> None:
    plain = go([BorderSystem(), PolitySystem()], state(east=5000.0))
    model = go([BorderModel(), PolitySystem()], state(east=5000.0))
    assert plain.recorder.rows("borders") == model.recorder.rows("borders")
    assert plain.recorder.rows("polity") == model.recorder.rows("polity")
    war = War("w-e", 1.0, 6.0, (W, E))
    late = go([BorderModel(P6d(wars=(war,), start=20.0))], state(east=5000.0))
    assert not events(late, "occupation")


def test_branch_point_hands_over_from_history_to_the_model() -> None:
    src = Source(SourceKind.HISTORICAL, "chronicle")
    hist = (
        BorderChange(1.0, (Transfer((SW,), E, "conquest"),), src, "war", name="sw falls"),
        BorderChange(5.0, (Transfer((SW,), W, "cession"),), src, "treaty", name="sw back"),
    )
    war = War("w-e", 3.0, 7.0, (W, E))
    model = BorderModel(P6d(wars=(war,)), hist, until=3.0)
    sim = go([model], state(east=5000.0), years=8.0)
    o = owners(sim)
    assert o[1.0][str(SW)] == (str(E), str(E))  # history before the branch
    assert o[5.0][str(SW)] == (str(E), str(E))  # "sw back" is after it: dropped
    assert events(sim, "occupation")[0].t >= 3.0
    assert isinstance(model.suppressed("sw falls"), BorderModel)


# -- frontier drift ------------------------------------------------------------------


def test_drift_is_off_by_default_and_moves_toward_the_weaker_side() -> None:
    sim = go([BorderModel()], state(west=1e6, east=1.0), years=5.0)
    assert not events(sim, "border_drift")
    p = P6d(drift_speed=4000.0, drift_min_step=2000.0)
    model = BorderModel(p)
    sim = go([model], state(west=1e6, east=1.0), years=6.0)
    assert events(sim, "border_drift")
    final = model.history.latest  # type: ignore[union-attr]
    start = layer()
    west = final.units.area(NW) + final.units.area(SW)
    assert west > start.area(NW) + start.area(SW)
    total = sum(final.units.area(u) for u in final.units.ids)
    assert total == pytest.approx(SIDE * SIDE, rel=1e-9)
    assert all(shapely.is_valid(final.units.geometry(u)) for u in final.units.ids)
    # at war the frontier does not drift (the campaigns move it)
    war = War("w-e", 0.0, 10.0, (W, E))
    sim = go(
        [BorderModel(P6d(wars=(war,), drift_speed=4000.0, max_occupations=0))],
        state(west=1e6, east=1.0),
        years=6.0,
    )
    assert not events(sim, "border_drift")


# -- the other systems ---------------------------------------------------------------


def test_occupied_units_pay_the_occupier_at_e_occ() -> None:
    occupied = BorderChange(0.0, (Occupy((NE,), W),), Source(SourceKind.OVERRIDE, "t"), "x")
    ceded = BorderChange(0.0, (Transfer((NE,), W),), Source(SourceKind.OVERRIDE, "t"), "x")

    def tax(change: BorderChange, e: float) -> float:
        sim = go(
            [HistoricalBorders((change,)), PolitySystem(PolityParams(occupation_efficiency=e))],
            state(),
            years=1.0,
        )
        return float(next(r["tax"] for r in sim.recorder.rows("polity") if r["polity"] == str(W)))

    full = tax(ceded, 0.5)
    assert tax(occupied, 1.0) == pytest.approx(full)
    half = tax(occupied, 0.5)
    noop = BorderChange(0.0, (Occupy((NE,), E),), Source(SourceKind.OVERRIDE, "t"), "x")
    own = tax(noop, 0.5)  # the west's own units only
    assert own < half < full
    assert half == pytest.approx(own + 0.5 * (full - own), rel=1e-6)


def test_border_toll_and_war_closure_reduce_trade() -> None:
    cs = cities(("a", (25_000.0, 25_000.0), 50_000.0), ("b", (75_000.0, 25_000.0), 50_000.0))

    def flow(**kw: Any) -> float:
        tp = TradeParams(hinterland=20_000.0, **kw)
        sim = go(
            [BorderSystem(), TradeSystem(tp, step=1.0)], state(), years=1.0, features={"cities": cs}
        )
        return float(sum(r["flow"] for r in sim.recorder.rows("trade")))

    base = flow()
    tolls = [flow(border_cost=c) for c in (1e4, 1e5, 1e6)]
    assert base > tolls[0] > tolls[1] > tolls[2] > 0
    war = War("w-e", 0.0, 5.0, (W, E))
    assert flow(war_closure=0.5, wars=(war,)) == pytest.approx(0.5 * base)
    assert flow(war_closure=0.5) == base  # no war hooks: nothing closes


def test_flight_on_cession_conserves_people() -> None:
    src = Source(SourceKind.HISTORICAL, "chronicle")
    change = BorderChange(2.0, (Transfer((NE,), W, "cession"),), src, "treaty", name="ne")
    n = MESH.n_nodes

    def pop(f: float) -> tuple[Any, Any]:
        initial = init(state())
        initial.update(food_capacity=np.full(n, 1000.0), food_ratio=np.full(n, 2.0))
        world = make_world(MESH)
        sim = run(
            world,
            [HistoricalBorders((change,)), Migration(MigrationParams(cession_flight=f))],
            initial,
            years=3.0,
            snapshot_times=(3.0,),
        )
        return np.asarray(sim.state["population"].value), sim

    p0, _ = pop(0.0)
    p1, sim = pop(0.5)
    assert float(p1.sum()) == pytest.approx(float(p0.sum()), rel=1e-12)
    ne = layer().locate(MESH.nodes) == layer().ids.index(NE)
    se = layer().locate(MESH.nodes) == layer().ids.index(SE)
    assert p1[ne].sum() < p0[ne].sum()
    assert p1[se].sum() > p0[se].sum()
    (ev,) = events(sim, "cession_flight")
    assert ev.region == str(E)
    assert ev.caused_by


# -- review fixes (P6d) --------------------------------------------------------------


def test_overlapping_wars_never_cede_a_third_polity_s_unit() -> None:
    """W occupies E's unit in w1; R, at war with W only (w2), may not take it from W, and
    only E (w1's counterpart) cedes it."""
    own = {NW: W, SW: W, NE: E, SE: R}
    recs = {
        W: PolityRecord(W, {**PROPS, "external_strength": 1e6}, external=True),
        E: PolityRecord(E, PROPS),
        R: PolityRecord(R, {**PROPS, "external_strength": 1e9}, external=True),
    }
    start = PolityState(layer(), own, own, recs)
    wars = (War("w1", 1.0, 10.0, (W, E)), War("w2", 3.0, 6.0, (R, W)))
    sim = go([BorderModel(P6d(wars=wars, max_occupations=1))], start, years=11.0)
    o = owners(sim)
    assert all(o[t][str(NE)][0] != str(R) for t in o)
    assert all(o[t][str(NE)][1] in (str(E), str(W)) for t in o)
    assert o[10.0][str(NE)] == (str(W), str(W))  # ceded by E at the end of w1
    assert not [e for e in events(sim, "occupation") if e.region == str(NE) and "w2" in e.summary]


def test_the_model_sees_the_year_s_interventions() -> None:
    from eranshahr.engine import BorderIntervention

    seen: dict[float, dict[str, str]] = {}

    class Spy(BorderModel):
        def model_changes(self, ctx: Any, state: PolityState) -> list[BorderChange]:
            seen[ctx.t] = {str(u): str(o) for u, o in state.owner.items()}
            return super().model_changes(ctx, state)

    src = Source(SourceKind.INTERVENTION, "test")
    iv = BorderIntervention(
        2.0, "hand over", BorderChange(2.0, (Transfer((NE, SE), W),), src, "treaty")
    )
    war = War("w-e", 1.0, 6.0, (W, E))
    sim = go(
        [Spy(P6d(wars=(war,), max_occupations=0))],
        state(),
        years=4.0,
        interventions=[iv],
    )
    assert seen[2.0][str(NE)] == str(W)  # the model computed from the post-intervention state
    assert owners(sim)[2.0][str(NE)] == (str(W), str(W))


def test_occupations_without_a_record_go_back_at_the_peace() -> None:
    from eranshahr.state.borders import apply_change

    occupied = BorderChange(0.0, (Occupy((NE,), W),), Source(SourceKind.OVERRIDE, "t"), "x")
    start = apply_change(state(), occupied)  # held at the branch point, no model record
    war = War("w-e", 1.0, 3.0, (W, E))
    sim = go([BorderModel(P6d(wars=(war,), max_occupations=0))], start, years=4.0)
    o = owners(sim)
    assert o[2.0][str(NE)] == (str(E), str(W))
    assert o[3.0][str(NE)] == (str(E), str(E))
    (treaty,) = events(sim, "treaty")
    assert "1 given back" in treaty.summary


def test_the_drift_cap_holds_for_the_accumulated_move() -> None:
    p = P6d(drift_speed=1e6, drift_min_step=1e12)  # accumulate, never apply
    model = BorderModel(p)
    sim = go([model], state(west=1e6, east=1.0), years=5.0)
    units = sim.state["polity_state"].value.units
    assert model._drift
    for eid, acc in model._drift.items():
        left, right = units.edge_faces(eid)
        assert left is not None
        assert right is not None
        pts = units.edges[eid].curve.control_points[1:-1]
        others = {*units.faces[left].edge_ids, *units.faces[right].edge_ids} - {eid}
        lines = shapely.multilinestrings(
            [shapely.linestrings(units.edge_polyline(e)) for e in sorted(others)]
        )
        cap = 0.25 * shapely.distance(shapely.points(pts), lines)
        assert np.all(np.abs(acc) <= cap + 1e-6)
        assert np.max(np.abs(acc)) == pytest.approx(np.max(cap))  # it did reach the cap


def test_polity_end_cites_every_treaty_of_the_step_and_outcomes_no_hold_years() -> None:
    wars = (War("w1", 1.0, 4.0, (W, E)), War("w2", 1.0, 4.0, (R, E)))
    rec = PolityRecord(R, {**PROPS, "external_strength": 1e6}, external=True)
    p = P6d(wars=wars, external=(rec,), entries=((R, (SE,)),))
    sim = go([BorderModel(p)], state(west=1e6), years=5.0)
    treaties = events(sim, "treaty")
    (ended,) = events(sim, "polity_ended")
    assert ended.region == str(E)
    assert len(treaties) == 2
    assert set(ended.caused_by) == {e.id for e in treaties if e.t == ended.t}
    assert "hold_years" in {c.name for c in treaties[0].causes}
    war = War("w-e", 1.0, 6.0, (W, E), outcome="b")
    sim = go([BorderModel(P6d(wars=(war,), outcomes=True))], state(east=5000.0))
    (treaty,) = events(sim, "treaty")
    assert "hold_years" not in {c.name for c in treaty.causes}


def test_the_grain_balance_closes_with_the_occupation_loss() -> None:
    occupied = BorderChange(0.0, (Occupy((NE,), W),), Source(SourceKind.OVERRIDE, "t"), "x")
    sim = go([HistoricalBorders((occupied,)), PolitySystem()], state(), years=1.0)
    for r in sim.recorder.rows("polity"):
        total = r["military_grain"] + r["grain_exported"] + r["grain_occupation_loss"]
        assert total == pytest.approx(r["surplus"], rel=1e-12)
        assert r["grain_exported"] >= 0
    west = next(r for r in sim.recorder.rows("polity") if r["polity"] == str(W))
    assert west["grain_occupation_loss"] > 0


# -- war exhaustion (P6d.2 (1), §13.1) -----------------------------------------------


def exhaustion_rows(sim: Any) -> dict[tuple[float, str], dict[str, Any]]:
    return {(r["t"], r["polity"]): r for r in sim.recorder.rows("war_exhaustion")}


def test_weariness_grows_at_war_and_decays_in_peace() -> None:
    war = War("w-e", 1.0, 4.0, (W, E))
    p = NoArmies(wars=(war,), peace_hazard=0.0, collapse_exhaustion=2.0, fiscal_weariness=0.0)
    sim = go([BorderModel(p), PolitySystem()], state(west=50.0, east=50.0), years=9.0)
    rows = exhaustion_rows(sim)
    w = [rows[(t, str(W))]["weariness"] for t in (1.0, 2.0, 3.0)]
    assert 0 < w[0] < w[1] < w[2]
    assert all(rows[(t, str(W))]["at_war"] for t in (1.0, 2.0, 3.0))
    tau = p.recovery_years
    assert isinstance(tau, float)
    after = rows[(5.0, str(W))]["weariness"]
    assert after == pytest.approx(rows[(4.0, str(W))]["weariness"] * np.exp(-1 / tau))
    assert not rows[(5.0, str(W))]["at_war"]
    r = rows[(2.0, str(W))]
    assert r["casualties"] > 0
    assert r["exhaustion"] == pytest.approx(1 - np.exp(-r["weariness"]))
    # the year's increment is the sum of the four terms (§13.1); the soldiers are last
    # year's strength (lagged) and the external strength over the quality (1)
    soldiers = _strength(sim, 1.0, W) + 50.0
    # the two sides' enemy shares of the front add up to one (regression: the two
    # contests of a war, each side attacking, were counted twice: a sum of two)
    east = rows[(2.0, str(E))]
    east_soldiers = _strength(sim, 1.0, E) + 50.0
    shares = r["casualties"] / soldiers + east["casualties"] / east_soldiers
    assert shares == pytest.approx(0.1, rel=1e-9)  # campaign_attrition x 1
    terms = 0.05 + r["casualties"] / soldiers + r["occupied_share"]  # w_fis = 0 here
    assert w[1] - w[0] == pytest.approx(terms, rel=1e-9)


def _strength(sim: Any, t: float, polity: Any) -> float:
    return float(
        next(
            r["military_strength"]
            for r in sim.recorder.rows("polity")
            if r["t"] == t and r["polity"] == str(polity)
        )
    )


def test_occupation_and_a_strong_enemy_tire_a_side_more() -> None:
    war = War("w-e", 1.0, 8.0, (W, E))
    p = NoArmies(wars=(war,), peace_hazard=0.0, collapse_exhaustion=2.0)
    sim = go([BorderModel(p)], state(west=1.0, east=1e4), years=4.0)
    rows = exhaustion_rows(sim)
    assert rows[(3.0, str(W))]["occupied_share"] > 0  # the west is overrun
    assert rows[(3.0, str(W))]["weariness"] > rows[(3.0, str(E))]["weariness"]


def test_exhaustion_weakens_the_army_and_ends_wars_early() -> None:
    war = War("w-e", 1.0, 30.0, (W, E))
    model = BorderModel(NoArmies(wars=(war,)))
    sim = go([model], state(west=1.0, east=1e4), years=12.0)
    (treaty,) = events(sim, "treaty")
    assert treaty.t < 30.0
    assert "collapse" in treaty.summary
    assert {"collapse", f"exhaustion {W}", f"exhaustion {E}"} <= {c.name for c in treaty.causes}
    ended = sim.state["wars_ended"].value
    assert dict(ended) == {"w-e": treaty.t}
    assert not [e for e in events(sim, "occupation") if e.t >= treaty.t]
    # no early peace in the outcomes mode with the war's outcome (the dates are history)
    hist = War("w-e", 1.0, 30.0, (W, E), outcome="b")
    sim = go(
        [BorderModel(NoArmies(wars=(hist,), outcomes=True))],
        state(west=1.0, east=1e4),
        years=12.0,
    )
    assert not events(sim, "treaty")
    # and without the mechanism, none either
    sim = go([BorderModel(P6d(wars=(war,)))], state(west=1.0, east=1e4), years=12.0)
    assert not events(sim, "treaty")


def test_the_war_system_stops_a_war_the_model_ended() -> None:
    from eranshahr.systems import WarParams, WarSystem

    war = War("w-e", 1.0, 30.0, (W, E))
    systems = [
        BorderModel(NoArmies(wars=(war,))),
        PolitySystem(),
        WarSystem(WarParams((war,))),
    ]
    sim = go(
        systems,
        state(west=1.0, east=1e4),
        years=12.0,
        snapshot_times=(11.0,),
        snapshot_variables=("war_pressure",),
    )
    (treaty,) = events(sim, "treaty")
    assert treaty.t < 11.0
    assert not np.any(sim.state["war_pressure"].value > 0)


def test_early_peace_draws_are_keyed_and_reproducible() -> None:
    war = War("w-e", 1.0, 40.0, (W, E))
    p = NoArmies(wars=(war,), collapse_exhaustion=2.0, peace_hazard=5.0)

    def peace(seed: int) -> float:
        sim = go([BorderModel(p)], state(west=1e3, east=1e3), years=40.0, seed=seed)
        treaty = events(sim, "treaty")[0]  # the first peace (a truce may fail, §13.15)
        return float(treaty.t)

    no_peace = NoArmies(wars=(war,), collapse_exhaustion=2.0, peace_hazard=0.0)
    sim = go([BorderModel(no_peace)], state(west=1e3, east=1e3), years=6.0, seed=1)
    occ = [e for e in events(sim, "occupation") if e.t > 1.0]
    assert any(c.name.startswith("exhaustion ") for e in occ for c in e.causes)
    assert peace(1) == peace(1)
    assert peace(1) < 40.0
    assert len({peace(s) for s in range(6)}) > 1


def test_the_peace_army_is_no_weariness_and_the_penalty_is_capped() -> None:
    """A war that changes neither the army nor the surplus adds no fiscal weariness (the
    peace army's pay is a level); a side's strength never falls below
    ``1 - x_collapse`` of its own (the outcomes mode keeps history's dates)."""
    war = War("w-e", 1.0, 30.0, (W, E), outcome="b")
    p = NoArmies(wars=(war,), outcomes=True)
    model = BorderModel(p)
    sim = go([model, PolitySystem()], state(west=50.0, east=50.0), years=25.0)
    rows = exhaustion_rows(sim)
    assert rows[(1.0, str(W))]["burden"] == 0.0
    assert rows[(24.0, str(W))]["exhaustion"] > 0.9
    x = p.collapse_exhaustion
    assert isinstance(x, float)
    assert model.fitness(W) == pytest.approx(1 - x)
    assert not events(sim, "treaty")


# -- peace bargaining (P6d.2 (3), §13.2) ---------------------------------------------


def bargain(**kw: Any) -> BorderModelParams:
    """Bargaining without exhaustion (the war score is then the occupations alone)."""
    return BorderModelParams(**{"exhaustion": False, "cohesion": False, "armies": False, **kw})


def causes_of(event: Any) -> dict[str, Any]:
    return {c.name: c.value for c in event.causes}


def test_a_small_gain_is_given_back_and_a_collapse_cedes_all() -> None:
    # one unit of four on the front occupied: the war score (about -1/8 for the west) is
    # worth less than half a unit, so it goes back
    war = War("w-e", 1.0, 2.0, (W, E))
    sim = go([BorderModel(bargain(wars=(war,), max_occupations=1))], state(east=5000.0), 3.0)
    (treaty,) = events(sim, "treaty")
    c = causes_of(treaty)
    assert -0.5 < c["war score"] < 0
    assert c["value target"] > 0
    assert c["value ceded"] == 0.0
    assert "bargaining" in treaty.summary
    assert "hold_years" not in c
    assert "1 given back" in treaty.summary
    o = owners(sim)
    assert all(own == ctl for own, ctl in o[2.0].values())
    # the whole west front taken: the west has collapsed and cedes all it lost
    war = War("w-e", 1.0, 6.0, (W, E))
    sim = go([BorderModel(bargain(wars=(war,)))], state(east=5000.0))
    (treaty,) = events(sim, "treaty")
    assert "collapse of the loser" in causes_of(treaty)
    assert owners(sim)[7.0][str(NW)] == (str(E), str(E))
    (ended,) = events(sim, "polity_ended")
    assert ended.region == str(W)


def test_cessions_follow_the_war_score_not_only_the_occupied_units() -> None:
    """A winner tired less than the loser takes front value in proportion to the war
    score, the most valuable units first, whether or not it occupies them."""

    class Tired(BorderModel):
        def exhaustion(self, polity: Any) -> float:
            return 0.8 if polity == W else 0.0  # a spent west, a fresh east

    war = War("w-e", 1.0, 3.0, (W, E))
    p = NoArmies(wars=(war,), max_occupations=0, peace_hazard=0.0)
    sim = go([Tired(p)], state(west=1.0, east=1.0), years=4.0)
    (treaty,) = events(sim, "treaty")
    c = causes_of(treaty)
    assert c["war score"] == pytest.approx(0.5 * (0.0 - 0.8))  # 0.5 (occ + X_E - X_W)
    assert c["value ceded"] > 0
    assert c["value ceded"] <= c["value target"] + 0.5 * max(c["value ceded"], 1.0)
    assert not events(sim, "occupation")  # nothing was occupied, yet the west cedes
    o = owners(sim)
    ceded = [u for u, (own, _) in o[3.0].items() if own == str(E) and u in (str(NW), str(SW))]
    assert ceded


def test_the_outcomes_mode_keeps_history_s_winner_and_status_quo_cedes_nothing() -> None:
    war = War("w-e", 1.0, 3.0, (W, E), outcome="a")  # history: the weak west wins
    sim = go([BorderModel(bargain(wars=(war,), outcomes=True))], state(east=5000.0), 4.0)
    (treaty,) = events(sim, "treaty")
    assert "historical outcome 'a'" in treaty.summary
    assert "bargaining" in treaty.summary
    o = owners(sim)[3.0]
    assert o[str(NW)][0] == str(W)
    assert o[str(SW)][0] == str(W)  # the east's occupations go back
    assert all(own == ctl for own, ctl in o.values())
    sq = War("w-e", 1.0, 3.0, (W, E), outcome="status_quo")
    sim = go([BorderModel(bargain(wars=(sq,), outcomes=True))], state(east=5000.0), 4.0)
    (treaty,) = events(sim, "treaty")
    assert treaty.magnitude == 0.0
    assert all(own == ctl for own, ctl in owners(sim)[3.0].values())


def test_bargaining_ends_an_occupation_whose_owner_left_the_war() -> None:
    """Regression: R, the west's client until 3, loses SW to the east; at the peace R is
    on no side, and its unit must still go back (bargaining released only cross-side
    pairs)."""
    from eranshahr.state.borders import Relation

    own = {NW: W, SW: R, NE: E, SE: E}
    recs = {
        W: PolityRecord(W, PROPS),
        R: PolityRecord(R, PROPS),
        E: PolityRecord(E, {**PROPS, "external_strength": 1e6}, external=True),
    }
    start = PolityState(layer(), own, own, recs, relations=(Relation("client", R, W, 0.0, 3.0),))
    war = War("w-e", 1.0, 6.0, (W, E))
    sim = go([BorderModel(bargain(wars=(war,), max_occupations=1))], start, years=7.0)
    o = owners(sim)
    assert any(o[t][str(SW)] == (str(R), str(E)) for t in o if t < 6.0)  # occupied
    assert o[6.0][str(SW)] == (str(R), str(R))  # given back at the peace


# -- cohesion and succession crises (P6d.2 (2), §13.3) -------------------------------


def cohesion_rows(sim: Any) -> dict[tuple[float, str], dict[str, Any]]:
    return {(r["t"], r["polity"]): r for r in sim.recorder.rows("cohesion")}


def test_exhaustion_lowers_cohesion_and_the_stress_decays() -> None:
    """Stress grows with exhaustion (exhaustion_stress x X a year) and decays with
    cohesion_years; external polities have none; no crisis without draws."""
    war = War("w-e", 1.0, 4.0, (W, E))
    p = NoArmies(wars=(war,), crisis_rate=0.0, peace_hazard=0.0, max_occupations=0)
    sim = go([BorderModel(p), PolitySystem()], state(east=50.0), years=8.0)
    rows = cohesion_rows(sim)
    xs = exhaustion_rows(sim)
    assert rows[(0.0, str(W))]["cohesion"] == 1.0
    assert all(k[1] != str(E) for k in rows)  # the east is external
    for t in (5.0, 6.0):
        s0, s1 = rows[(t - 1.0, str(W))]["stress"], rows[(t, str(W))]["stress"]
        x = xs[(t, str(W))]["exhaustion"]
        assert s1 == pytest.approx(s0 * np.exp(-0.1) + 0.1 * x, rel=1e-9)
    r = rows[(3.0, str(W))]
    assert r["stress"] > 0
    assert r["cohesion"] == pytest.approx(np.exp(-r["stress"]))
    assert not events(sim, "succession_crisis")


def test_a_cession_is_a_loss_of_people() -> None:
    """The west cedes one of its two (equal) units at the peace of 3: that year's loss is
    a half, and the stress gains loss_stress x 1/2."""

    class Tired(BorderModel):
        def exhaustion(self, polity: Any) -> float:
            return 0.8 if polity == W else 0.0

    war = War("w-e", 1.0, 3.0, (W, E))
    p = NoArmies(wars=(war,), max_occupations=0, peace_hazard=0.0, crisis_rate=0.0)
    sim = go([Tired(p), PolitySystem()], state(east=1.0), years=4.0)
    (treaty,) = events(sim, "treaty")
    assert treaty.magnitude == 1.0
    rows = cohesion_rows(sim)
    r0, r1 = rows[(2.0, str(W))], rows[(3.0, str(W))]
    assert r1["loss"] == pytest.approx(0.5)
    assert r1["stress"] == pytest.approx(r0["stress"] * np.exp(-0.1) + 5.0 * 0.5 + 0.1 * 0.8)


def test_a_crisis_weakens_and_brings_peace_and_its_draws_are_keyed() -> None:
    war = War("w-e", 1.0, 30.0, (W, E))
    p = NoArmies(
        wars=(war,), exhaustion=False, bargaining=False, crisis_rate=1e3, secession_rate=0.0
    )
    model = BorderModel(p)
    sim = go([model, PolitySystem()], state(), years=3.0)
    starts = events(sim, "succession_crisis")
    assert {e.region for e in starts if e.t == 0.0} == {str(W), str(E)}
    names = {c.name for c in starts[0].causes}
    assert {"cohesion", "stress", "crisis hazard", "draw"} <= names

    # both sides in crisis: u = phi each, h = h_peace phi^2 = 0.25 a year; the war ends
    # early in some years; with the same seed the same year
    def peace(seed: int) -> float | None:
        s = go(
            [BorderModel(replace(p, crisis_years=100.0)), PolitySystem()],
            state(),
            years=30.0,
            seed=seed,
        )
        tr = events(s, "treaty")
        return tr[0].t if tr else None

    assert peace(2) == peace(2)
    assert any(peace(s) is not None and peace(s) < 30.0 for s in range(4))  # type: ignore[operator]


def test_a_crisis_cuts_strength_by_crisis_penalty() -> None:
    model = BorderModel(NoArmies(crisis_rate=1e3, secession_rate=0.0))
    go([model, PolitySystem()], state(), years=1.0)
    assert model.in_crisis(W, 0.0)
    model._crisis_now = 0.0
    assert model.fitness(W) == pytest.approx(0.5)


def test_secession_founds_a_polity_at_civil_war_with_its_parent() -> None:
    class Shaken(BorderModel):
        def cohesion(self, polity: Any) -> float:
            return 0.2

    p = NoArmies(crisis_rate=1e3, secession_rate=1e3, crisis_years=2.0)
    model = Shaken(p)
    sim = go([model, PolitySystem()], state(), years=5.0)
    sec = events(sim, "secession")
    assert sec
    first = sec[0]
    rebel = first.region
    assert rebel.startswith("polity:")
    (crisis,) = [e for e in events(sim, "succession_crisis") if e.id in first.caused_by]
    assert crisis.region in (str(W), str(E))
    parent = crisis.region
    o = owners(sim)
    held = [u for u, (own, _) in o[first.t].items() if own == rebel]
    assert held
    assert len(held) == int(first.magnitude)
    rec = sim.state["polity_state"].value.polities[parse_id(rebel)]
    assert rec.parents == (parse_id(parent),)
    assert "external_strength" not in rec.properties
    # the civil war is fought and settled by the model's own peace
    treaties = [e for e in events(sim, "treaty") if f"civil war {rebel}" in e.summary]
    assert treaties
    # a secession stands only if the rebels win; else they are reunited and end
    c = causes_of(treaties[0])
    if c["war score"] <= 0:  # the score of the parent (side a) at least even
        assert "rebels reunited" in c
        assert any(e.region == rebel for e in events(sim, "polity_ended"))
    # the same seed makes the same secessions
    again = go([Shaken(p), PolitySystem()], state(), years=5.0)
    assert [(e.t, e.region) for e in events(again, "secession")] == [(e.t, e.region) for e in sec]


def test_the_peace_hazard_form_is_pluggable() -> None:
    from eranshahr.systems.border_model import PEACE_HAZARDS, PeaceTerms

    terms = PeaceTerms(0.5, 0.4, 0.6, 0.5, -0.1, 3.0, 1.0)
    assert PEACE_HAZARDS["product"](terms) == pytest.approx(0.3)
    with pytest.raises(ValueError, match="peace_hazard_form"):
        NoArmies(peace_hazard_form="weibull")


# -- field armies, battles and sieges (P6d.2 (4), §13.4) -----------------------------


def armies_only(**kw: Any) -> BorderModelParams:
    """Field armies with the per-unit rules of P6d otherwise (no (1)-(3), no renewal)."""
    off = {"exhaustion": False, "bargaining": False, "cohesion": False, "renewal": False}
    return BorderModelParams(**{**off, **kw})


def test_armies_meet_in_battle_and_the_winner_takes_the_country() -> None:
    war = War("w-e", 1.0, 8.0, (W, E))
    sim = go([BorderModel(armies_only(wars=(war,)))], state(west=10.0, east=5000.0), years=8.0)
    battles = events(sim, "battle")
    assert battles
    names = {c.name for c in battles[0].causes}
    assert {"pi", "draw", "battle_loss_loser", f"army strength {W}", f"army strength {E}"} <= names
    assert "defeats" in battles[0].summary
    occ = events(sim, "occupation")
    assert occ
    assert all("army" in e.summary for e in occ)
    o = owners(sim)
    assert o[7.0][str(NW)][1] == str(E)  # the stronger side holds the west at the end
    assert o[7.0][str(SW)][1] == str(E)
    again = go([BorderModel(armies_only(wars=(war,)))], state(west=10.0, east=5000.0), years=8.0)
    assert [(e.t, e.kind, e.region) for e in again.log.events] == [
        (e.t, e.kind, e.region) for e in sim.log.events
    ]


def test_battle_losses_tire_the_loser() -> None:
    war = War("w-e", 1.0, 6.0, (W, E))
    p = BorderModelParams(wars=(war,), bargaining=False, cohesion=False, peace_hazard=0.0)
    q = replace(p, armies=False)
    with_armies = go([BorderModel(p)], state(west=10.0, east=5000.0), years=4.0)
    without = go([BorderModel(q)], state(west=10.0, east=5000.0), years=4.0)
    assert events(with_armies, "battle")
    a = exhaustion_rows(with_armies)
    b = exhaustion_rows(without)
    t = min(e.t for e in events(with_armies, "battle"))
    assert a[(t, str(W))]["casualties"] > b[(t, str(W))]["casualties"]


def test_an_army_stops_at_a_fortress_and_besieges_it() -> None:
    forts = cities(("ne_fort", (75_000.0, 75_000.0), 1000.0))
    war = War("w-e", 0.0, 40.0, (W, E))
    p = armies_only(wars=(war,), fortresses=(feature_id("city", "ne_fort"),))
    falls = []
    for seed in range(30):
        sim = go(
            [BorderModel(p)],
            state(west=1e9, east=1.0),
            years=12.0,
            seed=seed,
            features={"cities": forts},
        )
        occ = events(sim, "occupation")
        first = {e.region: e.t for e in reversed(occ)}
        if str(NE) in first:
            falls.append(first[str(NE)])
            assert any(c.name == "siege" for e in occ if e.region == str(NE) for c in e.causes)
    assert falls
    assert np.mean(falls) > 1.0  # a fortress is not taken in passing at once


def test_a_polity_on_two_fronts_splits_its_strength() -> None:
    """Regression: each war's army fielded the polity's whole strength, so a polity in
    several wars (e.g. many civil wars) fought with several full armies and paid each
    battle's losses as if from its whole army."""
    own = {NW: W, SW: W, NE: E, SE: R}
    recs = {W: PolityRecord(W, PROPS), E: PolityRecord(E, PROPS), R: PolityRecord(R, PROPS)}
    start = PolityState(layer(), own, own, recs)
    wars = (War("w-e", 1.0, 5.0, (W, E)), War("w-r", 1.0, 5.0, (W, R)))
    model = BorderModel(armies_only(wars=wars))
    go([model, PolitySystem()], start, years=2.0)
    assert model._army_share == {W: 0.5, E: 1.0, R: 1.0}


# -- the review of (1)-(4) (2026-12-14) ----------------------------------------------


def test_at_most_one_battle_per_war_a_year() -> None:
    """Regression: a beaten army with no unit to fall back to stayed, and the other
    side's march met it again: the same battle twice in a year with the same draw."""
    war = War("w-e", 1.0, 8.0, (W, E))
    n = 0
    for west, east in ((10.0, 5000.0), (1e4, 1e4)):
        for seed in range(6):
            p = armies_only(wars=(war,))
            sim = go([BorderModel(p)], state(west=west, east=east), years=8.0, seed=seed)
            years = [e.t for e in events(sim, "battle")]
            n += len(years)
            assert len(years) == len(set(years))
    assert n


def test_armies_never_take_a_third_polity_s_unit() -> None:
    """Regression: an army took a unit its enemy held of a polity not in the war (only
    the controller was checked); such units are closed to the war's armies."""
    own = {NW: W, SW: E, NE: E, SE: R}
    ctrl = {NW: W, SW: W, NE: E, SE: R}
    recs = {
        W: PolityRecord(W, {**PROPS, "external_strength": 1e3}, external=True),
        E: PolityRecord(E, PROPS),
        R: PolityRecord(R, {**PROPS, "external_strength": 1e9}, external=True),
    }
    start = PolityState(layer(), own, ctrl, recs, occupied_since={SW: 0.0})
    wars = (War("w1", 1.0, 10.0, (W, E)), War("w2", 1.0, 6.0, (R, W)))
    for seed in range(4):
        sim = go([BorderModel(armies_only(wars=wars))], start, 11.0, seed=seed)
        assert not [
            e for e in events(sim, "occupation") if e.region == str(SW) and "w2" in e.summary
        ]


class _Shaken(BorderModel):
    def cohesion(self, polity: Any) -> float:
        return 0.2


def test_rebels_stand_when_their_parent_has_ended() -> None:
    """Regression: "rebels reunited" gave the units to a parent that had ended in another
    war (ValueError). Since §13.26 1 a civil war whose parent ended stops then (no peace
    at its nominal end): the rebels stand."""
    war = War("e-w", 1.0, 2.0, (E, W))
    p = NoArmies(
        wars=(war,),
        crisis_rate=1e3,
        secession_rate=1e3,
        crisis_years=30.0,
        exhaustion=False,
        peace_hazard=0.0,
    )
    sim = go([_Shaken(p), PolitySystem()], state(east=1e9), years=12.0, seed=5)
    assert any(e.region == str(W) for e in events(sim, "polity_ended"))
    ended = min(e.t for e in events(sim, "polity_ended") if e.region == str(W))
    stopped = [e for e in events(sim, "war_stopped") if "civil war polity:w-" in e.summary]
    assert stopped
    assert all(e.t == ended and e.system == "borders" for e in stopped)
    civil = [e for e in events(sim, "treaty") if "civil war polity:w-" in e.summary]
    assert all(e.t <= ended for e in civil)
    assert all("rebels reunited" not in causes_of(e) for e in civil)


def test_the_civil_war_rule_holds_without_bargaining() -> None:
    """Regression: with ``bargaining`` off a civil war's peace never reunited the rebels."""
    p = NoArmies(crisis_rate=1e3, secession_rate=1e3, crisis_years=2.0, bargaining=False)
    sim = go([_Shaken(p), PolitySystem()], state(), years=3.0, seed=0)
    civil = [e for e in events(sim, "treaty") if "civil war" in e.summary]
    reunited = [e for e in civil if "rebels reunited" in causes_of(e)]
    assert reunited
    rebels = {e.summary.split("civil war ", 1)[1].split(": ", 1)[0] for e in reunited}
    assert rebels <= {e.region for e in events(sim, "polity_ended")}


def test_no_battle_without_any_strength() -> None:
    """Regression: two armies without strength fought, and side ``x`` always lost."""
    war = War("w-e", 1.0, 6.0, (W, E))
    sim = go([BorderModel(armies_only(wars=(war,)))], state(), years=4.0)  # no strengths
    assert not events(sim, "battle")


def test_attrition_on_two_fronts_follows_the_army_share() -> None:
    """Regression: attrition counted each front against the whole army (battle losses
    already took the army share)."""
    seen: list[dict[Any, dict[str, list[float]]]] = []

    class Spy(BorderModel):
        def _update_weariness(self, ctx: Any, state: Any) -> None:
            seen.append({k: dict(v) for k, v in self._enemy_share.items()})
            super()._update_weariness(ctx, state)

    own = {NW: W, SW: W, NE: E, SE: R}
    recs = {W: PolityRecord(W, PROPS), E: PolityRecord(E, PROPS), R: PolityRecord(R, PROPS)}
    start = PolityState(layer(), own, own, recs)
    wars = (War("w-e", 1.0, 5.0, (W, E)), War("w-r", 1.0, 5.0, (W, R)))
    p = BorderModelParams(wars=wars, bargaining=False, cohesion=False, peace_hazard=0.0)
    go([Spy(p), PolitySystem()], start, years=3.0)
    shares = [v for year in seen for v in year.get(W, {}).values()]
    assert shares
    assert all(0.0 <= x <= 0.5 for v in shares for x in v)  # W fields half its army in each


def test_nothing_accumulates_for_exhaustion_when_it_is_off() -> None:
    war = War("w-e", 1.0, 8.0, (W, E))
    model = BorderModel(armies_only(wars=(war,)))
    sim = go([model], state(west=10.0, east=5000.0), years=6.0)
    assert events(sim, "battle")
    assert model._enemy_share == {}
    assert model._battle_loss == {}


# -- the information peace hazard (§13.8) --------------------------------------------


def test_the_information_hazard_needs_a_bargaining_range() -> None:
    from eranshahr.systems.border_model import PEACE_HAZARDS, PeaceTerms

    h = PEACE_HAZARDS["information"]
    # a thinks it wins 70 %, b thinks a wins 40 %: a demands 0.7 - c_a, b gives 0.4 + c_b
    apart = PeaceTerms(0.1, 0.1, 0.1, 0.1, 0.0, 2.0, 1.0, 0.7, 0.4, 0.1, 0.1)
    assert h(apart) == 0.0
    tired = replace(apart, cost_a=0.2, cost_b=0.1)
    assert h(tired) == pytest.approx(1.0)
    agreed = replace(apart, expect_a=0.5, expect_b=0.5)
    assert h(agreed) == pytest.approx(1.0)


def informed(**kw: Any) -> BorderModelParams:
    return BorderModelParams(**{"cohesion": False, "peace_hazard_form": "information", **kw})


def test_battles_bring_the_beliefs_together() -> None:
    war = War("w-e", 1.0, 30.0, (W, E))
    p = informed(wars=(war,), exhaustion=False, bargaining=False)
    gaps = []
    for seed in range(4):
        sim = go([BorderModel(p)], state(west=3e3, east=1e4), years=10.0, seed=seed)
        rows = sorted(sim.recorder.rows("war_beliefs"), key=lambda r: r["t"])
        assert rows
        seen = [(r["won_a"] + r["won_b"], abs(r["expect_a"] - r["expect_b"])) for r in rows]
        for (n0, g0), (n1, g1) in itertools.pairwise(seen):
            assert n1 >= n0
            if n1 > n0:
                assert g1 < g0  # each signal narrows the disagreement
            else:
                assert g1 == pytest.approx(g0)  # a lull teaches nothing
        gaps.append(seen[-1][0])  # the signals seen
        again = go([BorderModel(p)], state(west=3e3, east=1e4), years=10.0, seed=seed)
        assert sorted(again.recorder.rows("war_beliefs"), key=lambda r: r["t"]) == rows
    assert max(gaps) >= 2  # some members fought battles


def test_the_settlement_sets_the_war_score() -> None:
    war = War("w-e", 1.0, 30.0, (W, E))
    sim = go([BorderModel(informed(wars=(war,)))], state(west=300.0, east=3000.0), years=12.0)
    (treaty,) = events(sim, "treaty")
    c = causes_of(treaty)
    assert c["war score"] == pytest.approx(2.0 * c["settlement"] - 1.0)
    assert {f"belief {W}", f"belief {E}", f"cost of war {W}", "signals"} <= set(c)
    assert c["war score"] < 0  # the far stronger east gains


def test_the_information_form_is_inert_in_the_p6d_model() -> None:
    war = War("w-e", 1.0, 6.0, (W, E))
    a = go([BorderModel(P6d(wars=(war,)))], state(west=10.0, east=50.0), years=8.0)
    b = go(
        [BorderModel(P6d(wars=(war,), peace_hazard_form="information"))],
        state(west=10.0, east=50.0),
        years=8.0,
    )
    assert [(e.t, e.kind, e.summary) for e in a.log.events] == [
        (e.t, e.kind, e.summary) for e in b.log.events
    ]


def test_the_cost_of_war_is_the_next_year_s_not_the_sunk_one() -> None:
    """§13.11: ``c = r ΔW Y / (fitness v)``: the expected weariness gain of the next year
    (the last war year's), not the accumulated exhaustion, over the stake's value."""
    war = War("w-e", 1.0, 30.0, (W, E))

    def costs(**kw: Any) -> dict[float, tuple[float, float]]:
        p = informed(wars=(war,), peace_hazard=0.0, collapse_exhaustion=2.0, **kw)
        model = BorderModel(p)
        sim = go([model, PolitySystem()], state(), years=6.0)
        rows = sim.recorder.rows("war_beliefs")
        gains = exhaustion_rows(sim)
        out = {r["t"]: (r["cost_a"], r["cost_b"]) for r in rows}
        # weariness keeps growing, the cost follows the yearly gain, not the sum
        ws = [gains[(t, str(W))]["weariness"] for t in sorted(out)]
        assert ws == sorted(ws)
        return out

    base = costs()
    assert base
    assert all(c > 0.0 for v in base.values() for c in v)
    half = costs(discount_rate=0.03)
    for t, (ca, cb) in base.items():
        assert half[t][0] == pytest.approx(ca / 2.0)
        assert half[t][1] == pytest.approx(cb / 2.0)


def test_costs_paid_raise_the_demand_and_a_new_ruler_forgets_them() -> None:
    from eranshahr.systems.border_model import PEACE_HAZARDS, PeaceTerms

    h = PEACE_HAZARDS["information"]
    open_ = PeaceTerms(0.1, 0.1, 0.1, 0.1, 0.0, 2.0, 1.0, 0.6, 0.5, 0.1, 0.1)
    assert h(open_) == pytest.approx(1.0)
    assert h(replace(open_, sunk_a=0.1, sunk_b=0.05)) == 0.0  # paid costs close the range

    war = War("w-e", 1.0, 30.0, (W, E))

    def paid(**kw: Any) -> list[dict[str, Any]]:
        p = informed(wars=(war,), peace_hazard=0.0, collapse_exhaustion=2.0, **kw)
        sim = go([BorderModel(p), PolitySystem()], state(), years=8.0)
        return sorted(sim.recorder.rows("war_beliefs"), key=lambda r: r["t"])

    rows = paid()
    ds = [r["paid_a"] for r in rows]
    assert ds[-1] > ds[0] >= 0.0
    assert ds == sorted(ds)
    assert all(d <= 0.25 for d in ds)  # saturates at κ
    assert all(r["paid_a"] == 0.0 for r in paid(sunk_commitment=0.0))
    # a succession crisis (a new ruler) starts the count again
    shaken = paid(cohesion=True, crisis_rate=1e3, crisis_years=1.0, secession_rate=0.0)
    ds = [r["paid_a"] for r in shaken]
    assert any(b < a for a, b in itertools.pairwise(ds))


def test_reputation_raises_the_stake_of_a_side_with_other_frontiers() -> None:
    """§13.13: W also borders R (its unit SW): conceding to E puts that frontier at
    risk, so W's stake is larger and each year of war costs it less of it; E has no other
    frontier off the front."""
    own = {NW: W, SW: W, NE: E, SE: R}
    recs = {W: PolityRecord(W, PROPS), E: PolityRecord(E, PROPS), R: PolityRecord(R, PROPS)}
    start = PolityState(layer(), own, own, recs)
    war = War("w-e", 1.0, 30.0, (W, E))

    def rows(rho: float) -> dict[float, dict[str, Any]]:
        p = informed(wars=(war,), peace_hazard=0.0, reputation_weight=rho)
        sim = go([BorderModel(p), PolitySystem()], start, years=4.0)
        return {r["t"]: r for r in sim.recorder.rows("war_beliefs")}

    off, on = rows(0.0), rows(1.0)
    assert off
    for t, r in off.items():
        assert on[t]["cost_a"] < r["cost_a"]
        assert on[t]["cost_b"] == pytest.approx(r["cost_b"])


def test_a_parent_with_restless_provinces_fights_a_secession_harder() -> None:
    """§13.13 (Walter 2006): the parent's stake in a civil war counts its other units by
    their own propensity to secede; the rebels' stake is their whole polity."""

    def rows(rho: float, seed: int) -> list[dict[str, Any]]:
        p = informed(
            cohesion=True,
            crisis_rate=1e3,
            secession_rate=5.0,
            crisis_years=30.0,
            peace_hazard=0.0,
            reputation_weight=rho,
            one_revolt_per_crisis=False,  # several rebel polities: restless provinces left
        )
        far = cities(("cap", (5_000.0, 5_000.0), 1000.0))
        recs = {W: PolityRecord(W, PROPS, capital=feature_id("city", "cap"))}
        own = {NW: W, SW: W, NE: W, SE: W}
        start = PolityState(layer(), own, own, recs)
        sim = go(
            [_Shaken(p), PolitySystem()], start, years=3.0, seed=seed, features={"cities": far}
        )
        return sorted(
            (r for r in sim.recorder.rows("war_beliefs") if "civil war" in r["war"]),
            key=lambda r: (r["t"], r["war"]),
        )

    lower = False
    for seed in range(16):  # the secessions differ by seed: some leave restless provinces
        off, on = rows(0.0, seed), rows(1.0, seed)
        assert [(r["t"], r["war"]) for r in on] == [(r["t"], r["war"]) for r in off]
        pairs = list(zip(off, on, strict=True))
        assert all(b["cost_a"] <= a["cost_a"] + 1e-12 for a, b in pairs)
        assert all(b["cost_b"] == pytest.approx(a["cost_b"]) for a, b in pairs)
        lower = lower or any(b["cost_a"] < a["cost_a"] for a, b in pairs)
    assert lower


# -- campaigns and battle losses (A, §13.14) ------------------------------------------


def test_a_weaker_army_declines_battle_when_it_can() -> None:
    war = War("w-e", 1.0, 8.0, (W, E))
    declined = battles = 0
    for seed in range(6):
        sim = go(
            [BorderModel(armies_only(wars=(war,)))],
            state(west=1000.0, east=5000.0),
            years=8.0,
            seed=seed,
        )
        for e in events(sim, "battle_declined"):
            declined += 1
            c = causes_of(e)
            assert c["pi"] >= c["seek_battle"]  # the stronger sought it
            assert str(W) in e.summary.split(" declines")[0]  # the weaker declined
        battles += len(events(sim, "battle"))
        for e in events(sim, "battle"):
            assert causes_of(e)["pi"] >= 0.6 or causes_of(e)["pi"] <= 0.4
    assert declined
    assert battles  # a weaker army is caught at last (its capital, or nowhere to go)


def test_the_dispersed_come_back_and_sieges_cost_disease() -> None:
    seen: list[dict[Any, tuple[float, float]]] = []

    class Spy(BorderModel):
        def _army_campaigns(self, ctx: Any, state: Any) -> Any:
            out = super()._army_campaigns(ctx, state)
            seen.append({k[1]: (a.condition, a.dispersed) for k, a in self._armies.items()})
            return out

    war = War("w-e", 1.0, 8.0, (W, E))
    sim = go([Spy(armies_only(wars=(war,)))], state(west=10.0, east=5000.0), years=8.0)
    battles = events(sim, "battle")
    assert battles
    c = causes_of(battles[0])
    assert c["battle_dispersal"] == pytest.approx(0.15)
    assert c["battle_loss_loser"] == pytest.approx(0.15)
    # a beaten army has men dispersed; by the next campaign they are back
    k = next(i for i, year in enumerate(seen) if year.get(W, (1.0, 0.0))[1] > 0)
    cond, disp = seen[k][W]
    assert disp > 0
    back = min(1.0, cond + disp + 1.0 / 2.0)  # army_recovery_years
    nxt = seen[k + 1][W][0]
    assert nxt <= back + 1e-12
    assert nxt >= min(back, 1.0) * (1.0 - 0.15 - 0.15) - 1e-12  # unless beaten again


def test_a_siege_year_costs_the_besieger_disease() -> None:
    forts = cities(("ne_fort", (75_000.0, 75_000.0), 1000.0))
    war = War("w-e", 0.0, 40.0, (W, E))
    base = armies_only(
        wars=(war,),
        fortresses=(feature_id("city", "ne_fort"),),
        exhaustion=True,
        peace_hazard=0.0,
        collapse_exhaustion=2.0,
    )

    def casualties(**kw: Any) -> float:
        sim = go(
            [BorderModel(replace(base, **kw))],
            state(west=1e9, east=1.0),
            years=4.0,
            features={"cities": forts},
        )
        rows = exhaustion_rows(sim).items()
        return float(sum(r["casualties"] for (t, pol), r in rows if pol == str(W)))

    assert casualties() > casualties(siege_loss=0.0)


def test_the_armies_table_is_a_diagnostic_only() -> None:
    war = War("w-e", 1.0, 8.0, (W, E))
    plain = go([BorderModel(armies_only(wars=(war,)))], state(west=1000.0, east=5000.0), years=8.0)
    seen = go(
        [BorderModel(replace(armies_only(wars=(war,)), army_table=True))],
        state(west=1000.0, east=5000.0),
        years=8.0,
    )
    assert "armies" not in plain.recorder.names
    for table in ("borders", "polity", "war_exhaustion"):
        assert seen.recorder.rows(table) == plain.recorder.rows(table)
    assert [e.summary for e in seen.log.events] == [e.summary for e in plain.log.events]
    rows = seen.recorder.rows("armies")
    assert {r["side"] for r in rows} == {str(W), str(E)}
    for r in rows:
        trail = r["trail"].split(";")
        assert trail[-1] == r["unit"]  # the trail ends where the army is
        assert 0.0 <= r["condition"] <= 1.0
    assert any(len(r["trail"].split(";")) > 1 for r in rows)  # armies march


# -- truce and renewal (§13.15) --------------------------------------------------------


def renewals(sim: Any) -> list[Any]:
    return [e for e in events(sim, "war") if e.system == "borders"]


def test_a_truce_can_fail_and_the_renewed_war_is_the_model_s() -> None:
    war = War("w-e", 1.0, 3.0, (W, E))
    # one occupation at most: both sides keep land, so their camps touch (§13.27)
    p = NoArmies(wars=(war,), renewal_hazard=5.0, peace_hazard=0.0, max_occupations=1)
    sim = go([BorderModel(p)], state(west=1e3, east=1e3), years=12.0)
    (first, *_) = renewals(sim)
    treaties = events(sim, "treaty")
    assert treaties[0].t == 3.0
    assert first.t > treaties[0].t
    assert first.caused_by == (treaties[0].id,)
    assert first.summary.startswith("w-e renewal ")
    c = {k.name: k for k in first.causes}
    assert c[first.summary.split(":", 1)[0]].provenance[0].chain[0].kind is SourceKind.MODEL
    v = causes_of(first)
    h = (
        5.0
        * math.exp(abs(v["strength shift"]) + v["unsettled"] - v["years since the peace"] / 10.0)
        * next(x for k, x in v.items() if k.startswith("fitness "))
    )
    assert v["renewal hazard"] == pytest.approx(h)
    # the renewed war is fought and ends in a peace of the model's own
    later = [e for e in treaties if "renewal" in e.summary]
    assert later
    src = later[0].causes[0].provenance[0].chain[0]
    assert src.kind is SourceKind.MODEL
    # keyed: the same seed renews in the same year; without the mechanism, never
    again = go([BorderModel(p)], state(west=1e3, east=1e3), years=12.0)
    assert [e.t for e in renewals(again)] == [e.t for e in renewals(sim)]
    p_off = replace(p, renewal=False, renewal_hazard=0.03)  # the default: inert values error
    off = go([BorderModel(p_off)], state(west=1e3, east=1e3), years=12.0)
    assert not renewals(off)
    assert len(events(off, "treaty")) == 1
    zero = go([BorderModel(replace(p, renewal_hazard=0.0))], state(west=1e3, east=1e3), years=12.0)
    assert not renewals(zero)


def test_a_renewed_war_brings_war_pressure() -> None:
    from eranshahr.systems import WarParams, WarSystem

    war = War("w-e", 1.0, 3.0, (W, E))
    p = NoArmies(wars=(war,), renewal_hazard=5.0, peace_hazard=0.0, max_occupations=1)
    seen: dict[float, float] = {}

    class Spy(WarSystem):
        def run(self, ctx: Any) -> Any:
            out = super().run(ctx)
            seen[ctx.t] = float(np.max(out["war_pressure"]))
            return out

    sim = go(
        [BorderModel(p), PolitySystem(), Spy(WarParams((war,)))],
        state(west=1e3, east=1e3),
        years=12.0,
    )
    first = renewals(sim)[0]
    assert seen[first.t] > 0
    assert seen[3.0] == 0.0 or first.t == 3.0  # the truce year: no war
    # the war system logs no hook event for it (the border model's is the one)
    assert [e.t for e in events(sim, "war") if e.system != "borders"] == [1.0]


def test_a_hook_that_starts_during_a_renewal_takes_it_over() -> None:
    w1 = War("w1", 1.0, 2.0, (W, E))
    w2 = War("w2", 5.0, 9.0, (W, E))
    p = NoArmies(
        wars=(w1, w2),
        renewal_hazard=50.0,
        renewal_decay_years=1e6,
        peace_hazard=0.0,
        max_occupations=1,
    )
    sim = go([BorderModel(p)], state(west=1e3, east=5e3), years=10.0)
    (merged,) = events(sim, "war_merged")
    assert merged.t == 5.0
    renewed = renewals(sim)
    assert renewed
    assert renewed[0].t < 5.0
    name = renewed[0].summary.split(":", 1)[0]
    assert merged.summary.startswith(f"{name} goes on as w2")
    # the renewal ends without a treaty of its own; w2 ends in one
    treaties = [war_of(e) for e in events(sim, "treaty")]
    assert name not in treaties
    assert "w2" in treaties
    assert sim.state["wars_ended"].value[name] == 5.0


def test_a_truce_fails_only_while_the_camps_touch() -> None:
    # §13.27: the east takes every unit of the (external) west; the two camps no longer
    # touch, so the truce is never drawn, though it stays and ages (a row a year)
    war = War("w-e", 1.0, 3.0, (W, E))
    p = NoArmies(wars=(war,), renewal_hazard=5.0, peace_hazard=0.0)
    sim = go([BorderModel(p)], state(west=1e3, east=1e3), years=12.0)
    assert not renewals(sim)
    rows = sim.recorder.rows("war_renewal")
    assert [r["t"] for r in rows] == [float(t) for t in range(4, 12)]
    assert {r["contact"] for r in rows} == {"none"}
    assert all(math.isnan(r["draw"]) and not r["started"] for r in rows)
    # in contact: the draw is the keyed one, recorded with the contact of the decision
    p1 = replace(p, max_occupations=1)
    sim1 = go([BorderModel(p1)], state(west=1e3, east=1e3), years=12.0)
    first = renewals(sim1)[0]
    row = next(r for r in sim1.recorder.rows("war_renewal") if r["started"])
    assert row["t"] == first.t
    assert row["contact"] == "land"
    assert causes_of(first)["draw"] == row["draw"]
    assert next(c.detail for c in first.causes if c.name == "contact") == "land"


def test_contact_of_two_camps() -> None:
    # R, a client of E, holds the east: W touches R directly and E's camp through it
    own = {NW: W, SW: W, NE: R, SE: R}
    recs = {x: PolityRecord(x, PROPS) for x in (W, E, R)}
    st = PolityState(layer(), own, own, recs, relations=(Relation("client", R, E, 0.0),))
    bm = BorderModel(NoArmies())
    assert bm._contact(st, 1.0, W, R) == "land"
    assert bm._contact(st, 1.0, W, E) == "vassal"
    assert bm._contact(st, 1.0, R, E) == "same camp"
    # the relation over: E holds nothing and touches no one
    assert bm._contact(st, 5.0, W, E) == "vassal"  # (the cached year 1 is not reused)
    late = PolityState(layer(), own, own, recs, relations=(Relation("client", R, E, 0.0, 2.0),))
    assert bm._contact(late, 3.0, W, E) == "none"
    assert bm._contact(late, 3.0, W, R) == "land"


def test_onset_rows_record_the_contact() -> None:
    sim = go([BorderModel(onset())], state(west=1e3, east=1e3), years=6.0)
    rows = onset_rows(sim)
    assert rows
    assert {r["contact"] for r in rows} <= {"land", "vassal"}
    for e in onsets(sim):
        assert next(c.detail for c in e.causes if c.name == "contact") in ("land", "vassal")


def war_of(treaty: Any) -> str:
    return str(treaty.summary).split("peace ending ", 1)[1].split(": ", 1)[0]


def test_civil_wars_leave_no_truce() -> None:
    p = NoArmies(
        crisis_rate=1e3,
        secession_rate=5.0,
        crisis_years=2.0,
        peace_hazard=5.0,
        renewal_hazard=50.0,
    )
    far = cities(("cap", (5_000.0, 5_000.0), 1000.0))
    recs = {W: PolityRecord(W, PROPS, capital=feature_id("city", "cap"))}
    own = {NW: W, SW: W, NE: W, SE: W}
    sim = go(
        [_Shaken(p), PolitySystem()],
        PolityState(layer(), own, own, recs),
        years=10.0,
        features={"cities": far},
    )
    assert any("civil war" in e.summary for e in events(sim, "treaty"))
    assert not renewals(sim)


# -- war onset (§13.16) ----------------------------------------------------------------


def onset(**kw: Any) -> BorderModelParams:
    """The model with war onset and no hooks (the onset hazard high, so wars start)."""
    return NoArmies(**{"onset": True, "onset_hazard": 0.5, **kw})


def onset_rows(sim: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = sim.recorder.rows("war_onset")
    return rows


def onsets(sim: Any) -> list[Any]:
    return [e for e in events(sim, "war") if e.system == "borders" and "(onset" in e.summary]


def test_onset_starts_wars_of_the_model_s_own_with_keyed_draws() -> None:
    p = onset()
    sim = go([BorderModel(p)], state(west=1e3, east=1e3), years=12.0)
    first, *_ = onsets(sim)
    c = {k.name: k for k in first.causes}
    assert c[first.summary.split(":", 1)[0]].provenance[0].chain[0].kind is SourceKind.MODEL
    rows = onset_rows(sim)
    fired = [r for r in rows if r["started"]]
    assert [r["t"] for r in fired] == [e.t for e in onsets(sim)]
    assert all(r["initiator"] in (r["a"], r["b"]) for r in fired)
    assert all(not r["started"] for r in rows if not r["draw"] < 1.0 - math.exp(-r["hazard"]))
    # the war is fought and ends in a peace of the model's own
    later = [e for e in events(sim, "treaty") if "war of" in e.summary]
    assert later
    assert later[0].causes[0].provenance[0].chain[0].kind is SourceKind.MODEL
    # keyed: the same seed starts the same wars; off by default, no wars and no rows
    again = go([BorderModel(p)], state(west=1e3, east=1e3), years=12.0)
    assert [(e.t, e.summary) for e in onsets(again)] == [(e.t, e.summary) for e in onsets(sim)]
    off = go([BorderModel(NoArmies())], state(west=1e3, east=1e3), years=12.0)
    assert not events(off, "war")
    assert not onset_rows(off)


def test_the_onset_hazard_is_the_product_of_its_terms() -> None:
    sim = go([BorderModel(onset(onset_hazard=0.01))], state(west=1e3, east=1e3), years=6.0)
    for r in onset_rows(sim):
        weak = r["weakness_a"] + r["weakness_b"]
        h = (
            0.01
            * (r["length_km"] / 1000.0)
            * math.exp(-0.6 * abs(2.0 * r["balance"] - 1.0))
            * math.exp(abs(r["shift"]) + 2.93 * r["rivalry"])
            * math.exp(max(r["claims_a"], r["claims_b"]) + math.log(2.0) * weak)
            * math.exp(math.log(1.14) * max(r["food_a"], r["food_b"]))
            * math.exp(math.log(2.0) * r["steppe"])
            * max(r["fitness_a"], r["fitness_b"])
        )
        assert r["hazard"] == pytest.approx(h)
    # the W-E frontier is the line x = 50 km, 100 km long; the same rain on both sides
    r = onset_rows(sim)[0]
    assert r["length_km"] == pytest.approx(100.0)
    assert r["steppe"] == 0.0


def test_an_onset_term_left_out_is_neutral() -> None:
    none = onset(onset_hazard=0.01, onset_terms=frozenset())
    sim = go([BorderModel(none)], state(west=1e3, east=1e3), years=6.0)
    assert [r["hazard"] for r in onset_rows(sim)] == pytest.approx([0.01] * len(onset_rows(sim)))
    length = onset(onset_hazard=0.01, onset_terms=frozenset({"length"}))
    sim = go([BorderModel(length)], state(west=1e3, east=1e3), years=3.0)
    assert onset_rows(sim)[0]["hazard"] == pytest.approx(0.01 * 0.1)
    with pytest.raises(ValueError, match="unknown onset terms"):
        BorderModelParams(onset_terms=frozenset({"raids"}))


def test_the_hungry_side_is_the_likelier_initiator() -> None:
    p = onset(onset_hazard=1e-6, onset_terms=frozenset({"food"}))
    init_ = init(state(west=1e3, east=1e3))
    phi = np.ones(MESH.n_nodes)
    phi[MESH.nodes[:, 0] < H - 1.0] = 0.4  # the west: d = 1 - 0.4 / 0.8 = 0.5
    init_["food_ratio"] = phi
    world = make_world(MESH)
    sim = run(world, [BorderModel(p)], init_, years=4.0)
    r = onset_rows(sim)[-1]
    assert (r["a"], r["b"]) == (str(E), str(W))  # by id
    assert r["food_b"] > 5.0
    assert r["food_a"] < r["food_b"] / 5.0
    assert r["hazard_ba"] > r["hazard_ab"]
    assert r["hazard"] == pytest.approx(1e-6 * math.exp(math.log(1.14) * r["food_b"]))


def test_the_steppe_term_is_the_gap_in_pastoral_shares_and_zero_without_rain_data() -> None:
    from eranshahr.layers.base import ConstantLayer, FunctionLayer
    from eranshahr.layers.layerset import LayerSet
    from eranshahr.state.world import World

    p = onset(onset_hazard=1e-6, onset_terms=frozenset({"steppe"}))
    dry_west = FunctionLayer("precipitation", lambda t, xy: np.where(xy[:, 0] < H, 200.0, 600.0))
    sim = run(make_world(MESH, layers=(dry_west,)), [BorderModel(p)], init(state()), years=3.0)
    r = onset_rows(sim)[0]
    assert r["steppe_data"] is True
    assert r["steppe"] == pytest.approx(1.0, abs=0.05)
    assert r["hazard"] == pytest.approx(1e-6 * math.exp(math.log(2.0) * r["steppe"]))
    # no precipitation layer (no CHELSA bio12): N is 0, and the table says so
    layers = LayerSet.of(ConstantLayer("temperature", 18.0), ConstantLayer("land_fraction", 1.0))
    sim = run(World(MESH, layers, {}, ()), [BorderModel(p)], init(state()), years=3.0)
    r = onset_rows(sim)[0]
    assert r["steppe_data"] is False
    assert r["steppe"] == 0.0


def test_rivalry_is_the_decayed_share_of_years_at_war() -> None:
    # the years of a war before the start count, decayed to the start, then decay on
    past = War("old war", -21.0, -10.0, (W, E))
    p = onset(onset_hazard=1e-6, onset_terms=frozenset({"rivalry"}), onset_history=(past,))
    sim = go([BorderModel(p)], state(west=1e3, east=1e3), years=3.0)
    share = math.exp(-10.0 / 50.0) - math.exp(-21.0 / 50.0)
    for r in onset_rows(sim):
        assert r["rivalry"] == pytest.approx(share * math.exp(-r["t"] / 50.0))
    # a war of the model's: each year at war adds (1 - e^(-1/50)) of the way to 1
    war = War("w-e", 0.0, 3.0, (W, E))
    p = onset(onset_hazard=1e-6, onset_terms=frozenset({"rivalry"}), wars=(war,), max_occupations=0)
    sim = go([BorderModel(p)], state(west=1e3, east=1e3), years=8.0)
    rows = onset_rows(sim)
    assert rows
    assert min(r["t"] for r in rows) >= 3.0
    at_war = 1.0 - math.exp(-3.0 / 50.0)  # the years 0, 1 and 2
    for r in rows:
        assert r["rivalry"] == pytest.approx(at_war * math.exp(-(r["t"] - 2.0) / 50.0))
    assert all(0.0 <= r["rivalry"] <= 1.0 for r in rows)


def test_the_frontier_length_factor_is_capped() -> None:
    p = onset(onset_hazard=0.01, onset_terms=frozenset({"length"}), onset_length=10_000.0)
    sim = go([BorderModel(p)], state(west=1e3, east=1e3), years=3.0)
    r = onset_rows(sim)[0]
    assert r["length_km"] == pytest.approx(100.0)  # 10 L_0
    assert r["hazard"] == pytest.approx(0.01 * 3.0)
    wide = replace(p, onset_length_cap=20.0)
    sim = go([BorderModel(wide)], state(west=1e3, east=1e3), years=3.0)
    assert onset_rows(sim)[0]["hazard"] == pytest.approx(0.01 * 10.0)


def test_a_gateway_borders_the_holders_of_its_entry_units() -> None:
    own = {NW: E, SW: E, NE: E, SE: E}
    p = onset(
        onset_hazard=1e-6,
        entries=((W, (NW, SW)),),
        gateways=((W, 0.0),),
    )
    sim = go([BorderModel(p)], state(west=1e3, east=1e3, owner=own), years=3.0)
    r = onset_rows(sim)[0]
    assert {r["a"], r["b"]} == {str(W), str(E)}
    # NW and SW: 200 km of perimeter less the 100 km they share with E's other units
    assert r["length_km"] == pytest.approx(200.0)


# -- projection: the field share and winter quarters (§13.17) -------------------------


def test_the_field_share_scales_the_costs_of_a_war_year_not_its_contests() -> None:
    war = War("w-e", 1.0, 6.0, (W, E))
    base = NoArmies(wars=(war,), armies=True, peace_hazard=0.0)
    full = go([BorderModel(base)], state(west=1e3, east=2e3), years=6.0)
    part = go([BorderModel(replace(base, field_share=0.2))], state(west=1e3, east=2e3), years=6.0)
    assert owners(part) == owners(full)  # equal shares: the same contests
    cas = {(r["t"], r["polity"]): r["casualties"] for r in full.recorder.rows("war_exhaustion")}
    rows = [r for r in part.recorder.rows("war_exhaustion") if r["casualties"] > 0]
    assert rows
    for r in rows:  # exactly in the first year; later the lighter weariness keeps more men
        tol = 1e-9 if r["t"] == 1.0 else 0.05
        assert r["casualties"] == pytest.approx(0.2 * cas[(r["t"], r["polity"])], rel=tol)
    # a polity's own field_share overrides the parameter
    own = state(west=1e3, east=2e3)
    recs = {
        pid: PolityRecord(pid, {**rec.properties, "field_share": 0.2}, external=rec.external)
        for pid, rec in own.polities.items()
    }
    own = PolityState(own.units, own.owner, own.controller, recs)
    prop = go([BorderModel(base)], own, years=6.0)
    assert [r["casualties"] for r in prop.recorder.rows("war_exhaustion")] == pytest.approx(
        [r["casualties"] for r in part.recorder.rows("war_exhaustion")]
    )


def test_armies_go_back_to_winter_quarters_in_their_own_land() -> None:
    war = War("w-e", 1.0, 8.0, (W, E))
    p = armies_only(wars=(war,), army_table=True, winter_quarters=True)
    sim = go([BorderModel(p)], state(west=10.0, east=5000.0), years=8.0)
    rows = [r for r in sim.recorder.rows("armies") if r["side"] == str(E)]
    o = owners(sim)
    away = [r for r in rows if o[r["t"]][r["unit"]][0] != str(E)]
    assert away  # E's army ends campaigns in W's land ...
    for r in away:
        nxt = next((q for q in rows if q["t"] == r["t"] + 1.0), None)
        if nxt is not None:  # ... and starts the next one from its own
            start = nxt["trail"].split(";")[0]
            assert o[r["t"]][start][0] == str(E)
    stay = go([BorderModel(replace(p, winter_quarters=False))], state(west=10.0, east=5000.0))
    rows = [r for r in stay.recorder.rows("armies") if r["side"] == str(E)]
    starts = [q["trail"].split(";")[0] for q in rows[1:]]
    assert any(
        owners(stay)[q["t"] - 1.0][u][0] != str(E) for q, u in zip(rows[1:], starts, strict=True)
    )


def test_the_will_to_make_peace_counts_the_weariness_of_this_war() -> None:
    first, second = War("a", 1.0, 5.0, (W, E)), War("b", 6.0, 9.0, (W, E))
    p = NoArmies(  # weariness from the war years only, so no side collapses
        wars=(first, second),
        peace_hazard=0.0,
        war_weariness=True,
        renewal=False,
        campaign_attrition=0.0,
        occupation_weariness=0.0,
        fiscal_weariness=0.0,
    )
    model = BorderModel(p)
    go([model], state(west=1e3, east=1e3), years=8.0)
    for side in (W, E):
        assert model.war_exhaustion(side, "a") > model.war_exhaustion(side, "b") > 0.0
        # the polity's weariness carries the first war into the second
        assert model.exhaustion(side) > model.war_exhaustion(side, "b")
    off = BorderModel(replace(p, war_weariness=False))
    go([off], state(west=1e3, east=1e3), years=8.0)
    assert off.war_exhaustion(W, "a") == 0.0
    assert off.exhaustion(W) == pytest.approx(model.exhaustion(W))


def test_material_exhaustion_has_no_war_year_term_and_the_war_takes_it() -> None:
    war = War("w-m", 1.0, 5.0, (W, E))
    p = NoArmies(  # the war years only: the material exhaustion stays 0
        wars=(war,),
        peace_hazard=0.0,
        war_weariness=True,
        material_exhaustion=True,
        war_year_weariness=0.01,
        campaign_attrition=0.0,
        occupation_weariness=0.0,
        fiscal_weariness=0.0,
    )
    model = BorderModel(p)
    go([model], state(west=1e3, east=1e3), years=4.0)
    for side in (W, E):
        assert model.exhaustion(side) == 0.0
        assert model.war_exhaustion(side, "w-m") == pytest.approx(1 - np.exp(-0.03))
    with pytest.raises(ValueError, match="material_exhaustion"):
        NoArmies(material_exhaustion=True)


class _Tired(BorderModel):
    """A border model whose polities' exhaustion is fixed from year ``from_t``: ``tired``
    maps polity -> X (0 before)."""

    def __init__(
        self, params: BorderModelParams, tired: dict[Any, float], from_t: float = 0.0
    ) -> None:
        super().__init__(params)
        self.tired, self.from_t, self.now = tired, from_t, 0.0

    def model_changes(self, ctx: Any, state: PolityState) -> list[Any]:
        self.now = ctx.t
        return super().model_changes(ctx, state)

    def exhaustion(self, polity: Any) -> float:
        return self.tired.get(polity, 0.0) if self.now >= self.from_t else 0.0


def _collapsed(sim: Any) -> str:
    (treaty,) = events(sim, "treaty")
    return str(next(c for c in treaty.causes if c.name == "collapse").detail)


def test_only_a_losing_side_collapses() -> None:
    war = War("w-c", 1.0, 30.0, (W, E))
    p = NoArmies(wars=(war,), peace_hazard=0.0, renewal=False)
    lose = replace(p, collapse_when_losing=True)
    # the east overruns the west, then both are exhausted, the east the more: its war
    # score (the front held, less half the exhaustion difference) stays positive
    tired = {W: 0.9, E: 0.95}
    sim = go([_Tired(p, tired, from_t=4.0)], state(west=1.0, east=1e4), years=8.0)
    assert _collapsed(sim).startswith(str(E))  # exhaustion alone: the more exhausted
    sim = go([_Tired(lose, tired, from_t=4.0)], state(west=1.0, east=1e4), years=8.0)
    assert _collapsed(sim).startswith(str(W))  # the loser, not the exhausted winner
    with pytest.raises(ValueError, match="need bargaining"):
        NoArmies(collapse_when_losing=True, bargaining=False)


def test_the_winner_takes_the_war_score_too() -> None:
    war = War("w-s", 1.0, 30.0, (W, E))
    # no exhaustion: only the war score makes a side willing
    p = NoArmies(wars=(war,), peace_hazard=1e3, renewal=False)
    sim = go([_Tired(p, {})], state(west=1.0, east=1e4), years=8.0)
    assert not events(sim, "treaty")  # the winner is never willing (loser-only score)
    sim = go([_Tired(replace(p, winner_score=True), {})], state(west=1.0, east=1e4), 8.0)
    (treaty,) = events(sim, "treaty")
    assert "early peace" in treaty.summary


# -- one revolt per crisis (§13.18) -----------------------------------------------------


def test_a_crisis_raises_one_rebellion() -> None:
    p = NoArmies(crisis_rate=1e3, secession_rate=1e3, crisis_years=3.0)
    sim = go([_Shaken(p), PolitySystem()], state(), years=6.0)
    sec = events(sim, "secession")
    assert sec
    by_crisis: dict[Any, set[str]] = {}
    for e in sec:
        by_crisis.setdefault(e.caused_by[0], set()).add(e.region)
    assert all(len(r) == 1 for r in by_crisis.values())  # one pretender per crisis
    # after the rebels are beaten or settled, the crisis raises no other revolt
    for crisis, (rebel,) in by_crisis.items():
        peace = [e for e in events(sim, "treaty") if f"civil war {rebel}" in e.summary]
        if peace:
            later = [e for e in sec if e.caused_by[0] == crisis and e.t > peace[0].t]
            assert not later


# -- §13.21: the war's weariness in the terms, inert settings, civil wars, capitals ----


def test_the_war_s_weariness_shrinks_the_demands() -> None:
    from eranshahr.systems.border_model import PeaceTerms, information_hazard, weary_limits

    assert weary_limits(0.6, 0.4, 0.0, 0.0) == (0.6, 0.4)  # exactly unchanged
    lo, hi = weary_limits(0.6, 0.4, 0.5, 0.5)
    assert lo == pytest.approx(0.3)
    assert hi == pytest.approx(0.7)
    assert weary_limits(-0.1, 1.2, 0.9, 0.9) == (-0.1, 1.2)  # who asks nothing stays
    terms = PeaceTerms(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, expect_a=0.6, expect_b=0.4)
    assert information_hazard(terms) == 0.0  # beliefs apart: no range
    assert information_hazard(replace(terms, weary_a=0.5, weary_b=0.5)) == 1.0


def test_settings_without_effect_are_errors() -> None:
    info: dict[str, Any] = {"peace_hazard_form": "information"}
    with pytest.raises(ValueError, match="winner_score"):
        BorderModelParams(**info, winner_score=True)
    with pytest.raises(ValueError, match="war_weariness_terms"):
        BorderModelParams(**info, war_weariness=True)  # the hazard would not read it
    BorderModelParams(**info, war_weariness=True, war_weariness_terms=True)
    BorderModelParams(**info, material_exhaustion=True)  # no political weariness needed
    with pytest.raises(ValueError, match="material_exhaustion needs war_weariness"):
        BorderModelParams(material_exhaustion=True)  # product: the peace reads it
    with pytest.raises(ValueError, match="war_weariness_terms"):
        BorderModelParams(war_weariness=True, war_weariness_terms=True)  # product
    with pytest.raises(ValueError, match="belief_bias"):
        BorderModelParams(belief_bias=1.0)
    with pytest.raises(ValueError, match="capitals"):
        BorderModelParams(capitals=((W, feature_id("city", "a"), 0.0),))
    with pytest.raises(ValueError, match="civil_war_pressure"):
        BorderModelParams(cohesion=False, civil_war_pressure=True)
    with pytest.raises(ValueError, match="max_occupations"):
        BorderModelParams(max_occupations=1)  # field armies take no per-unit count


def test_the_weariness_in_stake_units_counts_the_paid_costs_once() -> None:
    terms: dict[str, Any] = {
        "peace_hazard_form": "information",
        "war_weariness": True,
        "war_weariness_terms": True,
    }
    with pytest.raises(ValueError, match="sunk_commitment must be 0"):
        BorderModelParams(**terms, weariness_stake=True)  # the paid costs counted twice
    BorderModelParams(**terms, weariness_stake=True, sunk_commitment=0.0)
    with pytest.raises(ValueError, match="weariness_stake"):
        BorderModelParams(peace_hazard_form="information", weariness_stake=True)
    with pytest.raises(ValueError, match="whole_polity_shares"):
        BorderModelParams(exhaustion=False, whole_polity_shares=True)


def test_the_occupied_share_of_a_polity_partly_outside_is_of_the_whole() -> None:
    war = War("w-e", 1.0, 8.0, (W, E))

    def occupied(whole: bool) -> float:
        p = NoArmies(
            wars=(war,), peace_hazard=0.0, collapse_exhaustion=2.0, whole_polity_shares=whole
        )
        sim = go([BorderModel(p), PolitySystem()], state(west=50.0, east=1e4), years=4.0)
        rows = exhaustion_rows(sim)
        return float(sum(rows[(t, str(W))]["occupied_share"] for t in (1.0, 2.0, 3.0)))

    part, whole = occupied(False), occupied(True)
    assert part > 0  # the west is overrun
    assert 0 < whole < part  # its soldiers outside the area are a part of it not occupied


def test_the_field_army_s_cost_and_a_losing_war_tire() -> None:
    with pytest.raises(ValueError, match="field_cost"):
        BorderModelParams(field_cost=2.0)  # needs fiscal_field
    with pytest.raises(ValueError, match="fiscal_field"):
        NoArmies(fiscal_field=True)  # the field share is the armies'
    with pytest.raises(ValueError, match="losing_weariness"):
        BorderModelParams(losing_weariness=1.0)  # needs war_weariness
    war = War("w-e", 1.0, 8.0, (W, E))
    p = BorderModelParams(wars=(war,), peace_hazard=0.0, collapse_exhaustion=2.0)
    on = replace(p, fiscal_field=True)
    sim = go([BorderModel(on), PolitySystem()], state(), years=4.0)
    burden = [r["burden"] for r in sim.recorder.rows("war_exhaustion") if r["at_war"]]
    assert burden
    assert all(b >= 0 for b in burden)  # a cost, not a noisy change of a level
    assert any(b > 0 for b in burden)

    def weary(beta: float) -> tuple[float, float]:
        q = NoArmies(
            wars=(war,),
            peace_hazard=0.0,
            collapse_exhaustion=2.0,
            war_weariness=True,
            material_exhaustion=True,
            losing_weariness=beta,
        )
        bm = BorderModel(q)
        go([bm, PolitySystem()], state(west=1.0, east=1e4), years=4.0)
        return bm.war_exhaustion(W, "w-e"), bm.war_exhaustion(E, "w-e")

    (w0, e0), (w1, e1) = weary(0.0), weary(1.0)
    assert w1 > w0  # the overrun west tires faster
    assert e1 == pytest.approx(e0)  # the winning east does not


def test_civil_wars_bring_war_pressure() -> None:
    from eranshahr.systems import WarParams, WarSystem

    def civil(on: bool) -> list[dict[str, Any]]:
        p = NoArmies(crisis_rate=1e3, secession_rate=1e3, crisis_years=3.0, civil_war_pressure=on)
        war = WarSystem(WarParams(loss_table=True))
        sim = go([_Shaken(p), PolitySystem(), war], state(), years=6.0)
        assert events(sim, "secession")
        return [r for r in sim.recorder.rows("war_losses") if r["civil"]]

    assert not civil(False)  # the P6d.2 model: a civil war kills no one
    rows = civil(True)
    assert rows
    assert sum(r["exposure"] for r in rows) > 0


def test_capitals_come_from_the_scenario_and_move_when_lost() -> None:
    nw = shapely.get_coordinates(layer().geometry(NW).representative_point())[0]
    cs = cities(("a", (float(nw[0]), float(nw[1])), 50_000.0))
    src = Source(SourceKind.HISTORICAL, "chronicle")
    cede = BorderChange(2.0, (Transfer((NW,), E, "cession"),), src, "treaty", name="nw")
    p = NoArmies(start=0.0, capital=True, capitals=((W, feature_id("city", "a"), 0.0),))
    sim = go([BorderModel(p, [cede], until=3.0)], state(), years=4.0, features={"cities": cs})
    caps = [e for e in events(sim, "capital") if e.region == str(W)]
    assert caps[0].t == 0.0
    assert "city:a" in caps[0].summary
    assert caps[1].t == 2.0
    assert str(SW) in caps[1].summary
    assert "lost" in caps[1].summary
    assert any(e.region == str(E) for e in events(sim, "capital"))  # its most populous unit


def test_an_army_forms_at_its_capital() -> None:
    sw = shapely.get_coordinates(layer().geometry(SW).representative_point())[0]
    cs = cities(("a", (float(sw[0]), float(sw[1])), 50_000.0))
    war = War("w-e", 1.0, 3.0, (W, E))
    base = armies_only(wars=(war,), army_table=True)

    def home(p: BorderModelParams) -> str:
        sim = go([BorderModel(p), PolitySystem()], state(), years=2.0, features={"cities": cs})
        rows = [r for r in sim.recorder.rows("armies") if r["side"] == str(W)]
        return str(rows[0]["trail"]).split(";")[0]

    with_capital = replace(base, capital=True, capitals=((W, feature_id("city", "a"), 0.0),))
    assert home(base) == str(NW)  # the most populous unit by default
    assert home(with_capital) == str(SW)


def test_trade_frictions_need_a_border_state() -> None:
    cs = cities(("a", (25_000.0, 25_000.0), 50_000.0), ("b", (75_000.0, 25_000.0), 50_000.0))
    world = make_world(MESH, features={"cities": cs})
    start = {k: v for k, v in init(state()).items() if k != POLITY_STATE}
    trade = TradeSystem(TradeParams(hinterland=20_000.0, war_closure=0.5), step=1.0)
    with pytest.raises(ValueError, match="border state"):
        run(world, [trade], start, years=1.0)


def three_polities() -> PolityState:
    """E holds one unit and fights W and R (both external, far stronger) at once."""
    own = {NW: W, SW: W, NE: E, SE: R}
    recs = {
        p: PolityRecord(p, {**PROPS, "external_strength": 1000.0}, external=True) for p in (W, R)
    }
    return PolityState(layer(), own, own, {**recs, E: PolityRecord(E, PROPS)})


@pytest.mark.parametrize("rule", ["possession", "older_war"])
def test_two_peaces_of_a_year_cede_a_unit_once_whatever_the_war_order(rule: str) -> None:
    """Review 2026-12-17: both peaces ended in the same year and each ceded E's unit, the
    later overwriting the earlier; the owner depended on the order of the wars (§13.25)."""
    wars = (War("w-e", 0.0, 1.0, (W, E)), War("r-e", 0.0, 1.0, (R, E)))
    seen = []
    for order in (wars, wars[::-1]):
        p = BorderModelParams(
            wars=order,
            cohesion=False,
            peace_hazard=0.0,
            march_range=1.0,
            peace_hazard_form="information",
            cession_priority=rule,
        )
        sim = go([BorderModel(p)], three_polities(), years=2.0)
        rows = sim.recorder.rows("cessions")
        assert len(rows) == 1  # one transfer of NE, by one peace
        (row,) = rows
        assert (row["unit"], row["owner_before"]) == (str(NE), str(E))
        assert owners(sim)[1.0][str(NE)][0] == row["owner_after"]
        treaties = events(sim, "treaty")
        assert sum(e.magnitude for e in treaties) == 1.0
        (lost,) = [e for e in treaties if e.magnitude == 0.0]
        assert causes_of(lost)["ceded in another peace"] == 1.0
        seen.append((row["war"], row["owner_after"]))
    assert seen[0] == seen[1]
    if rule == "older_war":  # same start: the war's name decides
        assert seen[0] == ("r-e", str(R))
    with pytest.raises(ValueError, match="cession_priority"):
        BorderModelParams(cession_priority="last")


def test_a_merge_moves_the_capital_to_the_merged_unit() -> None:
    """Review 2026-12-17: merging the capital's unit left the capital at a unit that no
    longer existed (``KeyError``); it moves to the unit holding the old one's place."""
    west = feature_id("unit", "west")
    src = Source(SourceKind.HISTORICAL, "test chronicle", "fol. 2")
    merge = BorderChange(1.0, (MergeUnits(NW, SW, west),), src, "merge")
    model = BorderModel(BorderModelParams(capital=True))
    sim = go(
        [model, PolitySystem()],
        state(),
        years=3.0,
        interventions=[BorderIntervention(1.0, "combine", merge)],
    )
    o = owners(sim)
    assert o[2.0][str(west)][0] == str(W)
    assert str(NW) not in o[2.0]
    assert model._seat[W] == west


@pytest.mark.parametrize("field_share", [0.2, 1.0])
def test_the_field_army_cost_is_proportional_to_the_whole_committed_force(
    field_share: float,
) -> None:
    """Owner decision 2026-12-17 (§13.25): each war costs its own army once; a polity's
    burden is the sum over its wars (two fronts at 0.2 cost twice one front; with
    ``field_share`` 1 two fronts split the army, so the cost stays)."""
    wars = (War("w-e", 1.0, 5.0, (W, E)), War("w-r", 1.0, 5.0, (W, R)))
    own = {NW: W, SW: W, NE: E, SE: R}
    start = PolityState(layer(), own, own, {p: PolityRecord(p, PROPS) for p in (W, R, E)})
    rows = []
    for k in (1, 2):
        p = BorderModelParams(
            wars=wars[:k],
            bargaining=False,
            cohesion=False,
            peace_hazard=0.0,
            fiscal_field=True,
            field_share=field_share,
        )
        model = BorderModel(p)
        sim = go([model, PolitySystem()], start, years=2.0)
        share = model._army_share[W]
        rows.append((k * share, exhaustion_rows(sim)[1.0, str(W)]["burden"]))
    (one, b1), (two, b2) = rows
    assert b1 > 0
    assert b2 / two == pytest.approx(b1 / one)


# -- the vassal and war indexes (docs/global.md §4.6 2-3, G5) ----------------------------


def test_client_index_matches_a_scan_of_the_relations() -> None:
    own = {NW: W, SW: R, NE: E, SE: E}
    recs = {p: PolityRecord(p, PROPS) for p in (W, R, E)}
    rels = (
        Relation("client", R, W, 0.0, 3.0),
        Relation("alliance", W, E, 0.0, 9.0),
        Relation("client", R, E, 5.0, 9.0),
    )
    st = PolityState(layer(), own, own, recs, relations=rels)
    idx = client_index(st)
    assert idx is client_index(st)  # once per state
    for side in (W, E, R):
        scan = tuple(r for r in st.relations if r.kind == "client" and r.b == side)
        assert idx.get(side, ()) == scan


def test_war_index_holds_the_unsettled_wars_in_order() -> None:
    wars = (War("a", 1.0, 3.0, (W, E)), War("b", 2.0, 6.0, (W, E)), War("c", 9.0, 12.0, (W, E)))
    model = BorderModel(bargain(wars=wars))
    full = model._wars()
    for t in (0.0, 1.5, 2.5, 4.0, 10.0):
        assert model._active_wars(t) == [w for w in full if w.active(t)]
    model._settle("a")
    assert [w.name for w in model._open_wars()] == ["b", "c"]
    assert model._active_wars(2.5) == [w for w in full if w.active(2.5) and w.name != "a"]
    late = War("a", 20.0, 21.0, (W, E))  # a settled name stays settled (as the scan)
    model._add_war(3, late)
    assert late in model._wars()
    assert late not in model._open_wars()


# -- node-set units (G6, the globe) ----------------------------------------------------


def node_state() -> PolityState:
    """The four quadrants of :data:`MESH` as node-set units (``features.node_units``),
    the west to W, the east to E (no external strength)."""
    from eranshahr.features.node_units import NodeUnits

    xy = MESH.nodes
    labels = (xy[:, 0] >= H - 1.0).astype(np.intp) * 2 + (xy[:, 1] >= H - 1.0).astype(np.intp)
    units = NodeUnits(MESH, labels, (SW, NW, SE, NE))
    own = {NW: W, SW: W, NE: E, SE: E}
    recs = {pid: PolityRecord(pid, PROPS) for pid in (W, E)}
    return PolityState(units, own, own, recs)  # type: ignore[arg-type]


def test_the_model_runs_on_node_set_units_with_whole_unit_transfers() -> None:
    """G6: the full model (onset, field armies, information peace, cohesion, capitals) on
    node-set units, and the war system's pressure from their frontier."""
    from eranshahr.systems import WarParams, WarSystem

    p = BorderModelParams(
        onset=True,
        onset_hazard=0.5,
        field_share=0.2,
        winter_quarters=True,
        material_exhaustion=True,
        war_year_weariness=0.0,
        recovery_years=7.0,
        peace_hazard_form="information",
        collapse_when_losing=True,
        civil_war_pressure=True,
        capital=True,
    )
    pressure: list[np.ndarray] = []

    class Spy(WarSystem):
        def run(self, ctx: Any) -> Any:
            out = super().run(ctx)
            pressure.append(np.asarray(out["war_pressure"]))
            return out

    st = node_state()
    sim = go([BorderModel(p), PolitySystem(), Spy(WarParams())], st, years=15.0)
    assert onsets(sim)
    rows = onset_rows(sim)
    # the W-E frontier: the median-dual boundary between the columns at 45 and 50 km
    assert 90.0 < rows[0]["length_km"] < 130.0
    # every change is a whole unit: the owners are the quadrants' and the units unchanged
    seen = owners(sim)
    assert all(set(o) == {str(u) for u in st.units.ids} for o in seen.values())
    assert any(e.kind in ("occupation", "treaty") for e in sim.log.events)
    # war pressure where the frontier is, none far from any frontier before the first war
    hot = [w for w in pressure if w.max() > 0]
    assert hot
    first = hot[0]
    col = np.abs(MESH.nodes[:, 0] - H)
    assert first[col < 6_000.0].mean() > first[col > 40_000.0].mean()


# -- G6 fix 1: distance (docs/g6-expansion-diagnosis.md §11) ------------------------


def test_one_search_from_a_virtual_source_matches_the_offset_groups() -> None:
    graph = RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))
    a, b, c = (
        int(n) for n in graph.nearest_nodes([(5_000.0, H), (60_000.0, 20_000.0), (95_000.0, H)])
    )
    offs = [0.0, 30_000.0, 7_500.0]
    want = supply_costs(graph, [a, b, c], offs)
    got = supply_costs_from(graph, [a, b, c, b], [*offs, 90_000.0])  # a dearer duplicate
    assert np.allclose(got, want, rtol=1e-12, atol=1e-6)
    only_a = supply_costs_from(graph, [a, c], [0.0, math.inf])  # an inf offset: no source
    assert np.allclose(only_a, supply_costs(graph, [a]), atol=1e-6)
    assert np.all(np.isinf(supply_costs_from(graph, [a], [math.inf])))


class _Costs(BorderModel):
    """Records each year the internal route cost of W at the east units' nodes."""

    seen: dict[float, float]

    def model_changes(self, ctx: Any, state: PolityState) -> list[BorderChange]:
        out = super().model_changes(ctx, state)
        places = self._places(ctx, state)
        if state.controller[NE] == W:
            self.seen[ctx.t] = float(self._cost(ctx, state, W, "internal")[places.node[NE]])
        return out


def test_a_conquered_unit_becomes_a_supply_base_with_the_years_held() -> None:
    src = Source(SourceKind.HISTORICAL, "chronicle")
    cede = BorderChange(2.0, (Transfer((NE,), W, "cession"),), src, "treaty", name="ne")

    def costs(**kw: Any) -> dict[float, float]:
        p = NoArmies(start=0.0, capital=True, cohesion=False, **kw)
        m = _Costs(p, [cede], until=3.0)
        m.seen = {}
        go([m], state(), years=30.0)
        return m.seen

    old = costs()
    assert set(old.values()) == {0.0}  # the rule without integration: a source at once
    new = costs(supply_integration=True, integration_years=5.0)
    years = sorted(new)
    assert years[0] == 2.0
    assert new[2.0] > 50_000.0  # taken this year: no base yet
    ages = [new[t] for t in years[1:]]
    assert all(x >= y for x, y in itertools.pairwise(ages))  # the base grows
    lam = 500_000.0
    # a = 1 year: the offset -λ ln(1 - e^{-1/5}) (W's old units are nearer than that)
    assert new[3.0] == pytest.approx(min(new[2.0], -lam * math.log(-math.expm1(-0.2))), rel=1e-9)
    # a = 20 years: the offset (1.8 km) is below the route from W's old units: a base
    assert new[22.0] == pytest.approx(-lam * math.log(-math.expm1(-4.0)), rel=1e-9)


class _Balances(BorderModel):
    """Records both balances of each war's first year (the prior's)."""

    seen: list[tuple[float, float]]

    def _init_beliefs(self, ctx: Any, state: PolityState) -> None:
        for w in self._active_wars(ctx.t):
            if w.name not in self._beliefs and set(w.sides) <= set(state.active):
                s = self._strengths(ctx)
                a, b = w.sides
                self.seen.append(
                    (
                        self._balance(ctx, state, a, b, s),
                        self._balance(ctx, state, a, b, s, front=True),
                    )
                )
        super()._init_beliefs(ctx, state)


def test_the_front_balance_counts_the_loss_of_strength_over_distance() -> None:
    war = War("w-e", 1.0, 4.0, (W, E))
    for lam, far in ((5_000.0, True), (5e9, False)):
        p = informed(wars=(war,), lambda_logistics=lam, front_balance=True)
        m = _Balances(p)
        m.seen = []
        st = state()
        recs = {**st.polities, E: PolityRecord(E, {**PROPS, "military_quality": 10.0})}
        st = PolityState(st.units, st.owner, st.controller, recs)
        go([m, PolitySystem()], st, years=3.0)
        whole, front = m.seen[0]
        assert whole == pytest.approx(1.0 / 11.0)  # E has ten times the soldiers
        if far:  # each side's strength fades within a few km: each holds its own units
            assert front == pytest.approx(0.5, abs=0.02)
        else:  # no loss over distance: the front is the whole contest
            assert front == pytest.approx(whole, rel=1e-6)


def test_the_distance_settings_need_what_reads_them() -> None:
    with pytest.raises(ValueError, match="integration_years"):
        BorderModelParams(integration_years=10.0)
    BorderModelParams(supply_integration=True, integration_years=10.0)
    with pytest.raises(ValueError, match="front_balance"):
        BorderModelParams(front_balance=True, renewal=False)  # product hazard, no truce
    BorderModelParams(front_balance=True)  # the truce's balance
    BorderModelParams(front_balance=True, renewal=False, peace_hazard_form="information")
    with pytest.raises(ValueError, match="onset_front_balance"):
        BorderModelParams(onset_front_balance=True)
    BorderModelParams(onset=True, onset_front_balance=True)


# -- the second implementation review (docs/p6-borders.md §13.26) ------------------------


class _NeCost(BorderModel):
    """Records each year W's internal route cost at NE's node while W holds NE."""

    seen: dict[float, float]

    def model_changes(self, ctx: Any, state: PolityState) -> list[BorderChange]:
        out = super().model_changes(ctx, state)
        if state.controller[NE] == W:
            self.seen[ctx.t] = float(
                self._cost(ctx, state, W, "internal")[self._places(ctx, state).node[NE]]
            )
        return out


@pytest.fixture(scope="module")
def two_wars_on_e() -> tuple[Any, _NeCost]:
    """External W and R both fight E (W's war ends at 1, R's runs to 6). E cedes its
    last unit NE to W in the peace of 1 (SE is R's): E ends, and R's war with it stops."""
    owner = {NW: W, SW: W, NE: E, SE: R}
    records = {}
    for pol in (W, R, E):
        ext = pol != E
        props = {**PROPS, "external_strength": 1000.0} if ext else PROPS
        records[pol] = PolityRecord(pol, props, external=ext)
    borders = PolityState(layer(), owner, owner, records)
    wars = (War("w-e", 0, 1, (W, E)), War("r-e", 0, 6, (R, E)))
    p = BorderModelParams(
        wars=wars,
        cohesion=False,
        peace_hazard=0,
        march_range=1.0,
        peace_hazard_form="information",
        supply_integration=True,
        lambda_logistics=10_000.0,
        integration_years=25.0,
        onset=True,
    )
    model = _NeCost(p)
    model.seen = {}
    sim = go([model, WarSystem(WarParams(wars=wars))], borders, years=7.0)
    assert owners(sim)[1][NE] == (W, W)
    assert [(e.t, e.region) for e in events(sim, "polity_ended")] == [(1.0, E)]
    return sim, model


def test_a_war_stops_for_the_border_model_when_a_side_ends(two_wars_on_e: Any) -> None:
    sim, _ = two_wars_on_e
    stops = events(sim, "war_stopped")
    # one stop, the border model's, the year E ended; the war system sees it ended there
    assert [(e.t, e.system, e.summary.split(" stops: ")[0]) for e in stops] == [
        (1.0, "borders", "r-e")
    ]
    assert "ended in 1" in stops[0].causes[0].detail
    # no peace at the nominal end (6) of the stopped war
    assert not [e for e in events(sim, "treaty") if "peace ending r-e:" in e.summary]


def test_a_stopped_war_is_no_second_front(two_wars_on_e: Any) -> None:
    sim, _ = two_wars_on_e
    rows = [r for r in sim.recorder.rows("war_onset") if r["t"] >= 2.0 and R in (r["a"], r["b"])]
    assert rows
    for r in rows:
        s = "a" if r["a"] == R else "b"
        assert r[f"weakness_{s}"] == pytest.approx(1.0 - r[f"fitness_{s}"])


def test_a_unit_ceded_in_a_model_peace_is_held_from_that_year(two_wars_on_e: Any) -> None:
    _, model = two_wars_on_e
    lam, tau = 10_000.0, 25.0
    # NE ceded to W in 1: in 2 it has been held a year (κ = 1 - e^{-1/25})
    assert model.seen[2.0] == pytest.approx(-lam * math.log(-math.expm1(-1.0 / tau)), rel=1e-9)
    assert model.seen[3.0] == pytest.approx(-lam * math.log(-math.expm1(-2.0 / tau)), rel=1e-9)


def test_an_occupation_ceded_to_its_occupier_keeps_its_years() -> None:
    """W occupies NE in a campaign of the model, the peace of 3 cedes it to W: the
    years held count from the occupation's year, not from the next or the cession."""

    def costs(war_end: float) -> dict[float, float]:
        borders = state(west=1e9)
        wars = (War("w-e", 0, war_end, (W, E), outcome="a"),)
        p = NoArmies(
            wars=wars,
            cohesion=False,
            exhaustion=False,
            bargaining=False,
            outcomes=True,
            max_occupations=1,
            supply_integration=True,
            lambda_logistics=10_000.0,
        )
        m = _NeCost(p)
        m.seen = {}
        sim = go([m], borders, years=6.0)
        taken = min(t for t, o in owners(sim).items() if o[NE] == (E, W))
        assert owners(sim)[war_end][NE] == (W, W)  # ceded
        assert min(m.seen) == taken + 1  # seen from the state at the start of a year
        return {t - taken: c for t, c in m.seen.items()}

    lam, tau = 10_000.0, 25.0
    held = costs(3.0)
    for a in (1.0, 2.0, 3.0, 4.0, 5.0):  # occupied, then ceded: the years held go on
        assert held[a] == pytest.approx(-lam * math.log(-math.expm1(-a / tau)), rel=1e-9)


def test_returning_the_last_occupation_ends_a_landless_polity() -> None:
    owner = {NW: W, SW: W, NE: E, SE: R}
    records = {k: PolityRecord(k, PROPS) for k in (W, E, R)}
    controller = {**owner, NE: W, SE: E}
    borders = PolityState(layer(), owner, controller, records, occupied_since={NE: -1.0, SE: -1.0})
    wars = (
        War("w-e", 0, 1, (W, E), outcome="a"),
        War("r-e", 0, 2, (R, E), outcome="status_quo"),
    )
    p = BorderModelParams(wars=wars, cohesion=False, outcomes=True, march_range=1.0)
    sim = go([BorderModel(p)], borders, years=4.0)
    assert owners(sim)[1][NE] == (W, W)
    assert owners(sim)[1][SE] == (R, E)  # E owns nothing, holds SE
    assert owners(sim)[2][SE] == (R, R)  # the peace gives SE back: E holds nothing
    assert [(e.t, e.region) for e in events(sim, "polity_ended")] == [(2.0, E)]


def test_losing_the_last_occupation_to_a_reconquest_ends_the_occupier() -> None:
    """E owns nothing and holds only R's SE; R takes it back in their war: E ends then,
    and its other war stops."""
    owner = {NW: W, SW: W, NE: R, SE: R}
    records = {
        W: PolityRecord(W, PROPS),
        E: PolityRecord(E, PROPS),
        R: PolityRecord(R, {**PROPS, "external_strength": 1e9}, external=True),
    }
    controller = {**owner, SE: E}
    borders = PolityState(layer(), owner, controller, records, occupied_since={SE: -1.0})
    wars = (War("r-e", 0, 9, (R, E)), War("w-e", 0, 9, (W, E)))
    p = NoArmies(wars=wars, cohesion=False, exhaustion=False, bargaining=False)
    sim = go([BorderModel(p)], borders, years=5.0)
    retaken = min(t for t, o in owners(sim).items() if o[SE] == (R, R))
    assert [(e.t, e.region) for e in events(sim, "polity_ended")] == [(retaken, E)]
    stops = {e.summary.split(" stops: ")[0]: e.t for e in events(sim, "war_stopped")}
    assert stops == {"r-e": retaken, "w-e": retaken}
    assert not events(sim, "treaty")


def test_herders_soldiers_cost_no_fiscal_burden() -> None:
    """G6 fix 2 (``docs/g6-expansion-diagnosis.md`` §14): the fiscal weariness is the
    soldiers' pay the polity system writes (``military_grain``), not ``soldier_cost``
    times the soldiers: a people of herders, whose soldiers live off their herds, pays
    nothing for its field army."""
    from types import SimpleNamespace

    from eranshahr.systems import PolityParams

    war = War("w-e", 1.0, 5.0, (W, E))
    p = BorderModelParams(
        wars=(war,), bargaining=False, cohesion=False, peace_hazard=0.0, fiscal_field=True
    )
    herds = SimpleNamespace(names=("pastoral",), labour=np.full((1, MESH.n_nodes), 100.0))
    burden = []
    for herders in (None, 0.1):
        polity = PolitySystem(PolityParams(herder_mobilization=herders))
        start = state()
        sim = run(
            make_world(MESH), [BorderModel(p), polity], {**init(start), "livelihoods": herds},
            years=2.0,
        )  # fmt: skip
        burden.append(exhaustion_rows(sim)[1.0, str(W)]["burden"])
        soldiers = {r["polity"]: r["soldiers"] for r in sim.recorder.rows("polity")}
        assert soldiers[str(W)] > 0
    assert burden[0] > 0
    assert burden[1] == 0.0


# -- G6 fix 3: how much one peace cedes, and holding it (docs/g6-expansion-diagnosis.md §16)


def test_the_caps_of_one_peace_spare_a_collapse_unless_told() -> None:
    """A collapsed loser cedes all the winner holds; an area or a people cap binds it
    only with ``cession_cap_collapse`` (and the first unit always goes)."""
    war = War("w-e", 1.0, 6.0, (W, E))
    for caps in ({"cession_area_cap": 1.0}, {"cession_people_cap": True}):
        sim = go([BorderModel(bargain(wars=(war,), **caps))], state(east=5000.0))
        (treaty,) = events(sim, "treaty")
        c = causes_of(treaty)
        assert "collapse of the loser" in c
        assert "units over the cap" not in c  # exempt
        assert owners(sim)[7.0][str(NW)] == (str(E), str(E))
        sim = go(
            [BorderModel(bargain(wars=(war,), cession_cap_collapse=True, **caps))],
            state(east=5000.0),
        )
        (treaty,) = events(sim, "treaty")
        c = causes_of(treaty)
        assert c["units over the cap"] >= 1.0
        held = [u for u in (NW, SW) if owners(sim)[7.0][str(u)][0] == str(E)]
        assert len(held) == 1  # the first unit only
        assert not events(sim, "polity_ended")


def test_the_cession_caps_need_what_reads_them() -> None:
    with pytest.raises(ValueError, match="cession_cap_collapse"):
        BorderModelParams(cession_cap_collapse=True)
    with pytest.raises(ValueError, match="holding_people_per_soldier"):
        BorderModelParams(holding_people_per_soldier=10.0)
    with pytest.raises(ValueError, match="holding_rate"):
        BorderModelParams(cession_people_cap=True, holding_rate=1.0)
    with pytest.raises(ValueError, match="cession_area_cap"):
        BorderModelParams(bargaining=False, cession_area_cap=1.0)
    BorderModelParams(holding_capacity=True, integration_years=10.0)


class _Ceded(BorderModel):
    """E holds NW as if a peace ceded it from W in year 0 (not integrated)."""

    def _reset(self) -> None:
        super()._reset()
        self._acquired = {NW: (E, W, "w-e")}

    def _update_holdings(self, state: Any, t: float) -> None:
        super()._update_holdings(state, t)
        rec = self._held_since.get(NW)
        if rec is not None and rec[0] == E and math.isinf(rec[1]):
            self._held_since[NW] = (E, 0.0)


def test_new_land_over_the_holding_capacity_goes_back_or_breaks_away() -> None:
    p = bargain(holding_capacity=True, holding_rate=1e6)
    # W still owns SW next to NW: NW goes back to W
    own = {NW: E, SW: W, NE: E, SE: E}
    sim = go([_Ceded(p)], state(owner=own), years=2.0)
    (loss,) = events(sim, "holding_loss")[:1]
    c = causes_of(loss)
    assert c["holding load"] > c["holding capacity"]
    assert owners(sim)[1.0][str(NW)] == (str(W), str(W))
    # W has no land next to NW: NW founds a polity of its own (no civil war)
    own = {NW: E, SW: E, NE: E, SE: E}
    sim = go([_Ceded(p)], state(owner=own), years=2.0)
    o = owners(sim)[1.0][str(NW)]
    assert o[0] == o[1]
    assert "-rebels-" in o[0]
    assert not [w for w in events(sim, "war") if "civil" in w.summary]
    # off: kept
    sim = go([_Ceded(bargain())], state(owner=own), years=2.0)
    assert owners(sim)[1.0][str(NW)] == (str(E), str(E))


# -- candidate 4, first half: holding capacity in soldiers (docs/g6-expansion-diagnosis.md §18)


def test_the_holding_conditions_need_holding_capacity() -> None:
    for name in (
        "holding_resistance",
        "holding_supply_order",
        "holding_mobilization",
        "holding_exclude_self",
    ):
        with pytest.raises(ValueError, match=name):
            BorderModelParams(**{name: True})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="holding_record"):
        BorderModelParams(holding_record=True)
    with pytest.raises(ValueError, match="holding_soldier_share"):
        BorderModelParams(holding_capacity=True, holding_soldier_share=0.2)
    BorderModelParams(holding_capacity=True, holding_resistance=True, holding_soldier_share=0.2)


def _holding_rows(sim: Any) -> dict[str, dict[str, Any]]:
    """The last ``holding_units`` row of each unit."""
    return {r["unit"]: r for r in sim.recorder.rows("holding_units")}


def test_the_holding_record_changes_nothing() -> None:
    own = {NW: E, SW: W, NE: E, SE: E}
    p = bargain(holding_capacity=True, holding_rate=0.5)
    plain = go([_Ceded(p)], state(owner=own), years=4.0)
    rec = go([_Ceded(replace(p, holding_record=True))], state(owner=own), years=4.0)
    assert owners(plain) == owners(rec)
    assert [e.summary for e in plain.log.events] == [e.summary for e in rec.log.events]
    assert not plain.recorder.rows("holding_units")
    rows = rec.recorder.rows("holding_units")
    assert rows
    assert rows[0]["unit"] == str(NW)
    assert rows[0]["kappa"] == pytest.approx(0.0)
    assert 0 < rows[0]["risk"] < 1  # no strength: overload 1, 1 - exp(-0.5)
    assert rows[0]["risk"] == pytest.approx(-math.expm1(-0.5))
    assert rec.recorder.rows("holding")[0]["load"] > 0


def test_the_load_in_soldiers_weighs_the_herders() -> None:
    """``holding_resistance``: ``R = μ_s (P - H) + μ_h H``; without herders the load is
    ``μ_s`` times the people's and the overload the same; herders weigh ``μ_h / μ_s``."""
    own = {NW: E, SW: W, NE: E, SE: E}
    p = bargain(holding_capacity=True, holding_rate=1e6, holding_record=True)
    people = go([_Ceded(p)], state(owner=own), years=2.0)
    soldiers = go([_Ceded(replace(p, holding_resistance=True))], state(owner=own), years=2.0)
    (a,) = events(people, "holding_loss")
    (b,) = events(soldiers, "holding_loss")
    ca, cb = causes_of(a), causes_of(b)
    assert cb["holding load"] == pytest.approx(0.01 * ca["holding load"])
    assert cb["overload"] == pytest.approx(ca["overload"])
    assert owners(people) == owners(soldiers)
    # half of every node's people herders, a tenth of them under arms
    n = MESH.n_nodes
    mob = {"herders": np.full(n, 50.0), "mu_h": 0.1}
    world = make_world(MESH)
    sim = run(
        world,
        [_Ceded(replace(p, holding_resistance=True))],
        {**init(state(owner=own)), "mobilizable": mob},
        years=2.0,
    )
    (c,) = events(sim, "holding_loss")
    ratio = (0.01 * 50.0 + 0.1 * 50.0) / (0.01 * 100.0)
    assert causes_of(c)["holding load"] == pytest.approx(ratio * cb["holding load"])


class _CededTwo(BorderModel):
    """E holds SE and SW as if a peace ceded them from W in year 0: SE next to E's core NE,
    SW beyond it."""

    def _reset(self) -> None:
        super()._reset()
        self._acquired = {SE: (E, W, "w-e"), SW: (E, W, "w-e")}

    def _update_holdings(self, state: Any, t: float) -> None:
        super()._update_holdings(state, t)
        for u in (SE, SW):
            rec = self._held_since.get(u)
            if rec is not None and rec[0] == E and math.isinf(rec[1]):
                self._held_since[u] = (E, 0.0)


def test_the_supply_order_loses_the_far_units_first() -> None:
    """``holding_supply_order``: the capacity covers the units cheapest to supply first;
    the near unit is kept, the far one carries the uncovered load."""
    own = {NW: W, SW: E, NE: E, SE: E}
    p = bargain(
        holding_capacity=True,
        holding_rate=0.5,
        holding_record=True,
        supply_integration=True,
        holding_supply_order=True,
    )
    probe = go([_CededTwo(p)], state(owner=own), years=2.0)
    rows = {r["unit"]: r for r in probe.recorder.rows("holding_units") if r["t"] == 0.0}
    near, far = rows[str(SE)], rows[str(SW)]
    assert near["cost"] < far["cost"]
    # the capacity (r_g g S, 10 people a soldier) covers the near unit and half the far
    cap = near["load"] + 0.5 * far["load"]
    world = make_world(MESH)
    sim = run(
        world,
        [_CededTwo(p)],
        {**init(state(owner=own)), "military_strength": {str(E): cap / 10.0}},
        years=2.0,
    )
    rows = {r["unit"]: r for r in sim.recorder.rows("holding_units") if r["t"] == 0.0}
    assert rows[str(SE)]["risk"] == 0.0
    w_far = 1.0 - rows[str(SW)]["kappa"]
    assert rows[str(SW)]["risk"] == pytest.approx(-math.expm1(-0.5 * w_far * 0.5))
    # the uniform rule puts both at the same overload
    sim = run(
        world,
        [_CededTwo(replace(p, holding_supply_order=False))],
        {**init(state(owner=own)), "military_strength": {str(E): cap / 10.0}},
        years=2.0,
    )
    rows = {r["unit"]: r for r in sim.recorder.rows("holding_units") if r["t"] == 0.0}
    assert rows[str(SE)]["risk"] > 0
    assert rows[str(SW)]["risk"] > 0


def test_new_land_is_raised_as_far_as_it_is_integrated() -> None:
    """``holding_mobilization`` writes ``κ`` on the new land's nodes (1 elsewhere); the
    polity system with ``integrated_mobilization`` raises those people at ``κ``."""
    own = {NW: E, SW: W, NE: E, SE: E}
    p = bargain(holding_capacity=True, holding_mobilization=True)
    sim = go([_Ceded(p)], state(owner=own), years=3.0)
    w = np.asarray(sim.state["mobilization_weight"].value)
    st = state(owner=own)
    shares = unit_shares(st.units, MESH).shares
    kappa = -math.expm1(-2.0 / 25.0)  # held from 0, the weights of year 2
    deficit = np.array([1.0 - kappa if u == NW else 0.0 for u in st.units.ids])
    assert np.allclose(w, 1.0 - shares.T @ deficit)
    assert w.min() == pytest.approx(kappa)
    # the polity system: the manpower cap over the weighted people (grain not binding)
    half = np.where(np.arange(MESH.n_nodes) % 2 == 0, 0.5, 1.0)
    world = make_world(MESH)
    rich = {**init(state()), "surplus": np.full(MESH.n_nodes, 1e6)}
    soldiers = {}
    for on in (False, True):
        sim = run(
            world,
            [HistoricalBorders(()), PolitySystem(PolityParams(integrated_mobilization=on))],
            {**rich, "mobilization_weight": half},
            years=1.0,
        )
        soldiers[on] = {r["polity"]: r["soldiers"] for r in sim.recorder.rows("polity")}
    st = state()
    shares = unit_shares(st.units, MESH).shares
    for pol in (W, E):
        mine = np.array([1.0 if st.owner[u] == pol else 0.0 for u in st.units.ids])
        node_share = np.asarray(shares.T @ mine).reshape(-1)
        expect = float((node_share * half).sum() / node_share.sum())
        assert soldiers[True][str(pol)] / soldiers[False][str(pol)] == pytest.approx(expect)


# -- the double count of κ (docs/g6-expansion-diagnosis.md §19)


def test_a_new_unit_is_no_supply_source_of_its_own_holding() -> None:
    """``holding_exclude_self``: with ``supply_integration`` a new unit becomes a source
    of its own at ``-λ ln κ``; the holding's cost leaves it out (the cost from the other
    sources: the same as in the year it was taken, when ``κ`` = 0), the armies' does not."""
    own = {NW: E, SW: W, NE: E, SE: E}
    p = bargain(
        holding_capacity=True,
        holding_rate=1e-9,
        holding_record=True,
        supply_integration=True,
        integration_years=1.0,
        holding_supply_order=True,
    )
    plain = go([_Ceded(p)], state(owner=own), years=4.0)
    fixed = go([_Ceded(replace(p, holding_exclude_self=True))], state(owner=own), years=4.0)
    assert owners(plain) == owners(fixed)
    a = {r["t"]: r for r in plain.recorder.rows("holding_units")}
    b = {r["t"]: r for r in fixed.recorder.rows("holding_units")}
    assert "cost_hold" not in a[0.0]
    for t in (0.0, 1.0, 2.0, 3.0):
        assert b[t]["cost"] == pytest.approx(a[t]["cost"])  # all sources: as before
        assert b[t]["cost_hold"] == pytest.approx(b[0.0]["cost"])  # the other sources
    # by year 3 the unit supplies itself: its cost is -ln κ, below the others'
    k3 = b[3.0]["kappa"]
    assert b[3.0]["cost"] == pytest.approx(-math.log(k3))
    assert b[3.0]["cost"] < b[3.0]["cost_hold"]
    # the load reads the cost without the unit: (1 - κ) P / exp(-c_hold)
    for t in (0.0, 3.0):
        r = b[t]
        assert r["load"] == pytest.approx((1 - r["kappa"]) * r["people"] * math.exp(r["cost_hold"]))
    assert b[3.0]["load"] > a[3.0]["load"]
    assert b[0.0]["load"] == pytest.approx(a[0.0]["load"])  # κ = 0: no source yet


# -- candidate 4, second half: the costs of holding (docs/g6-expansion-diagnosis.md §20)


def test_the_costs_of_holding_need_what_they_share() -> None:
    with pytest.raises(ValueError, match="holding_taxation"):
        BorderModelParams(holding_taxation=True)
    with pytest.raises(ValueError, match="holding_garrison"):
        BorderModelParams(holding_capacity=True, holding_garrison=True)
    BorderModelParams(holding_capacity=True, holding_resistance=True, holding_garrison=True)
    BorderModelParams(holding_capacity=True, holding_taxation=True)


def test_the_garrison_is_the_covered_load_and_leaves_the_strength() -> None:
    """``holding_garrison`` publishes ``G = min(L, C)``; the polity system with
    ``garrison_drain`` takes it out of the strength; the capacity reads the gross."""
    own = {NW: E, SW: W, NE: E, SE: E}
    p = bargain(
        holding_capacity=True,
        holding_resistance=True,
        holding_garrison=True,
        holding_rate=1e-9,
        holding_record=True,
    )
    world = make_world(MESH)
    for s_e in (1e3, 1e7):  # over capacity (G = C) and under (G = L)
        sim = run(
            world,
            [_Ceded(p)],
            {**init(state(owner=own)), "military_strength": {E: s_e}},
            years=1.0,
        )
        (row,) = sim.recorder.rows("holding")
        assert row["capacity"] == pytest.approx(0.1 * s_e)
        assert row["garrison"] == pytest.approx(min(row["load"], row["capacity"]))
        assert dict(sim.state["garrison"].value) == {E: pytest.approx(row["garrison"])}
    # the polity system: strength net of the garrison, soldiers as raised
    rich = {**init(state()), "surplus": np.full(MESH.n_nodes, 1e6)}
    rows = {}
    for on in (False, True):
        sim = run(
            world,
            [HistoricalBorders(()), PolitySystem(PolityParams(garrison_drain=on))],
            {**rich, "garrison": {W: 5.0}},
            years=1.0,
        )
        rows[on] = {r["polity"]: r for r in sim.recorder.rows("polity")}
    w0, w1 = rows[False][str(W)], rows[True][str(W)]
    assert w1["soldiers"] == w0["soldiers"]
    assert w1["military_strength"] == pytest.approx(w0["military_strength"] - 5.0)
    assert w1["garrison"] == 5.0
    assert rows[True][str(E)]["military_strength"] == rows[False][str(E)]["military_strength"]


def test_new_land_is_taxed_as_far_as_it_is_integrated() -> None:
    """``integrated_taxation``: the taxable surplus weighted by ``e_occ + (1 - e_occ) w``;
    the grain not collected is ``grain_integration_loss`` and the balance closes."""
    half = np.where(np.arange(MESH.n_nodes) % 2 == 0, 0.0, 1.0)  # κ = 0 on half the nodes
    world = make_world(MESH)
    base = {**init(state()), "mobilization_weight": half}
    rows = {}
    for on in (False, True):
        sim = run(
            world,
            [HistoricalBorders(()), PolitySystem(PolityParams(integrated_taxation=on))],
            base,
            years=1.0,
        )
        rows[on] = {r["polity"]: r for r in sim.recorder.rows("polity")}
    st = state()
    shares = unit_shares(st.units, MESH).shares
    for pol in (W, E):
        a, b = rows[False][str(pol)], rows[True][str(pol)]
        mine = np.array([1.0 if st.owner[u] == pol else 0.0 for u in st.units.ids])
        node_share = np.asarray(shares.T @ mine).reshape(-1)
        weight = float((node_share * (0.5 + 0.5 * half)).sum() / node_share.sum())
        assert b["tax"] == pytest.approx(weight * a["tax"])
        assert b["grain_integration_loss"] == pytest.approx((1 - weight) * a["surplus"])
        assert b["military_grain"] + b["grain_exported"] + b[
            "grain_integration_loss"
        ] == pytest.approx(b["surplus"])
        assert "grain_integration_loss" not in a
