"""Trade (gravity on the routing graph, route usage) and polity bookkeeping (taxes,
soldiers, war pressure)."""

import math
from typing import Any

import numpy as np
import pytest
from systems_support import make_world, run

from eranshahr.data.cities import CityPosition, CitySpec, city_layer
from eranshahr.features.base import EffectContext, apply_routing_effects
from eranshahr.features.ids import feature_id
from eranshahr.features.network import NetworkEdge, NetworkLayer, RoadEffect
from eranshahr.features.partition import PartitionLayer
from eranshahr.features.spline import Polyline
from eranshahr.layers import FunctionLayer
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.routing import RoutingGraph
from eranshahr.state.polity import Membership, War
from eranshahr.systems import (
    PolityParams,
    PolitySystem,
    TradeParams,
    TradeSystem,
    WarParams,
    WarSystem,
)
from eranshahr.systems.trade import city_network, gravity_flows

SIDE = 100_000.0
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 20, 20)


class _Identity:
    def forward(self, xy):  # type: ignore[no-untyped-def]
        return np.asarray(xy, dtype=np.float64).reshape(-1, 2)


def cities(*specs: tuple[str, tuple[float, float], float]):  # type: ignore[no-untyped-def]
    located = [
        CityPosition(CitySpec(k, k, None, population=p, lonlat=xy), xy, "test")
        for k, xy, p in specs
    ]
    return city_layer(located, _Identity())  # type: ignore[arg-type]


def plain() -> RoutingGraph:
    return RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))


def test_gravity_flows_grow_with_mass_and_fall_with_cost() -> None:
    costs = np.array([[0.0, 1e5, 2e5], [1e5, 0.0, 1e5], [2e5, 1e5, 0.0]])
    t = gravity_flows(
        np.array([1e4, 1e4, 4e4]), costs, intensity=1.0, reference_mass=1e4, distance_scale=1e5
    )
    assert t[0, 1] == pytest.approx(1e4 * math.exp(-1))
    assert t[0, 1] > t[0, 2] * math.exp(-1) / 4 * 0.99  # closer: more per unit mass
    assert t[1, 2] == pytest.approx(4 * t[1, 0])  # bigger: more
    assert np.all(np.diag(t) == 0)
    off = gravity_flows(
        np.ones(3),
        costs,
        intensity=1.0,
        reference_mass=1.0,
        distance_scale=1e5,
        active=np.array([True, False, True]),
    )
    assert off[0, 1] == 0
    assert off[0, 2] > 0


def test_closer_and_bigger_cities_trade_more_and_a_road_raises_flow() -> None:
    layer = cities(
        ("a", (20_000.0, 50_000.0), 1e4),
        ("b", (50_000.0, 50_000.0), 1e4),
        ("c", (80_000.0, 50_000.0), 4e4),
    )
    net = city_network(plain(), layer, 10_000.0)
    t = gravity_flows(
        np.array([1e4, 1e4, 4e4]), net.costs, intensity=1.0, reference_mass=1e4, distance_scale=4e4
    )
    a, b, c = (net.ids.index(feature_id("city", k)) for k in "abc")
    assert t[c, b] > t[c, a]  # closer (partners of equal mass)
    assert t[b, c] > t[b, a]  # bigger (same distance)
    ra, rb = feature_id("road", "a"), feature_id("road", "c")
    road = NetworkLayer(
        {ra: (20_000.0, 50_000.0), rb: (80_000.0, 50_000.0)},
        {
            feature_id("road", "ac"): NetworkEdge(
                Polyline([(20_000.0, 50_000.0), (80_000.0, 50_000.0)]), ra, rb
            )
        },
        tol=1.0,
        properties={feature_id("road", "ac"): {"cost_factor": 0.2}},
    )
    g = apply_routing_effects([RoadEffect()], plain(), EffectContext(0.0, MESH, {"roads": road}))
    net2 = city_network(g, layer, 10_000.0)
    t2 = gravity_flows(
        np.array([1e4, 1e4, 4e4]), net2.costs, intensity=1.0, reference_mass=1e4, distance_scale=4e4
    )
    assert t2[a, c] > 3 * t[a, c]
    # flows follow their route: the road carries the a -> c flow
    usage = net2.paths.T @ t2.reshape(-1)
    on_road = g.arcs_labelled("roads")
    assert usage[on_road].max() >= t2[a, c]


def test_trade_system_records_flows_routes_and_respects_dates() -> None:
    layer = cities(("a", (20_000.0, 50_000.0), 1e4), ("b", (80_000.0, 50_000.0), 1e4))
    layer = layer.with_properties(feature_id("city", "b"), {"population": 1e4, "founded": 5.0})
    w = make_world(MESH, features={"cities": layer})
    pop = np.full(MESH.n_nodes, 10.0)
    sim = run(w, [TradeSystem(TradeParams(hinterland=20_000.0))], {"population": pop}, years=10.0)
    trade = sim.recorder.rows("trade")
    assert {r["t"] for r in trade} == {5.0}  # every 5 years; b exists from 5
    assert {(r["origin"], r["destination"]) for r in trade} == {
        ("city:a", "city:b"),
        ("city:b", "city:a"),
    }
    assert sim.recorder.rows("routes")
    income = sim.state["trade_income"].value
    assert income[feature_id("city", "a")] == pytest.approx(sum(r["flow"] for r in trade))


def two_polities() -> PartitionLayer:
    w, e = feature_id("polity", "w"), feature_id("polity", "e")
    all_ = feature_id("polity", "all")
    layer = PartitionLayer.from_mesh(MESH, all_, tol=1.0)
    layer = layer.split_face(all_, [(50_000.0, 0.0), (50_000.0, SIDE)], ids=(w, e))
    props = {
        "tax_rate": 0.1,
        "trade_tax_rate": 0.5,
        "mobilization": 0.01,
        "soldier_cost": 1000.0,
        "military_quality": 2.0,
    }
    layer = layer.with_properties(w, props)
    return layer.with_properties(e, {**props, "tax_rate": 0.0})


def test_polity_tax_and_military_bookkeeping() -> None:
    layer = two_polities()
    m = Membership(layer, MESH)
    n = MESH.n_nodes
    pop = np.full(n, 100.0)
    surplus = np.full(n, 5000.0)
    w = make_world(MESH, features={"polities": layer})
    sim = run(w, [PolitySystem()], {"population": pop, "food": surplus * 2, "surplus": surplus})
    rows = {r["polity"]: r for r in sim.recorder.rows("polity")}
    west = rows["polity:w"]
    s_w = m.totals(surplus)[feature_id("polity", "w")]
    p_w = m.totals(pop)[feature_id("polity", "w")]
    assert west["tax"] == pytest.approx(0.1 * s_w)
    assert west["soldiers"] == pytest.approx(min(0.1 * s_w / 1000.0, 0.01 * p_w))
    assert west["military_strength"] == pytest.approx(2.0 * west["soldiers"])
    # the soldiers eat their pay; the rest of the state's grain is exported
    assert west["military_grain"] == pytest.approx(1000.0 * west["soldiers"])
    assert west["military_grain"] + west["grain_exported"] == pytest.approx(s_w)
    assert rows["polity:e"]["tax"] == 0.0
    assert rows["polity:e"]["soldiers"] == 0.0
    assert rows["polity:e"]["grain_exported"] == pytest.approx(rows["polity:e"]["surplus"])
    assert sum(r["population"] for r in rows.values()) == pytest.approx(pop.sum())


def test_rugged_country_yields_less_tax() -> None:
    """With ``collection_slope`` the surplus of a node with slope ``s`` is taxed at
    ``1 / (1 + s / s_c)``: a uniform 10% slope with ``s_c = 0.1`` halves the tax."""
    layer = two_polities()
    n = MESH.n_nodes
    surplus = np.full(n, 5000.0)
    tilt = FunctionLayer("elevation", lambda t, p: 0.1 * p[:, 0])
    w = make_world(MESH, layers=[tilt], features={"polities": layer})
    init = {"population": np.full(n, 100.0), "food": surplus * 2, "surplus": surplus}

    def tax(**kw: Any) -> float:
        sim = run(w, [PolitySystem(PolityParams(**kw))], init)
        return float(
            next(r["tax"] for r in sim.recorder.rows("polity") if r["polity"] == "polity:w")
        )

    assert tax(collection_slope=0.1) == pytest.approx(0.5 * tax(), rel=1e-6)


def test_trade_is_taxed_by_the_polity_holding_the_city() -> None:
    layer = two_polities()
    towns = cities(("a", (20_000.0, 50_000.0), 1e4), ("b", (80_000.0, 50_000.0), 1e4))
    w = make_world(MESH, features={"polities": layer, "cities": towns})
    n = MESH.n_nodes
    sim = run(
        w,
        [PolitySystem()],
        {
            "population": np.full(n, 1e4),
            "food": np.zeros(n),
            "surplus": np.zeros(n),
            "trade_income": {feature_id("city", "a"): 3000.0, feature_id("city", "b"): 1000.0},
        },
    )
    rows = {r["polity"]: r for r in sim.recorder.rows("polity")}
    assert rows["polity:w"]["tax_trade"] == pytest.approx(0.5 * 3000.0)
    assert rows["polity:e"]["tax_trade"] == pytest.approx(0.5 * 1000.0)
    assert rows["polity:w"]["soldiers"] == 0.0  # coin without grain feeds no soldiers


def test_war_pressure_is_highest_at_the_frontier_during_the_war() -> None:
    layer = two_polities()
    war = War(
        "test war",
        2.0,
        4.0,
        (feature_id("polity", "w"), feature_id("polity", "e")),
        intensity=0.8,
        width=10_000.0,
    )
    w = make_world(MESH, features={"polities": layer})
    sim = run(w, [WarSystem(WarParams(wars=(war,)))], {}, years=3.0)
    p = sim.state["war_pressure"].value
    x = MESH.nodes[:, 0]
    np.testing.assert_allclose(p, 0.8 * np.exp(-np.abs(x - 50_000.0) / 10_000.0), atol=1e-9)
    assert [e.t for e in sim.log.query(kind="war")] == [2.0]
    later = run(w, [WarSystem(WarParams(wars=(war,)))], {}, years=5.0)
    assert later.state["war_pressure"].value.max() == 0.0


def test_a_war_kills_in_its_own_years_only() -> None:
    """Regression: War [2, 4) causes war deaths in years 2 and 3 and none in 4 (the war
    system runs before demography and migration in the same year)."""
    from eranshahr.systems import DemographyParams, DemographySystem
    from eranshahr.systems.production import Harvest

    layer = two_polities()
    sides = (feature_id("polity", "w"), feature_id("polity", "e"))
    war = War("test war", 2.0, 4.0, sides, intensity=1.0, width=10_000.0)
    w = make_world(MESH, features={"polities": layer})
    n = MESH.n_nodes
    ones = np.ones(n)
    initial = {
        "population": np.full(n, 1000.0),
        "food": np.zeros(n),
        "surplus": np.zeros(n),
        "carrying_capacity": np.full(n, 2000.0),
        "food_ratio": np.full(n, 2.0),
        "harvest": Harvest(ones, ones, 0 * ones, ones, {}),
    }
    systems = [
        DemographySystem(DemographyParams(birth_rate=0.0)),
        PolitySystem(),
        WarSystem(WarParams(wars=(war,))),
    ]
    sim = run(w, systems, initial, years=6.0)
    deaths: dict[float, float] = {}
    for r in sim.recorder.rows("demography"):
        deaths[r["t"]] = deaths.get(r["t"], 0.0) + r["war_deaths"]
    assert [t for t, d in sorted(deaths.items()) if d > 0] == [2.0, 3.0]
    at_war = sorted({r["t"] for r in sim.recorder.rows("polity") if r["at_war"]})
    assert at_war == [2.0, 3.0]
    assert [e.t for e in sim.log.query(kind="war")] == [2.0]


def test_cities_at_the_same_node_trade_at_their_distance_not_for_free() -> None:
    """Regression: two cities snapped to one graph node got route cost 0 and hence the
    largest flow possible."""
    layer = cities(("a", (50_000.0, 50_000.0), 300.0), ("b", (51_600.0, 50_000.0), 300.0))
    net = city_network(plain(), layer, 0.0)
    assert net.nodes[0] == net.nodes[1]
    np.testing.assert_allclose(net.costs[0, 1], 1_600.0, rtol=1e-3)
    np.testing.assert_allclose(net.costs[1, 0], 1_600.0, rtol=1e-3)
    assert net.costs[0, 0] == 0.0


# -- herder mobilisation (G6 fix 2, docs/g6-expansion-diagnosis.md §14) -----------------


def herding(west: float, east: float) -> Any:
    """A stand-in for production's ``livelihoods``: per node 100 persons of farm labour,
    the share ``west`` / ``east`` of it in ``pastoral`` (the rest ``rain``)."""
    from types import SimpleNamespace

    x = np.asarray(MESH.nodes)[:, 0]
    share = np.where(x < 50_000.0, west, east)
    labour = np.vstack([100.0 * share, 100.0 * (1.0 - share)])
    return SimpleNamespace(names=("pastoral", "rain"), labour=labour)


def test_herders_are_soldiers_fed_by_their_herds() -> None:
    """``soldiers = min(grain / cost, mu (P - H)) + mu_h H``, ``H`` the herding labour of
    the nodes where herding is at least ``herder_threshold`` of the farm labour; the
    herders' soldiers cost no grain (``military_grain`` is the settled soldiers' pay)."""
    layer = two_polities()
    m = Membership(layer, MESH)
    n = MESH.n_nodes
    pop = np.full(n, 100.0)
    surplus = np.full(n, 5000.0)
    w = make_world(MESH, features={"polities": layer})
    init = {"population": pop, "food": surplus * 2, "surplus": surplus}
    lv = herding(0.6, 0.2)

    def rows(**kw: Any) -> tuple[dict[str, Any], Any]:
        sim = run(w, [PolitySystem(PolityParams(**kw))], {**init, "livelihoods": lv})
        return {r["polity"]: r for r in sim.recorder.rows("polity")}, sim

    off, sim_off = rows()
    assert "herders" not in off["polity:w"]
    assert "military_grain" not in sim_off.state  # nothing written when off
    on, sim = rows(herder_mobilization=0.1)
    wid = feature_id("polity", "w")
    x = np.asarray(MESH.nodes)[:, 0]
    h_w = m.totals(np.where(x < 50_000.0, 60.0, 0.0))[wid]
    s_w, p_w = m.totals(surplus)[wid], m.totals(pop)[wid]
    west = on["polity:w"]
    assert west["herders"] == pytest.approx(h_w)
    settled = min(0.1 * s_w / 1000.0, 0.01 * (p_w - h_w))
    assert west["herder_soldiers"] == pytest.approx(0.1 * h_w)
    assert west["soldiers"] == pytest.approx(settled + 0.1 * h_w)
    assert west["military_strength"] == pytest.approx(2.0 * west["soldiers"])
    assert west["military_grain"] == pytest.approx(1000.0 * settled)
    assert west["military_grain"] + west["grain_exported"] == pytest.approx(s_w)
    assert sim.state["military_grain"].value[wid] == pytest.approx(west["military_grain"])
    # the east's herders (a fifth of the farm labour) are villagers who keep livestock
    h_e0 = m.totals(np.where(x < 50_000.0, 60.0, 0.0))[feature_id("polity", "e")]
    assert on["polity:e"]["herders"] == pytest.approx(h_e0)  # only the west's (shared nodes)
    # with threshold 0 every herder counts
    all_, _ = rows(herder_mobilization=0.1, herder_threshold=0.0)
    h_e = m.totals(np.where(x < 50_000.0, 60.0, 20.0))[feature_id("polity", "e")]
    assert all_["polity:e"]["herders"] == pytest.approx(h_e)
    # the settled soldiers of the off run are the same formula with no herders
    assert off["polity:w"]["soldiers"] == pytest.approx(min(0.1 * s_w / 1000.0, 0.01 * p_w))


def test_herder_mobilisation_without_livelihoods_counts_no_herders() -> None:
    layer = two_polities()
    n = MESH.n_nodes
    surplus = np.full(n, 5000.0)
    w = make_world(MESH, features={"polities": layer})
    init = {"population": np.full(n, 100.0), "food": surplus * 2, "surplus": surplus}
    base = run(w, [PolitySystem()], init)
    on = run(w, [PolitySystem(PolityParams(herder_mobilization=0.1))], init)
    a = {r["polity"]: r["soldiers"] for r in base.recorder.rows("polity")}
    b = {r["polity"]: (r["soldiers"], r["herders"]) for r in on.recorder.rows("polity")}
    for k, s in a.items():
        assert b[k] == (s, 0.0)


def test_herder_threshold_is_a_share() -> None:
    with pytest.raises(ValueError, match="herder_threshold"):
        PolityParams(herder_threshold=1.5)


def test_herding_record_is_independent_of_mobilisation() -> None:
    """G-6's observation (``herding_record``): the column ``herding`` (the herding labour of
    the nodes where it is at least half the farm labour) whatever ``herder_mobilization``,
    and the year's ``herding_nodes``; the soldiers are the same as without it."""
    layer = two_polities()
    m = Membership(layer, MESH)
    n = MESH.n_nodes
    surplus = np.full(n, 5000.0)
    w = make_world(MESH, features={"polities": layer})
    init = {"population": np.full(n, 100.0), "food": surplus * 2, "surplus": surplus}
    lv = herding(0.6, 0.2)

    def go(**kw: Any) -> Any:
        return run(w, [PolitySystem(PolityParams(**kw))], {**init, "livelihoods": lv}, years=2.0)

    x = np.asarray(MESH.nodes)[:, 0]
    h = m.totals(np.where(x < 50_000.0, 60.0, 0.0))
    base = go()
    for kw in ({}, {"herder_mobilization": 0.1, "herder_threshold": 0.0}):
        sim = go(herding_record=1.0, **kw)
        rows = sim.recorder.rows("polity")
        for r in rows:
            assert r["herding"] == pytest.approx(h[feature_id("polity", r["polity"].split(":")[1])])
        if not kw:  # the same run otherwise
            same = [{k: v for k, v in r.items() if k != "herding"} for r in rows]
            assert same == base.recorder.rows("polity")
        nodes = sim.recorder.rows("herding_nodes")
        assert {r["t"] for r in nodes} == {1.0}
        herd = np.asarray(lv.labour[0])
        assert [r["node"] for r in nodes] == np.flatnonzero(herd > 0).tolist()
        assert all(r["farm"] == pytest.approx(100.0) for r in nodes)
    assert not base.recorder.rows("herding_nodes")
    with pytest.raises(ValueError, match="herding_record_share"):
        PolityParams(herding_record_share=-0.1)
