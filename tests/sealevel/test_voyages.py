"""Option E (``eranshahr.sealevel.voyages``, docs/p7-seafaring.md §10.1): crossings as
discrete events, on synthetic inputs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from eranshahr.engine import Simulation, System
from eranshahr.engine.system import SystemContext
from eranshahr.layers import ConstantLayer, LayerSet
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.sealevel.crossings import CrossingTable
from eranshahr.sealevel.drift_arcs import BINS_S, DriftOutcomes, DriftTable
from eranshahr.sealevel.runtime import (
    CROSSING_LABEL,
    CrossingChoice,
    EraCoast,
    SeaCrossings,
    coast_layers,
)
from eranshahr.sealevel.tables import SeaLevelTable
from eranshahr.sealevel.voyages import (
    ArcOutcomes,
    Outcome,
    SeaVoyages,
    VoyageCrossings,
    VoyageParams,
    extinction_ratio,
    voyage_year,
)
from eranshahr.space.cost import TerrainCost
from eranshahr.state.world import World
from eranshahr.systems import LocalExchange, Migration
from eranshahr.systems.common import FOOD_CAPACITY, FOOD_RATIO, POPULATION
from eranshahr.systems.demography import DemographyParams

MESH = rectangle_mesh((0.0, 0.0, 100_000.0, 50_000.0), 20, 10)
X = np.asarray(MESH.nodes)[:, 0]
Y = np.asarray(MESH.nodes)[:, 1]
CHANNEL = (X > 40_000) & (X < 60_000)
WEST = X <= 40_000
EAST = X >= 60_000


def _table() -> SeaLevelTable:
    """Levels 0..1: the channel (x 40-60 km) is sea and splits the land in two."""
    levels = np.arange(0, 2)
    n = MESH.n_nodes
    ocean = np.zeros((len(levels), n), np.float32)
    comp = np.zeros((len(levels), n), np.int32)
    for k in range(len(levels)):
        ocean[k, CHANNEL] = 1.0
        comp[k, CHANNEL] = -1
        comp[k, EAST] = 1
    zero = np.zeros_like(ocean)
    return SeaLevelTable(levels, ocean, zero, zero.copy(), ocean * 50, comp, np.zeros(len(levels)))


def _node(x: float, y: float) -> int:
    return int(np.argmin(np.abs(X - x) + np.abs(Y - y)))


W_NODE = _node(40_000, 25_000)
E_NODE = _node(60_000, 25_000)
W_BAY = _node(40_000, 10_000)


def _crossings(table: SeaLevelTable) -> CrossingTable:
    """Across the channel both ways and, within the west, one bay arc, at both levels."""
    rows = [(v, a, b) for v in (0, 1) for a, b in ((W_NODE, E_NODE), (E_NODE, W_NODE),
                                                   (W_NODE, W_BAY), (W_BAY, W_NODE))]  # fmt: skip
    rows.sort()
    n = len(rows)
    return CrossingTable(
        np.array([r[0] for r in rows], np.int16),
        np.array([r[1] for r in rows], np.int32),
        np.array([r[2] for r in rows], np.int32),
        np.full(n, 20e3, np.float32),
        np.full(n, 5e3, np.float32),
        np.zeros(n, np.uint8),
        np.zeros(n, np.float32),
        np.full((n, 1, 1), 3 * 3600.0, np.float32),
        np.ones((n, 1, 1), np.int8),
        np.full((n, 1, 1), 12, np.int8),
        (1.0,),
        (200e3,),
    )


def _coast() -> EraCoast:
    table = _table()
    return EraCoast(MESH, table, lambda t: 0.0, crossings=_crossings(table))


class Food(System):
    """Food capacity 1000 on land, 0 at sea; the west starves (ratio 0.4), so migration
    sends people away from it."""

    name = "food"
    outputs = (FOOD_CAPACITY, FOOD_RATIO)
    before = ("local_exchange", "migration", "sea_voyages")

    def _values(self) -> dict[str, Any]:
        cap = np.where(CHANNEL, 0.0, 1000.0)
        ratio = np.where(WEST, 0.4, 1.5)
        return {FOOD_CAPACITY: cap, FOOD_RATIO: ratio}

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        return self._values()

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        return self._values()


def _run(effect: Any, extra: tuple[System, ...] = (), years: float = 4.0, seed: int = 1) -> Any:
    coast = effect.coast
    ls = LayerSet.of(ConstantLayer("elevation", 100.0))
    for layer in coast_layers(coast):
        ls = ls.with_layer(layer)
    world = World(MESH, ls, {}, (effect,), cost=TerrainCost(sea_passable=False))
    pop = np.where(WEST, 1000.0, 0.0)
    return Simulation(
        world,
        [Food(), LocalExchange(), Migration(), *extra],
        t0=0.0,
        t1=years,
        seed=seed,
        initial={POPULATION: pop},
    ).run()


def test_the_crossing_arcs_leak_small_numbers_without_option_e() -> None:
    sim = _run(SeaCrossings(_coast()))
    east = sim.state[POPULATION].value[EAST]
    assert east.sum() > 0  # migration through the crossing arc
    # continuous flows, not parties: every east node holds a non-whole number of people
    assert np.all(east > 0)
    assert np.all(east % 1.0 != 0.0)


def test_option_e_routing_has_no_leak_but_keeps_bay_arcs() -> None:
    coast = _coast()
    sim = _run(VoyageCrossings(coast))
    pop = sim.state[POPULATION].value
    assert np.all(pop[EAST] == 0.0)
    assert np.all(pop[CHANNEL] == 0.0)
    assert pop.sum() == pytest.approx(1000.0 * WEST.sum(), rel=1e-12)
    g = sim.graph()
    arcs = g.arcs[g.arcs_labelled(CROSSING_LABEL)]
    assert {tuple(a) for a in arcs.tolist()} == {(W_NODE, W_BAY), (W_BAY, W_NODE)}


def test_voyages_move_whole_parties_and_conserve_people() -> None:
    coast = _coast()
    params = VoyageParams(party=10.0, launch_rate=2.0, launch_per=1000.0)
    voy = SeaVoyages(coast, ArcOutcomes(coast), params)
    sim = _run(VoyageCrossings(coast), (voy,), years=5.0)
    pop = sim.state[POPULATION].value
    rows = sim.recorder.rows("sea_voyages")
    lost = sum(r["lost"] + r["failed"] for r in rows)
    assert pop.sum() + lost == pytest.approx(1000.0 * WEST.sum(), rel=1e-12)
    assert sum(r["launches"] for r in rows) > 0
    # the first founders on the east are whole parties at the target node
    first = next(r for r in rows if r["founded"] > 0)
    assert first["founders"] % 10.0 == 0.0
    assert any(e.kind == "sea_founding" for e in sim.log)


def test_voyages_are_deterministic() -> None:
    coast = _coast()
    params = VoyageParams(party=10.0, launch_rate=2.0)

    def go() -> Any:
        voy = SeaVoyages(coast, ArcOutcomes(coast), params)
        return _run(VoyageCrossings(coast), (voy,), years=3.0, seed=4)

    a, b = go(), go()
    assert np.array_equal(a.state[POPULATION].value, b.state[POPULATION].value)
    assert a.recorder.rows("sea_voyages") == b.recorder.rows("sea_voyages")


class Fixed:
    """Outcome table stub: one candidate pair, a given landing distribution."""

    def __init__(self, src: int, dst: int, nodes: list[int], prob: list[float]) -> None:
        self.src, self.dst = src, dst
        self.out = Outcome(np.array(nodes, dtype=np.int64), np.array(prob))

    def candidates(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        return np.array([self.src]), np.array([self.dst])

    def outcome(self, step: int, src: int, dst: int) -> Outcome:
        return self.out


COMP = np.array([0, 0, 1, 1, 2])
HAB = np.ones(5, dtype=bool)


def test_threshold_rule_kills_founders_below_nq() -> None:
    pop = np.array([100.0, 0.0, 0.0, 0.0, 0.0])
    p = VoyageParams(party=10.0, launch_rate=0.0, founding="threshold", threshold=20.0)
    stub = Fixed(0, 2, [2], [1.0])
    # one party: below N_q = 20, the founders die
    p1 = VoyageParams(party=10.0, launch_rate=1.0, launch_per=100.0, founding="threshold")
    rng = _rng_with_launches(1)
    new, rec, founded = voyage_year(pop, COMP, HAB, stub, 0, p1, 0.7, rng)
    assert rec["launches"] == 1
    assert rec["failed"] == 10.0
    assert not founded
    assert new[2] == 0.0
    assert new.sum() == 90.0
    # two parties in one year: 20 >= N_q, both survive
    rng = _rng_with_launches(2)
    new, rec, founded = voyage_year(pop, COMP, HAB, stub, 0, p1, 0.7, rng)
    assert rec["launches"] == 2
    assert rec["failed"] == 0.0
    assert new[2] == 20.0
    assert founded == [(1, 2, 20.0)]
    assert p.threshold == 20.0


def _rng_with_launches(k: int) -> np.random.Generator:
    """A generator whose first Poisson draw (mean 1) is ``k``."""
    for s in range(1000):
        if np.random.default_rng(s).poisson(np.array([1.0]))[0] == k:
            return np.random.default_rng(s)
    raise AssertionError("no seed")


def test_branching_rule_survival_matches_the_formula() -> None:
    ratio = 0.8
    g = 5.0
    p = VoyageParams(party=g, launch_rate=1.0, launch_per=100.0)
    stub = Fixed(0, 2, [2], [1.0])
    ok = n = 0
    for s in range(4000):
        pop = np.array([100.0, 0.0, 0.0, 0.0, 0.0])
        _new, rec, _f = voyage_year(pop, COMP, HAB, stub, 0, p, ratio, np.random.default_rng(s))
        k = int(rec["launches"])
        n += k
        ok += round((rec["founders"] - rec["failed"]) / g)
    want = 1.0 - ratio**g
    se = np.sqrt(want * (1 - want) / n)
    assert ok / n == pytest.approx(want, abs=4 * se)


def test_extinction_ratio_is_the_models_own() -> None:
    r = extinction_ratio(DemographyParams())
    b = 0.04 * 1.5**0.3
    d = 0.04 * 1.5**-0.5
    assert r == pytest.approx(d / b)
    assert 1 - r**10 == pytest.approx(0.960, abs=1e-3)


def test_returns_lost_and_joining() -> None:
    p = VoyageParams(party=10.0, launch_rate=1.0, launch_per=100.0)
    # half return home (node 1, own component), half lost
    stub = Fixed(0, 2, [1], [0.5])
    tot_ret = tot_lost = 0.0
    for s in range(200):
        pop = np.array([100.0, 0.0, 0.0, 0.0, 0.0])
        new, rec, _f = voyage_year(pop, COMP, HAB, stub, 0, p, 0.5, np.random.default_rng(s))
        assert new.sum() + rec["lost"] == pytest.approx(100.0)
        assert new[1] == rec["returned"]
        tot_ret += rec["returned"]
        tot_lost += rec["lost"]
    assert 0.35 < tot_ret / (tot_ret + tot_lost) < 0.65
    # arrivals on a peopled component join it (no extinction draw)
    pop = np.array([100.0, 0.0, 0.0, 50.0, 0.0])
    new, rec, founded = voyage_year(
        pop, COMP, HAB, Fixed(0, 2, [2], [1.0]), 0, p, 0.999, _rng_with_launches(1)
    )
    assert rec["joined"] == 10.0
    assert new[2] == 10.0
    assert not founded
    # a landing node without habitable land: lost
    hab = HAB.copy()
    hab[2] = False
    new, rec, _f = voyage_year(
        np.array([100.0, 0, 0, 0, 0]), COMP, hab, Fixed(0, 2, [2], [1.0]), 0, p, 0.5,
        _rng_with_launches(1),
    )  # fmt: skip
    assert rec["lost"] == 10.0
    assert new.sum() == 90.0


def test_small_sources_do_not_launch() -> None:
    p = VoyageParams(party=10.0, launch_rate=100.0, launch_per=1.0)
    pop = np.array([9.99, 0.0, 0.0, 0.0, 0.0])
    new, rec, _f = voyage_year(pop, COMP, HAB, Fixed(0, 2, [2], [1.0]), 0, p, 0.5,
                               np.random.default_rng(0))  # fmt: skip
    assert rec["launches"] == 0
    assert np.array_equal(new, pop)


def test_drift_outcomes_choose_the_best_month() -> None:
    # pair 0: 0 -> 2. Month 3: 40 of 100 land on component 1 (node 3), month 5: 60 land
    # on node 2 within 4 days but only 10 within 2 days; 5 return to node 1
    t = DriftTable(
        0,
        np.array([0], np.int32), np.array([2], np.int32),
        np.array([0, 0, 0], np.int32), np.array([3, 5, 5], np.int8),
        np.array([3, 1, 2], np.int32),
        np.array([40, 5, 10], np.uint8), np.array([40, 5, 60], np.uint8),
        np.array([40, 5, 70], np.uint8), np.zeros(3, np.float32), 100,
    )  # fmt: skip
    out = DriftOutcomes([t], lambda lv: COMP).outcome(0, 0, 2)
    assert out.nodes.tolist() == [1, 2]
    assert out.prob.tolist() == [0.05, 0.6]
    two = DriftOutcomes([t], lambda lv: COMP, survival_s=BINS_S[0]).outcome(0, 0, 2)
    assert two.nodes.tolist() == [3]
    assert two.prob.tolist() == [0.4]
    with pytest.raises(ValueError, match="survival"):
        DriftOutcomes([t], lambda lv: COMP, survival_s=3 * 86400.0)
    assert DriftOutcomes([t], lambda lv: COMP).outcome(0, 2, 0).nodes.size == 0


def test_params_validate() -> None:
    with pytest.raises(ValueError, match="founding"):
        VoyageParams(founding="other")
    assert CrossingChoice() == ArcOutcomes(_coast()).choice


def _walk_coast() -> EraCoast:
    """``_coast`` with a walk table: every pair within two edges straddling x = 22.5 km
    is wet (a strait the 60" table does not see, no crossing arc), splitting the west
    into two walk components."""
    import dataclasses

    from eranshahr.sealevel.walk import WalkTable, hop_pairs, walk_components

    old = _coast()
    n = MESH.n_nodes
    pairs = hop_pairs(np.asarray(MESH.edges), n, 2)
    lo = np.minimum(X[pairs[:, 0]], X[pairs[:, 1]])
    hi = np.maximum(X[pairs[:, 0]], X[pairs[:, 1]])
    wet = (lo < 22_500) & (hi > 22_500)
    e = np.sort(np.asarray(MESH.edges), axis=1)
    is_edge = np.isin(pairs[:, 0] * n + pairs[:, 1], e[:, 0] * n + e[:, 1])
    levels = old.table.levels
    gap = np.zeros((len(levels), len(pairs)), np.float32)
    gap[:] = np.where(wet, 2_000.0, 0.0)
    comp = np.stack(
        [
            walk_components(
                n, pairs[is_edge], gap[k, is_edge] <= 0,
                old.table.land_fraction(int(lv)) > 0, old.table.component[k],
            )
            for k, lv in enumerate(levels)
        ]
    )  # fmt: skip
    return dataclasses.replace(old, walk=WalkTable(np.asarray(levels), pairs, is_edge, gap, comp))


def test_voyage_candidates_are_the_routings_passable_arcs() -> None:
    """Review finding #4 (``docs/p7-integ.md``): option E's candidates are the same
    passable crossing arcs as the routing's (with the walk table's strait arcs), between
    different land components; none when the scenario has no crossing arcs."""
    coast = _walk_coast()
    comp = coast.components(0)
    assert comp[_node(0, 25_000)] != comp[_node(40_000, 25_000)]
    src, dst = ArcOutcomes(coast).candidates(0)
    got = set(zip(src.tolist(), dst.tolist(), strict=True))
    arcs = coast.crossing_arcs(0, CrossingChoice())
    inter = comp[arcs["src"]] != comp[arcs["dst"]]
    want = set(zip(arcs["src"][inter].tolist(), arcs["dst"][inter].tolist(), strict=True))
    assert got == want
    straits = {(s, d) for s, d in got if (X[s] < 22_500) != (X[d] < 22_500)}
    assert straits  # the strait arcs are voyage candidates
    assert (W_NODE, E_NODE) in got
    src, _dst = ArcOutcomes(coast, CrossingChoice(arcs=False)).candidates(0)
    assert len(src) == 0
