"""P7-2 (``docs/p7-land.md``): crossing arcs, the fishing belt, the era coast in a run
(routing, rebuild, drowned people, ice hook), P7-Z1/Z2 and checkpoints, on synthetic
inputs."""

from __future__ import annotations

import dataclasses
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eranshahr.engine import Simulation, System
from eranshahr.engine.system import SystemContext
from eranshahr.layers import ConstantLayer, LayerSet
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.sealevel.crossings import (
    FLAG_BITS,
    TIME_MODE_FIELDS,
    CrossingParams,
    CrossingTable,
    EraField,
    build_crossings,
    era_cells,
)
from eranshahr.sealevel.fishing import FishingParams, belt_cells, land_belt
from eranshahr.sealevel.runtime import (
    CROSSING_LABEL,
    CoastChange,
    CrossingChoice,
    EraCoast,
    SeaCrossings,
    SeaLevelSystem,
    _adjacency,
    coast_layers,
    crossings_without_arcs,
    people_off_land,
    relocate,
)
from eranshahr.sealevel.tables import BedGrid, SeaLevelTable
from eranshahr.space.cost import TerrainCost
from eranshahr.state.world import World
from eranshahr.systems.common import POPULATION

R = 6_371_008.8

# ---------------------------------------------------------------- crossing arcs

D = 0.02  # degrees per bed cell (~2.2 km)
N = 100  # 100 x 100 cells from (-1, -1)


def _strait_grid() -> BedGrid:
    """Land west of lon -0.2 and east of lon 0.22, a 1000 m deep strait between."""
    z = np.full((N, N), -1000.0, dtype=np.float32)
    z[:, :40] = 50.0
    z[:, 61:] = 50.0
    return BedGrid(z, -1.0, -1.0, D, periodic=False)


def _unit(lon: float, lat: float) -> np.ndarray:
    lo, la = math.radians(lon), math.radians(lat)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])


# nodes: A1 (land), A2 (land, coast), W (water), B2 (land, coast), B1 (land)
LONS = (-0.6, -0.25, 0.0, 0.25, 0.6)
NODES = np.stack([_unit(x, 0.0) for x in LONS])
EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.int64)


def _table(levels: tuple[int, ...] = (-1, 0)) -> SeaLevelTable:
    nl = len(levels)
    ocean = np.zeros((nl, 5), np.float32)
    ocean[:, 2] = 1.0
    zero = np.zeros((nl, 5), np.float32)
    depth = zero.copy()
    depth[:, 2] = 1000.0
    comp = np.tile(np.array([0, 0, -1, 1, 1], np.int32), (nl, 1))
    return SeaLevelTable(
        np.array(levels, np.int64), ocean, zero, zero.copy(), depth, comp, np.zeros(nl)
    )


def _field(u: float, *, resolved: bool = True) -> EraField:
    """One component over all 10 x 10 era cells (10 bed cells each), flowing east at
    ``u`` m/s."""
    n = 100
    cells = era_cells(
        0.0,
        np.arange(n),
        np.ones(n),
        np.full(1, resolved)[np.zeros(n, int)],
        np.ones(n, bool),
        10,
        10,
        10,
    )

    def flow(month: int, ell: float) -> tuple[np.ndarray, np.ndarray]:
        return np.full(n, u), np.zeros(n)

    return EraField(cells, flow)


def _crossings(u: float = 0.5, **kw: Any) -> CrossingTable:
    grid = _strait_grid()
    former = grid.bed < 0
    return build_crossings(
        grid,
        NODES,
        EDGES,
        _table(),
        {0.0: _field(u, **kw)},
        CrossingParams(),
        radius=R,
        former=former,
        seeds=((0.0, 0.0),),
    )


def test_crossing_arcs_follow_the_current() -> None:
    ct = _crossings(0.5)
    gap = (0.22 - -0.2) * math.radians(1) * R  # the strait along the equator
    arcs = ct.at(0, 200e3, 1.0)
    assert sorted(zip(arcs["src"].tolist(), arcs["dst"].tolist(), strict=True)) == [
        (1, 3),
        (3, 1),
    ]
    k = {(int(s), int(d)): i for i, (s, d) in enumerate(zip(arcs["src"], arcs["dst"], strict=True))}
    east, west = k[(1, 3)], k[(3, 1)]
    assert arcs["gap"][east] == pytest.approx(gap, rel=0.03)
    assert arcs["land"][east] == pytest.approx((0.05 + 0.03) * math.radians(1) * R, rel=0.1)
    assert arcs["flags"][east] == 0
    g = float(arcs["gap"][east])
    assert arcs["time"][east] == pytest.approx(g / 1.5, rel=1e-3)  # with the current
    assert arcs["time"][west] == pytest.approx(g / 0.5, rel=1e-3)  # against it
    # at 0.5 m/s the boat cannot make way west against 0.5 m/s: directed, one way only
    slow = ct.at(0, 200e3, 0.5)
    assert list(zip(slow["src"].tolist(), slow["dst"].tolist(), strict=True)) == [(1, 3)]
    assert ct.counts(200e3, 0.5)[0]["passable"] == 1


def test_undetermined_arcs_use_still_water() -> None:
    ct = _crossings(0.5, resolved=False)
    arcs = ct.at(0, 200e3, 0.5)
    assert len(arcs["src"]) == 2  # both ways, at the still-water time
    assert (arcs["flags"] & FLAG_BITS["undetermined"]).all()
    assert (arcs["flags"] & FLAG_BITS["unresolved"]).all()
    assert arcs["time"] == pytest.approx(arcs["gap"] / 0.5, rel=1e-6)


def test_no_arc_beyond_the_gap_limit(tmp_path: Path) -> None:
    grid = _strait_grid()
    ct = build_crossings(
        grid,
        NODES,
        EDGES,
        _table(),
        {0.0: _field(0.0)},
        CrossingParams(gap_max_m=40e3),
        radius=R,
        former=grid.bed < 0,
        seeds=((0.0, 0.0),),
    )
    assert len(ct.src) == 0
    ct.save(tmp_path / "c.npz")
    back = CrossingTable.load(tmp_path / "c.npz")
    assert len(back.src) == 0
    full = _crossings(0.5)
    full.save(tmp_path / "d.npz")
    back = CrossingTable.load(tmp_path / "d.npz")
    assert np.array_equal(back.time, full.time)
    assert back.spec == full.spec


# ---------------------------------------------------------------- fishing belt


def test_fishing_belt_and_landing() -> None:
    grid = _strait_grid()
    water = grid.bed < 0
    belt = belt_cells(grid, water, FishingParams(), radius=R)
    cell = math.radians(D) * R
    # every water cell within 15 km of land, none farther
    near = int(15e3 // cell)
    assert belt[:, 40 : 40 + near].all()
    assert belt[:, 61 - near : 61].all()
    assert not belt[:, 50].any()  # the strait's middle is ~23 km from either shore
    assert not belt[~water].any()
    lf = np.array([1.0, 1.0, 0.0, 1.0, 0.4])  # B1 below the landing share
    area = land_belt(grid, belt, 4, NODES, lf, FishingParams(), radius=R)
    assert area[2] == 0
    assert area[4] == 0
    assert area[1] > 0
    assert area[3] > 0
    w = np.cos(np.radians(grid.row_lat())) * cell * cell
    assert area.sum() == pytest.approx(float((belt * w[:, None]).sum()), rel=1e-9)


# ---------------------------------------------------------------- the coast in a run

MESH = rectangle_mesh((0.0, 0.0, 100_000.0, 50_000.0), 20, 10)
X = np.asarray(MESH.nodes)[:, 0]
CHANNEL = (X > 40_000) & (X < 60_000)


def _coast_table() -> SeaLevelTable:
    """Levels -3..3. Below 0 all land, one component; from 0 the channel (x 40-60 km)
    is sea and splits it in two; at 2 and above the east third (x > 80 km) drowns too."""
    levels = np.arange(-3, 4)
    n = MESH.n_nodes
    ocean = np.zeros((len(levels), n), np.float32)
    comp = np.zeros((len(levels), n), np.int32)
    for k, lv in enumerate(levels):
        if lv >= 0:
            ocean[k, CHANNEL] = 1.0
            comp[k, CHANNEL] = -1
            comp[k, X >= 60_000] = 1
        if lv >= 2:
            ocean[k, X > 80_000] = 1.0
            comp[k, X > 80_000] = -1
    zero = np.zeros_like(ocean)
    return SeaLevelTable(levels, ocean, zero, zero.copy(), ocean * 50, comp, np.zeros(len(levels)))


def _coast_crossings(table: SeaLevelTable) -> CrossingTable:
    """One arc each way across the channel at every level from 0, 3 hours."""
    y = np.asarray(MESH.nodes)[:, 1]
    w = int(np.argmin(np.abs(X - 40_000) + np.abs(y - 25_000)))
    e = int(np.argmin(np.abs(X - 60_000) + np.abs(y - 25_000)))
    lv = [int(v) for v in table.levels if v >= 0]
    rows = [(v, a, b) for v in lv for a, b in ((w, e), (e, w))]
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


def _coast(level0: float = -2.0, ice: Any = None) -> EraCoast:
    table = _coast_table()
    return EraCoast(
        MESH,
        table,
        lambda t: level0 + t,  # +1 m a year
        crossings=_coast_crossings(table),
        ice=ice,
    )


class Probe(System):
    """Reads the routing graph and the population every year."""

    name = "probe"
    inputs = (POPULATION,)

    def __init__(self) -> None:
        self.seen: list[tuple[float, int, int, float]] = []

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        g = ctx.graph
        self.seen.append(
            (
                ctx.t,
                len(g.arcs_labelled(CROSSING_LABEL)),
                g.n_arcs,
                float(ctx.state[POPULATION].sum()),
            )
        )
        return {}


def _world(coast: EraCoast, choice: CrossingChoice | None = None) -> World:
    ls = LayerSet.of(ConstantLayer("elevation", 100.0))
    for layer in coast_layers(coast):
        ls = ls.with_layer(layer)
    return World(
        MESH,
        ls,
        {},
        (SeaCrossings(coast, choice),),
        cost=TerrainCost(sea_passable=False),
    )


def _sim(coast: EraCoast, years: float = 6.0, hooks: tuple[Any, ...] = ()) -> Simulation:
    world = _world(coast)
    pop = np.full(MESH.n_nodes, 10.0)
    return Simulation(
        world,
        [SeaLevelSystem(coast, on_coast_change=hooks), Probe()],
        t0=0.0,
        t1=years,
        seed=3,
        initial={POPULATION: pop},
        graph_change=None,
    )


def test_coast_layers_follow_the_step() -> None:
    coast = _coast()
    ls = coast_layers(coast)
    lf = {layer.name: layer for layer in ls}["land_fraction"]
    assert lf.values(0.0, MESH.nodes).min() == 1.0  # level -2: all land
    v = lf.values(2.5, MESH.nodes)  # level 0.5 -> step 0
    assert np.array_equal(v == 0, CHANNEL)
    assert coast.step(2.999) == 0
    assert coast.step(3.0) == 1


def test_rebuild_at_each_step_and_crossings() -> None:
    changes: list[CoastChange] = []
    sim = _sim(_coast(), hooks=(lambda ch, ctx: changes.append(ch),)).run()
    probe = sim.systems[[s.name for s in sim.systems].index("probe")]
    assert isinstance(probe, Probe)
    # one graph per step: levels -2, -1, 0, 1, 2, 3 (one a year)
    assert [t for t, _w in sim.graph_builds] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert all(w.startswith("key:sea_crossings") for _t, w in sim.graph_builds[1:])
    assert [(c.step_from, c.step_to) for c in changes] == [
        (-2, -1),
        (-1, 0),
        (0, 1),
        (1, 2),
        (2, 3),
    ]
    crossing = [c for _t, c, _n, _p in probe.seen]
    assert crossing == [0, 0, 2, 2, 2, 2]
    # people kept to round-off; nobody on water (P7-Z1)
    total = MESH.n_nodes * 10.0
    assert all(p == pytest.approx(total, rel=1e-12) for _t, _c, _n, p in probe.seen)
    pop = sim.state[POPULATION].value
    hab = sim.world.layers["land_fraction"].values(5.0, MESH.nodes)
    assert people_off_land(pop, hab) == 0.0
    assert float(pop.sum()) == pytest.approx(total, rel=1e-12)
    # P7-Z2: no arc joins the two shores but the crossing arcs
    g = sim.graph()
    comp = sim.world.effects[0].coast.components(3)  # type: ignore[union-attr]
    assert len(crossings_without_arcs(g, comp)) == 0


def _cost(g: Any, a: int, b: int) -> float:
    from scipy.sparse.csgraph import dijkstra

    return float(dijkstra(g.to_csgraph(), indices=a)[b])


def test_without_arcs_the_sea_is_not_crossed() -> None:
    coast = _coast()
    world = _world(coast, CrossingChoice(arcs=False))
    sim = Simulation(
        world, [Probe()], t0=2.0, t1=3.0, seed=0, initial={POPULATION: np.ones(MESH.n_nodes)}
    ).run()
    g = sim.graph()
    w = int(np.flatnonzero(X < 10_000)[0])
    e = int(np.flatnonzero(X > 90_000)[0])
    assert not np.isfinite(_cost(g, w, e))
    assert len(crossings_without_arcs(g, coast.components(0))) == 0
    # the same world with arcs: reachable, through a crossing arc
    sim2 = Simulation(
        _world(coast),
        [Probe()],
        t0=2.0,
        t1=3.0,
        seed=0,
        initial={POPULATION: np.ones(MESH.n_nodes)},
    ).run()
    assert np.isfinite(_cost(sim2.graph(), w, e))


def test_z2_check_finds_a_walked_strait() -> None:
    from eranshahr.space.routing import RoutingGraph

    cost = TerrainCost().field(MESH, LayerSet.of(ConstantLayer("elevation", 10.0)), 0.0)
    g = RoutingGraph.from_mesh(cost)
    comp = _coast().components(0)
    bad = crossings_without_arcs(g, comp)
    assert len(bad) > 0  # the plain graph walks over the channel


def test_relocation_conserves_people() -> None:
    adj = _adjacency(MESH)
    rng = np.random.default_rng(1)
    pop = rng.uniform(0, 100, MESH.n_nodes)
    area = np.where(CHANNEL, 0.0, rng.uniform(0.1, 1.0, MESH.n_nodes))
    new, moves = relocate(pop, area, adj)
    assert new.sum() == pytest.approx(pop.sum(), rel=1e-12)
    assert (new[CHANNEL] == 0).all()
    assert people_off_land(new, area) == 0.0
    assert len(moves) == int(CHANNEL.sum())
    assert max(r for _s, r, _p in moves) >= 2  # the channel's middle is 2 rings from land
    # nearest ring only: an isolated drowned node goes to its own neighbours
    area2 = np.ones(MESH.n_nodes)
    area2[55] = 0.0
    new2, moves2 = relocate(pop, area2, adj)
    nb = adj.indices[adj.indptr[55] : adj.indptr[56]]
    gained = np.flatnonzero(new2 - pop > 1e-12)
    assert set(gained.tolist()) == set(nb.tolist())
    assert moves2 == [(55, 1, pop[55])]
    # no habitable land at all: nobody moves
    new3, moves3 = relocate(pop, np.zeros(MESH.n_nodes), adj)
    assert moves3 == []
    assert np.array_equal(new3, pop)


def test_ice_hook_moves_people_off_ice() -> None:
    """A synthetic ice layer (P7-1 stand-in): the west fifth iced from year 1."""

    class Ice(ConstantLayer):
        def values(self, t: float, points: Any) -> Any:
            x = np.asarray(points)[:, 0]
            return np.where((x < 20_000) & (t >= 1.0), 1.0, 0.0)

    ice = Ice("ice_fraction", 0.0)
    coast = _coast(-3.0, ice=ice)  # stays below 0 for two years: all land
    sim = _sim(coast, years=2.0).run()
    pop = sim.state[POPULATION].value
    iced = X < 20_000
    assert (pop[iced] == 0).all()
    assert float(pop.sum()) == pytest.approx(MESH.n_nodes * 10.0, rel=1e-12)
    hab = sim.world.layers["land_fraction"].values(1.0, MESH.nodes)
    assert (hab[iced] == 0).all()
    assert people_off_land(pop, hab) == 0.0
    # the ice penalty makes iced land dear to cross
    cheap = TerrainCost(sea_passable=False).field(MESH, sim.world.layers.with_layer(ice), 1.0)
    dear = TerrainCost(sea_passable=False, ice_penalty=9.0).field(
        MESH, sim.world.layers.with_layer(ice), 1.0
    )
    ratio = np.asarray(dear.values) / np.asarray(cheap.values)
    assert ratio[iced] == pytest.approx(10.0)
    assert ratio[~iced] == pytest.approx(1.0)


# ---------------------------------------------------------------- checkpoints


def test_checkpoint_resume_is_bit_identical(tmp_path: Path) -> None:
    straight = _sim(_coast()).run()
    first = _sim(_coast())
    coast = first.world.effects[0].coast  # type: ignore[union-attr]
    first.run(until=2.5)
    path = first.save_checkpoint(tmp_path / "ck.pkl")
    # a fresh run built the same way (same coast object, as a scenario's cached tables)
    world = first.world
    resumed = Simulation(
        world,
        [SeaLevelSystem(coast), Probe()],
        t0=0.0,
        t1=6.0,
        seed=3,
        initial={POPULATION: np.full(MESH.n_nodes, 10.0)},
        graph_change=None,
    )
    resumed.load_checkpoint(path).run()
    assert np.array_equal(resumed.state[POPULATION].value, straight.state[POPULATION].value)
    assert [t for t, _w in resumed.graph_builds] == [t for t, _w in straight.graph_builds]
    a = resumed.systems[1]
    b = straight.systems[1]
    assert isinstance(a, Probe)
    assert isinstance(b, Probe)
    assert a.seen == b.seen
    with pytest.raises(ValueError, match="fresh"):
        resumed.load_checkpoint(path)  # already run


def test_checkpoint_with_the_world_systems(tmp_path: Path) -> None:
    """Production (its land memo pins the world), demography, local exchange and
    migration with random harvests: a run resumed from a checkpoint ends bit for bit as
    the straight run (state, tables, events)."""
    from systems_support import make_world, uniform_population

    from eranshahr.mesh.sphere import icosphere
    from eranshahr.systems import (
        DemographySystem,
        LocalExchange,
        Migration,
        ProductionParams,
        ProductionSystem,
    )
    from eranshahr.systems.livelihoods_world import (
        WORLD_LIVELIHOODS,
        WorldLandParams,
        crop_layer,
    )

    sphere = icosphere(3)
    w = make_world(
        sphere,
        layers=[
            ConstantLayer("elevation", 200.0),
            *(ConstantLayer(crop_layer(c), 1.0) for c in ("winter_cereals", "livestock")),
        ],
    )
    pop = uniform_population(w, 2e-6)

    def make() -> Simulation:
        params = ProductionParams(
            livelihoods=WORLD_LIVELIHOODS,
            world=WorldLandParams(),
            state_grain="elite",
            harvest_sd=0.3,
        )
        return Simulation(
            w,
            [ProductionSystem(params), DemographySystem(), LocalExchange(), Migration()],
            t0=0.0,
            t1=8.0,
            seed=5,
            initial={POPULATION: pop},
        )

    straight = make().run()
    first = make().run(until=3.0)
    path = first.save_checkpoint(tmp_path / "ck.pkl")
    resumed = make().load_checkpoint(path).run()
    for name in straight.state:
        a, b = straight.state[name].value, resumed.state[name].value
        if isinstance(a, np.ndarray):
            assert np.array_equal(a, b, equal_nan=True), name
    for table in ("production", "demography", "migration"):
        # repr: NaN equal to NaN, floats to the last bit
        assert repr(straight.recorder.rows(table)) == repr(resumed.recorder.rows(table)), table
    assert len(straight.log) == len(resumed.log)


def test_closed_variant_drops_the_undetermined_arcs() -> None:
    """P7-3's one variant of the undetermined arcs (``CrossingChoice.undetermined``):
    ``"closed"`` drops them from the routing graph, ``"still"`` (the default) keeps them;
    judged arcs stay either way."""
    table = _coast_table()
    ct = _coast_crossings(table)

    def arcs(flags: int, undetermined: str) -> int:
        c = dataclasses.replace(ct, flags=np.full(len(ct.flags), flags, np.uint8))
        coast = EraCoast(MESH, table, lambda t: 0.0, crossings=c)
        world = _world(coast, CrossingChoice(undetermined=undetermined))
        sim = Simulation(
            world, [Probe()], t0=0.0, t1=1.0, seed=0, initial={POPULATION: np.ones(MESH.n_nodes)}
        ).run()
        return len(sim.graph().arcs_labelled(CROSSING_LABEL))

    und = FLAG_BITS["undetermined"] | FLAG_BITS["shallow"]
    assert arcs(und, "still") == 2
    assert arcs(und, "closed") == 0
    assert arcs(0, "closed") == 2
    with pytest.raises(ValueError, match="undetermined"):
        CrossingChoice(undetermined="open")


# ---------------------------------------------------------------- voyage-time cap (§9)

H = 3600.0
GAP = (0.22 - -0.2) * math.radians(1) * R  # the strait's water along the equator, ~46.7 km


def _time_table(u: float = 0.5, **kw: Any) -> CrossingTable:
    grid = _strait_grid()
    p = {"cap": "time", "gap_max_m": 300e3, "pair_max_m": 450e3, **kw}
    return build_crossings(
        grid,
        NODES,
        EDGES,
        _table(),
        {0.0: _field(u)},
        CrossingParams(**p),
        radius=R,
        former=grid.bed < 0,
        seeds=((0.0, 0.0),),
    )


def _pairs(arcs: dict[str, np.ndarray]) -> set[tuple[int, int]]:
    return set(zip(arcs["src"].tolist(), arcs["dst"].tolist(), strict=True))


def test_gap_mode_keeps_its_spec_and_key() -> None:
    """The ``G_max`` mode's spec has none of the new fields: the S0/P7-2 products keep
    their cache keys (``data/cache/runs/p7-land/arcs.json`` records these keys)."""
    spec = CrossingParams().spec()
    assert not set(TIME_MODE_FIELDS) & set(spec)
    assert sorted(spec) == [
        "black_sea_open_above",
        "ells_m",
        "filled_max",
        "gap_max_m",
        "islet_max_m",
        "min_land",
        "months",
        "pair_max_m",
        "sample_m",
        "shallow_m",
        "speeds",
    ]
    assert set(TIME_MODE_FIELDS) <= set(CrossingParams(cap="time").spec())
    ct = _crossings(0.5)
    assert ct.cap == "gap"
    assert ct.time_cap() == math.inf
    assert ct.spec["params"] == spec


def test_old_script_spec_is_unchanged() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import p7_land

    assert p7_land.crossing_params("gap") == CrossingParams()
    assert p7_land.crossing_params("gap").spec() == CrossingParams().spec()


def test_time_cap_is_monotone() -> None:
    ct = _time_table(0.5)
    assert ct.cap == "time"
    assert ct.time_cap() == 48 * H
    for ell in ct.ells_m:
        for v in ct.speeds:
            prev: set[tuple[int, int]] = set()
            for hours in (0.5, 2, 5, 9, 12, 24, 30, 48, 96):
                now = _pairs(ct.at(0, ell, v, hours * H))
                assert prev <= now
                assert ct.counts(ell, v, hours * H)[0]["passable"] == len(now)
                prev = now
    with pytest.raises(ValueError, match="above the stored"):
        ct.at(0, 200e3, 1.0, 100 * H)


def test_current_makes_the_cap_directional() -> None:
    """East with 0.5 m/s: GAP/1.5 = 8.6 h; west against it: GAP/0.5 = 26 h."""
    ct = _time_table(0.5)
    assert _pairs(ct.at(0, 200e3, 1.0, 12 * H)) == {(1, 3)}
    assert _pairs(ct.at(0, 200e3, 1.0, 30 * H)) == {(1, 3), (3, 1)}
    # the same strait in still water: both ways or none
    still = _time_table(0.0)
    assert _pairs(still.at(0, 200e3, 1.0, 12 * H)) == set()  # GAP/1.0 = 13 h
    assert _pairs(still.at(0, 200e3, 1.0, 14 * H)) == {(1, 3), (3, 1)}
    # a G_max below the strait has no arc whatever the current; the time cap has
    gap_mode = _crossings(0.5)
    assert _pairs(gap_mode.at(0, 200e3, 1.0)) == {(1, 3), (3, 1)}
    t = ct.at(0, 200e3, 1.0, 48 * H)
    k = {p: n for n, p in enumerate(zip(t["src"].tolist(), t["dst"].tolist(), strict=True))}
    assert t["time"][k[(1, 3)]] == pytest.approx(t["gap"][k[(1, 3)]] / 1.5, rel=1e-3)
    assert t["gap"][k[(1, 3)]] == pytest.approx(GAP, rel=0.03)
    # a choice carries the cap into the routing
    assert CrossingChoice().time_max_s is None
    assert CrossingChoice(time_max_s=12 * H).time_max_s == 12 * H


def test_pre_filter_is_not_binding_inside_the_cap() -> None:
    """A pre-filter above the strait gives the same arcs as a much larger one; one
    below it loses the arc (the pre-filter must sit outside the cap)."""
    wide = _time_table(0.5, gap_max_m=2_000e3, pair_max_m=2_500e3)
    mid = _time_table(0.5, gap_max_m=60e3, pair_max_m=200e3)
    narrow = _time_table(0.5, gap_max_m=40e3, pair_max_m=200e3)
    for hours in (12, 48, 96):
        a = wide.at(0, 200e3, 1.0, hours * H)
        b = mid.at(0, 200e3, 1.0, hours * H)
        assert _pairs(a) == _pairs(b)
        assert np.array_equal(a["time"], b["time"])
    assert len(narrow.src) == 0


def test_chunks_and_store_cap() -> None:
    one = _time_table(0.5)
    many = _time_table(0.5, chunk_lines=1)
    for k in ("level", "src", "dst", "gap", "land", "flags", "month", "ok_months"):
        assert np.array_equal(getattr(one, k), getattr(many, k))
    assert np.allclose(one.time, many.time, rtol=1e-6)
    # the slow way west (26 h at 1.0 m/s, impossible at 0.5, 17 h at 1.5) is stored
    # only while some speed is within the stored cap
    short = _time_table(0.5, time_max_s=10 * H, time_store_max_s=10 * H)
    assert _pairs(short.at(0, 200e3, 1.5, 10 * H)) == {(1, 3)}
    assert set(zip(short.src.tolist(), short.dst.tolist(), strict=True)) == {(1, 3)}


def test_land_max_limits_the_land_on_a_line() -> None:
    """The strait's arc A2-B2 has ~9 km of land on its line (the two half-cells of
    shore): a land cap above it keeps it, one below drops it; the G_max mode refuses
    the time-mode field."""
    full = _time_table(0.5)
    land = float(full.land.max())
    assert 5e3 < land < 20e3
    keep = _time_table(0.5, land_max_m=20e3)
    drop = _time_table(0.5, land_max_m=5e3)
    assert _pairs(keep.at(0, 200e3, 1.0, 48 * H)) == _pairs(full.at(0, 200e3, 1.0, 48 * H))
    assert np.array_equal(keep.time, full.time)
    assert len(drop.src) == 0
    with pytest.raises(ValueError, match="'time' mode"):
        CrossingParams(land_max_m=150e3)


def _walk_table(coast: EraCoast) -> Any:
    """A walk table on ``MESH``: every pair within two edges that straddles x = 52.5 km is
    wet (gap 2 km) below 0 m, where the S0 table has one component (a strait the 60"
    table does not see)."""
    from eranshahr.sealevel.walk import WalkTable, hop_pairs, walk_components

    n = MESH.n_nodes
    pairs = hop_pairs(np.asarray(MESH.edges), n, 2)
    lo = np.minimum(X[pairs[:, 0]], X[pairs[:, 1]])
    hi = np.maximum(X[pairs[:, 0]], X[pairs[:, 1]])
    straddle = (lo < 52_500) & (hi > 52_500)
    e = np.sort(np.asarray(MESH.edges), axis=1)
    is_edge = np.isin(pairs[:, 0] * n + pairs[:, 1], e[:, 0] * n + e[:, 1])
    levels = coast.table.levels
    gap = np.zeros((len(levels), len(pairs)), np.float32)
    gap[levels < 0] = np.where(straddle, 2_000.0, 0.0)
    comp = np.stack(
        [
            walk_components(
                n, pairs[is_edge], gap[k, is_edge] <= 0, coast.table.land_fraction(int(lv)) > 0
            )
            for k, lv in enumerate(levels)
        ]
    )
    return WalkTable(np.asarray(levels), pairs, is_edge, gap, comp)


def test_walk_table_closes_the_narrow_strait_and_adds_its_arc() -> None:
    """With a walk table, a strait narrower than the S0 grid is not walked: the walk
    components split, no mesh arc crosses it (P7-Z2 on the walk components), and a strait
    arc (undetermined, still water) joins the shores; without it the strait is walked."""
    import dataclasses

    old = _coast()
    walk = _walk_table(old)
    coast = dataclasses.replace(old, walk=walk)
    w = int(np.flatnonzero(X < 10_000)[0])
    e = int(np.flatnonzero(X > 90_000)[0])
    assert old.components(-1)[w] == old.components(-1)[e]
    assert coast.components(-1)[w] != coast.components(-1)[e]

    def graph(c: EraCoast, choice: CrossingChoice | None = None) -> Any:
        sim = Simulation(
            _world(c, choice), [Probe()], t0=1.0, t1=2.0, seed=0,
            initial={POPULATION: np.ones(MESH.n_nodes)},
        ).run()  # fmt: skip
        return sim.graph()  # level -1 (t = 1)

    g_old = graph(old)
    assert len(crossings_without_arcs(g_old, coast.components(-1))) > 0  # walked
    g = graph(coast)
    assert len(crossings_without_arcs(g, coast.components(-1))) == 0
    strait = g.arcs_labelled(CROSSING_LABEL)
    assert len(strait) > 0
    assert np.isfinite(_cost(g, w, e))
    # the closed variant drops the strait arcs (they are undetermined)
    g_closed = graph(coast, CrossingChoice(undetermined="closed"))
    assert len(g_closed.arcs_labelled(CROSSING_LABEL)) == 0
    assert not np.isfinite(_cost(g_closed, w, e))


def _judged_table(coast: EraCoast, a: int, b: int) -> CrossingTable:
    """The coast's table plus, at level -1, the pair ``a``-``b`` judged with the
    currents: ``a -> b`` 30 h, ``b -> a`` impassable (an adverse current every month)."""
    ct = coast.crossings
    assert ct is not None
    rows = [(-1, a, b, 30 * H), (-1, b, a, np.inf)]
    rows += [(int(lv), int(s), int(d), float(t)) for lv, s, d, t in
             zip(ct.level, ct.src, ct.dst, ct.time[:, 0, 0], strict=True)]  # fmt: skip
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    n = len(rows)
    return CrossingTable(
        np.array([r[0] for r in rows], np.int16),
        np.array([r[1] for r in rows], np.int32),
        np.array([r[2] for r in rows], np.int32),
        np.full(n, 2e3, np.float32),
        np.full(n, 3e3, np.float32),
        np.zeros(n, np.uint8),
        np.zeros(n, np.float32),
        np.array([r[3] for r in rows], np.float32).reshape(n, 1, 1),
        np.ones((n, 1, 1), np.int8),
        np.full((n, 1, 1), 12, np.int8),
        (1.0,),
        (200e3,),
    )


def test_a_strait_the_table_judged_too_slow_is_not_revived() -> None:
    """Review finding #1 (``docs/p7-integ.md``): a wet pair whose crossing arc the table
    holds at the level was judged with the currents; the voyage-time cap must not turn
    it into a still-water strait arc. Only pairs the table does not hold get one. With
    that, relaxing the cap never removes an arc (``docs/p7-land.md`` §9.6)."""
    old = _coast()
    walk = _walk_table(old)
    y = np.asarray(MESH.nodes)[:, 1]
    a = int(np.flatnonzero((X == 50_000) & (y == 25_000))[0])
    b = int(np.flatnonzero((X == 55_000) & (y == 25_000))[0])
    coast = dataclasses.replace(old, walk=walk, crossings=_judged_table(old, a, b))

    def arcs(cap_h: float) -> set[tuple[int, int]]:
        sim = Simulation(
            _world(coast, CrossingChoice(time_max_s=cap_h * H)), [Probe()], t0=1.0, t1=2.0,
            seed=0, initial={POPULATION: np.ones(MESH.n_nodes)},
        ).run()  # fmt: skip
        g = sim.graph()  # level -1
        sel = g.arcs_labelled(CROSSING_LABEL)
        return {(int(s), int(d)) for s, d in g.arcs[sel]}

    a24, a48 = arcs(24.0), arcs(48.0)
    assert (a, b) not in a24  # judged too slow
    assert (b, a) not in a24  # judged impassable
    assert (a, b) in a48  # the table's own time within 48 h
    assert (b, a) not in a48
    assert a24 <= a48  # monotone in the cap
    assert len(a24) > 0  # the other wet pairs (not in the table) still get strait arcs


def test_a_checkpoint_does_not_resume_under_other_routing(tmp_path: Path) -> None:
    """Review finding #3 (``docs/p7-integ.md``): a checkpoint of a run with crossing
    arcs must not resume into a run without them (the routing graph is restored as
    saved, so its crossing arcs would survive until the next step change)."""
    coast = _coast()
    first = Simulation(
        _world(coast), [SeaLevelSystem(coast), Probe()], t0=0.0, t1=6.0, seed=3,
        initial={POPULATION: np.full(MESH.n_nodes, 10.0)}, graph_change=None,
    )  # fmt: skip
    first.run(until=2.5)  # level 0: the channel's crossing arcs are in the graph
    assert len(first.graph().arcs_labelled(CROSSING_LABEL)) > 0
    path = first.save_checkpoint(tmp_path / "ck.pkl")
    other = Simulation(
        _world(coast, CrossingChoice(arcs=False)), [SeaLevelSystem(coast), Probe()],
        t0=0.0, t1=6.0, seed=3, initial={POPULATION: np.full(MESH.n_nodes, 10.0)},
        graph_change=None,
    )  # fmt: skip
    with pytest.raises(ValueError, match="conditions"):
        other.load_checkpoint(path)
    # the caller's own conditions (scenario, inputs) are checked too
    same = Simulation(
        _world(coast), [SeaLevelSystem(coast), Probe()], t0=0.0, t1=6.0, seed=3,
        initial={POPULATION: np.full(MESH.n_nodes, 10.0)}, graph_change=None,
    )  # fmt: skip
    path = first.save_checkpoint(tmp_path / "ck2.pkl", conditions={"inputs": {"walk": "a"}})
    with pytest.raises(ValueError, match="inputs"):
        same.load_checkpoint(path, conditions={"inputs": {"walk": "b"}})
    with pytest.raises(ValueError, match=r"caller\.inputs"):  # saved without them
        same.load_checkpoint(tmp_path / "ck.pkl", conditions={"inputs": {"walk": "a"}})
    same.load_checkpoint(path, conditions={"inputs": {"walk": "a"}}).run()


def test_line_water_keeps_strait_arcs_to_pairs_the_60s_lines_do_not_see() -> None:
    """``docs/p7-sea.md``: with the line-water product, a wet pair whose 60" line sees
    water at the step is judged by the crossing table and gets no strait arc, even when
    the table holds no row for it (an islet, too much land, the store cap); a pair whose
    line sees no water keeps its strait arc. Without the product nothing changes."""
    from eranshahr.sealevel.crossings import LineWater

    old = _coast()
    walk = _walk_table(old)
    base = dataclasses.replace(old, walk=walk)
    choice = CrossingChoice()
    arcs0 = base.crossing_arcs(-1, choice)
    st = arcs0["month"] == -1
    s0, d0 = arcs0["src"][st].tolist(), arcs0["dst"][st].tolist()
    strait = sorted({(min(a, b), max(a, b)) for a, b in zip(s0, d0, strict=True)})
    assert len(strait) >= 2
    pairs = np.array(strait, dtype=np.int64)
    levels = np.asarray(old.table.levels, dtype=np.int64)
    water = np.zeros((len(levels), len(pairs)), dtype=bool)
    k = int(np.flatnonzero(levels == -1)[0])
    water[k, 0] = True  # the first pair's 60" line sees water at -1 m
    lw = LineWater(levels, pairs, water)
    seen = dataclasses.replace(base, line_water=lw)
    arcs1 = seen.crossing_arcs(-1, choice)
    st1 = arcs1["month"] == -1
    got = {(min(a, b), max(a, b)) for a, b in
           zip(arcs1["src"][st1].tolist(), arcs1["dst"][st1].tolist(), strict=True)}  # fmt: skip
    assert got == set(strait[1:])
    # the table's own arcs are untouched
    assert np.array_equal(arcs1["src"][~st1], arcs0["src"][~st])
    # an all-False product is the legacy rule
    blank = LineWater(levels, pairs, np.zeros_like(water))
    none = dataclasses.replace(base, line_water=blank)
    for name, v in none.crossing_arcs(-1, choice).items():
        assert np.array_equal(v, arcs0[name])
    # the checkpoint key records the product only when it is used
    assert "line_water" not in SeaCrossings(base).checkpoint_key()
    assert SeaCrossings(seen).checkpoint_key()["line_water"] is True
