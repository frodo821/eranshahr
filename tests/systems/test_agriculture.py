"""Crop knowledge (P7-4, ``docs/p7-agri.md``): the domestication table, the movement
flows, the spread by people's flows, the centres' dates and P7-Z4."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from systems_support import make_world, run, uniform_population

from eranshahr.data.domestication import (
    DOMESTICATION_CENTRES,
    KNOWLEDGE_KEYS,
    DomesticationCentre,
    centre_nodes,
    first_year,
)
from eranshahr.engine import Simulation, System
from eranshahr.engine.system import SystemContext
from eranshahr.layers import ConstantLayer
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.mesh.sphere import icosphere
from eranshahr.space.sphere import lonlat_to_unit, unit_to_lonlat
from eranshahr.systems import (
    CropKnowledge,
    CropKnowledgeParams,
    DemographySystem,
    LocalExchange,
    LocalExchangeParams,
    Migration,
    MigrationParams,
    ProductionParams,
    ProductionSystem,
)
from eranshahr.systems.agriculture import (
    INFLOW_SCALE_BAND,
    KnownCrops,
    carrier_shares,
    node_uniforms,
    z4_violations,
)
from eranshahr.systems.common import (
    KNOWN_CROPS,
    LABOUR_SHARES,
    LIVELIHOODS,
    POLITY_STATE,
    POPULATION,
)
from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS, WorldLandParams
from eranshahr.systems.movement import (
    EXCHANGE_FLOWS,
    MIGRATION_FLOWS,
    ExchangeFlows,
    Flows,
    exchange_step,
    mesh_edge_costs,
)

H = 100_000.0
NAMES = [lv.name for lv in WORLD_LIVELIHOODS]


def strip(nx: int = 12, ny: int = 3) -> Any:
    return rectangle_mesh((0.0, 0.0, nx * H, ny * H), nx, ny)


def centre(x1: float, year: float = 0.0, key: str = "winter_cereals") -> DomesticationCentre:
    """A test centre over the nodes with ``x <= x1`` (planar mesh coordinates)."""
    bp = 1950.0 - year
    return DomesticationCentre(
        key, "test", ((-1.0, -1e9), (x1, -1e9), (x1, 1e9), (-1.0, 1e9)), "test", bp,
        (bp, bp), None, ("test",), "要確認",
    )  # fmt: skip


# -- the table ---------------------------------------------------------------------------


def test_table_keys_dates_and_sources() -> None:
    keys = {c.key for c in DOMESTICATION_CENTRES}
    assert keys <= set(KNOWLEDGE_KEYS)
    # every crop and herd of the global table has a centre, the technique (qanat) none
    crops = {lv.crop for lv in WORLD_LIVELIHOODS if lv.crop is not None}
    assert crops - keys == {"qanat"}
    assert "horse" in keys
    for c in DOMESTICATION_CENTRES:
        assert c.sources
        assert all("doi:" in s or "Fig." in s for s in c.sources[:1])
        assert -9_000 < c.year < 0  # the Holocene, before the common era
        assert c.status in ("確認済み", "要確認")
    assert first_year("winter_cereals", DOMESTICATION_CENTRES) < first_year(
        "maize", DOMESTICATION_CENTRES
    )
    assert first_year("qanat", DOMESTICATION_CENTRES) == float("inf")


def test_centre_nodes_on_the_sphere() -> None:
    mesh = icosphere(4)
    ll = unit_to_lonlat(np.asarray(mesh.nodes))
    for c in DOMESTICATION_CENTRES:
        nodes = centre_nodes(c, mesh)
        assert len(nodes) >= 1
        lon, lat = ll[nodes].mean(axis=0)
        cx, cy = c.polygon.centroid.x, c.polygon.centroid.y
        p, q = lonlat_to_unit(np.array([[lon, lat], [cx, cy]]))
        assert np.degrees(np.arccos(np.clip(p @ q, -1, 1))) < 8.0


def test_a_centre_switches_on_at_its_year_not_before() -> None:
    mesh = strip()
    world = make_world(mesh)
    c = centre(1.5 * H, year=5.0)
    sim = Simulation(world, [CropKnowledge(CropKnowledgeParams(centres=(c,)))], t0=0.0, t1=10.0,
                     seed=0, initial={})  # fmt: skip
    seen = {}
    for t in range(10):
        sim.run(until=t + 1.0)
        kc: KnownCrops = sim.state[KNOWN_CROPS].value
        seen[t] = kc.column("winter_cereals").sum()
    assert all(seen[t] == 0 for t in range(5))
    assert seen[5] > 0
    kc = sim.state[KNOWN_CROPS].value
    k = kc.index("winter_cereals")
    assert np.all(kc.since[kc.known[:, k], k] == 5.0)
    assert np.array_equal(np.flatnonzero(kc.known[:, k]), centre_nodes(c, mesh))


# -- the flows of movement --------------------------------------------------------------


def test_exchange_flows_one_way_net_and_conservation() -> None:
    mesh = strip(8, 3)
    world = make_world(mesh)
    sim = Simulation(world, [], t0=0.0, t1=1.0, seed=0, initial={})
    costs = mesh_edge_costs(sim.graph(), mesh)
    rng = np.random.default_rng(1)
    p = rng.uniform(100, 1000, mesh.n_nodes)
    k = rng.uniform(200, 800, mesh.n_nodes)
    got: list[ExchangeFlows] = []
    new = exchange_step(p, k, costs, 1e8, 1.0, flows=got)
    ex = got[0]
    net = ex.net()
    n = mesh.n_nodes
    delta = net.inflow(n) - np.bincount(net.src, weights=net.persons, minlength=n)
    assert np.allclose(delta, new - p, rtol=1e-6, atol=1e-6 * p.max())
    ow = ex.one_way()
    out_ow = np.bincount(ow.src, weights=ow.persons, minlength=n)
    assert np.allclose(ow.inflow(n) - out_ow, delta, atol=1e-8 * p.max())
    assert ow.persons.sum() >= net.persons.sum()
    # off: the same population without the record
    assert np.array_equal(exchange_step(p, k, costs, 1e8, 1.0), new)


def test_movement_systems_declare_flows_only_when_asked() -> None:
    assert LocalExchange().outputs == (POPULATION,)
    assert Migration().outputs == (POPULATION,)
    assert EXCHANGE_FLOWS in LocalExchange(LocalExchangeParams(record_flows=True)).outputs
    assert MIGRATION_FLOWS in Migration(MigrationParams(record_flows=True)).outputs
    assert ProductionSystem(ProductionParams()).optional == (POLITY_STATE,)
    assert KNOWN_CROPS in ProductionSystem(ProductionParams(crop_knowledge=True)).optional


# -- the spread by people's flows (stub movers) ------------------------------------------


class Movers(System):
    """Writes fixed labour (all farm labour in ``rain``, this year's and next year's)
    and fixed flows."""

    def __init__(self, flows: Flows, n: int) -> None:
        self.name = "movers"
        self.outputs = (LABOUR_SHARES, LIVELIHOODS, EXCHANGE_FLOWS, MIGRATION_FLOWS)
        self.before = ("crop_knowledge",)
        self.flows = flows
        s = np.zeros((n, len(NAMES)))
        s[:, NAMES.index("rain")] = 1.0
        self.shares = s

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        none = np.zeros(0, np.intp)
        return {
            LABOUR_SHARES: self.shares,
            LIVELIHOODS: _livelihoods(self.shares),
            EXCHANGE_FLOWS: ExchangeFlows(none, none, np.zeros(0), np.zeros(len(self.shares))),
            MIGRATION_FLOWS: self.flows,
        }


def _spread(flows: Flows, years: int = 5, **kw: Any) -> KnownCrops:
    mesh = strip(4, 1)
    world = make_world(mesh)
    c = centre(0.5 * H, year=-10.0)  # known at x = 0 from the start
    systems = [Movers(flows, mesh.n_nodes), CropKnowledge(CropKnowledgeParams(centres=(c,), **kw))]
    sim = run(world, systems, {}, years=float(years))
    out: KnownCrops = sim.state[KNOWN_CROPS].value
    return out


def test_spread_follows_the_flows_not_distance() -> None:
    mesh = strip(4, 1)
    x = np.asarray(mesh.nodes)[:, 0]
    src = int(np.flatnonzero(x == 0)[0])
    far = int(np.flatnonzero(x == 4 * H)[0])
    near = int(np.flatnonzero(x == H)[0])
    # 1,000 carriers a year straight to the far end: it learns, the near nodes do not
    f = Flows(np.array([src]), np.array([far]), np.array([1000.0]))
    kc = _spread(f)
    known = kc.known[:, kc.index("winter_cereals")]
    assert known[far]
    assert not known[near]
    # no flow, no spread
    kc = _spread(Flows.empty())
    assert kc.known[:, kc.index("winter_cereals")].sum() == (x == 0).sum()
    # people from the unknowing node carry nothing back to the centre's neighbour
    f = Flows(np.array([near]), np.array([far]), np.array([1000.0]))
    kc = _spread(f)
    assert not kc.known[far, kc.index("winter_cereals")]
    # below I_min nothing; carriers below s_min carry nothing
    f = Flows(np.array([src]), np.array([far]), np.array([0.5]))
    assert not _spread(f, years=20, inflow_min=1.0).known[far, 0]
    assert CropKnowledgeParams().inflow_min == 0.0
    f = Flows(np.array([src]), np.array([far]), np.array([1000.0]))
    assert not _spread(f, share_min=1.5).known[far, 0]
    # the horse rides with the herders, not with the farmers
    kc = _spread(f)
    assert not kc.known[far, kc.index("horse")]


def _livelihoods(shares: np.ndarray, farm: float = 100.0) -> Any:
    """A :class:`Livelihoods` whose labour is ``shares`` ``(N, L)`` of ``farm`` persons."""
    from eranshahr.systems.production import Livelihoods

    n, k = shares.shape
    z = np.zeros((k, n))
    zn = np.zeros(n)
    return Livelihoods(tuple(NAMES), z, z, np.zeros(k), shares.T * farm, z, zn, zn, zn, zn,
                       zn, zn)  # fmt: skip


class Timing(System):
    """This year's labour (``livelihoods``) in ``now``, the shares production leaves for
    next year (``labour_shares``) in ``then``, and fixed flows (``docs/p7-integ.md`` #5)."""

    def __init__(self, flows: Flows, n: int, now: str, then: str) -> None:
        self.name = "movers"
        self.outputs = (LABOUR_SHARES, LIVELIHOODS, EXCHANGE_FLOWS, MIGRATION_FLOWS)
        self.before = ("crop_knowledge",)
        self.flows = flows
        self.now = np.zeros((n, len(NAMES)))
        self.now[:, NAMES.index(now)] = 1.0
        self.then = np.zeros((n, len(NAMES)))
        self.then[:, NAMES.index(then)] = 1.0

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        none = np.zeros(0, np.intp)
        n = len(self.now)
        return {
            LABOUR_SHARES: self.then,
            LIVELIHOODS: _livelihoods(self.now),
            EXCHANGE_FLOWS: ExchangeFlows(none, none, np.zeros(0), np.zeros(n)),
            MIGRATION_FLOWS: self.flows,
        }


def test_movers_carry_this_years_labour_not_next_years() -> None:
    """The movers of year t carry what their nodes farmed in t (``Livelihoods.labour``),
    not the shares production leaves for t + 1 (review finding #5); P7-Z4 checks the
    same labour."""
    mesh = strip(4, 1)
    x = np.asarray(mesh.nodes)[:, 0]
    src = int(np.flatnonzero(x == 0)[0])
    far = int(np.flatnonzero(x == 4 * H)[0])
    f = Flows(np.array([src]), np.array([far]), np.array([1000.0]))
    c = centre(0.5 * H, year=-10.0)

    def go(now: str, then: str) -> Any:
        world = make_world(mesh)
        systems = [Timing(f, mesh.n_nodes, now, then),
                   CropKnowledge(CropKnowledgeParams(centres=(c,)))]  # fmt: skip
        return run(world, systems, {}, years=3.0)

    k = KNOWLEDGE_KEYS.index("winter_cereals")
    # hunters this year, farmers next year: nothing carried this year
    sim = go("hunter", "rain")
    assert not sim.state[KNOWN_CROPS].value.known[far, k]
    assert max(r["labour"] for r in sim.recorder.rows("crop_knowledge_z4")) == 0.0
    # farmers this year, hunters next year: carried
    sim = go("rain", "hunter")
    assert sim.state[KNOWN_CROPS].value.known[far, k]
    # this year's wheat labour where wheat is not known is what P7-Z4 reports
    assert max(r["labour"] for r in sim.recorder.rows("crop_knowledge_z4")) == 1.0


def test_p7_4_values() -> None:
    """The owner's P7-4 values (2026-12-18, docs/p7-fix.md §5)."""
    by = {c.name: c for c in DOMESTICATION_CENTRES}
    manioc = by["South-western Amazonia (manioc)"]
    assert manioc.completion == 9_000.0
    assert manioc.completion_range == (10_000.0, 7_000.0)
    assert manioc.year == 1950.0 - 9_000.0
    assert any("Isendahl 2011" in s for s in manioc.sources)
    assert by["Central Andes (llama, alpaca)"].completion == 4_000.0
    assert by["Central Balsas valley (maize)"].completion == 8_700.0
    assert CropKnowledgeParams().inflow_scale == 10.0
    assert INFLOW_SCALE_BAND == (3.0, 35.0)
    # Fort 2012's T / C (C 1.0-10.9 per generation, T 29-35 years) brackets the band
    assert 29.0 / 10.9 < INFLOW_SCALE_BAND[0] < 10.0 < INFLOW_SCALE_BAND[1] <= 35.0 / 1.0


def test_spread_probability_and_determinism() -> None:
    mesh = strip(4, 1)
    x = np.asarray(mesh.nodes)[:, 0]
    src = int(np.flatnonzero(x == 0)[0])
    far = int(np.flatnonzero(x == 4 * H)[0])
    f = Flows(np.array([src]), np.array([far]), np.array([10.0]))  # p = 1 - e^-0.1 a year
    years = []
    for seed in range(40):
        mesh_w = make_world(mesh)
        c = centre(0.5 * H, year=-10.0)
        sim = Simulation(mesh_w, [Movers(f, mesh.n_nodes),
                                  CropKnowledge(CropKnowledgeParams(centres=(c,),
                                                                    inflow_scale=100.0))],
                         t0=0.0, t1=60.0, seed=seed, initial={}).run()  # fmt: skip
        kc = sim.state[KNOWN_CROPS].value
        years.append(kc.since[far, kc.index("winter_cereals")])
    y = np.asarray(years)
    assert np.isfinite(y).mean() > 0.9
    assert 5.0 < np.nanmean(y) < 18.0  # geometric with p = 0.095: mean about 10 years
    a = _spread(f, years=30)
    b = _spread(f, years=30)
    assert np.array_equal(a.since, b.since, equal_nan=True)


def test_node_uniforms_independent_of_the_other_nodes() -> None:
    nodes = np.arange(1000, dtype=np.intp)
    u = node_uniforms(12345, nodes)
    assert np.array_equal(node_uniforms(12345, nodes[500:]), u[500:])
    assert u.min() >= 0.0
    assert u.max() < 1.0
    assert abs(u.mean() - 0.5) < 0.03
    assert not np.array_equal(node_uniforms(12346, nodes), u)


def test_carrier_shares_sum_the_livelihoods_of_a_key() -> None:
    s = np.zeros((2, len(NAMES)))
    s[0, NAMES.index("rain")] = 0.3
    s[0, NAMES.index("canal")] = 0.2
    s[1, NAMES.index("pastoral")] = 0.4
    out = carrier_shares(
        s, WORLD_LIVELIHOODS, ("winter_cereals", "horse"), {"horse": ("livestock",)}
    )
    assert np.allclose(out, [[0.5, 0.0], [0.0, 0.4]])


def test_z4_detects_labour_without_knowledge_and_early_knowledge() -> None:
    keys = ("winter_cereals", "maize")
    known = np.array([[True, False], [False, False]])
    kc = KnownCrops(keys, known, np.where(known, 0.0, np.nan))
    s = np.zeros((2, len(NAMES)))
    s[1, NAMES.index("rain")] = 0.2
    c = centre(0.0, year=-100.0)
    got = z4_violations(kc, s, WORLD_LIVELIHOODS, (c,), t=0.0)
    assert got["labour"] == pytest.approx(0.2)
    assert got["early"] == 0
    got = z4_violations(kc, np.zeros_like(s), WORLD_LIVELIHOODS, (c,), t=-200.0)
    assert got["early"] == 1
    assert got["labour"] == 0


# -- with production: P7-Z4 and the people's flows ---------------------------------------


def _farming_world(nx: int = 14) -> tuple[Any, Any]:
    mesh = strip(nx, 3)
    world = make_world(mesh, layers=[ConstantLayer("elevation", 200.0)], cropland_fraction=0.1)
    return mesh, world


def _systems(mobility: float, migration: bool, **kw: Any) -> list[System]:
    prod = ProductionParams(
        livelihoods=WORLD_LIVELIHOODS, world=WorldLandParams(), state_grain="elite",
        crop_knowledge=True,
    )  # fmt: skip
    out: list[System] = [
        ProductionSystem(prod),
        DemographySystem(),
        LocalExchange(LocalExchangeParams(mobility=mobility, record_flows=True)),
    ]
    if migration:
        out.append(Migration(MigrationParams(record_flows=True)))
    c = centre(1.5 * H, year=10.0)
    out.append(CropKnowledge(CropKnowledgeParams(centres=(c,), inflow_min=0.0, strict=True, **kw)))
    return out


def test_z4_and_spread_with_production() -> None:
    mesh, world = _farming_world()
    systems = _systems(1e7, True)
    sim = Simulation(world, systems, t0=0.0, t1=400.0, seed=0,
                     initial={POPULATION: uniform_population(world, 0.1e-6)})  # fmt: skip
    sim.run(until=10.0)
    rain = NAMES.index("rain")
    # before the date: nobody farms, nothing is known
    assert sim.state[KNOWN_CROPS].value.known.sum() == 0
    assert np.asarray(sim.state[LABOUR_SHARES].value)[:, rain].max() == 0.0
    sim.run()
    z4 = sim.recorder.rows("crop_knowledge_z4")
    assert len(z4) == 400
    assert max(r["labour"] for r in z4) == 0.0
    assert max(r["early"] for r in z4) == 0.0
    kc = sim.state[KNOWN_CROPS].value
    k = kc.index("winter_cereals")
    shares = np.asarray(sim.state[LABOUR_SHARES].value)
    assert shares[~kc.known[:, k], rain].max() == 0.0  # P7-Z4 at the end too
    assert shares[kc.known[:, k], rain].min() > 0.1  # the climate suits wheat everywhere
    x = np.asarray(mesh.nodes)[:, 0]
    c_nodes = x <= 1.5 * H
    assert kc.known[~c_nodes, k].sum() > 0  # spread beyond the centre
    # arrival later with distance (on average): the front moves away from the centre
    first = kc.since[:, k]
    got = np.isfinite(first) & ~c_nodes
    assert np.corrcoef(x[got], first[got])[0, 1] > 0.5


def test_no_movement_no_spread() -> None:
    mesh, world = _farming_world(8)
    sim = Simulation(world, _systems(0.0, False), t0=0.0, t1=300.0, seed=0,
                     initial={POPULATION: uniform_population(world, 0.1e-6)}).run()  # fmt: skip
    kc = sim.state[KNOWN_CROPS].value
    x = np.asarray(mesh.nodes)[:, 0]
    assert kc.known[:, kc.index("winter_cereals")].sum() == (x <= 1.5 * H).sum()


def test_crop_knowledge_needs_the_system() -> None:
    _, world = _farming_world(4)
    prod = ProductionParams(livelihoods=WORLD_LIVELIHOODS, world=WorldLandParams(),
                            crop_knowledge=True)  # fmt: skip
    with pytest.raises(ValueError, match="crop knowledge"):
        run(world, [ProductionSystem(prod)], {POPULATION: uniform_population(world, 1e-7)})


def test_known_replaces_the_layer_only_for_its_keys() -> None:
    """A crop known nowhere yields nothing although its layer says available; the
    region rules (``inhabited``) stay layers."""
    _, world = _farming_world(4)
    world = make_world(
        world.mesh,
        layers=[
            ConstantLayer("elevation", 200.0),
            ConstantLayer("crop_availability[winter_cereals]", 1.0),
        ],
        cropland_fraction=0.1,
    )
    c = centre(-5 * H, year=1e6)  # never within the run
    prod = ProductionParams(livelihoods=WORLD_LIVELIHOODS, world=WorldLandParams(),
                            state_grain="elite", crop_knowledge=True)  # fmt: skip
    systems = [ProductionSystem(prod), CropKnowledge(CropKnowledgeParams(centres=(c,)))]
    sim = run(world, systems, {POPULATION: uniform_population(world, 1e-7)}, years=2.0)
    shares = np.asarray(sim.state[LABOUR_SHARES].value)
    assert shares[:, NAMES.index("rain")].max() == 0.0
    assert shares[:, NAMES.index("hunter")].min() > 0.5


def test_field_layer_import() -> None:  # keeps MeshFieldLayer importable for the trial
    assert MeshFieldLayer is not None


def test_checkpoint_resume_is_bit_identical(tmp_path: Any) -> None:
    def make() -> Simulation:
        _, world = _farming_world(8)
        return Simulation(world, _systems(1e7, True), t0=0.0, t1=120.0, seed=3,
                          initial={POPULATION: uniform_population(world, 0.1e-6)})  # fmt: skip

    whole = make().run()
    first = make()
    first.run(until=60.0)
    path = first.save_checkpoint(tmp_path / "ck.pkl")
    resumed = make().load_checkpoint(path).run()
    a, b = whole.state[KNOWN_CROPS].value, resumed.state[KNOWN_CROPS].value
    assert np.array_equal(a.since, b.since, equal_nan=True)
    assert np.array_equal(whole.state[POPULATION].value, resumed.state[POPULATION].value)
