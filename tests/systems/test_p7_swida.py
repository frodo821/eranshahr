"""The clearing labour and tools, the land-work split, the non-farm land, the easy land and
the tool rules of ``docs/p7-swidA.md`` (all off by default; the defaults leave every
earlier result unchanged, ``test_p7_acct.py`` pins the settlement's first ten years).

The 100-person settlement of ``test_p7_acct.py`` (roots only, 28 km², virgin forest) with
the swidden main setting (``swA``: the split, the clearing, ``V_n``/``V_r`` and the
transfer) records its first ten years with stone and with iron tools; the numbers are
pinned (the values of the commit that added them) and compared in ``docs/p7-swidA.md``
with the p7-acct baseline (``SETTLEMENT_10``)."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from test_p7_acct import (
    N_NODES,
    SETTLEMENT_10,
    FixedKnowledge,
    ha,
    main_intensity,
    settlement_world,
    virgin,
)

from eranshahr.engine import Simulation, System
from eranshahr.engine.system import param
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.systems import ProductionParams, ProductionSystem
from eranshahr.systems.clearing import (
    CLEARED_BACK,
    CLEARED_NEW,
    CLEARING_LABOUR,
    CLEARING_SHARE,
    LAND_WORK_SHARE,
    ClearingParams,
    LabourSplitParams,
    clearing_days,
    fallow_mean_vegetation,
    fund,
    land_work_share,
    new_land_vegetation,
)
from eranshahr.systems.common import POPULATION
from eranshahr.systems.cropland import INTENSITY, CroplandParams, IntensityParams
from eranshahr.systems.fallow import CROPPED, FALLOW, FERTILITY, OMEGA, VEGETATION
from eranshahr.systems.knowledge import KNOWN_TOOLS, Knowledge, KnowledgeParams, KnownKeys
from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS, WorldLandParams

LAND_SHARE = {"roots": 0.15, "milpa": 0.15, "dates": 0.0,
              **dict.fromkeys(("rain", "canal", "stream", "qanat", "paddy", "millet", "andean"),
                              0.2)}  # fmt: skip
"""``s_land`` of the pre-registration (``docs/p7-swidA.md`` §2)."""


# -- the pieces --------------------------------------------------------------------------


def test_clearing_cost_values() -> None:
    p = ClearingParams()
    assert clearing_days(1.0, False, p) == pytest.approx(290.0 * 7.5 / 5.0)  # 435 days/ha
    assert clearing_days(1.0, True, p) == pytest.approx(58.0)
    r = clearing_days(0.4, False, p) / clearing_days(0.4, True, p)
    assert r == pytest.approx(4.4)  # Townsend's ratio at x_t
    assert p.stone_exponent == pytest.approx(np.log(7.5 / 4.4) / np.log(2.5))
    assert clearing_days(0.0, False, p) == 0.0
    assert fallow_mean_vegetation(0.1, 0.4) == pytest.approx(0.2263, abs=1e-4)


def test_new_land_vegetation() -> None:
    # x = 0.7 on u = 0.9 with F = 0.2 at x̄_F = 0.25: the rest (0.7 - 0.05)/(0.9 - 0.2)
    assert new_land_vegetation(0.7, 0.2, 0.9, 0.25) == pytest.approx(0.65 / 0.7)
    assert new_land_vegetation(0.1, 0.5, 0.5, 0.25) == 0.0  # no unused land outside fallow


def test_fund_in_order() -> None:
    (r1, r2, r3), spent = fund(np.array([10.0, 3.0, 0.0]),
                               (np.array([4.0, 4.0, 1.0]), np.array([4.0, 0.0, 1.0]),
                                np.array([4.0, 2.0, 0.0])))  # fmt: skip
    np.testing.assert_allclose(r1, [1.0, 0.75, 0.0])
    np.testing.assert_allclose(r2, [1.0, 1.0, 0.0])  # nothing wanted: 1
    np.testing.assert_allclose(r3, [0.5, 0.0, 1.0])
    np.testing.assert_allclose(spent, [10.0, 3.0, 0.0])


def test_land_work_share() -> None:
    mu = LabourSplitParams().mu()
    assert mu == pytest.approx(1.0 - np.exp(-2.0))
    y = np.array([[100.0]])
    a = land_work_share(y, np.array([0.7]), np.array([[0.5]]), mu, np.array([0.5]))
    ratio = mu * 0.7 * 0.5 / 0.3  # one crop: the output cancels
    assert a[0] == pytest.approx(ratio / (1.0 + ratio))
    a0 = land_work_share(np.zeros((1, 1)), np.array([0.7]), np.zeros((1, 1)), mu,
                         np.array([0.3]))  # fmt: skip
    assert a0[0] == pytest.approx(0.3)  # no output: kept


def test_defaults_are_off() -> None:
    ip = IntensityParams()
    assert ip.clearing is None
    assert ip.labour_split is None
    assert ip.easy is None
    assert ip.forage_fallow is None
    assert CroplandParams().non_farm is None
    kp = KnowledgeParams()
    assert kp.make_spread == "off"
    assert kp.use_radius_km is None


# -- the settlement -------------------------------------------------------------------


class FixedTools(System):
    """The tool knowledge, the same at every node: iron usable (and made) or not."""

    name = "tools"
    outputs = (KNOWN_TOOLS,)

    def __init__(self, iron: bool) -> None:
        super().__init__()
        self.iron = iron

    def initialize(self, ctx: Any) -> Any:
        n = ctx.mesh.n_nodes
        k = np.zeros((n, 3), dtype=bool)
        k[:, 2] = self.iron
        since = np.where(k, ctx.t, np.nan)
        return {KNOWN_TOOLS: KnownKeys(("copper", "bronze", "iron"), k, since, k.copy(),
                                       since.copy())}  # fmt: skip

    def run(self, ctx: Any) -> Any:
        return {}


def swidden(**kw: Any) -> IntensityParams:
    """``swA`` of ``docs/p7-swidA.md`` on the p7-acct main setting."""
    ip = main_intensity(land_once=True, inhabited_only=True, pooled=True)
    fp = dataclasses.replace(ip.fallow, transfer=True)
    bp = dataclasses.replace(ip.burn, split_vegetation=True)
    base = dataclasses.replace(ip, fallow=fp, burn=bp, labour_split=LabourSplitParams(LAND_SHARE),
                               clearing=ClearingParams())  # fmt: skip
    return dataclasses.replace(base, **kw)


KEYS = (INTENSITY, CROPPED, FALLOW, FERTILITY, VEGETATION, OMEGA, CLEARING_LABOUR,
        CLEARING_SHARE, CLEARED_NEW, LAND_WORK_SHARE)  # fmt: skip


def settle_tools(ip: IntensityParams, iron: bool, years: int = 10,
                 keys: tuple[str, ...] = ("roots",),
                 switch: Any = None,
                 keys_out: tuple[str, ...] = KEYS) -> list[dict[str, np.ndarray]]:  # fmt: skip
    w = settlement_world()
    pp = ProductionParams(livelihoods=WORLD_LIVELIHOODS, world=WorldLandParams(),
                          cropland=CroplandParams(intensity=ip), crop_knowledge=True)  # fmt: skip
    sigma = float(param(pp.rural_nonfarm))
    pop = np.full(w.mesh.n_nodes, 100.0 / (1.0 - sigma))
    sim = Simulation(w, [FixedKnowledge(keys, switch), FixedTools(iron), ProductionSystem(pp)],
                     t0=0.0, t1=float(years), seed=0,
                     initial={POPULATION: pop, **virgin(N_NODES)})  # fmt: skip
    out = []
    for t in range(1, years + 1):
        sim.run(until=float(t))
        rec = {k: np.array(sim.state[k].value, dtype=np.float64) for k in keys_out}
        rec["mass"] = np.asarray(w.mass, dtype=np.float64)
        out.append(rec)
    return out


def years_table(recs: list[dict[str, np.ndarray]]) -> list[tuple[float, ...]]:
    """(A₀, new system land ha, cropped ha, θ, clearing days, a) of node 0 per year."""
    out: list[tuple[float, ...]] = []
    prev = 0.0
    for r in recs:
        sys_ha = ha(r, CROPPED) + ha(r, FALLOW)
        out.append((float(r[INTENSITY][0]), max(sys_ha - prev, 0.0), ha(r, CROPPED),
                    float(r[FERTILITY][0]), float(r[CLEARING_LABOUR][0]),
                    float(r[LAND_WORK_SHARE][0])))  # fmt: skip
        prev = sys_ha
    return out


SWIDA_STONE_10: list[tuple[float, ...]] = [
    (0.04924446292688632, 5.7768069264751265, 4.559889243632017,
     1.0010887242044009, 2083.3333333333335, 0.5006191782754915),
    (1.0307348900061282, 4.041626101924782, 6.021144549044132,
     0.41466769615565274, 1866.682617440188, 0.5482380225856887),
    (1.3974286473420596, 4.366320076682197, 7.247604416970871,
     0.31286269159263763, 2055.0619091004223, 0.5823584155072836),
    (1.6498513918803375, 4.60792911225116, 8.280601098717518,
     0.2516270694373847, 2197.096096738709, 0.6068067453646868),
    (1.8323036980771499, 4.782289217390758, 9.154400704674908,
     0.21031690607618742, 2304.08919563082, 0.624324739198752),
    (1.9670805838811884, 4.904487650084889, 9.899004127093917,
     0.18048290306973083, 2384.68122193829, 0.6368769302792984),
    (2.067310619218415, 4.986837606548388, 10.54016371977208,
     0.1579355777436162, 2445.459995462196, 0.6458709682048147),
    (2.141496836498284, 5.03956670324397, 11.099856739156733,
     0.14034178218782364, 2491.4193758319248, 0.6523154779869353),
    (2.195519832156224, 5.070123829050274, 11.595954931972502,
     0.1262672520750308, 2526.3226790315207, 0.6569331710271237),
    (2.233622604729322, 5.084232245053904, 12.04278280866017,
     0.1147843537960893, 2552.990057395544, 0.6602418926730375),
]  # fmt: skip
SWIDA_IRON_10: list[tuple[float, ...]] = [
    (0.04924446292688632, 19.515811789721955, 15.404693525909414,
     1.001088724204401, 1075.1494293303856, 0.5006191782754915),
    (1.0315396294120251, 34.17231068879623, 36.53739288116928,
     0.6356242213634791, 2001.1083211523808, 0.5482380225856888),
    (1.614768389334908, 37.269001551419215, 52.31428464193846,
     0.41128813819868637, 2203.377518019804, 0.5595836749980225),
    (1.955070434007637, 37.84375351333077, 63.0595675140862,
     0.2974075517268566, 2260.9898570121027, 0.40101084946483995),
    (2.1702263034361957, 26.384705325943543, 61.382064892188794,
     0.1761121945054679, 1627.64215424927, 0.4768655361989277),
    (2.2580746001506844, 31.4708207860931, 65.17499507572218,
     0.1755063979576175, 1942.6072770149633, 0.34205153346691664),
    (2.3417895283981, 21.560964908052227, 60.47412077025228,
     0.11212658202876039, 1397.2262021393076, 0.2453528701873833),
    (2.360029707919903, 14.35680748878005, 52.660234937360904,
     0.07449398817090969, 1004.3302615275867, 0.17636214727922883),
    (2.3406228930764064, 9.167378254815645, 44.41027881662037,
     0.05068020232853425, 722.9055337313441, 0.12735253679568628),
    (2.2986044176867138, 5.464406619958453, 36.929608480943884,
     0.035025684129477916, 522.3592819364943, 0.09286850003597952),
]  # fmt: skip
"""The settlement's years 1-10 under ``swA`` (stone, iron): (A₀, new land ha, cropped ha,
θ, clearing days, a); pinned by the commit that added them."""


@pytest.mark.parametrize("iron", [False, True])
def test_settlement_first_ten_years_swa(iron: bool) -> None:
    recs = settle_tools(swidden(), iron)
    got = years_table(recs)
    want = SWIDA_IRON_10 if iron else SWIDA_STONE_10
    assert len(want) == 10
    for g, w_ in zip(got, want, strict=True):
        assert g == pytest.approx(w_, rel=1e-6, abs=1e-12)
    cap = ClearingParams().season_share
    for r in recs:  # the clearing within the land workers' season, never reused
        assert 0.0 <= float(r[CLEARING_SHARE][0]) <= cap + 1e-12
    base_new = [row[1] for row in SETTLEMENT_10]
    assert max(row[1] for row in got) < 0.2 * max(base_new)  # the 391 ha chain is cut
    if not iron:  # stone: about 435 days/ha, the season of 100 persons ~ 9.6 ha a year
        assert max(row[1] for row in got) < 9.6 + 1.0


def test_unfunded_fallow_return_is_neither_cleared_nor_burned() -> None:
    """``docs/p7-swidA.md`` 訂正 (2026-12-25): with (almost) no clearing days a fallow return
    is not funded and stays fallow. The old code capped the unfunded return by the land still
    cropped, so once the crop was gone the whole return counted as cleared and burned every
    year (θ ≈ 0.003 with no crop and no clearing days)."""
    keys = (*KEYS, CLEARED_BACK)
    for iron in (False, True):
        ip = swidden(clearing=ClearingParams(season_share=1e-9))
        recs = settle_tools(ip, iron, years=14, keys_out=keys)
        for r in recs[8:]:
            assert ha(r, CROPPED) < 1e-6
            assert float(r[CLEARING_LABOUR][0]) < 1e-3
            assert float(r[CLEARED_BACK][0]) < 1e-6
            assert float(r[FERTILITY][0]) < 1e-6


def test_switch_crop_with_transfer() -> None:
    """Roots → millet in year 4: with ``transfer`` the released roots land is taken first
    (its cropped part free, its fallow at ``x̄_F``), so less new land is paid for."""
    sw = (4.0, ("millet",))
    on = settle_tools(swidden(), False, 6, switch=sw)
    off_ip = swidden()
    off_ip = dataclasses.replace(off_ip, fallow=dataclasses.replace(off_ip.fallow,
                                                                    transfer=False))  # fmt: skip
    off = settle_tools(off_ip, False, 6, switch=sw)
    sys_on = [ha(r, CROPPED) + ha(r, FALLOW) for r in on]
    sys_off = [ha(r, CROPPED) + ha(r, FALLOW) for r in off]
    assert sys_on[:4] == pytest.approx(sys_off[:4])
    assert sys_on[4] >= sys_off[4] - 1e-9


# -- the tool rules -------------------------------------------------------------------


def test_use_near_maker_and_make_spread() -> None:
    """R1: can-use only within ``D_u`` of a maker; R2's ``make_spread='migration'`` is
    accepted (the spread itself needs flows, see test_knowledge)."""
    from types import SimpleNamespace

    mesh = rectangle_mesh((0.0, 0.0, 1_000_000.0, 100_000.0), 10, 1)
    n = mesh.n_nodes
    kp = KnowledgeParams(keys=("iron",), kinds={"iron": "artefact"}, use_radius_km=300.0,
                         make_spread="migration")  # fmt: skip
    k = Knowledge(kp)
    k._validate()
    known = np.ones((n, 1), dtype=bool)
    since = np.zeros((n, 1))
    make = np.zeros((n, 1), dtype=bool)
    pts = np.asarray(mesh.nodes)
    maker = int(np.argmin(pts[:, 0] + pts[:, 1]))
    make[maker, 0] = True
    lost = k._near_maker(SimpleNamespace(mesh=mesh), known, since, make)  # type: ignore[arg-type]
    far = np.hypot(*(pts - pts[maker]).T) > 300_000.0 * (1 + 1e-9)
    assert lost == {"iron": int(far.sum())}
    assert not known[far, 0].any()
    assert known[~far, 0].all()
    assert np.isnan(since[far, 0]).all()


def test_pioneer_floor_starts_a_small_crop() -> None:
    """docs/p7-swidA.md §3.10: with the first-settlement floor a node whose crop labour is
    below ``m`` still works one settlement's land, so a winter-cereal settlement grows its
    cropland faster; roots (already most of the labour) change less."""

    def cropped(pioneer: bool, key: str) -> list[float]:
        ip = swidden(labour_split=LabourSplitParams(LAND_SHARE, pioneer=pioneer))
        return [ha(r, CROPPED) for r in settle_tools(ip, False, 10, (key,))]

    off, on = cropped(False, "winter_cereals"), cropped(True, "winter_cereals")
    assert off[0] == pytest.approx(on[0])  # the seed field in the first year
    assert on[-1] > 3.0 * off[-1]
    r_off, r_on = cropped(False, "roots"), cropped(True, "roots")
    assert r_on[-1] == pytest.approx(r_off[-1], rel=0.15)
    assert LabourSplitParams().pioneer is False
