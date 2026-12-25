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
    (0.04924446292688632, 5.7855766775303685, 4.5668115960691145,
     1.0010887242044009, 2083.3333333333203, 0.5006191782754915),
    (1.0307350105813793, 4.281491812699656, 6.214778760327576,
     0.42824311474908777, 1866.9326067210418, 0.5482380225856889),
    (1.4107332910949077, 4.692973978684645, 7.6257560769416175,
     0.32287802031795027, 2056.4478195544975, 0.5823584155072836),
    (1.6724462116206218, 4.993624658496579, 8.82258141692239,
     0.25909789547117157, 2200.0254069710186, 0.6068067453646866),
    (1.8613293028187718, 5.209515334159661, 9.835994258063007,
     0.21602838504586158, 2308.578722425946, 0.6243247391987519),
    (2.000559931901673, 5.360913433269111, 10.697519992998513,
     0.1849458743694723, 2390.5643027299666, 0.6368769302792981),
    (2.1038451580289808, 5.463497181970723, 11.436103547952005,
     0.16148748303890922, 2452.503637762981, 0.6458709682048147),
    (2.1800737199126345, 5.529296795315062, 12.076753032444616,
     0.14319991406311997, 2499.384658309651, 0.6523154779869353),
    (2.2353789686525696, 5.567470378682167, 12.640254651776623,
     0.12858554647834694, 2534.991282308449, 0.6569331710271239),
    (2.2741846190013026, 5.5849437709540695, 13.143428582033495,
     0.11667329936592169, 2562.17427173617, 0.6602418926730375),
]  # fmt: skip
SWIDA_IRON_10: list[tuple[float, ...]] = [
    (0.04924446292688632, 19.515811789721955, 15.404693525909414,
     1.001088724204401, 1075.1494293303856, 0.5006191782754915),
    (1.0315396294120251, 34.550424821770804, 36.835855092172764,
     0.6381407282699791, 2001.1083211523503, 0.5482380225856888),
    (1.6172347455446134, 37.85571472401925, 52.9626972201598,
     0.41329314476262735, 2203.4613157299173, 0.5595468213484911),
    (1.9594046614226874, 38.52304767228384, 64.00243957720417,
     0.2988452103184333, 2261.006063481409, 0.4009840746367993),
    (2.1757991986694467, 27.11486974076695, 62.55670490454093,
     0.17811480417821593, 1627.6972197727462, 0.47684635119630125),
    (2.2653911773608284, 32.197969617058334, 66.50369384097019,
     0.17652065125058342, 1942.7782780757393, 0.34203088199873066),
    (2.3498127488665324, 22.28711515856375, 61.91297002812549,
     0.11361880395368083, 1397.3530522222393, 0.2453355171176811),
    (2.3692005611027547, 15.064038668979208, 54.16940032029735,
     0.07625347611705138, 1004.4353065058054, 0.17633618901757375),
    (2.351158459505619, 9.845851516074447, 45.958170734073015,
     0.0526035414760511, 722.9505090425879, 0.12729081565385894),
    (2.31061184880725, 6.1073408540536605, 38.4915863712846,
     0.03704472523854286, 522.2419668955758, 0.09270312451165968),
]  # fmt: skip
"""The settlement's years 1-10 under ``swA`` (stone, iron): (A₀, new land ha, cropped ha,
θ, clearing days, a); pinned by the commit that added them, re-pinned when the returning
fallow came to be paid on the system actually realised (docs/p7-entry.md §1.4: new land up
to 10 % (stone) and 12 % (iron) more)."""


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
