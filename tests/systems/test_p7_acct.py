"""The land and labour accounting of the cultivation intensity (``docs/p7-acct.md``): the
land allocated once (``IntensityParams.land_once``), no seed field or fire where nobody
lives (``inhabited_only``) and the fallow history kept when a field changes crop within a
fallow rule (``FallowParams.pooled``). All off by default.

The settlement (100 farm persons on 28 km², roots only, population and climate fixed,
``docs/p7-qualitative-review.md`` §2.1) records its first ten years as the baseline of the
later swidden stage; its numbers are pinned (the values of the commit that added them)."""

from __future__ import annotations

import dataclasses
from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from systems_support import make_world

from eranshahr.data.domestication import KNOWLEDGE_KEYS
from eranshahr.engine import Simulation, System
from eranshahr.engine.system import param
from eranshahr.layers import ConstantLayer
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.systems import ProductionParams, ProductionSystem
from eranshahr.systems.agriculture import KnownCrops
from eranshahr.systems.common import KNOWN_CROPS, LIVELIHOODS, POPULATION
from eranshahr.systems.cropland import (
    INTENSITY,
    CroplandParams,
    InfieldParams,
    IntensityParams,
    StockParams,
)
from eranshahr.systems.fallow import (
    CROPPED,
    FALLOW,
    FERTILITY,
    OMEGA,
    VEGETATION,
    BurnParams,
    FallowParams,
    RegrowthParams,
    cropped_share,
    fallow_step,
)
from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS, WorldLand, WorldLandParams
from eranshahr.systems.production import _fallow_rules, _pooled_fallow

H = 100_000.0
NAMES = [lv.name for lv in WORLD_LIVELIHOODS]
CROP_ROWS = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
CROPS = [NAMES[i] for i in CROP_ROWS]
DAYS = np.array([WORLD_LIVELIHOODS[i].labour_days for i in CROP_ROWS], dtype=np.float64)
# the P7 main setting (scripts/p7_cap.py infield-g, scripts/p7_burn.py "know")
THRESHOLDS = {
    "roots": 0.0, "milpa": 0.0, "rain": 0.33, "stream": 0.33, "millet": 0.33,
    "andean": 0.33, "canal": 0.66, "qanat": 0.66, "paddy": 0.66, "dates": 0.66,
}  # fmt: skip
STOCK = StockParams(efficiency=2.5e-3 * 165.0 / 25.0, upkeep=165.0, reversion=1.0 / (165.0 * 25.0))
X0, XT = 0.10, 0.40
CHI = float(np.log(XT * (1 - X0) / (X0 * (1 - XT))))
RHO = RegrowthParams(rate=float((np.log(0.9 / 0.1) - np.log(X0 / (1 - X0))) / 66.0),
                     precip=(1000.0, 2000.0), dry=1.0, temp=(0.0, 20.0), cold=1.0)  # fmt: skip
SWIDDEN = ("roots", "milpa")


def main_intensity(**kw: Any) -> IntensityParams:
    """The P7 main setting's intensity (the ``know`` variant) with ``kw`` changed."""
    fp = FallowParams(cropping_years=dict.fromkeys(SWIDDEN, 2.0), chi=dict.fromkeys(SWIDDEN, CHI),
                      regrowth=RHO, choice=True, pooled=kw.pop("pooled", False))  # fmt: skip
    bp = BurnParams(conversion=1.0, burned=SWIDDEN, regrowth=RHO, per_area=True, burnt_only=True)
    base = IntensityParams(STOCK, THRESHOLDS, "proportional", over="land", steep_upkeep=1.0,
                           workers="farm", infield=InfieldParams(), fallow=fp, burn=bp,
                           width=True)  # fmt: skip
    return dataclasses.replace(base, **kw)


class FixedKnowledge(System):
    """The crop knowledge, the same at every node; ``switch`` = ``(t, keys)`` replaces the
    known keys from year ``t``."""

    name = "knowledge"
    outputs = (KNOWN_CROPS,)

    def __init__(self, keys: tuple[str, ...], switch: tuple[float, tuple[str, ...]] | None = None):
        super().__init__()
        self.keys = keys
        self.switch = switch

    def _known(self, n: int, keys: tuple[str, ...], t: float) -> KnownCrops:
        known = np.zeros((n, len(KNOWLEDGE_KEYS)), dtype=bool)
        for k in keys:
            known[:, KNOWLEDGE_KEYS.index(k)] = True
        return KnownCrops(tuple(KNOWLEDGE_KEYS), known, np.where(known, t, np.nan))

    def initialize(self, ctx: Any) -> Any:
        return {KNOWN_CROPS: self._known(ctx.mesh.n_nodes, self.keys, ctx.t)}

    def run(self, ctx: Any) -> Any:
        if self.switch is not None and abs(ctx.t - self.switch[0]) < 1e-9:
            return {KNOWN_CROPS: self._known(ctx.mesh.n_nodes, self.switch[1], ctx.t)}
        return {}


def settlement_world(land_km2: float = 28.0, **values: float) -> Any:
    mesh = rectangle_mesh((0.0, 0.0, 2 * H, H), 2, 1)
    mass = float(np.asarray(mesh_mass(mesh))[0])
    kw: dict[str, Any] = {"cropland_fraction": 0.0, "temperature": 25.0, "precipitation": 2000.0,
                          "land_fraction": land_km2 * 1e6 / mass, **values}  # fmt: skip
    return make_world(mesh, layers=[ConstantLayer("elevation", 200.0)], **kw)


def mesh_mass(mesh: Any) -> Any:
    return make_world(mesh).mass


N_NODES = settlement_world().mesh.n_nodes


def settle(
    ip: IntensityParams,
    years: int,
    farm: float = 100.0,
    keys: tuple[str, ...] = ("roots",),
    switch: tuple[float, tuple[str, ...]] | None = None,
    world: Any = None,
    initial: dict[str, Any] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Run production alone (population fixed) for ``years`` and record each year's
    intensity, cropped and fallow land, fertility and vegetation (node 0 and 1 alike)."""
    w = settlement_world() if world is None else world
    pp = ProductionParams(livelihoods=WORLD_LIVELIHOODS, world=WorldLandParams(),
                          cropland=CroplandParams(intensity=ip), crop_knowledge=True)  # fmt: skip
    sigma = float(param(pp.rural_nonfarm))
    pop = np.full(w.mesh.n_nodes, farm / (1.0 - sigma))
    init = {POPULATION: pop, **(initial or {})}
    sim = Simulation(w, [FixedKnowledge(keys, switch), ProductionSystem(pp)], t0=0.0,
                     t1=float(years), seed=0, initial=init)  # fmt: skip
    out = []
    for t in range(1, years + 1):
        sim.run(until=float(t))
        rec = {k: np.array(sim.state[k].value, dtype=np.float64)
               for k in (INTENSITY, CROPPED, FALLOW, FERTILITY, VEGETATION, OMEGA)}  # fmt: skip
        rec["mass"] = np.asarray(w.mass, dtype=np.float64)
        out.append(rec)
    return out


def ha(rec: dict[str, np.ndarray], key: str) -> float:
    """Node 0's land in ``key`` (all crops, ha)."""
    return float(rec[key][0].sum() * rec[OMEGA][0] * rec["mass"][0] / 1e4)


# -- 1. the land allocated once ---------------------------------------------------------


def two_crops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Millet and rain-fed paddy (the same seed, fodder and loss shares) with the same
    yield per m² everywhere; no other crop grows, no stream water (all land rain-fed)."""
    from eranshahr.systems.livelihoods import LandContext

    zero = property(lambda self: np.zeros(self.env.n))
    for name in ("chi", "gamma"):
        monkeypatch.setattr(LandContext, name, property(lambda self: np.zeros(self.n)))
    monkeypatch.setattr(WorldLand, "v_paddy_rain", property(lambda self: self.v_millet))
    for name in ("v_rain", "v_milpa", "v_roots", "v_andean", "v_canal"):
        monkeypatch.setattr(WorldLand, name, zero)


def accounting(once: bool, years: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recorded planted land, the land implied by the reference labour and the land
    implied by the potential (m², ``(K_crops, N)``) of the two equal crops, no fallow."""
    ip = dataclasses.replace(
        main_intensity(), thresholds={}, fallow=FallowParams(), burn=None, land_once=once
    )
    w = settlement_world(land_km2=200.0, temperature=18.0, precipitation=900.0)
    pp = ProductionParams(livelihoods=WORLD_LIVELIHOODS, world=WorldLandParams(),
                          cropland=CroplandParams(intensity=ip), crop_knowledge=True)  # fmt: skip
    pop = np.full(w.mesh.n_nodes, 2000.0)
    sim = Simulation(w, [FixedKnowledge(("millet", "rice")), ProductionSystem(pp)], t0=0.0,
                     t1=float(years), seed=0, initial={POPULATION: pop}).run()  # fmt: skip
    lv = sim.state[LIVELIHOODS].value
    om = np.asarray(sim.state[OMEGA].value) * np.asarray(w.mass)
    rec = np.asarray(sim.state[CROPPED].value).T * om[None, :]
    work = float(param(pp.work_days))
    labour = np.asarray(lv.reference)[CROP_ROWS] * 1e4 * work / DAYS[:, None]
    return rec, labour, np.asarray(lv.potential)[CROP_ROWS]


def test_land_once_two_equal_crops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review #1: with two crops of equal yield the recorded planted land, the land of the
    reference labour and the land of the potential agree with ``land_once``; without it
    the reference labour (and the potential) cover half the recorded land."""
    two_crops(monkeypatch)
    i_m, i_p = CROPS.index("millet"), CROPS.index("paddy")
    rec0, lab0, pot0 = accounting(False)
    rec1, lab1, pot1 = accounting(True)
    for rec in (rec0, rec1):  # equal yields, equal shares
        assert rec[i_m] == pytest.approx(rec[i_p], rel=1e-9)
        assert (rec[i_m] > 0).all()
        assert rec.sum(axis=0) == pytest.approx(rec[[i_m, i_p]].sum(axis=0), rel=1e-12)
    assert lab1 == pytest.approx(rec1, rel=1e-9, abs=1e-6)  # recorded = reference labour
    assert lab0[[i_m, i_p]] == pytest.approx(0.5 * rec0[[i_m, i_p]], rel=1e-9)
    # the net potential per recorded m² is one net yield with land_once, half without
    y1 = pot1[[i_m, i_p]] / rec1[[i_m, i_p]]
    y0 = pot0[[i_m, i_p]] / rec0[[i_m, i_p]]
    assert y1[0] == pytest.approx(y1[1], rel=1e-9)
    assert y0 == pytest.approx(0.5 * y1, rel=1e-9)


def test_land_once_needs_the_infield() -> None:
    ip = dataclasses.replace(main_intensity(land_once=True), infield=None)
    w = settlement_world()
    pp = ProductionParams(livelihoods=WORLD_LIVELIHOODS, world=WorldLandParams(),
                          cropland=CroplandParams(intensity=ip), crop_knowledge=True)  # fmt: skip
    sim = Simulation(w, [FixedKnowledge(("roots",)), ProductionSystem(pp)], t0=0.0, t1=1.0,
                     seed=0, initial={POPULATION: np.full(w.mesh.n_nodes, 100.0)})  # fmt: skip
    with pytest.raises(ValueError, match="infield"):
        sim.run()


def test_land_classes_cap_the_irrigated_crops() -> None:
    """``infield_plant`` with classes: no class is planted beyond its share of ``Ω``."""
    from eranshahr.systems.cropland import infield_plant

    # rows: rain-fed crop 0, irrigated crop 1 (high yield), irrigated crop 2
    food = np.array([[1.0], [5.0], [2.0]])
    share = np.array([[0.8], [0.2]])
    f, _, _ = infield_plant(np.array([1e4]), np.array([50.0]), food, np.zeros(3), np.ones(1),
                            np.array([3.0]), STOCK, InfieldParams(), width=True,
                            classes=np.array([0, 1, 1]), class_share=share)  # fmt: skip
    assert f[1:, 0].sum() <= 0.2 + 1e-12
    assert f[0, 0] <= 0.8 + 1e-12
    assert f[1, 0] / f[2, 0] == pytest.approx(5.0 / 2.0, rel=1e-9)  # w = p / Σ_class p


# -- 2. no seed field or fire where nobody lives -----------------------------------------


def test_uninhabited_land_does_not_burn() -> None:
    """Review #3: at zero population the seed field (the crop known) is cleared and its
    fallow returns burn; with ``inhabited_only`` there is no seed field, no fire, no
    intensity, and the vegetation regrows."""
    old = settle(main_intensity(), 20, farm=0.0)
    th = max(float(r[FERTILITY][0]) for r in old)
    a0 = max(float(r[INTENSITY][0]) for r in old)
    planted = max(ha(r, CROPPED) + ha(r, FALLOW) for r in old)
    assert th == pytest.approx(OLD_UNINHABITED["theta_max"], rel=1e-6)
    assert a0 == pytest.approx(OLD_UNINHABITED["A0_max"], rel=1e-6)
    assert planted == pytest.approx(OLD_UNINHABITED["system_ha_max"], rel=1e-6)
    for init in ({}, {VEGETATION: np.full(N_NODES, 0.5)}):
        new = settle(main_intensity(inhabited_only=True), 20, farm=0.0, initial=init)
        for r in new:
            assert r[FERTILITY][0] == 0.0
            assert r[INTENSITY][0] == 0.0
            assert r[CROPPED][0].sum() == 0.0
            assert r[FALLOW][0].sum() == 0.0
    x = [float(r[VEGETATION][0]) for r in new]
    assert all(b > a for a, b in pairwise(x))  # the natural regrowth
    assert x[-1] < 1.0


OLD_UNINHABITED = {"theta_max": 0.03458211702858682, "A0_max": 0.427659512199711,
                   "system_ha_max": 1.0000000000000002}  # fmt: skip
"""The zero-population repro without the fix (mature vegetation, 20 years; the review's
``θ`` max 0.0346): the 1 ha seed field burns."""


def test_inhabited_land_still_gets_a_seed_field() -> None:
    """With people the seed field and its burning stay (``inhabited_only`` changes only
    the nodes where nobody lives)."""
    a = settle(main_intensity(), 3)
    b = settle(main_intensity(inhabited_only=True), 3)
    for ra, rb in zip(a, b, strict=True):
        for k in ra:
            assert np.array_equal(ra[k], rb[k])


# -- 3. the fallow history kept within a fallow rule ---------------------------------------


def test_pooled_fallow_review_table() -> None:
    """Qualitative review §2.3: roots at its steady state on 10 % of the land, the share
    moved to milpa (same rule). Separately the move is new land (planted 0.69 % → 7.89 %
    of the land at 100 %); pooled it is the same field."""
    rho = RHO.rate
    tau_p, tau_f = 2.0, CHI / rho
    big_r = float(cropped_share(tau_p, tau_f))
    c = 0.10
    p0 = np.array([[big_r * c], [0.0]])  # roots, milpa
    f0 = np.array([[(1 - big_r) * c], [0.0]])
    tp, tf = np.full((2, 1), tau_p), np.full((2, 1), tau_f)
    groups = _fallow_rules(FallowParams(cropping_years=dict.fromkeys(SWIDDEN, 2.0),
                                        chi=dict.fromkeys(SWIDDEN, CHI)),
                           list(SWIDDEN), np.array([True, True]))  # fmt: skip
    assert len(groups) == 1
    got = {}
    for moved in (0.0, 0.1, 1.0):
        system = np.array([[(1 - moved) * c], [moved * c]])
        sep = fallow_step(p0, f0, system, tp, tf, 1.0)
        pool = _pooled_fallow(p0, f0, system, tp, tf, 1.0, groups)
        got[moved] = (float(sep[0].sum()), float(pool[0].sum()))
    assert got[0.0][0] == pytest.approx(0.0069, abs=5e-5)
    assert got[0.1][0] == pytest.approx(0.0141, abs=5e-5)
    assert got[1.0][0] == pytest.approx(0.0789, abs=5e-5)
    for moved in (0.1, 1.0):
        assert got[moved][1] == pytest.approx(got[0.0][1], rel=1e-12)


def test_crop_swap_within_a_rule_changes_no_land_total(monkeypatch: pytest.MonkeyPatch) -> None:
    """Renaming the crop of a field within a fallow rule (roots → milpa of the same yield
    from year 15) leaves the planted, fallow and burned land and the intensity as if the
    crop had stayed (pooled); separately the switch is a jump of new land."""
    from eranshahr.systems.livelihoods import ramp

    def roots_like(key: str) -> Any:  # the roots' yield where ``key`` is known
        def get(self: Any) -> np.ndarray:
            e, q = self.env, self.p
            out: np.ndarray = (param(q.roots_yield) * e.crops * ramp(e.tmp, *q.roots_temp)
                               * ramp(e.prc, *q.roots_water) * self.avail(key))  # fmt: skip
            return out

        return property(get)

    monkeypatch.setattr(WorldLand, "v_roots", roots_like("roots"))
    monkeypatch.setattr(WorldLand, "v_milpa", roots_like("maize"))
    stay = settle(main_intensity(pooled=True), 25)
    swap = settle(main_intensity(pooled=True), 25, switch=(15.0, ("maize",)))
    for ra, rb in zip(stay, swap, strict=True):
        for k in (INTENSITY, FERTILITY, VEGETATION):
            assert rb[k] == pytest.approx(ra[k], rel=1e-9, abs=1e-15)
        for k in (CROPPED, FALLOW):
            assert rb[k].sum(axis=1) == pytest.approx(ra[k].sum(axis=1), rel=1e-9, abs=1e-15)
    i_r, i_m = CROPS.index("roots"), CROPS.index("milpa")
    assert swap[-1][CROPPED][0, i_r] == 0.0
    assert swap[-1][CROPPED][0, i_m] > 0.0
    sep_stay = settle(main_intensity(), 25)
    sep_swap = settle(main_intensity(), 25, switch=(15.0, ("maize",)))
    jump = ha(sep_swap[15], CROPPED) / ha(sep_stay[15], CROPPED)
    assert jump > 2.0


# -- 4. the settlement baseline (the first ten years) --------------------------------------


SETTLEMENT_10: list[tuple[float, float, float, float]] = [
    (0.06964218734298153, 27.599525713745454, 21.78552650854204, 1.0027218105110025),
    (1.0565138728556693, 391.0974298676428, 322.235582491218, 0.9375399662423857),
    (1.9358205925283105, 337.04754934911614, 466.40052345227963, 0.4145381408061834),
    (2.267450952335598, 119.04637798603562, 388.2636342293758, 0.11729577120746741),
    (2.294608062985626, 9.659600584974783, 259.678848948619, 0.024200280240531478),
    (2.229451636626324, 0.0, 172.54328253819764, 0.019478176657481493),
    (2.1622541092318697, 0.0, 122.11185319848366, 0.02119401129519201),
    (2.0994077736096424, 0.0, 92.8900381621864, 0.02227318288457897),
    (2.0401177986601837, 0.0, 75.70623264849482, 0.023007534627307875),
    (1.9839067764793303, 0.0, 65.33061012033986, 0.023549334307460614),
]
"""The 100-person settlement, years 1-10: (A₀, new land ha, cropped ha, θ) of the main
setting with all three fixes (pinned by the commit that added it)."""


def virgin(n: int = 6) -> dict[str, Any]:
    """A new settlement on virgin land: last year's ``A₀``, ``P`` and ``F`` zero, the
    vegetation mature (``docs/p7-qualitative-review.md`` §2.1)."""
    k = len(CROPS)
    return {INTENSITY: np.zeros(n), CROPPED: np.zeros((n, k)), FALLOW: np.zeros((n, k)),
            VEGETATION: np.ones(n)}  # fmt: skip


def settlement_years(ip: IntensityParams, years: int = 10) -> list[tuple[float, ...]]:
    recs = settle(ip, years, initial=virgin(N_NODES))
    out: list[tuple[float, ...]] = []
    prev_sys = 0.0
    for r in recs:
        sys_ha = ha(r, CROPPED) + ha(r, FALLOW)
        out.append((float(r[INTENSITY][0]), max(sys_ha - prev_sys, 0.0), ha(r, CROPPED),
                    float(r[FERTILITY][0])))  # fmt: skip
        prev_sys = sys_ha
    return out


def test_settlement_first_ten_years() -> None:
    """``docs/p7-qualitative-review.md`` §2.1: the first years of a settlement (the
    clearing's self-amplification is the later stage's; the numbers are its baseline)."""
    fixed = settlement_years(main_intensity(land_once=True, inhabited_only=True, pooled=True))
    plain = settlement_years(main_intensity())
    for a, b in zip(fixed, plain, strict=True):  # one crop, people: the fixes change nothing
        assert a == pytest.approx(b, rel=1e-9, abs=1e-15)
    assert len(SETTLEMENT_10) == 10
    for got, want in zip(fixed, SETTLEMENT_10, strict=True):
        assert got == pytest.approx(want, rel=1e-6, abs=1e-12)
    assert fixed[1][1] > 300.0  # the second year's clearing, 3.9 ha a person (§2.1)
