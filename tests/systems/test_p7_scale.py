"""``docs/p7-scale.md`` §1 (step 0): the unit tests of ``docs/p7-returns-design.md`` §5.1-§5.2
with the inputs and expected values given there. The representative settlement scaled by
``z = max(1, N_f/m)`` (``EntryParams.scale``, §2.1), the seed field per settlement
(``CroplandParams.seed_rule="settlements"``, §2.2), the area and person-days, the capped
production function, the price and allocation, the carrying capacity, the four paths and the
two R3 exceptions (``BudgetParams.herd_revert``, ``herd_without_arable``)."""

from __future__ import annotations

import copy
import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import p7_ret as ret  # noqa: E402
from eranshahr.engine import Simulation  # noqa: E402
from eranshahr.layers import LayerSet  # noqa: E402
from eranshahr.mesh.spec import rectangle_mesh  # noqa: E402
from eranshahr.state.world import World  # noqa: E402
from eranshahr.systems import ProductionSystem  # noqa: E402
from eranshahr.systems import returns as rt  # noqa: E402
from eranshahr.systems.clearing import LAND_SPLIT, BudgetParams, clearing_days  # noqa: E402
from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS, POPULATION  # noqa: E402
from eranshahr.systems.cropland import CroplandParams  # noqa: E402
from eranshahr.systems.entry import (  # noqa: E402
    HERD,
    EntryParams,
    NodalLayer,
    apply_move,
    herd_candidates,
    herd_rows,
    judge,
    representative,
)
from eranshahr.systems.production import labour_transition  # noqa: E402

T0 = -7049.0
STREAM = ret.NAMES.index("stream")
HUNTER = ret.NAMES.index("hunter")
PASTORAL = ret.NAMES.index("pastoral")
Q_STREAM = (0.1, 0.1, 0.8)  # the s_land proportions of a 0.2 land share: the review's split
DELTA = 0.01


def _seeded(pp: Any, seed_ha: float, rule: str) -> Any:
    cl = dataclasses.replace(pp.cropland, seed_area=seed_ha * 1e4, seed_rule=rule)
    return dataclasses.replace(pp, cropland=cl)


@dataclasses.dataclass(frozen=True)
class Site(ret.Settlement):
    """``ret.Settlement`` with the seed field ``seed_ha`` (ha) under ``rule`` and an optional
    ``seed_scale`` of its world (the representative settlement's)."""

    seed_ha: float = 1.0
    rule: str = "fixed"
    seed_scale: float | None = None

    def params(self) -> Any:
        return _seeded(super().params(), self.seed_ha, self.rule)

    def world(self) -> World:
        w = super().world()
        if self.seed_scale is None:
            return w
        data = {"seed_scale": np.full(w.mesh.n_nodes, self.seed_scale)}
        return World(w.mesh, w.layers, {}, (), data=data)


def ne_site(farm: float, land_km2: float, seed_ha: float = 1.0, rule: str = "fixed") -> Site:
    """The review's small test (``docs/p7-rep-review.md`` appendix): open land, winter cereals."""
    base = ret.ne_settlement(True)
    return Site(("winter_cereals",), farm=farm, land_km2=land_km2, budget=base.budget,
                climate=base.climate, t0=T0, seed_ha=seed_ha, rule=rule)  # fmt: skip


def hunters() -> np.ndarray:
    a = np.zeros(len(ret.NAMES))
    a[HUNTER] = 1.0
    return a


def node_mp(site: Site) -> float:
    """The node's first-year crop MP with 1 % of the hunters' days in ``stream``."""
    a = hunters()
    a[STREAM], a[HUNTER] = DELTA, 1.0 - DELTA
    new, _ = site.step(site.virgin(a, (0.1, 0.1)), T0)
    live = new[LIVELIHOODS]
    k = STREAM
    return float((1.0 - live.alpha[k]) * live.output[k, 0] / live.labour[k, 0])


# -- the representative of a node of a world of identical nodes ---------------------------


def _entry_params(scale: bool, land: str = "node", horizon: int = 1) -> EntryParams:
    return EntryParams(horizon=horizon, land=land, scale=scale)


def captured(site: Site, ep: EntryParams, keys: tuple[str, ...] = ("winter_cereals",)) -> Any:
    """The production system and context of the entry judgement in the first year of a world
    whose every node is ``site`` (hunters only, the crops and herds idle)."""
    assert site.budget is not None
    bud = dataclasses.replace(site.budget, entry=ep, initial=(0.1, 0.1))
    pp = _seeded(ret.production_params(bud), site.seed_ha, site.rule)
    w = site.world()
    st = site.virgin(hunters(), (0.1, 0.1))
    prod = ProductionSystem(pp)
    sim = Simulation(w, [ret.FixedKnowledge(keys), ret.FixedTools(False), prod], t0=T0,
                     t1=T0 + 1.0, seed=0, initial=st)  # fmt: skip
    got: list[Any] = []
    orig = ProductionSystem._entry

    def spy(self: Any, ctx: Any, *a: Any) -> Any:
        got.append((self, Held(ctx), copy.deepcopy(a)))
        return orig(self, ctx, *a)

    ProductionSystem._entry = spy  # type: ignore[method-assign,assignment]
    try:
        sim.run()
    finally:
        ProductionSystem._entry = orig  # type: ignore[method-assign]
    system, ctx, (_, _, _, farm, arable) = got[0]
    return system, ctx, float(farm[0]), float(arable[0])


class Held:
    """The context of a system call with its state copied at the call (the context's own
    state moves on with the run)."""

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self.state = {k: copy.deepcopy(ctx.state[k]) for k in ctx.state}
        self.t = float(ctx.t)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)


def rep_mp(system: Any, ctx: Any, farm: float, arable: float, z: float | None = None) -> Any:
    rep, st = representative(system, ctx, 0, farm, arable, z=z)
    move = (ret.CROP_ROW, STREAM, Q_STREAM, DELTA)
    s, sp = apply_move(np.asarray(st[LABOUR_SHARES])[0], np.asarray(st[LAND_SPLIT])[0], move)
    cur = dict(st)
    cur[LABOUR_SHARES] = np.tile(s, (rep.n, 1))
    cur[LAND_SPLIT] = np.tile(sp, (rep.n, 1))
    new, _ = rep.step(cur, T0)
    live = new[LIVELIHOODS]
    k = STREAM
    return float((1.0 - live.alpha[k]) * live.output[k, 0] / live.labour[k, 0]), rep


SIZES = ((100.0, 250.0), (400.0, 1000.0), (1000.0, 2500.0), (40.0, 100.0))
NODE_MP = {100.0: 40.49, 400.0: 17.63, 1000.0: 10.17}
"""``docs/p7-returns-design.md`` §5.1 (rounded): the node's first-year crop MP, seed 1 ha."""


@pytest.mark.parametrize(("farm", "land"), SIZES)
def test_scale_reproduces_the_node(farm: float, land: float) -> None:
    """§2.1: the scaled settlement (``N_f/z`` persons, ``L/z``, ``1/z`` ha) has the node's
    first-year crop MP; R2's (100 persons, ``L/max(N_f/m, 1)``, 1 ha) has 40.49 whatever the
    node; ``ΔQ_N = z ΔQ_R`` and ``G`` per the person-days moved is the node's."""
    site = ne_site(farm, land)
    mp_node = node_mp(site)
    if farm in NODE_MP:
        assert mp_node == pytest.approx(NODE_MP[farm], abs=0.005)
    system, ctx, f, a = captured(site, _entry_params(True))
    assert f == pytest.approx(farm, rel=1e-12)
    mp_s1, rep = rep_mp(system, ctx, f, a)
    z = max(1.0, farm / 100.0)
    assert rep.z == pytest.approx(z, rel=1e-12)
    assert rep.farm == pytest.approx(farm / z, rel=1e-12)
    assert rep.land_km2 == pytest.approx(land / z, rel=1e-12)
    assert mp_s1 == pytest.approx(mp_node, rel=1e-9)
    r2_sys, r2_ctx, f2, a2 = captured(site, _entry_params(False))
    mp_r2, _ = rep_mp(r2_sys, r2_ctx, f2, a2)
    assert mp_r2 == pytest.approx(40.49, abs=0.005)  # 100 persons, L/z (40: 100 km²), 1 ha
    if farm != 100.0:
        assert abs(mp_r2 / mp_node - 1.0) > 0.05
    # ΔQ_N = z ΔQ_R over a few years (the node: z = 1 on the same mesh)
    years = 3
    move = (ret.CROP_ROW, STREAM, Q_STREAM, DELTA)
    dq = {}
    for zz in (None, 1.0):
        r, st = representative(system, ctx, 0, f, a, z=zz)
        y_out, plan = r.path(st, T0, years)
        y_in, _ = r.path(st, T0, years, plan, move)
        dq[zz] = (sum(y_in) - sum(y_out), r.farm)
    (dq_r, farm_r), (dq_n, farm_n) = dq[None], dq[1.0]
    assert dq_n == pytest.approx(z * dq_r, rel=1e-9)
    assert dq_n / (DELTA * farm_n) == pytest.approx(dq_r / (DELTA * farm_r), rel=1e-9)


@pytest.mark.parametrize(("farm", "land"), SIZES)
def test_seed_per_settlement_is_scale_free(farm: float, land: float) -> None:
    """§2.2: the node's seed field ``B_0 N_f/m`` (40 persons: 0.4 ha, not 1 ha): the same
    density gives 40.49 at every size, and so does the scaled settlement."""
    site = ne_site(farm, land, rule="settlements")
    assert node_mp(site) == pytest.approx(40.49, abs=0.005)
    assert node_mp(site) == pytest.approx(node_mp(ne_site(100.0, 250.0)), rel=1e-9)
    system, ctx, f, a = captured(site, _entry_params(True))
    mp, rep = rep_mp(system, ctx, f, a)
    assert "seed_scale" not in rep.world.data  # its own N_f/z gives B_N / z
    assert mp == pytest.approx(node_mp(site), rel=1e-9)


def test_scale_needs_the_node_land_and_is_off_by_default() -> None:
    assert EntryParams().scale is False
    assert CroplandParams().seed_rule == "fixed"
    with pytest.raises(ValueError, match="scale"):
        EntryParams(scale=True)
    with pytest.raises(ValueError, match="seed_rule"):
        CroplandParams(seed_rule="household")
    with pytest.raises(ValueError, match="infield"):
        CroplandParams(seed_rule="settlements")


# -- batched and one by one (the settlements of different sizes on one mesh) ---------------

SITES = (  # temperature, precipitation, elevation, land fraction, open share, farm persons
    (18.0, 550.0, 200.0, 0.9, 1.0, 100.0),
    (25.0, 2000.0, 50.0, 1.0, 0.0, 300.0),
    (3.0, 700.0, 2500.0, 0.8, 0.0, 100.0),
    (22.0, 150.0, 400.0, 1.0, 0.5, 40.0),
    (10.0, 800.0, 100.0, 0.6, 0.0, 2000.0),
    (27.0, 900.0, 800.0, 1.0, 0.2, 150.0),
    (26.0, 1800.0, 10.0, 0.4, 0.0, 500.0),
    (6.0, 450.0, 1500.0, 0.7, 0.3, 80.0),
)
KEYS = ("winter_cereals", "rice", "millet", "roots", "maize", "livestock")


def sites_world() -> World:
    mesh = rectangle_mesh((0.0, 0.0, 3 * ret.H, ret.H), 3, 1)
    cols = {"temperature": 0, "precipitation": 1, "elevation": 2, "land_fraction": 3,
            "swida_open_share": 4}  # fmt: skip
    layers = [NodalLayer(k, np.array([s[i] for s in SITES])) for k, i in cols.items()]
    layers += [NodalLayer(k, np.zeros(len(SITES)))
               for k in ("cropland_fraction", "irrigated_fraction")]  # fmt: skip
    return World(mesh, LayerSet.of(*layers), {}, ())


def sites_params(batch: bool, rule: str, horizon: int = 4) -> Any:
    bud = BudgetParams(land_share=ret.LAND_SHARE, initial=(0.1, 0.1), clearing=ret._clearing(True),
                       entry=EntryParams(horizon=horizon, batch=batch, land="node",
                                         scale=True))  # fmt: skip
    return _seeded(ret.production_params(bud), 1.0, rule)


@pytest.fixture(scope="module")
def sites_start() -> dict[str, Any]:
    """The sites' year from the equal-marginal-product start without crop knowledge (as
    ``tests/systems/test_entry_batch.py``): every crop share 0."""
    w = sites_world()
    p = sites_params(False, "fixed")
    ip = dataclasses.replace(p.cropland.intensity, budget=None)
    p = dataclasses.replace(p, cropland=dataclasses.replace(p.cropland, intensity=ip))
    farm = np.array([s[5] for s in SITES])
    st = ret.ne_settlement(True).virgin(np.zeros(len(ret.NAMES)), (0.1, 0.1))
    n = w.mesh.n_nodes
    st = {k: (np.repeat(v[:1], n, axis=0) if isinstance(v, np.ndarray) else v)
          for k, v in st.items() if k != LABOUR_SHARES}  # fmt: skip
    st[POPULATION] = farm / 0.9
    sim = Simulation(w, [ret.FixedKnowledge(("livestock",)), ret.FixedTools(False),
                         ProductionSystem(p)], t0=-7000.0, t1=-6999.0, seed=0,
                     initial=st)  # fmt: skip
    sim.run()
    out = {k: (v.value.copy() if isinstance(v.value, np.ndarray) else v.value)
           for k, v in sim.state.items()}  # fmt: skip
    out[LAND_SPLIT] = np.tile(np.array([0.1, 0.1]), (n, 1))
    return out


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(
            _same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a)
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


@pytest.mark.parametrize("rule", ["fixed", "settlements"])
def test_scaled_batch_is_bit_identical(sites_start: dict[str, Any], rule: str) -> None:
    """The scaled settlements of different sizes (40-2,000 farm persons) on one mesh: the same
    decisions and next state as judged one by one, bit for bit; their seed fields and moved
    person-days differ by site."""
    out = {}
    for batch in (False, True):
        prod = ProductionSystem(sites_params(batch, rule))
        sim = Simulation(sites_world(), [ret.FixedKnowledge(KEYS), ret.FixedTools(False), prod],
                         t0=-6999.0, t1=-6998.0, seed=0, initial=dict(sites_start))  # fmt: skip
        got: list[Any] = []
        orig = ProductionSystem._entry

        def spy(self: Any, ctx: Any, *a: Any, got: list[Any] = got, orig: Any = orig) -> Any:
            got.append((self, Held(ctx), copy.deepcopy(a)))
            return orig(self, ctx, *a)

        ProductionSystem._entry = spy  # type: ignore[method-assign,assignment]
        try:
            sim.run()
        finally:
            ProductionSystem._entry = orig  # type: ignore[method-assign]
        out[batch] = (prod, sim.state, got[0])
    one, s_one, (system, ctx, (_, _, _, farm, arable)) = out[False]
    many, s_many, _ = out[True]
    assert len(one.entry_record) >= 6
    assert one.entry_record.keys() == many.entry_record.keys()
    for node, res in one.entry_record.items():
        assert _same(res, many.entry_record[node]), node
    for key in s_one:
        assert _same(s_one[key].value, s_many[key].value), key
    farms, seeds = set(), set()
    for node in range(len(SITES)):
        rep, _ = representative(system, ctx, node, float(farm[node]), float(arable[node]))
        farms.add(round(rep.farm, 9))
        if rule == "fixed":
            seeds.add(round(float(rep.world.data["seed_scale"][0]), 12))
    assert len(farms) >= 3  # 40, 80 and 100 (z = 1 below m, else N_f/z = m)
    if rule == "fixed":
        assert len(seeds) >= 4  # 1/z: 1, 1/1.5, 1/3, 1/5, 1/20


# -- area and person-days (§5.1): the seed field under both rules and scaled --------------

SEEDS = [("fixed", None), ("settlements", None), ("fixed", 0.25)]


def roots_site(rule: str, scale: float | None, farm: float = 400.0) -> Site:
    r = ret.roots_settlement()
    return Site(r.keys, farm=farm, land_km2=28.0 * farm / 100.0, climate=r.climate,
                rule=rule, seed_scale=scale)  # fmt: skip


@pytest.mark.parametrize(("rule", "scale"), SEEDS)
def test_no_crop_days_no_seed_field_and_no_fire(rule: str, scale: float | None) -> None:
    """No crop days: no seed field, no cropland, no fire (whatever the target); no clearing
    days: nothing opened or burned either."""
    s = roots_site(rule, scale)
    for sh, split in ((ret.base_shares(s, "roots", 0.0), (0.1, 0.1)),
                      (ret.base_shares(s, "roots", 0.57), (0.0, 0.15))):  # fmt: skip
        recs, _ = ret.path(s, s.virgin(sh, split), s.t0, 2)
        for r in recs:
            led = r["ledger"]
            assert r["cropped_ha"] == 0.0
            assert r["fallow_ha"] == 0.0
            assert led["seed_paid_ha"] == 0.0
            assert led["seed_free_ha"] == 0.0
            assert led["fire_paid"] == 0.0
            assert led["fire_seed"] == 0.0


@pytest.mark.parametrize(("rule", "scale"), SEEDS)
def test_forest_opens_only_what_the_days_pay(rule: str, scale: float | None) -> None:
    """Forest, clearing days for less than the seed field target: the new land is what the days
    pay for, none of it free, the seed field paid only in part."""
    s = roots_site(rule, scale)
    target_ha = (4.0 if rule == "settlements" else 1.0) * (scale or 1.0)
    sh = ret.base_shares(s, "roots", 0.57)
    _, rec = s.step(s.virgin(sh, (0.002, 0.1)), s.t0)
    led = rec["ledger"]
    ell = float(clearing_days(1.0, False, ret._clearing(False)))
    days = 0.002 * 0.57 * s.farm * 100.0
    assert days < ell * target_ha
    assert led["clear_spent"] == pytest.approx(days)
    new = rec["cleared_new"]
    assert new == pytest.approx(days / ell, rel=0.01)
    assert new < target_ha
    assert 0.0 < led["seed_paid_ha"] <= new + 1e-12
    assert led["seed_free_ha"] == 0.0


@pytest.mark.parametrize(("rule", "scale"), SEEDS)
def test_open_land_still_needs_cultivation_days(rule: str, scale: float | None) -> None:
    """Open land: clearing costs nothing, but with no cultivation days (clearing and upkeep
    take the enterprise's year) the crop yields nothing; with them it yields."""
    base = ne_site(400.0, 1000.0, rule=rule)
    s = dataclasses.replace(base, seed_scale=scale)
    a = hunters()
    a[STREAM], a[HUNTER] = DELTA, 1.0 - DELTA
    _, none = s.step(s.virgin(a, (0.5, 0.5)), T0)
    _, some = s.step(s.virgin(a, (0.1, 0.1)), T0)
    assert none["cropped_ha"] > 0.0  # the land is there (free) ...
    assert none["output"]["stream"] == 0.0  # ... but nobody cultivates it
    assert some["output"]["stream"] > 0.0


# -- the capped production function (§3.2-§3.4, §5.1) -------------------------------------

LAM, REF, A, B = 200.0, 100.0, 0.5, 4.0  # q = 2


def test_capped_production_function() -> None:
    assert float(rt.kink(LAM, REF, A, B)) == pytest.approx(25.0)
    y = rt.capped_output(LAM, REF, A, [0.0, 4.0, 25.0, 100.0], B)
    assert np.allclose(y, [0.0, 16.0, 100.0, 200.0], rtol=1e-12, atol=0)
    left, right = rt.capped_marginal(LAM, REF, A, 25.0, B)
    assert float(left) == pytest.approx(4.0)
    assert float(right) == pytest.approx(2.0)
    w = rt.labour_weight(LAM, REF, A, [4.0, 100.0], B)
    assert np.allclose(w, [16.0, 100.0], rtol=1e-12)
    eps = 1e-6  # the one-sided differences at the kink
    y0 = float(rt.capped_output(LAM, REF, A, 25.0, B))
    up = (float(rt.capped_output(LAM, REF, A, 25.0 + eps, B)) - y0) / eps
    down = (y0 - float(rt.capped_output(LAM, REF, A, 25.0 - eps, B))) / eps
    assert up == pytest.approx(2.0, rel=1e-5)
    assert down == pytest.approx(4.0, rel=1e-5)
    # doubling land, reference labour and labour doubles the output (any b)
    h = np.array([3.0, 25.0, 60.0])
    assert np.allclose(rt.capped_output(2 * LAM, 2 * REF, A, 2 * h, B),
                       2 * rt.capped_output(LAM, REF, A, h, B), rtol=1e-12)  # fmt: skip
    # b >= q keeps the model's output at the reference labour; no cap is the model
    from eranshahr.systems.production import output

    assert float(rt.capped_output(LAM, REF, A, REF, 2.0)) == pytest.approx(LAM)
    hs = np.array([0.5, 7.0, 100.0, 300.0])
    assert np.array_equal(rt.capped_output(LAM, REF, A, hs, np.inf),
                          output(np.full(4, LAM), np.full(4, REF), np.full(4, A), hs))  # fmt: skip
    assert float(rt.capped_output(0.0, REF, A, 5.0, B)) == 0.0
    assert float(rt.capped_output(LAM, 0.0, A, 5.0, B)) == 0.0


def test_price_and_allocation() -> None:
    want = {5.0: (0.0, 0.0), 4.0: (0.0, 25.0), 3.0: (25.0, 25.0), 1.0: (100.0, 100.0)}
    for w, (lo, hi) in want.items():
        got = rt.labour_at_price(w, LAM, REF, A, B)
        assert float(got[0]) == pytest.approx(lo, abs=1e-9), w
        assert float(got[1]) == pytest.approx(hi, abs=1e-9), w
    h, w = rt.allocate_at_price([LAM, LAM], [REF, REF], [A, A], [B, B], 30.0)
    assert np.allclose(h, [15.0, 15.0], rtol=1e-12)
    assert w == 4.0
    h, w = rt.allocate_at_price([LAM], [REF], [A], [B], 100.0)  # below (1-a) b: w = 1
    assert float(h[0]) == pytest.approx(100.0, rel=1e-12)
    assert w == pytest.approx(1.0, rel=1e-9)
    h, _ = rt.allocate_at_price([LAM, LAM], [REF, REF], [A, A], [B, B], 30.0,
                                available=[True, False])  # fmt: skip
    assert np.allclose(h, [30.0, 0.0], rtol=1e-12)
    h, _ = rt.allocate_at_price([LAM, LAM], [REF, REF], [A, A], [B, B], 30.0,
                                fixed=[10.0, np.nan])  # fmt: skip
    assert np.allclose(h, [10.0, 20.0], rtol=1e-12)


@pytest.mark.parametrize(("need", "k"), [(5.0, 0.0), (4.0, 25.0), (2.0, 100.0)])
def test_carrying_capacity(need: float, k: float) -> None:
    """One livelihood, everyone works, no towns, imports or rent: ``K_f = K*``; at ``d = 4``
    the food equals the need on all of ``[0, 25]`` and the upper end is taken."""

    def fixed(n: float) -> float:
        y = float(rt.capped_output(LAM, REF, A, n, B))
        return rt.food_supply(y, n, n, need)

    def realloc(n: float) -> float:
        h, _ = rt.allocate_at_price([LAM], [REF], [A], [B], n)
        return float(rt.capped_output(LAM, REF, A, h[0], B))

    kf, beyond = rt.capacity(fixed, need, 1000.0)
    ks, _ = rt.capacity(realloc, need, 1000.0)
    assert not beyond
    assert kf == pytest.approx(k, abs=1e-8)
    assert ks == pytest.approx(k, abs=1e-8)
    if need == 4.0:
        for n in np.linspace(0.5, 25.0, 9):
            assert fixed(float(n)) == pytest.approx(need * n, rel=1e-12)


# -- the four paths (§4, §5.1) -----------------------------------------------------------


def test_path_gains_both_ways() -> None:
    rng = np.random.default_rng(11)
    for _ in range(20):
        q = dict(zip(rt.PATHS, rng.normal(1e6, 1e4, 4).tolist(), strict=True))
        g = rt.path_gains(q)
        assert g["J_crop"] == pytest.approx(g["J_herd"], rel=1e-9, abs=1e-6)
    g0, gd = rt.gain_per_day(29.0, [1.0] * 29)
    assert g0 == 29.0
    assert gd == pytest.approx(1.0)
    assert rt.gain_per_day(1.0, [0.0, 0.0]) == (None, None)


@pytest.fixture(scope="module")
def ne_herds() -> Any:
    """A Near-East node (winter cereals and livestock, open land, 400 farm persons) with
    the crops and herds idle, judged with the scale (horizon 4)."""
    base = ret.ne_settlement(True)
    site = Site(("winter_cereals", "livestock"), farm=400.0, land_km2=1000.0,
                budget=base.budget, climate=base.climate, t0=T0)  # fmt: skip
    return captured(site, _entry_params(True, horizon=4), keys=("winter_cereals", "livestock"))


def test_four_paths_conserve_days_and_agree(ne_herds: Any) -> None:
    system, ctx, f, a = ne_herds
    rep, st = representative(system, ctx, 0, f, a)
    herds = herd_rows(system.table)
    crop = (ret.CROP_ROW, STREAM, Q_STREAM, DELTA)
    herd = (HERD, herds, PASTORAL, DELTA)
    moves = {"0": None, "C": crop, "L": herd, "CL": [crop, herd]}
    s0 = np.asarray(st[LABOUR_SHARES])[0]
    assert s0[ret.CROP_ROW].sum() == 0.0
    assert s0[herds].sum() == 0.0
    years = 3
    y_out, plan = rep.path(st, T0, years)
    q: dict[str, float] = {}
    for name, mv in moves.items():
        if mv is None:
            q[name] = float(sum(y_out))
            continue
        ys, al = rep.path(st, T0, years, plan, mv)
        q[name] = float(sum(ys))
        for s, _ in al:
            assert s.sum() == pytest.approx(1.0, abs=1e-12)
        s1, _ = al[0]
        if name == "CL":
            assert s1[ret.CROP_ROW].sum() == pytest.approx((1 - DELTA) * DELTA, rel=1e-12)
            assert s1[herds].sum() == pytest.approx(DELTA, rel=1e-12)
            other = ~ret.CROP_ROW & ~herds
            assert np.allclose(s1[other], (1 - DELTA) ** 2 * s0[other], rtol=1e-12)
    g = rt.path_gains(q)
    assert g["J_crop"] == pytest.approx(g["J_herd"], rel=1e-9, abs=1e-6 * abs(q["0"]))
    # the herds forbidden (no herd move): CL is C and L is 0, bit for bit
    y_cl, _ = rep.path(st, T0, years, plan, [crop])
    y_c, _ = rep.path(st, T0, years, plan, crop)
    assert y_cl == y_c
    # C is the judgement's held path: its G (β = 1) per the person-days moved
    res = judge(system, ctx, 0, f, a, [STREAM])
    y4, _ = rep.path(st, T0, 4, None, None)
    yc4, _ = rep.path(st, T0, 4, rep.path(st, T0, 4)[1], crop)
    g_c = (sum(yc4) - sum(y4)) / (DELTA * rep.farm * 100.0)
    assert res["G"][STREAM]["s_land"][1.0] == pytest.approx(g_c, rel=1e-12)


def test_first_year_only_path_moves_once(ne_herds: Any) -> None:
    system, ctx, f, a = ne_herds
    rep, st = representative(system, ctx, 0, f, a)
    crop = (ret.CROP_ROW, STREAM, Q_STREAM, DELTA)
    _, plan = rep.path(st, T0, 3)
    _, held = rep.path(st, T0, 3, plan, crop)
    _, once = rep.path(st, T0, 3, plan, crop, once=True)
    assert np.array_equal(held[0][0], once[0][0])
    assert held[1][0][STREAM] == pytest.approx(DELTA * Q_STREAM[2] / Q_STREAM[2], rel=1e-12)
    assert once[1][0][STREAM] != held[1][0][STREAM]  # the labour transition moved it


# -- the R3 exceptions (§5.2) -------------------------------------------------------------


def test_r3_revert_does_not_start_the_herds_unjudged() -> None:
    """The review's example: old, alternative, herd shares (1, 0, 0), ``H°`` (0, 1, 9), entry
    weights (0, 1, 0), rate 0.2, entry 0.001, ``a = 0.85``, ``Λ = 400 H°``, 100 persons, one
    year. By default the node reverts to ``m`` and the herd gets about 89.9 % unjudged (the
    recorded exception); with ``revert_entry`` it reverts to the entry weights: no herd."""
    ref = np.array([[0.0], [1.0], [9.0]])
    lam = 400.0 * ref
    s0 = np.array([[1.0], [0.0], [0.0]])
    w_e = np.array([[0.0], [1.0], [0.0]])
    args = (s0, lam, ref, np.full(3, 0.85), np.array([100.0]), np.full(3, 0.2), 0.001, 1.0)
    old, _ = labour_transition(*args, entry_weights=w_e)
    assert float(old[2, 0]) == pytest.approx(0.899, abs=0.001)
    new, _ = labour_transition(*args, entry_weights=w_e, revert_entry=True)
    assert float(new[2, 0]) == 0.0
    assert float(new[1, 0]) == pytest.approx(1.0)
    same, _ = labour_transition(*args)
    assert np.array_equal(same, labour_transition(*args, revert_entry=True)[0])


def test_r3_herd_candidate_without_arable_land() -> None:
    """Pasture but no arable land: by default the node is not a herd candidate (R3 as run);
    with ``herd_without_arable`` it is. No farm persons: never."""
    idle = np.array([True, True, True])
    rows = np.array([[True, True, True], [False, False, False]])
    farm = np.array([100.0, 100.0, 0.0])
    arable = np.array([0.0, 0.5, 0.0])
    assert herd_candidates(idle, rows, farm, arable).tolist() == [False, True, False]
    assert herd_candidates(idle, rows, farm, arable, False).tolist() == [True, True, False]
    assert BudgetParams().herd_revert is False
    assert BudgetParams().herd_without_arable is False
    with pytest.raises(ValueError, match="herd_entry"):
        BudgetParams(herd_revert=True)
    BudgetParams(herd_entry=True, herd_revert=True, herd_without_arable=True)
