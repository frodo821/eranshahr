"""The person-day budget of ``docs/p7-ret.md`` (``IntensityParams.budget``, off by default)
and the single-settlement returns of ``docs/p7-returns-review.md`` §2.4 and §4 1-3, with the
harness of ``scripts/p7_ret.py`` (production alone, population, climate, knowledge and tools
fixed, the ``acct-h`` production)."""

from __future__ import annotations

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
from eranshahr.systems import ProductionSystem  # noqa: E402
from eranshahr.systems.clearing import (  # noqa: E402
    LAND_SPLIT,
    BudgetParams,
    ClearingParams,
    clearing_days,
)
from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS  # noqa: E402
from eranshahr.systems.cropland import INFIELD_EDGE, INFIELD_TERRITORY, IntensityParams  # noqa: E402

WORK = 100.0
FARM = 100.0
AVAIL = WORK * FARM


@pytest.fixture(scope="module")
def roots30() -> tuple[ret.Settlement, dict[str, Any]]:
    """The roots settlement after 30 years from virgin land (57 % crop enterprise, upkeep and
    clearing 7.5 % of it each, the replicator with the fractions held)."""
    s = ret.roots_settlement()
    sh = ret.base_shares(s, "roots", 0.57)
    _, x = ret.path(s, s.virgin(sh, (0.075, 0.075)), s.t0, 30)
    return dataclasses.replace(s, t0=30.0), x


def year0(sett: ret.Settlement, x: dict[str, Any], u: dict[str, float]) -> tuple[Any, Any]:
    new, rec = sett.step(ret.with_allocation(x, u, sett.farm), sett.t0)
    return new, rec


def alpha() -> dict[str, float]:
    prod = ProductionSystem(ret.production_params(BudgetParams(land_share=ret.LAND_SHARE)))
    return dict(zip(prod.names, np.asarray(prod.alpha).tolist(), strict=True))


# -- the parameters -----------------------------------------------------------------------


def test_budget_is_off_by_default() -> None:
    assert IntensityParams().budget is None
    b = BudgetParams()
    assert not hasattr(b, "seed")  # the seed field is always paid with the budget
    assert b.season_cap
    assert b.initial is None
    with pytest.raises(ValueError, match="initial"):
        BudgetParams(initial=(0.6, 0.5))
    with pytest.raises(ValueError, match="all_crops"):
        BudgetParams(clearing=ClearingParams(all_crops=False))


def test_budget_needs_the_split() -> None:
    s = ret.roots_settlement()
    st = s.virgin(ret.base_shares(s, "roots", 0.5), (0.1, 0.1))
    st.pop(LAND_SPLIT)
    with pytest.raises(ValueError, match="land_split"):
        s.step(st, 0.0)
    s2 = dataclasses.replace(s, budget=BudgetParams(land_share=ret.LAND_SHARE, initial=(0.1, 0.1)))
    _, rec = s2.step(st, 0.0)
    assert rec["ledger"]["clear_chosen"] == pytest.approx(0.1 * 0.5 * AVAIL)


def test_allocation_round_trip(roots30: tuple[ret.Settlement, dict[str, Any]]) -> None:
    _s, x = roots30
    u = ret.allocation(x, FARM)
    assert sum(u.values()) == pytest.approx(AVAIL)
    back = ret.allocation(ret.with_allocation(x, u, FARM), FARM)
    assert back == pytest.approx(u, rel=1e-12, abs=1e-9)
    with pytest.raises(ValueError, match="person-days"):
        ret.with_allocation(x, {**u, "hunter": u["hunter"] + 1.0}, FARM)


def test_branch_reproduces_the_path(roots30: tuple[ret.Settlement, dict[str, Any]]) -> None:
    """A branch with the state's own allocation is the path itself (common weather, seed)."""
    s, x = roots30
    a, _ = ret.path(s, x, s.t0, 5)
    b = ret.run_branch(s, x, ret.allocation(x, FARM), 5, "replicator")
    assert [r["Y"] for r in b] == pytest.approx([r["Y"] for r in a], rel=1e-12)


# -- §2.2: one budget ---------------------------------------------------------------------


def test_ledger_spends_each_day_once(roots30: tuple[ret.Settlement, dict[str, Any]]) -> None:
    s, x = roots30
    _, rec = s.step(x, s.t0)
    led = rec["ledger"]
    parts = ("clear_chosen", "maint", "cult", "cult_idle", "other", "other_idle")
    assert sum(led[k] for k in parts) == pytest.approx(led["available"], rel=1e-12)
    assert led["available"] == pytest.approx(AVAIL)
    cap = ClearingParams().season_share * AVAIL
    assert 0.0 <= led["clear_spent"] <= min(led["clear_chosen"], cap) + 1e-9
    assert led["clear_idle"] == pytest.approx(led["clear_chosen"] - led["clear_spent"])
    assert led["over"] == 0.0
    # the realised days of the rows (no two-season economy here): all the days, once
    rows = led["days_winter_rows"] + led["days_summer_rows"] + led["days_year_rows"]
    assert rows == pytest.approx(AVAIL, rel=1e-12)


def test_clearing_capped_by_the_season(roots30: tuple[ret.Settlement, dict[str, Any]]) -> None:
    s, x = roots30
    u = ret.allocation(x, FARM)
    much = ret.moved(u, u["roots"], {"clear": 1.0}, "roots")
    assert much is not None
    assert much["clear"] > ClearingParams().season_share * AVAIL
    _, rec = year0(s, x, much)
    assert rec["ledger"]["clear_spent"] <= ClearingParams().season_share * AVAIL + 1e-9


def test_reference_allocation_reproduces_the_reference_output(
    roots30: tuple[ret.Settlement, dict[str, Any]],
) -> None:
    """``H°_cult = (1 - s_land) ℓ P``; with the land work ``s_land`` of the crop's days the
    output is the old ``Λ (H / H°)^(1 - alpha)`` on the same land (``docs/p7-returns-review.md``
    §2.2)."""
    s, x = roots30
    u = ret.allocation(x, FARM)
    land = u["clear"] + u["maint"]
    crop = land + u["roots"]
    sl = ret.LAND_SHARE["roots"]
    ref_u = {**u, "clear": 0.5 * sl * crop, "maint": 0.5 * sl * crop, "roots": (1 - sl) * crop}
    new, rec = year0(s, x, ref_u)
    lv = new[LIVELIHOODS]
    k = ret.NAMES.index("roots")
    a = alpha()["roots"]
    prod = ProductionSystem(ret.production_params(BudgetParams(land_share=ret.LAND_SHARE)))
    ell = float(prod.labour_days[k])
    ref = float(np.asarray(lv.reference)[k, 0])
    assert ref == pytest.approx((1 - sl) * ell * rec["cropped_ha"] / WORK, rel=1e-9)
    lam_eff = float(np.asarray(lv.potential)[k, 0])
    lam_full = lam_eff / (1 - sl) ** (1 - a)  # the crop on its land, all days cultivating
    h = float(np.asarray(lv.labour)[k, 0])  # the crop enterprise's persons
    y_old = lam_full * (h / (ref / (1 - sl))) ** (1 - a)
    assert float(np.asarray(lv.output)[k, 0]) == pytest.approx(y_old, rel=1e-9)


# -- §4 1: the fixed-area marginal products -----------------------------------------------


def test_fixed_area_gain_is_the_marginal_product_difference(
    roots30: tuple[ret.Settlement, dict[str, Any]],
) -> None:
    """``T = 1``: moving cultivation days between roots and the hunters leaves this year's
    land as it is, and ``G`` is the analytic difference of the marginal products (per
    person-day); swapping source and target keeps the total days."""
    s, x = roots30
    u = ret.allocation(x, FARM)
    _, base = year0(s, x, u)
    al = alpha()
    mp = {
        k: (1 - al[k]) * base["output"][k] / d
        for k, d in (("roots", u["roots"]), ("hunter", u["hunter"]))
    }
    for d in (1.0, 0.1):
        fwd, rev = (
            ret.moved(u, d, {"roots": 1.0}, "hunter"),
            ret.moved(u, d, {"hunter": 1.0}, "roots"),
        )
        assert fwd is not None
        assert rev is not None
        assert sum(fwd.values()) == pytest.approx(AVAIL) == sum(rev.values())
        _, rf = year0(s, x, fwd)
        _, rr = year0(s, x, rev)
        for r in (rf, rr):
            assert r["cropped_ha"] == pytest.approx(base["cropped_ha"], rel=1e-12)
            assert r["hunt_land"] == pytest.approx(base["hunt_land"], rel=1e-12)
        g_f = (rf["Y"] - base["Y"]) / d
        g_r = (rr["Y"] - base["Y"]) / d
        tol = 2e-3 * d
        assert g_f == pytest.approx(mp["roots"] - mp["hunter"], rel=tol, abs=tol)
        assert g_r == pytest.approx(mp["hunter"] - mp["roots"], rel=tol, abs=tol)
        assert ret.gains([base["Y"]], [rf["Y"]], d, (1,), (1.0,))["T=1,b=1.0"] == pytest.approx(g_f)


# -- §4 3: roots, no clearing days ---------------------------------------------------------


def test_no_clearing_days_no_clearing_and_no_new_fire(
    roots30: tuple[ret.Settlement, dict[str, Any]],
) -> None:
    """Roots, 100 persons on 28 km²: with the clearing days moved to the hunters there is no
    new land, no fallow back to cropping and no fire from them (the fallow that would have
    come back stays fallow); last year's fertility stays in ``A₀``. The hunters gain the
    cropped land not returned, the herds' land changes only by the new land not opened."""
    s, x = roots30
    u = ret.allocation(x, FARM)
    _, base = year0(s, x, u)
    none = ret.moved(u, u["clear"], {"hunter": 1.0}, "clear")
    assert none is not None
    _, zero = year0(s, x, none)
    led = zero["ledger"]
    assert led["clear_chosen"] == 0.0
    assert led["clear_spent"] == 0.0
    assert zero["cleared_new"] == 0.0
    assert zero["cleared_back"] == 0.0
    assert led["fire_paid"] == 0.0
    assert led["fire_seed"] == 0.0
    assert zero["theta"] == 0.0  # this year's burning: none
    assert zero["A0"] == pytest.approx(base["A0"], rel=1e-12)  # last year's θ is in A₀
    assert base["cleared_back"] > 0.0
    assert base["ledger"]["fire_paid"] > 0.0
    lost_p = base["cropped_share"] - zero["cropped_share"]
    assert lost_p > 0.0
    assert zero["hunt_land"] - base["hunt_land"] == pytest.approx(lost_p, rel=1e-9)
    new_share = base["cleared_new"] * 1e4 / _mass(s)
    assert zero["herd_land"] - base["herd_land"] == pytest.approx(new_share, rel=1e-6)
    assert zero["output"]["roots"] < base["output"]["roots"]
    assert zero["output"]["hunter"] > base["output"]["hunter"]


def _mass(s: ret.Settlement) -> float:
    return float(np.asarray(s.world().mass)[0])


def test_no_land_and_no_fire_without_clearing_days() -> None:
    """Virgin roots land with no clearing days: the seed field is paid like any land, so
    nothing is opened or burned, the crop has no land and its days are idle."""
    s = ret.roots_settlement()
    sh = ret.base_shares(s, "roots", 0.57)
    recs, _ = ret.path(s, s.virgin(sh, (0.0, 0.15)), s.t0, 3)
    assert recs[0]["ledger"]["cult_idle"] == pytest.approx(0.85 * 0.57 * AVAIL)
    for r in recs:
        led = r["ledger"]
        assert r["cropped_ha"] == 0.0
        assert r["fallow_ha"] == 0.0
        assert r["theta"] == 0.0
        assert led["seed_free_ha"] == 0.0
        assert led["seed_paid_ha"] == 0.0
        assert led["fire_seed"] == 0.0
        assert led["fire_paid"] == 0.0
        assert led["cult"] == 0.0


def test_the_seed_field_is_paid() -> None:
    """Virgin roots land, clearing days for less than the seed field (1 ha): the new land
    is what the days pay for (about ``spent / ℓ_n``, stone, mature forest), the seed field
    its pro-rata part, none of it free; the fire is all paid."""
    s = ret.roots_settlement()
    sh = ret.base_shares(s, "roots", 0.57)
    _, rec = s.step(s.virgin(sh, (0.05, 0.1)), s.t0)
    led = rec["ledger"]
    ell = float(clearing_days(1.0, False, ClearingParams()))
    days = 0.05 * 0.57 * AVAIL
    assert days < ell
    assert led["clear_spent"] == pytest.approx(days)
    new = rec["cleared_new"]
    assert new == pytest.approx(days / ell, rel=0.01)
    assert rec["cropped_ha"] + rec["fallow_ha"] == pytest.approx(new, rel=1e-9)
    assert 0.0 < led["seed_paid_ha"] <= new + 1e-12
    assert led["seed_free_ha"] == 0.0
    assert led["fire_seed"] == 0.0
    assert led["fire_paid"] > 0.0


def test_the_intensity_profile_opens_no_land_without_clearing() -> None:
    """The settlement's disc is its whole territory; the upkeep raises the intensity and
    the clearing it asks for, but without clearing days none of it is realised and the
    system land stays what the first year paid for (``docs/p7-returns-review.md`` §2.3 2)."""
    from eranshahr.systems.clearing import CLEARING_WANTED

    s = ret.roots_settlement()
    sh = ret.base_shares(s, "roots", 0.57)
    st1, r1 = s.step(s.virgin(sh, (0.05, 0.1)), 0.0)
    land1 = r1["cropped_ha"] + r1["fallow_ha"]
    assert land1 > 0.0
    u1 = ret.allocation(st1, FARM)
    u = ret.moved(u1, u1["clear"], {"maint": 1.0}, "clear")  # all clearing days to upkeep
    assert u is not None
    cur = ret.with_allocation(st1, u, FARM)
    for t in (1.0, 2.0, 3.0):
        cur, r = s.step(cur, t)
        cur = ret.with_allocation(cur, u, FARM)
        assert float(cur[INFIELD_EDGE][0]) == 1.0
        assert float(cur[CLEARING_WANTED][0]) > 0.0
        assert r["ledger"]["clear_spent"] == 0.0
        assert r["cropped_ha"] + r["fallow_ha"] == pytest.approx(land1, rel=1e-9)
        assert r["ledger"]["fire_paid"] == 0.0


# -- §4 2: the Near-East winter crop, the source of the upkeep ------------------------------


@pytest.mark.parametrize("crop_share", ret.NE_CROP_SHARES)
@pytest.mark.parametrize("open_land", [True, False])
def test_near_east_upkeep_sources(crop_share: float, open_land: bool) -> None:
    """Winter cereals, one settlement on its territory (its count and territory fixed):
    10 days of upkeep from each source; the ledger keeps the clearing, upkeep, cultivation
    and the other livelihoods apart, and who paid for the seed field."""
    ne = ret.ne_settlement(open_land=open_land)
    x = ne.virgin(ret.base_shares(ne, "rain", crop_share), (0.1, 0.1))
    u = ret.allocation(x, FARM)
    base_new, base = year0(ne, x, u)
    for src in ("rain", "clear", "hunter", "pastoral"):
        un = ret.moved(u, 10.0, {"maint": 1.0}, src)
        if un is None:
            assert u[src] < 10.0
            continue
        new, rec = year0(ne, x, un)
        led, bl = rec["ledger"], base["ledger"]
        assert led["maint"] - bl["maint"] == pytest.approx(10.0, rel=1e-9)
        assert sum(led[k] for k in ("clear_chosen", "maint", "cult", "cult_idle", "other",
                                    "other_idle")) == pytest.approx(AVAIL)  # fmt: skip
        if src == "clear":
            assert led["clear_chosen"] == pytest.approx(bl["clear_chosen"] - 10.0)
        elif src == "rain":
            assert led["cult"] + led["cult_idle"] == pytest.approx(
                bl["cult"] + bl["cult_idle"] - 10.0
            )
        else:
            assert led["other"] + led["other_idle"] == pytest.approx(
                bl["other"] + bl["other_idle"] - 10.0
            )
        for key in (INFIELD_TERRITORY,):  # the settlements and their territory: fixed
            assert float(new[key][0]) == float(base_new[key][0])
        if crop_share == 0.0:  # upkeep without cultivation harvests nothing
            assert rec["output"].get("rain", 0.0) == 0.0
    # the seed field: paid; on open land it costs no days, on forest ℓ_n a ha
    bl = base["ledger"]
    assert bl["seed_free_ha"] == 0.0
    if crop_share == 0.0:  # no crop enterprise: no clearing days, no land
        assert bl["seed_paid_ha"] == 0.0
        assert base["cropped_ha"] == 0.0
    elif open_land:
        assert bl["seed_paid_ha"] == pytest.approx(1.0)
        assert bl["clear_spent"] == 0.0
    else:
        ell = float(clearing_days(1.0, False, ClearingParams()))
        assert bl["seed_paid_ha"] == pytest.approx(min(bl["clear_chosen"] / ell, 1.0), rel=1e-6)


def test_near_east_joint_entry_pays_for_its_land() -> None:
    """Zero crop labour, the seed field paid, forest: only a joint move with clearing days
    opens land, ``spent / ℓ_n`` ha (stone, mature forest)."""
    ne = ret.ne_settlement(open_land=False)
    x = ne.virgin(ret.base_shares(ne, "rain", 0.0), (0.1, 0.1))
    u = ret.allocation(x, FARM)
    _, base = year0(ne, x, u)
    assert base["cropped_ha"] == 0.0
    for into in ({"rain": 1.0}, {"maint": 1.0}):
        un = ret.moved(u, 10.0, into, "pastoral")
        assert un is not None
        _, rec = year0(ne, x, un)
        assert rec["cropped_ha"] == 0.0
        assert rec["output"].get("rain", 0.0) == 0.0
    un = ret.moved(u, 30.0, {"clear": 1 / 3, "maint": 1 / 3, "rain": 1 / 3}, "pastoral")
    assert un is not None
    _, rec = year0(ne, x, un)
    led = rec["ledger"]
    ell = float(clearing_days(1.0, False, ClearingParams()))
    assert led["clear_spent"] == pytest.approx(10.0)
    assert rec["cropped_ha"] == pytest.approx(10.0 / ell, rel=1e-6)
    assert led["seed_paid_ha"] == pytest.approx(10.0 / ell, rel=1e-6)
    assert rec["output"]["rain"] > 0.0


def _two_seasons(budget: bool, season_days: str = "full") -> list[dict[str, Any]]:
    kw: dict[str, Any] = {} if budget else {"budget": None}
    ne = ret.Settlement(("winter_cereals", "millet", "livestock"), land_km2=float(np.pi * 25.0),
                        t0=-3000.0, season_days=season_days, **kw)  # fmt: skip
    sh = ret.base_shares(ne, "rain", 0.1) * 0.9
    sh[ret.NAMES.index("millet")] += 0.1
    recs, _ = ret.path(ne, ne.virgin(sh, (0.1, 0.1)), ne.t0, 3)
    return recs


def test_two_seasons_one_budget() -> None:
    """A node with a winter and a summer crop under the budget: one year of days, the
    winter, summer and year-round rows each counted once and together ``D N_f``."""
    for r in _two_seasons(True):
        led = r["ledger"]
        rows = led["days_winter_rows"] + led["days_summer_rows"] + led["days_year_rows"]
        assert rows == pytest.approx(sum(r["days"].values()), rel=1e-12)
        assert rows == pytest.approx(AVAIL, rel=1e-12)
        assert led["over"] == pytest.approx(0.0, abs=1e-9)
        assert led["days_winter_rows"] > 0.0
        assert led["days_summer_rows"] > 0.0


def test_season_days() -> None:
    """``acct-h`` (no budget): with ``season_days="full"`` (the default) each season has a
    whole year of the farm persons' days, so the realised days exceed ``D N_f``; with
    ``"annual"`` they are one budget."""
    full = _two_seasons(False)
    assert sum(full[0]["days"].values()) > 1.05 * AVAIL
    for r in _two_seasons(False, "annual"):
        assert sum(r["days"].values()) == pytest.approx(AVAIL, rel=1e-9)
        assert r["days"]["rain"] > 0.0
        assert r["days"]["millet"] > 0.0
    with pytest.raises(ValueError, match="season_days"):
        _two_seasons(False, "two")


def test_policies(roots30: tuple[ret.Settlement, dict[str, Any]]) -> None:
    """``hold`` keeps the year-0 allocation; ``replicator`` resets the fractions to ``f̄``."""
    s, x = roots30
    u = ret.allocation(x, FARM)
    un = ret.moved(u, 100.0, {"maint": 1.0}, "hunter")
    assert un is not None
    xb = ret.with_allocation(x, un, FARM)
    _, end_h = ret.path(s, xb, s.t0, 2, "hold")
    _, end_r = ret.path(s, xb, s.t0, 2, "replicator", x[LAND_SPLIT])
    _, end_k = ret.path(s, xb, s.t0, 2, "replicator-held")
    np.testing.assert_array_equal(end_h[LABOUR_SHARES], xb[LABOUR_SHARES])
    np.testing.assert_array_equal(end_h[LAND_SPLIT], xb[LAND_SPLIT])
    np.testing.assert_array_equal(end_r[LAND_SPLIT], x[LAND_SPLIT])
    np.testing.assert_array_equal(end_k[LAND_SPLIT], xb[LAND_SPLIT])
    assert not np.array_equal(end_r[LABOUR_SHARES], xb[LABOUR_SHARES])
    with pytest.raises(ValueError, match="policy"):
        ret.path(s, xb, s.t0, 1, "optimal")
    assert ret.q_value([1.0, 2.0, 4.0], 3, 0.5) == pytest.approx(1.0 + 1.0 + 1.0)


def test_baseline_rules(roots30: tuple[ret.Settlement, dict[str, Any]]) -> None:
    """``open-loop`` uses the baseline path's allocations from year 1 (only the physical
    state differs); ``closed-loop-base`` restarts the replicator from the baseline's year-1
    shares; with the state's own allocation both reproduce the baseline."""
    s, x = roots30
    u = ret.allocation(x, FARM)
    base = ret.run_branch(s, x, u, 4, "replicator")
    plan = ret.plan_of(base)
    for pol in ("open-loop", "closed-loop-base"):
        same = ret.run_branch(s, x, u, 4, pol, plan)
        assert [r["Y"] for r in same] == pytest.approx([r["Y"] for r in base], rel=1e-12)
    un = ret.moved(u, 100.0, {"clear": 1.0}, "hunter")
    assert un is not None
    ol = ret.run_branch(s, x, un, 4, "open-loop", plan)
    cl = ret.run_branch(s, x, un, 4, "closed-loop-base", plan)
    for k in (1, 2, 3):
        for key in ret.PLAN_KEYS:
            np.testing.assert_array_equal(ol[k]["alloc"][key], plan[k][key])
    for key in ret.PLAN_KEYS:
        np.testing.assert_array_equal(cl[1]["alloc"][key], plan[1][key])
    assert not np.array_equal(cl[3]["alloc"][LABOUR_SHARES], plan[3][LABOUR_SHARES])
    assert ol[1]["cropped_ha"] > base[1]["cropped_ha"]  # the land cleared in year 0 stays
    with pytest.raises(ValueError, match="plan"):
        ret.run_branch(s, x, un, 4, "open-loop")


def test_growing_period_cap(roots30: tuple[ret.Settlement, dict[str, Any]]) -> None:
    """``BudgetParams.season_layer``: the cultivation days are at most ``D N_f LGP / 365``,
    the rest idle; a year-long growing period or no layer changes nothing."""
    s, x = roots30
    _, base = s.step(x, s.t0)
    assert s.budget is not None
    on = dataclasses.replace(s.budget, season_layer="lgp_days")
    year = dataclasses.replace(s, budget=on, climate={**s.climate, "lgp_days": 365.0})
    _, r365 = year.step(x, s.t0)
    assert r365["Y"] == base["Y"]
    no_layer = dataclasses.replace(s, budget=on)
    _, r_none = no_layer.step(x, s.t0)
    assert r_none["Y"] == base["Y"]
    short = dataclasses.replace(s, budget=on, climate={**s.climate, "lgp_days": 100.0})
    _, r100 = short.step(x, s.t0)
    led, bl = r100["ledger"], base["ledger"]
    cap = AVAIL * 100.0 / 365.0
    assert bl["cult"] > cap
    assert led["cult"] == pytest.approx(cap, rel=1e-9)
    assert led["season_idle"] == pytest.approx(bl["cult"] - cap, rel=1e-9)
    assert led["cult_idle"] == pytest.approx(bl["cult_idle"] + led["season_idle"], rel=1e-9)
    parts = ("clear_chosen", "maint", "cult", "cult_idle", "other", "other_idle")
    assert sum(led[k] for k in parts) == pytest.approx(AVAIL, rel=1e-12)
    a = alpha()["roots"]
    want = base["output"]["roots"] * (cap / bl["cult"]) ** (1 - a)
    assert r100["output"]["roots"] == pytest.approx(want, rel=1e-9)
    assert r100["output"]["hunter"] == pytest.approx(base["output"]["hunter"], rel=1e-12)


# -- docs/p7-entry.md: herds at the test sites and the open-loop-entry diagnostic ---------


def test_site_herds() -> None:
    """Herds where the model has livestock (``SITE_LIVESTOCK``), everywhere or nowhere."""
    s3, s4 = (next(s for s in ret.sites() if s.name == n) for n in ("S3", "S4"))
    assert not ret.site_herds(s3, "model")
    assert ret.site_herds(s4, "model")
    assert ret.site_herds(s3, "all")
    assert not ret.site_herds(s4, "none")
    assert set(ret.SITE_LIVESTOCK) == {s.name for s in ret.sites()}
    with pytest.raises(ValueError, match="herds"):
        ret.site_herds(s3, "some")


def test_livestock_key_adds_the_herds() -> None:
    """The ``livestock`` key brings the model's own herds; without it there are none."""
    ne = ret.ne_settlement(True)
    out = {}
    for keys in (("winter_cereals", "livestock"), ("winter_cereals",)):
        s = dataclasses.replace(ne, keys=keys)
        st = s.virgin(np.zeros(len(ret.NAMES)), (0.1, 0.1))
        st.pop(LABOUR_SHARES)
        _, rec = s.step(st, s.t0)
        out[keys] = rec["output"]["pastoral"]
    assert out[("winter_cereals", "livestock")] > 0
    assert out[("winter_cereals",)] == 0


def test_open_loop_entry_keeps_the_entry() -> None:
    """From zero crop labour, ``open-loop`` drops the entered enterprise from year 1 (no crop
    days, the year-0 land unused); ``open-loop-entry`` keeps the move's days on the baseline
    plan, so the land is cropped again."""
    ne = ret.ne_settlement(True)
    x0 = ne.virgin(ret.base_shares(ne, "rain", 0.0), (0.1, 0.1))
    u = ret.allocation(x0, FARM)
    into = {"clear": 1 / 3, "maint": 1 / 3, "rain": 1 / 3}
    un = ret.moved(u, 100.0, into, "pastoral")
    assert un is not None
    base = ret.run_branch(ne, x0, u, 3, "replicator")
    plan = ret.plan_of(base)
    ol = ret.run_branch(ne, x0, un, 3, "open-loop", plan)
    oe = ret.run_branch(ne, x0, un, 3, "open-loop-entry", plan, (100.0, into, "pastoral"))
    for k in (1, 2):
        assert ol[k]["cropped_ha"] == 0
        assert oe[k]["cropped_ha"] > 0
        a = ret.allocation(oe[k]["alloc"], FARM)
        b = ret.allocation(plan[k], FARM)
        for key, f in into.items():
            assert a[key] - b[key] == pytest.approx(100.0 * f, rel=1e-9)
        assert b["pastoral"] - a["pastoral"] == pytest.approx(100.0, rel=1e-9)
    assert oe[0]["Y"] == ol[0]["Y"]
    with pytest.raises(ValueError, match="entry"):
        ret.run_branch(ne, x0, un, 3, "open-loop-entry", plan)


def test_zero_crop_labour_has_no_entry_in_the_budget() -> None:
    """``docs/p7-entry.md`` §1: with the budget a crop at zero labour has no planting, so no
    land potential or reference labour: ``m_k = 0`` in the entry term ``ε (m_k - s_k)`` and
    the replicator keeps it at 0. Without the budget (``acct-h``) the free seed field gives it
    ``H° > 0`` and the entry term starts it."""
    ne = ret.ne_settlement(False)
    rain = ret.NAMES.index("rain")
    out = {}
    for label, s in (("budget", ne), ("acct-h", dataclasses.replace(ne, budget=None))):
        st = s.virgin(ret.base_shares(s, "rain", 0.0), (0.1, 0.1))
        for k in range(3):
            st, _ = s.step(st, s.t0 + k)
        lv = st[LIVELIHOODS]
        out[label] = (
            float(np.asarray(lv.reference)[rain, 0]),
            float(np.asarray(st[LABOUR_SHARES])[0, rain]),
        )
    assert out["budget"] == (0.0, 0.0)
    assert out["acct-h"][0] > 0
    assert out["acct-h"][1] > 0


def test_clearing_days_spent_only_on_land() -> None:
    """``docs/p7-entry.md`` §1.4: the clearing days spent are at most the days of the land
    actually cleared (new land at most ``ℓ(v = 1)`` per ha, returning fallow ``ℓ(x_r)``) when
    the wanted system land is far beyond the budget (it was paid for returns that only the
    unfunded new land would have made)."""
    s = ret.roots_settlement()
    x0 = s.virgin(ret.base_shares(s, "roots", 0.0), (0.1, 0.1))
    u = ret.allocation(x0, FARM)
    into = {"clear": 1 / 3, "maint": 1 / 3, "roots": 1 / 3}
    un = ret.moved(u, 100.0, into, "hunter")
    assert un is not None
    plan = ret.plan_of(ret.run_branch(s, x0, u, 3, "replicator"))
    recs = ret.run_branch(s, x0, un, 3, "open-loop-entry", plan, (100.0, into, "hunter"))
    cp = ClearingParams()
    d_new = float(clearing_days(np.array([1.0]), np.array([False]), cp)[0])
    d_back = float(clearing_days(np.array([cp.x_regrown]), np.array([False]), cp)[0])
    for r in recs[1:]:
        land = r.get("cleared_new", 0.0) * d_new + r.get("cleared_back", 0.0) * d_back
        assert r["ledger"]["clear_spent"] <= land * (1 + 1e-6) + 1e-9


# -- docs/p7-entry.md §2.1: the entry mechanism (candidate A, off by default) -------------


def test_entry_is_off_by_default() -> None:
    from eranshahr.systems.entry import EntryParams

    assert BudgetParams().entry is None
    assert EntryParams().horizon == 29
    assert EntryParams().rule == "A"
    with pytest.raises(ValueError, match="betas"):
        EntryParams(betas=(0.97, 1.0))
    with pytest.raises(ValueError, match="rule"):
        EntryParams(rule="C")
    with pytest.raises(ValueError, match="ratios"):
        EntryParams(ratios=("half",))


def test_entry_moved_allocation_and_verdict() -> None:
    """The joint entry takes ``δ`` from the other livelihoods in proportion and puts it into
    the enterprise's clearing, upkeep and the crop's cultivation; rules A and B."""
    from eranshahr.systems.entry import moved_allocation, proportions, verdict

    crop_row = ret.CROP_ROW
    s = np.where(crop_row, 0.0, 1.0)
    s = s / s.sum()
    q = proportions("s_land", 0.2)
    assert q == pytest.approx((0.1, 0.1, 0.8))
    out, split = moved_allocation(s, np.array([0.1, 0.1]), crop_row, 0, q, 0.01)
    assert out.sum() == pytest.approx(1.0)
    assert out[0] == pytest.approx(0.01)
    np.testing.assert_allclose(out[~crop_row], s[~crop_row] * 0.99)
    np.testing.assert_allclose(split, [0.1, 0.1])
    assert verdict({1.0: 0.1, 0.97: 0.05, 0.95: -0.01}, "A") == "undecided"
    assert verdict({1.0: 0.1, 0.97: 0.05, 0.95: -0.01}, "B") == "entry"
    assert verdict({1.0: -0.1, 0.97: -0.05}, "A") == "no entry"
    assert verdict({1.0: 0.1, 0.97: 0.05}, "A") == "entry"


def entry_year(sett: ret.Settlement, keys: tuple[str, ...], horizon: int) -> tuple[Any, Any]:
    """One year of ``sett`` (crop enterprise 0) with the entry on: the system and the state."""
    from eranshahr.engine import Simulation
    from eranshahr.systems.entry import EntryParams

    assert sett.budget is not None
    bud = dataclasses.replace(sett.budget, entry=EntryParams(horizon=horizon))
    s = dataclasses.replace(sett, budget=bud, keys=keys)
    st = s.virgin(ret.base_shares(s, "rain", 0.0), (0.1, 0.1))
    prod = ProductionSystem(s.params())
    sim = Simulation(s.world(), [ret.FixedKnowledge(s.keys), ret.FixedTools(False), prod],
                     t0=s.t0, t1=s.t0 + 1.0, seed=0, initial=st)  # fmt: skip
    sim.run()
    return prod, sim.state


def test_entry_commits_one_person_year_per_settlement() -> None:
    """Where the judged crop enters, next year's share is ``1/m`` (taken from the other
    livelihoods in proportion) and the land split is the entry's ``(q_c, q_m)``; this year's
    output is untouched; without the entry the crops stay at 0."""
    ne = ret.ne_settlement(True)
    prod, state = entry_year(ne, ("winter_cereals", "livestock"), 3)
    res = prod.entry_record[0]
    assert res["crop"] is not None
    k = res["crop"]
    assert res["verdict"][k] == "entry"
    nxt = np.asarray(state[LABOUR_SHARES].value)[0]
    assert nxt[k] == pytest.approx(0.01)
    assert nxt[ret.CROP_ROW].sum() == pytest.approx(0.01)
    assert nxt.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(np.asarray(state[LAND_SPLIT].value)[0], res["q"][:2])
    g = res["G"][k][res["ratio"][k]]
    assert all(v > 0 for v in g.values())


def test_entry_none_where_the_crop_does_not_pay() -> None:
    """A crop whose joint entry loses (maize at the Near-East settlement, beside the herds)
    does not enter: the shares stay at 0 and the record says why."""
    ne = ret.ne_settlement(True)
    prod, state = entry_year(ne, ("maize", "livestock"), 3)
    res = prod.entry_record[0]
    assert res["crop"] is None
    assert all(v != "entry" for v in res["verdict"].values())
    assert np.asarray(state[LABOUR_SHARES].value)[0][ret.CROP_ROW].sum() == 0


# -- the sites' non-climate layers (docs/p7-layer.md) -------------------------------------


def test_site_layers_cover_every_site() -> None:
    """``SITE_LAYERS`` has every site and every layer of ``"model"`` and ``"data"``, finite."""
    assert set(ret.SITE_LAYERS) == {s.name for s in ret.sites()}
    for row in ret.SITE_LAYERS.values():
        for k in ("node", "node_land_km2", *ret.MODEL_LAYERS, *ret.DATA_LAYERS):
            assert np.isfinite(row[k])
        assert row["node_land_km2"] > 0


def test_site_layer_values() -> None:
    """``"none"`` adds nothing (``docs/p7-ret.md`` §7.2 as before); ``"model"`` the P7 main
    world's layers (``_area`` scaled to the settlement's land, the ``crop_availability``
    constants), not the sub-node slope shares; ``"data"`` those too. A site without data
    raises instead of reading the absent layers as usable everywhere."""
    s2 = next(s for s in ret.sites() if s.name == "S2")
    land = float(np.pi * 25.0)
    assert ret.site_layer_values(s2, "none", land) == {}
    model = ret.site_layer_values(s2, "model", land)
    data = ret.site_layer_values(s2, "data", land)
    row = ret.SITE_LAYERS["S2"]
    assert set(ret.MODEL_LAYERS) <= set(model)
    assert not set(ret.DATA_LAYERS) & set(model)
    assert set(ret.DATA_LAYERS) <= set(data)
    assert model["fish_shelf_area"] == pytest.approx(
        row["fish_shelf_area"] * land / row["node_land_km2"], rel=1e-12)  # fmt: skip
    assert data["land_slope_fraction_below[0.15]"] == row["land_slope_fraction_below[0.15]"]
    assert model["crop_availability[inhabited]"] == 1.0
    assert model["crop_availability[tsetse]"] == 0.0
    ghost = dataclasses.replace(s2, name="S9")
    with pytest.raises(KeyError, match="S9"):
        ret.site_layer_values(ghost, "data", land)
    with pytest.raises(ValueError, match="layers"):
        ret.site_layer_values(s2, "all", land)


def test_stream_reads_the_sub_node_slope_share() -> None:
    """The small streams' share of the cropland is weighted by
    ``land_slope_fraction_below[0.15]`` (``WorldLandParams.stream_slope``): 0 there, no
    stream output; 1, the same as when the layer is absent (the absent layer reads as 1)."""
    ne = ret.ne_settlement(False)
    sh = ret.base_shares(ne, "stream", 0.3)
    out = {}
    for v in (None, 0.0, 1.0):
        clim = {} if v is None else {"land_slope_fraction_below[0.15]": v}
        s = dataclasses.replace(ne, climate=clim)
        _, rec = s.step(s.virgin(sh, (0.1, 0.1)), s.t0)
        out[v] = rec["output"]["stream"]
    assert out[None] > 0
    assert out[0.0] == 0
    assert out[1.0] == out[None]
