"""``docs/p7-trig.md``: the sub-node slope shares of the P7 world's small streams, qanats and
paddies (``P7Options.slopes``, off by default), the entry's knowledge trigger and the sites'
``--layers data`` default."""

from __future__ import annotations

import dataclasses
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "tests" / "systems"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import p7_burn  # noqa: E402
import p7_ret as ret  # noqa: E402
from eranshahr.systems.livelihoods_world import WorldLandParams  # noqa: E402
from scenarios.p7 import (  # noqa: E402
    SLOPE_LAYERS,
    P7Options,
    require_slope_layers,
    slope_layers,
    world_land_params,
)

# -- the slope layers (owner decision 1 of 2026-12-27) ------------------------------------


def test_slopes_off_by_default() -> None:
    """Off: the global rules keep their defaults (the P7 world has none of their layers, so
    they read 1), and ``acct-h`` is unchanged."""
    assert P7Options().slopes is None
    assert world_land_params(None) == WorldLandParams()
    sc, changes = p7_burn.scenario("acct-h")
    assert sc.options.slopes is None
    assert "slopes" not in changes
    assert "entry" not in changes
    require_slope_layers([], None)


def test_slopes_point_the_rules_at_the_layers() -> None:
    """``"node"``: the whole node's shares (dry shelves included, as ``docs/p7-crop.md``
    §1.2); ``"land"``: the shares at or above 0 m (the rules' own default names)."""
    w = world_land_params("node")
    assert (w.stream_slope, w.qanat_slope, w.paddy_flat) == (
        "slope_fraction_below[0.15]",
        "slope_fraction_below[0.05]",
        "slope_fraction_below[0.05]",
    )
    d = WorldLandParams()
    assert world_land_params("land") == d
    assert SLOPE_LAYERS["land"] == (d.stream_slope, d.qanat_slope)
    assert dataclasses.replace(w, stream_slope=d.stream_slope, qanat_slope=d.qanat_slope,
                               paddy_flat=d.paddy_flat) == d  # fmt: skip
    with pytest.raises(ValueError, match="slopes"):
        slope_layers("steep")


def test_absent_slope_layers_raise() -> None:
    """With ``slopes`` on, a world without the layers is refused (not read as 1)."""
    with pytest.raises(KeyError, match="slope_fraction_below"):
        require_slope_layers(["slope_fraction_below[0.15]"], "node")
    require_slope_layers(list(SLOPE_LAYERS["node"]), "node")


@pytest.mark.parametrize(("variant", "slopes"), [("acct-h-slope", "node"),
                                                 ("acct-h-slope-land", "land")])  # fmt: skip
def test_slope_variants_are_acct_h_with_the_slopes(variant: str, slopes: str) -> None:
    spec = p7_burn.VARIANTS[variant]
    assert spec == {**p7_burn.VARIANTS["acct-h"], "slopes": slopes}
    ref, ref_changes = p7_burn.scenario("acct-h")
    sc, changes = p7_burn.scenario(variant)
    assert sc.options == dataclasses.replace(ref.options, slopes=slopes)
    assert changes == {**ref_changes, "burn_variant": variant, "slopes": slopes}
    prod = object.__new__(sc).system_params(None)["production"]
    prod0 = object.__new__(ref).system_params(None)["production"]
    stream, flat = SLOPE_LAYERS[slopes]
    assert prod.world == dataclasses.replace(prod0.world, stream_slope=stream,
                                             qanat_slope=flat, paddy_flat=flat)  # fmt: skip
    assert dataclasses.replace(prod, world=prod0.world) == prod0


def test_entry_variant_is_acct_h_with_the_budget_and_entry() -> None:
    """``acct-h-entry`` (the cost measurement): ``acct-h`` with the sites' budget and the
    entry with the knowledge trigger."""
    sc, changes = p7_burn.scenario("acct-h-entry")
    ref, _ = p7_burn.scenario("acct-h")
    bud = sc.options.cropland.intensity.budget
    assert ref.options.cropland.intensity.budget is None
    assert bud.entry.trigger == "knowledge"
    assert dict(bud.land_share) == ret.LAND_SHARE
    assert bud.initial == p7_burn.ENTRY_INITIAL
    assert changes["entry"] == "knowledge"


def test_budget_variant_is_the_entry_variant_without_the_entry() -> None:
    """``acct-h-budget`` (``docs/p7-budget.md``): the budget of ``acct-h-entry`` (land
    shares, start split, fallow transfer, split vegetation) with ``BudgetParams.entry``
    ``None``; everything else the same."""
    sc, changes = p7_burn.scenario("acct-h-budget")
    ent, ent_changes = p7_burn.scenario("acct-h-entry")
    bud = sc.options.cropland.intensity.budget
    assert bud.entry is None
    assert bud == dataclasses.replace(ent.options.cropland.intensity.budget, entry=None)
    ip = dataclasses.replace(sc.options.cropland.intensity, budget=None)
    assert ip == dataclasses.replace(ent.options.cropland.intensity, budget=None)
    assert dataclasses.replace(sc.options, cropland=None) == dataclasses.replace(
        ent.options, cropland=None
    )
    assert changes["budget"] is True
    assert "entry" not in changes
    rest = {k: v for k, v in changes.items() if k not in ("budget", "burn_variant")}
    assert rest == {k: v for k, v in ent_changes.items() if k not in ("entry", "burn_variant")}


def test_open_variant_prices_open_land_at_no_cost() -> None:
    """``acct-h-entry-batch-open`` (``docs/p7-budget.md`` §6): ``acct-h-entry-batch`` with
    the budget's ``ClearingParams.open_layer`` the swidA open share and that layer loaded;
    nothing else changes."""
    from eranshahr.systems.clearing import OPEN_SHARE, ClearingParams

    sc, changes = p7_burn.scenario("acct-h-entry-batch-open")
    ent, ent_changes = p7_burn.scenario("acct-h-entry-batch")
    bud = sc.options.cropland.intensity.budget
    ref = ent.options.cropland.intensity.budget
    assert ref.clearing.open_layer is None
    assert bud.clearing == ClearingParams(open_layer=OPEN_SHARE)
    assert bud == dataclasses.replace(ref, clearing=bud.clearing)
    assert dataclasses.replace(sc.options.cropland.intensity, budget=ref) == (
        ent.options.cropland.intensity
    )
    assert dataclasses.replace(sc.options, cropland=None) == dataclasses.replace(
        ent.options, cropland=None
    )
    assert changes["budget_open"] is True
    rest = {k: v for k, v in changes.items() if k not in ("budget_open", "burn_variant")}
    assert rest == {k: v for k, v in ent_changes.items() if k != "burn_variant"}
    assert "layers" in vars(sc)  # the swidA layers are added (the entry variant adds none)
    assert "layers" not in vars(ent)


# -- the entry's trigger (owner decision 3) ------------------------------------------------


def test_entry_trigger_default_is_knowledge() -> None:
    from eranshahr.systems.entry import EntryParams

    assert EntryParams().trigger == "knowledge"
    with pytest.raises(ValueError, match="trigger"):
        EntryParams(trigger="always")


def test_triggered_nodes() -> None:
    """First year: all; then the nodes whose crops or tools changed; a land recompute
    triggers all only with ``trigger="land"``."""
    from eranshahr.systems.entry import triggered

    kc0 = np.zeros((4, 2), dtype=bool)
    kt0 = np.zeros((4, 3), dtype=bool)
    kc1, kt1 = kc0.copy(), kt0.copy()
    kc1[1, 0] = True
    kt1[3, 2] = True
    first = triggered(None, (kc0, kt0), 4, land_recomputed=False, trigger="knowledge")
    assert first.all()
    t = triggered((kc0, kt0), (kc1, kt1), 4, land_recomputed=True, trigger="knowledge")
    np.testing.assert_array_equal(t, [False, True, False, True])
    same = triggered((kc0, kt0), (kc0, kt0), 4, land_recomputed=True, trigger="knowledge")
    assert not same.any()
    old = triggered((kc0, kt0), (kc0, kt0), 4, land_recomputed=True, trigger="land")
    assert old.all()
    assert not triggered((kc0, kt0), (kc0, kt0), 4, land_recomputed=False, trigger="land").any()
    assert triggered((kc0, None), (kc0, kt0), 4, land_recomputed=False,
                     trigger="knowledge").all()  # fmt: skip


@pytest.mark.parametrize("trigger", ["knowledge", "land"])
def test_entry_judges_again_only_on_its_trigger(trigger: str) -> None:
    """Two years at the Near-East settlement with maize (no entry, so the nodes stay
    candidates): judged in the first year; in the second (knowledge unchanged) not with the
    knowledge trigger, and with the land trigger exactly when the land was recomputed."""
    from eranshahr.engine import Simulation
    from eranshahr.systems import ProductionSystem
    from eranshahr.systems.entry import EntryParams

    ne = ret.ne_settlement(True)
    assert ne.budget is not None
    bud = dataclasses.replace(ne.budget, entry=EntryParams(horizon=2, trigger=trigger))
    s = dataclasses.replace(ne, budget=bud, keys=("maize", "livestock"))
    st = s.virgin(ret.base_shares(s, "rain", 0.0), (0.1, 0.1))
    prod = ProductionSystem(s.params())
    sim = Simulation(s.world(), [ret.FixedKnowledge(s.keys), ret.FixedTools(False), prod],
                     t0=s.t0, t1=s.t0 + 2.0, seed=0, initial=st)  # fmt: skip
    sim.run()
    log = prod.entry_log
    assert len(log) == 2
    assert log[0]["candidates"] > 0
    assert log[0]["judged"] == log[0]["candidates"]
    assert log[0]["entered"] == 0
    assert log[1]["candidates"] == log[0]["candidates"]
    want = log[1]["candidates"] if (trigger == "land" and log[1]["land_recomputed"]) else 0
    assert log[1]["judged"] == want


# -- the sites' layers (owner decision 5) --------------------------------------------------


def test_sites_default_to_the_data_layers() -> None:
    """``--layers data`` is the main setting; ``none`` stays available (it reproduces
    ``docs/p7-ret.md`` §7.2)."""
    for f in (ret.site_settlement, ret.run_sites, ret.run_sites_entry,
              ret.run_entry_decomposition):  # fmt: skip
        assert inspect.signature(f).parameters["layers"].default == "data"
    assert "none" in ret.LAYERS
    site = ret.sites()[0]
    assert ret.site_layer_values(site, "none", 78.5) == {}


# -- docs/p7-rep.md: R2, R2 + R3 and the swA variants with the open share layer ------------


def test_rep_variants_are_the_open_variant_with_r2_and_r3() -> None:
    """``acct-h-entry-batch-open-rep`` (R2): the open-land entry run with
    ``EntryParams.land="node"`` and the open layer required; ``-herd`` (R2 + R3) adds
    ``BudgetParams.herd_entry``; nothing else changes."""
    from eranshahr.systems.clearing import OPEN_SHARE, ClearingParams

    op, op_changes = p7_burn.scenario("acct-h-entry-batch-open")
    r2, r2_changes = p7_burn.scenario("acct-h-entry-batch-open-rep")
    r3, r3_changes = p7_burn.scenario("acct-h-entry-batch-open-rep-herd")
    b0 = op.options.cropland.intensity.budget
    b2 = r2.options.cropland.intensity.budget
    b3 = r3.options.cropland.intensity.budget
    assert b0.entry.land == "disc"
    assert b0.herd_entry is False
    assert b2.entry == dataclasses.replace(b0.entry, land="node")
    assert b2.clearing == ClearingParams(open_layer=OPEN_SHARE, open_required=True)
    assert b2 == dataclasses.replace(b0, entry=b2.entry, clearing=b2.clearing)
    assert b3 == dataclasses.replace(b2, herd_entry=True)
    for sc in (r2, r3):
        assert dataclasses.replace(sc.options.cropland.intensity, budget=b0) == (
            op.options.cropland.intensity
        )
        assert dataclasses.replace(sc.options, cropland=None) == dataclasses.replace(
            op.options, cropland=None
        )
        assert "layers" in vars(sc)  # the swidA layers (TrigOpen)
    assert r2_changes["entry_land"] == "node"
    assert r2_changes["open_required"] is True
    assert r3_changes["herd_entry"] is True
    assert "herd_entry" not in r2_changes
    rest = {k: v for k, v in r2_changes.items()
            if k not in ("entry_land", "open_required", "burn_variant")}  # fmt: skip
    assert rest == {k: v for k, v in op_changes.items() if k != "burn_variant"}


@pytest.mark.parametrize("base", ["swA", "swA-burnt", "swA-snap"])
def test_swa_open_variants_load_the_open_layer(base: str) -> None:
    """``<swA variant>-open`` (``docs/p7-rep.md``): the swA variant with the swidA layers
    loaded (its ``ClearingParams.open_layer`` found none) and the layer required; the
    options otherwise the same."""
    import p7_swida

    sc, changes = p7_burn.scenario(f"{base}-open")
    ref, ref_changes = p7_burn.scenario(base)
    assert not p7_swida.needs_layers(p7_burn.VARIANTS[base])
    assert p7_swida.needs_layers(p7_burn.VARIANTS[f"{base}-open"])
    cl = sc.options.cropland.intensity.clearing
    cl0 = ref.options.cropland.intensity.clearing
    assert cl0.open_required is False
    assert cl == dataclasses.replace(cl0, open_required=True)
    assert dataclasses.replace(sc.options.cropland.intensity, clearing=cl0) == (
        ref.options.cropland.intensity
    )
    assert dataclasses.replace(sc.options, cropland=None) == dataclasses.replace(
        ref.options, cropland=None
    )
    assert "layers" in vars(sc)
    assert "layers" not in vars(ref)
    assert changes["swida"] == {**ref_changes["swida"], "open_layers": True}
