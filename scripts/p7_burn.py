"""Fallow and burning on the combined window (``docs/p7-burn.md``). Diagnostics, nothing
tuned.

    uv run python scripts/p7_burn.py window <out> --variant <v> [--seed 0]
    uv run python scripts/p7_burn.py metrics <out.json> <run> [<run> ...]

**window**: ``p7_win.py``'s window of the p7-win ``main`` (the infield profile, ``d₀`` 1 km,
the p7-win main vital rates ``η`` 0.13/0.12) with the variant's fallow, burning and
per-crop width (:mod:`eranshahr.systems.fallow`), plus snapshots of ``P``, ``F``, ``x`` and
``θ`` every 500 years.

**metrics**: ``p7_win.py``'s metrics plus the swidden and limit diagnostics of
``docs/p7-burn.md`` §4.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

# -- the pre-registered values (docs/p7-burn.md §3; set before any run) --------------------

SWIDDEN = ("roots", "milpa")
"""The crops with the fallow equation (yields per planted ha; the owner's decision
2026-12-19): the others have ``τ_f = 0`` (their yields include the fallow, or they are
cropped every year)."""
TAU_P: dict[str, float] = {"roots": 2.0, "milpa": 2.0}
"""``τ_p`` (years cropped), docs/p7-burn.md §3.1."""
X0 = 0.10
"""``x_0``: the live biomass at the end of cropping over the mature forest's, §3.2."""
XT = 0.40
"""``x_t``: the biomass of the fallow when it is cleared again over the mature forest's, §3.2."""
CHI: dict[str, float] = {"roots": float(np.log(XT * (1 - X0) / (X0 * (1 - XT)))),
                         "milpa": float(np.log(XT * (1 - X0) / (X0 * (1 - XT))))}  # fmt: skip
"""``χ_i`` (``τ_f = χ_i / ρ``), docs/p7-burn.md §3.2."""
FALLOW_YEARS: dict[str, float] = {"roots": 20.0, "milpa": 20.0}
"""The comparison: a constant ``τ_f`` (years), docs/p7-burn.md §3.1."""
REGROWTH: dict[str, Any] = {
    "rate": float((np.log(0.9 / 0.1) - np.log(X0 / (1 - X0))) / 66.0),
    "precip": (1000.0, 2000.0),
    "dry": 1.0,
    "temp": (0.0, 20.0),
    "cold": 1.0,
}
"""``ρ(env)`` (:class:`~eranshahr.systems.fallow.RegrowthParams`), docs/p7-burn.md §3.3."""
BURNED = ("roots", "milpa")
"""The crop systems whose new land and returning fallow are burned, docs/p7-burn.md §3.4."""
EPSILON = 1.0
"""``ε`` (【仮置】), docs/p7-burn.md §3.5; the band ×0.1 and ×10."""

VARIANTS: dict[str, dict[str, Any]] = {
    "base": {},
    "fallow": {"fallow": True},
    "fallow-const": {"fallow": "const"},
    "burn": {"burn": EPSILON},
    "both": {"fallow": True, "burn": EPSILON},
    "both-e01": {"fallow": True, "burn": EPSILON * 0.1},
    "both-e10": {"fallow": True, "burn": EPSILON * 10.0},
    "both-h": {"fallow": True, "burn": EPSILON, "width": True},
    # docs/p7-theta.md: θ/c in Ȧ (per_area), with the infield diagnostics for the land limit
    "base-diag": {"diagnostics": True},
    "fallow-diag": {"fallow": True, "diagnostics": True},
    "theta": {"fallow": True, "burn": EPSILON, "per_area": True, "diagnostics": True},
    "theta-e01": {"fallow": True, "burn": EPSILON * 0.1, "per_area": True, "diagnostics": True},
    "theta-e10": {"fallow": True, "burn": EPSILON * 10.0, "per_area": True, "diagnostics": True},
    # docs/p7-choice.md: θ on the burned crops only (burnt_only), φ in the crop choice (choice)
    "theta-bo": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                 "diagnostics": True},
    "theta-phi": {"fallow": True, "burn": EPSILON, "per_area": True, "choice": True,
                  "diagnostics": True},
    "theta-both": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                   "choice": True, "diagnostics": True},
    "fallow-phi": {"fallow": True, "choice": True, "diagnostics": True},
    "theta-both-e10": {"fallow": True, "burn": EPSILON * 10.0, "per_area": True,
                       "burnt_only": True, "choice": True, "diagnostics": True},
    # docs/p7-yield.md: the P7 main setting (theta-both) with the yield ramp y_i(t)
    "yield": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
              "choice": True, "diagnostics": True, "yield": "main"},
    "yield-lo": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                 "choice": True, "diagnostics": True, "yield": "lo"},
    "yield-hi": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                 "choice": True, "diagnostics": True, "yield": "hi"},
    # docs/p7-width.md: the width h_i on (the new main), and the global k² sweep
    "width": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
              "choice": True, "diagnostics": True, "yield": "main", "width": True},
    "width-k2x2": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                   "choice": True, "diagnostics": True, "yield": "main", "width": True,
                   "k2": 2.0},
    "width-k2x4": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                   "choice": True, "diagnostics": True, "yield": "main", "width": True,
                   "k2": 4.0},
    "width-k2x6.4": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                     "choice": True, "diagnostics": True, "yield": "main", "width": True,
                     "k2": 6.4},
    # docs/p7-width.md §4.3: the roots' mature yield from the literature (range only)
    "width-roots2": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                     "choice": True, "diagnostics": True, "yield": "main", "width": True,
                     "roots_yield": 0.20},
    # docs/p7-know.md: the general knowledge layer on the width main setting: the metal
    # keys (tools) and the holder loss h_min (persons); "tools" False: crop keys only
    "know": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
             "choice": True, "diagnostics": True, "yield": "main", "width": True,
             "know": {"tools": True, "holder_min": 1.0}},
    "know-noloss": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                    "choice": True, "diagnostics": True, "yield": "main", "width": True,
                    "know": {"tools": True, "holder_min": None}},
    "know-loss": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                  "choice": True, "diagnostics": True, "yield": "main", "width": True,
                  "know": {"tools": False, "holder_min": 1.0}},
    "know-h5": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                "choice": True, "diagnostics": True, "yield": "main", "width": True,
                "know": {"tools": True, "holder_min": 5.0}},
    # docs/p7-acct.md: the land and labour accounting on the know main setting: the land
    # allocated once (land_once, choice_m the exponent m of p = (y φ)^m σ), no seed field
    # or fire where nobody lives (inhabited_only), the fallow history kept within a rule
    # (pooled)
    "acct": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
             "choice": True, "diagnostics": True, "yield": "main", "width": True,
             "know": {"tools": True, "holder_min": 1.0},
             "land_once": True, "inhabited_only": True, "pooled": True},
    "acct-area": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                  "choice": True, "diagnostics": True, "yield": "main", "width": True,
                  "know": {"tools": True, "holder_min": 1.0}, "land_once": True},
    "acct-burn": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                  "choice": True, "diagnostics": True, "yield": "main", "width": True,
                  "know": {"tools": True, "holder_min": 1.0},
                  "inhabited_only": True, "pooled": True},
    "acct-m4": {"fallow": True, "burn": EPSILON, "per_area": True, "burnt_only": True,
                "choice": True, "diagnostics": True, "yield": "main", "width": True,
                "know": {"tools": True, "holder_min": 1.0},
                "land_once": True, "inhabited_only": True, "pooled": True, "choice_m": 4.0},
}  # fmt: skip
_ACCT: dict[str, Any] = dict(VARIANTS["acct"])
_SWA: dict[str, Any] = {**_ACCT, "split": True, "clearing": True, "veg_split": True,
                        "transfer": True}  # fmt: skip
VARIANTS.update({  # docs/p7-swidA.md §3: everything on the acct main setting
    "swV": {**_ACCT, "veg_split": True},
    "swS": {**_ACCT, "split": True},
    "swN": {**_ACCT, "non_farm": True},
    "swH": {**_ACCT, "hunt": 1.0},
    "swA": _SWA,
    "swA-burnt": {**_SWA, "all_crops": False},
    "swB1": {**_ACCT, "easy": "fixed"},
    "swAB1": {**_SWA, "easy": "fixed"},
    "swAB2": {**_SWA, "easy": "cost"},
    "swAB1-use": {**_SWA, "easy": "fixed", "use": True},
    "swAB1-use-NH": {**_SWA, "easy": "fixed", "use": True, "non_farm": True, "hunt": 1.0},
    "swAB1-use-NH-gan": {**_SWA, "easy": "fixed", "use": True, "non_farm": True, "hunt": 1.0,
                         "ganges_bp": 2750.0},
})  # fmt: skip
VARIANTS.update({f"{v}-snap": {**VARIANTS[v], "snap_swida": True}
                 for v in ("swS", "swA", "swAB1-use-NH")})  # fmt: skip
# docs/p7-fix1.md: the P7 main setting after p7-swidA (owner decision 2026-12-24): acct with the
# hunters' land lf - P - (1 - w_F) F, w_F = 1 (forage_fallow; no non-farm land, so nu_s = 0
# and lf_net = lf): the same options as swH
VARIANTS["acct-h"] = {**_ACCT, "hunt": 1.0}
# docs/p7-trig.md: acct-h with the sub-node slope shares of the small streams, qanats and
# paddies (P7Options.slopes: "node" the main, "land" the alternative), and acct-h with the
# person-day budget and the entry (candidate A, the knowledge trigger) for its cost
VARIANTS["acct-h-slope"] = {**VARIANTS["acct-h"], "slopes": "node"}
VARIANTS["acct-h-slope-land"] = {**VARIANTS["acct-h"], "slopes": "land"}
VARIANTS["acct-h-entry"] = {**VARIANTS["acct-h"], "entry": "knowledge"}
# docs/p7-alloc.md §4: the same, the year's judgements on one mesh (EntryParams.batch)
VARIANTS["acct-h-entry-batch"] = {**VARIANTS["acct-h-entry"], "entry_batch": True}
# docs/p7-budget.md: acct-h with the person-day budget of acct-h-entry and no entry (the
# budget alone, to separate the budget from the entry)
VARIANTS["acct-h-budget"] = {**VARIANTS["acct-h"], "budget": True}
# docs/p7-budget.md §6: acct-h-entry-batch with the budget's clearing on open land at no cost
# (ClearingParams.open_layer = the swidA open share, owner decision 2026-12-23 v (1 - s_open);
# docs/p7-ret.md §1.1 "開けた土地では 0"), the swidA layers loaded
VARIANTS["acct-h-entry-batch-open"] = {**VARIANTS["acct-h-entry-batch"], "budget_open": True}
# docs/p7-rep.md: the open-land entry run (R1, the open land priced at no cost, the layer
# required) with the representative settlement on the node's land per settlement (R2), and
# with the herds' entry like the crops' too (R2 + R3)
VARIANTS["acct-h-entry-batch-open-rep"] = {**VARIANTS["acct-h-entry-batch-open"],
                                           "open_required": True, "entry_land": "node"}  # fmt: skip
VARIANTS["acct-h-entry-batch-open-rep-herd"] = {**VARIANTS["acct-h-entry-batch-open-rep"],
                                                "herd_entry": True}  # fmt: skip
# docs/p7-scale.md: R2 with the representative scaled to the node (EntryParams.scale) and the
# seed field per settlement (CroplandParams.seed_rule = "settlements", the area rule fixed by
# the owner after step 2: S2), and S2 with the low-input cap (ProductionParams.labour_cap, step
# 3: b/q of the herds, the hunters or both; "c0" the empty cap, the numerical control)
VARIANTS["acct-h-entry-batch-open-rep-s2"] = {
    **VARIANTS["acct-h-entry-batch-open-rep"], "entry_scale": True, "seed_rule": "settlements"
}  # fmt: skip
CAP_ROWS: dict[str, tuple[str, ...]] = {
    "herd": ("pastoral", "transhumant"), "hunt": ("hunter",),
    "both": ("pastoral", "transhumant", "hunter"),
}  # fmt: skip
"""docs/p7-scale.md §7: the capped livelihoods of each case."""
CAP_RATIOS: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0)
"""docs/p7-scale.md §7.2: the scanned ``b/q`` (【仮置】, sensitivity only)."""
VARIANTS["acct-h-entry-batch-open-rep-s2-c0"] = {**VARIANTS["acct-h-entry-batch-open-rep-s2"],
                                                 "labour_cap": {}}  # fmt: skip
VARIANTS.update({
    f"acct-h-entry-batch-open-rep-s2-{case}{int(r)}": {
        **VARIANTS["acct-h-entry-batch-open-rep-s2"], "labour_cap": dict.fromkeys(rows, r)}
    for case, rows in CAP_ROWS.items() for r in CAP_RATIOS
})  # fmt: skip
# docs/p7-rep.md: swA, swA-burnt and swA-snap with the open share layer loaded (it was not:
# p7_swida.needs_layers, docs/p7-budget.md §4.3), so the clearing is v (1 - s_open) as decided
VARIANTS.update({f"{v}-open": {**VARIANTS[v], "open_layers": True}
                 for v in ("swA", "swA-burnt", "swA-snap")})  # fmt: skip
"""docs/p7-burn.md §2, docs/p7-theta.md §2, docs/p7-choice.md §2, docs/p7-yield.md §3 and
docs/p7-width.md §3, docs/p7-know.md §5. ``know``: the knowledge layer's options
(:func:`knowledge_options`). ``k2``: ``k²`` (``A₀*² / (m/J)``, p7_cap.A2_PER_DENSITY) times this
factor, through ``upsilon`` (``κ`` and ``δ_c`` unchanged, so ``τ_s`` is the same);
``roots_yield``: the roots' mature yield (kg/m², ``WorldLandParams.roots_yield``).
docs/p7-acct.md: ``land_once``, ``choice_m``, ``inhabited_only`` and ``pooled``."""
EXTRA = ("cropped_land", "fallow_land", "vegetation", "burn_fertility", "intensity_land")
BURN_SHARE = ("burn_share",)
"""docs/p7-choice.md: ``s_b`` (the variants with ``burnt_only``)."""
SWIDA_CLEARING = ("clearing_share", "clearing_labour", "clearing_wanted", "cleared_new")
"""docs/p7-swidA.md §11: the clearing outputs snapshotted by the ``-snap`` variants."""
DIAG = ("infield_edge", "infield_territory")
"""docs/p7-theta.md: the infield diagnostics (the variants with ``diagnostics``)."""


def intensity_options(spec: dict[str, Any]) -> dict[str, Any]:
    from eranshahr.systems.fallow import BurnParams, FallowParams, RegrowthParams

    rho = RegrowthParams(**REGROWTH)
    out: dict[str, Any] = {}
    if spec.get("fallow"):
        const = spec["fallow"] == "const"
        out["fallow"] = FallowParams(
            cropping_years=dict(TAU_P),
            chi=dict(CHI),
            fallow_years=dict(FALLOW_YEARS) if const else None,
            regrowth=rho,
            **({"choice": True} if spec.get("choice") else {}),
            **({"pooled": True} if spec.get("pooled") else {}),
            **({"transfer": True} if spec.get("transfer") else {}),
        )
    if spec.get("burn") is not None:
        kw = {"per_area": True} if spec.get("per_area") else {}
        if spec.get("burnt_only"):
            kw["burnt_only"] = True
        if spec.get("veg_split"):  # docs/p7-swidA.md §2.2
            kw["split_vegetation"] = True
        out["burn"] = BurnParams(conversion=float(spec["burn"]), burned=BURNED, regrowth=rho, **kw)
    if spec.get("width"):
        out["width"] = True
    if spec.get("diagnostics"):
        out["diagnostics"] = True
    if spec.get("land_once"):  # docs/p7-acct.md
        out["land_once"] = True
        if spec.get("choice_m") is not None:
            out["choice_exponent"] = float(spec["choice_m"])
    if spec.get("inhabited_only"):
        out["inhabited_only"] = True
    out.update(swida_options(spec))  # docs/p7-swidA.md
    return out


def swida_options(spec: dict[str, Any]) -> dict[str, Any]:
    """The ``IntensityParams`` options of ``docs/p7-swidA.md`` in ``spec``."""
    import p7_swida

    return p7_swida.intensity_options(spec)


def _win_scenario() -> Any:
    import p7_win

    return p7_win.scenario


_WIN_SCENARIO = _win_scenario()


def scenario(variant: str) -> tuple[Any, dict[str, Any]]:
    cls, changes = _scenario(variant)
    return trig_options(cls, changes, VARIANTS[variant])


ENTRY_INITIAL = (0.1, 0.1)
"""``BudgetParams.initial`` of ``acct-h-entry`` (【仮置】, the start split of the sites'
settlements, ``p7_ret.run_sites``; no node has crop days at the window's start)."""


def trig_options(cls: Any, changes: dict[str, Any], spec: dict[str, Any]) -> tuple[Any, Any]:
    """``docs/p7-trig.md``: ``cls`` with ``P7Options.slopes`` (``slopes``) and with the
    person-day budget and the entry (``entry``: its trigger) where ``spec`` asks, or the
    budget alone (``budget``, ``docs/p7-budget.md``), and with the budget's clearing free on
    open land (``budget_open``: ``ClearingParams.open_layer`` and the swidA layers,
    ``docs/p7-budget.md`` §6; with ``open_required`` the layer must be there), the
    representative settlement on the node's land per settlement (``entry_land``:
    ``EntryParams.land``, ``docs/p7-rep.md`` R2) and the herds' entry like the crops'
    (``herd_entry``: ``BudgetParams.herd_entry``, R3); otherwise ``cls`` and ``changes``
    unchanged."""
    slopes, entry = spec.get("slopes"), spec.get("entry")
    open_land = bool(spec.get("budget_open", False))
    budget = entry is not None or bool(spec.get("budget", False)) or open_land
    if slopes is None and not budget:
        return cls, changes
    opts = cls.options
    out = dict(changes)
    if slopes is not None:
        opts = dataclasses.replace(opts, slopes=slopes)
        out["slopes"] = slopes
    if budget:
        import p7_ret
        from eranshahr.systems.clearing import BudgetParams
        from eranshahr.systems.entry import EntryParams

        ip = opts.cropland.intensity
        batch = bool(spec.get("entry_batch", False))
        e_more: dict[str, Any] = {}
        if spec.get("entry_land") is not None:  # docs/p7-rep.md R2
            e_more["land"] = str(spec["entry_land"])
        if spec.get("entry_scale"):  # docs/p7-scale.md §2.1
            e_more["scale"] = True
        ep = None if entry is None else EntryParams(trigger=entry, batch=batch, **e_more)
        more: dict[str, Any] = {}
        if open_land:  # docs/p7-budget.md §6: open land is cleared at no cost
            from eranshahr.systems.clearing import OPEN_SHARE, ClearingParams

            req = bool(spec.get("open_required", False))
            more["clearing"] = ClearingParams(open_layer=OPEN_SHARE, open_required=req)
        if spec.get("herd_entry"):  # docs/p7-rep.md R3
            more["herd_entry"] = True
        bud = BudgetParams(land_share=p7_ret.LAND_SHARE, initial=ENTRY_INITIAL, entry=ep, **more)
        ip = dataclasses.replace(  # as p7_ret.production_params
            ip, budget=bud, fallow=dataclasses.replace(ip.fallow, transfer=True),
            burn=dataclasses.replace(ip.burn, split_vegetation=True),
        )  # fmt: skip
        cl_more: dict[str, Any] = {}
        if spec.get("seed_rule") is not None:  # docs/p7-scale.md §2.2
            cl_more["seed_rule"] = str(spec["seed_rule"])
        opts = dataclasses.replace(
            opts, cropland=dataclasses.replace(opts.cropland, intensity=ip, **cl_more)
        )
        if entry is not None:
            out["entry"] = entry
        else:  # docs/p7-budget.md: the budget without the entry
            out["budget"] = True
        if batch:
            out["entry_batch"] = True
        if open_land:
            out["budget_open"] = True
        for key in ("open_required", "entry_land", "herd_entry"):  # docs/p7-rep.md
            if spec.get(key):
                out[key] = spec[key]
        for key in ("entry_scale", "seed_rule"):  # docs/p7-scale.md
            if spec.get(key):
                out[key] = spec[key]
    cap = spec.get("labour_cap")
    if cap is not None:  # docs/p7-scale.md step 3
        out["labour_cap"] = dict(cap)

    class Trig(cls):  # type: ignore[misc]
        options = opts

        def system_params(self, p: Any) -> dict[str, Any]:
            sp: dict[str, Any] = super().system_params(p)
            if cap is not None:
                sp["production"] = dataclasses.replace(sp["production"], labour_cap=dict(cap))
            return sp

    if not open_land:
        return Trig, out

    class TrigOpen(Trig):  # docs/p7-budget.md §6: the open share layer (and the other swidA
        # layers, read only by options that are off here)
        def layers(self, base: Any, p: Any) -> Any:
            import p7_swida

            res = super().layers(base, p)
            for layer in p7_swida.swida_layers():
                res = res.with_layer(layer)
            return res

    return TrigOpen, out


def _scenario(variant: str) -> tuple[Any, dict[str, Any]]:
    import p7_win

    base, changes = _WIN_SCENARIO("infield-g", p7_win.ETA_MAIN)
    spec = VARIANTS[variant]
    opts = intensity_options(spec)
    if not opts:
        return base, changes
    extra = EXTRA if ("fallow" in opts or "burn" in opts) else ()
    extra = (*extra, *(DIAG if spec.get("diagnostics") else ()))
    extra = (*extra, *(BURN_SHARE if spec.get("burnt_only") else ()))
    if spec.get("snap_swida"):  # docs/p7-swidA.md §11: a and the clearing (outputs only)
        extra = (*extra, *(("land_work_share",) if spec.get("split") else ()))
        extra = (*extra, *(SWIDA_CLEARING if spec.get("clearing") else ()))
    changes = {**changes, "burn_variant": variant, "extra_snapshots": extra}
    o = base.options
    ip = dataclasses.replace(o.cropland.intensity, **opts)
    if spec.get("k2") is not None:  # docs/p7-width.md: k² × factor through upsilon
        from eranshahr.engine.system import param

        st = ip.stock
        eff = float(param(st.efficiency)) * float(spec["k2"])
        ip = dataclasses.replace(ip, stock=dataclasses.replace(st, efficiency=eff))
        changes = {**changes, "k2_factor": float(spec["k2"])}
    new_opts = dataclasses.replace(o, cropland=dataclasses.replace(o.cropland, intensity=ip))

    class Burn(base):  # type: ignore[misc,valid-type]
        options = new_opts

    if spec.get("yield") is None:
        return Burn, changes
    from eranshahr.data.yield_ramp import YIELD_RAMPS

    ramp = YIELD_RAMPS[spec["yield"]]
    changes = {**changes, "yield_ramp": spec["yield"]}
    roots = spec.get("roots_yield")
    if roots is not None:  # docs/p7-width.md §4
        changes = {**changes, "roots_yield": float(roots)}
    more: dict[str, Any] = {} if roots is None else {"roots_yield": float(roots)}

    class Yield(Burn):  # docs/p7-yield.md
        def system_params(self, p: Any) -> dict[str, Any]:
            out: dict[str, Any] = super().system_params(p)
            prod = out["production"]
            world = dataclasses.replace(prod.world, yield_ramp=ramp, **more)
            out["production"] = dataclasses.replace(prod, world=world)
            return out

    know = spec.get("know")
    if know is None:
        return Yield, changes
    know_opts = knowledge_options(Yield.options, know, spec)

    class Know(Yield):  # docs/p7-know.md
        options = know_opts

    out_cls, out_changes = Know, {**changes, "know": dict(know)}
    import p7_swida

    return p7_swida.with_swida(out_cls, out_changes, spec)


def knowledge_options(
    options: Any, know: dict[str, Any], spec: dict[str, Any] | None = None
) -> Any:
    """``options`` (``P7Options``) with the knowledge layer of ``docs/p7-know.md``: the
    holder loss ``holder_min`` on the crop keys (and the tools), and the metal keys as a
    second instance when ``tools``."""
    from eranshahr.systems import CropKnowledgeParams
    from eranshahr.systems.knowledge import tool_knowledge_params

    h = know.get("holder_min")
    more: dict[str, Any] = {}
    if spec is not None:  # docs/p7-swidA.md: R1 + R2, the Ganges centre year
        import p7_swida

        more = p7_swida.tool_options(spec)
    tools = tool_knowledge_params(holder_min=h, **more) if know.get("tools") else None
    return dataclasses.replace(
        options, crop_knowledge=CropKnowledgeParams(holder_min=h), tool_knowledge=tools
    )


def cmd_window(args: argparse.Namespace) -> None:
    import p7_win

    variant = args.variant
    p7_win.VARIANTS = {variant: ("infield-g", p7_win.ETA_MAIN)}
    p7_win.scenario = lambda cap, vital: scenario(variant)
    p7_win.cmd_window(args)


# -- metrics (docs/p7-burn.md §4) -----------------------------------------------------------

TIMES = (-2200.0, -700.0)
"""The snapshots of the swidden and limit diagnostics (-700: the last of the window)."""
LAND_FULL = 0.9
"""B4: a farming node is at the land clamp when its system land covers this share of Ω."""
STEADY = 5e-4
"""B4: otherwise at the labour fixed point when its population changed by less than this
(per year, log) over the last 100 years before the snapshot; else still moving."""
FARMING = 0.05
"""A node farms when its crop labour share is above this (as ``p7_win.py``)."""


def _limit_shares(m: np.ndarray, pop: np.ndarray, cls: np.ndarray) -> dict[str, Any]:
    """B4: the node and person shares of each limit among the nodes ``m``."""
    nn = int(m.sum())
    w = pop[m]
    tot = float(w.sum())
    out: dict[str, Any] = {"nodes": nn, "persons": tot}
    for c in ("land", "labour", "moving"):
        sel = cls[m] == c
        out[c] = {
            "node_share": float(sel.mean()) if nn else 0.0,
            "person_share": float(w[sel].sum() / tot) if tot > 0 else 0.0,
        }
    return out


def burn_metrics(
    run: Path, omega_from: Path | None, times: tuple[float, ...] = TIMES
) -> dict[str, Any]:
    from eranshahr.data import DataPaths
    from eranshahr.systems.arrival import region_nodes
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
    from p7_forage import load_inputs

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    crops = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    cnames = [names[i] for i in crops]
    sw = [cnames.index(c) for c in SWIDDEN]
    snap = np.load(run / "run" / "snapshots.npz")
    ref = snap if omega_from is None else np.load(omega_from / "run" / "snapshots.npz")
    mass = np.asarray(np.load(run / "mass.npy"), dtype=np.float64)
    km2 = mass / 1e6
    z = np.load(run / "trace.npz")
    tt, tpop = z["t"], z["population"]
    regions = region_nodes(load_inputs(DataPaths.default()).mesh)
    out: dict[str, Any] = {}
    for t in times:
        k = f"{t:.1f}"
        pop = snap[f"population@{k}"]
        sh = snap[f"labour_shares@{k}"]
        crop = snap[f"cropland@{k}"]  # Σ c_i × Ω, share of the node
        omega = ref[f"intensity_land@{k}"]
        cl = sh[:, crops].sum(axis=1)
        farming = cl > FARMING
        dens = pop / np.where(km2 > 0, km2, np.inf)
        persons = sh[:, crops] * 0.9 * pop[:, None]
        res: dict[str, Any] = {}
        # B3: the swidden nodes (crop labour > 0.9 roots + milpa), dense = top decile
        swid = farming & (sh[:, [crops[j] for j in sw]].sum(axis=1) > 0.9 * cl)
        if swid.any():
            cut = np.quantile(dens[swid], 0.9)
            dense = swid & (dens >= cut)
            sysl = crop * km2
            row: dict[str, Any] = {
                "nodes": int(swid.sum()),
                "density_median": float(np.median(dens[swid])),
                "density_p90": float(cut),
                "dense_density_median": float(np.median(dens[dense])),
                "dense_persons_per_km2_system_land": float(
                    np.median(persons[dense].sum(axis=1) / np.maximum(sysl[dense], 1e-12))
                ),
            }
            if f"cropped_land@{k}" in snap:
                pc = snap[f"cropped_land@{k}"]
                fc = snap[f"fallow_land@{k}"]
                c_sw = (pc + fc)[:, sw].sum(axis=1)
                p_sw = pc[:, sw].sum(axis=1)
                ratio = p_sw / np.where(c_sw > 0, c_sw, np.inf)
                row["dense_P_over_c_median"] = float(np.median(ratio[dense]))
                row["all_P_over_c_median"] = float(np.median(ratio[swid]))
                cropped_km2 = pc.sum(axis=1) * omega * km2
                row["dense_persons_per_km2_cropped"] = float(
                    np.median(persons[dense].sum(axis=1) / np.maximum(cropped_km2[dense], 1e-12))
                )
                u = np.clip(1.0 - pc.sum(axis=1), 0.0, 1.0)
                x = snap[f"vegetation@{k}"]
                row["dense_x_over_u_median"] = float(
                    np.median(x[dense] / np.where(u[dense] > 0, u[dense], np.inf))
                )
                row["dense_theta_median"] = float(np.median(snap[f"burn_fertility@{k}"][dense]))
                row["all_theta_median"] = float(np.median(snap[f"burn_fertility@{k}"][swid]))
            if f"cultivation_intensity@{k}" in snap:
                row["dense_A0_median"] = float(np.median(snap[f"cultivation_intensity@{k}"][dense]))
            res["swidden"] = row
        # B4: which limit binds at the farming nodes
        c_tot = crop / np.where(omega > 0, omega, np.inf)
        i1 = int(np.argmin(np.abs(tt - t)))
        i0 = int(np.argmin(np.abs(tt - (t - 100.0))))
        p0, p1 = tpop[i0], tpop[i1]
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.abs(np.log(p1 / p0)) / (tt[i1] - tt[i0])
        moving = np.nan_to_num(rate, nan=np.inf) >= STEADY
        cls = np.where(c_tot >= LAND_FULL, "land", np.where(moving, "moving", "labour"))
        dom = np.array(cnames)[np.argmax(sh[:, crops], axis=1)]

        def shares(mask: np.ndarray) -> dict[str, Any]:
            return _limit_shares(mask & farming, pop, cls)  # noqa: B023 (used at once)

        lim: dict[str, Any] = {"all": shares(np.ones(len(pop), bool))}
        for r, n in regions.items():
            m = np.zeros(len(pop), bool)
            m[n] = True
            lim[f"region:{r}"] = shares(m)
        for c in cnames:
            lim[f"crop:{c}"] = shares(dom == c)
        res["limits"] = lim
        out[f"{t:g}"] = res
    return out


def cmd_metrics(args: argparse.Namespace) -> None:
    import p7_win
    from eranshahr.data import DataPaths
    from p7_win_extra import geometry, run_tables

    root = DataPaths.default().cache_dir("runs")
    regions, lat, lon = geometry()
    omega = None if args.omega_from is None else root / args.omega_from
    res: dict[str, Any] = {}
    for r in args.runs:
        run = root / r  # a name under runs/, or a full path (the Modal out/runs/<name>)
        times = tuple(args.times)
        own = f"intensity_land@{times[-1]:.1f}" in np.load(run / "run" / "snapshots.npz")
        try:
            tables = run_tables(run, regions, lat, lon)
        except KeyError:  # a window that does not reach 0 (the sanity runs)
            tables = None
        res[run.name] = {
            "win": p7_win.run_metrics(run),
            "tables": tables,
            "burn": burn_metrics(run, None if own else omega, times),
        }
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("window")
    w.add_argument("out")
    w.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--t0", type=float, default=-7200.0)
    w.add_argument("--t1", type=float, default=0.0)
    w.add_argument(
        "--snap-at",
        type=float,
        nargs="+",
        default=None,
        help="snapshot years (default: every 500 years from t0; docs/p7-fix1.md)",
    )
    m = sub.add_parser("metrics")
    m.add_argument("out")
    m.add_argument("runs", nargs="+")
    m.add_argument("--omega-from", default=None, help="a run with the Ω snapshots (for base)")
    m.add_argument("--times", type=float, nargs="+", default=list(TIMES))
    args = ap.parse_args()
    if args.cmd == "window":
        cmd_window(args)
    else:
        cmd_metrics(args)


if __name__ == "__main__":
    main()
