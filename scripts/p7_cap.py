"""The carrying-capacity study of the P7 window (``docs/p7-cap.md``): the pre-registered
counterfactual windows and the static accounting of ``K*`` at the arable bound.
Diagnostics, nothing tuned.

    uv run python scripts/p7_cap.py window <out> --variant {base,f1,f2,f3,f4,all}
    uv run python scripts/p7_cap.py probe <run> <out.npz> [--times -6200 -5200 -4200]
    uv run python scripts/p7_cap.py analyse <out.json> --base <run> --probe <npz> --runs ...

**window**: ``P7Farmers`` (seed 0, -7,200 -> -4,200, the gentle-slope layer, as
``data/cache/runs/p7crop-window``) with the variant's counterfactual (:data:`VARIANTS`,
the values of ``docs/p7-cap.md`` §2, fixed before any run): ``f1`` no intensification
past the reference labour (``ProductionParams.intensity_cap`` 1), ``f2`` early yields,
``f3`` a soil share of the arable land (``CroplandParams.arable_scale``), ``f4`` hoe
labour days, ``all`` the four together. Writes what ``p7_crop.py window`` writes and the
crop knowledge at the snapshots (``known.npz``).

**probe**: at each time, ``K*`` with the cropland at the arable bound (``C = A``: every
node's arable land farmed) and the knowledge of the run then (a key is known where a
livelihood carrying it has labour; the base run kept no knowledge snapshot): a one-year
production step from the run's population and labour shares. Per node: the net
potential ``Λ_k`` and reference labour ``H°_k`` of each livelihood, for the four
combinations of the yields (``f2``) and the arable share (``f3``); the labour days
(``f4``) scale ``H°`` exactly and the cap (``f1``) enters ``K*`` only, so the 16
combinations of the four factors are computed from these.

**analyse**: the metrics and decompositions of ``docs/p7-cap.md`` §2.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

EVERY = 100
TIMES = (-6200.0, -5200.0, -4200.0)
FACTORS = ("f1", "f2", "f3", "f4")

# -- the pre-registered counterfactuals (docs/p7-cap.md §2; set before any run) ----------

CAP = 1.0
"""f1: no output from labour past the reference intensity ``H = H°`` (removal)."""
YIELDS: dict[str, float] = {
    "milpa_yield": 0.08 * 0.05,  # early maize at most 0.05 of ~0 CE (Kirkby 1973 via Turchin)
    "yield_max": 0.02 * 0.65,  # Neolithic wheat/barley 0.5-0.8 of later (Araus et al. 2014)
    "paddy_yield": 0.1 * 0.875,  # Tianluoshan 0.8-0.95 of Han (Qin & Fuller 2019)
}
"""f2: the yield parameters' early values (kg m-2 yr-1), docs/p7-cap.md §2.2 (millet,
roots and Andean crops unchanged: no early-vs-later data found)."""
ARABLE_SCALE: float | None = 0.6
"""f3: the share of the gentle ice-free land the soil allows (GAEZ 2002: poor soils a
severe constraint on 40 % of the land, Summary; 64.7 % in Table 5.1), docs/p7-cap.md §2.3."""
LABOUR_DAYS: dict[str, float] = {"rain": 200.0}
"""f4: the hoe labour days (days/ha), docs/p7-cap.md §2.4: rain-fed winter cereals by hand
100-300 (Halstead 2018 citing Halstead 2014; Bogaard 2002); the other crops' values are
inside the literature's ranges and stay."""
FALLOW_R = 0.33
"""Extra static check (not a run, not in the Shapley values): the swidden crops (roots,
milpa) crop at most ``R`` of the arable land (Ruthenberg's R < 33 for shifting
cultivation, FAO Soils Bulletin 24 pp. 99-100), docs/p7-cap.md §2.5."""


def variant_changes(name: str) -> dict[str, Any]:
    on = set(FACTORS) if name == "all" else ({name} if name in FACTORS else set())
    out: dict[str, Any] = {}
    if "f1" in on:
        out["intensity_cap"] = CAP
    if "f2" in on:
        out["yields"] = dict(YIELDS)
    if "f3" in on:
        out["arable_scale"] = ARABLE_SCALE
    if "f4" in on:
        out["labour_days"] = dict(LABOUR_DAYS)
    if name == "stock":  # the owner's candidate, values docs/p7-cap.md §2d
        out["stock"] = True
    if name in INTENSITY_VARIANTS:  # §2f-§2j
        out["intensity"] = dict(THRESHOLDS) if "-g" in name and "-g0" not in name else {}
        out["planting"] = "optimal" if name.startswith("int-") else "proportional"
        out["over"] = "land" if name.startswith(("land", "slope", "comb", "infield")) else "arable"
        if name.startswith("comb"):  # §2k (also combslope-*): all farm workers, seasons
            out["workers"] = "farm"
            out["seasons"] = dict(SEASONS)
            out["steep_upkeep"] = 1.0  # slope through δ (no Δg); no value for f yet
        if name.startswith("infield"):  # §2n: ∂δ/∂S on the §2k combination
            out["workers"] = "farm"
            out["seasons"] = dict(SEASONS)
            out["steep_upkeep"] = 1.0
            out["infield"] = dict(INFIELD_VARIANTS[name])
        if name.startswith("combslope"):  # §2m: the erosion-based f
            out["steep_upkeep"] = STEEP_EROSION
        if name.startswith("slope"):
            out["steep_upkeep"] = STEEP_UPKEEP
    return out


TAU_S = 25.0
"""§2f: years for abandoned land to revert (``κ δ_c = 1 / τ_s``), range 10-66 (§5.4)."""
UPKEEP = 165.0
"""§2f: ``δ_c`` (person-days/ha/yr; weeding 140-190, Roder et al. 1997)."""
A2_PER_DENSITY = 2.5e-3
"""§2f: ``upsilon τ_s / δ_c = A*² / n`` (km² per crop person): ``A`` = 0.1 at 4 and 1 at 400
crop persons per km² of arable land (Pingali et al. 1987 Table 2-1 with ``A = R/100``)."""
THRESHOLDS: dict[str, float] = {
    "roots": 0.0, "milpa": 0.0,
    "rain": 0.33, "stream": 0.33, "millet": 0.33, "andean": 0.33,
    "canal": 0.66, "qanat": 0.66, "paddy": 0.66, "dates": 0.66,
}  # fmt: skip
"""§2f: ``g_i`` at Ruthenberg's class bounds (shifting < 33, fallow 33-66, permanent > 66)."""
STEEP_UPKEEP = 1.0 + (5.0 + 420.0 / 20.0) / 165.0
"""§2j: ``f`` = the steep share's upkeep over the gentle share's: weeding ``δ_c`` plus
terrace repair (about 5 person-days/ha/yr) and construction (about 420 person-days/ha)
spread over 20 years (WOCAT 1411, one case; the 20 years a placeholder): about 1.16."""
STEEP_EROSION = 2.4
"""§2m: ``f`` from erosion without terraces: continuous low-input cropping on 13-34 %
slopes reaches the yield threshold 1.75-3.4 times sooner than on 1-2 % slopes (FAO 2019
Table 4 citing Stocking 2003; secondary, confounded with soil); geometric mean."""
STEEP_SHIFT = 0.66
"""§2i: ``Δg`` on the steep share (slope >= 0.15) of the land: terraced fields are
permanently cultivated (Ruthenberg's R > 66); (placeholder; order only: terraces cost labour,
WOCAT 1411)."""

INFIELD_VARIANTS: dict[str, dict[str, float]] = {
    "infield-g": {"settlement": 100.0, "reach_km": 1.0, "territory_km": 5.0},
    "infield-g-d05": {"settlement": 100.0, "reach_km": 0.5, "territory_km": 5.0},
    "infield-g-d2": {"settlement": 100.0, "reach_km": 2.0, "territory_km": 5.0},
}
"""§2n: ``m`` (farm persons per settlement), ``d₀`` (km, the upkeep doubles) and ``d_max``
(km, the walking limit) of :class:`InfieldParams` (values and sources in §2n)."""

INTENSITY_VARIANTS = (
    "int-g0", "int-g", "prop-g0", "prop-g", "land-g0", "land-g", "slope-g0", "slope-g",
    "comb-g0", "comb-g", "combslope-g0", "combslope-g",
    *INFIELD_VARIANTS,
)  # fmt: skip
SEASONS: dict[str, str] = {
    "rain": "winter", "stream": "winter", "canal": "winter", "qanat": "winter",
    "paddy": "summer", "millet": "summer", "milpa": "summer", "andean": "summer",
}  # fmt: skip
"""§2k: the crop calendars (winter cereals sown in autumn; maize, millet, rice and the
Andean crops in the warm/wet season: Sacks et al. 2010, Portmann et al. 2010, abstracts);
roots, dates, herding, hunting and fishing year-round."""
VARIANTS = ("base", *FACTORS, "all", "stock", *INTENSITY_VARIANTS)


def production_params(prod: Any, changes: dict[str, Any]) -> Any:
    """``prod`` (a ``ProductionParams``) with the counterfactual ``changes``."""
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    kw: dict[str, Any] = {}
    if changes.get("intensity_cap") is not None:
        kw["intensity_cap"] = changes["intensity_cap"]
    yields = dict(changes.get("yields") or {})
    if yields:
        if "yield_max" in yields:
            kw["yield_max"] = yields.pop("yield_max")
        kw["world"] = dataclasses.replace(prod.world, **yields)
    days = changes.get("labour_days") or {}
    if days:
        crops = [lv for lv in WORLD_LIVELIHOODS if lv.labour_days is not None]
        kw["labour_days"] = tuple(float(days.get(lv.name, lv.labour_days or 0.0)) for lv in crops)
    if changes.get("arable_scale") is not None:
        kw["cropland"] = dataclasses.replace(prod.cropland, arable_scale=changes["arable_scale"])
    if changes.get("seasons") is not None:
        kw["seasons"] = dict(changes["seasons"])
    return dataclasses.replace(prod, **kw)


def scenario_for(changes: dict[str, Any]) -> Any:
    from scenarios.p7 import P7Farmers

    o = P7Farmers.options
    cp = o.cropland
    if changes.get("arable_scale") is not None:
        cp = dataclasses.replace(cp, arable_scale=changes["arable_scale"])
    if changes.get("stock"):
        from eranshahr.systems.cropland import StockParams

        cp = dataclasses.replace(cp, stock=StockParams())
    if changes.get("intensity") is not None:
        from eranshahr.systems.cropland import InfieldParams, IntensityParams, StockParams

        sp = StockParams(efficiency=A2_PER_DENSITY * UPKEEP / TAU_S, upkeep=UPKEEP,
                         reversion=1.0 / (UPKEEP * TAU_S))  # fmt: skip
        ip = IntensityParams(
            sp,
            changes["intensity"],
            changes.get("planting", "optimal"),
            over=changes.get("over", "arable"),
            steep_shift=STEEP_SHIFT,
            steep_upkeep=changes.get("steep_upkeep"),
            workers=changes.get("workers", "crops"),
            infield=(
                InfieldParams(**changes["infield"]) if changes.get("infield") is not None else None
            ),
        )
        cp = dataclasses.replace(cp, intensity=ip)
    opts = dataclasses.replace(o, cropland=cp)

    class Variant(P7Farmers):
        options = opts

        def system_params(self, p: Any) -> dict[str, Any]:
            sp = super().system_params(p)
            sp["production"] = production_params(sp["production"], changes)
            return sp

    return Variant


# -- the windows ---------------------------------------------------------------------------


def cmd_window(args: argparse.Namespace) -> None:
    from eranshahr.data import DataPaths
    from eranshahr.systems.arrival import region_nodes
    from eranshahr.systems.cropland import area_per_person
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
    from p7_crop import observe
    from p7_forage import load_inputs
    from scenarios.p7 import simulate, with_gentle_slopes

    paths = DataPaths.default()
    out = paths.cache_dir("runs", args.out)
    if out.exists():
        raise SystemExit(f"{out} exists (new results go to a new directory)")
    changes = variant_changes(args.variant)
    out.mkdir(parents=True)
    a = time.perf_counter()
    inputs = with_gentle_slopes(load_inputs(paths), paths)
    snaps = np.arange(args.t0, args.t1 + 0.5, 500.0).tolist()
    snap_vars: tuple[str, ...] = ("population", "cropland", "labour_shares")
    if changes.get("intensity") is not None:
        snap_vars = (*snap_vars, "cultivation_intensity")
    if changes.get("infield") is not None:
        snap_vars = (*snap_vars, "infield_cropland")
    sim = simulate(inputs, scenario_for(changes), seed=args.seed, t0=args.t0, t1=args.t1,
                   snapshot_times=snaps,
                   snapshot_variables=snap_vars)  # fmt: skip
    build_s = time.perf_counter() - a
    names = [lv.name for lv in WORLD_LIVELIHOODS]
    days = np.array([np.nan if lv.labour_days is None else lv.labour_days
                     for lv in WORLD_LIVELIHOODS])  # fmt: skip
    per = area_per_person(days, 100.0)
    regions = region_nodes(inputs.mesh)
    mass = np.asarray(sim.world.mass, dtype=np.float64)
    meta = {"t0": args.t0, "t1": args.t1, "seed": args.seed, "variant": args.variant,
            "changes": changes, "start": vars(sim.p7_scenario.start), "inputs": inputs.keys,
            "build_s": build_s, "subgrid": True, "water": "cropland",
            "provisional": "straits and Beyer time mapping under revision"}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    series: dict[str, Any] = {}
    known: dict[str, Any] = {}
    walls = []
    t = args.t0
    while not sim.finished:
        b = time.perf_counter()
        nxt = min(t + EVERY, args.t1)
        sim.run(until=nxt)
        walls.append((t, time.perf_counter() - b))
        t = nxt
        obs = observe(sim, names, per)
        pop = np.asarray(sim.state["population"].value, dtype=np.float64)
        crop = np.asarray(sim.state["cropland"].value, dtype=np.float64)
        shares = np.asarray(sim.state["labour_shares"].value, dtype=np.float64)
        crop_p = (shares[:, per > 0].sum(axis=1)) * 0.9 * pop
        kc = sim.state["known_crops"].value
        obs["known_nodes"] = {k: int(kc.known[:, i].sum()) for i, k in enumerate(kc.keys)}
        obs["regions"] = {
            r: {"population": float(pop[n].sum()), "farm_crop_persons": float(crop_p[n].sum()),
                "cropland_km2": float((crop[n] * mass[n]).sum() / 1e6)}
            for r, n in regions.items()
        }  # fmt: skip
        series[f"{t:g}"] = obs
        if any(abs(t - s) < 1e-6 for s in snaps):
            known[f"known@{t:g}"] = kc.known.copy()
            known["keys"] = np.array(kc.keys)
            np.savez_compressed(out / "known.npz", **known)
        print(f"t={t:g} {walls[-1][1]:.1f}s pop {obs['population']:.4g} crop persons "
              f"{obs['farm_crop_persons']:.4g} cropland {obs['cropland_km2']:.4g} km²",
              flush=True)  # fmt: skip
        (out / "series.json").write_text(json.dumps(series, indent=1) + "\n")
    sim.write(out / "run")
    prod = next(s for s in sim.systems if s.name == "production")
    summary = {"meta": meta, "seconds_per_100y": [w[1] for w in walls],
               "seconds_total": float(sum(w[1] for w in walls)),
               "land_recomputed": len(prod.land_computed), "timings_s": dict(sim.timings),
               "series_every_100": series}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")


# -- the probe -----------------------------------------------------------------------------


def known_from_shares(shares: np.ndarray, keys: tuple[str, ...]) -> np.ndarray:
    """``(N, len(keys))``: a key is known where a livelihood carrying it has labour (a
    known key with a climate for it always has: the entry rate)."""
    from eranshahr.systems.agriculture import CARRIERS
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    out = np.zeros((shares.shape[0], len(keys)), dtype=bool)
    for j, key in enumerate(keys):
        carriers = CARRIERS.get(key, (key,))
        cols = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.crop in carriers]
        if cols:
            out[:, j] = (shares[:, cols] > 0).any(axis=1)
    return out


def probe_once(sim0: Any, t: float, pop: np.ndarray, shares: np.ndarray,
               known: np.ndarray, changes: dict[str, Any]) -> dict[str, np.ndarray]:  # fmt: skip
    """One production year from ``pop`` and ``shares`` with the cropland at the arable
    bound; ``Λ``, ``H°`` (``(K, N)``), ``A`` and ``K*`` (all livelihoods)."""
    from eranshahr.data.domestication import KNOWLEDGE_KEYS
    from eranshahr.engine import Simulation, System
    from eranshahr.sealevel.runtime import SeaLevelSystem
    from eranshahr.systems import ProductionSystem
    from eranshahr.systems.agriculture import KnownCrops
    from eranshahr.systems.common import (
        CARRYING_CAPACITY,
        KNOWN_CROPS,
        LABOUR_SHARES,
        LIVELIHOODS,
        POPULATION,
    )

    class AtBound(ProductionSystem):
        last_arable: np.ndarray | None = None

        def _cropland(self, ctx: Any) -> Any:
            _, _, arable = super()._cropland(ctx)
            self.last_arable = arable
            return arable, arable, arable

    class Knowledge(System):
        name = "knowledge"
        outputs = (KNOWN_CROPS,)

        def initialize(self, ctx: Any) -> Any:
            return {KNOWN_CROPS: KnownCrops(tuple(KNOWLEDGE_KEYS), known,
                                            np.where(known, t, np.nan))}  # fmt: skip

        def run(self, ctx: Any) -> Any:
            return {}

    sc = sim0.p7_scenario
    sp = sc.system_params(None)
    prod_params = production_params(sp["production"], changes)
    prod = AtBound(prod_params)
    probe = Simulation(sim0.world, [Knowledge(), SeaLevelSystem(sc.inputs.coast), prod],
                       t0=t, t1=t + 1.0, seed=0,
                       initial={POPULATION: pop, LABOUR_SHARES: shares})  # fmt: skip
    probe.run()
    live = probe.state[LIVELIHOODS].value
    assert prod.last_arable is not None
    return {"potential": np.asarray(live.potential), "reference": np.asarray(live.reference),
            "arable": prod.last_arable,
            "kstar": np.asarray(probe.state[CARRYING_CAPACITY].value)}  # fmt: skip


def cmd_probe(args: argparse.Namespace) -> None:
    from eranshahr.data import DataPaths
    from eranshahr.data.domestication import KNOWLEDGE_KEYS
    from p7_forage import load_inputs
    from scenarios.p7 import P7Farmers, simulate, with_gentle_slopes

    paths = DataPaths.default()
    run = Path(args.run)
    snap = np.load(run / "run" / "snapshots.npz")
    inputs = with_gentle_slopes(load_inputs(paths), paths)
    out: dict[str, Any] = {}
    for t in args.times:
        a = time.perf_counter()
        pop = np.asarray(snap[f"population@{t:.1f}"], dtype=np.float64)
        shares = np.asarray(snap[f"labour_shares@{t:.1f}"], dtype=np.float64)
        crop = np.asarray(snap[f"cropland@{t:.1f}"], dtype=np.float64)
        known = known_from_shares(shares, tuple(KNOWLEDGE_KEYS))
        sim0 = simulate(inputs, P7Farmers, seed=0, t0=t, t1=t + 1.0)
        out[f"{t:g}/mass"] = np.asarray(sim0.world.mass, dtype=np.float64)
        out[f"{t:g}/population"] = pop
        out[f"{t:g}/cropland"] = crop
        out[f"{t:g}/shares"] = shares
        out[f"{t:g}/known"] = known
        for f2, f3 in itertools.product((0, 1), repeat=2):
            ch: dict[str, Any] = {}
            if f2:
                ch["yields"] = dict(YIELDS)
            if f3:
                ch["arable_scale"] = ARABLE_SCALE
            r = probe_once(sim0, t, pop, shares, known, ch)
            for k, v in r.items():
                out[f"{t:g}/f2{f2}f3{f3}/{k}"] = v
        print(f"t={t:g} probed in {time.perf_counter() - a:.0f}s", flush=True)
        np.savez_compressed(args.out, **out)


# -- the analysis --------------------------------------------------------------------------


def kstar_combo(pr: dict[str, np.ndarray], t: str, on: set[str], crops_only: bool) -> np.ndarray:
    """``K*`` per node at the arable bound with the factors ``on`` removed."""
    from eranshahr.engine.system import param
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
    from eranshahr.systems.production import subsistence_population

    key = f"{t}/f2{int('f2' in on)}f3{int('f3' in on)}"
    lam = pr[f"{key}/potential"].copy()
    ref = pr[f"{key}/reference"].copy()
    table = WORLD_LIVELIHOODS
    if "f4" in on:
        for k, lv in enumerate(table):
            if lv.labour_days is not None and lv.name in LABOUR_DAYS:
                ref[k] *= LABOUR_DAYS[lv.name] / float(param(lv.labour_days))
    if "f5" in on:  # the swidden fields need fallow land: R of the arable land
        for k, lv in enumerate(table):
            if lv.name in ("roots", "milpa"):
                lam[k] *= FALLOW_R
                ref[k] *= FALLOW_R
    alpha = np.array([float(param(lv.elasticity)) for lv in table])
    rows = [k for k, lv in enumerate(table) if lv.labour_days is not None or not crops_only]
    cap = None
    if "f1" in on:
        cap = np.array([CAP if table[k].labour_days is not None else np.inf for k in rows])
    out: np.ndarray = subsistence_population(lam[rows], ref[rows], alpha[rows], 250.0,
                                             nonfarm=0.1, cap=cap)  # fmt: skip
    return out


def shapley(values: dict[frozenset[str], float]) -> dict[str, float]:
    """Shapley values of the factors for ``v(S)`` (``S`` the removed factors)."""
    n = len(FACTORS)
    out = {}
    for f in FACTORS:
        tot = 0.0
        others = [g for g in FACTORS if g != f]
        for r in range(n):
            for sub in itertools.combinations(others, r):
                s = frozenset(sub)
                w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                tot += w * (values[s | {f}] - values[s])
        out[f] = tot
    return out


def kstar_at(tt: Any, cap: Any, t: float) -> tuple[float, float]:
    """``K*`` (written every ``capacity_interval`` years) nearest to ``t`` and its year."""
    c = np.asarray(cap, dtype=np.float64)
    ok = np.flatnonzero(np.isfinite(c))
    j = ok[np.argmin(np.abs(np.asarray(tt)[ok] - t))]
    return float(c[j]), float(tt[j])


def cmd_analyse(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq

    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    crops = [k for k, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    pr = dict(np.load(args.probe))
    res: dict[str, Any] = {"static": {}, "accounting": {}, "runs": {}}
    # static: K* at the arable bound, the 16 combinations and their Shapley values
    for t in [f"{x:g}" for x in TIMES]:
        mass = pr[f"{t}/mass"]
        crop = pr[f"{t}/cropland"]
        pop = pr[f"{t}/population"]
        shares = pr[f"{t}/shares"]
        farming = shares[:, crops].sum(axis=1) > 0
        a_base = pr[f"{t}/f20f30/arable"]
        st: dict[str, Any] = {}
        logs: dict[frozenset[str], float] = {}
        for r in range(5):
            for sub in itertools.combinations(FACTORS, r):
                on = set(sub)
                k_all = kstar_combo(pr, t, on, crops_only=False)
                k_crop = kstar_combo(pr, t, on, crops_only=True)
                tot = float(k_all[farming].sum())
                logs[frozenset(on)] = math.log(tot)
                st["+".join(sub) or "none"] = {
                    "kstar_farming_nodes": tot,
                    "kstar_crop_farming_nodes": float(k_crop[farming].sum()),
                    "kstar_all_nodes": float(k_all.sum()),
                }
        for extra in ({"f5"}, {"f5", *FACTORS}):
            k_x = kstar_combo(pr, t, extra, crops_only=False)
            st["+".join(sorted(extra))] = {"kstar_farming_nodes": float(k_x[farming].sum())}
        base = logs[frozenset()]
        phi = shapley({s: base - v for s, v in logs.items()})
        st["shapley_log"] = phi
        st["log_ratio_all"] = base - logs[frozenset(FACTORS)]
        # per km² of arable land at the farming nodes, by dominant crop
        k0 = kstar_combo(pr, t, set(), crops_only=True)
        dom = np.array(crops)[np.argmax(shares[:, crops], axis=1)]
        by: dict[str, Any] = {}
        for k in crops:
            sel = farming & (dom == k)
            if sel.sum() == 0:
                continue
            area = float((a_base[sel] * mass[sel]).sum() / 1e6)
            by[names[k]] = {
                "nodes": int(sel.sum()),
                "arable_km2": area,
                "kstar_crop": float(k0[sel].sum()),
                "kstar_per_km2_arable": float(k0[sel].sum()) / max(area, 1e-300),
                "population": float(pop[sel].sum()),
                "cropland_km2": float((crop[sel] * mass[sel]).sum() / 1e6),
            }
        st["by_dominant_crop"] = by
        res["static"][t] = st
        # accounting: P_F = A_F × κ × u at the farming nodes
        a_f = float((a_base[farming] * mass[farming]).sum() / 1e6)
        k_f = float(kstar_combo(pr, t, set(), crops_only=False)[farming].sum())
        p_f = float(pop[farming].sum())
        sat = farming & (crop >= 0.99 * a_base)
        res["accounting"][t] = {
            "farming_nodes": int(farming.sum()),
            "population_all": float(pop.sum()),
            "population_farming_nodes": p_f,
            "arable_farming_km2": a_f,
            "cropland_km2": float((crop * mass).sum() / 1e6),
            "kstar_bound_farming": k_f,
            "kappa_per_km2_arable": k_f / max(a_f, 1e-300),
            "fill_u": p_f / max(k_f, 1e-300),
            "saturated_nodes": int(sat.sum()),
            "population_saturated_nodes": float(pop[sat].sum()),
            "persons_per_km2_cropland_saturated": float(pop[sat].sum())
            / max(float((crop[sat] * mass[sat]).sum() / 1e6), 1e-300),
            "persons_per_km2_land_saturated": float(pop[sat].sum())
            / max(float(mass[sat].sum() / 1e6), 1e-300),
        }
    ts = [f"{x:g}" for x in TIMES]
    lmdi = {}
    for t1, t2 in itertools.pairwise(ts):
        a1, a2 = res["accounting"][t1], res["accounting"][t2]
        lmdi[f"{t1}->{t2}"] = {
            "dlnP_farming": math.log(
                a2["population_farming_nodes"] / a1["population_farming_nodes"]
            ),
            "dlnA": math.log(a2["arable_farming_km2"] / a1["arable_farming_km2"]),
            "dln_kappa": math.log(a2["kappa_per_km2_arable"] / a1["kappa_per_km2_arable"]),
            "dln_u": math.log(a2["fill_u"] / a1["fill_u"]),
        }  # fmt: skip
    res["accounting"]["lmdi"] = lmdi
    # the runs
    for run in [args.base, *args.runs]:
        d = Path(run)
        series = json.loads((d / "series.json").read_text())
        prod = pq.read_table(d / "run" / "production.parquet").to_pydict()
        tt = np.asarray(prod["t"])
        row: dict[str, Any] = {}
        for t in ts:
            s = series[t]
            i = int(np.argmin(np.abs(tt - (float(t) - 1.0))))
            row[t] = {
                "population": s["population"],
                "farm_crop_persons": s["farm_crop_persons"],
                "cropland_km2": s.get("cropland_km2"),
                "crop_persons_per_km2_cropland": s["farm_crop_persons"]
                / max(s.get("cropland_km2", 0.0), 1e-300),
                "by_crop_persons": s.get("by_crop_persons"),
                "regions": {r: v["population"] for r, v in s["regions"].items()},
                "kstar_series": kstar_at(tt, prod["capacity"], float(t)),
                "food_capacity": prod["food_capacity"][i],
            }
        res["runs"][d.name] = row
    base_name = Path(args.base).name
    p0 = 25_658_253.6286902  # the start (meta.json of the base window)
    dec: dict[str, Any] = {}
    for t in ts:
        pb = res["runs"][base_name][t]["population"]
        one = {}
        for run in args.runs:
            n = Path(run).name
            one[n] = math.log(pb / res["runs"][n][t]["population"])
        entry: dict[str, Any] = {"ln_base_over_variant": one, "ln_rise_base": math.log(pb / p0)}
        alls = [n for n in one if "all" in n]
        if alls:
            singles = [n for n in one if "all" not in n]
            entry["interaction"] = one[alls[0]] - sum(one[n] for n in singles)
        dec[t] = entry
    res["run_decomposition"] = dec
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({"static_shapley": {t: res["static"][t]["shapley_log"] for t in ts},
                      "lmdi": lmdi, "run_decomposition": dec}, indent=1))  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("window")
    w.add_argument("out")
    w.add_argument("--variant", choices=VARIANTS, required=True)
    w.add_argument("--t0", type=float, default=-7200.0)
    w.add_argument("--t1", type=float, default=-4200.0)
    w.add_argument("--seed", type=int, default=0)
    pb = sub.add_parser("probe")
    pb.add_argument("run")
    pb.add_argument("out")
    pb.add_argument("--times", type=float, nargs="+", default=list(TIMES))
    an = sub.add_parser("analyse")
    an.add_argument("out")
    an.add_argument("--base", required=True)
    an.add_argument("--probe", required=True)
    an.add_argument("--runs", nargs="*", default=[])
    args = ap.parse_args()
    {"window": cmd_window, "probe": cmd_probe, "analyse": cmd_analyse}[args.cmd](args)


if __name__ == "__main__":
    main()
