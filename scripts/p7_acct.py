"""P7 acct: the land and labour accounting (docs/p7-acct.md). Diagnostics, nothing tuned.

    uv run python scripts/p7_acct.py recompute <out.json> <run> --variant width [--times ...]
    uv run python scripts/p7_acct.py probe <out.npz> <run> [--times ...]
    uv run python scripts/p7_acct.py summary <out.json> <probe.npz>
    uv run python scripts/p7_acct.py metrics <out.json> <runs...> --paddy-from <run>
    uv run python scripts/p7_acct.py judge <metrics.json> <prefix> --out <judge.json>

**recompute** (review #1, docs/p7-qualitative-review.md §3.1): from a run's saved
snapshots (year-end population, labour shares, knowledge, ``A₀``, ``P``, ``F``), one
production year of ``--variant`` (read only), and the recorded cropped land ``Σ P_i Ω``
against the land the reference labour implies ``Σ H°_i 10⁴ D / ℓ_i`` (and the same for the
system land ``P + F``).

**probe**: the static pre-estimate of docs/p7-acct.md §5: from the same saved state, one
production year of each variant of :data:`PROBE_VARIANTS`; stores per node the food, the
food capacity ``K_f``, the cropped and fallow land and the crop potentials and reference
labour (``probe.npz``). **summary** reduces it to the ratios the bands were set from.

Run dirs are full paths (the Modal ``out/runs/<name>``) or names under ``data/cache/runs``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

TIMES = (-4200.0, -2200.0, -700.0, -200.0)
PROBE_VARIANTS = ("know", "acct", "acct-area", "acct-burn", "acct-m4")
FARM = 0.9
"""Farm persons per person (``p7_width.FARM``)."""
FARMING = 0.05
SEASONS = {
    "rain": "winter", "stream": "winter", "canal": "winter", "qanat": "winter",
    "paddy": "summer", "millet": "summer", "milpa": "summer", "andean": "summer",
}  # fmt: skip
"""``p7_cap.SEASONS`` (the crop calendars of the main setting; the rest year-round)."""
STATE_KEYS = (
    "cultivation_intensity", "cropped_land", "fallow_land", "vegetation", "burn_fertility",
    "burn_share", "labour_shares_summer",
)  # fmt: skip
"""The snapshot variables carried into the probe's year (with population, labour shares
and the crop knowledge)."""


def _resolve(r: str) -> Path:
    from eranshahr.data import DataPaths

    p = Path(r)
    if p.is_absolute():
        return p
    root = DataPaths.default().cache_dir("runs")
    nested = root / r / "out" / "runs" / r
    return nested if nested.exists() else root / r


def _crop_rows() -> tuple[list[int], list[str], np.ndarray]:
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    rows = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    from eranshahr.engine.system import param

    days = np.array([float(param(WORLD_LIVELIHOODS[i].labour_days or 0.0)) for i in rows])
    return rows, [WORLD_LIVELIHOODS[i].name for i in rows], days


_INPUTS: dict[str, Any] = {}


def _inputs() -> Any:
    if "x" not in _INPUTS:
        from eranshahr.data import DataPaths
        from p7_forage import load_inputs
        from scenarios.p7 import with_gentle_slopes

        paths = DataPaths.default()
        _INPUTS["x"] = with_gentle_slopes(load_inputs(paths), paths)
    return _INPUTS["x"]


def one_year(run: Path, t: float, variants: tuple[str, ...]) -> dict[str, dict[str, np.ndarray]]:
    """One production year of each variant from the run's saved state at ``t`` (the
    snapshot of year ``t``; the knowledge of ``known.npz``). Returns per variant the
    food, ``K_f``, the crop rows' net potential and reference labour, ``P`` and ``F``."""
    import p7_burn
    from eranshahr.data.domestication import KNOWLEDGE_KEYS
    from eranshahr.engine import Simulation, System
    from eranshahr.sealevel.runtime import SeaLevelSystem
    from eranshahr.systems import ProductionSystem
    from eranshahr.systems.agriculture import KnownCrops
    from eranshahr.systems.common import (
        FOOD,
        FOOD_CAPACITY,
        KNOWN_CROPS,
        LABOUR_SHARES,
        LIVELIHOODS,
        POPULATION,
    )
    from scenarios.p7 import simulate

    k = f"{t:.1f}"
    snap = np.load(run / "run" / "snapshots.npz")
    kn = np.load(run / "known.npz")
    assert tuple(str(x) for x in kn["keys"]) == tuple(KNOWLEDGE_KEYS)
    known = kn[f"known@{int(t)}"] > 0
    inputs = _inputs()
    sc0, _ = p7_burn.scenario(variants[0])
    sim0 = simulate(inputs, sc0, seed=0, t0=t, t1=t + 1.0)
    init: dict[str, Any] = {
        POPULATION: np.asarray(snap[f"population@{k}"], dtype=np.float64),
        LABOUR_SHARES: np.asarray(snap[f"labour_shares@{k}"], dtype=np.float64),
    }
    for key in STATE_KEYS:
        if f"{key}@{k}" in snap:
            init[key] = np.asarray(snap[f"{key}@{k}"], dtype=np.float64)

    class Knowledge(System):
        name = "knowledge"
        outputs = (KNOWN_CROPS,)

        def initialize(self, ctx: Any) -> Any:
            return {KNOWN_CROPS: KnownCrops(tuple(KNOWLEDGE_KEYS), known,
                                            np.where(known, t, np.nan))}  # fmt: skip

        def run(self, ctx: Any) -> Any:
            return {}

    rows, _, _ = _crop_rows()
    out: dict[str, dict[str, np.ndarray]] = {}
    for v in variants:
        sc, _ = p7_burn.scenario(v)
        prod = ProductionSystem(sc(inputs).system_params(None)["production"])
        sim = Simulation(sim0.world, [Knowledge(), SeaLevelSystem(sim0.p7_scenario.inputs.coast),
                                      prod], t0=t, t1=t + 1.0, seed=0, initial=init)  # fmt: skip
        sim.run()
        lv = sim.state[LIVELIHOODS].value
        out[v] = {
            "food": np.asarray(sim.state[FOOD].value, dtype=np.float64),
            "kf": np.asarray(sim.state[FOOD_CAPACITY].value, dtype=np.float64),
            "potential": np.asarray(lv.potential, dtype=np.float64)[rows],
            "reference": np.asarray(lv.reference, dtype=np.float64)[rows],
            "labour": np.asarray(lv.labour, dtype=np.float64)[rows],
            "cropped": np.asarray(sim.state["cropped_land"].value, dtype=np.float64),
            "fallow": np.asarray(sim.state["fallow_land"].value, dtype=np.float64),
            "omega": np.asarray(sim.state["intensity_land"].value, dtype=np.float64),
        }
    out["_"] = {"mass": np.asarray(sim0.world.mass, dtype=np.float64), **init}
    return out


def cmd_recompute(args: argparse.Namespace) -> None:
    """Review #1: recorded land against the land of the reference labour (static)."""
    from eranshahr.engine.system import param
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS  # noqa: F401

    run = _resolve(args.run)
    snap = np.load(run / "run" / "snapshots.npz")
    mass = np.asarray(np.load(run / "mass.npy"), dtype=np.float64)
    _, cn, days = _crop_rows()
    res: dict[str, Any] = {}
    for t in args.times:
        k = f"{t:.1f}"
        y = one_year(run, t, (args.variant,))[args.variant]
        import p7_burn

        sc, _ = p7_burn.scenario(args.variant)
        work = float(param(sc(_inputs()).system_params(None)["production"].work_days))
        om = np.asarray(snap[f"intensity_land@{k}"], dtype=np.float64) * mass
        pc = np.asarray(snap[f"cropped_land@{k}"], dtype=np.float64).T
        fc = np.asarray(snap[f"fallow_land@{k}"], dtype=np.float64).T
        # this year's reference labour is H°(Ω) × P_now: back to the saved P (year-end)
        p_now = y["cropped"].T
        per = np.where(p_now > 0, y["reference"] / np.where(p_now > 0, p_now, 1.0), 0.0)
        a_lab = per * 1e4 * work / days[:, None]  # the land H° per unit P stands for (m²)
        share = np.where(om > 0, a_lab / np.where(om > 0, om, 1.0), 0.0)
        rec_p, lab_p = float((pc * om).sum()), float((share * pc * om).sum())
        rec_c, lab_c = float(((pc + fc) * om).sum()), float((share * (pc + fc) * om).sum())
        # the same year's P on both sides (the implementation check I3): the saved P is the
        # year before's, so where P changes within the year the two above are not exact
        rec_n, lab_n = float((p_now * om).sum()), float((share * p_now * om).sum())
        res[f"{t:g}"] = {
            "same_year_ratio_cropped": lab_n / rec_n if rec_n else None,
            "recorded_cropped_ha": rec_p / 1e4, "labour_cropped_ha": lab_p / 1e4,
            "ratio_cropped": lab_p / rec_p if rec_p else None,
            "recorded_system_ha": rec_c / 1e4, "labour_system_ha": lab_c / 1e4,
            "ratio_system": lab_c / rec_c if rec_c else None,
            "by_crop_ratio": {c: (float((share[i] * pc[i] * om).sum() / (pc[i] * om).sum())
                                  if (pc[i] * om).sum() > 0 else None)
                              for i, c in enumerate(cn)},
        }  # fmt: skip
        print(t, json.dumps(res[f"{t:g}"]), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")


def cmd_probe(args: argparse.Namespace) -> None:
    run = _resolve(args.run)
    out: dict[str, Any] = {}
    for t in args.times:
        res = one_year(run, t, tuple(args.variants))
        for v, d in res.items():
            for key, x in d.items():
                out[f"{t:g}/{v}/{key}"] = x
        print(t, "probed", flush=True)
    np.savez_compressed(args.out, **out)


def _groups(n: int) -> dict[str, np.ndarray]:
    from eranshahr.space.sphere import unit_to_lonlat
    from eranshahr.systems.arrival import region_nodes

    mesh = _inputs().mesh
    ll = unit_to_lonlat(np.asarray(mesh.nodes))
    lat = ll[:, 1]
    reg = region_nodes(mesh)
    out: dict[str, np.ndarray] = {"world": np.ones(n, bool)}
    for r, idx in reg.items():
        m = np.zeros(n, bool)
        m[idx] = True
        out[r] = m
    am = out["americas"]
    out["tropical_south_america"] = am & (lat >= -20.0) & (lat < 12.0)
    out["americas_north"] = am & (lat >= 12.0)
    out["old_world"] = ~am & ~out.get("sahul", np.zeros(n, bool))
    return out


def cmd_summary(args: argparse.Namespace) -> None:
    """The probe's ratios: per time and group, ``Σ K_f`` and the food of each variant
    over ``know``, the cropped land, and the recorded/labour land agreement."""
    z = np.load(args.probe)
    times = sorted({float(k.split("/")[0]) for k in z.files})
    variants = sorted({k.split("/")[1] for k in z.files if k.split("/")[1] != "_"})
    _, _, days = _crop_rows()
    res: dict[str, Any] = {}
    for t in times:
        tk = f"{t:g}"
        mass = z[f"{tk}/_/mass"]
        groups = _groups(len(mass))
        pop = z[f"{tk}/_/population"]
        row: dict[str, Any] = {}
        for v in variants:
            kf, food = z[f"{tk}/{v}/kf"], z[f"{tk}/{v}/food"]
            om = z[f"{tk}/{v}/omega"] * mass
            pc = z[f"{tk}/{v}/cropped"]
            ref = z[f"{tk}/{v}/reference"]
            lab = (ref * 1e4 * 100.0 / days[:, None]).sum()  # work_days 100 (p7 main)
            g: dict[str, Any] = {}
            for name, m in groups.items():
                g[name] = {
                    "kf": float(kf[m].sum()), "food": float(food[m].sum()),
                    "population": float(pop[m].sum()),
                    "cropped_ha": float((pc[m] * om[m, None]).sum() / 1e4),
                }  # fmt: skip
            g["world"]["labour_land_ha"] = float(lab / 1e4)
            row[v] = g
        ratios: dict[str, Any] = {}
        for v in variants:
            if v == "know":
                continue
            ratios[v] = {
                name: {
                    "kf": row[v][name]["kf"] / row["know"][name]["kf"]
                    if row["know"][name]["kf"] else None,
                    "food": row[v][name]["food"] / row["know"][name]["food"]
                    if row["know"][name]["food"] else None,
                    "cropped": row[v][name]["cropped_ha"] / row["know"][name]["cropped_ha"]
                    if row["know"][name]["cropped_ha"] else None,
                }
                for name in row[v]
            }  # fmt: skip
        res[tk] = {"abs": row, "ratio": ratios}
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")


# -- metrics (docs/p7-acct.md §6) ------------------------------------------------------------

PERCAP_TIMES = (-2200.0, -700.0, -200.0)
OLD_WORLD_RAIN = ("rain", "stream")
"""The winter-cereal crops of the Old World group (``p7_width.OLD_WORLD_RAIN``)."""


def crop_persons(sh: np.ndarray, summer: np.ndarray | None, farm: np.ndarray) -> np.ndarray:
    """Crop-labour persons per node counted by the **per-season maximum** (the owner's
    decision, docs/p7-width.md §9.6 の 4): at a node with two seasons (a summer row sum
    > 0) ``farm × max(Σ winter-season crop shares, Σ summer-season crop shares)``, the
    winter season being the winter and year-round crops of the merged shares and the summer
    season the summer and year-round crops of the summer shares; elsewhere
    ``farm × Σ crop shares``."""
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    rows = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    win = [i for i in rows if SEASONS.get(names[i]) != "summer"]
    sumr = [i for i in rows if SEASONS.get(names[i]) != "winter"]
    one = sh[:, rows].sum(axis=1)
    if summer is None:
        plain: np.ndarray = farm * one
        return plain
    two = summer.sum(axis=1) > 0
    w = sh[:, win].sum(axis=1)
    s_ = summer[:, sumr].sum(axis=1)
    out: np.ndarray = farm * np.where(two, np.maximum(w, s_), one)
    return out


def percap_season(run: Path, times: tuple[float, ...] = PERCAP_TIMES) -> dict[str, Any]:
    """``p7_width.percap_metrics`` with the crop-labour persons of :func:`crop_persons`
    (and the old sum ``Σ s`` for comparison)."""
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    rows = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    cn = [names[i] for i in rows]
    snap = np.load(run / "run" / "snapshots.npz")
    km2 = np.asarray(np.load(run / "mass.npy"), dtype=np.float64) / 1e6
    n = len(km2)
    gr = _groups(n)
    out: dict[str, Any] = {}
    for t in times:
        k = f"{t:.1f}"
        if f"cropped_land@{k}" not in snap:
            continue
        pop = np.asarray(snap[f"population@{k}"], dtype=np.float64)
        sh = np.asarray(snap[f"labour_shares@{k}"], dtype=np.float64)
        summer = (np.asarray(snap[f"labour_shares_summer@{k}"], dtype=np.float64)
                  if f"labour_shares_summer@{k}" in snap else None)  # fmt: skip
        om = np.asarray(snap[f"intensity_land@{k}"], dtype=np.float64)
        pc = np.asarray(snap[f"cropped_land@{k}"], dtype=np.float64)
        fc = np.asarray(snap[f"fallow_land@{k}"], dtype=np.float64)
        ha_c = (pc * (om * km2 * 100.0)[:, None]).sum(axis=1)
        ha_s = ((pc + fc) * (om * km2 * 100.0)[:, None]).sum(axis=1)
        cl = sh[:, rows].sum(axis=1)
        farming = cl > FARMING
        farm = FARM * pop
        cp = crop_persons(sh, summer, farm)
        dom = np.array(cn)[np.argmax(sh[:, rows], axis=1)]
        groups = {
            "all": farming,
            "old_world_rain": farming & ~gr["americas"] & np.isin(dom, OLD_WORLD_RAIN),
            "europe": farming & gr["europe"],
            "east_asia": farming & gr["east_asia"],
            "south_asia": farming & gr["south_asia"],
            "africa": farming & gr["africa"],
            "tropical_south_america": farming & gr["tropical_south_america"],
        }
        row: dict[str, Any] = {}
        for g, m in groups.items():
            f = float(farm[m].sum())
            if f <= 0:
                continue
            c = float(cp[m].sum())
            c_old = float((farm[m] * cl[m]).sum())
            row[g] = {
                "nodes": int(m.sum()), "population": float(pop[m].sum()),
                "crop_share_season_max": c / f, "crop_share_sum": c_old / f,
                "two_season_nodes": int(((summer.sum(axis=1) > 0) & m).sum())
                if summer is not None else 0,
                "cropped_ha_per_farm": float(ha_c[m].sum()) / f,
                "cropped_ha_per_crop_labour": float(ha_c[m].sum()) / c if c > 0 else None,
                "cropped_ha_per_crop_labour_sum": float(ha_c[m].sum()) / c_old
                if c_old > 0 else None,
                "system_ha_per_farm": float(ha_s[m].sum()) / f,
            }  # fmt: skip
        out[f"{t:g}"] = row
    return out


def uninhabited_metrics(run: Path) -> dict[str, Any]:
    """Review #3 in a run: at every snapshot the land nodes with fewer than 1 person (and
    exactly 0) that have system land, intensity or fertility."""
    snap = np.load(run / "run" / "snapshots.npz")
    times = snap["population.times"]
    out: dict[str, Any] = {}
    tot = {"lt1": 0, "eq0": 0}
    for t in times:
        k = f"{float(t):.1f}"
        if f"burn_fertility@{k}" not in snap:
            continue
        pop = snap[f"population@{k}"]
        om = snap[f"intensity_land@{k}"]
        c = (snap[f"cropped_land@{k}"] + snap[f"fallow_land@{k}"]).sum(axis=1)
        th = snap[f"burn_fertility@{k}"]
        a0 = snap[f"cultivation_intensity@{k}"]
        active = (om > 0) & ((c > 0) | (th > 0) | (a0 > 0))
        lt1 = int((active & (pop < 1.0)).sum())
        eq0 = int((active & (pop <= 0.0)).sum())
        burn = int(((om > 0) & (pop < 1.0) & (th > 0)).sum())
        out[f"{float(t):g}"] = {"lt1": lt1, "eq0": eq0, "burn_lt1": burn}
        tot["lt1"] += lt1
        tot["eq0"] += eq0
    return {"by_time": out, "total": tot}


def cmd_metrics(args: argparse.Namespace) -> None:
    import p7_burn
    import p7_choice
    import p7_swid
    import p7_yield

    only = p7_choice.paddy_only_nodes(_resolve(args.paddy_from))
    res: dict[str, Any] = {}
    for r in args.runs:
        run = _resolve(r)
        res[run.name] = {
            "series": p7_yield.series_metrics(run),
            "americas": p7_yield.americas_breakdown(run),
            "percap": percap_season(run),
            "choice": p7_choice.choice_metrics(run, only),
            "swid": p7_swid.band_rows(run),
            "burn": p7_burn.burn_metrics(run, None, (-700.0,)),
            "uninhabited": uninhabited_metrics(run),
        }
        print(run.name, "done", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")


BANDS: dict[str, tuple[float, float]] = {
    "A1": (1.00, 1.15),  # world 0 CE, acct / know
    "A2": (0.95, 1.03),  # Americas 0 CE, acct / know
    "A3": (0.95, 1.03),  # tropical South America (-20° to 12°) -200, acct / know
    "A4": (1.05, 1.45),  # South Asia 0 CE, acct / know
    "A5": (1.10, 1.60),  # Sunda 0 CE, acct / know
    "A6": (0.98, 1.05),  # Europe 0 CE, acct / know
    "A7": (0.98, 1.12),  # East Asia 0 CE, acct / know
    "A8": (1.00, 1.15),  # Africa 0 CE, acct / know
    "A9": (0.16, 0.20),  # old_world_rain cropped ha per farm person, -200, acct
    "A10": (0.90, 1.05),  # tropical SA system land share of the land, -200, acct / know
    "A11": (-0.06, 0.04),  # paddy-only nodes, paddy-dominant share, acct - know (-700)
    "B1": (0.98, 1.02),  # world 0 CE, acct-burn / know
    "B2": (0.95, 1.02),  # Americas 0 CE, acct-burn / know
    "S1": (0.98, 1.02),  # world 0 CE, acct-area / acct (the area fix carries the change)
    "M1": (0.97, 1.03),  # world 0 CE, acct-m4 / acct
    "M2": (1.00, 1.10),  # East Asia 0 CE, acct-m4 / acct
    "K1": (0.80, 0.95),  # know: the reference labour's land / the recorded cropped land, -200
}
"""docs/p7-acct.md §6 (registered before any run; not changed after)."""
EXACT = 1e-9
"""I3: |the reference labour's land / the recorded cropped land - 1| in the acct run."""


def judge(metrics: dict[str, Any], prefix: str, recompute: dict[str, Any] | None) -> dict[str, Any]:
    """docs/p7-acct.md §6 as registered."""
    m = {k.removeprefix(prefix): v for k, v in metrics.items()}

    def pop(v: str, where: str = "world", t: str = "0") -> float:
        row = m[v]["series"][t]
        return float(row["world"] if where == "world" else row["regions"][where])

    def r(a: float, b: float) -> float:
        return a / b if b else float("inf")

    def tsa(v: str, key: str = "population", t: str = "-200.0") -> float:
        return float(m[v]["swid"][t]["tropical_south_america"][key])

    def band(x: float | None, key: str) -> dict[str, Any]:
        lo, hi = BANDS[key]
        return {"value": x, "band": [lo, hi], "pass": x is not None and lo <= x <= hi}

    q: dict[str, Any] = {}
    a, k = "acct", "know"
    q["A1"] = band(r(pop(a), pop(k)), "A1")
    for key, reg in (("A2", "americas"), ("A4", "south_asia"), ("A5", "sunda"),
                     ("A6", "europe"), ("A7", "east_asia"), ("A8", "africa")):  # fmt: skip
        q[key] = band(r(pop(a, reg), pop(k, reg)), key)
    # tropical South America: the latitude bands are in the snapshots (the last is -200)
    ta = m[a]["americas"]["bands"]["-200"]["tropical_south"]["population"]
    tk = m[k]["americas"]["bands"]["-200"]["tropical_south"]["population"]
    q["A3"] = band(r(ta, tk), "A3")
    q["A9"] = band(m[a]["percap"]["-200"]["old_world_rain"]["cropped_ha_per_farm"], "A9")
    q["A10"] = band(r(tsa(a, "system_share"), tsa(k, "system_share")), "A10")
    dn = "paddy_only_paddy_dominant"
    q["A11"] = band(m[a]["choice"][dn] - m[k]["choice"][dn], "A11")
    if "acct-burn" in m:
        q["B1"] = band(r(pop("acct-burn"), pop(k)), "B1")
        q["B2"] = band(r(pop("acct-burn", "americas"), pop(k, "americas")), "B2")
    if "acct-area" in m:
        q["S1"] = band(r(pop("acct-area"), pop(a)), "S1")
    if "acct-m4" in m:
        q["M1"] = band(r(pop("acct-m4"), pop(a)), "M1")
        q["M2"] = band(r(pop("acct-m4", "east_asia"), pop(a, "east_asia")), "M2")
    if recompute is not None:  # I3 (acct) and K1 (know), the static recomputation at -200
        ra = recompute.get("acct", {}).get("-200", {}).get("same_year_ratio_cropped")
        q["I3"] = {"value": ra, "pass": ra is not None and abs(ra - 1.0) <= EXACT}
        rk = recompute.get("know", {}).get("-200", {}).get("ratio_cropped")
        q["K1"] = band(rk, "K1")
    q["report_population"] = {v: m[v]["series"] for v in m}
    q["report_americas"] = {v: m[v]["americas"] for v in m}
    q["report_percap"] = {v: m[v]["percap"] for v in m}
    q["report_choice"] = {v: m[v]["choice"] for v in m}
    q["report_swid"] = {v: m[v]["swid"] for v in m}
    q["report_dense"] = {v: m[v]["burn"]["-700"].get("swidden") for v in m}
    q["report_uninhabited"] = {v: m[v]["uninhabited"] for v in m}
    return q


def cmd_judge(args: argparse.Namespace) -> None:
    metrics = json.loads(Path(args.metrics).read_text())
    rec = None if args.recompute is None else json.loads(Path(args.recompute).read_text())
    res = judge(metrics, args.prefix, rec)
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    for key, val in res.items():
        if not key.startswith("report") and isinstance(val, dict) and "pass" in val:
            print(key, "PASS" if val["pass"] else "FAIL", val.get("value"))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recompute")
    r.add_argument("out")
    r.add_argument("run")
    r.add_argument("--variant", default="width")
    r.add_argument("--times", type=float, nargs="+", default=[-4200.0, -700.0, -200.0])
    pr = sub.add_parser("probe")
    pr.add_argument("out")
    pr.add_argument("run")
    pr.add_argument("--times", type=float, nargs="+", default=list(TIMES))
    pr.add_argument("--variants", nargs="+", default=list(PROBE_VARIANTS))
    s = sub.add_parser("summary")
    s.add_argument("out")
    s.add_argument("probe")
    m = sub.add_parser("metrics")
    m.add_argument("out")
    m.add_argument("runs", nargs="+")
    m.add_argument("--paddy-from", default="p7choice-modal-base-diag")
    j = sub.add_parser("judge")
    j.add_argument("metrics")
    j.add_argument("prefix")
    j.add_argument("--out", required=True)
    j.add_argument("--recompute", default=None, help="recompute.json of the acct run")
    args = ap.parse_args()
    {"recompute": cmd_recompute, "probe": cmd_probe, "summary": cmd_summary,
     "metrics": cmd_metrics, "judge": cmd_judge}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    main()
