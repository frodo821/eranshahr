"""The combined window of the carrying capacity (``docs/p7-cap.md``) and the vital rates
(``docs/p7-surv.md``): ``docs/p7-win.md``. Diagnostics, nothing tuned.

    uv run python scripts/p7_win.py window <out> --variant {base,main,low,high,d05,d2} [--seed 0]
    uv run python scripts/p7_win.py metrics <out.json> <run> [<run> ...]

**window**: ``P7Farmers`` with the variant's production options (``p7_cap.py`` variants:
the owner's intensity equation with the infield profile, thresholds, all farm workers,
seasons) and vital-rate elasticities (``p7_surv.py``; the mortality floor stays off).
Writes what ``p7_cap.py window`` writes (``series.json`` every 100 years, ``known.npz`` and
the snapshots every 500 years, ``run/``) and what ``p7_surv.py trace`` writes
(``trace.npz`` every 25 years, ``meta.json`` with ``vital``), plus the nodes where the
seasonal labour engages (summer shares > 0) every 100 years.

**metrics**: the pre-registered metrics of ``docs/p7-win.md`` §4.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

ETA_MAIN = {"fertility_elasticity": 0.13, "mortality_elasticity": 0.12}
"""``docs/p7-surv.md`` §8.2: the midpoint of the two literature ends."""
ETA_LOW = {"fertility_elasticity": 0.123, "mortality_elasticity": 0.076}
"""Lee & Anderson 2002 Table II, England, state space."""
ETA_HIGH = {"fertility_elasticity": 0.14, "mortality_elasticity": 0.16}
"""Lee & Anderson 2002 Table II, the median of 14 European series (from Galloway)."""
VARIANTS: dict[str, tuple[str | None, dict[str, float]]] = {
    "base": (None, {}),
    "main": ("infield-g", ETA_MAIN),
    "low": ("infield-g", ETA_LOW),
    "high": ("infield-g", ETA_HIGH),
    "d05": ("infield-g-d05", ETA_MAIN),
    "d2": ("infield-g-d2", ETA_MAIN),
}
"""``docs/p7-win.md`` §2: the ``p7_cap.py`` variant and the vital rates of each run."""
EVERY = 25.0
"""Years between the node records (``trace.npz``, as ``p7_surv.py trace``)."""
SERIES_EVERY = 100.0


def scenario(cap: str | None, vital: dict[str, float]) -> tuple[Any, dict[str, Any]]:
    import dataclasses

    from p7_cap import scenario_for, variant_changes
    from scenarios.p7 import P7Farmers

    changes = variant_changes(cap) if cap else {}
    base: Any = scenario_for(changes) if changes else P7Farmers
    if not vital:
        return base, changes

    class Vital(base):  # type: ignore[misc]
        def system_params(self, p: Any) -> dict[str, Any]:
            out: dict[str, Any] = super().system_params(p)
            out["demography"] = dataclasses.replace(out["demography"], **vital)
            return out

    return Vital, changes


def cmd_window(args: argparse.Namespace) -> None:
    from eranshahr.data import DataPaths
    from eranshahr.systems.arrival import region_nodes
    from eranshahr.systems.common import FOOD_CAPACITY, FOOD_RATIO, LABOUR_SHARES, POPULATION
    from eranshahr.systems.cropland import area_per_person
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
    from eranshahr.systems.production import SUMMER_SHARES
    from p7_crop import observe
    from p7_forage import load_inputs
    from scenarios.p7 import simulate, with_gentle_slopes

    paths = DataPaths.default()
    out = paths.cache_dir("runs", args.out)
    if out.exists():
        raise SystemExit(f"{out} exists (new results go to a new directory)")
    cap, vital = VARIANTS[args.variant]
    sc, changes = scenario(cap, vital)
    out.mkdir(parents=True)
    a = time.perf_counter()
    inputs = with_gentle_slopes(load_inputs(paths), paths, slopes=changes.get("slopes"))
    snaps = np.arange(args.t0, args.t1 + 0.5, 500.0).tolist()
    if getattr(args, "snap_at", None):  # docs/p7-fix1.md: the observable pre-check's window
        snaps = sorted(float(x) for x in args.snap_at)
    snap_vars: tuple[str, ...] = (POPULATION, "cropland", LABOUR_SHARES)
    if changes.get("intensity") is not None:
        snap_vars = (*snap_vars, "cultivation_intensity")
    if changes.get("infield") is not None:
        snap_vars = (*snap_vars, "infield_cropland")
    if changes.get("seasons") is not None:
        snap_vars = (*snap_vars, SUMMER_SHARES)
    snap_vars = (*snap_vars, *changes.get("extra_snapshots", ()))  # p7_burn.py
    sim = simulate(inputs, sc, seed=args.seed, t0=args.t0, t1=args.t1, snapshot_times=snaps,
                   snapshot_variables=snap_vars)  # fmt: skip
    build_s = time.perf_counter() - a
    names = [lv.name for lv in WORLD_LIVELIHOODS]
    days = np.array([np.nan if lv.labour_days is None else lv.labour_days
                     for lv in WORLD_LIVELIHOODS])  # fmt: skip
    per = area_per_person(days, 100.0)
    crops = per > 0
    regions = region_nodes(inputs.mesh)
    mass = np.asarray(sim.world.mass, dtype=np.float64)
    np.save(out / "mass.npy", mass)
    meta = {"t0": args.t0, "t1": args.t1, "seed": args.seed, "every": EVERY,
            "variant": args.variant, "cap_variant": cap, "changes": changes, "vital": vital,
            "start": vars(sim.p7_scenario.start), "inputs": inputs.keys, "build_s": build_s,
            "subgrid": True, "water": "cropland"}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    rec: dict[str, list[np.ndarray]] = {
        k: [] for k in ("t", "population", "food_ratio", "food_capacity", "crop_share", "known")
    }
    series: dict[str, Any] = {}
    known: dict[str, Any] = {}
    tools: dict[str, Any] = {}
    walls = []
    t = args.t0
    b = time.perf_counter()
    while not sim.finished:
        nxt = min(t + EVERY, args.t1)
        sim.run(until=nxt)
        t = nxt
        rec["t"].append(np.array(t))
        rec["population"].append(np.array(sim.state[POPULATION].value, dtype=np.float64))
        rec["food_ratio"].append(np.array(sim.state[FOOD_RATIO].value, dtype=np.float32))
        rec["food_capacity"].append(np.array(sim.state[FOOD_CAPACITY].value, dtype=np.float32))
        sh = np.asarray(sim.state[LABOUR_SHARES].value, dtype=np.float64)
        rec["crop_share"].append(sh[:, crops].sum(axis=1).astype(np.float32))
        kc = sim.state["known_crops"].value
        rec["known"].append(np.asarray(kc.known, dtype=bool).any(axis=1))
        if "known_tools" in sim.state:  # docs/p7-know.md: the metal keys, a bit per key
            kt = sim.state["known_tools"].value
            bits = np.asarray(kt.known, dtype=np.uint8) << np.arange(len(kt.keys), dtype=np.uint8)
            rec.setdefault("tools", []).append(bits.sum(axis=1).astype(np.uint8))
        if abs((t - args.t0) % SERIES_EVERY) > 1e-6 and t < args.t1:
            continue
        walls.append((t, time.perf_counter() - b))
        b = time.perf_counter()
        obs = observe(sim, names, per)
        pop = rec["population"][-1]
        crop = np.asarray(sim.state["cropland"].value, dtype=np.float64)
        crop_p = sh[:, crops].sum(axis=1) * 0.9 * pop
        obs["known_nodes"] = {k: int(kc.known[:, i].sum()) for i, k in enumerate(kc.keys)}
        if SUMMER_SHARES in sim.state:
            summer = np.asarray(sim.state[SUMMER_SHARES].value, dtype=np.float64)
            obs["seasonal_nodes"] = int((summer.sum(axis=1) > 0).sum())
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
            if "known_tools" in sim.state:  # docs/p7-know.md: can use and can make
                kt = sim.state["known_tools"].value
                tools[f"known@{t:g}"] = kt.known.copy()
                if kt.make is not None:
                    tools[f"make@{t:g}"] = kt.make.copy()
                tools["keys"] = np.array(kt.keys)
                np.savez_compressed(out / "tools.npz", **tools)
        print(f"t={t:g} {walls[-1][1]:.1f}s pop {obs['population']:.4g} crop persons "
              f"{obs['farm_crop_persons']:.4g} cropland {obs['cropland_km2']:.4g} km² "
              f"seasonal {obs.get('seasonal_nodes', '-')}", flush=True)  # fmt: skip
        (out / "series.json").write_text(json.dumps(series, indent=1) + "\n")
    if "know" in changes:  # docs/p7-know.md: the final knowledge with its years
        kc = sim.state["known_crops"].value
        fin: dict[str, Any] = {"crop_keys": np.array(kc.keys), "crop_known": kc.known,
                               "crop_since": kc.since}  # fmt: skip
        if "known_tools" in sim.state:
            kt = sim.state["known_tools"].value
            fin.update(tool_keys=np.array(kt.keys), tool_known=kt.known, tool_since=kt.since,
                       tool_make=kt.make, tool_make_since=kt.make_since)  # fmt: skip
        np.savez_compressed(out / "final_knowledge.npz", **fin)
    stacked: dict[str, Any] = {k: np.stack(v) for k, v in rec.items()}
    np.savez_compressed(out / "trace.npz", **stacked)
    entry_log = [x for s in sim.systems for x in getattr(s, "entry_log", ())]
    if entry_log:  # docs/p7-trig.md: the entry judgements' counts and time per year
        (out / "entry_log.json").write_text(json.dumps(entry_log, indent=1) + "\n")
    sim.write(out / "run")
    summary = {"meta": meta, "seconds_per_100y": [w[1] for w in walls],
               "seconds_total": float(time.perf_counter() - a),
               "timings_s": dict(sim.timings)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")


# -- metrics (docs/p7-win.md §4) ------------------------------------------------------------

BLOCK = 500.0
"""Years of the blocks of the rates (W2, W3)."""
FRONTIER_YEARS = 500.0
"""W3: a node is frontier for this long after it first knows a crop."""
FARM_SHARE = 0.05
"""W3: a node farms when its crop labour share is above this (as ``p7_surv.py``)."""


def _table(path: Path) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    tab = pq.read_table(path)
    return {c: np.asarray(tab.column(c).to_numpy()) for c in tab.column_names}


def run_metrics(run: Path) -> dict[str, Any]:
    from p7_surv import window_metrics

    meta = json.loads((run / "meta.json").read_text())
    z = np.load(run / "trace.npz")
    t, pop = z["t"], z["population"]
    known, farm = z["known"], z["crop_share"] > FARM_SHARE
    kf = z["food_capacity"].astype(np.float64)
    dt = float(t[1] - t[0])
    # W2: the vital rates per block (births, deaths with the famine, the famine)
    dem = _table(run / "run" / "demography.parquet")
    dtt, dp = dem["t"], dem["population"]
    prev = np.concatenate([[dp[0]], dp[:-1]])
    deaths = dem["births"] - dem["growth"] + dem["famine_deaths"] + dem["war_deaths"]
    deaths = deaths + dem["epidemic_deaths"]
    w2 = []
    for y in np.arange(meta["t0"], meta["t1"], BLOCK):
        sl = (dtt >= y) & (dtt < y + BLOCK)
        w2.append({"from": float(y), "cbr": float((dem["births"][sl] / prev[sl]).mean()),
                   "cdr": float((deaths[sl] / prev[sl]).mean()),
                   "famine": float((dem["famine_deaths"][sl] / prev[sl]).mean())})  # fmt: skip
    # W3: growth %/yr per block, world, farming nodes, forager nodes, frontier nodes
    first = np.where(known.any(axis=0), known.argmax(axis=0), -1)
    k_idx = np.arange(len(t))[:, None]
    frontier = (
        (first[None, :] >= 0)
        & (k_idx >= first[None, :])
        & ((t[:, None] - t[np.maximum(first, 0)][None, :]) < FRONTIER_YEARS)
    )
    w3 = []
    for y in np.arange(meta["t0"], meta["t1"], BLOCK):
        steps = np.flatnonzero((t[:-1] >= y) & (t[:-1] < y + BLOCK))
        row3: dict[str, Any] = {"from": float(y)}
        for name, mask in (("farming", farm), ("foraging", ~farm), ("frontier", frontier)):
            g0 = sum(float(pop[k][mask[k]].sum()) for k in steps)
            # the mean over the steps of the class's aggregate growth (the class is fixed at
            # each step's start, so moves between classes are not counted as growth)
            rates = [
                np.log(pop[k + 1][mask[k]].sum() / pop[k][mask[k]].sum()) / dt
                for k in steps
                if pop[k][mask[k]].sum() > 0 and pop[k + 1][mask[k]].sum() > 0
            ]
            row3[name] = float(np.mean(rates)) if rates else None
            row3[f"{name}_population"] = g0 / max(len(steps), 1)
        gr = []
        for k in steps:
            sel = frontier[k] & (pop[k] > 1000) & (pop[k + 1] > 0)
            gr.append(np.log(pop[k + 1][sel] / pop[k][sel]) / dt)
        gr_all = np.concatenate(gr) if gr else np.array([])
        row3["frontier_node_median"] = float(np.median(gr_all)) if gr_all.size else None
        w_a, w_b = pop[steps[0]].sum(), pop[steps[-1] + 1].sum()
        row3["world"] = float(np.log(w_b / w_a) / (len(steps) * dt)) if w_a > 0 else None
        w3.append(row3)
    # long-run world growth over 1,000-year blocks and the whole run
    longrun = {}
    for y in np.arange(meta["t0"], meta["t1"], 1000.0):
        i0 = int(np.argmin(np.abs(t - y))) if y > t[0] else None
        p0 = pop[0].sum() if i0 is None else pop[i0].sum()
        t0 = t[0] if i0 is None else t[i0]
        i1 = int(np.argmin(np.abs(t - (y + 1000.0))))
        longrun[f"{y:g}"] = float(np.log(pop[i1].sum() / p0) / (t[i1] - t0))
    longrun["whole"] = float(np.log(pop[-1].sum() / pop[0].sum()) / (t[-1] - t[0]))
    # W1, W5, W6 at the snapshot years
    snap = np.load(run / "run" / "snapshots.npz")
    kn = np.load(run / "known.npz") if (run / "known.npz").exists() else None
    reg = _table(run / "run" / "p7_regions.parquet")
    rt = reg.pop("t")
    mass = None
    w1: dict[str, Any] = {}
    for yr in np.arange(meta["t0"] + 500.0, meta["t1"] + 0.5, 500.0):
        ks = int(np.argmin(np.abs(t - yr)))
        kr = int(np.argmin(np.abs(rt - yr)))
        row: dict[str, Any] = {"world": float(pop[ks].sum()), "food_capacity": float(kf[ks].sum()),
               "pop_over_kf": float(pop[ks].sum() / max(kf[ks].sum(), 1e-9)),
               "regions": {r: float(np.asarray(v)[kr]) for r, v in reg.items()}}  # fmt: skip
        if kn is not None and f"known@{yr:g}" in kn:
            row["nodes_knowing"] = {
                str(n): int(kn[f"known@{yr:g}"][:, j].sum()) for j, n in enumerate(kn["keys"])
            }
        sk = f"labour_shares_summer@{yr:.1f}"
        if sk in snap:
            row["seasonal_nodes"] = int((snap[sk].sum(axis=1) > 0).sum())
        ik = f"infield_cropland@{yr:.1f}"
        if ik in snap:
            if mass is None:
                mass = _mass(run)
            inner = snap[ik] * mass / 1e6
            crop = snap[f"cropland@{yr:.1f}"] * mass / 1e6
            row["infield_km2"] = float(inner.sum())
            row["outfield_km2"] = float(crop.sum() - inner.sum())
        w1[f"{yr:g}"] = row
    # W9: booms and busts per region (yearly table): the largest fall from the running peak
    # (share of the peak) and the growth before that peak (years of rise, %/yr)
    w9: dict[str, Any] = {}
    for r, v in reg.items():
        v = np.asarray(v, dtype=np.float64)
        if v.max() < 1e6:
            continue
        peak = np.maximum.accumulate(v)
        fall = 1.0 - v / np.where(peak > 0, peak, 1.0)
        j = int(np.argmax(fall))
        i_peak = int(np.argmax(v[: j + 1])) if fall[j] > 0 else j
        w9[r] = {"largest_fall": float(fall[j]), "peak_t": float(rt[i_peak]),
                 "trough_t": float(rt[j]), "peak": float(v[i_peak])}  # fmt: skip
    series = json.loads((run / "series.json").read_text())
    by_crop = {k: v.get("by_crop_persons", {}) for k, v in series.items()}
    seasonal = {k: v.get("seasonal_nodes") for k, v in series.items()}
    first_seasonal = next((float(k) for k, v in seasonal.items() if v), None)
    surv = window_metrics(str(run.resolve()))  # a full path also works (Modal out/runs/<name>)
    return {"run": run.name, "variant": meta["variant"], "seed": meta["seed"],
            "vital": meta["vital"], "w1": w1, "w9": w9, "w2": w2, "w3": w3, "longrun": longrun,
            "by_crop_persons": {k: by_crop[k] for k in by_crop if float(k) % 500 == 0},
            "first_seasonal": first_seasonal, "seasonal_series": seasonal,
            "surv_m1": surv["m1"], "surv_m2_max": surv["m2_max"],
            "surv_m3": surv["m3"]}  # fmt: skip


def _mass(run: Path) -> np.ndarray:
    return np.asarray(np.load(run / "mass.npy"), dtype=np.float64)


def cmd_metrics(args: argparse.Namespace) -> None:
    from eranshahr.data import DataPaths

    root = DataPaths.default().cache_dir("runs")
    res = [run_metrics(root / Path(r).name) for r in args.runs]
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    for r in res:
        print(f"== {r['run']} ({r['variant']}, seed {r['seed']})")
        print("  W1 world " + ", ".join(f"{y} {v['world'] / 1e6:.0f}M" for y, v in r["w1"].items()))
        print("  W2 " + "; ".join(f"{x['from']:g}: {x['cbr'] * 1e3:.1f}/{x['cdr'] * 1e3:.1f} "
                                  f"fam {x['famine'] * 1e3:.3f}" for x in r["w2"]))  # fmt: skip
        print("  longrun %/yr " + ", ".join(f"{k} {v * 100:.3f}" for k, v in r["longrun"].items()))
        print(f"  first seasonal {r['first_seasonal']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("window")
    w.add_argument("out")
    w.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--t0", type=float, default=-7200.0)
    w.add_argument("--t1", type=float, default=0.0)
    m = sub.add_parser("metrics")
    m.add_argument("out")
    m.add_argument("runs", nargs="+")
    args = ap.parse_args()
    {"window": cmd_window, "metrics": cmd_metrics}[args.cmd](args)


if __name__ == "__main__":
    main()
