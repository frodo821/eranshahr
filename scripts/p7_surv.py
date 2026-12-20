"""P7 survival curves (``docs/p7-surv.md``): what the current demography implies, and how
fast populations grow toward the capacity in the P7 window. Observations, nothing judged
or tuned; the model's default behaviour is not changed.

    uv run python scripts/p7_surv.py rates
    uv run python scripts/p7_surv.py measure p7crop-window [p7crop-window-arable ...]
    uv run python scripts/p7_surv.py trace <out> [--t0 -7200 --t1 -5700 --every 25]

**rates**: the vital rates ``b(φ)``, ``d(φ)``, the growth ``r = b - d`` and the doubling
time at food ratios ``φ`` (``systems.demography.vital_rates`` with the default params),
the limits ``φ → ∞`` and the linear return rate to ``φ = 1``.

**measure**: from an existing window run (``scripts/p7_crop.py window``): the global
crude rates and growth by year, the regional growth rates over 50 years, and the
per-node growth rates between the 500-year population snapshots.

**trace**: re-runs the default window (``P7Farmers``, ``water="cropland"``, gentle
slopes, seed 0) from ``--t0`` to ``--t1`` and stores every ``--every`` years each node's
population, food ratio ``φ``, food capacity ``K_f``, crop labour share and whether a crop
is known (``trace.npz``), so that per-node growth can be set against ``φ``. The first
500-year population snapshot is compared with the stored run (determinism).
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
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

PHIS = (0.2, 0.5, 0.8, 0.9, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 2.0, 3.0, 5.0, 10.0)


def cmd_rates(_: argparse.Namespace) -> None:
    from eranshahr.core.uncertain import Param  # noqa: F401  (params are plain floats here)
    from eranshahr.systems.demography import DemographyParams, vital_rates

    p = DemographyParams()
    phi = np.array(PHIS)
    b, d = vital_rates(phi, p)
    print("phi    CBR‰   CDR‰   r %/yr   doubling yr   1/d (yr)")
    for f, bb, dd in zip(phi, b, d, strict=True):
        r = bb - dd
        dbl = np.log(2) / r if r > 0 else float("nan")
        print(f"{f:5.2f} {bb * 1e3:6.1f} {dd * 1e3:6.1f} {r * 100:8.3f} {dbl:12.1f} {1 / dd:9.1f}")
    b_sup = float(vital_rates(np.array([1e9]), p)[0][0])
    print(f"sup r (phi -> inf) = {b_sup * 100:.2f} %/yr (deaths -> 0, births capped at phi_sat)")
    b0 = float(p.birth_rate)  # type: ignore[arg-type]
    eb, ed = float(p.fertility_elasticity), float(p.mortality_elasticity)  # type: ignore[arg-type]
    lam = b0 * (eb + ed)
    print(f"linear return near phi=1: r ≈ {lam:.4f} (phi - 1), time constant {1 / lam:.1f} yr"
          " if phi = K/P (food fixed)")  # fmt: skip


def siler_survival(x: np.ndarray, a1: float, b1: float, a2: float, a3: float, b3: float) -> Any:
    """``l(x)`` of the Siler hazard ``h(x) = a1 exp(-b1 x) + a2 + a3 exp(b3 x)``."""
    return np.exp(-a1 / b1 * (1 - np.exp(-b1 * x)) - a2 * x + a3 / b3 * (1 - np.exp(b3 * x)))


def cmd_lotka(args: argparse.Namespace) -> None:
    """Stable-population numbers of a Siler survival and a fertility schedule: ``e0``,
    ``l15``, the intrinsic growth ``r`` (Euler-Lotka) at each TFR, and the crude rates of
    the stable population (``CBR = 1 / ∫ e^(-rx) l(x) dx``, ``CDR = CBR - r``)."""
    from scipy.optimize import brentq

    a1, b1, a2, a3, b3 = args.siler
    x = np.arange(0.0, 110.0, 0.05)
    lx = siler_survival(x, a1, b1, a2, a3, b3)
    dx = x[1] - x[0]
    e0 = float(np.trapezoid(lx, x))
    shape = np.asarray(args.shape, dtype=np.float64)  # 5-year groups from args.start
    f = np.zeros_like(x)
    for k, s in enumerate(shape):
        f[(x >= args.start + 5 * k) & (x < args.start + 5 * (k + 1))] = s
    f /= f.sum() * dx  # integrates to 1 birth per woman
    print(f"siler {args.siler}: e0 {e0:.1f}, l1 {np.interp(1, x, lx):.3f}, "
          f"l5 {np.interp(5, x, lx):.3f}, l15 {np.interp(15, x, lx):.3f}, "
          f"e15 {np.trapezoid(lx[x >= 15], x[x >= 15]) / np.interp(15, x, lx):.1f}")  # fmt: skip
    for tfr in args.tfr:
        m = tfr * args.girls * f  # daughters per woman per year of age

        def lotka(r: float, m: np.ndarray = m) -> float:
            return float(np.trapezoid(np.exp(-r * x) * lx * m, x) - 1.0)

        r = brentq(lotka, -0.1, 0.1)
        cbr = 1.0 / float(np.trapezoid(np.exp(-r * x) * lx, x))
        nrr = float(np.trapezoid(lx * m, x))
        print(f"  TFR {tfr:.1f}: NRR {nrr:.3f}, r {r * 100:+.3f} %/yr, CBR {cbr * 1e3:.1f}, "
              f"CDR {(cbr - r) * 1e3:.1f} per 1000")  # fmt: skip


def _table(path: Path) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    return {k: np.asarray(v) for k, v in pq.read_table(path).to_pydict().items()}


def cmd_measure(args: argparse.Namespace) -> None:
    from eranshahr.data import DataPaths

    paths = DataPaths.default()
    out: dict[str, Any] = {}
    for name in args.runs:
        run = paths.cache_dir("runs", name) / "run"
        d = _table(run / "demography.parquet")
        p = _table(run / "production.parquet")
        reg = _table(run / "p7_regions.parquet")
        t, pop = d["t"], d["population"]
        prev = np.concatenate([[pop[0]], pop[:-1]])
        deaths = d["births"] - d["growth"] + d["famine_deaths"] + d["war_deaths"]
        deaths = deaths + d["epidemic_deaths"]
        res: dict[str, Any] = {"global": [], "regions": {}, "nodes": []}
        for y in range(int(t[0]), int(t[-1]) + 1, 100):
            i = int(np.searchsorted(t, y))
            sl = slice(i, min(i + 100, len(t)))
            j = min(i + 50, len(t) - 1)
            res["global"].append({
                "t": float(t[i]),
                "population": float(pop[i]),
                "food_capacity": float(p["food_capacity"][i]),
                "phi_mean": float(p["food_per_person"][i] / 250.0),
                "cbr": float((d["births"][sl] / prev[sl]).mean()),
                "cdr": float((deaths[sl] / prev[sl]).mean()),
                "famine_rate": float((d["famine_deaths"][sl] / prev[sl]).mean()),
                "r50": float(np.log(pop[j] / pop[i]) / (t[j] - t[i])) if j > i else None,
            })  # fmt: skip
        for r, v in reg.items():
            if r == "t":
                continue
            v = np.asarray(v, dtype=np.float64)
            ok = (v[:-50] > 1e4) & (v[50:] > 0)
            r50 = np.full(len(v) - 50, np.nan)
            r50[ok] = np.log(v[50:][ok] / v[:-50][ok]) / 50.0
            k = int(np.nanargmax(r50)) if np.isfinite(r50).any() else 0
            res["regions"][r] = {
                "p_start": float(v[0]),
                "p_end": float(v[-1]),
                "r_mean": float(np.log(v[-1] / v[0]) / (t[-1] - t[0])),
                "r50_max": float(np.nanmax(r50)) if np.isfinite(r50).any() else None,
                "r50_max_at": float(reg["t"][k]),
            }
        z = np.load(run / "snapshots.npz")
        times = sorted(float(k.split("@")[1]) for k in z.files if k.startswith("population@"))
        for a, b in itertools.pairwise(times):
            pa, pb = z[f"population@{a:.1f}"], z[f"population@{b:.1f}"]
            ok = (pa > 100.0) & (pb > 0)
            g = np.log(pb[ok] / pa[ok]) / (b - a)
            res["nodes"].append({
                "from": a,
                "to": b,
                "n": int(ok.sum()),
                "q": {str(q): float(np.quantile(g, q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99, 1.0)},
                "share_above_1pct": float((g > 0.01).mean()),
                "share_above_0.5pct": float((g > 0.005).mean()),
            })  # fmt: skip
        out[name] = res
        print(f"== {name}")
        for row in res["global"][::5]:
            print("  {t:7.0f} P {population:.3g} Kf {food_capacity:.3g} phi {phi_mean:.3f} "
                  "CBR {cbr:.4f} CDR {cdr:.4f} famine {famine_rate:.5f}".format(**row),
                  "r50", row["r50"])  # fmt: skip
        for r, v in res["regions"].items():
            print(f"  {r:16s} {v['p_start']:.3g} -> {v['p_end']:.3g} mean {v['r_mean']:.4%} "
                  f"max r50 {v['r50_max']} at {v['r50_max_at']}")  # fmt: skip
        for v in res["nodes"]:
            print(f"  nodes {v['from']:.0f}->{v['to']:.0f} n {v['n']} q {v['q']} "
                  f">1% {v['share_above_1pct']:.3f}")  # fmt: skip
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")


def cmd_trace(args: argparse.Namespace) -> None:
    from eranshahr.data import DataPaths
    from eranshahr.systems.common import FOOD_CAPACITY, FOOD_RATIO, LABOUR_SHARES, POPULATION
    from eranshahr.systems.cropland import area_per_person
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
    from p7_forage import load_inputs
    from scenarios.p7 import P7Farmers, simulate, with_gentle_slopes

    paths = DataPaths.default()
    out = paths.cache_dir("runs", args.out)
    if out.exists():
        raise SystemExit(f"{out} exists (new results go to a new directory)")
    out.mkdir(parents=True)
    a = time.perf_counter()
    inputs = with_gentle_slopes(load_inputs(paths), paths)
    snaps = np.arange(args.t0, args.t1 + 0.5, 500.0).tolist()
    vital = {
        k: v
        for k, v in (
            ("fertility_elasticity", args.eta_b),
            ("mortality_elasticity", args.eta_d),
            ("mortality_floor", args.d_min),
        )
        if v is not None
    }
    scenario: type[P7Farmers] = P7Farmers
    if vital:

        class P7FarmersVital(P7Farmers):
            def system_params(self, p: Any) -> dict[str, Any]:
                out = super().system_params(p)
                out["demography"] = dataclasses.replace(out["demography"], **vital)
                return out

        scenario = P7FarmersVital
    sim = simulate(inputs, scenario, seed=0, t0=args.t0, t1=args.t1, snapshot_times=snaps,
                   snapshot_variables=(POPULATION,))  # fmt: skip
    days = np.array([np.nan if lv.labour_days is None else lv.labour_days
                     for lv in WORLD_LIVELIHOODS])  # fmt: skip
    crops = area_per_person(days, 100.0) > 0
    rec: dict[str, list[np.ndarray]] = {
        k: [] for k in ("t", "population", "food_ratio", "food_capacity", "crop_share", "known")
    }

    def take(t: float) -> None:
        rec["t"].append(np.array(t))
        rec["population"].append(np.array(sim.state[POPULATION].value, dtype=np.float64))
        rec["food_ratio"].append(np.array(sim.state[FOOD_RATIO].value, dtype=np.float32))
        rec["food_capacity"].append(np.array(sim.state[FOOD_CAPACITY].value, dtype=np.float32))
        sh = np.asarray(sim.state[LABOUR_SHARES].value, dtype=np.float64)
        rec["crop_share"].append(sh[:, crops].sum(axis=1).astype(np.float32))
        kc = sim.state["known_crops"].value
        rec["known"].append(np.asarray(kc.known, dtype=bool).any(axis=1))

    t = args.t0
    while not sim.finished:
        sim.run(until=min(t + args.every, args.t1))
        t = min(t + args.every, args.t1)
        take(t)
        print(f"t={t:g} {time.perf_counter() - a:.0f}s pop {rec['population'][-1].sum():.4g}",
              flush=True)  # fmt: skip
    stacked: dict[str, Any] = {k: np.stack(v) for k, v in rec.items()}
    np.savez_compressed(out / "trace.npz", **stacked)
    sim.write(out / "run")
    ref = paths.cache_dir("runs", "p7crop-window") / "run" / "snapshots.npz"
    same = {}
    if ref.exists():
        z = np.load(ref)
        for (var, ts), v in sim.snapshots.items():
            key = f"{var}@{ts:.1f}"
            if key in z.files:
                same[key] = bool(np.array_equal(z[key], v))
    meta = {"t0": args.t0, "t1": args.t1, "every": args.every, "seed": 0,
            "inputs": inputs.keys, "seconds": time.perf_counter() - a, "vital": vital,
            "same_as_p7crop-window": same}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(meta["same_as_p7crop-window"])


def cmd_analyse(args: argparse.Namespace) -> None:
    """Per-node growth against ``φ`` from a ``trace`` run: binned observed growth (vital
    rates plus net movement) and the vital rates alone, and the delay from the first known
    crop to ``P / K_f >= 0.9``."""
    from eranshahr.data import DataPaths
    from eranshahr.systems.demography import DemographyParams, vital_rates

    run = DataPaths.default().cache_dir("runs", args.run)
    z = np.load(run / "trace.npz")
    t, pop, phi = z["t"], z["population"], z["food_ratio"].astype(np.float64)
    kf, crop, known = z["food_capacity"].astype(np.float64), z["crop_share"], z["known"]
    dt = float(t[1] - t[0])
    b, d = vital_rates(phi, DemographyParams())
    rv = b - d
    p0, p1 = pop[:-1], pop[1:]
    ok = (p0 > args.min_pop) & (p1 > 0)
    g = np.where(ok, np.log(np.where(ok, p1, 1.0) / np.where(ok, p0, 1.0)) / dt, np.nan)
    pv = 0.5 * (rv[:-1] + rv[1:])  # vital growth over the interval (trapezoid)
    ph = phi[:-1]
    farm = crop[:-1] > 0.05
    edges = [0.0, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 3.0, 5.0, 1e9]
    out: dict[str, Any] = {"bins": []}
    print("phi bin        group     n       r_obs med   r_vital med   share pop-weighted")
    for lo, hi in itertools.pairwise(edges):
        for name, sel in (("farm", farm), ("other", ~farm)):
            m = ok & sel & (ph >= lo) & (ph < hi)
            if m.sum() == 0:
                continue
            w = p0[m]
            row: dict[str, Any] = {
                "lo": lo, "hi": hi, "group": name, "n": int(m.sum()),
                "r_obs_median": float(np.median(g[m])),
                "r_vital_median": float(np.median(pv[m])),
                "pop_share": float(w.sum() / p0[ok].sum()),
            }  # fmt: skip
            out["bins"].append(row)
            print(f"[{lo:4.2f},{hi:6.3g}) {name:6s} {row['n']:7d} {row['r_obs_median'] * 100:10.3f}"
                  f" {row['r_vital_median'] * 100:12.3f} {row['pop_share']:10.4f}")  # fmt: skip
    # delay from the first known crop to P/K_f >= 0.9, and the growth factor
    first = np.where(known.any(axis=0), known.argmax(axis=0), -1)
    sat = (pop / np.maximum(kf, 1e-9)) >= 0.9
    delays, factors, phi_at = [], [], []
    for i in np.flatnonzero(first > 0):
        k0 = first[i]
        after = np.flatnonzero(sat[k0 + 1 :, i])
        if pop[k0, i] < args.min_pop:
            continue
        phi_at.append(float(np.median(phi[k0 : k0 + 8, i])))
        if after.size:
            k1 = k0 + 1 + after[0]
            delays.append(float(t[k1] - t[k0]))
            factors.append(float(pop[k1, i] / pop[k0, i]))
    out["known_nodes"] = int((first > 0).sum())
    out["delays"] = delays
    if delays:
        q = (0.1, 0.5, 0.9)
        print(f"nodes learning a crop after t0: {(first > 0).sum()}, reaching P/Kf>=0.9: "
              f"{len(delays)}; delay yr q10/50/90 {np.quantile(delays, q)}, growth factor "
              f"{np.quantile(factors, q)}")  # fmt: skip
    if phi_at:
        print(f"phi in the 200 yr after learning (median per node) q10/50/90 "
              f"{np.quantile(phi_at, (0.1, 0.5, 0.9))}")  # fmt: skip
    for k in range(0, len(t), max(1, len(t) // 6)):
        f = (crop[k] > 0.05) & (pop[k] > args.min_pop)
        if f.any():
            w = pop[k, f]
            print(f"t {t[k]:.0f}: farm nodes {f.sum()}, pop-weighted phi "
                  f"{(phi[k, f] * w).sum() / w.sum():.3f}, max phi {phi[k, f].max():.2f}, "
                  f"P/Kf median {np.median(pop[k, f] / kf[k, f]):.3f}")  # fmt: skip
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")


SNAP_YEARS = (-6700.0, -6200.0, -5700.0, -5200.0, -4700.0, -4200.0)
PHI_EDGES = (0.0, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 3.0, 5.0, 1e9)


def window_metrics(name: str) -> dict[str, Any]:
    """The pre-registered metrics of one ``trace`` window (``docs/p7-surv.md`` §8)."""
    from eranshahr.data import DataPaths
    from eranshahr.systems.demography import DemographyParams, vital_rates

    run = DataPaths.default().cache_dir("runs", name)
    meta = json.loads((run / "meta.json").read_text())
    params = DemographyParams(**meta.get("vital", {}))
    z = np.load(run / "trace.npz")
    t, pop = z["t"], z["population"]
    phi, kf = z["food_ratio"].astype(np.float64), z["food_capacity"].astype(np.float64)
    known, farm = z["known"], z["crop_share"][:-1] > 0.05
    dt = float(t[1] - t[0])
    b, d = vital_rates(phi, params)
    rv = 0.5 * ((b - d)[:-1] + (b - d)[1:])
    p0, p1, ph = pop[:-1], pop[1:], phi[:-1]
    ok = (p0 > 1000.0) & (p1 > 0)
    g = np.log(np.where(ok, p1, 1.0) / np.where(ok, p0, 1.0)) / dt
    gain = (p1 - p0).sum()
    m1 = []
    for lo, hi in itertools.pairwise(PHI_EDGES):
        m = ok & (ph >= lo) & (ph < hi)
        mf = m & farm
        m1.append({
            "lo": lo, "hi": hi, "n": int(m.sum()), "n_farm": int(mf.sum()),
            "r_obs_farm_median": float(np.median(g[mf])) if mf.any() else None,
            "r_obs_median": float(np.median(g[m])) if m.any() else None,
            "r_vital_median": float(np.median(rv[m])) if m.any() else None,
            "gain_share": float((p1 - p0)[(ph >= lo) & (ph < hi)].sum() / gain),
        })  # fmt: skip
    reg = _table(run / "run" / "p7_regions.parquet")
    rt = reg.pop("t")
    m2: dict[str, Any] = {}
    for r, v in reg.items():
        v = np.asarray(v, dtype=np.float64)
        okr = (v[:-50] > 1e4) & (v[50:] > 0)
        r50 = np.full(len(v) - 50, np.nan)
        r50[okr] = np.log(v[50:][okr] / v[:-50][okr]) / 50.0
        m2[r] = float(np.nanmax(r50)) if np.isfinite(r50).any() else None
    m2_max = max(v for v in m2.values() if v is not None)
    first = np.where(known.any(axis=0), known.argmax(axis=0), -1)
    sat = pop / np.maximum(kf, 1e-9) >= 0.9
    delays, learned = [], 0
    for i in np.flatnonzero(first > 0):
        k0 = first[i]
        if pop[k0, i] < 1000.0:
            continue
        learned += 1
        after = np.flatnonzero(sat[k0 + 1 :, i])
        if after.size:
            delays.append(float(t[k0 + 1 + after[0]] - t[k0]))
    q = (0.1, 0.5, 0.9)
    m3 = {
        "learned": learned,
        "reached": len(delays),
        "delay_q": [float(x) for x in np.quantile(delays, q)] if delays else None,
    }
    dem = _table(run / "run" / "demography.parquet")
    dtt, dp = dem["t"], dem["population"]
    prev = np.concatenate([[dp[0]], dp[:-1]])
    deaths = dem["births"] - dem["growth"] + dem["famine_deaths"] + dem["war_deaths"]
    deaths = deaths + dem["epidemic_deaths"]
    m4 = []
    for y in range(int(dtt[0]), int(dtt[-1]) + 1, 500):
        sl = (dtt >= y) & (dtt < y + 500)
        m4.append({
            "from": y,
            "cbr": float((dem["births"][sl] / prev[sl]).mean()),
            "cdr": float((deaths[sl] / prev[sl]).mean()),
            "famine": float((dem["famine_deaths"][sl] / prev[sl]).mean()),
        })  # fmt: skip
    m5: dict[str, Any] = {}
    for yr in SNAP_YEARS:
        k = int(np.argmin(np.abs(rt - yr)))
        row: dict[str, float] = {r: float(np.asarray(v)[k]) for r, v in reg.items()}
        row["world"] = float(pop[int(np.argmin(np.abs(t - yr)))].sum())
        m5[f"{yr:g}"] = row
    return {"run": name, "vital": meta.get("vital", {}), "m1": m1, "m2": m2, "m2_max": m2_max,
            "m3": m3, "m4": m4, "m5": m5}  # fmt: skip


def cmd_compare(args: argparse.Namespace) -> None:
    res = [window_metrics(n) for n in args.runs]
    for r in res:
        print(f"== {r['run']} {r['vital']}")
        print("  M1 phi-class: " + "; ".join(
            f"[{b['lo']:g},{b['hi']:g}) n{b['n']} "
            f"farm {(b['r_obs_farm_median'] or 0) * 100:.2f} obs "
            f"{(b['r_obs_median'] or 0) * 100:.2f} vit {(b['r_vital_median'] or 0) * 100:.2f} "
            f"gain {b['gain_share']:.2f}" for b in r["m1"]))  # fmt: skip
        top = sorted(((v, k) for k, v in r["m2"].items() if v is not None), reverse=True)[:4]
        print(f"  M2 max regional r50 {r['m2_max'] * 100:.2f} %/yr; top "
              + ", ".join(f"{k} {v * 100:.2f}" for v, k in top))  # fmt: skip
        print(f"  M3 {r['m3']}")
        print("  M4 " + "; ".join(f"{x['from']}: {x['cbr'] * 1e3:.1f}/{x['cdr'] * 1e3:.1f}"
                                  f" fam {x['famine'] * 1e3:.3f}" for x in r["m4"]))  # fmt: skip
        print("  M5 world " + ", ".join(f"{y} {v['world'] / 1e6:.0f}M" for y, v in r["m5"].items()))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rates")
    m = sub.add_parser("measure")
    m.add_argument("runs", nargs="+")
    m.add_argument("--json", default=None)
    t = sub.add_parser("trace")
    t.add_argument("out")
    t.add_argument("--t0", type=float, default=-7200.0)
    t.add_argument("--t1", type=float, default=-5700.0)
    t.add_argument("--every", type=float, default=25.0)
    t.add_argument("--eta-b", type=float, default=None, help="fertility_elasticity")
    t.add_argument("--eta-d", type=float, default=None, help="mortality_elasticity")
    t.add_argument("--d-min", type=float, default=None, help="mortality_floor (per year)")
    lk = sub.add_parser("lotka")
    lk.add_argument("--siler", nargs=5, type=float, required=True,
                    metavar=("a1", "b1", "a2", "a3", "b3"))  # fmt: skip
    lk.add_argument("--tfr", nargs="+", type=float, default=[4.0, 5.0, 6.0, 7.0])
    lk.add_argument("--shape", nargs="+", type=float, required=True,
                    help="relative fertility by 5-year age group from --start")  # fmt: skip
    lk.add_argument("--start", type=float, default=15.0)
    lk.add_argument("--girls", type=float, default=0.488, help="share of births that are girls")
    an = sub.add_parser("analyse")
    an.add_argument("run")
    an.add_argument("--min-pop", type=float, default=1000.0)
    an.add_argument("--json", default=None)
    cp = sub.add_parser("compare")
    cp.add_argument("runs", nargs="+")
    cp.add_argument("--json", default=None)
    args = ap.parse_args()
    cmds = {"rates": cmd_rates, "measure": cmd_measure, "trace": cmd_trace, "lotka": cmd_lotka,
            "analyse": cmd_analyse, "compare": cmd_compare}  # fmt: skip
    cmds[args.cmd](args)


if __name__ == "__main__":
    main()
