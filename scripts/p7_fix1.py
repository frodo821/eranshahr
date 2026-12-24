"""P7 fix1 (docs/p7-fix1.md): the new main setting ``acct-h``'s pre-registered bands and judge,
and the Near-East check of the swidA correction (docs/p7-swidA.md §10.2 1). Diagnostics,
nothing tuned.

    uv run python scripts/p7_fix1.py metrics <out.json> <run> [...]   # p7_swida's metrics
    uv run python scripts/p7_fix1.py judge <metrics.json> <out.json>
    uv run python scripts/p7_fix1.py ne-probe <new run name> --variant acct [--t0 --t1]
    uv run python scripts/p7_fix1.py ne-report <out.json> <probe run> [...]

**ne-probe** runs a local P7 window (``p7_burn`` variant; ``swS-nopioneer`` is swS with
``pioneer`` off) and records, every year, at :data:`NE_NODES`, the livelihoods' net potential
``Λ``, reference labour ``H°``, labour ``H``, output ``Y``, the wage ``w̄``, the labour shares
at the end of the year and (split variants) the settlements' workers and ``a``.
**ne-report** reduces it to the numbers of docs/p7-fix1.md §5.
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

# -- the pre-registration (docs/p7-fix1.md §4, set before the Modal run) --------------------

ACCT_WORLD = 171_581_911.5
"""World population at -200 of ``p7swida-modal-acct`` (``p7swida-modal-logs/metrics-all.json``)."""
SWH_WORLD = 172_280_145.1
"""The same of ``p7swida-modal-swH`` (the same options as ``acct-h``)."""
ACCT_TSA = 35_978_772.1
ACCT_EUROPE_2200 = 8_962_029.2

PREREG: dict[str, tuple[str, str, float, float]] = {
    "F1": ("modal-acct-h", "swida/-200/world_pop", 0.98 * ACCT_WORLD, 1.02 * ACCT_WORLD),
    "F2": ("modal-acct-h", "swida/-200/world_pop", (1 - 1e-4) * SWH_WORLD,
           (1 + 1e-4) * SWH_WORLD),
    "F3": ("modal-acct-h", "swida/-200/regions/trop_s_america", ACCT_TSA, 1.05 * ACCT_TSA),
    "F4": ("modal-acct-h", "near_east/takeoff", -6775.0, -6675.0),
    "F5": ("modal-acct-h", "swida/-2200/regions/europe", 0.98 * ACCT_EUROPE_2200,
           1.02 * ACCT_EUROPE_2200),
}  # fmt: skip
"""docs/p7-fix1.md §4: name -> (run suffix, metric path of :func:`run_metrics`, low, high)."""
PRECHECK_NONE_OK: tuple[str, ...] = ()
"""F4's take-off must happen (``None`` is not a value here)."""


def run_metrics(run: Path, g: dict[str, Any] | None = None) -> dict[str, Any]:
    """p7_swida's record of one run (the paths of :data:`PREREG`)."""
    import p7_swida

    out: dict[str, Any] = p7_swida.run_metrics(run, g)
    return out


def cmd_metrics(args: argparse.Namespace) -> None:
    import p7_swida
    from eranshahr.data import DataPaths

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    root = DataPaths.default().cache_dir("runs")
    g = p7_swida._geo()
    res = {(root / r).name: run_metrics(root / r, g) for r in args.runs}
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


def cmd_judge(args: argparse.Namespace) -> None:
    from prereg_check import get_path

    res = json.loads(Path(args.metrics).read_text())
    out: dict[str, Any] = {}
    for name, (run, path, lo, hi) in PREREG.items():
        key = next((r for r in res if r.endswith(run)), None)
        v = None if key is None else get_path(res[key], path)
        ok = None if v is None else bool(lo <= float(v) <= hi)
        out[name] = {"run": run, "path": path, "band": [lo, hi], "value": v, "pass": ok}
    p = Path(args.out)
    if p.exists():
        raise FileExistsError(p)
    p.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(f"{k:4s} {v['value']!s:>22s} [{v['band'][0]:.6g}, {v['band'][1]:.6g}] {v['pass']}")


# -- the Near-East check (docs/p7-fix1.md §5) ----------------------------------------------

NE_NODES = (19477, 19633, 19441, 19557, 19870)
"""The five nodes of the Near-East box (``p7_swida.NEAR_EAST``) with the largest crop labour
share at -7,000 in ``p7swida-smoke200-acct`` (0.012-0.030; docs/p7-swidA.md §8)."""


def _variant(name: str) -> str:
    import p7_burn

    if name == "swS-nopioneer" and name not in p7_burn.VARIANTS:
        p7_burn.VARIANTS[name] = {**p7_burn.VARIANTS["swS"], "pioneer": False}
    return name


def cmd_ne_probe(args: argparse.Namespace) -> None:
    import p7_burn
    from eranshahr.data import DataPaths
    from eranshahr.systems import ProductionSystem
    from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS, POPULATION
    from eranshahr.systems.production import SUMMER_SHARES
    from p7_forage import load_inputs
    from scenarios.p7 import simulate, with_gentle_slopes

    paths = DataPaths.default()
    out = paths.cache_dir("runs", args.out)
    if out.exists():
        raise SystemExit(f"{out} exists (new results go to a new directory)")
    v = _variant(args.variant)
    sc, changes = p7_burn.scenario(v)
    nodes = np.array(NE_NODES)
    a0 = time.perf_counter()
    inputs = with_gentle_slopes(load_inputs(paths), paths)
    sim = simulate(inputs, sc, seed=0, t0=args.t0, t1=args.t1)
    prod = next(s for s in sim.systems if isinstance(s, ProductionSystem))
    out.mkdir(parents=True)
    rec: dict[str, list[Any]] = {k: [] for k in (
        "t", "pop", "potential", "reference", "labour", "output", "wage", "shares_before",
        "shares_after", "summer_after", "settle_workers", "a_prev", "farm")}  # fmt: skip
    t = args.t0
    while not sim.finished:
        before = (np.asarray(sim.state[LABOUR_SHARES].value, dtype=np.float64)[nodes]
                  if LABOUR_SHARES in sim.state
                  else np.full((len(nodes), len(prod.names)), np.nan))  # fmt: skip
        sim.run(until=t + 1.0)
        lv = sim.state[LIVELIHOODS].value
        rec["t"].append(t)
        rec["pop"].append(np.asarray(sim.state[POPULATION].value, dtype=np.float64)[nodes])
        for k in ("potential", "reference", "labour", "output"):
            rec[k].append(np.asarray(getattr(lv, k), dtype=np.float64)[:, nodes])
        rec["wage"].append(np.asarray(lv.wage, dtype=np.float64)[nodes])
        rec["farm"].append(np.asarray(lv.labour, dtype=np.float64)[:, nodes].sum(axis=0))
        rec["shares_before"].append(before)
        rec["shares_after"].append(
            np.asarray(sim.state[LABOUR_SHARES].value, dtype=np.float64)[nodes]
        )
        rec["summer_after"].append(
            np.asarray(sim.state[SUMMER_SHARES].value, dtype=np.float64)[nodes]
            if SUMMER_SHARES in sim.state
            else np.zeros_like(rec["shares_after"][-1])
        )
        sw = getattr(prod, "_settle_workers", None)
        rec["settle_workers"].append(np.full(len(nodes), np.nan) if sw is None
                                     else np.asarray(sw, dtype=np.float64)[nodes])  # fmt: skip
        ap = getattr(prod, "_a_prev", None)
        rec["a_prev"].append(np.full(len(nodes), np.nan) if ap is None
                             else np.asarray(ap, dtype=np.float64)[nodes])  # fmt: skip
        t += 1.0
    from eranshahr.engine.system import param

    p = prod.params
    seasons = p.seasons or {}
    arrays: dict[str, Any] = {k: np.stack(x) for k, x in rec.items()}
    np.savez_compressed(
        out / "probe.npz",
        **arrays,
        nodes=nodes,
        names=np.array(prod.names),
        alpha=np.asarray(prod.alpha),
        rates=np.asarray(prod.rates),
        entry=float(param(p.entry_rate)),
        crops=np.array([lv.labour_days is not None for lv in prod.table]),
        season=np.array([seasons.get(n, "year") for n in prod.names]),
    )
    meta = {"variant": v, "t0": args.t0, "t1": args.t1, "seed": 0, "changes": changes,
            "wall_s": time.perf_counter() - a0}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(f"{out}: {meta['wall_s']:.0f} s")


def _rhs(s: np.ndarray, mp: np.ndarray, rates: np.ndarray, wbar: float) -> np.ndarray:
    """The replicator part of ``labour_transition`` (its docstring) for one node, Euler:
    ``ds_k = Σ_j ρ_jk (σ_k s_j - σ_j s_k)``, ``σ = s MP / w̄``, the flow at the rate of the
    livelihood it goes to (the higher MP)."""
    sig = s * mp / wbar
    out = np.zeros_like(s)
    for k in range(len(s)):
        for j in range(len(s)):
            if j == k:
                continue
            rho = rates[k] if mp[k] > mp[j] else rates[j]
            out[k] += rho * (sig[k] * s[j] - sig[j] * s[k])
    return out


def node_year(z: Any, i: int, j: int) -> dict[str, Any] | None:
    """The numbers of one node ``j`` in year ``i`` of a probe (None: no crop labour)."""
    crops = np.asarray(z["crops"], dtype=bool)
    season = np.asarray(z["season"]).astype(str)
    alpha = np.asarray(z["alpha"], dtype=np.float64)
    lam = z["potential"][i][:, j]
    ref = z["reference"][i][:, j]
    h = z["labour"][i][:, j]
    y = z["output"][i][:, j]
    farm = float(h.sum())
    seasonal = bool(((lam > 0) & (ref > 0) & (season == "summer")).any())
    if farm <= 0:
        return None
    hc = float(h[crops].sum())
    mp = np.where(h > 0, (1 - alpha) * y / np.where(h > 0, h, 1.0), 0.0)
    wbar = float(z["wage"][i][j])
    other = ~crops & (h > 0)
    w_other = float(((1 - alpha) * y)[other].sum() / h[other].sum()) if other.any() else np.nan
    mp_crop = float(((1 - alpha) * y)[crops].sum() / hc) if hc > 0 else np.nan
    ref_c = float(ref[crops].sum())
    base = float(z["settle_workers"][i][j])
    base = farm if not np.isfinite(base) else base  # acct: the settlements are N_f / m
    # MP of the crops at a full settlement: the same land worked by `base` crop persons
    full = []
    for k in np.flatnonzero(crops & (lam > 0) & (ref > 0) & (h > 0)):
        hk = base * h[k] / hc
        full.append(((1 - alpha[k]) * lam[k] / ref[k] * (ref[k] / hk) ** alpha[k], h[k]))
    mp_full = (sum(m * w for m, w in full) / sum(w for _, w in full)) if full else np.nan
    top = int(np.argmax(np.where(crops, h, -1.0)))
    a_top = float(alpha[top])
    s = h / farm
    s_next = z["shares_after"][i][j]
    rates = np.asarray(z["rates"], dtype=np.float64)
    entry = float(z["entry"])
    act = (lam > 0) & (ref > 0)
    m = np.where(act, ref, 0.0) / max(float(ref[act].sum()), 1e-300)
    ds = _rhs(s, mp, rates, wbar) + entry * (m - s)
    return {
        "seasonal": seasonal, "farm": farm, "crop_persons": hc, "crop_share": hc / farm,
        "crop_share_next": float(s_next[crops].sum()),
        "ref_per_crop_person": ref_c / hc if hc > 0 else None,
        "ref_per_settlement_worker": ref_c / base if base > 0 else None,
        "settlement_workers": base, "a_prev": float(z["a_prev"][i][j]),
        "mp_crop": mp_crop, "mp_crop_full": mp_full, "wbar": wbar, "w_other": w_other,
        "mp_crop_over_wbar": mp_crop / wbar if wbar > 0 else None,
        "mp_full_over_w_other": mp_full / w_other if w_other > 0 else None,
        # crop persons at which the crops' MP on this year's land equals the others' wage
        "h_star": hc * (mp_crop / w_other) ** (1 / a_top) if hc > 0 and w_other > 0 else None,
        "growth_observed": float(np.log(s_next[crops].sum() / (hc / farm))) if hc > 0 else None,
        "growth_replicator": float(ds[crops].sum() / (hc / farm)) if hc > 0 else None,
        "entry_part": float(entry * (m[crops].sum() - hc / farm) / (hc / farm)) if hc > 0
        else None,
        "top_crop": str(z["names"][top]),
        "mp_by_livelihood": {str(z["names"][k]): float(mp[k]) for k in np.flatnonzero(h > 0)},
        "share_by_livelihood": {str(z["names"][k]): float(s[k]) for k in np.flatnonzero(h > 0)},
    }  # fmt: skip


def snapshot_year(run: Path, t: float, variant: str) -> dict[str, Any]:
    """One production year of ``variant`` from ``run``'s saved state at ``t``
    (``p7_acct.one_year``'s set-up) with every livelihood's ``Λ``, ``H°``, ``H``, ``Y``, the
    wage and the farm persons per node."""
    import p7_acct
    import p7_burn
    from eranshahr.data.domestication import KNOWLEDGE_KEYS
    from eranshahr.engine import Simulation, System
    from eranshahr.sealevel.runtime import SeaLevelSystem
    from eranshahr.systems import ProductionSystem
    from eranshahr.systems.agriculture import KnownCrops
    from eranshahr.systems.common import KNOWN_CROPS, LABOUR_SHARES, LIVELIHOODS, POPULATION
    from scenarios.p7 import simulate

    k = f"{t:.1f}"
    snap = np.load(run / "run" / "snapshots.npz")
    kn = np.load(run / "known.npz")
    known = kn[f"known@{int(t)}"] > 0
    inputs = p7_acct._inputs()
    sc, _ = p7_burn.scenario(_variant(variant))
    sim0 = simulate(inputs, sc, seed=0, t0=t, t1=t + 1.0)
    init: dict[str, Any] = {
        POPULATION: np.asarray(snap[f"population@{k}"], dtype=np.float64),
        LABOUR_SHARES: np.asarray(snap[f"labour_shares@{k}"], dtype=np.float64),
    }
    for key in p7_acct.STATE_KEYS:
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

    prod = ProductionSystem(sc(inputs).system_params(None)["production"])
    sim = Simulation(sim0.world, [Knowledge(), SeaLevelSystem(sim0.p7_scenario.inputs.coast),
                                  prod], t0=t, t1=t + 1.0, seed=0, initial=init)  # fmt: skip
    sim.run()
    lv = sim.state[LIVELIHOODS].value
    sw = getattr(prod, "_settle_workers", None)
    return {
        "potential": np.asarray(lv.potential), "reference": np.asarray(lv.reference),
        "labour": np.asarray(lv.labour), "output": np.asarray(lv.output),
        "wage": np.asarray(lv.wage), "alpha": np.asarray(prod.alpha),
        "crops": np.array([x.labour_days is not None for x in prod.table]),
        "settle_workers": None if sw is None else np.asarray(sw),
        "population": init[POPULATION],
    }  # fmt: skip


def cmd_ne_snap(args: argparse.Namespace) -> None:
    """The Near-East box's crop nodes in one production year from a run's snapshot: the
    crops' MP at a full settlement against the others' wage, and the crop persons per
    settlement worker (docs/p7-fix1.md §5)."""
    import p7_swida
    from eranshahr.data import DataPaths

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    root = DataPaths.default().cache_dir("runs")
    run = root / args.run / "out" / "runs" / args.run
    run = run if run.exists() else root / args.run
    y = snapshot_year(run, args.t, args.variant)
    g = p7_swida._geo()
    box = p7_swida._box(g, p7_swida.NEAR_EAST)
    crops, a = y["crops"], y["alpha"]
    h = y["labour"]
    hc = h[crops].sum(axis=0)
    farm = h.sum(axis=0)
    nodes = np.flatnonzero(box & (hc > 0))
    rows = []
    for j in nodes:
        lam, ref, yy = y["potential"][:, j], y["reference"][:, j], y["output"][:, j]
        other = ~crops & (h[:, j] > 0)
        w_o = float(((1 - a) * yy)[other].sum() / h[other, j].sum()) if other.any() else np.nan
        base = farm[j] if y["settle_workers"] is None else float(y["settle_workers"][j])
        full, wts = 0.0, 0.0
        for k in np.flatnonzero(crops & (lam > 0) & (ref > 0) & (h[:, j] > 0)):
            hk = base * h[k, j] / hc[j]
            full += (1 - a[k]) * lam[k] / ref[k] * (ref[k] / hk) ** a[k] * h[k, j]
            wts += h[k, j]
        mp_c = float(((1 - a) * yy)[crops].sum() / hc[j])
        rows.append((hc[j], farm[j], float(ref[crops].sum()), base, mp_c,
                     full / wts if wts else np.nan, w_o))  # fmt: skip
    arr = np.array(rows, dtype=np.float64)
    w = arr[:, 0]

    def q(x: np.ndarray) -> list[float]:
        ok = np.isfinite(x)
        return [float(np.quantile(x[ok], p)) for p in (0.1, 0.5, 0.9)] if ok.any() else []

    res = {
        "run": str(run), "t": args.t, "variant": args.variant, "nodes": len(nodes),
        "crop_persons": float(w.sum()), "farm_persons": float(arr[:, 1].sum()),
        "crop_persons_per_farm_person": q(arr[:, 0] / arr[:, 1]),
        "ref_per_crop_person": q(arr[:, 2] / arr[:, 0]),
        "ref_per_settlement_worker": q(arr[:, 2] / arr[:, 3]),
        "mp_crop_over_w_other": q(arr[:, 4] / arr[:, 6]),
        "mp_full_over_w_other": q(arr[:, 5] / arr[:, 6]),
        "crop_persons_weighted_mp_full_over_w_other": float(
            np.nansum(w * arr[:, 5] / arr[:, 6]) / w.sum()),
        "crop_persons_where_mp_full_ge_w": float(w[arr[:, 5] >= arr[:, 6]].sum()),
    }  # fmt: skip
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def cmd_ne_report(args: argparse.Namespace) -> None:
    from eranshahr.data import DataPaths

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    root = DataPaths.default().cache_dir("runs")
    res: dict[str, Any] = {}
    for r in args.runs:
        z = np.load(root / r / "probe.npz")
        tt = np.asarray(z["t"], dtype=np.float64)
        rows: dict[str, Any] = {}
        for tsel in args.years:
            i = int(np.argmin(np.abs(tt - tsel)))
            rows[f"{tt[i]:g}"] = {str(int(n)): node_year(z, i, j) for j, n in
                                  enumerate(z["nodes"])}  # fmt: skip
        res[r] = rows
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("metrics")
    m.add_argument("out")
    m.add_argument("runs", nargs="+")
    j = sub.add_parser("judge")
    j.add_argument("metrics")
    j.add_argument("out")
    pr = sub.add_parser("ne-probe")
    pr.add_argument("out")
    pr.add_argument("--variant", required=True)
    pr.add_argument("--t0", type=float, default=-7200.0)
    pr.add_argument("--t1", type=float, default=-7000.0)
    rp = sub.add_parser("ne-report")
    rp.add_argument("out")
    rp.add_argument("runs", nargs="+")
    rp.add_argument("--years", type=float, nargs="+", default=[-7045.0, -7030.0, -7015.0, -7001.0])
    sn = sub.add_parser("ne-snap")
    sn.add_argument("out")
    sn.add_argument("run")
    sn.add_argument("--t", type=float, default=-6700.0)
    sn.add_argument("--variant", default="acct")
    args = ap.parse_args()
    {"metrics": cmd_metrics, "judge": cmd_judge, "ne-probe": cmd_ne_probe,
     "ne-report": cmd_ne_report, "ne-snap": cmd_ne_snap}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    main()
