"""p7-scale step 3 (``docs/p7-scale.md`` §7, §10): the low-input cap of
``docs/p7-returns-design.md`` §3.2 (``ProductionParams.labour_cap``) on the area rule S2 (the
representative scaled to the node, the seed field per settlement). Diagnostics: no new
behaviour in ``src/`` outside the options named in the document (off by default), nothing tuned.

    uv run python scripts/p7_scale_cap.py fixed <out> [--t1 -6900] [--limit N]
    uv run python scripts/p7_scale_cap.py window <out> --variant <p7_burn variant>
    uv run python scripts/p7_scale_cap.py check <fixed run>
    uv run python scripts/p7_scale_cap.py analyze <out.json> <fixed run> <window run> [...]

**fixed**: the R2 window (as ``p7scale-diag``) with the read-only hooks of ``p7_scale.py``; the
fixed judgements are judged again under :data:`CONFIGS` (S2 with no cap, the empty cap, and
each case x ratio). Writes ``scale_diag.json``. **window**: a window of a ``-s2`` variant of
``p7_burn.py`` with a read-only recorder (:data:`RECORD_YEARS`: the Near-East nodes' livelihoods,
``K_f``, ``K*`` and population; world totals). Writes ``cap_window.json``. **analyze**:
``docs/p7-scale.md`` §7.3.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import p7_scale as sc  # noqa: E402

PREREG: dict[str, tuple[str, str, float, float]] = {}
"""No global run (``docs/p7-scale.md`` §4)."""


def run_metrics(run: Path, g: dict[str, Any] | None = None) -> dict[str, Any]:
    return {}


CAP_ROWS: dict[str, tuple[str, ...]] = {
    "herd": ("pastoral", "transhumant"),
    "hunt": ("hunter",),
    "both": ("pastoral", "transhumant", "hunter"),
}
"""§7.3: the capped livelihoods of each case (as ``p7_burn.CAP_ROWS``)."""
RATIOS: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0)
"""§7.2: ``b/q`` (【仮置】, sensitivity only; ``inf``: the configuration without a cap)."""
WATCH = ("pastoral", "transhumant", "hunter")


def _cap(case: str, r: float) -> tuple[tuple[str, float], ...]:
    return tuple((row, float(r)) for row in CAP_ROWS[case])


CONFIGS: dict[str, sc.Config] = {
    "S2": sc.Config(True, "settlements"),
    "S2c0": sc.Config(True, "settlements", cap=()),
    **{f"{case}{int(r)}": sc.Config(True, "settlements", cap=_cap(case, r))
       for case in CAP_ROWS for r in RATIOS},
}  # fmt: skip
"""``S2``: the area rule fixed after step 2, no cap; ``S2c0``: the empty cap (the capacity
and allocation methods of the cap, nothing capped); ``<case><b/q>``: the cap."""
RECORD_YEARS = (-7200.0, -7150.0, -7100.0, -7049.0, -7048.0, -7000.0, -6950.0, -6901.0)
"""The window recorder's years (the Near-East judgement year -7049 and the next)."""


# -- fixed judgements --------------------------------------------------------------------------


def cmd_fixed(args: argparse.Namespace) -> None:
    import dataclasses

    import p7_burn
    import p7_trig
    from eranshahr.data import DataPaths

    out = DataPaths.default().cache_dir("runs", args.out)
    fixed = sc.fixed_sets(p7_trig.run_dir(sc.FIXED_FROM))
    cfgs = {k: dataclasses.asdict(v) for k, v in CONFIGS.items()}
    rec: dict[str, Any] = {"variant": sc.VARIANT, "fixed_from": sc.FIXED_FROM,
                           "limit": args.limit, "configs": cfgs}  # fmt: skip
    remove = sc.install(rec, fixed, args.limit, CONFIGS, s1_checks=False)
    ns = argparse.Namespace(out=args.out, variant=sc.VARIANT, seed=0, t0=args.t0, t1=args.t1,
                            snap_at=None)  # fmt: skip
    try:
        p7_burn.cmd_window(ns)
    finally:
        remove()
    (out / "scale_diag.json").write_text(json.dumps(rec, default=float) + "\n")


# -- the window recorder -----------------------------------------------------------------------


def ne_nodes() -> np.ndarray:
    """The Near-East node set of ``p7_budget`` (winter cereals known by -6900 in
    ``p7rep-diag-rep``)."""
    import p7_budget
    import p7_trig

    out: np.ndarray = p7_budget.diag_nodes(p7_trig.run_dir(sc.FIXED_FROM))["ne"]
    return out


def install_recorder(rec: dict[str, Any], nodes: np.ndarray) -> Callable[[], None]:
    """A read-only hook on ``ProductionSystem.run`` (the outer run only): at
    :data:`RECORD_YEARS` the livelihoods, wage, ``K_f``, ``K*`` and population of ``nodes`` and
    the world's totals."""
    from eranshahr.systems.common import (
        CARRYING_CAPACITY,
        FOOD_CAPACITY,
        LIVELIHOODS,
        POPULATION,
    )
    from eranshahr.systems.production import ProductionSystem, labour_weights, low_cap

    orig = ProductionSystem.run
    depth = [0]
    years = {round(t, 6) for t in RECORD_YEARS}
    rec.setdefault("frames", [])
    rec["nodes"] = nodes.tolist()

    def val(x: Any) -> np.ndarray:
        return np.asarray(getattr(x, "value", x), dtype=np.float64)

    def run(self: Any, ctx: Any) -> Any:
        if depth[0]:
            return orig(self, ctx)
        depth[0] += 1
        try:
            out = orig(self, ctx)
        finally:
            depth[0] -= 1
        live = getattr(out[LIVELIHOODS], "value", out[LIVELIHOODS])
        lab = np.asarray(live.labour)
        crop = np.array([lv.labour_days is not None for lv in self.table])
        herd = np.array([lv.name in ("pastoral", "transhumant") for lv in self.table])
        ne_lab = lab[:, nodes]
        rec.setdefault("series", []).append({
            "t": float(ctx.t),
            "ne_crop_nodes": int((ne_lab[crop].sum(axis=0) > 0).sum()),
            "ne_herd_nodes": int((ne_lab[herd].sum(axis=0) > 0).sum()),
            "ne_crop_labour": float(ne_lab[crop].sum()),
            "ne_herd_labour": float(ne_lab[herd].sum()),
            "world_crop_labour": float(lab[crop].sum()),
        })  # fmt: skip
        if round(float(ctx.t), 6) not in years:
            return out
        lam, ref = np.asarray(live.potential), np.asarray(live.reference)
        y = np.asarray(live.output)
        ratio = self.labour_cap
        low = None if ratio is None else low_cap(lam, ref, ratio)
        w = labour_weights(lam, ref, live.alpha, lab, low)
        bind = np.zeros(lab.shape, dtype=bool)
        if low is not None:
            from eranshahr.systems.production import output

            bind = (lab > 0) & (y < output(lam, ref, live.alpha, lab) * (1.0 - 1e-12))
        pop = val(ctx.state[POPULATION])
        k_f = val(out[FOOD_CAPACITY])
        k_s = val(out[CARRYING_CAPACITY]) if CARRYING_CAPACITY in out else None
        nd = nodes
        fr: dict[str, Any] = {"t": float(ctx.t)}
        for k, a in (("potential", lam), ("reference", ref), ("labour", lab), ("output", y),
                     ("weight", w)):  # fmt: skip
            fr[k] = a[:, nd].tolist()
            fr[f"world_{k}"] = a.sum(axis=1).tolist()
        fr["binding"] = bind[:, nd].astype(int).tolist()
        fr["world_binding_labour"] = np.where(bind, lab, 0.0).sum(axis=1).tolist()
        fr["world_binding_nodes"] = bind.sum(axis=1).tolist()
        fr["wage"] = np.asarray(live.wage, dtype=np.float64)[nd].tolist()
        fr["population"] = pop[nd].tolist()
        fr["food_capacity"] = k_f[nd].tolist()
        fr["carrying_capacity"] = None if k_s is None else k_s[nd].tolist()
        fr["world_population"] = float(pop.sum())
        fr["world_food_capacity"] = float(k_f.sum())
        fr["world_food_capacity_max"] = float(k_f.max())  # K3: the grid's top is 1e12
        fr["world_carrying_capacity_max"] = None if k_s is None else float(k_s.max())
        fr["world_carrying_capacity"] = None if k_s is None else float(k_s.sum())
        if rec["frames"] and abs(rec["frames"][-1]["t"] - fr["t"]) < 1e-9:
            rec["frames"].pop()
        rec["frames"].append(fr)
        return out

    ProductionSystem.run = run  # type: ignore[method-assign]

    def remove() -> None:
        ProductionSystem.run = orig  # type: ignore[method-assign]

    return remove


def cmd_window(args: argparse.Namespace) -> None:
    import p7_burn
    import p7_ret
    from eranshahr.data import DataPaths

    if "-s2" not in args.variant:
        raise ValueError(f"not a p7-scale variant: {args.variant}")
    out = DataPaths.default().cache_dir("runs", args.out)
    rec: dict[str, Any] = {"variant": args.variant, "names": list(p7_ret.NAMES),
                           "spec": p7_burn.VARIANTS[args.variant]}  # fmt: skip
    remove = install_recorder(rec, ne_nodes())
    ns = argparse.Namespace(out=args.out, variant=args.variant, seed=0, t0=args.t0, t1=args.t1,
                            snap_at=None)  # fmt: skip
    try:
        p7_burn.cmd_window(ns)
    finally:
        remove()
    (out / "cap_window.json").write_text(json.dumps(rec, default=float) + "\n")


# -- check and analysis ------------------------------------------------------------------------


def cmd_check(args: argparse.Namespace) -> None:
    import p7_trig

    rec = sc.load(p7_trig.run_dir(args.run))
    bad = 0
    for x in rec["judged"]:
        for c in CONFIGS:
            cfg = x["configs"].get(c)
            if cfg is None or not np.isfinite(cfg["paths"]["out"]["y"]).all():
                bad += 1
                continue
            y0 = cfg["paths"]["out"]["year0"]
            for k in ("labour", "output", "potential", "reference"):
                if not np.isfinite(y0[k]).all():
                    bad += 1
    print(f"judged {len(rec['judged'])}, frames {len(rec['frames'])}, problems {bad}")


def _ratio_of(cfg_name: str) -> dict[str, float]:
    c = CONFIGS[cfg_name].cap
    return {} if not c else dict(c)


def site_values(
    y0: Mapping[str, Any], names: Sequence[str], alpha: np.ndarray, ratio: Mapping[str, float]
) -> dict[str, Any]:
    """One node's (or settlement's) year: per watched livelihood ``r``, whether the cap binds,
    ``Y/Λ``, ``W`` and ``σ = W / ΣW`` with the cap ``ratio`` (``b = (b/q) Λ/H°``), and
    ``w̄ = ΣW / N_f``."""
    from eranshahr.systems import returns as rt

    lam = np.asarray(y0["potential"], dtype=np.float64)
    ref = np.asarray(y0["reference"], dtype=np.float64)
    lab = np.asarray(y0["labour"], dtype=np.float64)
    b = np.array([ratio.get(nm, np.inf) for nm in names]) * np.where(
        (lam > 0) & (ref > 0), lam / np.where(ref > 0, ref, 1.0), np.nan
    )
    b = np.where(np.isfinite(b), b, np.inf)
    y = rt.capped_output(lam, ref, alpha, lab, b)
    w = rt.labour_weight(lam, ref, alpha, lab, b)
    tot_w, farm = float(np.sum(w)), float(lab.sum())
    out: dict[str, Any] = {"wbar": tot_w / farm if farm > 0 else None}
    for nm in WATCH:
        k = names.index(nm)
        if not (lam[k] > 0 and ref[k] > 0):
            out[nm] = None
            continue
        r = lab[k] / ref[k]
        free = lam[k] * r ** (1.0 - alpha[k]) if r > 0 else 0.0
        out[nm] = {"r": r, "binding": bool(lab[k] > 0 and b[k] * lab[k] < free),
                   "y_over_lam": float(y[k] / lam[k]), "W": float(w[k]),
                   "sigma": float(w[k] / tot_w) if tot_w > 0 else None}  # fmt: skip
    return out


def _med(v: Sequence[float | None]) -> float | None:
    a = [float(x) for x in v if x is not None and np.isfinite(x)]
    return float(np.median(a)) if a else None


def analyze_fixed(rec: dict[str, Any]) -> dict[str, Any]:
    import p7_ret

    names = list(p7_ret.NAMES)
    alpha = sc._alpha()
    rows = rec["judged"]
    by_t = {round(f["t"], 6): f for f in rec["frames"]}
    nodes = rec["nodes"]
    res: dict[str, Any] = {}
    for s in sc.SETS:
        rs = [x for x in rows if x["set"] == s]
        part: dict[str, Any] = {}
        for c in CONFIGS:
            entered = [x["node"] for x in rs if x["configs"][c]["decision"]["crop"] is not None]
            rep_v = [site_values(x["configs"][c]["paths"]["out"]["year0"], names, alpha,
                                 _ratio_of(c)) for x in rs]  # fmt: skip
            node_v = []
            for x in rs:
                f = by_t.get(round(x["t"], 6))
                j = nodes.index(int(x["node"]))
                if f is None:
                    continue
                y0 = {k: [row[j] for row in f[k]] for k in ("potential", "reference", "labour")}
                node_v.append(site_values(y0, names, alpha, _ratio_of(c)))
            best = []
            for x in rs:
                g = x["configs"][c]["decision"]["G"]
                vals = [v["1.0"] for per in g.values() for v in per.values()]
                best.append(max(vals) if vals else None)
            part[c] = {
                "n": len(rs), "entered": len(entered),
                "entered_nodes": sorted(entered) if s == "ne" else None,
                "G_best_q10_50_90": (np.percentile([b for b in best if b is not None],
                                                   [10, 50, 90]).tolist()
                                     if any(b is not None for b in best) else None),
                "wbar_rep_median": _med([v["wbar"] for v in rep_v]),
                "wbar_node_median": _med([v["wbar"] for v in node_v]),
                **{f"{nm}_{who}": _summ([v[nm] for v in vs])
                   for nm in WATCH for who, vs in (("rep", rep_v), ("node", node_v))},
            }  # fmt: skip

        # the no-cap identity: S2 here against S2 of p7scale-diag (same window, same state)
        def crop_of(x: Mapping[str, Any], c: str) -> Any:
            return x["configs"][c]["decision"]["crop"]

        part["changed_vs_S2"] = {
            c: sorted(int(x["node"]) for x in rs if crop_of(x, c) != crop_of(x, "S2"))
            for c in CONFIGS if c != "S2"
        }  # fmt: skip
        res[s] = part
    return res


def _summ(v: Sequence[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    have = [x for x in v if x is not None]
    if not have:
        return None
    return {"n": len(have), "r_median": _med([x["r"] for x in have]),
            "binding_share": float(np.mean([x["binding"] for x in have])),
            "y_over_lam_median": _med([x["y_over_lam"] for x in have]),
            "sigma_median": _med([x["sigma"] for x in have])}  # fmt: skip


def analyze_window(run: Path) -> dict[str, Any]:
    """One window: NE and world per recorded year (``§7.3``), the NE entries of the entry log
    and the end population."""
    rec = json.loads((run / "cap_window.json").read_text())
    names = rec["names"]
    ne = set(rec["nodes"])
    out: dict[str, Any] = {"variant": rec["variant"], "years": {}}
    for f in rec["frames"]:
        lam, lab = np.asarray(f["potential"]), np.asarray(f["labour"])
        y, w = np.asarray(f["output"]), np.asarray(f["weight"])
        bind = np.asarray(f["binding"], dtype=bool)
        farm = lab.sum(axis=0)
        tot_w = w.sum(axis=0)
        yr: dict[str, Any] = {
            "ne_population": float(np.sum(f["population"])),
            "ne_food_capacity": float(np.sum(f["food_capacity"])),
            "ne_carrying_capacity": (None if f["carrying_capacity"] is None
                                     else float(np.sum(f["carrying_capacity"]))),
            "ne_wbar_median": _med([float(x) for x in np.asarray(f["wage"])[farm > 0]]),
            "world_population": f["world_population"],
            "world_food_capacity": f["world_food_capacity"],
            "world_carrying_capacity": f["world_carrying_capacity"],
            "world_food_capacity_max": f.get("world_food_capacity_max"),
            "world_carrying_capacity_max": f.get("world_carrying_capacity_max"),
        }  # fmt: skip
        for nm in WATCH:
            k = names.index(nm)
            has = (lam[k] > 0) & (np.asarray(f["reference"])[k] > 0)
            worked = has & (lab[k] > 0)
            ref_k = np.asarray(f["reference"])[k]
            r = np.where(worked, lab[k] / np.where(ref_k > 0, ref_k, 1.0), np.nan)
            sig = np.where(tot_w > 0, w[k] / np.where(tot_w > 0, tot_w, 1.0), np.nan)
            wl = float(np.asarray(f["world_labour"])[k])
            yr[nm] = {
                "ne_nodes": int(has.sum()), "ne_worked": int(worked.sum()),
                "ne_r_median": _med(r[worked].tolist()),
                "ne_binding_nodes": int(bind[k].sum()),
                "ne_binding_labour_share": (float(lab[k][bind[k]].sum() / lab[k].sum())
                                            if lab[k].sum() > 0 else None),
                "ne_y_over_lam": float(y[k].sum() / lam[k].sum()) if lam[k].sum() > 0 else None,
                "ne_sigma_median": _med(sig[worked].tolist()),
                "world_y_over_lam": (float(np.asarray(f["world_output"])[k]
                                           / np.asarray(f["world_potential"])[k])
                                     if np.asarray(f["world_potential"])[k] > 0 else None),
                "world_binding_nodes": int(np.asarray(f["world_binding_nodes"])[k]),
                "world_binding_labour_share": (float(np.asarray(f["world_binding_labour"])[k] / wl)
                                               if wl > 0 else None),
            }  # fmt: skip
        out["years"][f"{f['t']:.0f}"] = yr
    log = json.loads((run / "entry_log.json").read_text())
    out["world_entries"] = int(sum(int(e.get("entered", 0)) for e in log))
    ser = rec["series"]
    first = next((x["t"] for x in ser if x["ne_crop_nodes"] > 0), None)
    out["ne_first_crop_year"] = first
    out["ne_crop_nodes_end"] = ser[-1]["ne_crop_nodes"]
    out["ne_crop_nodes_max"] = max(x["ne_crop_nodes"] for x in ser)
    out["ne_herd_nodes_end"] = ser[-1]["ne_herd_nodes"]
    out["ne_crop_labour_end"] = ser[-1]["ne_crop_labour"]
    out["world_crop_labour_end"] = ser[-1]["world_crop_labour"]
    del ne
    z = np.load(run / "trace.npz")
    out["world_population_end"] = float(np.asarray(z["population"])[-1].sum())
    return out


def cmd_analyze(args: argparse.Namespace) -> None:
    import p7_trig

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    res: dict[str, Any] = {"fixed": analyze_fixed(sc.load(p7_trig.run_dir(args.fixed)))}
    res["windows"] = {w: analyze_window(p7_trig.run_dir(w)) for w in args.windows}
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fixed")
    f.add_argument("out")
    f.add_argument("--t0", type=float, default=-7200.0)
    f.add_argument("--t1", type=float, default=-6900.0)
    f.add_argument("--limit", type=int, default=None)
    w = sub.add_parser("window")
    w.add_argument("out")
    w.add_argument("--variant", required=True)
    w.add_argument("--t0", type=float, default=-7200.0)
    w.add_argument("--t1", type=float, default=-6900.0)
    c = sub.add_parser("check")
    c.add_argument("run")
    a = sub.add_parser("analyze")
    a.add_argument("out")
    a.add_argument("fixed")
    a.add_argument("windows", nargs="*")
    args = ap.parse_args()
    {"fixed": cmd_fixed, "window": cmd_window, "check": cmd_check, "analyze": cmd_analyze}[
        args.cmd
    ](args)


if __name__ == "__main__":
    main()
