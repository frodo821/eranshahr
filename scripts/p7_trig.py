"""p7-trig (``docs/p7-trig.md``): the slope layers on vs off (by region, against the bands)
and the cost of the entry's judgements with the knowledge trigger. Diagnostics: no new
pass/fail criterion, nothing tuned.

    uv run python scripts/p7_trig.py compare <out.json> <off run> <on run> [<on run> ...]
    uv run python scripts/p7_trig.py entry-cost <out.json> <entry run> [--ref <acct-h run>]

Runs are names under ``data/cache/runs`` (a Modal job's output inside its job dir is found).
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

SERIES_TIMES = (-6000.0, -4000.0, -2200.0, -200.0, 0.0)
"""The series years of the regional tables (``series.json`` every 100 years)."""
SNAP_TIMES = (-2200.0, -200.0)
"""The snapshot years of the crop persons by livelihood and region."""
SLOPE_CROPS = ("stream", "qanat", "paddy")
"""The livelihoods whose potential reads the slope layers."""
R2 = (1.0e8, 4.0e8)
"""P7-R2 (``docs/evaluation-criteria.md`` §9): world population at 0 CE (target; one seed is
exploration, not judged: recorded beside the band)."""
R4 = (0.6, 1.3)
"""P7-R4: the farming front in Europe, km/yr (Pinhasi, Fort & Ammerman 2005); here only a
diagnostic proxy: the winter cereals' knowledge arrival (:func:`front_speed`)."""
EARTH_KM = 6371.0


def run_dir(name: str) -> Path:
    from eranshahr.data import DataPaths

    root = DataPaths.default().cache_dir("runs")
    nested = root / name / "out" / "runs" / Path(name).name
    return nested if nested.is_dir() else root / name


def band_table() -> dict[str, tuple[str, float, float]]:
    """The existing bands whose metric an ``acct-h``-type run records: name -> (metric path,
    low, high), unchanged from ``p7_fix1.PREREG`` (F1-F5) and ``p7_swida.PREREG`` (the
    world, tropical South America, Europe, winter-crop and Near-East paths). They were set
    for other comparisons (``docs/p7-fix1.md`` §4, ``docs/p7-swidA.md`` §6): read as
    references, not as criteria of the slope layers."""
    import p7_fix1
    import p7_swida

    out = {k: (v[1], v[2], v[3]) for k, v in p7_fix1.PREREG.items()}
    for k, v in p7_swida.PREREG.items():
        if v[1].startswith(("swida/-200/world_pop", "swida/-200/regions", "swida/-2200",
                            "near_east")):  # fmt: skip
            out[k] = (v[1], v[2], v[3])
    return out


def get_path(d: Any, path: str) -> Any:
    for part in path.split("/"):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def series_tables(run: Path) -> dict[str, Any]:
    """World and regional population, crop persons and cropland at :data:`SERIES_TIMES`."""
    s = json.loads((run / "series.json").read_text())
    out: dict[str, Any] = {}
    for t in SERIES_TIMES:
        row = s.get(f"{t:g}")
        if row is None:
            continue
        out[f"{t:g}"] = {
            "population": row["population"],
            "farm_crop_persons": row["farm_crop_persons"],
            "cropland_km2": row["cropland_km2"],
            "by_crop_persons": row.get("by_crop_persons"),
            "regions": row["regions"],
        }
    return out


def crop_regions(run: Path, g: dict[str, Any]) -> dict[str, Any]:
    """Crop persons (labour share x 0.9 x population, as ``p7_win``) of every crop
    livelihood by model region at :data:`SNAP_TIMES`."""
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    crops = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    snap = np.load(run / "run" / "snapshots.npz")
    out: dict[str, Any] = {}
    for t in SNAP_TIMES:
        k = f"{t:.1f}"
        if f"labour_shares@{k}" not in snap:
            continue
        pop = np.asarray(snap[f"population@{k}"], dtype=np.float64)
        sh = np.asarray(snap[f"labour_shares@{k}"], dtype=np.float64)
        per = sh * (0.9 * pop)[:, None]
        row: dict[str, Any] = {}
        for r, nodes in g["regions"].items():
            row[r] = {names[i]: float(per[nodes, i].sum()) for i in crops}
        row["world"] = {names[i]: float(per[:, i].sum()) for i in crops}
        out[f"{t:g}"] = row
    return out


def front_speed(run: Path, g: dict[str, Any], key: str = "winter_cereals") -> dict[str, Any]:
    """The diagnostic of P7-R4: the OLS slope (km/yr) of the great-circle distance of the
    ``europe`` region's nodes that know ``key`` at the end from the nearest of the first
    nodes to know it, on their knowledge year (``final_knowledge.npz``)."""
    f = run / "final_knowledge.npz"
    if not f.exists():
        return {}
    z = np.load(f)
    keys = [str(k) for k in z["crop_keys"]]
    since = np.asarray(z["crop_since"], dtype=np.float64)[:, keys.index(key)]
    known = np.asarray(z["crop_known"], dtype=bool)[:, keys.index(key)] & np.isfinite(since)
    if not known.any():
        return {"nodes": 0}
    first = known & (since == since[known].min())
    lat, lon = np.radians(g["lat"]), np.radians(g["lon"])
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
    eu = np.zeros(g["n"], bool)
    eu[g["regions"]["europe"]] = True
    sel = eu & known
    if sel.sum() < 3:
        return {"nodes": int(sel.sum())}
    cosd = np.clip(xyz[sel] @ xyz[first].T, -1.0, 1.0).max(axis=1)
    dist = EARTH_KM * np.arccos(cosd)
    slope = float(np.polyfit(since[sel], dist, 1)[0])
    return {"nodes": int(sel.sum()), "first_year": float(since[known].min()),
            "km_per_yr": slope, "europe_first": float(since[sel].min()),
            "europe_median": float(np.median(since[sel]))}  # fmt: skip


def run_record(name: str, g: dict[str, Any]) -> dict[str, Any]:
    import p7_swida

    run = run_dir(name)
    return {
        "run": str(run),
        "metrics": p7_swida.run_metrics(run, g),
        "series": series_tables(run),
        "crops": crop_regions(run, g),
        "front": front_speed(run, g),
        "meta_changes": json.loads((run / "meta.json").read_text()).get("changes", {}),
    }


def rel(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b == 0:
        return None
    return a / b - 1.0


def cmd_compare(args: argparse.Namespace) -> None:
    import p7_swida

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    g = p7_swida._geo()
    recs = {r: run_record(r, g) for r in [args.off, *args.on]}
    bands = band_table()
    res: dict[str, Any] = {"runs": recs, "bands": {}, "R2": {}, "R4": {}, "diff": {}}
    for name, (path, lo, hi) in bands.items():
        row: dict[str, Any] = {"path": path, "band": [lo, hi]}
        for r, rec in recs.items():
            v = get_path(rec["metrics"], path)
            row[r] = {"value": v, "inside": None if v is None else bool(lo <= v <= hi)}
        res["bands"][name] = row
    for r, rec in recs.items():
        w0 = get_path(rec["series"], "0/population")
        res["R2"][r] = {"value": w0, "band": list(R2),
                        "inside": None if w0 is None else bool(R2[0] <= w0 <= R2[1])}  # fmt: skip
        res["R4"][r] = {**rec["front"], "band": list(R4)}
    off = recs[args.off]
    for r in args.on:
        on = recs[r]
        d: dict[str, Any] = {}
        for t, row in on["series"].items():
            o = off["series"].get(t)
            if o is None:
                continue
            d[t] = {
                "population": rel(row["population"], o["population"]),
                "farm_crop_persons": rel(row["farm_crop_persons"], o["farm_crop_persons"]),
                "regions_population": {
                    k: rel(v["population"], o["regions"][k]["population"])
                    for k, v in row["regions"].items()
                },
                "regions_crop_persons": {
                    k: rel(v["farm_crop_persons"], o["regions"][k]["farm_crop_persons"])
                    for k, v in row["regions"].items()
                },
            }
        res["diff"][r] = d
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    for name, row in res["bands"].items():
        vals = "  ".join(f"{row[r]['value']!s:>14.14s} {row[r]['inside']!s:5s}" for r in recs)
        print(f"{name:4s} {row['path']:38s} {row['band']}  {vals}")
    for r in recs:
        print(f"R2 {r}: {res['R2'][r]}")
        print(f"R4 {r}: {res['R4'][r]}")


# -- the entry's cost (docs/p7-trig.md §3) ---------------------------------------------------


def change_node_years(ref: Path) -> dict[str, Any]:
    """In a run without the entry (``ref``): the node-years in which a node's crop or tool
    knowledge first arrived (``final_knowledge.npz`` ``*_since``; later losses and
    re-learning are not in it), by 1,000-year block: the knowledge trigger's events if
    every such node were a candidate (an upper bound in that sense)."""
    z = np.load(ref / "final_knowledge.npz")
    meta = json.loads((ref / "meta.json").read_text())
    t0 = float(meta["t0"])
    cols = [np.asarray(z["crop_since"], dtype=np.float64)]
    if "tool_since" in z:
        cols.append(np.asarray(z["tool_since"], dtype=np.float64))
    pairs = set()
    crop_pairs = set()
    for j, a in enumerate(cols):
        node, key = np.nonzero(np.isfinite(a) & (a > t0))
        for n_, k_ in zip(node.tolist(), key.tolist(), strict=True):
            pairs.add((n_, float(a[n_, k_])))
            if j == 0:
                crop_pairs.add((n_, float(a[n_, k_])))
    years = np.array(sorted(y for _, y in pairs))
    blocks = {}
    for b in range(int(t0), 0, 1000):
        blocks[f"{b}"] = int(((years >= b) & (years < b + 1000)).sum())
    return {"node_years": len(pairs), "crop_node_years": len(crop_pairs), "blocks": blocks,
            "t0": t0}  # fmt: skip


def cmd_entry_cost(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    run = run_dir(args.run)
    log = json.loads((run / "entry_log.json").read_text())
    summ = json.loads((run / "summary.json").read_text())
    judged = np.array([x["judged"] for x in log], dtype=np.float64)
    cand = np.array([x["candidates"] for x in log], dtype=np.float64)
    secs = np.array([x["seconds"] for x in log], dtype=np.float64)
    land = np.array([x["land_recomputed"] for x in log], dtype=bool)
    years = len(log)
    per_node = float(secs[judged > 0].sum() / judged.sum()) if judged.sum() > 0 else None
    res: dict[str, Any] = {
        "run": str(run),
        "years": years,
        "t": [log[0]["t"], log[-1]["t"]],
        "judged_total": int(judged.sum()),
        "judged_years": int((judged > 0).sum()),
        "judged_max_year": {"t": log[int(judged.argmax())]["t"], "n": int(judged.max())},
        "entered_total": int(sum(x["entered"] for x in log)),
        "candidates_mean": float(cand.mean()),
        "candidates_last": int(cand[-1]),
        "candidate_node_years": int(cand.sum()),
        "land_recomputed_years": int(land.sum()),
        "seconds_judging": float(secs.sum()),
        "seconds_per_node": per_node,
        "seconds_total": summ.get("seconds_total"),
        "production_s": summ.get("timings_s", {}).get("production"),
        "land_trigger_estimate_s": None if per_node is None else float(cand.sum() * per_node),
    }
    if args.ref:
        ref = run_dir(args.ref)
        ev = change_node_years(ref)
        res["ref"] = {"run": str(ref), **ev}
        if per_node is not None:
            res["ref"]["full_run_judging_h_upper"] = ev["node_years"] * per_node / 3600.0
        rs = json.loads((ref / "summary.json").read_text())
        res["ref"]["seconds_total"] = rs.get("seconds_total")
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


BENCH_CELLS = (2, 8, 32, 128)
"""Mesh sizes (cells of a row of a rectangle mesh; ``p7_ret.world``'s is 2) of
:func:`cmd_batch_bench`."""


def cmd_batch_bench(args: argparse.Namespace) -> None:
    """The cost of one year of the representative settlement's production on a mesh of
    ``n`` identical settlements (the Near-East settlement of ``p7_ret``, crop enterprise 0):
    how the time per settlement-year falls with ``n``, i.e. what putting the judgements'
    settlements in one mesh could save. Only the time: whether such a mesh gives each
    settlement the same values as its own mesh (the runoff is routed over the mesh) is not
    checked."""
    import time

    import p7_ret as ret
    from eranshahr.engine import Simulation
    from eranshahr.layers import ConstantLayer, LayerSet
    from eranshahr.mesh.spec import rectangle_mesh
    from eranshahr.state.world import World
    from eranshahr.systems import ProductionSystem

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    ne = ret.ne_settlement(True)
    st2 = ne.virgin(ret.base_shares(ne, "rain", 0.0), (0.1, 0.1))
    res: dict[str, Any] = {"settlement": "p7_ret.ne_settlement(True)", "years": args.years}
    for n in BENCH_CELLS:
        mesh = rectangle_mesh((0.0, 0.0, n * ret.H, ret.H), n, 1)
        base = World(mesh, LayerSet.of(ConstantLayer("land_fraction", 1.0)), {}, ())
        mass = float(np.asarray(base.mass)[0])
        kw = {**ret.CLIMATE, "elevation": 200.0, **ne.climate,
              "land_fraction": ne.land_km2 * 1e6 / mass}  # fmt: skip
        w = World(mesh, LayerSet.of(*(ConstantLayer(k, v) for k, v in kw.items())), {}, ())
        nn = mesh.n_nodes
        n0 = ne.world().mesh.n_nodes
        st = {k: (np.repeat(v[:1], nn, axis=0) if isinstance(v, np.ndarray) and v.ndim >= 1
                  and len(v) == n0 else v) for k, v in st2.items()}  # fmt: skip
        times = []
        for _ in range(args.years):
            a = time.perf_counter()
            sim = Simulation(w, [ret.FixedKnowledge(ne.keys), ret.FixedTools(False),
                                 ProductionSystem(ne.params())],
                             t0=ne.t0, t1=ne.t0 + 1.0, seed=0, initial=dict(st))  # fmt: skip
            sim.run()
            times.append(time.perf_counter() - a)
        med = float(np.median(times))
        res[str(nn)] = {"seconds_per_year_median": med, "per_settlement_s": med / nn}
        print(nn, f"{med:.4f} s/yr, {med / nn * 1e3:.2f} ms per settlement-year", flush=True)
    out.write_text(json.dumps(res, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("out")
    c.add_argument("off")
    c.add_argument("on", nargs="+")
    c.set_defaults(func=cmd_compare)
    e = sub.add_parser("entry-cost")
    e.add_argument("out")
    e.add_argument("run")
    e.add_argument("--ref", default=None)
    e.set_defaults(func=cmd_entry_cost)
    b = sub.add_parser("batch-bench")
    b.add_argument("out")
    b.add_argument("--years", type=int, default=7)
    b.set_defaults(func=cmd_batch_bench)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
