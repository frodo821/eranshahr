"""Ocean currents step ④ (``docs/ocean-currents.md`` §3 ④, §5): crossing times at Bab
el-Mandeb through the corrected monthly flow.

    uv run python scripts/ocean4_run.py [--sea data/cache/runs/ocean4-domains]
                                        [--out data/cache/runs/ocean4-voyages]

Needs the sea masks written by ``scripts/ocean3_run.py --out <sea>`` (its ``prepare``).
Topographic experiments at sea level 0 and -120 m (not era estimates). Two routes, both
directions:

- ``cross``: across the strait along 12.8 N, north of Perim, from the African coast to
  the Arabian coast (the water interval of the 15" mask through 43.24 E: 43.09-43.49 E,
  43 km, at 0 m; 43.21-43.29 E, 8.6 km, at -120 m; end points are the end cells'
  centres);
- ``axis``: along the strait from the southern Red Sea (42.85 E, 13.42 N) to the Gulf
  of Aden (43.70 E, 12.35 N) through waypoints in the channel that stays open at
  -120 m (155 km, the same path at both levels).

Boat speeds through the water 0.5, 1.0, 1.5 m/s (provisional, 【仮置】). Flows: still water,
the uncorrected reference (GLORYS12V1 15.81 m, kept/filled as in step 3), and the
corrected flow for ell = 50, 200, 500 km (provisional), 12 months. Configurations: the
small domain on the 15" grid (exact face fluxes), the small domain and the whole Red Sea
+ Gulf of Aden on the 1' grid (grid and domain dependence). Times are hours of sailing;
they are never added to the existing route costs (flat-walking-equivalent distance).
Outputs (``results.json``, ``tables.md``) go to ``--out`` (``data/cache``, not
committed; contains modified Copernicus Marine Service information).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.sources.glorys import Glorys12Climatology, load_currents  # noqa: E402
from eranshahr.ocean import (  # noqa: E402
    Boundary,
    CorrectionOperator,
    SphericalGeometry,
    build_water_grid,
    sample_reference,
)
from eranshahr.ocean.fill import Q0Class, ReferenceFiller  # noqa: E402
from eranshahr.ocean.voyage import face_flow, voyage  # noqa: E402

LEVELS = (0.0, -120.0)
CONFIGS = (("small", 1), ("small", 4), ("whole", 4))
ELLS_KM = (50.0, 200.0, 500.0)
SPEEDS = (0.5, 1.0, 1.5)
MONTHS = tuple(range(1, 13))
UNDETERMINED_MONTHS = (6,)
"""Months whose strait flow direction is undetermined (step 3: the reference is about
zero and the correction flips its sign)."""
CROSS_LAT, CROSS_AXIS_LON = 12.8, 43.24
AXIS = (
    (42.85, 13.42),
    (42.90, 13.30),
    (43.08, 13.10),
    (43.21, 12.90),
    (43.26, 12.70),
    (43.48, 12.50),
    (43.70, 12.35),
)
STEP_M = 50.0


def _cross(sea: np.ndarray, west: float, south: float, d: float) -> list[tuple[float, float]]:
    j = int((CROSS_LAT - south) / d)
    row = sea[j]
    i = int((CROSS_AXIS_LON - west) / d)
    if not row[i]:
        raise ValueError("the cross-strait axis point is on land")
    a = i
    while a > 0 and row[a - 1]:
        a -= 1
    b = i
    while b < row.size - 1 and row[b + 1]:
        b += 1
    lat = south + (j + 0.5) * d
    return [(west + (a + 0.5) * d, lat), (west + (b + 0.5) * d, lat)]


def run_task(args: tuple[str, int, float, str]) -> dict[str, Any]:
    dname, factor, level, sea_dir = args
    t0 = time.perf_counter()
    data = np.load(Path(sea_dir) / f"sea_{dname}_{int(level)}.npz")
    modern = np.load(Path(sea_dir) / f"sea_{dname}_0.npz")["sea"]
    west, south, dlon, dlat = (float(x) for x in data["grid"])
    sea = data["sea"]
    ny, nx = (sea.shape[0] // 16) * 16, (sea.shape[1] // 16) * 16
    sea, modern = sea[:ny, :nx], modern[:ny, :nx]
    geo = SphericalGeometry(west, south, dlon, dlat)
    lon_c, lat_c = geo.centres(ny, nx)
    ref = load_currents(
        Glorys12Climatology("red-sea-aden").extract(
            DataPaths.default(), "currents", (32.0, 8.0, 52.0, 30.0)
        )
    )
    grid = build_water_grid(sea, geo, factor=factor, boundary=Boundary())
    u1, v1, valid1 = sample_reference(ref, 1, lon_c, lat_c)
    filler = ReferenceFiller(grid, valid1, modern)
    first = filler.fill(u1, v1)
    resolved = first.resolved_water
    und = first.cls == Q0Class.UNRESOLVED
    del first, u1, v1, valid1
    g2 = build_water_grid(resolved, geo, factor=factor, boundary=Boundary())
    base = {"cross": _cross(sea, west, south, dlon), "axis": list(AXIS)}
    routes = {
        **{f"{k}:fwd": v for k, v in base.items()},
        **{f"{k}:back": v[::-1] for k, v in base.items()},
    }
    flows = ("still", "reference", *(f"ell{int(e)}" for e in ELLS_KM))
    res: dict[str, Any] = {f: {f"{r}@{spd}": {} for r in routes for spd in SPEEDS} for f in flows}
    out: dict[str, Any] = {
        "domain": dname,
        "factor": factor,
        "level": level,
        "routes": {k: [list(p) for p in v] for k, v in routes.items()},
        "flows": res,
    }

    def record(name: str, m: int, flow: Any, still: bool = False) -> None:
        for rname, pts in routes.items():
            for spd in SPEEDS:
                r = voyage(flow, pts, spd, step=STEP_M, still_water=still)
                res[name][f"{rname}@{spd}"][str(m)] = [
                    r.status.value,
                    r.time_s / 3600.0,
                    r.distance_m,
                ]

    timing = {"factorise_s": 0.0, "solve_s": 0.0, "voyage_s": 0.0}
    t = time.perf_counter()
    ops = {e: CorrectionOperator(g2, e * 1e3) for e in ELLS_KM}
    timing["factorise_s"] = time.perf_counter() - t
    for m in MONTHS:
        u, v, valid = sample_reference(ref, m, lon_c, lat_c)
        q = filler.fill(u, v)
        u0, v0 = np.nan_to_num(q.u), np.nan_to_num(q.v)
        del u, v, valid, q
        t = time.perf_counter()
        f = face_flow(u0, v0, resolved, geo, undetermined=und)
        record("still", m, f, still=True)
        record("reference", m, f)
        timing["voyage_s"] += time.perf_counter() - t
        for e, op in ops.items():
            t = time.perf_counter()
            c = op.solve(u0, v0)
            timing["solve_s"] += time.perf_counter() - t
            t = time.perf_counter()
            f = face_flow(u0, v0, resolved, geo, correction=c, undetermined=und)
            record(f"ell{int(e)}", m, f)
            timing["voyage_s"] += time.perf_counter() - t
        del f
    out["timing"] = timing
    out["total_s"] = time.perf_counter() - t0
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    out["unknowns"] = g2.n
    return out


def _cell(rec: list[Any], month: int) -> str:
    status, hours = rec[0], rec[1]
    names = {"adverse": "逆行不可", "cross_current": "横流"}
    txt = f"{hours:.1f}" if status == "ok" else names.get(status, status)
    return f"({txt})" if month in UNDETERMINED_MONTHS else txt


def tables(results: dict[str, Any]) -> str:
    lines = ["# Ocean step 4: crossing times at Bab el-Mandeb (hours)", ""]
    lines += ["June in parentheses: direction undetermined (未判定).", ""]
    for task in results["tasks"]:
        if (task["domain"], task["factor"]) != ("small", 1):
            continue
        lv = int(task["level"])
        for rname in ("cross:fwd", "cross:back", "axis:fwd", "axis:back"):
            dist = task["flows"]["still"][f"{rname}@1.0"]["1"][2] / 1e3
            lines += [f"## level {lv} m, {rname}, {dist:.1f} km, speed 1.0 m/s", ""]
            lines += ["| flow | " + " | ".join(str(m) for m in MONTHS) + " |"]
            lines += ["|---" * 13 + "|"]
            for flow in ("still", "reference", "ell50", "ell200", "ell500"):
                rec = task["flows"][flow][f"{rname}@1.0"]
                lines += [f"| {flow} | " + " | ".join(_cell(rec[str(m)], m) for m in MONTHS) + " |"]
            lines += [""]
    lines += ["## grid and domain (axis, speed 1.0 m/s, Jan / Aug)", ""]
    lines += ["| level | config | route | ell50 | ell200 | ell500 | reference |", "|---" * 7 + "|"]
    for task in results["tasks"]:
        for rname in ("axis:fwd", "axis:back", "cross:fwd"):
            cells = []
            for flow in ("ell50", "ell200", "ell500", "reference"):
                rec = task["flows"][flow][f"{rname}@1.0"]
                cells.append(f"{_cell(rec['1'], 1)} / {_cell(rec['8'], 8)}")
            lines += [
                f"| {int(task['level'])} | {task['domain']} x{task['factor']} | {rname} | "
                + " | ".join(cells)
                + " |"
            ]
    lines += ["", "## timing", ""]
    for task in results["tasks"]:
        lines += [
            f"- {task['domain']} x{task['factor']} {int(task['level'])} m: "
            f"{task['total_s']:.0f} s, peak {task['peak_rss_mb']:.0f} MB, "
            f"{task['unknowns']} unknowns, {task['timing']}"
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sea", default="data/cache/runs/ocean4-domains")
    ap.add_argument("--out", default="data/cache/runs/ocean4-voyages")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(d, f, lv, a.sea) for d, f in CONFIGS for lv in LEVELS]
    ctx = mp.get_context("spawn")
    results: dict[str, Any] = {"speeds": SPEEDS, "ells_km": ELLS_KM, "tasks": []}
    parallel = [t for t in tasks if t[0] != "whole"]
    serial = [t for t in tasks if t[0] == "whole"]
    for batch, workers in ((parallel, a.workers), (serial, 1)):
        with ProcessPoolExecutor(workers, mp_context=ctx, max_tasks_per_child=1) as ex:
            for r in ex.map(run_task, batch):
                print(
                    r["domain"],
                    r["factor"],
                    r["level"],
                    f"{r['total_s']:.0f}s",
                    f"{r['peak_rss_mb']:.0f}MB",
                    flush=True,
                )
                results["tasks"].append(r)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "tables.md").write_text(tables(results))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
