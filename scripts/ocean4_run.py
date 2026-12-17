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
import itertools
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
from eranshahr.ocean.voyage import (  # noqa: E402
    CellState,
    face_flow,
    leg_cells,
    midpoint_cells,
    voyage,
)

LEVELS = (0.0, -120.0)
CONFIGS = (("small", 1), ("small", 4), ("whole", 4))
ELLS_KM = (50.0, 200.0, 500.0)
SPEEDS = (0.5, 1.0, 1.5)
MONTHS = tuple(range(1, 13))
REGIONS: dict[str, dict[str, Any]] = {
    "bab-el-mandeb": {
        "CROSS": (12.8, 43.24),  # latitude, a water longitude on it
        "AXIS": (
            (42.85, 13.42),
            (42.90, 13.30),
            (43.08, 13.10),
            (43.21, 12.90),
            (43.26, 12.70),
            (43.48, 12.50),
            (43.70, 12.35),
        ),
        "REFERENCE": ("red-sea-aden", (32.0, 8.0, 52.0, 30.0)),
        "UNDETERMINED_MONTHS": (6,),
    },
    "lombok": {
        "CROSS": (-8.5, 115.85),  # Bali (east coast) to Lombok (west coast)
        # Bali Sea -> between Nusa Penida and Lombok's south-west peninsula -> Indian Ocean
        "AXIS": ((115.80, -8.05), (115.82, -8.45), (115.72, -8.80), (115.72, -9.25)),
        "REFERENCE": ("global", (105.0, -15.0, 135.0, 0.0)),
        "UNDETERMINED_MONTHS": None,  # from the section results (``undetermined_months``)
    },
}
REGION = "bab-el-mandeb"
UNDETERMINED_MONTHS: tuple[int, ...] = (6,)
"""Months whose strait flow direction is undetermined: the sign of the section flux
differs between the reference and some corrected setting (any level, domain, grid, ell)
in the step-3 results. Bab el-Mandeb: June."""
CROSS_LAT, CROSS_AXIS_LON = REGIONS[REGION]["CROSS"]
AXIS: tuple[tuple[float, float], ...] = REGIONS[REGION]["AXIS"]
REFERENCE: tuple[str, tuple[float, float, float, float]] = REGIONS[REGION]["REFERENCE"]


def use_region(name: str, undetermined: tuple[int, ...] | None = None) -> None:
    global REGION, CROSS_LAT, CROSS_AXIS_LON, AXIS, REFERENCE, UNDETERMINED_MONTHS
    cfg = REGIONS[name]
    REGION = name
    CROSS_LAT, CROSS_AXIS_LON = cfg["CROSS"]
    AXIS = cfg["AXIS"]
    REFERENCE = cfg["REFERENCE"]
    if undetermined is not None:
        UNDETERMINED_MONTHS = undetermined
    elif cfg["UNDETERMINED_MONTHS"] is not None:
        UNDETERMINED_MONTHS = cfg["UNDETERMINED_MONTHS"]


def undetermined_months(results: dict[str, Any]) -> tuple[int, ...]:
    """Months whose section-flux sign is not the same before and after the correction
    in every task and ell of a ``scripts/ocean3_run.py`` result."""
    out = set()
    for t in results["tasks"]:
        for e in t["ells"].values():
            for m, rec in e["months"].items():
                b, a = rec["section_before_m2s"], rec["section_after_m2s"]
                if np.sign(b) != np.sign(a):
                    out.add(int(m))
    return tuple(sorted(out))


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


def route_cells(
    routes: dict[str, list[tuple[float, float]]],
    resolved: np.ndarray,
    und: np.ndarray,
    geo: SphericalGeometry,
) -> dict[str, dict[str, int]]:
    """Cells each route counts (traversal), by state, and how many of them the
    superseded check (cell of the midpoint of every 50 m piece) did not see."""
    z = np.zeros(resolved.shape)
    state = face_flow(z, z, resolved, geo, undetermined=und).state
    info: dict[str, dict[str, int]] = {}
    for name, pts in routes.items():
        counted: set[tuple[int, int]] = set()
        sampled: set[tuple[int, int]] = set()
        for p0, p1 in itertools.pairwise(pts):
            lc = leg_cells(geo, state, p0, p1)
            counted |= {(int(r), int(c)) for r, c in lc.all_cells()}
            sampled |= midpoint_cells(geo, resolved.shape, p0, p1, STEP_M)
        rc = np.array(sorted(counted))
        st = state[rc[:, 0], rc[:, 1]]
        info[name] = {
            "cells": len(counted),
            "land": int((st == CellState.LAND).sum()),
            "undetermined": int((st == CellState.UNDETERMINED).sum()),
            "missed_by_50m_samples": len(counted - sampled),
        }
    return info


def run_task(args: tuple[str, int, float, str, str, tuple[int, ...]]) -> dict[str, Any]:
    dname, factor, level, sea_dir, region, undetermined = args
    use_region(region, undetermined)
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
        Glorys12Climatology(REFERENCE[0]).extract(DataPaths.default(), "currents", REFERENCE[1])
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

    out["route_cells"] = route_cells(routes, resolved, und, geo)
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
    lines = [f"# Ocean step 4: crossing times, {REGION} (hours)", ""]
    lines += [f"Months {UNDETERMINED_MONTHS} in parentheses: direction undetermined (未判定).", ""]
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
    ap.add_argument("--out", default="data/cache/runs/ocean4-voyages-v2")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--region", default="bab-el-mandeb", choices=sorted(REGIONS))
    a = ap.parse_args()
    sections = Path(a.sea) / "results.json"
    auto = undetermined_months(json.loads(sections.read_text())) if sections.is_file() else None
    use_region(a.region, None if a.region == "bab-el-mandeb" else auto)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(d, f, lv, a.sea, REGION, UNDETERMINED_MONTHS) for d, f in CONFIGS for lv in LEVELS]
    ctx = mp.get_context("spawn")
    results: dict[str, Any] = {
        "region": REGION,
        "undetermined_months": UNDETERMINED_MONTHS,
        "undetermined_months_rule": auto,
        "speeds": SPEEDS,
        "ells_km": ELLS_KM,
        "tasks": [],
    }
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
