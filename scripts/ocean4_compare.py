"""Before/after the passability fix of ``ocean/voyage.py`` (owner instructions
2026-12-18, §6.4): Bab el-Mandeb.

    uv run python scripts/ocean4_compare.py [--before data/cache/runs/ocean4-voyages]
        [--after data/cache/runs/ocean4-voyages-v2] [--sea data/cache/runs/ocean4-domains]
        [--out data/cache/runs/ocean4-compare]

1. Fixed routes: statuses and times of ``scripts/ocean4_run.py`` before (commit 8a178ed,
   50 m samples decide land) and after (cell traversal), every configuration, flow,
   month, speed; the cells each route counts and how many 50 m samples missed.
2. Optimal routes: a lattice sea-route graph in the strait (points every 0.025 deg on
   the water of the 15" mask of the small domain, arcs to the 16 neighbours of a 5x5
   stencil, directed, weights = voyage time, arcs that are not ``ok`` left out) built
   with the old ``voyage`` (loaded from git at 8a178ed, unchanged) and with the new one,
   at 0 and -120 m, still water / reference / ell = 50, 200, 500 km, months 1 and 8,
   1.0 m/s. Shortest paths along the strait and across it, both directions.

Outputs (``results.json``, ``tables.md``) go to ``--out`` (``data/cache``, not committed).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType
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
from eranshahr.ocean import voyage as new_voyage  # noqa: E402
from eranshahr.ocean.fill import Q0Class, ReferenceFiller  # noqa: E402
from eranshahr.space.routing import RoutingGraph  # noqa: E402

BEFORE_COMMIT = "8a178ed"
LEVELS = (0.0, -120.0)
FLOWS = ("still", "reference", "ell50", "ell200", "ell500")
MONTHS = (1, 8)
SPEED = 1.0
STEP_M = 50.0
BOX = (42.6, 12.2, 43.9, 13.6)
SPACING = 0.025
OFFSETS = [
    (dx, dy)
    for dx in range(-2, 3)
    for dy in range(-2, 3)
    if (dx, dy) != (0, 0) and np.gcd(abs(dx), abs(dy)) == 1
]
AXIS_ENDS = ((42.85, 13.42), (43.70, 12.35))
CROSS_LAT = 12.8


def legacy_voyage() -> ModuleType:
    """``eranshahr.ocean.voyage`` as committed at ``BEFORE_COMMIT`` (unchanged)."""
    src = subprocess.run(
        ["git", "show", f"{BEFORE_COMMIT}:src/eranshahr/ocean/voyage.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    spec = importlib.util.spec_from_loader("voyage_legacy", loader=None)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["voyage_legacy"] = mod
    exec(compile(src, f"{BEFORE_COMMIT}:voyage.py", "exec"), mod.__dict__)
    return mod


def flows_for(
    level: float, sea_dir: str, mod: ModuleType
) -> tuple[Any, dict[tuple[str, int], Any]]:
    """Small domain, 15" grid: ``(geometry, {(flow, month): FaceFlow})`` built with the
    ``face_flow`` of ``mod`` (the same code before and after)."""
    data = np.load(Path(sea_dir) / f"sea_small_{int(level)}.npz")
    modern = np.load(Path(sea_dir) / "sea_small_0.npz")["sea"]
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
    grid = build_water_grid(sea, geo, factor=1, boundary=Boundary())
    u1, v1, valid1 = sample_reference(ref, 1, lon_c, lat_c)
    filler = ReferenceFiller(grid, valid1, modern)
    first = filler.fill(u1, v1)
    resolved = first.resolved_water
    und = first.cls == Q0Class.UNRESOLVED
    g2 = build_water_grid(resolved, geo, factor=1, boundary=Boundary())
    ops = {e: CorrectionOperator(g2, e * 1e3) for e in (50.0, 200.0, 500.0)}
    out: dict[tuple[str, int], Any] = {}
    for m in MONTHS:
        u, v, _valid = sample_reference(ref, m, lon_c, lat_c)
        q = filler.fill(u, v)
        u0, v0 = np.nan_to_num(q.u), np.nan_to_num(q.v)
        f = mod.face_flow(u0, v0, resolved, geo, undetermined=und)
        out[("still", m)] = f
        out[("reference", m)] = f
        for e, op in ops.items():
            c = op.solve(u0, v0)
            out[(f"ell{int(e)}", m)] = mod.face_flow(
                u0, v0, resolved, geo, correction=c, undetermined=und
            )
    return geo, out


def _metres(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    r = 6_371_008.8
    lat0 = np.radians(0.5 * (BOX[1] + BOX[3]))
    return np.stack([r * np.cos(lat0) * np.radians(lon), r * np.radians(lat)], axis=-1)


def _cross_ends(state: np.ndarray, geo: SphericalGeometry) -> list[tuple[float, float]]:
    j = int((CROSS_LAT - geo.south) / geo.dlat)
    i = int((43.24 - geo.west) / geo.dlon)
    row = state[j] == 1
    a = i
    while a > 0 and row[a - 1]:
        a -= 1
    b = i
    while b < row.size - 1 and row[b + 1]:
        b += 1
    lat = geo.south + (j + 0.5) * geo.dlat
    return [(geo.west + (a + 0.5) * geo.dlon, lat), (geo.west + (b + 0.5) * geo.dlon, lat)]


def lattice_task(args: tuple[float, str, str]) -> dict[str, Any]:
    level, which, sea_dir = args
    t0 = time.perf_counter()
    mod = legacy_voyage() if which == "before" else new_voyage
    geo, flows = flows_for(level, sea_dir, mod)
    state = flows[("still", MONTHS[0])].state
    lons = np.arange(BOX[0], BOX[2] + 1e-9, SPACING)
    lats = np.arange(BOX[1], BOX[3] + 1e-9, SPACING)
    glon, glat = np.meshgrid(lons, lats)
    ci = np.floor((glon - geo.west) / geo.dlon).astype(int)
    cj = np.floor((glat - geo.south) / geo.dlat).astype(int)
    wet = state[cj, ci] == 1
    node_id = -np.ones(glon.shape, dtype=int)
    node_id[wet] = np.arange(int(wet.sum()))
    coords_ll = np.stack([glon[wet], glat[wet]], axis=-1)
    pairs = []
    jj, ii = np.nonzero(wet)
    for a, (j, i) in enumerate(zip(jj, ii, strict=True)):
        for dx, dy in OFFSETS:
            j2, i2 = j + dy, i + dx
            if 0 <= j2 < wet.shape[0] and 0 <= i2 < wet.shape[1] and wet[j2, i2]:
                pairs.append((a, int(node_id[j2, i2])))
    # passability: land / undetermined do not depend on the flow
    passable = []
    for a, b in pairs:
        r = mod.voyage(
            flows[("still", MONTHS[0])],
            [coords_ll[a], coords_ll[b]],
            SPEED,
            step=STEP_M,
            still_water=True,
        )
        passable.append(r.status.value == "ok")
    passable_arr = np.array(passable)
    good = [p for p, ok in zip(pairs, passable, strict=True) if ok]
    ends: dict[str, list[tuple[float, float]]] = {
        "axis": [AXIS_ENDS[0], AXIS_ENDS[1]],
        "cross": _cross_ends(state, geo),
    }
    xy = _metres(coords_ll[:, 0], coords_ll[:, 1])
    res: dict[str, Any] = {
        "level": level,
        "which": which,
        "nodes": len(coords_ll),
        "arcs": len(pairs),
        "arcs_passable": int(passable_arr.sum()),
        "blocked_arcs": [list(p) for p, ok in zip(pairs, passable, strict=True) if not ok],
        "coords": coords_ll.tolist(),
        "paths": {},
    }
    for flow in FLOWS:
        for m in MONTHS:
            f = flows[(flow, m)]
            arcs, weights = [], []
            for a, b in good:
                r = mod.voyage(
                    f,
                    [coords_ll[a], coords_ll[b]],
                    SPEED,
                    step=STEP_M,
                    still_water=(flow == "still"),
                )
                if r.status.value == "ok":
                    arcs.append((a, b))
                    weights.append(r.time_s / 3600.0)
            g = RoutingGraph(xy, len(xy), arcs, weights, node_costs=np.ones(len(xy)))
            for rname, (p, q) in ends.items():
                for d, (s, e) in (("fwd", (p, q)), ("back", (q, p))):
                    route = g.shortest_path(
                        _metres(*np.array([s]).T)[0], _metres(*np.array([e]).T)[0]
                    )
                    res["paths"][f"{flow}|{m}|{rname}:{d}"] = {
                        "hours": route.cost if route.reachable else None,
                        "nodes": route.nodes.tolist(),
                    }
    res["seconds"] = time.perf_counter() - t0
    return res


def _key(t: dict[str, Any]) -> tuple[str, int, float]:
    return (t["domain"], t["factor"], t["level"])


def fixed_routes(before: Path, after: Path) -> dict[str, Any]:
    b = json.loads((before / "results.json").read_text())
    a = json.loads((after / "results.json").read_text())
    bt = {_key(t): t for t in b["tasks"]}
    out: dict[str, Any] = {"configs": []}
    n = changed = 0
    max_rel = 0.0
    for t in a["tasks"]:
        o = bt[_key(t)]
        cfg: dict[str, Any] = {
            "domain": t["domain"],
            "factor": t["factor"],
            "level": t["level"],
            "route_cells": t["route_cells"],
            "status_changes": [],
            "max_rel_time_change": 0.0,
        }
        for flow, d in t["flows"].items():
            for k, months in d.items():
                for m, rec in months.items():
                    old = o["flows"][flow][k][m]
                    n += 1
                    if rec[0] != old[0]:
                        changed += 1
                        cfg["status_changes"].append([flow, k, m, old[0], rec[0]])
                    elif rec[0] == "ok":
                        rel = abs(rec[1] - old[1]) / old[1]
                        cfg["max_rel_time_change"] = max(cfg["max_rel_time_change"], rel)
                        max_rel = max(max_rel, rel)
        out["configs"].append(cfg)
    out.update(compared=n, status_changed=changed, max_rel_time_change=max_rel)
    return out


def _hours(h: float | None) -> str:
    return "×" if h is None else f"{h:.1f}"


def tables(res: dict[str, Any]) -> str:
    fr = res["fixed"]
    lines = ["# Passability fix: before / after (Bab el-Mandeb)", ""]
    lines += [
        f"Fixed routes: {fr['compared']} results compared, {fr['status_changed']} statuses "
        f"changed, largest relative time change {fr['max_rel_time_change']:.2e}.",
        "",
    ]
    lines += [
        "| config | route | cells | land | undetermined | missed by 50 m samples |",
        "|---|---|---|---|---|---|",
    ]
    for c in fr["configs"]:
        for r, info in c["route_cells"].items():
            lines += [
                f"| {c['domain']} x{c['factor']} {int(c['level'])} m | {r} | {info['cells']} | "
                f"{info['land']} | {info['undetermined']} | {info['missed_by_50m_samples']} |"
            ]
    lines += ["", "## Lattice graph", ""]
    lat = {(t["level"], t["which"]): t for t in res["lattice"]}
    lines += [
        "| level | nodes | arcs | passable before | passable after |",
        "|---|---|---|---|---|",
    ]
    for lv in LEVELS:
        b, a = lat[(lv, "before")], lat[(lv, "after")]
        lines += [
            f"| {int(lv)} | {a['nodes']} | {a['arcs']} | {b['arcs_passable']} | "
            f"{a['arcs_passable']} |"
        ]
    lines += [
        "",
        "| level | flow | month | route | before (h) | after (h) | same path |",
        "|---|---|---|---|---|---|---|",
    ]
    for lv in LEVELS:
        b, a = lat[(lv, "before")], lat[(lv, "after")]
        for k in a["paths"]:
            pb, pa = b["paths"][k], a["paths"][k]
            flow, m, route = k.split("|")
            lines += [
                f"| {int(lv)} | {flow} | {m} | {route} | {_hours(pb['hours'])} | "
                f"{_hours(pa['hours'])} | {'yes' if pb['nodes'] == pa['nodes'] else 'no'} |"
            ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="data/cache/runs/ocean4-voyages")
    ap.add_argument("--after", default="data/cache/runs/ocean4-voyages-v2")
    ap.add_argument("--sea", default="data/cache/runs/ocean4-domains")
    ap.add_argument("--out", default="data/cache/runs/ocean4-compare")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"fixed": fixed_routes(Path(a.before), Path(a.after))}
    tasks = [(lv, w, a.sea) for lv in LEVELS for w in ("before", "after")]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        res["lattice"] = list(ex.map(lattice_task, tasks))
    for t in res["lattice"]:
        print(t["level"], t["which"], t["arcs_passable"], f"{t['seconds']:.0f}s", flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "tables.md").write_text(tables(res))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
