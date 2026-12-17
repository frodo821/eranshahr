"""Optimal sea routes against the lattice spacing (owner approval 2026-12-18, task 1b):
Bab el-Mandeb and Lombok.

    uv run python scripts/ocean6_lattice.py [--out data/cache/runs/ocean6-lattice]
        [--workers 2]

The lattice graph of ``scripts/ocean4_compare.py`` (points on the water of the small
domain's 15" mask, arcs to the neighbours of a ``k x k`` stencil with coprime offsets,
directed, weight = voyage time, arcs that are not ``ok`` left out) at spacings 0.05,
0.025 and 0.0125 degrees with the 5 x 5 stencil (16 directions), and at 0.025 degrees
also with the 3 x 3 (8 directions) and 7 x 7 (32 directions) stencils. Unlike the
earlier comparison, the route ends are graph nodes at their exact positions (joined to
every lattice node within the stencil's reach by checked arcs), so a coarser lattice
does not move the ends. Sea level 0 and -120 m (topographic experiments), still water /
reference / ell = 50, 200, 500 km (all kept: no single ell), months 1 and 8, 1.0 m/s.
Shortest paths (Dijkstra) along and across the strait, both directions.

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
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # noqa: E402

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
FLOWS = ("still", "reference", "ell50", "ell200", "ell500")
MONTHS = (1, 8)
SPEED = 1.0
STEP_M = 50.0
LATTICES = ((0.05, 5), (0.025, 5), (0.0125, 5), (0.025, 3), (0.025, 7))
REGIONS: dict[str, dict[str, Any]] = {
    "bab-el-mandeb": {
        "sea": "data/cache/runs/ocean4-domains",
        "reference": ("red-sea-aden", (32.0, 8.0, 52.0, 30.0)),
        "box": (42.6, 12.2, 43.9, 13.6),
        "axis": ((42.85, 13.42), (43.70, 12.35)),
        "cross": (12.8, 43.24),
    },
    "lombok": {
        "sea": "data/cache/runs/ocean5-lombok",
        "reference": ("global", (105.0, -15.0, 135.0, 0.0)),
        "box": (115.2, -9.4, 116.4, -7.9),
        "axis": ((115.80, -8.05), (115.72, -9.25)),
        "cross": (-8.5, 115.85),
    },
}
R_EARTH = 6_371_008.8


def offsets(k: int) -> list[tuple[int, int]]:
    h = k // 2
    return [
        (dx, dy)
        for dx in range(-h, h + 1)
        for dy in range(-h, h + 1)
        if (dx, dy) != (0, 0) and np.gcd(abs(dx), abs(dy)) == 1
    ]


def flows_for(region: str, level: float) -> tuple[SphericalGeometry, dict[tuple[str, int], Any]]:
    """Small domain, 15" grid, as in ``scripts/ocean4_compare.py``."""
    cfg = REGIONS[region]
    data = np.load(Path(cfg["sea"]) / f"sea_small_{int(level)}.npz")
    modern = np.load(Path(cfg["sea"]) / "sea_small_0.npz")["sea"]
    west, south, dlon, dlat = (float(x) for x in data["grid"])
    sea = data["sea"]
    ny, nx = (sea.shape[0] // 16) * 16, (sea.shape[1] // 16) * 16
    sea, modern = sea[:ny, :nx], modern[:ny, :nx]
    geo = SphericalGeometry(west, south, dlon, dlat)
    lon_c, lat_c = geo.centres(ny, nx)
    name, bbox = cfg["reference"]
    ref = load_currents(Glorys12Climatology(name).extract(DataPaths.default(), "currents", bbox))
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
        f = face_flow(u0, v0, resolved, geo, undetermined=und)
        out[("still", m)] = f
        out[("reference", m)] = f
        for e, op in ops.items():
            c = op.solve(u0, v0)
            out[(f"ell{int(e)}", m)] = face_flow(
                u0, v0, resolved, geo, correction=c, undetermined=und
            )
    return geo, out


def cross_ends(state: np.ndarray, geo: SphericalGeometry, lat: float, lon: float) -> list[Any]:
    j = int((lat - geo.south) / geo.dlat)
    i = int((lon - geo.west) / geo.dlon)
    row = state[j] == 1
    if not row[i]:
        raise ValueError("cross axis point on land")
    a = i
    while a > 0 and row[a - 1]:
        a -= 1
    b = i
    while b < row.size - 1 and row[b + 1]:
        b += 1
    y = geo.south + (j + 0.5) * geo.dlat
    return [(geo.west + (a + 0.5) * geo.dlon, y), (geo.west + (b + 0.5) * geo.dlon, y)]


def _hav_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    la1, lo1 = np.radians(a[..., 1]), np.radians(a[..., 0])
    la2, lo2 = np.radians(b[..., 1]), np.radians(b[..., 0])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    out: np.ndarray = 2 * R_EARTH * np.arcsin(np.sqrt(h)) / 1e3
    return out


def densify(path: list[list[float]], step_deg: float = 0.002) -> np.ndarray:
    pts = []
    for p, q in itertools.pairwise(np.asarray(path, dtype=float)):
        n = max(1, int(np.ceil(np.hypot(*(q - p)) / step_deg)))
        pts.append(p + (np.arange(n)[:, None] / n) * (q - p))
    pts.append(np.asarray(path[-1], dtype=float)[None, :])
    return np.concatenate(pts)


def hausdorff_km(a: list[list[float]], b: list[list[float]]) -> float:
    pa, pb = densify(a), densify(b)
    d = _hav_km(pa[:, None, :], pb[None, :, :])
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


def lattice(
    geo: SphericalGeometry,
    flows: dict[tuple[str, int], Any],
    box: tuple[float, float, float, float],
    spacing: float,
    stencil: int,
    ends: dict[str, list[Any]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    state = flows[("still", MONTHS[0])].state
    lons = np.arange(box[0], box[2] + 1e-9, spacing)
    lats = np.arange(box[1], box[3] + 1e-9, spacing)
    glon, glat = np.meshgrid(lons, lats)
    ci = np.floor((glon - geo.west) / geo.dlon).astype(int)
    cj = np.floor((glat - geo.south) / geo.dlat).astype(int)
    wet = state[cj, ci] == 1
    node_id = -np.ones(glon.shape, dtype=int)
    node_id[wet] = np.arange(int(wet.sum()))
    coords = [tuple(p) for p in np.stack([glon[wet], glat[wet]], axis=-1)]
    pairs: list[tuple[int, int]] = []
    jj, ii = np.nonzero(wet)
    for a, (j, i) in enumerate(zip(jj, ii, strict=True)):
        for dx, dy in offsets(stencil):
            j2, i2 = j + dy, i + dx
            if 0 <= j2 < wet.shape[0] and 0 <= i2 < wet.shape[1] and wet[j2, i2]:
                pairs.append((a, int(node_id[j2, i2])))
    n_lattice = len(coords)
    # the route ends as their own nodes, joined to the lattice nodes within reach
    reach = (stencil // 2) * spacing * np.sqrt(2) * 1.0001
    lat_xy = np.array(coords)
    end_node: dict[tuple[float, float], int] = {}
    for pts in ends.values():
        for p in pts:
            key = (float(p[0]), float(p[1]))
            if key in end_node:
                continue
            near = np.hypot(lat_xy[:, 0] - key[0], lat_xy[:, 1] - key[1])
            if near.min() < 1e-9:  # the end is a lattice node
                end_node[key] = int(near.argmin())
                continue
            k = len(coords)
            coords.append(key)
            end_node[key] = k
            for nb in np.flatnonzero(near <= reach):
                pairs += [(k, int(nb)), (int(nb), k)]
    xy = np.array(coords)
    passable = [
        voyage(
            flows[("still", MONTHS[0])], [xy[a], xy[b]], SPEED, step=STEP_M, still_water=True
        ).status.value
        == "ok"
        for a, b in pairs
    ]
    good = [p for p, ok in zip(pairs, passable, strict=True) if ok]
    res: dict[str, Any] = {
        "spacing": spacing,
        "stencil": stencil,
        "lattice_nodes": n_lattice,
        "arcs": len(pairs),
        "arcs_passable": len(good),
        "paths": {},
    }
    combos = [("still", MONTHS[0])] + [(f, m) for f in FLOWS[1:] for m in MONTHS]
    n = len(coords)
    for flow, m in combos:
        f = flows[(flow, m)]
        rows, cols, w = [], [], []
        for ta, hb in good:
            r = voyage(f, [xy[ta], xy[hb]], SPEED, step=STEP_M, still_water=(flow == "still"))
            if r.status.value == "ok":
                rows.append(ta)
                cols.append(hb)
                w.append(r.time_s / 3600.0)
        g = sp.csr_matrix((w, (rows, cols)), shape=(n, n))
        for rname, (p, q) in ends.items():
            for d, (s, e) in (("fwd", (p, q)), ("back", (q, p))):
                si, ei = end_node[(float(s[0]), float(s[1]))], end_node[(float(e[0]), float(e[1]))]
                dist, pred = dijkstra(g, directed=True, indices=si, return_predecessors=True)
                hours = float(dist[ei])
                path: list[list[float]] = []
                if np.isfinite(hours):
                    node = int(ei)
                    while node >= 0:
                        path.append([float(xy[node, 0]), float(xy[node, 1])])
                        if node == si:
                            break
                        node = int(pred[node])
                    path.reverse()
                months = MONTHS if flow == "still" else (m,)
                for mm in months:
                    res["paths"][f"{flow}|{mm}|{rname}:{d}"] = {
                        "hours": hours if np.isfinite(hours) else None,
                        "path": path,
                    }
    res["seconds"] = time.perf_counter() - t0
    return res


def task(args: tuple[str, float]) -> dict[str, Any]:
    region, level = args
    t0 = time.perf_counter()
    cfg = REGIONS[region]
    geo, flows = flows_for(region, level)
    state = flows[("still", MONTHS[0])].state
    ends = {
        "axis": [tuple(cfg["axis"][0]), tuple(cfg["axis"][1])],
        "cross": cross_ends(state, geo, *cfg["cross"]),
    }
    out: dict[str, Any] = {
        "region": region,
        "level": level,
        "ends": {k: [list(p) for p in v] for k, v in ends.items()},
        "lattices": [],
    }
    for spacing, stencil in LATTICES:
        r = lattice(geo, flows, cfg["box"], spacing, stencil, ends)
        print(region, level, spacing, stencil, r["arcs"], f"{r['seconds']:.0f}s", flush=True)
        out["lattices"].append(r)
    out["seconds"] = time.perf_counter() - t0
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    return out


def _h(x: float | None) -> str:
    return "×" if x is None else f"{x:.2f}"


def tables(results: list[dict[str, Any]]) -> str:
    lines = ["# Optimal routes against the lattice spacing (hours, 1.0 m/s)", ""]
    for t in results:
        lat = {(r["spacing"], r["stencil"]): r for r in t["lattices"]}
        lines += [f"## {t['region']}, {int(t['level'])} m", ""]
        lines += ["| lattice | nodes | arcs | passable | seconds |", "|---|---|---|---|---|"]
        for (s, k), r in lat.items():
            lines += [
                f"| {s}° {k}x{k} | {r['lattice_nodes']} | {r['arcs']} | {r['arcs_passable']} | "
                f"{r['seconds']:.0f} |"
            ]
        keys = list(lat[(0.025, 5)]["paths"])
        lines += [
            "",
            "| route | 0.05 | 0.025 | 0.0125 | rel 0.05→0.025 | rel 0.025→0.0125 | "
            "path dist 0.025↔0.0125 (km) | 3x3 | 7x7 |",
            "|---" * 9 + "|",
        ]
        for k in keys:
            h = [lat[(s, 5)]["paths"][k]["hours"] for s in (0.05, 0.025, 0.0125)]
            p = [lat[(s, 5)]["paths"][k]["path"] for s in (0.05, 0.025, 0.0125)]

            def rel(a: float | None, b: float | None) -> str:
                return "—" if a is None or b is None else f"{(b - a) / b:+.3f}"

            hd = "—" if not (p[1] and p[2]) else f"{hausdorff_km(p[1], p[2]):.1f}"
            h3 = lat[(0.025, 3)]["paths"][k]["hours"]
            h7 = lat[(0.025, 7)]["paths"][k]["hours"]
            lines += [
                f"| {k} | {_h(h[0])} | {_h(h[1])} | {_h(h[2])} | {rel(h[0], h[1])} | "
                f"{rel(h[1], h[2])} | {hd} | {_h(h3)} | {_h(h7)} |"
            ]
        lines += [""]
    return "\n".join(lines) + "\n"


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Relative time changes and path distances between lattices, per region/level."""
    out: dict[str, Any] = {}
    for t in results:
        lat = {(r["spacing"], r["stencil"]): r for r in t["lattices"]}
        key = f"{t['region']}|{int(t['level'])}"
        rec: dict[str, Any] = {}
        for name, (a, b) in {
            "0.05->0.025": ((0.05, 5), (0.025, 5)),
            "0.025->0.0125": ((0.025, 5), (0.0125, 5)),
            "3x3->5x5": ((0.025, 3), (0.025, 5)),
            "5x5->7x7": ((0.025, 5), (0.025, 7)),
        }.items():
            rels, dists, flips = [], [], []
            for k, pa in lat[a]["paths"].items():
                pb = lat[b]["paths"][k]
                if (pa["hours"] is None) != (pb["hours"] is None):
                    flips.append(k)
                    continue
                if pa["hours"] is None:
                    continue
                rels.append((pb["hours"] - pa["hours"]) / pb["hours"])
                dists.append(hausdorff_km(pa["path"], pb["path"]))
            r = np.array(rels)
            rec[name] = {
                "routes": len(rels),
                "reachability_changes": flips,
                "rel_time_median": float(np.median(r)) if r.size else None,
                "rel_time_min": float(r.min()) if r.size else None,
                "rel_time_max": float(r.max()) if r.size else None,
                "path_dist_km_median": float(np.median(dists)) if dists else None,
                "path_dist_km_max": float(np.max(dists)) if dists else None,
            }
        out[key] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/cache/runs/ocean6-lattice")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(r, lv) for r in REGIONS for lv in LEVELS]
    with ProcessPoolExecutor(
        a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1
    ) as ex:
        results = list(ex.map(task, tasks))
    summary = summarise(results)
    (out / "results.json").write_text(json.dumps({"tasks": results, "summary": summary}))
    (out / "tables.md").write_text(tables(results))
    print(json.dumps(summary, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
