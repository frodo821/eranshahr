"""Tiling, time and memory before any global computation (owner instructions
2026-12-18, §6.1).

    uv run python scripts/ocean5_tiles.py [--sea data/cache/runs/ocean4-domains]
                                          [--out data/cache/runs/ocean5-tiles]

1. The whole Red Sea + Gulf of Aden 15" sea mask at 0 m (5280 x 4800 fine cells): the
   water grid built whole and built in tiles (``eranshahr.ocean.tiles``) at 1' and 4'
   computation cells, several tile sizes; equality of the matrices, time, peak memory
   (each run in its own process, so the peak is its own).
2. ``splu`` of the correction matrix: time and peak memory against the number of
   unknowns (the Red Sea systems, and 5-point grids up to ~1.7 million unknowns).
3. The number of water cells of the globe (ETOPO 2022 60", elevation < 0, no
   connectivity test: an upper bound of the sea), to project the global sizes.

Nothing global is computed. Outputs go to ``--out`` (``data/cache``, not committed).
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
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

from eranshahr.ocean import SphericalGeometry, build_water_grid  # noqa: E402
from eranshahr.ocean.tiles import build_coarse_system, correction_matrix  # noqa: E402

ELL = 200e3


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def _load(sea_dir: str) -> tuple[np.ndarray, SphericalGeometry]:
    d = np.load(Path(sea_dir) / "sea_whole_0.npz")
    west, south, dlon, dlat = (float(x) for x in d["grid"])
    sea = d["sea"]
    ny, nx = (sea.shape[0] // 16) * 16, (sea.shape[1] // 16) * 16
    return sea[:ny, :nx], SphericalGeometry(west, south, dlon, dlat)


def build_task(args: tuple[str, int, int, str, str]) -> dict[str, Any]:
    """``mode`` "whole" or "tiled" (``tile`` computation cells square)."""
    mode, factor, tile, sea_dir, out = args
    sea, geo = _load(sea_dir)
    base = _rss_gb()
    t = time.perf_counter()
    if mode == "whole":
        g = build_water_grid(sea, geo, factor=factor)
        n = g.n
        m = correction_matrix(g, ELL)
        extra: dict[str, Any] = {}
    else:
        system = build_coarse_system(
            lambda r0, r1, c0, c1: sea[r0:r1, c0:c1], sea.shape, geo, factor, (tile, tile)
        )
        n = system.n
        m = correction_matrix(system, ELL)
        st = system.stats
        extra = {
            "tiles": st["tiles"],
            "max_tile_fine_cells": st["max_tile_fine_cells"],
            "tile_seconds_max": max(st["tile_seconds"]),
        }
    seconds = time.perf_counter() - t
    sp.save_npz(Path(out) / f"m_{mode}_{factor}_{tile}.npz", m)
    return {
        "mode": mode,
        "factor": factor,
        "tile": tile,
        "fine_cells": int(sea.size),
        "unknowns": n,
        "nnz": int(m.nnz),
        "seconds": seconds,
        "peak_rss_gb": _rss_gb(),
        "rss_before_build_gb": base,
        **extra,
    }


def splu_task(args: tuple[str, int, str]) -> dict[str, Any]:
    """Factorise a Red Sea matrix (``kind`` "redsea", ``k`` = factor) or a 5-point grid
    Laplacian of ``k`` x ``k`` unknowns (``kind`` "grid")."""
    kind, k, out = args
    if kind == "redsea":
        m = sp.load_npz(Path(out) / f"m_whole_{k}_0.npz").tocsc()
    else:
        e = np.ones(k)
        t1 = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1])
        lap = sp.kronsum(t1, t1)
        m = (sp.identity(k * k) * 1e-2 + lap).tocsc()
    base = _rss_gb()
    t = time.perf_counter()
    lu = spla.splu(m)
    seconds = time.perf_counter() - t
    rhs = np.ones(m.shape[0])
    t = time.perf_counter()
    lu.solve(rhs)
    solve_s = time.perf_counter() - t
    return {
        "kind": kind,
        "k": k,
        "unknowns": int(m.shape[0]),
        "factor_seconds": seconds,
        "solve_seconds": solve_s,
        "lu_nnz": int(lu.L.nnz + lu.U.nnz),
        "peak_rss_gb": _rss_gb(),
        "rss_before_gb": base,
    }


def global_water() -> dict[str, Any]:
    from eranshahr.data import DataPaths
    from eranshahr.data.sources import Etopo2022
    from eranshahr.data.sources.base import load_raster

    t = time.perf_counter()
    r = load_raster(
        Etopo2022("60s").extract(DataPaths.default(), "elevation", (-180, -90, 180, 90))
    )
    z = np.asarray(r.values).reshape(r.grid.ny, r.grid.nx)
    below0 = z < 0
    below120 = z < -120
    lat = r.grid.south + (np.arange(r.grid.ny) + 0.5) * r.grid.dlat
    return {
        "cells_60s": int(z.size),
        "below_0_60s": int(below0.sum()),
        "below_m120_60s": int(below120.sum()),
        "below_0_60s_outside_80": int(below0[np.abs(lat) > 80].sum()),
        "seconds": time.perf_counter() - t,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sea", default="data/cache/runs/ocean4-domains")
    ap.add_argument("--out", default="data/cache/runs/ocean5-tiles")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    builds = [
        ("whole", 4, 0, a.sea, str(out)),
        ("tiled", 4, 150, a.sea, str(out)),
        ("tiled", 4, 400, a.sea, str(out)),
        ("whole", 16, 0, a.sea, str(out)),
        ("tiled", 16, 40, a.sea, str(out)),
        ("tiled", 16, 100, a.sea, str(out)),
    ]
    res: dict[str, Any] = {"builds": [], "splu": []}
    for task in builds:  # one at a time: clean peaks and timings
        with ProcessPoolExecutor(1, mp_context=ctx) as ex:
            r = ex.submit(build_task, task).result()
        print(r, flush=True)
        res["builds"].append(r)
    for f in (4, 16):
        w = sp.load_npz(out / f"m_whole_{f}_0.npz")
        for b in res["builds"]:
            if b["mode"] == "tiled" and b["factor"] == f:
                t = sp.load_npz(out / f"m_tiled_{f}_{b['tile']}.npz")
                b["matrix_identical"] = bool((w != t).nnz == 0 and w.shape == t.shape)
    splu_tasks: list[tuple[str, int, str]] = [("redsea", 16, str(out)), ("redsea", 4, str(out))]
    for stask in splu_tasks + [("grid", k, str(out)) for k in (500, 1000, 1300)]:
        with ProcessPoolExecutor(1, mp_context=ctx) as ex:
            r = ex.submit(splu_task, stask).result()
        print(r, flush=True)
        res["splu"].append(r)
    res["global_water"] = global_water()
    print(res["global_water"], flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
