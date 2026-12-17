"""Tiled = untiled on real domains (owner approval 2026-12-18, task 3): the Red Sea +
Gulf of Aden and the Lombok wide area.

    uv run python scripts/ocean6_tiles_check.py [--out data/cache/runs/ocean6-tiles-check]
        [--workers 2]

1. Sea domain: :func:`~eranshahr.ocean.domain.sea_domain` on the whole 15" wide area
   against :func:`~eranshahr.ocean.tiles.tiled_sea_domain` (600 x 600 fine-cell tiles)
   at 0 and -120 m: the masks must be identical.
2. Reference fit, coast terms and correction on the whole domain at 1' (factor 4) and
   0 / -120 m: the step-3 pipeline (``build_water_grid`` + ``ReferenceFiller`` +
   ``CorrectionOperator``) against the tiled one (``build_tiled_system``, 150 x 150
   computation-cell tiles, ``TiledReference``, ``resolved_matrix``) for ell = 50, 200,
   500 km and months 1 and 8: the matrices bit for bit, the right-hand sides and the
   solutions to a relative tolerance set before running (1e-10), and time and peak
   memory of each (separate processes).

Outputs (``results.json``, ``tables.md``) go to ``--out`` (``data/cache``, not
committed).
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
import scipy.sparse.linalg as spla  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.sources.base import load_raster  # noqa: E402
from eranshahr.data.sources.etopo import Etopo2022  # noqa: E402
from eranshahr.data.sources.glorys import Glorys12Climatology, load_currents  # noqa: E402
from eranshahr.ocean import (  # noqa: E402
    Boundary,
    CorrectionOperator,
    SphericalGeometry,
    build_water_grid,
    sample_reference,
)
from eranshahr.ocean.domain import sea_domain  # noqa: E402
from eranshahr.ocean.fill import ReferenceFiller  # noqa: E402
from eranshahr.ocean.tiles import (  # noqa: E402
    ReferenceSampler,
    TiledReference,
    build_tiled_system,
    resolved_matrix,
    tiled_sea_domain,
)

TOL = 1e-10
LEVELS = (0.0, -120.0)
ELLS_KM = (50.0, 200.0, 500.0)
MONTHS = (1, 8)
FACTOR = 4
TILE = (150, 150)
SEA_TILE = (600, 600)
REGIONS: dict[str, dict[str, Any]] = {
    "red-sea": {
        "wide": (32.0, 8.0, 52.0, 30.0),
        "seed": (50.0, 13.0),
        "sea": "data/cache/runs/ocean4-domains",
        "reference": ("red-sea-aden", (32.0, 8.0, 52.0, 30.0)),
    },
    "lombok": {
        "wide": (105.0, -15.0, 135.0, 0.0),
        "seed": (110.0, -12.0),
        "sea": "data/cache/runs/ocean5-lombok",
        "reference": ("global", (105.0, -15.0, 135.0, 0.0)),
    },
}


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def sea_task(args: tuple[str, str]) -> dict[str, Any]:
    region, mode = args
    cfg = REGIONS[region]
    raster = load_raster(Etopo2022().extract(DataPaths.default(), "elevation", cfg["wide"]))
    grid, z = (
        raster.grid,
        np.asarray(raster.values, dtype=np.float64).reshape(raster.grid.ny, raster.grid.nx),
    )
    base = _rss()
    out: dict[str, Any] = {"region": region, "mode": mode, "shape": list(z.shape), "levels": {}}
    sj = int((cfg["seed"][1] - grid.south) / grid.dlat)
    si = int((cfg["seed"][0] - grid.west) / grid.dlon)
    for level in LEVELS:
        t = time.perf_counter()
        if mode == "whole":
            sea = sea_domain(grid, z, level, cfg["seed"]).sea
        else:
            below = np.isfinite(z) & (z < level)

            def read(r0: int, r1: int, c0: int, c1: int, b: Any = below) -> Any:
                return b[r0:r1, c0:c1]

            sea = tiled_sea_domain(read, z.shape, (sj, si), SEA_TILE)
        out["levels"][str(int(level))] = {
            "seconds": time.perf_counter() - t,
            "sea_cells": int(sea.sum()),
            "hash": __import__("hashlib").sha256(np.packbits(sea).tobytes()).hexdigest(),
        }
    out["peak_rss_gb"] = _rss()
    out["base_rss_gb"] = base
    return out


def _load(region: str, level: float) -> tuple[np.ndarray, np.ndarray, SphericalGeometry]:
    d = np.load(Path(REGIONS[region]["sea"]) / f"sea_whole_{int(level)}.npz")
    modern = np.load(Path(REGIONS[region]["sea"]) / "sea_whole_0.npz")["sea"]
    west, south, dlon, dlat = (float(x) for x in d["grid"])
    sea = d["sea"]
    ny, nx = (sea.shape[0] // 16) * 16, (sea.shape[1] // 16) * 16
    return sea[:ny, :nx], modern[:ny, :nx], SphericalGeometry(west, south, dlon, dlat)


def solve_task(args: tuple[str, float, str, str]) -> dict[str, Any]:
    region, level, mode, out_dir = args
    sea, modern, geo = _load(region, level)
    name, bbox = REGIONS[region]["reference"]
    ref = load_currents(Glorys12Climatology(name).extract(DataPaths.default(), "currents", bbox))
    t0 = time.perf_counter()
    timing: dict[str, float] = {}
    phis: dict[str, np.ndarray] = {}
    rhs: dict[str, np.ndarray] = {}
    if mode == "whole":
        lon_c, lat_c = geo.centres(*sea.shape)
        t = time.perf_counter()
        grid = build_water_grid(sea, geo, factor=FACTOR, boundary=Boundary())
        u1, v1, valid1 = sample_reference(ref, 1, lon_c, lat_c)
        filler = ReferenceFiller(grid, valid1, modern)
        resolved = filler.fill(u1, v1).resolved_water
        g2 = build_water_grid(resolved, geo, factor=FACTOR, boundary=Boundary())
        timing["build"] = time.perf_counter() - t
        n = g2.n
        ops = {}
        t = time.perf_counter()
        for e in ELLS_KM:
            ops[e] = CorrectionOperator(g2, e * 1e3)
        timing["factorise"] = time.perf_counter() - t
        timing["months"] = 0.0
        for m in MONTHS:
            t = time.perf_counter()
            u, v, _ = sample_reference(ref, m, lon_c, lat_c)
            q = filler.fill(u, v)
            u0, v0 = np.nan_to_num(q.u), np.nan_to_num(q.v)
            for e, op in ops.items():
                rhs[f"{m}|{int(e)}"] = op.rhs(u0, v0)
                phis[f"{m}|{int(e)}"] = op.solve(u0, v0).phi
            timing["months"] += time.perf_counter() - t
        matrices = {e: ops[e].matrix for e in ELLS_KM}
    else:
        t = time.perf_counter()
        system, terms = build_tiled_system(
            lambda r0, r1, c0, c1: sea[r0:r1, c0:c1],
            lambda r0, r1, c0, c1: modern[r0:r1, c0:c1],
            sea.shape,
            geo,
            FACTOR,
            TILE,
            ReferenceSampler.of(ref, 1),
        )
        tr = TiledReference(system, terms)
        timing["build"] = time.perf_counter() - t
        n = int(tr.resolved.sum())
        t = time.perf_counter()
        matrices = {e: resolved_matrix(system, tr.resolved, e * 1e3) for e in ELLS_KM}
        lus = {e: spla.splu(mat) for e, mat in matrices.items()}
        timing["factorise"] = time.perf_counter() - t
        timing["months"] = 0.0
        for m in MONTHS:
            t = time.perf_counter()
            k = ref.index(m)
            us, vs = ref.u[k].ravel(), ref.v[k].ravel()
            cval = tr.fill(us, vs)
            s = tr.coast_sum(us, vs, cval)[tr.resolved]
            for e in ELLS_KM:
                b = -((e * 1e3) ** 2) * s
                rhs[f"{m}|{int(e)}"] = b
                phis[f"{m}|{int(e)}"] = lus[e].solve(b)
            timing["months"] += time.perf_counter() - t
        timing["tiles"] = float(system.stats["tiles"])
    stem = Path(out_dir) / f"{region}_{int(level)}_{mode}"
    arrays: dict[str, Any] = {f"phi_{k}": v for k, v in phis.items()}
    arrays.update({f"rhs_{k}": v for k, v in rhs.items()})
    np.savez(str(stem) + ".npz", **arrays)
    for e, mat in matrices.items():
        mat = mat.tocsc()
        mat.sort_indices()
        np.savez(f"{stem}_A{int(e)}.npz", data=mat.data, indices=mat.indices, indptr=mat.indptr)
    return {
        "region": region,
        "level": level,
        "mode": mode,
        "unknowns": n,
        "timing": timing,
        "total_s": time.perf_counter() - t0,
        "peak_rss_gb": _rss(),
    }


def compare(out: Path, region: str, level: float) -> dict[str, Any]:
    a = np.load(out / f"{region}_{int(level)}_whole.npz")
    b = np.load(out / f"{region}_{int(level)}_tiled.npz")
    res: dict[str, Any] = {"phi_rel": {}, "rhs_rel": {}, "matrix_identical": {}}
    for k in a.files:
        x, y = a[k], b[k]
        rel = float(np.abs(x - y).max() / max(np.abs(x).max(), 1e-300))
        res["phi_rel" if k.startswith("phi") else "rhs_rel"][k[4:]] = rel
    for e in ELLS_KM:
        ma = np.load(out / f"{region}_{int(level)}_whole_A{int(e)}.npz")
        mb = np.load(out / f"{region}_{int(level)}_tiled_A{int(e)}.npz")
        res["matrix_identical"][str(int(e))] = all(
            np.array_equal(ma[k], mb[k]) for k in ("data", "indices", "indptr")
        )
    worst = max(max(res["phi_rel"].values()), max(res["rhs_rel"].values()))
    res["within_tolerance"] = worst <= TOL
    res["worst_rel"] = worst
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/cache/runs/ocean6-tiles-check")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    results: dict[str, Any] = {"tolerance": TOL, "sea": [], "solve": [], "compare": {}}
    with ProcessPoolExecutor(a.workers, mp_context=ctx, max_tasks_per_child=1) as ex:
        sea_tasks = [(r, m) for r in REGIONS for m in ("whole", "tiled")]
        for r in ex.map(sea_task, sea_tasks):
            print("sea", r["region"], r["mode"], f"{r['peak_rss_gb']:.2f} GB", flush=True)
            results["sea"].append(r)
        tasks = [(r, lv, m, str(out)) for r in REGIONS for lv in LEVELS for m in ("whole", "tiled")]
        for r in ex.map(solve_task, tasks):
            print(r["region"], r["level"], r["mode"], f"{r['total_s']:.0f}s", flush=True)
            results["solve"].append(r)
    for reg in REGIONS:
        for lv in LEVELS:
            results["compare"][f"{reg}|{int(lv)}"] = compare(out, reg, lv)
    sea_ok = {}
    for reg in REGIONS:
        w = next(x for x in results["sea"] if x["region"] == reg and x["mode"] == "whole")
        t = next(x for x in results["sea"] if x["region"] == reg and x["mode"] == "tiled")
        sea_ok[reg] = {lv: w["levels"][lv]["hash"] == t["levels"][lv]["hash"] for lv in w["levels"]}
    results["sea_identical"] = sea_ok
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps({"sea_identical": sea_ok, "compare": results["compare"]}, indent=1))


if __name__ == "__main__":
    main()
