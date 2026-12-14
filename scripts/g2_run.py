"""G2 validation (``docs/global.md`` §6 G2): build the global products from the raw files
present (or the cache) and check them.

    uv run python scripts/g2_run.py [--period 0 99] [--out data/cache/runs/g2]

1. :func:`~eranshahr.data.world.build_global_products` with ``missing="skip"``: what is
   built (key, size, time) and what is missing (HYDE: the manual download).
2. CHELSA: the area-weighted global mean of bio01 (all cells, and the cells at or above
   0 m by ETOPO), and the same on a global mesh (icosphere level 6, ~120 km).
3. HYDE (when downloaded): the year-0 world population summed on the grid and projected
   onto the mesh (relative difference, must be < 1e-3).
4. Timing of the global 5' projection weights on the mesh.

Writes ``validation.json`` in ``--out``.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np

from eranshahr.data import DataPaths, GridProjector
from eranshahr.data.grid import GeoRaster, cell_areas
from eranshahr.data.sources.base import load_raster
from eranshahr.data.sources.hyde import check_files
from eranshahr.data.world import GlobalDataConfig, build_global_products
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.sphere import icosphere
from eranshahr.space.sphere import R_Q


def _area_mean(r: GeoRaster, index: int, mask: Any = None) -> tuple[float, float]:
    """Area-weighted mean of slice ``index`` and the share of the sphere it covers."""
    g = r.grid
    v = r.values[index].astype(np.float64)
    w = cell_areas(g.south, g.dlat, g.ny, g.dlon)[:, None] * np.isfinite(v)
    if mask is not None:
        w = w * mask
    return float(np.nansum(v * w) / w.sum()), float(w.sum() / (4 * math.pi * R_Q**2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--period", nargs=2, type=float, default=(0.0, 99.0))
    parser.add_argument("--out", type=Path, default=Path("data/cache/runs/g2"))
    parser.add_argument("--level", type=int, default=6, help="icosphere level of the mesh")
    args = parser.parse_args()
    paths = DataPaths.default()
    report: dict[str, Any] = {"period": list(args.period)}

    # 1. the products
    t0 = time.perf_counter()
    stamps: dict[str, float] = {}

    def progress(name: str) -> None:
        stamps[name] = time.perf_counter()
        print(f"[{time.perf_counter() - t0:7.1f}s] {name}", flush=True)

    config = GlobalDataConfig(period=(args.period[0], args.period[1]))
    built = build_global_products(paths, config, missing="skip", progress=progress)
    report["products"] = {
        name: {
            "key": p.key,
            "bytes": p.path.stat().st_size,
            "provenance": p.provenance,
            "licence": p.licence.spdx,
        }
        for name, p in sorted(built.products.items())
    }
    report["missing"] = {k: v.splitlines()[0] for k, v in built.missing.items()}
    report["build_seconds"] = time.perf_counter() - t0
    report["hyde_files_differing"] = check_files(paths, sha256=False)
    for name, info in report["products"].items():
        print(f"  {name:32s} {info['key']} {info['bytes'] / 1e6:9.1f} MB  {info['licence']}")
    for name, why in report["missing"].items():
        print(f"  {name:32s} MISSING: {why}")

    # 2. CHELSA global mean temperature
    mesh = icosphere(args.level)
    report["mesh"] = {"level": args.level, "nodes": mesh.n_nodes}
    if "temperature" in built.products:
        temp = load_raster(built.products["temperature"])
        assert temp.times is not None
        means: dict[str, Any] = {}
        for k, year in enumerate(temp.times):
            mean, covered = _area_mean(temp, k)
            means[f"{year:g}"] = {"all": mean, "covered_share": covered}
        if "elevation" in built.products:
            elev = load_raster(built.products["elevation"])
            g = temp.grid
            lon = g.west + g.dlon * (np.arange(g.nx) + 0.5)
            lat = g.south + g.dlat * (np.arange(g.ny) + 0.5)
            glon, glat = np.meshgrid(lon, lat)
            z = elev.sample(np.column_stack([glon.ravel(), glat.ravel()])).reshape(glon.shape)
            land = z >= 0
            for k, year in enumerate(temp.times):
                means[f"{year:g}"]["land"] = _area_mean(temp, k, land)[0]
        t = time.perf_counter()
        projector = GridProjector.build(mesh, None, temp.grid, method="centres")  # type: ignore[arg-type]
        build_s = time.perf_counter() - t
        # nodes without data (CHELSA stops at 84 N) are marked and left out of the mean
        mark = -1e30
        values = projector.project(temp.values[0], density=False, fill=mark).values
        has_data = values > mark / 2
        mass = lumped_mass_vector(mesh)
        means[f"{temp.times[0]:g}"]["mesh"] = float(
            (values * mass)[has_data].sum() / mass[has_data].sum()
        )
        means[f"{temp.times[0]:g}"]["mesh_nodes_without_data"] = int((~has_data).sum())
        report["chelsa_mean_temperature"] = means
        report["projector_5min_chelsa"] = {
            "cells": int(temp.grid.nx * temp.grid.ny),
            "build_seconds": build_s,
        }
        print("CHELSA bio01 global means:", json.dumps(means, indent=1))
        print(f"projector build (CHELSA 5', {temp.grid.nx}x{temp.grid.ny}): {build_s:.1f}s")

    # 3. HYDE year-0 world population
    if "population_density" in built.products:
        pop = load_raster(built.products["population_density"])
        assert pop.times is not None
        k = pop.times.index(0.0)
        values = np.nan_to_num(pop.values[k].astype(np.float64))
        areas = cell_areas(pop.grid.south, pop.grid.dlat, pop.grid.ny, pop.grid.dlon)[:, None]
        persons = float((values * areas).sum())
        t = time.perf_counter()
        projector = GridProjector.build(mesh, None, pop.grid, method="centres")  # type: ignore[arg-type]
        build_s = time.perf_counter() - t
        on_mesh = projector.project(values, density=True, fill=0.0).integrate()
        rel = abs(on_mesh - persons) / persons
        report["hyde_year0"] = {
            "grid_persons": persons,
            "mesh_persons": on_mesh,
            "relative_difference": rel,
            "projector_build_seconds": build_s,
            "pass": rel < 1e-3,
        }
        print(f"HYDE 0 CE: grid {persons:.6e}, mesh {on_mesh:.6e}, rel {rel:.2e}")
    else:
        report["hyde_year0"] = {"blocked": "HYDE 3.5 not downloaded (manual, docs/global.md 3.3)"}
        print("HYDE 0 CE: blocked (manual download)")

    report["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "validation.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(f"wrote {args.out / 'validation.json'}")


if __name__ == "__main__":
    main()
