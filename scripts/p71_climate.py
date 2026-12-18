"""P7-1 palaeoclimate (``docs/palaeoclimate.md``): project Beyer et al. (2020) onto the
meshes, sample it, and set its t = 0 values beside CHELSA (G4) on the WORLD mesh.

    uv run python scripts/p71_climate.py project    # project onto WORLD and P7 (cached)
    uv run python scripts/p71_climate.py sample     # points and global curves over 120 kyr
    uv run python scripts/p71_climate.py compare    # t = 0 against CHELSA on WORLD

Outputs (JSON) in ``data/cache/runs/p7-climate/`` (not committed). Nothing here is used
by any scenario. The comparison reports differences only: nothing is corrected or fitted.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.palaeoclimate import (  # noqa: E402
    BEYER_LAND,
    NPP_BIOME4,
    NPP_MIAMI,
    MiamiNppLayer,
    Palaeoclimate,
    build_palaeoclimate,
)
from eranshahr.space.sphere import unit_to_lonlat  # noqa: E402

OUT_DIR = "runs/p7-climate"
CLIMATE = (
    "temperature",
    "precipitation",
    "precipitation_warmest_quarter",
    "precipitation_coldest_quarter",
)
POINTS = {
    "London": (0.0, 51.5),
    "Paris basin": (2.5, 48.5),
    "Sahara (Hoggar)": (5.5, 23.0),
    "Ethiopian highlands": (39.0, 9.0),
    "Levant": (35.5, 32.0),
    "Mesopotamia": (44.5, 32.5),
    "Ganges": (82.0, 25.5),
    "Beringia (Chukotka)": (175.0, 66.0),
    "Hudson Bay lowland": (-85.0, 55.0),
    "Scandinavia": (16.0, 63.0),
    "Sunda shelf": (107.0, 4.0),
    "Sahul (Arafura)": (135.0, -9.5),
    "Amazon": (-60.0, -3.0),
    "Greenland": (-42.0, 72.0),
}
YEARS = (-120_000, -100_000, -80_000, -60_000, -40_000, -21_000, -12_000, -9_000, -6_000, 0, 1950)


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def _write(paths: DataPaths, name: str, obj: Any) -> None:
    d = paths.cache_dir(OUT_DIR)
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")
    print(f"wrote {p}")


def _inputs(paths: DataPaths) -> dict[str, Any]:
    from eranshahr.data.landmask import land_fraction_raster
    from eranshahr.data.sources.etopo import Etopo2022
    from eranshahr.data.sources.naturalearth import NaturalEarth
    from eranshahr.data.terrain import WORLD_BBOX

    ne = NaturalEarth()
    return {
        "land_fraction": land_fraction_raster(paths, WORLD_BBOX, source=ne),
        "land": ne.extract(paths, "land", WORLD_BBOX),
        "elevation": Etopo2022("60s").extract(paths, "elevation", WORLD_BBOX, aggregate=5),
    }


def mesh(paths: DataPaths, which: str) -> tuple[Any, Path]:
    from eranshahr.data.world_area import P7_WORLD, WORLD, build_world_mesh

    p = _inputs(paths)
    config = P7_WORLD if which == "p7" else WORLD
    return build_world_mesh(
        config, p["land_fraction"], p["land"], paths, elevation=p["elevation"], progress=print
    )


def climate(paths: DataPaths, which: str) -> tuple[Palaeoclimate, Path]:
    m, path = mesh(paths, which)
    return build_palaeoclimate(m, path.stem, paths), path


def cmd_project(paths: DataPaths) -> None:
    out: dict[str, Any] = {}
    for which in ("world", "p7"):
        t0 = time.perf_counter()
        pc, path = climate(paths, which)
        out[which] = {
            "mesh": path.name,
            "nodes": pc.mesh.n_nodes,
            "slices": len(pc.times),
            "first_last_year": [float(pc.times[0]), float(pc.times[-1])],
            "keys": dict(pc.keys),
            "filled_nodes_min_max": {k: [int(v.min()), int(v.max())] for k, v in pc.filled.items()},
            "seconds": round(time.perf_counter() - t0, 1),
            "rss_gb": round(_rss(), 2),
        }
        print(which, out[which])
    _write(paths, "project.json", out)


def cmd_sample(paths: DataPaths) -> None:
    pc, _ = climate(paths, "p7")
    lonlat = np.array(list(POINTS.values()))
    pts: dict[str, Any] = {}
    for year in YEARS:
        row = {}
        for name in ("temperature", "precipitation", "ice_fraction", NPP_MIAMI, NPP_BIOME4):
            vals = pc.sample(name, year, lonlat)
            row[name] = {k: round(float(v), 3) for k, v in zip(POINTS, vals, strict=True)}
        pts[str(year)] = row
    # global curves on the P7 mesh, weighted by node area x Beyer's land share of the
    # slice (north of 60S: the grid's extent)
    from eranshahr.mesh.assembly import lumped_mass_vector

    area = lumped_mass_vector(pc.mesh) * (unit_to_lonlat(pc.mesh.nodes)[:, 1] > -60.0)
    curve = []
    for year in [*range(-120_000, -21_000, 2000), *range(-21_000, 1, 1000), 1950]:
        w = area * pc.at(BEYER_LAND, year)
        ice = pc.at("ice_fraction", year)
        curve.append(
            {
                "year": year,
                "land_area_mkm2": float(w.sum() / 1e12),
                "land_temperature_mean": float((w * pc.at("temperature", year)).sum() / w.sum()),
                "land_precipitation_mean": float(
                    (w * pc.at("precipitation", year)).sum() / w.sum()
                ),
                "ice_area_mkm2": float((w * ice).sum() / 1e12),
            }
        )
    filled = {k: v.tolist() for k, v in pc.filled.items()}
    _write(paths, "sample.json", {"points": pts, "curve": curve, "filled_per_slice": filled})


def _stats(d: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    return {
        "n": len(d),
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "mae": float(np.abs(d).mean()),
        "rmse": float(np.sqrt((d**2).mean())),
        "p05_diff": float(np.percentile(d, 5)),
        "p95_diff": float(np.percentile(d, 95)),
        "r": float(np.corrcoef(a, b)[0, 1]),
    }


def cmd_compare(paths: DataPaths) -> None:
    from eranshahr.data.world import GlobalDataConfig
    from eranshahr.data.world_area import WorldAreaConfig, build_world_area
    from eranshahr.layers.layerset import LayerSet

    layers = (*CLIMATE, "land_fraction")
    cfg = WorldAreaConfig(layers=layers, data=GlobalDataConfig(hyde_layers=()))
    area = build_world_area(cfg, paths, missing="skip", progress=print)
    pc = build_palaeoclimate(area.mesh, area.mesh_path.stem, paths)
    nodes = area.mesh.nodes
    ll = unit_to_lonlat(nodes)
    lat = ll[:, 1]
    lf = area.layers["land_fraction"].values(0.0, nodes)
    land = (lf >= 0.5) & (lat > -60.0)
    ice_now = pc.at("ice_fraction", 1950.0)
    groups = {
        "land": land,
        "land_ice_free": land & (ice_now < 0.5),
        "tropics |lat|<23.5": land & (np.abs(lat) < 23.5) & (ice_now < 0.5),
        "mid 23.5-50": land & (np.abs(lat) >= 23.5) & (np.abs(lat) < 50) & (ice_now < 0.5),
        "high >=50": land & (np.abs(lat) >= 50) & (ice_now < 0.5),
    }
    out: dict[str, Any] = {
        "mesh": area.mesh_path.name,
        "chelsa_times": [float(x) for x in area.layers["temperature"].times],  # type: ignore[attr-defined]
        "beyer_slices_around_0": [float(x) for x in pc.times[-3:]],
        "notes": (
            "B - C: Beyer minus CHELSA at the nodes; CHELSA at t=0 is its 50 CE slice "
            "(clamped); Beyer at t=0 is interpolated between -50 (2 ka) and 1950 (0 ka); "
            "Beyer 0 ka is its present slice. No correction or fitting."
        ),
        "ice_nodes_0ka": int((land & (ice_now >= 0.5)).sum()),
    }
    chelsa = {n: area.layers[n].values(0.0, nodes) for n in CLIMATE}
    # the same Miami layer on the CHELSA climate
    chelsa_set = LayerSet.of(
        area.layers["temperature"], area.layers["precipitation"], MiamiNppLayer()
    )
    chelsa_npp = chelsa_set[NPP_MIAMI].values(0.0, nodes)
    for label, year in (("beyer_t0", 0.0), ("beyer_0ka", 1950.0)):
        res: dict[str, Any] = {}
        beyer = {n: pc.at(n, year) for n in CLIMATE}
        beyer["npp_miami"] = pc.at(NPP_MIAMI, year)
        chel = {**chelsa, "npp_miami": chelsa_npp}
        for name in (*CLIMATE, "npp_miami"):
            res[name] = {}
            for g, mask in groups.items():
                a, b = beyer[name][mask], chel[name][mask]
                s = _stats(a - b, a, b)
                if name != "temperature":
                    pos = (a > 0) & (b > 0)
                    s["median_ratio"] = (
                        float(np.median(a[pos] / b[pos])) if pos.any() else float("nan")
                    )
                res[name][g] = s
        # the hunter's NPP ramps (G4: 0.1 and 1.5 kg DM m-2 yr-1): share of nodes below each
        m = groups["land_ice_free"]
        res["npp_miami_share_below"] = {
            f"{thr}": {
                "beyer": float((beyer["npp_miami"][m] < thr).mean()),
                "chelsa": float((chelsa_npp[m] < thr).mean()),
            }
            for thr in (0.1, 0.5, 1.5)
        }
        out[label] = res
    # Beyer's own NPP (BIOME4, g C) against the Miami NPP of Beyer's climate (kg DM)
    m = groups["land_ice_free"]
    b4 = pc.at(NPP_BIOME4, 1950.0)[m]
    mi = pc.at(NPP_MIAMI, 1950.0)[m]
    pos = b4 > 0
    out["biome4_vs_miami_0ka"] = {
        "median_miami_kgDM_over_biome4_kgC": float(np.median(mi[pos] / (b4[pos] / 1000.0))),
        "r": float(np.corrcoef(mi, b4)[0, 1]),
        "share_biome4_zero": float((~pos).mean()),
    }
    # the largest temperature differences (where)
    d = pc.at("temperature", 0.0) - chelsa["temperature"]
    idx = np.flatnonzero(groups["land_ice_free"])
    worst = idx[np.argsort(-np.abs(d[idx]))[:15]]
    out["largest_temperature_diffs"] = [
        {"lon": round(float(ll[k, 0]), 2), "lat": round(float(ll[k, 1]), 2), "diff": float(d[k])}
        for k in worst
    ]
    dp = np.log10(
        np.maximum(pc.at("precipitation", 0.0), 1.0) / np.maximum(chelsa["precipitation"], 1.0)
    )
    worstp = idx[np.argsort(-np.abs(dp[idx]))[:15]]
    out["largest_precipitation_log10_ratios"] = [
        {"lon": round(float(ll[k, 0]), 2), "lat": round(float(ll[k, 1]), 2), "log10": float(dp[k])}
        for k in worstp
    ]
    _write(paths, "compare.json", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["project", "sample", "compare"])
    args = ap.parse_args()
    paths = DataPaths.default()
    {"project": cmd_project, "sample": cmd_sample, "compare": cmd_compare}[args.cmd](paths)


if __name__ == "__main__":
    main()
