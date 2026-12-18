"""The sea-level stage S0 (``docs/sea-level.md``): build and measure its pieces.

    uv run python scripts/s0_sealevel.py curve      # the curve: summary, total variation
    uv run python scripts/s0_sealevel.py mesh       # the P7 mesh (node counts vs WORLD)
    uv run python scripts/s0_sealevel.py tables     # per-level tables on the P7 mesh
    uv run python scripts/s0_sealevel.py events     # coastline events -120 kyr .. 0
    uv run python scripts/s0_sealevel.py straits    # straits and land bridges (15" and 60")
    uv run python scripts/s0_sealevel.py currents   # era-current level use
    uv run python scripts/s0_sealevel.py rebuild    # time to rebuild at an event

Outputs (JSON and Markdown) in ``data/cache/runs/s0-sealevel/`` (not committed); the
tables in ``data/cache/sealevel/``. Nothing here is used by any scenario.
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
from eranshahr.data.cache import cache_key  # noqa: E402
from eranshahr.data.sources.spratt import SprattLisiecki2016  # noqa: E402
from eranshahr.sealevel.curve import SeaLevelCurve, SeaLevelOptions, spratt_curve  # noqa: E402

OUT_DIR = "runs/s0-sealevel"
YEARS = (-120_000, 0)


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def _out(paths: DataPaths) -> Path:
    d = paths.cache_dir(OUT_DIR)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write(paths: DataPaths, name: str, obj: Any) -> None:
    p = _out(paths) / name
    p.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")
    print(f"wrote {p}")


def curve(paths: DataPaths, options: SeaLevelOptions | None = None) -> SeaLevelCurve:
    src = SprattLisiecki2016()
    src.fetch(paths)
    return spratt_curve(src.extract(paths, "stack"), options)


# ---------------------------------------------------------------------- curve


def cmd_curve(paths: DataPaths) -> None:
    out: dict[str, Any] = {}
    for name, opt in {
        "default": SeaLevelOptions(),
        "raw": SeaLevelOptions(late_holocene="raw"),
        "long": SeaLevelOptions(record="long"),
        "plus1sigma": SeaLevelOptions(sigma_shift=1.0),
        "minus1sigma": SeaLevelOptions(sigma_shift=-1.0),
    }.items():
        c = curve(paths, opt)
        t = np.arange(YEARS[0], YEARS[1] + 1)
        sl = c.at_year(t)
        k = int(np.argmin(sl))
        out[name] = {
            "detail": c.detail,
            "level_at": {
                str(y): float(c(y)) for y in (-120000, -100000, -50000, -21000, -10000, 0)
            },
            "min": [float(sl[k]), int(t[k])],
            "max": [float(sl.max()), int(t[int(np.argmax(sl))])],
            "total_variation_m": c.total_variation(*YEARS),
            "sigma_range_m": [
                float(c.sigma_at_age(1950 - t).min()),
                float(c.sigma_at_age(1950 - t).max()),
            ],
            "step_crossings_1m": int(np.sum(np.diff(np.floor(sl)) != 0)),
            "step_crossings_2m": int(np.sum(np.diff(np.floor(sl / 2)) != 0)),
            "max_rate_m_per_century": float(np.max(np.abs(sl[100:] - sl[:-100]))),
        }
        print(name, json.dumps(out[name]))
    _write(paths, "curve.json", out)


# ---------------------------------------------------------------------- mesh


def p7_area_inputs(paths: DataPaths) -> dict[str, Any]:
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


def p7_mesh(paths: DataPaths) -> tuple[Any, Path]:
    from eranshahr.data.world_area import P7_WORLD, build_world_mesh

    p = p7_area_inputs(paths)
    return build_world_mesh(
        P7_WORLD, p["land_fraction"], p["land"], paths, elevation=p["elevation"], progress=print
    )


def _lookup(raster: Any, lonlat: np.ndarray) -> np.ndarray:
    """Nearest-cell values of a static global raster at lon/lat points."""
    g = raster.grid
    i = np.floor(np.mod(lonlat[:, 0] - g.west, 360.0) / g.dlon).astype(np.int64)
    j = np.clip(np.floor((lonlat[:, 1] - g.south) / g.dlat).astype(np.int64), 0, g.ny - 1)
    out: np.ndarray = np.asarray(raster.values[0])[j, np.clip(i, 0, g.nx - 1)]
    return out


def cmd_mesh(paths: DataPaths) -> None:
    from eranshahr.data.sources.base import load_raster
    from eranshahr.data.world_area import WORLD, build_world_mesh
    from eranshahr.mesh.scvt import mesh_quality
    from eranshahr.space.sphere import unit_to_lonlat

    p = p7_area_inputs(paths)
    t0 = time.perf_counter()
    mesh, path = p7_mesh(paths)
    secs = time.perf_counter() - t0
    world, wpath = build_world_mesh(WORLD, p["land_fraction"], p["land"], paths)
    q = mesh_quality(mesh)
    elev = load_raster(p["elevation"])
    lf = load_raster(p["land_fraction"])

    def counts(m: Any) -> dict[str, int]:
        ll = unit_to_lonlat(np.asarray(m.nodes))
        z = _lookup(elev, ll)
        land = np.nan_to_num(_lookup(lf, ll)) >= 0.5
        shelf = ~land & np.isfinite(z) & (z >= -150.0)
        return {
            "nodes": int(m.n_nodes),
            "triangles": int(m.n_triangles),
            "land_nodes_ne": int(land.sum()),
            "shelf_nodes_above_-150m": int(shelf.sum()),
            "land_candidate_nodes": int((land | shelf).sum()),
            "south_of_60S": int((ll[:, 1] < -60).sum()),
        }

    out = {
        "p7": {**counts(mesh), "file": path.name, "build_s": secs, "rss_gb": _rss()},
        "world": {**counts(world), "file": wpath.name},
        "p7_quality": {
            "min_angle_deg": q.min_angle_deg,
            "angle_p01_deg": q.angle_p01_deg,
            "aspect_median": q.aspect_median,
            "aspect_p99": q.aspect_p99,
            "aspect_max": q.aspect_max,
            "edge_km_p01_p50_p99": list(q.edge_km),
        },
    }
    print(json.dumps(out, indent=1))
    _write(paths, "mesh.json", out)


# ---------------------------------------------------------------------- tables


def etopo60(periodic: bool = True) -> Any:
    import rasterio

    from eranshahr.data.sources.etopo import ETOPO_60S_FILE
    from eranshahr.sealevel.tables import BedGrid

    path = DataPaths.default().raw_dir("etopo", ETOPO_60S_FILE)
    with rasterio.open(path) as ds:
        t = ds.transform
        if (ds.width, ds.height) != (21600, 10800) or abs(t.c + 180) > 1e-9 or abs(t.f - 90) > 1e-9:
            raise ValueError(f"unexpected 60s file {ds.width}x{ds.height} {t}")
        z = ds.read(1)[::-1].astype(np.float32, copy=False)
        nd = ds.nodata
    if nd is not None and np.any(z == nd):
        raise ValueError("the 60s file has nodata cells")
    return BedGrid(np.ascontiguousarray(z), -180.0, -90.0, 1.0 / 60.0, periodic)


def table_path(paths: DataPaths, mesh_path: Path, block: int) -> tuple[Path, dict[str, Any]]:
    from eranshahr.data.sources.etopo import ETOPO_60S_FILE
    from eranshahr.sealevel.tables import MARGINAL_SEAS, OCEAN_SEED, TABLE_LEVELS, TABLE_VERSION

    spec: dict[str, Any] = {
        "kind": "sea-level-table",
        "version": TABLE_VERSION,
        "mesh": mesh_path.stem,
        "bed": {"source": "etopo", "file": ETOPO_60S_FILE, "size": 465_969_062},
        "levels": [TABLE_LEVELS[0], TABLE_LEVELS[-1]],
        "seed": list(OCEAN_SEED),
        "former_seeds": {k: list(v) for k, v in MARGINAL_SEAS.items()},
        "block": block,
        "rules": "ocean: bed<L 4-conn to seed, periodic; detached: bed<L & ocean at 0 m; "
        "land 8-conn; node = nearest to block centre; component = dominant fine land",
    }
    d = paths.cache_dir("sealevel")
    return d / f"table-{cache_key(spec)}.npz", spec


def load_table(paths: DataPaths) -> Any:
    from eranshahr.sealevel.tables import SeaLevelTable

    _mesh, mpath = p7_mesh(paths)
    path, _spec = table_path(paths, mpath, 5)
    return SeaLevelTable.load(path)


def cmd_tables(paths: DataPaths) -> None:
    from eranshahr.sealevel.tables import TABLE_LEVELS, NodeMap, build_table

    mesh, mpath = p7_mesh(paths)
    path, spec = table_path(paths, mpath, 5)
    if path.is_file():
        print(f"cached: {path}")
        return
    t0 = time.perf_counter()
    grid = etopo60()
    t_read = time.perf_counter() - t0
    t0 = time.perf_counter()
    nodes = NodeMap.build(grid, np.asarray(mesh.nodes), 5)
    t_map = time.perf_counter() - t0
    t0 = time.perf_counter()
    table = build_table(grid, nodes, TABLE_LEVELS, spec=spec, progress=print)
    t_build = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    table.save(path)
    size = path.stat().st_size
    out = {
        "file": str(path),
        "bytes": size,
        "levels": len(table.levels),
        "nodes": table.n_nodes,
        "read_s": t_read,
        "node_map_s": t_map,
        "build_s": t_build,
        "per_level_s": [float(table.seconds.min()), float(np.median(table.seconds)),
                        float(table.seconds.max())],
        "rss_gb": _rss(),
    }  # fmt: skip
    print(json.dumps(out, indent=1))
    _write(paths, "tables.json", out)


# ---------------------------------------------------------------------- events


def cmd_events(paths: DataPaths) -> None:
    from eranshahr.sealevel.events import coastline_events, step_changes

    table = load_table(paths)
    c = curve(paths)
    out: dict[str, Any] = {}
    for min_land in (0.0, 0.01, 0.1, 0.5):
        t0 = time.perf_counter()
        ch = step_changes(table, min_land)
        ev = coastline_events(c, table, YEARS, min_land=min_land, changes=ch)
        secs = time.perf_counter() - t0
        k0, k120 = table.index(0), table.index(-120)
        land0 = table.land_nodes(0, min_land)
        land120 = table.land_nodes(-120, min_land)
        comp_steps = sorted(lv for lv, x in ch.items() if x.components)
        out[str(min_land)] = {
            **ev.count(),
            "levels_with_component_change": len(comp_steps),
            "levels_with_land_set_change": sum(1 for x in ch.values() if x.land_set),
            "land_nodes_0m": int(land0.sum()),
            "land_nodes_-120m": int(land120.sum()),
            "components_0m": len(np.unique(table.component[k0][land0])),
            "components_-120m": len(np.unique(table.component[k120][land120])),
            "seconds": secs,
            "first_events": ev.year[:5].tolist(),
        }
        print(min_land, json.dumps(out[str(min_land)]))
    _write(paths, "events.json", out)


# ---------------------------------------------------------------------- straits


def window15(box: tuple[float, float, float, float]) -> Any:
    import rasterio

    from eranshahr.data.sources.etopo import Etopo2022, tile_name
    from eranshahr.sealevel.straits import Window

    w, s, e, n = box
    src = Etopo2022()
    fine = 240
    lon0, lat0 = 15 * int(np.floor(w / 15)), 15 * int(np.floor(s / 15))
    lon1, lat1 = 15 * int(np.ceil(e / 15)), 15 * int(np.ceil(n / 15))
    z = np.full(((lat1 - lat0) * fine, (lon1 - lon0) * fine), np.nan, dtype=np.float32)
    for la in range(lat0, lat1, 15):
        for lo in range(lon0, lon1, 15):
            path = src.locate(DataPaths.default(), src.filename(tile_name(lo, la + 15)))
            with rasterio.open(path) as ds:
                a = ds.read(1)[::-1].astype(np.float32)
                if ds.nodata is not None:
                    a[a == ds.nodata] = np.nan
            r, c = (la - lat0) * fine, (lo - lon0) * fine
            z[r : r + 15 * fine, c : c + 15 * fine] = a
    return Window(z, float(lon0), float(lat0), 1.0 / fine)


def window60(grid: Any, box: tuple[float, float, float, float]) -> Any:
    from eranshahr.sealevel.straits import Window

    w, s, e, n = box
    r0, r1 = int(np.floor((s + 90) * 60)) - 2, int(np.ceil((n + 90) * 60)) + 2
    c0, c1 = int(np.floor((w + 180) * 60)) - 2, int(np.ceil((e + 180) * 60)) + 2
    r0, c0 = max(r0, 0), max(c0, 0)
    return Window(grid.bed[r0:r1, c0:c1], -180.0 + c0 / 60, -90.0 + r0 / 60, 1.0 / 60)


def cmd_straits(paths: DataPaths) -> None:
    from scipy.spatial import cKDTree

    from eranshahr.sealevel.straits import PASSAGES, agreement, joined_at, passage_threshold
    from eranshahr.sealevel.tables import MARGINAL_SEAS, OCEAN_SEED, sea_masks
    from eranshahr.space.sphere import lonlat_to_unit

    grid = etopo60()
    try:
        table = load_table(paths)
    except FileNotFoundError:
        table = None  # thresholds only
    mesh, _mp = p7_mesh(paths)
    tree = cKDTree(np.asarray(mesh.nodes))
    former, _d, _i = sea_masks(grid, 0.0, (OCEAN_SEED, *MARGINAL_SEAS.values()))
    ocean_at = {lv: sea_masks(grid, lv, former=former) for lv in (-120.0, 0.0)}
    cache_file = _out(paths) / "straits_thresholds.json"
    known = json.loads(cache_file.read_text()) if cache_file.is_file() else {}
    rows = []
    for p in PASSAGES:
        t0 = time.perf_counter()
        ident = json.dumps([p.kind, p.box, p.probe_a, p.probe_b])
        if known.get(p.name, {}).get("ident") == ident:
            th = known[p.name]
        else:
            th15 = passage_threshold(p, window15(p.box))
            th60 = passage_threshold(p, window60(grid, p.box))
            th = {
                "ident": ident, "level_15s": th15.level, "level_60s": th60.level,
                "probes_15s": [th15.probe_a, th15.probe_b],
                "probe_elev_15s": [th15.probe_a_elev, th15.probe_b_elev],
                "probes_60s": [th60.probe_a, th60.probe_b],
                "seconds": time.perf_counter() - t0,
            }  # fmt: skip
            known[p.name] = th
            cache_file.write_text(json.dumps(known, indent=1, sort_keys=True) + "\n")
        rec: dict[str, Any] = {
            "name": p.name, "kind": p.kind, "reference": p.reference,
            "reference_note": p.reference_note,
            **{k: v for k, v in th.items() if k != "ident"},
            "agreement_15s": agreement(th["level_15s"], p.reference),
            "agreement_60s": agreement(th["level_60s"], p.reference),
        }  # fmt: skip
        for lv in (-120, 0):
            rec[f"joined_15s_{lv}"] = joined_at(p.kind, th["level_15s"], lv)
            rec[f"joined_60s_{lv}"] = joined_at(p.kind, th["level_60s"], lv)
        probe_a, probe_b = (tuple(x) for x in th["probes_15s"])
        if table is None:
            pass
        elif p.kind == "bridge":
            na, nb = (
                int(tree.query(lonlat_to_unit(np.array([pt])))[1][0]) for pt in (probe_a, probe_b)
            )
            same = [
                bool(table.component[k, na] == table.component[k, nb] >= 0)
                for k in range(len(table.levels))
            ]
            joined_levels = [int(lv) for lv, j in zip(table.levels, same, strict=True) if j]
            rec["mesh_nodes"] = [na, nb]
            rec["mesh_bridge_level"] = max(joined_levels) if joined_levels else None
            rec["mesh_joined_levels_contiguous"] = (
                joined_levels == list(range(int(table.levels[0]), max(joined_levels) + 1))
                if joined_levels else True
            )  # fmt: skip
            for lv in (-120, 0):
                rec[f"mesh_joined_{lv}"] = same[table.index(lv)]
        else:
            for lv in (-120, 0):
                oc = ocean_at[float(lv)][0]
                ra, ca = grid.rc(*probe_a)
                rb, cb = grid.rc(*probe_b)
                rec[f"global_ocean_both_{lv}"] = bool(oc[ra, ca] and oc[rb, cb])
        rec["total_seconds"] = time.perf_counter() - t0
        print(json.dumps(rec), flush=True)
        rows.append(rec)
    _write(paths, "straits.json", rows)


# ---------------------------------------------------------------------- currents


def cmd_currents(paths: DataPaths) -> None:
    from dataclasses import asdict

    from eranshahr.sealevel.currents import era_level_use

    out = {}
    for name, opt in {
        "default": SeaLevelOptions(),
        "plus1sigma": SeaLevelOptions(sigma_shift=1.0),
        "minus1sigma": SeaLevelOptions(sigma_shift=-1.0),
    }.items():
        use = era_level_use(curve(paths, opt), YEARS)
        out[name] = asdict(use)
        print(name, out[name])
    _write(paths, "currents.json", out)


# ---------------------------------------------------------------------- rebuild


def cmd_rebuild(paths: DataPaths) -> None:
    """Time to rebuild what depends on the coast at one event: the routing graph of the
    P7 mesh with the table's land fraction, and a land-only graph Laplacian
    (M + L) of the Phi design (Voronoi weights, docs/p7-design.md §8.5) factorised."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    from eranshahr.layers.base import ConstantLayer
    from eranshahr.layers.layerset import LayerSet
    from eranshahr.mesh.fields import MeshFieldLayer
    from eranshahr.space.cost import TerrainCost
    from eranshahr.space.routing import RoutingGraph

    mesh, _mp = p7_mesh(paths)
    table = load_table(paths)
    from eranshahr.data.grid import GridProjector
    from eranshahr.data.sources.base import load_raster

    p = p7_area_inputs(paths)
    t0 = time.perf_counter()
    raster = load_raster(p["elevation"])
    proj = GridProjector.build(mesh, None, raster.grid, method="centres")  # type: ignore[arg-type]
    z = proj.project(raster.values[0], density=False).values
    elev = MeshFieldLayer("elevation", mesh, [0.0], np.asarray(z)[None], extrapolate="clamp")
    t_elev = time.perf_counter() - t0
    nodes = np.asarray(mesh.nodes)
    tri = np.asarray(mesh.triangles)
    e = np.asarray(mesh.edges)
    # Voronoi dual edge length: between the circumcentres of the two triangles of an edge
    a, b, c = nodes[tri[:, 0]], nodes[tri[:, 1]], nodes[tri[:, 2]]
    cc = np.cross(b - a, c - a)
    cc /= np.linalg.norm(cc, axis=1)[:, None]
    et = np.asarray(mesh.edge_triangles)
    dual = mesh.radius * np.arccos(
        np.clip(np.einsum("ij,ij->i", cc[et[:, 0]], cc[et[:, 1]]), -1, 1)
    )
    d = mesh.radius * np.arccos(
        np.clip(np.einsum("ij,ij->i", nodes[e[:, 0]], nodes[e[:, 1]]), -1, 1)
    )
    tri_area = np.asarray(mesh.triangle_areas)
    node_area = np.zeros(mesh.n_nodes)
    for col in range(3):
        np.add.at(node_area, tri[:, col], tri_area / 3)
    out: dict[str, Any] = {"elevation_layer_s": t_elev, "dual_min_km": float(dual.min() / 1e3)}
    big_l = 150e3
    timings = []
    for lv in (0, -60, -120):
        k = table.index(lv)
        lf = table.land_fraction(lv)
        t0 = time.perf_counter()
        layers = LayerSet.of(
            elev,
            MeshFieldLayer("land_fraction", mesh, [0.0], lf[None], extrapolate="clamp"),
            ConstantLayer("precipitation", 500.0),
        )
        cost = TerrainCost().field(mesh, layers, 0.0)
        graph = RoutingGraph.from_mesh(cost, rings=2)
        t_graph = time.perf_counter() - t0
        t0 = time.perf_counter()
        land = table.component[k] >= 0
        comp = table.component[k]
        keep = land[e[:, 0]] & land[e[:, 1]] & (comp[e[:, 0]] == comp[e[:, 1]])
        idx = np.flatnonzero(land)
        pos = np.full(len(land), -1)
        pos[idx] = np.arange(len(idx))
        i, j = pos[e[keep, 0]], pos[e[keep, 1]]
        w = big_l**2 * dual[keep] / d[keep]
        n = len(idx)
        lap = sp.coo_matrix((np.r_[-w, -w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        lap = lap - sp.diags(np.asarray(lap.sum(axis=1)).ravel())
        m = node_area[idx] * lf[idx]
        mat = (sp.diags(np.maximum(m, 1.0)) + lap).tocsc()
        lu = spla.splu(mat)
        t_fact = time.perf_counter() - t0
        t0 = time.perf_counter()
        _x = lu.solve(m * 1e-6)
        t_solve = time.perf_counter() - t0
        rec = {
            "level": lv, "land_nodes": int(n), "graph_arcs": int(graph.n_arcs),
            "routing_graph_s": t_graph, "phi_factor_s": t_fact, "phi_solve_s": t_solve,
            "phi_nnz_lu": int(lu.L.nnz + lu.U.nnz),
        }  # fmt: skip
        print(json.dumps(rec), flush=True)
        timings.append(rec)
    out["levels"] = timings
    out["rss_gb"] = _rss()
    _write(paths, "rebuild.json", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "command", choices=["curve", "mesh", "tables", "events", "straits", "currents", "rebuild"]
    )
    args = ap.parse_args()
    paths = DataPaths.default()
    globals()[f"cmd_{args.command}"](paths)


if __name__ == "__main__":
    main()
