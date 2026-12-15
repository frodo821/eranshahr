"""G3 validation (``docs/global.md`` §6 G3): build the global study area ``WORLD`` and check
it.

    uv run python scripts/g3_run.py [--out data/cache/runs/g3] [--sources 200] [--period 0 200]

1. :func:`~eranshahr.data.world_area.build_world_area`: nodes (2.0-2.6 万), mesh quality,
   time.
2. HYDE year 0: the world population on the mesh against the grid sum (relative < 1e-3),
   base, lower, upper.
3. The routing graph (terrain cost, ``rings=2``): build time (< 60 s).
4. Straightness: cheapest route over great-circle length with a uniform cost, node pairs
   200-2000 km apart (sources on land), against the same on the regional (Sasanian) mesh.
5. Maps (``data/cache/figures/g3_*.png``): mesh spacing, land fraction, elevation,
   precipitation, population.
6. The done criterion: the precipitation at points in a year.

Writes ``validation.json`` in ``--out``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse.csgraph
import shapely

from eranshahr.data import DataPaths
from eranshahr.data.grid import cell_areas
from eranshahr.data.sources import NaturalEarth
from eranshahr.data.sources.base import load_raster, load_vector
from eranshahr.data.world import build_global_products
from eranshahr.data.world_area import WORLD, build_world_area, world_routing_graph
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.io import read_mesh
from eranshahr.mesh.scvt import mesh_quality
from eranshahr.mesh.spec import Mesh
from eranshahr.space.routing import RoutingGraph
from eranshahr.space.sphere import lonlat_to_unit, unit_to_lonlat
from eranshahr.viz import equal_earth, plot_field, require_matplotlib

REGIONAL_MESH = "sasanian-274cc6de98568a8cd892.msh"
POINTS = {
    "Ctesiphon": (44.58, 33.09),
    "Rome": (12.48, 41.89),
    "Luoyang": (112.45, 34.62),
    "Teotihuacan": (-98.84, 19.69),
    "Svalbard 86N": (15.0, 86.0),
    "Atlantic": (-30.0, 30.0),
}


def _straightness(
    graph: RoutingGraph,
    coords: np.ndarray,
    dist_fn: Any,
    sources: np.ndarray,
    lo: float = 200e3,
    hi: float = 2000e3,
) -> np.ndarray:
    d = scipy.sparse.csgraph.dijkstra(graph.to_csgraph(), directed=True, indices=sources)
    out = []
    n = len(coords)
    for k, s in enumerate(sources):
        straight = dist_fn(coords[s], coords)
        ok = (straight >= lo) & (straight <= hi)
        out.append(d[k, :n][ok] / straight[ok])
    return np.concatenate(out)


def _summary(r: np.ndarray) -> dict[str, float]:
    return {
        "pairs": len(r),
        "median": float(np.median(r)),
        "p90": float(np.percentile(r, 90)),
        "p99": float(np.percentile(r, 99)),
        "max": float(r.max()),
    }


def _coast(ax: Any, paths: DataPaths, radius: float) -> None:
    lines = load_vector(NaturalEarth().extract(paths, "coastline", (-180, -90, 180, 90)))
    for g in lines.geometries:
        for part in shapely.get_parts(g):
            c = shapely.get_coordinates(part)
            if len(c) < 2:
                continue
            xy = equal_earth(lonlat_to_unit(c), radius=radius) / 1e3
            jump = np.flatnonzero(np.abs(np.diff(c[:, 0])) > 180.0) + 1
            for seg in np.split(xy, jump):
                ax.plot(seg[:, 0], seg[:, 1], color="black", linewidth=0.25)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--sources", type=int, default=200)
    ap.add_argument("--period", type=float, nargs=2, default=list(WORLD.period))
    args = ap.parse_args()
    paths = DataPaths.default()
    out_dir = args.out or paths.cache_dir("runs", "g3")
    figs = paths.cache_dir("figures")
    figs.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    t0 = time.perf_counter()

    def say(text: str) -> None:
        print(f"[{time.perf_counter() - t0:7.1f}s] {text}", flush=True)

    # 1. the study area
    config = dataclasses.replace(WORLD, period=(args.period[0], args.period[1]))
    report["period"] = list(config.period)
    area = build_world_area(config, paths, missing="skip", progress=say)
    mesh = area.mesh
    q = mesh_quality(mesh)
    meta = json.loads(area.mesh_path.with_suffix(".json").read_text())
    report["mesh"] = {
        "file": area.mesh_path.name,
        "nodes": mesh.n_nodes,
        "triangles": mesh.n_triangles,
        "edges": len(mesh.edges),
        "target_nodes": meta["target_nodes"],
        "lloyd_iterations": meta["iterations"],
        "lloyd_max_move": meta["max_move"],
        "euler": mesh.n_nodes - len(mesh.edges) + mesh.n_triangles,
        "quality": q.__dict__,
        "nodes_in_range_20k_26k": 20_000 <= mesh.n_nodes <= 26_000,
    }
    report["build_seconds"] = time.perf_counter() - t0
    report["missing"] = list(area.missing)
    say(f"mesh {mesh.n_nodes} nodes, {q}")
    lonlat = unit_to_lonlat(mesh.nodes)
    land = area.layers["land_fraction"].values(0.0, mesh.nodes)
    edge_len = mesh.radius * np.arccos(
        np.clip(
            np.einsum("ij,ij->i", mesh.nodes[mesh.edges[:, 0]], mesh.nodes[mesh.edges[:, 1]]), -1, 1
        )
    )
    node_edge = np.bincount(mesh.edges.ravel(), np.repeat(edge_len, 2)) / np.bincount(
        mesh.edges.ravel()
    )
    report["mesh"]["node_spacing_km"] = {
        "land (fraction >= 0.5, not coarse)": float(
            np.median(node_edge[(land >= 0.5) & (lonlat[:, 1] > -60)]) / 1e3
        ),
        "sea (fraction < 0.01)": float(np.median(node_edge[land < 0.01]) / 1e3),
        "land nodes": int((land >= 0.5).sum()),
    }

    # 2. HYDE year 0
    hyde: dict[str, Any] = {}
    gp = build_global_products(paths, config.data_config(), missing="skip")
    for layer, product in (
        ("population_density", "population_density"),
        ("population_density_lower", "population_density_lower"),
        ("population_density_upper", "population_density_upper"),
    ):
        if layer not in area.layers:
            hyde[layer] = "missing"
            continue
        r = load_raster(gp.products[product])
        assert r.times is not None
        vals = np.nan_to_num(r.values[r.times.index(0.0)].astype(np.float64))
        areas = cell_areas(r.grid.south, r.grid.dlat, r.grid.ny, r.grid.dlon)[:, None]
        grid_total = float((vals * areas).sum())
        mesh_total = float(area.layers[layer].integrate(0.0))
        rel = abs(mesh_total - grid_total) / grid_total
        hyde[layer] = {"grid": grid_total, "mesh": mesh_total, "relative": rel, "pass": rel < 1e-3}
        say(f"{layer} year 0: grid {grid_total:.6e} mesh {mesh_total:.6e} rel {rel:.2e}")
    report["hyde_year0"] = hyde

    # 3. routing graph
    t = time.perf_counter()
    graph = world_routing_graph(area, 100.0)
    build = time.perf_counter() - t
    report["routing"] = {
        "build_seconds": build,
        "pass": build < 60.0,
        "nodes": graph.n_nodes,
        "arcs": graph.n_arcs,
    }
    say(f"routing graph {graph.n_arcs} arcs in {build:.1f}s")

    # 4. straightness
    rng = np.random.default_rng(0)
    uniform = RoutingGraph.from_mesh(MeshField(mesh, np.ones(mesh.n_nodes)), rings=2)
    land_nodes = np.flatnonzero((land >= 0.5) & (lonlat[:, 1] > -60))
    src = np.sort(rng.choice(land_nodes, size=min(args.sources, len(land_nodes)), replace=False))

    def gc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out: np.ndarray = mesh.radius * np.arccos(np.clip(b @ a, -1.0, 1.0))
        return out

    glob = _straightness(uniform, mesh.nodes, gc, src)
    regional_path = paths.cache_dir("meshes", REGIONAL_MESH)
    straight: dict[str, Any] = {"global (rings=2)": _summary(glob)}
    reg = None
    if regional_path.is_file():
        rmesh: Mesh = read_mesh(regional_path)
        rgraph = RoutingGraph.from_mesh(MeshField(rmesh, np.ones(rmesh.n_nodes)), rings=2)
        rsrc = np.sort(rng.choice(rmesh.n_nodes, size=args.sources, replace=False))

        def euclid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            out: np.ndarray = np.linalg.norm(b - a, axis=1)
            return out

        reg = _straightness(rgraph, rmesh.nodes, euclid, rsrc)
        straight["regional Sasanian plane (rings=2)"] = _summary(reg)
    report["straightness_200_2000km"] = straight
    say(f"straightness {json.dumps(straight)}")

    # 5. maps
    plt = require_matplotlib()

    def save(name: str, layer: str, t_: float, label: str, **kw: Any) -> None:
        fig, ax = plt.subplots(figsize=(12, 6.5), layout="constrained")
        ax.set_aspect("equal")
        plot_field(MeshField.from_layer(area.layers[layer], mesh, t_), ax, colorbar=label, **kw)
        _coast(ax, paths, mesh.radius)
        ax.set_title(f"{layer}, year {t_:g} ({mesh.n_nodes} nodes)")
        ax.set_axis_off()
        fig.savefig(figs / f"g3_{name}.png", dpi=130)
        plt.close(fig)

    from matplotlib.colors import LogNorm

    save("land_fraction", "land_fraction", 0.0, "land fraction", cmap="Greens", vmin=0, vmax=1)
    save("elevation", "elevation", 0.0, "m", cmap="terrain", vmin=-6000, vmax=6000)
    save("precipitation", "precipitation", 100.0, "mm/yr", cmap="YlGnBu", vmin=0, vmax=3000)
    if "population_density" in area.layers:
        save(
            "population",
            "population_density",
            0.0,
            "persons / m² (log)",
            cmap="magma",
            norm=LogNorm(1e-8, 1e-4),
        )
    fig, ax = plt.subplots(figsize=(12, 6.5), layout="constrained")
    ax.set_aspect("equal")
    plot_field(
        MeshField(mesh, node_edge / 1e3), ax, colorbar="mean edge length (km)", cmap="viridis_r"
    )
    _coast(ax, paths, mesh.radius)
    ax.set_title(f"global mesh: {mesh.n_nodes} nodes, SCVT, land 100 km / sea 400 km")
    ax.set_axis_off()
    fig.savefig(figs / "g3_mesh_spacing.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    bins = np.linspace(1.0, 1.3, 61)
    ax.hist(glob, bins=bins, density=True, alpha=0.6, label="global (100-400 km)")
    if reg is not None:
        ax.hist(reg, bins=bins, density=True, alpha=0.6, label="regional (5-25 km)")
    ax.set_xlabel("cheapest route / straight length (uniform cost, 200-2000 km)")
    ax.legend()
    fig.savefig(figs / "g3_straightness.png", dpi=130)
    plt.close(fig)
    report["figures"] = sorted(str(p) for p in figs.glob("g3_*.png"))

    # 6. the done criterion
    pts = np.array(list(POINTS.values()))
    report["precipitation_year_100_mm"] = dict(
        zip(POINTS, (float(v) for v in area.sample("precipitation", 100.0, pts)), strict=True)
    )
    report["temperature_year_100_C"] = dict(
        zip(POINTS, (float(v) for v in area.sample("temperature", 100.0, pts)), strict=True)
    )
    say(f"precipitation at year 100: {report['precipitation_year_100_mm']}")

    report["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    report["seconds"] = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out_dir / 'validation.json'}")


if __name__ == "__main__":
    main()
