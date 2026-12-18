"""P7 fix stage (``docs/p7-fix.md``): the 15" walk table, the strait report and the P7-3
trial window with it. Exploratory: nothing is judged or tuned.

    uv run python scripts/p7_fix.py walk                 # build (or load) the walk table
    uv run python scripts/p7_fix.py straits              # named straits: old vs new joins
    uv run python scripts/p7_fix.py run trial-walk --t0 -120000 --t1 -110000

Outputs (not committed): the table ``data/cache/sealevel/walk-<key>.npz`` (a new key;
the S0 tables and the crossing table are not changed) and ``data/cache/runs/p7-fix/``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402

OUT_DIR = "runs/p7-fix"


def tile_reader(paths: DataPaths) -> Any:
    import rasterio

    from eranshahr.data.sources.etopo import Etopo2022, tile_name

    src = Etopo2022()

    def tile(lo: int, la: int) -> np.ndarray:
        path = src.locate(paths, src.filename(tile_name(lo, la + 15)))
        with rasterio.open(path) as ds:
            if (ds.width, ds.height) != (3600, 3600):
                raise ValueError(f"unexpected 15s tile {path}: {ds.width}x{ds.height}")
            a: np.ndarray = ds.read(1)[::-1].astype(np.float32)
            if ds.nodata is not None:
                a[a == ds.nodata] = np.nan
        return a

    return tile


def inland_at_zero() -> np.ndarray:
    """The 60" inland basins at 0 m: below 0 m and not the sea at 0 m (the ocean and the
    marginal seas of the S0 tables)."""
    import s0_sealevel as s0
    from eranshahr.sealevel.tables import MARGINAL_SEAS, OCEAN_SEED, sea_masks

    grid = s0.etopo60()
    former, _d, _i = sea_masks(grid, 0.0, (OCEAN_SEED, *MARGINAL_SEAS.values()))
    out: np.ndarray = (grid.bed < 0.0) & ~former
    return out


def walk_path(
    paths: DataPaths, version: int | None = None
) -> tuple[Path, dict[str, Any], Any, Any]:
    import s0_sealevel as s0
    from eranshahr.data.cache import cache_key
    from eranshahr.sealevel.tables import SeaLevelTable
    from eranshahr.sealevel.walk import WALK_VERSION

    mesh, mpath = s0.p7_mesh(paths)
    tpath, _ = s0.table_path(paths, mpath, 5)
    spec: dict[str, Any] = {
        "kind": "walk-table",
        "version": WALK_VERSION if version is None else version,
        "mesh": mpath.stem,
        "table": tpath.name,
        "bed": {"source": "etopo", "resolution": "15s", "tiles": 288},
        "inland": "60s inland basins at 0 m (S0 seeds)",
        "rings": 2,
    }
    key = cache_key(spec)
    return paths.cache_dir("sealevel", f"walk-{key}.npz"), spec, mesh, SeaLevelTable.load(tpath)


def load_walk(paths: DataPaths) -> Any:
    from eranshahr.sealevel.walk import WalkTable

    path, _spec, _m, _t = walk_path(paths)
    return WalkTable.load(path)


def cmd_walk(paths: DataPaths) -> None:
    from eranshahr.sealevel.walk import Bed15, WalkTable, build_walk_table

    path, spec, mesh, table = walk_path(paths)
    if path.is_file():
        print(f"cached: {path}")
        WalkTable.load(path)
        return
    s0c = np.asarray(table.component)
    # version 3 changed only the components (the S0 condition): the gaps of version 2
    # are the same traces and rules, so they are reused when present
    v2, _spec2, _m2, _t2 = walk_path(paths, 2)
    if v2.is_file():
        from eranshahr.sealevel.walk import compose_components

        old = WalkTable.load(v2)
        lf = np.stack([table.land_fraction(int(lv)) for lv in table.levels])
        comp = compose_components(mesh.n_nodes, old.pairs, old.is_edge, old.gap, lf, s0c)
        wt = dataclasses.replace(
            old,
            component=comp,
            spec={**spec, "gaps_from": v2.name, "seconds": old.spec.get("seconds")},
        )
        wt.save(path)
        print(f"wrote {path} (components from the gaps of {v2.name})")
        return
    t0 = time.perf_counter()
    inland = inland_at_zero()
    print(f"inland basins at 0 m: {int(inland.sum())} 60s cells ({time.perf_counter() - t0:.0f}s)")
    lf = np.stack([table.land_fraction(int(lv)) for lv in table.levels])
    t1 = time.perf_counter()
    wt = build_walk_table(
        np.asarray(mesh.nodes),
        np.asarray(mesh.edges),
        lf,
        [int(v) for v in table.levels],
        Bed15(tile_reader(paths), inland),
        rings=2,
        progress=lambda s: print(s, flush=True),
        spec={**spec, "seconds": None},
        s0_component=s0c,
    )
    seconds = time.perf_counter() - t1
    wt = dataclasses.replace(wt, spec={**spec, "seconds": seconds})
    wt.save(path)
    print(f"wrote {path} ({len(wt.pairs)} pairs, {seconds:.0f}s)")


# ---------------------------------------------------------------------- strait report

Ring = tuple[tuple[float, float], ...]
STRAITS: dict[str, tuple[Ring, Ring]] = {
    # name: (side A, side B) polygons (lon, lat), drawn on either side of the strait's
    # axis and not overlapping. The report's endpoints are the nodes inside a side with
    # table land fraction >= 0.5 at the level (centred on land); any land node in the
    # region around both sides (their bounding box + 1°) may lie on the walk.
    "Gibraltar": (
        ((-7.5, 35.95), (-4.5, 35.95), (-4.5, 37.5), (-7.5, 37.5)),
        ((-7.0, 34.5), (-4.5, 34.5), (-4.5, 35.85), (-7.0, 35.85)),
    ),
    "Bab el-Mandeb": (
        ((41.0, 11.0), (43.6, 11.0), (43.4, 12.4), (43.0, 13.0), (42.0, 14.5), (41.0, 14.5)),
        ((43.6, 12.5), (45.5, 12.5), (45.5, 14.8), (42.8, 14.8), (43.25, 13.3)),
    ),
    "Bosporus/Dardanelles": (
        (
            (25.5, 42.2),
            (29.2, 42.2),
            (29.05, 41.2),
            (28.9, 41.02),
            (27.5, 41.0),
            (26.9, 40.6),
            (26.5, 40.25),
            (26.15, 40.0),
            (25.5, 40.0),
        ),
        (
            (26.0, 39.0),
            (30.5, 39.0),
            (30.5, 41.2),
            (29.5, 41.2),
            (29.25, 41.0),
            (29.0, 40.75),
            (28.0, 40.4),
            (26.75, 40.35),
            (26.35, 40.1),
            (26.1, 39.6),
        ),
    ),
    "Bering": (
        ((-178.0, 63.0), (-168.8, 63.0), (-168.8, 68.0), (-178.0, 68.0)),
        ((-168.2, 63.0), (-160.0, 63.0), (-160.0, 68.5), (-168.2, 68.5)),
    ),
    "Torres": (
        ((140.5, -10.2), (145.5, -10.2), (145.5, -7.5), (140.5, -7.5)),
        ((140.5, -14.5), (145.5, -14.5), (145.5, -10.6), (140.5, -10.6)),
    ),
    "Sunda: Malaya-Sumatra": (
        (
            (100.2, 4.5),
            (100.2, 3.9),
            (101.3, 2.65),
            (102.6, 1.8),
            (103.6, 1.2),
            (104.5, 1.2),
            (104.5, 4.5),
        ),
        (
            (98.0, -1.0),
            (104.5, -1.0),
            (104.5, 1.05),
            (103.5, 1.05),
            (102.5, 1.6),
            (101.2, 2.45),
            (100.0, 3.7),
            (98.0, 3.7),
        ),
    ),
    "Sunda: Sumatra-Java": (
        (
            (103.5, -4.5),
            (106.2, -4.5),
            (106.0, -5.6),
            (105.75, -5.92),
            (104.9, -6.4),
            (103.5, -6.4),
        ),
        (
            (105.0, -6.6),
            (105.85, -6.05),
            (106.3, -5.7),
            (107.5, -5.7),
            (107.5, -7.5),
            (105.0, -7.5),
        ),
    ),
    "Sunda: Java-Bali": (
        ((113.5, -8.8), (114.38, -8.8), (114.38, -7.5), (113.5, -7.5)),
        ((114.48, -8.9), (115.8, -8.9), (115.8, -8.0), (114.48, -8.0)),
    ),
    "Sunda: Borneo-Malaya/Sumatra": (
        ((108.5, 0.0), (111.0, 0.0), (111.0, 2.5), (108.5, 2.5)),
        ((101.5, 0.0), (104.3, 0.0), (104.3, 2.5), (101.5, 2.5)),
    ),
    "Britain": (
        ((-1.0, 50.5), (1.2, 50.5), (1.6, 51.1), (1.9, 51.5), (2.0, 53.5), (-1.0, 53.5)),
        ((1.5, 50.0), (4.5, 50.0), (4.5, 52.0), (2.6, 52.0), (2.2, 51.3), (1.7, 50.9), (1.4, 50.4)),
    ),
    "Sri Lanka/Palk": (
        ((79.65, 6.0), (82.0, 6.0), (82.0, 10.2), (79.85, 10.0), (79.95, 9.4), (79.7, 9.05)),
        ((77.5, 8.0), (79.2, 8.0), (79.45, 9.15), (79.6, 9.6), (79.8, 10.5), (77.5, 10.5)),
    ),
    "Tsushima (Korea-Kyushu)": (
        ((126.5, 34.2), (129.15, 34.2), (129.15, 36.0), (126.5, 36.0)),
        ((129.6, 32.5), (131.5, 32.5), (131.5, 34.0), (129.6, 34.0)),
    ),
    "Tsugaru (Honshu-Hokkaido)": (
        (
            (139.5, 40.0),
            (142.0, 40.0),
            (142.0, 41.2),
            (141.3, 41.42),
            (140.9, 41.6),
            (140.3, 41.25),
            (139.5, 41.25),
        ),
        (
            (139.5, 41.75),
            (140.1, 41.42),
            (140.6, 41.7),
            (141.2, 41.75),
            (142.0, 41.9),
            (142.0, 42.8),
            (139.5, 42.8),
        ),
    ),
    "Honshu-mainland (Korea/Primorye)": (
        ((131.2, 34.0), (136.0, 34.0), (136.0, 37.5), (131.2, 37.5)),
        ((126.0, 34.5), (130.9, 34.5), (130.9, 43.0), (126.0, 43.0)),
    ),
}
LEVELS_REPORT = (10, 2, 0, -10, -20, -30, -40, -50, -60, -80, -100, -120, -130, -140)


def _in_ring(ll: np.ndarray, ring: Ring) -> np.ndarray:
    from matplotlib.path import Path as MplPath

    out: np.ndarray = np.flatnonzero(MplPath(np.asarray(ring)).contains_points(ll[:, :2]))
    return out


def _region(ll: np.ndarray, a: Ring, b: Ring, margin: float = 1.0) -> np.ndarray:
    xy = np.asarray(a + b)
    w, s = xy.min(axis=0) - margin
    e, n = xy.max(axis=0) + margin
    out: np.ndarray = np.flatnonzero(
        (ll[:, 0] >= w) & (ll[:, 0] <= e) & (ll[:, 1] >= s) & (ll[:, 1] <= n)
    )
    return out


def cmd_straits(paths: DataPaths) -> None:
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    import p7_land
    from eranshahr.space.sphere import unit_to_lonlat

    _path, _spec, mesh, table = walk_path(paths)
    wt = load_walk(paths)
    ct, _fish = p7_land.load_products(paths, None, "time")
    ll = unit_to_lonlat(np.asarray(mesh.nodes))
    n = mesh.n_nodes
    out: dict[str, Any] = {}
    p = wt.pairs
    for name, (ring_a, ring_b) in STRAITS.items():
        a, b = _in_ring(ll, ring_a), _in_ring(ll, ring_b)
        reg = _region(ll, ring_a, ring_b)
        rows = {}
        for lv in LEVELS_REPORT:
            lf = table.land_fraction(lv)
            land = lf > 0
            la, lb = a[lf[a] >= 0.5], b[lf[b] >= 0.5]
            old = table.component[table.index(lv)]
            new = wt.component[wt.index(lv)]
            gap = wt.gap[wt.index(lv)]
            wet = gap > 0
            side = np.zeros(n, np.int8)
            side[a[land[a]]] = 1
            side[b[land[b]]] = 2
            across = ((side[p[:, 0]] == 1) & (side[p[:, 1]] == 2)) | (
                (side[p[:, 0]] == 2) & (side[p[:, 1]] == 1)
            )
            edge = across & wt.is_edge
            rl = reg[land[reg]]
            in_reg = np.isin(p[:, 0], rl) & np.isin(p[:, 1], rl) & wt.is_edge
            dry_old = (old[p[:, 0]] == old[p[:, 1]]) & (old[p[:, 0]] >= 0)
            # walked in the run: a dry line in one walk component (version 3: the S0
            # condition too); a long arc is never walked between components
            dry_new = ~wet & (new[p[:, 0]] == new[p[:, 1]]) & (new[p[:, 0]] >= 0)

            def joined(
                dry: np.ndarray,
                *,
                in_reg: np.ndarray = in_reg,
                la: np.ndarray = la,
                lb: np.ndarray = lb,
            ) -> bool:
                if not len(la) or not len(lb):
                    return False
                use = in_reg & dry
                g = sp.coo_matrix((np.ones(int(use.sum())), (p[use, 0], p[use, 1])), shape=(n, n))
                _k, lab = connected_components(g, directed=False)
                return bool(len(set(lab[la]) & set(lab[lb])) > 0)

            arcs = ct.at(lv, 200_000.0, 1.0)
            s_, d_ = arcs["src"], arcs["dst"]
            cross = int(((side[s_] == 1) & (side[d_] == 2)).sum())
            rows[str(lv)] = {
                "ends": [len(la), len(lb)],
                "joined_old": joined(dry_old),
                "joined_new": joined(dry_new),
                "edges_across": int(edge.sum()),
                "edges_walked_old": int((edge & dry_old).sum()),
                "edges_walked_new": int((edge & dry_new).sum()),
                "pairs_wet_across": int((across & wet).sum()),
                "crossing_arcs_a_to_b": cross,
                "min_gap_km": float(gap[across & wet].min() / 1e3)
                if (across & wet).any()
                else None,
            }
        out[name] = rows
    # whole-table summary: components per level
    summ = {}
    for lv in LEVELS_REPORT:
        old = table.component[table.index(lv)]
        new = wt.component[wt.index(lv)]
        land = old >= 0
        summ[str(lv)] = {
            "land_nodes": int(land.sum()),
            "components_old": len(np.unique(old[land])),
            "components_new": len(np.unique(new[land])),
            "largest_old": int(np.bincount(old[land]).max()),
            "largest_new": int(np.bincount(new[land]).max()),
            "edges_wet_between_land": int(
                (
                    wt.is_edge
                    & (wt.gap[wt.index(lv)] > 0)
                    & land[wt.pairs[:, 0]]
                    & land[wt.pairs[:, 1]]
                ).sum()
            ),
            "pairs_wet_between_land": int(
                ((wt.gap[wt.index(lv)] > 0) & land[wt.pairs[:, 0]] & land[wt.pairs[:, 1]]).sum()
            ),
        }
    res = {"straits": out, "levels": summ, "pairs": len(wt.pairs), "n_nodes": n}
    dst = paths.cache_dir(OUT_DIR)
    dst.mkdir(parents=True, exist_ok=True)
    from eranshahr.sealevel.walk import WALK_VERSION

    (dst / f"straits-v{WALK_VERSION}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["levels"], indent=1))


# ---------------------------------------------------------------------- the trial window


def load_inputs_walk(paths: DataPaths, *, walk: bool = True) -> Any:
    """The P7-3 inputs with the voyage-time crossing arcs of ``p7-cross`` (``cap="time"``:
    ``G_pre`` 650 km, ``land_max`` 150 km, ``T_max`` 48 h) and, with ``walk``, the 15"
    walk table on the coast."""
    import p7_land
    import s0_sealevel as s0
    from eranshahr.sealevel.tables import SeaLevelTable
    from scenarios.p7 import p7_inputs

    _m, mpath = s0.p7_mesh(paths)
    tpath, _ = s0.table_path(paths, mpath, 5)
    ct, fish = p7_land.load_products(paths, None, "time")
    cpath, fpath, _spec = p7_land.products_path(paths, None, "time")
    inputs = p7_inputs(
        paths,
        mesh_path_stem=mpath.stem,
        table=SeaLevelTable.load(tpath),
        curve=s0.curve(paths),
        crossings=ct,
        fishing=(np.asarray(fish["levels"]), np.asarray(fish["area"])),
    )
    keys = dict(inputs.keys)
    keys.update(table=tpath.name, crossings=cpath.name, fishing=fpath.name)
    coast = inputs.coast
    if walk:
        wpath, _spec2, _m2, _t2 = walk_path(paths)
        coast = dataclasses.replace(coast, walk=load_walk(paths))
        keys["walk"] = wpath.name
    return dataclasses.replace(inputs, coast=coast, keys=keys)


def cmd_run(paths: DataPaths, args: argparse.Namespace) -> None:
    import p7_forage

    p7_forage.OUT_DIR = OUT_DIR
    walk = not args.no_walk
    p7_forage.load_inputs = lambda paths: load_inputs_walk(paths, walk=walk)
    p7_forage.cmd_run(paths, args)


def cmd_z2(paths: DataPaths, out: str, *, walk: bool) -> None:
    """P7-Z2 of a trial (``p7_forage.cmd_z2`` with this stage's inputs): with the walk
    table, the components are the walk components."""
    import p7_forage

    p7_forage.OUT_DIR = OUT_DIR
    p7_forage.load_inputs = lambda paths: load_inputs_walk(paths, walk=walk)
    p7_forage.cmd_z2(paths, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("walk")
    sub.add_parser("straits")
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--variant", default="default")
    r.add_argument("--t0", type=float, default=-120_000.0)
    r.add_argument("--t1", type=float, default=-110_000.0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--checkpoint-every", type=float, default=1000.0)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--no-walk", action="store_true", help="the S0 components (comparison)")
    z = sub.add_parser("z2")
    z.add_argument("out")
    z.add_argument("--no-walk", action="store_true")
    args = ap.parse_args()
    paths = DataPaths.default()
    if args.cmd == "walk":
        cmd_walk(paths)
    elif args.cmd == "straits":
        cmd_straits(paths)
    elif args.cmd == "z2":
        cmd_z2(paths, args.out, walk=not args.no_walk)
    else:
        cmd_run(paths, args)


if __name__ == "__main__":
    main()
