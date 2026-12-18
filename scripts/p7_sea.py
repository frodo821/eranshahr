"""P7 seafaring (``docs/p7-seafaring.md`` §10-§11): water masks, drift tables and the
drifter comparison on the P7 mesh. Exploratory products; nothing is tuned.

    uv run python scripts/p7_sea.py masks --levels 0 -50 -100 -120   # 60" water masks
    uv run python scripts/p7_sea.py table --level 0 --vp 0.25         # one drift table
    uv run python scripts/p7_sea.py drifter --K 0 2000 5000 15000     # Kaifu 2020 check

Products (not committed) go to ``data/cache/p7-sea/`` (a symlink to the external drive
when it exists); reports (JSON) to ``data/cache/runs/p7-sea/``.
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
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import s0_sealevel as s0  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.cache import cache_key, read_arrays, write_arrays  # noqa: E402

PRODUCTS = "p7-sea"
REPORTS = "runs/p7-sea"
ELL = 200_000.0
K_MAIN = 5000.0
N_PARTICLES = 100
DRIFTER_PER_MONTH = 500
DRIFTER_DAYS = 20.0

# Kaifu et al. 2020 (docs/p7-seafaring.md §10.3)
KAIFU = {"crossed": 5 / 114, "approach_cs": 3 / 114, "approach_n": 8 / 114}
TOLERANCE = 3.0
TAIWAN_BOX = (119.9, 21.8, 122.1, 25.4)
TAIWAN_CENTRE_LON = 120.97
KUROSHIO_BOX = (119.0, 20.0, 135.0, 35.0)
KUROSHIO_SPEED = 0.5
SOUTH_CENTRAL = ((122.5, 23.8, 125.6, 25.1), (126.4, 25.7, 129.9, 28.6))
NORTH = ((128.8, 28.7, 131.4, 31.0),)
APPROACH_M = 20_000.0
RELEASE_M = 10_000.0


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def _report(paths: DataPaths, name: str, obj: Any) -> None:
    d = paths.cache_dir(REPORTS)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")
    print(f"wrote {d / name}", flush=True)


def products_dir(paths: DataPaths) -> Path:
    d = paths.cache_dir(PRODUCTS)
    if not d.exists():
        ext = Path("/Volumes/Transcend/eranshahr-data/cache") / PRODUCTS
        if ext.parent.is_dir():
            ext.mkdir(parents=True, exist_ok=True)
            d.symlink_to(ext)
        else:
            d.mkdir(parents=True)
    if not d.resolve().is_dir():
        raise FileNotFoundError(f"{d} -> {d.resolve()}: is the external drive mounted?")
    return d


# ---------------------------------------------------------------------- masks


def mask_path(paths: DataPaths, level: int) -> Path:
    from eranshahr.data.sources.etopo import ETOPO_60S_FILE
    from eranshahr.sealevel.tables import MARGINAL_SEAS, OCEAN_SEED, TABLE_VERSION

    spec = {
        "kind": "p7-sea-water-mask",
        "etopo": ETOPO_60S_FILE,
        "level": int(level),
        "seeds": [list(OCEAN_SEED)],
        "former_seeds": [list(v) for v in MARGINAL_SEAS.values()],
        "table_version": TABLE_VERSION,
    }
    return products_dir(paths) / f"mask-{int(level)}-{cache_key(spec)}.npz"


def cmd_masks(paths: DataPaths, levels: list[int]) -> None:
    from eranshahr.sealevel.tables import MARGINAL_SEAS, OCEAN_SEED, sea_masks

    todo = [lv for lv in levels if not mask_path(paths, lv).is_file()]
    if not todo:
        print("cached")
        return
    t0 = time.perf_counter()
    grid = s0.etopo60()
    former, _d, _i = sea_masks(grid, 0.0, (OCEAN_SEED, *MARGINAL_SEAS.values()))
    for lv in todo:
        a = time.perf_counter()
        oc, de, _inl = sea_masks(grid, float(lv), (OCEAN_SEED,), former=former)
        water = oc | de
        write_arrays(
            mask_path(paths, lv),
            {"bits": np.packbits(water, axis=None), "shape": np.array(water.shape)},
        )
        print(f"level {lv}: {time.perf_counter() - a:.1f} s, water {water.mean():.3f}", flush=True)
    print(f"masks {time.perf_counter() - t0:.0f} s, RSS {_rss():.1f} GB")


def load_mask(paths: DataPaths, level: int) -> Any:
    from eranshahr.ocean.drift import MaskGrid

    a = read_arrays(mask_path(paths, level))
    shape = tuple(int(x) for x in a["shape"])
    water = np.unpackbits(a["bits"], count=shape[0] * shape[1]).astype(bool).reshape(shape)
    return MaskGrid(water, -180.0, -90.0, 1.0 / 60.0, periodic=True)


# ---------------------------------------------------------------------- fields


def era_currents(paths: DataPaths, level: float) -> Any:
    """``month -> GridField`` of the era level nearest ``level`` (ell 200 km)."""
    from eranshahr.ocean.drift import GridField
    from eranshahr.ocean.globalfield import global_cache_dir
    from eranshahr.sealevel.currents import era_field, era_level, index_products

    index = index_products(global_cache_dir(paths))
    lv = float(era_level(level))
    ef = era_field(index, lv)
    cache: dict[int, Any] = {}

    def current(month: int) -> Any:
        if month not in cache:
            u, v = ef.flow(month, ELL)
            cache.clear()
            cache[month] = GridField(
                u.reshape(720, 1440), v.reshape(720, 1440), -180.0, -90.0, 0.25, True
            )
        return cache[month]

    return current, lv, dict(sorted(index.keys.items()))


def era5_wind(paths: DataPaths) -> tuple[Any, str]:
    """``month -> GridField`` of the ERA5 10 m wind climatology (``scripts/era5_winds.py``)
    and its file name; exits when it has not been built (no CDS key yet)."""
    from eranshahr.ocean.drift import GridField

    files = sorted(products_dir(paths).glob("era5-wind-clim-*.npz"))
    if len(files) != 1:
        raise SystemExit(
            "windage needs the ERA5 wind climatology (scripts/era5_winds.py download and "
            "climatology; docs/p7-seafaring.md §10.4)"
        )
    a = read_arrays(files[0])
    u = np.asarray(a["u"], dtype=np.float64)
    v = np.asarray(a["v"], dtype=np.float64)

    def wind(month: int) -> Any:
        return GridField(u[month - 1], v[month - 1], -180.125, -90.125, 0.25, True)

    return wind, files[0].name


# ---------------------------------------------------------------------- tables


def table_inputs(paths: DataPaths, level: int) -> dict[str, Any]:
    import p7_land
    from eranshahr.sealevel.crossings import CrossingTable
    from eranshahr.sealevel.tables import SeaLevelTable
    from eranshahr.space.sphere import unit_to_lonlat

    mesh, mpath = s0.p7_mesh(paths)
    tpath, _ = s0.table_path(paths, mpath, 5)
    table = SeaLevelTable.load(tpath)
    cpath, _f, _s = p7_land.products_path(paths, None, "time")
    ct = CrossingTable.load(cpath)
    a = int(np.searchsorted(ct.level, level, side="left"))
    b = int(np.searchsorted(ct.level, level, side="right"))
    comp = table.component[table.index(level)]
    src, dst = ct.src[a:b].astype(np.int64), ct.dst[a:b].astype(np.int64)
    inter = (comp[src] != comp[dst]) & (comp[src] >= 0) & (comp[dst] >= 0)
    pairs = np.unique(np.stack([src[inter], dst[inter]], axis=1), axis=0)
    land = np.flatnonzero(table.land_fraction(level) > 0).astype(np.int64)
    return {
        "mesh": mesh,
        "mesh_key": mpath.stem,
        "table_key": tpath.stem,
        "crossings_key": cpath.stem,
        "lonlat": unit_to_lonlat(np.asarray(mesh.nodes)),
        "src": pairs[:, 0],
        "dst": pairs[:, 1],
        "land": land,
        "components": comp,
    }


def table_spec(inp: dict[str, Any], level: int, prm: Any, fields: dict[str, str]) -> dict[str, Any]:
    from eranshahr.sealevel.drift_arcs import DRIFT_TABLE_VERSION

    return {
        "kind": "p7-sea-drift-table",
        "version": DRIFT_TABLE_VERSION,
        "level": int(level),
        "mesh": inp["mesh_key"],
        "table": inp["table_key"],
        "crossings": inp["crossings_key"],
        "fields": fields,
        "ell_m": ELL,
        "drift": {k: float(v) for k, v in vars(prm).items()},
        "n_particles": N_PARTICLES,
        "wind": None,
        "seed": 0,
    }


def cmd_table(paths: DataPaths, args: argparse.Namespace) -> None:
    from eranshahr.ocean.drift import DriftParams
    from eranshahr.sealevel.drift_arcs import build_drift_table

    level = int(args.level)
    wind, wind_file = era5_wind(paths) if args.alpha > 0 else (None, None)
    t0 = time.perf_counter()
    inp = table_inputs(paths, level)
    water = load_mask(paths, level)
    current, era, fields = era_currents(paths, level)
    prm = DriftParams(paddle_speed=args.vp, diffusivity=args.K, windage=args.alpha)
    spec = table_spec(inp, level, prm, fields)
    spec["era_level"] = era
    if wind_file is not None:
        spec["wind"] = wind_file
    out = products_dir(paths) / f"drift-{level}-{cache_key(spec)}.npz"
    if out.is_file() and args.limit is None:
        print(f"cached: {out}")
        return
    src, dst = inp["src"], inp["dst"]
    if args.limit is not None:
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(src), size=min(args.limit, len(src)), replace=False))
        src, dst = src[keep], dst[keep]
    months = tuple(args.months) if args.months else tuple(range(1, 13))
    print(f"inputs {time.perf_counter() - t0:.1f} s: {len(src)} pairs, era {era}", flush=True)
    key = (f"vp={args.vp:g}", f"alpha={args.alpha:g}", f"K={args.K:g}")
    table, stats = build_drift_table(
        level, src, dst, inp["lonlat"], inp["land"], water, current, prm,
        n_particles=N_PARTICLES, months=months, key=key, spec=spec, wind=wind,
        progress=(lambda s: print(s, flush=True)) if args.verbose else None,
    )  # fmt: skip
    stats.update(
        level=level,
        vp=args.vp,
        K=args.K,
        alpha=args.alpha,
        months=list(months),
        rows=len(table.node),
        rss_gb=_rss(),
        total_s=time.perf_counter() - t0,
    )
    if args.limit is None:
        table.save(out)
        stats["file"] = out.name
        stats["bytes"] = out.stat().st_size
    else:
        tmp = paths.cache_dir(REPORTS) / "tmp-size.npz"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        table.save(tmp)
        stats["bytes_sample"] = tmp.stat().st_size
        tmp.unlink()
    stats.update(summarise(table, inp["components"]))
    name = f"table-{level}-vp{args.vp:g}-K{args.K:g}" + ("-sample" if args.limit else "") + ".json"
    _report(paths, name, stats)


def summarise(table: Any, comp: np.ndarray) -> dict[str, Any]:
    """Shares of particles (over all pairs and months) landing on the target's component,
    on another component, back home, lost; within 2, 4 and 7 days; and per pair the best
    month's share on the target's component within 4 days (quantiles)."""
    n_tasks_pairs = len(table.src)
    out: dict[str, Any] = {}
    pr = table.pair.astype(np.int64)
    node = table.node.astype(np.int64)
    tgt = comp[table.dst[pr]] == comp[node]
    home = comp[table.src[pr]] == comp[node]
    months = np.unique(table.month).size or 1
    total = float(n_tasks_pairs * months * table.n_particles)
    for name, cnt in (("2d", table.n2), ("4d", table.n4), ("7d", table.n7)):
        c = cnt.astype(np.float64)
        out[f"target_{name}"] = float(c[tgt].sum() / total)
        out[f"home_{name}"] = float(c[home].sum() / total)
        out[f"other_{name}"] = float(c[~tgt & ~home].sum() / total)
        out[f"lost_{name}"] = (
            1.0 - out[f"target_{name}"] - out[f"home_{name}"] - out[f"other_{name}"]
        )
    code = pr * 13 + table.month.astype(np.int64)
    per = np.bincount(code, weights=np.where(tgt, table.n4.astype(float), 0.0),
                      minlength=n_tasks_pairs * 13).reshape(n_tasks_pairs, 13)  # fmt: skip
    best = per.max(axis=1) / table.n_particles
    out["best_month_target_4d_quantiles"] = {
        q: float(np.quantile(best, float(q))) for q in ("0.1", "0.25", "0.5", "0.75", "0.9")
    }
    out["pairs_best_target_4d_ge_0.5"] = int((best >= 0.5).sum())
    out["pairs_best_target_4d_gt_0"] = int((best > 0).sum())
    out["pairs"] = n_tasks_pairs
    return out


# ---------------------------------------------------------------------- drifters


def _box_cells(mask: Any, box: tuple[float, float, float, float]) -> tuple[np.ndarray, ...]:
    """Lon/lat of the land cells (0 m mask) inside ``box``."""
    w, s, e, n = box
    d = mask.d
    c0, c1 = int((w - mask.west) / d), int((e - mask.west) / d)
    r0, r1 = int((s - mask.south) / d), int((n - mask.south) / d)
    sub = ~mask.water[r0:r1, c0:c1]
    rr, cc = np.nonzero(sub)
    return mask.west + (c0 + cc + 0.5) * d, mask.south + (r0 + rr + 0.5) * d


def _tree(lon: np.ndarray, lat: np.ndarray) -> Any:
    from scipy.spatial import cKDTree

    return cKDTree(unit_vectors(lon, lat))


def unit_vectors(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Unit vectors of (lon, lat) on the sphere (the tracker's plain spherical frame)."""
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def cmd_drifter(paths: DataPaths, ks: list[float]) -> None:
    """The comparison with Kaifu et al. 2020 (docs/p7-seafaring.md §10.3)."""
    from eranshahr.core.rng import RngStreams
    from eranshahr.ocean.drift import destination
    from eranshahr.space.sphere import R_Q

    t0 = time.perf_counter()
    mask = load_mask(paths, 0)
    current, era, fields = era_currents(paths, 0.0)
    # release cells: 0 m water within 10 km of Taiwan's land, east of its centre
    tw_lon, tw_lat = _box_cells(mask, TAIWAN_BOX)
    keep = (tw_lat > 21.85) & (tw_lat < 25.35)
    tw = _tree(tw_lon[keep], tw_lat[keep])
    w, s, e, n = TAIWAN_BOX
    d = mask.d
    c0, c1 = int((w - mask.west) / d), int((e - mask.west) / d)
    r0, r1 = int((s - mask.south) / d), int((n - mask.south) / d)
    rr, cc = np.nonzero(mask.water[r0:r1, c0:c1])
    wl = mask.west + (c0 + cc + 0.5) * d
    wa = mask.south + (r0 + rr + 0.5) * d
    dist, _ = tw.query(unit_vectors(wl, wa))
    near = (dist * R_Q <= RELEASE_M) & (wl > TAIWAN_CENTRE_LON)
    rel_lon, rel_lat = wl[near], wa[near]
    # islands to approach
    cs = [_box_cells(mask, b) for b in SOUTH_CENTRAL]
    cs_tree = _tree(np.concatenate([c[0] for c in cs]), np.concatenate([c[1] for c in cs]))
    nl, na = _box_cells(mask, NORTH[0])
    n_tree = _tree(nl, na)
    print(f"release cells {len(rel_lon)}, CS land cells {cs_tree.n}, N {n_tree.n}", flush=True)
    results: dict[str, Any] = {}
    streams = RngStreams(0)
    steps = int(DRIFTER_DAYS * 24)
    dt = 3600.0
    for k_diff in ks:
        tallies = {"carried": 0, "crossed": 0, "approach_cs": 0, "approach_n": 0, "n": 0,
                   "landed": 0}  # fmt: skip
        for m in range(1, 13):
            cur = current(m)
            # the Kuroshio's eastern edge per 15' row (cells faster than 0.5 m/s in the box)
            u = cur.u
            v = cur.v
            spd = np.hypot(np.nan_to_num(u), np.nan_to_num(v))
            bw, bs, be, bn = KUROSHIO_BOX
            cw, ce = int((bw + 180) / 0.25), int((be + 180) / 0.25)
            rs, rn = int((bs + 90) / 0.25), int((bn + 90) / 0.25)
            fast = spd[rs:rn, cw:ce] > KUROSHIO_SPEED
            east_edge = np.full(720, np.nan)
            for r in range(rn - rs):
                cols = np.flatnonzero(fast[r])
                if len(cols):
                    east_edge[rs + r] = -180 + (cw + cols.max() + 1) * 0.25
            rng = streams.stream("drifter", f"K={k_diff:g}", str(m))
            pick = rng.integers(len(rel_lon), size=DRIFTER_PER_MONTH)
            lon = rel_lon[pick].copy()
            lat = rel_lat[pick].copy()
            noise = rng.standard_normal((steps, DRIFTER_PER_MONTH, 2))
            sig = np.sqrt(2 * k_diff * dt)
            alive = np.ones(DRIFTER_PER_MONTH, bool)
            carried = np.zeros(DRIFTER_PER_MONTH, bool)
            crossed = np.zeros(DRIFTER_PER_MONTH, bool)
            app_cs = np.zeros(DRIFTER_PER_MONTH, bool)
            app_n = np.zeros(DRIFTER_PER_MONTH, bool)
            landed = np.zeros(DRIFTER_PER_MONTH, bool)
            for st in range(steps + 1):
                # observe the current positions (all particles, landed ones stay put)
                uu, vv = cur(lon, lat, 0.0)
                carried |= np.hypot(uu, vv) > KUROSHIO_SPEED
                row = np.clip(((lat + 90) / 0.25).astype(int), 0, 719)
                edge = east_edge[row]
                crossed |= carried & np.isfinite(edge) & (lon >= edge + 0.25)
                uvec = unit_vectors(lon, lat)
                app_cs |= cs_tree.query(uvec)[0] * R_Q <= APPROACH_M
                app_n |= n_tree.query(uvec)[0] * R_Q <= APPROACH_M
                if st == steps:
                    break
                idx = np.flatnonzero(alive)
                if not len(idx):
                    break
                de = uu[idx] * dt + sig * noise[st, idx, 0]
                dn = vv[idx] * dt + sig * noise[st, idx, 1]
                mx, my = destination(lon[idx], lat[idx], 0.5 * de, 0.5 * dn, R_Q)
                ex, ey = destination(lon[idx], lat[idx], de, dn, R_Q)
                mid_land = ~mask(mx, my)
                end_land = ~mid_land & ~mask(ex, ey)
                lon[idx] = np.where(mid_land, mx, ex)
                lat[idx] = np.where(mid_land, my, ey)
                hit = mid_land | end_land
                landed[idx[hit]] = True
                alive[idx[hit]] = False
            tallies["n"] += DRIFTER_PER_MONTH
            tallies["carried"] += int(carried.sum())
            tallies["crossed"] += int((crossed & carried).sum())
            tallies["approach_cs"] += int((app_cs & carried).sum())
            tallies["approach_n"] += int((app_n & carried).sum())
            tallies["landed"] += int(landed.sum())
        c = max(tallies["carried"], 1)
        shares = {q: tallies[q] / c for q in ("crossed", "approach_cs", "approach_n")}
        within = {q: bool(KAIFU[q] / TOLERANCE <= shares[q] <= KAIFU[q] * TOLERANCE) for q in KAIFU}
        results[f"{k_diff:g}"] = {
            "tallies": tallies,
            "shares": shares,
            "within_factor_3": within,
            "passes": all(within.values()),
        }
        print(f"K={k_diff:g}: {json.dumps(results[f'{k_diff:g}'])}", flush=True)
    out = {
        "observed": KAIFU,
        "tolerance_factor": TOLERANCE,
        "era_level": era,
        "fields": fields,
        "release_cells": len(rel_lon),
        "per_month": DRIFTER_PER_MONTH,
        "days": DRIFTER_DAYS,
        "results": results,
        "seconds": time.perf_counter() - t0,
        "note": "alpha 0, v_p 0, step 1 h, the 0 m era field (ell 200 km); the step is the "
        "tracker's (eranshahr.ocean.drift), observed every hour",
    }
    _report(paths, "drifter.json", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("masks")
    m.add_argument("--levels", type=int, nargs="+", default=[0, -50, -100, -120])
    t = sub.add_parser("table")
    t.add_argument("--level", type=int, required=True)
    t.add_argument("--vp", type=float, default=0.0)
    t.add_argument("--alpha", type=float, default=0.0)
    t.add_argument("--K", type=float, default=K_MAIN)
    t.add_argument("--months", type=int, nargs="*")
    t.add_argument("--limit", type=int, default=None, help="a random sample of pairs (timing)")
    t.add_argument("--verbose", action="store_true")
    d = sub.add_parser("drifter")
    d.add_argument("--K", type=float, nargs="+", default=[0.0, 2000.0, 5000.0, 15000.0])
    args = ap.parse_args()
    paths = DataPaths.default()
    if args.cmd == "masks":
        cmd_masks(paths, args.levels)
    elif args.cmd == "table":
        cmd_table(paths, args)
    elif args.cmd == "drifter":
        cmd_drifter(paths, args.K)


if __name__ == "__main__":
    main()
