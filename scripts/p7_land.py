"""P7-2, era land and sea (``docs/p7-land.md``): build and measure its pieces.

    uv run python scripts/p7_land.py arcs [--levels -120 -119]   # crossing arcs + fishing belt
    uv run python scripts/p7_land.py arcs --cap time              # voyage-time arcs (§9)
    uv run python scripts/p7_land.py summary                      # arc counts per level
    uv run python scripts/p7_land.py trial --t0 -21000 --years 100 # timing trial on the P7 mesh

Outputs: the arcs and the belt in ``data/cache/sealevel/`` (keyed), reports (JSON) in
``data/cache/runs/p7-land/`` (not committed). Nothing here is used by any scenario.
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

OUT_DIR = "runs/p7-land"
OUT_DIR_TIME = "runs/p7-cross"


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def _write(paths: DataPaths, name: str, obj: Any, cap: str = "gap") -> None:
    d = paths.cache_dir(OUT_DIR if cap == "gap" else OUT_DIR_TIME)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")
    print(f"wrote {d / name}", flush=True)


CAPS = ("gap", "time", "time2")
"""``--cap``: ``gap`` the S0/P7-2 arcs (``G_max`` 100 km), ``time`` the voyage-time arcs
of ``docs/p7-land.md`` §9 (pre-filter ``G_pre`` 650 km, at most 150 km of land on a line,
pairs 800 km: the owner's decision of 2026-12-18, §9.7), ``time2`` the same with the
fixes of ``docs/p7-sea.md`` (every mesh neighbour counts for the coastal nodes; only a
third node's land is an islet)."""
TIME_PRE_FILTER_M: float = 650_000.0
TIME_LAND_MAX_M: float = 150_000.0
TIME_PAIR_MAX_M: float = TIME_PRE_FILTER_M + TIME_LAND_MAX_M
TIME_CHUNK_LINES: int = 40_000


def crossing_params(cap: str = "gap") -> Any:
    from eranshahr.sealevel.crossings import CrossingParams

    if cap == "gap":
        return CrossingParams()
    if cap not in CAPS:
        raise ValueError(f"unknown crossing product {cap!r}")
    fixes: dict[str, str] = (
        {"coast_nodes": "all", "islet_land": "foreign"} if cap == "time2" else {}
    )
    return CrossingParams(
        cap="time",
        gap_max_m=TIME_PRE_FILTER_M,
        pair_max_m=TIME_PAIR_MAX_M,
        chunk_lines=TIME_CHUNK_LINES,
        land_max_m=TIME_LAND_MAX_M,
        **fixes,  # type: ignore[arg-type]
    )


def arcs_spec(
    paths: DataPaths, levels: list[int] | None, cap: str = "gap"
) -> tuple[dict[str, Any], Any, Any]:
    from eranshahr.ocean.globalfield import global_cache_dir
    from eranshahr.sealevel.crossings import CROSSINGS_VERSION
    from eranshahr.sealevel.currents import index_products
    from eranshahr.sealevel.fishing import FishingParams

    mesh, mpath = s0.p7_mesh(paths)
    tpath, _tspec = s0.table_path(paths, mpath, 5)
    index = index_products(global_cache_dir(paths))
    params = crossing_params(cap)
    spec = {
        "kind": "p7-land",
        "version": CROSSINGS_VERSION,
        "mesh": mpath.stem,
        "table": tpath.stem,
        "fields": dict(sorted(index.keys.items())),
        "crossings": params.spec(),
        "fishing": vars(FishingParams()),
        "levels": levels,
    }
    return spec, (mesh, mpath, tpath), index


def products_path(
    paths: DataPaths, levels: list[int] | None, cap: str = "gap"
) -> tuple[Path, Path, dict[str, Any]]:
    """The crossing arcs and the fishing belt. The belt does not depend on the arcs: in
    ``time`` mode it is the ``gap`` product's (built with the S0/P7-2 arcs)."""
    spec, _m, _i = arcs_spec(paths, levels, cap)
    key = cache_key(spec)
    d = paths.cache_dir("sealevel")
    if cap == "gap":
        return d / f"crossings-{key}.npz", d / f"fishing-{key}.npz", spec
    _c, fpath, _s = products_path(paths, levels, "gap")
    return d / f"crossings-{key}.npz", fpath, spec


def cmd_arcs(paths: DataPaths, levels: list[int] | None, cap: str = "gap") -> None:
    from eranshahr.sealevel.crossings import build_crossings
    from eranshahr.sealevel.currents import ERA_LEVELS, era_field
    from eranshahr.sealevel.fishing import FishingParams, belt_cells, land_belt
    from eranshahr.sealevel.tables import SeaLevelTable

    spec, (mesh, _mpath, tpath), index = arcs_spec(paths, levels, cap)
    cpath, fpath, _spec = products_path(paths, levels, cap)
    if cpath.is_file() and (cap == "time" or fpath.is_file()):
        print(f"cached: {cpath}")
        return
    with_fish = cap == "gap"
    t0 = time.perf_counter()
    table = SeaLevelTable.load(tpath)
    grid = s0.etopo60()
    print(f"read table and ETOPO 60s: {time.perf_counter() - t0:.1f} s", flush=True)
    fields = {lv: era_field(index, lv) for lv in ERA_LEVELS}
    nodes = np.asarray(mesh.nodes)
    fp = FishingParams()
    fish: dict[int, np.ndarray] = {}
    fish_s: list[float] = []

    def on_level(level: int, oc: np.ndarray, de: np.ndarray) -> None:
        if not with_fish:
            return
        t1 = time.perf_counter()
        belt = belt_cells(grid, oc | de, fp)
        fish[level] = land_belt(grid, belt, 5, nodes, table.land_fraction(level), fp)
        fish_s.append(time.perf_counter() - t1)

    t0 = time.perf_counter()
    ct = build_crossings(
        grid,
        nodes,
        np.asarray(mesh.edges, dtype=np.int64),
        table,
        fields,
        crossing_params(cap),
        radius=float(mesh.radius),
        levels=levels,
        on_level=on_level,
        spec=spec,
        progress=lambda s: print(s, flush=True),
    )
    secs = time.perf_counter() - t0
    ct.save(cpath)
    out = {
        "crossings": str(cpath),
        "bytes": cpath.stat().st_size,
        "seconds": secs,
        "rss_gb": _rss(),
        "rows": len(ct.level),
        "spec": ct.spec,
    }
    if with_fish:
        lv = sorted(fish)
        write_arrays(
            fpath,
            {
                "levels": np.asarray(lv, dtype=np.int64),
                "area": np.stack([fish[k] for k in lv]).astype(np.float64),
            },
        )
        out["fishing"] = str(fpath)
        out["fishing_s_per_level"] = [min(fish_s), float(np.median(fish_s)), max(fish_s)]
    print(json.dumps({k: v for k, v in out.items() if k != "spec"}, indent=1))
    name = "arcs.json" if levels is None else "arcs-subset.json"
    if cap not in ("gap", "time"):  # its own report: the time table's stays (docs/p7-sea.md)
        name = name.replace("arcs", f"arcs-{cap}")
    _write(paths, name, out, cap)


def load_products(
    paths: DataPaths, levels: list[int] | None = None, cap: str = "gap"
) -> tuple[Any, Any]:
    from eranshahr.sealevel.crossings import CrossingTable

    cpath, fpath, _spec = products_path(paths, levels, cap)
    f = read_arrays(fpath)
    return CrossingTable.load(cpath), f


def pre_filter_check(ct: Any) -> dict[str, dict[str, float]]:
    """Per ``ell``, speed and cap (§9.1 5): the arcs within the cap, the largest water
    gap among them against ``G_pre``, how many lie above 75 % and 90 % of it, and the
    largest mean ground speed ``gap / T`` of a determined arc."""
    from eranshahr.sealevel.crossings import FLAG_BITS

    g_pre = float(ct.spec["params"]["gap_max_m"])
    det = (ct.flags & FLAG_BITS["undetermined"]) == 0
    gap = ct.gap.astype(np.float64)
    out: dict[str, dict[str, float]] = {}
    for e, ell in enumerate(ct.ells_m):
        for s_, sp in enumerate(ct.speeds):
            t = ct.time[:, e, s_].astype(np.float64)
            fin = np.isfinite(t)
            vg = gap[fin & det] / t[fin & det]
            for h in TIME_CAPS_H:
                inside = fin & (t <= h * 3600.0)
                g = gap[inside]
                out[f"ell{int(ell / 1e3)}_v{sp:g}_T{h:g}h"] = {
                    "arcs": int(inside.sum()),
                    "max_gap_km": float(g.max() / 1e3) if len(g) else 0.0,
                    "max_gap_share_of_G_pre": float(g.max() / g_pre) if len(g) else 0.0,
                    "above_75pc": int((g > 0.75 * g_pre).sum()),
                    "above_90pc": int((g > 0.9 * g_pre).sum()),
                    "bound_km": float(max(vg.max() if len(vg) else 0.0, sp) * h * 3.6),
                    "max_vg_det": float(vg.max()) if len(vg) else float("nan"),
                }
    return out


TIME_CAPS_H: tuple[float, ...] = (24.0, 48.0, 96.0)
"""The voyage-time caps reported in ``time`` mode (band 24-96 h, main 48 h)."""


def cmd_summary(paths: DataPaths, levels: list[int] | None, cap: str = "gap") -> None:
    from eranshahr.sealevel.crossings import FLAG_BITS

    ct, fish = load_products(paths, levels, cap)
    out: dict[str, Any] = {"by_ell_speed": {}}
    caps = TIME_CAPS_H if cap == "time" else (None,)
    for ell in ct.ells_m:
        for sp in ct.speeds:
            for h in caps:
                name = f"ell{int(ell / 1e3)}_v{sp:g}" + ("" if h is None else f"_T{h:g}h")
                out["by_ell_speed"][name] = ct.counts(ell, sp, None if h is None else h * 3600.0)
    lv = np.unique(ct.level)
    flags: dict[str, dict[int, int]] = {}
    for name, bit in FLAG_BITS.items():
        flags[name] = {}
        for k in lv.tolist():
            a, b = np.searchsorted(ct.level, k), np.searchsorted(ct.level, k, side="right")
            flags[name][int(k)] = int(((ct.flags[a:b] & bit) > 0).sum())
    out["flags"] = flags
    out["fishing_total_km2"] = {
        int(k): float(fish["area"][n].sum() / 1e6) for n, k in enumerate(fish["levels"].tolist())
    }
    if cap == "time":
        out["pre_filter"] = pre_filter_check(ct)
        old, _f = load_products(paths, levels, "gap")
        out["old_by_level"] = old.counts(200e3, 1.0)
        for name, row in out["pre_filter"].items():
            print(name, row)
    _write(paths, "summary.json" if levels is None else "summary-subset.json", out, cap)
    main = "ell200_v1" + ("_T48h" if cap == "time" else "")
    for k in (0, -50, -100, -120, -130):
        if k in out["by_ell_speed"][main]:
            print(k, out["by_ell_speed"][main][k], {n: flags[n][k] for n in flags})


def cmd_verify_gap(paths: DataPaths, levels: list[int] | None, cap: str = "gap") -> None:
    """Rebuild the ``gap`` (S0/P7-2) arcs with the current code, in memory, and compare
    every array and the spec with the cached product (§9: the old mode reproduces)."""
    from eranshahr.sealevel.crossings import CrossingTable, build_crossings
    from eranshahr.sealevel.currents import ERA_LEVELS, era_field
    from eranshahr.sealevel.tables import SeaLevelTable

    spec, (mesh, _mpath, tpath), index = arcs_spec(paths, levels, "gap")
    cpath, _fpath, _spec = products_path(paths, levels, "gap")
    old = CrossingTable.load(cpath)
    t0 = time.perf_counter()
    new = build_crossings(
        s0.etopo60(),
        np.asarray(mesh.nodes),
        np.asarray(mesh.edges, dtype=np.int64),
        SeaLevelTable.load(tpath),
        {lv: era_field(index, lv) for lv in ERA_LEVELS},
        crossing_params("gap"),
        radius=float(mesh.radius),
        levels=levels,
        spec=spec,
        progress=lambda m: print(m, flush=True),
    )
    names = ("level", "src", "dst", "gap", "land", "flags", "era", "time", "month", "ok_months")
    same = {k: bool(np.array_equal(getattr(old, k), getattr(new, k))) for k in names}
    out = {
        "product": str(cpath),
        "rows": [len(old.level), len(new.level)],
        "arrays_identical": same,
        "speeds_ells_identical": old.speeds == new.speeds and old.ells_m == new.ells_m,
        "spec_identical": old.spec == new.spec,
        "seconds": time.perf_counter() - t0,
        "rss_gb": _rss(),
    }
    print(json.dumps(out, indent=1))
    _write(paths, "verify-gap.json", out, "time")


REACH_SOURCE: tuple[float, float] = (37.0, 0.0)
"""East Africa (lon, lat), as the P7-2 one-off check (§1.2)."""
REACH_TARGETS: dict[str, tuple[float, float]] = {
    "Sahul (New Guinea)": (143.0, -6.0),
    "Sahul (Australia)": (134.0, -25.0),
    "Tasmania": (146.5, -42.0),
    "Borneo (Sunda)": (114.0, 1.0),
    "Sulawesi": (121.0, -2.0),
    "Flores": (121.0, -8.6),
    "Timor": (125.5, -9.2),
    "Halmahera": (128.0, 1.0),
    "Luzon": (121.0, 16.5),
    "Mindanao": (125.0, 7.5),
    "Taiwan": (121.0, 23.7),
    "Okinawa": (127.9, 26.5),
    "Honshu": (138.0, 36.0),
    "Hokkaido": (143.0, 43.5),
    "New Ireland (Bismarck)": (152.0, -3.5),
    "Bougainville (Solomons)": (155.3, -6.2),
    "Andamans": (92.8, 12.0),
    "Sri Lanka": (80.7, 7.8),
    "Socotra": (53.9, 12.5),
    "Madagascar": (46.9, -19.0),
    "Canaries (Gran Canaria)": (-15.6, 27.95),
    "Britain": (-2.0, 53.0),
    "Ireland": (-8.0, 53.3),
    "Cyprus": (33.0, 35.0),
    "Crete": (24.9, 35.2),
    "Sardinia": (9.0, 40.0),
    "Iceland": (-19.0, 64.8),
    "North America": (-100.0, 40.0),
    "New Zealand": (172.0, -42.0),
}
REACH_LEVELS: tuple[int, ...] = (*range(-140, 1, 10), -50, -45, -35, -25, -15, -5)
REACH_NEAR_M: float = 120_000.0
"""A target is the nearest node with land within this distance (else no node)."""
MIGRATION_SEA_H: float = 450_000.0 / (3.0 * 1.4) / 3600.0
"""The longest crossing a year's migration spans: cut-off 3 lambda = 450 km of cost over
``r_sea v_walk`` = 4.2 m/s (land part of the arc not counted): 29.8 h."""


def _hops(
    n: int, land_edges: np.ndarray, src: np.ndarray, dst: np.ndarray, start: int
) -> np.ndarray:
    """Fewest crossings from ``start`` (walking within a land component is free)."""
    import scipy.sparse
    from scipy.sparse.csgraph import dijkstra

    e = land_edges
    rows = np.r_[e[:, 0], e[:, 1], src]
    cols = np.r_[e[:, 1], e[:, 0], dst]
    w = np.r_[np.full(2 * len(e), 1e-9), np.ones(len(src))]
    # parallel arcs (a crossing along a land edge): keep the cheapest, never the sum
    order = np.lexsort((w, cols, rows))
    rows, cols, w = rows[order], cols[order], w[order]
    first = np.r_[True, (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])]
    g = scipy.sparse.csr_matrix((w[first], (rows[first], cols[first])), shape=(n, n))
    d = dijkstra(g, directed=True, indices=start)
    out: np.ndarray = np.where(np.isfinite(d), np.floor(d + 0.5), -1).astype(np.int64)
    return out


def reach_settings(cap: str) -> list[tuple[str, float, float, float | None, bool]]:
    """(name, ell, speed, cap hours, determined only)."""
    if cap == "gap":
        return [("G_max 100 km", 200e3, 1.0, None, False), ("G_max det.", 200e3, 1.0, None, True)]
    m = MIGRATION_SEA_H
    return [
        ("T48 main", 200e3, 1.0, 48.0, False),
        ("T48 det.", 200e3, 1.0, 48.0, True),
        ("T24", 200e3, 1.0, 24.0, False),
        ("T96", 200e3, 1.0, 96.0, False),
        ("T48 v0.5", 200e3, 0.5, 48.0, False),
        ("T48 v1.5", 200e3, 1.5, 48.0, False),
        ("T48 ell50", 50e3, 1.0, 48.0, False),
        ("T48 ell500", 500e3, 1.0, 48.0, False),
        (f"T{m:.1f} (1-yr migration)", 200e3, 1.0, m, False),
    ]


def cmd_reach(paths: DataPaths, levels: list[int] | None, cap: str = "gap") -> None:
    """Fewest crossings from East Africa to island groups per sea level (observations;
    walking within a land component is free, as the routing's land arcs)."""
    from eranshahr.sealevel.crossings import FLAG_BITS, CrossingTable
    from eranshahr.sealevel.tables import SeaLevelTable

    _spec, (mesh, _mpath, tpath), _index = arcs_spec(paths, None, cap)
    cpath, _f, _s = products_path(paths, None, cap)
    ct = CrossingTable.load(cpath)
    table = SeaLevelTable.load(tpath)
    nodes = np.asarray(mesh.nodes)
    edges = np.asarray(mesh.edges, dtype=np.int64)
    lv_list = sorted(set(levels or REACH_LEVELS))
    radius = float(mesh.radius)

    def nearest(lf: np.ndarray, lon: float, lat: float) -> int:
        lo, la = np.radians(lon), np.radians(lat)
        u = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        d = np.arccos(np.clip(nodes @ u, -1.0, 1.0)) * radius
        d[lf <= 0] = np.inf
        k = int(np.argmin(d))
        return k if d[k] <= REACH_NEAR_M else -1

    out: dict[str, Any] = {"levels": lv_list, "settings": {}, "nodes": {}}
    settings = reach_settings(cap)
    for name, *_r in settings:
        out["settings"][name] = {t: {} for t in REACH_TARGETS}
    for lv in lv_list:
        lf = table.land_fraction(lv)
        comp = table.component[table.index(lv)]
        land = lf > 0
        ok = land[edges[:, 0]] & land[edges[:, 1]] & (comp[edges[:, 0]] == comp[edges[:, 1]])
        start = nearest(lf, *REACH_SOURCE)
        tnodes = {t: nearest(lf, *xy) for t, xy in REACH_TARGETS.items()}
        out["nodes"][lv] = {"start": start, **tnodes}
        for name, ell, sp, hours, det in settings:
            a = ct.at(lv, ell, sp, None if hours is None else hours * 3600.0)
            sel = np.ones(len(a["src"]), bool)
            if det:
                sel = (a["flags"] & FLAG_BITS["undetermined"]) == 0
            h = _hops(len(lf), edges[ok], a["src"][sel], a["dst"][sel], start)
            for t, k in tnodes.items():
                out["settings"][name][t][lv] = None if k < 0 else int(h[k])
    _write(paths, f"reach-{cap}.json", out, "time")
    for name, *_r in settings:
        print(f"== {name}")
        print("target".ljust(26) + "".join(f"{lv:>5d}" for lv in lv_list))
        for t in REACH_TARGETS:
            row = out["settings"][name][t]
            cells = [
                "   na" if row[lv] is None else (f"{row[lv]:5d}" if row[lv] >= 0 else "    -")
                for lv in lv_list
            ]
            print(t[:25].ljust(26) + "".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["arcs", "summary", "trial", "reach", "verify_gap"])
    ap.add_argument("--levels", type=int, nargs="*", default=None)
    ap.add_argument("--cap", choices=CAPS, default="gap", help="arcs and summary: §1 or §9")
    ap.add_argument("--t0", type=float, default=-21_000.0)
    ap.add_argument("--years", type=int, default=100)
    ap.add_argument("--out", default="p7-trial")
    ap.add_argument("--active", action="store_true", help="production's active nodes")
    ap.add_argument("--africa", action="store_true", help="start with people in East Africa")
    args = ap.parse_args()
    paths = DataPaths.default()
    if args.command == "trial":
        import p7_trial

        p7_trial.run(paths, args.t0, args.years, args.out, active=args.active, africa=args.africa)
        return
    globals()[f"cmd_{args.command}"](paths, args.levels, args.cap)


if __name__ == "__main__":
    main()
