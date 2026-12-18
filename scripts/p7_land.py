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


CAPS = ("gap", "time")
"""``--cap``: ``gap`` the S0/P7-2 arcs (``G_max`` 100 km), ``time`` the voyage-time arcs
of ``docs/p7-land.md`` §9 (pre-filter ``G_pre`` 400 km, pairs 550 km)."""
TIME_PRE_FILTER_M: float = 400_000.0
TIME_PAIR_MAX_M: float = 550_000.0
TIME_CHUNK_LINES: int = 40_000


def crossing_params(cap: str = "gap") -> Any:
    from eranshahr.sealevel.crossings import CrossingParams

    if cap == "gap":
        return CrossingParams()
    return CrossingParams(
        cap="time",
        gap_max_m=TIME_PRE_FILTER_M,
        pair_max_m=TIME_PAIR_MAX_M,
        chunk_lines=TIME_CHUNK_LINES,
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
    _write(paths, "arcs.json" if levels is None else "arcs-subset.json", out, cap)


def load_products(
    paths: DataPaths, levels: list[int] | None = None, cap: str = "gap"
) -> tuple[Any, Any]:
    from eranshahr.sealevel.crossings import CrossingTable

    cpath, fpath, _spec = products_path(paths, levels, cap)
    f = read_arrays(fpath)
    return CrossingTable.load(cpath), f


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
    _write(paths, "summary.json" if levels is None else "summary-subset.json", out, cap)
    main = "ell200_v1" + ("_T48h" if cap == "time" else "")
    for k in (0, -50, -100, -120, -130):
        if k in out["by_ell_speed"][main]:
            print(k, out["by_ell_speed"][main][k], {n: flags[n][k] for n in flags})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["arcs", "summary", "trial"])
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
