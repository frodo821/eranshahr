"""P7-3 runs (``docs/p7-forage.md``): hunter-gatherers from Africa on the era coast and
palaeoclimate (``scenarios/p7.py``). Exploratory: nothing is judged or tuned.

    uv run python scripts/p7_forage.py regions                      # region table (before any run)
    uv run python scripts/p7_forage.py run trial --t0 -120000 --t1 -100000
    uv run python scripts/p7_forage.py run sens-rsea1 --variant rsea1 --t1 -117000
    uv run python scripts/p7_forage.py summary <out>                # summary of a finished run

Outputs (not committed) go to ``data/cache/runs/p7-forage/<out>/``: ``run/`` (the
engine's tables, events and snapshots), ``summary.json`` and, while running,
``checkpoint.pkl`` (written every ``--checkpoint-every`` years; ``--resume`` continues
from it). ``meta.json`` is written once, with the run's ``conditions`` (variant,
options, crossing choice, period, seed, arcs, walk, input keys); the checkpoint records
the same conditions and ``--resume`` refuses a run built under others, or a missing
checkpoint (``docs/p7-integ.md`` #3). Each resume is appended to ``resumes.json``.

The inputs are the P7 default (owner, 2026-12-19; ``docs/p7-fix.md`` §9): the
voyage-time crossing arcs of ``p7-cross`` (``--arcs time``) and the 15" walk table v3 on
the coast. The P7-3 runs of ``docs/p7-forage.md`` used ``--arcs gap --no-walk``.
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

from eranshahr.data import DataPaths  # noqa: E402
from scenarios.p7 import P7Foragers, P7Options  # noqa: E402

OUT_DIR = "runs/p7-forage"
P7_ARCS = "time"
"""The P7 default crossing arcs (``p7_land`` cap): the voyage-time arcs of ``p7-cross``."""
P7_WALK = True
"""The P7 default walk table: the 15" walk table v3 (``p7_fix.walk_path``) on the coast."""
LEGACY_ARCS, LEGACY_WALK = "gap", False
"""The inputs of runs whose ``meta.json`` does not record them (the P7-3 runs)."""
FULL_YEARS = 120_000
SNAPSHOT_EVERY = 500.0


class RseaOne(P7Foragers):
    """Sensitivity: ``r_sea`` = 1 (the sailing time at the walking cost)."""

    options = P7Options(sea_risk=1.0)


class RseaTen(P7Foragers):
    """Sensitivity: ``r_sea`` = 10."""

    options = P7Options(sea_risk=10.0)


class CutoffTwo(P7Foragers):
    """Sensitivity: the migration reach 2 λ (300 km)."""

    options = P7Options(cutoff=2.0)


class CutoffFive(P7Foragers):
    """Sensitivity: the migration reach 5 λ (750 km)."""

    options = P7Options(cutoff=5.0)


class Closed(P7Foragers):
    """The one variant of the undetermined arcs: not passable."""

    options = P7Options(undetermined="closed")


class NoArcs(P7Foragers):
    """Diagnostic: no crossing arcs at all (the sea cannot be crossed)."""

    options = P7Options(crossing_arcs=False)


VARIANTS: dict[str, type[P7Foragers]] = {
    "default": P7Foragers,
    "rsea1": RseaOne,
    "rsea10": RseaTen,
    "cutoff2": CutoffTwo,
    "cutoff5": CutoffFive,
    "closed": Closed,
    "noarcs": NoArcs,
}


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def load_inputs(paths: DataPaths, *, arcs: str = P7_ARCS, walk: bool = P7_WALK) -> Any:
    """The P7 inputs: ``arcs``, the crossing arcs (``p7_land`` cap: ``"time"`` or
    ``"gap"``); ``walk``, the 15" walk table on the coast (``EraCoast(walk=...)``)."""
    import dataclasses

    import p7_land
    import s0_sealevel as s0
    from eranshahr.sealevel.tables import SeaLevelTable
    from scenarios.p7 import p7_inputs

    _m, mpath = s0.p7_mesh(paths)
    tpath, _ = s0.table_path(paths, mpath, 5)
    ct, fish = p7_land.load_products(paths, None, arcs)
    cpath, fpath, _spec = p7_land.products_path(paths, None, arcs)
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
        import p7_fix

        wpath, _wspec, _wm, _wt = p7_fix.walk_path(paths)
        coast = dataclasses.replace(coast, walk=p7_fix.load_walk(paths))
        keys["walk"] = wpath.name
        coast, keys = _with_line_water(paths, coast, keys, arcs)
    return dataclasses.replace(inputs, coast=coast, keys=keys)


def _with_line_water(
    paths: DataPaths, coast: Any, keys: dict[str, str], arcs: str
) -> tuple[Any, dict[str, str]]:
    """With the ``time2`` crossing table, the strait arcs follow the walk table's design
    (only pairs whose 60" line sees no water, ``docs/p7-sea.md``): the coast gets the
    line-water product and the keys its name."""
    if arcs != "time2":
        return coast, keys
    import dataclasses

    import p7_seafix

    lpath, _spec = p7_seafix.line_water_path(paths)
    coast = dataclasses.replace(coast, line_water=p7_seafix.load_line_water(paths))
    return coast, {**keys, "line_water": lpath.name}


def run_inputs(d: Path, paths: DataPaths | None = None) -> tuple[str, bool]:
    """The ``(arcs, walk)`` a finished run used: its ``meta.json``'s ``arcs`` and
    ``walk``; for a run that does not record them, read from its input keys (the
    crossing table's file is the ``time`` or the ``gap`` product, a ``walk`` key means
    the walk table; ``docs/p7-integ.md`` #6); the legacy P7-3 inputs only if it records
    no input keys either."""
    meta = json.loads((d / "meta.json").read_text())
    if "arcs" in meta and "walk" in meta:
        return str(meta["arcs"]), bool(meta["walk"])
    keys = meta.get("inputs") or {}
    if "crossings" not in keys:
        return LEGACY_ARCS, LEGACY_WALK
    import p7_land

    paths = paths or DataPaths.default()
    by_name = {p7_land.products_path(paths, None, cap)[0].name: cap for cap in p7_land.CAPS}
    if keys["crossings"] not in by_name:
        raise ValueError(f"{d}: crossing table {keys['crossings']} is neither P7 product")
    return by_name[keys["crossings"]], "walk" in keys


def load_coast(paths: DataPaths, *, arcs: str, walk: bool) -> tuple[Any, dict[str, str]]:
    """The era coast of the P7 inputs alone (no palaeoclimate: for the post-hoc tools)
    and its input keys (as :func:`load_inputs` records them)."""
    import dataclasses

    import p7_land
    import s0_sealevel as s0
    from eranshahr.sealevel.runtime import EraCoast
    from eranshahr.sealevel.tables import SeaLevelTable

    mesh, mpath = s0.p7_mesh(paths)
    tpath, _ = s0.table_path(paths, mpath, 5)
    ct, fish = p7_land.load_products(paths, None, arcs)
    cpath, fpath, _spec = p7_land.products_path(paths, None, arcs)
    coast = EraCoast(mesh, SeaLevelTable.load(tpath), s0.curve(paths), crossings=ct,
                     fishing=(np.asarray(fish["levels"]), np.asarray(fish["area"])))  # fmt: skip
    keys = {"table": tpath.name, "crossings": cpath.name, "fishing": fpath.name}
    if walk:
        import p7_fix

        wpath, _wspec, _wm, _wt = p7_fix.walk_path(paths)
        coast = dataclasses.replace(coast, walk=p7_fix.load_walk(paths))
        keys["walk"] = wpath.name
        coast, keys = _with_line_water(paths, coast, keys, arcs)
    return coast, keys


def run_conditions(args: argparse.Namespace, sc: Any, inputs: Any) -> dict[str, Any]:
    """What a run is built from (``meta.json``'s ``conditions``, the checkpoint's)."""
    import dataclasses

    opts = type(sc).options
    return {
        "variant": args.variant,
        "scenario": f"{type(sc).__module__}.{type(sc).__qualname__}",
        "options": dataclasses.asdict(opts),
        "params": {k: str(v) for k, v in type(sc).params.items()},
        "crossing_choice": dataclasses.asdict(type(sc).crossing_choice()),
        "t0": args.t0,
        "t1": args.t1,
        "seed": args.seed,
        "arcs": str(args.arcs),
        "walk": not args.no_walk,
        "inputs": inputs.keys,
    }


def cmd_regions(paths: DataPaths) -> None:
    """The regions' nodes and land (at -120 kyr, the LGM and 0) and, for Sahul, the
    agreement with the land component of Australia at the lowest table step."""
    from eranshahr.mesh.assembly import lumped_mass_vector
    from eranshahr.space.sphere import lonlat_to_unit
    from eranshahr.systems.arrival import REGIONS, region_nodes

    inputs = load_inputs(paths)
    coast, mesh = inputs.coast, inputs.mesh
    nodes = region_nodes(mesh)
    area = np.asarray(lumped_mass_vector(mesh), dtype=np.float64)
    out: dict[str, Any] = {}
    for t in (-120_000.0, -21_000.0, 0.0):
        k = coast.step(t)
        land = coast.land_fraction(k)
        out[f"{t:g}"] = {
            "step": k,
            "regions": {
                r: {
                    "nodes": len(n),
                    "land_nodes": int((land[n] > 0).sum()),
                    "land_km2": float((land[n] * area[n]).sum() / 1e6),
                }
                for r, n in nodes.items()
            },
        }
    lo = int(coast.table.levels[0])
    comp = coast.components(lo)
    u = lonlat_to_unit(np.array([[134.0, -24.0]]))[0]
    c = comp[int(np.argmax(np.asarray(mesh.nodes) @ u))]
    sahul_comp = set(np.flatnonzero(comp == c).tolist())
    sahul_poly = set(nodes["sahul"].tolist()) & set(np.flatnonzero(coast.land_fraction(lo) > 0))
    out["sahul_vs_component"] = {
        "step": lo,
        "component_nodes": len(sahul_comp),
        "polygon_land_nodes": len(sahul_poly),
        "both": len(sahul_comp & sahul_poly),
        "component_only": len(sahul_comp - sahul_poly),
        "polygon_only": len(sahul_poly - sahul_comp),
    }
    out["polygons"] = {k: [list(map(list, r)) for r in v] for k, v in REGIONS.items()}
    d = paths.cache_dir(OUT_DIR)
    d.mkdir(parents=True, exist_ok=True)
    (d / "regions.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "polygons"}, indent=1))


def build(
    paths: DataPaths,
    variant: str,
    t0: float,
    t1: float,
    seed: int,
    *,
    arcs: str = P7_ARCS,
    walk: bool = P7_WALK,
) -> Any:
    from scenarios.p7 import simulate

    inputs = load_inputs(paths, arcs=arcs, walk=walk)
    snaps = np.arange(t0, t1 + 0.5, SNAPSHOT_EVERY)
    return inputs, simulate(
        inputs, VARIANTS[variant], seed=seed, t0=t0, t1=t1, snapshot_times=snaps.tolist()
    )


def cmd_run(paths: DataPaths, args: argparse.Namespace) -> None:
    out = paths.cache_dir(OUT_DIR, args.out)
    ck = out / "checkpoint.pkl"
    if args.resume:
        if not ck.is_file():
            raise SystemExit(f"--resume: no checkpoint at {ck}")
    elif out.exists():
        raise SystemExit(f"{out} exists (new results go to a new directory; --resume to continue)")
    out.mkdir(parents=True, exist_ok=True)
    a = time.perf_counter()
    arcs, walk = str(args.arcs), not args.no_walk
    inputs, sim = build(paths, args.variant, args.t0, args.t1, args.seed, arcs=arcs, walk=walk)
    build_s = time.perf_counter() - a
    sc = sim.p7_scenario
    cond = json.loads(json.dumps(run_conditions(args, sc, inputs), sort_keys=True, default=str))
    walls: list[tuple[float, float]] = []
    ck_times: list[float] = []
    if args.resume:
        meta = json.loads((out / "meta.json").read_text())
        if meta.get("conditions") != cond:
            raise SystemExit(f"--resume: {out}/meta.json records other run conditions")
        try:
            sim.load_checkpoint(ck, conditions=cond)
        except ValueError as e:
            raise SystemExit(f"--resume: {e}") from None
        resumed_at = sim.now
        prev = out / "progress.json"
        if prev.is_file():
            walls = [
                (float(x[0]), float(x[1]))
                for x in json.loads(prev.read_text())["walls"]
                if x[0] < resumed_at
            ]
        log = out / "resumes.json"
        resumes = json.loads(log.read_text()) if log.is_file() else []
        resumes.append({"resumed_at": resumed_at, "build_s": build_s})
        log.write_text(json.dumps(resumes, indent=1) + "\n")
    else:
        meta = {
            **cond,
            "conditions": cond,
            "start": vars(sc.start),
            "build_s": build_s,
            "resumed_at": None,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(json.dumps(meta["start"], default=str), flush=True)
    every = float(args.checkpoint_every)
    next_ck = (np.floor((sim.now - args.t0) / every) + 1) * every + args.t0
    while not sim.finished:
        a = time.perf_counter()
        t = sim.now
        sim.run(until=sim.now + 1.0)
        walls.append((t, time.perf_counter() - a))
        if sim.now >= next_ck - 1e-9 and not sim.finished:
            b = time.perf_counter()
            sim.save_checkpoint(ck, conditions=cond)
            ck_times.append(time.perf_counter() - b)
            (out / "progress.json").write_text(json.dumps({"walls": walls}) + "\n")
            next_ck += every
            w = np.array([x[1] for x in walls[-int(every) :]])
            print(
                f"t={sim.now:.0f} median {np.median(w):.3f}s/yr, "
                f"pop {float(np.asarray(sim.state['population'].value).sum()):.4g}, "
                f"rss {_rss():.2f} GB",
                flush=True,
            )
    sim.write(out / "run")
    (out / "progress.json").write_text(json.dumps({"walls": walls}) + "\n")
    summary = summarise(out, sim, walls, ck_times, ck)
    print(json.dumps(summary, indent=1, default=float))


def summarise(
    out: Path, sim: Any, walls: list[Any], ck_times: list[float], ck: Path
) -> dict[str, Any]:
    from eranshahr.systems.arrival import ARRIVAL_LEVELS

    arrival = next(s for s in sim.systems if s.name == "arrival")
    coast = sim.world.effects[0].coast
    t_arr = np.array([w[0] for w in walls])
    w_arr = np.array([w[1] for w in walls])
    steps = np.array([coast.step(t) for t in t_arr])
    change = np.r_[False, steps[1:] != steps[:-1]]
    quiet = w_arr[~change & (t_arr > t_arr[0])]
    busy = w_arr[change]
    base = float(np.mean(quiet)) if len(quiet) else float("nan")
    excess = float(np.mean(busy) - base) if len(busy) else float("nan")
    full_changes = 460  # S0: the 1 m step crossings over -120 kyr -> 0 (docs/sea-level.md)
    import pyarrow.parquet as pq

    tab = out / "run" / "p7.parquet"
    z: dict[str, Any] = {}
    curve: dict[str, Any] = {}
    if tab.is_file():
        p7 = {k: np.asarray(v) for k, v in pq.read_table(tab).to_pydict().items()}
        for col in ("z1_water", "z1_ice_full", "z1_ice_half", "on_ice"):
            z[col] = {
                "max": float(p7[col].max()),
                "years_over_1e-9": int((p7[col] > 1e-9).sum()),
            }
        t = p7["t"]
        sel = np.flatnonzero(((t - t[0]) % 1000 == 0) | (t == t[-1]))
        curve = {
            f"{t[i]:g}": {
                c: float(p7[c][i]) for c in ("population", "off_start", "occupied_nodes", "on_ice")
            }
            for i in sel
        }
    sea = getattr(sim.systems[0], "changes", [])
    prod = next(s for s in sim.systems if s.name == "production")
    out_obj = {
        "years": len(walls),
        "first_year_s": float(w_arr[0]) if len(w_arr) else float("nan"),
        "per_year_median_s": float(np.median(w_arr[1:])) if len(w_arr) > 1 else float("nan"),
        "per_year_mean_no_change_s": base,
        "change_year_excess_s": excess,
        "step_changes": int(change.sum()),
        "coast_changes_logged": len(sea),
        "graph_builds": len(sim.graph_builds),
        "graph_seconds_total": float(np.sum(sim.graph_seconds)),
        "land_recomputed": len(prod.land_computed),
        "timings_s": dict(sim.timings),
        "checkpoint": {
            "writes": len(ck_times),
            "seconds_mean": float(np.mean(ck_times)) if ck_times else None,
            "bytes": ck.stat().st_size if ck.is_file() else None,
        },
        "projection_full_run_h": (FULL_YEARS * base + full_changes * excess) / 3600.0
        if np.isfinite(excess)
        else FULL_YEARS * base / 3600.0,
        "arrivals": {f"{lv:g}": arrival.arrivals(lv) for lv in ARRIVAL_LEVELS},
        "z": z,
        "curve_every_1000": curve,
        "rss_gb": _rss(),
    }
    (out / "summary.json").write_text(json.dumps(out_obj, indent=1, default=float) + "\n")
    return out_obj


def cmd_arcs(paths: DataPaths, out_name: str, dest: Path | None = None) -> None:
    """Which crossing arcs the run's people stood at (D; ``docs/p7-land.md`` §8 4-5): at
    every population snapshot, the run's passable crossing arcs of the step
    (:meth:`~eranshahr.sealevel.runtime.EraCoast.crossing_arcs` with the variant's
    choice: the table's within the cap and, with the walk table, its strait arcs) leaving
    an occupied node (>= 1 person), and of those the **frontier** arcs into an empty node
    (< 1 person) of another land component (the run's components: the walk components
    with the walk table); how many are undetermined, lack the era's current field
    (``era_missing``) or are strait arcs. Reads the run's own inputs (refuses a run whose
    input keys differ) and writes ``dest`` (default ``arcs.json`` in the run, never
    overwritten)."""
    from eranshahr.sealevel.crossings import FLAG_BITS

    d = paths.cache_dir(OUT_DIR, out_name)
    dest = dest or d / "arcs.json"
    if dest.exists():
        raise SystemExit(f"{dest} exists (write the new aggregation to a new file)")
    meta = json.loads((d / "meta.json").read_text())
    arcs_kind, walk = run_inputs(d, paths)
    coast, keys = load_coast(paths, arcs=arcs_kind, walk=walk)
    ran = meta.get("inputs") or {}
    for name, value in keys.items():
        if name in ran and ran[name] != value:
            raise SystemExit(f"{d}: the run used {name} {ran[name]}, now {value}")
    choice = VARIANTS[meta["variant"]].crossing_choice()
    snaps = np.load(d / "run" / "snapshots.npz")
    und, era = FLAG_BITS["undetermined"], FLAG_BITS["era_missing"]
    rows = []
    for key in sorted((k for k in snaps.files if "@" in k), key=lambda k: float(k.split("@")[1])):
        t = float(key.split("@")[1])
        pop = np.asarray(snaps[key], dtype=np.float64)
        k = coast.step(t)
        comp = coast.components(k)
        a = coast.crossing_arcs(k, choice)
        src, dst, fl = a["src"], a["dst"], a["flags"]
        strait = a["month"] < 0  # the walk table's strait arcs
        occ = pop[src] >= 1.0
        front = occ & (pop[dst] < 1.0) & (comp[src] != comp[dst])
        rows.append(
            {
                "t": t,
                "step": k,
                "arcs": len(src),
                "strait_arcs": int(strait.sum()),
                "frontier_strait": int((front & strait).sum()),
                "from_occupied": int(occ.sum()),
                "from_occupied_undetermined": int((occ & ((fl & und) > 0)).sum()),
                "from_occupied_era_missing": int((occ & ((fl & era) > 0)).sum()),
                "frontier": int(front.sum()),
                "frontier_undetermined": int((front & ((fl & und) > 0)).sum()),
                "frontier_era_missing": int((front & ((fl & era) > 0)).sum()),
                "frontier_gap_km_max": float(a["gap"][front].max() / 1e3) if front.any() else 0.0,
            }
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = {"run": str(d), "arcs": arcs_kind, "walk": walk, "inputs": keys,
            "choice": {"ell_m": choice.ell_m, "speed": choice.speed,
                       "time_max_s": choice.time_max_s, "undetermined": choice.undetermined,
                       "arcs": choice.arcs}}  # fmt: skip
    dest.write_text(json.dumps({"meta": head, "rows": rows}, indent=1) + "\n")
    for r in rows:
        print(r)


def cmd_z2(
    paths: DataPaths, out_name: str, *, arcs: str | None = None, walk: bool | None = None
) -> None:
    """P7-Z2 over a finished run: for every sea-level step the run passed through, build
    the run's routing graph (same variant) in the first year of that step and count the
    mesh arcs between different land components that are not crossing arcs (must be 0)."""
    import pyarrow.parquet as pq

    from eranshahr.sealevel.runtime import crossings_without_arcs
    from scenarios.p7 import simulate

    d = paths.cache_dir(OUT_DIR, out_name)
    variant = json.loads((d / "meta.json").read_text())["variant"]
    sea = pq.read_table(d / "run" / "sea_level.parquet", columns=["t", "step"]).to_pydict()
    first: dict[int, float] = {}
    for t, k in zip(sea["t"], sea["step"], strict=True):
        first.setdefault(int(k), float(t))
    run_arcs, run_walk = run_inputs(d, paths)
    inputs = load_inputs(
        paths,
        arcs=run_arcs if arcs is None else arcs,
        walk=run_walk if walk is None else walk,
    )
    rows = []
    for k, t in sorted(first.items(), key=lambda kv: kv[1]):
        sim = simulate(inputs, VARIANTS[variant], seed=0, t0=t, t1=t + 1.0)
        bad = crossings_without_arcs(sim.graph(), inputs.coast.components(k))
        rows.append({"step": k, "t": t, "mesh_arcs_across": len(bad)})
        print(rows[-1], flush=True)
    (d / "z2.json").write_text(json.dumps(rows, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("regions")
    ar = sub.add_parser("arcs")
    ar.add_argument("out")
    ar.add_argument("--dest", type=Path, default=None, help="output file (new)")
    sub.add_parser("z2").add_argument("out")
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--variant", default="default", choices=sorted(VARIANTS))
    r.add_argument("--t0", type=float, default=-120_000.0)
    r.add_argument("--t1", type=float, default=-100_000.0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--checkpoint-every", type=float, default=1000.0)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--arcs", default=P7_ARCS, choices=("time", "gap", "time2"),
                   help="crossing arcs (time2: docs/p7-sea.md)")  # fmt: skip
    r.add_argument("--no-walk", action="store_true", help="the S0 components (no walk table)")
    args = ap.parse_args()
    paths = DataPaths.default()
    if args.cmd == "regions":
        cmd_regions(paths)
    elif args.cmd == "arcs":
        cmd_arcs(paths, args.out, args.dest)
    elif args.cmd == "z2":
        cmd_z2(paths, args.out)
    else:
        cmd_run(paths, args)


if __name__ == "__main__":
    main()
