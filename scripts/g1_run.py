"""G1 validation: the Sasanian region on a sphere patch against the planar run.

Run from the repository root (the study area, HYDE and Cliopatria in the cache)::

    uv run python scripts/g1_run.py [--n 8] [--workers 5]

Runs ``Historical`` (P6c: the corrected Cliopatria timeline replayed) 200-700 CE for
seeds ``0..n-1`` on the planar study area and on the same mesh lifted onto the sphere
(``docs/global.md`` §6 G1), the members paired by seed (common random numbers), and
reports against the G1 thresholds:

- the total population, paired relative difference (sphere - plane) / plane, within 0.5 %;
- the population of each :data:`~scenarios.sasanian.REGIONS` region (the planar node
  labels for both: the nodes are the same), mean paired difference against the planar
  members' spread (standard deviation);
- every member's ownership at all the corrected timeline's breaks (88);
- the representation-error floor (IoU of the units with the Cliopatria polygons, raw
  timeline, per polity and year, in each run's own plane) within +-0.01;
- the runtime (setup and run, per member) within +20 %.

Nothing is tuned. Writes ``<data>/cache/runs/g1/summary.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # make the repository's `scenarios` package importable
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eranshahr.analysis.borders import iou_series  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.features.ids import FeatureId  # noqa: E402
from scenarios.sasanian import PERIOD, build, places, region_of_nodes, simulate  # noqa: E402
from scenarios.sasanian_borders import Historical, history_data  # noqa: E402

T0, T1 = PERIOD[0], 700.0
YEARS = tuple(float(y) for y in range(200, 701, 50))
IOU_YEARS = (250.0, 300.0, 400.0, 500.0, 600.0, 640.0, 680.0)
MAIN = tuple(
    FeatureId(p) for p in ("polity:sasanian", "polity:rome", "polity:rashidun", "polity:umayyad")
)
GEOMETRIES = ("plane", "sphere")

_data: str | None = None
_labels: np.ndarray | None = None


def _init(data: str | None, labels: np.ndarray) -> None:
    global _data, _labels
    _data, _labels = data, labels


def member(task: tuple[str, int]) -> dict[str, Any]:
    """One member: ``(geometry, seed)`` -> population by year and region, break
    mismatches and timings."""
    geometry, seed = task
    assert _labels is not None
    paths = DataPaths.default() if _data is None else DataPaths.under(_data)
    t = time.perf_counter()
    area = build(paths, geometry=geometry)  # type: ignore[arg-type]
    gazetteer = places(paths)
    h = history_data(area, gazetteer, paths)
    load = time.perf_counter() - t
    t = time.perf_counter()
    sim = simulate(
        area,
        Historical,
        seed=seed,
        t0=T0,
        t1=T1,
        places=gazetteer,
        snapshot_times=YEARS,
        snapshot_variables=("population",),
    )
    border_system = next(s for s in sim.systems if s.name == "borders")
    setup = time.perf_counter() - t
    t = time.perf_counter()
    sim.run()
    run = time.perf_counter() - t
    history = border_system.history
    breaks = [b for b in h.timeline.breaks if b <= T1]
    mismatches = sum(
        1
        for b, own in zip(h.timeline.breaks, h.timeline.owners, strict=True)
        if b <= T1 and dict(history.at(b).owner) != dict(own)
    )
    names = sorted(set(_labels.tolist()))
    total: dict[float, float] = {}
    regions: dict[float, dict[str, float]] = {}
    for y in YEARS:
        pop = np.asarray(sim.snapshots[("population", y)], dtype=float)
        total[y] = float(pop.sum())
        regions[y] = {r: float(pop[_labels == r].sum()) for r in names}
    return {
        "geometry": geometry,
        "seed": seed,
        "load_s": load,
        "setup_s": setup,
        "run_s": run,
        "breaks": len(breaks),
        "mismatches": mismatches,
        "total": total,
        "regions": regions,
    }


def iou_floor(geometry: str, paths: DataPaths) -> dict[float, dict[str, float]]:
    area = build(paths, geometry=geometry)  # type: ignore[arg-type]
    h = history_data(area, places(paths), paths)
    units = h.units
    iou = iou_series(units, h.raw.owner_at, h.rows, IOU_YEARS, units.domain())
    return {y: {str(p): float(d[p]) for p in MAIN if p in d} for y, d in iou.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args(argv)
    data = str(args.data_dir) if args.data_dir else None
    paths = DataPaths.under(data) if data else DataPaths.default()
    out_dir = paths.cache_dir("runs", "g1")
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    def stamp(text: str) -> None:
        print(f"[{time.perf_counter() - start:7.1f} s] {text}", flush=True)

    plane_area = build(paths)
    labels = region_of_nodes(plane_area)
    iou = {g: iou_floor(g, paths) for g in GEOMETRIES}
    stamp("IoU floors computed")

    tasks = [(g, s) for s in range(args.n) for g in GEOMETRIES]  # interleaved, paired
    results: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, initargs=(data, labels)) as pool:
        for r in pool.imap_unordered(member, tasks):
            stamp(
                f"{r['geometry']:6s} seed {r['seed']}: setup {r['setup_s']:.0f} s, run "
                f"{r['run_s']:.0f} s, mismatches {r['mismatches']}/{r['breaks']}"
            )
            results.append(r)
    by = {(r["geometry"], r["seed"]): r for r in results}
    seeds = list(range(args.n))

    # -- total population ---------------------------------------------------------------
    rel = np.array(
        [
            [by["sphere", s]["total"][y] / by["plane", s]["total"][y] - 1.0 for y in YEARS]
            for s in seeds
        ]
    )
    print("\ntotal population, paired relative difference sphere/plane - 1 (%):")
    print("  year " + "".join(f"{y:>8.0f}" for y in YEARS))
    print("  mean " + "".join(f"{100 * v:8.3f}" for v in rel.mean(axis=0)))
    print("  max| " + "".join(f"{100 * v:8.3f}" for v in np.abs(rel).max(axis=0)))
    print(f"  max |rel| over members and years: {100 * np.abs(rel).max():.3f} % (threshold 0.5 %)")
    tot_p = np.array([[by["plane", s]["total"][y] for y in YEARS] for s in seeds])
    tot_s = np.array([[by["sphere", s]["total"][y] for y in YEARS] for s in seeds])
    ens = tot_s.mean(axis=0) / tot_p.mean(axis=0) - 1.0
    spread = tot_p.std(axis=0, ddof=1) / tot_p.mean(axis=0)
    print("  ens. " + "".join(f"{100 * v:8.3f}" for v in ens) + "   (ensemble means)")
    print("  sd_p " + "".join(f"{100 * v:8.3f}" for v in spread) + "   (planar spread)")
    print("  sd_d " + "".join(f"{100 * v:8.3f}" for v in rel.std(axis=0, ddof=1)) + "   (paired)")

    # -- regions ------------------------------------------------------------------------
    names = sorted(set(labels.tolist()))
    print("\nregional population: mean paired difference / planar spread (sd), per year")
    print("  " + "region".ljust(24) + "".join(f"{y:>7.0f}" for y in YEARS[1:]))
    region_ratio: dict[str, list[float]] = {}
    for name in names:
        row = []
        for y in YEARS[1:]:
            pl = np.array([by["plane", s]["regions"][y][name] for s in seeds])
            d = np.array([by["sphere", s]["regions"][y][name] for s in seeds]) - pl
            sd = float(pl.std(ddof=1)) if len(pl) > 1 else float("nan")
            row.append(abs(float(d.mean())) / sd if sd > 0 else float("nan"))
        region_ratio[name] = row
        print("  " + name[:24].ljust(24) + "".join(f"{v:7.2f}" for v in row))
    worst = max(v for row in region_ratio.values() for v in row if np.isfinite(v))
    over = sum(v > 1 for row in region_ratio.values() for v in row)
    n_cells = sum(len(row) for row in region_ratio.values())
    print(f"  worst |mean diff| / sd: {worst:.2f}; cells > 1: {over} of {n_cells}")
    # the same against the pooled spread of both ensembles, and as a paired t statistic
    pooled_ratio: dict[str, list[float]] = {}
    t_stat: dict[str, list[float]] = {}
    for name in names:
        pooled_ratio[name], t_stat[name] = [], []
        for y in YEARS[1:]:
            pl = np.array([by["plane", s]["regions"][y][name] for s in seeds])
            sp = np.array([by["sphere", s]["regions"][y][name] for s in seeds])
            d = sp - pl
            pooled = float(np.concatenate([pl, sp]).std(ddof=1))
            pooled_ratio[name].append(abs(float(d.mean())) / pooled if pooled > 0 else 0.0)
            se = float(d.std(ddof=1)) / np.sqrt(len(d))
            t_stat[name].append(float(d.mean()) / se if se > 0 else 0.0)
    worst_pooled = max(v for row in pooled_ratio.values() for v in row)
    over_pooled = sum(v > 1 for row in pooled_ratio.values() for v in row)
    big_t = sum(abs(v) > 3 for row in t_stat.values() for v in row)
    print(
        f"  against the pooled spread of both ensembles: worst {worst_pooled:.2f}, cells > 1: "
        f"{over_pooled}; paired |t| > 3 in {big_t} of {n_cells} cells"
    )

    # -- breaks ---------------------------------------------------------------------------
    mism = {g: [by[g, s]["mismatches"] for s in seeds] for g in GEOMETRIES}
    n_breaks = by["sphere", 0]["breaks"]
    print(f"\ntimeline breaks <= {T1:g}: {n_breaks}; mismatches per member: {mism}")

    # -- IoU floor ------------------------------------------------------------------------
    print("\nIoU floor (units vs Cliopatria polygons, raw timeline): plane / sphere / diff")
    iou_diff = 0.0
    for y in IOU_YEARS:
        cells = []
        for p in MAIN:
            a, b = iou["plane"][y].get(str(p)), iou["sphere"][y].get(str(p))
            if a is None or b is None:
                cells.append(f"{'-':>20}")
                continue
            iou_diff = max(iou_diff, abs(b - a))
            cells.append(f"{a:6.3f} {b:6.3f} {b - a:+6.3f}")
        print(f"  {y:5.0f} " + "  ".join(cells))
    print(f"  max |diff|: {iou_diff:.4f} (threshold 0.01)")

    # -- runtime --------------------------------------------------------------------------
    t = {
        g: {k: np.array([by[g, s][k] for s in seeds]) for k in ("setup_s", "run_s")}
        for g in GEOMETRIES
    }
    tot = {g: t[g]["setup_s"] + t[g]["run_s"] for g in GEOMETRIES}
    ratio = float(np.median(tot["sphere"] / tot["plane"]))
    print(
        "\nruntime per member (median, s): plane setup "
        f"{np.median(t['plane']['setup_s']):.0f} run {np.median(t['plane']['run_s']):.0f}; "
        f"sphere setup {np.median(t['sphere']['setup_s']):.0f} run "
        f"{np.median(t['sphere']['run_s']):.0f}; median paired ratio {ratio:.3f} "
        "(threshold 1.20)"
    )

    summary = {
        "n": args.n,
        "years": list(YEARS),
        "total_rel": rel.tolist(),
        "region_ratio": region_ratio,
        "region_pooled_ratio": pooled_ratio,
        "region_t": t_stat,
        "mismatches": mism,
        "breaks": n_breaks,
        "iou": {g: {str(y): v for y, v in d.items()} for g, d in iou.items()},
        "iou_max_diff": iou_diff,
        "runtime": {g: {k: v.tolist() for k, v in d.items()} for g, d in t.items()},
        "runtime_ratio": ratio,
        "members": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    stamp(f"summary in {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
