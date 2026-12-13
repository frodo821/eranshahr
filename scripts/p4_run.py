"""P4 run: the Sasanian baseline 200-700 CE, a Mesopotamian drought, and their difference.

Run from the repository root (the study area and HYDE must be in the cache; Pleiades is
downloaded with ``--download`` if absent)::

    uv run python scripts/p4_run.py                 # baseline + drought
    uv run python scripts/p4_run.py --sweep 4       # plus a 4-seed sweep of the baseline

Prints the total population per century against HYDE (base, lower, upper), taxes and
military strength per polity, the busiest trade routes, the largest famine and why, and
the drought's effect; writes run outputs (Parquet tables, events, snapshots, run.json)
to ``<data>/cache/runs/p4/<scenario>/`` and figures to ``<data>/cache/figures/``.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # make the repository's `scenarios` package importable
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm, SymLogNorm  # noqa: E402

from eranshahr import viz  # noqa: E402
from eranshahr.analysis import seed_sweep, series_difference, snapshot_difference  # noqa: E402
from eranshahr.core.time import label  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.study_area import POPULATION_LOWER, POPULATION_UPPER  # noqa: E402
from eranshahr.engine.simulation import Simulation  # noqa: E402
from eranshahr.layers.names import POPULATION_DENSITY  # noqa: E402
from eranshahr.mesh.fields import MeshField  # noqa: E402
from scenarios.sasanian import MESOPOTAMIA, Baseline, Drought, build, places, simulate  # noqa: E402

CENTURIES = (200.0, 300.0, 400.0, 500.0, 600.0, 700.0)
MAP_YEARS = (300.0, 500.0, 700.0)
DIFF_YEARS = (530.0, 600.0)
KM = 1e-3
"""Map axes are in km (``eranshahr.viz``)."""


def hyde_totals(area: Any) -> dict[str, list[float]]:
    """Total population (persons) of HYDE base/lower/upper at :data:`CENTURIES`."""
    out: dict[str, list[float]] = {}
    for key, name in (
        ("base", POPULATION_DENSITY.name),
        ("lower", POPULATION_LOWER),
        ("upper", POPULATION_UPPER),
    ):
        layer = area.layers[name]
        out[key] = [MeshField.from_layer(layer, area.mesh, t).integrate() for t in CENTURIES]
    return out


def totals(sim: Simulation) -> tuple[list[float], list[float]]:
    """(years, total population) per year from the production table (start of year)."""
    rows = sim.recorder.rows("production")
    return [float(r["t"]) for r in rows], [float(r["population"]) for r in rows]


def at_year(sim: Simulation, t: float) -> float:
    for r in sim.recorder.rows("production"):
        if abs(float(r["t"]) - t) < 1e-9:
            return float(r["population"])
    return float(np.sum(sim.state["population"].value))


def density_field(sim: Simulation, values: np.ndarray) -> MeshField:
    return MeshField(sim.world.mesh, values / sim.world.mass * 1e6)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--download", action="store_true", help="fetch Pleiades if absent")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sweep", type=int, default=0, help="seeds in a baseline sweep")
    parser.add_argument("--t1", type=float, default=700.0)
    args = parser.parse_args(argv)
    paths = DataPaths.under(args.data_dir) if args.data_dir else DataPaths.default()
    figs = paths.cache_dir("figures")
    figs.mkdir(parents=True, exist_ok=True)
    runs = paths.cache_dir("runs", "p4")
    start = time.perf_counter()

    def stamp(text: str) -> None:
        print(f"[{time.perf_counter() - start:7.1f} s] {text}", flush=True)

    area = build(paths)
    gazetteer = places(paths, download=args.download)
    stamp(f"study area: {area.mesh.n_nodes} nodes; Pleiades: {gazetteer is not None}")
    snaps = sorted({*CENTURIES, *MAP_YEARS, *DIFF_YEARS})

    sims: dict[str, Simulation] = {}
    timing: dict[str, float] = {}
    for name, cls in (("baseline", Baseline), ("drought", Drought)):
        t = time.perf_counter()
        sim = simulate(
            area, cls, seed=args.seed, t1=args.t1, places=gazetteer, snapshot_times=snaps
        )
        sim.run()
        timing[name] = time.perf_counter() - t
        sim.write(runs / name)
        sims[name] = sim
        stamp(f"{name}: {timing[name]:.1f} s ({sim.timings_text()})")
    base, drought = sims["baseline"], sims["drought"]

    # -- population against HYDE -------------------------------------------------------
    hyde = hyde_totals(area)
    print("\ntotal population (millions), model vs HYDE 3.5:")
    print(f"  {'year':>6} {'model':>7} {'drought':>8} {'HYDE':>6} {'lower':>6} {'upper':>6}")
    for k, t in enumerate(CENTURIES):
        if t > args.t1:
            break
        print(
            f"  {label(t):>6} {at_year(base, t) / 1e6:7.2f} {at_year(drought, t) / 1e6:8.2f}"
            f" {hyde['base'][k] / 1e6:6.2f} {hyde['lower'][k] / 1e6:6.2f}"
            f" {hyde['upper'][k] / 1e6:6.2f}"
        )

    # -- polities ----------------------------------------------------------------------
    print("\npolities (tax: t grain/yr; soldiers; at the start of each century):")
    for r in base.recorder.rows("polity"):
        if float(r["t"]) in CENTURIES:
            print(
                f"  {label(float(r['t'])):>6} {r['polity']:<18}"
                f" pop {r['population'] / 1e6:5.2f} M"
                f"  tax {r['tax'] / 1e3:9.0f} t (trade {r['tax_trade'] / 1e3:6.0f} t)"
                f"  soldiers {r['soldiers']:8.0f}  strength {r['military_strength']:8.0f}"
            )

    # -- trade -------------------------------------------------------------------------
    pairs: dict[tuple[str, str], float] = collections.defaultdict(float)
    n_steps = len({float(r["t"]) for r in base.recorder.rows("trade")}) or 1
    for r in base.recorder.rows("trade"):
        o, d = sorted((str(r["origin"]), str(r["destination"])))
        pairs[(o, d)] += float(r["flow"]) / n_steps
    print("\ntop trade routes (mean flow both ways, t grain-eq/yr):")
    for (a, b), f in sorted(pairs.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {a.split(':')[1]:<18} - {b.split(':')[1]:<18} {f / 1e3:9.1f}")
    usage: dict[int, float] = collections.defaultdict(float)
    labels: dict[int, str] = {}
    for r in base.recorder.rows("routes"):
        usage[int(r["arc"])] += float(r["flow"]) / n_steps
        labels[int(r["arc"])] = str(r["label"])
    by_label: dict[str, float] = collections.defaultdict(float)
    graph = base.graph()
    for arc, f in usage.items():
        tail, head = graph.arcs[arc]
        length = float(np.hypot(*(graph.coords[head] - graph.coords[tail])))
        by_label[labels[arc].split(".")[0]] += f * length / 1e3
    print("route usage by kind of arc (t km/yr):")
    for lab, f in sorted(by_label.items(), key=lambda kv: -kv[1]):
        print(f"  {lab:<10} {f / 1e3:12.0f}")

    # -- famine and why ----------------------------------------------------------------
    famines = base.log.query(kind="famine")
    if famines:
        worst = max(famines, key=lambda e: e.magnitude or 0.0)
        print("\nthe worst famine of the baseline, and why:")
        print("  " + base.log.why(worst).replace("\n", "\n  "))
    hits = drought.log.because_of("mesopotamian_drought")
    print(f"\ndrought run: {len(hits)} events cite the drought override")
    if hits:
        worst = max(hits, key=lambda e: e.magnitude or 0.0)
        print("  " + drought.log.why(worst).replace("\n", "\n  "))

    # -- drought difference -------------------------------------------------------------
    diff = series_difference(base, drought, "demography", ("t", "region"), "population")
    print("\ndrought minus baseline, population by polity (thousands):")
    for r in diff.rows:
        t = float(r["t"])  # type: ignore[arg-type]
        if t in (510.0, 520.0, 530.0, 550.0, 600.0, 700.0):
            change = float(r["diff"])  # type: ignore[arg-type]
            print(f"  {label(t):>6} {r['region']!s:<18} {change / 1e3:9.1f}")

    # -- figures -----------------------------------------------------------------------
    written: list[Path] = []
    coast = area.coastline
    rivers = area.feature_data["rivers"].layer

    def save(fig: Any, name: str) -> None:
        path = figs / f"{name}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)

    for t in MAP_YEARS:
        if ("population", t) not in base.snapshots:
            continue
        pop = base.snapshots[("population", t)]
        save(
            viz.field_map(
                density_field(base, pop + 1e-9),
                title=f"Model population density, {label(t)} ({pop.sum() / 1e6:.2f} M)",
                label="persons/km2",
                coast=coast,
                rivers=rivers,
                cmap="magma_r",
                norm=LogNorm(vmin=0.1, vmax=200),
            ),
            f"p4_population_{int(t)}",
        )
    for t in DIFF_YEARS:
        if ("population", t) not in base.snapshots:
            continue
        delta = snapshot_difference(base, drought, "population", t)
        field = density_field(base, delta)
        ax = viz.plot_field(
            field, cmap="RdBu", norm=SymLogNorm(0.1, vmin=-20, vmax=20), colorbar="persons/km2"
        )
        viz.plot_lines(coast, ax)
        lon0, lat0, lon1, lat1 = MESOPOTAMIA
        box = area.config.projection.forward(
            [(lon0, lat0), (lon1, lat0), (lon1, lat1), (lon0, lat1), (lon0, lat0)]
        )
        ax.plot(box[:, 0] * KM, box[:, 1] * KM, "k--", lw=0.8)
        ax.set_title(
            f"Drought (x0.7 in Mesopotamia, 500-530) minus baseline, {label(t)}: "
            f"{delta.sum() / 1e3:+.0f} k"
        )
        save(ax.figure, f"p4_drought_diff_{int(t)}")

    # trade routes
    land = area.layers["land_fraction"].sample(0.0, area.mesh.nodes).values
    ax = viz.plot_field(
        MeshField(area.mesh, np.clip(land, 0.0, 1.0)),
        cmap="Greys",
        vmin=-0.2,
        vmax=4.0,
    )
    viz.plot_lines(coast, ax, color="0.5")
    # flows span four orders of magnitude (Mesopotamian rivers vs. plateau caravan
    # tracks): log-scaled widths down to 1e-4 of the busiest arc, so the small
    # plateau and Khorasan cities' routes show too
    top = max(usage.values()) if usage else 1.0
    floor = 1e-4 * top
    for arc, f in sorted(usage.items(), key=lambda kv: kv[1]):
        if f < floor:
            continue
        tail, head = graph.arcs[arc]
        xy = graph.coords[[tail, head]] * KM
        w = np.log10(f / floor) / np.log10(top / floor)
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            color="C3",
            lw=0.2 + 3.5 * w,
            alpha=0.4 + 0.6 * w,
            solid_capstyle="round",
        )
    cities = base.world.features["cities"]
    for fid in cities.ids:
        g = cities.geometry(fid).centroid
        pop = cities.properties(fid)["population"]
        ms = 2 + 2 * np.log10(pop / 5e3)
        ax.plot(g.x * KM, g.y * KM, "o", ms=ms, color="k", mfc="gold", mew=0.5, zorder=5)
    ax.set_title("Trade routes, baseline 200-700 CE (line width: log mean flow)")
    save(ax.figure, "p4_trade_routes")

    # trajectory (+ sweep)
    fig, ax = plt.subplots(figsize=(7, 4))
    ts = [t for t in CENTURIES if t <= args.t1]
    ax.fill_between(
        ts,
        [v / 1e6 for v in hyde["lower"][: len(ts)]],
        [v / 1e6 for v in hyde["upper"][: len(ts)]],
        color="0.85",
        label="HYDE 3.5 lower-upper",
    )
    ax.plot(ts, [v / 1e6 for v in hyde["base"][: len(ts)]], "k--", label="HYDE 3.5 base")
    yrs, tot = totals(base)
    ax.plot(yrs, [v / 1e6 for v in tot], "C0", label=f"model baseline (seed {args.seed})")
    yrs_d, tot_d = totals(drought)
    ax.plot(yrs_d, [v / 1e6 for v in tot_d], "C3", lw=0.8, label="model drought")
    if args.sweep > 0:
        t = time.perf_counter()
        sweep = seed_sweep(
            lambda seed: simulate(area, Baseline, seed=seed, t1=args.t1, places=gazetteer),
            range(100, 100 + args.sweep),
            lambda sim: (totals(sim)[0], {"population": totals(sim)[1]}),
        )
        stamp(f"sweep of {args.sweep} seeds: {time.perf_counter() - t:.1f} s")
        lo, _, hi = sweep.quantiles("population", (0.05, 0.5, 0.95))
        ax.fill_between(
            sweep.times,
            lo / 1e6,
            hi / 1e6,
            color="C0",
            alpha=0.25,
            label=f"baseline, {args.sweep} seeds, 5-95%",
        )
        print(f"\nseed sweep ({args.sweep} seeds), total population (millions) 5/50/95%:")
        for row in sweep.rows("population"):
            if row["t"] in CENTURIES:
                print(
                    f"  {label(row['t']):>6} {row['q05'] / 1e6:6.2f} {row['q50'] / 1e6:6.2f}"
                    f" {row['q95'] / 1e6:6.2f}"
                )
    ax.set_xlabel("year CE")
    ax.set_ylabel("population (millions)")
    ax.set_ylim(0, None)
    ax.legend(fontsize=8)
    ax.set_title("Total population of the study area")
    fig.tight_layout()
    save(fig, "p4_population_trajectory")

    print("\ntimings (s):")
    for name, sim in sims.items():
        print(f"  {name}: {timing[name]:.1f} total; " + sim.timings_text())
    print("\nfigures:")
    for path in written:
        print(f"  {path}")
    print(f"runs: {runs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
