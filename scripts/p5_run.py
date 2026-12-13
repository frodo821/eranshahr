"""P5 demo: ensembles of the Sasanian baseline and of the Mesopotamian drought, compared
member by member (common random numbers), and why the Sawad's famines happened.

Both scenarios draw HYDE's population uncertainty per member (``PopulationEnvelope``:
``hyde_q ~ U(0, 1)`` between HYDE's lower and upper estimates) besides the systems'
random streams; the drought (``EnvelopeDrought``) adds rain and irrigation x0.7 in
Mesopotamia, 500-530 CE. Member ``s`` of both ensembles draws the same ``hyde_q`` and
the same random numbers. Run from the repository root (the study area and HYDE must be
in the cache)::

    uv run python scripts/p5_run.py                    # N = 16, 6 worker processes
    uv run python scripts/p5_run.py --n 4 --workers 2  # a smaller ensemble
    uv run python scripts/p5_run.py --analyse-only     # stored members: re-aggregate, analyse

Ensembles go to ``<data>/cache/runs/<scenario>/<ensemble id>/`` (resumed if present),
figures to ``<data>/cache/figures/p5_*.png``; the summary is printed.
"""

from __future__ import annotations

import argparse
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
from matplotlib.colors import SymLogNorm  # noqa: E402

from eranshahr import viz  # noqa: E402
from eranshahr.analysis import (  # noqa: E402
    Comparison,
    Ensemble,
    attribution,
    compare,
    ensemble_directory,
    run_ensemble,
)
from eranshahr.core.time import label  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.mesh.assembly import lumped_mass_vector  # noqa: E402
from eranshahr.mesh.fields import MeshField  # noqa: E402
from scenarios.sasanian import (  # noqa: E402
    PERIOD,
    SAWAD,
    EnvelopeDrought,
    Members,
    PopulationEnvelope,
    region_of_nodes,
)

SNAPSHOTS = (300.0, 500.0, 530.0, 600.0, 700.0)
MAP_T = 530.0
TABLE_T = (530.0, 600.0)
DROUGHT = "mesopotamian_drought"


def run(
    scenario: type, n: int, workers: int, runs: Path, t0: float, t1: float, reuse: bool = False
) -> Ensemble:
    snaps = tuple(t for t in SNAPSHOTS if t0 <= t <= t1)
    factory = Members(scenario, t0=t0, t1=t1, snapshot_times=snaps)
    directory = ensemble_directory(runs, factory)
    start = time.perf_counter()
    if reuse:
        ens = Ensemble.open(directory)
        ens.aggregate()
        print(f"{scenario.__name__}: {len(ens.seeds)} stored members in {directory}, re-aggregated")
        print(f"  {time.perf_counter() - start:.0f} s")
        return ens

    def progress(seed: int, seconds: float) -> None:
        print(f"  {scenario.__name__} seed {seed}: {seconds:.0f} s", flush=True)

    ens = run_ensemble(factory, range(n), directory, workers=workers, progress=progress)
    print(f"{scenario.__name__}: {len(ens.seeds)} members in {directory}")
    print(f"  wall {time.perf_counter() - start:.0f} s with {workers} workers")
    return ens


def fan_chart(base: Ensemble, other: Ensemble, area: Any, out: Path) -> dict[str, Any]:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    summary: dict[str, Any] = {}
    for ens, colour, name in ((base, "C0", "baseline"), (other, "C3", "drought")):
        series = ens.series("production", "population")
        years = np.array([k[0] for k in series.index])
        st = series.stats()
        ax.fill_between(years, st["q05"] / 1e6, st["q95"] / 1e6, color=colour, alpha=0.25)
        ax.plot(years, st["q50"] / 1e6, color=colour, lw=1.2, label=f"{name}: median, 5-95 %")
        summary[name] = (years, st)
    hyde_years = np.arange(years[0], years[-1] + 1, 10.0)
    band = {
        k: np.array(
            [MeshField.from_layer(area.layers[k], area.mesh, t).integrate() for t in hyde_years]
        )
        / 1e6
        for k in ("population_density_lower", "population_density", "population_density_upper")
    }
    ax.fill_between(
        hyde_years,
        band["population_density_lower"],
        band["population_density_upper"],
        color="0.5",
        alpha=0.15,
        label="HYDE 3.5 lower-upper",
    )
    ax.plot(hyde_years, band["population_density"], color="0.35", ls="--", lw=1, label="HYDE base")
    ax.axvspan(500, 530, color="C1", alpha=0.12, label="drought 500-530")
    ax.set(
        xlabel="year (CE)",
        ylabel="population (millions)",
        title=f"Study-area population, {len(base.seeds)} members per scenario",
    )
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "p5_fan_population.png", dpi=120)
    plt.close(fig)
    summary["hyde"] = (hyde_years, band)
    return summary


def difference_maps(cmp: Comparison, area: Any, out: Path) -> dict[str, np.ndarray]:
    field = cmp.field("population", MAP_T)
    per_km2 = 1e6 / lumped_mass_vector(area.mesh)
    rivers = area.feature_data["rivers"].layer
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    viz.plot_field(
        MeshField(area.mesh, field["q50"] * per_km2),
        axes[0],
        cmap="RdBu",
        norm=SymLogNorm(linthresh=0.1, vmin=-30, vmax=30),
        colorbar="persons/km2",
    )
    viz.plot_field(
        MeshField(area.mesh, field["p_neg"]),
        axes[1],
        cmap="Purples",
        vmin=0.0,
        vmax=1.0,
        colorbar="share of pairs",
    )
    for ax, title in zip(
        axes,
        (
            f"Drought - baseline, median of the paired differences, {label(MAP_T)}",
            f"P(drought < baseline), {label(MAP_T)}",
        ),
        strict=True,
    ):
        viz.plot_lines(area.coastline, ax)
        viz.plot_rivers(rivers, ax)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "p5_difference_map.png", dpi=120)
    plt.close(fig)
    return field


def row_text(name: str, r: dict[str, Any]) -> str:
    """A table row: the baseline's median and the paired difference's statistics."""
    return (
        f"  {name:22s} base {r['base_q50']:>12,.0f}  diff {r['diff_q50']:>+10,.0f}"
        f" [{r['diff_q05']:+,.0f}, {r['diff_q95']:+,.0f}]  P(<0) {r['p_neg']:.2f}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--n", type=int, default=16, help="members per scenario")
    ap.add_argument("--workers", type=int, default=6, help="worker processes")
    ap.add_argument("--t0", type=float, default=PERIOD[0])
    ap.add_argument("--t1", type=float, default=PERIOD[1])
    ap.add_argument(
        "--analyse-only",
        action="store_true",
        help="use the stored ensembles as they are (no runs, no resume check): re-aggregate"
        " and analyse",
    )
    args = ap.parse_args(argv)
    paths = DataPaths.default()
    runs = paths.cache / "runs"
    out = paths.cache / "figures"
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    reuse = args.analyse_only
    base = run(PopulationEnvelope, args.n, args.workers, runs, args.t0, args.t1, reuse)
    drought = run(EnvelopeDrought, args.n, args.workers, runs, args.t0, args.t1, reuse)
    print(f"ensembles: {time.perf_counter() - start:.0f} s wall")
    per_member = [
        sum(ens.run_info(s)["timings_s"].values()) for ens in (base, drought) for s in ens.seeds
    ]
    print(
        f"per member (systems + environment, in a worker): median {np.median(per_member):.0f} s,"
        f" range {min(per_member):.0f}-{max(per_member):.0f} s"
    )
    print("hyde_q drawn:", [round(base.run_info(s)["params"]["hyde_q"], 3) for s in base.seeds])

    area = Members().area()
    analysis_start = time.perf_counter()
    fan = fan_chart(base, drought, area, out)
    cmp = compare(base, drought)
    total = cmp.series("production", "population")
    print("\nTotal population, drought - baseline (paired, millions):")
    for row in total.rows():
        if row["t"] in (*TABLE_T, 515.0, 650.0, 700.0):
            print(
                f"  {label(row['t'])}: median {row['diff_q50'] / 1e6:+.3f} "
                f"[5-95 %: {row['diff_q05'] / 1e6:+.3f}, {row['diff_q95'] / 1e6:+.3f}], "
                f"P(<0) = {row['p_neg']:.2f}"
            )
    years, st = fan["baseline"]
    hy, band = fan["hyde"]
    for t in (300.0, 500.0, 700.0):
        if t not in years or t not in hy:
            continue
        i = int(np.searchsorted(years, t))
        j = int(np.searchsorted(hy, t))
        print(
            f"  baseline {label(t)}: {st['q05'][i] / 1e6:.2f}-{st['q95'][i] / 1e6:.2f} M "
            f"(median {st['q50'][i] / 1e6:.2f}); HYDE {band['population_density_lower'][j]:.2f}-"
            f"{band['population_density_upper'][j]:.2f} M"
        )
    regions = region_of_nodes(area)
    for t in (t for t in TABLE_T if args.t0 <= t <= args.t1):
        print(f"\nBy region, {label(t)} (paired difference, persons):")
        for r in cmp.by_region("population", t, regions):
            print(row_text(r["region"], r))
        print(f"By polity, {label(t)}:")
        for r in cmp.series("polity", "population", keys=("t", "polity")).rows():
            if r["t"] == t:
                print(row_text(r["polity"], r))
    field = difference_maps(cmp, area, out)
    print(
        f"\nnodes with P(drought < baseline) >= 0.95 at {label(MAP_T)}: "
        f"{int(np.sum(field['p_neg'] >= 0.95))} of {len(field['p_neg'])}"
    )

    sawad = np.flatnonzero(regions == SAWAD)
    window = (500.0, 531.0)
    att, ref = (
        attribution(ens, DROUGHT, kind="famine", t0=window[0], t1=window[1], nodes=sawad)
        for ens in (drought, base)
    )
    print(f"\nFamines touching the Sawad, 500-530 CE ({len(att.members)} members):")
    print(
        f"  drought: {att.events} ({att.share:.0%} with the drought in their causal chain, "
        f"in {att.member_share:.0%} of members); baseline: {ref.events}"
    )
    excess = np.array([d.events - b.events for d, b in zip(att.members, ref.members, strict=True)])
    deaths = np.array(
        [d.magnitude - b.magnitude for d, b in zip(att.members, ref.members, strict=True)]
    )
    print(
        f"  excess famines per member: median {np.median(excess):+.1f} "
        f"[{np.quantile(excess, 0.05):+.1f}, {np.quantile(excess, 0.95):+.1f}], "
        f"P(> 0) = {np.mean(excess > 0):.2f}"
    )
    print(
        f"  excess famine deaths per member: median {np.median(deaths):+,.0f} "
        f"[{np.quantile(deaths, 0.05):+,.0f}, {np.quantile(deaths, 0.95):+,.0f}]"
    )
    log = drought.events(drought.seeds[0])
    famines = log.query(kind="famine", t0=window[0], t1=window[1], nodes=sawad)
    if famines:
        worst = max(famines, key=lambda e: e.magnitude)
        print(f"\nThe largest of member {drought.seeds[0]}, why (one level):")
        print("  " + log.why(worst, depth=0).replace("\n", "\n  "))
    print(f"\nanalysis and figures: {time.perf_counter() - analysis_start:.0f} s")
    print(f"figures: {out}/p5_fan_population.png, {out}/p5_difference_map.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
