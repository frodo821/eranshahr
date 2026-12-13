# %% [markdown]
# # (b) Baseline and drought ensembles, compared member by member
#
# Runs `N` members of the baseline and of the Mesopotamian drought (500-530 CE, rain and
# irrigation x0.7) with the same seeds, so member `s` of both draws the same random
# numbers (common random numbers): the paired difference is the drought's effect with
# the noise held. Ensembles are stored under `<runs>/<scenario>/<ensemble id>/`; running
# this again only runs missing members (more seeds, or after an interruption).
#
# Settings (environment variables): `ERANSHAHR_EXAMPLE_N` members (default 4),
# `ERANSHAHR_EXAMPLE_T0`/`_T1` the period (default 450-600 CE), `ERANSHAHR_WORKERS`
# processes (default 1; from a script, more than one needs the code below under
# `if __name__ == "__main__":`), `ERANSHAHR_RUNS_DIR` (default `<data>/cache/runs`),
# `ERANSHAHR_EXAMPLE_OUT` for figures.

# %%
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))  # the repository root: the `scenarios` package

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm

from eranshahr import viz
from eranshahr.analysis import compare, ensemble_directory, run_ensemble
from eranshahr.core.time import label
from eranshahr.data import DataPaths
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.fields import MeshField
from scenarios.sasanian import Baseline, Drought, Members, region_of_nodes

paths = DataPaths.default()
N = int(os.environ.get("ERANSHAHR_EXAMPLE_N", "4"))
T0 = float(os.environ.get("ERANSHAHR_EXAMPLE_T0", "450"))
T1 = float(os.environ.get("ERANSHAHR_EXAMPLE_T1", "600"))
WORKERS = int(os.environ.get("ERANSHAHR_WORKERS", "1"))
RUNS = Path(os.environ.get("ERANSHAHR_RUNS_DIR") or paths.cache / "runs")
OUT = Path(os.environ.get("ERANSHAHR_EXAMPLE_OUT") or paths.cache / "figures" / "examples")
OUT.mkdir(parents=True, exist_ok=True)
MAP_T = 530.0  # the end of the drought
SNAPSHOTS = (MAP_T, T1)

# %% [markdown]
# ## Run (or resume) the two ensembles

# %%
ensembles = {}
for scenario in (Baseline, Drought):
    factory = Members(scenario, t0=T0, t1=T1, snapshot_times=SNAPSHOTS)
    directory = ensemble_directory(RUNS, factory)
    start = time.perf_counter()
    ensembles[scenario.__name__] = run_ensemble(factory, range(N), directory, workers=WORKERS)
    print(f"{scenario.__name__}: {directory} ({time.perf_counter() - start:.0f} s)")
base, drought = ensembles["Baseline"], ensembles["Drought"]
print("drawn parameters of member 0:", base.run_info(0)["params"])

# %% [markdown]
# ## Population: fan chart (5-95 % of the members) with HYDE's band

# %%
area = Members().area()
fig, ax = plt.subplots(figsize=(8, 4.5))
for ens, colour in ((base, "C0"), (drought, "C3")):
    series = ens.series("production", "population")
    years = np.array([k[0] for k in series.index])
    st = series.stats()
    ax.fill_between(years, st["q05"] / 1e6, st["q95"] / 1e6, color=colour, alpha=0.25)
    ax.plot(years, st["q50"] / 1e6, color=colour, label=f"{ens.description['scenario']} (median)")
hyde_years = years[:: max(1, len(years) // 20)]
band = {
    k: [MeshField.from_layer(area.layers[k], area.mesh, t).integrate() / 1e6 for t in hyde_years]
    for k in ("population_density_lower", "population_density", "population_density_upper")
}
ax.fill_between(
    hyde_years,
    band["population_density_lower"],
    band["population_density_upper"],
    color="0.5",
    alpha=0.15,
    label="HYDE lower-upper",
)
ax.plot(hyde_years, band["population_density"], color="0.4", ls="--", label="HYDE base")
ax.set(xlabel="year", ylabel="population (millions)", title=f"N = {len(base.seeds)} members")
ax.legend(fontsize=8)
fig.savefig(OUT / "b_fan.png", dpi=110)
plt.close(fig)

# %% [markdown]
# ## The paired difference: by year, by region and by polity

# %%
cmp = compare(base, drought)
total = cmp.series("production", "population")
for row in total.rows():
    if row["t"] in (500.0, 515.0, 530.0, T1):
        print(
            f"{label(row['t'])}: median {row['diff_q50']:+,.0f} "
            f"[{row['diff_q05']:+,.0f}, {row['diff_q95']:+,.0f}], P(<0) = {row['p_neg']:.2f}"
        )
regions = region_of_nodes(area)
print(f"\nby region, {label(MAP_T)}:")
for row in cmp.by_region("population", MAP_T, regions):
    if abs(row["diff_q50"]) > 1000:
        print(f"  {row['region']:22s} {row['diff_q50']:+12,.0f}  P(<0) = {row['p_neg']:.2f}")
print(f"\nby polity, {label(MAP_T)}:")
for row in cmp.series("polity", "population", keys=("t", "polity")).rows():
    if row["t"] == MAP_T:
        print(f"  {row['polity']:18s} {row['diff_q50']:+12,.0f}  P(<0) = {row['p_neg']:.2f}")

# %% [markdown]
# ## Maps: the median difference and the probability that it is negative

# %%
field = cmp.field("population", MAP_T)
per_km2 = 1e6 / lumped_mass_vector(area.mesh)
rivers = area.feature_data["rivers"].layer
fig = viz.field_map(
    MeshField(area.mesh, field["q50"] * per_km2),
    title=f"Drought - baseline, median over pairs, {label(MAP_T)}",
    label="persons/km2",
    coast=area.coastline,
    rivers=rivers,
    cmap="RdBu",
    norm=SymLogNorm(linthresh=0.1, vmin=-30, vmax=30),
)
fig.savefig(OUT / "b_diff_median.png", dpi=110)
plt.close(fig)
fig = viz.field_map(
    MeshField(area.mesh, field["p_neg"]),
    title=f"P(drought < baseline), {label(MAP_T)}",
    label="share of pairs",
    coast=area.coastline,
    rivers=rivers,
    cmap="Purples",
    vmin=0.0,
    vmax=1.0,
)
fig.savefig(OUT / "b_diff_probability.png", dpi=110)
plt.close(fig)
