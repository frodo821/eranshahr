# %% [markdown]
# # (d) Your own counterfactual: an early Nahrawan canal
#
# A scenario is a subclass: here the baseline plus a canal along the left bank of the
# Tigris (the line of the Nahrawan, dug in full under Khosrow I in the 6th century) as if
# it had existed from the start of the run. It
#
# - adds a canal network (the `canal` feature kind and `CanalEffect` of
#   `examples/canals.py`, P2c): cheap boat transport for trade, exchange and migration;
# - irrigates the cropland along it: an override of `irrigated_fraction`, raised to at
#   least 0.8 of the cropland within 15 km of the canal (assumption `nahrawan`).
#
# The ensemble uses the same seeds as the baseline of notebook (b) and is compared pair
# by pair. Same settings as (b); a scenario defined in a notebook runs in this process
# (`workers=1`; for worker processes put it in a module).

# %%
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd()))  # the repository root: `scenarios`, `examples`

import numpy as np
import shapely

from eranshahr.analysis import compare, ensemble_directory, run_ensemble
from eranshahr.core.time import label
from eranshahr.data import DataPaths
from eranshahr.features.base import PolygonRegion, region_mask
from eranshahr.features.ids import feature_id
from eranshahr.features.network import NetworkEdge
from eranshahr.features.spline import Polyline
from eranshahr.layers import LayerSet, Override
from eranshahr.layers.names import CROPLAND_FRACTION, IRRIGATED_FRACTION
from eranshahr.scenario import Params
from eranshahr.space.projection import sasanian_laea
from examples.canals import CanalEffect, CanalLayer
from scenarios.sasanian import SAWAD, Baseline, Members, region_of_nodes

paths = DataPaths.default()
N = int(os.environ.get("ERANSHAHR_EXAMPLE_N", "4"))
T0 = float(os.environ.get("ERANSHAHR_EXAMPLE_T0", "450"))
T1 = float(os.environ.get("ERANSHAHR_EXAMPLE_T1", "600"))
WORKERS = int(os.environ.get("ERANSHAHR_WORKERS", "1"))
RUNS = Path(os.environ.get("ERANSHAHR_RUNS_DIR") or paths.cache / "runs")
SNAPSHOTS = (530.0, T1)

# %% [markdown]
# ## The scenario

# %%
NAHRAWAN = ((43.87, 34.20), (44.10, 33.90), (44.50, 33.45), (44.95, 33.05), (45.45, 32.75))
"""(lon, lat) along the canal: off the Tigris below Samarra, south-east to near Kut."""
REACH = 15_000.0
"""Metres either side of the canal that it irrigates."""


def canal(projection: Any) -> CanalLayer:
    xy = projection.forward(NAHRAWAN)
    ends = {feature_id("canal", "head"): xy[0], feature_id("canal", "tail"): xy[-1]}
    edge = NetworkEdge(Polyline(xy), feature_id("canal", "head"), feature_id("canal", "tail"))
    eid = feature_id("canal", "nahrawan")
    return CanalLayer(ends, {eid: edge}, tol=100.0, properties={eid: {"cost_factor": 0.2}})


class EarlyNahrawan(Baseline):
    """The baseline with the Nahrawan canal from the start of the run."""

    def features(self, base: Any, p: Params) -> Any:
        out = dict(super().features(base, p))
        if self.area is not None:
            out["canals"] = canal(self.projection)
        return out

    def effects(self, p: Params) -> Any:
        # irrigation_reach 0: this model's irrigation is the override below, not the
        # example effect's crop-yield strips
        return (*super().effects(p), CanalEffect(irrigation_reach=0.0))

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        layers = super().layers(base, p)
        cropland = layers[CROPLAND_FRACTION.name]
        line = shapely.LineString(self.projection.forward(NAHRAWAN))
        strip = PolygonRegion(shapely.buffer(line, REACH))

        def irrigate(t: float, points: Any, values: Any) -> Any:
            return np.maximum(values, 0.8 * cropland.values(t, points))

        override = Override(
            "nahrawan",
            irrigate,
            where=region_mask(strip),
            detail=f"irrigated >= 0.8 of cropland within {REACH / 1e3:g} km of the canal",
        )
        return layers.override(IRRIGATED_FRACTION.name, override)


print("fingerprint:", EarlyNahrawan.fingerprint())
print(
    "canal length (km):",
    round(canal(sasanian_laea()).network.geometry(feature_id("canal", "nahrawan")).length / 1e3),
)

# %% [markdown]
# ## Run it with the baseline's seeds and compare

# %%
ensembles = {}
for scenario in (Baseline, EarlyNahrawan):
    factory = Members(scenario, t0=T0, t1=T1, snapshot_times=SNAPSHOTS)
    workers = WORKERS if scenario is Baseline else 1
    ensembles[scenario.__name__] = run_ensemble(
        factory, range(N), ensemble_directory(RUNS, factory), workers=workers
    )
cmp = compare(ensembles["Baseline"], ensembles["EarlyNahrawan"])
regions = region_of_nodes(Members().area())
for t in SNAPSHOTS:
    rows = {r["region"]: r for r in cmp.by_region("population", t, regions)}
    sawad = rows[SAWAD]
    print(
        f"{label(t)}: Sawad {sawad['base_q50']:,.0f} -> {sawad['other_q50']:,.0f} "
        f"(median paired difference {sawad['diff_q50']:+,.0f}, P(>0) = {sawad['p_pos']:.2f})"
    )
total = cmp.series("production", "population")
last = total.rows()[-1]
print(f"total at {label(last['t'])}: {last['diff_q50']:+,.0f} (P(>0) = {last['p_pos']:.2f})")
