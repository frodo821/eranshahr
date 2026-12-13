# %% [markdown]
# # (c) Why did the famines happen?
#
# Every event in a run's log carries its causes: the values that triggered it and the
# provenance of their inputs (data, scenario assumptions, model). Here: the famines of
# the Sawad during the drought of notebook (b) -- one explained, then counted across the
# ensemble: how often is a famine attributed to the drought override, and how many more
# famines are there than in the baseline, pair by pair?
#
# Uses the ensembles of `notebook_b_ensembles.py` (same settings; runs them if missing).

# %%
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))  # the repository root: the `scenarios` package

import numpy as np

from eranshahr.analysis import attribution, ensemble_directory, run_ensemble
from eranshahr.data import DataPaths
from scenarios.sasanian import SAWAD, Baseline, Drought, Members, region_of_nodes

paths = DataPaths.default()
N = int(os.environ.get("ERANSHAHR_EXAMPLE_N", "4"))
T0 = float(os.environ.get("ERANSHAHR_EXAMPLE_T0", "450"))
T1 = float(os.environ.get("ERANSHAHR_EXAMPLE_T1", "600"))
WORKERS = int(os.environ.get("ERANSHAHR_WORKERS", "1"))
RUNS = Path(os.environ.get("ERANSHAHR_RUNS_DIR") or paths.cache / "runs")
SNAPSHOTS = (530.0, T1)

ensembles = {}
for scenario in (Baseline, Drought):
    factory = Members(scenario, t0=T0, t1=T1, snapshot_times=SNAPSHOTS)
    ensembles[scenario.__name__] = run_ensemble(
        factory, range(N), ensemble_directory(RUNS, factory), workers=WORKERS
    )
base, drought = ensembles["Baseline"], ensembles["Drought"]
sawad = np.flatnonzero(region_of_nodes(Members().area()) == SAWAD)

# %% [markdown]
# ## One run: query the log, explain the worst famine
#
# `query` filters by kind, time (`t0 <= t < t1`), region (the event's region id),
# nodes (any shared node; here the Sawad) and `because` (an assumption in the chain).

# %%
log = drought.events(drought.seeds[0])
famines = log.query(kind="famine", t0=500.0, t1=531.0, nodes=sawad)
print(f"{len(famines)} famines touching the Sawad in 500-530 (member {drought.seeds[0]})")
if famines:
    worst = max(famines, key=lambda e: e.magnitude)
    print(log.why(worst, depth=1))
    chain = log.explain(worst)
    print("\nassumptions behind it:", [s.name for s in chain.assumptions()])
    for cause in chain.causes:
        if cause.mentions("mesopotamian_drought"):
            print(f"  via {cause.name} = {cause.value:.3g} {cause.unit}")

# %% [markdown]
# ## The ensemble: attribution and excess famines

# %%
att, ref = (
    attribution(ens, "mesopotamian_drought", kind="famine", t0=500.0, t1=531.0, nodes=sawad)
    for ens in (drought, base)
)
print(
    f"drought: {att.events} famines in {len(att.members)} members, "
    f"{att.share:.0%} attributed to the drought (its override in the causal chain); "
    f"members with one: {att.member_share:.0%}"
)
print(f"baseline: {ref.events} famines (none can cite the drought: {ref.attributed})")
excess = [d.events - b.events for d, b in zip(att.members, ref.members, strict=True)]
print("excess famines per member (drought - baseline, same seed):", excess)
print(
    f"median excess {np.median(excess):+.1f}; P(excess > 0) = {np.mean(np.array(excess) > 0):.2f}"
)
