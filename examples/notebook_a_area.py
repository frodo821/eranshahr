# %% [markdown]
# # (a) The Sasanian study area and its layers
#
# Builds (from the cache) the study area of `scenarios/sasanian.py` -- mesh, layers with
# their provenance, features -- and draws a few layers. Run as a notebook (VS Code,
# PyCharm, Jupyter with jupytext: every `# %%` is a cell) or as a script from the
# repository root: `uv run python examples/notebook_a_area.py`. Figures go to
# `$ERANSHAHR_EXAMPLE_OUT` (default `<data>/cache/figures/examples`).

# %%
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))  # the repository root: the `scenarios` package

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from eranshahr import viz
from eranshahr.core.time import label
from eranshahr.data import DataPaths
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.fields import MeshField
from scenarios.sasanian import SAWAD, build, region_of_nodes

paths = DataPaths.default()
OUT = Path(os.environ.get("ERANSHAHR_EXAMPLE_OUT") or paths.cache / "figures" / "examples")
OUT.mkdir(parents=True, exist_ok=True)
YEAR = 500.0

# %% [markdown]
# ## The area: mesh, layers and where they come from

# %%
area = build(paths)
mesh = area.mesh
print(f"{mesh.n_nodes} nodes, median edge {mesh.median_edge_length / 1e3:.1f} km")
for name in sorted(area.layers):
    sample = area.layers[name].sample(YEAR, mesh.nodes[:1])
    print(f"  {name:28s} {sample.provenances[0]}"[:160])
print("features:", sorted(area.features))

# %% [markdown]
# ## Maps: elevation, precipitation and HYDE's population in 500 CE


# %%
def show(layer: str, title: str, unit: str, scale: float = 1.0, **kw: object) -> None:
    field = MeshField.from_layer(area.layers[layer], mesh, YEAR)
    field = field.with_values(field.values * scale)
    fig = viz.field_map(
        field,
        title=title,
        label=unit,
        coast=area.coastline,
        rivers=area.feature_data["rivers"].layer,
        **kw,  # type: ignore[arg-type]
    )
    fig.savefig(OUT / f"a_{layer}.png", dpi=110)
    plt.close(fig)


show("elevation", "Elevation", "m", cmap="terrain")
show("precipitation", f"Precipitation, {label(YEAR)}", "mm/yr", cmap="Blues")
show(
    "population_density",
    f"HYDE population density, {label(YEAR)}",
    "persons/km2",
    scale=1e6,
    cmap="magma_r",
    norm=LogNorm(vmin=0.1, vmax=200),
)

# %% [markdown]
# ## Diagnostic regions (used to summarise runs by region)

# %%
regions = region_of_nodes(area)
# persons per node: density (persons per m2) times the node's area (lumped mass, m2)
density = MeshField.from_layer(area.layers["population_density"], mesh, YEAR).values
people = density * lumped_mass_vector(mesh)
for name in sorted(set(regions.tolist())):
    sel = regions == name
    print(f"  {name:22s} {int(sel.sum()):6d} nodes {people[sel].sum() / 1e6:6.2f} M people")
print("Sawad nodes:", int((regions == SAWAD).sum()))
