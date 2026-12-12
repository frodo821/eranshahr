"""P3 overview: build the Sasanian study area and draw its historical layers.

Run from the repository root::

    uv run python scripts/p3_overview.py            # raw data must be in ./data/raw
    uv run python scripts/p3_overview.py --download # fetch what can be scripted first

Writes PNG maps (elevation; precipitation, temperature and population density in
300 CE; rivers with their widths) to ``<data>/cache/figures/`` and prints values at
Ctesiphon and Persepolis in 300 CE with their provenance, the licences involved, and
the build notes. HYDE must be downloaded by hand (the error says how); with
``--missing skip`` the maps that need missing data are skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # make the repository's `scenarios` package importable
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.figure import Figure, SubFigure  # noqa: E402

from eranshahr import viz  # noqa: E402
from eranshahr.core.time import label  # noqa: E402
from eranshahr.data import DataPaths, RestrictedDataWarning, check_export  # noqa: E402
from eranshahr.layers.names import (  # noqa: E402
    ELEVATION,
    LAND_FRACTION,
    POPULATION_DENSITY,
    PRECIPITATION,
    TEMPERATURE,
)
from eranshahr.mesh.fields import MeshField  # noqa: E402
from scenarios.sasanian import CTESIPHON, PERSEPOLIS, Baseline, build  # noqa: E402

YEAR = 300.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-dir", type=Path, default=None, help="default: $ERANSHAHR_DATA_DIR or ./data"
    )
    parser.add_argument("--download", action="store_true", help="fetch scriptable raw files first")
    parser.add_argument("--missing", choices=("raise", "skip"), default="raise")
    args = parser.parse_args(argv)
    paths = DataPaths.under(args.data_dir) if args.data_dir else DataPaths.default()
    out = paths.cache_dir("figures")
    out.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()

    def progress(text: str) -> None:
        print(f"[{time.perf_counter() - start:7.1f} s] {text}", flush=True)

    area = build(paths, download=args.download, missing=args.missing, progress=progress)
    mesh = area.mesh
    print(f"\nmesh: {mesh.n_nodes} nodes, {mesh.n_triangles} triangles ({area.mesh_path})")
    print(f"rivers: {area.features['rivers']!r}")
    for note in area.notes:
        print(f"note: {note}")
    for item in area.missing:
        print(f"missing: {item.splitlines()[0]}")

    run = Baseline().realize(area.layers, seed=0)
    layers = run.layers
    proj = area.projection
    sites = {"Ctesiphon": CTESIPHON, "Persepolis": PERSEPOLIS}
    xy = proj.forward(list(sites.values()))
    print(f"\nvalues in {label(YEAR)}:")
    for name, unit in (
        (PRECIPITATION.name, "mm/yr"),
        (TEMPERATURE.name, "degC"),
        (POPULATION_DENSITY.name, "persons/km2"),
        (ELEVATION.name, "m"),
    ):
        if name not in layers:
            continue
        sample = layers[name].sample(YEAR, xy)
        scale = 1e6 if name == POPULATION_DENSITY.name else 1.0
        for k, site in enumerate(sites):
            print(f"  {name} at {site} {sites[site]}: {sample.values[k] * scale:.4g} {unit}")
            print(f"      provenance: {sample.provenance_at(k)}")

    rivers = area.feature_data["rivers"].layer
    coast = area.coastline
    written: list[Path] = []

    def save(fig: Figure | SubFigure, name: str) -> None:
        path = out / f"{name}.png"
        fig.figure.savefig(path, dpi=130)
        plt.close(fig.figure)
        written.append(path)

    if ELEVATION.name in layers:
        field = MeshField.from_layer(layers[ELEVATION.name], mesh, YEAR)
        save(
            viz.field_map(
                field,
                title="Elevation (ETOPO 2022)",
                label="m",
                coast=coast,
                rivers=rivers,
                cmap="terrain",
                vmin=-1500,
                vmax=4500,
            ),
            "elevation",
        )
    if PRECIPITATION.name in layers:
        field = MeshField.from_layer(layers[PRECIPITATION.name], mesh, YEAR)
        save(
            viz.field_map(
                field,
                title=f"Precipitation {label(YEAR)} (CHELSA-TraCE21k)",
                label="mm/yr",
                coast=coast,
                rivers=rivers,
                cmap="YlGnBu",
                norm=LogNorm(vmin=30, vmax=2000),
            ),
            "precipitation_300",
        )
    if TEMPERATURE.name in layers:
        field = MeshField.from_layer(layers[TEMPERATURE.name], mesh, YEAR)
        save(
            viz.field_map(
                field,
                title=f"Mean annual temperature {label(YEAR)} (CHELSA-TraCE21k)",
                label="degC",
                coast=coast,
                rivers=rivers,
                cmap="RdYlBu_r",
            ),
            "temperature_300",
        )
    if POPULATION_DENSITY.name in layers:
        field = MeshField.from_layer(layers[POPULATION_DENSITY.name], mesh, YEAR)
        per_km2 = field.with_values(field.values * 1e6 + 1e-3)
        total = field.integrate()
        save(
            viz.field_map(
                per_km2,
                title=f"Population density {label(YEAR)} (HYDE 3.5 base; "
                f"{total / 1e6:.1f} M in the box)",
                label="persons/km2",
                coast=coast,
                rivers=rivers,
                cmap="magma_r",
                norm=LogNorm(vmin=0.1, vmax=200),
            ),
            "population_300",
        )
        print(f"\npopulation in the box, {label(YEAR)}: {total / 1e6:.2f} million (HYDE base)")
    if LAND_FRACTION.name in layers:
        field = MeshField.from_layer(layers[LAND_FRACTION.name], mesh, YEAR)
        ax = viz.plot_field(field, cmap="Greys_r", vmin=-0.5, vmax=1.5)
        viz.plot_lines(coast, ax, color="0.3")
        viz.plot_rivers(rivers, ax, width_scale=1 / 120, max_linewidth=6)
        ax.set_title("Rivers (HydroRIVERS, modern courses; width from GRWL / hydraulic geometry)")
        save(ax.figure, "rivers")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RestrictedDataWarning)
        report = check_export({"layers": layers, "rivers": area.feature_data["rivers"]})
    print("\n" + report.text())
    for w in caught:
        print(f"WARNING: {w.message}")
    print("\nfigures:")
    for path in written:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
