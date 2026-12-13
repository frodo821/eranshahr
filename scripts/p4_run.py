"""P4 run: the Sasanian baseline 200-700 CE, a Mesopotamian drought, and their difference.

Run from the repository root (the study area and HYDE must be in the cache; Pleiades is
downloaded with ``--download`` if absent)::

    uv run python scripts/p4_run.py                 # baseline + drought
    uv run python scripts/p4_run.py --sweep 4       # plus a 4-seed sweep of the baseline

Prints the total population per century against HYDE (base, lower, upper), taxes and
military strength per polity, the busiest trade routes, the largest famine and why, and
the drought's effect, the subsistence population ``K*`` by livelihood against HYDE per
region with the farm share, labour shares and output per head by livelihood (P4.2; the
Alborz slopes, north and south faces, shown apart);
writes run outputs (Parquet tables, events, snapshots, run.json)
to ``<data>/cache/runs/p4/<scenario>/`` and figures to ``<data>/cache/figures/``.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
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
from eranshahr.engine.system import param  # noqa: E402
from eranshahr.layers.names import POPULATION_DENSITY  # noqa: E402
from eranshahr.mesh.fields import MeshField  # noqa: E402
from scenarios.sasanian import (  # noqa: E402
    MESOPOTAMIA,
    SPIN_UP,
    Baseline,
    Drought,
    build,
    places,
    simulate,
)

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


class NoSpinUp(Baseline):
    """The baseline without the spin-up (vital rates from the first year)."""

    def system_params(self, p: Any) -> dict[str, Any]:
        sp = super().system_params(p)
        sp["demography"] = dataclasses.replace(sp["demography"], spin_up=0.0)
        return sp


RouteKey = tuple[float, float, float, float, str]


def route_usage(
    sim: Simulation, n_steps: int, window: tuple[float, float] | None = None
) -> tuple[dict[RouteKey, float], dict[RouteKey, tuple[float, float, float, float, float]]]:
    """Mean flow per arc (keyed by its ends' coordinates and label, as arc indices change
    when the graph is rebuilt) and each arc's coordinates and length."""
    usage: dict[RouteKey, float] = collections.defaultdict(float)
    seg: dict[RouteKey, tuple[float, float, float, float, float]] = {}
    for r in sim.recorder.rows("routes"):
        if window is not None and not window[0] <= float(r["t"]) < window[1]:
            continue
        xy = (float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]))
        key = (*(round(v, 1) for v in xy), str(r["label"]))
        usage[key] += float(r["flow"]) / n_steps  # type: ignore[index]
        seg[key] = (*xy, float(r["length"]))  # type: ignore[index]
    return usage, seg


def usage_by_label(
    usage: dict[RouteKey, float], seg: dict[RouteKey, tuple[float, float, float, float, float]]
) -> dict[str, float]:
    """Route usage (t km/yr) by the kind of arc (its label's first part)."""
    out: dict[str, float] = collections.defaultdict(float)
    for key, f in usage.items():
        out[key[4].split(".")[0]] += f * seg[key][4] / 1e3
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


ALBORZ = "Alborz slopes*"
"""The Alborz above 500 m between the Caspian lowland and the plateau, reported apart
(split into the wet northern, Hyrcanian, face and the dry southern face): HYDE puts many
people there on little cropland (valley irrigation, orchards, transhumance)."""
ALBORZ_N, ALBORZ_S = "Alborz north*", "Alborz south*"

REGIONS: tuple[tuple[str, Any], ...] = (
    (
        ALBORZ,
        lambda lon, lat, z: (lat > 35.8) & (lat < 37.6) & (lon > 48.8) & (lon < 56.0) & (z >= 500),
    ),
    ("Caspian coast", lambda lon, lat, z: (lat > 36.0) & (lon > 48.5) & (lon < 56.5) & (z < 400)),
    (
        "Sawad (central)",
        lambda lon, lat, z: (lon > 43.6) & (lon < 45.8) & (lat > 32.0) & (lat < 34.3) & (z < 120),
    ),
    (
        "Mesopotamia (rest)",
        lambda lon, lat, z: (lon > 43.0) & (lon < 48.2) & (lat > 29.8) & (lat < 34.3) & (z < 120),
    ),
    (
        "Khuzestan",
        lambda lon, lat, z: (lon >= 47.5) & (lon < 50.5) & (lat > 29.8) & (lat < 33.0) & (z < 300),
    ),
    (
        "Jazira",
        lambda lon, lat, z: (lon > 38.0) & (lon < 44.5) & (lat >= 34.3) & (lat < 37.5) & (z < 600),
    ),
    ("Armenia/Azerbaijan", lambda lon, lat, z: (lat >= 37.5) & (lon < 48.5)),
    (
        "Zagros",
        lambda lon, lat, z: (
            (lon >= 44.5) & (lon < 50.0) & (lat >= 30.0) & (lat < 37.5) & (z >= 600)
        ),
    ),
    ("Fars/Kerman", lambda lon, lat, z: (lat < 31.5) & (lon >= 50.0) & (lon < 59.0) & (z >= 300)),
    (
        "Central plateau",
        lambda lon, lat, z: (lon >= 50.0) & (lon < 56.5) & (lat >= 31.5) & (lat < 36.5),
    ),
    ("Khorasan", lambda lon, lat, z: (lon >= 56.5) & (lat >= 34.0)),
    ("Sistan/Makran", lambda lon, lat, z: (lon >= 56.5) & (lat < 34.0)),
    ("Gulf coast", lambda lon, lat, z: (lat < 30.0) & (z < 300)),
    ("Syria/Arabia desert", lambda lon, lat, z: (lon < 44.5) & (lat < 34.3)),
)
"""Diagnostic regions (lon/lat/elevation tests, the first match wins; else "other")."""


def region_of_nodes(area: Any) -> np.ndarray:
    ll = area.projection.inverse(area.mesh.nodes)
    z = area.layers["elevation"].values(0.0, area.mesh.nodes)
    out = np.full(area.mesh.n_nodes, "other", dtype=object)
    for name, test in REGIONS[::-1]:
        out[test(ll[:, 0], ll[:, 1], z)] = name
    # the faces by where the water goes: the Caspian (north) or the plateau (south)
    from eranshahr.systems.production import closed_basins, downslope

    rec = downslope(area.mesh, z)
    term, _ = closed_basins(rec, np.argsort(-z, kind="stable"), np.ones(len(z)))
    north = z[term] < -10.0
    alborz = out == ALBORZ
    out[alborz & north] = ALBORZ_N
    out[alborz & ~north] = ALBORZ_S
    return out


SAWAD = "Sawad (central)"
TRACK_YEARS = tuple(float(y) for y in range(490, 561))
"""Years whose labour by livelihood in the Sawad is tracked (the drought is 500-530)."""


def track_labour(sim: Simulation, nodes: np.ndarray, years: tuple[float, ...]) -> dict[float, Any]:
    """Farm labour by livelihood (persons, ``NAMES`` order) over ``nodes`` in each of
    ``years``, stepping the run to just after each (the run continues from there)."""
    out: dict[float, Any] = {}
    for t in years:
        if t >= sim.t1:
            break
        sim.run(until=t + 0.5)
        live = sim.state["livelihoods"].value
        out[t] = np.asarray(live.labour, dtype=np.float64)[:, nodes].sum(axis=1)
    return out


def live_names(sim: Simulation) -> tuple[str, ...]:
    """The livelihood names (from the state, as the public API exposes them)."""
    return tuple(sim.state["livelihoods"].value.names)


def _register(registry: Any, cmap: Any) -> str:
    if cmap.name not in registry:
        registry.register(cmap)
    return str(cmap.name)


def livelihoods_at(
    area: Any, gazetteer: Any, t: float
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    """Livelihoods, ``K*`` and food (kg/yr) on HYDE's population at year ``t``
    (one-step run), with that population."""
    sim = simulate(area, Baseline, seed=0, t0=t, t1=t, places=gazetteer)
    pop0 = np.array(sim.state["population"].value, dtype=np.float64)
    sim.run(until=t + 0.5)
    live = sim.state["livelihoods"].value
    k = np.array(sim.state["carrying_capacity"].value, dtype=np.float64)
    food = np.array(sim.state["food"].value, dtype=np.float64)
    return live, k, food, pop0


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
    region = region_of_nodes(area)
    sawad = np.flatnonzero(region == SAWAD)
    tracked: dict[str, dict[float, np.ndarray]] = {}
    for name, cls in (("baseline", Baseline), ("drought", Drought)):
        t = time.perf_counter()
        sim = simulate(
            area, cls, seed=args.seed, t1=args.t1, places=gazetteer, snapshot_times=snaps
        )
        tracked[name] = track_labour(sim, sawad, TRACK_YEARS)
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
    print("\npolities (state grain, its soldiers' share and the exported rest, kt/yr; trade")
    print("dues kt/yr; soldiers; at the start of each century):")
    for r in base.recorder.rows("polity"):
        if float(r["t"]) in CENTURIES:
            print(
                f"  {label(float(r['t'])):>6} {r['polity']:<18}"
                f" pop {r['population'] / 1e6:5.2f} M"
                f"  grain {r['surplus'] / 1e6:6.0f} soldiers' {r['military_grain'] / 1e6:5.0f}"
                f" exported {r['grain_exported'] / 1e6:5.0f}  dues {r['tax_trade'] / 1e6:4.0f}"
                f"  soldiers {r['soldiers']:7.0f} ({r['soldiers'] / max(r['population'], 1.0):.2%})"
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
    # arcs by their ends' coordinates (arc indices change when the graph is rebuilt)
    usage, seg = route_usage(base, n_steps)
    print("route usage by kind of arc (t km/yr):")
    for lab, f in sorted(usage_by_label(usage, seg).items(), key=lambda kv: -kv[1]):
        print(f"  {lab:<10} {f / 1e3:12.0f}")

    # -- the routing graph through time ------------------------------------------------
    print("\nrouting graph builds (time, why, seconds):")
    for name, sim in sims.items():
        builds = [
            f"{t:g} {why} {sec:.1f} s"
            for (t, why), sec in zip(sim.graph_builds, sim.graph_seconds, strict=True)
        ]
        total = sum(sim.graph_seconds)
        print(f"  {name}: {len(builds)} builds, {total:.1f} s: " + "; ".join(builds))
    print("\nthe drought and movement (means over 500-529 CE; drought / baseline):")
    window = (500.0, 530.0)
    for table, col in (
        ("trade", "flow"),
        ("local_exchange", "net_moved"),
        ("migration", "migrants"),
    ):
        means: list[float] = []
        for sim in (base, drought):
            sel = [r for r in sim.recorder.rows(table) if window[0] <= float(r["t"]) < window[1]]
            steps = len({float(r["t"]) for r in sel}) or 1
            means.append(sum(float(r[col]) for r in sel) / steps)
        ratio = means[1] / means[0] if means[0] else float("nan")
        print(
            f"  {table:<15} {col:<10} {means[0] / 1e3:12.1f} k {means[1] / 1e3:12.1f} k"
            f"  x{ratio:.3f}"
        )
    for name, sim in (("baseline", base), ("drought", drought)):
        sel = [r for r in sim.recorder.rows("routes") if window[0] <= float(r["t"]) < window[1]]
        steps = len({float(r["t"]) for r in sel}) or 1
        u, sg = route_usage(sim, steps, window)
        print(
            f"  {name:<9} route usage 500-529 (t km/yr): "
            + ", ".join(f"{k} {v / 1e3:.0f}" for k, v in sorted(usage_by_label(u, sg).items()))
        )

    # -- P4.5: gradual transitions between livelihoods ---------------------------------
    print("\nlabour shares by livelihood in the Sawad (%; drought 500-530):")
    names = list(live_names(base))
    print(f"  {'year':>6} {'run':<9} " + " ".join(f"{n[:6]:>6}" for n in names))
    for yr in (
        490.0,
        499.0,
        500.0,
        501.0,
        503.0,
        505.0,
        510.0,
        520.0,
        529.0,
        530.0,
        531.0,
        533.0,
        535.0,
        540.0,
        550.0,
        560.0,
    ):
        for name in ("baseline", "drought"):
            lab_k = tracked[name].get(yr)
            if lab_k is None:
                continue
            share_k = lab_k / max(float(lab_k.sum()), 1e-300)
            print(f"  {label(yr):>6} {name:<9} " + " ".join(f"{100 * v:6.1f}" for v in share_k))
    print("labour shares by livelihood, whole domain (%; baseline):")
    print(f"  {'year':>6} " + " ".join(f"{n[:6]:>6}" for n in names))
    for r in base.recorder.rows("production"):
        if float(r["t"]) in CENTURIES:
            lab_k = np.array([float(r[f"labour_{n}"]) for n in names])
            share_k = lab_k / max(float(lab_k.sum()), 1e-300)
            print(f"  {label(float(r['t'])):>6} " + " ".join(f"{100 * v:6.1f}" for v in share_k))
    for name, sim in sims.items():
        rows_p = sim.recorder.rows("production")
        computed = [float(r["t"]) for r in rows_p if float(r["land_computed"]) > 0]
        subs = [float(r["transition_substeps"]) for r in rows_p]
        print(
            f"  {name}: land potential computed {len(computed)} times in {len(rows_p)} years;"
            f" transition substeps max {max(subs):.0f}, mean {np.mean(subs):.2f}"
        )
    print("movement (century means of local exchange net moved and migrants, k/yr):")
    for name, sim in sims.items():
        cells = []
        for t0c in CENTURIES[:-1]:
            ex = [
                float(r["net_moved"])
                for r in sim.recorder.rows("local_exchange")
                if t0c <= float(r["t"]) < t0c + 100
            ]
            mi = [
                float(r["migrants"])
                for r in sim.recorder.rows("migration")
                if t0c <= float(r["t"]) < t0c + 100
            ]
            cells.append(f"{label(t0c)} {np.mean(ex) / 1e3:.1f}/{np.mean(mi) / 1e3:.1f}")
        print(f"  {name:<9} " + ", ".join(cells))

    # -- the food balance ----------------------------------------------------------------
    rows = base.recorder.rows("production")
    soldiers_grain: dict[float, float] = {}
    exported: dict[float, float] = {}
    for r in base.recorder.rows("polity"):
        tt = float(r["t"])
        soldiers_grain[tt] = soldiers_grain.get(tt, 0.0) + float(r["military_grain"])
        exported[tt] = exported.get(tt, 0.0) + float(r["grain_exported"])
    keys = (
        "production",
        "seed",
        "fodder",
        "losses",
        "food",
        "eaten_by_producers",
        "eaten_nonfarm_local",
        "imports",
        "granary_drawn",
        "granary_in",
        "granary_spoiled",
        "to_state",
        "exports",
    )
    print("\nfood balance of the baseline (Gkg/yr, century means). production = seed + fodder +")
    print("losses + food + stock change + spoiled + to the state + exports - imports; food =")
    print("producers + local non-farm + imports + granary; to the state = soldiers + exported:")
    print(
        "  "
        + " ".join(f"{k[:10]:>10}" for k in ("years", *keys, "soldiers", "abroad"))
        + f" {'stock':>7} {'residual':>9}"
    )
    resid: list[float] = []
    prev_stock = 0.0
    for r in rows:  # closure of every year's balance, the polities' split included
        vals = {k: float(r[k]) for k in (*keys, "granary_stock")}
        tt = float(r["t"])
        stock_change = vals["granary_stock"] - prev_stock
        prev_stock = vals["granary_stock"]
        used: float = vals["seed"] + vals["fodder"] + vals["losses"] + vals["food"]
        used += stock_change + vals["granary_spoiled"] + vals["exports"] - vals["imports"]
        used += soldiers_grain.get(tt, 0.0) + exported.get(tt, 0.0)
        resid.append(abs(vals["production"] - used) / max(vals["production"], 1.0))
    for c0 in CENTURIES:
        idx = [i for i, r in enumerate(rows) if c0 <= float(r["t"]) < c0 + 100.0]
        if not idx:
            continue
        century = {k: float(np.mean([rows[i][k] for i in idx])) / 1e9 for k in keys}
        ts = [float(rows[i]["t"]) for i in idx]
        sold = float(np.mean([soldiers_grain.get(x, 0.0) for x in ts])) / 1e9
        abroad = float(np.mean([exported.get(x, 0.0) for x in ts])) / 1e9
        print(
            f"  {label(c0):>10} "
            + " ".join(f"{century[k]:10.3f}" for k in keys)
            + f" {sold:10.3f} {abroad:10.3f}"
            + f" {float(rows[idx[-1]]['granary_stock']) / 1e9:7.3f}"
            + f" {max(resid[i] for i in idx):9.1e}"
        )

    # -- yields per hectare -------------------------------------------------------------
    (prod,) = [x for x in base.systems if x.name == "production"]
    pp = prod.params  # type: ignore[attr-defined]
    seed_s = [1.0 / float(x) for x in pp.seed_ratio]
    y_dry = float(param(pp.yield_max))
    psi = float(param(pp.irrigated_ratio))
    gross_ha = {
        "rain": y_dry * 1e4,
        "canal": psi * y_dry * 1e4,
        "stream": psi * y_dry * 1e4,
        "qanat": psi * y_dry * 1e4,
        "summer": float(param(pp.summer_yield)) * 1e4,
        "dates": float(param(pp.date_yield)) * 1e4,
    }
    print("\ngross and net yields at the best (kg grain-eq per ha of cropland a year; winter")
    print("cereals per ha sown are twice that, half the land lying fallow):")
    print(f"  {'livelihood':<10} {'gross':>7} {'seed':>6} {'fodder':>6} {'losses':>6} {'net':>7}")
    for k, name in enumerate(gross_ha):  # the crops, in the livelihood order
        g = gross_ha[name]
        sd, fd, ls = (
            seed_s[k] * g,
            float(pp.fodder_share[k]) * g,
            float(pp.post_harvest_loss[k]) * g,
        )
        print(f"  {name:<10} {g:7.0f} {sd:6.0f} {fd:6.0f} {ls:6.0f} {g - sd - fd - ls:7.0f}")

    # -- city sizes at 500 ---------------------------------------------------------------
    prov = [r for r in base.recorder.rows("provisioning") if float(r["t"]) == 500.0]
    prov.sort(key=lambda r: -float(r["dwellers"]))
    print("\ncity sizes at 500 CE (people living in the city's extent; prior = curated size):")
    towns = base.world.features["cities"]
    prior = {str(f): float(towns.properties(f).get("population", 0.0)) for f in towns.ids}
    for r in prov[:12]:
        print(
            f"  {str(r['city'])[5:]:<16} {float(r['dwellers']):9.0f}"
            f"  (prior {prior.get(str(r['city']), float('nan')):9.0f})"
            f"  fed from outside {float(r['imports']) / 250.0:8.0f}"
        )
    print(f"  all cities {sum(float(r['dwellers']) for r in prov):10.0f}")

    # -- the spin-up: the first famine with and without it --------------------------------
    t = time.perf_counter()
    no_spin = simulate(area, NoSpinUp, seed=1, t1=240.0, places=gazetteer)
    no_spin.run()
    stamp(f"baseline without spin-up, 200-240: {time.perf_counter() - t:.1f} s")
    print("\nfamine deaths (thousands) and population (millions), 200-240, with and without")
    print(f"the {SPIN_UP:.0f}-year spin-up (people only move first):")
    for lab, sim in (("spin-up", base), ("none", no_spin)):
        dem = [r for r in sim.recorder.rows("demography") if float(r["t"]) < 240.0]
        first = sum(float(r["famine_deaths"]) for r in dem if float(r["t"]) < 201.0)
        total = sum(float(r["famine_deaths"]) for r in dem)
        print(
            f"  {lab:<8} first year {first / 1e3:7.1f}  200-240 {total / 1e3:7.1f}"
            f"  population 240 {at_year(sim, 240.0) / 1e6:5.2f}"
        )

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
    for key_arc, f in sorted(usage.items(), key=lambda kv: kv[1]):
        if f < floor:
            continue
        xy = np.array(seg[key_arc][:4], dtype=float).reshape(2, 2) * KM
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

    # the Sawad's labour by livelihood through the drought (P4.5)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, style in (("baseline", ":"), ("drought", "-")):
        years = sorted(tracked[name])
        lab_k = np.array([tracked[name][y] for y in years])
        share_k = lab_k / np.maximum(lab_k.sum(axis=1, keepdims=True), 1e-300)
        for k, n in enumerate(names):
            if share_k[:, k].max() < 0.02:
                continue
            ax.plot(years, 100 * share_k[:, k], style, color=f"C{k}", label=f"{n} ({name})")
    ax.axvspan(500, 530, color="0.9")
    ax.set_xlabel("year CE")
    ax.set_ylabel("share of farm labour (%)")
    ax.set_title("Sawad: labour by livelihood, drought 500-530 (shaded)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, "p45_sawad_labour_shares")

    # -- P4.2: livelihoods and the subsistence population against HYDE ----------------
    t = time.perf_counter()
    region = region_of_nodes(area)
    live200, k200, _, p200 = livelihoods_at(area, gazetteer, 200.0)
    live500, _, food500, p500 = livelihoods_at(area, gazetteer, 500.0)
    stamp(f"livelihoods at 200 and 500 CE: {time.perf_counter() - t:.1f} s")
    occupancy = 0.9
    target = p200 / occupancy
    names = live200.names
    by = live200.capacity_by()
    print(f"\nsubsistence population K* at 200 CE (millions) against HYDE / {occupancy}, by")
    print("livelihood (K* split by output share); * = the Alborz, reported apart:")
    print(
        f"  {'region':<20} {'HYDE':>5} {'K*':>5} {'K*/tgt':>6} {'short':>5} {'farm':>5} | "
        + " ".join(f"{n[:6]:>6}" for n in names)
        + f" {'imp':>6}"
    )
    order = sorted(set(region), key=lambda r: (r.endswith("*"), -p200[region == r].sum()))
    fit = ~np.char.endswith(region.astype(str), "*")
    for name in [*order, "total", "total excl. *"]:
        if name == "total":
            m = np.ones(len(region), bool)
        elif name == "total excl. *":
            m = fit
        else:
            m = region == name
        short = np.maximum(0.0, target[m] - k200[m]).sum()
        rural = (p200 - live200.urban)[m].sum()
        print(
            f"  {name:<20} {p200[m].sum() / 1e6:5.2f} {k200[m].sum() / 1e6:5.2f}"
            f" {k200[m].sum() / max(target[m].sum(), 1.0):6.2f} {short / 1e6:5.2f}"
            f" {live200.farm[m].sum() / max(p200[m].sum(), 1.0):5.2f} | "
            + " ".join(f"{by[n][m].sum() / 1e6:6.2f}" for n in names)
            + f" {(live200.imports - live200.exports)[m].sum() / 1e6 / 250.0:+6.2f}"
        )
    for lab, m in (("all", np.ones(len(region), bool)), ("excl. *", fit)):
        mis = np.abs(k200 - target)[m].sum() / 1e6
        ok = m & (target > 100.0) & (k200 > 100.0)
        rms = float(np.sqrt(np.mean(np.log(k200[ok] / target[ok]) ** 2)))
        print(
            f"  node mismatch ({lab}): sum |K* - HYDE/{occupancy}| {mis:.2f} M, rms log {rms:.2f}"
        )
    for t_, live, pop in ((200, live200, p200), (500, live500, p500)):
        farm = live.farm.sum()
        print(
            f"\nlivelihoods on HYDE's {t_} CE population ({pop.sum() / 1e6:.2f} M; urban"
            f" {live.urban.sum() / 1e6:.2f} M, rural non-farm"
            f" {live.nonfarm.sum() / 1e6:.2f} M, farm share {farm / pop.sum():.2f}):"
        )
        print(f"  {'livelihood':<10} {'labour M':>8} {'share':>6} {'output Mt':>9} {'kg/head':>8}")
        for k, n in enumerate(names):
            h = live.labour[k].sum()
            y = live.output[k].sum()
            print(
                f"  {n:<10} {h / 1e6:8.2f} {h / max(farm, 1.0):6.2f} {y / 1e9:9.2f}"
                f" {y / max(h, 1.0):8.0f}"
            )
        y = live.output.sum()
        print(
            f"  {'all':<10} {farm / 1e6:8.2f} {1.0:6.2f} {y / 1e9:9.2f} {y / max(farm, 1.0):8.0f}"
            f"   (per person of all: {y / pop.sum():.0f} kg)"
        )

    mesh = area.mesh
    mass = base.world.mass
    # river depth and navigability
    from matplotlib.collections import LineCollection

    ax = viz.plot_field(MeshField(mesh, np.clip(land, 0.0, 1.0)), cmap="Greys", vmin=-0.2, vmax=4.0)
    viz.plot_lines(coast, ax, color="0.5")
    segs: list[Any] = []
    depth: list[float] = []
    nav: list[bool] = []
    for fid in rivers.ids:
        pts, sta = rivers.centreline(fid)
        mid = 0.5 * (sta[1:] + sta[:-1])
        segs.extend(np.stack([pts[:-1], pts[1:]], axis=1) * KM)
        dd = rivers.depth(fid, mid)
        depth.extend(dd.tolist())
        nav.extend((dd >= 1.0).tolist())
    dep = np.array(depth)
    navig = np.array(nav)
    coll = LineCollection(
        segs,
        array=np.log10(np.maximum(dep, 0.1)),
        cmap="viridis",
        linewidths=np.where(navig, 2.0, 0.5),
    )
    coll.set_clim(-0.5, 1.0)
    ax.add_collection(coll)
    ax.figure.colorbar(coll, ax=ax, label="log10 mean depth (m)", shrink=0.8)
    ax.set_title("River depth (hydraulic geometry); thick: navigable (>= 1 m draft)")
    save(ax.figure, "p41_river_depth")
    # water depth (sea, Caspian, lakes)
    wd = area.layers["water_depth"].values(300.0, mesh.nodes)
    lf300 = area.layers["land_fraction"].values(300.0, mesh.nodes)
    ax = viz.plot_field(
        MeshField(mesh, np.where(lf300 < 1.0 - 1e-9, np.maximum(wd, 0.5), 0.5)),
        cmap="Blues",
        norm=LogNorm(vmin=0.5, vmax=1000.0),
        colorbar="mean water depth (m)",
    )
    viz.plot_lines(coast, ax, color="0.6", linewidth=0.4)
    ax.set_title("Water depth at 300 CE (sea 0 m, Caspian -32 m; grey: modern NE coast)")
    save(ax.figure, "p41_water_depth")
    # dominant livelihood, farm share and food per person on HYDE 500 CE
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap

    dominant = np.argmax(live500.labour, axis=0)
    some = live500.farm > 1.0
    colours = [
        "#e6c35c",  # rain
        "#4a90d9",  # canal
        "#7fc97f",  # stream
        "#2aa198",  # qanat
        "#b58900",  # summer
        "#6c8e23",  # dates
        "#c97b5a",  # pastoral
        "#8c564b",  # transhumant
        "#1f4e79",  # fish
    ]
    ax = viz.plot_field(
        MeshField(mesh, np.where(some, dominant, len(names)).astype(float)),
        cmap=_register(colormaps, ListedColormap([*colours, "#ffffff"], name="p42_livelihoods")),
        vmin=-0.5,
        vmax=len(names) + 0.5,
        colorbar="dominant livelihood (labour)",
    )
    cbar = ax.figure.axes[-1]
    cbar.set_yticks(range(len(names) + 1), [*names, "nobody"])
    viz.plot_lines(coast, ax, linewidth=0.4)
    ax.set_title("Dominant livelihood by labour, 500 CE (HYDE population)")
    save(ax.figure, "p42_livelihoods_500")
    rural = np.maximum(p500 - live500.urban, 0.0)
    ax = viz.plot_field(
        MeshField(mesh, np.where(p500 > 10.0, live500.farm / np.maximum(p500, 1.0), 0.0)),
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        colorbar="farm (incl. herding, fishing) share of the population",
    )
    viz.plot_lines(coast, ax, linewidth=0.4)
    ax.set_title(
        f"Farm share, 500 CE: {live500.farm.sum() / p500.sum():.2f} of all,"
        f" {live500.farm.sum() / max(rural.sum(), 1.0):.2f} of the rural"
    )
    save(ax.figure, "p42_farm_share_500")
    per = np.where(p500 > 10.0, np.clip(food500 / np.maximum(p500, 1.0), 60.0, 1000.0), 1000.0)
    ax = viz.plot_field(
        MeshField(mesh, per),
        cmap="RdYlGn",
        norm=LogNorm(vmin=60.0, vmax=1000.0),
        colorbar="food per person (kg grain-eq/yr; need 250)",
    )
    viz.plot_lines(coast, ax, linewidth=0.4)
    ax.set_title("Food per person on HYDE's 500 CE population (after rent, with city imports)")
    save(ax.figure, "p42_food_per_person_500")
    # K* against HYDE: maps and region bars
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    viz.plot_field(
        MeshField(mesh, k200 / mass * 1e6 + 1e-3),
        axes[0],
        cmap="YlGn",
        norm=LogNorm(vmin=0.1, vmax=300),
        colorbar="persons/km2",
    )
    viz.plot_lines(coast, axes[0], linewidth=0.3)
    axes[0].set_title(f"Subsistence population K*, 200 CE: {k200.sum() / 1e6:.2f} M")
    ratio = np.log10(np.maximum(k200, 1.0) / np.maximum(target, 1.0))
    viz.plot_field(
        MeshField(mesh, np.where(target + k200 > 10.0, ratio, 0.0)),
        axes[1],
        cmap="RdBu",
        vmin=-1.0,
        vmax=1.0,
        colorbar="log10 K* / (HYDE / 0.9)",
    )
    viz.plot_lines(coast, axes[1], linewidth=0.3)
    axes[1].set_title("K* against HYDE 200 CE (red: K* short of HYDE)")
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    save(fig, "p42_capacity_vs_hyde_200")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    regs = [r for r in order if r != "other"]
    xs = np.arange(len(regs))
    ax.bar(xs - 0.2, [target[region == r].sum() / 1e6 for r in regs], 0.4, label="HYDE / 0.9")
    bottom = np.zeros(len(regs))
    for k, n in enumerate(names):
        v = np.array([by[n][region == r].sum() / 1e6 for r in regs])
        ax.bar(xs + 0.2, v, 0.4, bottom=bottom, color=colours[k], label=f"K*: {n}")
        bottom += v
    ax.set_xticks(xs, regs, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("persons (millions)")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("K* by livelihood against HYDE, 200 CE (* the Alborz, reported apart)")
    fig.tight_layout()
    save(fig, "p42_capacity_by_region_200")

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
