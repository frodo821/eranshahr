# ruff: noqa: E501  (report tables and figure panels: long format strings)
"""G4 validation (``docs/global.md`` §6 G4): production and population on the global mesh,
0-200 CE, against HYDE 3.5. Nothing is tuned to HYDE: the run asks whether anything is
*obviously wrong*, not whether it matches.

    uv run python scripts/g4_run.py [--n 16] [--workers 5] [--out data/cache/runs/g4]
    uv run python scripts/g4_run.py --analyse-only     # re-read the runs

1. **Diagnostic member** (seed 0, in-process): the livelihoods at 0, 100 and 200 (labour,
   potentials, the subsistence population ``K*`` by livelihood), the cultivated area
   against HYDE's cropland, the time of the member alone.
2. **Ensemble** of ``--n`` members (seeds 0..n-1) 0 -> 200 (``scenarios.world.WorldMembers``),
   snapshots of population, ``K*``, food ratio and food capacity at 0, 50, 100, 150, 200
   (after each year's run); its wall time.
3. **Comparison** by region (``docs/global.md`` §1.2: the Cliopatria polities of 1 CE and
   the large regions outside them; for the report only): ``K*`` at 0 against HYDE 0
   (structure), the population at 100 and 200 against HYDE 100 and 200 (dynamics), with
   HYDE's lower-upper range and the members' 5-95 % range.
4. **Plausibility checklist** (``docs/global.md`` §6 G4): impossible behaviour, orders of
   magnitude, artefacts. Each item pass / fail with its numbers.
5. Figures ``data/cache/figures/g4_*.png``.

Writes ``summary.json`` and ``diagnostic.npz`` to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from matplotlib.colors import LogNorm, TwoSlopeNorm  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from eranshahr.analysis import run_ensemble  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.sources import NaturalEarth  # noqa: E402
from eranshahr.data.sources.base import load_vector  # noqa: E402
from eranshahr.data.sources.cliopatria import Cliopatria, cliopatria_rows  # noqa: E402
from eranshahr.data.world_area import POPULATION_LOWER, POPULATION_UPPER  # noqa: E402
from eranshahr.engine.output import read_snapshots  # noqa: E402
from eranshahr.layers.names import CROPLAND_FRACTION, LAND_FRACTION  # noqa: E402
from eranshahr.mesh.assembly import lumped_mass_vector  # noqa: E402
from eranshahr.mesh.fields import MeshField  # noqa: E402
from eranshahr.space.sphere import lonlat_to_unit, unit_to_lonlat  # noqa: E402
from eranshahr.viz import equal_earth, plot_field  # noqa: E402
from scenarios.world import WorldMembers, simulate, world_inputs  # noqa: E402

YEARS = (0.0, 100.0, 200.0)
SNAP = (0.5, 50.5, 100.5, 150.5, 200.5)
"""Snapshot times: the state after the run of years 0, 50, 100, 150, 200."""
SNAP_VARS = ("population", "carrying_capacity", "food_ratio", "food_capacity")

# the polities of 1 CE (Cliopatria v0.2.2), grouped for the report
POLITIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Roman Empire", ("Roman Empire", "Thracian Kingdom", "Kingdom of Cappadocia",
                      "Kingdom of Pontus", "Mauretania", "Judea", "Nabataeans",
                      "Kingdom of Commagene", "Greek City-States", "Cimmerian Bosporus")),
    ("Parthian Empire", ("Parthian Empire", "Kingdom of Osroene", "Kingdom of Adiabene",
                         "Kingdom of Gordyene")),
    ("Armenia & Caucasus", ("Kingdom of Armenia", "Caucasian Albania", "Caucasian Iberia",
                            "Lazica")),
    ("Han", ("Han Dynasty",)),
    ("Xiongnu & Wusun", ("Xiongnu", "Wusun")),
    ("NW India & Bactria", ("Indo-Scythians", "Indo-Parthians", "Indo-Greeks", "Yuezhi",
                            "Dayuan")),
    ("Satavahana", ("Satavahana Dynasty",)),
    ("Kush & Axum", ("Kingdom of Kush", "Kingdom of Axum")),
    ("South Arabia", ("Himyarite Kingdom", "Hadhramaut")),
    ("Korea (polities)", ("Goguryeo", "Mahan confederacy", "Dong-okjeo", "Dongye", "Jinhan",
                          "Byeonhan confederacy")),
    ("Maya & Zapotec & Teotihuacan", ("Mayan City-States", "Zapotec Civilization",
                                      "Teotihuacan")),
)  # fmt: skip
# the large regions outside them (lon/lat boxes, first match wins after the polities)
MACRO: tuple[tuple[str, tuple[tuple[float, float, float, float], ...]], ...] = (
    ("Ice (Antarctica, Greenland)", ((-180, -90, 180, -60), (-74, 59, -10, 84))),
    ("Rest of South Asia", ((60, 5, 98, 37),)),
    ("Rest of East Asia", ((98, 18, 150, 56),)),
    ("South-East Asia", ((92, -11, 160, 28),)),
    ("North Africa & Sahara", ((-20, 15, 40, 38),)),
    ("Arabia (rest)", ((34, 12, 60, 34),)),
    ("Sub-Saharan Africa", ((-20, -36, 52, 15),)),
    ("Europe outside Rome", ((-25, 35, 45, 72),)),
    ("Central Asia & steppe", ((40, 35, 98, 56),)),
    ("Siberia & Far East", ((45, 50, 180, 80), (-180, 50, -165, 75))),
    ("Mesoamerica (rest)", ((-118, 7, -77, 23),)),
    ("North America", ((-170, 23, -50, 84),)),
    ("Andes", ((-82, -40, -62, 10),)),
    ("Rest of South America", ((-82, -56, -34, 13),)),
    ("Australia & Oceania", ((110, -50, 180, -11), (155, -11, 180, 10))),
)
PALETTE = {
    "rain": "#e6b84f", "canal": "#2b8cbe", "stream": "#7fcdbb", "qanat": "#41b6c4",
    "paddy": "#31a354", "millet": "#d95f0e", "roots": "#8c510a", "milpa": "#fdae6b",
    "andean": "#9e9ac8", "dates": "#bcbddc", "pastoral": "#c7e9c0", "transhumant": "#74c476",
    "hunter": "#969696", "fish": "#08519c", "none": "#ffffff",
}  # fmt: skip


def say_factory(t0: float) -> Callable[[str], None]:
    def say(text: str) -> None:
        print(f"[{time.perf_counter() - t0:7.1f}s] {text}", flush=True)

    return say


# ----------------------------------------------------------------------------- regions


def node_regions(lonlat: NDArray[np.float64], paths: DataPaths) -> NDArray[np.object_]:
    """The report region of each node (module docstring): the Cliopatria polities of 1 CE
    (grouped as :data:`POLITIES`), then the :data:`MACRO` boxes, else "other"."""
    product = Cliopatria().extract(paths, "polities", (-180, -90, 180, 90), times=(1, 1))
    rows = [r for r in cliopatria_rows(product) if r.valid_in(1) and r.type != "RELATION"]
    out = np.full(len(lonlat), "other", dtype=object)
    done = np.zeros(len(lonlat), dtype=bool)
    lon, lat = lonlat[:, 0], lonlat[:, 1]
    for label, names in POLITIES:
        geoms = [r.geometry for r in rows if r.name in names]
        if not geoms:
            continue
        g = shapely.union_all(geoms)
        inside = shapely.contains_xy(g, lon, lat) & ~done
        out[inside] = label
        done |= inside
    for label, boxes in MACRO:
        for w, s, e, n in boxes:
            inside = (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n) & ~done
            out[inside] = label
            done |= inside
    return out


def region_order() -> list[str]:
    return [p[0] for p in POLITIES] + [m[0] for m in MACRO] + ["other"]


def per_region(values: NDArray[np.float64], labels: NDArray[np.object_]) -> dict[str, float]:
    return {r: float(values[labels == r].sum()) for r in region_order()}


# ----------------------------------------------------------------------------- runs


def diagnostic_member(out: Path, say: Callable[[str], None], ranges: str) -> dict[str, Any]:
    """Seed 0 in-process: the livelihoods after years 0, 100, 200 (module docstring)."""
    inputs = world_inputs(ranges=ranges)
    sim = simulate(inputs, seed=0, t0=0.0, t1=200.0)
    prod = next(s for s in sim.systems if s.name == "production")
    t = time.perf_counter()
    arrays: dict[str, NDArray[Any]] = {}
    for y in YEARS:
        sim.run(until=y + 0.5)
        live = sim.state["livelihoods"].value
        tag = f"{int(y)}"
        arrays[f"labour@{tag}"] = np.asarray(live.labour)
        arrays[f"potential@{tag}"] = np.asarray(live.potential)
        arrays[f"reference@{tag}"] = np.asarray(live.reference)
        arrays[f"output@{tag}"] = np.asarray(live.output)
        arrays[f"capacity@{tag}"] = np.asarray(live.capacity)
        arrays[f"population@{tag}"] = np.asarray(sim.state["population"].value)
        say(
            f"diagnostic member at {y:g}: population {arrays[f'population@{tag}'].sum() / 1e6:.1f} M"
        )
    seconds = time.perf_counter() - t
    arrays["labour_days"] = np.asarray(prod.labour_days)
    names = list(prod.names)
    np.savez(out / "diagnostic.npz", **arrays)  # type: ignore[arg-type]
    timings = {k: round(float(v), 2) for k, v in getattr(sim, "timings", {}).items()}
    return {
        "seconds": seconds,
        "names": names,
        "work_days": float(prod.params.work_days),
        "need": float(prod.params.need),
        "max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
        "timings": timings,
    }


def ensemble(
    out: Path, n: int, workers: int, say: Callable[[str], None], ranges: str
) -> dict[str, Any]:
    factory = WorldMembers(snapshot_times=SNAP, snapshot_variables=SNAP_VARS, ranges=ranges)
    directory = out / "members"
    seconds: dict[int, float] = {}

    def progress(seed: int, s: float) -> None:
        seconds[seed] = s
        say(f"member {seed} done in {s:.1f}s")

    t = time.perf_counter()
    run_ensemble(factory, range(n), directory, workers=workers, progress=progress)
    return {
        "members": n,
        "workers": workers,
        "wall_seconds": time.perf_counter() - t,
        "member_seconds": seconds,
    }


# ----------------------------------------------------------------------------- analysis


def load_members(out: Path) -> list[dict[tuple[str, float], NDArray[np.float64]]]:
    paths = sorted((out / "members" / "members").glob("seed-*/snapshots.npz"))
    return [read_snapshots(p) for p in paths]


def quantiles(x: Sequence[float]) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    return {
        "median": float(np.median(a)),
        "p5": float(np.percentile(a, 5)),
        "p95": float(np.percentile(a, 95)),
    }


def node_spacing(mesh: Any) -> NDArray[np.float64]:
    e = np.asarray(mesh.edges)
    length = np.asarray(mesh.edge_lengths)
    tot = np.bincount(e.ravel(), np.repeat(length, 2), minlength=mesh.n_nodes)
    cnt = np.bincount(e.ravel(), minlength=mesh.n_nodes)
    out: NDArray[np.float64] = tot / np.maximum(cnt, 1)
    return out


def checklist(
    ctx: Mapping[str, Any], members: list[dict[tuple[str, float], NDArray[np.float64]]]
) -> list[dict[str, Any]]:
    """The plausibility checklist (``docs/global.md`` §6 G4)."""
    import pyarrow.parquet as pq

    out_dir: Path = ctx["out"]
    items: list[dict[str, Any]] = []

    def item(group: str, name: str, ok: Any, value: Any, rule: str) -> None:
        flag = None if ok is None else bool(ok)
        items.append({"group": group, "item": name, "pass": flag, "value": value, "rule": rule})

    # 1. impossible behaviour
    bad = 0
    for snaps in members:
        for (var, _), v in snaps.items():
            arr = np.asarray(v, dtype=np.float64)
            fin = np.isfinite(arr)
            bad += int((~fin).sum())
            if var != "food_ratio":
                bad += int((arr[fin] < 0).sum())
    item("impossible", "NaN, inf or negative values (population, K*, K_f, food ratio)", bad == 0,
         bad, "0 values in every snapshot of every member")  # fmt: skip

    tables = sorted((out_dir / "members" / "members").glob("seed-*"))
    worst_food, worst_pop, worst_mass, fallback = 0.0, 0.0, 0.0, 0
    substeps64, years, max_sources, granary_years = 0, 0, 0, 0
    for d in tables:
        prod = pq.read_table(d / "production.parquet").to_pylist()
        demo = {r["t"]: r for r in pq.read_table(d / "demography.parquet").to_pylist()}
        for r in prod:
            g = r["production"]
            res = [
                g - r["seed"] - r["fodder"] - r["losses"] - r["net_production"],
                r["net_production"] - r["eaten_by_producers"] - r["eaten_nonfarm_local"]
                - r["exports"] - r["state_grain"],
                r["state_grain"] - r["granary_in"] - r["elite_local"] - r["elite_cities"],
                r["exports"] - r["imports"],
                r["food"] - r["eaten_by_producers"] - r["eaten_nonfarm_local"] - r["imports"]
                - r["granary_drawn"] - r["elite_local"] - r["elite_cities"],
            ]  # fmt: skip
            worst_food = max(worst_food, max(abs(x) for x in res) / max(g, 1.0))
            years += 1
            substeps64 += int(r["transition_substeps"] >= 64)
            granary_years += int(r["granary_drawn"] > 0)
            prev = demo.get(r["t"] - 1.0)
            if prev is not None:
                worst_pop = max(
                    worst_pop, abs(r["population"] - prev["population"]) / prev["population"]
                )
        for r in pq.read_table(d / "local_exchange.parquet").to_pylist():
            worst_mass = max(worst_mass, abs(r["mass_correction"]) / max(r["total"], 1.0))
            fallback += int(r["fallback"])
        for r in pq.read_table(d / "migration.parquet").to_pylist():
            max_sources = max(max_sources, int(r["sources"]))
    item("impossible", "food balance closes (kg made = kg used, every year)", worst_food < 1e-9,
         worst_food, "largest residual / production < 1e-9")  # fmt: skip
    item("impossible", "persons conserved by exchange and migration", worst_pop < 1e-9,
         worst_pop, "|P(production, t) - P(demography, t-1)| / P < 1e-9")  # fmt: skip
    item("impossible", "local exchange mass correction", worst_mass < 1e-9, worst_mass,
         "largest correction / total < 1e-9")  # fmt: skip

    pop0 = np.mean([s[("population", 0.5)] for s in members], axis=0)
    pop200 = np.mean([s[("population", 200.5)] for s in members], axis=0)
    world0, world200 = float(pop0.sum()), float(pop200.sum())
    rate = np.log(world200 / world0) / 200.0
    item("impossible", "world growth 0-200 (per year)", abs(rate) < 0.005, rate,
         "|r| < 0.5 %/yr (premodern growth was ~0.0-0.1 %/yr)")  # fmt: skip
    big = pop0 > 1000.0
    ratio = np.where(big, pop200 / np.maximum(pop0, 1e-9), 1.0)
    boom = int((ratio > 10).sum())
    bust = int((ratio < 0.1).sum())
    boom_pop = float(pop200[ratio > 10].sum())
    bust_pop = float(pop0[ratio < 0.1].sum())
    item("impossible", "nodes exploding (x10) or vanishing (/10) in 200 years",
         (boom_pop + bust_pop) < 0.05 * world0,
         {"boom_nodes": boom, "boom_pop_200": boom_pop, "bust_nodes": bust,
          "bust_pop_0": bust_pop},
         "people at such nodes < 5 % of the world (each explained in the doc)")  # fmt: skip

    # 2. orders of magnitude
    hyde = ctx["hyde"]
    for y, key in ((0.0, "kstar0"), (100.0, "pop100"), (200.0, "pop200")):
        lo, hi = hyde["world"]["lower"][str(int(y))], hyde["world"]["upper"][str(int(y))]
        model = ctx["world"][key]["median"]
        item("magnitude", f"world total at {int(y)} ({'K*' if y == 0 else 'population'})",
             0.5 * lo <= model <= 2.0 * hi, {"model": model, "lower": lo, "upper": hi},
             "0.5 x lower <= model <= 2 x upper (G4 done condition)")  # fmt: skip
    inside = []
    for r, row in ctx["regions"].items():
        lo, hi = row["hyde_lower"]["200"], row["hyde_upper"]["200"]
        if row["hyde_base"]["200"] < 1e5:
            continue
        m = row["pop200"]["median"]
        inside.append((r, 0.5 * lo <= m <= 2.0 * hi, m / max(row["hyde_base"]["200"], 1.0)))
    n_in = sum(1 for _, ok, _ in inside if ok)
    item("magnitude", "regions within 0.5 x lower .. 2 x upper at 200", None,
         {"inside": n_in, "of": len(inside),
          "outside": [(r, round(q, 2)) for r, ok, q in inside if not ok]},
         "diagnostic: the regions outside go to the difference table")  # fmt: skip
    for name, (lo, hi), d in ctx["density_checks"]:
        item(
            "magnitude",
            f"{name}: K* at 0 per {d['per']}",
            lo <= d["median"] <= hi,
            d,
            f"in [{lo:g}, {hi:g}] persons/km² (literature order)",
        )
    item("magnitude", "cultivated area / HYDE cropland (world, year 0)", None,
         ctx["cultivated"]["world"], "diagnostic (§1.3): <= 1 by construction")  # fmt: skip

    # 3. caps and clamps binding
    item("clamps", "labour transition at its substep cap (64)", substeps64 / max(years, 1) < 0.1,
         substeps64 / max(years, 1), "share of member-years < 10 %")  # fmt: skip
    item("clamps", "migration sources at the cap (4000)", max_sources < 4000, max_sources,
         "largest number of sources < 4000")  # fmt: skip
    item("clamps", "local exchange falls back to LU", fallback == 0, fallback, "0")
    fr = ctx["food_ratio_clamps"]
    item("clamps", "food ratio at the saturation (1.5) or the floor (0.2) of the vital rates",
         fr["share_sat_200"] < 0.1 and fr["share_floor_200"] < 0.01, fr,
         "people at phi >= 1.5 < 10 %, at phi <= 0.2 < 1 % (year 200)")  # fmt: skip
    item("clamps", "granaries opened (famine relief)", None, granary_years / max(years, 1),
         "diagnostic: share of member-years with relief")  # fmt: skip

    # 4. spatial artefacts
    for name, d in ctx["artefacts"].items():
        item("artefacts", f"{name}", d["pass"], d, d["rule"])
    sea = ctx["sea"]
    item("artefacts", "people on sea nodes (land 0) or where no one lived in 1 CE (year 200)",
         sea["sea_p200"] < 1.0 and sea["unsettled_p200"] < 1.0, sea,
         "< 1 person (HYDE's people there at year 0 die out or leave); the island nodes (0 < land < 1 %) for scale")  # fmt: skip
    ed = ctx["range_edges"]
    item("artefacts", "people where the leading livelihood flips at a hard crop-range edge",
         ed["hard_share"] < 0.05, ed,
         "< 5 % of the world at year 200 on edges where a range jumps by > 0.5 within one mesh "
         "edge (straight cuts); the soft fronts (0.5 crossings: nodes, people, density step) "
         "for scale")  # fmt: skip
    return items


def artefacts(
    mesh: Any,
    lonlat: NDArray[np.float64],
    land: NDArray[np.float64],
    log_ratio: NDArray[np.float64],
    growth: NDArray[np.float64],
    valid: NDArray[np.bool_],
    hops: int = 3,
) -> dict[str, Any]:
    """Is the growth 0-200 or the model/HYDE ratio concentrated at the date line, the
    poles, the coasts or the mesh-size transition? Each stratum's populated land nodes
    against their neighbours (``hops`` edges, outside the stratum), so that geography
    does not count as an artefact. The SCVT sphere has no chart seams (G3)."""
    import scipy.sparse

    spacing = node_spacing(mesh) / 1e3
    e = np.asarray(mesh.edges)
    n = mesh.n_nodes
    adj = scipy.sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]],
                                   np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()  # fmt: skip
    strata = {
        "date line (|lon| > 170°)": np.abs(lonlat[:, 0]) > 170.0,
        "poles (|lat| > 66°)": np.abs(lonlat[:, 1]) > 66.0,
        "coasts (0.05 < land < 0.95)": (land > 0.05) & (land < 0.95),
        "mesh-size transition (spacing 130-350 km)": (spacing > 130.0) & (spacing < 350.0),
    }
    out: dict[str, Any] = {}
    for name, mask in strata.items():
        m = mask & valid
        near = m.astype(np.float64)
        for _ in range(hops):
            near = near + adj @ near
        ref = (near > 0) & ~mask & valid
        rule = (f"against land neighbours within {hops} edges: |median log growth 0-200 "
                "difference| < log 1.5 and |median log(model/HYDE) difference| < log 2")  # fmt: skip
        if m.sum() < 5 or ref.sum() < 5:
            out[name] = {"nodes": int(m.sum()), "pass": True, "rule": "fewer than 5 nodes"}
            continue
        dg = float(np.median(growth[m]) - np.median(growth[ref]))
        dr = float(np.median(log_ratio[m]) - np.median(log_ratio[ref]))
        out[name] = {
            "nodes": int(m.sum()),
            "neighbours": int(ref.sum()),
            "growth_difference": dg,
            "log_ratio_difference": dr,
            "pass": bool(abs(dg) < np.log(1.5) and abs(dr) < np.log(2.0)),
            "rule": rule,
        }
    return out


def at_sea(
    inputs: Any,
    land: NDArray[np.float64],
    pop0: NDArray[np.float64],
    kstar0: NDArray[np.float64],
    pop200: NDArray[np.float64],
    mass: NDArray[np.float64],
) -> dict[str, Any]:
    """Persons on nodes without land, on island nodes and where no one lived in 1 CE."""
    mesh = inputs.area.mesh
    layers = {la.name: la for la in inputs.layers}
    inh = np.asarray(layers["crop_availability[inhabited]"].values(0.0, mesh.nodes)) < 0.5
    sea, isle = land <= 0.0, (land > 0.0) & (land < 0.01)
    big = mass > 4e10
    return {
        "sea_nodes": int(sea.sum()), "sea_p0": float(pop0[sea].sum()),
        "sea_kstar0": float(kstar0[sea].sum()), "sea_p200": float(pop200[sea].sum()),
        "island_nodes": int(isle.sum()), "island_p200": float(pop200[isle].sum()),
        "unsettled_nodes": int(inh.sum()), "unsettled_p0_hyde": float(pop0[inh].sum()),
        "unsettled_kstar0": float(kstar0[inh].sum()), "unsettled_p200": float(pop200[inh].sum()),
        "max_density_large_sea_nodes": float((pop200 / (mass / 1e6))[big].max()),
    }  # fmt: skip


def range_edges(
    inputs: Any,
    land: NDArray[np.float64],
    lonlat: NDArray[np.float64],
    labour: NDArray[np.float64],
    pop200: NDArray[np.float64],
    mass: NDArray[np.float64],
) -> dict[str, Any]:
    """Land edges (both ends at least half land) across which a crop or livestock range
    changes (crosses 0.5) and the leading livelihood (most labour, seed 0, year 200)
    changes too: their nodes, people, and the median density step (decades) across them,
    by range and in Africa. ``hard_*``: the same for the edges across which the range
    jumps by more than 0.5 within one mesh edge (a cut, not a soft front)."""
    mesh = inputs.area.mesh
    layers = {la.name: la for la in inputs.layers}
    dom = np.where(labour.sum(axis=0) > 1.0, np.argmax(labour, axis=0), -1)
    e = np.asarray(mesh.edges)
    a, b = e[:, 0], e[:, 1]
    both = (land[a] > 0.5) & (land[b] > 0.5)
    dens = pop200 / (mass / 1e6)
    africa = (lonlat[:, 0] > -20) & (lonlat[:, 0] < 52) & (lonlat[:, 1] < 38) & (land > 0.05)
    every: set[int] = set()
    hard: set[int] = set()
    by: dict[str, Any] = {}
    for la in inputs.layers:
        if not la.name.startswith("crop_availability["):
            continue
        raw = np.asarray(layers[la.name].values(0.0, mesh.nodes))
        v = raw > 0.5
        flip = both & (v[a] != v[b]) & (dom[a] != dom[b])
        nodes = np.unique(np.r_[a[flip], b[flip]])
        every |= set(nodes.tolist())
        cut = flip & (np.abs(raw[a] - raw[b]) > 0.5)
        cut_nodes = np.unique(np.r_[a[cut], b[cut]])
        hard |= set(cut_nodes.tolist())
        da, db = dens[a[flip]], dens[b[flip]]
        ok = (da > 0) & (db > 0)
        by[la.name[len("crop_availability["):-1]] = {
            "nodes": len(nodes), "people": float(pop200[nodes].sum()),
            "hard_nodes": len(cut_nodes), "hard_people": float(pop200[cut_nodes].sum()),
            "median_step_decades": float(np.median(np.abs(np.log10(da[ok] / db[ok])))) if ok.any() else 0.0,
        }  # fmt: skip
    idx = np.array(sorted(every), dtype=np.intp)
    afr = idx[africa[idx]]
    hidx = np.array(sorted(hard), dtype=np.intp)
    hafr = hidx[africa[hidx]]
    return {
        "hard_nodes": len(hidx), "hard_people": float(pop200[hidx].sum()),
        "hard_share": float(pop200[hidx].sum() / pop200.sum()),
        "hard_africa_nodes": len(hafr), "hard_africa_people": float(pop200[hafr].sum()),
        "nodes": len(idx), "people": float(pop200[idx].sum()),
        "share": float(pop200[idx].sum() / pop200.sum()),
        "africa_nodes": len(afr), "africa_people": float(pop200[afr].sum()),
        "africa_share": float(pop200[afr].sum() / pop200[africa].sum()), "by_range": by,
    }  # fmt: skip


# ----------------------------------------------------------------------------- figures


def _coast(ax: Any, paths: DataPaths, radius: float) -> None:
    lines = load_vector(NaturalEarth().extract(paths, "coastline", (-180, -90, 180, 90)))
    for g in lines.geometries:
        for part in shapely.get_parts(g):
            c = shapely.get_coordinates(part)
            if len(c) < 2:
                continue
            xy = equal_earth(lonlat_to_unit(c), radius=radius) / 1e3
            jump = np.flatnonzero(np.abs(np.diff(c[:, 0])) > 180.0) + 1
            for seg in np.split(xy, jump):
                ax.plot(seg[:, 0], seg[:, 1], color="black", linewidth=0.2)


def figures(
    figs: Path, paths: DataPaths, mesh: Any, data: Mapping[str, Any], say: Callable[[str], None]
) -> list[str]:
    made: list[str] = []
    mass = data["mass"]

    def field_map(name: str, panels: list[tuple[str, NDArray[np.float64], dict[str, Any]]]) -> None:
        fig, axes = plt.subplots(
            len(panels), 1, figsize=(11, 5.6 * len(panels)), layout="constrained"
        )
        for ax, (title, values, kw) in zip(np.atleast_1d(axes), panels, strict=True):
            ax.set_aspect("equal")
            plot_field(MeshField(mesh, values), ax, **kw)
            _coast(ax, paths, mesh.radius)
            ax.set_title(title)
            ax.set_axis_off()
        fig.savefig(figs / name, dpi=110)
        plt.close(fig)
        made.append(str(figs / name))
        say(f"figure {name}")

    dens = LogNorm(1e-1, 3e2)
    # persons per km² of a node's whole area means nothing on a sea node (a small island's
    # people over a 290 km sea cell, drawn below the colour floor and smeared by the shading
    # into stars): blank the nodes under 5 % land (display only)
    km2 = np.where(data["land"] >= 0.05, mass / 1e6, np.inf)
    field_map(
        "g4_population_density.png",
        [
            ("HYDE 3.5 base, year 200 (persons/km²)", data["hyde200"] / km2,
             {"cmap": "magma", "norm": dens, "colorbar": "persons / km²"}),
            ("model, year 200, ensemble mean (persons/km²)", data["pop200"] / km2,
             {"cmap": "magma", "norm": dens, "colorbar": "persons / km²"}),
            ("model K* at year 0 (persons/km²)", data["kstar0"] / km2,
             {"cmap": "magma", "norm": dens, "colorbar": "persons / km²"}),
        ],
    )  # fmt: skip
    ratio = np.where(data["valid"], data["log_ratio"] / np.log(10.0), 0.0)
    kr = np.where(data["valid0"], data["log_kratio"] / np.log(10.0), 0.0)
    norm = TwoSlopeNorm(0.0, -1.5, 1.5)
    field_map(
        "g4_ratio.png",
        [
            ("log10(model / HYDE base), year 200 (nodes with HYDE >= 0.1/km²)", ratio,
             {"cmap": "RdBu_r", "norm": norm, "colorbar": "log10 ratio"}),
            ("log10(K* at 0 / HYDE base at 0)", kr,
             {"cmap": "RdBu_r", "norm": norm, "colorbar": "log10 ratio"}),
        ],
    )  # fmt: skip

    # livelihoods: the one with the most labour at each node (year 200, seed 0)
    names = data["names"]
    lab = data["labour200"]
    dom = np.where(lab.sum(axis=0) > 1.0, np.argmax(lab, axis=0), -1)
    xy = equal_earth(mesh.nodes, radius=mesh.radius) / 1e3
    fig, ax = plt.subplots(figsize=(12, 6.5), layout="constrained")
    ax.set_aspect("equal")
    ax.set_axis_off()
    for k, n in enumerate(names):
        m = dom == k
        if m.any():
            ax.scatter(xy[m, 0], xy[m, 1], s=2.2, c=PALETTE.get(n, "k"), label=n, linewidths=0)
    _coast(ax, paths, mesh.radius)
    ax.legend(markerscale=6, loc="lower left", fontsize=8, ncols=2)
    ax.set_title("livelihood with the most labour, year 200 (seed 0)")
    fig.savefig(figs / "g4_livelihoods.png", dpi=130)
    plt.close(fig)
    made.append(str(figs / "g4_livelihoods.png"))

    # regional bars
    regions = data["regions"]
    order = [r for r in region_order() if r in regions and regions[r]["hyde_base"]["200"] >= 1e5]
    fig, ax = plt.subplots(figsize=(13, 6.5), layout="constrained")
    x = np.arange(len(order))
    w = 0.2
    hb = np.array([regions[r]["hyde_base"]["200"] for r in order]) / 1e6
    hl = np.array([regions[r]["hyde_lower"]["200"] for r in order]) / 1e6
    hu = np.array([regions[r]["hyde_upper"]["200"] for r in order]) / 1e6
    h0 = np.array([regions[r]["hyde_base"]["0"] for r in order]) / 1e6
    k0 = np.array([regions[r]["kstar0"]["median"] for r in order]) / 1e6
    m2 = np.array([regions[r]["pop200"]["median"] for r in order]) / 1e6
    m2lo = np.array([regions[r]["pop200"]["p5"] for r in order]) / 1e6
    m2hi = np.array([regions[r]["pop200"]["p95"] for r in order]) / 1e6
    ax.bar(x - 1.5 * w, h0, w, color="#bdbdbd", label="HYDE base, 0")
    ax.bar(x - 0.5 * w, hb, w, color="#636363", label="HYDE base, 200 (lower-upper)")
    ax.errorbar(x - 0.5 * w, hb, yerr=[hb - hl, hu - hb], fmt="none", ecolor="black", lw=0.8)
    ax.bar(x + 0.5 * w, k0, w, color="#9ecae1", label="model K*, 0")
    ax.bar(x + 1.5 * w, m2, w, color="#3182bd", label="model, 200 (members 5-95 %)")
    ax.errorbar(x + 1.5 * w, m2, yerr=[m2 - m2lo, m2hi - m2], fmt="none", ecolor="black", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylabel("persons (millions)")
    ax.set_xticks(x, order, rotation=60, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    ax.set_title("population by region: HYDE 3.5 and the model (not fitted)")
    fig.savefig(figs / "g4_regions.png", dpi=120)
    plt.close(fig)
    made.append(str(figs / "g4_regions.png"))

    # world series
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for s in data["series"]:
        ax.plot(data["series_t"], np.asarray(s) / 1e6, color="#3182bd", lw=0.6, alpha=0.6)
    hy = data["hyde_world"]
    for y in YEARS:
        ky = str(int(y))
        ax.errorbar([y], [hy["base"][ky] / 1e6],
                    yerr=[[(hy["base"][ky] - hy["lower"][ky]) / 1e6], [(hy["upper"][ky] - hy["base"][ky]) / 1e6]],
                    fmt="o", color="black", capsize=3)  # fmt: skip
    ax.plot([], [], color="#3182bd", label="model members")
    ax.plot([], [], "o", color="black", label="HYDE base (lower-upper)")
    ax.set_xlabel("year CE")
    ax.set_ylabel("world population (millions)")
    ax.legend(fontsize=8)
    fig.savefig(figs / "g4_world.png", dpi=130)
    plt.close(fig)
    made.append(str(figs / "g4_world.png"))
    return made


# ----------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--ranges", choices=("rules", "boxes"), default="rules")
    args = ap.parse_args()
    paths = DataPaths.default()
    out = args.out or paths.cache_dir("runs", "g4")
    out.mkdir(parents=True, exist_ok=True)
    figs = paths.cache_dir("figures")
    figs.mkdir(parents=True, exist_ok=True)
    say = say_factory(time.perf_counter())
    summary_path = out / "summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    inputs = world_inputs(ranges=args.ranges)
    area = inputs.area
    mesh = area.mesh
    say(f"inputs: {mesh.n_nodes} nodes, {len(inputs.cities.ids)} cities")
    if not args.analyse_only:
        summary["diagnostic"] = diagnostic_member(out, say, args.ranges)
        say(f"diagnostic member: {summary['diagnostic']['seconds']:.1f}s")
        summary["ensemble"] = ensemble(out, args.n, args.workers, say, args.ranges)
        say(f"ensemble wall time {summary['ensemble']['wall_seconds']:.0f}s")

    # -- the comparison ------------------------------------------------------------------
    lonlat = unit_to_lonlat(mesh.nodes)
    labels = node_regions(lonlat, paths)
    mass = lumped_mass_vector(mesh)
    land = np.clip(np.nan_to_num(area.layers[LAND_FRACTION.name].values(0.0, mesh.nodes)), 0, 1)
    hyde: dict[str, NDArray[np.float64]] = {}
    for variant, layer in (("base", "population_density"), ("lower", POPULATION_LOWER),
                           ("upper", POPULATION_UPPER)):  # fmt: skip
        for y in YEARS:
            rho = np.nan_to_num(np.asarray(area.layers[layer].values(y, mesh.nodes)))
            hyde[f"{variant}@{int(y)}"] = np.clip(rho, 0.0, None) * mass
    members = load_members(out)
    say(f"{len(members)} members")
    regions: dict[str, Any] = {}
    reg_vals: dict[str, dict[str, list[float]]] = {
        r: {"kstar0": [], "pop100": [], "pop200": []} for r in region_order()
    }
    world_vals: dict[str, list[float]] = {"kstar0": [], "pop100": [], "pop200": []}
    for s in members:
        for key, (var, t) in (("kstar0", ("carrying_capacity", 0.5)),
                              ("pop100", ("population", 100.5)),
                              ("pop200", ("population", 200.5))):  # fmt: skip
            v = np.asarray(s[(var, t)], dtype=np.float64)
            world_vals[key].append(float(v.sum()))
            for r, x in per_region(v, labels).items():
                reg_vals[r][key].append(x)
    for r in region_order():
        row: dict[str, Any] = {"nodes": int((labels == r).sum())}
        for variant in ("base", "lower", "upper"):
            row[f"hyde_{variant}"] = {
                str(int(y)): float(hyde[f"{variant}@{int(y)}"][labels == r].sum()) for y in YEARS
            }
        for key in ("kstar0", "pop100", "pop200"):
            row[key] = quantiles(reg_vals[r][key])
        base = row["hyde_base"]
        row["ratio_kstar0_hyde0"] = row["kstar0"]["median"] / max(base["0"], 1.0)
        row["ratio_100"] = row["pop100"]["median"] / max(base["100"], 1.0)
        row["ratio_200"] = row["pop200"]["median"] / max(base["200"], 1.0)
        row["growth_model_0_200"] = row["pop200"]["median"] / max(base["0"], 1.0)
        row["growth_hyde_0_200"] = base["200"] / max(base["0"], 1.0)
        regions[r] = row
    hyde_world = {
        v: {str(int(y)): float(hyde[f"{v}@{int(y)}"].sum()) for y in YEARS}
        for v in ("base", "lower", "upper")
    }
    world = {k: quantiles(v) for k, v in world_vals.items()}

    # the diagnostic member: livelihoods, K* by livelihood, cultivated area
    diag = np.load(out / "diagnostic.npz")
    names = summary["diagnostic"]["names"]
    days = diag["labour_days"]
    work = summary["diagnostic"]["work_days"]
    crop_c = np.clip(
        np.nan_to_num(area.layers[CROPLAND_FRACTION.name].values(0.0, mesh.nodes)), 0, 1
    )
    hyde_crop = np.minimum(crop_c, land) * mass
    cultivated: dict[str, Any] = {}
    by_livelihood: dict[str, Any] = {}
    for y in YEARS:
        tag = str(int(y))
        lab, ref, out_k = diag[f"labour@{tag}"], diag[f"reference@{tag}"], diag[f"output@{tag}"]
        cap = diag[f"capacity@{tag}"]
        crops = np.isfinite(days)
        area_k = np.where(
            crops[:, None], ref * work * 1e4 / np.where(crops, days, 1.0)[:, None], 0.0
        )
        worked = np.where(ref > 0, area_k * np.minimum(1.0, lab / np.where(ref > 0, ref, 1.0)), 0.0)
        cult = worked.sum(axis=0)
        cultivated[tag] = {
            "world": float(cult.sum() / max(hyde_crop.sum(), 1.0)),
            "regions": {r: float(cult[labels == r].sum() / max(hyde_crop[labels == r].sum(), 1.0))
                        for r in region_order() if hyde_crop[labels == r].sum() > 1e9},
        }  # fmt: skip
        tot = out_k.sum(axis=0)
        share = np.where(tot > 0, out_k / np.where(tot > 0, tot, 1.0), 0.0)
        by_livelihood[tag] = {
            n: {"labour": float(lab[k].sum()), "kstar": float((cap * share[k]).sum())}
            for k, n in enumerate(names)
        }
    cultivated["world"] = cultivated["0"]["world"]
    # density by livelihood (K* at 0, seed 0): crops per km² worked, the others per km²
    # of land where they hold the most labour
    lab0 = diag["labour@0"]
    dom = np.where(lab0.sum(axis=0) > 1.0, np.argmax(lab0, axis=0), -1)
    land_km2 = land * mass / 1e6
    kstar0_mean = np.mean([s[("carrying_capacity", 0.5)] for s in members], axis=0)
    density: dict[str, Any] = {}
    ref0, out0, cap0 = diag["reference@0"], diag["output@0"], diag["capacity@0"]
    need = summary["diagnostic"]["need"]
    for k, n in enumerate(names):
        if np.isfinite(days[k]):
            area_k = ref0[k] * work * 1e4 / days[k]
            worked = area_k * np.minimum(1.0, lab0[k] / np.where(ref0[k] > 0, ref0[k], 1.0))
            km2_worked = float(worked.sum() / 1e6)
            if km2_worked > 1e3:  # persons fed by the net harvest (at the need) per km² worked
                density[n] = {"per": "km² worked (net harvest / need)", "km2": km2_worked,
                              "median": float(out0[k].sum() / need / km2_worked)}  # fmt: skip
            continue
        m = (dom == k) & (land > 0.5) & (land_km2 > 1.0)
        if m.sum() >= 5:
            d = cap0[m] / land_km2[m]
            density[n] = {"per": "km² of land where it leads", "nodes": int(m.sum()),
                          **{q: float(np.percentile(d, p)) for q, p in
                             (("p10", 10), ("median", 50), ("p90", 90))}}  # fmt: skip
    ranges = {"hunter": (0.005, 0.5), "pastoral": (0.1, 20.0), "transhumant": (0.1, 20.0),
              "rain": (20.0, 400.0), "millet": (20.0, 400.0), "roots": (20.0, 400.0),
              "milpa": (20.0, 400.0), "andean": (20.0, 400.0), "stream": (50.0, 1500.0),
              "qanat": (50.0, 1500.0), "canal": (100.0, 1500.0),
              "paddy": (100.0, 1500.0)}  # fmt: skip
    density_checks = [(n, ranges[n], d) for n, d in density.items() if n in ranges]

    # food-ratio clamps of the vital rates
    pop200m = np.mean([s[("population", 200.5)] for s in members], axis=0)
    fr200 = np.mean([s[("food_ratio", 200.5)] for s in members], axis=0)
    w = pop200m / max(pop200m.sum(), 1.0)
    clamps = {"share_sat_200": float(w[fr200 >= 1.5].sum()),
              "share_floor_200": float(w[fr200 <= 0.2].sum())}  # fmt: skip

    # artefacts: ratio and growth by stratum (land nodes with HYDE >= 0.1 / km²)
    pop0m = np.mean([s[("population", 0.5)] for s in members], axis=0)
    km2 = mass / 1e6
    valid = (land > 0.05) & (hyde["base@200"] / km2 >= 0.1) & (pop200m > 0)
    log_ratio = np.where(
        valid, np.log(np.maximum(pop200m, 1e-9) / np.maximum(hyde["base@200"], 1e-9)), 0.0
    )
    valid0 = (land > 0.05) & (hyde["base@0"] / km2 >= 0.1) & (kstar0_mean > 0)
    log_kratio = np.where(
        valid0, np.log(np.maximum(kstar0_mean, 1e-9) / np.maximum(hyde["base@0"], 1e-9)), 0.0
    )
    pop_ok = (land > 0.05) & (pop0m > 100.0) & (hyde["base@200"] > 100.0)
    growth = np.where(pop_ok, np.log(np.maximum(pop200m, 1e-9) / np.maximum(pop0m, 1e-9)), 0.0)
    lr_all = np.where(
        pop_ok, np.log(np.maximum(pop200m, 1e-9) / np.maximum(hyde["base@200"], 1e-9)), 0.0
    )
    arte = artefacts(mesh, lonlat, land, lr_all, growth, pop_ok)
    sea_people = at_sea(inputs, land, pop0m, kstar0_mean, pop200m, mass)
    edges = range_edges(inputs, land, lonlat, diag["labour@200"], pop200m, mass)

    ctx = {"out": out, "hyde": {"world": hyde_world}, "world": world, "regions": regions,
           "density_checks": density_checks, "cultivated": cultivated,
           "food_ratio_clamps": clamps, "artefacts": arte, "sea": sea_people,
           "range_edges": edges}  # fmt: skip
    items = checklist(ctx, members)
    summary.update(
        {
            "hyde_world": hyde_world,
            "world": world,
            "regions": regions,
            "cultivated": cultivated,
            "by_livelihood": by_livelihood,
            "density": density,
            "food_ratio_clamps": clamps,
            "artefacts": arte,
            "sea": sea_people,
            "range_edges": edges,
            "checklist": items,
        }
    )
    # series of the world total
    series_t = [t - 0.5 for t in SNAP]
    series = [[float(np.sum(s[("population", t)])) for t in SNAP] for s in members]
    data = {
        "mass": mass, "land": land, "hyde200": hyde["base@200"], "pop200": pop200m, "kstar0": kstar0_mean,
        "valid": valid, "log_ratio": log_ratio, "valid0": valid0, "log_kratio": log_kratio,
        "names": names, "labour200": diag["labour@200"], "regions": regions,
        "series": series, "series_t": series_t, "hyde_world": hyde_world,
    }  # fmt: skip
    summary["figures"] = figures(figs, paths, mesh, data, say)
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True, default=float) + "\n")
    # print the tables
    print("\nworld (M): HYDE base/lower/upper and the model (median, 5-95 %)")
    for y, key in ((0, "kstar0"), (100, "pop100"), (200, "pop200")):
        ks = str(y)
        print(f"  {y:>3}  HYDE {hyde_world['base'][ks] / 1e6:7.1f} [{hyde_world['lower'][ks] / 1e6:6.1f}-"
              f"{hyde_world['upper'][ks] / 1e6:6.1f}]  model {'K*' if y == 0 else 'P '} "
              f"{world[key]['median'] / 1e6:7.1f} [{world[key]['p5'] / 1e6:6.1f}-{world[key]['p95'] / 1e6:6.1f}]")  # fmt: skip
    print(
        "\nregions (M): HYDE base 0 / 100 / 200 [lower-upper at 200]; model K*0 / P100 / P200; ratios"
    )
    for r in region_order():
        row = regions[r]
        if row["hyde_base"]["200"] < 1e5 and row["pop200"]["median"] < 1e5:
            continue
        b = row["hyde_base"]
        print(f"  {r:<30} {b['0'] / 1e6:7.2f} {b['100'] / 1e6:7.2f} {b['200'] / 1e6:7.2f} "
              f"[{row['hyde_lower']['200'] / 1e6:6.2f}-{row['hyde_upper']['200'] / 1e6:6.2f}]  "
              f"{row['kstar0']['median'] / 1e6:7.2f} {row['pop100']['median'] / 1e6:7.2f} "
              f"{row['pop200']['median'] / 1e6:7.2f}  K*/H0 {row['ratio_kstar0_hyde0']:5.2f} "
              f"P200/H200 {row['ratio_200']:5.2f}")  # fmt: skip
    print("\nchecklist")
    for it in items:
        mark = {True: "PASS", False: "FAIL", None: "diag"}[it["pass"]]
        print(
            f"  [{mark}] {it['group']}: {it['item']}: {json.dumps(it['value'], default=float)[:200]}"
        )
    print(f"\nwrote {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
