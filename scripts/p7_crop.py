"""P7 cropland from farm labour (``docs/p7-crop.md``): a synthetic trial and one window
of the P7 scenario. Observations, nothing judged or tuned.

    uv run python scripts/p7_crop.py trial [--out data/cache/runs/p7crop-trial] [--years 2000]
    uv run python scripts/p7_crop.py window <out> [--t0 -7200 --t1 -4200]

**trial** (not a P7 run): P7-4's ``strip`` world (60 x 4 planar nodes at 100 km, one
uniform climate of 18 °C and 550 mm where winter cereals grow everywhere, foragers at
0.1 persons/km² at the start, the ``WorldBaseline`` systems with the crop knowledge and
one wheat centre at ``x <= 150 km`` from year 0) with the cropland of this stage in
place of P7-4's stand-in input of 0.1 everywhere. Variants: the default (three seeds),
the seed field 0.1 and 10 ha, the lags 10 and 50 years, and P7-4's fixed cropland 0.1
(the reference). Writes ``summary.json`` (series every 100 years).

**window**: the P7 scenario (``scenarios/p7.py``) with the crop knowledge and the
cropland on (``P7Farmers``), started at ``--t0`` with the model's own foraging ``K*`` on
every land node (not the design's start from Africa), one seed. **Provisional**: the
straits and Beyer's time mapping are being revised in another stage. Writes
``summary.json`` (series every 100 years: population, farm labour, cropland, known nodes
by key; and by region) and snapshots every 500 years.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

H = 100_000.0
DENSITY = 0.1e-6
EVERY = 100


# -- the synthetic trial -------------------------------------------------------------------


def build_trial(variant: str, seed: int, years: int) -> tuple[Any, Any]:
    from eranshahr.data.domestication import DomesticationCentre
    from eranshahr.engine import Simulation
    from eranshahr.layers import ConstantLayer, LayerSet
    from eranshahr.mesh.spec import rectangle_mesh
    from eranshahr.state.world import World
    from eranshahr.systems import (
        CropKnowledge,
        CropKnowledgeParams,
        DemographySystem,
        LocalExchange,
        Migration,
        ProductionSystem,
    )
    from eranshahr.systems.common import POPULATION
    from eranshahr.systems.cropland import CroplandParams
    from scenarios.world import WorldBaseline

    mesh = rectangle_mesh((0.0, 0.0, 60 * H, 4 * H), 60, 4)
    fixed = variant == "fixed0.1"
    layers = LayerSet.of(
        ConstantLayer("temperature", 18.0),
        ConstantLayer("precipitation", 550.0),
        ConstantLayer("cropland_fraction", 0.1 if fixed else 0.0),
        ConstantLayer("irrigated_fraction", 0.0),
        ConstantLayer("land_fraction", 1.0),
        ConstantLayer("elevation", 200.0),
    )
    world = World(mesh, layers, {}, ())
    sp = WorldBaseline(None).system_params({})
    cp = {
        "default": CroplandParams(),
        "seed0.1ha": CroplandParams(seed_area=1e3),
        "seed10ha": CroplandParams(seed_area=1e5),
        "lag10": CroplandParams(clearing_years=10.0, abandon_years=10.0),
        "lag50": CroplandParams(clearing_years=50.0, abandon_years=50.0),
        "arable": CroplandParams(water="arable"),
        "fixed0.1": None,
    }[variant]
    prod = dataclasses.replace(sp["production"], crop_knowledge=True, cropland=cp)
    centre = DomesticationCentre(
        "winter_cereals", "trial", ((-1.0, -1.0), (1.5 * H, -1.0), (1.5 * H, 1e12),
                                    (-1.0, 1e12)),
        "trial", 1950.0, (1950.0, 1950.0), None, ("trial",), "要確認",
    )  # fmt: skip
    systems = [
        ProductionSystem(prod),
        DemographySystem(sp["demography"]),
        LocalExchange(dataclasses.replace(sp["local_exchange"], record_flows=True)),
        Migration(dataclasses.replace(sp["migration"], record_flows=True)),
        CropKnowledge(CropKnowledgeParams(centres=(centre,))),
    ]
    pop0 = DENSITY * np.asarray(world.mass)
    sim = Simulation(world, systems, t0=0.0, t1=float(years), seed=seed,
                     initial={POPULATION: pop0})  # fmt: skip
    return sim, mesh


def observe(sim: Any, names: list[str], per_person: np.ndarray) -> dict[str, Any]:
    """The cropland, the farm persons by crop and the knowledge at the current time."""
    from eranshahr.systems.common import LABOUR_SHARES, POPULATION

    mass = np.asarray(sim.world.mass, dtype=np.float64)
    pop = np.asarray(sim.state[POPULATION].value, dtype=np.float64)
    shares = np.asarray(sim.state[LABOUR_SHARES].value, dtype=np.float64)
    farm = 0.9 * pop  # rural_nonfarm 0.1, no cities
    crops = per_person > 0
    herds = [names.index("pastoral"), names.index("transhumant")]
    crop_persons = (shares[:, crops] * farm[:, None]).sum(axis=0)
    out: dict[str, Any] = {
        "population": float(pop.sum()),
        "farm_crop_persons": float(crop_persons.sum()),
        "by_crop_persons": {
            n: float(v) for n, v in zip(np.array(names)[crops], crop_persons, strict=True) if v > 0
        },
        "herders": float((shares[:, herds] * farm[:, None]).sum()),
        "hunters": float((shares[:, names.index("hunter")] * farm).sum()),
    }
    if "cropland" in sim.state:
        c = np.asarray(sim.state["cropland"].value, dtype=np.float64)
        out["cropland_km2"] = float((c * mass).sum() / 1e6)
        out["cropland_max_share"] = float(c.max())
        out["ha_per_person"] = float((c * mass).sum() / 1e4 / max(pop.sum(), 1e-300))
        out["ha_per_crop_person"] = float((c * mass).sum() / 1e4 / max(crop_persons.sum(), 1e-300))
    return out


def run_trial(variant: str, seed: int, years: int) -> dict[str, Any]:
    from eranshahr.systems.cropland import area_per_person
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    days = np.array([np.nan if lv.labour_days is None else lv.labour_days
                     for lv in WORLD_LIVELIHOODS])  # fmt: skip
    per = area_per_person(days, 100.0)
    a = time.perf_counter()
    sim, mesh = build_trial(variant, seed, years)
    x = np.asarray(mesh.nodes)[:, 0] / 1e3
    series = {}
    for t in range(EVERY, years + 1, EVERY):
        sim.run(until=float(t))
        obs = observe(sim, names, per)
        kc = sim.state["known_crops"].value
        known = kc.known[:, kc.index("winter_cereals")]
        obs["known_nodes"] = int(known.sum())
        obs["front_km"] = float(x[known].max())
        series[str(t)] = obs
    kc = sim.state["known_crops"].value
    k = kc.index("winter_cereals")
    since, known = kc.since[:, k], kc.known[:, k]
    reached = known & (x > 150.0)
    out: dict[str, Any] = {"variant": variant, "seed": seed, "seconds": time.perf_counter() - a}
    if reached.sum() >= 3:
        out["front_speed_km_per_yr"] = float(np.polyfit(since[reached], x[reached], 1)[0])
    z4 = sim.recorder.rows("crop_knowledge_z4")
    out["z4_labour_max"] = max(r["labour"] for r in z4)
    out["z4_early_max"] = max(r["early"] for r in z4)
    out["land_recomputed"] = len(sim.systems[0].land_computed)
    out["series"] = series
    return out


def cmd_trial(args: argparse.Namespace) -> None:
    out = args.out
    if out.exists():
        raise SystemExit(f"{out} exists (new results go to a new directory)")
    out.mkdir(parents=True)
    runs = []
    plan = [("default", s) for s in range(3)] + [
        (v, 0) for v in ("seed0.1ha", "seed10ha", "lag10", "lag50", "fixed0.1")
    ]
    if args.variants:
        plan = [(v, s) for v in args.variants for s in range(args.seeds)]
    for variant, seed in plan:
        r = run_trial(variant, seed, args.years)
        last = r["series"][str(args.years)]
        print(f"{variant} seed {seed}: {r['seconds']:.0f}s, speed "
              f"{r.get('front_speed_km_per_yr', float('nan')):.2f} km/yr, front "
              f"{last['front_km']:.0f} km, cropland {last.get('cropland_km2', float('nan')):.0f}"
              f" km², crop persons {last['farm_crop_persons']:.3g}", flush=True)  # fmt: skip
        runs.append(r)
        (out / "summary.json").write_text(json.dumps({"years": args.years, "runs": runs},
                                                     indent=1) + "\n")  # fmt: skip


# -- the P7 window -------------------------------------------------------------------------


def cmd_window(args: argparse.Namespace) -> None:
    from eranshahr.data import DataPaths
    from eranshahr.systems.arrival import region_nodes
    from eranshahr.systems.cropland import area_per_person
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
    from p7_forage import load_inputs
    from scenarios.p7 import P7Farmers, simulate

    paths = DataPaths.default()
    out = paths.cache_dir("runs", args.out)
    if out.exists():
        raise SystemExit(f"{out} exists (new results go to a new directory)")
    out.mkdir(parents=True)
    a = time.perf_counter()
    inputs = load_inputs(paths)
    if args.subgrid:
        from scenarios.p7 import with_gentle_slopes

        inputs = with_gentle_slopes(inputs, paths)
    snaps = np.arange(args.t0, args.t1 + 0.5, 500.0).tolist()
    scenario: type[P7Farmers] = P7Farmers
    if args.water != "cropland":
        o = P7Farmers.options
        cp = dataclasses.replace(o.cropland, water=args.water)
        scenario = type("P7FarmersWater", (P7Farmers,),
                        {"options": dataclasses.replace(o, cropland=cp)})  # fmt: skip
    sim = simulate(inputs, scenario, seed=args.seed, t0=args.t0, t1=args.t1,
                   snapshot_times=snaps,
                   snapshot_variables=("population", "cropland", "labour_shares"))  # fmt: skip
    build_s = time.perf_counter() - a
    sc = sim.p7_scenario
    names = [lv.name for lv in WORLD_LIVELIHOODS]
    days = np.array([np.nan if lv.labour_days is None else lv.labour_days
                     for lv in WORLD_LIVELIHOODS])  # fmt: skip
    per = area_per_person(days, 100.0)
    regions = region_nodes(inputs.mesh)
    mass = np.asarray(sim.world.mass, dtype=np.float64)
    series: dict[str, Any] = {}
    walls = []
    meta = {
        "t0": args.t0,
        "t1": args.t1,
        "seed": args.seed,
        "start": vars(sc.start),
        "inputs": inputs.keys,
        "build_s": build_s,
        "subgrid": args.subgrid,
        "water": args.water,
        "provisional": "straits and Beyer time mapping under revision (another stage)",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    t = args.t0
    while not sim.finished:
        b = time.perf_counter()
        nxt = min(t + EVERY, args.t1)
        sim.run(until=nxt)
        walls.append((t, time.perf_counter() - b))
        t = nxt
        obs = observe(sim, names, per)
        pop = np.asarray(sim.state["population"].value, dtype=np.float64)
        crop = np.asarray(sim.state["cropland"].value, dtype=np.float64)
        shares = np.asarray(sim.state["labour_shares"].value, dtype=np.float64)
        crop_p = (shares[:, per > 0].sum(axis=1)) * 0.9 * pop
        kc = sim.state["known_crops"].value
        obs["known_nodes"] = {k: int(kc.known[:, i].sum()) for i, k in enumerate(kc.keys)}
        obs["regions"] = {
            r: {
                "population": float(pop[n].sum()),
                "farm_crop_persons": float(crop_p[n].sum()),
                "cropland_km2": float((crop[n] * mass[n]).sum() / 1e6),
            }
            for r, n in regions.items()
        }
        series[f"{t:g}"] = obs
        print(f"t={t:g} {walls[-1][1]:.1f}s pop {obs['population']:.4g} crop persons "
              f"{obs['farm_crop_persons']:.4g} cropland {obs['cropland_km2']:.4g} km²",
              flush=True)  # fmt: skip
        (out / "series.json").write_text(json.dumps(series, indent=1) + "\n")
    sim.write(out / "run")
    prod = next(s for s in sim.systems if s.name == "production")
    summary = {
        "meta": meta,
        "seconds_per_100y": [w[1] for w in walls],
        "seconds_total": float(sum(w[1] for w in walls)),
        "land_recomputed": len(prod.land_computed),
        "timings_s": dict(sim.timings),
        "series_every_100": series,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trial")
    t.add_argument("--out", type=Path, default=ROOT / "data/cache/runs/p7crop-trial")
    t.add_argument("--years", type=int, default=2000)
    t.add_argument("--variants", nargs="+", default=None, help="only these, --seeds each")
    t.add_argument("--seeds", type=int, default=3)
    w = sub.add_parser("window")
    w.add_argument("out")
    w.add_argument("--t0", type=float, default=-7200.0)
    w.add_argument("--t1", type=float, default=-4200.0)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--subgrid", action="store_true", help="gentle-slope share bounds the arable")
    w.add_argument("--water", choices=("cropland", "arable"), default="cropland")
    args = ap.parse_args()
    if args.cmd == "trial":
        cmd_trial(args)
    else:
        cmd_window(args)


if __name__ == "__main__":
    main()
