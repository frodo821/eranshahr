"""P7-2 timing trial (``docs/p7-land.md`` §6): ``years`` one-year steps of the world
systems on the P7 mesh with the era coast from ``t0``, to measure the time per year and
the cost of the coast rebuilds and project a full -120 kyr -> 0 run.

    uv run python scripts/p7_land.py trial --t0 -21000 --years 100

**Not a model run.** A stand-in world: modern climate (CHELSA 0-200 CE; P7-1 brings the
past climate), no crops and no herds (every ``crop_availability`` 0, ``inhabited`` 1), no
rivers, no cities, foragers at 0.02 persons/km² on the habitable land at the start; the
systems of ``WorldBaseline`` (production with the global livelihoods, demography,
local exchange, migration) plus the coast (:class:`~eranshahr.sealevel.runtime.SeaLevelSystem`)
and the routing of the era coast (:class:`~eranshahr.sealevel.runtime.SeaCrossings`,
``TerrainCost(sea_passable=False)``). HYDE is not read.
"""

from __future__ import annotations

import dataclasses
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import s0_sealevel as s0  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402

DENSITY = 0.02e-6
"""Initial foragers (persons/m²) on the habitable land: 0.02 per km², the low end of the
ethnographic densities (Binford 2001, Kelly 2013); only a start for the timing."""
FULL_YEARS = 120_000


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def build(
    paths: DataPaths, t0: float, years: int, *, active: bool = False, africa: bool = False
) -> tuple[Any, dict[str, Any]]:
    import p7_land
    from eranshahr.data.crop_ranges import CROPS_1CE
    from eranshahr.data.world import GlobalDataConfig, build_global_products
    from eranshahr.data.world_area import (
        P7_WORLD,
        PRECIPITATION_COLDEST_QUARTER,
        PRECIPITATION_WARMEST_QUARTER,
        build_world_area,
    )
    from eranshahr.engine import Simulation
    from eranshahr.layers import ConstantLayer
    from eranshahr.layers.names import (
        CROPLAND_FRACTION,
        ELEVATION,
        IRRIGATED_FRACTION,
        LAND_FRACTION,
        PRECIPITATION,
        TEMPERATURE,
    )
    from eranshahr.sealevel.runtime import EraCoast, SeaCrossings, SeaLevelSystem, coast_layers
    from eranshahr.sealevel.tables import SeaLevelTable
    from eranshahr.space.cost import TerrainCost
    from eranshahr.state.world import World
    from eranshahr.systems import DemographySystem, LocalExchange, Migration, ProductionSystem
    from eranshahr.systems.common import POPULATION
    from eranshahr.systems.livelihoods_world import crop_layer
    from scenarios.world import WorldBaseline, summer_rain_layer

    info: dict[str, Any] = {}
    t = time.perf_counter()
    config = dataclasses.replace(
        P7_WORLD,
        layers=(
            ELEVATION.name,
            TEMPERATURE.name,
            PRECIPITATION.name,
            PRECIPITATION_WARMEST_QUARTER,
            PRECIPITATION_COLDEST_QUARTER,
            LAND_FRACTION.name,
        ),
    )
    products = build_global_products(
        paths, GlobalDataConfig(hyde_layers=()), missing="skip", progress=None
    )
    area = build_world_area(config, paths, missing="skip", products=products)
    mesh = area.mesh
    _m, mpath = s0.p7_mesh(paths)
    if area.mesh_path.stem != mpath.stem:
        raise RuntimeError(f"area mesh {area.mesh_path.stem} is not the P7 mesh {mpath.stem}")
    tpath, _ = s0.table_path(paths, mpath, 5)
    table = SeaLevelTable.load(tpath)
    ct, fish = p7_land.load_products(paths)
    coast = EraCoast(
        mesh,
        table,
        s0.curve(paths),
        crossings=ct,
        fishing=(np.asarray(fish["levels"]), np.asarray(fish["area"])),
    )
    info["inputs_s"] = time.perf_counter() - t
    layers = area.layers.with_layer(summer_rain_layer(area))
    for name in (CROPLAND_FRACTION.name, IRRIGATED_FRACTION.name):
        layers = layers.with_layer(ConstantLayer(name, 0.0))
    for crop in CROPS_1CE.crops:  # no crops, herds, fly or qanats; people may live anywhere
        layers = layers.with_layer(ConstantLayer(crop_layer(crop), float(crop == "inhabited")))
    for layer in coast_layers(coast):
        layers = layers.with_layer(layer)
    world = World(mesh, layers, {}, (SeaCrossings(coast),), cost=TerrainCost(sea_passable=False))
    sp = WorldBaseline(None).system_params({})
    systems = [
        SeaLevelSystem(coast),
        ProductionSystem(dataclasses.replace(sp["production"], active_nodes=active)),
        DemographySystem(sp["demography"]),
        LocalExchange(sp["local_exchange"]),
        Migration(sp["migration"]),
    ]
    hab = coast.habitable(t0)
    pop0 = DENSITY * hab * np.asarray(world.mass)
    if africa:  # people in East Africa only (the active-node measurement)
        from eranshahr.space.sphere import unit_to_lonlat

        ll = unit_to_lonlat(np.asarray(mesh.nodes))
        pop0 = np.where((ll[:, 0] > 25) & (ll[:, 0] < 45) & (np.abs(ll[:, 1]) < 15), pop0, 0.0)
    info["population0"] = float(pop0.sum())
    info["land_nodes0"] = int((hab > 0).sum())
    sim = Simulation(world, systems, t0=t0, t1=t0 + years, seed=0, initial={POPULATION: pop0})
    return sim, info


def run(
    paths: DataPaths,
    t0: float,
    years: int,
    out: str,
    *,
    active: bool = False,
    africa: bool = False,
) -> None:
    sim, info = build(paths, t0, years, active=active, africa=africa)
    coast = sim.world.effects[0].coast
    steps = [coast.step(t0 + k) for k in range(years + 1)]
    wall: list[float] = []
    t = time.perf_counter()
    while not sim.finished:
        a = time.perf_counter()
        sim.run(until=sim.now + 1.0)
        wall.append(time.perf_counter() - a)
    total = time.perf_counter() - t
    d = paths.cache_dir(f"runs/p7-land/{out}")
    d.mkdir(parents=True, exist_ok=True)
    a = time.perf_counter()
    ck = sim.save_checkpoint(d / "checkpoint.pkl")
    ck_s = time.perf_counter() - a
    from eranshahr.systems.common import POPULATION

    pop = np.asarray(sim.state[POPULATION].value)
    hab = coast.habitable(sim.now - 1.0)  # the last year run
    from eranshahr.sealevel.runtime import crossings_without_arcs, people_off_land

    g = sim.graph()
    k_end = coast.step(sim.now - 1.0)
    rebuild = [
        s for (tb, _w), s in zip(sim.graph_builds, sim.graph_seconds, strict=True) if tb > t0
    ]
    first_year = wall[0]
    rest = wall[1:]
    per_year = float(np.median(rest)) if rest else first_year
    n_change = len({*steps}) - 1
    rebuild_med = float(np.median(rebuild)) if rebuild else float("nan")
    # the full run: 120,000 one-year steps and one rebuild per 1 m step crossed
    crossings_full = 460  # S0: step crossings over -120 kyr -> 0 (docs/sea-level.md)
    no_rebuild = [w for k, w in enumerate(rest) if steps[k + 1] == steps[k]]
    base = float(np.mean(no_rebuild)) if no_rebuild else per_year
    with_rebuild = [w for k, w in enumerate(rest) if steps[k + 1] != steps[k]]
    excess = float(np.mean(with_rebuild)) - base if with_rebuild else float("nan")
    proj = FULL_YEARS * base + crossings_full * (excess if with_rebuild else 0.0)
    out_obj = {
        "t0": t0,
        "years": years,
        "sea_level_steps": sorted({*steps}),
        "step_changes": n_change,
        "wall_s": total,
        "first_year_s": first_year,
        "per_year_median_s": per_year,
        "per_year_mean_no_rebuild_s": base,
        "timings_s": dict(sim.timings),
        "graph_builds": sim.graph_builds,
        "graph_seconds": sim.graph_seconds,
        "rebuild_median_s": rebuild_med,
        "rebuild_year_excess_s": excess,
        "wall_per_year_s": wall,
        "active_nodes": active,
        "africa_only": africa,
        "checkpoint": {"bytes": ck.stat().st_size, "seconds": ck_s},
        "population": {"start": info["population0"], "end": float(pop.sum())},
        "z1_people_off_land": people_off_land(pop, hab),
        "z2_mesh_arcs_across": len(crossings_without_arcs(g, coast.components(k_end))),
        "crossing_arcs": len(g.arcs_labelled("sea.crossing")),
        "projection_full_run_h": proj / 3600.0,
        "projection_note": (
            "120,000 x mean year without a rebuild + 460 step crossings x the extra time of "
            "a year with a rebuild (graph, local-exchange edge costs, land potential); "
            "foragers only, modern climate, no polities"
        ),
        "rss_gb": _rss(),
        **{k: v for k, v in info.items() if k not in ("population0",)},
    }
    (d / "trial.json").write_text(json.dumps(out_obj, indent=1, default=float) + "\n")
    ck.unlink()  # the checkpoint was written for its size and time only
    print(json.dumps(out_obj, indent=1, default=float))
