"""P7-4 synthetic trials of the crop knowledge (``docs/p7-agri.md`` §5): does knowledge
follow the people's flows, and what does the model make of a farming front?

    uv run python scripts/p7_agri.py [--out data/cache/runs/p7a-trial] [--years 4000] [--seeds 3]

**Not a P7 run and not a calibration.** Planar meshes at 100 km spacing, one uniform
climate (18 °C, 550 mm: winter cereals grow everywhere), a cropland fraction of 0.1
everywhere (a stand-in: P7 has no cropland input yet, ``docs/p7-agri.md`` §6), foragers
at the start at 0.1 persons/km² (the hunters' capacity is lower: they settle within
decades), the systems of ``WorldBaseline`` (production with the global livelihoods and
the crop knowledge, demography, local exchange and migration with their flows) and one
centre (wheat known at ``x <= 150 km`` from year 0). Three worlds:

- ``strip``: 60 x 4 nodes (6,000 km), nothing in the way. The front's speed is the slope
  of the distance on the arrival year (least squares over the nodes reached, the centre
  excluded).
- ``gap``: 20 x 6 nodes with a sea (land fraction 0) between the lower and the upper
  half up to 1,000 km and land beyond: the upper half is reached around the end of the
  sea, so its arrival grows with the path, not the straight distance. The sea is not
  walked (a ``movement_cost`` of 10⁶ per metre on it, as P7's routing removes the sea
  arcs); ``--sea-passable`` leaves it at the land cost, so migration may cross it.
- ``desert``: the strip with a band at 1,000-1,300 km too dry for wheat (100 mm):
  foragers live there, nobody farms, so nobody carries the crop across.

Each with the local exchange's one-way and net flows (``CropKnowledgeParams.exchange``)
and ``I_min`` 1 (the design's 【仮置】) and 0. Writes ``summary.json``.
"""

from __future__ import annotations

import argparse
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


def build(
    world_kind: str, exchange: str, i_min: float, seed: int, years: int, sea_walls: bool = True
) -> Any:
    from eranshahr.data.domestication import DomesticationCentre
    from eranshahr.engine import Simulation
    from eranshahr.layers import ConstantLayer, LayerSet
    from eranshahr.mesh.fields import MeshFieldLayer
    from eranshahr.mesh.spec import rectangle_mesh
    from eranshahr.state.world import World
    from eranshahr.systems import (
        CropKnowledge,
        CropKnowledgeParams,
        DemographySystem,
        LocalExchange,
        LocalExchangeParams,
        Migration,
        MigrationParams,
        ProductionSystem,
    )
    from eranshahr.systems.common import POPULATION
    from scenarios.world import WorldBaseline

    nx, ny = (20, 6) if world_kind == "gap" else (60, 4)
    mesh = rectangle_mesh((0.0, 0.0, nx * H, ny * H), nx, ny)
    xy = np.asarray(mesh.nodes)[:, :2]
    land = np.ones(mesh.n_nodes)
    prc = np.full(mesh.n_nodes, 550.0)
    if world_kind == "gap":
        sea = (np.abs(xy[:, 1] - 3 * H) < 0.6 * H) & (xy[:, 0] < 10 * H)
        land[sea] = 0.0
    if world_kind == "desert":
        prc[(xy[:, 0] >= 10 * H) & (xy[:, 0] <= 13 * H)] = 100.0

    def field(name: str, v: np.ndarray) -> Any:
        return MeshFieldLayer(name, mesh, [0.0], v[None, :], extrapolate="clamp")

    extra = []
    if world_kind == "gap" and sea_walls:  # the sea is not walked (as P7's routing)
        extra.append(field("movement_cost", np.where(land > 0, 1.0, 1e6)))
    layers = LayerSet.of(
        *extra,
        ConstantLayer("temperature", 18.0),
        field("precipitation", prc),
        ConstantLayer("cropland_fraction", 0.1),
        ConstantLayer("irrigated_fraction", 0.0),
        field("land_fraction", land),
        ConstantLayer("elevation", 200.0),
    )
    world = World(mesh, layers, {}, ())
    sp = WorldBaseline(None).system_params({})
    import dataclasses

    prod = dataclasses.replace(sp["production"], crop_knowledge=True)
    lower = 2.5 * H if world_kind == "gap" else 1e12
    centre = DomesticationCentre(
        "winter_cereals", "trial", ((-1.0, -1.0), (1.5 * H, -1.0), (1.5 * H, lower),
                                    (-1.0, lower)),
        "trial", 1950.0, (1950.0, 1950.0), None, ("trial",), "要確認",
    )  # fmt: skip
    systems = [
        ProductionSystem(prod),
        DemographySystem(sp["demography"]),
        LocalExchange(dataclasses.replace(sp["local_exchange"], record_flows=True)),
        Migration(dataclasses.replace(sp["migration"], record_flows=True)),
        CropKnowledge(CropKnowledgeParams(centres=(centre,), exchange=exchange, inflow_min=i_min)),
    ]
    assert isinstance(sp["local_exchange"], LocalExchangeParams)
    assert isinstance(sp["migration"], MigrationParams)
    pop0 = DENSITY * np.asarray(world.mass) * land
    sim = Simulation(world, systems, t0=0.0, t1=float(years), seed=seed,
                     initial={POPULATION: pop0})  # fmt: skip
    return sim, xy, land, prc


def analyse(
    world_kind: str, sim: Any, xy: np.ndarray, land: np.ndarray, prc: np.ndarray
) -> dict[str, Any]:
    from eranshahr.systems.common import LABOUR_SHARES

    kc = sim.state["known_crops"].value
    k = kc.index("winter_cereals")
    since = kc.since[:, k]
    known = kc.known[:, k]
    x = xy[:, 0] / 1e3
    y = xy[:, 1] / 1e3
    z4 = sim.recorder.rows("crop_knowledge_z4")
    mig = sim.recorder.rows("migration")
    out: dict[str, Any] = {
        "known_nodes": int(known.sum()),
        "max_x_known_km": float(x[known].max()),
        "z4_labour_max": max(r["labour"] for r in z4),
        "z4_early_max": max(r["early"] for r in z4),
        "migrants_total": float(sum(r["migrants"] for r in mig)),
    }
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    shares = np.asarray(sim.state[LABOUR_SHARES].value)
    out["rain_share_known_mean"] = float(shares[known, names.index("rain")].mean())
    centre = x <= 150.0
    if world_kind == "gap":
        centre = centre & (y <= 250.0)
    reached = known & ~centre & (land > 0)
    if reached.sum() >= 3:
        a, _b = np.polyfit(since[reached], x[reached], 1)
        out["front_speed_km_per_yr"] = float(a)
        out["arrival_by_100km"] = {
            str(int(xx)): float(np.nanmin(np.where(np.isclose(x, xx) & known, since, np.nan)))
            for xx in np.unique(x[reached])[::5]
        }
    if world_kind == "gap":
        upper = (y >= 400.0) & (land > 0)
        lower = (y <= 200.0) & (land > 0)
        near = x <= 400.0

        def first(mask: np.ndarray) -> float | None:
            hit = mask & known
            return float(np.nanmin(since[hit])) if hit.any() else None

        out["gap_lower_near_first"] = first(lower & near & ~centre)
        out["gap_upper_near_first"] = first(upper & near)
        out["gap_upper_near_known"] = int((upper & near & known).sum())
        out["gap_end_first"] = first(x >= 1000.0)
    if world_kind == "desert":
        out["beyond_desert_known"] = int((known & (x > 1300.0)).sum())
        out["desert_known"] = int((known & (prc < 200)).sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/cache/runs/p7a-trial")
    ap.add_argument("--years", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--worlds", nargs="+", default=["strip", "gap", "desert"])
    ap.add_argument("--sea-passable", action="store_true", help="gap: migration may cross")
    ap.add_argument(
        "--defaults", action="store_true", help="only the system's defaults (exchange, I_min)"
    )
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"years": a.years, "runs": []}
    from eranshahr.engine.system import param
    from eranshahr.systems import CropKnowledgeParams

    d = CropKnowledgeParams()
    exchanges = (d.exchange,) if a.defaults else ("one_way", "net")
    i_mins = (param(d.inflow_min),) if a.defaults else (1.0, 0.0)
    for world_kind in a.worlds:
        for exchange in exchanges:
            for i_min in i_mins:
                for seed in range(a.seeds):
                    t = time.perf_counter()
                    sim, xy, land, prc = build(
                        world_kind, exchange, i_min, seed, a.years, not a.sea_passable
                    )
                    sim.run()
                    row = {"world": world_kind, "exchange": exchange, "i_min": i_min, "seed": seed,
                           "wall_s": time.perf_counter() - t}  # fmt: skip
                    row.update(analyse(world_kind, sim, xy, land, prc))
                    res["runs"].append(row)
                    print(json.dumps(row), flush=True)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
