"""Saving a running simulation and resuming it (P7-2, ``docs/p7-land.md`` §5): long runs
(P7: 120,000 years, hours) survive an interruption.

**What is saved** (:func:`save_checkpoint`): everything a :class:`Simulation` changes as it
runs: the instant, the state, the systems (their own memory: production's land memo,
the coast's step, ...) and the scheduler, the systems' random generators, the pending and
applied interventions, the event log, the output tables, the snapshots, the timings,
and the routing graph with the instant and inputs it was built from.

**What is not saved**: the static world: the world object, its mesh, layers, features,
effects, cost model, projection, data and atlas, the run's random streams (a function of
the seed) and whatever a system lists in ``checkpoint_static()`` (e.g. the era coast's
tables). The pickle refers to them by name (``persistent_id``); :func:`load_checkpoint`
binds those names to the static objects of a **fresh simulation built the same way**
(same scenario, inputs and seed), so references between the saved and the static parts
(a land memo pinning the world) stay the same objects. The effective layers (the world
with the effects' overrides) are recomputed at the saved environment instant, and the
routing graph is restored as saved (not rebuilt at the new instant), so a resumed run is
**bit-identical** to an uninterrupted one (tested). Caches kept outside the objects (the
weak-keyed tables of :func:`~eranshahr.systems.common.cached`) are not saved and are
recomputed on use: they are pure functions of their owners.

Limits: a checkpoint needs the run's world to be the world it started with (no
intervention replaced it); a world replaced by an intervention raises
``NotImplementedError``. The file is a pickle: load only checkpoints you wrote.
"""

from __future__ import annotations

import io
import os
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from eranshahr.engine.simulation import Simulation

__all__ = ["CHECKPOINT_VERSION", "load_checkpoint", "save_checkpoint", "static_objects"]

CHECKPOINT_VERSION: Final = 1

_SAVED: Final = (
    "now",
    "state",
    "systems",
    "scheduler",
    "_rngs",
    "_pending",
    "applied",
    "applied_at",
    "log",
    "recorder",
    "snapshots",
    "_snapshot_times",
    "timings",
    "graph_builds",
    "graph_seconds",
    "_graph",
    "_graph_t",
    "_graph_inputs",
    "_graph_why",
    "_graph_keys",
    "_env_t",
    "_env_polities",
    "_started",
    "params",
)


def static_objects(sim: Simulation) -> dict[str, object]:
    """The static objects of ``sim`` by name (module docstring)."""
    w = sim.world
    out: dict[str, object] = {
        "world": w,
        "mesh": w.mesh,
        "layers": w.layers,
        "features": w.features,
        "effects": w.effects,
        "cost": w.cost,
        "projection": w.projection,
        "data": w.data,
        "atlas": w.atlas,
        "streams": sim.streams,
    }
    for name in w.layers:
        out[f"layer:{name}"] = w.layers[name]
    for name, f in w.features.items():
        out[f"feature:{name}"] = f
    for k, e in enumerate(w.effects):
        out[f"effect:{k}"] = e
    for name, v in w.data.items():
        out[f"data:{name}"] = v
    for s in sim.systems:
        fn = getattr(s, "checkpoint_static", None)
        if fn is not None:
            for name, obj in fn().items():
                out[f"system:{s.name}:{name}"] = obj
    return {k: v for k, v in out.items() if v is not None}


class _Pickler(pickle.Pickler):
    def __init__(self, file: Any, static: Mapping[str, object]) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self._ids = {id(v): k for k, v in static.items()}
        self._keep = list(static.values())  # ids stay valid while pickling

    def persistent_id(self, obj: Any) -> Any:
        return self._ids.get(id(obj))


class _Unpickler(pickle.Unpickler):
    def __init__(self, file: Any, static: Mapping[str, object]) -> None:
        super().__init__(file)
        self._static = static

    def persistent_load(self, pid: Any) -> Any:
        try:
            return self._static[pid]
        except KeyError:
            raise pickle.UnpicklingError(
                f"the checkpoint refers to the static object {pid!r}, which the new "
                "simulation does not have (was it built the same way?)"
            ) from None


def save_checkpoint(sim: Simulation, path: str | os.PathLike[str]) -> Path:
    """Write ``sim``'s running state to ``path`` (atomically: a temporary file renamed)."""
    if sim.world is not sim._input_world:
        raise NotImplementedError("a checkpoint needs the world the run started with")
    payload = {
        "version": CHECKPOINT_VERSION,
        "seed": sim.seed,
        "t0": sim.t0,
        "t1": sim.t1,
        "systems_names": [s.name for s in sim.systems],
        "fields": {name: getattr(sim, name) for name in _SAVED},
    }
    buf = io.BytesIO()
    _Pickler(buf, static_objects(sim)).dump(payload)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, target)
    return target


def load_checkpoint(sim: Simulation, path: str | os.PathLike[str]) -> Simulation:
    """Resume ``path`` into ``sim``, a fresh simulation built the same way as the one
    saved and not yet run. Returns ``sim``."""
    if sim._started:
        raise ValueError("load a checkpoint into a fresh simulation (not yet run)")
    with open(path, "rb") as fh:
        payload = _Unpickler(fh, static_objects(sim)).load()
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"checkpoint version {payload.get('version')} != {CHECKPOINT_VERSION}")
    if (payload["seed"], payload["t0"], payload["t1"]) != (sim.seed, sim.t0, sim.t1):
        raise ValueError("the checkpoint is of another run (seed or period differ)")
    if payload["systems_names"] != [s.name for s in sim.systems]:
        raise ValueError("the checkpoint's systems differ from the simulation's")
    for name, value in payload["fields"].items():
        setattr(sim, name, value)
    sim._restore_environment()
    return sim
