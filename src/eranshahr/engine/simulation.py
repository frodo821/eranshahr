"""Running systems over time on a world: the engine's main loop.

A :class:`Simulation` owns a :class:`~eranshahr.state.world.World`, the systems (ordered
and timed by :class:`~eranshahr.engine.scheduler.Scheduler`), the state, the event log,
the output tables and the snapshots. :meth:`Simulation.run` advances instant by instant:

1. apply the interventions due (their time ``<=`` the instant), logging each;
2. take the snapshots due (the state *before* the instant's runs);
3. run the systems due at the instant, in order. Each gets a
   :class:`~eranshahr.engine.system.SystemContext` with the **effective layers** (the
   world's layers with the effects' overrides, ``apply_effects``), the **routing
   graph** (terrain cost graph through the routing effects, ``apply_routing_effects``;
   built on first use), its declared state, its own random stream and the log; its
   returned outputs become the new state values.

Effects are re-applied whenever the world changes (an intervention on a layer, new
features); with ``effects_every_step=True`` they are re-applied at every instant
(needed only for effects whose choice of overrides depends on ``ctx.t`` itself: the
override functions always receive the sampling time). The routing graph is rebuilt
with them.

``run(until=...)`` stops before the instant ``until``, so a run can be paused, given a
runtime intervention (:meth:`intervene`) and resumed; the result is the same as when
the intervention is given before the start.

Determinism: the only randomness is the systems' streams
(``RngStreams(seed).stream("system", name)``, one persistent generator per system), the
draws of uncertain system parameters (``("param", "<system>.<field>")``, made once at
construction) and the effects' context streams; no clock, no set order, no hash
randomisation.
"""

from __future__ import annotations

import json
import math
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.core.rng import RngStreams
from eranshahr.engine.events import Cause, EventLog, EventRecorder
from eranshahr.engine.interventions import Intervention, LayerIntervention, StateIntervention
from eranshahr.engine.output import TableRecorder, write_snapshots
from eranshahr.engine.scheduler import TIME_TOL, Scheduler
from eranshahr.engine.system import (
    StateView,
    System,
    SystemContext,
    Update,
    load_systems,
    realize_params,
)
from eranshahr.features.base import EffectContext, apply_effects, apply_routing_effects
from eranshahr.layers.base import Sample
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import MOVEMENT_COST
from eranshahr.mesh.fields import MeshField
from eranshahr.space.routing import RoutingGraph
from eranshahr.state.variables import NodalProvenance, StateVar, merge
from eranshahr.state.world import World

__all__ = ["RunInfo", "Simulation"]

_SAMPLE_CACHE = 64


@dataclass(frozen=True)
class RunInfo:
    """What identifies a run: the scenario (qualified name and fingerprint), the seed
    and the realised scenario parameters."""

    scenario: str = ""
    fingerprint: str = ""
    seed: int = 0
    params: Mapping[str, float] | None = None


def _realize_systems(
    systems: Sequence[System], streams: RngStreams
) -> tuple[tuple[System, ...], dict[str, float]]:
    """Systems whose ``params`` dataclass holds uncertain values, copied with the values
    drawn (``realize_params``, prefix the system name); and the drawn values by
    ``"<system>.<field>"``."""
    import copy
    import dataclasses

    out: list[System] = []
    drawn: dict[str, float] = {}
    for system in systems:
        p = getattr(system, "params", None)
        if p is not None and dataclasses.is_dataclass(p) and not isinstance(p, type):
            q = realize_params(p, streams, system.name)
            if q is not p:
                for f in dataclasses.fields(q):
                    if getattr(q, f.name) != getattr(p, f.name):
                        drawn[f"{system.name}.{f.name}"] = float(getattr(q, f.name))
                system = copy.copy(system)
                system.params = q  # type: ignore[attr-defined]
        out.append(system)
    return tuple(out), drawn


class Simulation:
    """One run (see the module docstring).

    ``initial``: state at ``t0`` by name (a :class:`StateVar`, an :class:`Update` or a
    plain value; plain values get the provenance ``model:initial``). ``t1``: the run
    covers ``[t0, t1)``; instants at or after ``t1`` are not run. ``snapshot_times`` and
    ``snapshot_variables``: which nodal variables to copy when.
    """

    def __init__(
        self,
        world: World,
        systems: Iterable[System | str],
        *,
        t0: float,
        t1: float,
        seed: int = 0,
        initial: Mapping[str, Any] | None = None,
        interventions: Iterable[Intervention] = (),
        params: Mapping[str, float] | None = None,
        snapshot_times: Iterable[float] = (),
        snapshot_variables: Sequence[str] = (),
        effects_every_step: bool = False,
        graph_rings: int = 2,
        info: RunInfo | None = None,
    ) -> None:
        if not (math.isfinite(t0) and math.isfinite(t1) and t0 < t1):
            raise ValueError(f"need finite t0 < t1, got {t0}, {t1}")
        self.world = world
        self.t0, self.t1 = float(t0), float(t1)
        self.seed = int(seed)
        self.streams = RngStreams(self.seed)
        self.systems, drawn = _realize_systems(load_systems(systems), self.streams)
        self.scheduler = Scheduler(self.systems, self.t0)
        self.params: Mapping[str, float] = {**dict(params or {}), **drawn}
        self.info = info or RunInfo(seed=self.seed, params=self.params)
        self._rngs = {s.name: self.streams.stream("system", s.name) for s in self.systems}
        self.state: dict[str, StateVar] = {}
        for name, value in (initial or {}).items():
            self.state[name] = self._as_var(name, value, self.t0, "initial", None)
        self._pending: list[Intervention] = sorted(interventions, key=lambda iv: iv.t)
        self.applied: list[Intervention] = []
        self.applied_at: list[float] = []
        """The instant each of :attr:`applied` was applied (its own time rounded up to the
        next instant the run visits)."""
        self.log = EventLog()
        self.recorder = TableRecorder()
        self.snapshot_variables = tuple(snapshot_variables)
        self._snapshot_times = sorted({float(t) for t in snapshot_times})
        self.snapshots: dict[tuple[str, float], Any] = {}
        self.effects_every_step = effects_every_step
        self.graph_rings = int(graph_rings)
        """Long arcs of the routing graph (``RoutingGraph.from_mesh(cost, rings=...)``):
        2 by default (cheapest paths within a few % of the straight line); 1 for edge
        arcs only. Local exchange always uses the edge arcs only."""
        self.now = self.scheduler.first_time()
        self.timings: dict[str, float] = {s.name: 0.0 for s in self.systems}
        self.timings["environment"] = 0.0
        self._started = False
        self._env_world: World | None = None
        self._env_t = math.nan
        self._layers: LayerSet = world.layers
        self._graph: RoutingGraph | None = None
        self._graph_t = math.nan
        self._effect_ctx: EffectContext | None = None
        self._samples: OrderedDict[tuple[str, float], Sample] = OrderedDict()

    # -- running -----------------------------------------------------------------------

    @property
    def finished(self) -> bool:
        return self.now >= self.t1 - TIME_TOL

    def run(self, until: float | None = None) -> Simulation:
        """Run every instant before ``until`` (default: to the end). Returns ``self``."""
        end = self.t1 if until is None else min(float(until), self.t1)
        self._start()
        while self.now < end - TIME_TOL:
            t = self.now
            self._apply_interventions(t)
            self._take_snapshots(t)
            for system in self.scheduler.due(t):
                self._run_system(system, t)
            self.now = self.scheduler.next_time(t)
        if self.finished:
            self._take_snapshots(self.t1 + TIME_TOL)
        return self

    def intervene(self, intervention: Intervention) -> None:
        """Insert a runtime intervention (its time must not be before the next instant
        to run)."""
        if self._started and intervention.t < self.now - TIME_TOL:
            raise ValueError(
                f"intervention at {intervention.t} is in the past (the run is at {self.now})"
            )
        self._pending.append(intervention)
        self._pending.sort(key=lambda iv: iv.t)

    def _start(self) -> None:
        if self._started:
            return
        self._started = True
        t = self.t0
        self._apply_interventions(t)
        for system in self.scheduler.systems:
            ctx = self._context(system, t)
            out = system.initialize(ctx)
            self._store(system, t, out)
        order = {s.name: k for k, s in enumerate(self.scheduler.systems)}
        missing = []
        for system in self.scheduler.systems:
            for name in (*system.inputs, *system.lagged):
                if name in self.state:
                    continue
                first = any(
                    name in w.outputs
                    and (
                        w.offset < system.offset - TIME_TOL
                        or (
                            abs(w.offset - system.offset) <= TIME_TOL
                            and order[w.name] < order[system.name]
                        )
                    )
                    for w in self.scheduler.systems
                )
                if not first:
                    missing.append(f"{system.name!r} reads {name!r}")
        if missing:
            raise KeyError(
                "state with no initial value and no writer before its first read: "
                + "; ".join(missing)
            )

    def _run_system(self, system: System, t: float) -> None:
        start = time.perf_counter()
        ctx = self._context(system, t)
        out = system.run(ctx)
        self._store(system, t, out)
        self.timings[system.name] += time.perf_counter() - start

    def _store(self, system: System, t: float, out: Mapping[str, Any]) -> None:
        for name in sorted(out):
            if name not in system.outputs:
                raise ValueError(
                    f"system {system.name!r} returned {name!r}, which is not among its "
                    f"outputs {list(system.outputs)}"
                )
            self.state[name] = self._as_var(name, out[name], t, system.name, self.state.get(name))

    def _as_var(
        self, name: str, value: Any, t: float, writer: str, previous: StateVar | None
    ) -> StateVar:
        if isinstance(value, StateVar):
            return StateVar(name, value.value, value.t, value.writer, value.provenance)
        given = value.provenance if isinstance(value, Update) else None
        raw = value.value if isinstance(value, Update) else value
        source = Source(SourceKind.MODEL, writer)
        prov: Provenance | NodalProvenance | None = given
        if prov is None and previous is not None:
            prov = previous.provenance
        if isinstance(prov, NodalProvenance) and not (
            isinstance(raw, np.ndarray) and raw.ndim == 1 and len(raw) == len(prov)
        ):
            if given is not None:
                raise ValueError(f"state {name!r}: nodal provenance does not match the value")
            prov = None
        if prov is None:
            prov = Provenance.of(source)
        elif isinstance(prov, NodalProvenance):
            prov = prov.with_source(source)
        else:
            prov = merge(prov, Provenance.of(source))
        return StateVar(name, raw, t, writer, prov)

    # -- interventions and snapshots ---------------------------------------------------------

    def _apply_interventions(self, t: float) -> None:
        while self._pending and self._pending[0].t <= t + TIME_TOL:
            iv = self._pending.pop(0)
            self.applied.append(iv)
            if isinstance(iv, LayerIntervention):
                self.world = replace(
                    self.world, layers=self.world.layers.override(iv.layer, iv.override)
                )
                nodes: Any = ()
            else:
                nodes = self._apply_state_intervention(iv, t)
            self.applied_at.append(t)
            self.log.add(
                t,
                "engine",
                "intervention",
                f"{iv.name}: {iv.describe()}"
                + ("" if abs(iv.t - t) <= TIME_TOL else f" (scheduled for {iv.t:g})"),
                nodes=nodes,
                causes=(
                    Cause(iv.name, None, "", iv.describe(), (Provenance.of(iv.source),)),
                    Cause("scheduled_time", float(iv.t), "yr", "the intervention's own time"),
                ),
            )

    def _apply_state_intervention(self, iv: StateIntervention, t: float) -> Any:
        old = self.state.get(iv.variable)
        if old is None:
            raise KeyError(f"intervention {iv.name!r}: no state {iv.variable!r}")
        new = iv.fn(old.value)
        prov = old.provenance
        nodes: Any = ()
        if isinstance(new, np.ndarray) and new.ndim == 1:
            n = len(new)
            if isinstance(prov, NodalProvenance):
                nodal = prov
            else:
                nodal = NodalProvenance.uniform(n, prov or Provenance.of(iv.source))
            where = None if iv.where is None else np.asarray(iv.where, dtype=np.intp)
            prov = nodal.with_source(iv.source, where)
            nodes = np.arange(n) if where is None else where
        else:
            base = prov if isinstance(prov, Provenance) else None
            prov = merge(base, Provenance.of(iv.source)) if base else Provenance.of(iv.source)
        self.state[iv.variable] = StateVar(iv.variable, new, t, iv.name, prov)
        return nodes

    def _take_snapshots(self, t: float) -> None:
        while self._snapshot_times and self._snapshot_times[0] <= t + TIME_TOL:
            ts = self._snapshot_times.pop(0)
            for var in self.snapshot_variables:
                if var in self.state:
                    self.snapshots[(var, ts)] = np.array(self.state[var].value)

    # -- environment -------------------------------------------------------------------

    def _environment(self, t: float) -> None:
        if self._env_world is self.world and not (self.effects_every_step and self._env_t != t):
            return
        start = time.perf_counter()
        world = self.world
        ctx = EffectContext(t, world.mesh, dict(world.features), world.layers, rng=self.streams)
        self._layers = apply_effects(world.effects, ctx) if world.effects else world.layers
        self._effect_ctx = ctx
        if (
            self._env_world is None
            or self._env_world.features is not world.features
            or (self._env_world.effects != world.effects)
            or self.effects_every_step
            or self._env_world.layers is not world.layers
        ):
            self._graph = None
        self._env_world = world
        self._env_t = t
        self._samples.clear()
        self.timings["environment"] += time.perf_counter() - start

    def graph(self) -> RoutingGraph:
        """The routing graph of the current world: the terrain cost (the effective
        ``movement_cost`` layer if present, else ``World.cost`` from the effective layers,
        else 1 per metre) with long arcs up to :attr:`graph_rings` edges apart
        (``RoutingGraph.from_mesh``), through the routing effects.

        The graph is built from the layers **at the instant the current world came into
        force**: the start, or the instant an intervention (or new features/effects)
        replaced the world. A layer intervention on ``movement_cost`` or on the inputs of
        the terrain cost (elevation, land fraction, precipitation) therefore changes the
        graph from the instant it is applied. Changes of the layers with time alone
        (CHELSA's centuries, a scenario override with a ``when``) do not rebuild it
        (the rivers effect alone takes seconds), unless ``effects_every_step``."""
        self._environment(self.now)
        if self._graph is None:
            start = time.perf_counter()
            world = self.world
            mesh = world.mesh
            t = self._env_t
            layers = self._layers
            if MOVEMENT_COST.name in layers:
                cost = MeshField(mesh, layers[MOVEMENT_COST.name].values(t, mesh.nodes))
            elif world.cost is not None:
                cost = world.cost.field(mesh, layers, t)
            else:
                cost = MeshField(mesh, np.ones(mesh.n_nodes))
            graph = RoutingGraph.from_mesh(cost, rings=self.graph_rings)
            if world.effects:
                assert self._effect_ctx is not None
                graph = apply_routing_effects(world.effects, graph, self._effect_ctx)
            self._graph = graph
            self._graph_t = t
            self.timings["environment"] += time.perf_counter() - start
        return self._graph

    @property
    def layers(self) -> LayerSet:
        """The effective layers (world layers with effects) at the current instant."""
        self._environment(self.now)
        return self._layers

    def _sample(self, layer: str, t: float) -> Sample:
        key = (layer, t)
        hit = self._samples.get(key)
        if hit is not None:
            self._samples.move_to_end(key)
            return hit
        mesh = self.world.mesh
        sample = self._layers[layer].sample(t, mesh.nodes)
        self._samples[key] = sample
        if len(self._samples) > _SAMPLE_CACHE:
            self._samples.popitem(last=False)
        return sample

    def _context(self, system: System, t: float) -> SystemContext:
        self._environment(t)
        allowed = (*system.inputs, *system.lagged, *system.optional, *system.outputs)

        def record(table: str, row: Mapping[str, Any]) -> None:
            self.recorder.record(table, {"t": t, **row})

        return SystemContext(
            t=t,
            dt=system.step,
            t0=self.t0,
            world=self.world,
            layers=self._layers,
            graph=self.graph,
            state=StateView(self.state, allowed, system.name),
            rng=self._rngs[system.name],
            log=EventRecorder(self.log, system.name, t),
            params=self.params,
            record=record,
            sample=self._sample,
        )

    # -- results -----------------------------------------------------------------------

    def timings_text(self) -> str:
        """Wall time spent per system and on the environment (effects, routing graph)."""
        return ", ".join(f"{k} {v:.1f} s" for k, v in sorted(self.timings.items()))

    def write(self, directory: str | Path) -> dict[str, Path]:
        """Write the outputs under ``directory``: ``<table>.parquet`` per table,
        ``events.parquet``, ``snapshots.npz`` and ``run.json`` (the run's identity,
        systems, order, interventions and timings)."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        paths = dict(self.recorder.write_parquet(out))
        rows = self.log.rows()
        events = out / "events.parquet"
        if rows:
            pq.write_table(pa.Table.from_pylist(rows), events)
        else:
            pq.write_table(pa.table({"id": pa.array([], pa.int64())}), events)
        paths["events"] = events
        if self.snapshots:
            paths["snapshots"] = write_snapshots(out / "snapshots.npz", self.snapshots)
        meta = {
            "scenario": self.info.scenario,
            "fingerprint": self.info.fingerprint,
            "seed": self.seed,
            "graph_rings": self.graph_rings,
            "params": dict(sorted({**(self.info.params or {}), **self.params}.items())),
            "t0": self.t0,
            "t1": self.t1,
            "systems": [
                {"name": s.name, "step": s.step, "offset": s.offset, "describe": s.describe()}
                for s in self.scheduler.systems
            ],
            "order": [str(e) for e in self.scheduler.order.edges],
            "interventions": [
                {"t": iv.t, "applied_at": at, "name": iv.name, "describe": iv.describe()}
                for iv, at in zip(self.applied, self.applied_at, strict=True)
            ],
            "mesh": {"nodes": self.world.mesh.n_nodes, "triangles": self.world.mesh.n_triangles},
            "timings_s": {k: round(v, 3) for k, v in sorted(self.timings.items())},
        }
        run_json = out / "run.json"
        run_json.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        paths["run"] = run_json
        return paths
