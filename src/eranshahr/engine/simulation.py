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

**The routing graph through time.** The graph depends on the terrain cost field (the
``movement_cost`` layer, or ``World.cost`` from the layers: precipitation, land fraction
and water depth, which follow the water levels) and on the layers the routing effects
declare (``Effect.routing_inputs``, e.g. the river flow). These change with time alone
(CHELSA's centuries, a lake level, a scenario override with a ``when``), so at every
instant the simulation compares them with their values when the graph was built: the
change metric of each is the ``graph_quantile`` quantile over the mesh nodes of ``|log(x
/ x_built)|``, and when one reaches ``log(1 + graph_change)`` the graph is rebuilt from
the values at that instant and a ``routing_graph`` event names what changed (with the
provenance of the inputs). ``graph_change=None`` never rebuilds by time.
Interventions, new features and effects rebuild it at once, as before. An effect may
also declare a **routing key** (``Effect.routing_key(t)``, P7: the sea-level step): when
any effect's key at an instant differs from its key when the graph was built, the graph
is rebuilt there (whatever ``graph_change``), with a ``routing_graph`` event naming the
effect. Effects without a key (all before P7) leave this path untouched.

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
from typing import Any, Final

import numpy as np

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.core.rng import RngStreams
from eranshahr.engine.events import Cause, EventLog, EventRecorder
from eranshahr.engine.identity import input_identity
from eranshahr.engine.interventions import (
    BorderIntervention,
    Intervention,
    LayerIntervention,
    StateIntervention,
)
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
from eranshahr.features.base import (
    EffectContext,
    apply_effects_and_inputs,
    apply_routing_effects,
)
from eranshahr.layers.base import Sample
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import MOVEMENT_COST
from eranshahr.mesh.fields import MeshField
from eranshahr.space.routing import RoutingGraph
from eranshahr.state.borders import POLITY_STATE
from eranshahr.state.variables import NodalProvenance, StateVar, merge
from eranshahr.state.world import World

__all__ = ["RunInfo", "Simulation"]

_SAMPLE_CACHE = 64
POLITIES_FEATURE: Final = "polities"
"""The feature name effects declare in ``feature_inputs`` to be re-applied when borders
change."""
_TERRAIN_INPUTS: Final = ("elevation", "land_fraction", "precipitation", "water_depth")
"""The layers behind ``World.cost`` (``TerrainCost``), named in rebuild events."""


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
                    new, old = getattr(q, f.name), getattr(p, f.name)
                    if isinstance(new, tuple):
                        for i, (a, b) in enumerate(zip(new, old, strict=True)):
                            if a is b:
                                continue
                            if dataclasses.is_dataclass(a) and not isinstance(a, type):
                                key = getattr(a, "name", None)
                                key = key if isinstance(key, str) else str(i)
                                for g in dataclasses.fields(a):
                                    x, y = getattr(a, g.name), getattr(b, g.name)
                                    if x is not y:
                                        drawn[f"{system.name}.{f.name}[{key}].{g.name}"] = float(x)
                            else:
                                drawn[f"{system.name}.{f.name}[{i}]"] = float(a)
                    elif new != old:
                        drawn[f"{system.name}.{f.name}"] = float(new)
                system = copy.copy(system)
                system.params = q  # type: ignore[attr-defined]
        out.append(system)
    return tuple(out), drawn


def _qualname(obj: Any) -> str:
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


_RUN_FILES: Final = ("run.json", "events.parquet", "events.json", "snapshots.npz")


def _clear_run_outputs(out: Path, *, refuse: bool) -> None:
    """Make ``out`` free of an earlier run's outputs (:meth:`Simulation.write`)."""
    run_json = out / "run.json"
    legacy = [out / n for n in _RUN_FILES[1:]] + sorted(out.glob("*.parquet"))
    if not run_json.exists():
        found = [p.name for p in legacy if p.exists()]
        if found:
            raise FileExistsError(
                f"{out} holds run outputs without a run.json ({', '.join(found[:5])}); "
                "write to a new directory"
            )
        return
    if refuse:
        raise FileExistsError(f"{out} already holds a run's outputs (existing='refuse')")
    listed = json.loads(run_json.read_text(encoding="utf-8")).get("files")
    old = [out / str(n) for n in listed] if listed is not None else [*legacy, run_json]
    for p in old:
        if p.parent == out and p.is_file():
            p.unlink()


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
        graph_change: float | None = 0.2,
        graph_quantile: float = 0.99,
        info: RunInfo | None = None,
    ) -> None:
        if not (math.isfinite(t0) and math.isfinite(t1) and t0 < t1):
            raise ValueError(f"need finite t0 < t1, got {t0}, {t1}")
        self.world = world
        self._input_world = world
        """The world the run starts from (``run.json``'s ``inputs``; interventions are listed
        apart)."""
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
        for s in self.systems:
            for table, spec in s.tables.items():
                self.recorder.declare(table, spec, by=s.name)
        self.snapshot_variables = tuple(snapshot_variables)
        self._snapshot_times = sorted({float(t) for t in snapshot_times})
        self.snapshots: dict[tuple[str, float], Any] = {}
        self.effects_every_step = effects_every_step
        self.graph_rings = int(graph_rings)
        """Long arcs of the routing graph (``RoutingGraph.from_mesh(cost, rings=...)``):
        2 by default (cheapest paths within a few % of the straight line); 1 for edge
        arcs only. Local exchange always uses the edge arcs only."""
        if graph_change is not None and not (math.isfinite(graph_change) and graph_change > 0):
            raise ValueError(f"graph_change must be positive or None, got {graph_change}")
        if not 0.0 < graph_quantile <= 1.0:
            raise ValueError(f"graph_quantile must be in (0, 1], got {graph_quantile}")
        self.graph_change = graph_change
        """Relative change of the routing graph's inputs that rebuilds it (module
        docstring; ``None``: only on world changes). Default 0.2: a fifth of the cost at
        1% of the nodes."""
        self.graph_quantile = float(graph_quantile)
        self.graph_builds: list[tuple[float, str]] = []
        """Each build of the routing graph: its instant and why (``"start"``, ``"world"``
        or the inputs whose change triggered it)."""
        self.graph_seconds: list[float] = []
        """Wall time of each build in :attr:`graph_builds` (s)."""
        self.now = self.scheduler.first_time()
        self.timings: dict[str, float] = {s.name: 0.0 for s in self.systems}
        self.timings["environment"] = 0.0
        self._started = False
        self._env_world: World | None = None
        self._env_t = math.nan
        self._layers: LayerSet = world.layers
        self._graph: RoutingGraph | None = None
        self._graph_t = math.nan
        self._graph_inputs: dict[str, Any] = {}
        self._graph_why = "start"
        self._graph_keys: dict[str, Any] = {}
        """The effects' routing keys when the graph was built (only effects with a key)."""
        self._routing_seen: dict[str, Any] = {}
        """The routing effects' inputs as their hooks see them (``apply_effects_and_inputs``)."""
        self._effect_ctx: EffectContext | None = None
        self._env_polities: Any = None
        self._reads_key: Any = None
        self._reads_polities = False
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
            self._watch_graph(t)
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
        # layer and state interventions at the start shape what the systems initialise
        # from; border interventions go to the border system, which initialising resets,
        # so they wait for the first step (the loop applies them before any system runs)
        self._apply_interventions(t, systems_ready=False)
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
            isinstance(raw, np.ndarray) and raw.ndim >= 1 and len(raw) == len(prov)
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

    def _apply_interventions(self, t: float, *, systems_ready: bool = True) -> None:
        """Apply the interventions due at ``t``, in time order (same time: the order they
        were given). ``systems_ready=False`` (before the systems initialise): border
        interventions stay pending, in their order, for the next call."""
        waiting: list[Intervention] = []
        while self._pending and self._pending[0].t <= t + TIME_TOL:
            iv = self._pending.pop(0)
            if not systems_ready and isinstance(iv, BorderIntervention):
                waiting.append(iv)
                continue
            self.applied.append(iv)
            if isinstance(iv, LayerIntervention):
                self.world = replace(
                    self.world, layers=self.world.layers.override(iv.layer, iv.override)
                )
                nodes: Any = ()
            elif isinstance(iv, BorderIntervention):
                takers = [s for s in self.systems if hasattr(s, "accept_border_intervention")]
                if not takers:
                    raise ValueError(
                        f"border intervention {iv.name!r}: the run has no border system"
                    )
                for s in takers:
                    s.accept_border_intervention(iv)
                nodes = ()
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
        self._pending[:0] = waiting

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

    def _polity_state(self) -> Any:
        """The current border state (``state.borders.POLITY_STATE``), if any."""
        var = self.state.get(POLITY_STATE)
        return None if var is None else var.value

    def _effects_read_polities(self) -> bool:
        """Whether an effect of the world reads the borders: it declares ``"polities"``
        in ``feature_inputs``, or declares nothing (``None``: possibly any feature)."""
        from eranshahr.features.base import load_effects

        key = self.world.effects
        if self._reads_key is not key:
            self._reads_key = key
            self._reads_polities = any(
                e.feature_inputs is None or POLITIES_FEATURE in e.feature_inputs
                for e in load_effects(key)
            )
        return self._reads_polities

    def _environment(self, t: float) -> None:
        polities = self._polity_state()
        borders_moved = (
            polities is not self._env_polities
            and bool(self.world.effects)
            and self._effects_read_polities()
        )
        if (
            self._env_world is self.world
            and not borders_moved
            and not (self.effects_every_step and self._env_t != t)
        ):
            return
        start = time.perf_counter()
        world = self.world
        ctx = EffectContext(
            t,
            world.mesh,
            dict(world.features),
            world.layers,
            rng=self.streams,
            polity_state=polities,
        )
        if world.effects:
            self._layers, self._routing_seen = apply_effects_and_inputs(world.effects, ctx)
        else:
            self._layers, self._routing_seen = world.layers, {}
        self._effect_ctx = ctx
        if (
            self._env_world is None
            or self._env_world.features is not world.features
            or (self._env_world.effects != world.effects)
            or self.effects_every_step
            or self._env_world.layers is not world.layers
            or borders_moved
        ):
            if self._graph is not None:
                self._graph_why = "world" if self._env_world is not world else "polities"
            self._graph = None
        self._env_world = world
        self._env_polities = polities
        self._env_t = t
        self._samples.clear()
        self.timings["environment"] += time.perf_counter() - start

    def _restore_environment(self) -> None:
        """After :func:`~eranshahr.engine.checkpoint.load_checkpoint`: the effective layers
        of the saved environment instant, without touching the restored graph."""
        world = self.world
        t = self._env_t
        ctx = EffectContext(
            t,
            world.mesh,
            dict(world.features),
            world.layers,
            rng=self.streams,
            polity_state=self._env_polities,
        )
        if world.effects:
            self._layers, self._routing_seen = apply_effects_and_inputs(world.effects, ctx)
        else:
            self._layers, self._routing_seen = world.layers, {}
        self._effect_ctx = ctx
        self._env_world = world
        self._samples.clear()

    def save_checkpoint(
        self, path: str | Path, conditions: Mapping[str, Any] | None = None
    ) -> Path:
        """:func:`~eranshahr.engine.checkpoint.save_checkpoint` (``conditions``: the
        caller's run conditions, checked on resume)."""
        from eranshahr.engine.checkpoint import save_checkpoint

        return save_checkpoint(self, path, conditions)

    def load_checkpoint(
        self, path: str | Path, conditions: Mapping[str, Any] | None = None
    ) -> Simulation:
        """:func:`~eranshahr.engine.checkpoint.load_checkpoint` into this fresh run
        (refused if the run conditions differ)."""
        from eranshahr.engine.checkpoint import load_checkpoint

        return load_checkpoint(self, path, conditions)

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
            t = self.now if self._started else self._env_t
            cost = self._cost_field(t)
            graph = RoutingGraph.from_mesh(cost, rings=self.graph_rings)
            if world.effects:
                assert self._effect_ctx is not None
                ctx = self._effect_ctx
                if ctx.t != t:  # rebuilt with time: the routing effects read the inputs now
                    ctx = EffectContext(
                        t,
                        mesh,
                        dict(world.features),
                        world.layers,
                        rng=self.streams,
                        polity_state=ctx.polity_state,
                    )
                graph = apply_routing_effects(world.effects, graph, ctx)
            self._graph = graph
            self._graph_t = t
            self._graph_inputs = self._graph_input_values(t, cost)
            self._graph_keys = self._routing_keys(t)
            self.graph_builds.append((t, self._graph_why))
            self.graph_seconds.append(time.perf_counter() - start)
            self.timings["environment"] += time.perf_counter() - start
        return self._graph

    def _cost_field(self, t: float) -> MeshField:
        """The terrain cost field at ``t`` (see :meth:`graph`)."""
        world = self.world
        mesh = world.mesh
        layers = self._layers
        if MOVEMENT_COST.name in layers:
            return MeshField(mesh, layers[MOVEMENT_COST.name].values(t, mesh.sample_points))
        if world.cost is not None:
            return world.cost.field(mesh, layers, t)
        return MeshField(mesh, np.ones(mesh.n_nodes))

    def _graph_input_values(self, t: float, cost: MeshField | None = None) -> dict[str, Any]:
        """Log values of the graph's inputs at ``t`` at the mesh nodes: the cost field
        (``"movement_cost"``) and the routing effects' input layers, each as the effect's
        routing hook sees it (with the overrides of the effects before it)."""
        mesh = self.world.mesh
        c = self._cost_field(t) if cost is None else cost
        out = {MOVEMENT_COST.name: np.log(np.maximum(np.asarray(c.values, float), 1e-300))}
        for name, layer in self._routing_seen.items():
            v = np.asarray(layer.values(t, mesh.sample_points), dtype=np.float64)
            out[name] = np.log(np.maximum(v, 1e-6))
        return out

    def _routing_keys(self, t: float) -> dict[str, Any]:
        """The routing keys of the world's effect objects that declare one at ``t``."""
        from eranshahr.features.base import Effect

        out: dict[str, Any] = {}
        for e in self.world.effects:
            if isinstance(e, Effect):
                k = e.routing_key(t)
                if k is not None:
                    out[e.name] = k
        return out

    def _watch_graph(self, t: float) -> None:
        """Rebuild the graph at ``t`` when its inputs changed enough since it was built,
        or an effect's routing key changed (module docstring); log why."""
        if self._graph is not None and self._graph_keys:
            self._environment(t)
            if self._graph is None:  # the world changed: rebuilt anyway
                return
            start = time.perf_counter()
            keys = self._routing_keys(t)
            changed = sorted(n for n in set(keys) | set(self._graph_keys)
                             if keys.get(n) != self._graph_keys.get(n))  # fmt: skip
            self.timings["environment"] += time.perf_counter() - start
            if changed:
                self.log.add(
                    t,
                    "engine",
                    "routing_graph",
                    "routing graph rebuilt because the routing key of "
                    + ", ".join(
                        f"{n} changed ({self._graph_keys.get(n)!r} -> {keys.get(n)!r})"
                        for n in changed
                    )
                    + f" since {self._graph_t:g}",
                )
                self._graph = None
                self._graph_why = "+".join(f"key:{n}" for n in changed)
                return
        if self._graph is None or self.graph_change is None or not self._graph_inputs:
            return
        self._environment(t)
        if self._graph is None:  # the world changed: rebuilt anyway
            return
        start = time.perf_counter()
        now = self._graph_input_values(t)
        limit = math.log1p(self.graph_change)
        metric = {
            name: float(np.quantile(np.abs(now[name] - old), self.graph_quantile))
            for name, old in self._graph_inputs.items()
            if name in now
        }
        self.timings["environment"] += time.perf_counter() - start
        over = [name for name, m in metric.items() if m >= limit]
        if not over:
            return
        self._log_rebuild(t, metric, over)
        self._graph = None
        self._graph_why = "+".join(over)

    def _log_rebuild(self, t: float, metric: Mapping[str, float], over: Sequence[str]) -> None:
        """The ``routing_graph`` event: the change of each input (as a relative change at
        the quantile) and the provenance of the layers behind the cost and the inputs."""
        mesh = self.world.mesh
        layers = self._layers
        probe = mesh.sample_points[:: max(1, mesh.n_nodes // 64)]
        causes = []
        for name, m in metric.items():
            behind: list[str] = [name]
            if name == MOVEMENT_COST.name and name not in layers:
                behind = [n for n in _TERRAIN_INPUTS if n in layers]
            prov: dict[Provenance, None] = {}
            for n in behind:
                seen = self._routing_seen[n] if n in self._routing_seen else layers[n]
                for p in seen.sample(t, probe).provenances:
                    prov.setdefault(p, None)
            causes.append(
                Cause(
                    name,
                    math.expm1(m),
                    "1",
                    f"relative change at the {self.graph_quantile:g} quantile of the nodes "
                    f"since {self._graph_t:g}"
                    + (f" (inputs: {', '.join(behind)})" if behind != [name] else ""),
                    tuple(prov),
                )
            )
        self.log.add(
            t,
            "engine",
            "routing_graph",
            f"routing graph rebuilt because {', '.join(over)} changed by "
            + ", ".join(f"{math.expm1(metric[n]):.0%}" for n in over)
            + f" (threshold {self.graph_change:.0%}) since {self._graph_t:g}",
            causes=tuple(causes),
        )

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
        sample = self._layers[layer].sample(t, mesh.sample_points)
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
            streams=self.streams,
            system=system.name,
        )

    # -- results -----------------------------------------------------------------------

    def timings_text(self) -> str:
        """Wall time spent per system and on the environment (effects, routing graph)."""
        return ", ".join(f"{k} {v:.1f} s" for k, v in sorted(self.timings.items()))

    def write(self, directory: str | Path, *, existing: str = "replace") -> dict[str, Path]:
        """Write the outputs under ``directory``: ``<table>.parquet`` per table,
        ``events.parquet`` (flat), ``events.json`` (structured: ``EventLog.to_records``),
        ``snapshots.npz`` and ``run.json`` (the run's identity, systems, order,
        interventions, timings and the files written).

        A directory holds one run's outputs. ``existing``: what to do when it already
        holds a run's (review 2026-12-17: an earlier run's files mixed in): ``"replace"``
        (default) removes the earlier run's files first (those its ``run.json`` lists;
        written before the list: ``run.json``, ``events.*``, ``snapshots.npz`` and the
        ``*.parquet`` files); ``"refuse"`` raises ``FileExistsError``. Output-like files
        without a ``run.json`` are never removed (``FileExistsError``)."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        if existing not in ("replace", "refuse"):
            raise ValueError(f"existing must be 'replace' or 'refuse', got {existing!r}")
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        _clear_run_outputs(out, refuse=existing == "refuse")
        paths = dict(self.recorder.write_parquet(out))
        rows = self.log.rows()
        events = out / "events.parquet"
        if rows:
            pq.write_table(pa.Table.from_pylist(rows), events)
        else:
            pq.write_table(pa.table({"id": pa.array([], pa.int64())}), events)
        paths["events"] = events
        structured = out / "events.json"
        structured.write_text(json.dumps(self.log.to_records(), separators=(",", ":")))
        paths["events_json"] = structured
        if self.snapshots:
            paths["snapshots"] = write_snapshots(out / "snapshots.npz", self.snapshots)
        meta = {
            "scenario": self.info.scenario,
            "fingerprint": self.info.fingerprint,
            "seed": self.seed,
            "graph_rings": self.graph_rings,
            "graph_change": self.graph_change,
            "graph_builds": [{"t": t, "why": why} for t, why in self.graph_builds],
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
            "mesh": {
                "nodes": self.world.mesh.n_nodes,
                "triangles": self.world.mesh.n_triangles,
                "crs": self.world.mesh.crs,
                "fingerprint": self.world.mesh.fingerprint,
            },
            "timings_s": {k: round(v, 3) for k, v in sorted(self.timings.items())},
        }
        from eranshahr.analysis.ensemble import code_version  # analysis imports the engine

        # what the run read and how it was set up (F5; review 2026-12-17)
        meta["inputs"] = input_identity(self._input_world, self.t0, self.t1)
        meta["code"] = code_version()
        meta["settings"] = {
            "effects": [
                {"name": getattr(e, "name", str(e)), "type": _qualname(e)}
                for e in self._input_world.effects
            ],
            "effects_every_step": self.effects_every_step,
            "graph_quantile": self.graph_quantile,
            "snapshot_times": list(self._snapshot_times),
            "snapshot_variables": list(self.snapshot_variables),
        }
        run_json = out / "run.json"
        meta["files"] = sorted({p.name for p in paths.values()} | {run_json.name})
        run_json.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        paths["run"] = run_json
        return paths
