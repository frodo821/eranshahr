"""Systems: the replaceable models a run executes (production, demography, ...).

A :class:`System` declares what it reads and writes, how often it runs, and computes
new values of its outputs from a :class:`SystemContext`:

- ``inputs``: state variables it reads **at the current instant**. Every other system
  that writes one of them (and is due at the same instant) runs first;
- ``lagged``: state variables it reads as last written, without an ordering constraint
  (feedback loops: production reads the population demography wrote last year);
- ``optional``: lagged reads that may have no value (the system copes, e.g. no war
  pressure when no polity system runs); not checked at the start;
- ``outputs``: state variables it writes. :meth:`System.run` returns a mapping from
  some of these names to new values (``Update`` to attach provenance); returning an
  undeclared name, or reading an undeclared variable, is an error;
- ``after`` / ``before``: explicit ordering against other systems, if present (needed
  when several systems write the same variable);
- ``step`` (years) and ``offset``: the system runs at ``t0 + offset + k * step``; each
  run advances its process over ``[t, t + step)``;
- ``tables``: the output tables it writes (``ctx.record``) with their
  :class:`~eranshahr.engine.output.TableSpec` (key columns, value columns, and those where
  a missing row means 0), stored with the table so stored runs can be aggregated.

The engine (:mod:`eranshahr.engine.scheduler`, :mod:`eranshahr.engine.simulation`) orders
the systems once, runs those due at each instant in that order, and gives each system its
own random stream (``RngStreams.stream("system", name)``), so adding or removing a
system never changes the random numbers another one draws.

Systems are plugins of the group ``eranshahr.systems`` (:func:`load_systems`): a
factory without arguments returns a ``System`` with default parameters.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from eranshahr import plugins
from eranshahr.core.provenance import Provenance
from eranshahr.core.rng import RngStreams
from eranshahr.core.uncertain import Uncertain, realize
from eranshahr.engine.events import EventRecorder
from eranshahr.engine.output import TableSpec
from eranshahr.layers.base import Sample
from eranshahr.layers.layerset import LayerSet
from eranshahr.state.variables import NodalProvenance, StateVar
from eranshahr.state.world import World

if TYPE_CHECKING:
    from eranshahr.space.routing import RoutingGraph

__all__ = [
    "StateView",
    "System",
    "SystemContext",
    "Update",
    "check_names",
    "load_systems",
    "param",
    "realize_params",
]


@dataclass(frozen=True, eq=False)
class Update:
    """A new value for a state variable with its provenance (one history, one per
    element, or ``None`` to let the engine extend the previous provenance with the
    writing system)."""

    value: Any
    provenance: Provenance | NodalProvenance | None = None


class StateView(Mapping[str, Any]):
    """Read-only access to the state variables a system declared (``inputs``, ``lagged``
    and its own ``outputs``). ``view[name]`` is the value, :meth:`var` the
    :class:`StateVar` with its provenance."""

    def __init__(self, state: Mapping[str, StateVar], allowed: Iterable[str], system: str):
        self._state = state
        self._allowed = frozenset(allowed)
        self._system = system

    def var(self, name: str) -> StateVar:
        if name not in self._allowed:
            raise KeyError(
                f"system {self._system!r} reads {name!r} without declaring it "
                "(add it to inputs, lagged or outputs)"
            )
        try:
            return self._state[name]
        except KeyError:
            raise KeyError(
                f"system {self._system!r}: state {name!r} has no value yet; have "
                f"{sorted(self._state)}"
            ) from None

    def __getitem__(self, name: str) -> Any:
        return self.var(name).value

    def __contains__(self, name: object) -> bool:
        return name in self._allowed and name in self._state

    def __iter__(self) -> Any:
        return iter(sorted(n for n in self._allowed if n in self._state))

    def __len__(self) -> int:
        return sum(1 for n in self._allowed if n in self._state)


class SystemContext:
    """What a system sees during one run at time ``t``.

    ``world`` (mesh, features, static data, ``mass``), ``layers`` (the world's layers
    with the effects applied), ``graph`` (the routing graph after routing effects;
    computed on first use), ``state`` (:class:`StateView`), ``rng`` (the system's own
    generator, persistent across its runs), ``log`` (an
    :class:`~eranshahr.engine.events.EventRecorder` for this system and time),
    ``params`` (the scenario's realised parameters) and :meth:`record` for output tables.
    :meth:`sample` reads a layer at the mesh nodes (cached for the instant).
    :meth:`substream` gives a fresh generator per event key (P6), so that a system's draws
    for one event do not depend on how many other events it drew for before.
    """

    def __init__(
        self,
        *,
        t: float,
        dt: float,
        t0: float,
        world: World,
        layers: LayerSet,
        graph: Callable[[], RoutingGraph],
        state: StateView,
        rng: np.random.Generator,
        log: EventRecorder,
        params: Mapping[str, float],
        record: Callable[[str, Mapping[str, Any]], None],
        sample: Callable[[str, float], Sample],
        streams: RngStreams | None = None,
        system: str = "",
    ) -> None:
        self.t = t
        self.dt = dt
        self.t0 = t0
        self.world = world
        self.layers = layers
        self._graph = graph
        self.state = state
        self.rng = rng
        self.log = log
        self.params = params
        self._record = record
        self._sample = sample
        self._streams = streams
        self._system = system

    @property
    def graph(self) -> RoutingGraph:
        return self._graph()

    def substream(self, *key: object) -> np.random.Generator:
        """A fresh generator for the event ``key`` of this system:
        ``RngStreams(seed).stream("system", <system>, *map(str, key))``. The same seed,
        system and key always give the same numbers, whatever else was drawn (P6: one
        stream per war, year and unit, so adding a polity or a war shifts no other
        draw). ``RuntimeError`` without the run's streams."""
        if self._streams is None or not self._system:
            raise RuntimeError("this context has no random streams for substreams")
        if not key:
            raise ValueError("a substream needs a key")
        return self._streams.stream("system", self._system, *(str(k) for k in key))

    @property
    def mesh(self) -> Any:
        return self.world.mesh

    @property
    def mass(self) -> NDArray[np.float64]:
        return self.world.mass

    def sample(self, layer: str, t: float | None = None) -> Sample:
        """The layer ``layer`` at the mesh nodes at time ``t`` (default: now)."""
        return self._sample(layer, self.t if t is None else float(t))

    def values(self, layer: str, t: float | None = None) -> NDArray[np.float64]:
        return self.sample(layer, t).values

    def has_layer(self, layer: str) -> bool:
        return layer in self.layers

    def record(self, table: str, **row: Any) -> None:
        """Append ``row`` (plus ``t``) to the output table ``table``."""
        self._record(table, row)


class System:
    """Base class of systems. Subclasses set the class attributes (or instance
    attributes in ``__init__``) and implement :meth:`run`; see the module docstring."""

    name: str = ""
    inputs: tuple[str, ...] = ()
    lagged: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    before: tuple[str, ...] = ()
    step: float = 1.0
    offset: float = 0.0
    tables: Mapping[str, TableSpec] = MappingProxyType({})

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        """Initial values of outputs other systems may read before this system first
        runs (default: none). Called once at the start, in run order."""
        return {}

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        """New values of (some of) the outputs, for the step ``[ctx.t, ctx.t + ctx.dt)``."""
        raise NotImplementedError

    def describe(self) -> str:
        return (
            f"{self.name} (every {self.step:g} yr; reads {list(self.inputs)}, "
            f"lagged {list(self.lagged)}; writes {list(self.outputs)})"
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, step={self.step:g})"


def load_systems(systems: Iterable[System | str]) -> tuple[System, ...]:
    """``System`` instances as given; strings are created from the ``eranshahr.systems``
    plugin group (``TypeError`` if a factory does not return a ``System``)."""
    out: list[System] = []
    for s in systems:
        if isinstance(s, System):
            out.append(s)
            continue
        obj = plugins.create(plugins.SYSTEMS, s)
        if not isinstance(obj, System):
            raise TypeError(f"system plugin {s!r} returned {type(obj).__name__}, not a System")
        out.append(obj)
    return tuple(out)


def realize_params[T](params: T, streams: RngStreams, prefix: str) -> T:
    """A copy of the dataclass ``params`` with every :class:`Uncertain` field drawn from
    its own stream ``("param", f"{prefix}.{field}")`` (so adding a parameter never shifts
    another's draw), every uncertain element of a tuple field from the stream
    ``f"{prefix}.{field}[{i}]"`` and every uncertain field of a dataclass row of a tuple
    field (a table, e.g. the livelihoods) from ``f"{prefix}.{field}[{name}].{subfield}"``
    (``name`` the row's ``name``, else its index). Other fields are kept."""
    if not dataclasses.is_dataclass(params) or isinstance(params, type):
        raise TypeError("realize_params needs a dataclass instance")
    changes: dict[str, Any] = {}
    for f in dataclasses.fields(params):
        value = getattr(params, f.name)
        if isinstance(value, Uncertain):
            changes[f.name] = realize(value, streams.stream("param", f"{prefix}.{f.name}"))
        elif isinstance(value, tuple) and any(isinstance(v, Uncertain) for v in value):
            changes[f.name] = tuple(
                realize(v, streams.stream("param", f"{prefix}.{f.name}[{i}]"))
                if isinstance(v, Uncertain)
                else v
                for i, v in enumerate(value)
            )
        elif isinstance(value, tuple) and any(_uncertain_record(v) for v in value):
            changes[f.name] = tuple(
                _realize_record(v, streams, f"{prefix}.{f.name}[{_record_key(v, i)}]")
                if _uncertain_record(v)
                else v
                for i, v in enumerate(value)
            )
    return dataclasses.replace(params, **changes) if changes else params


def _uncertain_record(value: Any) -> bool:
    """A dataclass instance (a row of a table such as the livelihoods) with an uncertain
    field."""
    return (
        dataclasses.is_dataclass(value)
        and not isinstance(value, type)
        and any(isinstance(getattr(value, f.name), Uncertain) for f in dataclasses.fields(value))
    )


def _record_key(value: Any, i: int) -> str:
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else str(i)


def _realize_record(value: Any, streams: RngStreams, prefix: str) -> Any:
    """``value`` with its uncertain fields drawn from the streams ``f"{prefix}.{field}"``."""
    changes = {
        f.name: realize(getattr(value, f.name), streams.stream("param", f"{prefix}.{f.name}"))
        for f in dataclasses.fields(value)
        if isinstance(getattr(value, f.name), Uncertain)
    }
    return dataclasses.replace(value, **changes)


def param(value: float | Uncertain) -> float:
    """A realised parameter as a float (``TypeError`` if still uncertain: call
    :func:`realize_params` first)."""
    if isinstance(value, Uncertain):
        raise TypeError("an uncertain parameter must be realised before the run")
    out = float(value)
    if math.isnan(out):
        raise ValueError("parameter is NaN")
    return out


def check_names(names: Sequence[str], what: str) -> tuple[str, ...]:
    out = tuple(names)
    for n in out:
        if not isinstance(n, str) or not n or n != n.strip():
            raise ValueError(f"invalid {what} name {n!r}")
    return out
