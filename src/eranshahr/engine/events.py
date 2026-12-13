"""The causal event log: what happened, where, and why.

Systems record :class:`Event` s while they run (a famine, an epidemic, a war, a large
migration, an intervention). An event states *what* (``kind``, ``summary``, a
``magnitude`` with its ``unit``), *when* (``t``), *where* (``region``, e.g. a polity id,
and the mesh ``nodes`` affected) and *why*:

- ``causes``: the inputs behind it (:class:`Cause`: a named value with its unit and the
  provenance of the data it was computed from, so a famine's precipitation cause shows
  ``historical:chelsa -> override:drought`` where a scenario assumption changed it);
- ``caused_by``: earlier events it follows from (a migration caused by a famine).

:meth:`EventLog.explain` gives that as data (:class:`Explanation`: the event, its causes
and the explanations of the events behind it) and :meth:`EventLog.why` renders it as a
tree; the log round-trips through plain records (:meth:`EventLog.to_records`, written by
``Simulation.write`` as ``events.json``); :meth:`EventLog.because_of`
finds every event that an assumption (a source name such as ``"drought"``, or a
:class:`~eranshahr.core.provenance.SourceKind` such as ``INTERVENTION``) contributed to,
directly or through the events it caused; :meth:`EventLog.query` filters by kind,
system, time, region and node.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.core.time import label

__all__ = [
    "Cause",
    "Event",
    "EventLog",
    "EventRecorder",
    "Explanation",
    "cause_of",
    "explain_mapping",
]


@dataclass(frozen=True)
class Cause:
    """One input behind an event: ``name`` (a layer, a state variable or an assumption),
    its ``value`` (``None`` if not numeric) in ``unit``, a free ``detail`` and the
    distinct ``provenance`` histories of the data it was computed from."""

    name: str
    value: float | None = None
    unit: str = ""
    detail: str = ""
    provenance: tuple[Provenance, ...] = ()

    @property
    def sources(self) -> tuple[Source, ...]:
        """Distinct sources over the histories, in order of first appearance."""
        out: dict[Source, None] = {}
        for p in self.provenance:
            for s in p.chain:
                out.setdefault(s, None)
        return tuple(out)

    def mentions(self, what: str | SourceKind | Source) -> bool:
        """Whether a source of this cause is ``what`` (a ``Source``), of kind ``what``
        (a ``SourceKind``) or named ``what`` (a string)."""
        return any(_matches(s, what) for s in self.sources)

    def __str__(self) -> str:
        text = self.name
        if self.value is not None:
            text += f" = {self.value:.4g}" + (f" {self.unit}" if self.unit else "")
        if self.detail:
            text += f" ({self.detail})"
        if self.provenance:
            text += " [" + "; ".join(str(p) for p in self.provenance) + "]"
        return text


def _matches(source: Source, what: str | SourceKind | Source) -> bool:
    if isinstance(what, Source):
        return source == what
    if isinstance(what, SourceKind):
        return source.kind == what
    return source.name == what or source.name.startswith(f"{what}.")


@dataclass(frozen=True, eq=False)
class Event:
    """Something that happened (see the module docstring). ``nodes`` is read-only;
    ``magnitude`` is NaN when there is none."""

    id: int
    t: float
    system: str
    kind: str
    summary: str
    magnitude: float = math.nan
    unit: str = ""
    region: str = ""
    nodes: NDArray[np.intp] = field(default_factory=lambda: np.zeros(0, dtype=np.intp))
    causes: tuple[Cause, ...] = ()
    caused_by: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        nodes = np.array(self.nodes, dtype=np.intp).reshape(-1)
        nodes.setflags(write=False)
        object.__setattr__(self, "nodes", nodes)

    def __str__(self) -> str:
        mag = "" if math.isnan(self.magnitude) else f" [{self.magnitude:.4g} {self.unit}]"
        where = f" in {self.region}" if self.region else ""
        return f"#{self.id} {label(self.t)} {self.kind}{where}: {self.summary}{mag}"


class EventLog:
    """An append-only list of events with queries. Ids are consecutive from 0."""

    def __init__(self) -> None:
        self._events: list[Event] = []

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Any:
        return iter(tuple(self._events))

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def add(
        self,
        t: float,
        system: str,
        kind: str,
        summary: str,
        *,
        magnitude: float = math.nan,
        unit: str = "",
        region: str = "",
        nodes: ArrayLike = (),
        causes: Sequence[Cause] = (),
        caused_by: Iterable[int] = (),
    ) -> Event:
        """Append an event and return it. ``caused_by`` must name earlier events
        (``ValueError`` otherwise)."""
        parents = tuple(sorted({int(i) for i in caused_by}))
        for i in parents:
            if not 0 <= i < len(self._events):
                raise ValueError(f"event {kind!r} caused by unknown event #{i}")
        event = Event(
            len(self._events),
            float(t),
            system,
            kind,
            summary,
            float(magnitude),
            unit,
            region,
            np.asarray(nodes, dtype=np.intp),
            tuple(causes),
            parents,
        )
        self._events.append(event)
        return event

    def get(self, event_id: int) -> Event:
        return self._events[event_id]

    def query(
        self,
        *,
        kind: str | None = None,
        system: str | None = None,
        t0: float | None = None,
        t1: float | None = None,
        region: str | None = None,
        node: int | None = None,
        nodes: ArrayLike | None = None,
        because: str | SourceKind | Source | None = None,
    ) -> tuple[Event, ...]:
        """Events matching every given filter, in id order: ``t0 <= t < t1``; ``node``
        among the event's nodes; ``nodes`` sharing at least one node with the event's (a
        region given as node indices, e.g. a lon/lat box's nodes); ``because``: caused by
        that assumption, directly or through earlier events (:meth:`because_of`)."""
        among = None if nodes is None else np.unique(np.asarray(nodes, dtype=np.intp))
        cited = None if because is None else {e.id for e in self.because_of(because)}
        out = []
        for e in self._events:
            if cited is not None and e.id not in cited:
                continue
            if among is not None and not np.isin(e.nodes, among, assume_unique=False).any():
                continue
            if kind is not None and e.kind != kind:
                continue
            if system is not None and e.system != system:
                continue
            if t0 is not None and e.t < t0:
                continue
            if t1 is not None and e.t >= t1:
                continue
            if region is not None and e.region != region:
                continue
            if node is not None and int(node) not in e.nodes:
                continue
            out.append(e)
        return tuple(out)

    def ancestors(self, event: Event | int) -> tuple[Event, ...]:
        """The events ``event`` follows from, transitively, in id order."""
        e = self._resolve(event)
        seen: set[int] = set()
        stack = list(e.caused_by)
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                stack.extend(self._events[i].caused_by)
        return tuple(self._events[i] for i in sorted(seen))

    def because_of(self, what: str | SourceKind | Source) -> tuple[Event, ...]:
        """Events with a cause mentioning ``what`` (see :meth:`Cause.mentions`),
        directly or through an event they were caused by, in id order."""
        direct = {e.id for e in self._events if any(c.mentions(what) for c in e.causes)}
        out = []
        for e in self._events:
            if e.id in direct or any(a.id in direct for a in self.ancestors(e)):
                out.append(e)
        return tuple(out)

    def explain(self, event: Event | int, *, depth: int = 4) -> Explanation:
        """The causal chain of ``event`` as data: its causes (values, units and the
        provenance of their inputs) and, recursively, the events it was caused by, up to
        ``depth`` generations back (0: the event alone)."""
        return self._explain(self._resolve(event), depth)

    def _explain(self, e: Event, depth: int) -> Explanation:
        parents = (
            tuple(self._explain(self._events[i], depth - 1) for i in e.caused_by)
            if depth > 0
            else ()
        )
        return Explanation(e, e.causes, parents)

    def why(self, event: Event | int, *, depth: int = 4) -> str:
        """A readable explanation: the event, its causes and, indented, the events it
        was caused by with their own causes, up to ``depth`` generations back
        (``str(explain(event, depth=depth))``; 0: the event alone). Before P5 ``depth``
        counted indentation levels, two per generation, default 8: the same 4
        generations as the default now."""
        return str(self.explain(event, depth=depth))

    def _resolve(self, event: Event | int) -> Event:
        return self._events[event] if isinstance(event, int) else event

    def to_records(self) -> list[dict[str, Any]]:
        """Every event as plain data (JSON-ready; :meth:`from_records` reads it back
        with the causes' provenance): ``id``, ``t``, ``system``, ``kind``, ``summary``,
        ``magnitude`` (``None`` for NaN), ``unit``, ``region``, ``nodes``, ``causes``
        (name, value, unit, detail and the provenance chains as ``[kind, name, detail]``
        triples) and ``caused_by``."""
        return [
            {
                "id": e.id,
                "t": e.t,
                "system": e.system,
                "kind": e.kind,
                "summary": e.summary,
                "magnitude": None if math.isnan(e.magnitude) else e.magnitude,
                "unit": e.unit,
                "region": e.region,
                "nodes": e.nodes.tolist(),
                "causes": [
                    {
                        "name": c.name,
                        "value": c.value,
                        "unit": c.unit,
                        "detail": c.detail,
                        "provenance": [
                            [[str(s.kind), s.name, s.detail] for s in p.chain] for p in c.provenance
                        ],
                    }
                    for c in e.causes
                ],
                "caused_by": list(e.caused_by),
            }
            for e in self._events
        ]

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> EventLog:
        """The log written by :meth:`to_records` (ids must be consecutive from 0)."""
        log = cls()
        for r in records:
            causes = tuple(
                Cause(
                    str(c["name"]),
                    None if c["value"] is None else float(c["value"]),
                    str(c["unit"]),
                    str(c["detail"]),
                    tuple(
                        Provenance(tuple(Source(SourceKind(k), n, d) for k, n, d in chain))
                        for chain in c["provenance"]
                    ),
                )
                for c in r["causes"]
            )
            e = log.add(
                float(r["t"]),
                str(r["system"]),
                str(r["kind"]),
                str(r["summary"]),
                magnitude=math.nan if r["magnitude"] is None else float(r["magnitude"]),
                unit=str(r["unit"]),
                region=str(r["region"]),
                nodes=np.asarray(r["nodes"], dtype=np.intp),
                causes=causes,
                caused_by=r["caused_by"],
            )
            if e.id != int(r["id"]):
                raise ValueError(f"event ids must be consecutive from 0, got {r['id']}")
        return log

    def rows(self) -> list[dict[str, Any]]:
        """One flat row per event (for a table): id, t, system, kind, region, summary,
        magnitude, unit, node count, causes (text), caused_by (ids as text)."""
        return [
            {
                "id": e.id,
                "t": e.t,
                "system": e.system,
                "kind": e.kind,
                "region": e.region,
                "summary": e.summary,
                "magnitude": e.magnitude,
                "unit": e.unit,
                "n_nodes": len(e.nodes),
                "causes": " | ".join(str(c) for c in e.causes),
                "caused_by": ",".join(str(i) for i in e.caused_by),
            }
            for e in self._events
        ]


@dataclass(frozen=True, eq=False)
class Explanation:
    """Why an event happened (:meth:`EventLog.explain`): the ``event``, its ``causes``
    and the explanations of the events it was caused by (``parents``)."""

    event: Event
    causes: tuple[Cause, ...]
    parents: tuple[Explanation, ...] = ()

    def chain(self) -> tuple[Event, ...]:
        """The event and every event behind it, depth first."""
        out = [self.event]
        for p in self.parents:
            out.extend(p.chain())
        return tuple(out)

    def assumptions(self) -> tuple[Source, ...]:
        """The scenario assumptions and interventions (override and intervention
        sources) behind any cause along the chain, in order of first appearance."""
        out: dict[Source, None] = {}
        for x in (self, *(p for p in self._all_parents())):
            for c in x.causes:
                for src in c.sources:
                    if src.kind in (SourceKind.OVERRIDE, SourceKind.INTERVENTION):
                        out.setdefault(src, None)
        return tuple(out)

    def _all_parents(self) -> list[Explanation]:
        out: list[Explanation] = []
        for p in self.parents:
            out.append(p)
            out.extend(p._all_parents())
        return out

    def lines(self, level: int = 0) -> list[str]:
        pad = "  " * level
        out = [f"{pad}{self.event}"]
        out.extend(f"{pad}  because {c}" for c in self.causes)
        for p in self.parents:
            out.append(f"{pad}  following:")
            out.extend(p.lines(level + 2))
        return out

    def __str__(self) -> str:
        return "\n".join(self.lines())


@dataclass(frozen=True, eq=False)
class EventRecorder:
    """The log as one system sees it during one run: events get the system's name and
    the current time."""

    log: EventLog
    system: str
    t: float

    def event(
        self,
        kind: str,
        summary: str,
        *,
        magnitude: float = math.nan,
        unit: str = "",
        region: str = "",
        nodes: ArrayLike = (),
        causes: Sequence[Cause] = (),
        caused_by: Iterable[int] = (),
    ) -> Event:
        return self.log.add(
            self.t,
            self.system,
            kind,
            summary,
            magnitude=magnitude,
            unit=unit,
            region=region,
            nodes=nodes,
            causes=causes,
            caused_by=caused_by,
        )

    def find(self, *, kind: str | None = None, region: str | None = None) -> tuple[Event, ...]:
        """Events logged at the current time (by any system), filtered."""
        return self.log.query(kind=kind, region=region, t0=self.t, t1=_next_after(self.t))


def _next_after(t: float) -> float:
    return float(np.nextafter(t, math.inf))


def cause_of(
    name: str,
    values: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    unit: str = "",
    detail: str = "",
    provenance: Iterable[Provenance] = (),
) -> Cause:
    """A :class:`Cause` whose value is the (``weights``-weighted) mean of ``values``."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(v):
        value: float | None = None
    elif weights is None:
        value = float(v.mean())
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        value = float((v * w).sum() / w.sum()) if w.sum() > 0 else float(v.mean())
    return Cause(name, value, unit, detail, tuple(dict.fromkeys(provenance)))


def explain_mapping(causes: Mapping[str, float], unit: str = "") -> tuple[Cause, ...]:
    """Plain numeric causes from a mapping (no provenance)."""
    return tuple(Cause(k, float(v), unit) for k, v in causes.items())
