"""Ordering systems by what they read and write, and timing them by their steps.

**Order** (:func:`system_order`). One global order of the systems, from these edges
(``first`` runs before ``then`` whenever both are due at the same instant):

- ``reads``: ``then`` declares ``v`` in ``inputs`` (but does not write it) and ``first``
  writes ``v``: a reader runs after every writer of what it reads;
- ``after`` / ``before``: declared by either system, followed when the other is present.

Several writers of one variable (demography, local exchange and migration all update
the population) must be ordered among themselves by those edges, directly or through a
chain; otherwise the order would depend on names and the result on that accident, so
it is a :class:`SchedulerError` ("ambiguous writers"). Writers that also read the
variable do not get ``reads`` edges from the other writers (they would form a cycle);
they declare ``after``/``before``. Cycles are :class:`SchedulerError` with the cycle and
the declaration behind each edge. Ties are broken by name, so the order never depends
on the order the systems were given in.

**Time** (:class:`Scheduler`). A system with ``step`` and ``offset`` is due at
``t0 + offset + k * step`` (``k = 0, 1, ...``), computed from ``k`` (never by adding
steps up, so there is no drift); times within ``1e-9`` year are the same instant. At an
instant the due systems run in the global order.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from eranshahr.engine.system import System

__all__ = ["OrderEdge", "Scheduler", "SchedulerError", "SystemOrder", "system_order"]

TIME_TOL = 1e-9
"""Two times closer than this (years) are the same instant."""


class SchedulerError(ValueError):
    """Systems that cannot be ordered or scheduled (cycle, ambiguous writers, duplicate
    names, bad steps)."""


@dataclass(frozen=True, slots=True)
class OrderEdge:
    """``first`` runs before ``then`` because of ``kind`` (``"reads"``, ``"after"``,
    ``"before"``), declared by ``declared_by``; ``variable`` for ``"reads"``."""

    first: str
    then: str
    kind: str
    declared_by: str
    variable: str = ""

    def __str__(self) -> str:
        why = f"{self.kind} {self.variable!r}" if self.variable else self.kind
        return f"{self.first} -> {self.then} ({why}, declared by {self.declared_by!r})"


@dataclass(frozen=True, slots=True)
class SystemOrder:
    """The resolved order: ``names`` in run order and every edge behind it."""

    names: tuple[str, ...]
    edges: tuple[OrderEdge, ...]

    def reasons(self, first: str, then: str) -> tuple[OrderEdge, ...]:
        return tuple(e for e in self.edges if e.first == first and e.then == then)

    def __str__(self) -> str:
        return " -> ".join(self.names)


def _check(systems: Sequence[System]) -> dict[str, System]:
    by_name: dict[str, System] = {}
    for s in systems:
        if not s.name or s.name != s.name.strip():
            raise SchedulerError(f"system {s!r} needs a non-empty name")
        if s.name in by_name:
            raise SchedulerError(f"two systems are named {s.name!r}")
        if not (math.isfinite(s.step) and s.step > 0):
            raise SchedulerError(f"system {s.name!r}: step must be positive, got {s.step}")
        if not (math.isfinite(s.offset) and s.offset >= 0):
            raise SchedulerError(f"system {s.name!r}: offset must be >= 0, got {s.offset}")
        for attr in ("inputs", "lagged", "optional", "outputs", "after", "before"):
            value = getattr(s, attr)
            if not isinstance(value, tuple) or not all(isinstance(v, str) and v for v in value):
                raise SchedulerError(f"system {s.name!r}: {attr} must be a tuple of names")
        if s.name in s.after or s.name in s.before:
            raise SchedulerError(f"system {s.name!r} orders itself")
        by_name[s.name] = s
    return by_name


def system_order(systems: Iterable[System]) -> SystemOrder:
    """Resolve the run order (see the module docstring)."""
    by_name = _check(tuple(systems))
    edges: set[OrderEdge] = set()
    writers: dict[str, list[str]] = {}
    for s in by_name.values():
        for v in s.outputs:
            writers.setdefault(v, []).append(s.name)
    for s in by_name.values():
        for v in s.inputs:
            if v in s.outputs:
                continue
            for w in writers.get(v, ()):
                edges.add(OrderEdge(w, s.name, "reads", s.name, v))
        for other in s.after:
            if other in by_name:
                edges.add(OrderEdge(other, s.name, "after", s.name))
        for other in s.before:
            if other in by_name:
                edges.add(OrderEdge(s.name, other, "before", s.name))
    ordered_edges = tuple(sorted(edges, key=lambda e: (e.first, e.then, e.kind, e.variable)))
    succ: dict[str, set[str]] = {n: set() for n in by_name}
    indeg = dict.fromkeys(by_name, 0)
    for e in ordered_edges:
        if e.then not in succ[e.first]:
            succ[e.first].add(e.then)
            indeg[e.then] += 1
    ready = [n for n, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        n = heapq.heappop(ready)
        order.append(n)
        for m in sorted(succ[n]):
            indeg[m] -= 1
            if indeg[m] == 0:
                heapq.heappush(ready, m)
    if len(order) != len(by_name):
        stuck = sorted(set(by_name) - set(order))
        raise SchedulerError(_cycle_message(stuck, ordered_edges))
    result = SystemOrder(tuple(order), ordered_edges)
    _check_writers(writers, result, by_name)
    return result


def _reachable(order: SystemOrder) -> dict[str, set[str]]:
    succ: dict[str, set[str]] = {n: set() for n in order.names}
    for e in order.edges:
        succ[e.first].add(e.then)
    out: dict[str, set[str]] = {}
    for n in reversed(order.names):  # successors come later in the order
        reach: set[str] = set()
        for m in succ[n]:
            reach.add(m)
            reach |= out[m]
        out[n] = reach
    return out


def _check_writers(
    writers: dict[str, list[str]], order: SystemOrder, by_name: dict[str, System]
) -> None:
    reach = _reachable(order)
    for v in sorted(writers):
        ws = sorted(writers[v])
        for i, a in enumerate(ws):
            for b in ws[i + 1 :]:
                if b not in reach[a] and a not in reach[b]:
                    raise SchedulerError(
                        f"ambiguous writers of {v!r}: {a!r} and {b!r} both write it and "
                        "nothing orders them; declare after/before on one of them"
                    )


def _cycle_message(stuck: list[str], edges: tuple[OrderEdge, ...]) -> str:
    stuck_set = set(stuck)
    preds: dict[str, list[OrderEdge]] = {}
    for e in edges:
        if e.first in stuck_set and e.then in stuck_set:
            preds.setdefault(e.then, []).append(e)
    # walk predecessors from the smallest stuck name until a node repeats
    path = [stuck[0]]
    seen = {stuck[0]: 0}
    while True:
        e = min(preds[path[-1]], key=lambda x: x.first)
        if e.first in seen:
            cycle = [*path[seen[e.first] :], e.first]
            break
        seen[e.first] = len(path)
        path.append(e.first)
    cycle.reverse()
    lines = [f"systems cannot be ordered: cycle {' -> '.join(cycle)}"]
    for a, b in itertools.pairwise(cycle):
        for e in edges:
            if e.first == a and e.then == b:
                lines.append(f"  {e}")
    lines.append(f"  unordered: {stuck}")
    return "\n".join(lines)


class Scheduler:
    """When each system is due (see the module docstring)."""

    def __init__(self, systems: Iterable[System], t0: float) -> None:
        given = tuple(systems)
        self.order = system_order(given)
        by_name = {s.name: s for s in given}
        self.systems: tuple[System, ...] = tuple(by_name[n] for n in self.order.names)
        self.t0 = float(t0)

    def _base(self, s: System) -> float:
        return self.t0 + s.offset

    def is_due(self, s: System, t: float) -> bool:
        base = self._base(s)
        k = round((t - base) / s.step)
        return k >= 0 and abs(base + k * s.step - t) <= TIME_TOL * max(1.0, abs(t))

    def due(self, t: float) -> tuple[System, ...]:
        """The systems due at ``t``, in run order."""
        return tuple(s for s in self.systems if self.is_due(s, t))

    def next_time(self, t: float) -> float:
        """The first instant after ``t`` at which some system is due (``inf`` if none)."""
        best = math.inf
        for s in self.systems:
            base = self._base(s)
            if t < base - TIME_TOL:
                cand = base
            else:
                k = math.floor((t - base) / s.step + TIME_TOL) + 1
                cand = base + k * s.step
                if cand <= t + TIME_TOL * max(1.0, abs(t)):
                    cand = base + (k + 1) * s.step
            best = min(best, cand)
        return best

    def first_time(self) -> float:
        """The first instant at which some system is due."""
        return min((self._base(s) for s in self.systems), default=math.inf)
