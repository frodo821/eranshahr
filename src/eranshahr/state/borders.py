"""Polities that own administrative units, and the changes of borders through time (P6).

``docs/p6-borders.md`` §3. Borders are two layers:

1. **units**: a :class:`~eranshahr.features.partition.PartitionLayer` whose faces are
   administrative units (provinces, satrapies, districts, seas and deserts). Its geometry
   changes rarely: frontier drift moves control points, a treaty may split a unit;
2. **ownership** (state): per unit the sovereign (``owner``) and the polity actually in
   control (``controller``; differs while a unit is occupied in war). Cessions,
   conquests and secessions change ownership only, never the geometry.

A polity's territory is the set of units it controls; its frontier with another polity
is the edges between their units (:func:`frontier_edges`). A layer of faces that *are*
polities (the P4 scenarios) is the special case one unit per polity
(:meth:`PolityState.from_faces`).

Changes are recorded as operations (:class:`BorderChange`: a time, the operations, their
source — ``HISTORICAL``, ``MODEL``, ``INTERVENTION`` or ``OVERRIDE`` — and the causes)
and applied by the pure function :func:`apply_change`; :class:`BorderHistory` keeps the
states (materialised versions) and :func:`replay` rebuilds them deterministically from an
initial state and the changes. Geometry operations carry global coordinates
(:data:`~eranshahr.space.chart.GlobalPoints`), whichever chart computed them
(``features.border_ops``), so a replay does not depend on the chart.

:class:`GroupedMembership` is the polities' node shares for the systems: the 0/1 matrix
of unit control times the units' shares (``state.polity.UnitShares``), a sparse product.

Units that belong to no polity (deserts, seas, lands between empires) are owned and
controlled by the reserved id :data:`UNOWNED` (``polity:none``), which is not a polity: it
has no record, is not in :attr:`PolityState.active`, has no frontier, pays no tax and
raises no soldiers; reports list its nodes apart (``GroupedMembership.unowned_nodes``).

Invariants of :class:`PolityState` (checked on construction; ``ValueError`` otherwise):
``owner`` and ``controller`` map every unit and only units; every polity they name
(except :data:`UNOWNED`) has a record and has not ended; the occupied units
(``controller != owner``) are exactly the keys of ``occupied_since``; relations name
known polities. IDs of ended polities are never reused (:class:`FoundPolity` with a
known id is a ``ValueError``).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal

import numpy as np
import scipy.sparse
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.features.base import FeatureHistory, Properties, freeze_properties
from eranshahr.features.ids import FeatureId, parse_id
from eranshahr.features.partition import PartitionLayer
from eranshahr.mesh.spec import Mesh
from eranshahr.state.polity import POLITY_DEFAULTS, UnitShares

__all__ = [
    "CHECKPOINT_EVERY",
    "POLITY_STATE",
    "UNOWNED",
    "AddRelation",
    "BorderChange",
    "BorderHistory",
    "BorderOp",
    "EndPolity",
    "FoundPolity",
    "GroupedMembership",
    "InsertPoint",
    "MergeUnits",
    "MovePoints",
    "MoveVertex",
    "Occupy",
    "PolityRecord",
    "PolityState",
    "Relation",
    "Release",
    "RemovePoint",
    "SetPolityProperties",
    "SnapEdge",
    "SplitUnit",
    "Suppression",
    "Transfer",
    "apply_change",
    "as_suppression",
    "frontier_edges",
    "ownership_matrix",
    "replay",
    "state_diff",
    "suppress_actor",
]

POLITY_STATE: Final = "polity_state"
"""The state variable holding the current :class:`PolityState`."""

UNOWNED: Final = FeatureId("polity:none")
"""The owner and controller of units that belong to no polity (see the module docstring).
Reserved: no :class:`PolityRecord` may use it."""

CHECKPOINT_EVERY: Final = 16
""":class:`BorderHistory` keeps every this many-th state (and the first and latest); the
others are rebuilt by replaying the changes."""

_EMPTY: Final[Properties] = MappingProxyType({})


# ----------------------------------------------------------------------------- records


@dataclass(frozen=True)
class PolityRecord:
    """A polity: its properties (``state.polity.POLITY_DEFAULTS`` and more), capital city
    (an id of the ``cities`` layer: the origin of its supply lines, §4.2), founding and end
    times, the polities it came from, and whether its main body lies outside the study
    area (``external``)."""

    id: FeatureId
    properties: Properties = _EMPTY
    capital: FeatureId | None = None
    founded: float | None = None
    ended: float | None = None
    parents: tuple[FeatureId, ...] = ()
    external: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", parse_id(self.id))
        if self.id == UNOWNED:
            raise ValueError(f"{UNOWNED} is reserved for units of no polity")
        object.__setattr__(self, "properties", freeze_properties(self.properties))
        object.__setattr__(self, "parents", tuple(parse_id(p) for p in self.parents))
        if self.capital is not None:
            object.__setattr__(self, "capital", parse_id(self.capital))

    @property
    def active(self) -> bool:
        return self.ended is None

    def property(self, name: str) -> float:
        """The property ``name``, or its default (``KeyError`` if it has none)."""
        if name in self.properties:
            return float(self.properties[name])
        return float(POLITY_DEFAULTS[name])


@dataclass(frozen=True)
class Relation:
    """A relation between polities from ``start`` until ``end`` (``None``: open): ``a`` is
    a client of ``b`` (``"client"``), or allied with it (``"alliance"``)."""

    kind: Literal["client", "alliance"]
    a: FeatureId
    b: FeatureId
    start: float
    end: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("client", "alliance"):
            raise ValueError(f"unknown relation kind {self.kind!r}")
        if self.a == self.b:
            raise ValueError("a polity has no relation with itself")
        if self.end is not None and not self.start <= self.end:
            raise ValueError(f"relation ends ({self.end}) before it starts ({self.start})")
        object.__setattr__(self, "a", parse_id(self.a))
        object.__setattr__(self, "b", parse_id(self.b))

    def active(self, t: float) -> bool:
        """Whether the relation holds at ``t`` (``start <= t < end``)."""
        return self.start <= t and (self.end is None or t < self.end)


def _frozen(mapping: Mapping[FeatureId, Any]) -> Mapping[FeatureId, Any]:
    return MappingProxyType({parse_id(k): mapping[k] for k in sorted(mapping)})


@dataclass(frozen=True, eq=False)
class PolityState:
    """Units, their ownership and the polities (see the module docstring). Immutable;
    equality is identity (caches are tied to the very state object). ``version`` counts
    the changes applied since the initial state. ``layer``: the name of the feature layer
    whose faces this state replaces as the run's polities (``"polities"``; systems asking
    for the polities of another layer get a ``ValueError``)."""

    CACHE_ON_SELF: ClassVar[bool] = True
    """``systems.common.cached`` keeps the state's entries on the state, so they are freed
    with it (a membership refers back to its state)."""

    units: PartitionLayer
    owner: Mapping[FeatureId, FeatureId]
    controller: Mapping[FeatureId, FeatureId]
    polities: Mapping[FeatureId, PolityRecord]
    relations: tuple[Relation, ...] = ()
    occupied_since: Mapping[FeatureId, float] = field(default_factory=dict)
    version: int = 0
    layer: str = "polities"

    def __post_init__(self) -> None:
        object.__setattr__(self, "owner", _frozen(self.owner))
        object.__setattr__(self, "controller", _frozen(self.controller))
        object.__setattr__(self, "polities", _frozen(self.polities))
        object.__setattr__(
            self, "occupied_since", _frozen({k: float(v) for k, v in self.occupied_since.items()})
        )
        object.__setattr__(self, "relations", tuple(self.relations))
        units = set(self.units.ids)
        for name, m in (("owner", self.owner), ("controller", self.controller)):
            if set(m) != units:
                missing = sorted(units - set(m))[:3]
                extra = sorted(set(m) - units)[:3]
                raise ValueError(f"{name} must map every unit: missing {missing}, unknown {extra}")
        for fid, rec in self.polities.items():
            if rec.id != fid:
                raise ValueError(f"polity record {rec.id} filed under {fid}")
        for m in (self.owner, self.controller):
            for unit, p in m.items():
                if p == UNOWNED:
                    continue
                held = self.polities.get(p)
                if held is None:
                    raise ValueError(f"unit {unit} belongs to unknown polity {p}")
                if not held.active:
                    raise ValueError(f"unit {unit} belongs to polity {p}, which has ended")
        occupied = {u for u in units if self.owner[u] != self.controller[u]}
        for u in occupied:
            if self.controller[u] == UNOWNED:
                raise ValueError(f"unit {u}: {UNOWNED} cannot occupy a unit")
        if occupied != set(self.occupied_since):
            raise ValueError(
                "occupied_since must list exactly the occupied units (controller != owner): "
                f"{sorted(occupied ^ set(self.occupied_since))[:3]}"
            )
        for r in self.relations:
            for p in (r.a, r.b):
                if p not in self.polities:
                    raise ValueError(f"relation {r.kind} names unknown polity {p}")

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_cached_store", None)  # run-time caches are not pickled
        return state

    @classmethod
    def from_faces(cls, layer: PartitionLayer, *, name: str = "polities") -> PolityState:
        """Every face of ``layer`` a unit owned by the polity of the same id, with the
        face's properties (the P4 layout: faces are polities); a face with the id
        :data:`UNOWNED` is a unit of no polity. ``name``: the feature layer's name."""
        ids = layer.ids
        return cls(
            layer,
            {f: f for f in ids},
            {f: f for f in ids},
            {f: PolityRecord(f, layer.properties(f)) for f in ids if f != UNOWNED},
            layer=name,
        )

    @cached_property
    def active(self) -> tuple[FeatureId, ...]:
        """Ids of the polities that have not ended, sorted."""
        return tuple(p for p, rec in self.polities.items() if rec.active)

    def units_of(
        self, polity: FeatureId, *, by: Literal["owner", "controller"] = "controller"
    ) -> tuple[FeatureId, ...]:
        """The units ``polity`` controls (or owns), sorted."""
        m = self.controller if by == "controller" else self.owner
        return tuple(u for u, p in m.items() if p == polity)

    def property(self, polity: FeatureId, name: str) -> float:
        return self.polities[polity].property(name)


def frontier_edges(
    state: PolityState,
    a: FeatureId,
    b: FeatureId,
    *,
    by: Literal["owner", "controller"] = "controller",
) -> tuple[int, ...]:
    """Edges of the units layer between a unit of ``a`` and a unit of ``b`` (sorted).
    :data:`UNOWNED` has no frontier: ``()`` if either side is it."""
    if UNOWNED in (a, b):
        return ()
    m = state.controller if by == "controller" else state.owner
    out = []
    for eid in sorted(state.units.edges):
        left, right = state.units.edge_faces(eid)
        if left is None or right is None:
            continue
        if {m[left], m[right]} == {a, b} and a != b:
            out.append(eid)
    return tuple(out)


def ownership_matrix(
    state: PolityState, *, by: Literal["owner", "controller"] = "controller"
) -> scipy.sparse.csr_matrix:
    """``(P, U)`` 0/1: rows :attr:`PolityState.active`, columns ``state.units.ids`` (the
    columns of :data:`UNOWNED` units are empty)."""
    m = state.controller if by == "controller" else state.owner
    prow = {p: k for k, p in enumerate(state.active)}
    units = state.units.ids
    held = [k for k, u in enumerate(units) if m[u] != UNOWNED]
    rows = np.array([prow[m[units[k]]] for k in held], dtype=np.intp)
    cols = np.array(held, dtype=np.intp)
    return scipy.sparse.csr_matrix(
        (np.ones(len(held)), (rows, cols)), shape=(len(prow), len(units))
    )


# ----------------------------------------------------------------------------- operations


@dataclass(frozen=True, eq=False)
class MovePoints:
    """Move interior control points ``indices`` of unit edge ``edge`` to ``xy`` (global
    coordinates, ``(k, 2)``)."""

    edge: int
    indices: tuple[int, ...]
    xy: NDArray[np.float64]

    def __post_init__(self) -> None:
        xy = np.array(self.xy, dtype=np.float64).reshape(-1, 2)
        xy.setflags(write=False)
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "indices", tuple(int(i) for i in self.indices))
        if len(self.indices) != len(xy):
            raise ValueError("MovePoints needs one point per index")


@dataclass(frozen=True)
class InsertPoint:
    edge: int
    index: int
    xy: tuple[float, float]


@dataclass(frozen=True)
class RemovePoint:
    edge: int
    index: int


@dataclass(frozen=True)
class MoveVertex:
    vertex: int
    xy: tuple[float, float]


@dataclass(frozen=True)
class SnapEdge:
    """Snap a unit edge to the mesh edges tagged ``tag`` (needs the mesh)."""

    edge: int
    tag: str


@dataclass(frozen=True, eq=False)
class SplitUnit:
    """Split ``unit`` along ``path`` (global coordinates); both parts keep its owner,
    controller and properties."""

    unit: FeatureId
    path: NDArray[np.float64]
    ids: tuple[FeatureId, FeatureId] | None = None

    def __post_init__(self) -> None:
        path = np.array(self.path, dtype=np.float64).reshape(-1, 2)
        path.setflags(write=False)
        object.__setattr__(self, "path", path)


@dataclass(frozen=True)
class MergeUnits:
    """Merge two adjacent units of the same owner and controller."""

    a: FeatureId
    b: FeatureId
    new_id: FeatureId | None = None


@dataclass(frozen=True)
class Transfer:
    """Units pass to polity ``to`` (owner and controller)."""

    units: tuple[FeatureId, ...]
    to: FeatureId
    kind: Literal["cession", "conquest", "secession", "union"] = "cession"


@dataclass(frozen=True)
class Occupy:
    """Polity ``by`` takes control of the units (their owner is unchanged)."""

    units: tuple[FeatureId, ...]
    by: FeatureId


@dataclass(frozen=True)
class Release:
    """Control of the units returns to their owners."""

    units: tuple[FeatureId, ...]


@dataclass(frozen=True)
class Suppression:
    """A counterfactual: from ``start`` on, the scheduled border changes named ``name``
    (a curated event or a dataset break of a historical timeline) do not happen, or (with
    ``actor``) no unit passes to ``actor`` or its ``successors``. The units such a change
    would move keep their owner until the next change that is not suppressed reaches
    them (``data.borders``). Exactly one of ``name`` and ``actor``."""

    name: str | None = None
    actor: FeatureId | None = None
    successors: tuple[FeatureId, ...] = ()
    start: float = -math.inf

    def __post_init__(self) -> None:
        if (self.name is None) == (self.actor is None):
            raise ValueError("a suppression names either a change or an actor")
        if self.actor is not None:
            object.__setattr__(self, "actor", parse_id(self.actor))
        object.__setattr__(self, "successors", tuple(parse_id(p) for p in self.successors))
        if self.name is not None and self.successors:
            raise ValueError("successors belong to an actor suppression")

    @property
    def actors(self) -> frozenset[FeatureId]:
        return frozenset(() if self.actor is None else (self.actor, *self.successors))

    def from_(self, t: float) -> Suppression:
        """The same suppression starting no earlier than ``t``."""
        return replace(self, start=max(self.start, float(t)))


def suppress_actor(
    polity: FeatureId, from_t: float = -math.inf, successors: Sequence[FeatureId] = ()
) -> Suppression:
    """No unit passes to ``polity`` or its ``successors`` from ``from_t`` on."""
    return Suppression(actor=polity, successors=tuple(successors), start=float(from_t))


def as_suppression(item: str | Suppression) -> Suppression:
    """A change name as a suppression from the beginning; a suppression unchanged."""
    return item if isinstance(item, Suppression) else Suppression(name=str(item))


@dataclass(frozen=True)
class AddRelation:
    """Record a relation (both polities known and not ended)."""

    relation: Relation


@dataclass(frozen=True)
class FoundPolity:
    """A new polity (its id must never have been used), owning ``units``."""

    record: PolityRecord
    units: tuple[FeatureId, ...] = ()


@dataclass(frozen=True)
class EndPolity:
    """The polity ends (it must hold no unit, as owner or controller)."""

    id: FeatureId
    reason: str = ""


@dataclass(frozen=True)
class SetPolityProperties:
    id: FeatureId
    properties: Properties


type BorderOp = (
    MovePoints
    | InsertPoint
    | RemovePoint
    | MoveVertex
    | SnapEdge
    | SplitUnit
    | MergeUnits
    | Transfer
    | Occupy
    | Release
    | FoundPolity
    | EndPolity
    | AddRelation
    | SetPolityProperties
)


@dataclass(frozen=True, eq=False)
class BorderChange:
    """Operations applied together at ``t`` (all or none), with their ``source`` (its
    kind says HISTORICAL, MODEL, INTERVENTION or OVERRIDE), the kind of change
    (``operation``: ``"treaty"``, ``"campaign"``, ``"drift"``, ...), a ``name`` (to refer
    to it, e.g. to suppress a historical change), a ``detail`` and the ``causes``
    (``engine.events.Cause`` values for the event log)."""

    t: float
    ops: tuple[BorderOp, ...]
    source: Source
    operation: str
    name: str = ""
    detail: str = ""
    causes: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "t", float(self.t))
        object.__setattr__(self, "ops", tuple(self.ops))
        if not np.isfinite(self.t):
            raise ValueError(f"change time must be finite, got {self.t}")


def _ids(units: Iterable[FeatureId]) -> tuple[FeatureId, ...]:
    return tuple(parse_id(u) for u in units)


def apply_change(
    state: PolityState, change: BorderChange, *, mesh: Mesh | None = None
) -> PolityState:
    """The state after ``change`` (pure: ``state`` is never modified). Operations apply
    in order; any failure — ``TopologyError`` (geometry), ``KeyError`` (unknown unit,
    edge, vertex or polity), ``ValueError`` (rule broken, e.g. merging units of different
    owners, ending a polity that still holds units, reusing an id) — raises and the change
    is not applied at all. ``mesh`` is needed by :class:`SnapEdge` only."""
    t = change.t
    units = state.units
    owner = dict(state.owner)
    controller = dict(state.controller)
    polities = dict(state.polities)
    occupied = dict(state.occupied_since)
    relations = list(state.relations)

    def known(fids: Iterable[FeatureId]) -> tuple[FeatureId, ...]:
        out = _ids(fids)
        for u in out:
            if u not in owner:
                raise KeyError(f"no unit {u!r}")
        return out

    def active(p: FeatureId, *, unowned: bool = False) -> FeatureId:
        p = parse_id(p)
        if p == UNOWNED:
            if unowned:
                return p
            raise ValueError(f"{UNOWNED} is not a polity here")
        rec = polities.get(p)
        if rec is None:
            raise KeyError(f"no polity {p!r}")
        if not rec.active:
            raise ValueError(f"polity {p} has ended")
        return p

    for op in change.ops:
        if isinstance(op, MovePoints):
            units = units.move_control_points(op.edge, op.indices, op.xy)
        elif isinstance(op, InsertPoint):
            units = units.insert_control_point(op.edge, op.index, op.xy)
        elif isinstance(op, RemovePoint):
            units = units.remove_control_point(op.edge, op.index)
        elif isinstance(op, MoveVertex):
            units = units.move_vertex(op.vertex, op.xy)
        elif isinstance(op, SnapEdge):
            if mesh is None:
                raise ValueError("SnapEdge needs the mesh")
            units = units.snap_edge(op.edge, mesh, op.tag)
        elif isinstance(op, SplitUnit):
            (u,) = known((op.unit,))
            before = set(units.ids) - {u}
            props = units.properties(u)
            units = units.split_face(u, op.path, ids=op.ids, properties=(props, props))
            o, c, split_since = owner.pop(u), controller.pop(u), occupied.pop(u, None)
            for new in sorted(set(units.ids) - before):  # may reuse the id ``u``
                owner[new], controller[new] = o, c
                if split_since is not None:
                    occupied[new] = split_since
        elif isinstance(op, MergeUnits):
            a, b = known((op.a, op.b))
            if owner[a] != owner[b] or controller[a] != controller[b]:
                raise ValueError(f"units {a} and {b} have different owners or controllers")
            before = set(units.ids)
            units = units.merge_faces(a, b, new_id=op.new_id)
            (new,) = sorted(set(units.ids) - (before - {a, b}))
            since = [occupied[x] for x in (a, b) if x in occupied]
            o, c = owner[a], controller[a]
            for x in (a, b):
                del owner[x], controller[x]
                occupied.pop(x, None)
            owner[new], controller[new] = o, c
            if since:
                occupied[new] = min(since)
        elif isinstance(op, Transfer):
            to = active(op.to, unowned=True)
            for u in known(op.units):
                owner[u] = controller[u] = to
                occupied.pop(u, None)
        elif isinstance(op, Occupy):
            by = active(op.by)
            for u in known(op.units):
                if controller[u] == by:
                    continue
                controller[u] = by
                if by == owner[u]:
                    occupied.pop(u, None)
                else:
                    occupied[u] = t
        elif isinstance(op, Release):
            for u in known(op.units):
                controller[u] = owner[u]
                occupied.pop(u, None)
        elif isinstance(op, FoundPolity):
            rec = op.record
            if rec.id in polities:
                raise ValueError(f"polity id {rec.id} is already used (ids are never reused)")
            if rec.ended is not None:
                raise ValueError(f"cannot found polity {rec.id} as ended")
            polities[rec.id] = rec if rec.founded is not None else replace(rec, founded=t)
            for u in known(op.units):
                owner[u] = controller[u] = rec.id
                occupied.pop(u, None)
        elif isinstance(op, EndPolity):
            p = active(op.id)
            held = sorted(u for u in owner if p in (owner[u], controller[u]))
            if held:
                raise ValueError(f"polity {p} still holds units {held[:3]}")
            polities[p] = replace(polities[p], ended=t)
            kept = []
            for r in relations:  # the polity's relations end with it (later ones are dropped)
                if p not in (r.a, r.b) or (r.end is not None and r.end <= t):
                    kept.append(r)
                elif r.start < t:
                    kept.append(replace(r, end=t))
            relations = kept
        elif isinstance(op, AddRelation):
            for p in (op.relation.a, op.relation.b):
                active(p)
            relations.append(op.relation)
        elif isinstance(op, SetPolityProperties):
            p = active(op.id)
            polities[p] = replace(polities[p], properties=freeze_properties(op.properties))
        else:  # pragma: no cover - the union is closed
            raise TypeError(f"unknown border operation {op!r}")
    return PolityState(
        units,
        owner,
        controller,
        polities,
        tuple(relations),
        occupied,
        state.version + 1,
        state.layer,
    )


def state_diff(old: PolityState, new: PolityState) -> frozenset[FeatureId]:
    """Units and polities that differ between two states: units added, removed, with a
    new polygon, owner or controller; polities added or with a changed record."""
    out: set[FeatureId] = set()
    for u in set(old.owner) | set(new.owner):
        if (
            u not in old.owner
            or u not in new.owner
            or (
                old.owner[u] != new.owner[u]
                or old.controller[u] != new.controller[u]
                or old.units.geometry(u) is not new.units.geometry(u)
            )
        ):
            out.add(u)
    for p in set(old.polities) | set(new.polities):
        if old.polities.get(p) != new.polities.get(p):
            out.add(p)
    return frozenset(out)


# ----------------------------------------------------------------------------- history


@dataclass(frozen=True, eq=False)
class BorderHistory:
    """The borders of a run through time, as a change log with checkpoints.

    Entry ``k`` holds from ``times[k]`` until the next time; ``changes[k]`` led to it
    (``None`` for the initial state). ``times`` are the times the changes were *applied*
    (in a run: the step; never decreasing), which may be later than a change's nominal
    ``change.t`` (a late change is applied at the next step); the change keeps its nominal
    time. Changes at one instant follow each other (the last wins).

    Only some states are kept (``checkpoints``: the first, every ``every``-th and the
    latest); any other is rebuilt on demand by replaying the changes from the checkpoint
    before it with :func:`apply_change` (pure and deterministic, so the rebuilt state
    equals the one the run used; it is a new object). So a long run keeps a bounded
    number of states, layers and their caches alive. ``mesh`` is needed to rebuild a
    state reached through :class:`SnapEdge`."""

    times: tuple[float, ...]
    changes: tuple[BorderChange | None, ...]
    checkpoints: tuple[tuple[int, PolityState], ...]
    every: int = CHECKPOINT_EVERY
    mesh: Mesh | None = None

    def __post_init__(self) -> None:
        n = len(self.times)
        if n == 0:
            raise ValueError("a border history needs an initial state")
        if len(self.changes) != n:
            raise ValueError("times and changes must have equal lengths")
        if self.every < 1:
            raise ValueError(f"every must be >= 1, got {self.every}")
        if self.changes[0] is not None:
            raise ValueError("the initial state has no change")
        for k in range(1, n):
            if self.changes[k] is None:
                raise ValueError(f"entry {k} needs the change that led to it")
            if self.times[k] < self.times[k - 1]:
                raise ValueError(f"times must not decrease: {self.times[k - 1]}, {self.times[k]}")
        keys = [k for k, _ in self.checkpoints]
        if keys != sorted(set(keys)) or not keys or keys[0] != 0 or keys[-1] != n - 1:
            raise ValueError("checkpoints must be sorted and hold the first and latest states")

    @classmethod
    def start(
        cls,
        t: float,
        state: PolityState,
        *,
        every: int = CHECKPOINT_EVERY,
        mesh: Mesh | None = None,
    ) -> BorderHistory:
        return cls((float(t),), (None,), ((0, state),), every, mesh)

    def record(
        self, state: PolityState, change: BorderChange, *, t: float | None = None
    ) -> BorderHistory:
        """A new history with ``state`` reached by ``change``, applied at ``t`` (default
        the change's time). ``ValueError`` naming the change if ``t`` is before the last
        time. The previous latest state is dropped unless it is a checkpoint."""
        at = change.t if t is None else float(t)
        if at < self.times[-1]:
            raise ValueError(
                f"border change {change.name or change.operation!r} at {at:g} comes after one "
                f"applied at {self.times[-1]:g}: changes must be recorded in time order"
            )
        k = len(self.times)
        kept = tuple((j, st) for j, st in self.checkpoints if j == 0 or j % self.every == 0)
        return BorderHistory(
            (*self.times, at), (*self.changes, change), (*kept, (k, state)), self.every, self.mesh
        )

    def apply(
        self, change: BorderChange, *, mesh: Mesh | None = None, t: float | None = None
    ) -> BorderHistory:
        """Apply ``change`` to the latest state and record it (at ``t``, default
        ``change.t``)."""
        return self.record(apply_change(self.latest, change, mesh=mesh or self.mesh), change, t=t)

    def __len__(self) -> int:
        return len(self.times)

    @property
    def latest(self) -> PolityState:
        return self.checkpoints[-1][1]

    def state(self, k: int) -> PolityState:
        """The ``k``-th state (rebuilt from the checkpoint before it if not kept)."""
        n = len(self.times)
        if not -n <= k < n:
            raise IndexError(f"no state {k} in a history of {n}")
        k %= n
        keys = [j for j, _ in self.checkpoints]
        i = bisect.bisect_right(keys, k) - 1
        j, st = self.checkpoints[i]
        for m in range(j + 1, k + 1):
            ch = self.changes[m]
            assert ch is not None
            st = apply_change(st, ch, mesh=self.mesh)
        return st

    @property
    def states(self) -> tuple[PolityState, ...]:
        """Every state, in order (rebuilds the ones not kept: for analysis, not runs)."""
        return tuple(self._iter_states())

    def _iter_states(self) -> Iterator[PolityState]:
        kept = dict(self.checkpoints)
        prev: PolityState | None = None
        for k in range(len(self.times)):
            if k in kept:
                prev = kept[k]
            else:
                ch = self.changes[k]
                assert ch is not None
                assert prev is not None
                prev = apply_change(prev, ch, mesh=self.mesh)
            yield prev

    def at(self, t: float) -> PolityState:
        """The state in force at ``t`` (``ValueError`` before the first time)."""
        k = bisect.bisect_right(self.times, float(t)) - 1
        if k < 0:
            raise ValueError(f"no border state before {self.times[0]} (asked {t})")
        return self.state(k)

    def changes_between(self, t0: float, t1: float) -> tuple[BorderChange, ...]:
        """Changes applied at ``t0 <= t < t1``."""
        return tuple(
            c
            for c, t in zip(self.changes[1:], self.times[1:], strict=True)
            if c is not None and t0 <= t < t1
        )

    def changes_of(self, fid: FeatureId) -> tuple[BorderChange, ...]:
        """The changes that touched unit or polity ``fid`` (:func:`state_diff`)."""
        fid = parse_id(fid)
        out = []
        prev: PolityState | None = None
        for k, st in enumerate(self._iter_states()):
            if prev is not None and fid in state_diff(prev, st):
                ch = self.changes[k]
                assert ch is not None
                out.append(ch)
            prev = st
        return tuple(out)

    def units_history(self) -> FeatureHistory[PartitionLayer]:
        """The units' geometry as a P2 :class:`~eranshahr.features.base.FeatureHistory`
        (a version per change that edited it, at its applied time; ``Change`` lists the
        units it touched)."""
        states = self._iter_states()
        prev = next(states)
        hist = FeatureHistory.start(
            self.times[0],
            prev.units,
            Source(SourceKind.SYNTHETIC, "units", "initial administrative units"),
        )
        for k, st in enumerate(states, start=1):
            if st.units is not prev.units:
                ch = self.changes[k]
                assert ch is not None
                hist = hist.record_edit(
                    st.units, self.times[k], ch.source, ch.operation, detail=ch.detail or ch.name
                )
            prev = st
        return hist


def replay(
    initial: PolityState,
    changes: Iterable[BorderChange],
    *,
    t0: float,
    mesh: Mesh | None = None,
) -> BorderHistory:
    """The history from ``initial`` (at ``t0``) through ``changes``, applied in time order
    (a stable sort: changes at one time keep their order). Deterministic: the same
    inputs give the same states. A change before ``t0`` is a ``ValueError``."""
    ordered = sorted(changes, key=lambda c: c.t)
    hist = BorderHistory.start(t0, initial, mesh=mesh)
    for ch in ordered:
        if ch.t < t0:
            raise ValueError(f"change {ch.name or ch.operation!r} at {ch.t} is before {t0}")
        hist = hist.apply(ch, mesh=mesh)
    return hist


# ----------------------------------------------------------------------------- membership


@dataclass(frozen=True, eq=False)
class GroupedMembership:
    """The polities' node shares (``state.polity.PolityMembership``): row ``p`` of
    ``shares`` is the sum of the unit shares of the units ``p`` controls (``by``).
    ``ids`` are the active polities, sorted (a polity with no unit has an empty row).

    When every active polity holds exactly one unit (faces are polities,
    :meth:`PolityState.from_faces`), ``shares`` is the units' rows themselves, so the
    results are bit-identical to :class:`~eranshahr.state.polity.Membership` of the same
    layer."""

    state: PolityState
    units: UnitShares
    by: Literal["owner", "controller"] = "controller"

    def __post_init__(self) -> None:
        if self.units.layer is not self.state.units:
            raise ValueError("the unit shares are of another units layer")

    @property
    def mesh(self) -> Mesh:
        return self.units.mesh

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        return self.state.active

    @cached_property
    def shares(self) -> scipy.sparse.csr_matrix:
        o = ownership_matrix(self.state, by=self.by)
        counts = np.diff(o.indptr)
        if len(counts) and np.all(counts == 1):
            out: scipy.sparse.csr_matrix = self.units.shares[o.indices]
            return out
        prod: scipy.sparse.csr_matrix = scipy.sparse.csr_matrix(o @ self.units.shares)
        return prod

    @cached_property
    def unowned(self) -> NDArray[np.float64]:
        """``(N,)`` each node's share in units of :data:`UNOWNED` (by ``by``)."""
        m = self.state.controller if self.by == "controller" else self.state.owner
        rows = [k for k, u in enumerate(self.state.units.ids) if m[u] == UNOWNED]
        out = np.zeros(self.mesh.n_nodes)
        if rows:
            out = np.asarray(self.units.shares[rows].sum(axis=0), dtype=np.float64).reshape(-1)
        out.setflags(write=False)
        return out

    @cached_property
    def main(self) -> NDArray[np.intp]:
        """Per node, the index (into ``ids``) of the polity holding the largest share
        (ties: the first), or ``-1`` outside every unit or where the units of
        :data:`UNOWNED` hold more than any polity."""
        n = self.mesh.n_nodes
        dense = self.shares.T.toarray() if len(self.ids) else np.zeros((n, 0))
        out = np.full(n, -1, dtype=np.intp)
        if dense.shape[1]:
            best = np.argmax(dense, axis=1)
            top = dense[np.arange(len(best)), best]
            has = (top > 0) & (top >= self.unowned)
            out[has] = best[has]
        out.setflags(write=False)
        return out

    def unowned_nodes(self) -> NDArray[np.intp]:
        """Nodes whose largest share is in units of no polity (reported apart)."""
        return np.flatnonzero((self.main < 0) & (self.unowned > 0)).astype(np.intp)

    def totals(self, values: ArrayLike) -> Mapping[FeatureId, float]:
        v = np.asarray(values, dtype=np.float64)
        sums = self.shares @ v
        return MappingProxyType({f: float(x) for f, x in zip(self.ids, sums, strict=True)})

    def nodes_of(self, fid: FeatureId) -> NDArray[np.intp]:
        return np.flatnonzero(self.main == self.ids.index(fid)).astype(np.intp)

    def property(self, fid: FeatureId, name: str) -> float:
        return self.state.property(fid, name)

    def node_property(self, name: str) -> NDArray[np.float64]:
        vals = np.array([self.state.property(f, name) for f in self.ids])
        covered = np.asarray(self.shares.sum(axis=0)).reshape(-1)
        out: NDArray[np.float64] = self.shares.T @ vals + (1.0 - np.minimum(covered, 1.0)) * float(
            POLITY_DEFAULTS[name]
        )
        return out
