"""Historical borders as ownership of administrative units (P6c, ``docs/p6-borders.md`` §3.4).

Polygon datasets of polities through time (Cliopatria) overlap a little, leave gaps (sea,
desert, unrecorded land) and are coarser than the mesh. They are **not** fitted into the
topological partition; instead, at each break year, every administrative unit goes to
the polity covering most of it:

1. :func:`timeline_rows`: the dataset's polity rows, mapped to polity ids by a
   ``crosswalk`` (scenario data: names change, ids do not; ``None`` drops a name; a name
   missing from the crosswalk is a ``KeyError``, so nothing is silently ignored) and
   projected to the plane;
2. :func:`ownership_timeline`: the break years (every first year and every last year + 1
   of a row in the period, and the period's start) and, at each, each unit's owner: the
   polity whose rows valid that year cover at least ``min_share`` of the unit's weight
   (default the nodes' lumped mass, i.e. area; a scenario passes mass x land fraction),
   else ``unclaimed`` (``state.borders.UNOWNED``). Ties go to the smaller id. Water
   bodies (units with the property ``water``, ``features.units``) are never owned: the
   datasets' polygons often take in the sea, and the sea has no tax payers. Coverage is
   sampled at the mesh nodes (a node counts for a polity whose polygon contains it), and a
   unit's coverage is the weight-averaged share of its nodes (``UnitShares``), so the
   assignment is a property of the units at the mesh's resolution, not of the polygons'
   detail;
3. :func:`apply_curated`: cited events (:class:`CuratedEvent`) replace the timeline for
   their units during ``[t, until)`` (e.g. Jovian's cession in 363 where the dataset
   moves the line only in 367); the timeline resumes at ``until``. The corrected timeline
   records which event decided each unit's owner (``Timeline.origin``).
   **Counterfactuals act on this timeline**, never on the changes derived from it
   (``suppress``: ``state.borders.Suppression``, each from its ``start`` on): a
   suppressed *correction* (an event that moves no unit, only keeps owners: ``to=None``
   or ``to`` already the owner) is undone, so the dataset shows again; a suppressed
   *transfer* (a curated event that moves units, or a dataset break, named by
   :func:`dataset_change_name`), and every change giving a unit to a suppressed actor or
   its successors, does not happen: the unit keeps its owner until the next change that
   is not suppressed reaches it (e.g. with no Arab conquest from 633 the Sasanian units
   stay Sasanian to the end; a later branch point hands them to the border model, P6d).
   Unknown names are a ``ValueError``;
4. :func:`timeline_changes`: the differences between consecutive breaks as
   ``BorderChange``\\ s of ``Transfer`` operations (one change per break and origin: the
   dataset, ``HISTORICAL:<dataset>``, or a curated event, with its own source and name),
   with ``FoundPolity`` when a polity first holds a unit, ``EndPolity`` when it loses its
   last unit and never holds one again (so the Sasanian end is the loss of its last unit
   in the study area), and ``AddRelation`` for the relations (from the dataset's
   ``RELATION`` rows, :func:`timeline_relations`, and curated ones) once both sides exist;
5. :func:`initial_state`: the ``PolityState`` at the first break.

Since the changes (with their ``FoundPolity``, ``EndPolity`` and relations) are derived
from the (corrected, possibly counterfactual) timeline, replaying :func:`initial_state`
with :func:`timeline_changes` reproduces its ownership exactly at every break, for any
suppression (``tests/data/test_border_timeline.py``). :class:`HistoricalPlan` bundles
the inputs and makes the changes for a given suppression (``systems.borders.
HistoricalBorders`` replans with it when an intervention suppresses something).
"""

from __future__ import annotations

import bisect
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import scipy.sparse
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.features.ids import FeatureId, parse_id
from eranshahr.features.partition import PartitionLayer
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.spec import Mesh
from eranshahr.state.borders import (
    UNOWNED,
    AddRelation,
    BorderChange,
    BorderOp,
    EndPolity,
    FoundPolity,
    PolityRecord,
    PolityState,
    Relation,
    Suppression,
    Transfer,
    as_suppression,
)
from eranshahr.state.polity import UnitShares

__all__ = [
    "CuratedEvent",
    "HistoricalPlan",
    "OwnershipRow",
    "Timeline",
    "TimelineRow",
    "apply_curated",
    "dataset_change_name",
    "initial_state",
    "ownership_timeline",
    "timeline_changes",
    "timeline_relations",
    "timeline_rows",
    "units_in_region",
]

DATASET: Final = "cliopatria"


@dataclass(frozen=True)
class TimelineRow:
    """A dataset row mapped to a polity: ``geometry`` planar, valid in the years
    ``first..last`` (inclusive)."""

    polity: FeatureId
    first: int
    last: int
    geometry: Any
    name: str = ""

    def valid_in(self, year: float) -> bool:
        return self.first <= year <= self.last


def timeline_rows(
    rows: Sequence[Any],
    crosswalk: Mapping[str, FeatureId | None],
    project: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    period: tuple[float, float] | None = None,
) -> tuple[TimelineRow, ...]:
    """The polity rows of ``rows`` (``CliopatriaRow``: ``name``, ``type``, ``from_year``,
    ``to_year``, lon/lat ``geometry``) mapped through ``crosswalk`` and projected with
    ``project`` (``(n, 2)`` lon/lat -> ``(n, 2)`` plane). Relations are skipped (see
    :func:`timeline_relations`); rows outside ``period`` (if given) too. ``KeyError``
    listing every polity name the crosswalk lacks."""
    out = []
    missing = set()
    for r in rows:
        if r.type == "RELATION":
            continue
        if period is not None and (r.to_year < period[0] or r.from_year > period[1]):
            continue
        if r.name not in crosswalk:
            missing.add(r.name)
            continue
        pid = crosswalk[r.name]
        if pid is None:
            continue
        geom = shapely.transform(r.geometry, project)
        geom = shapely.make_valid(geom)
        out.append(TimelineRow(parse_id(pid), int(r.from_year), int(r.to_year), geom, r.name))
    if missing:
        raise KeyError(f"the crosswalk does not map {sorted(missing)} (map them, or to None)")
    return tuple(out)


_ALLIANCE = re.compile(r"^\(Alliance between (.+) and (.+)\)$")
_SUBJECT = re.compile(r"^\((.+?) (?:nominally )?subject to (.+)\)$")


def timeline_relations(
    rows: Sequence[Any], crosswalk: Mapping[str, FeatureId | None]
) -> tuple[Relation, ...]:
    """Relations from the dataset's ``RELATION`` rows: ``(Alliance between A and B)`` an
    alliance, ``(A [nominally] subject to B)`` ``A`` a client of ``B``; consecutive rows of
    one relation merged (``end`` = last year + 1). Rows naming a polity the crosswalk
    drops or lacks are skipped (relations never decide ownership)."""
    spans: dict[tuple[str, FeatureId, FeatureId], list[tuple[int, int]]] = {}
    for r in rows:
        if r.type != "RELATION":
            continue
        m = _ALLIANCE.match(r.name)
        kind = "alliance"
        if m is None:
            m = _SUBJECT.match(r.name)
            kind = "client"
        if m is None:
            continue
        a, b = crosswalk.get(m.group(1)), crosswalk.get(m.group(2))
        if a is None or b is None or a == b:
            continue
        pa, pb = parse_id(a), parse_id(b)
        if kind == "alliance" and pb < pa:
            pa, pb = pb, pa
        spans.setdefault((kind, pa, pb), []).append((int(r.from_year), int(r.to_year)))
    out = []
    for (kind, a, b), years in sorted(spans.items()):
        years.sort()
        start, end = years[0][0], years[0][1] + 1
        for first, last in years[1:]:
            if first <= end:
                end = max(end, last + 1)
                continue
            out.append(Relation(kind, a, b, float(start), float(end)))  # type: ignore[arg-type]
            start, end = first, last + 1
        out.append(Relation(kind, a, b, float(start), float(end)))  # type: ignore[arg-type]
    return tuple(out)


# ----------------------------------------------------------------------------- timeline


@dataclass(frozen=True)
class OwnershipRow:
    """A run of one unit's ownership: ``polity`` from ``start`` until ``end``; ``share``:
    the smallest coverage of the unit by that polity at the breaks of the run (NaN where a
    curated event decided), ``source`` the dataset or the event."""

    unit: FeatureId
    polity: FeatureId
    start: float
    end: float
    source: Source
    share: float


@dataclass(frozen=True, eq=False)
class Timeline:
    """Units' owners at break times (see the module docstring). ``owners[k]`` holds from
    ``breaks[k]`` until the next break (the last until ``end``); ``share[k][u]`` is the
    coverage of unit ``u`` by its owner (``1 - largest coverage`` for unclaimed units;
    NaN where a curated event decided); ``origin[k][u]`` the name of the curated event
    that decided ``u``'s owner at break ``k`` (absent: the dataset)."""

    units: tuple[FeatureId, ...]
    breaks: tuple[float, ...]
    owners: tuple[Mapping[FeatureId, FeatureId], ...]
    share: tuple[Mapping[FeatureId, float], ...]
    end: float
    source: Source
    origin: tuple[Mapping[FeatureId, str], ...] = ()
    events: Mapping[str, CuratedEvent] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.breaks)
        if n == 0 or len(self.owners) != n or len(self.share) != n:
            raise ValueError("a timeline needs owners and shares at each of >= 1 breaks")
        if list(self.breaks) != sorted(set(self.breaks)):
            raise ValueError("breaks must increase")
        if not self.origin:
            object.__setattr__(self, "origin", tuple(MappingProxyType({}) for _ in range(n)))
        object.__setattr__(self, "events", MappingProxyType(dict(self.events)))

    def index_at(self, t: float) -> int:
        k = bisect.bisect_right(self.breaks, float(t)) - 1
        if k < 0:
            raise ValueError(f"no ownership before {self.breaks[0]} (asked {t})")
        return k

    def owner_at(self, t: float) -> Mapping[FeatureId, FeatureId]:
        return self.owners[self.index_at(t)]

    def polities(self) -> tuple[FeatureId, ...]:
        """Every polity holding a unit at some break, sorted (not ``UNOWNED``)."""
        return tuple(sorted({p for o in self.owners for p in o.values()} - {UNOWNED}))

    def rows(self) -> tuple[OwnershipRow, ...]:
        """The ownership as runs per unit (in unit order, then time)."""
        out = []
        for u in self.units:
            start = 0
            for k in range(1, len(self.breaks) + 1):
                if (
                    k < len(self.breaks)
                    and self.owners[k][u] == self.owners[start][u]
                    and (self.origin[k].get(u) == self.origin[start].get(u))
                ):
                    continue
                name = self.origin[start].get(u)
                src = self.events[name].source if name is not None else self.source
                shares = [self.share[j][u] for j in range(start, k)]
                out.append(
                    OwnershipRow(
                        u,
                        self.owners[start][u],
                        self.breaks[start],
                        self.breaks[k] if k < len(self.breaks) else self.end,
                        src,
                        float(np.min(shares)),
                    )
                )
                start = k
        return tuple(out)


def _node_mask(nodes: NDArray[np.float64], geom: Any) -> NDArray[np.bool_]:
    shapely.prepare(geom)
    out: NDArray[np.bool_] = shapely.intersects_xy(geom, nodes[:, 0], nodes[:, 1])
    return out


def _unit_weights(
    units: PartitionLayer, mesh: Mesh, weight: ArrayLike | None
) -> scipy.sparse.csr_matrix:
    """``(U, N)``: unit shares times the node weights (default the lumped mass)."""
    w = np.asarray(lumped_mass_vector(mesh) if weight is None else weight, dtype=np.float64)
    if w.shape != (mesh.n_nodes,):
        raise ValueError(f"weight must have one value per node ({mesh.n_nodes})")
    shares = UnitShares.of(units, mesh).shares
    out: scipy.sparse.csr_matrix = scipy.sparse.csr_matrix(shares @ scipy.sparse.diags(w))
    return out


def ownership_timeline(
    units: PartitionLayer,
    mesh: Mesh,
    rows: Sequence[TimelineRow],
    *,
    period: tuple[float, float],
    weight: ArrayLike | None = None,
    min_share: float = 0.5,
    unclaimed: FeatureId = UNOWNED,
    source: Source | None = None,
    nodes: ArrayLike | None = None,
) -> Timeline:
    """Each unit's owner at each break year in ``period = (t0, t1)`` (see the module
    docstring). ``period[1]`` is the timeline's end (exclusive). ``nodes``: the node
    coordinates the rows' geometry is in (default ``mesh.xy``, the plane; the global
    sphere has none: G5 passes the nodes' longitude/latitude and rows in degrees)."""
    t0, t1 = float(period[0]), float(period[1])
    if not t0 < t1:
        raise ValueError(f"need t0 < t1, got {period}")
    if not 0.0 < min_share <= 1.0:
        raise ValueError(f"min_share must be in (0, 1], got {min_share}")
    uw = _unit_weights(units, mesh, weight)
    total = np.asarray(uw.sum(axis=1)).reshape(-1)
    total = np.where(total > 0, total, 1.0)
    cuts = {float(r.first) for r in rows} | {float(r.last) + 1.0 for r in rows}
    breaks = sorted({t0} | {b for b in cuts if t0 < b < t1})
    nodes = np.asarray(mesh.xy if nodes is None else nodes, dtype=np.float64)
    masks: dict[int, NDArray[np.bool_]] = {}
    ids = units.ids
    water = {u for u in ids if units.properties(u).get("water")}
    owners: list[Mapping[FeatureId, FeatureId]] = []
    shares: list[Mapping[FeatureId, float]] = []
    for b in breaks:
        valid = [k for k, r in enumerate(rows) if r.valid_in(b)]
        by_polity: dict[FeatureId, NDArray[np.bool_]] = {}
        for k in valid:
            if k not in masks:
                masks[k] = _node_mask(nodes, rows[k].geometry)
            p = rows[k].polity
            by_polity[p] = by_polity[p] | masks[k] if p in by_polity else masks[k]
        polities = sorted(by_polity)
        if polities:
            m = np.column_stack([by_polity[p] for p in polities]).astype(np.float64)
            cover = np.asarray(uw @ m) / total[:, None]
            best = np.argmax(cover, axis=1)  # ties: the first, i.e. the smallest id
            top = cover[np.arange(len(ids)), best]
        else:
            best = np.zeros(len(ids), dtype=np.intp)
            top = np.zeros(len(ids))
        own: dict[FeatureId, FeatureId] = {}
        sh: dict[FeatureId, float] = {}
        for i, u in enumerate(ids):
            if u in water:
                own[u] = unclaimed
                sh[u] = 1.0
            elif polities and top[i] >= min_share:
                own[u] = polities[int(best[i])]
                sh[u] = float(top[i])
            else:
                own[u] = unclaimed
                sh[u] = float(1.0 - top[i])
        owners.append(MappingProxyType(own))
        shares.append(MappingProxyType(sh))
    src = source or Source(SourceKind.HISTORICAL, DATASET, "unit ownership by majority")
    return Timeline(tuple(ids), tuple(breaks), tuple(owners), tuple(shares), t1, src)


# ----------------------------------------------------------------------------- curated


@dataclass(frozen=True)
class CuratedEvent:
    """A cited border event that replaces the timeline for its units during
    ``[t, until)``: the units of ``region`` (planar; a unit belongs if at least
    ``min_share`` of its weight lies inside) that the timeline gives to one of ``from_``
    (any owner if empty) at some break in ``[t, until)`` and, if ``after`` is given, to
    ``to`` at ``after`` (a change the dataset dates too late), go to ``to``; ``to=None``:
    each keeps its owner from before ``t`` (the dataset records a raid or an occupation as
    a change of owner, or a change too early). ``source`` cites the evidence;
    ``operation`` and ``kind`` describe it (``Transfer.kind``). Events apply in time order,
    each to the timeline the earlier ones corrected; a later one wins for a unit both
    cover."""

    name: str
    t: float
    until: float
    region: Any
    to: FeatureId | None
    source: Source
    from_: tuple[FeatureId, ...] = ()
    detail: str = ""
    operation: str = "treaty"
    kind: str = "cession"
    min_share: float = 0.5
    after: float | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a curated event needs a name")
        if not self.t < self.until:
            raise ValueError(f"event {self.name!r}: need t < until, got {self.t}, {self.until}")
        if self.kind not in ("cession", "conquest", "secession", "union"):
            raise ValueError(f"event {self.name!r}: unknown kind {self.kind!r}")
        if self.after is not None and (self.to is None or self.after < self.t):
            raise ValueError(f"event {self.name!r}: ``after`` needs ``to`` and after >= t")
        if self.to is not None:
            object.__setattr__(self, "to", parse_id(self.to))
        object.__setattr__(self, "from_", tuple(parse_id(p) for p in self.from_))


def units_in_region(
    units: PartitionLayer,
    mesh: Mesh,
    region: Any,
    *,
    weight: ArrayLike | None = None,
    min_share: float = 0.5,
    nodes: ArrayLike | None = None,
) -> tuple[FeatureId, ...]:
    """Units with at least ``min_share`` of their weight (default area) at nodes inside
    ``region`` (planar; ``nodes``: the node coordinates ``region`` is in, default
    ``mesh.xy``), in unit order."""
    uw = _unit_weights(units, mesh, weight)
    total = np.asarray(uw.sum(axis=1)).reshape(-1)
    xy = np.asarray(mesh.xy if nodes is None else nodes, dtype=np.float64)
    inside = np.asarray(uw @ _node_mask(xy, region).astype(float)).reshape(-1)
    frac = inside / np.where(total > 0, total, 1.0)
    return tuple(u for u, f in zip(units.ids, frac, strict=True) if f >= min_share)


def dataset_change_name(source: Source, t: float) -> str:
    """The name of the dataset's change at break ``t`` (``"<dataset> <year>"``)."""
    return f"{source.name} {int(t)}"


@dataclass(frozen=True)
class _Applied:
    name: str
    t: float
    until: float
    units: tuple[FeatureId, ...]


def _fold(
    timeline: Timeline,
    events: Sequence[CuratedEvent],
    inside: Mapping[str, tuple[FeatureId, ...]],
    water: set[FeatureId],
    clip: Mapping[str, float],
    *,
    strict: bool,
) -> tuple[Timeline, dict[str, bool]]:
    """Apply ``events`` (in time order) one after the other, each to the timeline the
    earlier ones made; ``clip``: an event's ``until`` cut short (skipped if before its
    ``t``). Returns the timeline and, per applied event, whether it moves a unit (a
    *transfer*; else it only keeps owners: a *correction*)."""
    tl = timeline
    applied: list[_Applied] = []
    transfer: dict[str, bool] = {}
    for e in events:
        if not timeline.breaks[0] <= e.t < timeline.end:
            raise ValueError(f"event {e.name!r} at {e.t} is outside the timeline")
        until = min(e.until, clip.get(e.name, e.until))
        if until <= e.t:
            continue
        span = [e.t, *(b for b in tl.breaks if e.t < b < until)]
        seen = [tl.owner_at(b) for b in span]
        chosen = tuple(
            u
            for u in inside[e.name]
            if u not in water and (not e.from_ or any(o[u] in e.from_ for o in seen))
        )
        if e.after is not None:
            later = tl.owner_at(e.after)
            chosen = tuple(u for u in chosen if later[u] == e.to)
        if not chosen:
            if strict:
                raise ValueError(f"event {e.name!r} covers no unit (check its region and from_)")
            continue
        k = tl.index_at(e.t) - (1 if e.t in tl.breaks else 0)
        before = tl.owners[k] if k >= 0 else None
        if e.to is None and before is None:
            raise ValueError(f"event {e.name!r} keeps owners from before the timeline")
        transfer[e.name] = e.to is not None and (
            before is None or any(before[u] != e.to for u in chosen)
        )
        breaks = sorted(set(tl.breaks) | {e.t} | ({until} if until < tl.end else set()))
        owners, shares = [], []
        for b in breaks:
            k = tl.index_at(b)
            own = dict(tl.owners[k])
            sh = dict(tl.share[k])
            if e.t <= b < until:
                for u in chosen:
                    own[u] = e.to if e.to is not None else before[u]  # type: ignore[index]
                    sh[u] = float("nan")
            owners.append(MappingProxyType(own))
            shares.append(MappingProxyType(sh))
        tl = Timeline(tl.units, tuple(breaks), tuple(owners), tuple(shares), tl.end, tl.source)
        applied.append(_Applied(e.name, e.t, until, chosen))
    origin = []
    for b in tl.breaks:  # the last applied event covering a unit decided its owner
        org: dict[FeatureId, str] = {}
        for a in applied:
            if a.t <= b < a.until:
                for u in a.units:
                    org[u] = a.name
        origin.append(MappingProxyType(org))
    out = Timeline(
        tl.units,
        tl.breaks,
        tl.owners,
        tl.share,
        tl.end,
        tl.source,
        tuple(origin),
        {**timeline.events, **{e.name: e for e in events}},
    )
    return out, transfer


def _curate(
    timeline: Timeline,
    events: Sequence[CuratedEvent],
    inside: Mapping[str, tuple[FeatureId, ...]],
    water: set[FeatureId],
    suppress: Sequence[str | Suppression],
) -> Timeline:
    ordered = sorted(events, key=lambda e: e.t)
    full, transfer = _fold(timeline, ordered, inside, water, {}, strict=True)
    sups = [as_suppression(x) for x in suppress]
    if not sups:
        return full
    known = {e.name for e in ordered} | {
        dataset_change_name(timeline.source, b) for b in full.breaks[1:]
    }
    unknown = sorted({s.name for s in sups if s.name is not None} - known)
    if unknown:
        raise ValueError(f"no border change named {unknown}")
    clip: dict[str, float] = {}
    held: dict[str, float] = {}  # suppressed by the hold rule: name -> from
    for s in sups:
        if s.name is None:
            continue
        if s.name in transfer and not transfer[s.name]:  # a correction: undo it from then on
            clip[s.name] = min(clip.get(s.name, math.inf), s.start)
        else:
            held[s.name] = min(held.get(s.name, math.inf), s.start)
    actors = [s for s in sups if s.actor is not None]
    base = _fold(timeline, ordered, inside, water, clip, strict=False)[0] if clip else full

    def suppressed(label: str, new: FeatureId, t: float) -> bool:
        if label in held and t >= held[label]:
            return True
        return any(new in s.actors and t >= s.start for s in actors)

    cur = dict(base.owners[0])
    owners = [MappingProxyType(dict(cur))]
    shares = [base.share[0]]
    origin: list[Mapping[FeatureId, str]] = [base.origin[0]]
    for k in range(1, len(base.breaks)):
        b = base.breaks[k]
        prev, now = base.owners[k - 1], base.owners[k]
        org: dict[FeatureId, str] = {}
        sh = dict(base.share[k])
        for u in base.units:
            label = base.origin[k].get(u)
            if now[u] != prev[u] and not suppressed(
                label or dataset_change_name(base.source, b), now[u], b
            ):
                cur[u] = now[u]
            if cur[u] == now[u]:
                if label is not None:
                    org[u] = label
            else:
                sh[u] = float("nan")
        owners.append(MappingProxyType(dict(cur)))
        shares.append(MappingProxyType(sh))
        origin.append(MappingProxyType(org))
    return Timeline(
        base.units,
        base.breaks,
        tuple(owners),
        tuple(shares),
        base.end,
        base.source,
        tuple(origin),
        full.events,
    )


def _inside(
    events: Sequence[CuratedEvent],
    units: PartitionLayer,
    mesh: Mesh,
    weight: ArrayLike | None,
    nodes: ArrayLike | None = None,
) -> dict[str, tuple[FeatureId, ...]]:
    names = [e.name for e in events]
    if len(set(names)) != len(names):
        raise ValueError("curated events need distinct names")
    return {
        e.name: units_in_region(
            units, mesh, e.region, weight=weight, min_share=e.min_share, nodes=nodes
        )
        for e in events
    }


def _water(units: PartitionLayer) -> set[FeatureId]:
    return {u for u in units.ids if units.properties(u).get("water")}


def apply_curated(
    timeline: Timeline,
    events: Sequence[CuratedEvent],
    units: PartitionLayer,
    mesh: Mesh,
    *,
    weight: ArrayLike | None = None,
    suppress: Sequence[str | Suppression] = (),
    nodes: ArrayLike | None = None,
) -> Timeline:
    """The timeline corrected by ``events`` and, if given, changed by the counterfactual
    ``suppress`` (see the module docstring; water units are left alone). Event times and
    ``until`` become breaks (within the timeline's span). An event with no unit is a
    ``ValueError`` (its region or ``from_`` is wrong), so is a suppressed name that is
    neither an event nor a dataset break (:func:`dataset_change_name`). ``nodes``: the
    node coordinates of the events' regions (default ``mesh.xy``)."""
    inside = _inside(events, units, mesh, weight, nodes)
    return _curate(timeline, events, inside, _water(units), suppress)


# ----------------------------------------------------------------------------- changes


def _record(polity: FeatureId, records: Mapping[FeatureId, PolityRecord]) -> PolityRecord:
    rec = records.get(polity)
    return rec if rec is not None else PolityRecord(polity)


def initial_state(
    timeline: Timeline,
    units: PartitionLayer,
    records: Mapping[FeatureId, PolityRecord] = MappingProxyType({}),
    relations: Sequence[Relation] = (),
    *,
    layer: str = "polities",
) -> PolityState:
    """The state at the first break: owners (= controllers) from the timeline; a record
    (``records``, else a bare one) for each polity holding a unit; the ``relations``
    active then between those polities."""
    if tuple(units.ids) != timeline.units:
        raise ValueError("the timeline is of other units")
    own = dict(timeline.owners[0])
    held = sorted(set(own.values()) - {UNOWNED})
    polities = {p: _record(p, records) for p in held}
    t0 = timeline.breaks[0]
    rel = tuple(r for r in relations if r.active(t0) and r.a in polities and r.b in polities)
    return PolityState(units, own, own, polities, rel, layer=layer)


def timeline_changes(
    timeline: Timeline,
    records: Mapping[FeatureId, PolityRecord] = MappingProxyType({}),
    relations: Sequence[Relation] = (),
) -> tuple[BorderChange, ...]:
    """The changes taking :func:`initial_state` through the timeline (see the module
    docstring). At each break: one change per origin (the dataset first, then the curated
    events in time order) holding the transfers it decided, ``FoundPolity`` first in the
    change that first gives a polity a unit, ``EndPolity`` last in the break's last change
    for a polity that holds nothing from then on; ``AddRelation`` (in a change of the
    dataset's source, operation ``relation``) at a relation's start, or when both sides
    first exist (relations ended by then, or with a side ended, are skipped)."""
    breaks = timeline.breaks
    held_at = [set(o.values()) - {UNOWNED} for o in timeline.owners]
    later: list[set[FeatureId]] = [set() for _ in breaks]
    acc: set[FeatureId] = set()
    for k in range(len(breaks) - 1, -1, -1):
        later[k] = set(acc)
        acc |= held_at[k]
    founded = set(held_at[0])
    ended: set[FeatureId] = set()
    added: set[Relation] = {
        r for r in relations if r.active(breaks[0]) and r.a in founded and r.b in founded
    }
    out: list[BorderChange] = []
    rel_times = sorted({r.start for r in relations if breaks[0] < r.start < timeline.end})
    times = sorted(set(breaks[1:]) | set(rel_times))
    for t in times:
        # (origin, event name, ops); origin: "dataset", "event" or "relation"
        changes: list[tuple[str, str, list[BorderOp]]] = []
        if t in breaks:
            k = breaks.index(t)
            prev, cur = timeline.owners[k - 1], timeline.owners[k]
            groups: dict[tuple[float, str], dict[FeatureId, list[FeatureId]]] = {}
            for u in timeline.units:
                if prev[u] == cur[u]:
                    continue
                name = timeline.origin[k].get(u)
                key = (-1.0, "") if name is None else (timeline.events[name].t, name)
                groups.setdefault(key, {}).setdefault(cur[u], []).append(u)
            for key in sorted(groups):
                name = key[1]
                found: list[BorderOp] = []
                moves: list[BorderOp] = []
                kind = timeline.events[name].kind if name else "cession"
                for to in sorted(groups[key]):
                    if to != UNOWNED and to not in founded:
                        found.append(FoundPolity(_record(to, records)))
                        founded.add(to)
                    moves.append(Transfer(tuple(sorted(groups[key][to])), to, kind))  # type: ignore[arg-type]
                changes.append(("event" if name else "dataset", name, found + moves))
            gone = sorted(
                p for p in held_at[k - 1] - held_at[k] if p not in later[k] and p not in ended
            )
            if gone:
                if not changes:
                    changes.append(("dataset", "", []))
                for p in gone:
                    changes[-1][2].append(EndPolity(p, "holds no unit any more"))
                    ended.add(p)
        rel_ops: list[BorderOp] = []
        for r in sorted(relations, key=lambda r: (r.start, r.kind, r.a, r.b)):
            if r in added or not r.active(t):
                continue
            if r.a in founded and r.b in founded and r.a not in ended and r.b not in ended:
                rel_ops.append(AddRelation(r))
                added.add(r)
        if rel_ops:
            changes.append(("relation", "", rel_ops))
        for origin, name, ops in changes:
            if not ops:
                continue
            if origin != "event":
                out.append(
                    BorderChange(
                        t,
                        tuple(ops),
                        Source(
                            timeline.source.kind, timeline.source.name, f"rows valid in {int(t)}"
                        ),
                        "relation" if origin == "relation" else "timeline",
                        name=dataset_change_name(timeline.source, t)
                        + (" relations" if origin == "relation" else ""),
                    )
                )
            else:
                e = timeline.events[name]
                out.append(
                    BorderChange(t, tuple(ops), e.source, e.operation, name=e.name, detail=e.detail)
                )
    return tuple(out)


@dataclass(frozen=True, eq=False)
class HistoricalPlan:
    """A dataset timeline, its curated events and what the changes need (records,
    relations): :meth:`changes` for any suppression (``systems.borders.ChangePlan``)."""

    raw: Timeline
    events: tuple[CuratedEvent, ...]
    units: PartitionLayer
    mesh: Mesh
    weight: NDArray[np.float64] | None = None
    records: Mapping[FeatureId, PolityRecord] = field(default_factory=dict)
    relations: tuple[Relation, ...] = ()
    nodes: NDArray[np.float64] | None = None
    """The node coordinates of the events' regions (``None``: ``mesh.xy``; the global
    sphere: longitude/latitude, G5)."""

    def __post_init__(self) -> None:
        if tuple(self.units.ids) != self.raw.units:
            raise ValueError("the timeline is of other units")
        object.__setattr__(
            self,
            "_inside",
            _inside(self.events, self.units, self.mesh, self.weight, self.nodes),
        )
        object.__setattr__(self, "_memo", {})

    def timeline(self, suppress: Sequence[str | Suppression] = ()) -> Timeline:
        key = tuple(as_suppression(x) for x in suppress)
        memo: dict[tuple[Suppression, ...], Timeline] = self._memo  # type: ignore[attr-defined]
        if key not in memo:
            memo[key] = _curate(
                self.raw,
                self.events,
                self._inside,  # type: ignore[attr-defined]
                _water(self.units),
                key,
            )
        return memo[key]

    def names(self) -> frozenset[str]:
        """The names a suppression may give: the curated events and the dataset breaks."""
        tl = self.timeline()
        return frozenset(
            {e.name for e in self.events}
            | {dataset_change_name(tl.source, b) for b in tl.breaks[1:]}
        )

    def changes(self, suppress: Sequence[str | Suppression] = ()) -> tuple[BorderChange, ...]:
        return timeline_changes(self.timeline(suppress), self.records, self.relations)

    def initial(self, layer: str = "polities") -> PolityState:
        return initial_state(self.timeline(), self.units, self.records, self.relations, layer=layer)
