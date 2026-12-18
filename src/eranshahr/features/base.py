"""Feature layers, regions, histories and effects: the protocols every feature kind shares.

Coordinates are planar metres. Geometry is returned as shapely objects. A feature layer
polygonises its curves at its *own* tolerance (``tol``, metres: the maximum distance
between the true curve and the polyline standing in for it), fixed when the layer is
built. Its invariants (no crossings, no overlaps, faces tiling the domain) are validated
at that tolerance and hold only there, so the protocol offers no other.

Ownership: protocols, ``PolygonRegion``, ``FeatureRegion``, ``region_mask``,
``FeatureKind``/``feature_kind``, ``FeatureHistory``/``diff_layers`` and ``load_effects``
are contracts (complete). ``apply_effects`` and ``apply_routing_effects`` are owned by
impl-areanet.
"""

from __future__ import annotations

import bisect
import dataclasses
import heapq
import itertools
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol, runtime_checkable

import numpy as np
import shapely

from eranshahr import plugins
from eranshahr.core.provenance import Source, SourceKind
from eranshahr.core.rng import RngStreams
from eranshahr.features.ids import FeatureId
from eranshahr.layers.base import Points
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.override import MaskFn, Override

if TYPE_CHECKING:
    from eranshahr.mesh.spec import Mesh
    from eranshahr.space.routing import RoutingGraph

__all__ = [
    "AREA",
    "NETWORK",
    "PARTITION",
    "RIVER",
    "Change",
    "Effect",
    "EffectContext",
    "EffectOrder",
    "EffectOrderError",
    "FeatureHistory",
    "FeatureKind",
    "FeatureLayer",
    "FeatureRegion",
    "OrderEdge",
    "PolygonRegion",
    "Properties",
    "Region",
    "apply_effects",
    "apply_routing_effects",
    "diff_layers",
    "effect_order_graph",
    "feature_kind",
    "freeze_properties",
    "load_effects",
    "order_effects",
    "region_mask",
]

PARTITION: Final = "partition"
AREA: Final = "area"
NETWORK: Final = "network"
RIVER: Final = "river"

type Properties = Mapping[str, float]
"""Numeric properties of a feature (e.g. ``{"cost_factor": 0.002}``). Never names."""


def freeze_properties(props: Mapping[str, float] | None) -> Properties:
    """A read-only copy of ``props`` with every value converted to a finite ``float``."""
    out: dict[str, float] = {}
    for key, value in sorted((props or {}).items()):
        if not isinstance(key, str) or not key:
            raise ValueError(f"property keys must be non-empty strings, got {key!r}")
        v = float(value)
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError(f"property {key!r} must be finite, got {value}")
        out[key] = v
    return MappingProxyType(out)


# ----------------------------------------------------------------------------- regions


@runtime_checkable
class Region(Protocol):
    """Something that can be integrated over: a polygonal area of the plane."""

    def polygon(self, tol: float | None = None) -> Any:
        """A valid shapely ``Polygon`` or ``MultiPolygon`` for the region.

        ``tol`` (metres) is a hint for regions bounded by curves that are not already
        polygonised at a validated tolerance; ``None`` lets the region choose. Polygonal
        regions and feature regions ignore it (feature layers always polygonise at their
        own tolerance, where their validity is guaranteed)."""
        ...


@dataclass(frozen=True, eq=False)
class PolygonRegion:
    """A fixed polygonal region (shapely ``Polygon``/``MultiPolygon``)."""

    geometry: Any

    def __post_init__(self) -> None:
        if shapely.get_type_id(self.geometry) not in (3, 6):
            raise TypeError("PolygonRegion needs a shapely Polygon or MultiPolygon")
        if not shapely.is_valid(self.geometry):
            raise ValueError(f"invalid polygon: {shapely.is_valid_reason(self.geometry)}")

    @classmethod
    def from_ring(cls, ring: Any, holes: Sequence[Any] = ()) -> PolygonRegion:
        """From an outer ring (``(k, 2)`` coordinates) and optional hole rings."""
        return cls(shapely.Polygon(ring, list(holes)))

    def polygon(self, tol: float | None = None) -> Any:
        return self.geometry


# ------------------------------------------------------------------------ feature layers


@runtime_checkable
class FeatureLayer(Protocol):
    """A set of features with stable IDs, as an immutable value.

    Every edit on a concrete layer returns a new layer and leaves the old one valid and
    unchanged; an invalid edit raises ``TopologyError`` instead. Layers are values: keep
    old versions in a :class:`FeatureHistory` to explain change over time.
    """

    @property
    def kind(self) -> str:
        """``"partition"``, ``"area"``, ``"network"``, ``"river"``, or a plugin's kind."""
        ...

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        """IDs of the features, sorted."""
        ...

    def geometry(self, fid: FeatureId) -> Any:
        """Shapely geometry of feature ``fid``, polygonised at the layer's own tolerance:
        ``Polygon``/``MultiPolygon`` for areal features, ``LineString``/
        ``MultiLineString`` for linear ones, ``Point``/``MultiPoint`` for point features
        (e.g. a dam). ``KeyError`` for an unknown ID."""
        ...

    def properties(self, fid: FeatureId) -> Properties:
        """Numeric properties of ``fid`` (empty mapping if none). ``KeyError`` if unknown."""
        ...


@dataclass(frozen=True, eq=False)
class FeatureRegion:
    """The region covered by an areal feature, for ``integrate``-style APIs. Always the
    layer's own polygon (``tol`` is ignored)."""

    layer: FeatureLayer
    fid: FeatureId

    def polygon(self, tol: float | None = None) -> Any:
        geom = self.layer.geometry(self.fid)
        if shapely.get_type_id(geom) not in (3, 6):
            raise TypeError(f"feature {self.fid} is not areal ({geom.geom_type})")
        return geom


def region_mask(region: Region, tol: float | None = None) -> MaskFn:
    """A ``where`` mask for :class:`~eranshahr.layers.override.Override`: true at points
    inside ``region`` or on its boundary (``shapely.intersects_xy`` on a prepared copy of
    ``region.polygon(tol)``, polygonised once, here). Time is ignored."""
    poly = region.polygon(tol)
    shapely.prepare(poly)

    def mask(_t: float, points: Points) -> Any:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return shapely.intersects_xy(poly, pts[:, 0], pts[:, 1])

    return mask


# -------------------------------------------------------------------------- feature kinds


@dataclass(frozen=True, slots=True)
class FeatureKind:
    """A kind of feature layer, as registered in the ``eranshahr.features`` plugin group.

    ``kind`` is the string the layers report as ``FeatureLayer.kind``; ``layer_type`` is
    their class (constructed with the kind's own arguments: feature layers need at least a
    tolerance, and a partition a domain, so there is no generic empty layer).
    The plugin factory takes no arguments and returns a ``FeatureKind``.
    """

    kind: str
    layer_type: type[Any]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.kind or self.kind != self.kind.strip():
            raise ValueError(f"invalid feature kind {self.kind!r}")


def feature_kind(name: str) -> FeatureKind:
    """The feature kind registered as ``name`` (built in: ``"partition"``, ``"area"``,
    ``"network"``, ``"river"``). ``PluginError`` if unknown; ``TypeError`` if the plugin does not
    return a :class:`FeatureKind` whose ``kind`` is ``name``."""
    obj = plugins.create(plugins.FEATURES, name)
    if not isinstance(obj, FeatureKind) or obj.kind != name:
        raise TypeError(f"feature kind plugin {name!r} returned {obj!r}, not FeatureKind({name!r})")
    return obj


def partition_kind() -> FeatureKind:
    """Built-in ``"partition"`` kind (plugin factory)."""
    from eranshahr.features.partition import PartitionLayer

    return FeatureKind(PARTITION, PartitionLayer, "faces tiling the domain (polities)")


def area_kind() -> FeatureKind:
    """Built-in ``"area"`` kind (plugin factory)."""
    from eranshahr.features.area import AreaLayer

    return FeatureKind(AREA, AreaLayer, "non-overlapping closed outlines (city extents)")


def network_kind() -> FeatureKind:
    """Built-in ``"network"`` kind (plugin factory)."""
    from eranshahr.features.network import NetworkLayer

    return FeatureKind(NETWORK, NetworkLayer, "planar graph of curve edges (roads)")


def river_kind() -> FeatureKind:
    """Built-in ``"river"`` kind (plugin factory)."""
    from eranshahr.features.river import RiverLayer

    return FeatureKind(
        RIVER, RiverLayer, "downstream-directed centrelines with width profiles (rivers)"
    )


# ----------------------------------------------------------------------------- history


@dataclass(frozen=True, slots=True)
class Change:
    """Why and how a feature layer changed at time ``t`` (astronomical years).

    ``source`` gives the reason with its provenance kind: a scenario assumption
    (``OVERRIDE``), an intervention, historical data, or a system (``MODEL``).
    ``operation`` names the edit (``"move_vertex"``, ``"split_face"``, ``"add_area"``,
    ...). ``added``/``removed``/``modified`` list the feature IDs involved, *including*
    features changed as a side effect (the neighbour of a moved vertex, road pieces split
    by a crossing); :func:`diff_layers` computes them, and
    :meth:`FeatureHistory.record_edit` fills them in.

    IDs are the layer's current feature IDs. For networks these are edge pieces; label
    tables key on origins, so explain an origin through ``NetworkLayer.pieces(origin)``.
    """

    t: float
    source: Source
    operation: str
    added: tuple[FeatureId, ...] = ()
    removed: tuple[FeatureId, ...] = ()
    modified: tuple[FeatureId, ...] = ()
    detail: str = ""

    @property
    def affected(self) -> frozenset[FeatureId]:
        return frozenset((*self.added, *self.removed, *self.modified))


@dataclass(frozen=True)
class FeatureHistory[L: FeatureLayer]:
    """Time-stamped versions of one feature layer, and the changes between them.

    ``versions[k]`` is valid from ``times[k]`` until the next version. ``changes[k]``
    (for ``k >= 1``) led from ``versions[k - 1]`` to ``versions[k]``; ``changes[0]``
    records where the initial version came from. Times never decrease; several versions
    may share a time (edits applied in sequence at one instant), and the last wins.
    Immutable: :meth:`record` returns a new history.
    """

    times: tuple[float, ...]
    versions: tuple[L, ...]
    changes: tuple[Change, ...]
    _index: Mapping[FeatureId, tuple[int, ...]] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        if not self.versions:
            raise ValueError("a history needs an initial version")
        if not (len(self.times) == len(self.versions) == len(self.changes)):
            raise ValueError("times, versions and changes must have equal lengths")
        for k, (t, ch) in enumerate(zip(self.times, self.changes, strict=True)):
            if ch.t != t:
                raise ValueError(f"change {k} is at t={ch.t} but its version at t={t}")
            if k and t < self.times[k - 1]:
                raise ValueError(f"times must not decrease: {self.times[k - 1]} then {t}")
        index: dict[FeatureId, list[int]] = {}
        for k, ch in enumerate(self.changes):
            for fid in sorted(ch.affected):
                index.setdefault(fid, []).append(k)
        object.__setattr__(
            self, "_index", MappingProxyType({f: tuple(ks) for f, ks in index.items()})
        )

    @classmethod
    def start(cls, t: float, layer: L, source: Source, *, detail: str = "") -> FeatureHistory[L]:
        """A history whose first version is ``layer`` at ``t``, created by ``source``."""
        initial = Change(t, source, "create", added=tuple(layer.ids), detail=detail)
        return cls((t,), (layer,), (initial,))

    @property
    def latest(self) -> L:
        return self.versions[-1]

    def record(self, layer: L, change: Change) -> FeatureHistory[L]:
        """This history with ``layer`` appended as the version produced by ``change``.

        ``ValueError`` if ``change.added``/``change.removed`` do not match the IDs that
        appear in/disappear from ``layer`` relative to :attr:`latest` (``modified`` is the
        caller's; :meth:`record_edit` computes it).
        """
        if change.t < self.times[-1]:
            raise ValueError(
                f"change at t={change.t} precedes the latest version ({self.times[-1]})"
            )
        old, new = set(self.latest.ids), set(layer.ids)
        if set(change.added) != new - old or set(change.removed) != old - new:
            raise ValueError(
                f"change {change.operation!r} lists added={sorted(change.added)}, "
                f"removed={sorted(change.removed)} but the layer gained {sorted(new - old)} "
                f"and lost {sorted(old - new)}"
            )
        return FeatureHistory(
            (*self.times, change.t), (*self.versions, layer), (*self.changes, change)
        )

    def record_edit(
        self, layer: L, t: float, source: Source, operation: str, *, detail: str = ""
    ) -> FeatureHistory[L]:
        """:meth:`record` with ``added``/``removed``/``modified`` computed by
        :func:`diff_layers` from :attr:`latest` to ``layer``."""
        added, removed, modified = diff_layers(self.latest, layer)
        change = Change(t, source, operation, added, removed, modified, detail)
        return self.record(layer, change)

    def at(self, t: float) -> L:
        """The version in force at ``t``: the last one recorded at or before ``t``."""
        if t < self.times[0]:
            raise ValueError(f"t={t} precedes the history's start ({self.times[0]})")
        return self.versions[bisect.bisect_right(self.times, t) - 1]

    def changes_between(self, t0: float, t1: float) -> tuple[Change, ...]:
        """Changes with ``t0 <= t < t1``, in order."""
        return tuple(ch for ch in self.changes if t0 <= ch.t < t1)

    def changes_of(self, fid: FeatureId) -> tuple[Change, ...]:
        """Every change that added, removed or modified ``fid``, in order: why it is
        where it is."""
        return tuple(self.changes[k] for k in self._index.get(fid, ()))


def diff_layers(
    old: FeatureLayer, new: FeatureLayer
) -> tuple[tuple[FeatureId, ...], tuple[FeatureId, ...], tuple[FeatureId, ...]]:
    """``(added, removed, modified)`` feature IDs from ``old`` to ``new``, each sorted.

    ``modified``: IDs in both whose geometry (compared exactly after
    ``shapely.normalize``) or properties differ, or, for layers that carry more per
    feature than geometry and scalar properties, whose ``feature_data(fid)`` differs. A
    layer may define that optional method (returning a value compared with ``==``, e.g.
    a tuple of floats); ``RiverLayer`` does, for its width and discharge profiles.
    """
    a, b = set(old.ids), set(new.ids)
    data_old = getattr(old, "feature_data", None)
    data_new = getattr(new, "feature_data", None)
    modified = []
    for fid in sorted(a & b):
        g0 = shapely.normalize(old.geometry(fid))
        g1 = shapely.normalize(new.geometry(fid))
        if (
            not shapely.equals_exact(g0, g1, 0.0)
            or dict(old.properties(fid)) != dict(new.properties(fid))
            or (callable(data_old) and callable(data_new) and data_old(fid) != data_new(fid))
        ):
            modified.append(fid)
    return tuple(sorted(b - a)), tuple(sorted(a - b)), tuple(modified)


# ----------------------------------------------------------------------------- effects


@dataclass(frozen=True, eq=False)
class EffectContext:
    """What an effect may look at.

    - ``t``: the time (astronomical years) the effects are evaluated for;
    - ``mesh``: the run's mesh;
    - ``features``: the feature layers in force at ``t``, by name (``"polities"``,
      ``"roads"``, ...);
    - ``layers``: the world's field layers *before* any effect is applied (elevation,
      water, ...), so an effect can depend on terrain; :func:`apply_effects` stacks the
      effects' overrides on these. While applying, each hook (``overrides`` and
      ``routing``) is given a copy of the context whose ``layers`` also carry the
      overrides of the effect's *ancestors* in the ordering graph
      (:func:`effect_order_graph`), and nothing else;
    - ``rng``: the run's random streams, if the effect needs randomness (draw from
      ``rng.stream("effect", effect.name, ...)`` so other consumers are unaffected);
    - ``polity_state``: the run's current ``state.borders.PolityState`` (units and their
      ownership, P6), or ``None``. Effects that read it declare ``"polities"`` in
      :attr:`Effect.feature_inputs`.
    """

    t: float
    mesh: Mesh
    features: Mapping[str, FeatureLayer]
    layers: LayerSet = field(default_factory=LayerSet)
    rng: RngStreams | None = None
    polity_state: Any = None


class EffectOrderError(ValueError):
    """The effects cannot be ordered: a cycle of ordering constraints, a ``depends_on``
    naming an effect that is not among those applied, an effect naming itself, or two
    effects with the same name."""


_ORDER_KINDS: Final = ("depends_on", "after", "before")


class Effect:
    """How features act on the world. Subclass, set ``name``, override the hooks you need.

    Hooks are optional; the defaults do nothing. Effects must be deterministic functions
    of their constructor arguments and the context; randomness comes only from
    ``ctx.rng``.

    Effects are plugins: entry-point group ``eranshahr.effects``, whose zero-argument
    factory returns an ``Effect`` (see ``eranshahr.plugins``); :func:`load_effects` and the
    ``apply_*`` functions accept plugin names in place of effect objects.

    Order is declared, not given (class attributes, or set per instance in
    ``__init__``; tuples of effect names):

    - ``depends_on`` (hard): this effect runs after those, which must be applied too
      (:class:`EffectOrderError` otherwise). Declare only what the effect cannot do
      without.
    - ``after`` (soft): runs after those effects *if they are applied*; ignored for
      absent ones.
    - ``before`` (soft): runs before those effects if they are applied.

    The ``apply_*`` functions build one graph from the three (:func:`effect_order_graph`)
    and apply the effects in its topological order, ties by name, so the order of the
    list passed in never matters. Whatever is *not* constrained is ordered by name, and
    routing hooks act on the graph their predecessors produced: an effect whose result
    depends on another's arcs (walls cutting road arcs, rivers charging canal arcs)
    must say so with ``after``/``before``/``depends_on``.
    """

    name: str = ""
    depends_on: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    before: tuple[str, ...] = ()
    routing_inputs: tuple[str, ...] = ()
    """Layers the :meth:`routing` hook reads at ``ctx.t`` (beyond the terrain cost): the
    simulation watches them and rebuilds the routing graph when they change enough
    (:class:`~eranshahr.engine.simulation.Simulation`, ``graph_change``)."""
    feature_inputs: tuple[str, ...] | None = None
    """Feature layers the hooks read from ``ctx.features`` (P6). ``None`` (the default)
    means "possibly any": the simulation re-applies the effect whenever the borders
    change (``ctx.polity_state``, the feature ``"polities"``). An effect that declares
    the names it reads (``("roads",)``) is re-applied for border changes only if it
    names ``"polities"``, so moving a border does not rebuild the routing graph."""

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        """Overrides to stack on named layers, e.g. ``{"water": [Override(...)]}``.

        Each must have kind ``SourceKind.OVERRIDE``; :func:`apply_effects` stamps the
        effect's name on it so provenance shows which effect changed a value. The
        overrides may capture feature geometry at ``ctx.t``: they describe the world at
        that time (see :func:`apply_effects`).
        """
        return {}

    def routing_key(self, t: float) -> Hashable | None:
        """A value that changes exactly when the :meth:`routing` hook's result changes
        with time alone (P7: the sea-level step). ``None`` (the default): no key; the
        simulation then watches only :attr:`routing_inputs`. When an effect's key at an
        instant differs from its key when the graph was built, the simulation rebuilds
        the graph (:class:`~eranshahr.engine.simulation.Simulation`)."""
        return None

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        """A transformed routing graph (remove or penalise arcs, add nodes and arcs).
        Label added arcs with the effect's name (``graph.with_edges(..., label=self.name)``
        for two-way connections, ``graph.with_arcs`` for one-way ones). The graph passed
        in holds the arcs of every effect applied before this one (see
        :func:`apply_routing_effects`)."""
        return graph


def load_effects(effects: Iterable[Effect | str]) -> tuple[Effect, ...]:
    """Effect objects for ``effects``, in order: an ``Effect`` is kept as it is; a string is
    the name of an ``eranshahr.effects`` plugin, created with ``plugins.create``.
    ``PluginError`` for unknown names; ``TypeError`` if a plugin does not return an
    ``Effect`` or an item is neither."""
    out: list[Effect] = []
    for item in effects:
        if isinstance(item, str):
            obj = plugins.create(plugins.EFFECTS, item)
            if not isinstance(obj, Effect):
                raise TypeError(f"effect plugin {item!r} returned {type(obj).__name__}")
            out.append(obj)
        elif isinstance(item, Effect):
            out.append(item)
        else:
            raise TypeError(f"expected an Effect or a plugin name, got {type(item).__name__}")
    return tuple(out)


@dataclass(frozen=True)
class OrderEdge:
    """One edge of the ordering graph: ``first`` is applied before ``then`` because
    effect ``declared_by`` declared ``kind`` (``"depends_on"``, ``"after"`` or
    ``"before"``) naming the other one."""

    first: str
    then: str
    kind: str
    declared_by: str

    def __str__(self) -> str:
        return f"{self.first} -> {self.then} ({self.kind}, declared by {self.declared_by!r})"


@dataclass(frozen=True)
class EffectOrder:
    """The resolved ordering graph of a set of effects (:func:`effect_order_graph`).

    ``names``: the effects in application order; ``edges``: every constraint between
    effects that are applied (a soft constraint naming an absent effect produces no
    edge), sorted. Two declarations of the same precedence are two edges.
    """

    names: tuple[str, ...]
    edges: tuple[OrderEdge, ...]

    def ancestors(self, name: str) -> tuple[str, ...]:
        """The effects ordered before ``name`` through any chain of edges, in application
        order: those whose overrides ``name``'s hooks see. ``KeyError`` for an unknown
        name."""
        if name not in self.names:
            raise KeyError(f"no effect named {name!r} in {list(self.names)}")
        preds: dict[str, set[str]] = {}
        for edge in self.edges:
            preds.setdefault(edge.then, set()).add(edge.first)
        found: set[str] = set()
        stack = [name]
        while stack:
            for p in preds.get(stack.pop(), ()):
                if p not in found:
                    found.add(p)
                    stack.append(p)
        return tuple(n for n in self.names if n in found)

    def reasons(self, first: str, then: str) -> tuple[OrderEdge, ...]:
        """The edges ``first -> then`` (empty if there is no direct constraint)."""
        return tuple(e for e in self.edges if e.first == first and e.then == then)


def effect_order_graph(effects: Iterable[Effect | str]) -> EffectOrder:
    """The ordering graph of ``effects`` (names resolved by :func:`load_effects`) and the
    order they are applied in: every effect after those it ``depends_on`` and those
    named in its ``after``, and before those named in its ``before`` (both soft: only
    if applied); among effects free to go next, the smallest ``name`` first (Kahn's
    algorithm with a heap), so the result does not depend on the order of ``effects``.

    ``ValueError`` for an empty ``name`` (checked for all effects first);
    :class:`EffectOrderError` (a ``ValueError``) if two effects share a name, an
    ordering attribute is not a tuple of names or names the effect itself, a
    ``depends_on`` names an effect not in ``effects``, or the constraints form a cycle;
    the message of the last spells the cycle out, e.g. ``walls -> rivers -> canals ->
    walls``, with the declaration behind each edge.
    """
    return _resolve(effects)[1]


def order_effects(effects: Iterable[Effect | str]) -> tuple[Effect, ...]:
    """The effects (names resolved by :func:`load_effects`) in the order they are applied
    (:func:`effect_order_graph`, which gives the errors)."""
    return _resolve(effects)[0]


def _resolve(effects: Iterable[Effect | str]) -> tuple[tuple[Effect, ...], EffectOrder]:
    loaded = load_effects(effects)
    for effect in loaded:
        if not isinstance(effect.name, str) or not effect.name:
            raise ValueError(f"effect {type(effect).__name__} has an empty name")
    by_name: dict[str, Effect] = {}
    for effect in loaded:
        if effect.name in by_name:
            raise EffectOrderError(f"two effects are named {effect.name!r}")
        by_name[effect.name] = effect
    edges: set[OrderEdge] = set()
    for name in sorted(by_name):
        effect = by_name[name]
        for kind in _ORDER_KINDS:
            for other in _declared(effect, kind):
                if other not in by_name:
                    if kind == "depends_on":
                        missing = sorted(set(_declared(effect, kind)) - set(by_name))
                        raise EffectOrderError(
                            f"effect {name!r} depends on {missing}, which are not among "
                            f"the effects applied {sorted(by_name)}"
                        )
                    continue
                first, then = (name, other) if kind == "before" else (other, name)
                edges.add(OrderEdge(first, then, kind, name))
    ordered_edges = tuple(
        sorted(edges, key=lambda e: (e.first, e.then, _ORDER_KINDS.index(e.kind), e.declared_by))
    )
    succ: dict[str, set[str]] = {name: set() for name in by_name}
    waiting = dict.fromkeys(by_name, 0)
    for edge in ordered_edges:
        if edge.then not in succ[edge.first]:
            succ[edge.first].add(edge.then)
            waiting[edge.then] += 1
    ready = sorted(name for name, n in waiting.items() if n == 0)
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        for nxt in sorted(succ[name]):
            waiting[nxt] -= 1
            if waiting[nxt] == 0:
                heapq.heappush(ready, nxt)
    if len(order) != len(by_name):
        stuck = {name for name, n in waiting.items() if n > 0}
        raise EffectOrderError(_cycle_message(stuck, ordered_edges))
    graph = EffectOrder(tuple(order), ordered_edges)
    return tuple(by_name[name] for name in order), graph


def _declared(effect: Effect, kind: str) -> tuple[str, ...]:
    names = getattr(effect, kind)
    if isinstance(names, str) or not all(isinstance(d, str) and d for d in names):
        raise EffectOrderError(
            f"effect {effect.name!r}: {kind} must be a tuple of effect names, got {names!r}"
        )
    if effect.name in names:
        raise EffectOrderError(f"effect {effect.name!r} names itself in {kind} (a cycle)")
    return tuple(names)


def _cycle_message(stuck: set[str], edges: tuple[OrderEdge, ...]) -> str:
    """A deterministic cycle among ``stuck`` (the effects Kahn's algorithm could not
    place: each has a stuck predecessor), spelled out with the edges' declarations."""
    preds: dict[str, list[str]] = {}
    for edge in edges:
        if edge.first in stuck and edge.then in stuck:
            preds.setdefault(edge.then, []).append(edge.first)
    walk = [min(stuck)]
    while True:
        prev = min(preds[walk[-1]])
        if prev in walk:
            cycle = walk[walk.index(prev) :][::-1]
            break
        walk.append(prev)
    k = cycle.index(min(cycle))
    cycle = cycle[k:] + cycle[:k]
    loop = [*cycle, cycle[0]]
    why = [
        "; ".join(str(e) for e in edges if e.first == a and e.then == b)
        for a, b in itertools.pairwise(loop)
    ]
    return (
        f"the ordering constraints of effects {sorted(stuck)} form a cycle: "
        f"{' -> '.join(loop)} [{'; '.join(why)}]"
    )


def apply_effects(effects: Iterable[Effect | str], ctx: EffectContext) -> LayerSet:
    """``ctx.layers`` with every effect's overrides stacked on, effects in
    :func:`order_effects` order and each effect's layers in sorted name order.

    What each effect sees: its ``overrides`` hook gets ``ctx`` with ``layers`` replaced by
    ``ctx.layers`` plus the (stamped) overrides of its ancestors in the ordering graph
    (:meth:`EffectOrder.ancestors`: the effects ordered before it through any chain of
    ``depends_on``/``after``/``before`` edges), stacked in application order. Other
    effects are invisible to it, even those applied earlier, so adding an unrelated
    effect never changes what another computes.

    Contract: each ``Override`` is re-labelled with ``dataclasses.replace`` to
    ``name=f"{effect.name}.{override.name}"`` (kind must be ``OVERRIDE``, else
    ``ValueError``), so ``Provenance.latest.name`` starts with the effect's name and a
    provenance chain lists the effects in application order. An override for a layer
    missing from ``ctx.layers`` raises ``KeyError``. Ordering errors as in
    :func:`effect_order_graph` (raised before any hook runs). Returns a new ``LayerSet``.

    The result describes the world at ``ctx.t`` (overrides may capture the feature
    geometry of that time): re-apply when the time or the features change.
    """
    return apply_effects_and_inputs(effects, ctx)[0]


def apply_effects_and_inputs(
    effects: Iterable[Effect | str], ctx: EffectContext
) -> tuple[LayerSet, dict[str, Any]]:
    """:func:`apply_effects`, and the layers the routing hooks read
    (``Effect.routing_inputs`` present in ``ctx.layers``), each as that effect's
    ``routing`` hook sees it in :func:`apply_routing_effects`: ``ctx.layers`` plus the
    overrides of its ancestors. Keyed by the layer's name; when routing effects see
    different versions of one layer, the later ones (in application order) are keyed
    ``"<layer> (<effect>)"``. The simulation watches these to rebuild the routing graph,
    so an upstream effect's change of a routing input counts (review 2026-12-17)."""
    ordered, graph = _resolve(effects)
    produced: dict[str, list[tuple[str, tuple[Override, ...]]]] = {}
    inputs: dict[str, Any] = {}
    for effect in ordered:
        view = _view(ctx, graph.ancestors(effect.name), produced)
        produced[effect.name] = _stamped(effect, effect.overrides(view), ctx.layers)
        for name in getattr(effect, "routing_inputs", ()):
            if name not in ctx.layers:
                continue
            seen = view.layers[name]
            if name not in inputs:
                inputs[name] = seen
            elif inputs[name] is not seen:
                inputs[f"{name} ({effect.name})"] = seen
    layers = ctx.layers
    for effect in ordered:
        layers = _stack(layers, produced[effect.name])
    # new even with no effects
    return LayerSet({name: layers[name] for name in layers}), inputs


def apply_routing_effects(
    effects: Iterable[Effect | str], graph: RoutingGraph, ctx: EffectContext
) -> RoutingGraph:
    """Thread ``graph`` through each effect's ``routing`` hook in :func:`order_effects`
    order: each hook transforms the graph its predecessors produced.

    - **Arcs**: a hook sees the arcs of *every* effect applied before it, related or not.
      Effects with no constraint between them are ordered by name, so when one must act
      on another's arcs (cut them, charge them), declare it (``after``, ``before`` or
      ``depends_on``); do not rely on the name order.
    - **Layers**: the hook's ``ctx.layers`` is ``ctx.layers`` plus the overrides of the
      effect's ancestors in the ordering graph, exactly as :func:`apply_effects` shows
      them to ``overrides`` hooks (the ancestors' ``overrides`` hooks are run for this).
      An ancestor's override of a layer ``ctx.layers`` lacks is left out of the view
      (there is nothing to stack it on), so a routing-only context needs only the
      layers the hooks actually read.

    Ordering errors as in :func:`effect_order_graph` (raised before any hook runs)."""
    ordered, order = _resolve(effects)
    ancestors = {effect.name: order.ancestors(effect.name) for effect in ordered}
    needed = {a for names in ancestors.values() for a in names}
    produced: dict[str, list[tuple[str, tuple[Override, ...]]]] = {}
    for effect in ordered:
        if effect.name in needed:
            view = _view(ctx, ancestors[effect.name], produced)
            produced[effect.name] = _stamped(
                effect, effect.overrides(view), ctx.layers, strict=False
            )
    for effect in ordered:
        graph = effect.routing(graph, _view(ctx, ancestors[effect.name], produced))
    return graph


def _view(
    ctx: EffectContext,
    ancestors: tuple[str, ...],
    produced: Mapping[str, list[tuple[str, tuple[Override, ...]]]],
) -> EffectContext:
    """``ctx`` with the ancestors' overrides stacked on its layers (``ctx`` itself if
    there are none)."""
    if not ancestors:
        return ctx
    seen = ctx.layers
    for name in ancestors:
        seen = _stack(seen, produced[name])
    return dataclasses.replace(ctx, layers=LayerSet({name: seen[name] for name in seen}))


def _stamped(
    effect: Effect,
    produced: Mapping[str, Sequence[Override]],
    layers: LayerSet,
    *,
    strict: bool = True,
) -> list[tuple[str, tuple[Override, ...]]]:
    """``produced`` checked and re-labelled ``"<effect>.<override>"``, by layer name. A
    layer missing from ``layers`` is a ``KeyError`` (``strict``) or left out."""
    out = []
    for layer_name in sorted(produced):
        if layer_name not in layers:
            if not strict:
                continue
            raise KeyError(
                f"effect {effect.name!r} overrides layer {layer_name!r}, which is not in "
                f"the context's layers {sorted(layers)}"
            )
        stamped = []
        for ov in produced[layer_name]:
            if ov.kind != SourceKind.OVERRIDE:
                raise ValueError(
                    f"effect {effect.name!r}: override {ov.name!r} on {layer_name!r} has "
                    f"kind {ov.kind}, expected {SourceKind.OVERRIDE}"
                )
            stamped.append(dataclasses.replace(ov, name=f"{effect.name}.{ov.name}"))
        out.append((layer_name, tuple(stamped)))
    return out


def _stack(layers: LayerSet, overrides: list[tuple[str, tuple[Override, ...]]]) -> LayerSet:
    for layer_name, ovs in overrides:
        layers = layers.override(layer_name, *ovs)
    return layers
