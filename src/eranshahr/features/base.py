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
from collections.abc import Iterable, Mapping, Sequence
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
    "Change",
    "Effect",
    "EffectContext",
    "FeatureHistory",
    "FeatureKind",
    "FeatureLayer",
    "FeatureRegion",
    "PolygonRegion",
    "Properties",
    "Region",
    "apply_effects",
    "apply_routing_effects",
    "diff_layers",
    "feature_kind",
    "freeze_properties",
    "load_effects",
    "region_mask",
]

PARTITION: Final = "partition"
AREA: Final = "area"
NETWORK: Final = "network"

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
        """``"partition"``, ``"area"``, ``"network"``, or a plugin's kind."""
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
    ``"network"``). ``PluginError`` if unknown; ``TypeError`` if the plugin does not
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
    ``shapely.normalize``) or properties differ.
    """
    a, b = set(old.ids), set(new.ids)
    modified = []
    for fid in sorted(a & b):
        g0 = shapely.normalize(old.geometry(fid))
        g1 = shapely.normalize(new.geometry(fid))
        if not shapely.equals_exact(g0, g1, 0.0) or dict(old.properties(fid)) != dict(
            new.properties(fid)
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
      effects' overrides on these;
    - ``rng``: the run's random streams, if the effect needs randomness (draw from
      ``rng.stream("effect", effect.name, ...)`` so other consumers are unaffected).
    """

    t: float
    mesh: Mesh
    features: Mapping[str, FeatureLayer]
    layers: LayerSet = field(default_factory=LayerSet)
    rng: RngStreams | None = None


class Effect:
    """How features act on the world. Subclass, set ``name``, override the hooks you need.

    Hooks are optional; the defaults do nothing. Effects must be deterministic functions
    of their constructor arguments and the context; randomness comes only from
    ``ctx.rng``.

    Effects are plugins: entry-point group ``eranshahr.effects``, whose zero-argument
    factory returns an ``Effect`` (see ``eranshahr.plugins``); :func:`load_effects` and the
    ``apply_*`` functions accept plugin names in place of effect objects.

    Order matters and is the caller's: effects run in the order given. Put effects that
    *add* routing edges (``"roads"``, canals) before effects that *remove or penalise*
    edges (walls), so a wall also cuts the roads crossing it.
    """

    name: str = ""

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        """Overrides to stack on named layers, e.g. ``{"water": [Override(...)]}``.

        Each must have kind ``SourceKind.OVERRIDE``; :func:`apply_effects` stamps the
        effect's name on it so provenance shows which effect changed a value. The
        overrides may capture feature geometry at ``ctx.t``: they describe the world at
        that time (see :func:`apply_effects`).
        """
        return {}

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        """A transformed routing graph (remove or penalise edges, add edges). Label
        added edges with the effect's name (``graph.with_edges(..., label=self.name)``)."""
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


def apply_effects(effects: Iterable[Effect | str], ctx: EffectContext) -> LayerSet:
    """``ctx.layers`` with every effect's overrides stacked on, effects in the given order
    (names resolved by :func:`load_effects`) and each effect's layers in sorted name order.

    Contract: each ``Override`` is re-labelled with ``dataclasses.replace`` to
    ``name=f"{effect.name}.{override.name}"`` (kind must be ``OVERRIDE``, else
    ``ValueError``), so ``Provenance.latest.name`` starts with the effect's name. An
    override for a layer missing from ``ctx.layers`` raises ``KeyError``. An effect with
    an empty ``name`` raises ``ValueError``. Returns a new ``LayerSet``.

    The result describes the world at ``ctx.t`` (overrides may capture the feature
    geometry of that time): re-apply when the time or the features change.
    """
    loaded = _named_effects(effects)
    layers = ctx.layers
    for effect in loaded:
        produced = effect.overrides(ctx)
        for layer_name in sorted(produced):
            if layer_name not in layers:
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
            layers = layers.override(layer_name, *stamped)
    return LayerSet({name: layers[name] for name in layers})  # new even with no effects


def apply_routing_effects(
    effects: Iterable[Effect | str], graph: RoutingGraph, ctx: EffectContext
) -> RoutingGraph:
    """Thread ``graph`` through each effect's ``routing`` hook, in the given order (names
    resolved by :func:`load_effects`). An effect with an empty ``name`` raises
    ``ValueError``."""
    for effect in _named_effects(effects):
        graph = effect.routing(graph, ctx)
    return graph


def _named_effects(effects: Iterable[Effect | str]) -> tuple[Effect, ...]:
    """:func:`load_effects`, then ``ValueError`` if any effect has an empty ``name`` (checked
    for all of them before any hook runs)."""
    loaded = load_effects(effects)
    for effect in loaded:
        if not isinstance(effect.name, str) or not effect.name:
            raise ValueError(f"effect {type(effect).__name__} has an empty name")
    return loaded
