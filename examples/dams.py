"""Dams: a feature kind (``"dam"``) and an effect (``"dams"``) that rewrites the water layer.

Written against eranshahr's public API only, as a third-party package would be. Such a
package (say ``eranshahr-dams`` with this file as ``eranshahr_dams/__init__.py``) ships
both plugins through entry points in its ``pyproject.toml``::

    [project.entry-points."eranshahr.features"]
    dam = "eranshahr_dams:dam_kind"

    [project.entry-points."eranshahr.effects"]
    dams = "eranshahr_dams:DamEffect"

and the core then finds them by name (``feature_kind("dam")``,
``apply_effects(["dams"], ctx)``). :data:`ENTRY_POINTS` is the same table for this
repository's ``examples`` package.

Model
-----
A dam is its *axis*: an open curve across a valley (:class:`DamLayer`, kind ``"dam"``),
with numeric properties: ``height`` (metres, required) and optionally
``reservoir_factor``, ``downstream_factor`` and ``downstream_reach`` (metres), which
override the effect's defaults for that dam.

:class:`DamEffect` reads the elevation layer from ``ctx.layers`` (the world *before*
effects) at the mesh nodes and floods the valley behind each dam:

1. the bed is the lowest elevation along the axis (exact for the P1 field: the minimum
   over the axis vertices and its crossings with mesh edges); the crest is
   ``bed + height``;
2. the mesh nodes below the crest and off the axis, joined by the mesh edges that do not
   touch the axis, fall into connected components (nodes on the axis belong to the
   dam); the dam must separate exactly two of them that touch it (``ValueError`` if
   water could flow around the dam's ends, if the axis spans several valleys, or if the
   mesh is too coarse to hold water on one side);
3. upstream is the touching component whose lowest point is higher (the river flows
   down past the dam); it is the **reservoir**. Downstream is the other one, cut to the
   nodes within ``downstream_reach`` of the axis;
4. each becomes a polygon (the union of the mesh triangles whose three nodes belong to
   it) and an :class:`~eranshahr.layers.override.Override` of the water layer: the
   reservoir's water is multiplied by ``reservoir_factor``, the downstream reach's by
   ``downstream_factor``.

Overrides are named ``"<dam id>.reservoir"`` and ``"<dam id>.downstream"``;
``apply_effects`` prefixes the effect's name, so a sampled value's provenance ends with
e.g. ``override:dams.dam:karun.reservoir``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import NDArray

from eranshahr import plugins
from eranshahr.features.base import (
    Effect,
    EffectContext,
    FeatureKind,
    PolygonRegion,
    Properties,
    freeze_properties,
    region_mask,
)
from eranshahr.features.ids import FeatureId, parse_id
from eranshahr.features.spline import Curve
from eranshahr.features.topology import TopologyError
from eranshahr.layers.names import ELEVATION, WATER_AVAILABILITY
from eranshahr.layers.override import Override
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh

__all__ = [
    "DAM",
    "DOWNSTREAM_FACTOR",
    "DOWNSTREAM_REACH",
    "ENTRY_POINTS",
    "HEIGHT",
    "RESERVOIR_FACTOR",
    "DamEffect",
    "DamLayer",
    "Impoundment",
    "dam_kind",
]

DAM: Final = "dam"
"""The feature kind's name (``DamLayer.kind``)."""

HEIGHT: Final = "height"
"""Dam property (required, metres > 0): crest height above the lowest point of the axis."""
RESERVOIR_FACTOR: Final = "reservoir_factor"
"""Dam property: factor applied to the water layer in the reservoir."""
DOWNSTREAM_FACTOR: Final = "downstream_factor"
"""Dam property: factor applied to the water layer below the dam."""
DOWNSTREAM_REACH: Final = "downstream_reach"
"""Dam property (metres): how far below the dam ``downstream_factor`` applies."""

ENTRY_POINTS: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {
        plugins.FEATURES: MappingProxyType({DAM: "examples.dams:dam_kind"}),
        plugins.EFFECTS: MappingProxyType({"dams": "examples.dams:DamEffect"}),
    }
)
"""Entry points of this module, ``{group: {name: "module:attribute"}}``."""

_ON_AXIS_REL_TOL: Final = 1e-9
"""Nodes closer to the axis than this times the median mesh edge length are on it."""


class DamLayer:
    """An immutable set of dam axes (open curves) with their properties.

    ``TopologyError`` for a closed or self-intersecting axis; ``ValueError`` for a bad
    ``tol``, an invalid id or a missing/non-positive ``height``; ``KeyError`` for
    properties of an unknown dam.
    """

    kind: Final = DAM

    def __init__(
        self,
        dams: Mapping[FeatureId, Curve] | None = None,
        *,
        tol: float,
        properties: Mapping[FeatureId, Mapping[str, float]] | None = None,
    ) -> None:
        t = float(tol)
        if not (math.isfinite(t) and t > 0):
            raise ValueError(f"tol must be positive and finite, got {tol}")
        axes = {parse_id(fid): curve for fid, curve in (dams or {}).items()}
        props = {fid: freeze_properties(p) for fid, p in (properties or {}).items()}
        for fid in props:
            if fid not in axes:
                raise KeyError(f"properties given for unknown dam {fid}")
        self._tol = t
        self._ids = tuple(sorted(axes))
        self._axes: Mapping[FeatureId, Curve] = MappingProxyType({f: axes[f] for f in self._ids})
        self._props: Mapping[FeatureId, Properties] = MappingProxyType(
            {f: props.get(f, freeze_properties(None)) for f in self._ids}
        )
        lines = {}
        for fid in self._ids:
            curve = axes[fid]
            if curve.closed:
                raise TopologyError(f"dam {fid}: the axis must be an open curve")
            line = shapely.LineString(curve.polyline(t))
            if not shapely.is_simple(line):
                raise TopologyError(f"dam {fid}: the axis intersects itself")
            height = self._props[fid].get(HEIGHT)
            if height is None or not height > 0:
                raise ValueError(f"dam {fid} needs a positive {HEIGHT!r} property")
            lines[fid] = line
        self._lines: Mapping[FeatureId, Any] = MappingProxyType(lines)

    def __repr__(self) -> str:
        return f"DamLayer({len(self._ids)} dams, tol={self._tol:g})"

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        return self._ids

    def geometry(self, fid: FeatureId) -> Any:
        """The dam axis as a ``LineString`` (at the layer's ``tol``)."""
        return self._lines[self._known(fid)]

    def properties(self, fid: FeatureId) -> Properties:
        return self._props[self._known(fid)]

    @property
    def tol(self) -> float:
        return self._tol

    @property
    def axes(self) -> Mapping[FeatureId, Curve]:
        return self._axes

    def add(self, fid: FeatureId, axis: Curve, properties: Mapping[str, float]) -> DamLayer:
        """Add a dam. ``TopologyError`` if ``fid`` is in use."""
        fid = parse_id(fid)
        if fid in self._axes:
            raise TopologyError(f"dam id {fid} is already in use")
        return DamLayer(
            {**self._axes, fid: axis}, tol=self._tol, properties={**self._props, fid: properties}
        )

    def with_properties(self, fid: FeatureId, properties: Mapping[str, float]) -> DamLayer:
        self._known(fid)
        return DamLayer(self._axes, tol=self._tol, properties={**self._props, fid: properties})

    def _known(self, fid: FeatureId) -> FeatureId:
        if fid not in self._axes:
            raise KeyError(f"no dam {fid}")
        return fid


def dam_kind() -> FeatureKind:
    """Plugin factory of the ``"dam"`` feature kind (group ``eranshahr.features``)."""
    return FeatureKind(DAM, DamLayer, "dam axes that impound reservoirs")


@dataclass(frozen=True, eq=False)
class Impoundment:
    """What one dam does to the valley, on the mesh (see the module docstring).

    ``reservoir_nodes``/``downstream_nodes`` are sorted mesh node indices (read-only);
    ``reservoir``/``downstream`` are the shapely ``Polygon``/``MultiPolygon`` (possibly
    empty) of the triangles whose three nodes are in each set.
    """

    dam: FeatureId
    bed: float
    crest: float
    reservoir_nodes: NDArray[np.intp]
    downstream_nodes: NDArray[np.intp]
    reservoir: Any
    downstream: Any


class DamEffect(Effect):
    """Raises water availability in each dam's reservoir and lowers it below the dam.

    ``layer``: the :class:`DamLayer` in ``ctx.features``; ``elevation``/``water``: names
    of the layers in ``ctx.layers`` (default the standard ``ELEVATION`` and
    ``WATER_AVAILABILITY`` of ``eranshahr.layers.names``). It depends on no other effect:
    it reads elevation, which no built-in effect overrides. The factors and reach are
    defaults for dams without the corresponding property. Registered as the effect ``"dams"``.
    """

    name = "dams"

    def __init__(
        self,
        layer: str = "dams",
        *,
        elevation: str = ELEVATION.name,
        water: str = WATER_AVAILABILITY.name,
        reservoir_factor: float = 4.0,
        downstream_factor: float = 0.5,
        downstream_reach: float = 5_000.0,
    ) -> None:
        for what, v in (
            ("reservoir_factor", reservoir_factor),
            ("downstream_factor", downstream_factor),
        ):
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{what} must be finite and >= 0, got {v}")
        if not (math.isfinite(downstream_reach) and downstream_reach >= 0):
            raise ValueError(f"downstream_reach must be finite and >= 0, got {downstream_reach}")
        self.layer = layer
        self.feature_inputs = (layer,)
        self.elevation = elevation
        self.water = water
        self.reservoir_factor = float(reservoir_factor)
        self.downstream_factor = float(downstream_factor)
        self.downstream_reach = float(downstream_reach)

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        dams = self._dams(ctx)
        out: list[Override] = []
        for imp in self.impoundments(ctx):
            props = dams.properties(imp.dam)
            rf = props.get(RESERVOIR_FACTOR, self.reservoir_factor)
            df = props.get(DOWNSTREAM_FACTOR, self.downstream_factor)
            detail = f"bed {imp.bed:.6g} m, crest {imp.crest:.6g} m"
            out.append(_scale(f"{imp.dam}.reservoir", rf, imp.reservoir, f"x{rf:g}; {detail}"))
            out.append(_scale(f"{imp.dam}.downstream", df, imp.downstream, f"x{df:g}; {detail}"))
        return {self.water: out} if out else {}

    def impoundments(self, ctx: EffectContext) -> tuple[Impoundment, ...]:
        """Every dam's :class:`Impoundment` at ``ctx.t``, in id order."""
        dams = self._dams(ctx)
        if not dams.ids:
            return ()
        elev = MeshField.from_layer(ctx.layers[self.elevation], ctx.mesh, ctx.t)
        return tuple(self._impound(dams, fid, elev) for fid in dams.ids)

    def _dams(self, ctx: EffectContext) -> DamLayer:
        dams = ctx.features[self.layer]
        if not isinstance(dams, DamLayer):
            raise TypeError(
                f"feature layer {self.layer!r} is a {type(dams).__name__}, not a DamLayer"
            )
        return dams

    def _impound(self, dams: DamLayer, fid: FeatureId, elev: MeshField) -> Impoundment:
        mesh = elev.mesh
        axis = dams.geometry(fid)
        props = dams.properties(fid)
        edges = mesh.edges
        segments = shapely.linestrings(mesh.nodes[edges])
        hits = shapely.STRtree(segments).query(axis, predicate="intersects")
        cut = np.zeros(len(edges), dtype=bool)
        cut[hits] = True
        # a P1 field is linear along the axis between its vertices and its crossings with
        # mesh edges, so its minimum along the axis is at one of those points
        along = np.vstack(
            [
                shapely.get_coordinates(axis),
                shapely.get_coordinates(shapely.intersection(axis, segments[hits])),
            ]
        )
        z_axis = elev.evaluate(along)
        if not np.isfinite(z_axis).any():
            raise ValueError(f"dam {fid} lies off the mesh")
        bed = float(np.nanmin(z_axis))
        crest = bed + props[HEIGHT]

        z = elev.values
        below = z < crest
        keep = below[edges[:, 0]] & below[edges[:, 1]] & ~cut
        n = mesh.n_nodes
        adjacency = scipy.sparse.coo_matrix(
            (np.ones(int(keep.sum())), (edges[keep, 0], edges[keep, 1])), shape=(n, n)
        )
        _, comp = scipy.sparse.csgraph.connected_components(adjacency, directed=False)
        # nodes on the axis are the dam itself: every edge at them touches the axis (and is
        # cut), so each would otherwise be a one-node "body of water"
        eps = _ON_AXIS_REL_TOL * mesh.median_edge_length
        on_axis = shapely.dwithin(axis, shapely.points(mesh.nodes), eps)
        comp = np.where(below & ~on_axis, comp, -1)

        across = edges[cut & below[edges[:, 0]] & below[edges[:, 1]]]
        a, b = comp[across[:, 0]], comp[across[:, 1]]
        if np.any((a == b) & (a >= 0)):
            raise ValueError(
                f"dam {fid}: water below the crest ({crest:.6g} m) spills around the dam"
            )
        touching = np.unique(comp[edges[cut]].reshape(-1))
        touching = touching[touching >= 0]
        if len(touching) < 2:
            raise ValueError(
                f"dam {fid}: the mesh resolves no water below the crest ({crest:.6g} m) on "
                "one side of the dam (raise the dam or refine the mesh)"
            )
        if len(touching) > 2:
            raise ValueError(
                f"dam {fid}: the axis separates {len(touching)} bodies of water below the "
                f"crest ({crest:.6g} m); a dam must close exactly one valley"
            )
        lowest = [float(z[comp == c].min()) for c in touching]
        up, down = (touching[1], touching[0]) if lowest[1] > lowest[0] else touching
        reservoir = np.flatnonzero(comp == up).astype(np.intp)
        downstream = np.flatnonzero(comp == down).astype(np.intp)
        reach = props.get(DOWNSTREAM_REACH, self.downstream_reach)
        near = shapely.dwithin(axis, shapely.points(mesh.nodes[downstream]), reach)
        downstream = downstream[near]
        return Impoundment(
            dam=fid,
            bed=bed,
            crest=crest,
            reservoir_nodes=_readonly(reservoir),
            downstream_nodes=_readonly(downstream),
            reservoir=_triangles_within(mesh, reservoir),
            downstream=_triangles_within(mesh, downstream),
        )


def _scale(name: str, factor: float, polygon: Any, detail: str) -> Override:
    return Override(
        name,
        lambda _t, _p, v: v * factor,
        where=region_mask(PolygonRegion(polygon)),
        detail=detail,
    )


def _triangles_within(mesh: Mesh, nodes: NDArray[np.intp]) -> Any:
    """Union of the triangles whose three nodes are in ``nodes`` (empty ``Polygon`` if
    none)."""
    inside = np.zeros(mesh.n_nodes, dtype=bool)
    inside[nodes] = True
    tris = mesh.triangles[inside[mesh.triangles].all(axis=1)]
    if len(tris) == 0:
        return shapely.Polygon()
    return shapely.union_all(shapely.polygons(mesh.nodes[tris]))


def _readonly(arr: NDArray[np.intp]) -> NDArray[np.intp]:
    arr.setflags(write=False)
    return arr
