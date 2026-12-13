"""Walls: a new feature kind (``"wall"``) and an effect (``"walls"``) that cuts routes.

Written against eranshahr's public API only, as a third-party package would be. Such a
package (say ``eranshahr-walls`` with this file as ``eranshahr_walls/__init__.py``) ships
both plugins through entry points in its ``pyproject.toml``::

    [project.entry-points."eranshahr.features"]
    wall = "eranshahr_walls:wall_kind"

    [project.entry-points."eranshahr.effects"]
    walls = "eranshahr_walls:WallEffect"

After ``pip install eranshahr-walls`` the core finds them by name:
``feature_kind("wall")`` and ``apply_routing_effects(["roads", "walls"], graph, ctx)``.
:data:`ENTRY_POINTS` is the same table for this repository's ``examples`` package (the
tests install it as a distribution on ``sys.path``); a scenario or notebook may instead
register the factories in-process with ``eranshahr.plugins.register``.

Model
-----
A :class:`WallLayer` holds walls by stable id. A :class:`Wall` is an open or closed
curve (a frontier wall, a city's ring) with optional :class:`Gate` openings. A gate is a
stretch of ``width`` metres of the wall, centred on the wall point nearest to its ``xy``.
``geometry(fid)`` is the *solid* wall (gates cut out), polygonised at the layer's ``tol``.

:class:`WallEffect` removes every routing arc whose segment crosses a solid stretch
(an impassable wall), or multiplies its weight by the wall's ``penalty`` property (a
wall that slows rather than stops: a ditch, a customs line). Both directions of a
crossing are cut alike. At gates, arcs pass freely, or only arcs carrying one of the
effect's ``gate_labels`` (e.g. ``("roads",)``: the gate lets the road through, not
cross-country travel; add ``"rivers.bridge"`` if a bridged road passes the gate). The
wall must act *after* the effects that add arcs, so it also cuts them: it declares
``after=("canals", "rivers", "roads")`` by default (soft: each only if applied), and
takes other names for arc-adding plugins (``after=``) or for effects it cannot do
without (``depends_on=``). The order of the list given to ``apply_*`` never matters.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import shapely
import shapely.ops
from numpy.typing import NDArray

from eranshahr import plugins
from eranshahr.features.base import (
    Effect,
    EffectContext,
    FeatureKind,
    Properties,
    freeze_properties,
)
from eranshahr.features.ids import FeatureId, parse_id
from eranshahr.features.spline import Curve
from eranshahr.features.topology import TopologyError
from eranshahr.space.routing import RoutingGraph

__all__ = [
    "ENTRY_POINTS",
    "PENALTY",
    "WALL",
    "Gate",
    "Wall",
    "WallEffect",
    "WallLayer",
    "wall_kind",
]

WALL: Final = "wall"
"""The feature kind's name (``WallLayer.kind``)."""

PENALTY: Final = "penalty"
"""Wall property: factor (``>= 1``) multiplying the weight of arcs crossing the wall.
Absent: the effect's default (impassable unless the effect says otherwise)."""

ENTRY_POINTS: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {
        plugins.FEATURES: MappingProxyType({WALL: "examples.walls:wall_kind"}),
        plugins.EFFECTS: MappingProxyType({"walls": "examples.walls:WallEffect"}),
    }
)
"""Entry points of this module, ``{group: {name: "module:attribute"}}``."""

_EMPTY: Final[Properties] = freeze_properties(None)


@dataclass(frozen=True, slots=True)
class Gate:
    """An opening ``width`` metres long (measured along the wall), centred on the wall
    point nearest to ``xy``. ``xy`` must lie within ``width / 2`` of the wall."""

    xy: tuple[float, float]
    width: float

    def __post_init__(self) -> None:
        x, y = (float(v) for v in self.xy)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"gate position must be finite, got {self.xy!r}")
        if not (math.isfinite(self.width) and self.width > 0):
            raise ValueError(f"gate width must be positive and finite, got {self.width}")
        object.__setattr__(self, "xy", (x, y))
        object.__setattr__(self, "width", float(self.width))


@dataclass(frozen=True, eq=False)
class Wall:
    """A wall along ``curve`` (open, or closed for a ring wall) with ``gates``."""

    curve: Curve
    gates: tuple[Gate, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.curve, Curve):
            raise TypeError(f"a wall needs a Curve, got {type(self.curve).__name__}")
        object.__setattr__(self, "gates", tuple(self.gates))


@dataclass(frozen=True, eq=False)
class _Polygonised:
    """A wall at the layer's ``tol``: the full line, its solid part, and its gates."""

    line: Any
    """``LineString`` of the whole wall (closed walls repeat the first point)."""
    solid: Any
    """``LineString``/``MultiLineString``: the wall minus its gates."""
    gates: Any
    """``MultiLineString`` of the gate stretches (empty if none)."""


class WallLayer:
    """An immutable set of walls. ``tol`` (metres) is the polygonisation tolerance.

    Invariants (``TopologyError``): every wall's polyline is simple (a ring for closed
    walls); gates leave some of the wall solid. Walls may meet or cross each other (a
    junction of two walls). ``ValueError`` for a bad ``tol``, an invalid id or a gate
    off its wall; ``KeyError`` for properties of an unknown wall.
    """

    kind: Final = WALL

    def __init__(
        self,
        walls: Mapping[FeatureId, Wall] | None = None,
        *,
        tol: float,
        properties: Mapping[FeatureId, Mapping[str, float]] | None = None,
    ) -> None:
        t = float(tol)
        if not (math.isfinite(t) and t > 0):
            raise ValueError(f"tol must be positive and finite, got {tol}")
        items = {parse_id(fid): wall for fid, wall in (walls or {}).items()}
        props: dict[FeatureId, Properties] = {}
        for fid, p in (properties or {}).items():
            if fid not in items:
                raise KeyError(f"properties given for unknown wall {fid}")
            props[fid] = _checked_properties(fid, p)
        self._tol = t
        self._ids = tuple(sorted(items))
        self._walls: Mapping[FeatureId, Wall] = MappingProxyType({f: items[f] for f in self._ids})
        self._props: Mapping[FeatureId, Properties] = MappingProxyType(
            {f: props[f] for f in sorted(props) if props[f]}
        )
        self._geoms: Mapping[FeatureId, _Polygonised] = MappingProxyType(
            {f: _polygonise(f, items[f], t) for f in self._ids}
        )

    def __repr__(self) -> str:
        return f"WallLayer({len(self._ids)} walls, tol={self._tol:g})"

    # -- FeatureLayer protocol ----------------------------------------------------------

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        return self._ids

    def geometry(self, fid: FeatureId) -> Any:
        """The solid wall (gates cut out): ``LineString`` or ``MultiLineString``."""
        return self._geom(fid).solid

    def properties(self, fid: FeatureId) -> Properties:
        self._geom(fid)
        return self._props.get(fid, _EMPTY)

    # -- queries ------------------------------------------------------------------------

    @property
    def tol(self) -> float:
        return self._tol

    @property
    def walls(self) -> Mapping[FeatureId, Wall]:
        return self._walls

    def line(self, fid: FeatureId) -> Any:
        """The whole wall, gates included, as a ``LineString``."""
        return self._geom(fid).line

    def gate_geometry(self, fid: FeatureId) -> Any:
        """The gate stretches of ``fid`` as a ``MultiLineString`` (empty if no gates)."""
        return self._geom(fid).gates

    # -- edits (each returns a new layer) -------------------------------------------------

    def add(
        self, fid: FeatureId, wall: Wall, properties: Mapping[str, float] | None = None
    ) -> WallLayer:
        """Add a wall. ``TopologyError`` if ``fid`` is in use."""
        fid = parse_id(fid)
        if fid in self._walls:
            raise TopologyError(f"wall id {fid} is already in use")
        props = {**self._props, **({fid: freeze_properties(properties)} if properties else {})}
        return WallLayer({**self._walls, fid: wall}, tol=self._tol, properties=props)

    def remove(self, fid: FeatureId) -> WallLayer:
        self._geom(fid)
        walls = {f: w for f, w in self._walls.items() if f != fid}
        props = {f: p for f, p in self._props.items() if f != fid}
        return WallLayer(walls, tol=self._tol, properties=props)

    def with_gate(self, fid: FeatureId, gate: Gate) -> WallLayer:
        """Open a gate in wall ``fid``."""
        wall = self._walls[self._known(fid)]
        walls = {**self._walls, fid: Wall(wall.curve, (*wall.gates, gate))}
        return WallLayer(walls, tol=self._tol, properties=self._props)

    def with_properties(self, fid: FeatureId, properties: Mapping[str, float]) -> WallLayer:
        self._known(fid)
        return WallLayer(self._walls, tol=self._tol, properties={**self._props, fid: properties})

    # -- helpers ------------------------------------------------------------------------

    def _known(self, fid: FeatureId) -> FeatureId:
        if fid not in self._walls:
            raise KeyError(f"no wall {fid}")
        return fid

    def _geom(self, fid: FeatureId) -> _Polygonised:
        return self._geoms[self._known(fid)]


def wall_kind() -> FeatureKind:
    """Plugin factory of the ``"wall"`` feature kind (group ``eranshahr.features``)."""
    return FeatureKind(WALL, WallLayer, "walls with gates that cut or slow routes")


CUT_AFTER: Final = ("canals", "rivers", "roads")
"""The arc-adding effects :class:`WallEffect` runs after by default (when applied)."""


class WallEffect(Effect):
    """Cuts (or penalises) routing arcs that cross walls.

    - ``layer``: name of the :class:`WallLayer` in ``ctx.features`` (default ``"walls"``);
    - ``penalty``: weight factor (``>= 1``) for walls without a :data:`PENALTY` property;
      ``None`` (default) makes them impassable (arcs removed);
    - ``gate_labels``: ``None`` (default) lets every arc through gates; otherwise only
      arcs whose label is in it (exact match, e.g. ``("roads",)``) pass, the others are
      treated as crossing a solid wall;
    - ``after``: the effects whose arcs the walls cut, run first when they are applied
      (default :data:`CUT_AFTER`: ``"canals"``, ``"rivers"``, ``"roads"``);
    - ``depends_on``: effects that must also be applied (and run first), e.g.
      ``("roads",)`` for a scenario that is meaningless without them.

    An arc crossing several walls gets the largest factor (impassable wins). Arcs
    crossing a solid stretch are cut whatever their label. Registered as the effect
    ``"walls"`` (the zero-argument construction).
    """

    name = "walls"

    def __init__(
        self,
        layer: str = "walls",
        *,
        penalty: float | None = None,
        gate_labels: Sequence[str] | None = None,
        after: Sequence[str] = CUT_AFTER,
        depends_on: Sequence[str] = (),
    ) -> None:
        if penalty is not None and not (math.isfinite(penalty) and penalty >= 1):
            raise ValueError(f"penalty must be finite and >= 1, got {penalty}")
        self.layer = layer
        self.feature_inputs = (layer,)
        self.penalty = penalty
        self.gate_labels = None if gate_labels is None else tuple(gate_labels)
        self.after = tuple(after)
        self.depends_on = tuple(depends_on)

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        """``KeyError`` if ``ctx.features`` lacks the layer, ``TypeError`` if it is not a
        :class:`WallLayer`."""
        walls = ctx.features[self.layer]
        if not isinstance(walls, WallLayer):
            raise TypeError(
                f"feature layer {self.layer!r} is a {type(walls).__name__}, not a WallLayer"
            )
        factor = self.crossing_factors(graph, walls)
        hit = factor > 1.0
        if not hit.any():
            return graph
        finite = hit & np.isfinite(factor)
        if finite.any():
            graph = graph.with_weights(np.where(finite, graph.weights * factor, graph.weights))
        return graph.without_arcs(np.flatnonzero(np.isinf(factor)))

    def crossing_factors(self, graph: RoutingGraph, walls: WallLayer) -> NDArray[np.float64]:
        """Per arc of ``graph``, the factor its weight is multiplied by: ``1`` if it
        crosses no wall, ``inf`` if it must be removed."""
        factor = np.ones(graph.n_arcs, dtype=np.float64)
        passing: NDArray[np.bool_] | None = None
        if self.gate_labels is not None:
            passing = np.zeros(graph.n_arcs, dtype=np.bool_)
            for label in self.gate_labels:
                passing[graph.arcs_labelled(label)] = True
        for fid in walls.ids:
            f = walls.properties(fid).get(PENALTY, self.penalty)
            wall_factor = math.inf if f is None else f
            crossing = _crossing(graph, walls.geometry(fid))
            if passing is not None:
                at_gate = _crossing(graph, walls.gate_geometry(fid))
                crossing[at_gate & ~passing] = True
            factor[crossing] = np.maximum(factor[crossing], wall_factor)
        return factor


def _crossing(graph: RoutingGraph, lines: Any) -> NDArray[np.bool_]:
    """Arcs of ``graph`` whose segment touches any part of ``lines`` (shapely lines)."""
    out = np.zeros(graph.n_arcs, dtype=np.bool_)
    for part in shapely.get_parts(lines):
        out[graph.arcs_crossing(shapely.get_coordinates(part))] = True
    return out


def _checked_properties(fid: FeatureId, props: Mapping[str, float]) -> Properties:
    frozen = freeze_properties(props)
    penalty = frozen.get(PENALTY)
    if penalty is not None and penalty < 1:
        raise ValueError(f"wall {fid}: {PENALTY!r} must be >= 1, got {penalty}")
    return frozen


def _polygonise(fid: FeatureId, wall: Wall, tol: float) -> _Polygonised:
    pts = np.asarray(wall.curve.polyline(tol), dtype=np.float64)
    if wall.curve.closed:
        pts = np.vstack([pts, pts[:1]])
    line = shapely.LineString(pts)
    if not shapely.is_simple(line):
        raise TopologyError(f"wall {fid} intersects itself")
    length = float(line.length)
    gaps: list[tuple[float, float]] = []
    for gate in wall.gates:
        centre = shapely.Point(gate.xy)
        if float(shapely.distance(centre, line)) > gate.width / 2:
            raise ValueError(f"wall {fid}: gate at {gate.xy} is farther than width/2 from it")
        s = float(line.project(centre))
        gaps += _gap_intervals(s - gate.width / 2, s + gate.width / 2, length, wall.curve.closed)
    gaps = _merged(gaps)
    solid = _complement(gaps, length)
    if not solid:
        raise TopologyError(f"wall {fid}: its gates open the whole wall")
    solid_geom = _substrings(line, solid)
    if wall.curve.closed and len(solid) > 1:
        solid_geom = shapely.line_merge(solid_geom)  # rejoin across the ring's start
    gate_geom = shapely.MultiLineString(list(shapely.get_parts(_substrings(line, gaps))))
    return _Polygonised(line, solid_geom, gate_geom)


def _gap_intervals(a: float, b: float, length: float, closed: bool) -> list[tuple[float, float]]:
    """``[a, b]`` (arc length) within ``[0, length]``, wrapped around a closed wall."""
    if not closed:
        return [(max(a, 0.0), min(b, length))]
    if b - a >= length:
        return [(0.0, length)]
    if a < 0:
        return [(a + length, length), (0.0, b)]
    if b > length:
        return [(a, length), (0.0, b - length)]
    return [(a, b)]


def _merged(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _complement(gaps: list[tuple[float, float]], length: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    start = 0.0
    for a, b in gaps:
        if a > start:
            out.append((start, a))
        start = max(start, b)
    if start < length:
        out.append((start, length))
    return out


def _substrings(line: Any, intervals: list[tuple[float, float]]) -> Any:
    """``LineString`` (one interval) or ``MultiLineString`` of ``line`` over ``intervals``."""
    parts = [shapely.ops.substring(line, a, b) for a, b in intervals]
    if len(parts) == 1:
        return parts[0]
    return shapely.MultiLineString(parts)
