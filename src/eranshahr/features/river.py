"""RiverLayer: downstream-directed river centrelines with width profiles, and the built-in
``rivers`` effect (directed river travel and width-dependent crossing costs).

Model
-----
A :class:`RiverLayer` (kind ``"river"``) is a directed network of open curves (centripetal
Catmull-Rom; pieces of split edges are exact :class:`~eranshahr.features.spline.HermiteCurve`
sub-curves). Every edge runs **downstream**, from its ``start`` node to its ``end`` node.
Confluences (several edges ending at a node) and distributaries (several edges leaving a
node: the Euphrates' branches, delta channels) are allowed, so the whole is a directed
acyclic graph, not a tree. A cycle is rejected (``TopologyError``) on construction and by
every edit.

The planar machinery is :class:`~eranshahr.features.network.NetworkLayer`'s (the layer
wraps one, :attr:`RiverLayer.network`): nodes and edges by ``FeatureId``, crossings made
into nodes with deterministic ids, pieces with ``origin``/``pieces``, ``tol`` for
polygonisation and snapping. Split pieces keep the downstream direction.

Per edge, a **profile** gives values at the curve's control points, interpolated
linearly in arc length between them (:class:`RiverProfile`):

- ``width`` (metres, > 0): the channel's width at bankfull, the quantity crossing costs
  and navigability depend on;
- ``discharge`` (m³/s, >= 0), optional: carried for models (irrigation, floods).

When an edit splits an edge, each piece's profile is the parent's restricted to the
piece (values at the cut points interpolated in arc length), so widths are continuous
across the cut. Profiles are not scalar properties; :meth:`RiverLayer.feature_data`
exposes them so :func:`~eranshahr.features.base.diff_layers` (and so
``FeatureHistory.record_edit``) reports a width change as a modification.

Rivers are lines, not two-dimensional banks. Water bodies wider than the mesh scale (the
Shatt al-Arab estuary, the marshes, lakes) are ``AreaLayer`` water areas (and a land
fraction field), not part of a ``RiverLayer``. :meth:`RiverLayer.band` is a derived
variable-width strip (centreline buffered by half the local width) for integrating over
the channel or, with a wider profile, a floodplain or irrigated strip.

History: a layer is an immutable value; keep versions in a
:class:`~eranshahr.features.base.FeatureHistory` to record course changes (an avulsion is
``remove_edge`` of the old reach and ``add_edge`` of the new one at the same time, with a
``Change`` explaining it).

Rivers in routing: the ``rivers`` effect
----------------------------------------
The mesh is 5-10 km while rivers are tens to hundreds of metres wide, so width is
sub-grid. **Decision: embed only stable main stems in the mesh** (constraint curves tagged
:data:`RIVER_TAG`, ``"river"``); reaches that move over time stay feature-only. For
crossing costs the distinction does not matter: one rule prices every arc
(:class:`RiverEffect`); it only decides where boats run.

- **Crossing cost.** Crossing a channel of width ``w`` costs as much as walking
  ``crossing_distance(w) = CROSSING_BASE_DISTANCE + CROSSING_DISTANCE_PER_WIDTH * w``
  metres of the local terrain (finding a ford or a ferry, unloading, swimming animals):
  that distance times the terrain cost per metre (graph ``node_costs``).
- **In the water.** ``eps = EMBED_DISTANCE_REL * median mesh edge length + layer tol``.
  A point is *in the water* when it lies within ``eps`` of any river centreline
  (embedded or feature-only, all edges together), by distance, never by an exact
  geometric predicate, so both directions of an arc are treated alike. The width there
  is the **largest** width among the centreline segments within ``eps`` (a confluence
  node has the main stem's width, not the tributary's).
- **Which arcs pay.** Every arc present when the effect runs (terrain, roads, road
  access, canals and other plugins' arcs), except the arcs it adds itself. An effect
  whose arcs must pay declares ``before=("rivers",)``; an arc-adding effect ordered
  *after* ``rivers`` is not charged.
- **The rule.** Each arc's segment is cut by the ``eps``-zone around the centrelines into
  water *stretches* (points whose neighbourhoods overlap, on one line or several, are
  one stretch, so a confluence or a node shared by several edges counts once):

  - a stretch holding an end of the arc that is in the water costs **half** a crossing at
    that end's width, times **that end's** terrain cost: arriving at a river node pays
    half, leaving it pays half, and an arc between river nodes of two different lines
    pays both halves;
  - a stretch inside the arc costs **one** crossing, times the terrain cost interpolated
    linearly along the arc at the stretch's midpoint;
  - an arc in the water all the way (along a line, e.g. a tagged mesh edge) pays
    nothing.

  So a crossing costs exactly one ``crossing_distance`` whatever the path, and walking
  along the bank over dry nodes costs nothing extra.
- **Boats.** Between consecutive river points, directed arcs labelled ``"rivers"``:
  downstream ``length * DOWNSTREAM_FACTOR * c``, upstream (towing)
  ``length * UPSTREAM_FACTOR * c`` with ``c`` the mean terrain cost of the two ends. On
  embedded stems the points are the river nodes along tagged edges (a node's width: the
  widest line within ``eps``); on feature-only reaches they are the centreline resampled
  at ``access_spacing`` (default: the mesh's median edge length), joined to their
  nearest mesh node by access arcs labelled ``"rivers.access"`` that carry half a
  crossing (getting into the water; nothing when that mesh node is itself in the water,
  water to water). A boat trip thus costs one crossing for boarding and alighting plus
  the travel. Where the width at either end of a step is below :data:`NAVIGABLE_WIDTH`
  there is no boat arc (the reach still costs to cross).
- **Bridges.** Arcs labelled with the roads effect's name (``"roads"``; not its
  ``"roads.access"`` arcs) pay ``BRIDGE_FACTOR`` times their crossing costs. The
  in-the-water mesh node nearest each road crossing (within one median mesh edge
  length) is a *bridge node*: the halves charged at it, on any arc, are also multiplied
  by ``BRIDGE_FACTOR`` (cross-country travellers use the bridge too). The effect is
  ordered ``after=("roads",)``, a soft constraint: it runs after the roads when they are
  applied and works without them.

Labels: boat arcs ``"rivers"``, their access arcs ``"rivers.access"``; terrain (edge)
arcs whose weight the effect raised are relabelled ``"rivers.crossing"`` and road arcs
``"rivers.bridge"``, keeping ``arc_mesh``; other effects' arcs keep their labels, and so
do the long terrain arcs (``"mesh.long"``, ``RoutingGraph.from_mesh(cost, rings=2)``),
which pay crossings by the same rule (their segment's water stretches) and never get
boat prices. Costs
are in the routing cost unit; the constants below are the model's parameters
(per-effect settings are deliberately deferred).
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.features.base import RIVER, Effect, EffectContext, Properties
from eranshahr.features.ids import FeatureId, derived_id, parse_id
from eranshahr.features.network import EdgeCurve, NetworkEdge, NetworkLayer
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.features.topology import TopologyError
from eranshahr.layers.base import Points, as_points
from eranshahr.space.routing import MESH_LABEL, RoutingGraph, densify

__all__ = [
    "BRIDGE_FACTOR",
    "CROSSING_BASE_DISTANCE",
    "CROSSING_DISTANCE_PER_WIDTH",
    "DOWNSTREAM_FACTOR",
    "EMBED_DISTANCE_REL",
    "NAVIGABLE_WIDTH",
    "RIVER_TAG",
    "UPSTREAM_FACTOR",
    "RiverEffect",
    "RiverLayer",
    "RiverPositions",
    "RiverProfile",
    "crossing_distance",
]

RIVER_TAG: Final = "river"
"""Mesh tag of the edges along embedded river stems (``ConstraintCurve(tag="river")``)."""

CROSSING_BASE_DISTANCE: Final = 1_000.0
"""Metres of terrain a crossing costs whatever the width (finding a ford or a ferry)."""
CROSSING_DISTANCE_PER_WIDTH: Final = 20.0
"""Metres of terrain a crossing costs per metre of channel width (a 300 m river: 7 km in
all, a 1 km Tigris: 21 km)."""
BRIDGE_FACTOR: Final = 0.1
"""Fraction of the crossing cost paid on a bridge."""
DOWNSTREAM_FACTOR: Final = 0.1
"""Boat travel downstream, cost per metre relative to the terrain cost per metre."""
UPSTREAM_FACTOR: Final = 0.4
"""Boat travel upstream (towing, poling), cost per metre relative to the terrain's."""
NAVIGABLE_WIDTH: Final = 50.0
"""Narrowest channel (metres) with boat arcs."""
EMBED_DISTANCE_REL: Final = 0.01
"""``eps = EMBED_DISTANCE_REL * median mesh edge length + layer tol`` is the river
effect's one distance: points within ``eps`` of a centreline are in the water; a river
edge is embedded (boats on the tagged mesh edges) when its centreline lies within
``eps`` of the mesh edges tagged :data:`RIVER_TAG` (all but 0.1% of its length); every
tagged mesh node must lie that close to a centreline."""

_JOIN_POINTS: Final = 9
"""Points on each round-join arc of :meth:`RiverLayer.band`."""
_EMBEDDED_SHARE: Final = 1e-3


def crossing_distance(width: ArrayLike) -> NDArray[np.float64]:
    """Metres of terrain one crossing of a channel ``width`` metres wide costs:
    ``CROSSING_BASE_DISTANCE + CROSSING_DISTANCE_PER_WIDTH * width``."""
    w = np.asarray(width, dtype=np.float64)
    out: NDArray[np.float64] = CROSSING_BASE_DISTANCE + CROSSING_DISTANCE_PER_WIDTH * w
    return out


def _readonly(arr: NDArray[Any]) -> NDArray[Any]:
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, eq=False)
class RiverProfile:
    """Values at an edge's control points, linear in arc length between them: ``width``
    (metres, > 0) and optionally ``discharge`` (m³/s, >= 0). Arrays are read-only."""

    width: NDArray[np.float64]
    discharge: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        w = np.array(self.width, dtype=np.float64).reshape(-1)
        if len(w) < 2 or not np.all(np.isfinite(w) & (w > 0)):
            raise ValueError("a width profile needs >= 2 positive finite values")
        object.__setattr__(self, "width", _readonly(w))
        if self.discharge is not None:
            q = np.array(self.discharge, dtype=np.float64).reshape(-1)
            if q.shape != w.shape or not np.all(np.isfinite(q) & (q >= 0)):
                raise ValueError("a discharge profile needs one finite value >= 0 per width")
            object.__setattr__(self, "discharge", _readonly(q))

    @classmethod
    def at_points(
        cls, n: int, width: ArrayLike, discharge: ArrayLike | None = None
    ) -> RiverProfile:
        """A profile over ``n`` control points; scalars are broadcast. ``ValueError`` if
        an array has another length."""
        w = np.asarray(width, dtype=np.float64)
        if w.ndim == 0:
            w = np.full(n, float(w))
        if w.shape != (n,):
            raise ValueError(f"expected {n} widths (one per control point), got {w.shape}")
        q = None
        if discharge is not None:
            q = np.asarray(discharge, dtype=np.float64)
            if q.ndim == 0:
                q = np.full(n, float(q))
            if q.shape != (n,):
                raise ValueError(f"expected {n} discharges, got {q.shape}")
        return cls(w, q)

    def signature(self) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
        q = None if self.discharge is None else tuple(self.discharge.tolist())
        return tuple(self.width.tolist()), q


@dataclass(frozen=True, eq=False)
class RiverPositions:
    """Nearest centreline positions of query points (:meth:`RiverLayer.nearest`): per
    point, the edge (``edge``, index into ``ids``), the arc length along it (``s``,
    metres from its upstream end), the distance to it, the nearest centreline point
    (``xy``) and the unit downstream direction there (``tangent``)."""

    edge: NDArray[np.intp]
    s: NDArray[np.float64]
    distance: NDArray[np.float64]
    xy: Points
    tangent: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class _Centreline:
    """An edge polygonised at the layer's ``tol``, with each vertex's arc length."""

    points: Points
    s: NDArray[np.float64]
    stations: NDArray[np.float64]
    """Arc length of each control point."""


class RiverLayer:
    """An immutable river network: downstream-directed edges with width profiles.

    Invariants (``TopologyError``): those of ``NetworkLayer`` (simple edges meeting only
    at shared nodes, nodes apart by more than ``tol``), plus no directed cycle. Every
    edge has a :class:`RiverProfile` matching its control points.
    """

    kind: Final = RIVER

    def __init__(
        self,
        nodes: Mapping[FeatureId, ArrayLike] | None = None,
        edges: Mapping[FeatureId, NetworkEdge] | None = None,
        *,
        tol: float,
        widths: Mapping[FeatureId, ArrayLike],
        discharges: Mapping[FeatureId, ArrayLike] | None = None,
        properties: Mapping[FeatureId, Properties] | None = None,
        origins: Mapping[FeatureId, FeatureId] | None = None,
    ) -> None:
        """Nodes and edges as for ``NetworkLayer`` (edge curves run downstream);
        ``widths`` per edge (a scalar or one value per control point), ``discharges``
        optional likewise. ``KeyError`` for a profile of an unknown edge, ``ValueError``
        for an edge without width or a bad profile; ``TopologyError`` for a cycle."""
        network = NetworkLayer(nodes, edges, tol=tol, properties=properties, origins=origins)
        self._setup(network, _profiles(network, widths, discharges))

    @classmethod
    def of(
        cls,
        network: NetworkLayer,
        widths: Mapping[FeatureId, ArrayLike],
        discharges: Mapping[FeatureId, ArrayLike] | None = None,
    ) -> RiverLayer:
        """A river layer over an existing network (edges oriented downstream)."""
        layer = cls.__new__(cls)
        layer._setup(network, _profiles(network, widths, discharges))
        return layer

    def _setup(self, network: NetworkLayer, profiles: Mapping[FeatureId, RiverProfile]) -> None:
        self._network = network
        self._profiles: Mapping[FeatureId, RiverProfile] = MappingProxyType(
            {e: profiles[e] for e in network.ids}
        )
        self._order = _downstream_order(network)
        self._lines: dict[FeatureId, _Centreline] = {}
        self._bands: dict[FeatureId, Any] = {}
        self._tree: Any = None

    def __repr__(self) -> str:
        return f"RiverLayer({len(self.nodes)} nodes, {len(self.ids)} edges, tol={self.tol:g})"

    # -- FeatureLayer protocol ----------------------------------------------------------

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        """Edge ids, sorted."""
        return self._network.ids

    def geometry(self, fid: FeatureId) -> Any:
        """The centreline as a shapely ``LineString`` (upstream to downstream)."""
        return self._network.geometry(fid)

    def properties(self, fid: FeatureId) -> Properties:
        return self._network.properties(fid)

    def feature_data(self, fid: FeatureId) -> tuple[Any, ...]:
        """The edge's profile values (for :func:`~eranshahr.features.base.diff_layers`)."""
        return self.profile(fid).signature()

    # -- queries ------------------------------------------------------------------------

    @property
    def tol(self) -> float:
        return self._network.tol

    @property
    def network(self) -> NetworkLayer:
        """The underlying planar network (``origin``/``pieces``, lengths, ...)."""
        return self._network

    @property
    def nodes(self) -> Mapping[FeatureId, tuple[float, float]]:
        return self._network.nodes

    @property
    def edges(self) -> Mapping[FeatureId, NetworkEdge]:
        return self._network.edges

    def length(self, fid: FeatureId) -> float:
        return self._network.length(fid)

    def origin(self, fid: FeatureId) -> FeatureId:
        return self._network.origin(fid)

    def pieces(self, origin: FeatureId) -> tuple[FeatureId, ...]:
        return self._network.pieces(origin)

    def inflows(self, node: FeatureId) -> tuple[FeatureId, ...]:
        """Edges ending at ``node`` (flowing into it), sorted."""
        return tuple(e for e in self._network.edges_at(node) if self.edges[e].end == node)

    def outflows(self, node: FeatureId) -> tuple[FeatureId, ...]:
        """Edges starting at ``node`` (flowing out of it), sorted."""
        return tuple(e for e in self._network.edges_at(node) if self.edges[e].start == node)

    def downstream_order(self) -> tuple[FeatureId, ...]:
        """Every edge after all edges upstream of it (ties by id): an order to
        accumulate flow in."""
        return self._order

    def profile(self, fid: FeatureId) -> RiverProfile:
        if fid not in self._profiles:
            raise KeyError(f"no river edge {fid}")
        return self._profiles[fid]

    def stations(self, fid: FeatureId) -> NDArray[np.float64]:
        """Arc length (metres from the upstream end) of each control point of ``fid``."""
        return self._centreline(fid).stations

    def width(self, fid: FeatureId, s: ArrayLike) -> NDArray[np.float64]:
        """Width (metres) at arc lengths ``s`` along ``fid`` (``ValueError`` outside
        ``[0, length]`` beyond round-off)."""
        return self._interp(fid, s, self.profile(fid).width)

    def discharge(self, fid: FeatureId, s: ArrayLike) -> NDArray[np.float64]:
        """Discharge (m³/s) at arc lengths ``s`` along ``fid``; ``ValueError`` if the edge
        has no discharge profile."""
        q = self.profile(fid).discharge
        if q is None:
            raise ValueError(f"river edge {fid} has no discharge profile")
        return self._interp(fid, s, q)

    def centreline(self, fid: FeatureId) -> tuple[Points, NDArray[np.float64]]:
        """The polyline of ``fid`` at the layer's ``tol`` (upstream first) and the arc
        length of each vertex along the curve."""
        line = self._centreline(fid)
        return line.points, line.s

    def nearest(self, points: ArrayLike) -> RiverPositions:
        """The centreline position nearest each point (ties: the lowest edge index, then
        the most upstream segment). ``ValueError`` for an empty layer."""
        pts = as_points(points)
        if not self.ids:
            raise ValueError("the river layer has no edges")
        tree, seg_edge, a, b, sa, sb = self._segments
        if len(pts) == 0:
            z = np.zeros(0)
            return RiverPositions(np.zeros(0, np.intp), z, z, np.zeros((0, 2)), np.zeros((0, 2)))
        qi, ti = tree.query_nearest(shapely.points(pts), all_matches=True)
        qi = np.asarray(qi, dtype=np.intp)
        ti = np.asarray(ti, dtype=np.intp)
        best = np.full(len(pts), np.iinfo(np.intp).max, dtype=np.intp)
        np.minimum.at(best, qi, ti)
        d = b[best] - a[best]
        den = np.einsum("ij,ij->i", d, d)
        t = np.clip(np.einsum("ij,ij->i", pts - a[best], d) / np.where(den > 0, den, 1.0), 0, 1)
        xy = a[best] + t[:, None] * d
        norm = np.sqrt(den)
        tangent = d / np.where(norm > 0, norm, 1.0)[:, None]
        return RiverPositions(
            edge=_readonly(seg_edge[best].copy()),
            s=_readonly(sa[best] + t * (sb[best] - sa[best])),
            distance=_readonly(np.hypot(*(pts - xy).T)),
            xy=_readonly(xy),
            tangent=_readonly(tangent),
        )

    def width_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """Width at the centreline position nearest each point (:meth:`nearest`)."""
        pos = self.nearest(points)
        out = np.empty(len(pos.s))
        for k in np.unique(pos.edge):
            mask = pos.edge == k
            out[mask] = self.width(self.ids[int(k)], pos.s[mask])
        return out

    def _widths_near(self, geoms: Any, distance: float) -> NDArray[np.float64]:
        """Per shapely geometry, the largest width of the centreline segments within
        ``distance`` of it (each evaluated at its point nearest the geometry); ``0``
        where there is none."""
        geoms = np.asarray(geoms, dtype=object)
        out = np.zeros(len(geoms))
        if not len(geoms) or not self.ids:
            return out
        tree, seg_edge, a, b, sa, sb = self._segments
        qi, ti = tree.query(geoms, predicate="dwithin", distance=distance)
        qi = np.asarray(qi, dtype=np.intp)
        ti = np.asarray(ti, dtype=np.intp)
        if not len(qi):
            return out
        near = shapely.get_coordinates(shapely.shortest_line(tree.geometries[ti], geoms[qi]))
        p = near[0::2]
        d = b[ti] - a[ti]
        den = np.einsum("ij,ij->i", d, d)
        t = np.clip(np.einsum("ij,ij->i", p - a[ti], d) / np.where(den > 0, den, 1.0), 0, 1)
        s = sa[ti] + t * (sb[ti] - sa[ti])
        w = np.empty(len(ti))
        for k in np.unique(seg_edge[ti]):
            mask = seg_edge[ti] == k
            w[mask] = self.width(self.ids[int(k)], s[mask])
        np.maximum.at(out, qi, w)
        return out

    def band(self, fid: FeatureId | None = None) -> Any:
        """The channel as a surface: the centreline of ``fid`` (or of every edge, unioned)
        buffered by half the local width.

        Per polyline segment, the trapezoid between the perpendicular offsets by the half
        widths at its two vertices, unioned with round joins at interior vertices (the
        circular sectors between the offsets of the two segments, empty where the line
        runs straight) and, for the whole layer, a disk at every node joining two or more
        edges (radius: the largest half width there). Sources and mouths have flat ends,
        so a straight edge of constant width ``w`` and length ``L`` has area ``w * L``,
        and a straight linear taper ``L * (w0 + w1) / 2``.
        Returns a ``Polygon`` or ``MultiPolygon`` (empty ``Polygon`` for an empty layer).
        """
        if fid is not None:
            return self._edge_band(self._known(fid))
        parts = [self._edge_band(e) for e in self.ids]
        for nid in self.nodes:
            ends = [
                float(self.profile(e).width[0 if self.edges[e].start == nid else -1])
                for e in self._network.edges_at(nid)
            ]
            if len(ends) >= 2:
                parts.append(shapely.buffer(shapely.Point(self.nodes[nid]), max(ends) / 2))
        if not parts:
            return shapely.Polygon()
        return shapely.union_all(parts)

    # -- edits ----------------------------------------------------------------------------

    def add_node(self, nid: FeatureId, xy: ArrayLike) -> RiverLayer:
        """Add a node (e.g. to join a tributary later); a river passing within ``tol`` is
        split there, its profile carried over to the pieces."""
        return self._derived(self._network.add_node(nid, xy), {})

    def add_edge(
        self,
        eid: FeatureId,
        start: FeatureId,
        end: FeatureId,
        via: ArrayLike = (),
        *,
        width: ArrayLike,
        discharge: ArrayLike | None = None,
        properties: Properties | None = None,
    ) -> RiverLayer:
        """Add a reach flowing from node ``start`` (upstream) to node ``end`` through
        control points ``via``; ``width``/``discharge`` are scalars or one value per
        control point (``start``, ``*via``, ``end``). Crossings split both rivers as in
        ``NetworkLayer.add_edge``. ``TopologyError`` if the reach closes a cycle (or for
        any network invariant), ``KeyError`` for unknown nodes."""
        eid = parse_id(eid)
        via_pts = np.asarray(via, dtype=np.float64).reshape(-1, 2)
        n = len(via_pts) + 2
        prof = RiverProfile.at_points(n, width, discharge)
        net = self._network.add_edge(eid, start, end, via_pts, properties)
        curve = CatmullRom(
            np.vstack([np.asarray(self.nodes[start]), via_pts, np.asarray(self.nodes[end])])
        )
        return self._derived(net, {eid: (curve, prof)})

    def remove_edge(self, fid: FeatureId) -> RiverLayer:
        """Remove one reach (nodes stay)."""
        return self._derived(self._network.remove_edge(fid), {})

    def remove_node(self, nid: FeatureId) -> RiverLayer:
        """Remove an isolated node."""
        return self._derived(self._network.remove_node(nid), {})

    def move_node(self, nid: FeatureId, xy: ArrayLike) -> RiverLayer:
        """Move a node and the ends of its reaches (profiles keep their values)."""
        return self._derived(self._network.move_node(nid, xy), {})

    def move_control_point(self, fid: FeatureId, index: int, xy: ArrayLike) -> RiverLayer:
        """Move an interior control point (profiles keep their values)."""
        return self._derived(self._network.move_control_point(fid, index, xy), {})

    def with_properties(self, fid: FeatureId, properties: Properties) -> RiverLayer:
        return self._derived(self._network.with_properties(fid, properties), {})

    def with_profile(
        self, fid: FeatureId, width: ArrayLike, discharge: ArrayLike | None = None
    ) -> RiverLayer:
        """The layer with the profile of ``fid`` replaced (scalars broadcast)."""
        n = len(self.edges[self._known(fid)].curve.control_points)
        layer = RiverLayer.__new__(RiverLayer)
        layer._setup(
            self._network,
            {**self._profiles, fid: RiverProfile.at_points(n, width, discharge)},
        )
        return layer

    # -- internals ------------------------------------------------------------------------

    def _known(self, fid: FeatureId) -> FeatureId:
        if fid not in self._profiles:
            raise KeyError(f"no river edge {fid}")
        return fid

    def _derived(
        self, network: NetworkLayer, added: Mapping[FeatureId, tuple[EdgeCurve, RiverProfile]]
    ) -> RiverLayer:
        """A layer over ``network`` (an edit of this one): profiles of unchanged and
        reshaped edges carried over, those of split edges divided among their pieces."""
        parents: dict[FeatureId, tuple[EdgeCurve, RiverProfile]] = {
            e: (self.edges[e].curve, self._profiles[e]) for e in self.ids if e not in network.edges
        }
        parents.update(added)
        profiles: dict[FeatureId, RiverProfile] = {}
        for parent in sorted(parents):
            curve, prof = parents[parent]
            pieces: list[FeatureId] = []
            while (pid := derived_id(parent, "split", len(pieces))) in network.edges:
                pieces.append(pid)
            if pieces:
                curves = [network.edges[p].curve for p in pieces]
                profiles.update(zip(pieces, _split_profile(curve, prof, curves), strict=True))
            elif parent in network.edges:  # an added edge that nothing split
                profiles[parent] = prof
        for e in network.ids:
            if e not in profiles:
                if e not in self._profiles:
                    raise TopologyError(f"river edge {e} has no profile")  # pragma: no cover
                profiles[e] = self._profiles[e]
            if len(profiles[e].width) != len(network.edges[e].curve.control_points):
                raise TopologyError(f"river edge {e}: profile does not match its control points")
        layer = RiverLayer.__new__(RiverLayer)
        layer._setup(network, profiles)
        return layer

    def _centreline(self, fid: FeatureId) -> _Centreline:
        line = self._lines.get(fid)
        if line is None:
            curve = self.edges[self._known(fid)].curve
            line = _polygonise(curve, self.tol)
            self._lines[fid] = line
        return line

    def _interp(
        self, fid: FeatureId, s: ArrayLike, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        line = self._centreline(fid)
        at = np.asarray(s, dtype=np.float64)
        total = float(line.stations[-1])
        slack = 1e-9 * max(total, 1.0) + 1e-9
        if np.any(~np.isfinite(at)) or np.any(at < -slack) or np.any(at > total + slack):
            raise ValueError(f"arc length outside [0, {total:g}] on river edge {fid}")
        out: NDArray[np.float64] = np.interp(at, line.stations, values)
        return out

    @property
    def _segments(self) -> tuple[Any, NDArray[np.intp], Points, Points, Any, Any]:
        if self._tree is None:
            seg_edge, a, b, sa, sb = [], [], [], [], []
            for k, fid in enumerate(self.ids):
                line = self._centreline(fid)
                n = len(line.points) - 1
                seg_edge.append(np.full(n, k, dtype=np.intp))
                a.append(line.points[:-1])
                b.append(line.points[1:])
                sa.append(line.s[:-1])
                sb.append(line.s[1:])
            pa, pb = np.concatenate(a), np.concatenate(b)
            tree = shapely.STRtree(shapely.linestrings(np.stack([pa, pb], axis=1)))
            self._tree = (
                tree,
                np.concatenate(seg_edge),
                pa,
                pb,
                np.concatenate(sa),
                np.concatenate(sb),
            )
        out: tuple[Any, NDArray[np.intp], Points, Points, Any, Any] = self._tree
        return out

    def _edge_band(self, fid: FeatureId) -> Any:
        band = self._bands.get(fid)
        if band is None:
            line = self._centreline(fid)
            half = 0.5 * np.interp(line.s, line.stations, self.profile(fid).width)
            band = _variable_buffer(line.points, half)
            self._bands[fid] = band
        return band


def _profiles(
    network: NetworkLayer,
    widths: Mapping[FeatureId, ArrayLike],
    discharges: Mapping[FeatureId, ArrayLike] | None,
) -> dict[FeatureId, RiverProfile]:
    for what, table in (("width", widths), ("discharge", discharges or {})):
        unknown = sorted(set(table) - set(network.edges))
        if unknown:
            raise KeyError(f"{what} given for unknown river edges {unknown}")
    out = {}
    for e in network.ids:
        if e not in widths:
            raise ValueError(f"river edge {e} has no width")
        n = len(network.edges[e].curve.control_points)
        out[e] = RiverProfile.at_points(n, widths[e], (discharges or {}).get(e))
    return out


def _downstream_order(network: NetworkLayer) -> tuple[FeatureId, ...]:
    """Edges in topological order (ties by id). ``TopologyError`` naming the edges on or
    behind a cycle if there is one."""
    edges = network.edges
    by_start: dict[FeatureId, list[FeatureId]] = {}
    waiting: dict[FeatureId, int] = {}
    for e in network.ids:  # sorted, so every list is sorted
        by_start.setdefault(edges[e].start, []).append(e)
    for e in network.ids:
        waiting[e] = 0
    for e in network.ids:
        for nxt in by_start.get(edges[e].end, ()):
            waiting[nxt] += 1
    ready = [e for e in network.ids if waiting[e] == 0]
    heapq.heapify(ready)
    order: list[FeatureId] = []
    while ready:
        e = heapq.heappop(ready)
        order.append(e)
        for nxt in by_start.get(edges[e].end, ()):
            waiting[nxt] -= 1
            if waiting[nxt] == 0:
                heapq.heappush(ready, nxt)
    if len(order) != len(edges):
        stuck = sorted(e for e, n in waiting.items() if n > 0)
        raise TopologyError(f"river edges {stuck} form or follow a cycle: rivers flow downhill")
    return tuple(order)


def _curve_stations(curve: EdgeCurve) -> NDArray[np.float64]:
    out: NDArray[np.float64] = np.concatenate([[0.0], np.cumsum(curve.segment_lengths())])
    return out


def _polygonise(curve: EdgeCurve, tol: float) -> _Centreline:
    """The polyline at ``tol`` with the arc length of each vertex: the curve's arc length
    at the control points, and in between the chord length along the polyline scaled to
    the segment's arc length."""
    stations = _curve_stations(curve)
    seg_len = np.diff(stations)
    n_seg = len(seg_len)
    if isinstance(curve, Polyline):
        pts = curve.polyline(tol)
        params = np.arange(len(pts), dtype=np.float64)
    else:
        pts, params = curve.polyline_with_params(tol)
    chord = np.hypot(*np.diff(pts, axis=0).T)
    cseg = np.minimum(np.floor(params[:-1]).astype(np.intp), n_seg - 1)
    total = np.bincount(cseg, chord, minlength=n_seg)
    before = np.concatenate([[0.0], np.cumsum(total)])[cseg]
    within = np.cumsum(chord) - before
    frac = within / np.where(total[cseg] > 0, total[cseg], 1.0)
    s = np.concatenate([[0.0], stations[cseg] + seg_len[cseg] * frac])
    s[-1] = stations[-1]
    return _Centreline(_readonly(np.array(pts)), _readonly(s), _readonly(stations))


def _split_profile(
    parent: EdgeCurve, profile: RiverProfile, pieces: list[EdgeCurve]
) -> list[RiverProfile]:
    """The profiles of ``pieces`` (consecutive sub-curves of ``parent``, upstream first):
    the parent's values interpolated in arc length at each piece's control points."""
    if not pieces:
        return []
    stations = _curve_stations(parent)
    out = []
    offset = 0.0
    for piece in pieces:
        local = _curve_stations(piece)
        at = np.clip(offset + local, 0.0, stations[-1])
        w = np.interp(at, stations, profile.width)
        q = None if profile.discharge is None else np.interp(at, stations, profile.discharge)
        out.append(RiverProfile(w, q))
        offset += float(local[-1])
    return out


def _variable_buffer(points: Points, half: NDArray[np.float64]) -> Any:
    """Union of per-segment trapezoids (perpendicular offsets by ``half`` at the two
    vertices) and, at each interior vertex, the two circular sectors (radius ``half``)
    between the offsets of the segments meeting there (round joins; empty where the
    centreline runs straight on)."""
    keep = np.concatenate([[True], np.any(np.diff(points, axis=0) != 0, axis=1)])
    pts, h = points[keep], half[keep]
    if len(pts) < 2:
        return shapely.Polygon()
    d = np.diff(pts, axis=0)
    unit = d / np.hypot(d[:, 0], d[:, 1])[:, None]
    nrm = np.column_stack([-unit[:, 1], unit[:, 0]])
    a, b = pts[:-1], pts[1:]
    ha, hb = h[:-1, None], h[1:, None]
    quads = np.stack([a + nrm * ha, b + nrm * hb, b - nrm * hb, a - nrm * ha], axis=1)
    parts = list(shapely.polygons(quads))
    t = np.linspace(0.0, 1.0, _JOIN_POINTS)
    for k in range(1, len(pts) - 1):
        a0 = math.atan2(nrm[k - 1, 1], nrm[k - 1, 0])
        turn = math.atan2(nrm[k, 1], nrm[k, 0]) - a0
        turn = (turn + math.pi) % (2 * math.pi) - math.pi
        if turn == 0.0:
            continue
        for side in (0.0, math.pi):
            ang = a0 + side + t * turn
            arc = pts[k] + h[k] * np.column_stack([np.cos(ang), np.sin(ang)])
            parts.append(shapely.Polygon(np.vstack([pts[k], arc])))
    return shapely.union_all(parts)


# ------------------------------------------------------------------------------- effect


class RiverEffect(Effect):
    """Core effect ``"rivers"``: river crossings cost, boats go down- and upstream.

    See the module docstring for the cost model. ``layer`` names the
    :class:`RiverLayer` in ``ctx.features``; ``roads`` the label of the road arcs that
    are bridges where they cross a river (the roads effect's name; the effect is ordered
    ``after`` it, a soft constraint, so it also works without roads). ``access_spacing``
    (metres) spaces boat stops on feature-only reaches (default: the mesh's median edge
    length). Registered as the built-in effect ``"rivers"`` (zero-argument construction:
    layer ``"rivers"``, roads ``"roads"``).
    """

    name = "rivers"

    def __init__(
        self,
        layer: str = "rivers",
        *,
        roads: str = "roads",
        access_spacing: float | None = None,
    ) -> None:
        if access_spacing is not None and not (
            math.isfinite(access_spacing) and access_spacing > 0
        ):
            raise ValueError(f"access_spacing must be positive and finite, got {access_spacing}")
        if not isinstance(roads, str) or not roads:
            raise ValueError(f"roads must be an effect name, got {roads!r}")
        self.layer = layer
        self.roads = roads
        self.access_spacing = access_spacing
        self.after = (roads,)

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        """``KeyError`` if the layer is missing, ``TypeError`` if it is not a
        :class:`RiverLayer`; ``ValueError`` if the graph's mesh nodes are not
        ``ctx.mesh``'s, or a mesh node tagged ``"river"`` lies off every river."""
        rivers = ctx.features[self.layer]
        if not isinstance(rivers, RiverLayer):
            raise TypeError(
                f"feature layer {self.layer!r} is a {type(rivers).__name__}, not a RiverLayer"
            )
        mesh = ctx.mesh
        if graph.n_mesh_nodes != mesh.n_nodes:
            raise ValueError("the routing graph's mesh nodes are not the context's mesh")
        if not rivers.ids:
            return graph
        edge = mesh.median_edge_length
        eps = EMBED_DISTANCE_REL * edge + rivers.tol
        tagged = mesh.tag_edges(RIVER_TAG) if RIVER_TAG in mesh.tag_names else np.zeros((0, 2))
        tagged = np.asarray(tagged, dtype=np.intp).reshape(-1, 2)
        wet = _wet(rivers, graph.coords, eps)
        tagged_nodes = np.unique(tagged)
        dry = tagged_nodes[~wet[tagged_nodes]]
        if len(dry):
            k = int(dry[0])
            far = float(rivers.nearest(mesh.nodes[[k]]).distance[0])
            raise ValueError(
                f"mesh node {k} is tagged {RIVER_TAG!r} but lies {far:.6g} m from every "
                "river centreline"
            )

        road = np.zeros(graph.n_arcs, dtype=bool)
        road[graph.arcs_labelled(self.roads)] = True
        added = _crossing_costs(graph, rivers, eps, wet, road, edge)
        changed = added > 0
        out = graph
        if changed.any():
            mesh_arcs = np.zeros(graph.n_arcs, dtype=bool)
            mesh_arcs[graph.arcs_labelled(MESH_LABEL)] = True
            out = _relabelled(
                graph.with_weights(graph.weights + added),
                changed & mesh_arcs,
                changed & road,
                f"{self.name}.crossing",
                f"{self.name}.bridge",
            )
        out = self._stem_boats(out, mesh.nodes, tagged, rivers, eps)
        embedded = _embedded_edges(rivers, mesh.nodes[tagged], eps)
        free = [e for e in rivers.ids if e not in embedded]
        spacing = edge if self.access_spacing is None else self.access_spacing
        return self._reach_boats(out, rivers, free, spacing, wet)

    def _stem_boats(
        self,
        graph: RoutingGraph,
        nodes: Points,
        tagged: NDArray[np.intp],
        rivers: RiverLayer,
        eps: float,
    ) -> RoutingGraph:
        """Boat arcs along the tagged mesh edges whose two ends are navigable (a node's
        width: the widest river within ``eps`` of it)."""
        if not len(tagged):
            return graph
        used = np.unique(tagged)
        width = np.zeros(len(nodes))
        width[used] = rivers._widths_near(shapely.points(nodes[used]), eps)
        ok = np.minimum(width[tagged[:, 0]], width[tagged[:, 1]]) >= NAVIGABLE_WIDTH
        pairs = tagged[ok]
        if not len(pairs):
            return graph
        pos = rivers.nearest(0.5 * (nodes[pairs[:, 0]] + nodes[pairs[:, 1]]))
        d = nodes[pairs[:, 1]] - nodes[pairs[:, 0]]
        down = np.where(
            (np.einsum("ij,ij->i", d, pos.tangent) >= 0)[:, None], pairs, pairs[:, ::-1]
        )
        return _boat_arcs(graph, down, self.name)

    def _reach_boats(
        self,
        graph: RoutingGraph,
        rivers: RiverLayer,
        free: list[FeatureId],
        spacing: float,
        wet: NDArray[np.bool_],
    ) -> RoutingGraph:
        """Boat arcs and access along feature-only reaches (module docstring)."""
        node_ids = sorted({n for e in free for n in (rivers.edges[e].start, rivers.edges[e].end)})
        index = {nid: k for k, nid in enumerate(node_ids)}
        coords: list[NDArray[np.float64]] = [
            np.array([rivers.nodes[n] for n in node_ids], dtype=np.float64).reshape(-1, 2)
        ]
        widths: list[NDArray[np.float64]] = [np.zeros(len(node_ids))]
        n_new = len(node_ids)
        steps: list[NDArray[np.intp]] = []
        for e in free:
            pts, s = rivers.centreline(e)
            dense = densify(pts, spacing)
            chord = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
            dchord = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(dense, axis=0).T))])
            w = rivers.width(e, np.clip(np.interp(dchord, chord, s), 0.0, s[-1]))
            local = np.empty(len(dense), dtype=np.intp)
            local[0] = index[rivers.edges[e].start]
            local[-1] = index[rivers.edges[e].end]
            local[1:-1] = np.arange(n_new, n_new + len(dense) - 2, dtype=np.intp)
            n_new += len(dense) - 2
            coords.append(dense[1:-1])
            widths[0][local[0]] = max(widths[0][local[0]], w[0])
            widths[0][local[-1]] = max(widths[0][local[-1]], w[-1])
            widths.append(w[1:-1])
            nav = np.minimum(w[:-1], w[1:]) >= NAVIGABLE_WIDTH
            steps.append(np.column_stack([local[:-1], local[1:]])[nav])
        step = np.concatenate(steps).reshape(-1, 2) if steps else np.zeros((0, 2), np.intp)
        if not len(step):
            return graph
        used = np.unique(step)
        xy = np.concatenate(coords)[used]
        w_used = np.concatenate(widths)[used]
        renum = np.full(n_new, -1, dtype=np.intp)
        renum[used] = np.arange(len(used), dtype=np.intp)
        graph, idx = graph.with_nodes(xy)
        graph = _boat_arcs(graph, idx[renum[step]], self.name)
        mesh_node = graph.nearest_nodes(xy)
        surcharge = np.where(
            wet[mesh_node],
            0.0,
            0.5 * crossing_distance(w_used) * graph.node_costs[mesh_node],
        )
        return graph.with_access(idx, label=f"{self.name}.access", extra=surcharge)


def _wet(rivers: RiverLayer, points: Points, eps: float) -> NDArray[np.bool_]:
    """Which points lie within ``eps`` of a river centreline (*in the water*)."""
    out = np.zeros(len(points), dtype=bool)
    if len(points):
        tree = rivers._segments[0]
        qi, _ = tree.query(shapely.points(points), predicate="dwithin", distance=eps)
        out[np.asarray(qi, dtype=np.intp)] = True
    return out


def _embedded_edges(rivers: RiverLayer, tagged_segments: Points, distance: float) -> set[FeatureId]:
    """River edges lying along the tagged mesh edges (:data:`EMBED_DISTANCE_REL`)."""
    if not len(tagged_segments):
        return set()
    zone = shapely.buffer(shapely.multilinestrings(list(tagged_segments)), distance)
    shapely.prepare(zone)
    out = set()
    for e in rivers.ids:
        line = rivers.geometry(e)
        outside = shapely.length(shapely.difference(line, zone))
        if outside <= _EMBEDDED_SHARE * shapely.length(line):
            out.add(e)
    return out


@dataclass(frozen=True, eq=False)
class _Stretches:
    """Charged water stretches of arcs: arc index, parameter interval ``[a, b]`` along
    the arc, and whether the stretch holds the arc's tail or head (neither: interior)."""

    arc: NDArray[np.intp]
    a: NDArray[np.float64]
    b: NDArray[np.float64]
    at_tail: NDArray[np.bool_]
    at_head: NDArray[np.bool_]


def _water_stretches(
    graph: RoutingGraph, rivers: RiverLayer, eps: float, wet: NDArray[np.bool_]
) -> _Stretches:
    """The stretches of every arc lying within ``eps`` of the rivers' centrelines (all
    lines together, so stretches of several lines within ``eps`` of each other are one).
    A stretch within ``eps`` of a wet end of the arc is merged into that end's stretch;
    an arc wholly in the water (along a line) has no charged stretch."""
    polylines = [rivers.centreline(e)[0] for e in rivers.ids]
    lines = [shapely.linestrings(p) for p in polylines]
    zone = shapely.buffer(shapely.multilinestrings(lines), eps, quad_segs=16)
    cand = np.asarray(graph.arc_tree.query(zone, predicate="intersects"), dtype=np.intp)
    cand = np.union1d(cand, np.flatnonzero(wet[graph.arcs].any(axis=1)))
    p0 = graph.coords[graph.arcs[cand, 0]]
    p1 = graph.coords[graph.arcs[cand, 1]]
    d = p1 - p0
    length = np.hypot(*d.T)
    parts, which = shapely.get_parts(
        shapely.intersection(shapely.linestrings(np.stack([p0, p1], 1)), zone),
        return_index=True,
    )
    lo = np.full(len(parts), np.inf)
    hi = np.full(len(parts), -np.inf)
    coords, part_of = shapely.get_coordinates(parts, return_index=True)
    which = np.asarray(which, dtype=np.intp)
    owner = which[part_of]
    den = np.where(length > 0, length * length, 1.0)[owner]
    t = np.clip(np.einsum("ij,ij->i", coords - p0[owner], d[owner]) / den, 0.0, 1.0)
    np.minimum.at(lo, part_of, t)
    np.maximum.at(hi, part_of, t)
    order = np.lexsort((lo, which))
    order = order[np.isfinite(lo[order])]  # empty parts (no intersection) have no points
    by_arc: dict[int, list[list[float]]] = {}
    for k in order:
        by_arc.setdefault(int(which[k]), []).append([float(lo[k]), float(hi[k])])
    out_arc: list[int] = []
    out_a: list[float] = []
    out_b: list[float] = []
    out_tail: list[bool] = []
    out_head: list[bool] = []
    for j, arc in enumerate(cand):
        ivals = by_arc.get(j, [])
        span = float(length[j])
        merged = [list(iv) for iv in ivals]  # disjoint: the zone is one union
        tail_wet, head_wet = bool(wet[graph.arcs[arc, 0]]), bool(wet[graph.arcs[arc, 1]])
        if tail_wet:
            if merged and merged[0][0] * span <= eps:
                merged[0][0] = 0.0
            else:
                merged.insert(0, [0.0, 0.0])
        if head_wet:
            if merged and (1.0 - merged[-1][1]) * span <= eps:
                merged[-1][1] = 1.0
            else:
                merged.append([1.0, 1.0])
        for k, (a, b) in enumerate(merged):
            at_tail = tail_wet and k == 0
            at_head = head_wet and k == len(merged) - 1
            if at_tail and at_head:
                continue  # along the river (in the water all the way)
            out_arc.append(int(arc))
            out_a.append(a)
            out_b.append(b)
            out_tail.append(at_tail)
            out_head.append(at_head)
    return _Stretches(
        np.array(out_arc, dtype=np.intp),
        np.array(out_a, dtype=np.float64),
        np.array(out_b, dtype=np.float64),
        np.array(out_tail, dtype=bool),
        np.array(out_head, dtype=bool),
    )


def _crossing_costs(
    graph: RoutingGraph,
    rivers: RiverLayer,
    eps: float,
    wet: NDArray[np.bool_],
    road: NDArray[np.bool_],
    bridge_reach: float,
) -> NDArray[np.float64]:
    """Per arc, the crossing surcharge (module docstring)."""
    added = np.zeros(graph.n_arcs)
    if graph.n_arcs == 0:
        return added
    hits = _water_stretches(graph, rivers, eps, wet)
    if not len(hits.arc):
        return added
    arc, a, b = hits.arc, hits.a, hits.b
    tail, head = graph.arcs[arc, 0], graph.arcs[arc, 1]
    p0, p1 = graph.coords[tail], graph.coords[head]
    q0 = p0 + a[:, None] * (p1 - p0)
    q1 = p0 + b[:, None] * (p1 - p0)
    stretch = np.where(a == b, shapely.points(q0), shapely.linestrings(np.stack([q0, q1], 1)))
    full = crossing_distance(rivers._widths_near(stretch, eps))
    on_road = road[arc]
    # bridge nodes: the wet mesh node nearest each road crossing, within bridge_reach
    bridged = np.zeros(graph.n_nodes, dtype=bool)
    wet_mesh = np.flatnonzero(wet[: graph.n_mesh_nodes])
    if on_road.any() and len(wet_mesh):
        mid = 0.5 * (q0[on_road] + q1[on_road])
        _, near = shapely.STRtree(shapely.points(graph.coords[wet_mesh])).query_nearest(
            shapely.points(mid), max_distance=bridge_reach
        )
        bridged[wet_mesh[np.asarray(near, dtype=np.intp)]] = True
    c = graph.node_costs
    t = 0.5 * (a + b)
    interior = ~hits.at_tail & ~hits.at_head
    f_tail = np.where(on_road | bridged[tail], BRIDGE_FACTOR, 1.0)
    f_head = np.where(on_road | bridged[head], BRIDGE_FACTOR, 1.0)
    f_mid = np.where(on_road, BRIDGE_FACTOR, 1.0)
    cost = np.where(interior, full * ((1.0 - t) * c[tail] + t * c[head]) * f_mid, 0.0)
    cost += np.where(hits.at_tail, 0.5 * full * c[tail] * f_tail, 0.0)
    cost += np.where(hits.at_head, 0.5 * full * c[head] * f_head, 0.0)
    np.add.at(added, arc, cost)
    return added


def _boat_arcs(graph: RoutingGraph, down: NDArray[np.intp], label: str) -> RoutingGraph:
    """For each ``(upstream, downstream)`` node pair, the downstream and upstream arcs."""
    length = np.hypot(*(graph.coords[down[:, 1]] - graph.coords[down[:, 0]]).T)
    cost = graph.node_costs[down].mean(axis=1)
    floor = 1e-9 * max(float(np.median(length)), 1.0)
    base = np.maximum(length, floor) * cost
    return graph.with_edges(
        down, DOWNSTREAM_FACTOR * base, label=label, reverse_weights=UPSTREAM_FACTOR * base
    )


def _relabelled(
    graph: RoutingGraph,
    crossing: NDArray[np.bool_],
    bridge: NDArray[np.bool_],
    crossing_label: str,
    bridge_label: str,
) -> RoutingGraph:
    """``graph`` with the arcs in ``crossing``/``bridge`` relabelled (``arc_mesh`` kept)."""
    labels = list(graph.labels)
    codes = np.array(graph.arc_label)
    for mask, label in ((crossing, crossing_label), (bridge, bridge_label)):
        if mask.any():
            if label not in labels:
                labels.append(label)
            codes[mask] = labels.index(label)
    return RoutingGraph(
        graph.coords,
        graph.n_mesh_nodes,
        graph.arcs,
        graph.weights,
        node_costs=graph.node_costs,
        arc_mesh=graph.arc_mesh,
        arc_label=codes,
        labels=tuple(labels),
    )
