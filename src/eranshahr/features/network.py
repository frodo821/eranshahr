"""NetworkLayer: nodes joined by curve edges (roads), with crossings made into nodes.

Owner: impl-areanet.

Model
-----
- **nodes**: ``FeatureId`` -> ``(x, y)`` metres.
- **edges**: ``FeatureId`` -> :class:`NetworkEdge`, an open curve from node ``start`` to
  node ``end`` (curve endpoints equal the node coordinates exactly). ``ids`` lists edges:
  edges are the features (a road), nodes are their junctions.
- **properties** per edge. ``cost_factor``: travel cost per metre along the edge, in the
  same units as the routing cost field (see ``eranshahr.space.routing``); lower than the
  terrain's cost means the road speeds travel. Required by :class:`RoadEffect`.
  ``one_way``: non-zero (conventionally ``1.0``) makes the edge passable only from its
  ``start`` node to its ``end`` node in routing; absent or ``0`` means both ways.

Planarity: edges never cross. :meth:`NetworkLayer.add_edge` *makes* the network planar:
wherever the new edge crosses an existing edge (or passes within ``tol`` of an existing
node), a node is created and both edges are split there. Deterministic ids:

- crossing node: ``derived_id((new_edge, other_edge), "cross", k, namespace=<namespace
  of the new edge's start node>)``, ``k`` = order of the crossing along the new edge;
- pieces of a split edge ``e``: ``derived_id(e, "split", i)``, ``i`` = order along ``e``.

Pieces inherit the split edge's properties. :meth:`NetworkLayer.origin` maps every edge
to the id originally passed to ``add_edge`` (label tables key on that), and
:meth:`NetworkLayer.pieces` maps back. Splitting preserves geometry: each edge is cut at
its own curve parameter of the crossing with ``split_at`` (pieces are
:class:`~eranshahr.features.spline.HermiteCurve`, exactly the original curve), the
parameters found from the polylines and refined on the two cubic segments (e.g. a few
Newton steps); the crossing node is the refined point, and the piece ends are moved onto
it (``moved``, a displacement of round-off size, never more than ``tol``). So splitting
cannot create new crossings. Other edits (moving nodes or control points) that would
create a crossing raise ``TopologyError`` rather than splitting. All geometry is
polygonised at the layer's ``tol``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from eranshahr.features.base import NETWORK, Effect, EffectContext, Properties, freeze_properties
from eranshahr.features.ids import FeatureId, derived_id, namespace_of, parse_id
from eranshahr.features.spline import CatmullRom, HermiteCurve, Polyline
from eranshahr.features.topology import TopologyError
from eranshahr.layers.base import Points
from eranshahr.space.routing import RoutingGraph

__all__ = ["COST_FACTOR", "ONE_WAY", "NetworkEdge", "NetworkLayer", "RoadEffect"]

COST_FACTOR: Final = "cost_factor"
"""Edge property: routing cost per metre along the edge."""
ONE_WAY: Final = "one_way"
"""Edge property: non-zero means routing may follow the edge only from ``start`` to
``end`` (pieces of a split edge inherit it, and keep the direction)."""

type EdgeCurve = CatmullRom | HermiteCurve | Polyline

_EMPTY: Final[Properties] = freeze_properties(None)
_SHARED_REL: Final = 1e-6
"""Contacts closer than ``_SHARED_REL * tol`` to a shared end node count as that node."""
_SNAP_PARAM: Final = 1e-9
"""Cuts closer than this (in the local segment parameter) to a control point are moved
onto it, so a cut never produces a piece of round-off length."""
_NEWTON_STEPS: Final = 12


@dataclass(frozen=True, eq=False)
class NetworkEdge:
    """An open curve from node ``start`` to node ``end`` (``start != end``)."""

    curve: EdgeCurve
    start: FeatureId
    end: FeatureId

    def __post_init__(self) -> None:
        if self.curve.closed:
            raise ValueError("a network edge's curve must be open")
        if self.start == self.end:
            raise ValueError("a network edge must join two different nodes")


@dataclass(frozen=True, eq=False)
class _Line:
    """An edge polygonised at the layer's ``tol``: vertices, their curve parameters and
    the shapely ``LineString``."""

    points: Points
    params: NDArray[np.float64]
    geom: Any


@dataclass(frozen=True)
class _Cut:
    """Where to cut a curve: global parameter ``u``, the node there and its position."""

    u: float
    node: FeatureId
    xy: tuple[float, float]


class NetworkLayer:
    """An immutable planar network. ``tol`` (metres) is the polygonisation tolerance for
    crossing detection and the snapping distance to existing nodes.

    Invariants (checked on construction and after every edit, ``TopologyError``):

    - every edge's ``start``/``end`` is a node and its curve begins/ends exactly there;
    - every edge's polyline is simple;
    - two edges meet only at the nodes they share (no crossing, no overlap);
    - no node lies within ``tol`` of another node or of an edge it is not an end of.
    """

    kind: Final = NETWORK

    def __init__(
        self,
        nodes: Mapping[FeatureId, ArrayLike] | None = None,
        edges: Mapping[FeatureId, NetworkEdge] | None = None,
        *,
        tol: float,
        properties: Mapping[FeatureId, Properties] | None = None,
        origins: Mapping[FeatureId, FeatureId] | None = None,
    ) -> None:
        """Validate: endpoints exist and match curve ends, no crossings (``TopologyError``).
        ``origins`` defaults to each edge being its own origin.

        Also ``ValueError`` for a bad ``tol``, an invalid id or coordinate, or an origin
        that is a different current edge; ``TypeError`` for an edge that is not a
        :class:`NetworkEdge` over a ``CatmullRom``/``HermiteCurve``/``Polyline``;
        ``KeyError`` for properties or origins of unknown edges."""
        t = float(tol)
        if not (math.isfinite(t) and t > 0):
            raise ValueError(f"tol must be positive and finite, got {tol}")
        node_map = {parse_id(nid): _xy(xy, f"node {nid}") for nid, xy in (nodes or {}).items()}
        edge_map: dict[FeatureId, NetworkEdge] = {}
        for eid, edge in (edges or {}).items():
            if not isinstance(edge, NetworkEdge):
                raise TypeError(f"edge {eid}: expected a NetworkEdge, got {type(edge).__name__}")
            if not isinstance(edge.curve, CatmullRom | HermiteCurve | Polyline):
                raise TypeError(f"edge {eid}: unsupported curve {type(edge.curve).__name__}")
            edge_map[parse_id(eid)] = edge
        props: dict[FeatureId, Properties] = {}
        for fid, p in (properties or {}).items():
            if fid not in edge_map:
                raise KeyError(f"properties given for unknown edge {fid}")
            props[fid] = freeze_properties(p)
        origin_map = {eid: eid for eid in edge_map}
        for fid, o in (origins or {}).items():
            if fid not in edge_map:
                raise KeyError(f"origin given for unknown edge {fid}")
            origin_map[fid] = parse_id(o)
        for fid, o in origin_map.items():
            if o != fid and o in edge_map:
                raise ValueError(f"edge {fid} has origin {o}, which is a different current edge")
        self._init(t, node_map, edge_map, props, origin_map, {})
        self._validate(set(self._edges), set(self._nodes))

    def _init(
        self,
        tol: float,
        nodes: Mapping[FeatureId, tuple[float, float]],
        edges: Mapping[FeatureId, NetworkEdge],
        props: Mapping[FeatureId, Properties],
        origins: Mapping[FeatureId, FeatureId],
        lines: Mapping[FeatureId, _Line],
    ) -> None:
        self._tol = tol
        self._nodes: Mapping[FeatureId, tuple[float, float]] = MappingProxyType(
            {n: nodes[n] for n in sorted(nodes)}
        )
        self._ids = tuple(sorted(edges))
        self._edges: Mapping[FeatureId, NetworkEdge] = MappingProxyType(
            {e: edges[e] for e in self._ids}
        )
        self._props: Mapping[FeatureId, Properties] = MappingProxyType(
            {e: props[e] for e in sorted(props) if e in edges and props[e]}
        )
        self._origins: Mapping[FeatureId, FeatureId] = MappingProxyType(
            {e: origins[e] for e in self._ids}
        )
        self._lines: dict[FeatureId, _Line] = dict(lines)

    def _derive(
        self,
        *,
        nodes: Mapping[FeatureId, tuple[float, float]] | None = None,
        edges: Mapping[FeatureId, NetworkEdge] | None = None,
        props: Mapping[FeatureId, Properties] | None = None,
        origins: Mapping[FeatureId, FeatureId] | None = None,
        changed_edges: Iterable[FeatureId] = (),
        changed_nodes: Iterable[FeatureId] = (),
    ) -> NetworkLayer:
        """A new layer from parts of this one; validates what changed."""
        edges = self._edges if edges is None else edges
        lines = {e: ln for e, ln in self._lines.items() if edges.get(e) is self._edges.get(e)}
        layer = NetworkLayer.__new__(NetworkLayer)
        layer._init(
            self._tol,
            self._nodes if nodes is None else nodes,
            edges,
            self._props if props is None else props,
            self._origins if origins is None else origins,
            lines,
        )
        layer._validate(set(changed_edges), set(changed_nodes))
        return layer

    def __repr__(self) -> str:
        return f"NetworkLayer({len(self._nodes)} nodes, {len(self._ids)} edges, tol={self._tol:g})"

    # -- FeatureLayer protocol --------------------------------------------------------

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        """Edge ids, sorted."""
        return self._ids

    def geometry(self, fid: FeatureId) -> Any:
        """The edge as a shapely ``LineString`` (polygonised at the layer's ``tol``)."""
        return self._line(self._edge_id(fid)).geom

    def properties(self, fid: FeatureId) -> Properties:
        return self._props.get(self._edge_id(fid), _EMPTY)

    # -- queries -----------------------------------------------------------------------

    @property
    def tol(self) -> float:
        return self._tol

    @property
    def nodes(self) -> Mapping[FeatureId, tuple[float, float]]:
        return self._nodes

    @property
    def edges(self) -> Mapping[FeatureId, NetworkEdge]:
        return self._edges

    def edges_at(self, node: FeatureId) -> tuple[FeatureId, ...]:
        """Edges incident to ``node``, sorted."""
        self._node_id(node)
        return self._incidence.get(node, ())

    def length(self, fid: FeatureId) -> float:
        """Arc length of edge ``fid`` in metres."""
        return self._edges[self._edge_id(fid)].curve.length()

    def origin(self, fid: FeatureId) -> FeatureId:
        """The id passed to ``add_edge`` that edge ``fid`` descends from."""
        return self._origins[self._edge_id(fid)]

    def pieces(self, origin: FeatureId) -> tuple[FeatureId, ...]:
        """Current edges descending from ``origin``, in order along it.

        Pieces are chained end to start; if removals broke the chain, the fragments
        follow one another ordered by the id of their first piece. ``KeyError`` if no
        current edge descends from ``origin``."""
        try:
            return self._pieces[origin]
        except KeyError:
            raise KeyError(f"no edge descends from {origin}") from None

    # -- edits --------------------------------------------------------------------------

    def add_node(self, nid: FeatureId, xy: ArrayLike) -> NetworkLayer:
        """Add a node. If ``xy`` lies within ``tol`` of an edge's interior, that edge is
        split there. ``TopologyError`` if ``nid`` exists or ``xy`` is within ``tol`` of
        another node.

        Every edge within ``tol`` is split (pieces ``derived_id(e, "split", i)``) at its
        point nearest ``xy``, and the pieces' ends are moved onto ``xy``."""
        nid = parse_id(nid)
        if nid in self._nodes:
            raise TopologyError(f"node {nid} already exists")
        p = _xy(xy, f"node {nid}")
        near = self._nodes_within(np.array(p), self._tol)
        if near:
            raise TopologyError(f"node {nid} would lie within tol of node {near[0]}")
        nodes = {**self._nodes, nid: p}
        edges = dict(self._edges)
        props = dict(self._props)
        origins = dict(self._origins)
        changed: list[FeatureId] = []
        if self._ids:
            hits = self._edge_tree.query(shapely.Point(p), predicate="dwithin", distance=self._tol)
            for e in sorted(self._ids[int(k)] for k in hits):
                line = self._line(e)
                u = _nearest_param(self._edges[e].curve, line, np.array(p))
                changed += self._split_into(e, [_Cut(u, nid, p)], edges, props, origins)
        return self._derive(
            nodes=nodes,
            edges=edges,
            props=props,
            origins=origins,
            changed_edges=changed,
            changed_nodes=[nid],
        )

    def add_edge(
        self,
        eid: FeatureId,
        start: FeatureId,
        end: FeatureId,
        via: ArrayLike = (),
        properties: Properties | None = None,
    ) -> NetworkLayer:
        """Add a road from node ``start`` to node ``end`` through control points ``via``
        (``(k, 2)``), splitting at crossings (module docstring). ``TopologyError`` if the
        new edge intersects itself or ``eid`` is in use (as an edge or an origin).

        The new edge is ``CatmullRom([start, *via, end])``. Crossing ids: ``k`` counts the
        crossing nodes created by this call in order along the new edge (nodes the edge
        merely passes within ``tol`` of are reused, not counted). ``TopologyError`` also if
        the new edge overlaps an existing edge along a stretch, or if the result breaks an
        invariant (e.g. two crossings closer than ``tol``). ``KeyError`` for unknown
        nodes; ``ValueError`` for repeated consecutive control points or
        ``start == end``."""
        eid = parse_id(eid)
        if eid in self._edges or eid in self._pieces:
            raise TopologyError(f"edge id {eid} is already in use")
        sxy = np.array(self._nodes[self._node_id(start)])
        exy = np.array(self._nodes[self._node_id(end)])
        mid = np.asarray(via, dtype=np.float64).reshape(-1, 2)
        curve = CatmullRom(np.vstack([sxy, mid, exy]))
        new_edge = NetworkEdge(curve, start, end)
        line = _polygonise(curve, self._tol)
        if not shapely.is_simple(line.geom):
            raise TopologyError(f"edge {eid} intersects itself")

        snaps: dict[FeatureId, _Cut] = {}
        node_hits = (
            self._node_tree.query(line.geom, predicate="dwithin", distance=self._tol)
            if self._nodes
            else []
        )
        for k in sorted(int(k) for k in node_hits):
            nid = self._node_ids[k]
            if nid not in (start, end):
                p = self._node_array[k]
                snaps[nid] = _Cut(_nearest_param(curve, line, p), nid, self._nodes[nid])

        crossings: list[tuple[float, FeatureId, float, tuple[float, float]]] = []
        edge_hits = self._edge_tree.query(line.geom, predicate="intersects") if self._ids else []
        for e in sorted(self._ids[int(k)] for k in edge_hits):
            other = self._edges[e]
            shared = [self._nodes[n] for n in {start, end} & {other.start, other.end}]
            for p in self._contacts(e, line.geom, self._line(e).geom, shared):
                near = self._nodes_within(p, self._tol)
                if near:
                    # passes (within tol) through a node: handled by the snaps (or, at the
                    # new edge's own ends, left to the final validation)
                    nid = near[0]
                    if nid not in (start, end) and nid not in snaps:
                        u0 = _nearest_param(curve, line, np.array(self._nodes[nid]))
                        snaps[nid] = _Cut(u0, nid, self._nodes[nid])
                    continue
                u, v, xy = _refine_crossing(
                    curve,
                    _param_of(line, p),
                    other.curve,
                    _param_of(self._line(e), p),
                )
                crossings.append((u, e, v, xy))

        crossings.sort(key=lambda c: (c[0], c[1]))
        cross_ns = namespace_of(start)
        new_nodes: dict[FeatureId, tuple[float, float]] = {}
        splits: dict[FeatureId, list[_Cut]] = {}
        cuts = list(snaps.values())
        for k, (u, e, v, xy) in enumerate(crossings):
            nid = derived_id((eid, e), "cross", k, namespace=cross_ns)
            if nid in self._nodes or nid in new_nodes:
                raise TopologyError(f"crossing node id {nid} is already in use")
            new_nodes[nid] = xy
            cuts.append(_Cut(u, nid, xy))
            splits.setdefault(e, []).append(_Cut(v, nid, xy))

        edges = dict(self._edges)
        props = dict(self._props)
        origins = dict(self._origins)
        changed: list[FeatureId] = []
        for e in sorted(splits):
            changed += self._split_into(e, splits[e], edges, props, origins)
        edges[eid] = new_edge
        origins[eid] = eid
        if properties:
            props[eid] = freeze_properties(properties)
        if cuts:
            changed += self._split_into(eid, cuts, edges, props, origins)
        else:
            changed.append(eid)
        return self._derive(
            nodes={**self._nodes, **new_nodes},
            edges=edges,
            props=props,
            origins=origins,
            changed_edges=changed,
            changed_nodes=new_nodes,
        )

    def remove_edge(self, fid: FeatureId) -> NetworkLayer:
        """Remove one edge (nodes stay). ``KeyError`` if unknown."""
        self._edge_id(fid)
        return self._derive(
            edges={e: v for e, v in self._edges.items() if e != fid},
            props={e: v for e, v in self._props.items() if e != fid},
            origins={e: v for e, v in self._origins.items() if e != fid},
        )

    def remove_node(self, nid: FeatureId) -> NetworkLayer:
        """Remove an isolated node (``TopologyError`` if edges still use it)."""
        used = self.edges_at(nid)
        if used:
            raise TopologyError(f"node {nid} is still used by edges {list(used)}")
        return self._derive(nodes={n: v for n, v in self._nodes.items() if n != nid})

    def move_node(self, nid: FeatureId, xy: ArrayLike) -> NetworkLayer:
        """Move node ``nid`` and the matching ends of its edges. ``TopologyError`` (no
        splitting) if that makes edges cross or brings it within ``tol`` of another
        node or edge."""
        self._node_id(nid)
        p = _xy(xy, f"node {nid}")
        edges = dict(self._edges)
        incident = self.edges_at(nid)
        for e in incident:
            edge = edges[e]
            curve = edge.curve
            if edge.start == nid:
                curve = curve.moved(0, p)
            if edge.end == nid:
                curve = curve.moved(len(curve.control_points) - 1, p)
            edges[e] = NetworkEdge(curve, edge.start, edge.end)
        return self._derive(
            nodes={**self._nodes, nid: p},
            edges=edges,
            changed_edges=incident,
            changed_nodes=[nid],
        )

    def move_control_point(self, fid: FeatureId, index: int, xy: ArrayLike) -> NetworkLayer:
        """Move an interior control point (``0 < index < n - 1``) of edge ``fid``.
        ``IndexError`` for another index; ``TopologyError`` (no splitting) if the edge
        would then cross another or pass within ``tol`` of a node."""
        edge = self._edges[self._edge_id(fid)]
        n = len(edge.curve.control_points)
        if not 0 < index < n - 1:
            raise IndexError(f"edge {fid}: {index} is not an interior control point (n={n})")
        moved = NetworkEdge(edge.curve.moved(index, _xy(xy, "control point")), edge.start, edge.end)
        return self._derive(edges={**self._edges, fid: moved}, changed_edges=[fid])

    def with_properties(self, fid: FeatureId, properties: Properties) -> NetworkLayer:
        """The layer with the properties of edge ``fid`` replaced (``KeyError`` if unknown)."""
        self._edge_id(fid)
        return self._derive(props={**self._props, fid: freeze_properties(properties)})

    # -- internals ----------------------------------------------------------------------

    def _edge_id(self, fid: FeatureId) -> FeatureId:
        if fid not in self._edges:
            raise KeyError(f"no edge {fid}")
        return fid

    def _node_id(self, nid: FeatureId) -> FeatureId:
        if nid not in self._nodes:
            raise KeyError(f"no node {nid}")
        return nid

    def _line(self, fid: FeatureId) -> _Line:
        line = self._lines.get(fid)
        if line is None:
            line = _polygonise(self._edges[fid].curve, self._tol)
            self._lines[fid] = line
        return line

    @cached_property
    def _node_ids(self) -> tuple[FeatureId, ...]:
        return tuple(self._nodes)

    @cached_property
    def _node_array(self) -> Points:
        arr = np.array([self._nodes[n] for n in self._node_ids], dtype=np.float64).reshape(-1, 2)
        arr.setflags(write=False)
        return arr

    @cached_property
    def _node_kdtree(self) -> cKDTree:
        return cKDTree(self._node_array)

    @cached_property
    def _node_tree(self) -> Any:
        """STRtree over the nodes; item ``k`` is ``_node_ids[k]``."""
        return shapely.STRtree(shapely.points(self._node_array))

    @cached_property
    def _edge_tree(self) -> Any:
        """STRtree over the edges' polylines; item ``k`` is ``ids[k]``."""
        return shapely.STRtree([self._line(e).geom for e in self._ids])

    @cached_property
    def _incidence(self) -> Mapping[FeatureId, tuple[FeatureId, ...]]:
        out: dict[FeatureId, list[FeatureId]] = {}
        for e in self._ids:  # sorted, so every list is sorted
            edge = self._edges[e]
            out.setdefault(edge.start, []).append(e)
            out.setdefault(edge.end, []).append(e)
        return MappingProxyType({n: tuple(v) for n, v in out.items()})

    @cached_property
    def _pieces(self) -> Mapping[FeatureId, tuple[FeatureId, ...]]:
        groups: dict[FeatureId, list[FeatureId]] = {}
        for e in self._ids:
            groups.setdefault(self._origins[e], []).append(e)
        out: dict[FeatureId, tuple[FeatureId, ...]] = {}
        for origin, members in groups.items():
            ends = {self._edges[m].end for m in members}
            by_start: dict[FeatureId, list[FeatureId]] = {}
            for m in members:  # sorted, so every list is sorted
                by_start.setdefault(self._edges[m].start, []).append(m)
            heads = [m for m in members if self._edges[m].start not in ends]
            order: list[FeatureId] = []
            seen: set[FeatureId] = set()
            for head in heads:
                cur: FeatureId | None = head
                while cur is not None and cur not in seen:
                    order.append(cur)
                    seen.add(cur)
                    nxt = [m for m in by_start.get(self._edges[cur].end, ()) if m not in seen]
                    cur = nxt[0] if len(nxt) == 1 else None
            order += [m for m in members if m not in seen]
            out[origin] = tuple(order)
        return MappingProxyType(out)

    def _nodes_within(self, p: ArrayLike, r: float) -> list[FeatureId]:
        """Ids of the nodes within ``r`` of point ``p``, nearest first (ties by id)."""
        if not self._nodes:
            return []
        q = np.asarray(p, dtype=np.float64)
        idx = self._node_kdtree.query_ball_point(q, r)
        found = [(float(np.hypot(*(self._node_array[k] - q))), self._node_ids[k]) for k in idx]
        return [nid for _, nid in sorted(found)]

    def _contacts(
        self, what: FeatureId, a: Any, b: Any, shared: list[tuple[float, float]]
    ) -> list[NDArray[np.float64]]:
        """Points where lines ``a`` and ``b`` meet other than at ``shared`` nodes.
        ``TopologyError`` if they overlap along a stretch."""
        out: list[NDArray[np.float64]] = []
        eps = _SHARED_REL * self._tol
        for part in shapely.get_parts(shapely.intersection(a, b)):
            if shapely.is_empty(part):
                continue
            if shapely.get_type_id(part) != 0:  # not a point: a shared stretch
                if shapely.length(part) > 0:
                    pt = shapely.get_coordinates(part)[0]
                    raise TopologyError(f"edge {what} overlaps another edge near {tuple(pt)}")
                continue
            p = shapely.get_coordinates(part)[0]
            if any(math.hypot(p[0] - s[0], p[1] - s[1]) <= eps for s in shared):
                continue
            out.append(p)
        out.sort(key=lambda q: (q[0], q[1]))
        return out

    def _split_into(
        self,
        fid: FeatureId,
        cuts: list[_Cut],
        edges: dict[FeatureId, NetworkEdge],
        props: dict[FeatureId, Properties],
        origins: dict[FeatureId, FeatureId],
    ) -> list[FeatureId]:
        """Replace edge ``fid`` in ``edges`` (and its properties and origin) by its pieces
        between ``cuts``; returns the piece ids in order."""
        edge = edges.pop(fid)
        cuts = sorted(cuts, key=lambda c: c.u)
        n_seg = len(edge.curve.control_points) - 1
        for a, b in itertools.pairwise(cuts):
            if not a.u < b.u:
                raise TopologyError(f"edge {fid} would be cut twice at one point")
        if cuts and not (cuts[0].u > 0.0 and cuts[-1].u < n_seg):
            raise TopologyError(f"edge {fid} would be cut at its end")
        curves = _cut_curve(edge.curve, [(c.u, c.xy) for c in cuts])
        chain = [edge.start, *(c.node for c in cuts), edge.end]
        prop = props.pop(fid, None)
        origin = origins.pop(fid)
        ids = []
        for i, curve in enumerate(curves):
            pid = derived_id(fid, "split", i)
            if pid in edges or pid in self._pieces:
                raise TopologyError(f"piece id {pid} is already in use")
            edges[pid] = NetworkEdge(curve, chain[i], chain[i + 1])
            origins[pid] = origin
            if prop:
                props[pid] = prop
            ids.append(pid)
        return ids

    def _validate(self, changed_edges: set[FeatureId], changed_nodes: set[FeatureId]) -> None:
        """Check the invariants (class docstring) wherever a changed edge or node is
        involved. ``TopologyError`` names the first violation in id order."""
        tol = self._tol
        check = set(changed_edges)
        for n in changed_nodes:
            check.update(self._incidence.get(n, ()))
        for e in sorted(check):
            edge = self._edges[e]
            for which, nid, k in (("start", edge.start, 0), ("end", edge.end, -1)):
                if nid not in self._nodes:
                    raise TopologyError(f"edge {e}: {which} node {nid} does not exist")
                if not np.array_equal(edge.curve.control_points[k], self._nodes[nid]):
                    raise TopologyError(f"edge {e}: curve does not {which} at node {nid}")
        for e in sorted(check):
            if not shapely.is_simple(self._line(e).geom):
                raise TopologyError(f"edge {e} intersects itself")

        for n in sorted(changed_nodes & set(self._nodes)):
            near = [m for m in self._nodes_within(self._nodes[n], tol) if m != n]
            if near:
                raise TopologyError(f"nodes {n} and {near[0]} are within tol of each other")

        if self._nodes and self._ids:
            pairs: set[tuple[FeatureId, FeatureId]] = set()
            nodes_to_check = sorted(changed_nodes & set(self._nodes))
            if nodes_to_check:
                pts = shapely.points([self._nodes[n] for n in nodes_to_check])
                qi, ti = self._edge_tree.query(pts, predicate="dwithin", distance=tol)
                pairs.update(
                    (nodes_to_check[int(q)], self._ids[int(t)]) for q, t in zip(qi, ti, strict=True)
                )
            edges_to_check = sorted(check)
            if edges_to_check:
                geoms = [self._line(e).geom for e in edges_to_check]
                qi, ti = self._node_tree.query(geoms, predicate="dwithin", distance=tol)
                pairs.update(
                    (self._node_ids[int(t)], edges_to_check[int(q)])
                    for q, t in zip(qi, ti, strict=True)
                )
            for n, e in sorted(pairs):
                edge = self._edges[e]
                if n not in (edge.start, edge.end):
                    raise TopologyError(f"node {n} lies within tol of edge {e}")

        if self._ids and check:
            edges_to_check = sorted(check)
            geoms = [self._line(e).geom for e in edges_to_check]
            qi, ti = self._edge_tree.query(geoms, predicate="intersects")
            crossing_pairs = {
                tuple(sorted((edges_to_check[int(q)], self._ids[int(t)])))
                for q, t in zip(qi, ti, strict=True)
                if edges_to_check[int(q)] != self._ids[int(t)]
            }
            for a, b in sorted(crossing_pairs):
                ea, eb = self._edges[a], self._edges[b]
                shared = [self._nodes[n] for n in {ea.start, ea.end} & {eb.start, eb.end}]
                hits = self._contacts(a, self._line(a).geom, self._line(b).geom, shared)
                if hits:
                    p = hits[0]
                    raise TopologyError(f"edges {a} and {b} cross at ({p[0]:.6g}, {p[1]:.6g})")


class RoadEffect(Effect):
    """Core effect: overlays a :class:`NetworkLayer` on the routing graph.

    ``routing`` returns ``graph.with_network(ctx.features[layer],
    access_spacing=..., label=self.name)`` (see :meth:`RoutingGraph.with_network`): two
    arcs per road segment, one for edges with the :data:`ONE_WAY` property, plus two-way
    access arcs labelled ``"roads.access"``. ``access_spacing`` defaults to
    ``ctx.mesh.median_edge_length``. Registered as the built-in effect ``"roads"``
    (zero-argument construction reads the feature layer ``"roads"``). It declares no
    ordering; effects that cut or cost its arcs (walls, rivers) declare
    ``after=("roads",)`` (or ``depends_on`` if they need the roads).
    """

    name = "roads"

    def __init__(self, layer: str = "roads", *, access_spacing: float | None = None) -> None:
        self.layer = layer
        self.feature_inputs = (layer,)
        self.access_spacing = access_spacing

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        """``KeyError`` if ``ctx.features`` has no layer ``self.layer``; ``TypeError`` if it
        is not a :class:`NetworkLayer`."""
        network = ctx.features[self.layer]
        if not isinstance(network, NetworkLayer):
            raise TypeError(
                f"feature layer {self.layer!r} is a {type(network).__name__}, not a NetworkLayer"
            )
        spacing = (
            ctx.mesh.median_edge_length if self.access_spacing is None else self.access_spacing
        )
        return graph.with_network(network, access_spacing=spacing, label=self.name)


# ----------------------------------------------------------------------------- curve helpers


def _xy(xy: ArrayLike, what: str) -> tuple[float, float]:
    arr = np.asarray(xy, dtype=np.float64).reshape(-1)
    if arr.shape != (2,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{what}: expected a finite (x, y) pair, got {xy!r}")
    return float(arr[0]), float(arr[1])


def _polygonise(curve: EdgeCurve, tol: float) -> _Line:
    if isinstance(curve, Polyline):
        pts = curve.polyline(tol)
        params = np.arange(len(pts), dtype=np.float64)
        params.setflags(write=False)
    else:
        pts, params = curve.polyline_with_params(tol)
    return _Line(pts, params, shapely.LineString(pts))


def _point(curve: EdgeCurve, u: float) -> NDArray[np.float64]:
    if isinstance(curve, Polyline):
        p = curve.points
        k = min(int(u), len(p) - 2)
        out: NDArray[np.float64] = p[k] + (u - k) * (p[k + 1] - p[k])
        return out
    at: NDArray[np.float64] = curve.evaluate([u])[0]
    return at


def _tangent(curve: EdgeCurve, u: float) -> NDArray[np.float64]:
    if isinstance(curve, Polyline):
        p = curve.points
        k = min(int(u), len(p) - 2)
        out: NDArray[np.float64] = p[k + 1] - p[k]
        return out
    der: NDArray[np.float64] = curve.derivative([u])[0]
    return der


def _project(line: _Line, p: NDArray[np.float64]) -> tuple[int, float]:
    """Segment index of ``line`` nearest to ``p`` (ties: first) and the position on it."""
    a, b = line.points[:-1], line.points[1:]
    d = b - a
    den = np.einsum("ij,ij->i", d, d)
    t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.where(den > 0, den, 1.0), 0.0, 1.0)
    dist = np.hypot(*(a + t[:, None] * d - p).T)
    j = int(np.argmin(dist))
    return j, float(t[j])


def _param_of(line: _Line, p: NDArray[np.float64]) -> float:
    """Curve parameter of the point of ``line`` nearest ``p`` (linear between vertices)."""
    j, t = _project(line, p)
    return float(line.params[j] + t * (line.params[j + 1] - line.params[j]))


def _nearest_param(curve: EdgeCurve, line: _Line, p: NDArray[np.float64]) -> float:
    """Parameter of the point of ``curve`` nearest ``p``: from the polyline, then refined by
    Gauss-Newton steps on the curve (accepted only while they get closer)."""
    n_seg = len(curve.control_points) - 1
    u = _param_of(line, p)
    best = float(np.hypot(*(_point(curve, u) - p)))
    for _ in range(_NEWTON_STEPS):
        d = _tangent(curve, u)
        h = float(d @ d)
        if h == 0.0 or best == 0.0:
            break
        u_new = min(max(u - float(d @ (_point(curve, u) - p)) / h, 0.0), float(n_seg))
        dist = float(np.hypot(*(_point(curve, u_new) - p)))
        if not dist < best:
            break
        u, best = u_new, dist
    return u


def _refine_crossing(
    a: EdgeCurve, u: float, b: EdgeCurve, v: float
) -> tuple[float, float, tuple[float, float]]:
    """Newton's method on ``a(u) = b(v)`` from the polyline estimate; returns the refined
    parameters and the crossing point (midway between ``a(u)`` and ``b(v)``)."""
    na, nb = len(a.control_points) - 1, len(b.control_points) - 1
    pa, pb = _point(a, u), _point(b, v)
    res = float(np.hypot(*(pa - pb)))
    for _ in range(_NEWTON_STEPS):
        if res == 0.0:
            break
        jac = np.column_stack([_tangent(a, u), -_tangent(b, v)])
        try:
            du, dv = np.linalg.solve(jac, pb - pa)
        except np.linalg.LinAlgError:
            break
        u_new = min(max(u + float(du), 0.0), float(na))
        v_new = min(max(v + float(dv), 0.0), float(nb))
        qa, qb = _point(a, u_new), _point(b, v_new)
        r = float(np.hypot(*(qa - qb)))
        if not r < res:
            break
        u, v, pa, pb, res = u_new, v_new, qa, qb, r
    mid = 0.5 * (pa + pb)
    return u, v, (float(mid[0]), float(mid[1]))


def _split_once(curve: EdgeCurve, u: float) -> tuple[EdgeCurve, EdgeCurve]:
    if isinstance(curve, Polyline):
        k = math.floor(u)
        if u == k:
            return curve.split(k)
        p = curve.points
        x = p[k] + (u - k) * (p[k + 1] - p[k])
        return Polyline(np.vstack([p[: k + 1], x])), Polyline(np.vstack([x, p[k + 1 :]]))
    return curve.split_at(u)


def _cut_curve(curve: EdgeCurve, cuts: list[tuple[float, tuple[float, float]]]) -> list[EdgeCurve]:
    """``curve`` cut at the increasing parameters of ``cuts``, each piece's ends moved onto
    the cut points. Cuts are made from the last to the first, so every parameter is mapped
    into the remaining left part (only the cut segment is rescaled)."""
    n_seg = len(curve.control_points) - 1
    pieces_rev: list[EdgeCurve] = []
    cur = curve
    last: tuple[int, float] | None = None
    for u, _ in reversed(cuts):
        k = min(math.floor(u), n_seg - 1)
        s = u - k
        if s < _SNAP_PARAM:
            s = 0.0
        elif s > 1.0 - _SNAP_PARAM:
            k, s = k + 1, 0.0
        if not 0 < k + s < n_seg:
            raise TopologyError("a cut falls on the end of an edge")
        if last is not None and last[0] == k and last[1] > 0 and s > 0:
            u_cur = k + s / last[1]
        else:
            u_cur = k + s
        left, right = _split_once(cur, u_cur)
        pieces_rev.append(right)
        cur = left
        last = (k, s)
    pieces = [cur, *reversed(pieces_rev)]
    for i, (_, xy) in enumerate(cuts):
        left_piece, right_piece = pieces[i], pieces[i + 1]
        pieces[i] = left_piece.moved(len(left_piece.control_points) - 1, xy)
        pieces[i + 1] = right_piece.moved(0, xy)
    return pieces
