"""Travel cost and shortest routes over the mesh, roads, rivers and anything effects add.

Model
-----
A **directed** graph with positive arc weights (cost units, e.g. hours or "days of
travel"; the scenario chooses the unit, see ``eranshahr.layers.names.MOVEMENT_COST``).
An arc ``(u, v)`` is travel from ``u`` to ``v``; the way back is a separate arc with its
own weight, so a cost can depend on the direction (down- or upstream on a river, a
one-way road, a toll paid one way).

Graph nodes ``0 .. n_mesh_nodes - 1`` are the mesh nodes, at the same indices and
coordinates; further nodes (road vertices, river points, canal ends, ...) are appended
after them. Every node carries a terrain cost per metre (``node_costs``): the cost
field's value for mesh nodes, and for appended nodes by default the value at their
nearest mesh node.

- A mesh edge ``{i, j}`` becomes the two arcs ``i -> j`` and ``j -> i``, both weighing
  ``length_ij * (c_i + c_j) / 2`` where ``c`` is the cost field (cost per metre, a
  ``MeshField`` with positive finite values; e.g. derived from slope and land/sea by the
  caller).
- Effects transform the graph: walls remove or penalise the arcs crossing them, roads
  and canals add nodes and arcs, rivers add directed boat arcs and crossing costs (see
  ``eranshahr.features.base.Effect.routing``).

Arc bookkeeping, so effects can find the arcs they care about:

- ``arc_mesh[k]`` is the index into ``mesh.edges`` of the mesh edge arc ``k`` runs
  along (in either direction), or ``-1`` for an arc that is not a mesh edge.
  :meth:`RoutingGraph.from_mesh` makes arcs ``2e`` (``i -> j`` with ``i < j``) and
  ``2e + 1`` (``j -> i``) the mesh edge ``e``; removing arcs keeps the mapping, so
  ``mesh.tag_edge_ids("river")`` finds river arcs at any time through
  :meth:`RoutingGraph.arcs_of_mesh_edges`.
- ``arc_label[k]`` indexes ``labels``: who added the arc (``"mesh"`` for terrain arcs,
  ``"roads"``/``"roads.access"`` for :meth:`RoutingGraph.with_network`, an effect's own
  label for anything it adds). :meth:`RoutingGraph.arcs_labelled` finds them, e.g. a wall
  gate that lets only roads through, or explaining a route.

Weights must be ``> 0`` and finite (zero-weight arcs are indistinguishable from missing
ones in ``scipy.sparse.csgraph``; impassable means *removed*). Parallel arcs are allowed;
routing uses the cheapest. Every transformation returns a new graph.

Accuracy and long arcs: a cheapest path along mesh edges alone is longer than the
straight line by up to about 15% (``2 / sqrt(3)`` on near-equilateral meshes), depending
on direction, so in flat terrain cheapest paths are drawn onto straight chains of edges
(the domain boundary, aligned rows of a graded mesh). ``from_mesh(cost, rings=k)`` with
``k >= 2`` adds **long arcs** labelled :data:`LONG_LABEL` (``"mesh.long"``) between
every pair of mesh nodes 2..k edges apart whose straight segment stays in the domain,
weighing the exact integral of the P1 cost field along the segment (the 1-ring weight
``length * (c_i + c_j) / 2`` is that same integral along an edge). On the Sasanian mesh
``k = 2`` brings the ratio cheapest-path / straight-line (uniform cost, pairs over
200 km) from median 1.052, p90 1.110, max 1.160 down to about 1.01 / 1.025 / 1.04, for
3 times the arcs. Long arcs are terrain arcs like the others: effects find them by
geometry (walls, river crossings), they have ``arc_mesh == -1`` and keep their label
(:meth:`RoutingGraph.arcs_labelled`); :meth:`RoutingGraph.to_csgraph` with
``long_arcs=False`` leaves them out (nearest-neighbour processes such as local
exchange). Compare routes with a margin, not exactly.

Sphere (G1, ``docs/global.md`` §2.7): on a sphere mesh lengths are great-circle lengths.
A sphere **patch** keeps its graph coordinates in its chart's plane (``Mesh.xy``; the
graph's :attr:`RoutingGraph.chart`), where geodesics are straight segments, so the
geometric queries (``arcs_crossing``, effects) are unchanged; every length (mesh edges,
long arcs, network segments, access arcs) is the great-circle length through the chart,
and nearest nodes are found on the sphere. Long arcs keep the domain test in the plane;
their weight integrates the P1 cost along the geodesic, piecewise linearly in arc length
between the points where it crosses mesh edges (values at the crossings interpolate along
the chord edges). A **closed** sphere mesh's graph has unit-vector coordinates ``(V, 3)``
(no chart): long arcs need no domain test; plane geometry (``arcs_crossing``,
``with_network``) is per chart and comes with the global features (G3).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from eranshahr.layers.base import Points, as_points
from eranshahr.mesh.fields import MeshField
from eranshahr.space.chart import GnomonicChart
from eranshahr.space.sphere import R_Q, central_angle

if TYPE_CHECKING:
    from eranshahr.features.network import NetworkLayer

__all__ = ["LONG_LABEL", "MESH_LABEL", "MIN_ACCESS_REL", "Route", "RoutingGraph", "densify"]

MESH_LABEL: Final = "mesh"
"""``labels[0]`` of every graph: the label of terrain (mesh) arcs."""
LONG_LABEL: Final = "mesh.long"
"""Label of the long terrain arcs of ``RoutingGraph.from_mesh(cost, rings=k)``, ``k >= 2``."""

MIN_ACCESS_REL: Final = 1e-9
"""Floor of an access arc's length (and of a zero-length network segment), relative to
the median mesh edge length, so no arc weighs zero."""

_COST_FACTOR: Final = "cost_factor"
"""``eranshahr.features.network.COST_FACTOR`` (not imported: the network module sits above
this one in the import layering)."""
_ONE_WAY: Final = "one_way"
"""``eranshahr.features.network.ONE_WAY`` (same reason)."""


def _readonly[T: np.generic](arr: NDArray[T]) -> NDArray[T]:
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, eq=False)
class Route:
    """A cheapest route: total ``cost``, the graph ``nodes`` visited, and their ``coords``
    (``(k, 2)`` metres). Unreachable: ``cost == inf`` and empty ``nodes``/``coords``."""

    cost: float
    nodes: NDArray[np.intp]
    coords: Points
    graph: RoutingGraph | None = None
    """The graph the route was found on (for lengths on the sphere)."""

    @property
    def reachable(self) -> bool:
        return bool(np.isfinite(self.cost))

    @property
    def length(self) -> float:
        """Polyline length of the route in metres (great-circle on a sphere graph)."""
        if len(self.coords) < 2:
            return 0.0
        if self.graph is not None and self.graph.is_sphere:
            return float(self.graph.segment_lengths(self.coords[:-1], self.coords[1:]).sum())
        return float(np.linalg.norm(np.diff(self.coords, axis=0), axis=1).sum())


@dataclass(frozen=True, eq=False, init=False)
class RoutingGraph:
    """Nodes (``coords``, ``(V, 2)``) with terrain costs (``node_costs``, ``(V,)`` per
    metre, positive and finite), directed ``arcs`` (``(A, 2)`` node indices ``(tail,
    head)``, ``tail != head``), their ``weights`` (``(A,)``, positive, finite), and per-arc
    bookkeeping ``arc_mesh`` (``(A,)``, mesh edge index or ``-1``) and ``arc_label``
    (``(A,)``, index into ``labels``; ``labels[0] == "mesh"``, labels unique). Arrays are
    stored read-only.

    Defaults: ``arc_mesh`` all ``-1``; ``arc_label`` all ``0`` with ``labels=("mesh",)``.

    Sphere: ``chart`` (a sphere patch's gnomonic chart) makes ``coords`` plane points of
    that chart and lengths great-circle lengths; ``coords`` of shape ``(V, 3)`` (unit
    vectors, ``radius`` metres) make a closed-sphere graph. See the module docstring.
    """

    coords: Points
    node_costs: NDArray[np.float64]
    n_mesh_nodes: int
    arcs: NDArray[np.intp]
    weights: NDArray[np.float64]
    arc_mesh: NDArray[np.intp]
    arc_label: NDArray[np.intp]
    labels: tuple[str, ...]
    chart: GnomonicChart | None
    radius: float

    def __init__(
        self,
        coords: ArrayLike,
        n_mesh_nodes: int,
        arcs: ArrayLike,
        weights: ArrayLike,
        *,
        node_costs: ArrayLike,
        arc_mesh: ArrayLike | None = None,
        arc_label: ArrayLike | None = None,
        labels: tuple[str, ...] = (MESH_LABEL,),
        chart: GnomonicChart | None = None,
        radius: float | None = None,
    ) -> None:
        object.__setattr__(self, "n_mesh_nodes", int(n_mesh_nodes))
        raw = np.asarray(coords, dtype=np.float64)
        if raw.ndim == 2 and raw.shape[1] == 3:
            if chart is not None:
                raise ValueError("a graph with unit-vector coordinates takes no chart")
            xy = raw.copy()
        else:
            xy = as_points(coords).copy()
        if chart is not None:
            radius = chart.radius
        object.__setattr__(self, "chart", chart)
        object.__setattr__(self, "radius", float(R_Q if radius is None else radius))
        c = np.array(node_costs, dtype=np.float64).reshape(-1)
        ij = np.array(arcs, dtype=np.intp).reshape(-1, 2)
        w = np.array(weights, dtype=np.float64).reshape(-1)
        am = np.full(len(ij), -1, np.intp) if arc_mesh is None else np.array(arc_mesh, np.intp)
        al = np.zeros(len(ij), np.intp) if arc_label is None else np.array(arc_label, np.intp)
        labels = tuple(labels)
        if not 0 <= self.n_mesh_nodes <= len(xy):
            raise ValueError(f"n_mesh_nodes={self.n_mesh_nodes} out of range")
        if c.shape != (len(xy),) or not np.all(np.isfinite(c) & (c > 0)):
            raise ValueError("node_costs must be one positive finite cost per node")
        if len(w) != len(ij):
            raise ValueError(f"{len(ij)} arcs but {len(w)} weights")
        if len(ij) and (ij.min() < 0 or ij.max() >= len(xy)):
            raise ValueError("arc node index out of range")
        if np.any(ij[:, 0] == ij[:, 1]):
            raise ValueError("self-loop arcs are not allowed")
        if not np.all(np.isfinite(w) & (w > 0)):
            raise ValueError("arc weights must be positive and finite")
        if am.shape != (len(ij),) or al.shape != (len(ij),):
            raise ValueError("arc_mesh and arc_label need one entry per arc")
        if np.any(am < -1):
            raise ValueError("arc_mesh entries must be mesh edge indices or -1")
        if not labels or labels[0] != MESH_LABEL or len(set(labels)) != len(labels):
            raise ValueError(f"labels must be unique and start with {MESH_LABEL!r}")
        if len(al) and (al.min() < 0 or al.max() >= len(labels)):
            raise ValueError("arc_label index out of range")
        object.__setattr__(self, "coords", _readonly(xy))
        object.__setattr__(self, "node_costs", _readonly(c))
        object.__setattr__(self, "arcs", _readonly(ij))
        object.__setattr__(self, "weights", _readonly(w))
        object.__setattr__(self, "arc_mesh", _readonly(am))
        object.__setattr__(self, "arc_label", _readonly(al))
        object.__setattr__(self, "labels", labels)

    @property
    def n_nodes(self) -> int:
        return len(self.coords)

    @property
    def is_sphere(self) -> bool:
        """Whether lengths are great-circle lengths (a sphere patch or a closed sphere)."""
        return self.chart is not None or self.coords.shape[1] == 3

    def to_unit(self, points: ArrayLike) -> NDArray[np.float64]:
        """Points in this graph's coordinates as unit vectors (sphere graphs only)."""
        arr = np.asarray(points, dtype=np.float64)
        if self.chart is not None:
            out: NDArray[np.float64] = self.chart.from_plane(arr)
            return out
        arr = arr.reshape(-1, 3)
        out = arr / np.linalg.norm(arr, axis=1)[:, None]
        return out

    @cached_property
    def _metric_coords(self) -> NDArray[np.float64]:
        """Coordinates whose Euclidean distances rank like true distances: ``coords`` on
        a plane graph, ``radius`` times the unit vectors on a sphere graph."""
        if not self.is_sphere:
            return self.coords
        out: NDArray[np.float64] = self.radius * self.to_unit(self.coords)
        return out

    def _metric_points(self, points: ArrayLike) -> NDArray[np.float64]:
        if not self.is_sphere:
            return as_points(points)
        if self.chart is not None:
            return self.radius * self.to_unit(as_points(points))
        return self.radius * self.to_unit(points)

    def segment_lengths(self, p0: ArrayLike, p1: ArrayLike) -> NDArray[np.float64]:
        """True lengths (metres) of the segments ``p0 -> p1`` given in this graph's
        coordinates: planar lengths, or great-circle lengths on a sphere graph (a
        segment in a gnomonic chart's plane is a geodesic)."""
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        if not self.is_sphere:
            d = b - a
            out: NDArray[np.float64] = np.hypot(d[..., 0], d[..., 1])
            return out
        a, b = np.broadcast_arrays(a, b)
        width = a.shape[-1]
        flat = self.radius * central_angle(
            self.to_unit(a.reshape(-1, width)), self.to_unit(b.reshape(-1, width))
        )
        out = flat.reshape(a.shape[:-1])
        return out

    @property
    def n_arcs(self) -> int:
        return len(self.arcs)

    # -- construction -------------------------------------------------------------------

    @classmethod
    def from_mesh(cls, cost: MeshField, *, rings: int = 1) -> RoutingGraph:
        """The graph of ``cost.mesh``'s edges, each as two opposite arcs weighing
        ``length * mean(cost at ends)``, plus, with ``rings >= 2``, the long arcs.

        Arc ``2e`` is ``mesh.edges[e]`` as stored (``i -> j``, ``i < j``) and arc
        ``2e + 1`` its reverse; both have ``arc_mesh == e`` and label ``"mesh"``.
        ``node_costs == cost.values``.

        Long arcs (``rings >= 2``): for every pair of mesh nodes ``i < k`` whose hop
        distance over the mesh edges is 2..``rings`` and whose straight segment lies in
        the mesh's domain (within ``mesh.locate_tol``; a chord across a concave stretch of
        the boundary or a hole is left out), the arcs ``i -> k`` then ``k -> i``
        (appended after the edge arcs, pairs sorted by ``(i, k)``), both weighing
        ``∫ c ds`` along the segment with ``c`` the P1 interpolant of the cost (exact:
        ``c`` is linear between the points where the segment crosses mesh edges), label
        :data:`LONG_LABEL`, ``arc_mesh == -1``. The terrain cost is isotropic, so both
        directions weigh the same.

        ``ValueError`` if any cost value is not positive and finite or ``rings < 1``.
        """
        if int(rings) != rings or rings < 1:
            raise ValueError(f"rings must be an integer >= 1, got {rings}")
        mesh = cost.mesh
        c = np.asarray(cost.values, dtype=np.float64)
        if not np.all(np.isfinite(c) & (c > 0)):
            raise ValueError("cost values must be positive and finite")
        edges = mesh.edges
        weights = mesh.edge_lengths * 0.5 * (c[edges[:, 0]] + c[edges[:, 1]])
        arcs = np.stack([edges, edges[:, ::-1]], axis=1).reshape(-1, 2)
        sphere: dict[str, Any] = (
            {"chart": mesh.chart, "radius": mesh.radius} if mesh.is_sphere else {}
        )
        graph = cls(
            mesh.sample_points,
            mesh.n_nodes,
            arcs,
            np.repeat(weights, 2),
            node_costs=c,
            arc_mesh=np.repeat(np.arange(len(edges), dtype=np.intp), 2),
            **sphere,
        )
        if rings == 1:
            return graph
        if mesh.is_sphere:
            pairs, long_w = _long_arcs_sphere(mesh, c, int(rings))
        else:
            pairs, long_w = _long_arcs(mesh, c, int(rings))
        return graph.with_edges(pairs, long_w, label=LONG_LABEL)

    # -- structural transformations --------------------------------------------------------

    def with_nodes(
        self, coords: ArrayLike, costs: ArrayLike | None = None
    ) -> tuple[RoutingGraph, NDArray[np.intp]]:
        """Append nodes (unconnected); returns the new graph and their indices.

        ``costs`` (per metre) default to the cost of each new node's nearest mesh node
        (``ValueError`` if the graph has no mesh nodes).
        """
        new = (
            np.asarray(coords, dtype=np.float64).reshape(-1, 3)
            if self.coords.shape[1] == 3
            else as_points(coords)
        )
        if costs is None:
            if self.n_mesh_nodes == 0:
                raise ValueError("no mesh nodes to take default node costs from")
            _, nearest = self._mesh_node_tree.query(self._metric_points(new))
            c = self.node_costs[np.asarray(nearest, dtype=np.intp)]
        else:
            c = np.broadcast_to(np.asarray(costs, dtype=np.float64), (len(new),))
        start = self.n_nodes
        graph = replace(
            self,
            coords=np.concatenate([self.coords, new]),
            node_costs=np.concatenate([self.node_costs, c]),
        )
        return graph, np.arange(start, start + len(new), dtype=np.intp)

    def with_arcs(self, arcs: ArrayLike, weights: ArrayLike, *, label: str) -> RoutingGraph:
        """Append directed arcs (``(k, 2)`` ``(tail, head)`` node indices) with their
        weights, labelled ``label`` (who added them, e.g. ``"rivers"``); they are not mesh
        edges (``arc_mesh == -1``)."""
        _check_label(label)
        a = np.asarray(arcs, dtype=np.intp).reshape(-1, 2)
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        labels = self.labels if label in self.labels else (*self.labels, label)
        code = labels.index(label)
        return replace(
            self,
            arcs=np.concatenate([self.arcs, a]),
            weights=np.concatenate([self.weights, w]),
            arc_mesh=np.concatenate([self.arc_mesh, np.full(len(a), -1, np.intp)]),
            arc_label=np.concatenate([self.arc_label, np.full(len(a), code, np.intp)]),
            labels=labels,
        )

    def with_edges(
        self,
        edges: ArrayLike,
        weights: ArrayLike,
        *,
        label: str,
        reverse_weights: ArrayLike | None = None,
    ) -> RoutingGraph:
        """Append two-way connections: edge ``(u, v)`` becomes the arcs ``u -> v``
        (weight ``weights[k]``) and ``v -> u`` (``reverse_weights[k]``, default the same
        weight), appended as consecutive pairs in edge order. See :meth:`with_arcs`."""
        e = np.asarray(edges, dtype=np.intp).reshape(-1, 2)
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        rw = w if reverse_weights is None else np.asarray(reverse_weights, np.float64).reshape(-1)
        if not len(w) == len(rw) == len(e):
            raise ValueError(f"{len(e)} edges but {len(w)} weights and {len(rw)} reverse weights")
        arcs = np.stack([e, e[:, ::-1]], axis=1).reshape(-1, 2)
        return self.with_arcs(arcs, np.column_stack([w, rw]).reshape(-1), label=label)

    def without_arcs(self, indices: ArrayLike) -> RoutingGraph:
        """Remove the arcs at ``indices`` (e.g. those crossing a wall). The remaining arcs
        keep their order, ``arc_mesh`` and ``arc_label``."""
        keep = np.ones(self.n_arcs, dtype=bool)
        keep[np.asarray(indices, dtype=np.intp)] = False
        return replace(
            self,
            arcs=self.arcs[keep],
            weights=self.weights[keep],
            arc_mesh=self.arc_mesh[keep],
            arc_label=self.arc_label[keep],
        )

    def with_weights(self, weights: ArrayLike) -> RoutingGraph:
        """The same arcs with new weights (e.g. penalised: ``g.weights * factor``)."""
        return replace(self, weights=np.asarray(weights, dtype=np.float64))

    # -- bookkeeping queries ----------------------------------------------------------------

    def arcs_of_mesh_edges(self, mesh_edges: ArrayLike) -> NDArray[np.intp]:
        """Sorted arc indices whose ``arc_mesh`` is in ``mesh_edges`` (indices into
        ``mesh.edges``, e.g. ``mesh.tag_edge_ids("river")``): both directions."""
        wanted = np.asarray(mesh_edges, dtype=np.intp).reshape(-1)
        out: NDArray[np.intp] = np.flatnonzero(
            (self.arc_mesh >= 0) & np.isin(self.arc_mesh, wanted)
        ).astype(np.intp)
        return out

    def arcs_labelled(self, label: str) -> NDArray[np.intp]:
        """Sorted indices of the arcs labelled ``label`` (empty if no such label)."""
        if label not in self.labels:
            return np.zeros(0, dtype=np.intp)
        out: NDArray[np.intp] = np.flatnonzero(self.arc_label == self.labels.index(label)).astype(
            np.intp
        )
        return out

    def label_of(self, arc: int) -> str:
        """The label of arc ``arc``."""
        return self.labels[int(self.arc_label[arc])]

    # -- geometry-aware transformations ----------------------------------------------------

    def arcs_crossing(self, polyline: ArrayLike, *, closed: bool = False) -> NDArray[np.intp]:
        """Sorted indices of arcs whose straight segment intersects ``polyline``
        (``(k, 2)``; a ring if ``closed``). Touching counts as crossing. Both arcs of a
        two-way connection are returned. Vectorised (shapely STRtree)."""
        pts = as_points(polyline)
        if len(pts) < 2:
            raise ValueError("a polyline needs at least 2 points")
        if closed:
            if len(pts) < 3:
                raise ValueError("a closed polyline needs at least 3 points")
            if not np.array_equal(pts[0], pts[-1]):
                pts = np.concatenate([pts, pts[:1]])
        if self.n_arcs == 0:
            return np.zeros(0, dtype=np.intp)
        line = shapely.LineString(pts)
        hits = self.arc_tree.query(line, predicate="intersects")
        out: NDArray[np.intp] = np.unique(np.asarray(hits, dtype=np.intp))
        return out

    @cached_property
    def arc_tree(self) -> Any:
        """shapely ``STRtree`` over the arcs' straight segments (item ``k`` is arc ``k``),
        built once per graph. ``ValueError`` on a closed-sphere graph (no plane)."""
        if self.coords.shape[1] != 2:
            raise ValueError("a closed-sphere graph has no plane: cut per chart (G3)")
        return shapely.STRtree(shapely.linestrings(self.coords[self.arcs]))

    def with_access(self, nodes: ArrayLike, *, label: str, extra: ArrayLike = 0.0) -> RoutingGraph:
        """Join each of ``nodes`` (graph node indices, usually appended ones) to its
        nearest mesh node ``m`` both ways: arcs ``node -> m`` then ``m -> node``, each
        weighing ``max(distance, MIN_ACCESS_REL * L) * node_costs[m] + extra``, labelled
        ``label``. ``L`` is the median length of the mesh edges (see
        :meth:`with_network`); ``extra`` (per node or scalar, ``>= 0``) is a surcharge for
        getting on or off (e.g. half a river crossing). ``ValueError`` if the graph has no
        mesh nodes or ``extra`` is negative or not finite."""
        idx = np.asarray(nodes, dtype=np.intp).reshape(-1)
        if self.n_mesh_nodes == 0:
            raise ValueError("the graph has no mesh nodes to give access to")
        surcharge = np.broadcast_to(np.asarray(extra, dtype=np.float64), idx.shape)
        if not np.all(np.isfinite(surcharge) & (surcharge >= 0)):
            raise ValueError("access surcharges must be finite and >= 0")
        if len(idx) == 0:
            return self.with_arcs(np.zeros((0, 2), np.intp), np.zeros(0), label=label)
        dist, nearest = self._mesh_node_tree.query(self._metric_coords[idx])
        nearest = np.asarray(nearest, dtype=np.intp)
        if self.is_sphere:
            dist = self.segment_lengths(self.coords[idx], self.coords[nearest])
        floor = MIN_ACCESS_REL * self._mesh_edge_scale()
        w = np.maximum(np.asarray(dist, dtype=np.float64), floor) * self.node_costs[nearest]
        return self.with_edges(np.column_stack([idx, nearest]), w + surcharge, label=label)

    def with_network(
        self,
        network: NetworkLayer,
        *,
        access_spacing: float | None = None,
        label: str = "roads",
        access: Literal["points", "nodes"] = "points",
    ) -> RoutingGraph:
        """Overlay a road network.

        Each network edge is polygonised at the network's own tolerance
        (``network.geometry(fid)``) and, if ``access_spacing`` is given, resampled so
        consecutive points are at most ``access_spacing`` metres apart (keeping the
        polyline's vertices, :func:`densify`). Every resulting point becomes a graph node
        (cost: its nearest mesh node's); network nodes become one shared graph node each.
        Consecutive points are joined by arcs labelled ``label`` weighing
        ``segment_length * cost_factor`` (``ValueError`` if an edge lacks a positive
        ``cost_factor``): both ways, appended as pairs (forward along the edge, then
        back), unless the edge's ``one_way`` property is non-zero, in which case only the
        arcs from the edge's ``start`` towards its ``end`` exist.

        ``access`` says where travellers get on and off. ``"points"`` (roads; needs
        ``access_spacing``): every new node is joined to its nearest mesh node.
        ``"nodes"`` (canals, railways: boarding only at landings or stations): only the
        network's nodes are. Access is two-way, by :meth:`with_access` with the label
        ``f"{label}.access"``.

        Details: network nodes are appended first (sorted by id, isolated nodes
        included), then each edge's interior points (edges in ``network.ids`` order, points
        along the edge), so node indices are deterministic. A zero-length road segment
        (repeated point) weighs as if it were ``MIN_ACCESS_REL * L`` long. ``ValueError``
        if ``access`` is unknown, ``access_spacing`` is missing (with ``access="points"``)
        or not positive and finite, ``label`` is invalid or the graph has no mesh nodes.
        """
        if access not in ("points", "nodes"):
            raise ValueError(f"access must be 'points' or 'nodes', got {access!r}")
        if access_spacing is None:
            if access == "points":
                raise ValueError("access_spacing is required with access='points'")
            spacing = np.inf
        else:
            spacing = float(access_spacing)
            if not (np.isfinite(spacing) and spacing > 0):
                raise ValueError(
                    f"access_spacing must be positive and finite, got {access_spacing}"
                )
        _check_label(label)
        if self.n_mesh_nodes == 0:
            raise ValueError("the graph has no mesh nodes to connect a network to")
        if self.coords.shape[1] != 2:
            raise ValueError("a closed-sphere graph takes networks per chart (G3)")
        floor = MIN_ACCESS_REL * self._mesh_edge_scale()

        node_ids = sorted(network.nodes)
        node_index = {nid: k for k, nid in enumerate(node_ids)}
        new_coords: list[NDArray[np.float64]] = [
            np.array([network.nodes[nid] for nid in node_ids], dtype=np.float64).reshape(-1, 2)
        ]
        n_new = len(node_ids)
        arc_parts: list[NDArray[np.intp]] = []
        weight_parts: list[NDArray[np.float64]] = []
        for fid in network.ids:
            props = network.properties(fid)
            factor = props.get(_COST_FACTOR)
            if factor is None or not factor > 0:
                raise ValueError(f"network edge {fid} needs a positive {_COST_FACTOR!r} property")
            edge = network.edges[fid]
            pts = np.asarray(shapely.get_coordinates(network.geometry(fid)), dtype=np.float64)
            if np.isfinite(spacing):
                pts = densify(pts, spacing)
            n_inner = len(pts) - 2
            local = np.empty(len(pts), dtype=np.intp)  # indices into the new nodes
            local[0] = node_index[edge.start]
            local[-1] = node_index[edge.end]
            local[1:-1] = np.arange(n_new, n_new + n_inner, dtype=np.intp)
            new_coords.append(pts[1:-1])
            n_new += n_inner
            w = np.maximum(self.segment_lengths(pts[:-1], pts[1:]), floor) * factor
            fwd = np.column_stack([local[:-1], local[1:]])
            if props.get(_ONE_WAY, 0.0) != 0.0:
                arc_parts.append(fwd)
                weight_parts.append(w)
            else:
                arc_parts.append(np.stack([fwd, fwd[:, ::-1]], axis=1).reshape(-1, 2))
                weight_parts.append(np.repeat(w, 2))

        coords = np.concatenate(new_coords)
        _, nearest = self._mesh_node_tree.query(self._metric_points(coords))
        graph, idx = self.with_nodes(coords, self.node_costs[np.asarray(nearest, dtype=np.intp)])
        if arc_parts:
            graph = graph.with_arcs(
                idx[np.concatenate(arc_parts)], np.concatenate(weight_parts), label=label
            )
        board = idx if access == "points" else idx[: len(node_ids)]
        return graph.with_access(board, label=f"{label}.access")

    def _mesh_edge_scale(self) -> float:
        """Median length of the mesh edges: from the arcs that are mesh edges, else from
        the arcs between mesh nodes, else 1 m."""
        for mask in (
            self.arc_mesh >= 0,
            (self.arcs < self.n_mesh_nodes).all(axis=1),
        ):
            if mask.any():
                ij = self.arcs[mask]
                if self.is_sphere:
                    lengths = self.segment_lengths(self.coords[ij[:, 0]], self.coords[ij[:, 1]])
                    return float(np.median(lengths))
                d = self.coords[ij[:, 1]] - self.coords[ij[:, 0]]
                return float(np.median(np.hypot(d[:, 0], d[:, 1])))
        return 1.0

    # -- queries --------------------------------------------------------------------------

    def to_csgraph(self, *, long_arcs: bool = True) -> scipy.sparse.csr_matrix:
        """``(V, V)`` CSR adjacency, row = tail, column = head, holding the *minimum*
        weight among parallel arcs (never their sum). Not symmetric in general.
        ``long_arcs=False`` leaves out the arcs labelled :data:`LONG_LABEL` (for
        nearest-neighbour processes). Cached."""
        return self._csgraph if long_arcs else self._short_csgraph

    @cached_property
    def _csgraph(self) -> scipy.sparse.csr_matrix:
        return self._adjacency(np.ones(self.n_arcs, dtype=bool))

    @cached_property
    def _short_csgraph(self) -> scipy.sparse.csr_matrix:
        if LONG_LABEL not in self.labels:
            return self._csgraph
        return self._adjacency(self.arc_label != self.labels.index(LONG_LABEL))

    def _adjacency(self, keep: NDArray[np.bool_]) -> scipy.sparse.csr_matrix:
        n = self.n_nodes
        rows, cols, w = self.arcs[keep, 0], self.arcs[keep, 1], self.weights[keep]
        order = np.lexsort((w, cols, rows))  # cheapest first within each (row, col)
        rows, cols, w = rows[order], cols[order], w[order]
        first = np.ones(len(rows), dtype=bool)
        first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
        mat = scipy.sparse.csr_matrix((w[first], (rows[first], cols[first])), shape=(n, n))
        mat.sort_indices()
        return mat

    @cached_property
    def _mesh_node_tree(self) -> cKDTree:
        if self.n_mesh_nodes == 0:
            raise ValueError("the graph has no mesh nodes")
        return cKDTree(self._metric_coords[: self.n_mesh_nodes])

    @cached_property
    def _node_tree(self) -> cKDTree:
        if self.n_nodes == 0:
            raise ValueError("the graph has no nodes")
        return cKDTree(self._metric_coords)

    def nearest_nodes(self, points: ArrayLike, *, mesh_only: bool = True) -> NDArray[np.intp]:
        """Nearest graph node to each point (among mesh nodes only, by default; on a
        sphere graph by great-circle distance). ``ValueError`` if there is no candidate
        node."""
        pts = self._metric_points(points)
        tree = self._mesh_node_tree if mesh_only else self._node_tree
        _, idx = tree.query(pts)
        out: NDArray[np.intp] = np.asarray(idx, dtype=np.intp).reshape(-1)
        return out

    def shortest_path(self, start: ArrayLike, end: ArrayLike) -> Route:
        """Cheapest route *from* the mesh node nearest to ``start`` *to* the one nearest to
        ``end`` (``(2,)`` metres each), along arcs in their direction. Dijkstra via
        ``scipy.sparse.csgraph``."""
        width = self.coords.shape[1]
        ends = np.vstack([np.asarray(p, dtype=np.float64).reshape(-1, width) for p in (start, end)])
        s, t = (int(k) for k in self.nearest_nodes(ends))
        dist, pred = scipy.sparse.csgraph.dijkstra(
            self.to_csgraph(), directed=True, indices=s, return_predecessors=True
        )
        cost = float(dist[t])
        if not np.isfinite(cost):
            width = self.coords.shape[1]
            return Route(float("inf"), np.zeros(0, dtype=np.intp), np.zeros((0, width)), self)
        path = [t]
        while path[-1] != s:
            path.append(int(pred[path[-1]]))
        nodes = _readonly(np.array(path[::-1], dtype=np.intp))
        return Route(cost, nodes, _readonly(self.coords[nodes].copy()), self)

    def costs(self, sources: ArrayLike, targets: ArrayLike) -> NDArray[np.float64]:
        """``(S, T)`` matrix of cheapest costs from the mesh node nearest to each source
        point to the one nearest to each target point (directed: ``costs(a, b)`` is the
        transpose of ``costs(b, a)`` only on a symmetric graph); ``inf`` where
        unreachable."""
        src = self.nearest_nodes(sources)
        dst = self.nearest_nodes(targets)
        if len(src) == 0 or len(dst) == 0:
            return np.zeros((len(src), len(dst)))
        unique, inverse = np.unique(src, return_inverse=True)
        dist = scipy.sparse.csgraph.dijkstra(self.to_csgraph(), directed=True, indices=unique)
        dist = np.asarray(dist, dtype=np.float64).reshape(len(unique), self.n_nodes)
        out: NDArray[np.float64] = dist[np.asarray(inverse).reshape(-1)][:, dst]
        return out


def _long_arcs(
    mesh: Any, c: NDArray[np.float64], rings: int
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """The long arcs of :meth:`RoutingGraph.from_mesh`: node pairs ``(i, k)``, ``i < k``,
    sorted, and their weights."""
    n = mesh.n_nodes
    edges = np.asarray(mesh.edges, dtype=np.intp)
    one = scipy.sparse.csr_matrix(
        (
            np.ones(2 * len(edges)),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(n, n),
    )
    near = (one + scipy.sparse.identity(n, format="csr")).astype(bool).astype(np.int64)
    reach = near
    for _ in range(rings - 1):
        reach = (reach @ near).astype(bool).astype(np.int64)
    far = (reach - near).tocoo()  # near is a subset of reach
    i, k = far.row[far.data > 0], far.col[far.data > 0]
    keep = i < k
    pairs = np.column_stack([i[keep], k[keep]]).astype(np.intp)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    if not len(pairs):
        return pairs, np.zeros(0)
    p0, p1 = mesh.nodes[pairs[:, 0]], mesh.nodes[pairs[:, 1]]
    segments = shapely.linestrings(np.stack([p0, p1], axis=1))
    # in the domain (a chord may leave it across a concave boundary or a hole)
    loops = mesh.boundary_loops
    rings_xy = [mesh.nodes[lp] for lp in loops]
    area = [
        0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
        for r in rings_xy
    ]
    outer = [r for r, a in zip(rings_xy, area, strict=True) if a > 0]
    holes = [r for r, a in zip(rings_xy, area, strict=True) if a <= 0]
    domain = shapely.buffer(shapely.Polygon(outer[0], holes), mesh.locate_tol)
    shapely.prepare(domain)
    inside = shapely.covers(domain, segments)
    pairs, p0, p1, segments = pairs[inside], p0[inside], p1[inside], segments[inside]
    # exact integral of the P1 cost: breakpoints where the segment crosses mesh edges
    q0, q1 = mesh.nodes[edges[:, 0]], mesh.nodes[edges[:, 1]]
    tree = shapely.STRtree(shapely.linestrings(np.stack([q0, q1], axis=1)))
    si, ei = tree.query(segments, predicate="intersects")
    si, ei = np.asarray(si, dtype=np.intp), np.asarray(ei, dtype=np.intp)
    r = p1[si] - p0[si]
    sv = q1[ei] - q0[ei]
    qp = q0[ei] - p0[si]
    den = r[:, 0] * sv[:, 1] - r[:, 1] * sv[:, 0]
    scale = np.hypot(*r.T) * np.hypot(*sv.T)
    ok = np.abs(den) > 1e-12 * scale  # parallel (collinear) edges: their ends are crossings too
    si, ei, r, sv, qp, den = si[ok], ei[ok], r[ok], sv[ok], qp[ok], den[ok]
    t = np.clip((qp[:, 0] * sv[:, 1] - qp[:, 1] * sv[:, 0]) / den, 0.0, 1.0)
    u = np.clip((qp[:, 0] * r[:, 1] - qp[:, 1] * r[:, 0]) / den, 0.0, 1.0)
    val = (1.0 - u) * c[edges[ei, 0]] + u * c[edges[ei, 1]]
    m = len(pairs)
    seg = np.concatenate([np.arange(m), np.arange(m), si])
    tt = np.concatenate([np.zeros(m), np.ones(m), t])
    vv = np.concatenate([c[pairs[:, 0]], c[pairs[:, 1]], val])
    order = np.lexsort((tt, seg))
    seg, tt, vv = seg[order], tt[order], vv[order]
    same = seg[1:] == seg[:-1]
    piece = np.where(same, np.diff(tt) * 0.5 * (vv[1:] + vv[:-1]), 0.0)
    mean = np.zeros(m)
    np.add.at(mean, seg[:-1], piece)
    length = np.hypot(*(p1 - p0).T)
    return pairs, length * mean


def _ring_pairs(mesh: Any, rings: int) -> NDArray[np.intp]:
    """Node pairs ``(i, k)``, ``i < k``, sorted, 2..``rings`` edges apart."""
    n = mesh.n_nodes
    edges = np.asarray(mesh.edges, dtype=np.intp)
    one = scipy.sparse.csr_matrix(
        (
            np.ones(2 * len(edges)),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(n, n),
    )
    near = (one + scipy.sparse.identity(n, format="csr")).astype(bool).astype(np.int64)
    reach = near
    for _ in range(rings - 1):
        reach = (reach @ near).astype(bool).astype(np.int64)
    far = (reach - near).tocoo()
    i, k = far.row[far.data > 0], far.col[far.data > 0]
    keep = i < k
    pairs = np.column_stack([i[keep], k[keep]]).astype(np.intp)
    out: NDArray[np.intp] = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    return out


def _chord_fraction(
    a: NDArray[np.float64], b: NDArray[np.float64], d: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Where the ray along ``d`` meets the chord ``a -> b`` (``a``, ``b``, ``d`` coplanar
    with the origin): the fraction ``u`` with ``a + u (b - a) ∥ d``."""
    da = np.linalg.norm(np.cross(a, d), axis=1)
    db = np.linalg.norm(np.cross(b, d), axis=1)
    out: NDArray[np.float64] = np.clip(da / np.maximum(da + db, 1e-300), 0.0, 1.0)
    return out


def _integrate_arcs(
    m: int,
    pairs: NDArray[np.intp],
    c: NDArray[np.float64],
    u0: NDArray[np.float64],
    u1: NDArray[np.float64],
    seg_of: NDArray[np.intp],
    crossing: NDArray[np.float64],
    values: NDArray[np.float64],
    radius: float,
) -> NDArray[np.float64]:
    """``∫ c ds`` along each geodesic ``u0[k] -> u1[k]`` (unit vectors), piecewise linear
    in arc length between its crossings ``crossing`` (unit vectors) of segment ``seg_of``
    with values ``values``."""
    s_end = central_angle(u0, u1)
    s_cross = central_angle(u0[seg_of], crossing)
    seg = np.concatenate([np.arange(m), np.arange(m), seg_of])
    ss = np.concatenate([np.zeros(m), s_end, np.minimum(s_cross, s_end[seg_of])])
    vv = np.concatenate([c[pairs[:, 0]], c[pairs[:, 1]], values])
    order = np.lexsort((ss, seg))
    seg, ss, vv = seg[order], ss[order], vv[order]
    same = seg[1:] == seg[:-1]
    piece = np.where(same, np.diff(ss) * 0.5 * (vv[1:] + vv[:-1]), 0.0)
    total = np.zeros(m)
    np.add.at(total, seg[:-1], piece)
    out: NDArray[np.float64] = radius * total
    return out


def _long_arcs_sphere(
    mesh: Any, c: NDArray[np.float64], rings: int
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """:func:`_long_arcs` on a sphere mesh (module docstring): a patch tests the domain
    and finds the crossings in its chart's plane; a closed sphere needs no domain test and
    finds the crossings with the great-circle planes."""
    pairs = _ring_pairs(mesh, rings)
    if not len(pairs):
        return pairs, np.zeros(0)
    edges = np.asarray(mesh.edges, dtype=np.intp)
    nodes = mesh.nodes
    if mesh.chart is not None:
        xy = mesh.xy
        p0, p1 = xy[pairs[:, 0]], xy[pairs[:, 1]]
        segments = shapely.linestrings(np.stack([p0, p1], axis=1))
        loops = mesh.boundary_loops
        rings_xy = [xy[lp] for lp in loops]
        area = [
            0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
            for r in rings_xy
        ]
        outer = [r for r, a in zip(rings_xy, area, strict=True) if a > 0]
        holes = [r for r, a in zip(rings_xy, area, strict=True) if a <= 0]
        domain = shapely.buffer(shapely.Polygon(outer[0], holes), mesh.locate_tol)
        shapely.prepare(domain)
        inside = shapely.covers(domain, segments)
        pairs, p0, p1, segments = pairs[inside], p0[inside], p1[inside], segments[inside]
        q0, q1 = xy[edges[:, 0]], xy[edges[:, 1]]
        tree = shapely.STRtree(shapely.linestrings(np.stack([q0, q1], axis=1)))
        si, ei = tree.query(segments, predicate="intersects")
        si, ei = np.asarray(si, dtype=np.intp), np.asarray(ei, dtype=np.intp)
        r = p1[si] - p0[si]
        sv = q1[ei] - q0[ei]
        qp = q0[ei] - p0[si]
        den = r[:, 0] * sv[:, 1] - r[:, 1] * sv[:, 0]
        scale = np.hypot(*r.T) * np.hypot(*sv.T)
        ok = np.abs(den) > 1e-12 * scale
        si, ei, r, qp, den = si[ok], ei[ok], r[ok], qp[ok], den[ok]
        t = np.clip((qp[:, 0] * sv[ok][:, 1] - qp[:, 1] * sv[ok][:, 0]) / den, 0.0, 1.0)
        crossing = mesh.chart.from_plane(p0[si] + t[:, None] * r)
    else:
        u0, u1 = nodes[pairs[:, 0]], nodes[pairs[:, 1]]
        normal = np.cross(u0, u1)
        mid = u0 + u1
        mid = mid / np.linalg.norm(mid, axis=1)[:, None]
        half = 0.5 * central_angle(u0, u1)
        emid = nodes[edges[:, 0]] + nodes[edges[:, 1]]
        emid = emid / np.linalg.norm(emid, axis=1)[:, None]
        ehalf = float(0.5 * central_angle(nodes[edges[:, 0]], nodes[edges[:, 1]]).max())
        reach = 2.0 * np.sin(0.5 * (half + ehalf)) + 1e-12
        tree = cKDTree(emid)
        cand = tree.query_ball_point(mid, reach)
        lengths = np.fromiter((len(x) for x in cand), dtype=np.intp, count=len(pairs))
        si = np.repeat(np.arange(len(pairs), dtype=np.intp), lengths)
        ei = np.fromiter((e for x in cand for e in x), dtype=np.intp, count=int(lengths.sum()))
        a, b = nodes[edges[ei, 0]], nodes[edges[ei, 1]]
        na = np.einsum("ki,ki->k", normal[si], a)
        nb = np.einsum("ki,ki->k", normal[si], b)
        opposite = (na * nb <= 0) & (na != nb)
        si, ei, a, b, na, nb = (
            si[opposite],
            ei[opposite],
            a[opposite],
            b[opposite],
            na[opposite],
            nb[opposite],
        )
        uc = na / (na - nb)
        point = a + uc[:, None] * (b - a)
        point = point / np.linalg.norm(point, axis=1)[:, None]
        # on the arc between u0 and u1 (not on the far side of the great circle)
        on_arc = (np.einsum("ki,ki->k", np.cross(u0[si], point), normal[si]) >= 0) & (
            np.einsum("ki,ki->k", np.cross(point, u1[si]), normal[si]) >= 0
        )
        si, ei, crossing = si[on_arc], ei[on_arc], point[on_arc]
    a, b = nodes[edges[ei, 0]], nodes[edges[ei, 1]]
    uc = _chord_fraction(a, b, crossing)
    val = (1.0 - uc) * c[edges[ei, 0]] + uc * c[edges[ei, 1]]
    weights = _integrate_arcs(
        len(pairs),
        pairs,
        c,
        nodes[pairs[:, 0]],
        nodes[pairs[:, 1]],
        si,
        crossing,
        val,
        mesh.radius,
    )
    return pairs, weights


def _check_label(label: str) -> None:
    if not label or label != label.strip():
        raise ValueError(f"invalid arc label {label!r}")


def densify(points: ArrayLike, spacing: float) -> NDArray[np.float64]:
    """``points`` (``(k, 2)``, an open polyline) with evenly spaced points inserted in every
    segment longer than ``spacing`` metres, so consecutive points are at most ``spacing``
    apart. Every input vertex is kept exactly. ``ValueError`` if ``spacing`` is not
    positive and finite."""
    if not (np.isfinite(spacing) and spacing > 0):
        raise ValueError(f"spacing must be positive and finite, got {spacing}")
    pts = as_points(points)
    if len(pts) < 2:
        return np.array(pts, dtype=np.float64)
    d = np.diff(pts, axis=0)
    n_sub = np.maximum(np.ceil(np.hypot(d[:, 0], d[:, 1]) / spacing), 1).astype(np.intp)
    seg = np.repeat(np.arange(len(d), dtype=np.intp), n_sub)
    starts = np.concatenate([[0], np.cumsum(n_sub)[:-1]])
    frac = (np.arange(len(seg)) - np.repeat(starts, n_sub)) / np.repeat(n_sub, n_sub)
    out: NDArray[np.float64] = np.concatenate([pts[seg] + frac[:, None] * d[seg], pts[-1:]])
    return out  # frac == 0 reproduces each vertex exactly
