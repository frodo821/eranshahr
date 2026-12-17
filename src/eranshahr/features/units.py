"""Administrative units from settlements by travel cost (P6, ``docs/p6-borders.md`` §10).

A region-neutral generator of the units layer: every mesh node goes to the seed
(settlement) it is cheapest to reach from over the routing graph's mesh-edge arcs (a
cost-distance Voronoi diagram, multi-source Dijkstra). River crossings and rough terrain
make arcs dear, so unit boundaries settle on large rivers and ridges by themselves.
Nodes marked as ``water`` (sea, large lakes) are not reached from land: each connected
body of water nodes is a unit of its own (property ``water = 1``). Land nodes no seed can
reach (islands) go to the nearest seed in a straight line.

Geometry: the units are unions of the nodes' median-dual cells (each triangle split by
the segments from its edge midpoints to its centroid), which tile the mesh exactly. A
boundary between two units is a chain of dual segments; the domain boundary follows the
mesh boundary (``Polyline`` edges ``snapped="boundary"``, exactly the mesh boundary nodes
plus the edge midpoints where the unit changes). Interior chains become, with
``simplify`` (metres), Douglas-Peucker-thinned centripetal Catmull-Rom edges; where one of
those would cross another edge or itself at ``tol`` it falls back to the thinned
polyline, then to the exact chain (which cannot cross). Without ``simplify`` every chain is
exact.

A unit whose nodes form several separate pieces (an island assigned to the nearest seed)
becomes several faces: the piece holding the seed (or the lowest point) keeps the id,
the others get ``<key>.1``, ``<key>.2``, ... Everything is deterministic: ids, vertex and
edge numbers follow the seeds' order and the mesh's node, edge and triangle indices.

:func:`thin_seeds` picks settlements at least ``min_spacing`` apart, in priority order.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from eranshahr.features.ids import FeatureId, feature_id, key_of, namespace_of, parse_id
from eranshahr.features.partition import BOUNDARY, Face, PartitionEdge, PartitionLayer
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.features.topology import TopologyError, crossings, is_simple
from eranshahr.layers.base import as_points
from eranshahr.mesh.spec import Mesh
from eranshahr.space.routing import RoutingGraph

__all__ = ["thin_seeds", "unit_labels", "units_from_seeds"]

_OUT = -1


def thin_seeds(
    points: ArrayLike, min_spacing: float, *, priority: ArrayLike | None = None
) -> NDArray[np.intp]:
    """Indices of ``points`` kept greedily in ``priority`` order (higher first; ties and
    the default: input order) so that no two kept points are closer than
    ``min_spacing`` (m). Returned in the order kept."""
    pts = as_points(points)
    if not min_spacing > 0:
        raise ValueError(f"min_spacing must be positive, got {min_spacing}")
    order = (
        np.arange(len(pts))
        if priority is None
        else np.lexsort((np.arange(len(pts)), -np.asarray(priority, dtype=np.float64)))
    )
    kept: list[int] = []
    for i in order.tolist():
        if kept:
            d = np.hypot(*(pts[kept] - pts[i]).T)
            if float(d.min()) < min_spacing:
                continue
        kept.append(i)
    return np.array(kept, dtype=np.intp)


def _mesh_adjacency(graph: RoutingGraph, keep: NDArray[np.bool_]) -> scipy.sparse.csr_matrix:
    """Mesh-edge arcs between kept mesh nodes, the cheapest of parallel arcs."""
    n = graph.n_mesh_nodes
    arcs = np.asarray(graph.arcs)
    sel = (np.asarray(graph.arc_mesh) >= 0) & (arcs < n).all(axis=1)
    a, w = arcs[sel], np.asarray(graph.weights)[sel]
    ok = keep[a[:, 0]] & keep[a[:, 1]]
    a, w = a[ok], w[ok]
    key = a[:, 0].astype(np.int64) * n + a[:, 1]
    order = np.lexsort((w, key))
    key, a, w = key[order], a[order], w[order]
    first = np.ones(len(key), dtype=bool)
    first[1:] = key[1:] != key[:-1]
    return scipy.sparse.csr_matrix((w[first], (a[first, 0], a[first, 1])), shape=(n, n))


def unit_labels(
    mesh: Mesh,
    graph: RoutingGraph,
    seed_nodes: NDArray[np.intp],
    water: NDArray[np.bool_],
) -> tuple[NDArray[np.intp], int]:
    """Unit index per node: land by cost from the seeds (index of the seed in
    ``seed_nodes``; land no seed reaches: the seed nearest in a straight line), then one
    per water body (``len(seed_nodes) + k``, bodies by their lowest node). Returns the
    labels and the number of water units. Any mesh (``features.node_units`` uses it on the
    global sphere)."""
    n = mesh.n_nodes
    land = ~water
    adj = _mesh_adjacency(graph, land)
    _, _, sources = scipy.sparse.csgraph.dijkstra(
        adj, directed=True, indices=seed_nodes, min_only=True, return_predecessors=True
    )
    seed_of = {int(s): k for k, s in enumerate(seed_nodes)}
    lab = np.full(n, _OUT, dtype=np.intp)
    reached = land & (sources >= 0)
    lab[reached] = [seed_of[int(s)] for s in sources[reached]]
    lost = np.flatnonzero(land & (lab == _OUT))
    if len(lost):
        _, k = cKDTree(mesh.positions[seed_nodes]).query(mesh.positions[lost])
        lab[lost] = np.asarray(k, dtype=np.intp)
    n_water = 0
    if water.any():
        e = np.asarray(mesh.edges)
        both = water[e[:, 0]] & water[e[:, 1]]
        wadj = scipy.sparse.csr_matrix(
            (np.ones(int(both.sum())), (e[both, 0], e[both, 1])), shape=(n, n)
        )
        _, comp = scipy.sparse.csgraph.connected_components(wadj, directed=False)
        bodies: dict[int, int] = {}
        for i in np.flatnonzero(water).tolist():  # ascending node: bodies by lowest node
            c = int(comp[i])
            if c not in bodies:
                bodies[c] = len(seed_nodes) + len(bodies)
            lab[i] = bodies[c]
        n_water = len(bodies)
    return lab, n_water


def units_from_seeds(
    mesh: Mesh,
    graph: RoutingGraph,
    seeds: ArrayLike,
    *,
    tol: float,
    ids: Sequence[FeatureId] | None = None,
    simplify: float | None = None,
    water: ArrayLike | None = None,
    namespace: str = "unit",
) -> PartitionLayer:
    """The units layer of ``mesh`` (see the module docstring).

    ``graph``: a routing graph of ``mesh`` (its mesh-edge arcs are used, the cheapest of
    parallel arcs; long arcs and road nodes are not, so a unit is connected through mesh
    edges). ``seeds``: ``(k, 2)`` settlement points; each goes to its nearest mesh node
    (two seeds on one node, or a seed on water, are a ``ValueError``). ``ids``: the units'
    ids, one per seed (default ``<namespace>:<k>``); water bodies are
    ``<namespace>:water<k>``. ``tol``: the layer's tolerance. ``simplify``: Douglas-Peucker
    tolerance (m) for Catmull-Rom boundaries, or ``None`` for exact dual polylines.
    ``water``: ``(N,)`` booleans (e.g. land fraction < 0.5)."""
    pts = as_points(seeds)
    if len(pts) == 0:
        raise ValueError("need at least one seed")
    if graph.n_mesh_nodes != mesh.n_nodes:
        raise ValueError("the routing graph is not of this mesh")
    wet = (
        np.zeros(mesh.n_nodes, dtype=bool)
        if water is None
        else np.asarray(water, dtype=bool).reshape(-1)
    )
    if wet.shape != (mesh.n_nodes,):
        raise ValueError(f"water must have one value per node ({mesh.n_nodes})")
    seed_nodes = np.asarray(graph.nearest_nodes(pts, mesh_only=True), dtype=np.intp)
    if len(np.unique(seed_nodes)) != len(seed_nodes):
        dup = sorted({int(s) for s in seed_nodes if (seed_nodes == s).sum() > 1})
        raise ValueError(f"several seeds share mesh nodes {dup[:5]}: thin them first")
    if wet[seed_nodes].any():
        raise ValueError(f"seeds {np.flatnonzero(wet[seed_nodes]).tolist()[:5]} lie on water")
    unit_ids = (
        [feature_id(namespace, str(k)) for k in range(len(pts))]
        if ids is None
        else [parse_id(i) for i in ids]
    )
    if len(unit_ids) != len(pts) or len(set(unit_ids)) != len(unit_ids):
        raise ValueError("need one distinct id per seed")
    lab, n_water = unit_labels(mesh, graph, seed_nodes, wet)
    names = unit_ids + [feature_id(namespace, f"water{k}") for k in range(n_water)]
    return _build(mesh, lab, names, seed_nodes, n_water, tol=tol, simplify=simplify)


# ----------------------------------------------------------------------------- geometry


def _build(
    mesh: Mesh,
    lab: NDArray[np.intp],
    names: list[FeatureId],
    seed_nodes: NDArray[np.intp],
    n_water: int,
    *,
    tol: float,
    simplify: float | None,
) -> PartitionLayer:
    nodes = mesh.xy
    edges = np.asarray(mesh.edges)
    tris = np.asarray(mesh.triangles)
    n_e, n_t = len(edges), len(tris)
    coords = np.concatenate(
        [0.5 * (nodes[edges[:, 0]] + nodes[edges[:, 1]]), nodes[tris].mean(axis=1), nodes]
    )
    # dual segments between nodes of different units: (a, b, left label, right label)
    et = np.asarray(mesh.edge_triangles)
    li, lj = lab[edges[:, 0]], lab[edges[:, 1]]
    seg_a: list[NDArray[np.intp]] = []
    seg_b: list[NDArray[np.intp]] = []
    seg_l: list[NDArray[np.intp]] = []
    seg_r: list[NDArray[np.intp]] = []
    diff = li != lj
    for side, (left, right) in ((0, (li, lj)), (1, (lj, li))):
        sel = diff & (et[:, side] >= 0)
        seg_a.append(np.flatnonzero(sel).astype(np.intp))
        seg_b.append((n_e + et[sel, side]).astype(np.intp))
        seg_l.append(left[sel])
        seg_r.append(right[sel])
    # domain boundary (loops keep the domain on their left)
    edge_index = {(int(i), int(j)): k for k, (i, j) in enumerate(edges.tolist())}
    ba: list[int] = []
    bb: list[int] = []
    bl: list[int] = []
    for loop in mesh.boundary_loops:
        loop_l = loop.tolist()
        for a, b in zip(loop_l, loop_l[1:] + loop_l[:1], strict=True):
            pa, pb = n_e + n_t + a, n_e + n_t + b
            if lab[a] == lab[b]:
                ba.append(pa)
                bb.append(pb)
                bl.append(int(lab[a]))
            else:
                m = edge_index[(min(a, b), max(a, b))]
                ba += [pa, m]
                bb += [m, pb]
                bl += [int(lab[a]), int(lab[b])]
    seg_a.append(np.array(ba, dtype=np.intp))
    seg_b.append(np.array(bb, dtype=np.intp))
    seg_l.append(np.array(bl, dtype=np.intp))
    seg_r.append(np.full(len(ba), _OUT, dtype=np.intp))
    sa, sb = np.concatenate(seg_a), np.concatenate(seg_b)
    sl, sr = np.concatenate(seg_l), np.concatenate(seg_r)

    chains = _chains(sa, sb, sl, sr)
    vertex_points = sorted({c[0][0] for c in chains} | {c[0][-1] for c in chains})
    vid = {p: k for k, p in enumerate(vertex_points)}
    chains.sort(key=lambda c: (c[0][0], c[0][1], c[0][-1]))
    vertices = {vid[p]: coords[p] for p in vertex_points}
    ends = {k + 1: (vid[c[0][0]], vid[c[0][-1]]) for k, c in enumerate(chains)}
    exact = {k + 1: coords[np.array(c[0])] for k, c in enumerate(chains)}
    boundary = {k + 1 for k, c in enumerate(chains) if c[2] == _OUT}
    faces = _faces(chains, coords, lab, names, seed_nodes, n_water, ends)
    props = {f: {"water": 1.0} for f, w in faces[1].items() if w}
    level = {e: (0 if simplify is not None else 2) for e in exact if e not in boundary}
    for _ in range(3):
        curves = {e: _curve(exact[e], level.get(e, 2), simplify) for e in exact}
        bad = _bad_edges(curves, ends, boundary, tol)
        if not bad:
            break
        for e in bad:
            level[e] = 2 if level[e] >= 1 else 1
    edge_map = {
        e: PartitionEdge(
            curves[e], ends[e][0], ends[e][1], snapped=BOUNDARY if e in boundary else None
        )
        for e in exact
    }
    try:
        return PartitionLayer(vertices, edge_map, faces[0], tol=tol, properties=props)
    except TopologyError:
        exact_edges = {
            e: PartitionEdge(
                Polyline(exact[e]), *ends[e], snapped=BOUNDARY if e in boundary else None
            )
            for e in exact
        }
        return PartitionLayer(vertices, exact_edges, faces[0], tol=tol, properties=props)


def _chains(
    sa: NDArray[np.intp], sb: NDArray[np.intp], sl: NDArray[np.intp], sr: NDArray[np.intp]
) -> list[tuple[list[int], int, int]]:
    """Maximal chains of segments through points of degree 2: ``(points, left, right)``
    labels of the traversal direction; a chain on the domain boundary has the domain on
    its left (``right == -1``)."""
    incident: dict[int, list[int]] = {}
    for s, (a, b) in enumerate(zip(sa.tolist(), sb.tolist(), strict=True)):
        incident.setdefault(a, []).append(s)
        incident.setdefault(b, []).append(s)
    is_vertex = {p for p, segs in incident.items() if len(segs) != 2}
    used = np.zeros(len(sa), dtype=bool)
    out: list[tuple[list[int], int, int]] = []

    def walk(start: int, s: int) -> None:
        pts = [start]
        a0 = int(sa[s])
        left, right = (int(sl[s]), int(sr[s])) if a0 == start else (int(sr[s]), int(sl[s]))
        cur, seg = start, s
        while True:
            used[seg] = True
            a, b = int(sa[seg]), int(sb[seg])
            nxt = b if a == cur else a
            pts.append(nxt)
            if nxt in is_vertex:
                break
            others = [x for x in incident[nxt] if not used[x]]
            if not others:  # closed loop back to start
                break
            cur, seg = nxt, others[0]
        if left == _OUT:  # boundary chain walked against the domain: turn it round
            pts.reverse()
            left, right = right, left
        out.append((pts, left, right))

    for p in sorted(is_vertex):
        for s in sorted(incident[p]):
            if not used[s]:
                walk(p, s)
    for s in range(len(sa)):
        if not used[s]:
            start = min(int(sa[s]), int(sb[s]))
            is_vertex.add(start)
            walk(start, min(x for x in incident[start] if not used[x]))
    return out


def _signed_area(ring: NDArray[np.float64]) -> float:
    d = ring - ring[0]
    return 0.5 * float(
        np.dot(d[:, 0], np.roll(d[:, 1], -1)) - np.dot(np.roll(d[:, 0], -1), d[:, 1])
    )


def _faces(
    chains: list[tuple[list[int], int, int]],
    coords: NDArray[np.float64],
    lab: NDArray[np.intp],
    names: list[FeatureId],
    seed_nodes: NDArray[np.intp],
    n_water: int,
    ends: dict[int, tuple[int, int]],
) -> tuple[dict[FeatureId, Face], dict[FeatureId, bool]]:
    """Faces from the chains: per unit, its rings traced through the chains with the unit
    on their left; several outer rings make several faces."""
    out: dict[int, dict[int, list[int]]] = {}
    for k, (_, left, right) in enumerate(chains):
        e = k + 1
        out.setdefault(left, {}).setdefault(ends[e][0], []).append(e)
        if right != _OUT:
            out.setdefault(right, {}).setdefault(ends[e][1], []).append(-e)

    def head(e: int) -> int:
        return ends[abs(e)][1] if e > 0 else ends[abs(e)][0]

    def ring_xy(ring: list[int]) -> NDArray[np.float64]:
        parts = []
        for e in ring:
            p = coords[np.array(chains[abs(e) - 1][0])]
            parts.append((p if e > 0 else p[::-1])[:-1])
        return np.concatenate(parts)

    n_seeds = len(seed_nodes)
    faces: dict[FeatureId, Face] = {}
    wet: dict[FeatureId, bool] = {}
    for label in sorted(out):
        starts = out[label]
        for v in starts:
            if len(starts[v]) != 1:
                raise TopologyError(f"unit {names[label]} touches itself at a vertex")
        todo = sorted((e for es in starts.values() for e in es), key=lambda e: (abs(e), e))
        seen: set[int] = set()
        rings: list[list[int]] = []
        for e0 in todo:
            if e0 in seen:
                continue
            ring, e = [], e0
            while e not in seen:
                seen.add(e)
                ring.append(e)
                e = starts[head(e)][0]
            rings.append(ring)
        outer = [r for r in rings if _signed_area(ring_xy(r)) > 0]
        holes = [r for r in rings if r not in outer]
        polys = [shapely.Polygon(ring_xy(r)) for r in outer]
        anchor = (
            shapely.Point(coords[len(coords) - len(lab) + int(seed_nodes[label])])
            if label < n_seeds
            else None
        )
        order = sorted(
            range(len(outer)),
            key=lambda i: (
                0 if anchor is not None and polys[i].covers(anchor) else 1,
                min(min(chains[abs(e) - 1][0]) for e in outer[i]),
            ),
        )
        assigned: dict[int, list[list[int]]] = {i: [] for i in range(len(outer))}
        for h in holes:
            probe = shapely.Point(ring_xy(h)[0])
            inside = [i for i in range(len(outer)) if polys[i].covers(probe)]
            # the innermost outer ring holding the hole
            best = min(inside, key=lambda i: polys[i].area) if inside else order[0]
            assigned[best].append(h)
        base = names[label]
        for rank, i in enumerate(order):
            fid = base if rank == 0 else feature_id(namespace_of(base), f"{key_of(base)}.{rank}")
            hs = sorted(assigned[i], key=lambda r: min((abs(e), e) for e in r))
            faces[fid] = Face((tuple(outer[i]), *(tuple(h) for h in hs)))
            wet[fid] = label >= n_seeds
    return faces, wet


def _curve(points: NDArray[np.float64], level: int, simplify: float | None) -> Any:
    """Level 0: Catmull-Rom through the thinned points; 1: the thinned polyline; 2: the
    exact chain."""
    if level >= 2 or simplify is None:
        return Polyline(points)
    loop = bool(np.array_equal(points[0], points[-1]))
    thin = shapely.get_coordinates(shapely.simplify(shapely.linestrings(points), simplify))
    if len(thin) < (4 if loop else 2):
        thin = points
    thin = np.array(thin, dtype=np.float64)
    thin[0], thin[-1] = points[0], points[-1]
    keep = np.ones(len(thin), dtype=bool)
    keep[1:] = np.any(thin[1:] != thin[:-1], axis=1)
    thin = thin[keep]
    if len(thin) < (4 if loop else 2):
        return Polyline(points)
    return CatmullRom(thin) if level == 0 else Polyline(thin)


def _bad_edges(
    curves: dict[int, Any],
    ends: dict[int, tuple[int, int]],
    boundary: set[int],
    tol: float,
) -> set[int]:
    """Interior edges whose polyline at ``tol`` is not simple or crosses another edge."""
    lines = {e: np.asarray(c.polyline(tol)) for e, c in curves.items()}
    bad: set[int] = set()
    for e, pts in lines.items():
        if e in boundary:
            continue
        loop = ends[e][0] == ends[e][1]
        try:
            if not is_simple(pts[:-1] if loop else pts, closed=loop):
                bad.add(e)
        except ValueError:
            bad.add(e)
    for a, b, _ in crossings(lines, endpoints=ends):
        for e in (a, b):
            if e not in boundary:
                bad.add(e)
    return bad
