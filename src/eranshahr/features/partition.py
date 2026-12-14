"""PartitionLayer: a planar subdivision of the domain into faces (polities, provinces).

Owner: impl-partition.

Model
-----
A planar graph whose edges are curves:

- **vertices**: ``int`` id (``>= 0``) -> ``(x, y)`` metres. Shared by every edge ending there.
- **edges**: ``int`` id (``>= 1``) -> :class:`PartitionEdge` (an open curve from vertex
  ``start`` to vertex ``end``; its first/last control points equal those vertices'
  coordinates exactly). A loop edge (``start == end``) is allowed (an island's coast).
- **faces**: ``FeatureId`` -> :class:`Face`: rings of *signed* edge ids, ``+e`` traversing
  edge ``e`` from start to end and ``-e`` backwards. Ring 0 is the outer ring
  (counter-clockwise), the others are holes (clockwise).

Faces cover the domain exactly, with no gaps and no overlaps. Unclaimed land or sea is
simply a face (give it its own ID). A face is one polygon (with holes): a polity with
exclaves or islands is several faces that share a label (label tables are outside the
core) or a property. The domain boundary is fixed: edges on it are
:class:`~eranshahr.features.spline.Polyline` copies of the mesh boundary (see
:meth:`PartitionLayer.from_mesh`), so the sum of per-face integrals equals the whole-mesh
integral.

Invariants (checked by the constructor and after every edit; ``TopologyError``
otherwise; an edit never mutates, it returns a new layer):

1. every edge is used exactly once by exactly one face if it lies on the domain boundary,
   otherwise exactly once in each direction by two *different* faces; an edge lies on
   the domain boundary exactly when ``snapped == "boundary"`` (so a gap between faces is
   caught: its edges are used once without being boundary edges);
2. rings are closed chains (each edge ends where the next begins);
3. at ``tol`` every edge polyline is simple (a loop edge, ``start == end``, as a ring:
   ``topology.is_simple(..., closed=True)`` without its repeated end point) and no two
   edges intersect except at a shared end vertex; each face's polygon is valid with ring 0
   counter-clockwise and holes clockwise, and no two faces' interiors intersect;
4. ids: vertices ``>= 0``, edges ``>= 1``; new vertices/edges take ``max(existing) + 1``;
   every vertex ends some edge and no two vertices share coordinates.

Errors: invalid input values (bad coordinates, an index that is not an interior control
point, a path end off the face) are ``ValueError``; unknown face, edge or vertex ids are
``KeyError``; anything that would break an invariant (including an edit that would make
two consecutive control points coincide, or editing a snapped edge) is ``TopologyError``.
Edits re-validate incrementally: only edges and faces that changed are re-checked.

Geometry: an edge is polygonised once (``curve.polyline(tol)``) and that same polyline is
used, reversed when needed, by both adjacent faces, so neighbouring face polygons share
vertices exactly and tile the domain without slivers. All queries (geometry, area,
locate, integrate) use the layer's ``tol``: the invariants are validated there only.

New face ids are deterministic: splitting ``f`` along ``path`` yields
``derived_id(f, "split", 0, salt=geometry_salt(path))`` (the part left of the cutting
path, walking from its first to its last point) and ``... "split", 1 ...``: the salt keeps
two different splits of the same face (e.g. split, merged back, split again) apart.
Cutting ``f`` along several paths at once (:meth:`PartitionLayer.cut_face`, e.g. an annulus
around a hole) yields ``derived_id(f, "cut", 0 | 1, salt=...)`` likewise. Merging ``a``
and ``b`` yields ``derived_id((a, b), "merge")``; callers may pass explicit ids instead.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import Any, ClassVar, Final

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.features.base import PARTITION, Properties, freeze_properties
from eranshahr.features.cut import cut_matrix
from eranshahr.features.ids import FeatureId, derived_id, geometry_salt, parse_id
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.features.topology import (
    TopologyError,
    _candidate_pairs,
    _line_crossings,
    is_simple,
)
from eranshahr.layers.base import Points, as_points
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import BOUNDARY_TAG, Mesh
from eranshahr.space.chart import CubeAtlas

__all__ = ["Face", "PartitionEdge", "PartitionLayer", "home_chart", "rehomed"]

BOUNDARY: Final = BOUNDARY_TAG
"""``PartitionEdge.snapped`` of domain boundary edges."""

type EdgeCurve = CatmullRom | Polyline


@dataclass(frozen=True, eq=False)
class PartitionEdge:
    """An edge from vertex ``start`` to vertex ``end`` following ``curve`` (open).

    ``snapped`` names the mesh tag the edge was snapped to (then ``curve`` is a
    ``Polyline`` along mesh edges and its control points cannot be moved), or ``None``.
    Domain boundary edges carry ``snapped == "boundary"``.

    ``chart``: the edge's *home chart* key (``docs/global.md`` §2.5: the chart whose plane
    the curve is interpolated in, :func:`home_chart`), or ``None`` for the layer's plane
    (every planar run, and a sphere patch, whose features all live in its one chart).
    Edits that keep the edge keep its home; :func:`rehomed` moves an edge whose control
    points left it.
    """

    curve: EdgeCurve
    start: int
    end: int
    snapped: str | None = None
    chart: str | None = None

    def __post_init__(self) -> None:
        if self.curve.closed:
            raise ValueError("a partition edge's curve must be open")


def home_chart(atlas: CubeAtlas, points: ArrayLike) -> str:
    """The home chart key of an edge through ``points`` (its control points as global
    unit vectors): :meth:`~eranshahr.space.chart.CubeAtlas.chart_for` of them, fixed when
    the edge is made (``docs/global.md`` §2.5). The edge's curve is then stored and
    interpolated in that chart's plane (so its straight pieces are geodesics)."""
    return atlas.chart_for(points).key


def rehomed(edge: PartitionEdge, atlas: CubeAtlas) -> tuple[PartitionEdge, dict[str, str] | None]:
    """``edge`` (its curve in its home chart's plane) with that home kept while the chart
    still covers the control points, else moved to :func:`home_chart` of them, its curve
    re-expressed in the new plane (control points and Catmull-Rom phantoms mapped through
    the sphere). The second value is ``None`` when unchanged, else the ``{"from", "to"}``
    keys to record in ``Change.detail``. Edges without a home chart (``chart is None``:
    the layer's plane) are returned unchanged."""
    if edge.chart is None:
        return edge, None
    old = atlas.chart(edge.chart)
    curve = edge.curve
    u = old.from_plane(curve.control_points)
    if np.all(old.covers(u)):
        return edge, None
    new = atlas.chart(home_chart(atlas, u))
    if new.key == edge.chart:
        return edge, None

    def move(xy: ArrayLike) -> Points:
        return new.to_plane(old.from_plane(xy))

    moved_curve: EdgeCurve
    if isinstance(curve, CatmullRom):
        sp = None if curve.start_phantom is None else move(curve.start_phantom)[0]
        ep = None if curve.end_phantom is None else move(curve.end_phantom)[0]
        moved_curve = CatmullRom(
            move(curve.control_points), False, curve.alpha, start_phantom=sp, end_phantom=ep
        )
    else:
        moved_curve = Polyline(move(curve.control_points))
    moved = PartitionEdge(moved_curve, edge.start, edge.end, edge.snapped, new.key)
    return moved, {"from": edge.chart, "to": new.key}


@dataclass(frozen=True, slots=True)
class Face:
    """Rings of signed edge ids: ``rings[0]`` outer (CCW), ``rings[1:]`` holes (CW)."""

    rings: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not self.rings or any(not ring for ring in self.rings):
            raise ValueError("a face needs at least one non-empty ring")
        if any(e == 0 for ring in self.rings for e in ring):
            raise ValueError("signed edge ids must be non-zero")

    @property
    def edge_ids(self) -> frozenset[int]:
        """Unsigned ids of every edge on the face's boundary."""
        return frozenset(abs(e) for ring in self.rings for e in ring)


class PartitionLayer:
    """An immutable planar partition. See the module docstring for the model and
    invariants. ``tol`` (metres) is the polygonisation tolerance used for validation and
    as the default for geometry queries."""

    kind: Final = PARTITION
    CACHE_ON_SELF: ClassVar[bool] = True
    """``systems.common.cached`` keeps this layer's entries on the layer (P6: unit shares
    refer back to their layer, and superseded units layers must be freed)."""

    _tol: float
    _vertices: dict[int, tuple[float, float]]
    _edges: dict[int, PartitionEdge]
    _faces: dict[FeatureId, Face]
    _props: dict[FeatureId, Properties]
    _ids: tuple[FeatureId, ...]
    _geom: dict[int, _EdgeGeometry]
    _polygons: dict[FeatureId, Any]
    _edge_faces: dict[int, tuple[FeatureId | None, FeatureId | None]]
    _cache: dict[str, Any]
    _cut_cache: tuple[Mesh, Any] | None

    def __init__(
        self,
        vertices: Mapping[int, ArrayLike],
        edges: Mapping[int, PartitionEdge],
        faces: Mapping[FeatureId, Face],
        *,
        tol: float,
        properties: Mapping[FeatureId, Properties] | None = None,
    ) -> None:
        self._setup(vertices, edges, faces, tol, properties, base=None)

    # -- construction -----------------------------------------------------------------

    @classmethod
    def from_mesh(cls, mesh: Mesh, face_id: FeatureId, *, tol: float) -> PartitionLayer:
        """One face covering the whole mesh. Each boundary loop of the mesh becomes one
        loop edge (a ``Polyline`` through the loop's nodes, ``snapped="boundary"``) whose
        vertex is the loop's lowest-indexed node. Loops are classified by orientation
        (``Mesh.boundary_loops`` keeps the domain on the left): the one counter-clockwise
        loop is ring 0, the clockwise loops are holes (a valid ``Mesh`` is connected and
        has exactly one outer loop).

        Loop ``i`` of ``Mesh.boundary_loops`` (ordered by lowest node index) becomes
        vertex ``i`` and edge ``i + 1``.
        """
        vertices: dict[int, NDArray[np.float64]] = {}
        edges: dict[int, PartitionEdge] = {}
        outer: list[int] = []
        holes: list[int] = []
        for i, loop in enumerate(mesh.boundary_loops):
            k = int(np.argmin(loop))
            nodes = np.roll(loop, -k)
            pts = mesh.xy[np.concatenate([nodes, nodes[:1]])]
            vertices[i] = pts[0]
            edges[i + 1] = PartitionEdge(Polyline(pts), i, i, snapped=BOUNDARY)
            (outer if _signed_area(pts[:-1]) > 0 else holes).append(i + 1)
        if len(outer) != 1:
            raise ValueError(f"the mesh has {len(outer)} counter-clockwise boundary loops")
        rings = ((outer[0],), *((h,) for h in holes))
        return cls(vertices, edges, {face_id: Face(rings)}, tol=tol)

    @classmethod
    def from_ring(cls, ring: ArrayLike, face_id: FeatureId, *, tol: float) -> PartitionLayer:
        """One face covering the polygon ``ring`` (``(k, 2)``, any orientation): a
        boundary-locked ``Polyline`` loop edge, for use without a mesh.

        A repeated closing point is dropped; the ring is oriented counter-clockwise
        keeping its first point, which becomes vertex ``0``; the loop is edge ``1``."""
        arr = np.array(ring, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"ring must have shape (k, 2), got {arr.shape}")
        if len(arr) > 1 and np.array_equal(arr[0], arr[-1]):
            arr = arr[:-1]
        if len(arr) < 3:
            raise ValueError("a ring needs at least 3 vertices")
        if _signed_area(arr) < 0:
            arr = np.concatenate([arr[:1], arr[:0:-1]])
        pts = np.concatenate([arr, arr[:1]])
        edge = PartitionEdge(Polyline(pts), 0, 0, snapped=BOUNDARY)
        return cls({0: pts[0]}, {1: edge}, {face_id: Face(((1,),))}, tol=tol)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_cached_store", None)  # run-time caches are not pickled
        return state

    @classmethod
    def _derive(
        cls,
        base: PartitionLayer,
        draft: _Draft,
    ) -> PartitionLayer:
        """A new layer from an edited copy of ``base``'s data, validated incrementally:
        edges (by identity) and faces (by rings) unchanged from ``base`` keep their
        polylines and polygons and are not re-checked against each other."""
        obj = cls.__new__(cls)
        obj._setup(draft.vertices, draft.edges, draft.faces, base._tol, draft.props, base=base)
        return obj

    def _setup(
        self,
        vertices: Mapping[int, ArrayLike],
        edges: Mapping[int, PartitionEdge],
        faces: Mapping[FeatureId, Face],
        tol: float,
        properties: Mapping[FeatureId, Properties] | None,
        *,
        base: PartitionLayer | None,
    ) -> None:
        tol = float(tol)
        if not (np.isfinite(tol) and tol > 0):
            raise ValueError(f"tol must be positive and finite, got {tol}")
        self._tol = tol
        self._cache = {}
        self._cut_cache = None

        # ids and references (invariant 4, dangling references)
        verts: dict[int, tuple[float, float]] = {}
        for vid in sorted(vertices):
            if not _is_int(vid) or vid < 0:
                raise TopologyError(f"vertex ids must be ints >= 0, got {vid!r}")
            verts[vid] = _xy_tuple(vertices[vid], f"vertex {vid}")
        coords = np.array(list(verts.values()), dtype=np.float64).reshape(-1, 2)
        if len(np.unique(coords, axis=0)) != len(coords):
            raise TopologyError("two vertices share the same coordinates")
        edge_map: dict[int, PartitionEdge] = {}
        for eid in sorted(edges):
            edge = edges[eid]
            if not _is_int(eid) or eid < 1:
                raise TopologyError(f"edge ids must be ints >= 1, got {eid!r}")
            if not isinstance(edge, PartitionEdge):
                raise TypeError(f"edge {eid} is not a PartitionEdge")
            if not isinstance(edge.curve, CatmullRom | Polyline):
                raise TypeError(f"edge {eid}: curve must be a CatmullRom or Polyline")
            for which, vid, cp in (("start", edge.start, 0), ("end", edge.end, -1)):
                if vid not in verts:
                    raise TopologyError(f"edge {eid}: {which} vertex {vid!r} does not exist")
                if tuple(edge.curve.control_points[cp].tolist()) != verts[vid]:
                    raise TopologyError(
                        f"edge {eid}: its {which} control point is not exactly at vertex {vid}"
                    )
            edge_map[eid] = edge
        used_vertices = {v for e in edge_map.values() for v in (e.start, e.end)}
        unused = sorted(set(verts) - used_vertices)
        if unused:
            raise TopologyError(f"vertices {unused} are not the end of any edge")
        face_map: dict[FeatureId, Face] = {}
        for fid in sorted(faces):
            face = faces[fid]
            parse_id(fid)
            if not isinstance(face, Face):
                raise TypeError(f"face {fid} is not a Face")
            for e in (e for ring in face.rings for e in ring):
                if abs(e) not in edge_map:
                    raise TopologyError(f"face {fid} refers to missing edge {abs(e)}")
            face_map[fid] = face
        props: dict[FeatureId, Properties] = {}
        for fid, p in sorted((properties or {}).items()):
            if fid not in face_map:
                raise ValueError(f"properties given for unknown face {fid!r}")
            props[fid] = freeze_properties(p)
        self._vertices, self._edges, self._faces, self._props = verts, edge_map, face_map, props
        self._ids = tuple(face_map)

        # invariant 1: edge use
        uses: dict[int, list[tuple[FeatureId, int]]] = {}
        for fid, face in face_map.items():
            for e in (e for ring in face.rings for e in ring):
                uses.setdefault(abs(e), []).append((fid, e))
        edge_faces: dict[int, tuple[FeatureId | None, FeatureId | None]] = {}
        for eid, edge in edge_map.items():
            u = uses.get(eid, [])
            if not u:
                raise TopologyError(f"edge {eid} is not used by any face")
            if len(u) == 1:
                if edge.snapped != BOUNDARY:
                    raise TopologyError(
                        f"edge {eid} has face {u[0][0]} on one side only, but is not a domain "
                        f"boundary edge (snapped={BOUNDARY!r}): a gap in the partition"
                    )
            elif len(u) == 2:
                (fa, sa), (fb, sb) = u
                if fa == fb:
                    raise TopologyError(f"edge {eid} is used twice by face {fa}")
                if sa == sb:
                    raise TopologyError(f"edge {eid} is used in the same direction by {fa}, {fb}")
                if edge.snapped == BOUNDARY:
                    raise TopologyError(f"domain boundary edge {eid} has faces on both sides")
            else:
                raise TopologyError(f"edge {eid} is used {len(u)} times")
            left = next((f for f, s in u if s > 0), None)
            right = next((f for f, s in u if s < 0), None)
            edge_faces[eid] = (left, right)
        self._edge_faces = edge_faces

        # invariant 2: rings are closed chains
        for fid, face in face_map.items():
            for r, ring in enumerate(face.rings):
                for i, e in enumerate(ring):
                    nxt = ring[(i + 1) % len(ring)]
                    if _to(edge_map, e) != _from(edge_map, nxt):
                        raise TopologyError(
                            f"face {fid} ring {r}: edge {e:+d} does not end where {nxt:+d} begins"
                        )

        # invariant 3: polylines simple and non-crossing (only changed edges re-checked)
        geom: dict[int, _EdgeGeometry] = {}
        changed: list[int] = []
        for eid, edge in edge_map.items():
            old = base._geom.get(eid) if base is not None else None
            if old is not None and old.edge is edge:
                geom[eid] = old
                continue
            try:
                pts = edge.curve.polyline(tol)
            except ValueError as exc:
                raise ValueError(f"edge {eid}: {exc}") from None
            pts.setflags(write=False)
            geom[eid] = _EdgeGeometry(edge, pts, shapely.linestrings(pts))
            changed.append(eid)
        self._geom = geom
        for eid in changed:
            pts = geom[eid].points
            loop = edge_map[eid].start == edge_map[eid].end
            try:
                simple = is_simple(pts[:-1] if loop else pts, closed=loop)
            except ValueError as exc:
                raise TopologyError(f"edge {eid} is degenerate at tol={tol:g}: {exc}") from None
            if not simple:
                raise TopologyError(f"edge {eid} intersects itself at tol={tol:g}")
        self._check_crossings(changed if base is not None else None)

        # invariant 3: face polygons valid and oriented; faces do not overlap
        polygons: dict[FeatureId, Any] = {}
        changed_faces: list[FeatureId] = []
        changed_set = set(changed)
        for fid, face in face_map.items():
            if (
                base is not None
                and base._faces.get(fid) == face
                and not (face.edge_ids & changed_set)
            ):
                polygons[fid] = base._polygons[fid]
                continue
            polygons[fid] = self._build_polygon(fid, face)
            changed_faces.append(fid)
        self._polygons = polygons
        self._check_overlaps(changed_faces if base is not None else None)

    def _build_polygon(self, fid: FeatureId, face: Face) -> Any:
        rings = [self._ring_coords(ring) for ring in face.rings]
        for r, ring in enumerate(rings):
            area = _signed_area(ring)
            if r == 0 and not area > 0:
                raise TopologyError(f"face {fid}: the outer ring is not counter-clockwise")
            if r > 0 and not area < 0:
                raise TopologyError(f"face {fid}: hole ring {r} is not clockwise")
        poly = shapely.Polygon(rings[0], rings[1:])
        if not poly.is_valid:
            raise TopologyError(
                f"face {fid} is not a valid polygon: {shapely.is_valid_reason(poly)}"
            )
        return poly

    def _ring_coords(self, ring: tuple[int, ...]) -> NDArray[np.float64]:
        pieces = []
        for e in ring:
            pts = self._geom[abs(e)].points
            pieces.append((pts if e > 0 else pts[::-1])[:-1])
        out = np.concatenate(pieces)
        if len(out) < 3:
            raise TopologyError(f"ring {ring} has fewer than 3 vertices")
        return out

    def _check_crossings(self, changed: list[int] | None) -> None:
        keys = list(self._edges)
        lines = np.array([self._geom[k].line for k in keys], dtype=object)
        if changed is None:
            pairs = _candidate_pairs(keys, lines)
        else:
            if not changed:
                return
            tree = shapely.STRtree(lines)
            query = np.array([self._geom[k].line for k in changed], dtype=object)
            qi, ti = tree.query(query, predicate="intersects")
            found = set()
            for i, j in zip(qi.tolist(), ti.tolist(), strict=True):
                a, b = changed[i], keys[j]
                if a != b:
                    found.add((min(a, b), max(a, b)))
            pairs = sorted(found)
        endpoints = {k: (e.start, e.end) for k, e in self._edges.items()}
        polys = {k: g.points for k, g in self._geom.items()}
        lmap = {k: g.line for k, g in self._geom.items()}
        hits = _line_crossings(polys, lmap, pairs, endpoints)
        if hits:
            a, b, p = hits[0]
            raise TopologyError(
                f"edges {a} and {b} intersect at ({p[0]:.17g}, {p[1]:.17g}) at tol={self._tol:g}"
            )

    def _check_overlaps(self, changed: list[FeatureId] | None) -> None:
        ids = self._ids
        if len(ids) < 2 or (changed is not None and not changed):
            return
        polys = np.array([self._polygons[f] for f in ids], dtype=object)
        tree = shapely.STRtree(polys)
        query_ids = list(ids) if changed is None else changed
        query = np.array([self._polygons[f] for f in query_ids], dtype=object)
        qi, ti = tree.query(query, predicate="intersects")
        index = {f: i for i, f in enumerate(ids)}
        pairs = sorted(
            {
                (min(index[query_ids[i]], j), max(index[query_ids[i]], j))
                for i, j in zip(qi.tolist(), ti.tolist(), strict=True)
                if index[query_ids[i]] != j
            }
        )
        if not pairs:
            return
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        bad = shapely.relate_pattern(polys[a], polys[b], "T********")
        if np.any(bad):
            k = int(np.flatnonzero(bad)[0])
            raise TopologyError(f"faces {ids[a[k]]} and {ids[b[k]]} overlap")

    # -- FeatureLayer protocol --------------------------------------------------------

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        """Face ids, sorted."""
        return self._ids

    def geometry(self, fid: FeatureId) -> Any:
        """The face as a shapely ``Polygon`` (edges polygonised at ``self.tol``)."""
        self._face(fid)
        return self._polygons[fid]

    def properties(self, fid: FeatureId) -> Properties:
        self._face(fid)
        return self._props.get(fid, _EMPTY_PROPERTIES)

    # -- read access ---------------------------------------------------------------------

    @property
    def tol(self) -> float:
        return self._tol

    @property
    def vertices(self) -> Mapping[int, tuple[float, float]]:
        return MappingProxyType(self._vertices)

    @property
    def edges(self) -> Mapping[int, PartitionEdge]:
        return MappingProxyType(self._edges)

    @property
    def faces(self) -> Mapping[FeatureId, Face]:
        return MappingProxyType(self._faces)

    def edge_polyline(self, edge_id: int) -> Points:
        """The edge's polyline at ``self.tol`` (read-only ``(k, 2)``, start to end): the
        one used by both adjacent faces and by every check."""
        self._edge(edge_id)
        return self._geom[edge_id].points

    def edge_faces(self, edge_id: int) -> tuple[FeatureId | None, FeatureId | None]:
        """``(left, right)`` faces of the edge walking from ``start`` to ``end``; ``None``
        outside the domain."""
        self._edge(edge_id)
        return self._edge_faces[edge_id]

    def boundary_edges(self) -> tuple[int, ...]:
        """Edges on the domain boundary, sorted."""
        return tuple(e for e, (left, right) in self._edge_faces.items() if None in (left, right))

    def adjacency(self) -> Mapping[FeatureId, frozenset[FeatureId]]:
        """Faces sharing at least one edge (touching at a vertex only does not count)."""
        cached: Mapping[FeatureId, frozenset[FeatureId]] | None = self._cache.get("adjacency")
        if cached is None:
            nbrs: dict[FeatureId, set[FeatureId]] = {f: set() for f in self._ids}
            for left, right in self._edge_faces.values():
                if left is not None and right is not None:
                    nbrs[left].add(right)
                    nbrs[right].add(left)
            cached = MappingProxyType({f: frozenset(n) for f, n in nbrs.items()})
            self._cache["adjacency"] = cached
        return cached

    def shared_edges(self, a: FeatureId, b: FeatureId) -> tuple[int, ...]:
        """Edges between faces ``a`` and ``b``, sorted (empty if not adjacent)."""
        self._face(a)
        self._face(b)
        return tuple(
            e for e, (left, right) in self._edge_faces.items() if (left, right) in ((a, b), (b, a))
        )

    def area(self, fid: FeatureId) -> float:
        """Area in square metres."""
        return float(self.geometry(fid).area)

    def perimeter(self, fid: FeatureId) -> float:
        """Boundary length in metres (all rings), from the curves' arc lengths."""
        face = self._face(fid)
        return float(sum(self._edges[abs(e)].curve.length() for ring in face.rings for e in ring))

    def domain(self) -> Any:
        """The union of all faces (the domain polygon)."""
        dom = self._cache.get("domain")
        if dom is None:
            polys = [self._polygons[f] for f in self._ids]
            dom = shapely.coverage_union_all(polys)
            if not dom.is_valid:  # not expected for a valid partition; be safe
                dom = shapely.union_all(polys)
            self._cache["domain"] = dom
        return dom

    def locate(self, points: ArrayLike) -> NDArray[np.intp]:
        """Index into :attr:`ids` of the face containing each point; ``-1`` outside.
        Points on an edge go to the face with the lower index."""
        pts = as_points(points)
        out = np.full(len(pts), -1, dtype=np.intp)
        if len(pts) == 0:
            return out
        tree = self._cache.get("tree")
        if tree is None:
            tree = shapely.STRtree([self._polygons[f] for f in self._ids])
            self._cache["tree"] = tree
        pi, fi = tree.query(shapely.points(pts), predicate="intersects")
        best = np.full(len(pts), len(self._ids), dtype=np.intp)
        np.minimum.at(best, pi, fi.astype(np.intp))
        hit = best < len(self._ids)
        out[hit] = best[hit]
        return out

    def integrate(self, field: MeshField) -> Mapping[FeatureId, float]:
        """``∫ field dA`` over each face (via ``eranshahr.features.cut.cut_matrix``).
        The values sum to ``field.integrate()`` up to round-off."""
        cached = self._cut_cache
        if cached is not None and cached[0] is field.mesh:
            weights = cached[1]
        else:  # the weights for the last mesh used are kept
            weights = cut_matrix(field.mesh, [self._polygons[f] for f in self._ids])
            self._cut_cache = (field.mesh, weights)
        totals = weights @ field.values
        return MappingProxyType({f: float(v) for f, v in zip(self._ids, totals, strict=True)})

    # -- edits (each returns a new, validated layer) --------------------------------------

    def move_control_point(self, edge_id: int, index: int, xy: ArrayLike) -> PartitionLayer:
        """Move an *interior* control point (``0 < index < n - 1``) of a non-snapped edge.
        Endpoints are vertices: use :meth:`move_vertex`.

        ``ValueError`` for an index that is not interior or a bad ``xy``;
        ``TopologyError`` for a snapped edge or an invalid result (including control
        points that would coincide with a neighbour)."""
        edge = self._editable_edge(edge_id)
        n = len(edge.curve.control_points)
        if not 0 < index < n - 1:
            raise ValueError(f"edge {edge_id}: index {index} is not an interior control point")
        p = _xy(xy)
        curve = _edit_curve(edge_id, lambda: edge.curve.moved(index, p))
        return self._replace_edge(
            edge_id, PartitionEdge(curve, edge.start, edge.end, chart=edge.chart)
        )

    def insert_control_point(self, edge_id: int, index: int, xy: ArrayLike) -> PartitionLayer:
        """Insert a control point before ``index`` (``0 < index < n``)."""
        edge = self._editable_edge(edge_id)
        n = len(edge.curve.control_points)
        if not 0 < index < n:
            raise ValueError(f"edge {edge_id}: cannot insert before index {index} (n={n})")
        p = _xy(xy)
        curve = _edit_curve(edge_id, lambda: edge.curve.inserted(index, p))
        return self._replace_edge(
            edge_id, PartitionEdge(curve, edge.start, edge.end, chart=edge.chart)
        )

    def remove_control_point(self, edge_id: int, index: int) -> PartitionLayer:
        """Remove an interior control point."""
        edge = self._editable_edge(edge_id)
        n = len(edge.curve.control_points)
        if not 0 < index < n - 1:
            raise ValueError(f"edge {edge_id}: index {index} is not an interior control point")
        curve = _edit_curve(edge_id, lambda: edge.curve.removed(index))
        return self._replace_edge(
            edge_id, PartitionEdge(curve, edge.start, edge.end, chart=edge.chart)
        )

    def move_control_points(
        self, edge_id: int, indices: Sequence[int], xy: ArrayLike
    ) -> PartitionLayer:
        """Move several *interior* control points of one non-snapped edge at once
        (``xy``: ``(k, 2)`` for the ``k`` distinct ``indices``), validating only the result
        (P6: a frontier moves as a whole; its intermediate states need not be valid).
        Moving one point gives exactly :meth:`move_control_point`'s layer.

        ``ValueError`` for a non-interior or repeated index or a bad ``xy``;
        ``TopologyError`` as for :meth:`move_control_point`."""
        edge = self._editable_edge(edge_id)
        n = len(edge.curve.control_points)
        idx = [int(i) for i in indices]
        if len(set(idx)) != len(idx):
            raise ValueError(f"edge {edge_id}: repeated control point index in {idx}")
        if any(not 0 < i < n - 1 for i in idx):
            raise ValueError(f"edge {edge_id}: indices {idx} are not all interior (n={n})")
        pts_new = np.array(xy, dtype=np.float64).reshape(-1, 2)
        if len(pts_new) != len(idx) or not np.all(np.isfinite(pts_new)):
            raise ValueError(f"edge {edge_id}: need {len(idx)} finite (x, y) pairs")
        pts = edge.curve.control_points.copy()
        pts[idx] = pts_new
        curve = _edit_curve(edge_id, lambda: _with_control_points(edge.curve, pts))
        return self._replace_edge(
            edge_id, PartitionEdge(curve, edge.start, edge.end, chart=edge.chart)
        )

    def replace_edge_points(self, edge_id: int, points: ArrayLike) -> PartitionLayer:
        """Replace every control point of a non-snapped edge (P6: resampling a frontier),
        keeping its curve type and phantom points. The first and last points must equal
        the edge's end vertices exactly (move vertices with :meth:`move_vertex`).

        ``ValueError`` for fewer than 2 points, non-finite values or moved ends;
        ``TopologyError`` for an invalid result."""
        edge = self._editable_edge(edge_id)
        pts = np.array(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or not np.all(np.isfinite(pts)):
            raise ValueError(f"edge {edge_id}: need (k >= 2, 2) finite control points")
        old = edge.curve.control_points
        if not (np.array_equal(pts[0], old[0]) and np.array_equal(pts[-1], old[-1])):
            raise ValueError(f"edge {edge_id}: the end points must stay on the edge's vertices")
        curve = _edit_curve(edge_id, lambda: _with_control_points(edge.curve, pts))
        return self._replace_edge(
            edge_id, PartitionEdge(curve, edge.start, edge.end, chart=edge.chart)
        )

    def move_vertex(self, vertex_id: int, xy: ArrayLike) -> PartitionLayer:
        """Move a vertex and the matching endpoint of every incident edge.

        A vertex on the domain boundary may only slide along it: ``xy`` must lie on the
        boundary (within ``tol``) and the vertex moves to the *nearest vertex* of the
        boundary polylines (a mesh boundary node for ``from_mesh`` layers), so the
        boundary edges through it are re-cut without changing the domain by even a
        rounding error. Snapped edges incident to the vertex raise.

        Sliding stays on the boundary loop through the vertex and may not reach or pass
        the next vertex on that loop (``TopologyError``); ``xy`` farther than ``tol`` from
        that loop is a ``ValueError``.
        """
        if vertex_id not in self._vertices:
            raise KeyError(f"no vertex {vertex_id!r}")
        draft = self._draft()
        self._move_vertex_in(draft, vertex_id, _xy(xy), ignore=frozenset())
        return PartitionLayer._derive(self, draft)

    def split_face(
        self,
        fid: FeatureId,
        path: ArrayLike,
        *,
        ids: tuple[FeatureId, FeatureId] | None = None,
        properties: tuple[Properties, Properties] | None = None,
    ) -> PartitionLayer:
        """Cut face ``fid`` in two along a new edge with control points ``path``
        (``(k >= 2, 2)``).

        ``path[0]`` and ``path[-1]`` must each be (within ``tol``) on the boundary of
        ``fid``: an existing vertex, an interior control point of a spline edge, or any
        point of a ``Polyline`` edge (e.g. the domain boundary). The edge is split there
        at a new vertex without changing its geometry: a ``Polyline`` gets a vertex
        inserted; a spline is split at the control point with ``CatmullRom.split``, which
        is exact (phantom points), so the neighbouring face keeps its shape and area.
        The path's interior must lie inside the face. New ids default to
        ``derived_id(fid, "split", 0 | 1, salt=geometry_salt(path))`` (0 = left of the
        path); both new faces copy ``fid``'s properties unless ``properties``.

        Matching an end, in order: the nearest vertex of the face within ``tol``; else the
        nearest interior control point of a spline edge within ``tol``; else the nearest
        ``Polyline`` edge within ``tol``, at its nearest vertex if that is within ``tol``
        and otherwise at the closest point (inserted). The new edge is a ``CatmullRom``
        through ``path`` with its ends replaced by the matched vertices' coordinates.
        Both ends on the same vertex, or on different rings of the face, raise
        ``TopologyError`` (the path would not split the face); an end not on the face's
        boundary is a ``ValueError``.
        """
        self._face(fid)  # KeyError if unknown
        pts = np.array(path, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
            raise ValueError(f"path must have shape (k >= 2, 2), got {pts.shape}")
        if not np.all(np.isfinite(pts)):
            raise ValueError("path must be finite")
        (left_id, right_id), new_props = self._new_faces(
            fid, ids, properties, "split", geometry_salt(pts)
        )

        draft = self._draft()
        a = self._attach(draft, fid, pts[0])
        b = self._attach(draft, fid, pts[-1])
        if a == b:
            raise TopologyError("both ends of the path are at the same vertex")
        ctrl = pts.copy()
        ctrl[0] = draft.vertices[a]
        ctrl[-1] = draft.vertices[b]
        curve = _edit_curve(None, lambda: CatmullRom(ctrl))
        new_eid = draft.new_edge(PartitionEdge(curve, a, b))
        try:
            new_pts = curve.polyline(self._tol)
        except ValueError as exc:
            raise ValueError(f"path: {exc}") from None

        face = draft.faces[fid]
        pos_a = [
            (r, i)
            for r, ring in enumerate(face.rings)
            for i, e in enumerate(ring)
            if draft.from_v(e) == a
        ]
        pos_b = [
            (r, i)
            for r, ring in enumerate(face.rings)
            for i, e in enumerate(ring)
            if draft.from_v(e) == b
        ]
        combos = [(ra, i, j) for ra, i in pos_a for rb, j in pos_b if ra == rb]
        if not combos:
            raise TopologyError(
                f"the path joins two different rings of face {fid}: it does not split it "
                "(use cut_face with a second path to cut around a hole)"
            )
        first_error: TopologyError | None = None
        for r, i, j in combos:
            try:
                left, right = self._split_rings(draft, face, r, i, j, new_eid, new_pts)
                trial = draft.copy()
                del trial.faces[fid]
                trial.props.pop(fid, None)
                trial.faces[left_id] = left
                trial.faces[right_id] = right
                for new, p in zip((left_id, right_id), new_props, strict=True):
                    if p:
                        trial.props[new] = p
                return PartitionLayer._derive(self, trial)
            except TopologyError as exc:
                if first_error is None:
                    first_error = exc
        assert first_error is not None
        raise first_error

    def cut_face(
        self,
        fid: FeatureId,
        paths: Sequence[ArrayLike],
        *,
        ids: tuple[FeatureId, FeatureId] | None = None,
        properties: tuple[Properties, Properties] | None = None,
    ) -> PartitionLayer:
        """Cut face ``fid`` in two along several new edges at once, one per path in
        ``paths`` (each ``(k >= 2, 2)``), whose union separates the face.

        This reaches what one :meth:`split_face` cannot: a path from the outer ring to a
        hole ring only joins the two rings, but two such paths together cut an annulus
        (e.g. around a lake left out of the mesh) into two faces that both border the hole
        and the outer ring. Paths may also each join two points of one ring.

        Each path end is matched to the boundary of ``fid`` exactly as in
        :meth:`split_face` (an existing vertex, an interior control point of a spline
        edge, or a point of a ``Polyline`` edge; never a point of another new path, though
        paths may share end vertices). Each new edge is a ``CatmullRom`` through its path.
        The new faces are traced from the face's rings and the new edges (turning to the
        first outgoing edge clockwise at each vertex; a ring that passes a vertex twice is
        split there), and must be exactly two, each new edge having one on each side.
        New ids default to ``derived_id(fid, "cut", 0 | 1, salt=...)`` with the salt the
        paths' ``geometry_salt`` values joined by ``"|"``; 0 is the face left of the
        first path (walking from its first to its last point). Both new faces copy
        ``fid``'s properties unless ``properties``.

        ``ValueError`` for no paths, a malformed path or an end off the face;
        ``TopologyError`` if a path's two ends are the same vertex, the paths do not cut
        the face into exactly two parts, or the result breaks an invariant (paths
        crossing each other or the face's edges).
        """
        self._face(fid)  # KeyError if unknown
        arrs = []
        for k, path in enumerate(paths):
            pts = np.array(path, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
                raise ValueError(f"path {k} must have shape (k >= 2, 2), got {pts.shape}")
            if not np.all(np.isfinite(pts)):
                raise ValueError(f"path {k} must be finite")
            arrs.append(pts)
        if not arrs:
            raise ValueError("cut_face needs at least one path")
        salt = "|".join(geometry_salt(pts) for pts in arrs)
        (left_id, right_id), new_props = self._new_faces(fid, ids, properties, "cut", salt)

        draft = self._draft()
        new_eids: list[int] = []
        for k, pts in enumerate(arrs):
            a = self._attach(draft, fid, pts[0])
            b = self._attach(draft, fid, pts[-1])
            if a == b:
                raise TopologyError(f"both ends of path {k} are at the same vertex")
            ctrl = pts.copy()
            ctrl[0] = draft.vertices[a]
            ctrl[-1] = draft.vertices[b]
            curve = _edit_curve(None, partial(CatmullRom, ctrl))
            eid = draft.new_edge(PartitionEdge(curve, a, b))
            try:
                draft.polylines[eid] = (draft.edges[eid], curve.polyline(self._tol))
            except ValueError as exc:
                raise ValueError(f"path {k}: {exc}") from None
            new_eids.append(eid)

        face = draft.faces[fid]
        uses = [e for ring in face.rings for e in ring]
        uses += [s * eid for eid in new_eids for s in (1, -1)]
        try:
            rings = self._trace_rings(draft, uses)
        except TopologyError as exc:
            raise TopologyError(
                f"the paths do not cut face {fid} into rings (do they cross?): {exc}"
            ) from None
        outers = [r for r in rings if _signed_area(self._draft_ring(draft, r)) > 0]
        holes = [r for r in rings if r not in outers]
        if len(outers) != 2:
            raise TopologyError(
                f"the paths cut face {fid} into {len(outers)} part(s), not 2"
                + (
                    " (a path that does not separate the face leaves a slit)"
                    if len(outers) < 2
                    else ""
                )
            )
        parts: list[list[tuple[int, ...]]] = [[r] for r in outers]
        outer_polys = [shapely.Polygon(self._draft_ring(draft, r)) for r in outers]
        for hole in holes:
            homes = [
                k for k, poly in enumerate(outer_polys) if self._hole_inside(draft, hole, poly)
            ]
            if len(homes) != 1:
                raise TopologyError(f"the paths do not cut face {fid} into two polygons")
            parts[homes[0]].append(hole)
        new_faces = [Face((p[0], *sorted(p[1:], key=_ring_key))) for p in parts]
        for eid in new_eids:
            sides = [k for k, f in enumerate(new_faces) for s in (eid, -eid) if s in _uses(f)]
            if len(set(sides)) != 2:
                raise TopologyError(
                    f"a path does not separate face {fid}: it has the same part on both sides"
                )
        first = new_eids[0]
        left = 0 if first in _uses(new_faces[0]) else 1
        del draft.faces[fid]
        draft.props.pop(fid, None)
        draft.faces[left_id] = new_faces[left]
        draft.faces[right_id] = new_faces[1 - left]
        for new, p in zip((left_id, right_id), new_props, strict=True):
            if p:
                draft.props[new] = p
        return PartitionLayer._derive(self, draft)

    def merge_faces(
        self, a: FeatureId, b: FeatureId, *, new_id: FeatureId | None = None
    ) -> PartitionLayer:
        """Merge two adjacent faces, removing every edge between them (and vertices left
        without edges). Degree-2 vertices are kept. Default id
        ``derived_id((a, b), "merge")``; properties of ``a`` are kept.

        ``ValueError`` if ``a == b`` or ``new_id`` names another existing face;
        ``TopologyError`` if the faces share no edge."""
        fa, fb = self._face(a), self._face(b)
        if a == b:
            raise ValueError("cannot merge a face with itself")
        shared = set(self.shared_edges(a, b))
        if not shared:
            raise TopologyError(f"faces {a} and {b} share no edge")
        merged_id = parse_id(new_id) if new_id is not None else derived_id((a, b), "merge")
        if merged_id in self._faces and merged_id not in (a, b):
            raise ValueError(f"face id {merged_id} already exists")
        draft = self._draft()
        uses = [e for ring in (*fa.rings, *fb.rings) for e in ring if abs(e) not in shared]
        rings = self._trace_rings(draft, uses)
        outer = [ring for ring in rings if _signed_area(self._draft_ring(draft, ring)) > 0]
        holes = [ring for ring in rings if ring not in outer]
        if len(outer) != 1:
            raise TopologyError(f"merging {a} and {b} gives {len(outer)} outer rings")
        for eid in shared:
            del draft.edges[eid]
        used = {v for e in draft.edges.values() for v in (e.start, e.end)}
        for vid in [v for v in draft.vertices if v not in used]:
            del draft.vertices[vid]
        props = self._props.get(a)
        del draft.faces[a], draft.faces[b]
        draft.props.pop(a, None)
        draft.props.pop(b, None)
        draft.faces[merged_id] = Face((outer[0], *sorted(holes, key=_ring_key)))
        if props:
            draft.props[merged_id] = props
        return PartitionLayer._derive(self, draft)

    def snap_edge(self, edge_id: int, mesh: Mesh, tag: str) -> PartitionLayer:
        """Make an edge follow the mesh edges tagged ``tag`` (a river, a ridge).

        Each end vertex moves to the nearest node on the tag; the edge becomes a
        ``Polyline`` along the shortest chain of tagged edges between them
        (``snapped=tag``). ``TopologyError`` if no such chain exists or the result breaks
        an invariant.

        Moving an end vertex follows :meth:`move_vertex` (a domain boundary vertex can
        only go to a boundary node: the tag must reach the boundary there). A loop edge
        (``start == end``) follows the shortest cycle of tagged edges through the node,
        keeping its orientation. Domain boundary edges cannot be snapped
        (``TopologyError``); an unknown tag is a ``KeyError``.
        """
        edge = self._edge(edge_id)
        if edge.snapped == BOUNDARY:
            raise TopologyError(f"edge {edge_id} is on the domain boundary, which is fixed")
        pairs = mesh.tag_edges(tag)
        if len(pairs) == 0:
            raise TopologyError(f"mesh tag {tag!r} has no edges")
        tag_nodes = np.unique(pairs)
        lengths = np.hypot(*(mesh.xy[pairs[:, 1]] - mesh.xy[pairs[:, 0]]).T)

        def nearest(xy: tuple[float, float]) -> int:
            d = np.hypot(*(mesh.xy[tag_nodes] - np.asarray(xy)).T)
            return int(tag_nodes[int(np.argmin(d))])

        s_node = nearest(self._vertices[edge.start])
        e_node = nearest(self._vertices[edge.end])
        if edge.start != edge.end:
            if s_node == e_node:
                raise TopologyError(
                    f"both ends of edge {edge_id} snap to the same node {s_node} of {tag!r}"
                )
            found = _shortest_chain(mesh.n_nodes, pairs, lengths, s_node, e_node)
            chain = None if found is None else found[1]
        else:
            chain = _shortest_cycle(mesh.n_nodes, pairs, lengths, s_node)
        if chain is None:
            raise TopologyError(f"no chain of {tag!r} edges joins the ends of edge {edge_id}")
        coords = mesh.xy[chain].copy()
        if edge.start == edge.end:
            old = self._geom[edge_id].points[:-1]
            if (_signed_area(coords[:-1]) > 0) != (_signed_area(old) > 0):
                coords = coords[::-1].copy()
        draft = self._draft()
        ignore = frozenset({edge_id})
        self._move_vertex_in(draft, edge.start, coords[0], ignore=ignore)
        if edge.end != edge.start:
            self._move_vertex_in(draft, edge.end, coords[-1], ignore=ignore)
        for which, vid, p in (("start", edge.start, coords[0]), ("end", edge.end, coords[-1])):
            if draft.vertices[vid] != (float(p[0]), float(p[1])):
                raise TopologyError(
                    f"edge {edge_id}: its {which} vertex {vid} cannot move to node "
                    f"{tuple(p.tolist())} of {tag!r} (a boundary vertex stays on the boundary)"
                )
        curve = _edit_curve(edge_id, lambda: Polyline(coords))
        draft.edges[edge_id] = PartitionEdge(
            curve, edge.start, edge.end, snapped=tag, chart=edge.chart
        )
        return PartitionLayer._derive(self, draft)

    def with_properties(self, fid: FeatureId, properties: Properties) -> PartitionLayer:
        """A copy with face ``fid``'s properties replaced (``KeyError`` if unknown)."""
        self._face(fid)
        draft = self._draft()
        frozen = freeze_properties(properties)
        if frozen:
            draft.props[fid] = frozen
        else:
            draft.props.pop(fid, None)
        return PartitionLayer._derive(self, draft)

    def __repr__(self) -> str:
        return (
            f"PartitionLayer({len(self._faces)} faces, {len(self._edges)} edges, "
            f"{len(self._vertices)} vertices, tol={self._tol:g})"
        )

    # -- edit helpers -----------------------------------------------------------------------

    def _face(self, fid: FeatureId) -> Face:
        try:
            return self._faces[fid]
        except KeyError:
            raise KeyError(f"no face {fid!r}") from None

    def _edge(self, edge_id: int) -> PartitionEdge:
        try:
            return self._edges[edge_id]
        except KeyError:
            raise KeyError(f"no edge {edge_id!r}") from None

    def _editable_edge(self, edge_id: int) -> PartitionEdge:
        edge = self._edge(edge_id)
        if edge.snapped is not None:
            raise TopologyError(
                f"edge {edge_id} is snapped to {edge.snapped!r}: its control points are fixed"
            )
        return edge

    def _draft(self) -> _Draft:
        return _Draft(dict(self._vertices), dict(self._edges), dict(self._faces), dict(self._props))

    def _replace_edge(self, edge_id: int, edge: PartitionEdge) -> PartitionLayer:
        draft = self._draft()
        draft.edges[edge_id] = edge
        return PartitionLayer._derive(self, draft)

    def _points(self, draft: _Draft, eid: int) -> NDArray[np.float64]:
        """Polyline of edge ``eid`` of the draft (cached when unchanged)."""
        edge = draft.edges[eid]
        old = self._geom.get(eid)
        if old is not None and old.edge is edge:
            return old.points
        cached = draft.polylines.get(eid)
        if cached is None or cached[0] is not edge:
            try:
                cached = (edge, edge.curve.polyline(self._tol))
            except ValueError as exc:
                raise ValueError(f"edge {eid}: {exc}") from None
            draft.polylines[eid] = cached
        return cached[1]

    def _directed(self, draft: _Draft, e: int) -> NDArray[np.float64]:
        pts = self._points(draft, abs(e))
        return pts if e > 0 else pts[::-1]

    def _draft_ring(self, draft: _Draft, ring: Sequence[int]) -> NDArray[np.float64]:
        return np.concatenate([self._directed(draft, e)[:-1] for e in ring])

    def _move_vertex_in(
        self, draft: _Draft, vid: int, xy: NDArray[np.float64], *, ignore: frozenset[int]
    ) -> None:
        """Move vertex ``vid`` of ``draft`` to ``xy`` (slid along the boundary if it is on
        it), updating incident edges except those in ``ignore``."""
        target = (float(xy[0]), float(xy[1]))
        if draft.vertices[vid] == target:
            return
        incident = sorted(
            eid for eid, e in draft.edges.items() if vid in (e.start, e.end) and eid not in ignore
        )
        boundary = [eid for eid in incident if draft.edges[eid].snapped == BOUNDARY]
        snapped = [
            eid for eid in incident if draft.edges[eid].snapped is not None and eid not in boundary
        ]
        if snapped:
            raise TopologyError(f"vertex {vid} ends snapped edges {snapped}; it cannot move")
        if boundary:
            target = self._slide(draft, vid, np.asarray(xy, dtype=np.float64))
        p = np.array(target)
        for eid in incident:
            if eid in boundary:
                continue
            e = draft.edges[eid]
            curve = _edit_curve(eid, partial(_moved_ends, e, vid, p))
            draft.edges[eid] = PartitionEdge(curve, e.start, e.end, e.snapped, e.chart)
        draft.vertices[vid] = target

    def _slide(self, draft: _Draft, vid: int, xy: NDArray[np.float64]) -> tuple[float, float]:
        """Re-cut the boundary edges at ``vid`` so the vertex sits at the boundary
        polyline vertex nearest ``xy``; returns its coordinates."""
        # boundary edges walked with the domain on the left
        walk: dict[int, list[int]] = {}
        for eid, (left, _right) in self._edge_faces.items():
            if draft.edges[eid].snapped != BOUNDARY:
                continue
            e = eid if left is not None else -eid
            walk.setdefault(draft.from_v(e), []).append(e)
        if len(walk.get(vid, [])) != 1:
            raise TopologyError(f"vertex {vid} is where boundary loops touch; it cannot slide")
        loop = [walk[vid][0]]
        while draft.to_v(loop[-1]) != vid:
            nxt = walk[draft.to_v(loop[-1])]
            if len(nxt) != 1:
                raise TopologyError("the domain boundary pinches; cannot slide along it")
            loop.append(nxt[0])
        for e in loop:
            if not isinstance(draft.edges[abs(e)].curve, Polyline):
                raise TopologyError(f"boundary edge {abs(e)} is not a Polyline; cannot re-cut it")
        pieces = [self._directed(draft, e)[:-1] for e in loop]
        ring = np.concatenate(pieces)
        dist = float(shapely.distance(shapely.linearrings(ring), shapely.Point(xy)))
        if dist > self._tol:
            raise ValueError(
                f"vertex {vid} is on the domain boundary and {tuple(xy.tolist())} is "
                f"{dist:g} m from it (tol={self._tol:g} m)"
            )
        k = int(np.argmin(np.hypot(*(ring - xy).T)))
        if k == 0:
            return draft.vertices[vid]
        if len(loop) == 1:
            new = np.concatenate([np.roll(ring, -k, axis=0), ring[k : k + 1]])
            self._set_boundary(draft, loop[0], new)
            return (float(ring[k, 0]), float(ring[k, 1]))
        # the chain prev-edge + next-edge, with vid at position len(prev) - 1
        first, last = loop[0], loop[-1]
        n_last = len(pieces[-1])
        chain = np.concatenate([pieces[-1], self._directed(draft, first)])
        offset = len(ring) - n_last  # ring index where `last` starts
        kc = (k - offset) % len(ring)
        if not 0 < kc < len(chain) - 1:
            raise TopologyError(
                f"vertex {vid} cannot slide to {tuple(ring[k].tolist())}: past the next vertex"
            )
        self._set_boundary(draft, last, chain[: kc + 1])
        self._set_boundary(draft, first, chain[kc:])
        return (float(chain[kc, 0]), float(chain[kc, 1]))

    @staticmethod
    def _set_boundary(draft: _Draft, e: int, pts: NDArray[np.float64]) -> None:
        old = draft.edges[abs(e)]
        pts = pts if e > 0 else pts[::-1]
        draft.edges[abs(e)] = PartitionEdge(
            Polyline(pts), old.start, old.end, old.snapped, old.chart
        )

    def _attach(self, draft: _Draft, fid: FeatureId, p: NDArray[np.float64]) -> int:
        """The vertex of face ``fid`` at ``p`` (splitting an edge there if needed)."""
        tol = self._tol
        face = draft.faces[fid]
        eids = sorted(face.edge_ids)
        vids = sorted({v for eid in eids for v in (draft.edges[eid].start, draft.edges[eid].end)})
        vxy = np.array([draft.vertices[v] for v in vids])
        d = np.hypot(*(vxy - p).T)
        if d.min() <= tol:
            return vids[int(np.argmin(d))]
        best: tuple[float, int, int] | None = None
        for eid in eids:
            curve = draft.edges[eid].curve
            if isinstance(curve, CatmullRom):
                cp = curve.control_points[1:-1]
                if len(cp):
                    dc = np.hypot(*(cp - p).T)
                    k = int(np.argmin(dc))
                    if dc[k] <= tol and (best is None or dc[k] < best[0]):
                        best = (float(dc[k]), eid, k + 1)
        if best is not None:
            return draft.split_edge(best[1], best[2])
        near: tuple[float, int] | None = None
        for eid in eids:
            if isinstance(draft.edges[eid].curve, Polyline):
                dl = float(
                    shapely.distance(
                        shapely.linestrings(self._points(draft, eid)), shapely.Point(p)
                    )
                )
                if dl <= tol and (near is None or dl < near[0]):
                    near = (dl, eid)
        if near is None:
            raise ValueError(
                f"path end {tuple(p.tolist())} is not within tol={tol:g} m of the boundary of "
                f"face {fid}"
            )
        eid = near[1]
        pts = np.asarray(draft.edges[eid].curve.control_points)
        dv = np.hypot(*(pts[1:-1] - p).T)
        if len(dv) and dv.min() <= tol:
            return draft.split_edge(eid, int(np.argmin(dv)) + 1)
        seg_a, seg_b = pts[:-1], pts[1:]
        ab = seg_b - seg_a
        t = np.clip(((p - seg_a) * ab).sum(axis=1) / (ab * ab).sum(axis=1), 0.0, 1.0)
        q = seg_a + t[:, None] * ab
        j = int(np.argmin(np.hypot(*(q - p).T)))
        point = q[j]
        if np.array_equal(point, pts[j]) or np.array_equal(point, pts[j + 1]):
            k = j if np.array_equal(point, pts[j]) else j + 1
            if 0 < k < len(pts) - 1:
                return draft.split_edge(eid, k)
            return draft.edges[eid].start if k == 0 else draft.edges[eid].end
        old = draft.edges[eid]
        curve = _edit_curve(eid, lambda: old.curve.inserted(j + 1, point))
        draft.edges[eid] = PartitionEdge(curve, old.start, old.end, old.snapped, old.chart)
        return draft.split_edge(eid, j + 1)

    def _new_faces(
        self,
        fid: FeatureId,
        ids: tuple[FeatureId, FeatureId] | None,
        properties: tuple[Properties, Properties] | None,
        operation: str,
        salt: str,
    ) -> tuple[tuple[FeatureId, FeatureId], tuple[Properties, Properties]]:
        """Checked ids (default ``derived_id(fid, operation, 0 | 1, salt=salt)``) and
        properties (default: ``fid``'s) of the two faces replacing ``fid``."""
        if ids is None:
            ids = (
                derived_id(fid, operation, 0, salt=salt),
                derived_id(fid, operation, 1, salt=salt),
            )
        left_id, right_id = (parse_id(i) for i in ids)
        if left_id == right_id:
            raise ValueError("the two new face ids must differ")
        for new in (left_id, right_id):
            if new in self._faces and new != fid:
                raise ValueError(f"face id {new} already exists")
        if properties is None:
            props = self._props.get(fid, _EMPTY_PROPERTIES)
            return (left_id, right_id), (props, props)
        return (left_id, right_id), (
            freeze_properties(properties[0]),
            freeze_properties(properties[1]),
        )

    def _split_rings(
        self,
        draft: _Draft,
        face: Face,
        r: int,
        i: int,
        j: int,
        new_eid: int,
        new_pts: NDArray[np.float64],
    ) -> tuple[Face, Face]:
        """Faces left and right of new edge ``new_eid`` (a -> b) splitting ring ``r`` of
        ``face`` between positions ``i`` (from ``a``) and ``j`` (from ``b``)."""
        ring = face.rings[r]
        n = len(ring)
        chain1 = tuple(ring[(i + k) % n] for k in range((j - i) % n))  # a -> b
        chain2 = tuple(ring[(j + k) % n] for k in range((i - j) % n))  # b -> a
        left_ring = (new_eid, *chain2)
        right_ring = (-new_eid, *chain1)
        draft.polylines[new_eid] = (draft.edges[new_eid], new_pts)
        left_area = _signed_area(self._draft_ring(draft, left_ring))
        right_area = _signed_area(self._draft_ring(draft, right_ring))
        others = [h for k, h in enumerate(face.rings) if k != r and k != 0]
        if r == 0:
            if not (left_area > 0 and right_area > 0):
                raise TopologyError("the path does not run inside the face")
            left_poly = shapely.Polygon(self._draft_ring(draft, left_ring))
            in_left = [h for h in others if self._hole_inside(draft, h, left_poly)]
            in_right = [h for h in others if h not in in_left]
            return (
                Face((left_ring, *in_left)),
                Face((right_ring, *in_right)),
            )
        if (left_area > 0) == (right_area > 0):
            raise TopologyError("the path does not run inside the face")
        small, big = (left_ring, right_ring) if left_area > 0 else (right_ring, left_ring)
        small_poly = shapely.Polygon(self._draft_ring(draft, small))
        inside = [h for h in others if self._hole_inside(draft, h, small_poly)]
        rest = [h for h in others if h not in inside]
        small_face = Face((small, *inside))
        big_face = Face((face.rings[0], *rest, big))
        return (small_face, big_face) if left_area > 0 else (big_face, small_face)

    def _hole_inside(self, draft: _Draft, hole: tuple[int, ...], poly: Any) -> bool:
        pt = shapely.Polygon(self._draft_ring(draft, hole)).point_on_surface()
        return bool(poly.contains(pt))

    def _trace_rings(self, draft: _Draft, uses: list[int]) -> list[tuple[int, ...]]:
        """Chain directed edge uses into closed rings, turning at each vertex to the
        first outgoing use clockwise from the incoming edge (the face stays on the left).
        A traced ring that passes a vertex more than once (an outer ring and a hole that
        touch at a single vertex) is split there into simple rings."""
        outgoing: dict[int, list[int]] = {}
        for e in uses:
            outgoing.setdefault(draft.from_v(e), []).append(e)
        succ: dict[int, int] = {}
        for e in uses:
            cands = outgoing.get(draft.to_v(e), [])
            if not cands:
                raise TopologyError(f"edge {e:+d} leads nowhere after merging")
            if len(cands) == 1:
                succ[e] = cands[0]
                continue
            pts = self._directed(draft, e)
            back = pts[-2] - pts[-1]
            ref = np.arctan2(back[1], back[0])

            def cw_angle(g: int, ref: float = ref) -> tuple[float, int, int]:
                q = self._directed(draft, g)
                d = q[1] - q[0]
                ang = (ref - np.arctan2(d[1], d[0])) % (2 * np.pi)
                return (float(ang) if ang > 0 else 2 * np.pi, abs(g), g)

            succ[e] = min(cands, key=cw_angle)
        if len(set(succ.values())) != len(succ):
            raise TopologyError("the boundary does not form simple rings")
        rings = []
        remaining = set(uses)
        while remaining:
            start = min(remaining, key=lambda e: (abs(e), e))
            ring = [start]
            remaining.discard(start)
            cur = succ[start]
            while cur != start:
                if cur not in remaining:
                    raise TopologyError("the boundary does not form simple rings")
                ring.append(cur)
                remaining.discard(cur)
                cur = succ[cur]
            rings.extend(_split_pinched(draft, tuple(ring)))
        return rings


@dataclass(frozen=True, eq=False)
class _EdgeGeometry:
    """An edge's polyline at the layer's tol and its shapely LineString (cached while
    the ``PartitionEdge`` object is unchanged)."""

    edge: PartitionEdge
    points: NDArray[np.float64]
    line: Any


@dataclass
class _Draft:
    """Mutable copies of a layer's data while an edit is being built."""

    vertices: dict[int, tuple[float, float]]
    edges: dict[int, PartitionEdge]
    faces: dict[FeatureId, Face]
    props: dict[FeatureId, Properties]
    polylines: dict[int, tuple[PartitionEdge, NDArray[np.float64]]] = field(default_factory=dict)

    def copy(self) -> _Draft:
        return _Draft(
            dict(self.vertices),
            dict(self.edges),
            dict(self.faces),
            dict(self.props),
            dict(self.polylines),
        )

    def from_v(self, e: int) -> int:
        return _from(self.edges, e)

    def to_v(self, e: int) -> int:
        return _to(self.edges, e)

    def new_edge(self, edge: PartitionEdge) -> int:
        eid = max(self.edges) + 1
        self.edges[eid] = edge
        return eid

    def split_edge(self, eid: int, index: int) -> int:
        """Split edge ``eid`` exactly at interior control point ``index``: ``eid`` keeps
        the first part, a new edge takes the rest; rings are updated. Returns the new
        vertex."""
        old = self.edges[eid]
        first, second = old.curve.split(index)
        vid = max(self.vertices) + 1
        p = first.control_points[-1]
        self.vertices[vid] = (float(p[0]), float(p[1]))
        self.edges[eid] = PartitionEdge(first, old.start, vid, old.snapped, old.chart)
        new = self.new_edge(PartitionEdge(second, vid, old.end, old.snapped, old.chart))
        for fid, face in list(self.faces.items()):
            if eid not in face.edge_ids:
                continue
            rings = []
            for ring in face.rings:
                out: list[int] = []
                for e in ring:
                    if e == eid:
                        out += [eid, new]
                    elif e == -eid:
                        out += [-new, -eid]
                    else:
                        out.append(e)
                rings.append(tuple(out))
            self.faces[fid] = Face(tuple(rings))
        return vid


_EMPTY_PROPERTIES: Final[Properties] = freeze_properties(None)


def _is_int(x: object) -> bool:
    return isinstance(x, int | np.integer) and not isinstance(x, bool)


def _xy(xy: ArrayLike) -> NDArray[np.float64]:
    arr = np.array(xy, dtype=np.float64).reshape(-1)
    if arr.shape != (2,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"expected a finite (x, y) pair, got {xy!r}")
    return arr


def _xy_tuple(xy: ArrayLike, what: str) -> tuple[float, float]:
    try:
        arr = _xy(xy)
    except ValueError:
        raise ValueError(f"{what}: expected a finite (x, y) pair, got {xy!r}") from None
    return (float(arr[0]), float(arr[1]))


def _from(edges: Mapping[int, PartitionEdge], e: int) -> int:
    edge = edges[abs(e)]
    return edge.start if e > 0 else edge.end


def _to(edges: Mapping[int, PartitionEdge], e: int) -> int:
    edge = edges[abs(e)]
    return edge.end if e > 0 else edge.start


def _moved_ends(edge: PartitionEdge, vid: int, xy: NDArray[np.float64]) -> EdgeCurve:
    """The edge's curve with every end at vertex ``vid`` moved to ``xy``."""
    curve = edge.curve
    if edge.start == vid:
        curve = curve.moved(0, xy)
    if edge.end == vid:
        curve = curve.moved(len(curve.control_points) - 1, xy)
    return curve


def _uses(face: Face) -> frozenset[int]:
    """The signed edge uses of a face."""
    return frozenset(e for ring in face.rings for e in ring)


def _split_pinched(draft: _Draft, ring: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Split a closed walk of edge uses at every vertex it passes more than once into
    closed walks that pass each vertex once (in walk order, deterministic)."""
    out: list[tuple[int, ...]] = []
    stack = [ring]
    while stack:
        r = stack.pop()
        seen: dict[int, int] = {}
        for k, e in enumerate(r):
            v = draft.from_v(e)
            if v in seen:
                i = seen[v]
                stack.append(r[k:] + r[:i])
                stack.append(r[i:k])
                break
            seen[v] = k
        else:
            out.append(r)
    return out


def _ring_key(ring: tuple[int, ...]) -> tuple[int, int]:
    return min((abs(e), e) for e in ring)


def _signed_area(ring: NDArray[np.float64]) -> float:
    """Shoelace area of a ring (no repeated closing point), relative to its first point."""
    d = np.asarray(ring, dtype=np.float64) - ring[0]
    x, y = d[:, 0], d[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _with_control_points(curve: EdgeCurve, pts: NDArray[np.float64]) -> EdgeCurve:
    """``curve`` with new control points (same type, alpha and phantoms)."""
    if isinstance(curve, CatmullRom):
        return curve._with_points(pts)
    return Polyline(pts, curve.closed)


def _edit_curve[C](edge_id: int | None, make: Callable[[], C]) -> C:
    """Run a curve edit, turning degenerate-geometry errors into ``TopologyError``."""
    try:
        return make()
    except (ValueError, IndexError) as exc:
        what = "the new edge" if edge_id is None else f"edge {edge_id}"
        raise TopologyError(f"{what} would be degenerate: {exc}") from None


def _tag_graph(
    n: int, pairs: NDArray[np.intp], lengths: NDArray[np.float64]
) -> scipy.sparse.csr_matrix:
    graph = scipy.sparse.coo_matrix((lengths, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return graph.tocsr()


def _shortest_chain(
    n: int, pairs: NDArray[np.intp], lengths: NDArray[np.float64], s: int, t: int
) -> tuple[float, NDArray[np.intp]] | None:
    """Length and nodes of the shortest path ``s -> t`` along the tag edges, or ``None``."""
    graph = _tag_graph(n, pairs, lengths)
    dist, pred = scipy.sparse.csgraph.dijkstra(
        graph, directed=False, indices=s, return_predecessors=True
    )
    if not np.isfinite(dist[t]):
        return None
    chain = [t]
    while chain[-1] != s:
        chain.append(int(pred[chain[-1]]))
    return float(dist[t]), np.array(chain[::-1], dtype=np.intp)


def _shortest_cycle(
    n: int, pairs: NDArray[np.intp], lengths: NDArray[np.float64], s: int
) -> NDArray[np.intp] | None:
    """Nodes of the shortest cycle through ``s`` along the tag edges (``s`` first and
    repeated at the end), or ``None``. Ties: the lowest first neighbour."""
    best: tuple[float, int, NDArray[np.intp]] | None = None
    for k in np.flatnonzero((pairs == s).any(axis=1)).tolist():
        t = int(pairs[k, 1] if pairs[k, 0] == s else pairs[k, 0])
        keep = np.ones(len(pairs), dtype=bool)
        keep[k] = False
        found = _shortest_chain(n, pairs[keep], lengths[keep], t, s)
        if found is None:
            continue
        total = float(lengths[k]) + found[0]
        if best is None or (total, t) < (best[0], best[1]):
            best = (total, t, np.concatenate([[s], found[1]]).astype(np.intp))
    return None if best is None else best[2]
