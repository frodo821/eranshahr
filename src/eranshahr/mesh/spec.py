"""The data contract between eranshahr and mesh generators: :class:`MeshSpec` in,
:class:`Mesh` out.

Coordinates are planar projected metres (``x`` east, ``y`` north); see
``eranshahr.space.projection``. The mesh covers the whole study domain, sea included:
land and sea are a *field* on the mesh, not a property of it, so that sea routes exist.

``MeshSpec`` says *what* to mesh: a domain polygon, curves the mesh must follow
(coasts, rivers, ridges), and how fine to mesh where. ``Mesh`` is the result: nodes,
counter-clockwise triangles, and named sets of edges (tags) recording which edges lie on
which constraint. Both types validate their invariants on construction, so code holding
one can rely on them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from types import MappingProxyType
from typing import Any, Final, Literal

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from eranshahr.layers.base import Points, Values, as_points

__all__ = [
    "BOUNDARY_TAG",
    "ConstraintCurve",
    "Mesh",
    "MeshSpec",
    "NonConformingMeshError",
    "SizeFn",
    "check_conforms",
    "rectangle_mesh",
]

BOUNDARY_TAG: Final = "boundary"
"""Reserved tag: the domain boundary edges. Derived from the triangles, never stored."""

MIN_SHAPE: Final = 1e-8
"""Smallest accepted ``2 * area / longest_edge**2`` (equilateral: ~0.87). This only rules
out degenerate triangles; element *quality* (minimum angle) is a backend property,
checked by the backend test suite."""

FEATURE_REL_TOL: Final = 1e-3
"""Smallest feature a :class:`MeshSpec` accepts, relative to ``min_size``: vertices and
segments of the domain rings and constraints closer than ``FEATURE_REL_TOL * min_size``
(without sharing that vertex exactly) are rejected as unmeshable."""

LOCATE_REL_TOL: Final = 1e-9
"""Point-location tolerance relative to the mesh's extent (metres, not barycentric)."""

_ANGLE_TOL: Final = 1e-6

type SizeFn = Callable[[Points], ArrayLike]
"""``h(points (n, 2)) -> (n,)`` target edge length in metres at each point."""

type EdgeArray = NDArray[np.intp]
"""Mesh edges as node-index pairs, shape ``(k, 2)``."""


def _readonly[T: np.generic](arr: NDArray[T]) -> NDArray[T]:
    arr.setflags(write=False)
    return arr


def _ring(points: ArrayLike, what: str) -> Points:
    """A polygon ring as ``(k, 2)`` floats, ``k >= 3``: consecutive duplicate vertices and
    the closing point are dropped."""
    arr = np.array(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{what}: ring must have shape (k, 2), got {arr.shape}")
    if len(arr) > 1:
        keep = np.any(arr != np.roll(arr, 1, axis=0), axis=1)
        keep[0] = True
        arr = arr[keep]
    if len(arr) > 1 and np.array_equal(arr[0], arr[-1]):
        arr = arr[:-1]
    if len(arr) < 3:
        raise ValueError(f"{what}: ring needs at least 3 distinct vertices")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{what}: ring vertices must be finite")
    return arr


def _signed_area(ring: Points) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


# --------------------------------------------------------------------------- MeshSpec


@dataclass(frozen=True, eq=False, init=False)
class ConstraintCurve:
    """A curve the mesh must contain as a chain of edges, e.g. a coastline.

    ``points`` is the polyline (``(k, 2)``, metres); ``closed`` joins the last vertex back
    to the first (do not repeat it). Every vertex must become a mesh node and every segment
    a chain of mesh edges tagged ``tag``. Several curves may share a tag.
    """

    tag: str
    points: Points
    closed: bool

    def __init__(self, tag: str, points: ArrayLike, closed: bool = False) -> None:
        object.__setattr__(self, "tag", tag)
        object.__setattr__(self, "closed", bool(closed))
        if not self.tag or self.tag != self.tag.strip():
            raise ValueError(f"invalid constraint tag {self.tag!r}")
        if self.tag == BOUNDARY_TAG:
            raise ValueError(f"{BOUNDARY_TAG!r} is reserved for the domain boundary")
        arr = np.array(points, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"constraint {self.tag!r}: points must be (k, 2), got {arr.shape}")
        if self.closed and len(arr) > 1 and np.array_equal(arr[0], arr[-1]):
            arr = arr[:-1]
        need = 3 if self.closed else 2
        if len(arr) < need:
            raise ValueError(f"constraint {self.tag!r}: needs at least {need} vertices")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"constraint {self.tag!r}: vertices must be finite")
        object.__setattr__(self, "points", _readonly(arr))
        if not self.geometry.is_simple or (self.closed and not self.geometry.is_valid):
            raise ValueError(f"constraint {self.tag!r} intersects itself")

    @cached_property
    def geometry(self) -> Any:
        """The curve as a shapely ``LineString`` (``LinearRing`` if closed)."""
        if self.closed:
            return shapely.linearrings(self.points)
        return shapely.linestrings(self.points)

    @property
    def segments(self) -> NDArray[np.float64]:
        """Segments as ``(k, 2, 2)`` start/end coordinates."""
        nxt = np.roll(self.points, -1, axis=0) if self.closed else self.points[1:]
        cur = self.points if self.closed else self.points[:-1]
        return np.stack([cur, nxt], axis=1)


@dataclass(frozen=True, eq=False, init=False)
class MeshSpec:
    """What a mesh backend must produce.

    - ``outer``: the domain's outer ring (``(k, 2)`` metres, closing point optional,
      consecutive duplicates dropped; stored counter-clockwise). ``holes``: inner rings
      (stored clockwise). The domain must be a valid polygon whose rings do not touch
      each other (a hole touching the outer ring or another hole is rejected).
    - ``constraints``: curves inside the domain the mesh must follow. They may touch each
      other and the domain boundary only at vertices: where two curves meet, both must have
      a vertex at exactly that point; where a curve meets the boundary, that point must be
      a vertex of the domain ring. Curves may not run along the boundary.
    - ``size``: target edge length in metres, a constant or a function ``h(points)``;
      ``size_at`` clips it to ``[min_size, max_size]``. For a constant, the bounds default
      to the constant.
    - ``crs``: the projection's PROJ definition, copied onto the mesh (metadata only).

    Smallest feature: a vertex of any ring or constraint must be at least
    ``feature_tol = FEATURE_REL_TOL * min_size`` from every ring or constraint segment
    it is not an end of (exactly shared vertices are fine), and every segment at least
    that long. Nearly coincident curves, near-miss T-junctions, river mouths just off a
    boundary vertex and ~1 cm digitising noise are rejected with ``ValueError`` (clean
    or snap such data before meshing) instead of becoming slivers.
    """

    outer: Points
    holes: tuple[Points, ...]
    constraints: tuple[ConstraintCurve, ...]
    size: float | SizeFn
    min_size: float | None
    max_size: float | None
    crs: str | None

    def __init__(
        self,
        outer: ArrayLike,
        holes: Sequence[ArrayLike] = (),
        constraints: Sequence[ConstraintCurve] = (),
        size: float | SizeFn = 1.0,
        min_size: float | None = None,
        max_size: float | None = None,
        crs: str | None = None,
    ) -> None:
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "min_size", min_size)
        object.__setattr__(self, "max_size", max_size)
        object.__setattr__(self, "crs", crs)
        ring = _ring(outer, "outer")
        if _signed_area(ring) < 0:
            ring = ring[::-1].copy()
        hole_rings = []
        for i, h in enumerate(holes):
            hr = _ring(h, f"hole {i}")
            if _signed_area(hr) > 0:
                hr = hr[::-1].copy()
            hole_rings.append(_readonly(hr))
        object.__setattr__(self, "outer", _readonly(ring))
        object.__setattr__(self, "holes", tuple(hole_rings))
        object.__setattr__(self, "constraints", tuple(constraints))
        if not self.polygon.is_valid:
            raise ValueError(f"invalid domain polygon: {shapely.is_valid_reason(self.polygon)}")
        if self.polygon.area <= 0:
            raise ValueError("domain polygon has no area")

        if callable(self.size):
            if self.min_size is None or self.max_size is None:
                raise ValueError("a size function needs min_size and max_size")
        else:
            const = float(self.size)
            if not (np.isfinite(const) and const > 0):
                raise ValueError(f"size must be positive, got {self.size}")
            object.__setattr__(self, "size", const)
            if self.min_size is None:
                object.__setattr__(self, "min_size", const)
            if self.max_size is None:
                object.__setattr__(self, "max_size", const)
        lo, hi = self.min_size, self.max_size
        assert lo is not None
        assert hi is not None
        if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo <= hi):
            raise ValueError(f"need 0 < min_size <= max_size, got {lo}, {hi}")
        self._check_rings_disjoint()
        self._check_constraints()
        self._check_feature_size()

    @property
    def feature_tol(self) -> float:
        """Smallest accepted distance between unrelated vertices and segments (metres)."""
        assert self.min_size is not None
        return FEATURE_REL_TOL * self.min_size

    @cached_property
    def polygon(self) -> Any:
        """The domain as a shapely ``Polygon``."""
        return shapely.Polygon(self.outer, list(self.holes))

    @property
    def is_uniform(self) -> bool:
        """Whether the size is a constant (backends without a size field need this)."""
        return not callable(self.size)

    @property
    def constraint_tags(self) -> tuple[str, ...]:
        """Distinct constraint tags, sorted."""
        return tuple(sorted({c.tag for c in self.constraints}))

    def size_at(self, points: ArrayLike) -> Values:
        """Target edge length in metres at ``points``, clipped to ``[min_size, max_size]``."""
        pts = as_points(points)
        if callable(self.size):
            raw = np.asarray(self.size(pts), dtype=np.float64)
            try:
                h = np.array(np.broadcast_to(raw, (len(pts),)))
            except ValueError:
                raise ValueError(
                    f"size function must return {len(pts)} values, got shape {raw.shape}"
                ) from None
            if not np.all(np.isfinite(h) & (h > 0)):
                raise ValueError("size function must return positive finite values")
        else:
            h = np.full(len(pts), float(self.size))
        assert self.min_size is not None
        assert self.max_size is not None
        return np.clip(h, self.min_size, self.max_size)

    def without_constraints(self) -> MeshSpec:
        return replace(self, constraints=())

    def with_uniform_size(self, h: float) -> MeshSpec:
        return replace(self, size=float(h), min_size=None, max_size=None)

    def _check_rings_disjoint(self) -> None:
        if not self.holes:
            return
        rings = np.array([shapely.linearrings(r) for r in (self.outer, *self.holes)])
        left, right = shapely.STRtree(rings).query(rings, predicate="intersects")
        for i, j in zip(left.tolist(), right.tolist(), strict=True):
            if i < j:
                what = "the outer ring" if i == 0 else f"hole {i - 1}"
                raise ValueError(f"hole {j - 1} touches {what}")

    def _check_feature_size(self) -> None:
        segs = [_ring_segments(r) for r in (self.outer, *self.holes)]
        segs += [c.segments for c in self.constraints]
        seg = np.concatenate(segs)
        tol = self.feature_tol
        length = np.hypot(*(seg[:, 1] - seg[:, 0]).T)
        if np.any(length < tol):
            k = int(np.argmin(length))
            raise ValueError(
                f"segment {tuple(seg[k, 0])} -> {tuple(seg[k, 1])} is shorter than the "
                f"smallest feature ({tol:g} m = {FEATURE_REL_TOL:g} * min_size)"
            )
        verts = np.unique(seg.reshape(-1, 2), axis=0)
        tree = shapely.STRtree(shapely.linestrings(seg))
        vi, si = tree.query(shapely.points(verts), predicate="dwithin", distance=tol)
        p = verts[vi]
        is_end = np.all(p == seg[si, 0], axis=1) | np.all(p == seg[si, 1], axis=1)
        if np.any(~is_end):
            k = int(np.flatnonzero(~is_end)[0])
            a, b = seg[si[k]]
            raise ValueError(
                f"vertex {tuple(p[k])} lies within {tol:g} m of segment {tuple(a)} -> "
                f"{tuple(b)} without being its end: features closer than "
                f"{FEATURE_REL_TOL:g} * min_size cannot be meshed (snap or simplify them)"
            )

    def _check_constraints(self) -> None:
        if not self.constraints:
            return
        poly = self.polygon
        boundary = poly.boundary
        domain_vertices = np.concatenate([self.outer, *self.holes])
        scale = float(np.ptp(domain_vertices, axis=0).max())
        eps = 1e-9 * scale
        covering = poly.buffer(eps)
        for c in self.constraints:
            if not covering.covers(c.geometry):
                raise ValueError(f"constraint {c.tag!r} leaves the domain")
            touch = c.geometry.intersection(boundary)
            if touch.is_empty:
                continue
            pts = _point_coords(touch, f"constraint {c.tag!r} runs along the domain boundary")
            for p in pts:
                if not _has_vertex(domain_vertices, p, eps):
                    raise ValueError(
                        f"constraint {c.tag!r} meets the domain boundary at {tuple(p)}, "
                        "which is not a vertex of the domain ring"
                    )
                if not _has_vertex(c.points, p, eps):
                    raise ValueError(
                        f"constraint {c.tag!r} meets the domain boundary at {tuple(p)}, "
                        "which is not one of its vertices"
                    )
        geoms = np.array([c.geometry for c in self.constraints], dtype=object)
        tree = shapely.STRtree(geoms)
        left, right = tree.query(geoms, predicate="intersects")
        for i, j in zip(left.tolist(), right.tolist(), strict=True):
            if i >= j:
                continue
            a, b = self.constraints[i], self.constraints[j]
            what = f"constraints {i} ({a.tag!r}) and {j} ({b.tag!r})"
            for p in _point_coords(a.geometry.intersection(b.geometry), f"{what} overlap"):
                if not (_has_vertex(a.points, p, eps) and _has_vertex(b.points, p, eps)):
                    raise ValueError(f"{what} cross at {tuple(p)}, which is not a shared vertex")


def _ring_segments(ring: Points) -> NDArray[np.float64]:
    return np.stack([ring, np.roll(ring, -1, axis=0)], axis=1)


def _point_coords(geom: Any, overlap_message: str) -> Points:
    """Coordinates of a point/multipoint intersection; anything else is an overlap."""
    parts = shapely.get_parts(geom)
    if not np.all(shapely.get_type_id(parts) == 0):
        raise ValueError(overlap_message)
    coords: Points = shapely.get_coordinates(parts)
    return coords


def _has_vertex(vertices: Points, p: NDArray[np.float64], eps: float) -> bool:
    return bool(np.any(np.hypot(*(vertices - p).T) <= eps))


# ------------------------------------------------------------------------------- Mesh


@dataclass(frozen=True, eq=False, init=False)
class Mesh:
    """A conforming planar triangle mesh with tagged edges.

    Fields (all arrays are stored read-only):

    - ``nodes``: ``(N, 2)`` float64 coordinates in metres.
    - ``triangles``: ``(M, 3)`` node indices, counter-clockwise.
    - ``tags``: tag name -> ``(k, 2)`` node-index pairs of the edges on that constraint.
      Pairs are normalised to ``i < j`` and sorted lexicographically, without duplicates.
      An edge may carry several tags. :data:`BOUNDARY_TAG` is reserved and derived.
    - ``crs``: PROJ definition of the coordinates, if known (metadata).

    Invariants (checked on construction; ``ValueError`` otherwise):

    - every index is in range and every node is used by some triangle;
    - every triangle is counter-clockwise and non-degenerate
      (``2 * area / longest_edge**2 > MIN_SHAPE``);
    - conforming and consistently oriented: each directed edge occurs in at most one
      triangle, so each edge is shared by one (boundary) or two (interior) triangles;
    - interior node angles sum to ``2 pi`` and the boundary edges never cross or overlap,
      so the triangles tile a polygonal domain without overlapping (no hanging nodes);
    - the triangles form one edge-connected piece and the boundary never pinches (every
      boundary node is on exactly two boundary edges), so the boundary is one outer loop
      plus disjoint hole loops;
    - every tagged edge is an edge of the mesh.

    Equality is identity; a mesh is immutable and hashable, so caches can key on it.
    Derived arrays are computed lazily and cached.

    Edge conventions: ``edges`` lists each undirected edge once as ``(i, j)`` with
    ``i < j``, sorted. Local edge ``k`` of a triangle joins its local vertices ``k`` and
    ``(k + 1) % 3``. ``edge_triangles[e] = (left, right)``: the triangle to the left of the
    directed edge ``i -> j`` and the one to its right, ``-1`` where there is none.
    """

    nodes: Points
    triangles: NDArray[np.intp]
    tags: Mapping[str, EdgeArray]
    crs: str | None

    def __init__(
        self,
        nodes: ArrayLike,
        triangles: ArrayLike,
        tags: Mapping[str, ArrayLike] | None = None,
        crs: str | None = None,
    ) -> None:
        object.__setattr__(self, "crs", crs)
        nodes = np.array(nodes, dtype=np.float64)
        tris = np.array(triangles)
        if nodes.ndim != 2 or nodes.shape[1] != 2:
            raise ValueError(f"nodes must have shape (N, 2), got {nodes.shape}")
        if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0:
            raise ValueError(f"triangles must have shape (M, 3) with M >= 1, got {tris.shape}")
        if not np.issubdtype(tris.dtype, np.integer):
            raise ValueError(f"triangles must be integer indices, got {tris.dtype}")
        tris = tris.astype(np.intp)
        if not np.all(np.isfinite(nodes)):
            raise ValueError("node coordinates must be finite")
        if tris.min() < 0 or tris.max() >= len(nodes):
            raise ValueError("triangle node index out of range")
        object.__setattr__(self, "nodes", _readonly(nodes))
        object.__setattr__(self, "triangles", _readonly(tris))
        norm_tags: dict[str, EdgeArray] = {}
        for name, pairs in sorted((tags or {}).items()):
            if not name or name != name.strip():
                raise ValueError(f"invalid tag name {name!r}")
            if name == BOUNDARY_TAG:
                raise ValueError(f"tag {BOUNDARY_TAG!r} is reserved and derived")
            arr = np.array(pairs).reshape(-1, 2)
            if len(arr) and not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(f"tag {name!r}: edges must be integer node pairs")
            arr = np.unique(np.sort(arr.astype(np.intp), axis=1), axis=0)
            norm_tags[name] = _readonly(arr)
        object.__setattr__(self, "tags", MappingProxyType(norm_tags))
        self._validate()

    # -- validation ------------------------------------------------------------------

    def _validate(self) -> None:
        n, tris = len(self.nodes), self.triangles
        if np.bincount(tris.ravel(), minlength=n).min() == 0:
            raise ValueError("every node must belong to a triangle")
        if (
            np.any(tris[:, 0] == tris[:, 1])
            or np.any(tris[:, 1] == tris[:, 2])
            or np.any(tris[:, 0] == tris[:, 2])
        ):
            raise ValueError("a triangle repeats a node")
        p = self.nodes[tris]
        e = np.roll(p, -1, axis=1) - p  # local edge k: vertex k -> k+1
        cross = e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]
        if np.any(cross <= 0):
            bad = int(np.flatnonzero(cross <= 0)[0])
            raise ValueError(f"triangle {bad} is not counter-clockwise")
        longest = (e**2).sum(axis=2).max(axis=1)
        if np.any(cross / longest <= MIN_SHAPE):
            bad = int(np.flatnonzero(cross / longest <= MIN_SHAPE)[0])
            raise ValueError(f"triangle {bad} is degenerate")

        half = np.stack([tris, np.roll(tris, -1, axis=1)], axis=2).reshape(-1, 2)
        uniq, counts = np.unique(half, axis=0, return_counts=True)
        if np.any(counts > 1):
            i, j = uniq[counts > 1][0]
            raise ValueError(
                f"directed edge ({i}, {j}) occurs twice: triangles overlap or are inconsistently "
                "oriented"
            )
        bnd = self.edges[self.boundary_edges]
        on_boundary = np.zeros(n, dtype=bool)
        on_boundary[bnd.ravel()] = True
        # interior angle sums
        v = np.roll(p, 1, axis=1) - p  # to the previous vertex; e is to the next one
        ang = np.arctan2(np.abs(v[..., 0] * e[..., 1] - v[..., 1] * e[..., 0]), (v * e).sum(axis=2))
        sums = np.bincount(tris.ravel(), weights=ang.ravel(), minlength=n)
        interior = ~on_boundary
        if np.any(np.abs(sums[interior] - 2 * np.pi) > _ANGLE_TOL):
            bad = int(np.flatnonzero(interior & (np.abs(sums - 2 * np.pi) > _ANGLE_TOL))[0])
            raise ValueError(f"angles around interior node {bad} do not sum to 2 pi")
        segs = shapely.multilinestrings(shapely.linestrings(self.nodes[bnd]))
        if len(shapely.get_parts(shapely.node(segs))) != len(bnd):
            raise ValueError("boundary edges cross or overlap (hanging node or folded mesh)")
        degree = np.bincount(bnd.ravel(), minlength=n)
        if np.any(degree[on_boundary] != 2):
            bad = int(np.flatnonzero(on_boundary & (degree != 2))[0])
            raise ValueError(f"the boundary pinches at node {bad} (touches itself)")
        inner = self.edge_triangles[(self.edge_triangles >= 0).all(axis=1)]
        adj = scipy.sparse.coo_matrix(
            (np.ones(len(inner)), (inner[:, 0], inner[:, 1])), shape=(len(tris), len(tris))
        )
        n_parts, _ = scipy.sparse.csgraph.connected_components(adj, directed=False)
        if n_parts != 1:
            raise ValueError(f"the mesh falls apart into {n_parts} disconnected pieces")

        for name, pairs in self.tags.items():
            if len(pairs) and np.any(self._edge_index(pairs) < 0):
                raise ValueError(f"tag {name!r} refers to edges that are not in the mesh")

    # -- derived topology ------------------------------------------------------------

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_triangles(self) -> int:
        return len(self.triangles)

    @cached_property
    def _edge_data(self) -> tuple[EdgeArray, NDArray[np.intp], NDArray[np.intp]]:
        tris = self.triangles
        half = np.stack([tris, np.roll(tris, -1, axis=1)], axis=2).reshape(-1, 2)
        und = np.sort(half, axis=1)
        edges, inverse = np.unique(und, axis=0, return_inverse=True)
        inverse = inverse.ravel().astype(np.intp)
        tri_edges = inverse.reshape(-1, 3)
        edge_tris = np.full((len(edges), 2), -1, dtype=np.intp)
        forward = half[:, 0] < half[:, 1]  # half-edge i -> j with i < j: triangle on the left
        tri_of_half = np.repeat(np.arange(len(tris), dtype=np.intp), 3)
        edge_tris[inverse[forward], 0] = tri_of_half[forward]
        edge_tris[inverse[~forward], 1] = tri_of_half[~forward]
        return _readonly(edges.astype(np.intp)), _readonly(tri_edges), _readonly(edge_tris)

    @property
    def edges(self) -> EdgeArray:
        """``(E, 2)`` unique undirected edges ``(i, j)``, ``i < j``, sorted."""
        return self._edge_data[0]

    @property
    def triangle_edges(self) -> NDArray[np.intp]:
        """``(M, 3)`` edge index of local edge ``k`` (vertex ``k`` to ``k + 1``)."""
        return self._edge_data[1]

    @property
    def edge_triangles(self) -> NDArray[np.intp]:
        """``(E, 2)`` triangles left and right of edge ``i -> j`` (``-1``: none)."""
        return self._edge_data[2]

    @cached_property
    def boundary_edges(self) -> NDArray[np.intp]:
        """Indices into :attr:`edges` of the domain boundary edges."""
        return _readonly(np.flatnonzero((self.edge_triangles < 0).any(axis=1)).astype(np.intp))

    @cached_property
    def boundary_nodes(self) -> NDArray[np.intp]:
        """Sorted indices of nodes on the domain boundary."""
        return _readonly(np.unique(self.edges[self.boundary_edges]).astype(np.intp))

    @cached_property
    def boundary_loops(self) -> tuple[NDArray[np.intp], ...]:
        """The boundary as closed node loops (no repeated end), each oriented with the
        domain on its left (outer ring CCW, holes CW): exactly one loop has positive
        signed area. Deterministic order: by smallest node index in the loop."""
        e = self.edges[self.boundary_edges]
        left_is_inside = self.edge_triangles[self.boundary_edges, 0] >= 0
        directed = np.where(left_is_inside[:, None], e, e[:, ::-1])
        nxt: dict[int, list[int]] = {}
        for a, b in directed.tolist():
            nxt.setdefault(a, []).append(b)
        for succ in nxt.values():
            succ.sort()
        loops = []
        remaining = sum(len(s) for s in nxt.values())
        while remaining:
            start = min(a for a, s in nxt.items() if s)
            loop = [start]
            cur = nxt[start].pop(0)
            remaining -= 1
            while cur != start:
                loop.append(cur)
                cur = nxt[cur].pop(0)
                remaining -= 1
            loops.append(_readonly(np.array(loop, dtype=np.intp)))
        return tuple(sorted(loops, key=lambda lp: int(lp.min())))

    @cached_property
    def triangle_areas(self) -> NDArray[np.float64]:
        """``(M,)`` areas in square metres."""
        p = self.nodes[self.triangles]
        a = p[:, 1] - p[:, 0]
        b = p[:, 2] - p[:, 0]
        return _readonly(0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))

    @property
    def area(self) -> float:
        """Total area of the meshed domain in square metres."""
        return float(self.triangle_areas.sum())

    @cached_property
    def centroids(self) -> Points:
        """``(M, 2)`` triangle centroids."""
        return _readonly(self.nodes[self.triangles].mean(axis=1))

    @cached_property
    def edge_lengths(self) -> NDArray[np.float64]:
        """``(E,)`` edge lengths in metres, aligned with :attr:`edges`."""
        d = self.nodes[self.edges[:, 1]] - self.nodes[self.edges[:, 0]]
        return _readonly(np.hypot(d[:, 0], d[:, 1]))

    @property
    def median_edge_length(self) -> float:
        """A typical mesh spacing in metres (used for default tolerances)."""
        return float(np.median(self.edge_lengths))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)``."""
        lo = self.nodes.min(axis=0)
        hi = self.nodes.max(axis=0)
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])

    # -- tags ------------------------------------------------------------------------

    @property
    def tag_names(self) -> tuple[str, ...]:
        """Every tag including :data:`BOUNDARY_TAG`, sorted."""
        return tuple(sorted({*self.tags, BOUNDARY_TAG}))

    def tag_edges(self, tag: str) -> EdgeArray:
        """``(k, 2)`` node pairs of the edges tagged ``tag`` (sorted, ``i < j``)."""
        if tag == BOUNDARY_TAG:
            return self.edges[self.boundary_edges]
        try:
            return self.tags[tag]
        except KeyError:
            raise KeyError(f"no tag {tag!r}; have {list(self.tag_names)}") from None

    def tag_edge_ids(self, tag: str) -> NDArray[np.intp]:
        """Indices into :attr:`edges` of the edges tagged ``tag``, sorted."""
        if tag == BOUNDARY_TAG:
            return self.boundary_edges
        return self._edge_index(self.tag_edges(tag))

    def _edge_index(self, pairs: EdgeArray) -> NDArray[np.intp]:
        """Edge index of each sorted node pair, ``-1`` if not an edge."""
        n = np.int64(self.n_nodes)
        keys = self.edges[:, 0].astype(np.int64) * n + self.edges[:, 1]
        q = pairs[:, 0].astype(np.int64) * n + pairs[:, 1]
        pos = np.searchsorted(keys, q)
        pos = np.minimum(pos, len(keys) - 1)
        out: NDArray[np.intp] = np.where(keys[pos] == q, pos, -1).astype(np.intp)
        return out

    def with_tags(self, tags: Mapping[str, ArrayLike]) -> Mesh:
        """A copy with ``tags`` added (replacing tags of the same name)."""
        merged: dict[str, Any] = {**self.tags, **tags}
        return Mesh(self.nodes, self.triangles, merged, self.crs)

    # -- spatial queries ---------------------------------------------------------------

    @cached_property
    def triangle_tree(self) -> Any:
        """A shapely ``STRtree`` over the triangles (item ``i`` is triangle ``i``)."""
        return shapely.STRtree(shapely.polygons(self.nodes[self.triangles]))

    @cached_property
    def _node_tree(self) -> cKDTree:
        return cKDTree(self.nodes)

    def locate(self, points: ArrayLike) -> NDArray[np.intp]:
        """Index of the triangle containing each point, ``-1`` outside the mesh."""
        return self.barycentric(points)[0]

    def barycentric(self, points: ArrayLike) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """Containing triangle and barycentric coordinates ``(n, 3)`` of each point.

        A point on a shared edge or node goes to the lowest-indexed containing triangle,
        so results are deterministic. A point within :attr:`locate_tol` metres of a
        triangle counts as inside it (so points on the boundary computed in floating point
        are never lost; their coordinates may then be very slightly negative). Outside
        points get triangle ``-1`` and NaN coordinates. Vectorised (STRtree bounding-box
        candidates, then exact barycentric tests).
        """
        pts = as_points(points)
        tri = np.full(len(pts), -1, dtype=np.intp)
        bary = np.full((len(pts), 3), np.nan)
        if len(pts) == 0:
            return tri, bary
        atol = self.locate_tol
        boxes = shapely.box(pts[:, 0] - atol, pts[:, 1] - atol, pts[:, 0] + atol, pts[:, 1] + atol)
        qi, ti = self.triangle_tree.query(boxes)
        if len(qi) == 0:
            return tri, bary
        corners = self.nodes[self.triangles[ti]]
        lam = _barycentric(corners, pts[qi])
        # lambda_k is the distance to the opposite edge over the altitude: compare in metres
        opposite = np.roll(corners, -1, axis=1) - np.roll(corners, 1, axis=1)
        altitude = 2.0 * self.triangle_areas[ti][:, None] / np.hypot(*np.moveaxis(opposite, 2, 0))
        ok = (lam * altitude).min(axis=1) >= -atol
        qi, ti, lam = qi[ok], ti[ok], lam[ok]
        order = np.lexsort((ti, qi))
        qi, ti, lam = qi[order], ti[order], lam[order]
        first = np.ones(len(qi), dtype=bool)
        first[1:] = qi[1:] != qi[:-1]
        tri[qi[first]] = ti[first]
        bary[qi[first]] = lam[first]
        return tri, bary

    @cached_property
    def locate_tol(self) -> float:
        """Distance (metres) within which a point still belongs to a triangle:
        ``LOCATE_REL_TOL`` times the larger side of the mesh's bounding box."""
        return LOCATE_REL_TOL * float(np.ptp(self.nodes, axis=0).max())

    def nearest_node(self, points: ArrayLike) -> NDArray[np.intp]:
        """Index of the nearest node to each point (ties: lowest index)."""
        pts = as_points(points)
        _, idx = self._node_tree.query(pts)
        out: NDArray[np.intp] = np.asarray(idx, dtype=np.intp)
        return out


def _barycentric(tri_pts: NDArray[np.float64], pts: Points) -> NDArray[np.float64]:
    """Barycentric coordinates of ``pts[k]`` in triangle ``tri_pts[k]`` (shape (k, 3, 2))."""
    v0 = tri_pts[:, 0]
    e1 = tri_pts[:, 1] - v0
    e2 = tri_pts[:, 2] - v0
    d = pts - v0
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    l1 = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / det
    l2 = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / det
    return np.column_stack([1.0 - l1 - l2, l1, l2])


# --------------------------------------------------------------------- conformance


class NonConformingMeshError(ValueError):
    """A mesh does not honour the :class:`MeshSpec` it was generated from."""


def check_conforms(
    mesh: Mesh,
    spec: MeshSpec,
    *,
    constraints: bool = True,
    atol: float | None = None,
    rtol: float = 1e-9,
) -> None:
    """Raise :class:`NonConformingMeshError` unless ``mesh`` honours ``spec``.

    Checked (lengths compared with tolerance ``atol``, default ``rtol`` times the domain
    size; areas with relative ``rtol * 1e3``):

    - boundary: every domain-ring vertex is a mesh node, every boundary edge lies on the
      domain boundary, and the mesh area equals the domain area;
    - constraints (if ``constraints``): every constraint vertex is a mesh node, every edge
      tagged with a constraint's tag lies on some curve with that tag, and the tagged
      edges' total length equals the total length of the curves with that tag.
    """
    scale = float(np.ptp(spec.outer, axis=0).max())
    tol = rtol * scale if atol is None else atol

    def require_nodes(vertices: Points, what: str) -> None:
        dist, _ = mesh._node_tree.query(vertices)
        if np.any(dist > tol):
            k = int(np.argmax(dist))
            raise NonConformingMeshError(f"{what} vertex {tuple(vertices[k])} is not a mesh node")

    def require_on(edges: EdgeArray, geom: Any, what: str) -> None:
        if not len(edges):
            return
        mids = mesh.nodes[edges].mean(axis=1)
        far = shapely.distance(shapely.points(mids), geom) > tol
        far |= shapely.distance(shapely.points(mesh.nodes[edges[:, 0]]), geom) > tol
        far |= shapely.distance(shapely.points(mesh.nodes[edges[:, 1]]), geom) > tol
        if np.any(far):
            k = int(np.flatnonzero(far)[0])
            raise NonConformingMeshError(f"{what}: edge {tuple(edges[k])} is off the curve")

    for i, ring in enumerate((spec.outer, *spec.holes)):
        require_nodes(ring, "domain" if i == 0 else f"hole {i - 1}")
    require_on(mesh.tag_edges(BOUNDARY_TAG), spec.polygon.boundary, "boundary")
    if abs(mesh.area - spec.polygon.area) > rtol * 1e3 * spec.polygon.area:
        raise NonConformingMeshError(f"mesh area {mesh.area} != domain area {spec.polygon.area}")

    if not constraints:
        return
    for tag in spec.constraint_tags:
        curves = [c for c in spec.constraints if c.tag == tag]
        for c in curves:
            require_nodes(c.points, f"constraint {tag!r}")
        if tag not in mesh.tags:
            raise NonConformingMeshError(f"mesh has no tag {tag!r}")
        edges = mesh.tags[tag]
        require_on(edges, shapely.union_all([c.geometry for c in curves]), f"tag {tag!r}")
        want = sum(float(shapely.length(c.geometry)) for c in curves)
        got = float(mesh.edge_lengths[mesh._edge_index(edges)].sum())
        if abs(got - want) > max(tol, rtol * 1e3 * want):
            raise NonConformingMeshError(f"tag {tag!r}: tagged length {got} != curve length {want}")


# ----------------------------------------------------------------------- helpers

type Diagonal = Literal["right", "left", "alternate"]


def rectangle_mesh(
    bounds: tuple[float, float, float, float],
    nx: int,
    ny: int,
    *,
    diagonal: Diagonal = "alternate",
    crs: str | None = None,
) -> Mesh:
    """A structured mesh of the rectangle ``(xmin, ymin, xmax, ymax)``.

    ``nx * ny`` rectangular cells, each split into two triangles: ``"right"`` along the
    lower-left/upper-right diagonal, ``"left"`` along the other, ``"alternate"`` in a
    checkerboard (more isotropic). Node ``(i, j)`` (column ``i``, row ``j``) has index
    ``j * (nx + 1) + i``. No tags besides the derived boundary.
    """
    x0, y0, x1, y1 = bounds
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"bounds must be (xmin, ymin, xmax, ymax), got {bounds}")
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be at least 1")
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    gx, gy = np.meshgrid(xs, ys)
    nodes = np.column_stack([gx.ravel(), gy.ravel()])
    gi, gj = np.meshgrid(np.arange(nx), np.arange(ny))
    i, j = gi.ravel(), gj.ravel()
    a = j * (nx + 1) + i  # lower left
    b = a + 1  # lower right
    c = a + nx + 2  # upper right
    d = a + nx + 1  # upper left
    if diagonal == "right":
        use_right = np.ones(len(a), dtype=bool)
    elif diagonal == "left":
        use_right = np.zeros(len(a), dtype=bool)
    elif diagonal == "alternate":
        use_right = (i + j) % 2 == 0
    else:
        raise ValueError(f"unknown diagonal {diagonal!r}")
    t1 = np.where(use_right[:, None], np.column_stack([a, b, c]), np.column_stack([a, b, d]))
    t2 = np.where(use_right[:, None], np.column_stack([a, c, d]), np.column_stack([b, c, d]))
    tris = np.concatenate([t1, t2]).astype(np.intp)
    return Mesh(nodes, tris, crs=crs)
