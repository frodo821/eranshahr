"""The data contract between eranshahr and mesh generators: :class:`MeshSpec` in,
:class:`Mesh` out.

Coordinates are planar projected metres (``x`` east, ``y`` north); see
``eranshahr.space.projection``. A :class:`Mesh` may instead live on the sphere (G1,
``docs/global.md`` §2.3): unit-vector nodes ``(N, 3)`` and chord ("flat") triangles, on a
closed sphere or a patch of it. The mesh covers the whole study domain, sea included:
land and sea are a *field* on the mesh, not a property of it, so that sea routes exist.

``MeshSpec`` says *what* to mesh: a domain polygon, curves the mesh must follow
(coasts, rivers, ridges), and how fine to mesh where. ``Mesh`` is the result: nodes,
counter-clockwise triangles, and named sets of edges (tags) recording which edges lie on
which constraint. Both types validate their invariants on construction, so code holding
one can rely on them.
"""

from __future__ import annotations

import hashlib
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
from eranshahr.space.chart import GnomonicChart
from eranshahr.space.sphere import R_Q, central_angle, spherical_triangle_area

__all__ = [
    "BOUNDARY_TAG",
    "ConstraintCurve",
    "Geometry",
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

type Geometry = Literal["plane", "sphere"]
"""Where a mesh lives: the plane (nodes ``(N, 2)`` metres) or the sphere (unit vectors
``(N, 3)``, lengths and areas on a sphere of radius ``Mesh.radius``)."""

SPHERE_NORM_TOL: Final = 1e-9
"""Sphere nodes must have unit length within this (they are then normalised exactly)."""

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

    **Sphere meshes** (``geometry="sphere"``; G1, ``docs/global.md`` §2.3): ``nodes`` are
    unit vectors ``(N, 3)``, triangles are the flat ("chord") triangles between them,
    ``radius`` (metres, default the authalic radius :data:`~eranshahr.space.sphere.R_Q`)
    scales lengths and areas. Invariants instead of the planar ones:

    - every triangle is counter-clockwise seen from outside
      (``((b - a) × (c - a)) · (a + b + c) > 0``) and not degenerate (``MIN_SHAPE`` with
      chord lengths);
    - each directed edge occurs at most once (as above);
    - around each interior node the triangles' angles *at that node in the gnomonic chart
      tangent there* (the spherical angles) sum to ``2 pi``: no fold or wrap;
    - a closed sphere (no boundary edges) has Euler characteristic ``V - E + F = 2``; a
      **patch** (with a boundary) is checked as a planar mesh is, after mapping its
      boundary to a gnomonic chart (``chart``, or one tangent at the mean node): one outer
      loop plus holes, no crossings, no pinches;
    - one edge-connected piece; tags as above.

    ``triangle_areas`` are spherical (geodesic triangle) areas; the flat areas are
    ``chord_areas`` and ``area_correction`` is ``σ_T`` = spherical / flat, which the FEM
    matrices and the cut integrals multiply in (so ``Σ mass = 4 pi R²`` on a closed sphere).
    ``edge_lengths`` are great-circle lengths. A patch may carry ``chart``: the gnomonic
    chart whose plane is its planar working coordinate system (:attr:`xy`: features,
    layers sampled at points, the routing graph's coordinates); point queries
    (``locate``, ``barycentric``, ``nearest_node``) accept unit vectors ``(n, 3)`` or, with a
    chart, plane points ``(n, 2)``. A point's P1 value is the linear interpolant at its
    central projection onto the triangle's plane.

    Edge conventions: ``edges`` lists each undirected edge once as ``(i, j)`` with
    ``i < j``, sorted. Local edge ``k`` of a triangle joins its local vertices ``k`` and
    ``(k + 1) % 3``. ``edge_triangles[e] = (left, right)``: the triangle to the left of the
    directed edge ``i -> j`` and the one to its right, ``-1`` where there is none.
    """

    nodes: Points
    triangles: NDArray[np.intp]
    tags: Mapping[str, EdgeArray]
    crs: str | None
    geometry: Geometry
    radius: float
    chart: GnomonicChart | None

    def __init__(
        self,
        nodes: ArrayLike,
        triangles: ArrayLike,
        tags: Mapping[str, ArrayLike] | None = None,
        crs: str | None = None,
        *,
        geometry: Geometry | None = None,
        radius: float = R_Q,
        chart: GnomonicChart | None = None,
    ) -> None:
        object.__setattr__(self, "crs", crs)
        nodes = np.array(nodes, dtype=np.float64)
        tris = np.array(triangles)
        if geometry is None:
            geometry = "sphere" if nodes.ndim == 2 and nodes.shape[1] == 3 else "plane"
        if geometry not in ("plane", "sphere"):
            raise ValueError(f"geometry must be 'plane' or 'sphere', got {geometry!r}")
        object.__setattr__(self, "geometry", geometry)
        object.__setattr__(self, "radius", float(radius) if geometry == "sphere" else 1.0)
        object.__setattr__(self, "chart", chart if geometry == "sphere" else None)
        if geometry == "plane" and chart is not None:
            raise ValueError("only a sphere mesh has a chart")
        want = 3 if geometry == "sphere" else 2
        if nodes.ndim != 2 or nodes.shape[1] != want:
            raise ValueError(f"nodes must have shape (N, {want}), got {nodes.shape}")
        if geometry == "sphere":
            if not (np.isfinite(radius) and radius > 0):
                raise ValueError(f"radius must be positive and finite, got {radius}")
            if not np.all(np.isfinite(nodes)):
                raise ValueError("node coordinates must be finite")
            norm = np.linalg.norm(nodes, axis=1)
            if np.any(np.abs(norm - 1.0) > SPHERE_NORM_TOL):
                raise ValueError("sphere nodes must be unit vectors")
            nodes = np.asarray(nodes / norm[:, None], dtype=np.float64)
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
        if geometry == "sphere":
            self._validate_sphere()
        else:
            self._validate()

    @property
    def is_sphere(self) -> bool:
        return self.geometry == "sphere"

    # -- validation ------------------------------------------------------------------

    def _validate_common(self) -> None:
        n, tris = len(self.nodes), self.triangles
        if np.bincount(tris.ravel(), minlength=n).min() == 0:
            raise ValueError("every node must belong to a triangle")
        if (
            np.any(tris[:, 0] == tris[:, 1])
            or np.any(tris[:, 1] == tris[:, 2])
            or np.any(tris[:, 0] == tris[:, 2])
        ):
            raise ValueError("a triangle repeats a node")

    def _check_directed_edges(self) -> None:
        tris = self.triangles
        half = np.stack([tris, np.roll(tris, -1, axis=1)], axis=2).reshape(-1, 2)
        uniq, counts = np.unique(half, axis=0, return_counts=True)
        if np.any(counts > 1):
            i, j = uniq[counts > 1][0]
            raise ValueError(
                f"directed edge ({i}, {j}) occurs twice: triangles overlap or are inconsistently "
                "oriented"
            )

    def _check_connected_and_tags(self) -> None:
        tris = self.triangles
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

    def _validate_sphere(self) -> None:
        self._validate_common()
        n, tris = len(self.nodes), self.triangles
        p = self.nodes[tris]  # (M, 3, 3)
        a, b, c = p[:, 0], p[:, 1], p[:, 2]
        cross = np.cross(b - a, c - a)
        outward = np.einsum("ij,ij->i", cross, a + b + c)
        if np.any(outward <= 0):
            bad = int(np.flatnonzero(outward <= 0)[0])
            raise ValueError(f"triangle {bad} is not counter-clockwise seen from outside")
        e = np.roll(p, -1, axis=1) - p
        longest = (e**2).sum(axis=2).max(axis=1)
        shape = np.linalg.norm(cross, axis=1) / longest
        if np.any(shape <= MIN_SHAPE):
            bad = int(np.flatnonzero(shape <= MIN_SHAPE)[0])
            raise ValueError(f"triangle {bad} is degenerate")
        self._check_directed_edges()
        on_boundary = np.zeros(n, dtype=bool)
        bnd = self.edges[self.boundary_edges]
        on_boundary[bnd.ravel()] = True
        # spherical angles at each corner: between the tangent directions to the neighbours
        nxt = np.roll(p, -1, axis=1)
        prv = np.roll(p, 1, axis=1)
        t1 = nxt - np.einsum("mki,mki->mk", nxt, p)[..., None] * p
        t0 = prv - np.einsum("mki,mki->mk", prv, p)[..., None] * p
        ang = np.arctan2(np.linalg.norm(np.cross(t1, t0), axis=2), np.einsum("mki,mki->mk", t1, t0))
        sums = np.bincount(tris.ravel(), weights=ang.ravel(), minlength=n)
        interior = ~on_boundary
        if np.any(np.abs(sums[interior] - 2 * np.pi) > _ANGLE_TOL):
            bad = int(np.flatnonzero(interior & (np.abs(sums - 2 * np.pi) > _ANGLE_TOL))[0])
            raise ValueError(f"angles around interior node {bad} do not sum to 2 pi")
        if len(bnd) == 0:
            euler = n - len(self.edges) + len(tris)
            if euler != 2:
                raise ValueError(f"a closed sphere mesh needs V - E + F = 2, got {euler}")
        else:
            chart = self.chart or self._patch_chart()
            if not np.all(chart.covers(self.nodes)):
                raise ValueError(f"the patch is not covered by its chart {chart.key!r}")
            xy = chart.to_plane(self.nodes)
            segs = shapely.multilinestrings(shapely.linestrings(xy[bnd]))
            if len(shapely.get_parts(shapely.node(segs))) != len(bnd):
                raise ValueError("boundary edges cross or overlap (hanging node or folded mesh)")
            degree = np.bincount(bnd.ravel(), minlength=n)
            if np.any(degree[on_boundary] != 2):
                bad = int(np.flatnonzero(on_boundary & (degree != 2))[0])
                raise ValueError(f"the boundary pinches at node {bad} (touches itself)")
        self._check_connected_and_tags()

    def _patch_chart(self) -> GnomonicChart:
        """A gnomonic chart tangent at the patch's mean node direction."""
        mean = self.nodes.mean(axis=0)
        if float(np.linalg.norm(mean)) < 1e-9:
            raise ValueError("the patch has no mean direction (wider than a hemisphere)")
        return GnomonicChart.at(mean, radius=self.radius)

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
    def fingerprint(self) -> str:
        """A digest of what makes node ``i`` of two meshes the same place: the geometry,
        radius and CRS, the node coordinates in their order and the triangles (16 hex
        digits of SHA-256). Fields of two runs compare node by node only if equal."""
        h = hashlib.sha256()
        h.update(f"{self.geometry}|{self.radius!r}|{self.crs}|".encode())
        h.update(np.ascontiguousarray(self.nodes, dtype="<f8").tobytes())
        h.update(np.ascontiguousarray(self.triangles, dtype="<i8").tobytes())
        return h.hexdigest()[:16]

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
    def domain_polygon(self) -> Any:
        """The domain as a shapely polygon in :attr:`xy` (the outer boundary loop, the
        holes as interiors). Plane meshes and sphere patches only."""
        loops = [self.xy[lp] for lp in self.boundary_loops]
        if not loops:
            raise ValueError("a closed mesh has no domain polygon")
        signed = [
            0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
            for p in loops
        ]
        k = int(np.argmax(signed))
        return shapely.Polygon(loops[k], [p for i, p in enumerate(loops) if i != k])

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
        """``(M,)`` areas in square metres (sphere: of the geodesic triangles)."""
        p = self.nodes[self.triangles]
        if self.is_sphere:
            omega = spherical_triangle_area(p[:, 0], p[:, 1], p[:, 2])
            return _readonly(self.radius**2 * omega)
        a = p[:, 1] - p[:, 0]
        b = p[:, 2] - p[:, 0]
        return _readonly(0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))

    @cached_property
    def chord_areas(self) -> NDArray[np.float64]:
        """``(M,)`` areas (m²) of the flat triangles (sphere: chord triangles scaled by
        ``radius``; plane: :attr:`triangle_areas`)."""
        if not self.is_sphere:
            return self.triangle_areas
        p = self.nodes[self.triangles] * self.radius
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        return _readonly(0.5 * np.linalg.norm(cross, axis=1))

    @cached_property
    def area_correction(self) -> NDArray[np.float64]:
        """``σ_T`` per triangle: spherical over flat area (1 on a plane mesh)."""
        if not self.is_sphere:
            return _readonly(np.ones(self.n_triangles))
        return _readonly(self.triangle_areas / self.chord_areas)

    @cached_property
    def triangle_normals(self) -> NDArray[np.float64]:
        """``(M, 3)`` outward unit normals of the flat triangles (sphere meshes only)."""
        if not self.is_sphere:
            raise ValueError("a plane mesh has no 3-D triangle normals")
        p = self.nodes[self.triangles]
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        return _readonly(cross / np.linalg.norm(cross, axis=1)[:, None])

    @cached_property
    def xy(self) -> Points:
        """The planar working coordinates of the nodes ``(N, 2)``, metres: ``nodes`` itself
        (the same object) on a plane mesh; on a sphere patch, ``chart.to_plane(nodes)``.
        ``ValueError`` for a sphere mesh without a chart (a global mesh has no plane)."""
        if not self.is_sphere:
            return self.nodes
        if self.chart is None:
            raise ValueError("a sphere mesh without a chart has no planar coordinates")
        return _readonly(np.asarray(self.chart.to_plane(self.nodes), dtype=np.float64))

    @property
    def sample_points(self) -> NDArray[np.float64]:
        """Where layers are sampled to get nodal values: :attr:`xy` on a plane mesh (that
        is, ``nodes``, the same object) or a sphere patch with a chart; the unit vectors
        ``nodes`` on a global sphere mesh. Systems pass this array (by identity) so mesh
        layers take their nodal fast path."""
        if self.is_sphere and self.chart is None:
            return self.nodes
        return self.xy

    @cached_property
    def positions(self) -> NDArray[np.float64]:
        """Node positions in metres in the embedding space: ``nodes`` (plane, the same
        object) or ``radius * nodes`` (sphere, ``(N, 3)``). Euclidean distances between
        them are true distances (plane) or chords (sphere; within 1e-5 relative of the
        great-circle length at 100 km)."""
        if not self.is_sphere:
            return self.nodes
        return _readonly(self.radius * self.nodes)

    @property
    def area(self) -> float:
        """Total area of the meshed domain in square metres."""
        return float(self.triangle_areas.sum())

    @cached_property
    def centroids(self) -> Points:
        """``(M, 2)`` triangle centroids (sphere: ``(M, 3)`` unit vectors, the
        normalised vertex means)."""
        c = self.nodes[self.triangles].mean(axis=1)
        if self.is_sphere:
            c = c / np.linalg.norm(c, axis=1)[:, None]
        return _readonly(c)

    @cached_property
    def edge_lengths(self) -> NDArray[np.float64]:
        """``(E,)`` edge lengths in metres, aligned with :attr:`edges` (sphere:
        great-circle lengths)."""
        if self.is_sphere:
            a, b = self.nodes[self.edges[:, 0]], self.nodes[self.edges[:, 1]]
            return _readonly(self.radius * central_angle(a, b))
        d = self.nodes[self.edges[:, 1]] - self.nodes[self.edges[:, 0]]
        return _readonly(np.hypot(d[:, 0], d[:, 1]))

    @property
    def median_edge_length(self) -> float:
        """A typical mesh spacing in metres (used for default tolerances)."""
        return float(np.median(self.edge_lengths))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)`` (of :attr:`xy` on a sphere patch)."""
        lo = self.xy.min(axis=0)
        hi = self.xy.max(axis=0)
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
        if self.is_sphere:
            return Mesh(
                self.nodes,
                self.triangles,
                merged,
                self.crs,
                geometry="sphere",
                radius=self.radius,
                chart=self.chart,
            )
        return Mesh(self.nodes, self.triangles, merged, self.crs)

    # -- spatial queries ---------------------------------------------------------------

    @cached_property
    def triangle_tree(self) -> Any:
        """A shapely ``STRtree`` over the triangles (item ``i`` is triangle ``i``); on a
        sphere patch, over their (straight-edged) images in :attr:`xy`."""
        return shapely.STRtree(shapely.polygons(self.xy[self.triangles]))

    @cached_property
    def _node_tree(self) -> cKDTree:
        return cKDTree(self.nodes)

    @cached_property
    def _centroid_tree(self) -> cKDTree:
        return cKDTree(self.centroids)

    @cached_property
    def _max_circumradius(self) -> float:
        """Largest distance (unit sphere) from a triangle's centroid to its corners."""
        p = self.nodes[self.triangles]
        return float(np.linalg.norm(p - self.centroids[:, None, :], axis=2).max())

    def to_sphere(self, points: ArrayLike) -> NDArray[np.float64]:
        """Query points as unit vectors ``(n, 3)``: given as such, or (sphere patch with a
        chart) as plane points ``(n, 2)`` mapped with ``chart.from_plane``."""
        if not self.is_sphere:
            raise ValueError("a plane mesh has no sphere points")
        arr = np.asarray(points, dtype=np.float64)
        if arr.ndim == 1 and arr.shape in ((2,), (3,)):
            arr = arr.reshape(1, -1)
        if arr.ndim == 2 and arr.shape[1] == 2:
            if self.chart is None:
                raise ValueError("plane points need a sphere mesh with a chart")
            out: NDArray[np.float64] = self.chart.from_plane(arr)
            return out
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"points must have shape (n, 3) or (n, 2), got {arr.shape}")
        norm = np.linalg.norm(arr, axis=1)
        out = arr / np.where(norm > 0, norm, 1.0)[:, None]
        return out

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

        Sphere meshes: points are unit vectors (or plane points of the chart); the
        coordinates are those of the point's central projection onto the triangle's plane
        (normalised triple products).
        """
        if self.is_sphere:
            return self._sphere_barycentric(self.to_sphere(points))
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

    def _sphere_candidates(
        self, u: NDArray[np.float64]
    ) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        """Candidate (point, triangle) pairs: by the plane STRtree of a patch's chart, else
        by the centroid k-d tree."""
        atol = self.locate_tol
        if self.chart is not None:
            inside = self.chart.covers(u)
            idx = np.flatnonzero(inside)
            if len(idx) == 0:
                return np.zeros(0, np.intp), np.zeros(0, np.intp)
            xy = self.chart.to_plane(u[idx])
            pad = 4.0 * atol * self.chart.scale(xy)[:, 1]
            boxes = shapely.box(xy[:, 0] - pad, xy[:, 1] - pad, xy[:, 0] + pad, xy[:, 1] + pad)
            qi, ti = self.triangle_tree.query(boxes)
            return idx[np.asarray(qi, dtype=np.intp)], np.asarray(ti, dtype=np.intp)
        reach = self._max_circumradius + atol / self.radius
        cand = self._centroid_tree.query_ball_point(u, reach)
        lengths = np.fromiter((len(c) for c in cand), dtype=np.intp, count=len(u))
        qi = np.repeat(np.arange(len(u), dtype=np.intp), lengths)
        ti = np.fromiter((t for c in cand for t in c), dtype=np.intp, count=int(lengths.sum()))
        return qi, ti

    def _sphere_barycentric(
        self, u: NDArray[np.float64]
    ) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        tri = np.full(len(u), -1, dtype=np.intp)
        bary = np.full((len(u), 3), np.nan)
        chunk = 50_000
        for start in range(0, len(u), chunk):
            sl = slice(start, start + chunk)
            t, b = self._sphere_barycentric_chunk(u[sl])
            tri[sl], bary[sl] = t, b
        return tri, bary

    def _sphere_barycentric_chunk(
        self, u: NDArray[np.float64]
    ) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        tri = np.full(len(u), -1, dtype=np.intp)
        bary = np.full((len(u), 3), np.nan)
        if len(u) == 0:
            return tri, bary
        qi, ti = self._sphere_candidates(u)
        if len(qi) == 0:
            return tri, bary
        p = self.nodes[self.triangles[ti]]  # (K, 3, 3)
        q = u[qi]
        d0 = np.einsum("ki,ki->k", q, np.cross(p[:, 1], p[:, 2]))
        d1 = np.einsum("ki,ki->k", p[:, 0], np.cross(q, p[:, 2]))
        d2 = np.einsum("ki,ki->k", p[:, 0], np.cross(p[:, 1], q))
        total = d0 + d1 + d2
        front = total > 0
        lam = np.column_stack([d0, d1, d2]) / np.where(front, total, 1.0)[:, None]
        # compare in metres: lambda_k times the altitude over edge k of the flat triangle
        opposite = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
        altitude = (
            2.0 * self.chord_areas[ti][:, None] / (self.radius * np.linalg.norm(opposite, axis=2))
        )
        ok = front & ((lam * altitude).min(axis=1) >= -self.locate_tol)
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
        ``LOCATE_REL_TOL`` times the larger side of the mesh's bounding box (sphere: of
        the nodes' 3-D bounding box times ``radius``)."""
        if self.is_sphere:
            return LOCATE_REL_TOL * self.radius * float(np.ptp(self.nodes, axis=0).max())
        return LOCATE_REL_TOL * float(np.ptp(self.nodes, axis=0).max())

    def nearest_node(self, points: ArrayLike) -> NDArray[np.intp]:
        """Index of the nearest node to each point (ties: lowest index). Sphere: by
        chord (equivalently great-circle) distance; points as for :meth:`barycentric`."""
        if self.is_sphere:
            _, idx_s = self._node_tree.query(self.to_sphere(points))
            out_s: NDArray[np.intp] = np.asarray(idx_s, dtype=np.intp).reshape(-1)
            return out_s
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
