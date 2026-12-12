"""The built-in mesh backend: a lattice of near-equilateral triangles fitted to the domain.

Owner: impl-mesh.

For tests and quick experiments; quality may be modest. It honours the domain boundary
exactly (with holes) at a uniform size, and does *not* embed interior constraints or
grade the size: specs that need either are rejected with ``UnsupportedSpec`` (see
``eranshahr.mesh.backend.check_supported``). Must not import gmsh or triangle.

Algorithm (deterministic: no randomness, Qhull's default options), with ``h`` the spec's
constant size clipped to ``[min_size, max_size]`` (``spec.size_at``):

1. Sample every domain ring at spacing ``h``: segment ``a -> b`` is split into ``n >= 1``
   equal pieces, ``n`` rounded geometrically (``n`` pieces while ``|ab| / h <=
   sqrt(n (n + 1))``, so pieces are within a factor ``sqrt(2)`` of ``h`` unless the
   segment itself is shorter), keeping every ring vertex exactly.
2. Lay a triangular lattice of spacing ``h`` (rows ``h * sqrt(3) / 2`` apart, odd rows
   shifted by ``h / 2``) anchored at the domain's lower-left bounding-box corner, and keep
   the lattice points inside the domain at least ``0.55 h`` from its boundary.
3. Delaunay-triangulate the points together with four far-away box corners (so no domain
   point lies on the convex hull, where Qhull would emit flat triangles). If a boundary
   piece is not a Delaunay edge, insert its midpoint (it lies on the ring) and repeat.
4. Keep the triangles whose centroid is inside the domain, orient them counter-clockwise,
   drop unused nodes, and order the triangles canonically (each starts at its smallest
   node; rows sorted).
5. Smooth: up to three Laplacian sweeps (every interior node moves to the mean of its
   neighbours, boundary nodes fixed, connectivity kept). A sweep is kept only if the
   minimum angle stays at least ``min(previous minimum, 30 degrees)``; otherwise
   smoothing stops. This evens out the gap between the boundary and the lattice.

Node order: boundary samples (outer ring, then holes, each from its first vertex), lattice
points row by row, then inserted midpoints. Minimum angle typically 20-35 degrees, limited
by the domain's own corners and by ring segments much shorter than ``h`` (a uniform mesh
cannot grade towards them).
"""

from __future__ import annotations

from typing import Final

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.spatial import Delaunay

from eranshahr.layers.base import Points
from eranshahr.mesh.backend import BackendCapabilities, check_supported
from eranshahr.mesh.spec import Mesh, MeshSpec

__all__ = ["BuiltinBackend"]

_CLEARANCE: Final = 0.55
"""Lattice points closer than this many ``h`` to the domain boundary are dropped."""

_MAX_RECOVERY_ROUNDS: Final = 64
"""Boundary-recovery rounds before giving up (each halves the missing pieces)."""

_SMOOTHING_SWEEPS: Final = 3
_SMOOTHING_ANGLE_KEEP: Final = np.radians(30.0)


class BuiltinBackend:
    """Backend ``"builtin"``: uniform lattice, exact boundary, no interior constraints."""

    name: Final = "builtin"
    capabilities: Final = BackendCapabilities(
        interior_constraints=False, size_field=False, holes=True
    )

    def generate(self, spec: MeshSpec) -> Mesh:
        """Mesh ``spec`` at the uniform spacing ``spec.size_at`` (the constant ``spec.size``
        clipped to ``[min_size, max_size]``, metres).

        Raises ``UnsupportedSpec`` (via ``check_supported``) for constraints or a size
        function. Deterministic. The result passes ``check_conforms(mesh, spec)``.
        """
        check_supported(self, spec)
        assert spec.is_uniform  # check_supported rejects size functions
        h = float(spec.size_at(spec.outer[:1])[0])
        boundary, segments = _sample_rings((spec.outer, *spec.holes), h)
        points = np.concatenate([boundary, _lattice(spec.polygon, h)])
        points, triangles = _triangulate_with_boundary(points, segments, spec.polygon)
        return _smooth(_finish(points, triangles, spec.crs))


def _sample_rings(rings: tuple[Points, ...], h: float) -> tuple[Points, NDArray[np.intp]]:
    """Points on the rings at spacing ~``h`` (ring vertices kept exactly) and the boundary
    pieces as index pairs, ring by ring, in ring order."""
    chunks: list[Points] = []
    pieces: list[NDArray[np.intp]] = []
    offset = 0
    for ring in rings:
        nxt = np.roll(ring, -1, axis=0)
        q = np.hypot(*(nxt - ring).T) / h
        counts = np.maximum(1.0, np.floor(q))
        counts = np.where(q > np.sqrt(counts * (counts + 1.0)), counts + 1.0, counts)
        counts = counts.astype(np.intp)
        for a, b, k in zip(ring, nxt, counts.tolist(), strict=True):
            t = np.arange(k, dtype=np.float64) / k
            chunks.append(a + (b - a) * t[:, None])  # t = 0 gives the ring vertex exactly
        total = int(counts.sum())
        idx = np.arange(offset, offset + total, dtype=np.intp)
        pieces.append(np.column_stack([idx, np.roll(idx, -1)]))
        offset += total
    return np.concatenate(chunks), np.concatenate(pieces)


def _lattice(polygon: object, h: float) -> Points:
    """Triangular-lattice points of spacing ``h`` inside ``polygon``, at least
    ``_CLEARANCE * h`` from its boundary, row by row."""
    x0, y0, x1, y1 = shapely.bounds(polygon).tolist()
    dy = h * np.sqrt(3.0) / 2.0
    n_rows = int(np.ceil((y1 - y0) / dy)) + 1
    n_cols = int(np.ceil((x1 - x0) / h)) + 2
    j, i = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    x = x0 + (i + 0.5 * (j % 2)) * h
    y = y0 + j * dy
    pts: Points = np.column_stack([x.ravel(), y.ravel()])
    inside = np.asarray(shapely.contains_xy(polygon, pts[:, 0], pts[:, 1]), dtype=bool)
    pts = pts[inside]
    if not len(pts):
        return pts
    dist = np.asarray(shapely.distance(shapely.points(pts), shapely.boundary(polygon)))
    return pts[dist >= _CLEARANCE * h]


def _triangulate_with_boundary(
    points: Points, segments: NDArray[np.intp], polygon: object
) -> tuple[Points, NDArray[np.intp]]:
    """Delaunay triangles of ``points`` inside ``polygon`` (CCW), after splitting boundary
    pieces until every one of them is a Delaunay edge. Returns the (extended) points."""
    x0, y0, x1, y1 = shapely.bounds(polygon).tolist()
    cx, cy, r = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 2.0 * max(x1 - x0, y1 - y0)
    box = np.array([[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]])
    for _ in range(_MAX_RECOVERY_ROUNDS):
        n = len(points)
        tris = np.asarray(Delaunay(np.concatenate([points, box])).simplices, dtype=np.intp)
        tris = tris[(tris < n).all(axis=1)]
        edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
        have = np.unique(edges[:, 0].astype(np.int64) * n + edges[:, 1])
        want = np.sort(segments, axis=1)
        key = want[:, 0].astype(np.int64) * n + want[:, 1]
        missing = ~np.isin(key, have)
        if not missing.any():
            break
        points, segments = _split(points, segments, missing)
    else:
        raise RuntimeError("builtin mesh backend could not recover the domain boundary")

    p = points[tris]
    cross = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (
        p[:, 2, 0] - p[:, 0, 0]
    )
    tris = np.where((cross < 0)[:, None], tris[:, [0, 2, 1]], tris)
    centroids = points[tris].mean(axis=1)
    inside = shapely.contains_xy(polygon, centroids[:, 0], centroids[:, 1]) & (cross != 0)
    return points, tris[inside]


def _split(
    points: Points, segments: NDArray[np.intp], which: NDArray[np.bool_]
) -> tuple[Points, NDArray[np.intp]]:
    """Insert the midpoints of ``segments[which]``, replacing each by its two halves (in
    place in the segment list, so the order stays ring order)."""
    n = len(points)
    mids = 0.5 * (points[segments[which, 0]] + points[segments[which, 1]])
    mid_idx = np.full(len(segments), -1, dtype=np.intp)
    mid_idx[which] = np.arange(n, n + len(mids), dtype=np.intp)
    first = np.where(which[:, None], np.column_stack([segments[:, 0], mid_idx]), segments)
    second = np.column_stack([mid_idx, segments[:, 1]])
    out = np.concatenate([first[:, None, :], second[:, None, :]], axis=1)
    keep = np.column_stack([np.ones(len(segments), dtype=bool), which]).ravel()
    return np.concatenate([points, mids]), out.reshape(-1, 2)[keep]


def _finish(points: Points, triangles: NDArray[np.intp], crs: str | None) -> Mesh:
    """Drop unused nodes (keeping their order) and order triangles canonically."""
    used = np.unique(triangles)
    remap = np.full(len(points), -1, dtype=np.intp)
    remap[used] = np.arange(len(used), dtype=np.intp)
    tris = remap[triangles]
    start = np.argmin(tris, axis=1)
    rot = (start[:, None] + np.arange(3)[None, :]) % 3
    tris = np.take_along_axis(tris, rot, axis=1)
    tris = tris[np.lexsort((tris[:, 2], tris[:, 1], tris[:, 0]))]
    return Mesh(points[used], tris, crs=crs)


def _min_angle(nodes: Points, triangles: NDArray[np.intp]) -> float:
    """Smallest interior angle (radians); ``-inf`` if a triangle is inverted or flat."""
    p = nodes[triangles]
    u = np.roll(p, -1, axis=1) - p  # vertex k -> k + 1
    v = np.roll(p, 1, axis=1) - p  # vertex k -> k - 1
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    if np.any(cross <= 0):
        return float("-inf")
    return float(np.arctan2(cross, (u * v).sum(axis=2)).min())


def _smooth(mesh: Mesh) -> Mesh:
    """Guarded Laplacian smoothing of the interior nodes (see the module docstring)."""
    n = mesh.n_nodes
    edges = mesh.edges
    interior = np.ones(n, dtype=bool)
    interior[mesh.boundary_nodes] = False
    if not interior.any():
        return mesh
    degree = np.bincount(edges.ravel(), minlength=n).astype(np.float64)
    nodes = np.array(mesh.nodes)
    best = _min_angle(nodes, mesh.triangles)
    changed = False
    for _ in range(_SMOOTHING_SWEEPS):
        total = np.zeros_like(nodes)
        np.add.at(total, edges[:, 0], nodes[edges[:, 1]])
        np.add.at(total, edges[:, 1], nodes[edges[:, 0]])
        moved = nodes.copy()
        moved[interior] = total[interior] / degree[interior, None]
        angle = _min_angle(moved, mesh.triangles)
        if angle < min(best, _SMOOTHING_ANGLE_KEEP):
            break
        nodes, best, changed = moved, angle, True
    if not changed:
        return mesh
    return Mesh(nodes, mesh.triangles, crs=mesh.crs)
