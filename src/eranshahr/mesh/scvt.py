"""Spherical centroidal Voronoi meshes (SCVT) with a size function (G3, ``docs/global.md``
§2.4 B).

The built-in global mesh generator: generators are moved to the density-weighted
centroids of their Voronoi regions (Lloyd's iteration on the sphere; Ju, Ringler &
Gunzburger 2011), and the mesh is their Delaunay triangulation (the convex hull of points
on the sphere). No constraints: land and sea are fields (requirement F2.1).

- **Size**: a function ``size(points) -> metres`` (the target edge length at unit
  vectors ``points``). For a 2-D CVT the local spacing goes as ``ρ^(-1/4)``, so the density
  is ``ρ = size^-4``. The number of generators is the area the size asks for:
  ``N = Σ_q A_q / ((√3/2) size_q²)`` (a near-equilateral mesh with edge ``h`` has
  ``(√3/2) h²`` per node).
- **Quadrature**: the Voronoi regions' integrals are sums over the nodes of a fine
  icosahedral subdivision (``quadrature_level``; level 9: 2,621,442 points, ~14 km
  apart), each weighted by its share of the spherical area of the subdivision triangles
  around it. A region's centroid is ``Σ ρ_q A_q x_q / Σ ρ_q A_q`` over the quadrature
  points nearest its generator, projected back onto the sphere.
- **Start**: ``N`` quadrature points drawn without replacement with probability
  ``∝ A_q / size_q²`` (``numpy.random.default_rng(seed)``), so the start already has the
  right spacing; then ``iterations`` Lloyd steps (or fewer, once no generator moves more
  than ``tol`` times its local size).
- **Deterministic**: the same arguments give the same nodes and triangles (bit for bit on
  one platform): the quadrature, the draw and the iteration are fixed; triangles are
  oriented outward and sorted.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, cKDTree

from eranshahr.mesh.spec import Mesh
from eranshahr.space.sphere import R_Q, spherical_triangle_area

__all__ = [
    "HEX_AREA",
    "MeshQuality",
    "Quadrature",
    "SCVTResult",
    "icosahedral_quadrature",
    "mesh_quality",
    "scvt_mesh",
]

type SizeFunction = Callable[[NDArray[np.float64]], NDArray[np.float64]]
"""Target edge length (metres) at unit vectors ``(n, 3)``."""

HEX_AREA: Final = math.sqrt(3.0) / 2.0
"""Area per node of a mesh of equilateral triangles of edge 1."""


@dataclass(frozen=True, eq=False)
class Quadrature:
    """Points of a subdivided icosahedron and their area weights (steradians, sum 4π)."""

    points: NDArray[np.float64]
    weights: NDArray[np.float64]
    level: int


def _icosahedron_faces() -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    from eranshahr.mesh.sphere import _icosahedron

    base = _icosahedron()
    hull = ConvexHull(base)
    return base, hull.simplices.astype(np.intp)


def icosahedral_quadrature(level: int) -> Quadrature:
    """Nodes of the icosahedron with each edge split into ``2**level`` (geodesic
    subdivision, normalised; ``10 * 4**level + 2`` points) with weights: a third of the
    spherical area of each subdivision triangle to each of its corners."""
    if int(level) != level or level < 0:
        raise ValueError(f"level must be a non-negative integer, got {level}")
    n = 2 ** int(level)
    base, faces = _icosahedron_faces()
    ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = ii + jj <= n
    i, j = ii[keep], jj[keep]
    index = np.full((n + 1, n + 1), -1, dtype=np.intp)
    index[i, j] = np.arange(len(i))
    # sub-triangles of one face (local indices), upward and downward
    ui, uj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    up = ui + uj <= n - 1
    tri_up = np.stack(
        [index[ui[up], uj[up]], index[ui[up] + 1, uj[up]], index[ui[up], uj[up] + 1]], 1
    )
    dn = ui + uj <= n - 2
    tri_dn = np.stack(
        [index[ui[dn] + 1, uj[dn]], index[ui[dn] + 1, uj[dn] + 1], index[ui[dn], uj[dn] + 1]], 1
    )
    local_tris = np.concatenate([tri_up, tri_dn])
    k = n - i - j
    pts, tris = [], []
    for f, face in enumerate(faces):
        a, b, c = base[face]
        p = (i[:, None] * a + j[:, None] * b + k[:, None] * c) / n
        pts.append(p)
        tris.append(local_tris + f * len(i))
    raw = np.concatenate(pts)
    raw /= np.linalg.norm(raw, axis=1)[:, None]
    all_tris = np.concatenate(tris)
    _, first, inverse = np.unique(np.round(raw, 12), axis=0, return_index=True, return_inverse=True)
    points = raw[first]
    points /= np.linalg.norm(points, axis=1)[:, None]
    t = inverse.ravel()[all_tris]
    area = spherical_triangle_area(points[t[:, 0]], points[t[:, 1]], points[t[:, 2]])
    weights = np.bincount(t.ravel(), weights=np.repeat(area / 3.0, 3), minlength=len(points))
    return Quadrature(points, weights, int(level))


@dataclass(frozen=True, eq=False)
class SCVTResult:
    """The mesh and how it was made."""

    mesh: Mesh
    points: NDArray[np.float64]
    """The generators as passed to ``Mesh`` (which normalises them again): store these,
    not ``mesh.nodes``, to rebuild the same mesh bit for bit."""
    target_nodes: int
    iterations: int
    """Lloyd steps taken."""
    max_move: float
    """Largest generator move of the last step, relative to the local size."""


def scvt_mesh(
    size: SizeFunction,
    *,
    radius: float = R_Q,
    quadrature_level: int = 9,
    iterations: int = 100,
    tol: float = 1e-3,
    seed: int = 0,
    quadrature: Quadrature | None = None,
) -> SCVTResult:
    """The closed sphere mesh of the SCVT for ``size`` (module docstring)."""
    q = quadrature or icosahedral_quadrature(quadrature_level)
    h = np.asarray(size(q.points), dtype=np.float64)
    if h.shape != (len(q.points),) or not np.all(np.isfinite(h)) or np.any(h <= 0):
        raise ValueError("size must give one positive finite length per point")
    area = q.weights * radius**2
    target = round(float((area / (HEX_AREA * h**2)).sum()))
    if target < 12:
        raise ValueError(f"the size asks for {target} nodes; need at least 12")
    if target > len(q.points) // 8:
        raise ValueError(
            f"{target} nodes need a finer quadrature than level {q.level} ({len(q.points)} points)"
        )
    rng = np.random.default_rng(seed)
    p = area / h**2
    start = rng.choice(len(q.points), size=target, replace=False, p=p / p.sum())
    gen = q.points[np.sort(start)].copy()
    mass = area * h**-4.0
    local = h / radius  # local size in radians
    move = math.inf
    steps = 0
    for steps in range(1, iterations + 1):  # noqa: B007 (steps is reported)
        _, owner = cKDTree(gen).query(q.points)
        m = np.bincount(owner, weights=mass, minlength=target)
        c = np.stack(
            [np.bincount(owner, weights=mass * q.points[:, d], minlength=target) for d in range(3)],
            axis=1,
        )
        has = m > 0
        new = gen.copy()
        new[has] = c[has] / np.linalg.norm(c[has], axis=1)[:, None]
        h_gen = np.bincount(owner, weights=area * local, minlength=target)
        a_gen = np.bincount(owner, weights=area, minlength=target)
        scale = np.where(a_gen > 0, h_gen / np.where(a_gen > 0, a_gen, 1.0), np.inf)
        move = float(np.max(np.linalg.norm(new - gen, axis=1) / scale))
        gen = new
        if move < tol:
            break
    tris = ConvexHull(gen).simplices.astype(np.intp)
    pts = gen[tris]
    out = np.einsum("ij,ij->i", np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), pts.sum(1))
    tris[out < 0] = tris[out < 0][:, ::-1]
    # rotate each triangle to start at its smallest index, then sort
    r = np.argmin(tris, axis=1)
    tris = np.stack([tris[np.arange(len(tris)), (r + s) % 3] for s in range(3)], axis=1)
    tris = tris[np.lexsort((tris[:, 2], tris[:, 1], tris[:, 0]))]
    mesh = Mesh(gen, tris, geometry="sphere", radius=radius)
    return SCVTResult(mesh, gen, target, steps, move)


@dataclass(frozen=True)
class MeshQuality:
    """Shape statistics of a mesh's (flat) triangles."""

    min_angle_deg: float
    angle_p01_deg: float
    """1st percentile of the triangles' smallest angles."""
    aspect_median: float
    aspect_p99: float
    aspect_max: float
    """Aspect ratio: longest edge over the shortest altitude, divided by its equilateral
    value (``2/√3``), so 1 is equilateral."""
    edge_km: tuple[float, float, float]
    """Edge length (km): 1st percentile, median, 99th percentile."""


def mesh_quality(mesh: Mesh) -> MeshQuality:
    """:class:`MeshQuality` of ``mesh`` (flat triangles, in metres)."""
    p = mesh.positions[mesh.triangles]
    e = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 0] - p[:, 2]], axis=1)
    lengths = np.linalg.norm(e, axis=2)
    cos = []
    for k in range(3):
        u, v = -e[:, (k + 2) % 3], e[:, k]
        cos.append(np.einsum("ij,ij->i", u, v) / (lengths[:, (k + 2) % 3] * lengths[:, k]))
    angles = np.degrees(np.arccos(np.clip(np.stack(cos, axis=1), -1.0, 1.0)))
    smallest = angles.min(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(e[:, 0], -e[:, 2]), axis=1)
    longest = lengths.max(axis=1)
    aspect = longest * longest / (2.0 * area) / (2.0 / math.sqrt(3.0))
    edge_len = np.linalg.norm(
        mesh.positions[mesh.edges[:, 0]] - mesh.positions[mesh.edges[:, 1]], axis=1
    )
    q = np.percentile(edge_len / 1e3, [1, 50, 99])
    return MeshQuality(
        float(smallest.min()),
        float(np.percentile(smallest, 1)),
        float(np.median(aspect)),
        float(np.percentile(aspect, 99)),
        float(aspect.max()),
        (float(q[0]), float(q[1]), float(q[2])),
    )
