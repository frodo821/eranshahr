"""Sphere meshes: lifting a regional (planar) mesh onto the sphere, and the icosphere.

- :func:`lift_mesh`: a planar mesh in a :class:`~eranshahr.space.projection.Projection`
  becomes a **sphere patch** with the same connectivity and tags: each node is
  inverse-projected to longitude/latitude and mapped to the authalic sphere
  (``docs/global.md`` §2.4, "地域の実行は球の一部"). The patch carries a gnomonic chart
  (default: tangent at the projection's origin, i.e. the study area's centre) as its planar
  working coordinates (``Mesh.xy``).
- :func:`icosphere`: the closed sphere from a subdivided icosahedron (a test and reference
  mesh; the global generators are G3).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from eranshahr.mesh.spec import Mesh
from eranshahr.space.chart import ChartProjection, GnomonicChart
from eranshahr.space.projection import Projection
from eranshahr.space.sphere import R_Q, lonlat_to_unit

__all__ = ["LIFT", "icosphere", "lift_mesh", "patch_chart"]

LIFT = "authalic"
"""How :func:`lift_mesh` maps longitude/latitude to the sphere (cache keys record it)."""


def patch_chart(projection: Projection, *, radius: float = R_Q) -> GnomonicChart:
    """The gnomonic chart tangent at ``projection``'s origin (the point mapped to
    ``(0, 0)``: the centre of a LAEA study area)."""
    lon, lat = (float(v) for v in projection.inverse(np.zeros((1, 2)))[0])
    return GnomonicChart.tangent((lon, lat), radius=radius)


def lift_mesh(
    mesh: Mesh,
    projection: Projection,
    *,
    chart: GnomonicChart | None = None,
    radius: float = R_Q,
) -> Mesh:
    """``mesh`` (planar, in ``projection``) on the sphere of ``radius``: nodes through
    longitude/latitude and the authalic latitude, the same triangles and tags. The patch's
    ``chart`` defaults to :func:`patch_chart`; its ``crs`` is that chart's
    :class:`~eranshahr.space.chart.ChartProjection` crs. ``ValueError`` if ``mesh`` is
    not planar or the lifted patch is invalid (e.g. wider than the chart)."""
    if mesh.is_sphere:
        raise ValueError("the mesh is already on the sphere")
    chart = chart or patch_chart(projection, radius=radius)
    if chart.radius != radius:
        raise ValueError(f"chart radius {chart.radius} != mesh radius {radius}")
    nodes = lonlat_to_unit(projection.inverse(mesh.nodes))
    return Mesh(
        nodes,
        mesh.triangles,
        dict(mesh.tags),
        ChartProjection(chart).crs,
        geometry="sphere",
        radius=radius,
        chart=chart,
    )


_ICOSAHEDRON_PHI = (1.0 + 5.0**0.5) / 2.0


def _icosahedron() -> NDArray[np.float64]:
    p = _ICOSAHEDRON_PHI
    v = np.array(
        [
            [-1, p, 0],
            [1, p, 0],
            [-1, -p, 0],
            [1, -p, 0],
            [0, -1, p],
            [0, 1, p],
            [0, -1, -p],
            [0, 1, -p],
            [p, 0, -1],
            [p, 0, 1],
            [-p, 0, -1],
            [-p, 0, 1],
        ],
        dtype=np.float64,
    )
    out: NDArray[np.float64] = v / np.linalg.norm(v, axis=1)[:, None]
    return out


def icosphere(level: int, *, radius: float = R_Q) -> Mesh:
    """The closed sphere mesh of an icosahedron whose edges are split into ``2**level``
    (``10 * 4**level + 2`` nodes; level 6: 40,962 nodes, edges ~120 km on the Earth).
    Nodes are on the sphere (geodesic subdivision of each face, normalised); triangles
    from their convex hull, oriented outward. Deterministic."""
    if int(level) != level or level < 0:
        raise ValueError(f"level must be a non-negative integer, got {level}")
    hull = ConvexHull(_icosahedron())
    base = _icosahedron()
    n = 2 ** int(level)
    pts: list[NDArray[np.float64]] = []
    for face in hull.simplices:
        a, b, c = base[face]
        for i in range(n + 1):
            for j in range(n + 1 - i):
                k = n - i - j
                pts.append((i * a + j * b + k * c) / n)
    raw = np.array(pts)
    raw = raw / np.linalg.norm(raw, axis=1)[:, None]
    nodes = np.unique(np.round(raw, 12), axis=0)
    nodes = nodes / np.linalg.norm(nodes, axis=1)[:, None]
    tris = ConvexHull(nodes).simplices.astype(np.intp)
    p = nodes[tris]
    out = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p.sum(axis=1))
    tris[out < 0] = tris[out < 0][:, ::-1]
    tris = tris[np.lexsort((tris[:, 2], tris[:, 1], tris[:, 0]))]
    return Mesh(nodes, tris, geometry="sphere", radius=radius)
