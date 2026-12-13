"""Exact integration of P1 (piecewise-linear) nodal fields over polygons ("cut cells").

Owner: impl-partition.

Because integration is linear in the nodal values, every routine here reduces to
*weights*: for a polygon ``R``, a vector ``w`` of shape ``(N,)`` with

    ∫_{R ∩ mesh} f dA = w @ values        for every P1 field f with nodal ``values``.

Units: ``w`` is in square metres; ``w.sum()`` is the area of ``R ∩ mesh``.

Exactness contract (the polygon is taken as given; curved regions are polygonised by
the caller at its tolerance):

- a triangle entirely inside ``R`` contributes ``area / 3`` to each of its 3 nodes;
- a triangle crossing ``R``'s boundary is clipped with shapely; each clipped piece ``P``
  contributes ``area(P) * λ_k(centroid(P))`` to node ``k`` of the triangle, where ``λ`` are
  the triangle's barycentric coordinates. This is exact for linear ``f``;
- parts of ``R`` outside the mesh contribute nothing.

Hence weights over a partition of the mesh sum to the lumped mass vector, and the sum of
integrals over a partition equals the whole-mesh integral up to round-off (~1e-12
relative). Implementation: shapely 2 vectorised functions (``intersection``, ``area``,
``centroid`` over arrays) with ``Mesh.triangle_tree`` (an STRtree) to find candidate
triangles, and ``contains_properly``/``intersects`` predicates to separate interior from
boundary triangles. No Python loop over triangles.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.mesh.spec import Mesh

__all__ = ["cut_matrix", "cut_matrix_on", "cut_weights", "integrate_p1"]

_POLYGON = 3
_MULTIPOLYGON = 6


def _check_polygons(polygons: Sequence[Any]) -> NDArray[Any]:
    arr = np.empty(len(polygons), dtype=object)
    for i, poly in enumerate(polygons):
        arr[i] = poly
    if len(arr) == 0:
        return arr
    if not all(isinstance(g, shapely.Geometry) for g in arr):
        raise TypeError("cut needs shapely Polygon or MultiPolygon geometries")
    types = shapely.get_type_id(arr)
    bad = ~np.isin(types, (_POLYGON, _MULTIPOLYGON))
    if np.any(bad):
        k = int(np.flatnonzero(bad)[0])
        raise TypeError(f"polygon {k} is a {arr[k].geom_type}, not a Polygon or MultiPolygon")
    invalid = ~shapely.is_valid(arr)
    if np.any(invalid):
        k = int(np.flatnonzero(invalid)[0])
        raise ValueError(f"polygon {k} is invalid: {shapely.is_valid_reason(arr[k])}")
    return arr


def _barycentric(corners: NDArray[np.float64], pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Barycentric coordinates ``(k, 3)`` of ``pts[k]`` in triangle ``corners[k]``
    (``(k, 3, 2)``), computed relative to the first corner for accuracy."""
    v0 = corners[:, 0]
    e1 = corners[:, 1] - v0
    e2 = corners[:, 2] - v0
    d = pts - v0
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    l1 = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / det
    l2 = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / det
    return np.column_stack([1.0 - l1 - l2, l1, l2])


def cut_weights(mesh: Mesh, polygon: Any) -> NDArray[np.float64]:
    """Weights ``w`` (``(N,)``, m²) with ``∫_{polygon ∩ mesh} f = w @ f_nodal``.

    ``polygon`` is a valid shapely ``Polygon`` or ``MultiPolygon`` (holes allowed).
    Empty intersection gives zeros. ``TypeError`` for another geometry type,
    ``ValueError`` for an invalid polygon.
    """
    out: NDArray[np.float64] = cut_matrix(mesh, [polygon]).toarray()[0]
    return out


def cut_matrix(mesh: Mesh, polygons: Sequence[Any]) -> scipy.sparse.csr_matrix:
    """Weights for many polygons at once: sparse ``(R, N)``, row ``r`` = ``cut_weights``
    of ``polygons[r]``. Integrals of a field are ``cut_matrix(...) @ values``; of several
    fields at once, ``@ values_matrix`` with shape ``(N, F)``."""
    polys = _check_polygons(polygons)
    if len(polys) == 0:
        return scipy.sparse.csr_matrix((0, mesh.n_nodes))
    tree = mesh.triangle_tree
    # Triangles strictly inside a polygon: area / 3 to each node.
    in_r, in_t = tree.query(polys, predicate="contains_properly")
    # Every triangle touching a polygon; those not strictly inside are clipped.
    hit_r, hit_t = tree.query(polys, predicate="intersects")
    n_tri = np.int64(mesh.n_triangles)
    inside_key = in_r.astype(np.int64) * n_tri + in_t
    hit_key = hit_r.astype(np.int64) * n_tri + hit_t
    cross = ~np.isin(hit_key, inside_key)
    return _assemble(mesh, polys, in_r, in_t, hit_r[cross], hit_t[cross])


def cut_matrix_on(
    mesh: Mesh, polygons: Sequence[Any], triangles: ArrayLike
) -> scipy.sparse.csr_matrix:
    """Like :func:`cut_matrix`, but only the contributions of the mesh triangles
    ``triangles`` (indices): row ``r`` holds ``∫_{polygons[r] ∩ T} φ_i`` summed over those
    triangles ``T``. Exact per triangle in the same way, so for a node all of whose
    triangles are listed the entry equals :func:`cut_matrix`'s up to the summation order
    (P6: incremental node shares after a border moves, ``state.polity.UnitShares``)."""
    polys = _check_polygons(polygons)
    n_rows, n_nodes = len(polys), mesh.n_nodes
    tri_idx = np.unique(np.asarray(triangles, dtype=np.intp).reshape(-1))
    if n_rows == 0 or len(tri_idx) == 0:
        return scipy.sparse.csr_matrix((n_rows, n_nodes))
    geoms = mesh.triangle_tree.geometries[tri_idx]
    in_r_l, in_t_l, cr_l, ct_l = [], [], [], []
    for r, poly in enumerate(polys):
        shapely.prepare(poly)  # in place; exact predicates either way, only faster
        hit = shapely.intersects(poly, geoms)
        inside = np.zeros(len(geoms), dtype=bool)
        inside[hit] = shapely.contains_properly(poly, geoms[hit])
        cross = hit & ~inside
        in_t_l.append(tri_idx[inside])
        in_r_l.append(np.full(int(inside.sum()), r, dtype=np.intp))
        ct_l.append(tri_idx[cross])
        cr_l.append(np.full(int(cross.sum()), r, dtype=np.intp))
    return _assemble(
        mesh,
        polys,
        np.concatenate(in_r_l),
        np.concatenate(in_t_l),
        np.concatenate(cr_l),
        np.concatenate(ct_l),
    )


def _assemble(
    mesh: Mesh,
    polys: NDArray[Any],
    in_r: NDArray[np.intp],
    in_t: NDArray[np.intp],
    cr: NDArray[np.intp],
    ct: NDArray[np.intp],
) -> scipy.sparse.csr_matrix:
    """The weights of the triangles ``in_t`` inside polygons ``in_r`` (area / 3 per node)
    and of the clipped triangles ``ct`` crossing polygons ``cr``."""
    n_rows, n_nodes = len(polys), mesh.n_nodes
    tree = mesh.triangle_tree
    tris = mesh.triangles
    rows = [np.repeat(in_r, 3)]
    cols = [tris[in_t].ravel()]
    data = [np.repeat(mesh.triangle_areas[in_t] / 3.0, 3)]

    if len(cr):
        pieces = shapely.intersection(polys[cr], tree.geometries[ct])
        parts, owner = shapely.get_parts(pieces, return_index=True)
        parts2, owner2 = shapely.get_parts(parts, return_index=True)
        owner = owner[owner2]
        areal = shapely.get_type_id(parts2) == _POLYGON
        parts2, owner = parts2[areal], owner[areal]
        area = shapely.area(parts2)
        keep = area > 0
        parts2, owner, area = parts2[keep], owner[keep], area[keep]
        if len(parts2):
            centroid = shapely.get_coordinates(shapely.centroid(parts2))
            tri = ct[owner]
            lam = _barycentric(mesh.nodes[tris[tri]], centroid)
            rows.append(np.repeat(cr[owner], 3))
            cols.append(tris[tri].ravel())
            data.append((area[:, None] * lam).ravel())

    coo = scipy.sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_rows, n_nodes),
    )
    out = coo.tocsr()
    out.sum_duplicates()
    return out


def integrate_p1(mesh: Mesh, values: ArrayLike, polygon: Any) -> float:
    """``∫_{polygon ∩ mesh} f dA`` for nodal ``values`` (``(N,)``); exact for polygons."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.shape != (mesh.n_nodes,):
        raise ValueError(f"expected {mesh.n_nodes} nodal values, got shape {vals.shape}")
    return float(cut_weights(mesh, polygon) @ vals)
