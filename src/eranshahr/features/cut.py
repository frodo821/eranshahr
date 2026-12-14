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

**Sphere meshes** (G1, ``docs/global.md`` §2.6). Polygons have geodesic edges and are given
in the plane of a gnomonic chart, where geodesics are straight lines; a chord triangle's
image in a gnomonic chart is a straight-edged triangle too. Pieces are found with shapely
in a chart's plane, then **measured in the triangle's own plane**: every vertex of a piece
is centrally projected (along its ray from the sphere's centre) onto the flat triangle,
where the piece is a straight-edged polygon; its area times ``σ_T``
(``Mesh.area_correction``) and the barycentric coordinates of its centroid there give the
weights. This is exact for the flat-triangle P1 element (the gnomonic plane's own area
with ``area_density`` would not be: the map between the two planes is projective and does
not keep barycentric coordinates).

- :func:`cut_matrix` on a sphere **patch**: polygons in the patch's chart plane
  (``Mesh.xy``), triangles imaged there (``Mesh.triangle_tree``).
- :func:`cut_matrix_charts`: polygons each in its own chart (e.g. an edge's home chart),
  across cube tiles: each triangle belongs to the cube face its centroid points into; per
  face, each polygon is clipped (in its own chart) to the face's cone, slightly widened so
  it holds every image of the face's triangles (4 great circles: straight lines in any
  gnomonic chart), carried vertex by vertex into the face's plane and cut against the face's
  triangle images there. Every triangle is cut in exactly one face, so a partition's
  weights still sum to the lumped mass.
- :func:`cut_matrix_in_chart`: all polygons and triangles in one chart (the reference the
  tiled cut is tested against; any sphere mesh whose triangles the chart covers).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import scipy.sparse
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.mesh.spec import Mesh
from eranshahr.space.chart import CubeAtlas, GnomonicChart

__all__ = [
    "cut_matrix",
    "cut_matrix_charts",
    "cut_matrix_in_chart",
    "cut_matrix_on",
    "cut_weights",
    "integrate_p1",
]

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
    if mesh.is_sphere and mesh.chart is None:
        raise ValueError("a global sphere mesh has no plane: use cut_matrix_charts")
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
    if mesh.is_sphere:
        assert mesh.chart is not None
        return _assemble_sphere(
            mesh, polys, in_r, in_t, cr, ct, mesh.chart, mesh.triangle_tree.geometries
        )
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


# ----------------------------------------------------------------------------- sphere


def _pieces(polys: NDArray[Any], geoms: NDArray[Any]) -> tuple[NDArray[Any], NDArray[np.intp]]:
    """Polygonal parts of ``polys[k] ∩ geoms[k]`` with positive area, and their ``k``."""
    pieces = shapely.intersection(polys, geoms)
    parts, owner = shapely.get_parts(pieces, return_index=True)
    parts2, owner2 = shapely.get_parts(parts, return_index=True)
    owner = owner[owner2]
    areal = shapely.get_type_id(parts2) == _POLYGON
    parts2, owner = parts2[areal], owner[areal]
    keep = shapely.area(parts2) > 0
    return parts2[keep], np.asarray(owner[keep], dtype=np.intp)


def _measure_on_triangles(
    mesh: Mesh, chart: GnomonicChart, parts: NDArray[Any], tri: NDArray[np.intp]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Area (m², ``σ_T`` included) and barycentric coordinates ``(k, 3)`` of the centroid
    of each piece ``parts[k]`` (in ``chart``'s plane) of triangle ``tri[k]``, measured in
    the triangle's plane after central projection."""
    rings, ring_part = shapely.get_rings(parts, return_index=True)
    ring_part = np.asarray(ring_part, dtype=np.intp)
    exterior = np.ones(len(rings), dtype=bool)
    exterior[1:] = ring_part[1:] != ring_part[:-1]
    coords, ring_of = shapely.get_coordinates(rings, return_index=True)
    ring_of = np.asarray(ring_of, dtype=np.intp)
    t_of = tri[ring_part[ring_of]]
    normal = mesh.triangle_normals[t_of]
    a = mesh.nodes[mesh.triangles[t_of, 0]]
    d = chart.from_plane(coords)
    p = d * (np.einsum("ki,ki->k", normal, a) / np.einsum("ki,ki->k", normal, d))[:, None]
    same = ring_of[1:] == ring_of[:-1]
    i0 = np.flatnonzero(same)
    i1 = i0 + 1
    ref = a[i0]
    s = 0.5 * np.einsum("ki,ki->k", np.cross(p[i0] - ref, p[i1] - ref), normal[i0])
    mom = s[:, None] * (ref + p[i0] + p[i1]) / 3.0
    rid = ring_of[i0]
    n_r = len(rings)
    ring_area = np.bincount(rid, weights=s, minlength=n_r)
    ring_mom = np.column_stack(
        [np.bincount(rid, weights=mom[:, k], minlength=n_r) for k in range(3)]
    )
    want = np.where(exterior, 1.0, -1.0)
    flip = want * np.where(ring_area < 0, -1.0, 1.0)
    ring_area = ring_area * flip
    ring_mom = ring_mom * flip[:, None]
    n_p = len(parts)
    area = np.bincount(ring_part, weights=ring_area, minlength=n_p)
    mom_p = np.column_stack(
        [np.bincount(ring_part, weights=ring_mom[:, k], minlength=n_p) for k in range(3)]
    )
    # a sliver with positive area in the chart can measure <= 0 after projection (round-off
    # on a piece of ~1e-9 m²): it carries no weight
    sliver = ~(area > 0)
    area = np.where(sliver, 0.0, area)
    centroid = mom_p / np.where(sliver, 1.0, area)[:, None]
    centroid[sliver] = mesh.centroids[tri[sliver]]
    corners = mesh.nodes[mesh.triangles[tri]]
    c0, c1, c2 = corners[:, 0], corners[:, 1], corners[:, 2]
    l0 = np.einsum("ki,ki->k", centroid, np.cross(c1, c2))
    l1 = np.einsum("ki,ki->k", c0, np.cross(centroid, c2))
    l2 = np.einsum("ki,ki->k", c0, np.cross(c1, centroid))
    lam = np.column_stack([l0, l1, l2]) / (l0 + l1 + l2)[:, None]
    out_area: NDArray[np.float64] = area * mesh.radius**2 * mesh.area_correction[tri]
    return out_area, lam


def _assemble_sphere(
    mesh: Mesh,
    polys: NDArray[Any],
    in_r: NDArray[np.intp],
    in_t: NDArray[np.intp],
    cr: NDArray[np.intp],
    ct: NDArray[np.intp],
    chart: GnomonicChart,
    images: NDArray[Any],
    tri_ids: NDArray[np.intp] | None = None,
) -> scipy.sparse.csr_matrix:
    """:func:`_assemble` on a sphere mesh: ``in_t``/``ct`` index ``images`` (the triangle
    images in ``chart``'s plane), which are the mesh triangles ``tri_ids`` (default: all,
    in order); polygons are in ``chart``'s plane."""
    n_rows, n_nodes = len(polys), mesh.n_nodes
    ids = np.arange(len(images), dtype=np.intp) if tri_ids is None else tri_ids
    tris = mesh.triangles
    t_in = ids[in_t]
    rows = [np.repeat(in_r, 3)]
    cols = [tris[t_in].ravel()]
    data = [np.repeat(mesh.triangle_areas[t_in] / 3.0, 3)]
    if len(cr):
        parts, owner = _pieces(polys[cr], images[ct])
        if len(parts):
            tri = ids[ct[owner]]
            area, lam = _measure_on_triangles(mesh, chart, parts, tri)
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


def _cut_images(
    mesh: Mesh,
    polys: NDArray[Any],
    chart: GnomonicChart,
    images: NDArray[Any],
    tri_ids: NDArray[np.intp],
) -> scipy.sparse.csr_matrix:
    tree = shapely.STRtree(images)
    in_r, in_t = tree.query(polys, predicate="contains_properly")
    hit_r, hit_t = tree.query(polys, predicate="intersects")
    n_img = np.int64(len(images))
    cross = ~np.isin(hit_r.astype(np.int64) * n_img + hit_t, in_r.astype(np.int64) * n_img + in_t)
    return _assemble_sphere(
        mesh, polys, in_r, in_t, hit_r[cross], hit_t[cross], chart, images, tri_ids
    )


def cut_matrix_in_chart(
    mesh: Mesh, polygons: Sequence[Any], chart: GnomonicChart
) -> scipy.sparse.csr_matrix:
    """:func:`cut_matrix` of a sphere mesh with the polygons (geodesic edges) and every
    triangle the chart covers imaged in ``chart``'s plane (triangles not covered are left
    out: the polygons must not reach them)."""
    if not mesh.is_sphere:
        raise ValueError("cut_matrix_in_chart needs a sphere mesh")
    polys = _check_polygons(polygons)
    if len(polys) == 0:
        return scipy.sparse.csr_matrix((0, mesh.n_nodes))
    covered = chart.covers(mesh.nodes)
    tri_ids = np.flatnonzero(covered[mesh.triangles].all(axis=1)).astype(np.intp)
    xy = np.zeros((mesh.n_nodes, 2))
    xy[covered] = chart.to_plane(mesh.nodes[covered])
    images = shapely.polygons(xy[mesh.triangles[tri_ids]])
    return _cut_images(mesh, polys, chart, images, tri_ids)


def _half_planes(face: GnomonicChart, s: float, chart: GnomonicChart) -> NDArray[np.float64]:
    """The cone of ``face``'s square ``|X|, |Y| <= s`` (units of the radius) as half-planes
    ``a x + b y + c >= 0`` in ``chart``'s plane (metres): rows ``(a, b, c)``."""
    e1, e2, c = face.basis
    normals = np.stack([s * c - e1, s * c + e1, s * c - e2, s * c + e2])
    f1, f2, fc = chart.basis
    r = chart.radius
    out: NDArray[np.float64] = np.column_stack([normals @ f1 / r, normals @ f2 / r, normals @ fc])
    return out


def _clip_convex(ring: NDArray[np.float64], hp: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sutherland-Hodgman: the convex ring ``(k, 2)`` clipped by half-planes ``hp``."""
    out = ring
    for a, b, c in hp:
        if len(out) == 0:
            break
        val = out @ np.array([a, b]) + c
        nxt = np.roll(out, -1, axis=0)
        vn = np.roll(val, -1)
        pts: list[NDArray[np.float64]] = []
        for k in range(len(out)):
            if val[k] >= 0:
                pts.append(out[k])
            if (val[k] >= 0) != (vn[k] >= 0):
                t = val[k] / (val[k] - vn[k])
                pts.append(out[k] + t * (nxt[k] - out[k]))
        out = np.array(pts) if pts else np.zeros((0, 2))
    return out


_CUT_COVER_DEG: Final = 85.0
"""The cover of a cube face's chart while cutting its tile (see
:func:`cut_matrix_charts`)."""


def cut_matrix_charts(
    mesh: Mesh,
    polygons: Sequence[Any],
    charts: Sequence[GnomonicChart],
    *,
    atlas: CubeAtlas | None = None,
) -> scipy.sparse.csr_matrix:
    """Weights ``(R, N)`` for polygons with geodesic edges on a sphere mesh,
    ``polygons[r]`` given in the plane of ``charts[r]``, cut across the cube tiles of
    ``atlas`` (default ``CubeAtlas(mesh.radius)``); see the module docstring. Equals
    :func:`cut_matrix_in_chart` (one chart for everything) to round-off."""
    if not mesh.is_sphere:
        raise ValueError("cut_matrix_charts needs a sphere mesh")
    polys = _check_polygons(polygons)
    if len(polys) != len(charts):
        raise ValueError(f"{len(polys)} polygons but {len(charts)} charts")
    n_rows = len(polys)
    if n_rows == 0:
        return scipy.sparse.csr_matrix((0, mesh.n_nodes))
    atlas = atlas or CubeAtlas(mesh.radius)
    home = atlas.face_of(mesh.centroids)
    total = scipy.sparse.csr_matrix((n_rows, mesh.n_nodes))
    for f, tile in enumerate(atlas.faces):
        tri_ids = np.flatnonzero(home == f).astype(np.intp)
        if len(tri_ids) == 0:
            continue
        # the tile's triangles reach past the cube face (and on a coarse mesh past the
        # 60-degree cover, which is for choosing charts): map with the face's gnomonic
        # projection up to its horizon
        face = dataclasses.replace(tile, cover_deg=_CUT_COVER_DEG)
        corners = mesh.nodes[mesh.triangles[tri_ids]].reshape(-1, 3)
        img = face.to_plane(corners).reshape(-1, 3, 2)
        images = shapely.polygons(img)
        s = float(np.abs(img).max()) / face.radius * (1.0 + 1e-6)
        mapped: list[Any] = []
        rows: list[int] = []
        for r, (poly, chart) in enumerate(zip(polys, charts, strict=True)):
            x0, y0, x1, y1 = shapely.bounds(poly).tolist()
            pad = 1e-3 * max(x1 - x0, y1 - y0, 1.0)
            box = np.array(
                [
                    [x0 - pad, y0 - pad],
                    [x1 + pad, y0 - pad],
                    [x1 + pad, y1 + pad],
                    [x0 - pad, y1 + pad],
                ]
            )
            region = _clip_convex(box, _half_planes(face, s, chart))
            if len(region) < 3:
                continue
            part = shapely.intersection(poly, shapely.Polygon(region))
            part = shapely.make_valid(
                shapely.transform(part, lambda xy, c=chart, f=face: f.to_plane(c.from_plane(xy)))
            )
            part = shapely.union_all(
                [
                    g
                    for g in shapely.get_parts(part)
                    if shapely.get_type_id(g) in (_POLYGON, _MULTIPOLYGON)
                ]
            )
            if part.is_empty or shapely.area(part) <= 0:
                continue
            mapped.append(part)
            rows.append(r)
        if not mapped:
            continue
        w = _cut_images(mesh, _check_polygons(mapped), face, images, tri_ids)
        lift = scipy.sparse.csr_matrix(
            (np.ones(len(rows)), (np.asarray(rows), np.arange(len(rows)))),
            shape=(n_rows, len(rows)),
        )
        total = total + lift @ w
    out = scipy.sparse.csr_matrix(total)
    out.sum_duplicates()
    return out


def integrate_p1(mesh: Mesh, values: ArrayLike, polygon: Any) -> float:
    """``∫_{polygon ∩ mesh} f dA`` for nodal ``values`` (``(N,)``); exact for polygons."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.shape != (mesh.n_nodes,):
        raise ValueError(f"expected {mesh.n_nodes} nodal values, got shape {vals.shape}")
    return float(cut_weights(mesh, polygon) @ vals)
