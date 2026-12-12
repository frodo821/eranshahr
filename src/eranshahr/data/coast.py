"""Coastlines and rivers as mesh constraints, and the land-fraction field.

The mesh embeds the coastline and the stable main river stems as constraint curves
(:class:`~eranshahr.mesh.spec.ConstraintCurve`, tags :data:`COAST_TAG` and
:data:`~eranshahr.features.river.RIVER_TAG`). A :class:`~eranshahr.mesh.spec.MeshSpec`
rejects curves that cross, touch the domain boundary off a ring vertex, or come closer
than its smallest feature, so data are cleaned first:

- everything is projected to the planar coordinates;
- the **coastline** is the boundary of the land polygons after a morphological opening
  and closing by ``clean`` metres (spits, straits and bays narrower than about
  ``2 * clean`` are removed, so no two stretches of coast come closer than that), clipped
  to the domain shrunk by ``margin`` (it never reaches the boundary) and simplified with
  a topology-preserving Douglas-Peucker (``simplify_tol < clean``). Pieces shorter than
  ``min_length`` and closed rings (islands, lakes) enclosing less than ``min_length**2``
  are dropped;
- **river** constraints are the control polygons of the river layer's main stems (every
  control point becomes a mesh node; the Catmull-Rom centreline passes through them),
  clipped to the domain and to the cleaned land, each shrunk by ``margin``: they stop
  short of the coast instead of ending on it at a slightly different point;
- :func:`sanitize_constraints` finally drops any curve that would still violate the
  ``MeshSpec`` rules (reported, never silently).

:func:`land_fraction_field` gives the exact share of land around each node: the lumped L2
projection of the land indicator (``u_i = ∫_land φ_i / ∫ φ_i``, cut exactly), so its
integral is the land area.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import NDArray

from eranshahr.data.rivers import RiverData
from eranshahr.features.cut import cut_weights
from eranshahr.features.river import RIVER_TAG
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import FEATURE_REL_TOL, ConstraintCurve, Mesh
from eranshahr.space.projection import Projection

__all__ = [
    "COAST_TAG",
    "clean_land",
    "coast_constraints",
    "land_fraction_field",
    "project_geometry",
    "river_constraints",
    "sanitize_constraints",
]

COAST_TAG: Final = "coast"
"""Constraint tag of embedded coastlines."""


def project_geometry(geom: Any, projection: Projection, *, densify_deg: float = 0.05) -> Any:
    """A lon/lat shapely geometry in planar coordinates (segments longer than
    ``densify_deg`` degrees are subdivided first, since they curve in the projection)."""
    dense = shapely.segmentize(geom, densify_deg)
    return shapely.transform(dense, lambda c: projection.forward(c))


def _lines(geom: Any) -> list[Any]:
    out = []
    for part in shapely.get_parts(geom):
        if part.geom_type == "LineString" and part.length > 0:
            out.append(part)
        elif part.geom_type in ("MultiLineString", "GeometryCollection"):
            out += _lines(part)
    return out


def _polygons(geom: Any) -> Any:
    parts = [
        p
        for p in shapely.get_parts(shapely.make_valid(geom))
        if p.geom_type in ("Polygon", "MultiPolygon")
    ]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def clean_land(land: Any, clean: float) -> Any:
    """Land (planar polygons) after an opening and a closing by ``clean`` metres:
    features narrower than about ``2 * clean`` (spits, straits, narrow bays, tiny islands)
    are removed. ``clean <= 0`` returns the land unchanged (made valid)."""
    poly = _polygons(land)
    if clean <= 0 or poly.is_empty:
        return poly
    coarse = shapely.simplify(poly, clean / 4, preserve_topology=True)
    opened_closed = coarse.buffer(-clean).buffer(2 * clean).buffer(-clean)
    return _polygons(opened_closed)


def coast_constraints(
    land: Any,
    domain: Any,
    *,
    margin: float,
    simplify_tol: float,
    min_length: float,
    clean: float | None = None,
) -> tuple[ConstraintCurve, ...]:
    """Coastline constraint curves (tag :data:`COAST_TAG`) from planar ``land`` inside
    ``domain`` (a planar polygon) shrunk by ``margin`` (see the module docstring;
    ``clean`` defaults to ``1.25 * simplify_tol``). Ordered by their first vertex."""
    clean = 1.25 * simplify_tol if clean is None else clean
    inner = domain.buffer(-margin)
    boundary = shapely.intersection(clean_land(land, clean).boundary, inner)
    pieces = _lines(shapely.line_merge(boundary)) if not boundary.is_empty else []
    if not pieces:
        return ()
    simple = shapely.simplify(
        shapely.multilinestrings(pieces), simplify_tol, preserve_topology=True
    )
    out = []
    for part in _lines(simple):
        c = shapely.get_coordinates(part)
        closed = len(c) > 3 and np.array_equal(c[0], c[-1])
        if closed:
            if shapely.Polygon(c).area < min_length**2:
                continue
            out.append(ConstraintCurve(COAST_TAG, c[:-1], closed=True))
        elif part.length >= min_length:
            out.append(ConstraintCurve(COAST_TAG, c))
    return tuple(sorted(out, key=lambda cc: tuple(cc.points[0])))


def river_constraints(
    rivers: RiverData,
    domain: Any,
    *,
    min_upland_km2: float,
    margin: float,
    land: Any | None = None,
    min_length: float = 0.0,
) -> tuple[ConstraintCurve, ...]:
    """River constraint curves (tag ``"river"``): the control polygons of the edges with
    ``upland_km2 >= min_upland_km2``, clipped to ``domain`` and ``land`` (planar
    polygons) each shrunk by ``margin``. Confluences stay shared vertices. Pieces shorter
    than ``min_length`` are dropped."""
    region = domain.buffer(-margin)
    if land is not None:
        region = shapely.intersection(region, _polygons(land).buffer(-margin))
    out = []
    for eid in rivers.edges_with(min_upland_km2=min_upland_km2):
        line = shapely.linestrings(rivers.control_points[eid])
        for part in _lines(shapely.intersection(line, region)):
            if part.length >= max(min_length, 0.0):
                out.append(ConstraintCurve(RIVER_TAG, shapely.get_coordinates(part)))
    return tuple(sorted(out, key=lambda cc: tuple(cc.points[0])))


def sanitize_constraints(
    curves: Sequence[ConstraintCurve], outer: Any, *, min_size: float
) -> tuple[tuple[ConstraintCurve, ...], tuple[str, ...]]:
    """Drop curves that a ``MeshSpec`` with this ``min_size`` and ``outer`` ring would
    reject: a vertex within the smallest feature (``FEATURE_REL_TOL * min_size``) of a
    segment it is not an end of, a too-short segment, or a crossing away from shared
    vertices. Of two conflicting curves the later one is dropped (list the important
    ones first). Returns the kept curves and one note per dropped curve. Repeats until
    clean (dropping a curve only removes conflicts)."""
    tol = FEATURE_REL_TOL * min_size
    kept = list(curves)
    notes: list[str] = []
    ring = np.asarray(outer, dtype=np.float64)
    if len(ring) > 1 and np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
    while True:
        bad = _conflicts(kept, ring, tol)
        if not bad:
            return tuple(kept), tuple(notes)
        for k in sorted(bad, reverse=True):
            c = kept.pop(k)
            notes.append(
                f"dropped {c.tag} constraint starting at ({c.points[0, 0]:.0f}, "
                f"{c.points[0, 1]:.0f}) m ({len(c.points)} vertices): features closer than "
                f"{tol:g} m"
            )


def _conflicts(
    curves: Sequence[ConstraintCurve], ring: NDArray[np.float64], tol: float
) -> set[int]:
    """Indices of curves to drop: those violating the feature size on their own or
    against the boundary, and the later curve of each conflicting pair."""
    segs: list[NDArray[np.float64]] = [np.stack([ring, np.roll(ring, -1, axis=0)], axis=1)]
    owner: list[NDArray[np.intp]] = [np.full(len(ring), -1, dtype=np.intp)]
    for k, c in enumerate(curves):
        segs.append(c.segments)
        owner.append(np.full(len(c.segments), k, dtype=np.intp))
    seg = np.concatenate(segs)
    own = np.concatenate(owner)
    bad: set[int] = set()
    length = np.hypot(*(seg[:, 1] - seg[:, 0]).T)
    bad.update(int(o) for o in own[(length < tol) & (own >= 0)])
    verts = seg.reshape(-1, 2)
    vown = np.repeat(own, 2)
    tree = shapely.STRtree(shapely.linestrings(seg))
    vi, si = tree.query(shapely.points(verts), predicate="dwithin", distance=tol)
    p = verts[vi]
    is_end = np.all(p == seg[si, 0], axis=1) | np.all(p == seg[si, 1], axis=1)
    for v, s in zip(vi[~is_end].tolist(), si[~is_end].tolist(), strict=True):
        culprit = max(int(vown[v]), int(own[s]))  # the later curve (never the ring: -1)
        if culprit >= 0:
            bad.add(culprit)
    geoms = np.array([c.geometry for c in curves], dtype=object)
    if len(geoms):
        left, right = shapely.STRtree(geoms).query(geoms, predicate="intersects")
        for i, j in zip(left.tolist(), right.tolist(), strict=True):
            if i >= j:
                continue
            shared = {tuple(q) for q in curves[i].points} & {tuple(q) for q in curves[j].points}
            touch = shapely.get_coordinates(shapely.intersection(geoms[i], geoms[j]))
            if any(tuple(q) not in shared for q in touch):
                bad.add(j)
    return bad


def land_fraction_field(mesh: Mesh, land: Any) -> MeshField:
    """The land fraction at each node (``∫_land φ_i / ∫ φ_i``, in [0, 1]) from a planar
    land (Multi)Polygon; its integral is the land area inside the mesh."""
    poly = _polygons(land)
    if poly.is_empty:
        return MeshField(mesh, np.zeros(mesh.n_nodes))
    weights = cut_weights(mesh, poly)
    frac: NDArray[np.float64] = np.clip(weights / lumped_mass_vector(mesh), 0.0, 1.0)
    return MeshField(mesh, frac)
