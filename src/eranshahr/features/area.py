"""AreaLayer: mutually non-overlapping closed curves (city extents).

Owner: impl-areanet.

Each area is a closed curve (``CatmullRom(closed=True)`` or a closed ``Polyline``) keyed
by ``FeatureId``. Areas may straddle partition faces; they may touch but their interiors
never intersect. Immutable: edits return a new layer or raise ``TopologyError``.

Validation is done on the polygons at ``tol`` (metres, fixed per layer): an outline must
be a simple ring, and two areas overlap iff their polygons' interiors intersect (DE-9IM
``T********``); touching boundaries is allowed. Every query uses that same ``tol``.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cached_property
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.features.base import AREA, FeatureLayer, Properties, freeze_properties
from eranshahr.features.cut import cut_matrix
from eranshahr.features.ids import FeatureId, parse_id
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.features.topology import TopologyError
from eranshahr.layers.base import as_points
from eranshahr.mesh.fields import MeshField

__all__ = ["AreaLayer"]

type Outline = CatmullRom | Polyline

_OVERLAP: Final = "T********"
"""DE-9IM pattern of two polygons whose interiors intersect."""
_EMPTY: Final[Properties] = freeze_properties(None)


class AreaLayer:
    """An immutable set of non-overlapping areas. ``tol`` in metres."""

    kind: Final = AREA

    def __init__(
        self,
        areas: Mapping[FeatureId, Outline] | None = None,
        *,
        tol: float,
        properties: Mapping[FeatureId, Properties] | None = None,
    ) -> None:
        """Validate (closed, simple, non-overlapping; properties only for known ids).

        ``ValueError`` for a bad ``tol`` or an invalid feature id, ``TypeError`` for an
        outline that is not a ``CatmullRom``/``Polyline``, ``KeyError`` for properties of
        an unknown id, ``TopologyError`` for an open or non-simple outline or two
        overlapping areas.
        """
        t = float(tol)
        if not (np.isfinite(t) and t > 0):
            raise ValueError(f"tol must be positive and finite, got {tol}")
        outlines = {parse_id(fid): outline for fid, outline in (areas or {}).items()}
        polys = {fid: _polygon(fid, outline, t) for fid, outline in outlines.items()}
        props: dict[FeatureId, Properties] = {}
        for fid, p in (properties or {}).items():
            if fid not in outlines:
                raise KeyError(f"properties given for unknown area {fid}")
            props[fid] = freeze_properties(p)
        self._init(t, outlines, polys, props)
        ids = self._ids
        geoms = np.array([self._polys[f] for f in ids], dtype=object)
        if len(ids) > 1:
            a, b = self._tree.query(geoms, predicate="intersects")
            keep = a < b
            a, b = a[keep], b[keep]
            bad = shapely.relate_pattern(geoms[a], geoms[b], _OVERLAP)
            if bad.any():
                k = int(np.flatnonzero(bad)[np.lexsort((b[bad], a[bad]))[0]])
                raise TopologyError(f"areas {ids[a[k]]} and {ids[b[k]]} overlap")

    def _init(
        self,
        tol: float,
        outlines: Mapping[FeatureId, Outline],
        polys: Mapping[FeatureId, Any],
        props: Mapping[FeatureId, Properties],
    ) -> None:
        ids = tuple(sorted(outlines))
        self._tol = tol
        self._ids = ids
        self._outlines: Mapping[FeatureId, Outline] = MappingProxyType(
            {f: outlines[f] for f in ids}
        )
        self._polys: Mapping[FeatureId, Any] = MappingProxyType({f: polys[f] for f in ids})
        self._props: Mapping[FeatureId, Properties] = MappingProxyType(
            {f: props[f] for f in sorted(props) if props[f]}
        )

    @classmethod
    def _make(
        cls,
        tol: float,
        outlines: Mapping[FeatureId, Outline],
        polys: Mapping[FeatureId, Any],
        props: Mapping[FeatureId, Properties],
    ) -> AreaLayer:
        """A layer from already validated parts (no checks)."""
        layer = cls.__new__(cls)
        layer._init(tol, outlines, polys, props)
        return layer

    @cached_property
    def _tree(self) -> Any:
        """STRtree over the polygons; item ``k`` is area ``ids[k]``."""
        return shapely.STRtree([self._polys[f] for f in self._ids])

    def __repr__(self) -> str:
        return f"AreaLayer({len(self._ids)} areas, tol={self._tol:g})"

    # -- FeatureLayer protocol --------------------------------------------------------

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        return self._ids

    def geometry(self, fid: FeatureId) -> Any:
        """The area as a shapely ``Polygon`` (polygonised at the layer's ``tol``)."""
        return self._polys[self._known(fid)]

    def properties(self, fid: FeatureId) -> Properties:
        return self._props.get(self._known(fid), _EMPTY)

    # -- queries -----------------------------------------------------------------------

    @property
    def tol(self) -> float:
        return self._tol

    def outline(self, fid: FeatureId) -> Outline:
        return self._outlines[self._known(fid)]

    def area(self, fid: FeatureId) -> float:
        """Area in square metres."""
        return float(shapely.area(self.geometry(fid)))

    def overlap_fractions(
        self, partition: FeatureLayer
    ) -> Mapping[FeatureId, Mapping[FeatureId, float]]:
        """For each area, the fraction of its area inside each feature of ``partition`` (any
        layer with areal, mutually non-overlapping features, typically a
        ``PartitionLayer``) that it meets: ``{area_id: {face_id: fraction}}``, only
        non-zero entries, fractions in ``(0, 1]`` summing to at most 1 (less if the area
        extends outside the partition's domain). ``TypeError`` for non-areal features.

        Every area of the layer is a key (an area outside the partition maps to an empty
        mapping); inner mappings are sorted by face id. Fractions are intersection areas
        divided by the area's own; if round-off makes them sum above 1 they are scaled
        down to sum to exactly 1."""
        return self._fractions(self._ids, partition)

    def primary_face(self, fid: FeatureId, partition: FeatureLayer) -> FeatureId | None:
        """The face holding the largest share of area ``fid`` (ties: smallest face id);
        ``None`` if the area lies outside the partition. "Which polity owns this city"."""
        shares = self._fractions((self._known(fid),), partition)[fid]
        if not shares:
            return None
        return min(shares, key=lambda face: (-shares[face], face))

    def locate(self, points: ArrayLike) -> NDArray[np.intp]:
        """Index into :attr:`ids` of the area containing each point, ``-1`` if none.

        Boundaries count as inside (as in ``region_mask``); a point on the boundary shared
        by two touching areas goes to the one with the smaller index."""
        pts = as_points(points)
        out = np.full(len(pts), len(self._ids), dtype=np.intp)
        if len(pts) and self._ids:
            qi, ti = self._tree.query(shapely.points(pts), predicate="intersects")
            np.minimum.at(out, qi, ti.astype(np.intp))
        out[out == len(self._ids)] = -1
        return out

    def integrate(self, field: MeshField) -> Mapping[FeatureId, float]:
        """``∫ field dA`` over each area (the part inside the mesh).

        Exact for the polygons (``features.cut.cut_matrix``)."""
        if not self._ids:
            return MappingProxyType({})
        weights = cut_matrix(field.mesh, [self._polys[f] for f in self._ids])
        totals = np.asarray(weights @ field.values, dtype=np.float64).reshape(-1)
        return MappingProxyType({f: float(v) for f, v in zip(self._ids, totals, strict=True)})

    # -- edits --------------------------------------------------------------------------

    def add(
        self, fid: FeatureId, outline: Outline, properties: Properties | None = None
    ) -> AreaLayer:
        """Add an area. ``TopologyError`` if ``fid`` exists, the outline is not closed or
        not simple, or it overlaps an existing area."""
        fid = parse_id(fid)
        if fid in self._outlines:
            raise TopologyError(f"area {fid} already exists")
        poly = self._checked(fid, outline)
        props = dict(self._props)
        if properties:
            props[fid] = freeze_properties(properties)
        return self._make(
            self._tol, {**self._outlines, fid: outline}, {**self._polys, fid: poly}, props
        )

    def remove(self, fid: FeatureId) -> AreaLayer:
        """The layer without area ``fid`` (``KeyError`` if unknown)."""
        self._known(fid)
        return self._make(
            self._tol,
            {f: o for f, o in self._outlines.items() if f != fid},
            {f: p for f, p in self._polys.items() if f != fid},
            {f: p for f, p in self._props.items() if f != fid},
        )

    def replace(self, fid: FeatureId, outline: Outline) -> AreaLayer:
        """Deform an area to a new outline (same checks as :meth:`add`, ignoring itself).
        Properties are kept. ``KeyError`` if ``fid`` is unknown."""
        self._known(fid)
        poly = self._checked(fid, outline)
        return self._make(
            self._tol,
            {**self._outlines, fid: outline},
            {**self._polys, fid: poly},
            self._props,
        )

    def move_control_point(self, fid: FeatureId, index: int, xy: ArrayLike) -> AreaLayer:
        """:meth:`replace` with control point ``index`` of the outline moved to ``xy``
        (``IndexError``/``ValueError`` from the curve for a bad index or a point that
        would repeat its neighbour)."""
        return self.replace(fid, self.outline(fid).moved(index, xy))

    def with_properties(self, fid: FeatureId, properties: Properties) -> AreaLayer:
        """The layer with the properties of ``fid`` replaced (``KeyError`` if unknown)."""
        self._known(fid)
        return self._make(
            self._tol,
            self._outlines,
            self._polys,
            {**self._props, fid: freeze_properties(properties)},
        )

    # -- helpers ------------------------------------------------------------------------

    def _known(self, fid: FeatureId) -> FeatureId:
        if fid not in self._outlines:
            raise KeyError(f"no area {fid}")
        return fid

    def _checked(self, fid: FeatureId, outline: Outline) -> Any:
        """The polygon of ``outline`` for area ``fid``, checked against every other area."""
        poly = _polygon(fid, outline, self._tol)
        if self._ids:
            hits = np.sort(self._tree.query(poly, predicate="intersects"))
            for k in hits:
                other = self._ids[int(k)]
                if other != fid and shapely.relate_pattern(poly, self._polys[other], _OVERLAP):
                    raise TopologyError(f"area {fid} would overlap area {other}")
        return poly

    def _fractions(
        self, ids: tuple[FeatureId, ...], partition: FeatureLayer
    ) -> Mapping[FeatureId, Mapping[FeatureId, float]]:
        faces = tuple(partition.ids)
        geoms = []
        for face in faces:
            g = partition.geometry(face)
            if shapely.get_type_id(g) not in (3, 6):
                raise TypeError(f"feature {face} of the partition is not areal ({g.geom_type})")
            geoms.append(g)
        shares: dict[FeatureId, dict[FeatureId, float]] = {f: {} for f in ids}
        if faces and ids:
            mine = np.array([self._polys[f] for f in ids], dtype=object)
            qi, ti = shapely.STRtree(geoms).query(mine, predicate="intersects")
            if len(qi):
                order = np.lexsort((ti, qi))
                qi, ti = qi[order], ti[order]
                face_geoms = np.array(geoms, dtype=object)
                inter = shapely.area(shapely.intersection(mine[qi], face_geoms[ti]))
                frac = inter / shapely.area(mine[qi])
                for q, t, x in zip(qi, ti, frac, strict=True):
                    if x > 0:
                        shares[ids[int(q)]][faces[int(t)]] = min(float(x), 1.0)
        out: dict[FeatureId, Mapping[FeatureId, float]] = {}
        for fid, row in shares.items():
            total = sum(row.values())
            if total > 1.0:
                row = {face: x / total for face, x in row.items()}
            out[fid] = MappingProxyType({face: row[face] for face in sorted(row)})
        return MappingProxyType(out)


def _polygon(fid: FeatureId, outline: Outline, tol: float) -> Any:
    """The validated polygon of ``outline`` at ``tol``."""
    if not isinstance(outline, CatmullRom | Polyline):
        raise TypeError(f"area {fid}: outline must be a CatmullRom or Polyline, got {outline!r}")
    if not outline.closed:
        raise TopologyError(f"area {fid}: outline is not closed")
    ring = outline.polyline(tol)
    lr = shapely.LinearRing(ring)
    if not shapely.is_simple(lr):
        raise TopologyError(f"area {fid}: outline intersects itself")
    poly = shapely.Polygon(lr)
    if not (shapely.is_valid(poly) and shapely.area(poly) > 0):
        raise TopologyError(f"area {fid}: outline does not bound a valid polygon")
    shapely.prepare(poly)
    return poly
