"""River networks from HydroRIVERS reaches, with widths from GRWL.

:func:`build_river_network` turns HydroRIVERS reaches (lon/lat lines digitised downstream,
``NEXT_DOWN`` topology) into a :class:`~eranshahr.features.river.RiverLayer`:

1. keep reaches with ``UPLAND_SKM >= min_upland_km2`` and clip them to the bbox (a
   reach leaving and re-entering keeps its longest part);
2. build the downstream graph from ``NEXT_DOWN``: a kept reach whose end is exactly the
   start of its kept next reach flows into it; otherwise (next reach dropped, clipped
   away, or ``NEXT_DOWN == 0``) it ends at an **outlet**;
3. merge chains of reaches between sources, confluences and outlets into single edges
   (a reach with exactly one connected upstream reach continues that reach's edge);
4. project to the planar coordinates and simplify all edges together with a
   topology-preserving Douglas-Peucker (``simplify_tol`` metres; end points kept), whose
   vertices become the control points of centripetal Catmull-Rom edges (an edge whose
   curve would cross another or itself falls back to the straight polyline). Edges
   draining at least ``straight_min_upland_km2`` (the main stems embedded in the mesh)
   are straight polylines through the control points, so the feature's centreline is
   exactly the embedded constraint (the ``rivers`` effect finds the tagged mesh nodes on
   it; a Catmull-Rom curve strays up to ~1.5 km from its control polygon);
5. attach profiles at the control points: ``discharge`` = ``DIS_AV_CMS`` of the reach
   the point lies on; ``width`` = median GRWL ``width_m`` of the GRWL centreline points
   (river and tidal-river flags only) within ``grwl_radius`` of the point, or, where
   GRWL has none, the hydraulic-geometry estimate ``w = a Q^b`` (``a = 7.2``,
   ``b = 0.5``, ``Q`` the mean discharge in m³/s; Moody & Troutman 2002, as used for
   global river widths by Andreadis et al. 2013), at least ``min_width``; ``depth`` and
   ``velocity`` from continuity ``w d v = Q`` split by the hydraulic geometry
   (:meth:`~eranshahr.features.river.HydraulicGeometry.split`: ``d = c (a Q / w)^(f /
   (f + m))``, ``c = 0.27``, ``f = 0.39``, ``m = 0.11``; exactly ``d = c Q^f``,
   ``v = Q^m / (a c)`` where the width is the hydraulic one);
6. **unobserved channels**: HydroRIVERS discharges are WaterGAP's naturalised long-term
   means, which in arid endorheic basins carry hundreds of m³/s into the desert (the
   Tejen-Murghab "river" across the Karakum to the Caspian, the Helmand into the Hamun,
   wadis of Arabia). GRWL maps every river at least ``grwl_min_width`` (30 m) wide at
   mean flow from Landsat. An edge where GRWL sees a river at less than
   ``min_observed_fraction`` of the control points although its hydraulic width exceeds
   ``unobserved_factor`` times GRWL's limit is taken to be ephemeral, lost to the
   desert or diverted (the Kal-e Shur, the Atrek and the Tejen were all navigable by
   width alone): its discharge is capped at that of a channel ``grwl_min_width`` wide
   (``(30 / a)^(1/b)``, 17 m³/s), so it is shallow (0.8 m) and not navigable.
   The edge property ``discharge_capped`` is 1 there. (GRWL is modern: dams and
   diversions also dry rivers; see ``docs/p3-data.md``.)

Ids: edge ``river:<HYRIV_ID>`` of the edge's most downstream reach; nodes are the edges'
end points, identified by their exact coordinates: ``rivernode:<HYRIV_ID>`` of the reach
starting there (a source or a confluence), else ``rivernode:out.<HYRIV_ID>`` of the
(lowest-id) reach ending there (an outlet; two edges may share one, e.g. a confluence
whose outflow left the bbox). Edge properties: ``hyriv_id``, ``main_riv``,
``upland_km2`` (at the downstream end), ``ord_stra`` (max), ``length_km`` (sum),
``grwl_fraction`` (share of control points whose width is from GRWL) and ``endorheic``.

These are **modern** courses (see :mod:`eranshahr.data.sources.hydrorivers`); scenarios
override reaches whose ancient course differed (e.g. the Euphrates and Tigris in
Mesopotamia).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.data.grid import BBox, check_bbox
from eranshahr.data.licence import Licence
from eranshahr.data.vector import VectorTable
from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.features.network import NetworkEdge
from eranshahr.features.river import HydraulicGeometry, RiverLayer
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.layers.base import Points
from eranshahr.space.projection import Projection

__all__ = [
    "GRWL_RIVER_FLAGS",
    "HYDRAULIC_A",
    "HYDRAULIC_B",
    "RiverData",
    "RiverOptions",
    "build_river_network",
    "hydraulic_width",
    "map_river_data",
]

HYDRAULIC_A: Final = 7.2
"""Coefficient ``a`` of ``w = a Q^b`` (m, Q in m³/s); Moody & Troutman (2002)."""
HYDRAULIC_B: Final = 0.5
"""Exponent ``b`` of ``w = a Q^b``; Leopold & Maddock (1953), Moody & Troutman (2002)."""
GRWL_RIVER_FLAGS: Final = (0.0, 2.0)
"""GRWL ``lakeFlag`` values used for widths: 0 river, 2 tidal river (not lakes, canals)."""


def hydraulic_width(
    discharge: NDArray[np.float64] | float,
    *,
    a: float = HYDRAULIC_A,
    b: float = HYDRAULIC_B,
    min_width: float = 5.0,
) -> NDArray[np.float64]:
    """Hydraulic-geometry bankfull width ``max(a Q^b, min_width)`` in metres."""
    q = np.clip(np.asarray(discharge, dtype=np.float64), 0.0, None)
    out: NDArray[np.float64] = np.maximum(a * q**b, min_width)
    return out


@dataclass(frozen=True, slots=True)
class RiverOptions:
    """Parameters of :func:`build_river_network` (metres unless stated)."""

    min_upland_km2: float = 10_000.0
    """Keep reaches draining at least this area (km²)."""
    simplify_tol: float = 2_000.0
    """Douglas-Peucker tolerance for the control points."""
    tol: float = 25.0
    """The river layer's polygonisation tolerance."""
    grwl_radius: float = 1_000.0
    """Search radius for GRWL points around a control point."""
    width_a: float = HYDRAULIC_A
    width_b: float = HYDRAULIC_B
    min_width: float = 5.0
    """Smallest width (m); also the floor of the hydraulic-geometry fallback."""
    depth_c: float = 0.27
    """Coefficient ``c`` of ``d = c Q^f`` (m; Moody & Troutman 2002)."""
    depth_f: float = 0.39
    """Exponent ``f`` of ``d = c Q^f``."""
    grwl_min_width: float = 30.0
    """The narrowest river GRWL maps (m, Allen & Pavelsky 2018)."""
    unobserved_factor: float = 1.0
    """An edge whose median hydraulic width exceeds this many times ``grwl_min_width``
    should be in GRWL (step 6 of the module docstring)."""
    min_observed_fraction: float = 0.2
    """Below this share of control points with GRWL widths such an edge is unobserved."""
    straight_min_upland_km2: float | None = None
    """Edges draining at least this area (km²) are straight polylines through their
    control points instead of Catmull-Rom curves: set it to the threshold of the stems
    embedded in the mesh (``river_constraints``) so their centrelines coincide with the
    constraint curves (``None``: every edge is a curve unless it would cross)."""


@dataclass(frozen=True, eq=False)
class RiverData:
    """A river layer built from data, with what it came from (it is ``Licensed``)."""

    layer: RiverLayer
    licences: tuple[Licence, ...]
    provenance: Provenance
    reaches: Mapping[FeatureId, tuple[int, ...]]
    """HydroRIVERS ``HYRIV_ID`` of each edge's reaches, upstream to downstream."""
    width_from_grwl: Mapping[FeatureId, NDArray[np.bool_]]
    """Per edge and control point: whether the width is GRWL's (else hydraulic
    geometry)."""
    outlets: tuple[FeatureId, ...]
    """Outlet nodes (sea, endorheic sink, or where the network leaves the bbox), sorted."""
    control_points: Mapping[FeatureId, NDArray[np.float64]]
    """The simplified polyline (control points, planar metres) of each edge."""
    capped: tuple[FeatureId, ...] = ()
    """Edges whose discharge was capped as unobserved (step 6), sorted."""

    def edges_with(self, *, min_upland_km2: float) -> tuple[FeatureId, ...]:
        """Edges whose downstream upland area is at least ``min_upland_km2``."""
        return tuple(
            e for e in self.layer.ids if self.layer.properties(e)["upland_km2"] >= min_upland_km2
        )


def build_river_network(
    reaches: VectorTable,
    projection: Projection,
    *,
    bbox: BBox | Sequence[float],
    options: RiverOptions | None = None,
    widths: VectorTable | None = None,
    licences: Sequence[Licence] = (),
    source_detail: str = "",
) -> RiverData:
    """The river network of ``reaches`` inside ``bbox`` (see the module docstring).

    ``reaches``: HydroRIVERS columns ``HYRIV_ID``, ``NEXT_DOWN``, ``UPLAND_SKM``,
    ``DIS_AV_CMS``, ``ORD_STRA``, ``LENGTH_KM``, ``MAIN_RIV``, ``ENDORHEIC`` with lon/lat
    line geometries. ``widths``: GRWL points (columns ``lon``, ``lat``, ``width_m``,
    ``lakeFlag``) or ``None`` (hydraulic geometry everywhere). ``licences``: those of the
    inputs (recorded in the result and its provenance).
    """
    opts = options or RiverOptions()
    box = shapely.box(*check_bbox(bbox))
    keep = np.asarray(reaches["UPLAND_SKM"], dtype=np.float64) >= opts.min_upland_km2
    rows = np.flatnonzero(keep)
    ids = np.asarray(reaches["HYRIV_ID"], dtype=np.int64)
    nxt = np.asarray(reaches["NEXT_DOWN"], dtype=np.int64)

    lines: dict[int, NDArray[np.float64]] = {}
    row_of: dict[int, int] = {}
    for r in rows.tolist():
        geom = shapely.intersection(reaches.geometries[r], box)
        part = _longest_line(geom)
        if part is None:
            continue
        rid = int(ids[r])
        lines[rid] = shapely.get_coordinates(part)
        row_of[rid] = r
    if not lines:
        raise ValueError("no river reach above the threshold inside the bbox")

    def flows_into(rid: int) -> int | None:
        down = int(nxt[row_of[rid]])
        if down in lines and np.array_equal(lines[rid][-1], lines[down][0]):
            return down
        return None

    upstream: dict[int, list[int]] = {rid: [] for rid in lines}
    for rid in sorted(lines):
        down = flows_into(rid)
        if down is not None:
            upstream[down].append(rid)

    # chains: start at reaches without exactly one connected upstream reach
    chains: list[list[int]] = []
    for head in sorted(lines):
        if len(upstream[head]) == 1:
            continue
        chain = [head]
        cur = head
        while (down := flows_into(cur)) is not None and len(upstream[down]) == 1:
            chain.append(down)
            cur = down
        chains.append(chain)

    # nodes are the chains' end points, identified by exact lon/lat: a source or a
    # confluence is named after the reach starting there, an outlet after the (lowest)
    # reach ending there. Chains ending where another starts flow into it; two chains
    # ending at the same point (a confluence whose outflow was dropped) share the outlet.
    def key(c: NDArray[np.float64]) -> tuple[float, float]:
        return (float(c[0]), float(c[1]))

    starts: dict[tuple[float, float], int] = {}
    ends: dict[tuple[float, float], int] = {}
    for chain in chains:
        k0, k1 = key(lines[chain[0]][0]), key(lines[chain[-1]][-1])
        starts[k0] = min(starts.get(k0, chain[0]), chain[0])
        ends[k1] = min(ends.get(k1, chain[-1]), chain[-1])

    def node_at(k: tuple[float, float]) -> FeatureId:
        if k in starts:
            return feature_id("rivernode", str(starts[k]))
        return feature_id("rivernode", f"out.{ends[k]}")

    def start_node(chain: list[int]) -> FeatureId:
        return node_at(key(lines[chain[0]][0]))

    def end_node(chain: list[int]) -> FeatureId:
        return node_at(key(lines[chain[-1]][-1]))

    # projected, merged polylines
    edge_ids = [feature_id("river", str(chain[-1])) for chain in chains]
    merged_ll = [
        np.concatenate([lines[chain[0]], *(lines[r][1:] for r in chain[1:])]) for chain in chains
    ]
    merged = [projection.forward(c) for c in merged_ll]
    nodes: dict[FeatureId, tuple[float, float]] = {}
    for chain, xy in zip(chains, merged, strict=True):
        for nid, p in ((start_node(chain), xy[0]), (end_node(chain), xy[-1])):
            nodes.setdefault(nid, (float(p[0]), float(p[1])))
    # snap the shared ends exactly onto the node coordinates (projection is pointwise, so
    # equal lon/lat gave equal x/y already; this only guards against -0.0 and the like)
    for chain, xy in zip(chains, merged, strict=True):
        xy[0] = nodes[start_node(chain)]
        xy[-1] = nodes[end_node(chain)]
    simplified = _simplify_all(merged, opts.simplify_tol)
    col = reaches.columns
    straight = [
        opts.straight_min_upland_km2 is not None
        and float(col["UPLAND_SKM"][row_of[chain[-1]]]) >= opts.straight_min_upland_km2
        for chain in chains
    ]
    curves = _curves(simplified, opts.tol, straight)

    # profiles
    hg = HydraulicGeometry(opts.width_a, opts.width_b, opts.depth_c, opts.depth_f)
    grwl_xy, grwl_w = _grwl_points(widths, projection)
    tree = cKDTree(grwl_xy) if len(grwl_xy) else None
    widths_out: dict[FeatureId, NDArray[np.float64]] = {}
    discharges: dict[FeatureId, NDArray[np.float64]] = {}
    depths: dict[FeatureId, NDArray[np.float64]] = {}
    velocities: dict[FeatureId, NDArray[np.float64]] = {}
    capped: list[FeatureId] = []
    q_cap = float(hg.discharge(opts.grwl_min_width))
    from_grwl: dict[FeatureId, NDArray[np.bool_]] = {}
    props: dict[FeatureId, dict[str, float]] = {}
    reach_map: dict[FeatureId, tuple[int, ...]] = {}
    control: dict[FeatureId, NDArray[np.float64]] = {}
    for eid, chain, pts in zip(edge_ids, chains, simplified, strict=True):
        reach_lines = [shapely.linestrings(projection.forward(lines[r])) for r in chain]
        q_reach = np.array([float(col["DIS_AV_CMS"][row_of[r]]) for r in chain])
        dist = np.stack(
            [shapely.distance(shapely.points(pts), line) for line in reach_lines], axis=1
        )
        q = q_reach[np.argmin(dist, axis=1)]
        found = np.zeros(len(pts), dtype=bool)
        observed = np.zeros(len(pts))
        if tree is not None:
            for k, near in enumerate(tree.query_ball_point(pts, opts.grwl_radius)):
                if near:
                    observed[k] = float(np.median(grwl_w[near]))
                    found[k] = True
        unobserved = (
            tree is not None
            and found.mean() < opts.min_observed_fraction
            and float(np.median(hg.width(q))) > opts.unobserved_factor * opts.grwl_min_width
        )
        # the width stays that of the natural (uncapped) discharge: it is the channel
        # the river has (irrigation and crossings use it); only the flow in it is capped
        w = hydraulic_width(q, a=opts.width_a, b=opts.width_b, min_width=opts.min_width)
        w = np.where(found, np.maximum(observed, opts.min_width), w)
        if unobserved:
            q = np.minimum(q, q_cap)
            capped.append(eid)
        depth, vel = hg.split(w, q)
        found.setflags(write=False)
        pts.setflags(write=False)
        widths_out[eid], discharges[eid], from_grwl[eid] = w, q, found
        depths[eid], velocities[eid] = depth, vel
        last = row_of[chain[-1]]
        props[eid] = {
            "hyriv_id": float(chain[-1]),
            "main_riv": float(col["MAIN_RIV"][last]),
            "upland_km2": float(col["UPLAND_SKM"][last]),
            "ord_stra": float(max(col["ORD_STRA"][row_of[r]] for r in chain)),
            "length_km": float(sum(col["LENGTH_KM"][row_of[r]] for r in chain)),
            "endorheic": float(col["ENDORHEIC"][last]),
            "grwl_fraction": float(found.mean()),
            "discharge_capped": float(unobserved),
        }
        reach_map[eid] = tuple(chain)
        control[eid] = pts

    edges = {
        eid: NetworkEdge(curve, start_node(chain), end_node(chain))
        for eid, chain, curve in zip(edge_ids, chains, curves, strict=True)
    }
    layer = RiverLayer(
        nodes,
        edges,
        tol=opts.tol,
        widths=widths_out,
        discharges=discharges,
        depths=depths,
        velocities=velocities,
        properties=props,
    )
    outlets = tuple(sorted({end_node(c) for c in chains} - {start_node(c) for c in chains}))
    n_grwl = sum(int(f.sum()) for f in from_grwl.values())
    n_ctrl = sum(len(f) for f in from_grwl.values())
    detail = (
        f"{source_detail + '; ' if source_detail else ''}{len(edges)} edges from "
        f"{sum(len(c) for c in chains)} reaches with upland >= {opts.min_upland_km2:g} km2, "
        f"Douglas-Peucker {opts.simplify_tol:g} m; widths: GRWL median within "
        f"{opts.grwl_radius:g} m at {n_grwl}/{n_ctrl} control points, elsewhere "
        f"w = {opts.width_a:g} Q^{opts.width_b:g} (min {opts.min_width:g} m); depth and "
        f"velocity by continuity with d = {opts.depth_c:g} Q^{opts.depth_f:g}; "
        f"{len(capped)} edges unobserved by GRWL with discharge capped at {q_cap:.3g} m3/s"
    )
    lics = tuple(licences)
    if lics:
        detail += "; " + "; ".join(lic.detail() for lic in lics)
    return RiverData(
        layer=layer,
        licences=lics,
        provenance=Provenance.of(Source(SourceKind.HISTORICAL, "hydrorivers", detail)),
        reaches=MappingProxyType(reach_map),
        width_from_grwl=MappingProxyType(from_grwl),
        outlets=outlets,
        control_points=MappingProxyType(control),
        capped=tuple(sorted(capped)),
    )


def _longest_line(geom: Any) -> Any:
    if geom is None or shapely.is_empty(geom):
        return None
    parts = [g for g in shapely.get_parts(shapely.line_merge(geom)) if g.geom_type == "LineString"]
    parts = [g for g in parts if g.length > 0]
    if not parts:
        return None
    return max(parts, key=lambda g: (g.length, tuple(g.coords[0])))


def _simplify_all(lines: list[NDArray[np.float64]], tol: float) -> list[NDArray[np.float64]]:
    """Topology-preserving Douglas-Peucker of all lines together (end points kept)."""
    multi = shapely.multilinestrings([shapely.linestrings(c) for c in lines])
    simple = shapely.simplify(multi, tol, preserve_topology=True)
    parts = shapely.get_parts(simple)
    out: list[NDArray[np.float64]] = []
    if len(parts) == len(lines):
        for orig, part in zip(lines, parts, strict=True):
            c = shapely.get_coordinates(part)
            if not (np.array_equal(c[0], orig[0]) and np.array_equal(c[-1], orig[-1])):
                break
            out.append(_dedupe(c))
        else:
            return out
    # fall back to simplifying line by line (rare: GEOS reordered or merged parts)
    return [
        _dedupe(shapely.get_coordinates(shapely.simplify(shapely.linestrings(c), tol)))
        for c in lines
    ]


def _dedupe(c: NDArray[np.float64]) -> NDArray[np.float64]:
    keep = np.ones(len(c), dtype=bool)
    keep[1:] = np.any(c[1:] != c[:-1], axis=1)
    out: NDArray[np.float64] = np.array(c[keep], dtype=np.float64)
    return out


def _curves(
    points: list[NDArray[np.float64]], tol: float, straight: Sequence[bool]
) -> list[CatmullRom | Polyline]:
    """Catmull-Rom curves through the points (straight polylines where ``straight``),
    replaced by the straight polyline for any edge whose curve self-intersects or crosses
    another edge away from shared ends."""
    curves: list[CatmullRom | Polyline] = [
        Polyline(p) if s else CatmullRom(p) for p, s in zip(points, straight, strict=True)
    ]
    for _ in range(len(curves) + 1):
        bad = _crossing_edges(curves, tol)
        if not bad:
            return curves
        changed = False
        for k in sorted(bad):
            if isinstance(curves[k], CatmullRom):
                curves[k] = Polyline(points[k])
                changed = True
        if not changed:
            return curves  # polylines that still cross: let RiverLayer report it
    return curves


def _crossing_edges(curves: Sequence[CatmullRom | Polyline], tol: float) -> set[int]:
    geoms = np.array([shapely.linestrings(c.polyline(tol)) for c in curves], dtype=object)
    bad = {k for k, g in enumerate(geoms) if not g.is_simple}
    tree = shapely.STRtree(geoms)
    left, right = tree.query(geoms, predicate="intersects")
    for i, j in zip(left.tolist(), right.tolist(), strict=True):
        if i >= j:
            continue
        ends = {
            tuple(p)
            for c in (curves[i], curves[j])
            for p in (c.control_points[0], c.control_points[-1])
        }
        touch = shapely.get_coordinates(shapely.intersection(geoms[i], geoms[j]))
        if any(tuple(p) not in ends for p in touch):
            bad.update((i, j))
    return bad


def _grwl_points(
    widths: VectorTable | None, projection: Projection
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if widths is None or len(widths) == 0:
        return np.empty((0, 2)), np.empty(0)
    ok = np.isin(widths["lakeFlag"], GRWL_RIVER_FLAGS) & (widths["width_m"] > 0)
    lonlat = np.column_stack([widths["lon"][ok], widths["lat"][ok]])
    return projection.forward(lonlat), np.asarray(widths["width_m"][ok], dtype=np.float64)


def map_river_data(data: RiverData, fn: Callable[[Points], Points]) -> RiverData:
    """``data`` with every coordinate of its river layer (nodes, control points, Catmull-Rom
    phantoms) and :attr:`RiverData.control_points` mapped by ``fn`` (plane to plane, e.g.
    from a study area's projection into a sphere patch's chart): the same vertices, edges,
    ids, profiles and properties, so mesh nodes built on the vertices stay on them."""
    layer = data.layer
    net = layer.network

    def curve(c: Any) -> Any:
        pts = np.asarray(fn(np.asarray(c.control_points, dtype=np.float64)), dtype=np.float64)
        if isinstance(c, CatmullRom):
            sp = None if c.start_phantom is None else fn(np.asarray(c.start_phantom))[0]
            ep = None if c.end_phantom is None else fn(np.asarray(c.end_phantom))[0]
            return CatmullRom(pts, False, c.alpha, start_phantom=sp, end_phantom=ep)
        if isinstance(c, Polyline):
            return Polyline(pts)
        raise TypeError(f"cannot map a {type(c).__name__} river curve")

    node_ids = sorted(layer.nodes)
    xy = np.asarray(fn(np.array([layer.nodes[n] for n in node_ids], dtype=np.float64)))
    nodes = {n: xy[k] for k, n in enumerate(node_ids)}
    edges = {
        e: NetworkEdge(curve(edge.curve), edge.start, edge.end) for e, edge in layer.edges.items()
    }
    profiles = {e: layer.profile(e) for e in layer.ids}

    def optional(name: str) -> dict[FeatureId, Any] | None:
        vals = {e: getattr(p, name) for e, p in profiles.items()}
        if all(v is None for v in vals.values()):
            return None
        return {e: v for e, v in vals.items() if v is not None}

    mapped = RiverLayer(
        nodes,
        edges,
        tol=layer.tol,
        widths={e: p.width for e, p in profiles.items()},
        discharges=optional("discharge"),
        properties={e: dict(net.properties(e)) for e in layer.ids},
        origins={e: net.origin(e) for e in layer.ids},
        depths=optional("depth"),
        velocities=optional("velocity"),
    )
    control = {
        e: np.asarray(fn(np.asarray(v, dtype=np.float64)), dtype=np.float64)
        for e, v in data.control_points.items()
    }
    return replace(data, layer=mapped, control_points=MappingProxyType(control))
