"""Border geometry on local charts (P6, ``docs/p6-borders.md`` §2.3).

The model code of P6 moves frontiers through these functions only; they map the edge's
control points to a :class:`~eranshahr.space.chart.Chart`'s plane, compute there, and map
the result back to global coordinates before editing the
:class:`~eranshahr.features.partition.PartitionLayer`. With the
:class:`~eranshahr.space.chart.IdentityChart` of a planar run no mapping happens and the
results are exactly those of computing on the stored coordinates.

- :func:`frontier_normals`: unit normals at an edge's interior control points, from its
  left face to its right face (the left face walks the edge from ``start`` to ``end``);
- :func:`displaced`: the layer with the interior control points moved along those normals
  by given true distances (one validated edit);
- :func:`resample_edge`: keep the control point spacing between bounds (remove points
  closer than ``min_spacing`` to the previous kept one, then insert points on the curve
  where a segment is longer than ``max_spacing``; inserting and removing points changes
  the shape of a Catmull-Rom curve slightly, as any such edit does);
- :func:`distance_to_edges`: true distance from points to a set of edges.

Errors: unknown edges ``KeyError``; snapped edges and invalid results ``TopologyError``
(the input layer is unchanged); bad arguments ``ValueError``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.features.partition import EdgeCurve, PartitionLayer
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.layers.base import Points, as_points
from eranshahr.space.chart import Chart, is_identity

__all__ = ["displaced", "distance_to_edges", "frontier_normals", "resample_edge"]


def _plane_curve(curve: EdgeCurve, chart: Chart) -> EdgeCurve:
    """The edge's curve interpolated in the chart's plane (the curve itself for the
    identity chart)."""
    if is_identity(chart):
        return curve
    pts = chart.to_plane(curve.control_points)
    if isinstance(curve, CatmullRom):
        sp = None if curve.start_phantom is None else chart.to_plane(curve.start_phantom)[0]
        ep = None if curve.end_phantom is None else chart.to_plane(curve.end_phantom)[0]
        return CatmullRom(pts, False, curve.alpha, start_phantom=sp, end_phantom=ep)
    return Polyline(pts)


def _mean_scale(chart: Chart, xy: Points) -> NDArray[np.float64]:
    s = chart.scale(xy)
    out: NDArray[np.float64] = 0.5 * (s[:, 0] + s[:, 1])
    return out


def frontier_normals(layer: PartitionLayer, edge_id: int, chart: Chart) -> Points:
    """``(n - 2, 2)`` unit normals (in the chart's plane) at the interior control points
    of edge ``edge_id``, pointing from its left face to its right face. On a Catmull-Rom
    edge the normal is perpendicular to the curve's tangent at the point; on a polyline
    edge to the sum of the unit directions of the two segments meeting there."""
    curve = _plane_curve(layer.edges[edge_id].curve, chart)
    n = len(curve.control_points)
    if n <= 2:
        return np.zeros((0, 2), dtype=np.float64)
    if isinstance(curve, CatmullRom):
        tangent = curve.derivative(np.arange(1, n - 1, dtype=np.float64))
    else:
        p = curve.control_points
        d = np.diff(p, axis=0)
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        tangent = d[:-1] + d[1:]
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError(f"edge {edge_id}: the curve has no direction at a control point")
    t = tangent / norm
    out: Points = np.column_stack([t[:, 1], -t[:, 0]])
    return out


def displaced(
    layer: PartitionLayer, edge_id: int, offsets: ArrayLike, chart: Chart
) -> PartitionLayer:
    """The layer with the interior control points of ``edge_id`` moved along
    :func:`frontier_normals` by ``offsets`` (``(n - 2,)`` true metres; positive toward the
    right face), as one edit (:meth:`PartitionLayer.move_control_points`)."""
    curve = layer.edges[edge_id].curve
    n = len(curve.control_points)
    off = np.asarray(offsets, dtype=np.float64).reshape(-1)
    if off.shape != (n - 2,) or not np.all(np.isfinite(off)):
        raise ValueError(f"edge {edge_id}: need {n - 2} finite offsets, got shape {off.shape}")
    if n <= 2:
        return layer
    normals = frontier_normals(layer, edge_id, chart)
    plane = chart.to_plane(curve.control_points[1:-1])
    moved = plane + normals * (off * _mean_scale(chart, plane))[:, None]
    return layer.move_control_points(edge_id, range(1, n - 1), chart.from_plane(moved))


def resample_edge(
    layer: PartitionLayer,
    edge_id: int,
    *,
    max_spacing: float,
    min_spacing: float,
    chart: Chart,
) -> PartitionLayer:
    """The layer with the control points of ``edge_id`` respaced (true metres; see the
    module docstring). The end points stay. Returns ``layer`` itself when nothing
    changes."""
    if not (0 < min_spacing < max_spacing and math.isfinite(max_spacing)):
        raise ValueError(f"need 0 < min_spacing < max_spacing, got {min_spacing}, {max_spacing}")
    curve = _plane_curve(layer.edges[edge_id].curve, chart)
    plane = curve.control_points
    n = len(plane)
    scale = _mean_scale(chart, plane)
    keep = [0]
    for i in range(1, n - 1):
        j = keep[-1]
        d = float(np.linalg.norm(plane[i] - plane[j])) / float(0.5 * (scale[i] + scale[j]))
        if d >= min_spacing:
            keep.append(i)
    keep.append(n - 1)
    pts: list[NDArray[np.float64]] = []
    for a, b in itertools.pairwise(keep):
        pts.append(plane[a])
        d = float(np.linalg.norm(plane[b] - plane[a])) / float(0.5 * (scale[a] + scale[b]))
        k = math.ceil(d / max_spacing)
        if k > 1:
            s = np.arange(1, k, dtype=np.float64) / k
            if b == a + 1 and isinstance(curve, CatmullRom):  # on the curve
                pts.extend(curve.evaluate(a + s))
            else:  # a polyline, or points removed in between: along the chord
                pts.extend(plane[a] + s[:, None] * (plane[b] - plane[a]))
    pts.append(plane[-1])
    new = np.array(pts, dtype=np.float64)
    if len(new) == n and len(keep) == n:
        return layer
    glob = chart.from_plane(new)
    old = layer.edges[edge_id].curve.control_points
    glob[0], glob[-1] = old[0], old[-1]  # exact end vertices whatever the chart
    return layer.replace_edge_points(edge_id, glob)


def distance_to_edges(
    layer: PartitionLayer, edge_ids: Sequence[int], pts: ArrayLike, chart: Chart
) -> NDArray[np.float64]:
    """True distance (m) from each point to the nearest of the edges (their polylines at
    the layer's ``tol``); ``inf`` without edges. With the identity chart this is exactly
    ``shapely.distance`` on the stored coordinates."""
    points = as_points(pts)
    if not len(edge_ids):
        return np.full(len(points), math.inf)
    lines = [layer.edge_polyline(e) for e in edge_ids]
    if is_identity(chart):
        geom = shapely.multilinestrings([shapely.linestrings(p) for p in lines])
        out: NDArray[np.float64] = shapely.distance(shapely.points(points), geom)
        return out
    plane_pts = chart.to_plane(points)
    geom = shapely.multilinestrings([shapely.linestrings(chart.to_plane(p)) for p in lines])
    d = shapely.distance(shapely.points(plane_pts), geom)
    result: NDArray[np.float64] = d / _mean_scale(chart, plane_pts)
    return result
