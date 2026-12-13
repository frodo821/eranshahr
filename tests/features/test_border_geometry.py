"""Border geometry (P6a): the chart abstraction, multi-point edits of a partition, and the
chart-based border operations (normals, displacement, respacing, distances)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.features.border_ops import (
    displaced,
    distance_to_edges,
    frontier_normals,
    resample_edge,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.partition import PartitionLayer
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.features.topology import TopologyError
from eranshahr.layers.base import Points, as_points
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.chart import Chart, IdentityAtlas, IdentityChart, is_identity
from eranshahr.state.polity import frontier_distance

SIDE = 100_000.0
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 20, 20)
W, E, ALL = (feature_id("polity", k) for k in ("w", "e", "all"))
PATH = [(50_000.0, 0.0), (50_000.0, 25_000.0), (52_000.0, 50_000.0), (50_000.0, 75_000.0)]


def split(*, last: tuple[float, float] = (50_000.0, SIDE)) -> tuple[PartitionLayer, int]:
    layer = PartitionLayer.from_mesh(MESH, ALL, tol=1.0)
    layer = layer.split_face(ALL, [*PATH, last], ids=(W, E))
    (edge,) = layer.shared_edges(W, E)
    return layer, edge


@dataclass(frozen=True)
class Rotated:
    """A test chart: a rotation by ``angle`` about ``centre`` (an isometry), so results
    must equal the identity chart's up to round-off."""

    angle: float = 0.7
    centre: tuple[float, float] = (30_000.0, 40_000.0)

    @property
    def key(self) -> str:
        return f"rotated:{self.angle}"

    def _m(self, sign: float) -> NDArray[np.float64]:
        c, s = math.cos(self.angle), math.sin(sign * self.angle)
        return np.array([[c, -s], [s, c]])

    def to_plane(self, pts: ArrayLike) -> Points:
        p = as_points(pts) - self.centre
        out: Points = p @ self._m(1.0).T
        return out

    def from_plane(self, xy: ArrayLike) -> Points:
        out: Points = as_points(xy) @ self._m(-1.0).T + self.centre
        return out

    def covers(self, pts: ArrayLike) -> NDArray[np.bool_]:
        return np.ones(len(as_points(pts)), dtype=bool)

    def scale(self, xy: ArrayLike) -> NDArray[np.float64]:
        return np.ones((len(as_points(xy)), 2))

    def area_density(self, xy: ArrayLike) -> NDArray[np.float64]:
        return np.ones(len(as_points(xy)))


# ----------------------------------------------------------------------------- charts


def test_identity_chart_maps_points_to_themselves() -> None:
    chart = IdentityChart("EPSG:3035")
    pts = np.array([[1.5, -2.0], [3e6, 4e6]])
    assert np.array_equal(chart.to_plane(pts), pts)
    assert np.array_equal(chart.from_plane(pts), pts)
    assert chart.covers(pts).all()
    assert np.array_equal(chart.scale(pts), np.ones((2, 2)))
    assert np.array_equal(chart.area_density(pts), np.ones(2))
    assert chart.key == "identity:EPSG:3035"
    assert is_identity(IdentityAtlas("EPSG:3035").chart_for(pts))
    assert not is_identity(Rotated())
    assert isinstance(Rotated(), Chart)  # the protocol is runtime-checkable


def test_identity_operations_equal_the_planar_code_bit_for_bit() -> None:
    layer, edge = split()
    chart = IdentityChart()
    nodes = MESH.nodes
    # distances: exactly the P4 frontier distance
    assert np.array_equal(
        distance_to_edges(layer, [edge], nodes, chart), frontier_distance(layer, W, E, nodes)
    )
    # displacement: exactly the hand-written move along the tangent's normal
    curve = layer.edges[edge].curve
    assert isinstance(curve, CatmullRom)
    t = curve.derivative(np.arange(1, 4, dtype=np.float64))
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    normal = np.column_stack([t[:, 1], -t[:, 0]])
    off = np.array([1000.0, -500.0, 2500.0])
    by_hand = layer.move_control_points(
        edge, [1, 2, 3], curve.control_points[1:4] + normal * off[:, None]
    )
    moved = displaced(layer, edge, off, chart)
    assert np.array_equal(
        moved.edges[edge].curve.control_points, by_hand.edges[edge].curve.control_points
    )
    assert moved.area(W) == by_hand.area(W)


def test_a_rotated_chart_gives_the_same_geometry_up_to_round_off() -> None:
    layer, edge = split()
    rot = Rotated()
    ident = IdentityChart()
    assert np.allclose(
        rot.to_plane(rot.from_plane(MESH.nodes[:5])), MESH.nodes[:5], rtol=0, atol=1e-8
    )
    off = np.array([1000.0, -500.0, 2500.0])
    a = displaced(layer, edge, off, ident)
    b = displaced(layer, edge, off, rot)
    assert np.allclose(
        a.edges[edge].curve.control_points, b.edges[edge].curve.control_points, atol=1e-6
    )
    d_a = distance_to_edges(layer, [edge], MESH.nodes, ident)
    d_b = distance_to_edges(layer, [edge], MESH.nodes, rot)
    assert np.allclose(d_a, d_b, rtol=1e-9, atol=1e-6)
    r_a = resample_edge(layer, edge, max_spacing=8000.0, min_spacing=2000.0, chart=ident)
    r_b = resample_edge(layer, edge, max_spacing=8000.0, min_spacing=2000.0, chart=rot)
    assert np.allclose(
        r_a.edges[edge].curve.control_points, r_b.edges[edge].curve.control_points, atol=1e-6
    )


# ----------------------------------------------------------------------------- partition edits


def test_move_control_points_is_one_validated_edit() -> None:
    layer, edge = split()
    pts = layer.edges[edge].curve.control_points
    single = layer.move_control_point(edge, 2, pts[2] + (3000.0, 0.0))
    multi = layer.move_control_points(edge, [2], [pts[2] + (3000.0, 0.0)])
    assert np.array_equal(
        single.edges[edge].curve.control_points, multi.edges[edge].curve.control_points
    )
    assert single.area(W) == multi.area(W)
    both = layer.move_control_points(
        edge, [1, 3], np.array([pts[1] + (2000.0, 0.0), pts[3] + (2000.0, 0.0)])
    )
    assert both.area(W) > layer.area(W)
    assert both.area(W) + both.area(E) == pytest.approx(SIDE * SIDE, rel=1e-12)
    assert layer.edges[edge].curve.control_points[1, 0] == 50_000.0  # pure
    # the two moves together are valid although each alone would cross: only the result
    # is checked (one validation)
    with pytest.raises(TopologyError):
        layer.move_control_points(edge, [2], [(-10_000.0, 50_000.0)])
    with pytest.raises((ValueError, IndexError)):
        layer.move_control_points(edge, [0], [(0.0, 0.0)])  # an end point


def test_replace_edge_points_keeps_the_ends() -> None:
    layer, edge = split()
    pts = layer.edges[edge].curve.control_points
    new = np.array([pts[0], (51_000.0, 30_000.0), (49_000.0, 70_000.0), pts[-1]])
    out = layer.replace_edge_points(edge, new)
    assert np.array_equal(out.edges[edge].curve.control_points, new)
    assert isinstance(out.edges[edge].curve, CatmullRom)
    assert out.area(W) + out.area(E) == pytest.approx(SIDE * SIDE, rel=1e-12)
    with pytest.raises(ValueError, match="end points"):
        layer.replace_edge_points(edge, new + np.array([1.0, 0.0]))


def test_normals_point_from_left_to_right_and_respacing_bounds_gaps() -> None:
    layer, edge = split()
    left, right = layer.edge_faces(edge)
    n = frontier_normals(layer, edge, IdentityChart())
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    # the edge runs south to north with the west on its left: normals point east
    assert (left, right) == (W, E)
    assert (n[:, 0] > 0.9).all()
    pushed = displaced(layer, edge, np.full(3, 5000.0), IdentityChart())
    assert pushed.area(W) > layer.area(W)  # toward the right face: the left grows
    r = resample_edge(layer, edge, max_spacing=6000.0, min_spacing=1000.0, chart=IdentityChart())
    p = r.edges[edge].curve.control_points
    gaps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    assert gaps.max() <= 6000.0 + 1e-6
    assert np.array_equal(p[[0, -1]], layer.edges[edge].curve.control_points[[0, -1]])
    same = resample_edge(layer, edge, max_spacing=1e6, min_spacing=1.0, chart=IdentityChart())
    assert same is layer
    thinned = resample_edge(
        layer, edge, max_spacing=1e6, min_spacing=40_000.0, chart=IdentityChart()
    )
    assert len(thinned.edges[edge].curve.control_points) < 5


def test_polyline_normals_and_no_edges_distance() -> None:
    layer = PartitionLayer.from_mesh(MESH, ALL, tol=1.0)
    boundary = next(iter(layer.edges))
    assert isinstance(layer.edges[boundary].curve, Polyline)
    n = frontier_normals(layer, boundary, IdentityChart())
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    d = distance_to_edges(layer, [], MESH.nodes[:3], IdentityChart())
    assert np.isinf(d).all()
    assert shapely.is_valid(layer.geometry(ALL))
