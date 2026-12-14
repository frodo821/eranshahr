"""G1: an edge's home chart (``docs/global.md`` §2.5)."""

from __future__ import annotations

import numpy as np

from eranshahr.features.partition import PartitionEdge, home_chart, rehomed
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.space.chart import CubeAtlas
from eranshahr.space.sphere import lonlat_to_unit


def _edge(atlas: CubeAtlas, lonlat: list[list[float]], curve: type = CatmullRom) -> PartitionEdge:
    u = lonlat_to_unit(lonlat)
    key = home_chart(atlas, u)
    xy = atlas.chart(key).to_plane(u)
    return PartitionEdge(curve(xy), 0, 1, chart=key)


def test_home_chart_is_chosen_from_the_control_points() -> None:
    atlas = CubeAtlas()
    assert home_chart(atlas, lonlat_to_unit([[10.0, 5.0], [20.0, 8.0]])) == "gnomonic:face0"
    # straddling a seam: the nearest face that covers all
    assert home_chart(atlas, lonlat_to_unit([[40.0, 0.0], [52.0, 0.0]])) == "gnomonic:face1"


def test_an_edge_inside_its_home_keeps_it() -> None:
    atlas = CubeAtlas()
    edge = _edge(atlas, [[10.0, 5.0], [20.0, 8.0], [30.0, 4.0]])
    same, detail = rehomed(edge, atlas)
    assert same is edge
    assert detail is None
    # a plane edge (no home chart) is left alone
    plane = PartitionEdge(Polyline([[0.0, 0.0], [1.0, 1.0]]), 0, 1)
    assert rehomed(plane, atlas) == (plane, None)


def test_an_edge_leaving_its_home_moves_and_reports_it() -> None:
    atlas = CubeAtlas()
    edge = _edge(atlas, [[10.0, 5.0], [20.0, 8.0], [30.0, 4.0]])
    assert edge.chart == "gnomonic:face0"
    home = atlas.chart(edge.chart)
    # an edit moves the last control point to 75E (beyond face 0's 60-degree cover)
    far = np.array([home.radius * np.tan(np.radians(75.0)), 0.0])
    pts = np.array(edge.curve.control_points)
    pts[-1] = far
    moved_edge = PartitionEdge(CatmullRom(pts), 0, 1, chart=edge.chart)
    new, detail = rehomed(moved_edge, atlas)
    assert detail == {"from": "gnomonic:face0", "to": new.chart}
    assert new.chart != edge.chart
    # the same global points, now in the new chart's plane
    before = home.from_plane(pts)
    after = atlas.chart(new.chart).from_plane(new.curve.control_points)  # type: ignore[arg-type]
    assert np.abs(before - after).max() < 1e-14
    assert (new.start, new.end, new.snapped) == (0, 1, None)
    assert isinstance(new.curve, CatmullRom)


def test_partition_edits_keep_the_home_chart() -> None:
    """Moving or inserting a control point, and moving a vertex, keep an edge's home
    (re-homing is :func:`rehomed`'s job)."""
    from eranshahr.features.ids import feature_id
    from eranshahr.features.partition import PartitionLayer
    from eranshahr.mesh.spec import rectangle_mesh

    side = 100_000.0
    mesh = rectangle_mesh((0.0, 0.0, side, side), 10, 10)
    whole, w, e = (feature_id("polity", k) for k in ("all", "w", "e"))
    path = [(50_000.0, 0.0), (50_000.0, 30_000.0), (52_000.0, 60_000.0), (50_000.0, side)]
    layer = PartitionLayer.from_mesh(mesh, whole, tol=1.0).split_face(whole, path, ids=(w, e))
    (eid,) = layer.shared_edges(w, e)
    old = layer.edges[eid]
    edges = dict(layer.edges)
    edges[eid] = PartitionEdge(old.curve, old.start, old.end, old.snapped, "home")
    layer = PartitionLayer(
        layer.vertices,
        edges,
        layer.faces,
        tol=layer.tol,
        properties={f: layer.properties(f) for f in layer.faces},
    )
    moved = layer.move_control_point(eid, 1, (49_000.0, 31_000.0))
    assert moved.edges[eid].chart == "home"
    inserted = moved.insert_control_point(eid, 1, (50_000.0, 15_000.0))
    assert inserted.edges[eid].chart == "home"
