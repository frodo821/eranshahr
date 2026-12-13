"""River networks from HydroRIVERS reaches: the downstream DAG, chain merging, clipping,
outlets, GRWL widths with the hydraulic-geometry fallback, provenance and licences."""

from pathlib import Path

import numpy as np
import pytest

from eranshahr.data import (
    DataPaths,
    RestrictedDataWarning,
    RiverOptions,
    build_river_network,
    check_export,
)
from eranshahr.data.rivers import RiverData, hydraulic_width
from eranshahr.data.sources import HydroRivers
from eranshahr.data.sources.base import load_vector
from eranshahr.data.sources.grwl import GRWL_LICENCE
from eranshahr.data.sources.hydrorivers import HYDRORIVERS_LICENCE
from eranshahr.data.synthetic import SyntheticReach, write_hydrorivers
from eranshahr.data.vector import VectorTable
from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.space.projection import laea

BBOX = (44.0, 29.0, 48.0, 33.0)
PROJ = laea(46.0, 31.0)

REACHES = [
    SyntheticReach(1, 3, [(44.2, 32.8), (44.8, 32.2), (45.5, 31.5)], 20_000, 100.0),
    SyntheticReach(2, 3, [(45.0, 32.9), (45.3, 32.2), (45.5, 31.5)], 15_000, 50.0),
    SyntheticReach(3, 4, [(45.5, 31.5), (45.8, 31.3), (46.0, 31.0)], 40_000, 160.0),
    SyntheticReach(4, 0, [(46.0, 31.0), (46.5, 30.5), (47.0, 29.9)], 41_000, 170.0),
    SyntheticReach(5, 4, [(46.4, 31.6), (46.0, 31.0)], 500, 1.0),  # below the threshold
    SyntheticReach(6, 7, [(47.5, 32.5), (47.8, 32.6), (48.5, 32.5)], 12_000, 0.0),
    SyntheticReach(7, 0, [(48.5, 32.5), (49.0, 32.0)], 13_000, 0.0),  # outside the bbox
]


def _reaches(tmp_path: Path) -> VectorTable:
    paths = DataPaths.under(tmp_path)
    write_hydrorivers(paths, REACHES)
    product = HydroRivers().extract(paths, "reaches", BBOX, min_upland_km2=100)
    return load_vector(product)


def _grwl() -> VectorTable:
    # wide channel points along reaches 3 and 4, plus a lake point that must be ignored
    path = np.array([*REACHES[2].coords, *REACHES[3].coords[1:]])
    s = np.linspace(0, len(path) - 1, 200)
    lon = np.concatenate([np.interp(s, np.arange(len(path)), path[:, 0]), [45.0]])
    lat = np.concatenate([np.interp(s, np.arange(len(path)), path[:, 1]), [32.0]])
    width = np.concatenate([np.full(200, 480.0), [5000.0]])
    flag = np.concatenate([np.zeros(200), [1.0]])
    return VectorTable(
        [None] * len(lon), {"lon": lon, "lat": lat, "width_m": width, "lakeFlag": flag}
    )


def rid(key: str | int) -> FeatureId:
    return feature_id("river", str(key))


def node(key: str | int) -> FeatureId:
    return feature_id("rivernode", str(key))


def test_network_topology(tmp_path: Path) -> None:
    reaches = _reaches(tmp_path)
    assert sorted(reaches["HYRIV_ID"].tolist()) == [1, 2, 3, 4, 5, 6]  # 7 is outside
    data = build_river_network(
        reaches, PROJ, bbox=BBOX, options=RiverOptions(min_upland_km2=10_000, simplify_tol=500)
    )
    layer = data.layer
    assert layer.ids == (rid(1), rid(2), rid(4), rid(6))
    assert data.reaches[rid(4)] == (3, 4)  # merged: 3 has one upstream chain into 4
    edges = layer.edges
    assert (edges[rid(1)].start, edges[rid(1)].end) == (node(1), node(3))
    assert (edges[rid(2)].start, edges[rid(2)].end) == (node(2), node(3))
    assert (edges[rid(4)].start, edges[rid(4)].end) == (node(3), node("out.4"))
    assert (edges[rid(6)].start, edges[rid(6)].end) == (node(6), node("out.6"))
    assert set(layer.inflows(node(3))) == {rid(1), rid(2)}
    assert layer.outflows(node(3)) == (rid(4),)
    assert data.outlets == (node("out.4"), node("out.6"))
    order = layer.downstream_order()
    assert order.index(rid(4)) > max(order.index(rid(1)), order.index(rid(2)))
    # every edge runs downstream: its start drains less than its end (here: north to south)
    for e in layer.ids:
        start, end = layer.nodes[edges[e].start], layer.nodes[edges[e].end]
        assert start[1] >= end[1] or e == rid(6)
    # reach 6 was clipped at the bbox: its outlet lies on 48 E
    out6 = PROJ.inverse(np.asarray(layer.nodes[node("out.6")]))[0]
    assert out6[0] == pytest.approx(48.0, abs=1e-6)
    # merged chains keep their attributes
    props = layer.properties(rid(4))
    assert props["upland_km2"] == 41_000
    assert props["hyriv_id"] == 4
    # the centreline passes through the (simplified) control points: the confluence too
    assert layer.edges[rid(4)].curve.control_points[0] == pytest.approx(layer.nodes[node(3)])


def test_widths_from_grwl_and_hydraulic_geometry(tmp_path: Path) -> None:
    data = build_river_network(
        _reaches(tmp_path),
        PROJ,
        bbox=BBOX,
        options=RiverOptions(simplify_tol=200, grwl_radius=5_000),
        widths=_grwl(),
        licences=(HYDRORIVERS_LICENCE, GRWL_LICENCE),
    )
    layer = data.layer
    main, trib = feature_id("river", "4"), feature_id("river", "1")
    assert data.width_from_grwl[main].all()
    np.testing.assert_allclose(layer.profile(main).width, 480.0)
    # the tributary: hydraulic geometry upstream (the lake point near it is ignored),
    # GRWL only at its mouth, which lies on the main channel
    from_grwl = data.width_from_grwl[trib]
    assert from_grwl.tolist() == [False] * (len(from_grwl) - 1) + [True]
    np.testing.assert_allclose(layer.profile(trib).width[:-1], 7.2 * np.sqrt(100.0))
    assert layer.properties(main)["grwl_fraction"] == 1.0
    assert 0.0 < layer.properties(trib)["grwl_fraction"] < 0.5
    # discharge: from the reach each control point lies on (3: 160 or 4: 170 m³/s)
    q = layer.profile(main).discharge
    assert q is not None
    assert set(np.unique(q).tolist()) <= {160.0, 170.0}
    # zero discharge falls back to the minimum width
    np.testing.assert_allclose(layer.profile(feature_id("river", "6")).width, 5.0)
    detail = data.provenance.origin.detail
    assert "GRWL median" in detail
    assert "Q^0.5" in detail
    assert "LicenseRef-HydroSHEDS-v1 (restricted)" in detail
    assert data.licences == (HYDRORIVERS_LICENCE, GRWL_LICENCE)
    with pytest.warns(RestrictedDataWarning):
        check_export({"rivers": data})


def test_hydraulic_width() -> None:
    np.testing.assert_allclose(hydraulic_width(np.array([0.0, 100.0, 2500.0])), [5.0, 72.0, 360.0])


def test_no_reach_above_threshold(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no river reach"):
        build_river_network(
            _reaches(tmp_path), PROJ, bbox=BBOX, options=RiverOptions(min_upland_km2=1e9)
        )


def test_deterministic(tmp_path: Path) -> None:
    reaches = _reaches(tmp_path)
    a = build_river_network(reaches, PROJ, bbox=BBOX, widths=_grwl())
    b = build_river_network(reaches, PROJ, bbox=BBOX, widths=_grwl())
    assert a.layer.ids == b.layer.ids
    for e in a.layer.ids:
        np.testing.assert_array_equal(a.control_points[e], b.control_points[e])
        assert a.layer.feature_data(e) == b.layer.feature_data(e)


def test_large_rivers_can_be_straight_polylines(tmp_path: Path) -> None:
    """``straight_min_upland_km2``: chains draining at least that much become ``Polyline``
    centrelines through their control points (the mesh embeds exactly those segments,
    so a node tagged ``river`` lies on the feature's centreline); smaller ones stay
    Catmull-Rom splines."""
    from eranshahr.features.spline import CatmullRom, Polyline

    reaches = _reaches(tmp_path)
    opts = RiverOptions(min_upland_km2=10_000, simplify_tol=500, straight_min_upland_km2=30_000)
    layer = build_river_network(reaches, PROJ, bbox=BBOX, options=opts).layer
    assert isinstance(layer.edges[rid(4)].curve, Polyline)  # 41,000 km2
    assert isinstance(layer.edges[rid(1)].curve, CatmullRom)  # 20,000 km2
    default = build_river_network(
        reaches, PROJ, bbox=BBOX, options=RiverOptions(min_upland_km2=10_000, simplify_tol=500)
    ).layer
    assert all(isinstance(default.edges[e].curve, CatmullRom) for e in default.ids)
    # the straight centreline passes through the control points, not near them
    pts, _ = layer.centreline(rid(4))
    cps = layer.edges[rid(4)].curve.control_points
    for p in cps:
        assert np.min(np.hypot(*(pts - p).T)) < 1e-6


def test_depth_and_velocity_by_continuity(tmp_path: Path) -> None:
    """Profiles carry depth and velocity with ``w d v = Q``: the hydraulic geometry
    where the width is the hydraulic one, the measured width split by ``f : m``."""
    from eranshahr.features.river import HYDRAULICS

    data = build_river_network(
        _reaches(tmp_path),
        PROJ,
        bbox=BBOX,
        options=RiverOptions(simplify_tol=200, grwl_radius=5_000),
        widths=_grwl(),
    )
    layer = data.layer
    for e in layer.ids:
        p = layer.profile(e)
        assert p.depth is not None
        assert p.velocity is not None
        assert p.discharge is not None
        np.testing.assert_allclose(p.width * p.depth * p.velocity, p.discharge, rtol=1e-12)
    trib = layer.profile(feature_id("river", "1"))  # Q = 100, hydraulic width upstream
    assert trib.depth is not None
    assert trib.velocity is not None
    np.testing.assert_allclose(trib.depth[0], 0.27 * 100.0**0.39, rtol=1e-12)
    np.testing.assert_allclose(trib.velocity[0], 100.0**0.11 / (7.2 * 0.27), rtol=1e-12)
    main = layer.profile(feature_id("river", "4"))  # GRWL: 480 m, Q 160-170
    assert main.depth is not None
    assert main.discharge is not None
    q = main.discharge
    expected, _ = HYDRAULICS.split(480.0, q)
    np.testing.assert_allclose(main.depth, expected, rtol=1e-12)
    assert np.all(main.depth < 0.27 * q**0.39)  # wider than the hydraulic width: shallower


def test_rivers_grwl_does_not_see_are_capped(tmp_path: Path) -> None:
    """Tributaries whose hydraulic widths (72 m, 51 m) exceed GRWL's 30 m limit, yet GRWL
    sees nothing along them: their discharge is capped at that of a 30 m channel, too
    shallow for boats; the observed main stem keeps its own. With a looser rule (twice
    the limit) the 51 m one keeps its discharge."""
    grwl = _grwl()
    keep = grwl["lon"] >= 46.0  # GRWL only along reach 4
    widths = VectorTable(
        [None] * int(keep.sum()), {k: np.asarray(grwl[k])[keep] for k in grwl.columns}
    )

    def build(**options: float) -> RiverData:
        return build_river_network(
            _reaches(tmp_path),
            PROJ,
            bbox=BBOX,
            options=RiverOptions(simplify_tol=200, grwl_radius=5_000, **options),
            widths=widths,
        )

    data = build()
    layer = data.layer
    trib, small = feature_id("river", "1"), feature_id("river", "2")
    assert data.capped == (trib, small)
    assert feature_id("river", "4") not in data.capped
    data = build(unobserved_factor=2.0)
    layer = data.layer
    assert data.capped == (trib,)
    assert layer.properties(trib)["discharge_capped"] == 1.0
    cap = (30.0 / 7.2) ** 2
    q = layer.profile(trib).discharge
    d = layer.profile(trib).depth
    assert q is not None
    assert d is not None
    np.testing.assert_allclose(q, cap)
    assert np.all(d < 1.0)
    # the channel keeps the width of its natural discharge (100 m³/s: 72 m), so irrigation
    # and crossings are unchanged; only the flow in it (depth, velocity) is capped
    w, v = layer.profile(trib).width, layer.profile(trib).velocity
    assert v is not None
    np.testing.assert_allclose(w, 7.2 * 100.0**0.5)
    np.testing.assert_allclose(w * d * v, q, rtol=1e-12)
    assert layer.properties(small)["discharge_capped"] == 0.0
    q2 = layer.profile(small).discharge
    assert q2 is not None
    np.testing.assert_allclose(q2, 50.0)
    # without GRWL nothing can be judged unobserved
    plain = build_river_network(
        _reaches(tmp_path), PROJ, bbox=BBOX, options=RiverOptions(simplify_tol=200)
    )
    assert plain.capped == ()
