"""AreaLayer: non-overlapping city extents, their overlap with partitions, integrals."""

import numpy as np
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.features.area import AreaLayer
from eranshahr.features.base import (
    FeatureHistory,
    FeatureLayer,
    FeatureRegion,
    Properties,
    freeze_properties,
)
from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.features.partition import PartitionLayer
from eranshahr.features.spline import CatmullRom, Polyline
from eranshahr.features.topology import TopologyError
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import rectangle_mesh

TOL = 0.01


def city(key: str | int) -> FeatureId:
    return feature_id("city", key)


def square(x: float, y: float, side: float = 10.0) -> Polyline:
    return Polyline([(x, y), (x + side, y), (x + side, y + side), (x, y + side)], closed=True)


def blob(cx: float, cy: float, r: float, n: int = 6) -> CatmullRom:
    angles = 2 * np.pi * np.arange(n) / n
    return CatmullRom(
        np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)]), closed=True
    )


class Halves:
    """Stand-in partition: the plane strip ``0 <= y <= 100`` cut at ``x = cut`` into a west
    and an east face (domain ``0 <= x <= 100``)."""

    kind = "halves"
    WEST, EAST = feature_id("polity", "west"), feature_id("polity", "east")

    def __init__(self, cut: float = 50.0) -> None:
        self.cut = cut

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        return (self.EAST, self.WEST)

    def geometry(self, fid: FeatureId) -> shapely.Polygon:
        if fid == self.WEST:
            return shapely.box(0.0, 0.0, self.cut, 100.0)
        if fid == self.EAST:
            return shapely.box(self.cut, 0.0, 100.0, 100.0)
        raise KeyError(fid)

    def properties(self, fid: FeatureId) -> Properties:
        return freeze_properties(None)


class Lines(Halves):
    kind = "lines"

    def geometry(self, fid: FeatureId) -> shapely.LineString:
        return shapely.LineString([(0, 0), (1, 1)])


def test_layer_basics() -> None:
    layer = AreaLayer(
        {city(1): square(0, 0), city(2): blob(50, 50, 5)},
        tol=TOL,
        properties={city(1): {"population": 1000}},
    )
    assert isinstance(layer, FeatureLayer)
    assert layer.kind == "area"
    assert layer.ids == (city(1), city(2))
    assert layer.tol == TOL
    assert layer.geometry(city(1)).geom_type == "Polygon"
    assert layer.area(city(1)) == pytest.approx(100.0)
    # the polygonised blob is within tol of a smooth curve through the control points
    assert layer.area(city(2)) == pytest.approx(np.pi * 25, rel=0.05)
    assert layer.properties(city(1))["population"] == 1000.0
    assert layer.properties(city(2)) == {}
    assert layer.outline(city(1)) is not None
    for bad in (
        lambda: layer.geometry(city(9)),
        lambda: layer.properties(city(9)),
        lambda: layer.area(city(9)),
        lambda: layer.remove(city(9)),
        lambda: layer.replace(city(9), square(80, 80)),
        lambda: layer.with_properties(city(9), {}),
    ):
        with pytest.raises(KeyError):
            bad()
    with pytest.raises(KeyError):
        AreaLayer({city(1): square(0, 0)}, tol=TOL, properties={city(2): {}})
    with pytest.raises(ValueError, match="tol"):
        AreaLayer(tol=-1.0)
    with pytest.raises(TypeError):
        AreaLayer({city(1): shapely.box(0, 0, 1, 1)}, tol=TOL)
    assert AreaLayer(tol=TOL).ids == ()


# --------------------------------------------- completion condition: overlaps rejected


def test_overlapping_cities_are_rejected_and_the_layer_is_unchanged() -> None:
    layer = AreaLayer({city(1): square(0, 0), city(2): square(20, 0)}, tol=TOL)
    before = {f: layer.geometry(f) for f in layer.ids}
    with pytest.raises(TopologyError, match="overlap"):
        layer.add(city(3), square(5, 5))  # partial overlap
    with pytest.raises(TopologyError, match="overlap"):
        layer.add(city(3), square(2, 2, side=3))  # inside another
    with pytest.raises(TopologyError, match="overlap"):
        layer.add(city(3), square(-5, -5, side=30))  # contains another
    with pytest.raises(TopologyError, match="overlap"):
        layer.add(city(3), square(0, 0))  # identical
    with pytest.raises(TopologyError, match="overlap"):
        layer.add(city(3), blob(15, 5, 6.0))  # a curve reaching into both
    with pytest.raises(TopologyError, match="overlap"):
        layer.replace(city(2), square(8, 0))  # deform into a neighbour
    with pytest.raises(TopologyError, match="overlap"):
        layer.move_control_point(city(2), 0, (5.0, 5.0))
    with pytest.raises(TopologyError, match="overlap"):
        AreaLayer({city(1): square(0, 0), city(2): square(9, 9)}, tol=TOL)
    assert layer.ids == (city(1), city(2))
    for f in layer.ids:
        assert shapely.equals_exact(layer.geometry(f), before[f], 0.0)
    # touching is fine: along an edge, or at a corner
    touching = layer.add(city(3), square(10, 0)).add(city(4), square(30, 10))
    assert touching.ids == (city(1), city(2), city(3), city(4))
    # deforming a city may move into space it used to occupy itself
    grown = layer.replace(city(2), square(20, 0, side=15))
    assert grown.area(city(2)) == pytest.approx(225.0)


def test_invalid_outlines_are_rejected() -> None:
    layer = AreaLayer({city(1): square(0, 0)}, tol=TOL)
    with pytest.raises(TopologyError, match="already exists"):
        layer.add(city(1), square(50, 50))
    with pytest.raises(TopologyError, match="not closed"):
        layer.add(city(2), Polyline([(50, 50), (60, 50), (60, 60)]))
    bowtie = Polyline([(50, 50), (60, 60), (60, 50), (50, 60)], closed=True)
    with pytest.raises(TopologyError, match="itself"):
        layer.add(city(2), bowtie)
    with pytest.raises(TopologyError):
        layer.add(city(2), Polyline([(50, 50), (60, 50), (70, 50)], closed=True))  # no area
    with pytest.raises(TopologyError, match="itself"):
        layer.move_control_point(city(1), 0, (10.0, 20.0))
    assert layer.ids == (city(1),)


def test_edits_return_new_layers() -> None:
    layer = AreaLayer({city(1): square(0, 0)}, tol=TOL)
    added = layer.add(city(2), blob(50, 50, 5), {"population": 5})
    assert added.properties(city(2)) == {"population": 5.0}
    assert layer.ids == (city(1),)
    removed = added.remove(city(1))
    assert removed.ids == (city(2),)
    assert added.ids == (city(1), city(2))
    moved = added.move_control_point(city(1), 2, (12.0, 12.0))
    assert moved.area(city(1)) > added.area(city(1))
    assert moved.properties(city(2)) == {"population": 5.0}
    renamed = added.with_properties(city(1), {"rank": 2})
    assert renamed.properties(city(1)) == {"rank": 2.0}
    assert added.properties(city(1)) == {}
    replaced = renamed.replace(city(1), square(0, 0, side=5))
    assert replaced.properties(city(1)) == {"rank": 2.0}  # replace keeps properties


def test_history_explains_a_deformation() -> None:
    source = Source(SourceKind.MODEL, "growth")
    layer = AreaLayer({city(1): square(0, 0), city(2): square(50, 50)}, tol=TOL)
    h = FeatureHistory.start(500.0, layer, source)
    h = h.record_edit(layer.replace(city(1), square(0, 0, side=12)), 520.0, source, "grow")
    h = h.record_edit(h.latest.add(city(3), square(80, 0)), 530.0, source, "add_area")
    assert h.changes[1].modified == (city(1),)
    assert h.changes[2].added == (city(3),)
    assert [c.operation for c in h.changes_of(city(1))] == ["create", "grow"]
    assert h.at(525.0).area(city(1)) == pytest.approx(144.0)


# ------------------------------------------------------------ overlap with partitions


def test_overlap_fractions_and_primary_face() -> None:
    layer = AreaLayer(
        {
            city("w"): square(10, 10),  # all west
            city("x"): square(45, 10),  # half and half
            city("e"): square(70, 30, side=20),  # all east
            city("s"): square(60, 95),  # half outside the domain
            city("o"): square(200, 200),  # outside
            city("t"): square(30, 50),  # 2/10 east
        },
        tol=TOL,
    )
    halves = Halves()
    fr = layer.overlap_fractions(halves)
    assert set(fr) == set(layer.ids)
    assert fr[city("w")] == {Halves.WEST: 1.0}
    assert fr[city("x")] == pytest.approx({Halves.EAST: 0.5, Halves.WEST: 0.5})
    assert list(fr[city("x")]) == [Halves.EAST, Halves.WEST]  # sorted by face id
    assert fr[city("e")] == {Halves.EAST: 1.0}
    assert fr[city("s")] == pytest.approx({Halves.EAST: 0.5})
    assert fr[city("o")] == {}
    for shares in fr.values():
        assert sum(shares.values()) <= 1.0
        assert all(0 < v <= 1 for v in shares.values())
    assert layer.primary_face(city("w"), halves) == Halves.WEST
    assert layer.primary_face(city("x"), halves) == Halves.EAST  # tie: smaller id
    assert layer.primary_face(city("t"), Halves(cut=38.0)) == Halves.WEST
    assert layer.primary_face(city("t"), Halves(cut=32.0)) == Halves.EAST
    assert layer.primary_face(city("o"), halves) is None
    with pytest.raises(KeyError):
        layer.primary_face(city("zz"), halves)
    with pytest.raises(TypeError, match="not areal"):
        layer.overlap_fractions(Lines())


def test_overlap_fractions_with_a_partition_layer() -> None:
    partition = PartitionLayer.from_ring(
        [(0, 0), (100, 0), (100, 100), (0, 100)], feature_id("polity", "all"), tol=TOL
    )
    split = partition.split_face(
        feature_id("polity", "all"),
        [(50.0, 0.0), (55.0, 50.0), (50.0, 100.0)],
        ids=(feature_id("polity", "w"), feature_id("polity", "e")),
    )
    layer = AreaLayer({city(1): blob(52, 50, 10, n=8), city(2): square(5, 5)}, tol=TOL)
    fr = layer.overlap_fractions(split)
    assert set(fr[city(1)]) == {feature_id("polity", "w"), feature_id("polity", "e")}
    assert sum(fr[city(1)].values()) == pytest.approx(1.0, abs=1e-12)
    assert fr[city(2)] == {feature_id("polity", "w"): 1.0}
    assert layer.primary_face(city(2), split) == feature_id("polity", "w")
    # agrees with shapely on the polygons
    poly = layer.geometry(city(1))
    for face, share in fr[city(1)].items():
        expected = shapely.intersection(poly, split.geometry(face)).area / poly.area
        assert share == pytest.approx(expected, rel=1e-12)


# ----------------------------------------------------------------- locate, integrate


def test_locate() -> None:
    layer = AreaLayer({city(1): square(0, 0), city(2): square(10, 0)}, tol=TOL)
    pts = [(5, 5), (15, 5), (10, 5), (50, 50), (0, 0)]
    np.testing.assert_array_equal(layer.locate(pts), [0, 1, 0, -1, 0])
    assert layer.locate(np.zeros((0, 2))).shape == (0,)
    assert AreaLayer(tol=TOL).locate([(1.0, 1.0)]).tolist() == [-1]


def test_integrate_matches_regions() -> None:
    mesh = rectangle_mesh((0.0, 0.0, 100.0, 100.0), 10, 10)
    field = MeshField.from_function(mesh, lambda p: 1.0 + 0.1 * p[:, 0] + 0.02 * p[:, 1])
    layer = AreaLayer(
        {city(1): square(0, 0, side=20), city(2): blob(60, 60, 12, n=7), city(3): square(95, 95)},
        tol=TOL,
    )
    totals = layer.integrate(field)
    assert list(totals) == list(layer.ids)
    # linear field over a square: area times the value at the centroid
    assert totals[city(1)] == pytest.approx(400.0 * (1.0 + 0.1 * 10 + 0.02 * 10), rel=1e-12)
    for fid in layer.ids:
        assert totals[fid] == pytest.approx(field.integrate(FeatureRegion(layer, fid)), rel=1e-12)
    # only the part inside the mesh counts
    assert totals[city(3)] == pytest.approx(
        field.integrate(
            FeatureRegion(AreaLayer({city(3): square(95, 95, side=5)}, tol=TOL), city(3))
        ),
        rel=1e-12,
    )
    assert AreaLayer(tol=TOL).integrate(field) == {}


# ----------------------------------------------------------------- property-based


@given(
    moves=st.lists(
        st.tuples(
            st.integers(0, 2),
            st.integers(0, 5),
            st.integers(-30, 130).map(float),
            st.integers(-30, 130).map(float),
        ),
        min_size=1,
        max_size=8,
    )
)
def test_random_deformations_never_produce_overlaps(
    moves: list[tuple[int, int, float, float]],
) -> None:
    layer = AreaLayer(
        {city(0): blob(20, 20, 10), city(1): blob(60, 30, 12), city(2): blob(40, 80, 9)}, tol=0.05
    )
    for which, index, x, y in moves:
        before = layer
        try:
            layer = layer.move_control_point(city(which), index, (x, y))
        except (TopologyError, ValueError):
            assert layer is before
            continue
        polys = [layer.geometry(f) for f in layer.ids]
        for i in range(len(polys)):
            assert polys[i].is_valid
            for j in range(i + 1, len(polys)):
                assert not shapely.relate_pattern(polys[i], polys[j], "T********")
