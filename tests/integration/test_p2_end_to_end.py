"""P2 end to end: mesh -> fields -> features -> effects -> routing, on a synthetic Mesopotamia.

One small world built through the public APIs only, in the order a scenario would:

1. a gmsh mesh of a 200 x 150 km domain at realistic projected coordinates, with a
   ``coast`` constraint cutting off a gulf in the south-east and a ``river`` running from
   the northern boundary to a mouth on the coast;
2. a population density on the mesh: a raster projected by L2 and Gaussian city kernels
   (interior, near the domain boundary, and narrower than the mesh);
3. a ``PartitionLayer`` of three faces (gulf, west bank, east bank) whose borders are
   snapped to the coast and the river;
4. an ``AreaLayer`` city on the river and a ``NetworkLayer`` road;
5. the built-in ``"roads"`` effect plus an override effect, applied to the routing graph
   and the field layers;
6. a ``RiverLayer`` along the embedded river and the built-in ``"rivers"`` effect.

Checks: face integrals sum to the whole-mesh integral, the city's overlap fractions sum to
1, the road makes the route along it cheaper, overridden samples name the effect, and the
embedded river costs one crossing, carries boats faster downstream, and is bridged by the
road.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pytest
import shapely
from numpy.typing import NDArray

from eranshahr.core.provenance import SourceKind
from eranshahr.features.area import AreaLayer
from eranshahr.features.base import (
    Effect,
    EffectContext,
    FeatureRegion,
    apply_effects,
    apply_routing_effects,
    region_mask,
)
from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.features.network import COST_FACTOR, NetworkEdge, NetworkLayer
from eranshahr.features.partition import PartitionLayer
from eranshahr.features.river import RiverLayer, crossing_distance
from eranshahr.features.spline import Polyline
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import POPULATION_DENSITY
from eranshahr.layers.override import Override
from eranshahr.mesh.backend import available_backends, generate_mesh
from eranshahr.mesh.fields import MeshField, MeshFieldLayer
from eranshahr.mesh.project import GaussianKernel, Raster, project_kernels, project_raster
from eranshahr.mesh.spec import ConstraintCurve, Mesh, MeshSpec, check_conforms
from eranshahr.space.routing import RoutingGraph

pytestmark = pytest.mark.skipif(
    "gmsh" not in available_backends(), reason="needs the eranshahr-gmsh plugin"
)

KM = 1000.0
CRS = "+proj=laea +lat_0=32 +lon_0=45 +ellps=WGS84 +units=m"
ORIGIN = np.array([-250_000.0, -80_000.0])
"""Projected position of the local (0, 0): coordinates of realistic magnitude."""
H = 6 * KM
T = 600.0  # astronomical year the world is evaluated at


def xy(*points: tuple[float, float]) -> NDArray[np.float64]:
    """Local kilometre coordinates to projected metres."""
    out: NDArray[np.float64] = np.array(points, dtype=np.float64) * KM + ORIGIN
    return out


# Outer ring (counter-clockwise). (140, 0) and (200, 60) are where the coast meets the
# boundary and (90, 150) is the river's source: all must be ring vertices.
OUTER = xy((0, 0), (140, 0), (200, 0), (200, 60), (200, 150), (90, 150), (0, 150))
COAST = xy((140, 0), (150, 18), (165, 30), (180, 45), (200, 60))
MOUTH = COAST[2]
RIVER = xy((90, 150), (95, 120), (110, 90), (125, 70), (140, 50), (155, 38), (165, 30))

GULF = feature_id("polity", "gulf")
WEST = feature_id("polity", "akkad")
EAST = feature_id("polity", "sumer")
BABYLON = feature_id("city", "babylon")
ROAD = feature_id("road", "royal")
KISH = feature_id("node", "kish")
SUSA = feature_id("node", "susa")


@dataclass(frozen=True)
class World:
    mesh: Mesh
    population: MeshField
    kernel_mass_inside: float
    partition: PartitionLayer
    cities: AreaLayer
    roads: NetworkLayer
    cost: MeshField


def _density(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Background people per m² of the raster: denser towards the river valley."""
    local = (points - ORIGIN) / KM
    d = np.hypot(local[:, 0] - 120.0, (local[:, 1] - 80.0) * 0.6)
    out: NDArray[np.float64] = 1e-6 * (1.0 + 4.0 * np.exp(-((d / 60.0) ** 2)))
    return out


def _build() -> World:
    spec = MeshSpec(
        OUTER,
        constraints=[ConstraintCurve("coast", COAST), ConstraintCurve("river", RIVER)],
        size=H,
        crs=CRS,
    )
    mesh = generate_mesh(spec, "gmsh")
    check_conforms(mesh, spec)

    # A 10 km raster over the whole domain (cell values: the density at the cell centre).
    origin = (float(ORIGIN[0]), float(ORIGIN[1]))
    blank = Raster(origin, (10 * KM, 10 * KM), np.zeros((15, 20)))
    raster = Raster(origin, blank.spacing, _density(blank.cell_centers()).reshape(15, 20))
    background = project_raster(mesh, raster, lumped=True)

    kernels = [
        GaussianKernel(tuple(xy((125, 70))[0]), 200_000.0, 4 * KM),  # interior
        GaussianKernel(tuple(xy((4, 80))[0]), 30_000.0, 5 * KM),  # near the west edge
        GaussianKernel(tuple(xy((60, 40))[0]), 5_000.0, 0.5 * KM),  # narrower than the mesh
    ]
    cities = project_kernels(mesh, kernels)
    population = MeshField(mesh, background.values + cities.values)

    tol = 1.0
    partition = PartitionLayer.from_mesh(mesh, feature_id("polity", "all"), tol=tol)
    partition = partition.split_face(partition.ids[0], COAST, ids=(WEST, GULF))
    partition = partition.snap_edge(_edge_between(partition, WEST, GULF), mesh, "coast")
    partition = partition.split_face(WEST, RIVER, ids=(EAST, WEST))
    partition = partition.snap_edge(_edge_between(partition, WEST, EAST), mesh, "river")

    babylon = Polyline(xy((119, 64), (131, 64), (131, 76), (119, 76)), closed=True)
    city_layer = AreaLayer({BABYLON: babylon}, tol=tol)

    roads = NetworkLayer(tol=tol)
    roads = roads.add_node(KISH, xy((40, 110))[0]).add_node(SUSA, xy((185, 120))[0])
    roads = roads.add_edge(
        ROAD, KISH, SUSA, via=xy((80, 100), (125, 70), (160, 100)), properties={COST_FACTOR: 0.2}
    )

    in_gulf = np.asarray(shapely.contains_xy(partition.geometry(GULF), *mesh.nodes.T))
    cost = MeshField(mesh, np.where(in_gulf, 4.0, 1.0))
    mass_inside = float(sum(k.mass for k in kernels))
    return World(mesh, population, mass_inside, partition, city_layer, roads, cost)


def _edge_between(partition: PartitionLayer, a: FeatureId, b: FeatureId) -> int:
    (edge,) = partition.shared_edges(a, b)
    return edge


@pytest.fixture(scope="module")
def world() -> World:
    return _build()


class Irrigation(Effect):
    """Canals around a city double its population density."""

    name = "irrigation"

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        mask = region_mask(FeatureRegion(ctx.features["cities"], BABYLON))
        return {POPULATION_DENSITY.name: [Override.scale("canals", 2.0, where=mask)]}


def _context(w: World) -> EffectContext:
    density = MeshFieldLayer(POPULATION_DENSITY.name, w.mesh, [T], w.population.values[None])
    layers = LayerSet.of(density)
    return EffectContext(
        t=T,
        mesh=w.mesh,
        features={"polities": w.partition, "cities": w.cities, "roads": w.roads},
        layers=layers,
    )


# ----------------------------------------------------------------------------- checks


def test_mesh_follows_coast_and_river(world: World) -> None:
    mesh = world.mesh
    assert mesh.crs == CRS
    assert {"coast", "river"} <= set(mesh.tag_names)
    # the river reaches the coast at the mouth: a node shared by both tags
    mouth = int(mesh.nearest_node(MOUTH[None])[0])
    np.testing.assert_array_equal(mesh.nodes[mouth], MOUTH)
    assert mouth in mesh.tag_edges("coast")
    assert mouth in mesh.tag_edges("river")


def test_population_holds_the_raster_and_the_kernels(world: World) -> None:
    mesh, pop = world.mesh, world.population
    assert np.all(pop.values >= 0)
    # the raster covers the domain exactly: its integral plus the kernels' mass inside
    blank = Raster((float(ORIGIN[0]), float(ORIGIN[1])), (10 * KM, 10 * KM), np.zeros((15, 20)))
    raster_total = float(_density(blank.cell_centers()).sum()) * (10 * KM) ** 2
    # the west-edge kernel loses about Phi(-4/5) of its mass beyond the boundary
    lost = 30_000.0 * 0.5 * (1 + math.erf(-4 / 5 / math.sqrt(2)))
    want = raster_total + world.kernel_mass_inside - lost
    assert pop.integrate() == pytest.approx(want, rel=1e-6)
    assert mesh.area == pytest.approx(200 * 150 * KM**2, rel=1e-12)


def test_partition_borders_follow_coast_and_river(world: World) -> None:
    p = world.partition
    assert set(p.ids) == {GULF, WEST, EAST}
    assert p.adjacency()[WEST] == frozenset({GULF, EAST})
    assert p.edges[_edge_between(p, WEST, GULF)].snapped == "coast"
    assert p.edges[_edge_between(p, WEST, EAST)].snapped == "river"
    assert sum(p.area(f) for f in p.ids) == pytest.approx(world.mesh.area, rel=1e-12)


def test_face_integrals_sum_to_the_total(world: World) -> None:
    per_face = world.partition.integrate(world.population)
    assert set(per_face) == {GULF, WEST, EAST}
    assert all(v > 0 for v in per_face.values())
    assert sum(per_face.values()) == pytest.approx(world.population.integrate(), rel=1e-10)


def test_city_on_the_river_is_shared_by_both_banks(world: World) -> None:
    fractions = world.cities.overlap_fractions(world.partition)[BABYLON]
    assert set(fractions) == {WEST, EAST}
    assert sum(fractions.values()) == pytest.approx(1.0, abs=1e-12)
    assert world.cities.primary_face(BABYLON, world.partition) in (WEST, EAST)
    # the city's people (most of the interior kernel) are counted inside it
    assert world.cities.integrate(world.population)[BABYLON] > 0.6 * 200_000.0


def test_roads_effect_lowers_the_route_cost(world: World) -> None:
    ctx = _context(world)
    graph = RoutingGraph.from_mesh(world.cost)
    with_roads = apply_routing_effects(["roads"], graph, ctx)
    assert "roads" in with_roads.labels
    assert len(with_roads.arcs_labelled("roads")) > 0

    kish, susa = xy((40, 110))[0], xy((185, 120))[0]
    before = graph.shortest_path(kish, susa)
    after = with_roads.shortest_path(kish, susa)
    assert before.reachable
    assert after.reachable
    # on foot the straight line costs at least its length; the road costs 0.2 per metre
    assert before.cost >= np.hypot(*(susa - kish))
    assert after.cost < 0.5 * before.cost
    # a pair away from the road is not affected
    far = graph.costs(xy((10, 10)), xy((60, 20)))
    np.testing.assert_allclose(with_roads.costs(xy((10, 10)), xy((60, 20))), far, rtol=1e-12)


def test_effect_overrides_show_in_provenance(world: World) -> None:
    ctx = _context(world)
    layers = apply_effects(["roads", Irrigation()], ctx)
    inside, outside = xy((125, 70))[0], xy((40, 110))[0]
    sample = layers[POPULATION_DENSITY.name].sample(T, np.vstack([inside, outside]))
    base = ctx.layers[POPULATION_DENSITY.name].sample(T, np.vstack([inside, outside]))
    np.testing.assert_allclose(sample.values, base.values * [2.0, 1.0], rtol=1e-12)
    prov = sample.provenance_at(0)
    assert prov.is_modified
    assert prov.latest.name == "irrigation.canals"
    assert prov.latest.kind == SourceKind.OVERRIDE
    assert prov.origin.name == POPULATION_DENSITY.name
    assert not sample.provenance_at(1).is_modified
    # the context's own layers are untouched
    untouched = ctx.layers[POPULATION_DENSITY.name].sample(T, inside[None])
    assert not untouched.provenance_at(0).is_modified


def test_embedded_river_crossings_boats_and_bridge(world: World) -> None:
    source, mouth = feature_id("node", "source"), feature_id("node", "mouth")
    euphrates = feature_id("river", "euphrates")
    width = 300.0
    rivers = RiverLayer(
        {source: RIVER[0], mouth: RIVER[-1]},
        {euphrates: NetworkEdge(Polyline(RIVER), source, mouth)},  # the constraint itself
        tol=1.0,
        widths={euphrates: width},
    )
    ctx = EffectContext(T, world.mesh, {"roads": world.roads, "rivers": rivers})
    graph = RoutingGraph.from_mesh(world.cost)
    roads = apply_routing_effects(["roads"], graph, ctx)
    g = apply_routing_effects(["rivers", "roads"], graph, ctx)
    tagged = world.mesh.tag_edge_ids("river")
    assert len(g.arcs_labelled("rivers")) == 2 * len(tagged)  # every stem edge, both ways
    assert len(g.arcs_labelled("rivers.access")) == 0  # nothing feature-only
    assert len(g.arcs_labelled("rivers.bridge")) > 0  # the royal road crosses it
    # one crossing on land (cost 1 per metre), far from the road
    west, east = xy((70, 130))[0], xy((120, 130))[0]
    extra = g.shortest_path(west, east).cost - roads.shortest_path(west, east).cost
    assert extra == pytest.approx(float(crossing_distance(width)), rel=1e-9)
    # downstream by boat is cheaper than upstream
    upper, lower = xy((95, 120))[0], xy((155, 38))[0]
    assert g.shortest_path(upper, lower).cost < 0.5 * g.shortest_path(lower, upper).cost
