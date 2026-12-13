"""Water bodies from surface levels over a bed raster: flood fill from a seed, depth,
disconnected bodies, synthetic beds under flat DEM lakes, derived layers following
level overrides, and the depth-dependent water cost."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eranshahr.data import GridProjector, GridSpec
from eranshahr.data.water import WaterBody, WaterModel, lake_level, water_layers
from eranshahr.layers import ConstantLayer, LayerSet, Override
from eranshahr.layers.names import LAND_FRACTION, SEA_LEVEL, WATER_DEPTH
from eranshahr.mesh.backend import generate_mesh
from eranshahr.mesh.spec import Mesh, MeshSpec
from eranshahr.space.cost import TerrainCost
from eranshahr.space.projection import laea, lonlat_box
from eranshahr.space.routing import RoutingGraph

BOX = (44.0, 30.0, 46.0, 32.0)
LAEA = laea(45.0, 31.0)
GRID = GridSpec(43.5, 29.5, 0.02, 0.02, 150, 150)
WEST, EAST, SOUTH = (44.5, 31.0), (45.5, 31.0), (45.0, 30.3)
LAND = 50.0


def _centres() -> tuple[np.ndarray, np.ndarray]:
    lon = GRID.west + GRID.dlon * (np.arange(GRID.nx) + 0.5)
    lat = GRID.south + GRID.dlat * (np.arange(GRID.ny) + 0.5)
    return np.meshgrid(lon, lat)


def bowl(centre: tuple[float, float], depth: float, radius: float = 0.3) -> np.ndarray:
    lon, lat = _centres()
    r = np.hypot(lon - centre[0], lat - centre[1])
    out: np.ndarray = depth * np.clip(1.0 - r / radius, 0.0, None)
    return out


def bed() -> Any:
    """Plain at 50 m with two 100 m bowls (west, east) and a small depression (south)
    whose floor is at -20 m: below sea level, but cut off from the sea."""
    return LAND - bowl(WEST, 100.0) - bowl(EAST, 100.0) - bowl(SOUTH, 70.0, 0.1)


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    return generate_mesh(MeshSpec(lonlat_box(LAEA, BOX, points_per_side=41), size=8_000.0))


@pytest.fixture(scope="module")
def projector(mesh: Mesh) -> GridProjector:
    return GridProjector.build(mesh, LAEA, GRID)


BODIES = (
    WaterBody("sea", WEST, SEA_LEVEL.name),
    WaterBody("lake", EAST, lake_level("lake")),
)


def model(
    mesh: Mesh,
    projector: GridProjector,
    bodies: tuple[WaterBody, ...] = BODIES,
    z: Any = None,
    cache: Path | None = None,
) -> WaterModel:
    return WaterModel(
        mesh, LAEA, GRID, bed() if z is None else z, bodies, lambda: projector, cache=cache
    )


def layers(m: WaterModel, sea: float = 0.0, lake: float = 10.0) -> LayerSet:
    return LayerSet.of(
        *water_layers(m),
        ConstantLayer(SEA_LEVEL.name, sea),
        ConstantLayer(lake_level("lake"), lake),
    )


def test_bodies_fill_from_their_seeds_only(mesh: Mesh, projector: GridProjector) -> None:
    m = model(mesh, projector)
    owner, depth = m.masks((0.0, 10.0))
    z = m.bed
    np.testing.assert_array_equal(owner == 0, (z < 0) & (bowl(WEST, 1.0) > 0))
    np.testing.assert_array_equal(owner == 1, (z < 10) & (bowl(EAST, 1.0) > 0))
    # the south depression lies below sea level but is not connected: land
    assert np.all(owner[bowl(SOUTH, 1.0, 0.1) > 0] == -1)
    np.testing.assert_allclose(depth[owner == 0], 0.0 - z[owner == 0])
    np.testing.assert_allclose(depth[owner == 1], 10.0 - z[owner == 1])
    assert depth[owner == 1].max() == pytest.approx(10.0 - z.min(), abs=2.0)
    # a dry body: the level below its deepest point
    dry, _ = m.masks((0.0, -60.0))
    assert not np.any(dry == 1)
    # the sea overtopping the 50 m plain takes everything (the lake first claimed by it)
    flood, _ = m.masks((60.0, 10.0))
    assert np.all(flood == 0)


def test_land_fraction_and_depth_follow_level_overrides(
    mesh: Mesh, projector: GridProjector, tmp_path: Path
) -> None:
    m = model(mesh, projector, cache=tmp_path)
    base = layers(m)
    nodes = mesh.nodes
    land0 = base[LAND_FRACTION.name].values(0.0, nodes)
    depth0 = base[WATER_DEPTH.name].values(0.0, nodes)
    assert land0.min() == pytest.approx(0.0, abs=1e-9)
    assert land0.max() == pytest.approx(1.0)
    assert depth0.max() > 30.0
    assert np.all(depth0[land0 > 1 - 1e-9] == 0.0)
    # raise the sea by 20 m: the western body grows, the lake does not move
    higher = base.override(SEA_LEVEL.name, Override.shift("transgression", 20.0))
    land1 = higher[LAND_FRACTION.name].values(0.0, nodes)
    west = np.hypot(*(nodes - LAEA.forward([WEST])[0]).T) < 40_000
    east = np.hypot(*(nodes - LAEA.forward([EAST])[0]).T) < 40_000
    assert land1[west].sum() < land0[west].sum() - 1.0
    np.testing.assert_allclose(land1[east], land0[east])
    depth1 = higher[WATER_DEPTH.name].values(0.0, nodes)
    assert depth1[west].max() == pytest.approx(depth0[west].max() + 20.0, rel=0.05)
    # cached: one state per set of levels, on disk too
    assert len(list(tmp_path.glob("water-*.npz"))) == 2
    again = model(mesh, projector, cache=tmp_path)
    again._projector_fn = lambda: pytest.fail("the cache should be used")
    np.testing.assert_array_equal(again.state((0.0, 10.0)).water, m.state((0.0, 10.0)).water)


def test_a_flat_dem_lake_gets_a_bed_of_its_mean_depth(mesh: Mesh, projector: GridProjector) -> None:
    surface = 20.0
    z = np.where(bowl(EAST, 1.0) > 0, surface, LAND)  # the DEM shows only the surface
    body = WaterBody("lake", EAST, lake_level("lake"), surface=surface, mean_depth=8.0)
    m = model(mesh, projector, bodies=(BODIES[0], body), z=z)
    owner, depth = m.masks((0.0, surface))
    lake = owner == 1
    np.testing.assert_array_equal(lake, bowl(EAST, 1.0) > 0)
    assert depth[lake].mean() == pytest.approx(8.0, rel=1e-9)
    assert depth[lake].min() > 0
    # deepest in the middle
    i, j = np.unravel_index(np.argmax(np.where(lake, depth, -1)), depth.shape)
    lon, lat = _centres()
    assert np.hypot(lon[i, j] - EAST[0], lat[i, j] - EAST[1]) < 0.05
    with pytest.raises(ValueError, match="not at the surface"):
        model(
            mesh, projector, bodies=(WaterBody("x", WEST, "l", surface=20.0, mean_depth=1.0),), z=z
        )


def test_disconnected_bodies_are_not_crossable_by_water(
    mesh: Mesh, projector: GridProjector
) -> None:
    """The two bowls are 1 degree apart with 40 km of plain between their shores: a
    route from one to the other pays for the land; sailing within one is cheap."""
    m = model(mesh, projector)
    ls = layers(m)
    cost = TerrainCost(slope_exponent=0.0, altitude_penalty=0.0)
    graph = RoutingGraph.from_mesh(cost.field(mesh, ls, 0.0), rings=2)
    w, e = LAEA.forward([WEST])[0], LAEA.forward([EAST])[0]
    across = graph.shortest_path(w, e)
    straight = float(np.hypot(*(e - w)))
    # deep water in both bowls (open sailing at 0.25) and dry plain between them (1.0)
    land_gap = straight - 2 * 0.25 * 111_000 * 0.86
    assert across.cost > 0.9 * land_gap
    inside = graph.shortest_path(w, w + np.array([0.0, 15_000.0]))
    assert inside.cost < 0.35 * 15_000.0
    # raise the sea over the plain: now one body, sailing all the way
    merged = ls.override(SEA_LEVEL.name, Override.set("flood", 60.0))
    g2 = RoutingGraph.from_mesh(cost.field(mesh, merged, 0.0), rings=2)
    assert g2.shortest_path(w, e).cost < 0.3 * straight


def test_water_cost_by_depth() -> None:
    c = TerrainCost()
    np.testing.assert_allclose(
        c.water_cost(np.array([0.0, 0.5, 1.0, 5.5, 10.0, 500.0])),
        [3.0, 3.0, 0.5, 0.375, 0.25, 0.25],
    )
    with pytest.raises(ValueError, match="water_draft"):
        TerrainCost(water_draft=20.0)


def test_level_overrides_reach_the_provenance_of_wet_nodes(
    mesh: Mesh, projector: GridProjector
) -> None:
    """Regression (P4.1 review): the derived layers carry, per point, the history of the
    level of the body there, so a sea-level override shows on the sea's nodes (and on
    what is computed from them) but not on dry land or on the lake."""
    from eranshahr.core.provenance import SourceKind
    from eranshahr.engine import Simulation
    from eranshahr.state.variables import NodalProvenance, assumptions
    from eranshahr.state.world import World
    from eranshahr.systems import ProductionParams, ProductionSystem

    m = model(mesh, projector)
    ls = layers(m).override(SEA_LEVEL.name, Override.shift("transgression", 5.0))
    nodes = mesh.nodes
    for name in (LAND_FRACTION.name, WATER_DEPTH.name):
        s = ls[name].sample(0.0, nodes)
        state = m.state((5.0, 10.0))
        for k in range(len(nodes)):
            names = {src.name for src in s.provenance_at(k).chain}
            assert ("transgression" in names) == (state.body[k] == 0)
            assert s.provenance_at(k).latest.kind is SourceKind.MODEL
    # off-node points too
    probe = LAEA.forward([WEST, (45.0, 31.8)])
    s = ls[LAND_FRACTION.name].sample(0.0, probe)
    assert "transgression" in str(s.provenance_at(0))
    assert "transgression" not in str(s.provenance_at(1))
    # production inherits the assumption on the coast
    climate = {"temperature": 15.0, "precipitation": 400.0, "cropland_fraction": 0.5}
    full = ls
    for layer_name, v in climate.items():
        full = full.with_layer(ConstantLayer(layer_name, v))
    full = full.with_layer(ConstantLayer("irrigated_fraction", 0.0))
    full = full.with_layer(ConstantLayer("elevation", 0.0))
    world = World(mesh, full, {}, ())
    pop = 1e-6 * np.asarray(world.mass)
    sim = Simulation(
        world, [ProductionSystem(ProductionParams())], t0=0.0, t1=1.0, initial={"population": pop}
    ).run()
    prov = sim.state["carrying_capacity"].provenance
    assert isinstance(prov, NodalProvenance)
    coast = np.flatnonzero((m.state((5.0, 10.0)).body == 0) & (m.state((5.0, 10.0)).water < 1))
    dry = np.flatnonzero(m.state((5.0, 10.0)).water == 0)
    assert coast.size
    assert dry.size

    def assumed(k: Any) -> bool:
        return any(a.name == "transgression" for a in assumptions(prov.at(int(k))))

    assert all(assumed(k) for k in coast)
    assert not any(assumed(k) for k in dry)
    # a famine on the coast names the land fraction and the override among its causes
    from eranshahr.systems import DemographyParams, DemographySystem

    over = 0.02 * np.asarray(world.mass)  # far above the capacity everywhere
    sim = Simulation(
        world,
        [ProductionSystem(ProductionParams()), DemographySystem(DemographyParams())],
        t0=0.0,
        t1=1.0,
        initial={"population": over},
    ).run()
    famine = sim.log.query(kind="famine")[0]
    land = next(c for c in famine.causes if c.name == LAND_FRACTION.name)
    assert any(s.name == "transgression" for s in land.sources)
    assert famine in sim.log.because_of("transgression")
