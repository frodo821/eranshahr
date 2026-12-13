"""Production: each capacity source against hand calculations (rain-fed with cropping
intensity, irrigation, groundwater routing and extraction, pastoralism, fishing, urban
provisioning), food and surplus."""

import math
from typing import Any

import numpy as np
import pytest
from systems_support import MESH, make_world, run, uniform_population

from eranshahr.data.cities import CityPosition, CitySpec, city_layer
from eranshahr.layers import FunctionLayer
from eranshahr.systems import ProductionParams, ProductionSystem
from eranshahr.systems.production import (
    closed_basins,
    cropping_intensity,
    downslope,
    groundwater_extraction,
    miami_npp,
    salt_flats,
    trapezoid,
    water_factor,
)

Y = 0.015  # the default y_max
ONLY_FARMS = {
    "harvest_sd": 0.0,
    "pastoral_offtake": 0.0,
    "extraction_efficiency": 0.0,
    "fish_yield": 0.0,
    "river_fish_yield": 0.0,
}


def capacity(world: Any, **params: float) -> Any:
    p = ProductionParams(**{**ONLY_FARMS, **params})  # type: ignore[arg-type]
    pop = uniform_population(world, 1e-6)
    return run(world, [ProductionSystem(p)], {"population": pop})


def test_suitability_factors() -> None:
    t = np.array([-5.0, 4.0, 8.0, 20.0, 26.0, 29.5, 40.0])
    np.testing.assert_allclose(trapezoid(t, 0, 8, 26, 33), [0, 0.5, 1, 1, 1, 0.5, 0])
    p = np.array([100.0, 150.0, 350.0, 550.0, 900.0])
    np.testing.assert_allclose(water_factor(p, 150, 550), [0, 0, 0.5, 1, 1])
    np.testing.assert_allclose(
        cropping_intensity(np.array([300.0, 550.0, 775.0, 1000.0, 2000.0]), 550, 1000, 2.0),
        [1.0, 1.0, 1.5, 2.0, 2.0],
    )
    # Miami model: 1000 mm and 30 degC limited by rain; 0 degC by temperature
    npp = miami_npp(np.array([1000.0, 1000.0]), np.array([30.0, 0.0]))
    assert npp[0] == pytest.approx(3.0 * (1 - math.exp(-0.664)))
    assert npp[1] == pytest.approx(3.0 / (1 + math.exp(1.315)))


def test_rainfed_capacity_and_food() -> None:
    w = make_world()
    sim = capacity(w)
    mass = np.asarray(w.mass)
    k_expected = Y * 1.0 * 1.0 * 0.5 * mass / 250.0  # y_max f_T f_W C m / need
    np.testing.assert_allclose(sim.state["carrying_capacity"].value, k_expected, rtol=1e-12)
    pop = uniform_population(w, 1e-6)
    # labour-limited: P / (l K) = 1e-6 / (0.25 * 3e-5): 2/15 of the land is worked
    food = 250.0 * k_expected * np.minimum(1.0, pop / (0.25 * k_expected))
    np.testing.assert_allclose(sim.state["food"].value, food, rtol=1e-12)
    np.testing.assert_allclose(sim.state["food_ratio"].value, food / (250.0 * pop), rtol=1e-12)
    np.testing.assert_allclose(sim.state["surplus"].value, food - 250.0 * pop, rtol=1e-12)
    src = sim.state["capacity_sources"].value
    np.testing.assert_allclose(src.rainfed, k_expected, rtol=1e-12)
    np.testing.assert_allclose(src.total, k_expected, rtol=1e-12)


def test_wet_lands_are_cropped_every_year() -> None:
    dry = capacity(make_world(precipitation=550.0)).state["carrying_capacity"].value
    wet = capacity(make_world(precipitation=1000.0)).state["carrying_capacity"].value
    mid = capacity(make_world(precipitation=775.0)).state["carrying_capacity"].value
    np.testing.assert_allclose(wet, 2.0 * dry, rtol=1e-12)
    np.testing.assert_allclose(mid, 1.5 * dry, rtol=1e-12)


def test_irrigation_supply_and_tech() -> None:
    # dry (f_W = 0): only the irrigated half of the cropland yields, psi * supply
    w = make_world(precipitation=100.0, irrigated_fraction=0.25, irrigation_supply=0.5)
    sim = capacity(w)
    y = Y * (0.5 * 0.0 + 0.5 * 1.6 * 0.5)
    expected = y * 0.5 * np.asarray(w.mass) / 250.0
    np.testing.assert_allclose(sim.state["carrying_capacity"].value, expected, rtol=1e-12)
    harvest = sim.state["harvest"].value
    np.testing.assert_allclose(harvest.irrigated_share, 0.5)
    np.testing.assert_allclose(harvest.water_factor, 0.0)


def test_groundwater_routing_down_a_chain() -> None:
    """Three nodes in a row draining 0 -> 1 -> 2: half the passing water is taken at
    each, unless the demand is smaller; what is not taken flows on."""
    rec = np.array([1, 2, -1])
    order = np.array([0, 1, 2])
    arriving, taken = groundwater_extraction(
        np.array([10.0, 0.0, 0.0]), rec, order, np.full(3, 0.5), np.full(3, 1e9)
    )
    np.testing.assert_allclose(taken, [5.0, 2.5, 1.25])
    np.testing.assert_allclose(arriving, [10.0, 5.0, 2.5])
    _, taken = groundwater_extraction(
        np.array([10.0, 0.0, 0.0]), rec, order, np.array([0.0, 0.5, 0.5]), np.array([0, 1.0, 9])
    )
    np.testing.assert_allclose(taken, [0.0, 1.0, 4.5])  # the mountain only recharges


def test_closed_basins_and_salt_flats() -> None:
    """A chain 0 -> 1 -> 2 (a pit) and a lone node 3 on the domain edge: the basin of 2
    is the area of 0, 1, 2; nodes within the relief above an arid interior sink on land
    are salt flats, and nothing is where the sink is wet, small, at sea or on the edge."""
    rec = np.array([1, 2, -1, -1])
    order = np.array([0, 1, 2, 3])  # upslope first
    term, basin = closed_basins(rec, order, np.array([1.0, 2.0, 4.0, 8.0]))
    np.testing.assert_array_equal(term, [2, 2, 2, 3])
    np.testing.assert_allclose(basin, [0.0, 0.0, 7.0, 8.0])
    z = np.array([300.0, 240.0, 200.0, 100.0])
    interior = np.array([True, True, True, False])
    land = np.ones(4)

    def flats(precip: float = 100.0, min_basin: float = 5.0, sink_land: float = 1.0) -> Any:
        lf = land.copy()
        lf[2] = sink_land
        return salt_flats(z, term, basin, interior, lf, np.full(4, precip), 50.0, 200.0, min_basin)

    np.testing.assert_array_equal(flats(), [False, True, True, False])
    assert not flats(precip=250.0).any()  # a wet basin drains or freshens
    assert not flats(min_basin=10.0).any()  # a mesh pit, not a basin
    assert not flats(sink_land=0.2).any()  # the sink is a lake or the sea


def test_salt_flats_have_no_pasture_nor_qanats() -> None:
    """A bowl at 100 mm/yr: the flat floor is a salt flat (no pasture, no groundwater),
    the rim keeps its pasture."""
    r = np.hypot(MESH.nodes[:, 0] - 50_000.0, MESH.nodes[:, 1] - 25_000.0)
    bowl = FunctionLayer(
        "elevation",
        lambda t, p: 500.0 + 0.01 * np.hypot(p[:, 0] - 50_000.0, p[:, 1] - 25_000.0),
    )
    w = make_world(layers=[bowl], cropland_fraction=0.0, precipitation=100.0)
    src = capacity(w, pastoral_offtake=0.05, salt_basin=1e8).state["capacity_sources"].value
    floor = r <= 5_000.0 - 1e-6  # within 50 m of the sink at 0.01 m/m
    assert floor.any()
    assert np.all(src.pastoral[floor] == 0.0)
    assert np.all(src.pastoral[r > 6_000.0] > 0.0)
    wet = (
        capacity(
            make_world(layers=[bowl], cropland_fraction=0.0, precipitation=300.0),
            pastoral_offtake=0.05,
            salt_basin=1e8,
        )
        .state["capacity_sources"]
        .value
    )
    assert np.all(wet.pastoral > 0.0)


def test_downslope_receivers_on_a_tilted_plane() -> None:
    z = 1000.0 - 0.01 * MESH.nodes[:, 0]  # falling eastward
    rec = downslope(MESH, z)
    east = MESH.nodes[:, 0] == MESH.nodes[:, 0].max()
    assert np.all(rec[east] == -1)
    ok = rec >= 0
    assert np.all(MESH.nodes[rec[ok], 0] > MESH.nodes[ok, 0])
    assert np.all(z[rec[ok]] < z[ok])


def test_groundwater_irrigates_the_piedmont_from_the_mountain_rain() -> None:
    """A dry plain (100 mm) below a mountain front (west, 600 mm): no rain-fed crop on
    the plain, but the mountain recharge reaches its qanats. A drought lowers it."""
    x = MESH.nodes[:, 0]
    elev = FunctionLayer("elevation", lambda t, p: 2000.0 - 0.019 * p[:, 0])  # 1.9% slope
    rain = FunctionLayer("precipitation", lambda t, p: np.where(p[:, 0] < 30_000.0, 600.0, 100.0))

    def world(scale: float = 1.0):  # type: ignore[no-untyped-def]
        r = FunctionLayer("precipitation", lambda t, p: scale * rain.values(t, p))
        return make_world(layers=[elev, r])

    sim = capacity(world(), extraction_efficiency=0.3)
    src = sim.state["capacity_sources"].value
    plain = x >= 30_000.0
    assert src.rainfed[plain].sum() == 0.0
    assert src.groundwater[plain].sum() > 0.0
    # water balance: what is taken never exceeds the recharge
    mass = np.asarray(sim.world.mass)
    recharge = 0.1 * np.maximum(0.0, rain.values(0.0, MESH.nodes) - 100.0) * 1e-3 * mass
    gamma = sim.state["harvest"].value.groundwater_share
    taken = gamma * 0.8 * 0.5 * mass
    assert taken.sum() <= recharge.sum() * (1 + 1e-12)
    k_gw = Y * 1.6 * gamma * 0.5 * mass / 250.0
    np.testing.assert_allclose(src.groundwater, k_gw, rtol=1e-12)
    drought = capacity(world(0.7), extraction_efficiency=0.3).state["capacity_sources"].value
    # recharge falls from 0.1 * 500 to 0.1 * 320 mm (plain: none either way)
    assert drought.groundwater.sum() == pytest.approx(src.groundwater.sum() * 320 / 500, rel=0.05)


def test_pastoral_capacity() -> None:
    w = make_world(cropland_fraction=0.0, precipitation=175.0, land_fraction=0.5)
    sim = capacity(w, pastoral_offtake=0.05)
    npp = 3.0 * (1 - math.exp(-0.000664 * 175.0))  # kg/m2/yr, rain-limited at 18 degC
    arid = (175.0 - 50.0) / (200.0 - 50.0)  # usable share of the forage at 175 mm
    npp *= arid
    expected = 0.5 * np.asarray(w.mass) * npp * 0.05 / 10_000.0
    np.testing.assert_allclose(sim.state["carrying_capacity"].value, expected, rtol=1e-12)
    density = expected.sum() / np.asarray(w.mass).sum() * 1e6 / 0.5
    assert 0.5 < density < 3.0  # persons per km2 of land: a nomad density
    # no usable forage at 50 mm and below (hyper-arid)
    dry = capacity(make_world(cropland_fraction=0.0, precipitation=50.0), pastoral_offtake=0.05)
    assert np.all(dry.state["carrying_capacity"].value == 0.0)
    # closed forest: grazing at 0.3 at 1000 mm
    forest = capacity(
        make_world(cropland_fraction=0.0, precipitation=1000.0), pastoral_offtake=0.05
    )
    npp_f = 3.0 * (1 - math.exp(-0.664))
    np.testing.assert_allclose(
        forest.state["carrying_capacity"].value,
        np.asarray(w.mass) * npp_f * 0.3 * 0.05 / 10_000.0,
        rtol=1e-12,
    )
    # above the treeline (below 4 degC) the same rain feeds open alpine pasture: no forest
    cold = capacity(
        make_world(cropland_fraction=0.0, precipitation=1000.0, temperature=3.0),
        pastoral_offtake=0.05,
    )
    npp_c = min(npp_f, 3.0 / (1 + math.exp(1.315 - 0.119 * 3.0)))
    np.testing.assert_allclose(
        cold.state["carrying_capacity"].value,
        np.asarray(w.mass) * npp_c * 0.05 / 10_000.0,
        rtol=1e-12,
    )
    # regression (P4.1 review): the pasture is the land not under crops, L - C (cropland
    # is a share of the whole node), not (1 - C) L; cropland beyond the land is capped
    for crop, pasture in ((0.3, 0.2), (0.8, 0.0)):
        mixed = make_world(cropland_fraction=crop, precipitation=175.0, land_fraction=0.5)
        src = capacity(mixed, pastoral_offtake=0.05).state["capacity_sources"].value
        np.testing.assert_allclose(
            src.pastoral, pasture * np.asarray(w.mass) * npp * 0.05 / 10_000.0, rtol=1e-12
        )
    capped = capacity(make_world(cropland_fraction=0.8, precipitation=400.0, land_fraction=0.5))
    half = capacity(make_world(cropland_fraction=0.5, precipitation=400.0, land_fraction=0.5))
    np.testing.assert_allclose(
        capped.state["carrying_capacity"].value, half.state["carrying_capacity"].value
    )


def test_fish_are_landed_within_range() -> None:
    """Sea west of x = 50 km (20 m deep), land east: water within 15 km of a landing
    yields fish there, nothing beyond."""
    land = FunctionLayer("land_fraction", lambda t, p: (p[:, 0] >= 50_000.0).astype(float))
    depth = FunctionLayer("water_depth", lambda t, p: np.where(p[:, 0] < 50_000.0, 20.0, 0.0))
    w = make_world(layers=[land, depth], cropland_fraction=0.0)
    sim = capacity(w, fish_yield=0.001)
    src = sim.state["capacity_sources"].value
    x = MESH.nodes[:, 0]
    mass = np.asarray(w.mass)
    water = (x < 50_000.0) & (x >= 50_000.0 - 15_000.0 - 1e-6)
    expected = 0.3 * 0.001 * mass[water].sum() / 250.0
    assert src.fish.sum() == pytest.approx(expected, rel=1e-12)
    assert np.all(src.fish[x < 50_000.0] == 0.0)  # landed on land nodes only
    assert src.fish[x == 50_000.0].sum() == pytest.approx(expected, rel=1e-12)
    deep = FunctionLayer("water_depth", lambda t, p: np.where(p[:, 0] < 50_000.0, 200.0, 0.0))
    sim2 = capacity(make_world(layers=[land, deep], cropland_fraction=0.0), fish_yield=0.001)
    assert sim2.state["capacity_sources"].value.fish.sum() == pytest.approx(0.2 * expected)


class _Identity:
    def forward(self, xy):  # type: ignore[no-untyped-def]
        return np.asarray(xy, dtype=np.float64).reshape(-1, 2)


def cities(*specs: tuple[str, tuple[float, float], float]):  # type: ignore[no-untyped-def]
    located = [
        CityPosition(CitySpec(k, k, None, population=p, lonlat=xy), xy, "test")
        for k, xy, p in specs
    ]
    return city_layer(located, _Identity())  # type: ignore[arg-type]


def test_cities_are_fed_from_their_hinterland_and_capacity_is_conserved() -> None:
    town = cities(("town", (50_000.0, 25_000.0), 300.0))
    w = make_world(features={"cities": town})
    alone = capacity(make_world()).state["carrying_capacity"].value
    sim = capacity(w, marketed_share=0.2, supply_scale=50_000.0)
    k = sim.state["carrying_capacity"].value
    src = sim.state["capacity_sources"].value
    assert k.sum() == pytest.approx(alone.sum(), rel=1e-12)  # moved, not made
    node = int(np.argmin(np.hypot(*(MESH.nodes - (50_000.0, 25_000.0)).T)))
    assert src.imports[node] == pytest.approx(300.0)  # demand met
    assert src.exports.sum() == pytest.approx(300.0)
    assert k[node] == pytest.approx(alone[node] - src.exports[node] + 300.0)
    # exports fall with route cost: the near nodes give more per capacity
    d = np.hypot(*(MESH.nodes - MESH.nodes[node]).T)
    share = src.exports / alone
    assert share[(d > 0) & (d < 6_000)].mean() > share[d > 40_000].mean()
    # a city too large for its reach: imports are capped by the marketed share
    big = cities(("town", (50_000.0, 25_000.0), 1e9))
    sim = capacity(make_world(features={"cities": big}), marketed_share=0.2)
    got = sim.state["capacity_sources"].value.imports.sum()
    assert got < 0.2 * alone.sum()
    rows = sim.recorder.rows("provisioning")
    assert rows
    assert rows[0]["imports"] == pytest.approx(got)


def test_a_dearer_route_starves_the_city() -> None:
    town = cities(("town", (50_000.0, 25_000.0), 1e9))
    cheap = capacity(make_world(features={"cities": town}), marketed_share=0.2)
    dear = capacity(
        make_world(
            features={"cities": town}, layers=[FunctionLayer("movement_cost", lambda t, p: 3.0)]
        ),
        marketed_share=0.2,
    )
    a = cheap.state["capacity_sources"].value.imports.sum()
    b = dear.state["capacity_sources"].value.imports.sum()
    assert b < 0.7 * a


def test_harvest_noise_has_mean_one_and_is_shared_by_cells() -> None:
    w = make_world()
    params = ProductionParams(harvest_sd=0.3, harvest_cell=50_000.0)
    sim = run(
        w, [ProductionSystem(params)], {"population": uniform_population(w, 1e-6)}, years=200.0
    )
    eps = sim.state["harvest"].value.harvest_factor
    assert len(np.unique(eps)) <= 6  # 100 x 50 km in 50 km cells (+ the far edges)
    rows = sim.recorder.rows("production")
    mean = np.mean([r["harvest_factor"] for r in rows])
    assert mean == pytest.approx(1.0, abs=0.05)
