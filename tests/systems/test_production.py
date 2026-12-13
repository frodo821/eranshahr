"""Production by livelihood: land potentials against hand calculations (rain-fed,
canal, qanat with groundwater routing, summer crops, dates, pastoralism, fishing), the
production function, the allocation of labour, the subsistence population, food, rent
and urban provisioning."""

import itertools
import math
from typing import Any

import numpy as np
import pytest
from systems_support import MESH, make_world, run, uniform_population

from eranshahr.data.cities import CityPosition, CitySpec, city_layer
from eranshahr.features.ids import feature_id
from eranshahr.features.partition import PartitionLayer
from eranshahr.features.river import RiverLayer
from eranshahr.layers import FunctionLayer
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.systems import PolitySystem, ProductionParams, ProductionSystem
from eranshahr.systems.production import (
    NAMES,
    allocate,
    closed_basins,
    downslope,
    drainage_levels,
    groundwater_extraction,
    miami_npp,
    output,
    people_of_labour,
    ramp,
    salt_flats,
    subsistence_population,
    transhumance,
    trapezoid,
    water_factor,
)

Y = 0.02  # the default y_max
PSI = 2.0  # the default irrigated ratio
NEED = 250.0
ONLY_FARMS = {
    "harvest_sd": 0.0,
    "pastoral_offtake": 0.0,
    "extraction_efficiency": 0.0,
    "stream_efficiency": 0.0,
    "rent_share": 0.4,  # the tests' round number (the default is calibrated)
    "fish_yield": 0.0,
    "river_fish_yield": 0.0,
    # no seed, fodder nor losses: the potentials are the gross ones (tested apart)
    "seed_ratio": (math.inf,) * 9,
    "fodder_share": (0.0,) * 9,
    "post_harvest_loss": (0.0,) * 9,
}
RAIN, CANAL, STREAM, QANAT, SUMMER, DATES, PASTORAL, TRANSHUMANT, FISH = (
    NAMES.index(k) for k in NAMES
)


def capacity(world: Any, density: float = 1e-6, **params: Any) -> Any:
    p = ProductionParams(**{**ONLY_FARMS, **params})
    pop = uniform_population(world, density)
    return run(world, [ProductionSystem(p)], {"population": pop})


def live(sim: Any) -> Any:
    return sim.state["livelihoods"].value


def test_suitability_factors() -> None:
    t = np.array([-5.0, 4.0, 8.0, 20.0, 26.0, 29.5, 40.0])
    np.testing.assert_allclose(trapezoid(t, 0, 8, 26, 33), [0, 0.5, 1, 1, 1, 0.5, 0])
    p = np.array([100.0, 150.0, 350.0, 550.0, 900.0])
    np.testing.assert_allclose(water_factor(p, 150, 550), [0, 0, 0.5, 1, 1])
    np.testing.assert_allclose(ramp(np.array([0.0, 21.0, 22.5, 30.0]), 21, 24), [0, 0, 0.5, 1])
    # Miami model: 1000 mm and 30 degC limited by rain; 0 degC by temperature
    npp = miami_npp(np.array([1000.0, 1000.0]), np.array([30.0, 0.0]))
    assert npp[0] == pytest.approx(3.0 * (1 - math.exp(-0.664)))
    assert npp[1] == pytest.approx(3.0 / (1 + math.exp(1.315)))


def test_production_function() -> None:
    """``Y = Λ (H/H°)^(1-a)``: ``Λ`` at the reference labour, constant returns to land
    and labour together, diminishing returns to labour alone, 0 without either."""
    lam, ref, a = 100.0, 4.0, 0.6

    def f(h: float) -> float:
        return float(output(np.array([lam]), np.array([ref]), np.array([a]), np.array([h]))[0])

    assert f(ref) == pytest.approx(lam)
    assert f(2 * ref) == pytest.approx(lam * 2**0.4)
    two = output(np.array([2 * lam]), np.array([2 * ref]), np.array([a]), np.array([2 * ref]))
    assert two[0] == pytest.approx(2 * f(ref))  # homogeneous of degree one
    per_head = [f(h) / h for h in (1.0, 2.0, 4.0, 8.0)]
    assert all(x > y for x, y in itertools.pairwise(per_head))
    assert f(0.0) == 0.0
    assert output(np.array([0.0]), np.array([ref]), np.array([a]), np.array([1.0]))[0] == 0.0


def test_allocation_equalises_marginal_products() -> None:
    """Two livelihoods at each of three nodes: the allocation spends all the labour, the
    marginal products are equal (to ``w``), and moving labour either way lowers output.
    A node with one livelihood puts everyone there; no labour, no allocation."""
    lam = np.array([[100.0, 50.0, 80.0, 10.0], [300.0, 0.0, 20.0, 10.0]])
    ref = np.array([[2.0, 1.0, 4.0, 1.0], [5.0, 0.0, 1.0, 1.0]])
    alpha = np.array([0.7, 0.4])
    h_tot = np.array([6.0, 3.0, 2.0, 0.0])
    h, w = allocate(lam, ref, alpha, h_tot)
    np.testing.assert_allclose(h.sum(axis=0), h_tot, rtol=1e-9)
    y = output(lam, ref, alpha, h)
    mp = (1 - alpha)[:, None] * y / np.where(h > 0, h, 1.0)
    np.testing.assert_allclose(mp[:, 0], w[0], rtol=1e-6)
    np.testing.assert_allclose(mp[:, 2], w[2], rtol=1e-6)
    assert h[1, 1] == 0.0
    assert h[0, 1] == pytest.approx(3.0)
    assert w[3] == 0.0
    assert np.all(h[:, 3] == 0.0)
    for shift in (-0.1, 0.1):
        moved = h.copy()
        moved[0, 0] += shift
        moved[1, 0] -= shift
        assert output(lam, ref, alpha, moved)[:, 0].sum() < y[:, 0].sum()
    # fixed shares (scenario): split as told over the livelihoods a node has
    hs, _ = allocate(lam, ref, alpha, h_tot, shares=(0.25, 0.75))
    np.testing.assert_allclose(hs[:, 0], [1.5, 4.5])
    np.testing.assert_allclose(hs[:, 1], [3.0, 0.0])


def test_subsistence_population() -> None:
    """One livelihood, no town: the rent feeds the rural non-farm people, so ``K*``
    solves ``(1 - θ) Y(H) = need H`` with ``H = (1 - σ) P`` in closed form; imports raise
    it by ``I / (a (1 - σ) need)`` at most; a town's dwellers farm only in part; fixed
    labour shares are used; a node with no land feeds what it imports."""
    lam, ref, a, need, sigma, theta = 1e5, 2.0, 0.6, 250.0, 0.1, 0.3
    one = (np.array([[lam]]), np.array([[ref]]), [a], need)
    k = subsistence_population(*one, rent_share=theta, nonfarm=sigma)[0]
    h = ((1 - theta) * lam * ref ** (a - 1) / need) ** (1 / a)
    assert k == pytest.approx(h / (1 - sigma), rel=1e-6)
    y = float(output(np.array([lam]), np.array([ref]), np.array([a]), np.array([h]))[0])
    assert theta * y >= need * sigma * k  # the rent covers the non-farm people
    assert (1 - theta) * y + need * sigma * k == pytest.approx(need * k, rel=1e-6)
    k2 = subsistence_population(*one, 100 * need, rent_share=theta, nonfarm=sigma)[0]
    assert k + 100.0 < k2 <= k + 100.0 / (a * (1 - sigma)) * (1 + 1e-6)
    # a town with room for 50 dwellers, a fifth of whom farm
    kt = subsistence_population(*one, rent_share=theta, nonfarm=sigma, town=50.0, town_farmers=0.2)[
        0
    ]
    ht = 0.2 * 50.0 + 0.9 * (kt - 50.0)
    np.testing.assert_allclose(people_of_labour(np.array([ht]), sigma, 50.0, 0.2), [kt])
    yt = float(output(np.array([lam]), np.array([ref]), np.array([a]), np.array([ht]))[0])
    fed = (1 - theta) * yt + min(theta * yt, need * (kt - ht))
    assert fed == pytest.approx(need * kt, rel=1e-6)
    assert kt > k  # the rent feeds the town dwellers (without them the state takes it)
    # fixed shares: all labour on the first of two livelihoods = that livelihood alone
    two = (np.array([[lam], [5 * lam]]), np.array([[ref], [ref]]), [a, a], need)
    ks = subsistence_population(*two, rent_share=theta, nonfarm=sigma, shares=(1.0, 0.0))[0]
    assert ks == pytest.approx(k, rel=1e-6)
    assert subsistence_population(*two, rent_share=theta, nonfarm=sigma)[0] > 3 * k
    # no land: imports alone
    k3 = subsistence_population(np.zeros((1, 1)), np.zeros((1, 1)), [a], need, 300 * need)[0]
    assert k3 == pytest.approx(300.0)


def test_rainfed_potential_labour_and_food() -> None:
    """Rain-fed cereals only (550 mm, 18 degC): ``Λ = y_max C m``, ``H° = C m ℓ / (10⁴
    D)``; all farm labour works it; food is what the producers keep."""
    w = make_world()
    sim = capacity(w)
    mass = np.asarray(w.mass)
    lv = live(sim)
    np.testing.assert_allclose(lv.potential[RAIN], Y * 0.5 * mass, rtol=1e-12)
    np.testing.assert_allclose(lv.reference[RAIN], 0.5 * mass * 40.0 / (1e4 * 100.0), rtol=1e-12)
    assert np.all(np.delete(lv.potential, RAIN, axis=0) == 0.0)
    pop = uniform_population(w, 1e-6)
    farm = 0.9 * pop  # rural non-farm 10 %
    np.testing.assert_allclose(lv.labour[RAIN], farm, rtol=1e-9)
    y = Y * 0.5 * mass * (farm / lv.reference[RAIN]) ** 0.3
    np.testing.assert_allclose(lv.output[RAIN], y, rtol=1e-9)
    local = np.minimum(0.4 * y, NEED * 0.1 * pop)  # the rent feeds the non-farm first
    food = 0.6 * y + local
    np.testing.assert_allclose(sim.state["food"].value, food, rtol=1e-9)
    np.testing.assert_allclose(sim.state["food_ratio"].value, food / (NEED * pop), rtol=1e-9)
    # the state's grain fills the granaries up to a quarter year of need; the rest goes
    # to the polity
    stored = np.minimum(0.4 * y - local, 0.25 * NEED * pop)
    np.testing.assert_allclose(sim.state["granary"].value, stored, rtol=1e-9)
    np.testing.assert_allclose(sim.state["surplus"].value, 0.4 * y - local - stored, rtol=1e-9)
    # K*: food per person at the need
    k = sim.state["carrying_capacity"].value
    h = 0.9 * k
    yk = Y * 0.5 * mass * (h / lv.reference[RAIN]) ** 0.3
    np.testing.assert_allclose(0.6 * yk + np.minimum(0.4 * yk, NEED * 0.1 * k), NEED * k, rtol=1e-6)
    rows = sim.recorder.rows("production")
    assert rows[0]["farm_share"] == pytest.approx(0.9)
    assert rows[0]["output_rain"] == pytest.approx(y.sum())


def test_summer_crops_and_dates_need_warmth_and_water() -> None:
    """Summer crops on the summer-rain share of the dry cropland and on the share of
    river land with summer water; dates on a share of the hot irrigated land."""
    mass = np.asarray(make_world().mass)
    wet = live(capacity(make_world(precipitation=775.0)))  # half-way to P_wet
    np.testing.assert_allclose(wet.potential[SUMMER], 0.04 * 0.5 * 0.5 * mass, rtol=1e-12)
    cool = live(capacity(make_world(precipitation=775.0, temperature=13.0)))
    np.testing.assert_allclose(cool.potential[SUMMER], 0.5 * wet.potential[SUMMER], rtol=1e-12)
    hot = live(capacity(make_world(precipitation=100.0, temperature=25.0, irrigated_fraction=0.5)))
    # all cropland irrigated (f_T = 1 at 25 degC); a tenth under palms
    np.testing.assert_allclose(hot.potential[DATES], 0.25 * 0.1 * 0.5 * mass, rtol=1e-12)
    np.testing.assert_allclose(hot.potential[CANAL], Y * PSI * 0.9 * 0.5 * mass, rtol=1e-12)
    np.testing.assert_allclose(hot.potential[SUMMER], 0.04 * 0.2 * 0.5 * mass, rtol=1e-12)
    assert np.all(hot.potential[RAIN] == 0.0)  # f_W = 0 at 100 mm


def test_irrigation_supply_and_tech() -> None:
    # dry (f_W = 0): only the irrigated half of the cropland yields, psi * supply
    w = make_world(precipitation=100.0, irrigated_fraction=0.25, irrigation_supply=0.5)
    sim = capacity(w)
    lv = live(sim)
    np.testing.assert_allclose(
        lv.potential[CANAL], Y * PSI * 0.5 * 0.25 * np.asarray(w.mass), rtol=1e-12
    )
    assert np.all(lv.potential[RAIN] == 0.0)
    harvest = sim.state["harvest"].value
    np.testing.assert_allclose(harvest.irrigated_share, 0.5)
    np.testing.assert_allclose(harvest.water_factor, 0.0)


def test_groundwater_routing_down_a_chain() -> None:
    """Three nodes in a row draining 0 -> 1 -> 2: half the passing water is taken at
    each, unless the demand is smaller; what is not taken flows on."""
    rec = np.array([1, 2, -1])
    arriving, taken = groundwater_extraction(
        np.array([10.0, 0.0, 0.0]), rec, np.full(3, 0.5), np.full(3, 1e9)
    )
    np.testing.assert_allclose(taken, [5.0, 2.5, 1.25])
    np.testing.assert_allclose(arriving, [10.0, 5.0, 2.5])
    _, taken = groundwater_extraction(
        np.array([10.0, 0.0, 0.0]), rec, np.array([0.0, 0.5, 0.5]), np.array([0, 1.0, 9])
    )
    np.testing.assert_allclose(taken, [0.0, 1.0, 4.5])  # the mountain only recharges


def routed_node_by_node(
    recharge: Any, receiver: Any, order: Any, efficiency: Any, demand: Any
) -> tuple[Any, Any]:
    """The reference: one node at a time in ``order`` (upslope first)."""
    arr = np.array(recharge, dtype=float)
    taken = np.zeros(len(arr))
    for i in order:
        taken[i] = min(efficiency[i] * arr[i], demand[i])
        if receiver[i] >= 0:
            arr[receiver[i]] += arr[i] - taken[i]
    return arr, taken


def test_routing_by_levels_matches_node_by_node() -> None:
    """On a rough terrain (many pits, long paths) the level-by-level routing gives the
    node-by-node sums to 1e-12, also with links cut (the rivers take the streams); each
    level drains only to later ones; the basins are those of the node-by-node walk."""
    rng = np.random.default_rng(3)
    mesh = rectangle_mesh((0.0, 0.0, 100_000.0, 50_000.0), 60, 30)
    x, y = mesh.nodes.T
    z = 3000.0 - 0.02 * x + 300.0 * np.sin(y / 7e3) + rng.normal(0.0, 30.0, mesh.n_nodes)
    rec = downslope(mesh, z)
    order = np.argsort(-z, kind="stable")
    levels = drainage_levels(rec)
    assert levels.n_levels > 20
    assert sorted(levels.nodes.tolist()) == list(range(mesh.n_nodes))
    where = np.empty(mesh.n_nodes, dtype=int)
    for k in range(levels.n_levels):
        where[levels.level(k)] = k
    assert np.all(where[rec[rec >= 0]] > where[rec >= 0])
    n = mesh.n_nodes
    recharge = rng.uniform(0.0, 5.0, n)
    eff = np.where(rng.random(n) < 0.5, rng.uniform(0.0, 0.6, n), 0.0)
    demand = rng.uniform(0.0, 3.0, n)
    cut = np.where(rng.random(n) < 0.1, -1, rec)
    for r, lv in ((rec, levels), (cut, levels), (cut, None)):
        want = routed_node_by_node(recharge, r, order, eff, demand)
        got = groundwater_extraction(recharge, r, eff, demand, levels=lv)
        for g, w in zip(got, want, strict=True):
            np.testing.assert_allclose(g, w, rtol=1e-12, atol=0.0)
    term, basin = closed_basins(rec, np.ones(n))
    walk = np.arange(n)
    for i in order[::-1]:
        if rec[i] >= 0:
            walk[i] = walk[rec[i]]
    np.testing.assert_array_equal(term, walk)
    assert basin.sum() == n
    with pytest.raises(ValueError, match="cycle"):
        drainage_levels(np.array([1, 0, -1]))


def test_closed_basins_and_salt_flats() -> None:
    """A chain 0 -> 1 -> 2 (a pit) and a lone node 3 on the domain edge: the basin of 2
    is the area of 0, 1, 2; nodes within the relief above an arid interior sink on land
    are salt flats, and nothing is where the sink is wet, small, at sea or on the edge."""
    rec = np.array([1, 2, -1, -1])
    term, basin = closed_basins(rec, np.array([1.0, 2.0, 4.0, 8.0]))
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
    past = live(capacity(w, pastoral_offtake=0.05, salt_basin=1e8)).potential[PASTORAL]
    floor = r <= 5_000.0 - 1e-6  # within 50 m of the sink at 0.01 m/m
    assert floor.any()
    assert np.all(past[floor] == 0.0)
    assert np.all(past[r > 6_000.0] > 0.0)
    wet = live(
        capacity(
            make_world(layers=[bowl], cropland_fraction=0.0, precipitation=300.0),
            pastoral_offtake=0.05,
            salt_basin=1e8,
        )
    ).potential[PASTORAL]
    assert np.all(wet > 0.0)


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
    lam = live(sim).potential
    plain = x >= 30_000.0
    assert lam[RAIN][plain].sum() == 0.0
    assert lam[QANAT][plain].sum() > 0.0
    # water balance: what is taken never exceeds the recharge
    mass = np.asarray(sim.world.mass)
    recharge = 0.1 * np.maximum(0.0, rain.values(0.0, MESH.nodes) - 100.0) * 1e-3 * mass
    gamma = sim.state["harvest"].value.groundwater_share
    taken = gamma * 0.8 * 0.5 * mass
    assert taken.sum() <= recharge.sum() * (1 + 1e-12)
    np.testing.assert_allclose(lam[QANAT], Y * PSI * gamma * 0.5 * mass, rtol=1e-12)
    drought = live(capacity(world(0.7), extraction_efficiency=0.3)).potential[QANAT]
    # recharge falls from 0.1 * 500 to 0.1 * 320 mm (plain: none either way)
    assert drought.sum() == pytest.approx(lam[QANAT].sum() * 320 / 500, rel=0.05)


def test_streams_irrigate_the_valley_floor_from_the_mountain_snowmelt() -> None:
    """A snowy mountain (west, 600 mm at 2 degC) above a dry plain (300 mm, 18 degC):
    snowmelt runoff (``c_snow = 0.4``) reaches the plain's weirs and irrigates part of its
    cropland; the water diverted never exceeds the runoff; a drought lowers it; summer-rain
    land (1000 mm) grows rice, not stream-irrigated cereals."""
    x = MESH.nodes[:, 0]
    elev = FunctionLayer("elevation", lambda t, p: 2000.0 - 0.019 * p[:, 0])

    def mountain(p: Any) -> Any:
        return p[:, 0] < 30_000.0

    def world(scale: float = 1.0, plain_rain: float = 300.0, **kw: Any) -> Any:
        rain = FunctionLayer(
            "precipitation", lambda t, p: scale * np.where(mountain(p), 600.0, plain_rain)
        )
        temp = FunctionLayer("temperature", lambda t, p: np.where(mountain(p), 2.0, 18.0))
        return make_world(layers=[elev, rain, temp], **kw)

    sim = capacity(world(), stream_efficiency=0.3)
    lv = live(sim)
    plain = x >= 30_000.0
    assert lv.potential[STREAM][plain].sum() > 0.0
    chi = sim.state["harvest"].value.stream_share
    mass = np.asarray(sim.world.mass)
    np.testing.assert_allclose(
        lv.potential[STREAM], Y * PSI * np.where(plain, 1.0, 0.25) * chi * 0.5 * mass, rtol=1e-12
    )
    p = np.where(x < 30_000.0, 600.0, 300.0)
    c = np.where(x < 30_000.0, 0.4, 0.1)
    runoff = c * (p - 100.0) * 1e-3 * mass
    assert (chi * 0.8 * 0.5 * mass).sum() <= runoff.sum() * (1 + 1e-12)
    # the rain-fed and stream-irrigated cropland never overlap
    f_t = np.where(x < 30_000.0, 0.25, 1.0)  # 2 degC on the trapezoid (0, 8, ...)
    f_w = np.clip((p - 150) / 400, 0, 1)
    np.testing.assert_allclose(
        lv.potential[RAIN], Y * f_t * f_w * (1 - chi) * 0.5 * mass, rtol=1e-12
    )
    drought = live(capacity(world(0.7), stream_efficiency=0.3)).potential[STREAM]
    assert drought.sum() < 0.8 * lv.potential[STREAM].sum()
    # a large river across the plain (x = 60 km) takes the snowmelt that reaches it:
    # the cropland beyond gets only the plain's own runoff
    ys = np.arange(50_000.0, -1.0, -2_500.0)
    ends = {feature_id("node", f"n{q}"): (60_000.0, y) for q, y in enumerate(ys)}
    river = RiverLayer(ends, tol=1.0, widths={})
    for q in range(len(ys) - 1):
        river = river.add_edge(
            feature_id("river", f"r{q}"),
            feature_id("node", f"n{q}"),
            feature_id("node", f"n{q + 1}"),
            width=200.0,
        )
    crossed = live(capacity(world(features={"rivers": river}), stream_efficiency=0.3)).potential[
        STREAM
    ]
    beyond = x > 62_000.0
    assert crossed[beyond].sum() < 0.7 * lv.potential[STREAM][beyond].sum()
    np.testing.assert_allclose(crossed[x < 55_000.0], lv.potential[STREAM][x < 55_000.0])
    wet = live(capacity(world(plain_rain=1000.0), stream_efficiency=0.3)).potential[STREAM]
    assert wet[plain].sum() == 0.0


def test_transhumance_pairs_summer_and_winter_pastures() -> None:
    """``transhumance``: a range with summer forage for 100 and winter pastures for 300
    (``ω = 0.5``): herds of ``2 min(100, 150) = 200``, half counted on each pasture, and
    the winter herders displace 100 residents; a node out of reach takes no part."""
    alpine = np.array([60.0, 40.0, 0.0, 0.0, 0.0])
    lowland = np.array([0.0, 0.0, 200.0, 100.0, 50.0])
    ranges = np.array([0, 0, 0, 0, -1])
    herders, displaced = transhumance(alpine, lowland, ranges, 0.5)
    np.testing.assert_allclose(herders, [60.0, 40.0, 200 / 3, 100 / 3, 0.0])
    np.testing.assert_allclose(displaced, [0.0, 0.0, 200 / 3, 100 / 3, 0.0])
    assert herders.sum() == pytest.approx(200.0)
    # little winter pasture: it limits the herds
    h2, d2 = transhumance(alpine, lowland / 10, ranges, 0.5)
    assert h2.sum() == pytest.approx(2 * 0.5 * 30.0)
    assert d2.sum() == pytest.approx(15.0)


def test_transhumance_through_the_system() -> None:
    """Snow-bound mountain pasture (west, 2 degC) and a warm steppe (east): the herds
    summer in the mountains and winter on the steppe within reach; the mountain adds
    ``min(S, ω W)`` herders in all; out of reach, the mountain carries none."""
    x = MESH.nodes[:, 0]
    temp = FunctionLayer("temperature", lambda t, p: np.where(p[:, 0] < 30_000.0, 2.0, 18.0))
    w = make_world(layers=[temp], cropland_fraction=0.0, precipitation=300.0)
    lv = live(capacity(w, pastoral_offtake=0.05))
    mountain = x < 30_000.0
    assert np.all(lv.reference[PASTORAL][mountain] == 0.0)
    assert np.all(lv.reference[TRANSHUMANT][mountain] > 0.0)
    assert lv.reference[TRANSHUMANT][~mountain].sum() > 0.0
    flat = live(
        capacity(make_world(cropland_fraction=0.0, precipitation=300.0), pastoral_offtake=0.05)
    )
    npp_m = min(3.0 * (1 - math.exp(-0.000664 * 300.0)), 3.0 / (1 + math.exp(1.315 - 0.119 * 2.0)))
    mass = np.asarray(w.mass)
    s_alp = (mass * npp_m * 0.05 / 1e4)[mountain].sum()
    w_low = flat.reference[PASTORAL][~mountain].sum()
    gain = min(s_alp, 0.5 * w_low)
    total = lv.reference[[PASTORAL, TRANSHUMANT]].sum()
    assert total == pytest.approx(w_low + gain, rel=1e-9)
    assert lv.reference[TRANSHUMANT].sum() == pytest.approx(2 * gain, rel=1e-9)
    near = live(capacity(w, pastoral_offtake=0.05, transhumance_range=1.0))
    # with no reach only the mountain nodes themselves (no winter forage) form ranges
    assert near.reference[TRANSHUMANT].sum() == 0.0


def test_pastoral_potential() -> None:
    """The reference labour of herding is the persons the usable forage carries
    (``H° = area NPP g a φ_past / F_person``) and ``Λ = q_P H°``."""
    w = make_world(cropland_fraction=0.0, precipitation=175.0, land_fraction=0.5)
    mass = np.asarray(w.mass)
    ref = live(capacity(w, pastoral_offtake=0.05)).reference[PASTORAL]
    npp = 3.0 * (1 - math.exp(-0.000664 * 175.0))  # kg/m2/yr, rain-limited at 18 degC
    arid = (175.0 - 50.0) / (200.0 - 50.0)  # usable share of the forage at 175 mm
    expected = 0.5 * mass * npp * arid * 0.05 / 10_000.0
    np.testing.assert_allclose(ref, expected, rtol=1e-12)
    pot = live(capacity(w, pastoral_offtake=0.05)).potential[PASTORAL]
    np.testing.assert_allclose(pot, 400.0 * expected, rtol=1e-12)
    density = expected.sum() / mass.sum() * 1e6 / 0.5
    assert 0.5 < density < 3.0  # persons per km2 of land: a nomad density
    dry = live(
        capacity(make_world(cropland_fraction=0.0, precipitation=50.0), pastoral_offtake=0.05)
    )
    assert np.all(dry.reference[PASTORAL] == 0.0)  # hyper-arid
    npp_f = 3.0 * (1 - math.exp(-0.664))
    forest = live(
        capacity(make_world(cropland_fraction=0.0, precipitation=1000.0), pastoral_offtake=0.05)
    )
    np.testing.assert_allclose(
        forest.reference[PASTORAL], mass * npp_f * 0.3 * 0.05 / 1e4, rtol=1e-12
    )
    # snow-bound pastures (3 degC) with no winter pasture in reach carry no herds
    cold = live(
        capacity(
            make_world(cropland_fraction=0.0, precipitation=1000.0, temperature=3.0),
            pastoral_offtake=0.05,
        )
    )
    assert np.all(cold.reference[[PASTORAL, TRANSHUMANT]] == 0.0)
    # the pasture is the land not under crops, L - C; cropland beyond the land is capped
    for crop, pasture in ((0.3, 0.2), (0.8, 0.0)):
        mixed = make_world(cropland_fraction=crop, precipitation=175.0, land_fraction=0.5)
        r = live(capacity(mixed, pastoral_offtake=0.05)).reference[PASTORAL]
        np.testing.assert_allclose(r, pasture * mass * npp * arid * 0.05 / 1e4, rtol=1e-12)
    capped = live(
        capacity(make_world(cropland_fraction=0.8, precipitation=400.0, land_fraction=0.5))
    )
    half = live(capacity(make_world(cropland_fraction=0.5, precipitation=400.0, land_fraction=0.5)))
    np.testing.assert_allclose(capped.potential, half.potential)


def test_herders_live_better_than_farmers_on_poor_land() -> None:
    """Steppe with some cropland: herding has a high land elasticity and output per
    person, so labour goes to it until the marginal products match, and herders' output
    per head exceeds the farmers'."""
    w = make_world(precipitation=300.0, cropland_fraction=0.1)
    lv = live(capacity(w, density=3e-6, pastoral_offtake=0.05))
    assert np.all(lv.labour[PASTORAL] > 0)
    assert np.all(lv.labour[RAIN] > 0)
    per_head = lv.output / np.where(lv.labour > 0, lv.labour, 1.0)
    assert np.all(per_head[PASTORAL] > per_head[RAIN])
    mp = (1 - lv.alpha)[:, None] * per_head
    np.testing.assert_allclose(mp[RAIN], mp[PASTORAL], rtol=1e-6)


def test_fish_are_landed_within_range() -> None:
    """Sea west of x = 50 km (20 m deep), land east: water within 15 km of a landing
    yields fish there, nothing beyond."""
    land = FunctionLayer("land_fraction", lambda t, p: (p[:, 0] >= 50_000.0).astype(float))
    depth = FunctionLayer("water_depth", lambda t, p: np.where(p[:, 0] < 50_000.0, 20.0, 0.0))
    w = make_world(layers=[land, depth], cropland_fraction=0.0)
    fish = live(capacity(w, fish_yield=0.001)).potential[FISH]
    x = MESH.nodes[:, 0]
    mass = np.asarray(w.mass)
    water = (x < 50_000.0) & (x >= 50_000.0 - 15_000.0 - 1e-6)
    expected = 0.3 * 0.001 * mass[water].sum()  # kg grain-eq
    assert fish.sum() == pytest.approx(expected, rel=1e-12)
    assert np.all(fish[x < 50_000.0] == 0.0)  # landed on land nodes only
    assert fish[x == 50_000.0].sum() == pytest.approx(expected, rel=1e-12)
    deep = FunctionLayer("water_depth", lambda t, p: np.where(p[:, 0] < 50_000.0, 200.0, 0.0))
    sim2 = capacity(make_world(layers=[land, deep], cropland_fraction=0.0), fish_yield=0.001)
    assert live(sim2).potential[FISH].sum() == pytest.approx(0.2 * expected)


class _Identity:
    def forward(self, xy):  # type: ignore[no-untyped-def]
        return np.asarray(xy, dtype=np.float64).reshape(-1, 2)


def cities(*specs: tuple[str, tuple[float, float], float]):  # type: ignore[no-untyped-def]
    located = [
        CityPosition(CitySpec(k, k, None, population=p, lonlat=xy), xy, "test")
        for k, xy, p in specs
    ]
    return city_layer(located, _Identity())  # type: ignore[arg-type]


def test_cities_are_fed_from_the_rent_of_their_hinterland() -> None:
    """A town of 1000 (its extent covers parts of a few nodes of 2500 people): its people
    live at those nodes, a fifth of them farm; the rent feeds the non-farm people where
    it is raised, then the town from the land around it, more from near than far;
    exports equal imports; the town takes no one from farther away."""
    density = 1e-4  # 2500 persons per 5 km cell: the land barely feeds them
    town = cities(("town", (50_000.0, 25_000.0), 1000.0))
    sim = capacity(
        make_world(features={"cities": town}),
        density,
        supply_scale=50_000.0,
        relief_threshold=0.0,  # granaries shut: food is what was grown and sent
    )
    lv = live(sim)
    pop = uniform_population(sim.world, density)
    dwellers = lv.urban / 0.8
    assert dwellers.sum() == pytest.approx(1000.0)
    assert np.count_nonzero(dwellers) <= 6  # the nodes of its extent only
    np.testing.assert_allclose(lv.farm, 0.2 * dwellers + 0.9 * (pop - dwellers), rtol=1e-9)
    assert lv.exports.sum() == pytest.approx(lv.imports.sum())  # moved, not made
    assert lv.imports.sum() > 0
    assert np.all(lv.imports[dwellers == 0] == 0.0)
    node = int(np.argmin(np.hypot(*(MESH.nodes - (50_000.0, 25_000.0)).T)))
    d = np.hypot(*(MESH.nodes - MESH.nodes[node]).T)
    rent = 0.4 * lv.output.sum(axis=0)
    share = np.where(rent > 0, lv.exports / np.where(rent > 0, rent, 1.0), 0.0)
    assert share[(d > 0) & (d < 6_000)].mean() > share[d > 40_000].mean()
    nonfarm = lv.urban + lv.nonfarm
    local = np.minimum(rent, NEED * nonfarm)
    food = sim.state["food"].value
    np.testing.assert_allclose(food, 0.6 * lv.output.sum(axis=0) + local + lv.imports, rtol=1e-9)
    rows = sim.recorder.rows("provisioning")
    assert rows[0]["imports"] == pytest.approx(lv.imports.sum())
    assert rows[0]["dwellers"] == pytest.approx(1000.0)
    # a town larger than the people at its extent: they all live in it, and no more
    big = cities(("town", (50_000.0, 25_000.0), 20_000.0))
    lb = live(capacity(make_world(features={"cities": big}), density))
    dw = lb.urban / 0.8
    assert dw.sum() < 20_000.0
    assert np.all(dw <= pop * (1 + 1e-12))
    assert dw[node] == pytest.approx(pop[node])


def test_seed_fodder_and_losses_come_off_the_gross_harvest() -> None:
    """Rain-fed cereals with seed 1:5, fodder 10% and losses 10%: the net potential is
    ``0.6`` of the gross; labour is allocated on the net; in a bad year the seed and
    fodder of an average year are still taken, so the net falls more than the harvest."""
    w = make_world()
    deduct: dict[str, Any] = {
        "seed_ratio": (5.0,) + (math.inf,) * 8,
        "fodder_share": (0.1,) + (0.0,) * 8,
        "post_harvest_loss": (0.1,) + (0.0,) * 8,
    }
    gross = live(capacity(w))
    net = live(capacity(w, **deduct))
    np.testing.assert_allclose(net.potential[RAIN], 0.6 * gross.potential[RAIN], rtol=1e-12)
    (row,) = capacity(w, **deduct).recorder.rows("production")
    y_gross = net.output[RAIN] / 0.6
    assert row["production"] == pytest.approx(y_gross.sum())
    assert row["seed"] == pytest.approx(0.2 * y_gross.sum())
    assert row["fodder"] == pytest.approx(0.1 * y_gross.sum())
    assert row["losses"] == pytest.approx(0.1 * y_gross.sum())
    assert row["net_production"] == pytest.approx(net.output.sum())
    with pytest.raises(ValueError, match="whole harvest"):
        capacity(w, seed_ratio=(2.0,) * 9, fodder_share=(0.5,) * 9)


def test_the_food_balance_closes() -> None:
    """Every kg harvested is sown, fed to the oxen, lost, eaten, stored, spoiled, fed to
    the soldiers or exported: every year ``production = seed + fodder + losses + food +
    Δstock + spoiled + exports - imports + to the state`` and the polity splits its grain
    into the soldiers' and the exported, in a world with a town and harvests bad enough
    to open the granaries (default seed, fodder and losses)."""
    town = cities(("town", (50_000.0, 25_000.0), 2_000.0))
    realm = feature_id("polity", "realm")
    polities = PartitionLayer.from_mesh(MESH, realm, tol=1.0).with_properties(
        realm, {"tax_rate": 1.0, "mobilization": 0.002, "soldier_cost": 1500.0}
    )
    w = make_world(features={"cities": town, "polities": polities}, precipitation=300.0)
    params = ProductionParams(harvest_sd=0.6, harvest_cell=20_000.0, granary_size=1.0)
    sim = run(
        w,
        [ProductionSystem(params), PolitySystem()],
        {"population": uniform_population(w, 3e-6)},
        years=40.0,
    )
    rows = sim.recorder.rows("production")
    states = {r["t"]: r for r in sim.recorder.rows("polity")}
    stock = 0.0
    drawn = 0.0
    for r in rows:
        delta = r["granary_stock"] - stock
        stock = r["granary_stock"]
        drawn += r["granary_drawn"]
        used = r["seed"] + r["fodder"] + r["losses"] + r["food"] + delta + r["granary_spoiled"]
        used += r["exports"] - r["imports"] + r["to_state"]
        assert used == pytest.approx(r["production"], rel=1e-9)
        assert r["exports"] == pytest.approx(r["imports"], rel=1e-9)
        st = states[r["t"]]
        assert st["surplus"] == pytest.approx(r["to_state"], rel=1e-9)
        assert st["military_grain"] + st["grain_exported"] == pytest.approx(r["to_state"])
    assert drawn > 0  # the granaries relieved some famine
    assert any(states[t]["soldiers"] > 0 for t in states)


def test_a_dearer_route_starves_the_city() -> None:
    town = cities(("town", (50_000.0, 25_000.0), 20_000.0))
    cheap = capacity(make_world(features={"cities": town}), 1e-4, supply_scale=10_000.0)
    dear = capacity(
        make_world(
            features={"cities": town}, layers=[FunctionLayer("movement_cost", lambda t, p: 10.0)]
        ),
        1e-4,
        supply_scale=10_000.0,
    )
    a = live(cheap).imports.sum()
    b = live(dear).imports.sum()
    assert b < 0.7 * a
    assert cheap.state["food_ratio"].value.min() > dear.state["food_ratio"].value.min()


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
