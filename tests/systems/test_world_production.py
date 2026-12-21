"""Production on the global sphere (G4, ``docs/global.md`` §4): the global livelihood
table, crop availability, the elite's state grain, point-site cities, the harvest cells
on the sphere, and the river and coast layers of :mod:`eranshahr.data.world_water`."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import shapely
from systems_support import make_world, run, uniform_population

from eranshahr.data import world_water
from eranshahr.data.crop_ranges import CROPS_1CE, CROPS_1CE_BOXES, crop_layers, soften
from eranshahr.data.vector import VectorTable
from eranshahr.features.sites import SiteLayer
from eranshahr.layers import ConstantLayer
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.sphere import icosphere
from eranshahr.space.sphere import R_Q, lonlat_to_unit, unit_to_lonlat
from eranshahr.systems import ProductionParams, ProductionSystem
from eranshahr.systems.livelihoods_world import (
    WORLD_LIVELIHOODS,
    WorldLandParams,
    crop_layer,
)
from eranshahr.systems.production import sphere_cells

SPHERE = icosphere(3)
NAMES = [lv.name for lv in WORLD_LIVELIHOODS]


def world_sphere(**values: Any) -> Any:
    layers = [ConstantLayer("elevation", 200.0)]
    layers += [ConstantLayer(crop_layer(c), 1.0) for c in ("winter_cereals", "livestock")]
    layers += [ConstantLayer(k, v) for k, v in values.pop("layers", {}).items()]
    return make_world(SPHERE, layers=layers, **values)


def global_params(world: WorldLandParams | None = None, **kw: Any) -> ProductionParams:
    return ProductionParams(
        livelihoods=WORLD_LIVELIHOODS,
        world=world or WorldLandParams(),
        state_grain="elite",
        **kw,
    )


def test_sphere_cells_keep_their_size_and_wrap() -> None:
    pts = lonlat_to_unit(np.array([[179.9, 0.0], [-179.9, 0.0], [0.0, 0.0], [0.0, 89.9]]))
    ij = sphere_cells(pts, 1_000_000.0, R_Q)
    assert ij[0, 0] == ij[1, 0] == ij[2, 0]  # same band at the equator
    assert ij[0, 1] != ij[1, 1]  # ±180 are the two ends of the band
    ll = unit_to_lonlat(SPHERE.nodes)
    ij = sphere_cells(SPHERE.nodes, 1_000_000.0, R_Q)
    _, counts = np.unique(ij, axis=0, return_counts=True)
    # cells of about equal area: the counts of nodes per cell stay of one order
    assert counts.max() <= 12 * np.median(counts)
    assert np.all(ij[:, 0] == np.floor((ll[:, 1] + 90.0) / np.degrees(1e6 / R_Q)))


def test_sites_land_on_their_nearest_node() -> None:
    sites = SiteLayer.of(
        ["b", "a"], [[10.0, 20.0], [-150.0, -30.0]], [{"population": 5.0}, {"population": 7.0}]
    )
    assert [str(i) for i in sites.ids] == ["city:a", "city:b"]
    nodes = sites.nodes(SPHERE)
    want = [
        int(np.argmax(SPHERE.nodes @ lonlat_to_unit(np.array([p]))[0]))
        for p in ([-150.0, -30.0], [10.0, 20.0])
    ]
    assert nodes.tolist() == want
    shares = sites.node_shares(SPHERE)
    assert shares.shape == (2, SPHERE.n_nodes)
    assert shares.sum(axis=1).tolist() == [1.0, 1.0]
    assert sites.properties(sites.ids[0])["population"] == 7.0
    with pytest.raises(ValueError, match="distinct"):
        SiteLayer.of(["a", "a"], [[0, 0], [1, 1]], [{}, {}])


def test_elite_grain_is_moved_not_made() -> None:
    """The state's grain goes to the cities by accessibility, split by their dwellers, or
    stays where it was raised: no kg is made or lost."""
    sys_ = ProductionSystem(global_params())
    n = 6
    a = np.array([[1.0, 0.5, 0.2, 0.0, 0.0, 0.0], [0.0, 0.0, 0.3, 0.9, 1.0, 0.0]])
    sys_._access = lambda ctx, cities: a  # type: ignore[method-assign]
    ctx = SimpleNamespace(world=SimpleNamespace(features={"cities": SimpleNamespace(ids=(1, 2))}))
    dwellers = np.array([[100.0, 0, 0, 0, 0, 0], [0, 0, 0, 30.0, 10.0, 0]])
    grain = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    local, arrived, reach = sys_.elite_grain(ctx, grain, dwellers)  # type: ignore[arg-type]
    assert local.sum() + arrived.sum() == pytest.approx(grain.sum(), rel=1e-12)
    assert np.all((reach >= 0) & (reach <= 1))
    assert reach[5] == 0.0
    assert local[5] == 60.0  # out of every city's reach
    assert arrived[[1, 2, 5]].tolist() == [0.0, 0.0, 0.0]  # only city nodes receive
    assert arrived[3] == pytest.approx(3.0 * arrived[4])  # by the dwellers
    # no cities: all is eaten where it was raised
    none = SimpleNamespace(world=SimpleNamespace(features={}))
    local, arrived, reach = sys_.elite_grain(none, grain, np.zeros((0, n)))  # type: ignore[arg-type]
    assert local.tolist() == grain.tolist()
    assert not arrived.any()
    assert not reach.any()


def _balance(row: dict[str, float]) -> list[float]:
    return [
        row["production"] - row["seed"] - row["fodder"] - row["losses"] - row["net_production"],
        row["net_production"] - row["eaten_by_producers"] - row["eaten_nonfarm_local"]
        - row["exports"] - row["state_grain"],
        row["state_grain"] - row["granary_in"] - row["elite_local"] - row["elite_cities"],
        row["food"] - row["eaten_by_producers"] - row["eaten_nonfarm_local"] - row["imports"]
        - row["granary_drawn"] - row["elite_local"] - row["elite_cities"],
    ]  # fmt: skip


def test_global_production_on_the_sphere() -> None:
    """The global table runs on the sphere with point-site cities and the elite's grain:
    every livelihood has its row, the food balance closes every year, nothing is NaN;
    a crop that is not available has no potential; nobody lives where the ``inhabited``
    range says no one did."""
    ll = unit_to_lonlat(SPHERE.nodes)
    cities = SiteLayer.of(["x", "y"], [[30.0, 30.0], [100.0, 20.0]],
                          [{"population": 2e4}, {"population": 1e4}])  # fmt: skip
    w = world_sphere(features={"cities": cities}, layers={"crop_availability[maize]": 0.0})
    pop = uniform_population(w, 2e-6)
    sim = run(w, [ProductionSystem(global_params(harvest_sd=0.3))], {"population": pop}, years=3)
    lv = sim.state["livelihoods"].value
    assert lv.names == tuple(NAMES)
    assert np.all(np.isfinite(lv.potential))
    assert np.all(lv.potential >= 0)
    assert not lv.potential[NAMES.index("milpa")].any()  # no maize
    assert lv.potential[NAMES.index("hunter")].sum() > 0
    rows = sim.recorder.rows("production")
    assert len(rows) == 3
    for r in rows:
        assert max(abs(x) for x in _balance(r)) <= 1e-9 * r["production"]
        assert r["exports"] == pytest.approx(r["imports"], rel=1e-9)
        assert r["elite_cities"] > 0
    # the uninhabited range
    south = ConstantLayer("crop_availability[inhabited]", 0.0)
    w0 = make_world(SPHERE, layers=[ConstantLayer("elevation", 200.0), south])
    lv0 = run(w0, [ProductionSystem(global_params())], {"population": pop}).state
    assert not lv0["livelihoods"].value.potential.any()
    assert ll.shape == (SPHERE.n_nodes, 2)


def test_hunters_follow_productivity_and_avoid_the_ice() -> None:
    """The hunter density is log-linear in the NPP (``s`` decades from ``n0`` to ``n1``),
    at most ``ρ_max``, and 0 on the ice."""
    q = WorldLandParams()
    dens = {}
    for name, temp, prc in (("tundra", -8.0, 250.0), ("boreal", 0.0, 500.0),
                            ("temperate", 12.0, 900.0), ("ice", -25.0, 150.0)):  # fmt: skip
        w = world_sphere(temperature=temp, precipitation=prc, cropland_fraction=0.0)
        sim = run(
            w, [ProductionSystem(global_params())], {"population": uniform_population(w, 1e-8)}
        )
        ref = sim.state["livelihoods"].value.reference[NAMES.index("hunter")]
        dens[name] = float(ref.sum() / lumped_mass_vector(SPHERE).sum())
    assert dens["ice"] == 0.0
    rho_max = float(q.hunter_density)  # type: ignore[arg-type]
    assert dens["tundra"] < dens["boreal"] < dens["temperate"] <= rho_max
    assert dens["boreal"] < 0.1 * rho_max  # Binford: 0.005-0.05 per km²


def test_crop_ranges_of_1_ce() -> None:
    """Facts the ranges must keep: no maize nor potato in the Old World, no wheat nor rice
    in the New, no herds in Australia, the Congo basin in the fly's range (the climate rule
    takes the herds, :func:`test_tsetse_takes_the_herds`; the old boxes cut it out), no one
    in Antarctica nor New Zealand."""
    pts = {
        "Rome": (12.5, 41.9), "Luoyang": (112.4, 34.6), "Teotihuacan": (-98.8, 19.7),
        "Cuzco": (-72.0, -13.5), "Alice Springs": (133.9, -23.7), "Kisangani": (25.2, 0.5),
        "Antarctica": (0.0, -75.0), "Christchurch": (172.6, -43.5),
        "Sapporo": (141.4, 43.1), "San Antonio": (-98.5, 29.4), "Bogota": (-74.1, 4.7),
    }  # fmt: skip
    ll = np.array(list(pts.values()))

    def have(crop: str) -> dict[str, bool]:
        return dict(zip(pts, CROPS_1CE.present(crop, ll, 1.0).tolist(), strict=True))

    assert have("maize")["Teotihuacan"]
    assert not have("maize")["Rome"]
    assert have("potato")["Cuzco"]
    assert not have("potato")["Luoyang"]
    assert have("winter_cereals")["Rome"]
    assert not have("winter_cereals")["Teotihuacan"]
    assert have("rice")["Luoyang"]
    assert not have("rice")["Cuzco"]
    assert not have("rice")["Sapporo"]  # Epi-Jomon Hokkaido (checked 2026-12-17)
    assert not have("maize")["San Antonio"]  # Texas: foragers at 1 CE
    assert not have("camelids")["Bogota"]  # no herds north of about 2°S
    herds = have("livestock")
    assert herds["Rome"]
    assert herds["Cuzco"]
    assert not herds["Alice Springs"]
    assert have("tsetse")["Kisangani"]
    assert not have("tsetse")["Rome"]
    assert not dict(zip(pts, CROPS_1CE_BOXES.present("livestock", ll, 1.0), strict=True))[
        "Kisangani"
    ]
    home = have("inhabited")
    assert home["Rome"]
    assert home["Alice Springs"]
    assert not home["Antarctica"]
    assert not home["Christchurch"]
    layers = crop_layers(SPHERE, crops=("maize",))
    assert [la.name for la in layers] == ["crop_availability[maize]"]
    every = all(r.source for r in CROPS_1CE.ranges)
    assert every


def test_range_edges_are_soft() -> None:
    """A range's edge goes from 0 to 1 over ``SOFT_EDGE`` on the mesh, monotone in the
    distance from the line; the hard ranges stay 0/1."""
    ll = unit_to_lonlat(SPHERE.nodes)
    inside = ll[:, 1] > 0.0
    v = soften(SPHERE, inside, 2.0e6)
    assert v.min() == 0.0
    assert v.max() == 1.0
    mid = (v > 0.0) & (v < 1.0)
    assert mid.any()
    assert np.all(np.abs(ll[mid, 1]) < 25.0)
    assert np.all(v[ll[:, 1] > 30.0] == 1.0)
    assert np.all(v[ll[:, 1] < -30.0] == 0.0)
    assert np.array_equal(soften(SPHERE, inside, 0.0), inside.astype(float))
    (home,) = crop_layers(SPHERE, crops=("inhabited",))
    assert set(np.unique(home.snapshots[0].values)) <= {0.0, 1.0}


@pytest.mark.parametrize(
    ("temp", "prc", "fly"),
    [(25.0, 1600.0, True), (25.0, 300.0, False), (12.0, 1600.0, False)],
)
def test_tsetse_takes_the_herds(temp: float, prc: float, fly: bool) -> None:
    """The fly lives where it is warm and wet (Ford 1971; Rogers & Randolph 1993): inside
    its range it takes ``tsetse_drop`` of the herds there, not in dry or cool land, and
    nowhere without its layer or with ``range_rules`` off."""

    def forage(tsetse: float | None, **kw: Any) -> float:
        layers = {} if tsetse is None else {crop_layer("tsetse"): tsetse}
        w = world_sphere(temperature=temp, precipitation=prc, layers=layers)
        p = global_params(WorldLandParams(**kw))
        sim = run(w, [ProductionSystem(p)], {"population": uniform_population(w, 1e-8)})
        ref = sim.state["livelihoods"].value.reference[NAMES.index("pastoral")]
        return float(ref.sum())

    free = forage(None)
    assert forage(0.0) == free
    assert forage(1.0, range_rules=False) == free
    if fly:
        assert forage(1.0) == pytest.approx(0.1 * free)
    else:
        assert forage(1.0) == free


def test_andean_herds_keep_to_the_highlands() -> None:
    """In the camelids' range there are no herds in the lowlands (the world's 200 m)."""

    def forage(region: float | None) -> float:
        layers = {} if region is None else {crop_layer("camelids"): region}
        w = world_sphere(temperature=8.0, precipitation=500.0, layers=layers)
        sim = run(
            w, [ProductionSystem(global_params())], {"population": uniform_population(w, 1e-8)}
        )
        return float(sim.state["livelihoods"].value.reference[NAMES.index("pastoral")].sum())

    assert forage(None) > 0.0
    assert forage(0.0) == forage(None)
    assert forage(1.0) == 0.0


def test_river_and_coast_bands() -> None:
    """A river 1000 km long, wide enough, irrigates ``share * reach`` m² per metre of its
    length (capped at the node's land); its channel is ``w`` wide; a coast lands its
    belt at land nodes; a lake's belt is at most its area."""
    pts = np.array([[0.0, 0.0], [9.0, 0.0]])
    mid, length, src = world_water.line_segments([shapely.LineString(pts)])
    assert length.sum() * R_Q == pytest.approx(math.radians(9.0) * R_Q, rel=1e-9)
    assert (src == 0).all()
    assert np.allclose(np.linalg.norm(mid, axis=1), 1.0)
    area = world_water._lake_areas(np.array([shapely.box(0, 0, 1, 1)], dtype=object))
    assert area[0] * R_Q**2 == pytest.approx(1.2364e10, rel=0.01)  # 1° x 1° at the equator

    river = VectorTable([shapely.LineString(pts)], {"UPLAND_SKM": [5e4], "DIS_AV_CMS": [400.0]})
    coast = VectorTable([shapely.LineString([[25.0, -4.0], [25.0, 6.0]])], {})  # inside a tile
    lakes = VectorTable([shapely.box(40.0, 0.0, 40.1, 0.1)], {})
    tables = {"rivers": river, "coastline": coast, "lakes": lakes}
    products = {k: SimpleNamespace(key=k, licence=None) for k in tables}
    land = np.ones(SPHERE.n_nodes)
    q = world_water.WaterParams()
    orig = world_water.load_vector  # type: ignore[attr-defined]
    world_water.load_vector = lambda product: tables[product.key]  # type: ignore[attr-defined]
    try:
        irr, channel, shelf = world_water._compute(SPHERE, products, land, None, q)  # type: ignore[arg-type]
    finally:
        world_water.load_vector = orig  # type: ignore[attr-defined]
    mass = lumped_mass_vector(SPHERE)
    band = np.minimum(irr, 1.0) * mass
    total = q.share * q.reach * math.radians(9.0) * R_Q
    assert band.sum() == pytest.approx(total, rel=1e-6)  # no node capped at this size
    w = q.width_a * 400.0**q.width_b
    assert channel.sum() == pytest.approx(w * math.radians(9.0) * R_Q, rel=1e-6)
    lake_area = (
        world_water._lake_areas(np.array([shapely.box(40.0, 0.0, 40.1, 0.1)], dtype=object))[0]
        * R_Q**2
    )
    coast_belt = q.fish_range * math.radians(10.0) * R_Q
    assert shelf.sum() == pytest.approx(coast_belt + lake_area, rel=0.02)


def test_active_nodes() -> None:
    """P7 ``active_nodes``: with people on every node it changes nothing (bit for bit);
    with people on some nodes the empty nodes away from them keep their shares and food
    capacity, and the populated ones stay close to the full computation; cities refuse."""
    w = world_sphere()
    pop = uniform_population(w, 2e-6)
    keys = ("labour_shares", "food_capacity", "food", "carrying_capacity")

    def go(p: np.ndarray, active: bool) -> Any:
        return run(w, [ProductionSystem(global_params(active_nodes=active))],
                   {"population": p}, years=3).state  # fmt: skip

    full, act = go(pop, False), go(pop, True)
    for k in keys:
        assert np.array_equal(np.asarray(full[k].value), np.asarray(act[k].value)), k
    ll = unit_to_lonlat(SPHERE.nodes)
    part = np.where(ll[:, 0] < 0, pop, 0.0)
    full, act = go(part, False), go(part, True)
    a, b = np.asarray(act["food_capacity"].value), np.asarray(full["food_capacity"].value)
    lived = part > 0
    assert np.allclose(a[lived], b[lived], rtol=1e-6)
    assert np.array_equal(np.asarray(act["food"].value), np.asarray(full["food"].value)) or (
        np.allclose(np.asarray(act["food"].value), np.asarray(full["food"].value), rtol=1e-6)
    )
    cities = SiteLayer.of(["x"], [[30.0, 30.0]], [{"population": 2e4}])
    wc = world_sphere(features={"cities": cities})
    with pytest.raises(ValueError, match="cities"):
        run(wc, [ProductionSystem(global_params(active_nodes=True))], {"population": pop}, years=2)


def test_ice_cuts_crops_and_herds_not_foragers() -> None:
    """P7-3 ``ice_layer`` (owner's decision 2026-12-18): on ice every livelihood but the
    hunters and the fishers loses the ice-covered share of its land; the hunters and
    fishers keep theirs; off (``None``) or without the layer nothing changes, bit for
    bit; a change of the ice recomputes the land potential."""
    from eranshahr.mesh.fields import MeshFieldLayer
    from eranshahr.state.world import World

    ll = unit_to_lonlat(SPHERE.nodes)
    ice = np.where(ll[:, 0] < 0, 1.0, np.where(ll[:, 0] < 60, 0.5, 0.0))
    snaps = np.stack([ice, np.zeros_like(ice)])
    layer = MeshFieldLayer("ice_fraction", SPHERE, [0.0, 80.0], snaps)
    w0 = world_sphere(temperature=12.0, precipitation=900.0, cropland_fraction=0.2)
    w = World(SPHERE, w0.layers.with_layer(layer), {}, ())
    pop = uniform_population(w0, 2e-6)

    def lv(world: Any, **kw: Any) -> Any:
        sim = run(world, [ProductionSystem(global_params(**kw))], {"population": pop})
        return sim.state["livelihoods"].value

    base = lv(w0)
    off = lv(w)  # the layer is there but the rule is off
    assert np.array_equal(base.potential, off.potential)
    assert np.array_equal(base.reference, off.reference)
    no_layer = lv(w0, ice_layer="ice_fraction")  # no such layer: off
    assert np.array_equal(base.potential, no_layer.potential)
    on = lv(w, ice_layer="ice_fraction")
    exempt = {"hunter", "fish"}
    for k, name in enumerate(NAMES):
        if name in exempt:
            assert np.array_equal(on.potential[k], base.potential[k]), name
        else:
            assert np.allclose(on.potential[k], base.potential[k] * (1.0 - ice)), name
            assert np.allclose(on.reference[k], base.reference[k] * (1.0 - ice)), name
    assert base.potential[NAMES.index("rain")][ll[:, 0] < 0].sum() > 0
    assert not on.potential[NAMES.index("rain")][ll[:, 0] < 0].any()
    # the ice melts over 80 years: the potential is recomputed as it changes
    prod = ProductionSystem(global_params(ice_layer="ice_fraction"))
    run(w, [prod], {"population": pop}, years=5)
    # 0.0125 a year at the fully covered nodes: over land_change (0.02) every 2 years
    assert prod.land_computed == [0.0, 2.0, 4.0]


def test_yield_ramp() -> None:
    """``y_i(t)`` (``docs/p7-yield.md``): off (``None``) or a ramp at 1 changes nothing, bit
    for bit; a factor ``r`` of the winter cereals multiplies their yields where they are the
    only field crop (``rain``, ``canal``) and nothing else; ``ln r`` is linear between the
    points and constant outside; the land potential is recomputed when the factor changes."""
    from eranshahr.systems.livelihoods_world import YieldRamp, ramp_factor

    ramp = YieldRamp({"winter_cereals": ((-100.0, 0.25), (100.0, 1.0))})
    assert ramp_factor(None, "winter_cereals", 0.0) == 1.0
    assert ramp_factor(ramp, "rice", 0.0) == 1.0
    assert ramp_factor(ramp, "winter_cereals", -500.0) == pytest.approx(0.25)
    assert ramp_factor(ramp, "winter_cereals", 0.0) == pytest.approx(0.5)
    assert ramp_factor(ramp, "winter_cereals", 900.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="ascend"):
        YieldRamp({"rice": ((0.0, 0.5), (0.0, 1.0))})
    with pytest.raises(ValueError, match="positive"):
        YieldRamp({"rice": ((0.0, 0.0),)})

    alone = {crop_layer(c): 0.0 for c in ("rice", "millet", "roots", "maize", "potato")}
    w = world_sphere(temperature=12.0, precipitation=500.0, cropland_fraction=0.2,
                     irrigated_fraction=0.1, layers=alone)  # fmt: skip
    pop = uniform_population(w, 2e-6)

    def lv(world_params: WorldLandParams, t0: float = -100.0) -> Any:
        sim = run(w, [ProductionSystem(global_params(world_params))], {"population": pop}, t0=t0)
        return sim.state["livelihoods"].value

    base = lv(WorldLandParams())
    one = lv(WorldLandParams(yield_ramp=YieldRamp({"winter_cereals": ((0.0, 1.0),)})))
    assert np.array_equal(base.potential, one.potential)
    on = lv(WorldLandParams(yield_ramp=ramp))  # r = 0.25 at -100
    for k, name in enumerate(NAMES):  # no other field crop: the shares do not move
        if name in ("rain", "canal", "stream", "qanat"):
            assert np.allclose(on.potential[k], 0.25 * base.potential[k]), name
        else:
            assert np.array_equal(on.potential[k], base.potential[k]), name
    assert base.potential[NAMES.index("rain")].sum() > 0
    assert np.array_equal(on.reference, base.reference)  # the labour does not change
    # with a rival crop the share follows v^m: the ramped crop loses land as well
    rival = world_sphere(
        temperature=12.0,
        precipitation=500.0,
        cropland_fraction=0.2,
        layers={k: v for k, v in alone.items() if "millet" not in k},
    )
    sims = [run(rival, [ProductionSystem(global_params(q))], {"population": pop}, t0=-100.0)
            for q in (WorldLandParams(), WorldLandParams(yield_ramp=ramp))]  # fmt: skip
    b, r = (s.state["livelihoods"].value.potential for s in sims)
    i, j = NAMES.index("rain"), NAMES.index("millet")
    assert r[i].sum() < 0.25 * b[i].sum()
    assert r[j].sum() > b[j].sum()
    prod = ProductionSystem(global_params(WorldLandParams(yield_ramp=ramp)))
    run(w, [prod], {"population": pop}, years=3, t0=-1.0)
    assert prod.land_computed == [-1.0, 0.0, 1.0]
    flat = ProductionSystem(global_params(WorldLandParams(yield_ramp=ramp)))
    run(w, [flat], {"population": pop}, years=3, t0=200.0)
    assert flat.land_computed == [200.0]


def test_yield_ramp_dates() -> None:
    """The date groves' potential takes the ``date_palm`` factor (``docs/p7-yield.md``)."""
    from eranshahr.systems.livelihoods_world import YieldRamp

    w = world_sphere(temperature=26.0, precipitation=80.0, cropland_fraction=0.2,
                     irrigated_fraction=0.3)  # fmt: skip
    pop = uniform_population(w, 2e-6)
    ramp = YieldRamp({"date_palm": ((0.0, 0.5),)})
    b, r = (
        run(w, [ProductionSystem(global_params(q))], {"population": pop})
        .state["livelihoods"]
        .value.potential
        for q in (WorldLandParams(), WorldLandParams(yield_ramp=ramp))
    )
    k = NAMES.index("dates")
    assert b[k].sum() > 0
    assert np.allclose(r[k], 0.5 * b[k])
    others = [i for i in range(len(NAMES)) if i != k]
    assert np.array_equal(r[others], b[others])


def test_registered_yield_ramps() -> None:
    """``docs/p7-yield.md`` §3.2: the registered ramps start at each key's first completion,
    are 1 at 0 CE except maize (Turchin et al. 2021: 624 of 800 kg/ha) and give the maize
    curve's 15 and 116 kg/ha at 3000 and 2000 BCE."""
    from eranshahr.data.domestication import DOMESTICATION_CENTRES, first_year
    from eranshahr.data.yield_ramp import YIELD_RAMPS
    from eranshahr.systems.livelihoods_world import ramp_factor

    for name, ramp in YIELD_RAMPS.items():
        for key in ramp.points:
            want = 0.7794 if key == "maize" else 1.0
            assert ramp_factor(ramp, key, 0.0) == pytest.approx(want, abs=1e-4), (name, key)
            if key != "maize":
                assert ramp.points[key][0][0] == first_year(key, DOMESTICATION_CENTRES)
    main = YIELD_RAMPS["main"]
    assert set(main.points) == {"winter_cereals", "rice", "millet", "maize"}
    assert ramp_factor(main, "maize", -3000.0) * 800 == pytest.approx(15.2, abs=0.1)
    assert ramp_factor(main, "maize", -2000.0) * 800 == pytest.approx(115.6, abs=0.1)
    assert ramp_factor(main, "maize", -6750.0) == ramp_factor(main, "maize", -3000.0)
    assert ramp_factor(main, "rice", -4050.0) == pytest.approx(0.85)
