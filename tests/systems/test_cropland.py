"""Cropland from farm labour (P7, ``docs/p7-crop.md``): off by default, the cropland the
labour works, its bound, the seed, the crop knowledge, the ice, the lags, determinism
and resuming."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from systems_support import make_world, uniform_population

from eranshahr.data.domestication import DomesticationCentre
from eranshahr.engine import Simulation, System
from eranshahr.layers import ConstantLayer
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.systems import (
    CropKnowledge,
    CropKnowledgeParams,
    DemographySystem,
    LocalExchange,
    LocalExchangeParams,
    ProductionParams,
    ProductionSystem,
)
from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS, POPULATION
from eranshahr.systems.cropland import (
    CROPLAND,
    CroplandParams,
    arable_fraction,
    area_per_person,
    crop_keys,
    cropland_step,
    seed_mask,
    worked_area,
)
from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS, WorldLandParams

H = 100_000.0
NAMES = [lv.name for lv in WORLD_LIVELIHOODS]
RAIN = NAMES.index("rain")
CROPS = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
FIXED = tuple(0.5 if n in ("rain", "stream") else 0.0 for n in NAMES)
"""Fixed labour shares: rain-fed and stream-watered winter cereals (small streams water
a small cropland whole, so the rain-fed fields get land only once the water runs short)."""
PER_PERSON = area_per_person(
    np.array([np.nan if lv.labour_days is None else lv.labour_days for lv in WORLD_LIVELIHOODS]),
    100.0,
)


def strip(nx: int = 6, ny: int = 2) -> Any:
    return rectangle_mesh((0.0, 0.0, nx * H, ny * H), nx, ny)


def world(mesh: Any = None, *layers: Any, **values: float) -> Any:
    mesh = mesh if mesh is not None else strip()
    kw: dict[str, Any] = {"cropland_fraction": 0.0, **values}
    return make_world(mesh, layers=[ConstantLayer("elevation", 200.0), *layers], **kw)


def field(mesh: Any, name: str, v: np.ndarray) -> Any:
    return MeshFieldLayer(name, mesh, [0.0], np.asarray(v, dtype=np.float64)[None, :])


def production(**kw: Any) -> ProductionSystem:
    opts: dict[str, Any] = {
        "livelihoods": WORLD_LIVELIHOODS,
        "world": WorldLandParams(),
        "cropland": CroplandParams(),
    }
    opts.update(kw)
    return ProductionSystem(ProductionParams(**opts))


def simulate(
    w: Any, systems: list[System], density: float, years: float, seed: int = 0
) -> Simulation:
    return Simulation(w, systems, t0=0.0, t1=years, seed=seed,
                      initial={POPULATION: uniform_population(w, density)})  # fmt: skip


def centre(x1: float, year: float = 0.0, key: str = "winter_cereals") -> DomesticationCentre:
    bp = 1950.0 - year
    return DomesticationCentre(
        key, "test", ((-1.0, -1e9), (x1, -1e9), (x1, 1e9), (-1.0, 1e9)), "test", bp,
        (bp, bp), None, ("test",), "要確認",
    )  # fmt: skip


# -- the helpers -------------------------------------------------------------------------


def test_area_per_person_is_the_g4_reference_area() -> None:
    """``ā = 10⁴ D / ℓ``: 2.5 ha for rain-fed winter cereals (40 days/ha), 0.5 ha for
    paddies (200), nothing for the herds, hunters and fishers."""
    assert PER_PERSON[RAIN] == pytest.approx(25_000.0)
    assert PER_PERSON[NAMES.index("paddy")] == pytest.approx(5_000.0)
    assert PER_PERSON[NAMES.index("millet")] == pytest.approx(1e6 / 60.0)
    for name in ("pastoral", "transhumant", "hunter", "fish"):
        assert PER_PERSON[NAMES.index(name)] == 0.0
    shares = np.zeros((2, len(NAMES)))
    shares[0, RAIN] = 0.5
    shares[0, NAMES.index("hunter")] = 0.5
    shares[1, NAMES.index("paddy")] = 1.0
    got = worked_area(shares, np.array([100.0, 10.0]), PER_PERSON)
    assert got == pytest.approx([50 * 25_000.0, 10 * 5_000.0])


def test_arable_and_lags_and_seed_mask() -> None:
    a = arable_fraction(np.array([1.0, 0.5, 1.0, 1.2]), np.array([0.0, 0.0, 1.0, 0.5]),
                        np.array([0.4, 1.0, 1.0, np.nan]))  # fmt: skip
    assert a == pytest.approx([0.4, 0.5, 0.0, 0.5])
    prev, target = np.array([0.0, 0.2]), np.array([0.1, 0.0])
    assert cropland_step(prev, target, 0.0, 0.0) == pytest.approx(target)
    assert cropland_step(None, target, 10.0, 5.0) == pytest.approx(target)
    got = cropland_step(prev, target, 10.0, 5.0)
    assert got[0] == pytest.approx(0.1 * (1 - np.exp(-0.1)))
    assert got[1] == pytest.approx(0.2 * np.exp(-0.2))
    keys = crop_keys(WORLD_LIVELIHOODS)
    assert "winter_cereals" in keys
    assert "livestock" not in keys
    assert "horse" not in keys
    assert seed_mask(None, keys, 3).all()


# -- off by default ----------------------------------------------------------------------


def test_off_by_default() -> None:
    assert ProductionParams().cropland is None
    assert CROPLAND not in ProductionSystem().outputs
    assert CROPLAND not in ProductionSystem(ProductionParams(livelihoods=WORLD_LIVELIHOODS)).outputs
    assert CROPLAND in production().outputs


def test_the_layer_is_not_read() -> None:
    """With the cropland on, the ``cropland_fraction`` layer makes no difference."""
    out = []
    for c in (0.0, 0.3):
        w = world(cropland_fraction=c)
        sim = simulate(w, [production(), DemographySystem()], 0.5e-6, 30.0).run()
        out.append(np.asarray(sim.state[CROPLAND].value).copy())
    assert np.array_equal(out[0], out[1])


# -- the mechanism -----------------------------------------------------------------------


def _step_check(sim: Any, w: Any, until: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run to ``until - 1``, then one year; return the expected worked cropland (from the
    start-of-year people and shares), the state's and the arable share."""
    sim.run(until=until - 1.0)
    pop = np.asarray(sim.state[POPULATION].value, dtype=np.float64).copy()
    shares = np.asarray(sim.state[LABOUR_SHARES].value, dtype=np.float64).copy()
    sim.run(until=until)
    mass = np.asarray(w.mass)
    farm = 0.9 * pop  # rural_nonfarm 0.1, no cities
    want = worked_area(shares, farm, PER_PERSON) / mass
    land = np.asarray(w.layers["land_fraction"].values(0.0, w.mesh.nodes), dtype=np.float64)
    arable = arable_fraction(land * np.ones(len(mass)))
    return np.minimum(want, arable), np.asarray(sim.state[CROPLAND].value), arable


def test_cropland_is_the_area_the_labour_works() -> None:
    w = world()
    sim = simulate(w, [production(), DemographySystem()], 0.5e-6, 60.0)
    want, got, arable = _step_check(sim, w, 60.0)
    assert got == pytest.approx(want, rel=1e-12, abs=1e-18)
    assert got.max() > 0.0
    assert (got <= arable).all()
    # the crops share the cropland the potential read: their areas (H° ā) add up to it
    live = sim.state[LIVELIHOODS].value
    area = (np.asarray(live.reference)[CROPS] * PER_PERSON[CROPS, None]).sum(axis=0)
    rows = sim.recorder.rows("production")
    assert area.sum() <= rows[-1]["cropland_potential"] * (1 + 1e-9)
    assert rows[-1]["cropland"] == pytest.approx(float((got * np.asarray(w.mass)).sum()))


def test_food_balance_and_people_with_the_cropland() -> None:
    w = world(mesh=strip(5, 3))
    systems: list[System] = [
        production(),
        DemographySystem(),
        LocalExchange(LocalExchangeParams(mobility=1e7)),
    ]
    sim = simulate(w, systems, 0.5e-6, 40.0).run()
    stock = 0.0
    for r in sim.recorder.rows("production"):
        delta = r["granary_stock"] - stock
        stock = r["granary_stock"]
        used = r["seed"] + r["fodder"] + r["losses"] + r["food"] + delta + r["granary_spoiled"]
        used += r["exports"] - r["imports"] + r["to_state"]
        assert used == pytest.approx(r["production"], rel=1e-9)
    for r in sim.recorder.rows("local_exchange"):
        assert abs(r.get("mass_error", 0.0)) < 1e-6


def test_bound_and_intensification() -> None:
    """Many farmers: the cropland is the arable land and the labour exceeds the reference
    (diminishing returns, G4's Cobb-Douglas)."""
    w = world(land_fraction=0.5)
    sim = simulate(w, [production(labour_shares=FIXED)], 200e-6, 3.0).run()
    got = np.asarray(sim.state[CROPLAND].value)
    assert got == pytest.approx(np.full(len(got), 0.5))
    live = sim.state[LIVELIHOODS].value
    lab, ref = np.asarray(live.labour)[CROPS].sum(0), np.asarray(live.reference)[CROPS].sum(0)
    assert (lab > 2.0 * ref).all()


def test_slope_layer_bounds_the_arable_land() -> None:
    mesh = strip()
    gentle = np.linspace(0.1, 0.6, mesh.n_nodes)
    w = world(mesh, field(mesh, "slope_fraction_below[0.15]", gentle))
    cp = CroplandParams(slope_layer="slope_fraction_below[0.15]")
    sim = simulate(w, [production(labour_shares=FIXED, cropland=cp)], 200e-6, 3.0).run()
    assert np.asarray(sim.state[CROPLAND].value) == pytest.approx(gentle)


def test_ice_bounds_the_cropland_and_is_not_applied_twice() -> None:
    mesh = strip(4, 1)
    ice = np.zeros(mesh.n_nodes)
    x = np.asarray(mesh.nodes)[:, 0]
    ice[x < 0.5 * H] = 1.0
    ice[(x > 0.5 * H) & (x < 1.5 * H)] = 0.5
    w = world(mesh, field(mesh, "ice_fraction", ice))
    sim = simulate(w, [production(labour_shares=FIXED, ice_layer="ice_fraction")], 200e-6, 3.0)
    sim.run()
    got = np.asarray(sim.state[CROPLAND].value)
    assert got == pytest.approx(1.0 - ice)
    live = sim.state[LIVELIHOODS].value
    lam, ref = np.asarray(live.potential)[CROPS], np.asarray(live.reference)[CROPS]
    assert lam[:, ice == 1.0].max() == 0.0
    assert ref[:, ice == 1.0].max() == 0.0
    # not cut again by 1 - ice: the same crops as without the ice rule on the same arable
    # land (the arable share given by a slope layer instead)
    w2 = world(mesh, field(mesh, "ice_fraction", ice), field(mesh, "gentle", 1.0 - ice))
    cp = CroplandParams(slope_layer="gentle")
    other = simulate(w2, [production(labour_shares=FIXED, cropland=cp)], 200e-6, 3.0).run()
    live2 = other.state[LIVELIHOODS].value
    assert np.asarray(other.state[CROPLAND].value) == pytest.approx(got)
    assert np.asarray(live2.potential)[CROPS] == pytest.approx(lam)
    assert np.asarray(live2.reference)[CROPS] == pytest.approx(ref)


def test_lags_slow_the_cropland() -> None:
    w = world()
    at_once = simulate(w, [production(), DemographySystem()], 0.5e-6, 120.0).run()
    cp = CroplandParams(clearing_years=30.0, abandon_years=30.0)
    lagged = simulate(w, [production(cropland=cp), DemographySystem()], 0.5e-6, 120.0).run()
    a = np.asarray(at_once.state[CROPLAND].value).sum()
    b = np.asarray(lagged.state[CROPLAND].value).sum()
    assert 0.0 < b < a


# -- the crop knowledge (P7-4) -----------------------------------------------------------


def _knowledge_systems(c: DomesticationCentre, mobility: float = 0.0) -> list[System]:
    return [
        production(crop_knowledge=True, state_grain="elite"),
        DemographySystem(),
        LocalExchange(LocalExchangeParams(mobility=mobility, record_flows=True)),
        CropKnowledge(CropKnowledgeParams(centres=(c,), strict=True)),
    ]


def test_no_cropland_without_known_crops() -> None:
    w = world()
    sim = simulate(w, _knowledge_systems(centre(-5 * H, year=1e6)), 0.5e-6, 50.0).run()
    assert np.asarray(sim.state[CROPLAND].value).max() == 0.0
    for r in sim.recorder.rows("production"):
        assert r["cropland"] == 0.0
        assert r["cropland_potential"] == 0.0
    shares = np.asarray(sim.state[LABOUR_SHARES].value)
    assert shares[:, CROPS].max() == 0.0


def test_seed_and_cropland_only_where_known() -> None:
    mesh = strip(8, 2)
    w = world(mesh)
    sim = simulate(w, _knowledge_systems(centre(1.5 * H, year=0.0)), 0.5e-6, 80.0).run()
    x = np.asarray(mesh.nodes)[:, 0]
    known = sim.state["known_crops"].value
    k = known.known[:, known.index("winter_cereals")]
    got = np.asarray(sim.state[CROPLAND].value)
    assert (got[~k] == 0.0).all()
    assert got[x <= 1.5 * H].min() > 0.0
    for r in sim.recorder.rows("crop_knowledge_z4"):
        assert r["labour"] == 0.0
        assert r["early"] == 0


def test_deterministic() -> None:
    def make() -> Any:
        return simulate(world(strip(8, 2)), _knowledge_systems(centre(1.5 * H), 1e7), 0.5e-6,
                        150.0, seed=4).run()  # fmt: skip

    a, b = make(), make()
    assert np.array_equal(a.state[CROPLAND].value, b.state[CROPLAND].value)
    assert np.array_equal(a.state[POPULATION].value, b.state[POPULATION].value)


def test_checkpoint_resume_is_bit_identical(tmp_path: Any) -> None:
    cp = CroplandParams(clearing_years=20.0, abandon_years=50.0)

    def make() -> Simulation:
        systems = _knowledge_systems(centre(1.5 * H), 1e7)
        systems[0] = production(crop_knowledge=True, state_grain="elite", cropland=cp)
        return simulate(world(strip(8, 2)), systems, 0.5e-6, 120.0, seed=2)

    whole = make().run()
    first = make()
    first.run(until=60.0)
    path = first.save_checkpoint(tmp_path / "ck.pkl")
    resumed = make().load_checkpoint(path).run()
    assert np.array_equal(whole.state[CROPLAND].value, resumed.state[CROPLAND].value)
    assert np.array_equal(whole.state[POPULATION].value, resumed.state[POPULATION].value)


def test_water_shares_of_the_cropland_or_of_the_arable_land() -> None:
    """G4's rule (``water="cropland"``): small streams water a small cropland whole, so
    the rain-fed fields get no land; ``"arable"``: the cropland's watered share is the
    arable land's, so most of a small cropland is rain-fed."""
    with pytest.raises(ValueError, match="water"):
        CroplandParams(water="rivers")
    w = world()
    stream = NAMES.index("stream")
    got = {}
    for water in ("cropland", "arable"):
        cp = CroplandParams(water=water)
        sim = simulate(w, [production(labour_shares=FIXED, cropland=cp)], 0.5e-6, 3.0).run()
        live = sim.state[LIVELIHOODS].value
        area = np.asarray(live.reference) * PER_PERSON[:, None]
        crop = np.asarray(sim.state[CROPLAND].value) * np.asarray(w.mass)
        rainfed = area[[NAMES.index(n) for n in ("rain", "millet", "milpa", "andean")]].sum()
        got[water] = (rainfed / crop.sum(), area[stream].sum() / crop.sum())
    assert got["cropland"][0] == pytest.approx(0.0, abs=1e-12)
    assert got["cropland"][1] > 0.9
    assert got["arable"][0] > 0.9  # (no layers: every rain-fed crop is available)
    assert got["arable"][1] < 0.1
