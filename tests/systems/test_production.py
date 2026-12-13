"""Production: yields, capacity, food and surplus against hand calculations."""

import numpy as np
import pytest
from systems_support import make_world, run, uniform_population

from eranshahr.systems import ProductionParams, ProductionSystem
from eranshahr.systems.production import trapezoid, water_factor

NO_NOISE = {"harvest_sd": 0.0, "pastoral_density": 0.0}


def test_suitability_factors() -> None:
    t = np.array([-5.0, 4.0, 8.0, 20.0, 26.0, 29.5, 40.0])
    np.testing.assert_allclose(trapezoid(t, 0, 8, 26, 33), [0, 0.5, 1, 1, 1, 0.5, 0])
    p = np.array([100.0, 150.0, 350.0, 550.0, 900.0])
    np.testing.assert_allclose(water_factor(p, 150, 550), [0, 0, 0.5, 1, 1])


def test_rainfed_capacity_and_food() -> None:
    w = make_world()
    params = ProductionParams(**NO_NOISE)  # type: ignore[arg-type]
    pop = uniform_population(w, 1e-6)
    sim = run(w, [ProductionSystem(params)], {"population": pop})
    mass = np.asarray(w.mass)
    k_expected = 0.02 * 1.0 * 1.0 * 0.5 * mass / 250.0  # y_max f_T f_W C m / need
    np.testing.assert_allclose(sim.state["carrying_capacity"].value, k_expected, rtol=1e-12)
    # labour-limited: P / (l K) = 1e-6 / (0.25 * 4e-5) = 0.1 of the land is worked
    food = 250.0 * k_expected * np.minimum(1.0, pop / (0.25 * k_expected))
    np.testing.assert_allclose(sim.state["food"].value, food, rtol=1e-12)
    np.testing.assert_allclose(sim.state["food_ratio"].value, food / (250.0 * pop), rtol=1e-12)
    np.testing.assert_allclose(sim.state["surplus"].value, food - 250.0 * pop, rtol=1e-12)


def test_irrigation_supply_and_tech() -> None:
    # dry (f_W = 0): only the irrigated half of the cropland yields, psi * supply
    w = make_world(precipitation=100.0, irrigated_fraction=0.25, irrigation_supply=0.5)
    params = ProductionParams(**NO_NOISE)  # type: ignore[arg-type]
    sim = run(w, [ProductionSystem(params)], {"population": uniform_population(w, 1e-6)})
    y = 0.02 * (0.5 * 0.0 + 0.5 * 1.6 * 0.5)
    expected = y * 0.5 * np.asarray(w.mass) / 250.0
    np.testing.assert_allclose(sim.state["carrying_capacity"].value, expected, rtol=1e-12)
    harvest = sim.state["harvest"].value
    np.testing.assert_allclose(harvest.irrigated_share, 0.5)
    np.testing.assert_allclose(harvest.water_factor, 0.0)


def test_pastoral_capacity() -> None:
    w = make_world(cropland_fraction=0.0, precipitation=175.0, land_fraction=0.5)
    params = ProductionParams(harvest_sd=0.0)
    sim = run(w, [ProductionSystem(params)], {"population": np.zeros(w.n_nodes)})
    expected = 1e-6 * 0.5 * np.asarray(w.mass) * 0.5  # d_past L m f_past(175) = 0.5
    np.testing.assert_allclose(sim.state["carrying_capacity"].value, expected, rtol=1e-12)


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


def test_calibration_residual_covers_the_initial_population() -> None:
    w = make_world(precipitation=100.0)  # no yield at all
    pop = uniform_population(w, 5e-6)
    params = ProductionParams(harvest_sd=0.0, pastoral_density=0.0, calibrate=True)
    sim = run(w, [ProductionSystem(params)], {"population": pop})
    np.testing.assert_allclose(sim.state["carrying_capacity"].value, pop / 0.9, rtol=1e-12)
    np.testing.assert_allclose(sim.state["capacity_residual"].value, pop / 0.9, rtol=1e-12)
