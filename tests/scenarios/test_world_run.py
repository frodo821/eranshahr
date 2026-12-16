"""The global run (G4) on the real data: the inputs build, the river, coast and crop layers
are there and plausible, and a few years run without NaN and close the food balance."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.data


def test_world_inputs_and_a_short_run() -> None:
    from scenarios.world import simulate, world_inputs

    inp = world_inputs()
    mesh = inp.area.mesh
    names = {la.name for la in inp.layers}
    for name in ("river_irrigable_fraction", "fish_shelf_area", "summer_rain_share",
                 "crop_availability[maize]", "crop_availability[inhabited]"):  # fmt: skip
        assert name in names
    layers = {la.name: la for la in inp.layers}
    shelf = np.asarray(layers["fish_shelf_area"].values(0.0, mesh.nodes))
    assert np.isfinite(shelf).all()
    # the coastal belts: millions of km², not tens of millions (the overlaps are cut)
    assert 3e12 < shelf.sum() < 2e13
    band = np.asarray(layers["river_irrigable_fraction"].values(0.0, mesh.nodes))
    assert band.min() >= 0.0
    assert band.max() <= 1.0
    assert len(inp.cities.ids) > 20

    sim = simulate(inp, t0=0.0, t1=3.0)
    sim.run()
    pop = np.asarray(sim.state["population"].value)
    assert np.isfinite(pop).all()
    assert pop.min() >= 0.0
    assert 1.5e8 < pop.sum() < 4e8
    for r in sim.recorder.rows("production"):
        used = r["seed"] + r["fodder"] + r["losses"] + r["net_production"]
        assert used == pytest.approx(r["production"], rel=1e-9)
        assert r["state_grain"] == pytest.approx(
            r["granary_in"] + r["elite_local"] + r["elite_cities"], rel=1e-9
        )
