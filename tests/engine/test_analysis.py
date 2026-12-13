"""Seed sweeps and run differences."""

import numpy as np
import pytest
from engine_support import Probe, world

from eranshahr.analysis import seed_sweep, series_difference, snapshot_difference
from eranshahr.engine import Simulation


def make(seed: int) -> Simulation:
    noisy = Probe("n", outputs=("u",), noise=True)
    sim = Simulation(
        world(), [noisy], t0=0, t1=4, seed=seed, snapshot_times=[2.0], snapshot_variables=["u"]
    )
    return sim


def extract(sim: Simulation) -> tuple[list[float], dict[str, list[float]]]:
    return [4.0], {"u": [float(np.sum(sim.state["u"].value))]}


def test_seed_sweep_quantiles() -> None:
    sweep = seed_sweep(make, range(5), extract)
    assert sweep.values["u"].shape == (5, 1)
    q = sweep.quantiles("u", (0.0, 1.0))
    assert q[0, 0] == sweep.values["u"].min()
    assert q[1, 0] == sweep.values["u"].max()
    assert sweep.rows("u", (0.5,))[0]["q50"] == pytest.approx(np.median(sweep.values["u"]))
    again = seed_sweep(make, range(5), extract)
    np.testing.assert_array_equal(sweep.values["u"], again.values["u"])


def test_differences() -> None:
    a, b = make(1).run(), make(2).run()
    np.testing.assert_allclose(
        snapshot_difference(a, b, "u", 2.0), b.snapshots[("u", 2.0)] - a.snapshots[("u", 2.0)]
    )
    for sim in (a, b):
        sim.recorder.record("t", {"t": 0.0, "region": "x", "v": float(sim.seed)})
    diff = series_difference(a, b, "t", ("t", "region"), "v")
    assert diff.rows == ({"t": 0.0, "region": "x", "base": 1.0, "other": 2.0, "diff": 1.0},)


def test_series_difference_sorts_times_numerically() -> None:
    """Regression: keys were sorted as strings (10 before 9, 1000 before 200)."""
    a, b = make(1), make(2)
    times = [9.0, 10.0, 200.0, 1000.0, -5.0]
    for sim in (a, b):
        for t in times:
            sim.recorder.record("t", {"t": t, "region": "x", "v": 1.0})
    diff = series_difference(a, b, "t", ("t", "region"), "v")
    assert [r["t"] for r in diff.rows] == sorted(times)
