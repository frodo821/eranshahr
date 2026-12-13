"""Scheduler: dependency order from inputs/outputs, explicit after/before, cycles,
ambiguous writers, and per-system time steps."""

import numpy as np
import pytest
from engine_support import Probe, world

from eranshahr.engine import SchedulerError, Simulation, system_order


def names(systems: list[Probe]) -> list[str]:
    return list(system_order(systems).names)


def test_writers_run_before_readers_whatever_the_listing_order() -> None:
    a = Probe("a", outputs=("x",))
    b = Probe("b", inputs=("x",), outputs=("y",))
    c = Probe("c", inputs=("y", "x"), outputs=("z",))
    assert names([c, b, a]) == ["a", "b", "c"]
    assert names([b, c, a]) == ["a", "b", "c"]


def test_lagged_reads_do_not_order_and_ties_go_by_name() -> None:
    a = Probe("a", lagged=("x",), outputs=("y",))
    b = Probe("b", inputs=("y",), outputs=("x",))
    assert names([b, a]) == ["a", "b"]
    assert names([Probe("z"), Probe("m")]) == ["m", "z"]


def test_after_and_before_constraints() -> None:
    a = Probe("a", after=("c",))
    b = Probe("b", before=("c",))
    c = Probe("c")
    assert names([a, b, c]) == ["b", "c", "a"]
    assert names([Probe("a", after=("missing",))]) == ["a"]  # absent: ignored


def test_cycles_are_reported() -> None:
    a = Probe("a", inputs=("y",), outputs=("x",))
    b = Probe("b", inputs=("x",), outputs=("y",))
    with pytest.raises(SchedulerError, match="cycle"):
        system_order([a, b])


def test_unordered_writers_of_a_read_variable_are_ambiguous() -> None:
    a = Probe("a", outputs=("x",))
    b = Probe("b", outputs=("x",))
    c = Probe("c", inputs=("x",))
    with pytest.raises(SchedulerError, match=r"ambiguous|writ"):
        system_order([a, b, c])
    assert names([a, Probe("b", outputs=("x",), after=("a",)), c]) == ["a", "b", "c"]


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises((SchedulerError, ValueError)):
        system_order([Probe("a"), Probe("a")])


def test_per_system_steps_and_offsets() -> None:
    journal: list[tuple[float, str]] = []
    yearly = Probe("yearly", outputs=("x",), journal=journal)
    five = Probe("five", inputs=("x",), outputs=("y",), step=5.0, journal=journal)
    late = Probe("late", outputs=("z",), step=2.5, offset=1.0, journal=journal)
    sim = Simulation(world(), [five, late, yearly], t0=0.0, t1=10.0)
    sim.run()
    assert yearly.ran == [float(t) for t in range(10)]
    assert five.ran == [0.0, 5.0]
    assert late.ran == [1.0, 3.5, 6.0, 8.5]
    # at a shared instant the writer runs first
    at0 = [name for t, name in journal if t == 0.0]
    assert at0 == ["yearly", "five"]
    assert sim.state["y"].t == 5.0
    np.testing.assert_allclose(sim.state["y"].value, 45 * 1.0 + 1.0)  # sum(x) + 1


def test_runs_can_pause_and_resume() -> None:
    def make() -> Simulation:
        return Simulation(
            world(),
            [Probe("a", lagged=("x",), outputs=("x",))],
            t0=0,
            t1=6,
            initial={"x": np.zeros(45)},
        )

    whole = make().run()
    parts = make()
    parts.run(until=3.0)
    assert parts.now == 3.0
    parts.run()
    np.testing.assert_array_equal(whole.state["x"].value, parts.state["x"].value)
