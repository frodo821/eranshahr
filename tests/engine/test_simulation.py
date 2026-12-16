"""The simulation loop: determinism, independent random streams, interventions with
INTERVENTION provenance, declared reads and writes, outputs."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from engine_support import MESH, Probe, world

from eranshahr.core.provenance import SourceKind
from eranshahr.core.time import Interval
from eranshahr.core.uncertain import Param, Uniform
from eranshahr.engine import (
    LayerIntervention,
    Simulation,
    StateIntervention,
    System,
    SystemContext,
    Update,
    read_snapshots,
    scale_state,
)
from eranshahr.layers import Override
from eranshahr.state.variables import NodalProvenance


class Rain(System):
    """Writes the layer ``rain`` at the nodes (with its provenance) and a random draw."""

    name = "rain"
    outputs = ("rain", "draw")

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        s = ctx.sample("rain")
        ctx.record("rain", total=float(s.values.sum()))
        return {
            "rain": Update(s.values.copy(), NodalProvenance.of_sample(s)),
            "draw": ctx.rng.random(),
        }


def rain_world() -> Any:
    return world(rain=1.0)


def test_same_seed_same_outputs_and_other_seed_differs() -> None:
    def run(seed: int) -> Simulation:
        return Simulation(
            rain_world(), [Rain(), Probe("n", outputs=("u",), noise=True)], t0=0, t1=5, seed=seed
        ).run()

    a, b, c = run(7), run(7), run(8)
    np.testing.assert_array_equal(a.state["u"].value, b.state["u"].value)
    assert a.state["draw"].value == b.state["draw"].value
    assert a.recorder.rows("rain") == b.recorder.rows("rain")
    assert a.state["draw"].value != c.state["draw"].value


def test_adding_a_system_does_not_shift_another_systems_stream() -> None:
    alone = Simulation(
        rain_world(), [Probe("n", outputs=("u",), noise=True)], t0=0, t1=3, seed=1
    ).run()
    crowd = Simulation(
        rain_world(),
        [Rain(), Probe("a", outputs=("v",), noise=True), Probe("n", outputs=("u",), noise=True)],
        t0=0,
        t1=3,
        seed=1,
    ).run()
    np.testing.assert_array_equal(alone.state["u"].value, crowd.state["u"].value)


UNIT = Uniform(0.0, 1.0)


@dataclass(frozen=True)
class P:
    a: Param = UNIT
    b: Param = 2.0


@dataclass(frozen=True)
class PMore:
    a: Param = UNIT
    z: Param = UNIT
    b: Param = 2.0


class WithParams(Probe):
    def __init__(self, params: Any) -> None:
        super().__init__("w", outputs=("w",))
        self.params = params


def test_adding_a_parameter_does_not_shift_another_parameters_draw() -> None:
    one = Simulation(rain_world(), [WithParams(P())], t0=0, t1=1, seed=3)
    two = Simulation(rain_world(), [WithParams(PMore())], t0=0, t1=1, seed=3)
    assert one.params["w.a"] == two.params["w.a"]
    assert 0 <= one.params["w.a"] <= 1
    assert "w.z" in two.params
    assert one.systems[0].params.b == 2.0  # type: ignore[attr-defined]
    assert isinstance(one.systems[0].params.a, float)  # type: ignore[attr-defined]


def test_layer_intervention_changes_values_from_its_time_with_provenance() -> None:
    iv = LayerIntervention(3.0, "rain", Override.scale("cloud_seeding", 2.0))
    sim = Simulation(rain_world(), [Rain()], t0=0, t1=6, interventions=[iv])
    sim.run()
    totals = [r["total"] for r in sim.recorder.rows("rain")]
    n = MESH.n_nodes
    assert totals == [n, n, n, 2 * n, 2 * n, 2 * n]
    prov = sim.state["rain"].provenance
    assert isinstance(prov, NodalProvenance)
    kinds = {s.kind for s in prov.at(0).chain}
    assert SourceKind.INTERVENTION in kinds
    (event,) = sim.log.query(kind="intervention")
    assert event.t == 3.0
    assert "cloud_seeding" in event.summary


def test_an_intervention_between_instants_is_logged_when_applied(tmp_path: Path) -> None:
    """Regression: the event carried the nominal time (2.5) although the change took
    effect at the next instant (3); the nominal time is kept as a cause and in run.json."""
    iv = LayerIntervention(2.5, "rain", Override.scale("cloud_seeding", 2.0))
    sim = Simulation(rain_world(), [Rain()], t0=0, t1=5, interventions=[iv]).run()
    (event,) = sim.log.query(kind="intervention")
    assert event.t == 3.0
    assert "scheduled for 2.5" in event.summary
    assert any(c.name == "scheduled_time" and c.value == 2.5 for c in event.causes)
    assert sim.applied_at == [3.0]
    meta = json.loads(sim.write(tmp_path)["run"].read_text())
    assert meta["interventions"][0]["t"] == 2.5
    assert meta["interventions"][0]["applied_at"] == 3.0


def test_runtime_intervention_equals_one_given_at_the_start() -> None:
    iv = LayerIntervention(3.0, "rain", Override.scale("x", 0.5, when=Interval(0.0, 4.0)))
    a = Simulation(rain_world(), [Rain()], t0=0, t1=6, interventions=[iv]).run()
    b = Simulation(rain_world(), [Rain()], t0=0, t1=6)
    b.run(until=2.0)
    b.intervene(iv)
    b.run()
    assert a.recorder.rows("rain") == b.recorder.rows("rain")
    assert [r["total"] for r in a.recorder.rows("rain")][2:5] == [45.0, 22.5, 45.0]
    with pytest.raises(ValueError, match="past"):
        b.intervene(LayerIntervention(1.0, "rain", Override.scale("late", 2.0)))


def test_state_intervention_marks_the_changed_nodes() -> None:
    keep = Probe("keep", lagged=("pop",), outputs=())
    iv = scale_state(2.0, "massacre", "pop", 0.5, [0, 1])
    sim = Simulation(
        rain_world(), [keep], t0=0, t1=4, initial={"pop": np.ones(MESH.n_nodes)}, interventions=[iv]
    )
    sim.run()
    var = sim.state["pop"]
    assert var.value[0] == 0.5
    assert var.value[2] == 1.0
    assert isinstance(var.provenance, NodalProvenance)
    assert var.provenance.at(0).chain[-1].kind is SourceKind.INTERVENTION
    assert all(s.kind is not SourceKind.INTERVENTION for s in var.provenance.at(2).chain)
    assert isinstance(iv, StateIntervention)


class Sneaky(System):
    name = "sneaky"
    outputs = ("a",)

    def __init__(self, read: str = "", write: str = "a") -> None:
        self.read, self.write = read, write

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        if self.read:
            ctx.state[self.read]
        return {self.write: 1.0}


def test_undeclared_reads_and_writes_are_errors() -> None:
    with pytest.raises(KeyError, match="without declaring"):
        Simulation(rain_world(), [Sneaky(read="pop")], t0=0, t1=1, initial={"pop": 1.0}).run()
    with pytest.raises(ValueError, match="not among its outputs"):
        Simulation(rain_world(), [Sneaky(write="b")], t0=0, t1=1).run()
    with pytest.raises(KeyError, match="no initial value"):
        Simulation(rain_world(), [Probe("r", inputs=("missing",))], t0=0, t1=1).run()


def test_outputs_are_written(tmp_path: Path) -> None:
    sim = Simulation(
        rain_world(), [Rain()], t0=0, t1=3, snapshot_times=[0, 2], snapshot_variables=["rain"]
    )
    sim.run()
    paths = sim.write(tmp_path)
    table = pq.read_table(paths["rain"])
    assert table.column("t").to_pylist() == [0.0, 1.0, 2.0]
    snaps = read_snapshots(paths["snapshots"])
    assert set(snaps) == {("rain", 2.0)}  # the state before the instant: none at t0
    assert (tmp_path / "run.json").is_file()
    assert (tmp_path / "events.parquet").is_file()


def test_a_second_run_in_the_same_directory_leaves_none_of_the_first(tmp_path: Path) -> None:
    """Review 2026-12-17: a later run without snapshots left the earlier run's
    ``snapshots.npz`` (times 0 and 2) beside its own outputs."""
    first = Simulation(
        rain_world(), [Rain()], t0=0, t1=3, snapshot_times=[0, 2], snapshot_variables=["rain"]
    )
    first.run().write(tmp_path)
    assert (tmp_path / "snapshots.npz").is_file()
    (tmp_path / "notes.txt").write_text("mine")
    second = Simulation(rain_world(), [Rain()], t0=0, t1=2).run()
    with pytest.raises(FileExistsError, match="refuse"):
        second.write(tmp_path, existing="refuse")
    second.write(tmp_path)
    assert not (tmp_path / "snapshots.npz").exists()
    assert (tmp_path / "notes.txt").read_text() == "mine"  # not a run's file
    meta = json.loads((tmp_path / "run.json").read_text())
    assert meta["t1"] == 2
    assert set(meta["files"]) == {p.name for p in tmp_path.iterdir()} - {"notes.txt"}
    # a run's files without a run.json are not removed
    (tmp_path / "run.json").unlink()
    with pytest.raises(FileExistsError, match="without a run"):
        second.write(tmp_path)


def test_snapshot_keys_are_exact(tmp_path: Path) -> None:
    """Regression: keys used ``{t:g}`` (6 significant digits), so 1000.25 and 1000.3
    or 1234567 and 1234570 collided."""
    from eranshahr.engine.output import snapshot_key, write_snapshots

    times = [1000.25, 1000.3, 1234567.0, 1234570.0, 0.1 + 0.2]
    assert len({snapshot_key("p", t) for t in times}) == len(times)
    snaps = {("p", t): np.full(2, k, dtype=float) for k, t in enumerate(times)}
    back = read_snapshots(write_snapshots(tmp_path / "s.npz", snaps))
    assert set(back) == set(snaps)
    for key, values in snaps.items():
        np.testing.assert_array_equal(back[key], values)


def test_run_json_records_the_data_and_settings_of_a_single_run(tmp_path: Path) -> None:
    """Review 2026-12-17 (F5): a single run with another data version and values wrote
    the same ``run.json`` apart from the timings."""
    from ensemble_support import MESH, Toy

    from eranshahr.data.layers import HistoricalLayer
    from eranshahr.data.licence import Licence, Redistribution
    from eranshahr.engine.build import simulation
    from eranshahr.layers import LayerSet

    lic = Licence("CC0-1.0", "toy", "toy", Redistribution.FREE)

    def run(version: str, rainfall: float) -> dict[str, Any]:
        rain = HistoricalLayer(
            "rain",
            MESH,
            [0.0],
            np.full((1, MESH.n_nodes), rainfall),
            source="toy",
            detail=version,
            licences=(lic,),
        )
        sim = simulation(Toy(), mesh=MESH, layers=LayerSet.of(rain), seed=0, t0=0, t1=1).run()
        meta: dict[str, Any] = json.loads(sim.write(tmp_path / version)["run"].read_text())
        meta.pop("timings_s")
        return meta

    a, b, c = run("v1", 500.0), run("v2", 500.0), run("v1b", 300.0)
    rain = [m["inputs"]["layers"]["rain"] for m in (a, b, c)]
    assert any("v1" in p for p in rain[0]["provenance"])
    assert rain[0]["provenance"] != rain[1]["provenance"]  # the version
    assert rain[0]["values"] == rain[1]["values"]
    assert rain[0]["values"] != rain[2]["values"]  # the values
    assert a["fingerprint"] == b["fingerprint"]  # the same scenario
    assert {"source", "version"} <= set(a["code"])
    assert a["settings"]["snapshot_variables"] == []
