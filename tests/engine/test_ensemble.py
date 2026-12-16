"""P5: ensembles (parallel, deterministic, resumable), their summaries, paired comparisons
and why queries across members."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from ensemble_support import WEST, DrySpell, Failing, ThreadCheck, ToyRuns, WithInputs

from eranshahr.analysis import (
    Ensemble,
    attribution,
    compare,
    ensemble_directory,
    field_stats,
    run_ensemble,
)
from eranshahr.core.provenance import Source, SourceKind
from eranshahr.data.cache import read_arrays
from eranshahr.engine.output import TABLE_METADATA, TableSpec, read_snapshots, read_table_spec
from eranshahr.engine.simulation import Simulation
from eranshahr.layers import LayerSet
from eranshahr.mesh.spec import Mesh, rectangle_mesh
from eranshahr.state.world import World


def contents(ens: Ensemble) -> dict[str, object]:
    """Everything a member wrote, but the timings."""
    out: dict[str, object] = {}
    for s in ens.seeds:
        d = ens.member(s)
        for p in sorted(d.glob("*.parquet")):
            out[f"{s}/{p.name}"] = pq.read_table(p).to_pydict()
        out[f"{s}/events.json"] = (d / "events.json").read_text()
        for k, v in read_snapshots(d / "snapshots.npz").items():
            out[f"{s}/{k}"] = v.tolist()
        info = ens.run_info(s)
        info.pop("timings_s")
        out[f"{s}/run.json"] = info
    return out


def test_members_are_the_same_for_any_worker_count(tmp_path: Path) -> None:
    one = run_ensemble(ToyRuns(), range(4), tmp_path / "one", workers=1)
    three = run_ensemble(ToyRuns(), [3, 1, 0, 2], tmp_path / "three", workers=3)
    assert one.seeds == three.seeds == (0, 1, 2, 3)
    assert contents(one) == contents(three)
    for name in ("toy.parquet", "snapshots.npz"):
        a, b = one.directory / "aggregate" / name, three.directory / "aggregate" / name
        assert a.read_bytes() == b.read_bytes()
    # the uncertain parameters are drawn per member, by name
    params = [m["params"] for m in one.manifest["members"]]
    assert {"growth", "growth.noise"} <= set(params[0])
    assert len({p["growth"] for p in params}) == 4
    assert len({p["growth.noise"] for p in params}) == 4
    man = one.manifest
    assert man["description"]["scenario"].endswith("ensemble_support.Toy")
    assert {"version", "source"} <= set(man["code"])


def test_resume_runs_only_the_missing_members(tmp_path: Path) -> None:
    d = tmp_path / "ens"
    run_ensemble(ToyRuns(), [0, 1], d)
    (d / "members" / "seed-7.tmp-123").mkdir()  # an interrupted member
    ran: list[int] = []
    ens = run_ensemble(ToyRuns(), range(4), d, workers=2, progress=lambda s, _: ran.append(s))
    assert sorted(ran) == [2, 3]
    assert not (d / "members" / "seed-7.tmp-123").exists()
    fresh = run_ensemble(ToyRuns(), range(4), tmp_path / "fresh")
    assert contents(ens) == contents(fresh)
    with pytest.raises(ValueError, match="another scenario"):
        run_ensemble(ToyRuns(t1=5.0), [0], d)
    # a failing member does not stop the others; they stay for a resume
    f = tmp_path / "failing"
    with pytest.raises(RuntimeError, match="boom"):
        run_ensemble(Failing(), range(4), f, workers=2)
    assert Ensemble.open(f).seeds == (0, 1, 3)


def test_quantiles_and_aggregates(tmp_path: Path) -> None:
    ens = run_ensemble(ToyRuns(), range(5), tmp_path / "e")
    ser = ens.series("toy", "population")  # both halves summed per year
    assert ser.keys == ("t",)
    assert [k[0] for k in ser.index] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    halves = ens.series("toy", "population", keys=("t", "region"))
    np.testing.assert_allclose(
        ser.column(t=2.0), halves.column(t=2.0, region="west") + halves.column(t=2.0, region="east")
    )
    st = ser.stats()
    np.testing.assert_allclose(st["mean"], ser.values.mean(axis=0))
    np.testing.assert_allclose(st["q05"], np.quantile(ser.values, 0.05, axis=0))
    np.testing.assert_allclose(st["q50"], np.median(ser.values, axis=0))
    np.testing.assert_allclose(st["q95"], np.quantile(ser.values, 0.95, axis=0))
    assert np.all(st["n"] == 5)
    west = ens.series("toy", "population", where={"region": "west"})
    assert [k[1] for k in halves.index[:2]] == ["east", "west"]  # sorted keys
    np.testing.assert_allclose(west.values, halves.values[:, 1::2])
    # aggregate tables and snapshots hold the same statistics
    agg = pq.read_table(ens.directory / "aggregate" / "toy.parquet").to_pydict()
    rows = [
        i
        for i, (c, r) in enumerate(zip(agg["column"], agg["region"], strict=True))
        if c == "population" and r == "west"
    ]
    np.testing.assert_allclose([agg["q50"][i] for i in rows], west.stats()["q50"])
    pop = ens.field("population", 6.0)
    assert pop.shape == (5, len(WEST))
    arrays = read_arrays(ens.directory / "aggregate" / "snapshots.npz")
    np.testing.assert_allclose(arrays["population@6.0:q95"], np.quantile(pop, 0.95, axis=0))
    np.testing.assert_allclose(field_stats(pop)["mean"], pop.mean(axis=0))
    assert ensemble_directory(tmp_path, ToyRuns()).parent.name == "toy"


def test_paired_comparison_uses_common_random_numbers(tmp_path: Path) -> None:
    base = run_ensemble(ToyRuns(), range(6), tmp_path / "base")
    dry = run_ensemble(ToyRuns(scenario=DrySpell), range(2, 8), tmp_path / "dry")
    cmp = compare(base, dry)
    assert cmp.seeds == (2, 3, 4, 5)
    field = cmp.field("population", 6.0)
    # the same draws: the east (no assumption) is identical pair by pair, the west lower
    assert np.all(field["p_neg"][~WEST] == 0)
    assert np.all(field["p_pos"][~WEST] == 0)
    assert np.all(field["q50"][~WEST] == 0.0)
    assert np.all(field["p_neg"][WEST] == 1.0)
    series = cmp.series("toy", "population", keys=("t", "region"))
    rows = {(r["t"], r["region"]): r for r in series.rows()}
    assert rows[(5.0, "east")]["diff_q50"] == 0.0
    assert rows[(5.0, "west")]["p_neg"] == 1.0
    # pairing removes the noise: paired differences vary less than unpaired ones
    b, d = cmp.fields("population", 6.0)
    paired = np.std((d - b)[:, WEST].sum(axis=1))
    unpaired = np.std(d[:, WEST].sum(axis=1) - b[::-1, WEST].sum(axis=1))
    assert paired < 0.2 * unpaired
    labels = np.where(WEST, "west", "east")
    regions = {r["region"]: r for r in cmp.by_region("population", 6.0, labels)}
    assert regions["east"]["diff_q50"] == 0.0
    assert regions["west"]["p_neg"] == 1.0
    assert regions["west"]["nodes"] == int(WEST.sum())
    with pytest.raises(ValueError, match="no seed"):
        compare(base, run_ensemble(ToyRuns(scenario=DrySpell), [9], tmp_path / "other"))


def test_why_across_the_ensemble(tmp_path: Path) -> None:
    base = run_ensemble(ToyRuns(), range(3), tmp_path / "base")
    dry = run_ensemble(ToyRuns(scenario=DrySpell), range(3), tmp_path / "dry")
    att = attribution(dry, "dry_spell", kind="famine", t0=0.0, t1=6.0)
    assert att.events == att.attributed == 9  # years 1, 3, 5 in each of 3 members
    assert att.share == 1.0
    assert att.member_share == 1.0
    assert att.magnitude_share == 1.0
    assert attribution(base, "dry_spell", kind="famine").events == 0
    east = np.flatnonzero(~WEST)
    assert attribution(dry, "dry_spell", kind="famine", nodes=east).events == 0
    assert attribution(dry, "dry_spell", kind="famine", t0=2.0, t1=4.0).events == 3
    log = dry.events(0)
    (e,) = log.query(kind="famine", t0=3.0, t1=4.0, because="dry_spell", nodes=np.flatnonzero(WEST))
    exp = log.explain(e)
    assert exp.event is e
    assert exp.causes[0].name == "rain"
    assert exp.causes[0].value == pytest.approx(300.0)
    assert Source(SourceKind.OVERRIDE, "dry_spell") in [
        Source(s.kind, s.name) for s in exp.assumptions()
    ]
    assert "override:dry_spell" in log.why(e)
    # events.json keeps the provenance; events.parquet the flat rows
    records = json.loads((dry.member(0) / "events.json").read_text())
    assert records[0]["causes"][0]["provenance"][0][-1][:2] == ["override", "dry_spell"]


def test_resume_refuses_changed_project_modules_and_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a module-level constant of the scenario's module (not in any class
    source, so not in the fingerprint) changed and the resume mixed old and new runs."""
    pkg = tmp_path / "src"
    pkg.mkdir()
    module = pkg / "toy_scenario.py"
    module.write_text(
        "from dataclasses import dataclass\n"
        "from ensemble_support import ToyRuns\n"
        "GROWTH = 0.02\n\n\n"
        "@dataclass(frozen=True)\n"
        "class Runs(ToyRuns):\n"
        "    pass\n"
    )
    monkeypatch.syspath_prepend(str(pkg))
    import toy_scenario  # type: ignore[import-not-found]

    d = tmp_path / "ens"
    ens = run_ensemble(toy_scenario.Runs(), [0], d)
    sources = ens.manifest["sources"]
    assert "toy_scenario" in sources
    assert "ensemble_support" in sources
    run_ensemble(toy_scenario.Runs(), [0, 1], d)  # unchanged: resumes
    module.write_text(module.read_text().replace("GROWTH = 0.02", "GROWTH = 0.5"))
    with pytest.raises(ValueError, match=r"project modules \['toy_scenario'\]"):
        run_ensemble(toy_scenario.Runs(), [0, 1, 2], d)
    assert Ensemble.open(d).seeds == (0, 1)

    e = tmp_path / "inputs"
    assert run_ensemble(WithInputs(stamp="a"), [0], e).manifest["inputs"] == {"stamp": "a"}
    with pytest.raises(ValueError, match="inputs"):
        run_ensemble(WithInputs(stamp="b"), [0, 1], e)


def test_a_complete_ensemble_is_not_reused_after_a_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (P6d.2 review): calling run_ensemble again with the same seeds on a
    COMPLETE ensemble (nothing to run) still checks the identity, so a source edit (the
    eranshahr package, or a project module such as a scenario) is refused, naming what
    changed, instead of returning the stale members."""
    import eranshahr.analysis.ensemble as ensemble_module

    pkg = tmp_path / "src"
    pkg.mkdir()
    module = pkg / "toy_complete.py"
    module.write_text(
        "from dataclasses import dataclass\n"
        "from ensemble_support import ToyRuns\n"
        "LEVEL = 1\n\n\n"
        "@dataclass(frozen=True)\n"
        "class Runs(ToyRuns):\n"
        "    pass\n"
    )
    monkeypatch.syspath_prepend(str(pkg))
    import toy_complete  # type: ignore[import-not-found]

    d = tmp_path / "ens"
    run_ensemble(toy_complete.Runs(), [0, 1], d)
    assert run_ensemble(toy_complete.Runs(), [0, 1], d).seeds == (0, 1)  # unchanged: reused
    real = ensemble_module.code_version()
    monkeypatch.setattr(
        ensemble_module, "code_version", lambda: {**real, "source": "edited-eranshahr"}
    )
    with pytest.raises(ValueError, match=r"eranshahr source .* -> edited-eranshahr"):
        run_ensemble(toy_complete.Runs(), [0, 1], d)
    monkeypatch.undo()
    monkeypatch.syspath_prepend(str(pkg))
    module.write_text(module.read_text().replace("LEVEL = 1", "LEVEL = 2"))
    with pytest.raises(ValueError, match=r"project modules \['toy_complete'\]"):
        run_ensemble(toy_complete.Runs(), [0, 1], d)
    assert Ensemble.open(d).seeds == (0, 1)  # opening stored members stays possible


def test_identity_compares_code_and_git() -> None:
    from eranshahr.analysis.ensemble import _identity_changes

    new = {"description": {}, "code": {"source": "s", "git": "abc"}, "sources": {}, "inputs": {}}
    assert _identity_changes(new, new) == []
    assert _identity_changes({**new, "code": {"source": "s", "git": "abd"}}, new) == [
        "git abd -> abc"
    ]
    assert "eranshahr source" in _identity_changes({**new, "code": {"source": "t"}}, new)[0]
    old = {k: v for k, v in new.items() if k != "sources"}  # recorded before P5 review
    assert _identity_changes(old, new) == ["no project-module hashes recorded"]


def test_workers_run_with_one_blas_thread(tmp_path: Path) -> None:
    """Workers get one BLAS/OpenMP thread (ThreadCheck fails otherwise); this process's
    environment is left as it was."""
    import os

    from eranshahr.analysis.ensemble import THREAD_VARIABLES

    before = {v: os.environ.get(v) for v in THREAD_VARIABLES}
    ens = run_ensemble(ThreadCheck(), range(2), tmp_path / "e", workers=2)
    assert ens.seeds == (0, 1)
    assert {v: os.environ.get(v) for v in THREAD_VARIABLES} == before


def fake_ensemble(root: Path, tables: dict[int, dict[str, pa.Table]]) -> Ensemble:
    """An ensemble directory with the given member tables (``{seed: {name: table}}``)."""
    root.mkdir(parents=True)
    for seed, by_name in tables.items():
        d = root / "members" / f"seed-{seed}"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"seed": seed, "mesh": {"nodes": 3}}))
        for name, tab in by_name.items():
            pq.write_table(tab, d / f"{name}.parquet")
    (root / "manifest.json").write_text(
        json.dumps({"description": {"scenario": "x"}, "seeds": sorted(tables)})
    )
    return Ensemble.open(root)


def with_spec(tab: pa.Table, spec: TableSpec) -> pa.Table:
    return tab.replace_schema_metadata({TABLE_METADATA: spec.to_json().encode()})


LINKS = TableSpec(("t", "origin", "destination"), values=("flow", "cost"), zero=("flow",))


def link_rows(flow: float | None) -> pa.Table:
    """Year 5: a flow a->b (absent if ``flow`` is None, as trade writes only flows > 0)
    and c->d = 1."""
    rows = [("c", "d", 1.0)] + ([("a", "b", flow)] if flow is not None else [])
    return with_spec(
        pa.table(
            {
                "t": [5.0] * len(rows),
                "origin": [r[0] for r in rows],
                "destination": [r[1] for r in rows],
                "flow": [r[2] for r in rows],
                "cost": [2.0] * len(rows),
            }
        ),
        LINKS,
    )


def test_sparse_tables_fill_missing_keys_with_zero(tmp_path: Path) -> None:
    """Regression: a link shut in 3 of 4 members was dropped as missing (n = 1, p_pos = 1)
    instead of counted as no flow."""
    base = fake_ensemble(tmp_path / "b", {s: {"links": link_rows(10.0)} for s in range(4)})
    other = fake_ensemble(
        tmp_path / "o", {s: {"links": link_rows(12.0 if s == 0 else None)} for s in range(4)}
    )
    ser = other.series("links", "flow", keys=("t", "origin", "destination"))
    np.testing.assert_array_equal(ser.column(t=5.0, origin="a", destination="b"), [12, 0, 0, 0])
    assert ser.stats()["n"][0] == 4
    rows = {
        (r["origin"], r["destination"]): r
        for r in compare(base, other)
        .series("links", "flow", keys=("t", "origin", "destination"))
        .rows()
    }
    ab = rows[("a", "b")]
    assert ab["n"] == 4
    assert ab["p_neg"] == 0.75
    assert ab["p_pos"] == 0.25
    assert ab["diff_q50"] == -10.0
    assert rows[("c", "d")]["diff_q50"] == 0.0
    assert rows[("c", "d")]["p_neg"] == 0.0
    # a value that is not zero-filled stays missing where the link is absent
    cost = other.series("links", "cost", keys=("t", "origin", "destination"))
    assert cost.stats()["n"][0] == 1
    # a member with no table at all has no flows
    empty = fake_ensemble(tmp_path / "e", {0: {"links": link_rows(3.0)}, 1: {}})
    np.testing.assert_array_equal(empty.series("links", "flow").values[:, 0], [4.0, 0.0])
    agg = pq.read_table(other.aggregate() / "links.parquet").to_pydict()
    i = [
        k
        for k, (o, c) in enumerate(zip(agg["origin"], agg["column"], strict=True))
        if o == "a" and c == "flow"
    ]
    assert [agg["n"][k] for k in i] == [4.0]
    assert [agg["mean"][k] for k in i] == [3.0]


def route_rows(arc: int, flow: float) -> pa.Table:
    """One route segment (same geometry in every member, arc id varying as when the
    graph is rebuilt), as written before table specs were stored."""
    return pa.table(
        {
            "t": [5.0],
            "arc": [arc],
            "tail": [arc + 1],
            "head": [arc + 2],
            "x0": [1.5],
            "y0": [2.5],
            "x1": [3.5],
            "y1": [4.5],
            "length": [2.83],
            "label": ["mesh"],
            "flow": [flow],
        }
    )


def test_aggregates_use_declared_keys_and_values(tmp_path: Path) -> None:
    """Regression: integer ids (arc, tail, head) were aggregated as values and the
    coordinates dropped from the keys."""
    ens = fake_ensemble(
        tmp_path / "r",
        {0: {"routes": route_rows(7, 2.0)}, 1: {"routes": route_rows(9_000_000, 4.0)}, 2: {}},
    )
    spec = ens.spec("routes")  # no spec in the files: the trade system's declaration
    assert spec.keys == ("t", "x0", "y0", "x1", "y1", "label")
    agg = pq.read_table(ens.aggregate() / "routes.parquet")
    assert set(agg.column_names) >= {"x0", "y0", "x1", "y1", "label", "column", "mean"}
    assert set(agg["column"].to_pylist()) == {"flow", "length"}
    flow = agg.filter(pc.equal(agg["column"], "flow")).to_pydict()
    assert flow["mean"] == [2.0]
    assert flow["n"] == [3.0]
    length = agg.filter(pc.equal(agg["column"], "length")).to_pydict()
    assert length["n"] == [2.0]
    assert read_table_spec(ens.directory / "aggregate" / "routes.parquet") == spec


def test_runs_store_their_table_specs(tmp_path: Path) -> None:
    ens = run_ensemble(ToyRuns(), [0], tmp_path / "e")
    spec = read_table_spec(ens.member(0) / "toy.parquet")
    assert spec == TableSpec(("t", "region"), values=("population",))
    assert ens.spec("toy") == spec
    with pytest.raises(ValueError, match="start with 't'"):
        TableSpec(("region",))
    with pytest.raises(ValueError, match="must be values"):
        TableSpec(("t",), values=("a",), zero=("b",))


class FieldRuns:
    """One snapshot of ``x`` = each node's x coordinate on a given mesh."""

    def __init__(self, mesh: Mesh) -> None:
        self.mesh = mesh

    def describe(self) -> dict[str, Any]:
        return {"scenario": "x"}

    def __call__(self, seed: int) -> Simulation:
        return Simulation(
            World(self.mesh, LayerSet.of()),
            [],
            seed=seed,
            t0=0,
            t1=1,
            initial={"x": self.mesh.nodes[:, 0].copy()},
            snapshot_times=(0,),
            snapshot_variables=("x",),
        )


def test_meshes_with_the_same_nodes_in_another_order_are_not_compared(tmp_path: Path) -> None:
    """Review 2026-12-17: only the node count was checked, so a mesh with its nodes in
    another order was compared node by node (differences up to the domain's width)."""
    a = rectangle_mesh((0.0, 0.0, 100.0, 100.0), 2, 2)
    b = Mesh(a.nodes[::-1], a.n_nodes - 1 - a.triangles)
    assert (a.n_nodes, a.n_triangles) == (b.n_nodes, b.n_triangles)
    assert a.fingerprint != b.fingerprint
    ens = [run_ensemble(FieldRuns(m), [0, 1], tmp_path / str(k)) for k, m in enumerate((a, b))]
    assert ens[0].run_info(0)["mesh"]["fingerprint"] == a.fingerprint
    with pytest.raises(ValueError, match="different meshes"):
        compare(*ens)
    same = run_ensemble(FieldRuns(a), [0, 1], tmp_path / "same")
    assert np.all(compare(ens[0], same).field("x", 0)["mean"] == 0)
