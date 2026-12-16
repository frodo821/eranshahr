"""P6c on real data: the Cliopatria timeline on the Sasanian study area's units, replayed
exactly, the 200-700 run with historical borders, and (P6d) the border model taking over
at the branch point 300 (marker ``data``: needs the study area, HYDE and the Cliopatria
download; Pleiades if present). Writes the P6c figures
(``scripts/p6c_run.py``) to ``<data>/cache/figures/p6c_*.png``."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from eranshahr.data import DataPaths
from eranshahr.data.sources.cliopatria import Cliopatria
from eranshahr.state.borders import EndPolity, replay
from scenarios.sasanian import PERIOD, ROME, SASANIANS, build, places, simulate
from scenarios.sasanian_borders import (
    CURATED,
    NO_ARAB_CONQUEST,
    RASHIDUN,
    UMAYYADS,
    Historical,
    history_data,
)

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def setup() -> dict[str, Any]:
    paths = DataPaths.default()
    try:
        Cliopatria().require(paths)
        area = build(paths)
    except FileNotFoundError as exc:  # includes ManualDownloadRequired
        pytest.skip(f"study area or Cliopatria not in the cache: {exc}")
    gazetteer = places(paths)
    return {"paths": paths, "area": area, "places": gazetteer}


def test_the_timeline_replays_exactly_on_the_real_units(setup: dict[str, Any]) -> None:
    h = history_data(setup["area"], setup["places"], setup["paths"])
    tl = h.timeline
    assert len(h.units.ids) > 100
    assert tl.breaks[0] == PERIOD[0]
    assert set(tl.events) == {e.name for e in CURATED}
    p = {"rome_external_strength": 20_000.0, "rashidun_external_strength": 20_000.0}
    changes = h.changes(p)
    hist = replay(h.initial(p), changes, t0=tl.breaks[0], mesh=setup["area"].mesh)
    for b, own in zip(tl.breaks, tl.owners, strict=True):
        assert dict(hist.at(b).owner) == dict(own), b
    # the Sasanian empire ends with its last unit in the study area: Merv, 651
    (end,) = [
        c for c in changes for op in c.ops if isinstance(op, EndPolity) and op.id == SASANIANS
    ]
    assert end.t == 651.0
    assert hist.latest.polities[SASANIANS].ended == 651.0
    # the raw dataset ends it in 644 (its last Sasanian row is 641-643)
    raw_last = max(
        b for b, o in zip(h.raw.breaks, h.raw.owners, strict=True) if SASANIANS in o.values()
    )
    assert raw_last < 644.0


def test_the_historical_run_200_700_with_figures(setup: dict[str, Any]) -> None:
    spec = importlib.util.spec_from_file_location("p6c_run", ROOT / "scripts" / "p6c_run.py")
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    start = time.time()
    assert script.main([]) == 0  # 0: the run's ownership equals the timeline at every break
    paths: DataPaths = setup["paths"]
    for name in ("p6c_ownership.png", "p6c_series.png", "p6c_iou.png"):
        path = paths.cache_dir("figures") / name
        assert path.stat().st_mtime >= start - 1.0
    borders = pq.read_table(paths.cache_dir("runs", "p6c", "historical") / "borders.parquet")
    h = history_data(setup["area"], setup["places"], setup["paths"])
    rows = borders.to_pylist()
    for b, own in zip(h.timeline.breaks, h.timeline.owners, strict=True):
        at = {r["unit"]: r["owner"] for r in rows if r["t"] == b}
        assert at == {str(u): str(p) for u, p in own.items()}, b
    years = sorted({r["t"] for r in rows})
    assert years[0] == PERIOD[0]
    assert years[-1] == PERIOD[1]


P = {"rome_external_strength": 20_000.0, "rashidun_external_strength": 20_000.0}


def replays(plan: Any, suppress: list[Any], mesh: Any) -> None:
    """The changes of the counterfactual timeline replay it at every break, ownership and
    relations (active ones, between polities that exist then)."""
    tl = plan.timeline(suppress)
    hist = replay(plan.initial(), plan.changes(suppress), t0=tl.breaks[0], mesh=mesh)
    held = {p: [k for k, o in enumerate(tl.owners) if p in o.values()] for p in tl.polities()}

    def exists(p: Any, k: int) -> bool:
        return bool(held.get(p)) and held[p][0] <= k <= held[p][-1]

    for k, (b, own) in enumerate(zip(tl.breaks, tl.owners, strict=True)):
        st = hist.at(b)
        assert dict(st.owner) == dict(own), (suppress, b)
        got = {(r.kind, r.a, r.b, r.start) for r in st.relations if r.active(b)}
        want = {
            (r.kind, r.a, r.b, r.start)
            for r in plan.relations
            if r.active(b) and exists(r.a, k) and exists(r.b, k)
        }
        assert got == want, (suppress, b)


def test_every_curated_event_and_dataset_break_can_be_suppressed(setup: dict[str, Any]) -> None:
    h = history_data(setup["area"], setup["places"], setup["paths"])
    plan = h.plan(P)
    names = plan.names()
    assert {e.name for e in CURATED} <= names
    for name in sorted(names):
        replays(plan, [name], setup["area"].mesh)
    replays(plan, [NO_ARAB_CONQUEST], setup["area"].mesh)
    # no Jovian cession: Nisibis and the Transtigritane units stay Roman
    tl = plan.timeline()
    k = tl.index_at(363.0)
    ceded = [u for u in tl.units if tl.origin[k].get(u) == "Jovian's treaty 363"]
    assert len(ceded) >= 4
    cf = plan.timeline(["Jovian's treaty 363"])
    assert {str(cf.owner_at(500.0)[u]) for u in ceded} == {"polity:rome"}


def test_no_arab_conquest_runs(setup: dict[str, Any]) -> None:
    area = setup["area"]

    class NoConquest(Historical):
        def __init__(self, area: Any, *, places: Any = None) -> None:
            super().__init__(area, places=places, suppress=(NO_ARAB_CONQUEST,))

    sim = simulate(area, NoConquest, seed=1, t0=630.0, t1=660.0, places=setup["places"])
    sim.run()
    last = sim.state["polity_state"].value
    assert SASANIANS in last.active
    assert RASHIDUN not in last.polities
    assert UMAYYADS not in last.polities
    rows = [r for r in sim.recorder.rows("polity") if r["t"] == 660.0]
    pop = {r["polity"]: r["population"] for r in rows}
    assert pop[str(SASANIANS)] > 5e6


def test_the_model_takes_over_at_the_branch_point(setup: dict[str, Any]) -> None:
    """P6d: the timeline until 300, then the border model fights Shapur II's war (337-364)
    with its own peace rule (``ModelledP6d``: at the hook's end; ``Modelled``: possibly
    earlier by exhaustion, §13.1) or the historical outcome (``ModelledOutcomes``: the
    Sasanians keep what they occupied, Rome gives all back). Deterministic per seed."""
    from eranshahr.core.provenance import SourceKind
    from scenarios.sasanian_borders import Modelled, ModelledOutcomes, ModelledP6d

    def go(cls: Any, t1: float) -> Any:
        sim = simulate(setup["area"], cls, seed=3, t0=290.0, t1=t1, places=setup["places"])
        return sim.run()

    sim = go(ModelledP6d, 366.0)
    history = next(s for s in sim.systems if s.name == "borders").history
    for change, t in zip(history.changes, history.times, strict=True):
        if change is not None and t >= 300.0:
            assert change.source.kind is SourceKind.MODEL, change
    occupations = [e for e in sim.log.events if e.kind == "occupation"]
    assert occupations
    assert all(337.0 <= e.t < 364.0 for e in occupations)
    (treaty,) = [e for e in sim.log.events if e.kind == "treaty"]
    assert treaty.t == 364.0
    assert "hold rule" in treaty.summary
    assert set(treaty.caused_by) <= {e.id for e in occupations}
    again = go(ModelledP6d, 345.0)
    first = [(e.t, e.region) for e in occupations if e.t <= 345.0]
    assert first == [(e.t, e.region) for e in again.log.events if e.kind == "occupation"]

    def shapur(events: Any) -> list[Any]:  # the war's own peace (civil wars have theirs)
        return [e for e in events if e.kind == "treaty" and "Shapur II's war" in e.summary]

    tired = go(Modelled, 366.0)
    (treaty,) = shapur(tired.log.events)
    assert 337.0 < treaty.t <= 364.0
    assert not [
        e
        for e in tired.log.events
        if e.kind == "occupation" and e.t >= treaty.t and "Shapur II's war" in e.summary
    ]
    if treaty.t < 364.0:
        assert "before 364" in treaty.summary
        assert "Shapur II's war" in tired.state["wars_ended"].value

    out = go(ModelledOutcomes, 366.0)
    (treaty,) = shapur(out.log.events)
    assert "historical outcome 'b'" in treaty.summary
    state = out.state["polity_state"].value
    rome_persia = {str(ROME), str(SASANIANS)}
    assert not any(
        state.controller[u] != state.owner[u]
        and {str(state.controller[u]), str(state.owner[u])} == rome_persia
        for u in state.units.ids
    )  # every occupation of the war settled (a civil war may be going on)


def test_modelled_onset_uses_the_instance_s_branch_year(setup: dict[str, Any]) -> None:
    """Review 2026-12-17: Rome's entry units and its gateway year came from the class's
    branch (300) even when the instance branched elsewhere."""
    from scenarios.sasanian_borders import ModelledOnset, units_at

    for branch in (None, 600.0):
        sc = ModelledOnset(
            setup["area"], places=setup["places"], paths=setup["paths"], branch=branch
        )
        p = sc.border_params({})
        year = ModelledOnset.branch if branch is None else branch
        assert dict(p.gateways)[ROME] == year
        assert dict(p.entries)[ROME] == units_at(sc.history().timeline, ROME, year)
