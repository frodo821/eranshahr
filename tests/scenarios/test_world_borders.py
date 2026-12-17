"""The global historical mode (G5) on the real data: the units, the Cliopatria timeline of
0-200 CE (every name mapped, the curated events covering units, the replay exact at every
break) and a few years of the run with polities on top of the economy; the model mode
(G6): the capitals at the branch and the Antonine plague on the timeline's Rome."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.data


def test_world_units_and_timeline() -> None:
    from eranshahr.state.borders import UNOWNED, replay
    from scenarios.world import world_inputs
    from scenarios.world_borders import CURATED, HAN, XIN, crosswalk, world_history

    inp = world_inputs()
    h = world_history(inp)
    u = h.units
    land = [f for f in u.ids if not u.properties(f).get("water")]
    assert 1_500 < len(land) < 4_000  # docs/global.md §4.5: 2,000-4,000 expected
    assert sorted(np.unique(u.labels).tolist()) == list(range(len(u.ids)))
    assert set(crosswalk(h.cliopatria)) >= {r.name for r in h.cliopatria if r.type != "RELATION"}
    tl = h.timeline
    assert tl.breaks[0] == 0.0
    # the curated events act: no Xin before 9 or from 23, the Han hold China then
    for t in (6.0, 23.0, 25.0):
        own = tl.owner_at(t)
        assert XIN not in set(own.values())
        assert sum(p == HAN for p in own.values()) > 30
    assert sum(p == XIN for p in tl.owner_at(10.0).values()) > 30
    names = set(tl.events)
    assert {e.name for e in CURATED} <= names
    # replay of the changes reproduces the timeline at every break
    plan = h.plan_base
    hist = replay(plan.initial(), plan.changes(), t0=tl.breaks[0], mesh=inp.area.mesh)
    for k, t in enumerate(tl.breaks):
        assert dict(hist.at(t).owner) == dict(tl.owners[k])
    # water is never owned; the large polities are there at 1 CE
    for f in u.ids:
        if u.properties(f).get("water"):
            assert all(o[f] == UNOWNED for o in tl.owners)
    # the Protectorate of the Western Regions is a client of the Han (curated, from 123)
    from scenarios.world_borders import WESTERN_REGIONS

    assert any(r.kind == "client" and r.a == WESTERN_REGIONS and r.b == HAN for r in h.relations)
    held = {str(p) for p in tl.owner_at(1.0).values()}
    for p in ("polity:roman_empire", "polity:han_dynasty", "polity:parthian_empire"):
        assert p in held


def test_world_historical_short_run() -> None:
    from scenarios.world import simulate, world_inputs
    from scenarios.world_borders import WorldHistorical

    inp = world_inputs()
    sim = simulate(inp, WorldHistorical, t0=0.0, t1=2.0)
    sim.run()
    rows = sim.recorder.rows("polity")
    rome = [r for r in rows if r["polity"] == "polity:roman_empire"]
    assert rome
    assert 1e7 < rome[-1]["population"] < 2e8
    owners = {r["owner"] for r in sim.recorder.rows("borders")}
    assert "polity:none" in owners


def test_antonine_plague_shock() -> None:
    from eranshahr.core.uncertain import Uniform
    from scenarios.world_borders import ANTONINE_SPAN, ROME, WorldHistorical, antonine_plague

    shock = antonine_plague(0.15)
    years = ANTONINE_SPAN[1] - ANTONINE_SPAN[0]
    assert (1 - shock.rate) ** years == pytest.approx(0.85)
    assert shock.polities == (ROME,)
    prior = WorldHistorical.params["antonine_mortality"]
    assert isinstance(prior, Uniform)
    sp = WorldHistorical(None).system_params({"antonine_mortality": 0.1})
    assert [s.name for s in sp["demography"].shocks] == ["Antonine plague"]
    sp = WorldHistorical(None).system_params({"antonine_mortality": 0.0})
    assert sp["demography"].shocks == ()


def test_world_modelled_short_run() -> None:
    """G6: the timeline until the branch, then the model (a few years): the replay is
    exact at the branch, no external strength is accepted, the model's tables are there."""
    import dataclasses

    from scenarios.world import simulate, world_inputs
    from scenarios.world_model import WorldModelled

    inp = world_inputs()
    sim = simulate(inp, WorldModelled, t0=0.0, t1=4.0)
    sim.run()
    assert sim.recorder.rows("war_onset")  # pairs at peace are scored from the branch
    own = {r["unit"]: r["owner"] for r in sim.recorder.rows("borders") if r["t"] == 1.0}
    hist = WorldModelled(inp).history().timeline.owner_at(1.0)
    assert own == {str(u): str(o) for u, o in hist.items()}
    bad = dataclasses.replace(WorldModelled.model_params, whole_polity_shares=True)
    with pytest.raises(ValueError, match="closed"):
        WorldModelled(inp, model=bad).border_params(None)  # type: ignore[arg-type]
    # the listed capitals are taken up at the branch where the polity holds the seat's
    # unit; elsewhere skipped, and the polity takes its most populous unit
    seats = WorldModelled(inp).capital_units()
    at = {
        e.region: e.summary
        for e in sim.log.query(kind="capital")
        if e.t == 1.0 and "most populous" not in e.summary
    }
    skipped = {e.region for e in sim.log.query(kind="capital_skipped") if e.t == 1.0}
    for pol, u in seats.items():
        assert (str(pol) in skipped) != (hist[u] == pol)
        if hist[u] == pol:
            assert f"at {u} " in at[str(pol)]
    assert skipped == {
        "polity:goguryeo",
        "polity:thracian_kingdom",
        "polity:kingdom_of_axum",
        "polity:hadhramaut",
        "polity:early_pandyas",
    }


def test_world_capitals_table() -> None:
    """One seat per polity, in range, each with a source; resolved to land units, those
    of the large polities held by them at the branch; ``capitals=()`` adds none."""
    from scenarios.world import world_inputs
    from scenarios.world_model import BRANCH, WORLD_CAPITALS, WorldModelled

    polities = [c.polity for c in WORLD_CAPITALS]
    assert len(set(polities)) == len(polities)
    for c in WORLD_CAPITALS:
        assert str(c.polity).startswith("polity:")
        assert -180 <= c.lon <= 180
        assert -90 <= c.lat <= 90
        assert c.source
    inp = world_inputs()
    w = WorldModelled(inp)
    seats = w.capital_units()
    units = w.history().units
    own = w.history().timeline.owner_at(BRANCH)
    assert set(seats) == set(polities)
    for u in seats.values():
        assert not units.properties(u).get("water")
    for slug in (
        "roman_empire",
        "han_dynasty",
        "parthian_empire",
        "xiongnu",
        "satavahana_dynasty",
        "indo_scythians",
        "yuezhi",
        "kingdom_of_armenia",
    ):
        pol = f"polity:{slug}"
        assert str(own[seats[pol]]) == pol  # type: ignore[index]
    m = w.border_params(None)  # type: ignore[arg-type]
    assert {(p, u) for p, u, _ in m.capitals} == set(seats.items())
    assert {t for _, _, t in m.capitals} == {BRANCH}
    assert WorldModelled(inp, capitals=()).border_params(None).capitals == ()  # type: ignore[arg-type]


def test_world_modelled_plague_on_the_timeline() -> None:
    """The Antonine plague of the model mode strikes the timeline's Roman Empire of 165
    (fixed nodes); ``plague="model"`` keeps G5's rule (the model's Rome); G5 unchanged."""
    from scenarios.world import world_inputs
    from scenarios.world_borders import ROME, WorldHistorical
    from scenarios.world_model import PLAGUE_MAP_YEAR, WorldModelled, timeline_nodes

    inp = world_inputs()
    p = {"antonine_mortality": 0.1}
    w = WorldModelled(inp)
    (shock,) = w.system_params(p)["demography"].shocks
    h = w.history()
    nodes = timeline_nodes(h.units, h.timeline, ROME, PLAGUE_MAP_YEAR)
    assert shock.polities == ()
    assert shock.nodes == tuple(nodes.tolist())
    rome = [u for u, o in h.timeline.owner_at(165.0).items() if o == ROME]
    assert len(nodes) == sum(len(h.units.nodes_of(u)) for u in rome) > 100
    (old,) = WorldModelled(inp, plague="model").system_params(p)["demography"].shocks
    assert old.polities == (ROME,)
    assert old.nodes == ()
    assert old.rate == shock.rate
    (g5,) = WorldHistorical(inp).system_params(p)["demography"].shocks
    assert g5 == old
    with pytest.raises(ValueError, match="plague"):
        WorldModelled(inp, plague="nowhere")


def test_world_inputs_respect_explicit_paths(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The default inputs, then another data root in the same process: not the cached
    inputs (docs/p6-borders.md §13.26 4; the review's reproduction)."""
    from scenarios import world

    monkeypatch.setattr(world, "_INPUTS", {})
    original = world.world_inputs()
    from eranshahr.data import DataPaths

    custom = DataPaths.under(tmp_path / "other")

    def missing(config, paths, **kw):  # type: ignore[no-untyped-def]
        assert paths == custom
        raise FileNotFoundError(str(paths.raw))

    monkeypatch.setattr(world, "build_world_area", missing)
    assert original is world.world_inputs()
    with pytest.raises(FileNotFoundError, match="other/raw"):
        world.world_inputs(paths=custom)
