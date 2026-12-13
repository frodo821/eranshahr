"""Historical borders as unit ownership (P6c): the majority timeline, curated events, the
changes that replay it exactly, relations, and the border metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
import shapely

from eranshahr.analysis.borders import (
    area_by_polity,
    event_timing_errors,
    first_holding_time,
    first_losing_time,
    iou_series,
    ownership_iou,
    series_by_polity,
)
from eranshahr.core.provenance import Source, SourceKind
from eranshahr.data.borders import (
    CuratedEvent,
    HistoricalPlan,
    Timeline,
    TimelineRow,
    apply_curated,
    initial_state,
    ownership_timeline,
    timeline_changes,
    timeline_relations,
    timeline_rows,
    units_in_region,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.partition import PartitionLayer
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.state.borders import (
    UNOWNED,
    AddRelation,
    EndPolity,
    FoundPolity,
    PolityRecord,
    PolityState,
    Relation,
    Suppression,
    Transfer,
    replay,
    suppress_actor,
)

SIDE = 100_000.0
H = SIDE / 2
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 20, 20)
A, B, C = (feature_id("polity", k) for k in "abc")
SW, NW, SE, NE = (feature_id("unit", k) for k in ("sw", "nw", "se", "ne"))
SRC = Source(SourceKind.HISTORICAL, "test chronicle", "fol. 1")


def quadrants() -> PartitionLayer:
    all_ = feature_id("unit", "all")
    w, e = feature_id("unit", "w"), feature_id("unit", "e")
    layer = PartitionLayer.from_mesh(MESH, all_, tol=1.0)
    layer = layer.split_face(all_, [(H, 0.0), (H, H), (H, SIDE)], ids=(w, e))
    layer = layer.split_face(w, [(0.0, H), (H, H)], ids=(NW, SW))
    return layer.split_face(e, [(H, H), (SIDE, H)], ids=(NE, SE))


UNITS = quadrants()
WEST = shapely.box(0, 0, H, SIDE)
EAST = shapely.box(H, 0, SIDE, SIDE)
QUAD = {
    SW: shapely.box(0, 0, H, H),
    NW: shapely.box(0, H, H, SIDE),
    SE: shapely.box(H, 0, SIDE, H),
    NE: shapely.box(H, H, SIDE, SIDE),
}


def rows() -> tuple[TimelineRow, ...]:
    """A holds the west 0-19; B the east 0-9, then only the south-east 10-14; A takes the
    north-east at 10; C appears in the south-east at 15."""
    return (
        TimelineRow(A, 0, 9, WEST),
        TimelineRow(A, 10, 19, shapely.union(WEST, QUAD[NE])),
        TimelineRow(B, 0, 9, EAST),
        TimelineRow(B, 10, 14, QUAD[SE]),
        TimelineRow(C, 15, 19, QUAD[SE]),
    )


def timeline(rs: tuple[TimelineRow, ...] | None = None, **kw: Any) -> Any:
    return ownership_timeline(UNITS, MESH, rows() if rs is None else rs, period=(0, 20), **kw)


def test_majority_assigns_units_at_each_break() -> None:
    tl = timeline()
    assert tl.breaks == (0.0, 10.0, 15.0)
    assert tl.end == 20.0
    assert dict(tl.owner_at(0)) == {SW: A, NW: A, SE: B, NE: B}
    assert dict(tl.owner_at(12)) == {SW: A, NW: A, SE: B, NE: A}
    assert dict(tl.owner_at(19.5)) == {SW: A, NW: A, SE: C, NE: A}
    assert tl.share[0][SW] == pytest.approx(1.0)
    assert tl.polities() == (A, B, C)
    with pytest.raises(ValueError, match="no ownership before"):
        tl.owner_at(-1)
    runs = tl.rows()
    assert [(r.unit, r.polity, r.start, r.end) for r in runs if r.unit == SE] == [
        (SE, B, 0.0, 15.0),
        (SE, C, 15.0, 20.0),
    ]


def test_minority_cover_is_unclaimed_and_ties_go_to_the_smaller_id() -> None:
    strip = shapely.box(0, 0, 0.4 * H, H)  # 40 % of SW
    tl = timeline((TimelineRow(B, 0, 19, strip),))
    assert tl.owners[0][SW] == UNOWNED
    assert tl.share[0][SW] == pytest.approx(0.6, abs=0.05)
    assert timeline((TimelineRow(B, 0, 19, strip),), min_share=0.3).owners[0][SW] == B
    tie = timeline((TimelineRow(B, 0, 19, QUAD[SW]), TimelineRow(A, 0, 19, QUAD[SW])))
    assert tie.owners[0][SW] == A
    # a node weight decides: nothing counts outside the weighted nodes
    weight = np.where(MESH.nodes[:, 0] < 0.2 * H, 1.0, 0.0)
    assert timeline((TimelineRow(B, 0, 19, strip),), weight=weight).owners[0][SW] == B
    with pytest.raises(ValueError, match="one value per node"):
        timeline(weight=np.ones(3))


def test_water_units_are_never_owned() -> None:
    wet = UNITS.with_properties(NE, {"water": 1.0})
    tl = ownership_timeline(wet, MESH, rows(), period=(0, 20))
    assert all(o[NE] == UNOWNED for o in tl.owners)
    assert tl.owners[0][SE] == B
    with pytest.raises(ValueError, match="covers no unit"):
        apply_curated(tl, [event(after=None, from_=(UNOWNED,))], wet, MESH)


@dataclass(frozen=True)
class Row:
    """A stand-in for ``CliopatriaRow``."""

    name: str
    from_year: int
    to_year: int
    geometry: Any = field(default_factory=lambda: shapely.box(0, 0, 1, 1))
    type: str = "POLITY"


def test_crosswalk_maps_drops_and_refuses_unknown_names() -> None:
    raw = [
        Row("Alpha", 0, 9),
        Row("Noise", 0, 9),
        Row("Late", 50, 60),
        Row("(x)", 0, 1, type="RELATION"),
    ]
    cw = {"Alpha": A, "Noise": None}
    (row,) = timeline_rows(raw, {**cw, "Late": B}, lambda xy: xy * 1000.0, period=(0, 20))
    assert row.polity == A
    assert row.geometry.equals(shapely.box(0, 0, 1000, 1000))
    with pytest.raises(KeyError, match="Late"):
        timeline_rows(raw, cw, lambda xy: xy)


def test_relations_from_relation_rows() -> None:
    raw = [
        Row("(Alpha nominally subject to Beta)", 0, 4, type="RELATION"),
        Row("(Alpha nominally subject to Beta)", 5, 9, type="RELATION"),
        Row("(Alliance between Beta and Alpha)", 3, 6, type="RELATION"),
        Row("(Alliance between Beta and Nobody)", 3, 6, type="RELATION"),
        Row("Alpha", 0, 9),
    ]
    rel = timeline_relations(raw, {"Alpha": A, "Beta": B})
    assert rel == (
        Relation("alliance", A, B, 3.0, 7.0),
        Relation("client", A, B, 0.0, 10.0),
    )


def event(**kw: Any) -> CuratedEvent:
    base: dict[str, Any] = {
        "name": "treaty",
        "t": 5.0,
        "until": 10.0,
        "region": QUAD[NE],
        "to": A,
        "source": SRC,
        "after": 10.0,
    }
    return CuratedEvent(**{**base, **kw})


def test_a_curated_event_overrides_the_dataset_during_its_span() -> None:
    raw = timeline()
    tl = apply_curated(raw, [event()], UNITS, MESH)
    assert tl.breaks == (0.0, 5.0, 10.0, 15.0)
    assert tl.owner_at(4)[NE] == B
    assert tl.owner_at(5)[NE] == A
    assert tl.origin[1] == {NE: "treaty"}
    assert math.isnan(tl.share[1][NE])
    assert tl.owner_at(12)[NE] == A  # the dataset again
    assert tl.origin[2] == {}
    # to=None keeps the owners from before: the dataset's 15 change undone until 18
    keep = event(name="raid", t=15.0, until=18.0, region=QUAD[SE], to=None, after=None)
    tl2 = apply_curated(raw, [keep], UNITS, MESH)
    assert tl2.owner_at(16)[SE] == B
    assert tl2.owner_at(18)[SE] == C
    rows_ = tl.rows()
    ne = [r for r in rows_ if r.unit == NE]
    assert [(r.polity, r.start, r.end, r.source.name) for r in ne] == [
        (B, 0.0, 5.0, "cliopatria"),
        (A, 5.0, 10.0, "test chronicle"),
        (A, 10.0, 20.0, "cliopatria"),
    ]
    with pytest.raises(ValueError, match="covers no unit"):
        apply_curated(raw, [event(from_=(C,))], UNITS, MESH)
    with pytest.raises(ValueError, match="outside the timeline"):
        apply_curated(raw, [event(t=25.0, until=26.0, after=None)], UNITS, MESH)
    with pytest.raises(ValueError, match="distinct names"):
        apply_curated(raw, [event(), event()], UNITS, MESH)
    with pytest.raises(ValueError, match="after"):
        event(to=None)
    assert units_in_region(UNITS, MESH, shapely.box(0, 0, SIDE, 0.6 * H)) == (SE, SW)


def test_the_changes_replay_the_timeline_exactly() -> None:
    records = {A: PolityRecord(A, {"tax_rate": 0.2})}
    relations = (Relation("client", B, A, 0.0, 12.0), Relation("alliance", A, C, 16.0))
    tl = apply_curated(timeline(), [event()], UNITS, MESH)
    changes = timeline_changes(tl, records, relations)
    init = initial_state(tl, UNITS, records, relations)
    assert set(init.polities) == {A, B}
    assert init.polities[A].properties["tax_rate"] == 0.2
    assert init.relations == (relations[0],)
    hist = replay(init, changes, t0=0.0, mesh=MESH)
    for b, own in zip(tl.breaks, tl.owners, strict=True):
        assert dict(hist.at(b).owner) == dict(own)
        assert dict(hist.at(b).controller) == dict(own)
    by_t = {c.t: c for c in changes if c.operation != "relation"}
    assert by_t[5.0].name == "treaty"
    assert by_t[5.0].source == SRC
    assert by_t[5.0].ops == (Transfer((NE,), A, "cession"),)
    # C founded with its first unit at 15, B ended there (it never holds a unit again)
    ops15 = by_t[15.0].ops
    assert isinstance(ops15[0], FoundPolity)
    assert ops15[0].record.id == C
    assert isinstance(ops15[-1], EndPolity)
    assert ops15[-1].id == B
    assert by_t[15.0].source.kind is SourceKind.HISTORICAL
    final = hist.latest
    assert B not in final.active
    assert final.polities[B].ended == 15.0
    assert C in final.active
    rel = [c for c in changes if c.operation == "relation"]
    assert [type(op) for c in rel for op in c.ops] == [AddRelation]
    assert rel[0].t == 16.0
    assert final.relations[-1] == relations[1]


def test_a_polity_that_returns_is_not_ended() -> None:
    rs = (
        TimelineRow(A, 0, 19, WEST),
        TimelineRow(B, 0, 4, EAST),
        TimelineRow(A, 5, 9, EAST),
        TimelineRow(B, 10, 19, EAST),
    )
    tl = timeline(rs)
    changes = timeline_changes(tl)
    assert not any(isinstance(op, EndPolity) for c in changes for op in c.ops)
    hist = replay(initial_state(tl, UNITS), changes, t0=0.0, mesh=MESH)
    assert B in hist.at(7).polities  # still a polity, holding nothing
    assert dict(hist.latest.owner) == dict(tl.owners[-1])


# ----------------------------------------------------------------------------- counterfactuals

RELATIONS = (Relation("client", B, A, 0.0, 30.0), Relation("alliance", A, C, 16.0))


def plan() -> HistoricalPlan:
    """The quadrant timeline with a transfer (the treaty: NE to A at 5 instead of 10) and a
    correction (the raid: C's SE at 15 is no conquest until 18)."""
    raid = event(name="raid", t=15.0, until=18.0, region=QUAD[SE], to=None, after=None)
    return HistoricalPlan(timeline(), (event(), raid), UNITS, MESH, records={}, relations=RELATIONS)


def existing(tl: Timeline, p: Any, t: float) -> bool:
    """Whether polity ``p`` exists at ``t``: between the first and the last break at which
    it holds a unit (it ends at the break after the last)."""
    held = [k for k, o in enumerate(tl.owners) if p in o.values()]
    return bool(held) and held[0] <= tl.index_at(t) <= held[-1]


def check_replay(tl: Timeline, changes: Any, relations: Any = RELATIONS) -> PolityState:
    """The replay equals the timeline's ownership at every break, and holds exactly the
    relations active then between existing polities."""
    init = initial_state(tl, UNITS, {}, relations)
    hist = replay(init, changes, t0=tl.breaks[0], mesh=MESH)
    for b, own in zip(tl.breaks, tl.owners, strict=True):
        st = hist.at(b)
        assert dict(st.owner) == dict(own), b
        got = {(r.kind, r.a, r.b, r.start) for r in st.relations if r.active(b)}
        want = {
            (r.kind, r.a, r.b, r.start)
            for r in relations
            if r.active(b) and existing(tl, r.a, b) and existing(tl, r.b, b)
        }
        assert got == want, b
    return hist.latest


def test_every_single_suppression_replays_its_counterfactual_timeline() -> None:
    pl = plan()
    names = pl.names()
    assert {"treaty", "raid", "cliopatria 10", "cliopatria 15", "cliopatria 18"} <= names
    check_replay(pl.timeline(), pl.changes())
    for name in sorted(names):
        check_replay(pl.timeline([name]), pl.changes([name]))
    for sup in (suppress_actor(C), suppress_actor(A, 3.0), Suppression(name="treaty", start=7.0)):
        check_replay(pl.timeline([sup]), pl.changes([sup]))
    with pytest.raises(ValueError, match="no border change named"):
        pl.changes(["no such thing"])


def test_a_suppressed_transfer_keeps_the_owner_and_a_suppressed_correction_is_undone() -> None:
    pl = plan()
    full = pl.timeline()
    assert full.owner_at(5)[NE] == A
    assert full.owner_at(16)[SE] == B  # the raid is no conquest
    assert full.owner_at(18)[SE] == C
    no_treaty = pl.timeline(["treaty"])
    assert all(o[NE] == B for o in no_treaty.owners)  # no later change reaches NE
    last = check_replay(no_treaty, pl.changes(["treaty"]))
    assert B in last.active  # B keeps NE, so it never ends
    assert pl.timeline(["raid"]).owner_at(15)[SE] == C  # the dataset shows again
    # a suppression from 7 comes after the treaty: nothing changes
    late = pl.timeline([Suppression(name="treaty", start=7.0)])
    assert [dict(o) for o in late.owners] == [dict(o) for o in full.owners]


def test_an_actor_suppression_removes_every_transfer_to_it() -> None:
    pl = plan()
    tl = pl.timeline([suppress_actor(C, 0.0)])
    assert all(C not in o.values() for o in tl.owners)
    changes = pl.changes([suppress_actor(C, 0.0)])
    assert not any(
        isinstance(op, FoundPolity) and op.record.id == C for c in changes for op in c.ops
    )
    last = check_replay(tl, changes)
    assert last.owner[SE] == B
    assert not any(r.b == C for r in last.relations)  # no alliance with a polity that never was


def test_relations_end_with_a_polity() -> None:
    pl = plan()
    last = check_replay(pl.timeline(), pl.changes())
    (client,) = [r for r in last.relations if r.kind == "client"]
    assert client.end == 18.0  # B ends at 18 (its last unit, SE, goes to C): 30 is cut


def test_from_is_matched_over_the_event_span() -> None:
    hold = event(name="hold", t=12.0, until=18.0, region=QUAD[SE], to=None, after=None, from_=(C,))
    tl = apply_curated(timeline(), [hold], UNITS, MESH)
    assert tl.owner_at(16)[SE] == B  # C, the owner from 15, is matched at 12 too
    assert tl.owner_at(18)[SE] == C


# ----------------------------------------------------------------------------- metrics


def test_iou_is_one_where_units_follow_the_polygons() -> None:
    tl = timeline()
    domain = shapely.box(0, 0, SIDE, SIDE)
    iou = ownership_iou(UNITS, tl.owner_at(0), rows(), 0, domain)
    assert iou == pytest.approx({A: 1.0, B: 1.0})
    shifted = (TimelineRow(A, 0, 19, shapely.box(0, 0, 0.75 * SIDE, SIDE)),)
    half = ownership_iou(UNITS, tl.owner_at(0), shifted, 0, domain)
    assert half[A] == pytest.approx(H / (0.75 * SIDE))
    assert half[B] == 0.0
    series = iou_series(UNITS, tl.owner_at, rows(), [12, 0], domain)
    assert list(series) == [0.0, 12.0]
    assert series[12.0][A] == pytest.approx(1.0)


def test_timing_and_series_metrics() -> None:
    tl = timeline()
    assert first_holding_time(tl.breaks, tl.owners, [NE], A) == 10.0
    assert first_holding_time(tl.breaks, tl.owners, [NE], C) is None
    assert first_losing_time(tl.breaks, tl.owners, [SE, NE], B) == 15.0
    assert first_losing_time(tl.breaks, tl.owners, [SE, NE], B, fraction=1.0) == 10.0
    errors = event_timing_errors({"x": 12.0, "y": None}, {"x": 10.0, "y": 3.0, "z": 1.0})
    assert errors["x"] == 2.0
    assert math.isnan(errors["y"])
    assert "z" not in errors
    borders = [
        {"t": 0.0, "unit": str(u), "owner": str(p), "controller": str(p)}
        for u, p in tl.owner_at(0).items()
    ]
    area = {str(u): 1.0 for u in UNITS.ids}
    assert area_by_polity(borders, area) == {(0.0, str(A)): 2.0, (0.0, str(B)): 2.0}
    pop = [{"t": 0.0, "polity": str(A), "population": 5.0}]
    s = series_by_polity(borders, pop, area)
    assert s[str(A)] == {"t": [0.0], "area": [2.0], "population": [5.0]}
    assert s[str(B)]["population"] == [0.0]
