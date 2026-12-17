"""G-6' v1.1 (``scripts/g6_cession.py``, ``docs/evaluation-criteria.md`` §6): the events
are the units an interstate peace ceded (the ``cessions`` table), not the year-end owners;
a unit lost again in the peace's year counts (held 0 years); a re-acquisition is a new
event; civil wars and acquisitions after year 150 do not count; settled receivers only.
Synthetic inputs only."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import g6_cession as gc  # noqa: E402
import g6_diag as gd  # noqa: E402

A, B, C = "polity:a", "polity:b", "polity:c"
UNITS = ["unit:0", "unit:1", "unit:2", "unit:3"]


def geo() -> gd.Geo:
    xyz = np.tile([1.0, 0.0, 0.0], (len(UNITS), 1))
    return gd.Geo(UNITS, {u: k for k, u in enumerate(UNITS)}, np.full(4, 50.0), xyz, {})


def member() -> gd.Member:
    codes = [A, B, C, gd.NONE]
    owner = np.full((gd.YEARS, len(UNITS)), 1, dtype=np.int32)  # B holds all
    owner[:, 3] = 2  # unit 3: C's
    owner[10:, 0] = 0  # ceded to A at 10, kept to the end
    owner[20:50, 1] = 0  # unit 1: ceded at 10 but B's again by the year's end; ceded at 20,
    # held 30 years
    owner[30:, 2] = 0  # unit 2 (no herding land): ceded at 30, kept
    owner[160:, 3] = 0  # unit 3: ceded at 160 (too late)
    war = "a-b war of 5"
    events = [
        {"t": 5.0, "kind": "war", "summary": f"{war}: {A} against {B} (onset) until 40",
         "causes": []},
        {"t": 30.0, "kind": "treaty", "summary": f"peace ending {war}: 3 units ceded",
         "causes": []},
        {"t": 150.0, "kind": "war", "summary": f"a-c war of 150: {A} against {C} (onset) until 170",
         "causes": []},
        {"t": 160.0, "kind": "treaty", "summary": "peace ending a-c war of 150: 1 unit ceded",
         "causes": []},
        {"t": 60.0, "kind": "secession", "summary": f"2 units of {A} secede as {C} (x)",
         "causes": []},
    ]  # fmt: skip
    ces: dict[str, list[Any]] = {
        "t": [10.0, 10.0, 20.0, 30.0, 160.0, 70.0],
        "war": [war, war, war, war, "a-c war of 150", f"civil war {C}"],
        "unit": ["unit:0", "unit:1", "unit:1", "unit:2", "unit:3", "unit:0"],
        "owner_before": [B, B, B, B, C, C],
        "owner_after": [A, A, A, A, A, A],
        "event": [1, 1, 2, 3, 4, 5],
    }
    pol: dict[str, list[Any]] = {"t": [], "polity": [], "population": [], "herding": [],
                            "soldiers": []}  # fmt: skip
    for t in range(gd.YEARS):
        for p, h in ((A, 0.1), (B, 0.9), (C, 0.2)):
            pol["t"].append(float(t))
            pol["polity"].append(p)
            pol["population"].append(100.0)
            pol["herding"].append(100.0 * h)
            pol["soldiers"].append(1.0)
    return gd.Member(0, owner, codes, events, pol, ces, {}, {}, {})


HERD = np.array([100.0, 100.0, 0.0, 100.0])


def test_the_events_come_from_the_peaces_not_the_owners() -> None:
    es = gc.acquisitions(member(), HERD, geo())
    assert [(e.t, e.unit, e.held) for e in es] == [(10, 0, 191), (10, 1, 0), (20, 1, 30),
                                                    (30, 2, 171), (160, 3, 41)]  # fmt: skip
    assert es[1].held == 0  # lost again in the peace's year: counted, held 0 years
    assert all(e.receiver == A for e in es)  # the civil war's cession is not an event


def test_g6_prime_is_the_share_held_50_years() -> None:
    es = gc.acquisitions(member(), HERD, geo())
    tg = gc.targets(es)
    assert [e.t for e in tg] == [10, 10, 20, 30]  # not after 150
    # herding land: unit 0 kept (100), unit 1 twice lost (0 and 30 years)
    assert gc.retention(tg, 50) == pytest.approx(100.0 / 300.0)
    assert gc.retention(tg, 25) == pytest.approx(200.0 / 300.0)
    assert gc.retention(gc.settled_events(tg), 50, "land_km2") == 1.0
    row = gc.g6_prime_member(es)
    assert row["gap_50y"] == pytest.approx(1 / 3 - 1.0)


def test_undetermined_events_are_not_failures() -> None:
    e = gc.acquisitions(member(), HERD, geo())[0]
    late = replace(e, held=20, open=True)
    assert gc.kept(late, 50) is None
    assert gc.retention([late], 50) != gc.retention([late], 50)  # NaN: no determined event
    assert gc.kept(replace(e, held=20, open=False), 50) is False


def test_a_herding_receiver_is_not_counted() -> None:
    m = member()
    pol, herd = m.polity["polity"], m.polity["herding"]
    m.polity["herding"] = [90.0 if p == A else h for p, h in zip(pol, herd, strict=True)]
    assert gc.targets(gc.acquisitions(m, HERD, geo())) == []
