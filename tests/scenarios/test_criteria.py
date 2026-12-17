"""The evaluation criteria's judgments and the war-contact audit (``scripts/criteria.py``,
``docs/evaluation-criteria.md`` §1, Z-2) and the wars' ends of the aggregations
(``scripts/p6d_onset.py``: the first of the peace, the merge and the stop; review
2026-12-18, 2). Synthetic inputs only."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import criteria as cr  # noqa: E402
from p6d_onset import war_ends, wars  # noqa: E402


def test_need_is_two_thirds() -> None:
    assert [cr.need(n) for n in (16, 32, 64, 3)] == [11, 22, 43, 2]


def test_range_bounds() -> None:
    r = cr.Range(hi=0.7, hi_strict=True)
    assert 0.69 in r
    assert 0.7 not in r
    assert float("nan") not in r
    assert 0.15 in cr.Range(hi=0.15)
    assert cr.RANGES["G-1"] == cr.Range(13.5, 54.0)
    assert cr.RANGES["G-3 largest"].hi == pytest.approx(7.8)
    assert cr.RANGES["G-4 1-101"] == cr.Range(0.07, 0.28)


def test_judge_r_rule() -> None:
    rng = cr.Range(0.0, 1.0)
    ok = cr.judge_r([0.5] * 11 + [2.0] * 5, rng)  # 11 of 16 in range
    assert (ok["judgment"], ok["in_range"]) == (cr.GO, 11)
    assert ok["near"]  # 11 is within ±2 of the 2/3 line
    edge = cr.judge_r([0.5] * 9 + [2.0] * 7, rng)  # median 0.5, 9 in range
    assert edge["judgment"] == cr.BORDER
    out = cr.judge_r([2.0] * 9 + [0.5] * 7, rng)
    assert out["judgment"] == cr.FAIL
    far = cr.judge_r([0.5] * 16, rng)
    assert far["judgment"] == cr.GO
    assert not far["near"]
    assert cr.judge_r([0.98] * 16, rng)["near"]  # the median within 5 % of the width


def test_judge_z_and_e() -> None:
    assert cr.judge_z([0] * 16)["judgment"] == cr.GO
    one = cr.judge_z([0] * 15 + [3])
    assert (one["judgment"], one["near"], one["total"]) == (cr.FAIL, True, 3)
    v = list(range(1, 11))  # p10 1.9, p90 9.1
    assert cr.judge_e(v, 5.0)["judgment"] == cr.GO
    assert cr.judge_e(v, 1.5)["judgment"] == cr.BORDER
    assert cr.judge_e(v, 11.0)["judgment"] == cr.FAIL
    assert cr.judge_e(v, 9.0)["near"]


def test_worst_and_escalate() -> None:
    go = {"judgment": cr.GO, "near": False}
    border = {"judgment": cr.BORDER, "near": True}
    c = cr.criterion("G-9", {"a": go, "b": border})
    assert (c["judgment"], c["required"], c["escalate"]) == (cr.BORDER, True, True)
    t = cr.criterion("G-4", {"a": go, "b": border})
    assert (t["required"], t["escalate"]) == (False, False)
    assert cr.criterion("G-6", {"a": cr.undecided("x"), "b": go})["judgment"] == cr.NA
    assert cr.criterion("G-5", {})["judgment"] == "D"


def test_contact_kinds() -> None:
    # units 0-1-2-3 in a row, 3-4 touch across water only, 5 a water unit next to 0 and 4
    ia = np.array([0, 1, 2, 3, 0, 4])
    ib = np.array([1, 2, 3, 4, 5, 5])
    sea = np.array([False, False, False, True, False, False])
    water = np.array([False] * 5 + [True])
    row = np.array([1, 1, 2, 3, 4, 0])
    assert cr.contact(row, {1}, {2}, ia, ib, sea) == "land"
    assert cr.contact(row, {3}, {4}, ia, ib, sea) == "water"
    assert cr.contact(row, {1}, {3}, ia, ib, sea) == "none"
    assert cr.contact(row, {1}, {7}, ia, ib, sea) == "absent"
    # regional: two camps bordering the same water unit
    assert cr.contact(row, {1}, {4}, ia, ib, water=water) == "water"
    # a gateway without units borders the holder of its entry units
    entries = {"b": (np.array([2]), {2})}
    assert cr.contact(row, {2}, {9}, ia, ib, entries={"b": (np.array([2]), {9})}) == "land"
    assert cr.contact(row, {1}, {9}, ia, ib, entries=entries) == "none"


def test_camps_with_clients() -> None:
    heads = cr.heads_at(["p:a", "p:b", "p:c"], [("p:c", "p:a", 10.0, 20.0)], 15.0)
    assert cr.camp("p:a", heads) == {"p:a", "p:c"}
    assert cr.camp("p:c", heads) == {"p:a", "p:c"}
    assert cr.heads_at(["p:a", "p:c"], [("p:c", "p:a", 10.0, 20.0)], 20.0)["p:c"] == "p:c"


@dataclass
class Ev:
    t: float
    kind: str
    summary: str
    system: str = "borders"
    region: str = "p:a|p:b"


def test_war_ends_first_of_peace_merge_stop() -> None:
    evs = [
        Ev(10, "war", "a-b war of 10: p:a against p:b until 40 (onset)"),
        Ev(14, "war_stopped", "a-b war of 10 stops: p:b is no polity of the run", "war"),
        Ev(14, "war_stopped", "a-b war of 10 stops: p:b is no polity of the run"),
        Ev(40, "treaty", "p:a and p:b make peace ending a-b war of 10: terms (collapse)"),
        Ev(20, "war", "c-d war of 20: p:c against p:d until 50 (onset)"),
        Ev(25, "treaty", "p:c and p:d make peace ending c-d war of 20: terms"),
        Ev(25, "war_stopped", "c-d war of 20 stops: p:d is no polity of the run"),
        Ev(30, "war", "e-f war of 30: p:e against p:f until 60 (onset)"),
    ]
    ends = war_ends(evs)
    assert ends["a-b war of 10"][:2] == (14.0, "stopped")
    assert ends["c-d war of 20"][:2] == (25.0, "treaty")  # a tie: the peace
    got = {n: e for n, _, _, e, _ in wars(evs)}
    assert got == {"a-b war of 10": 14.0, "c-d war of 20": 25.0, "e-f war of 30": 700.0}


def test_war_starts_marks_quiet_years() -> None:
    evs = [
        Ev(5, "war", "x-y war of 5: p:x against p:y until 35 (onset; ...)", region="p:x|p:y"),
        Ev(6, "border_change", "treaty: ..."),
        Ev(6, "war", "x-y war of 5 renewal 6: p:x against p:y until 36", region="p:x|p:y"),
    ]
    got = cr.war_starts(evs, lambda e, k: getattr(e, k))
    assert [(w.kind, w.quiet, w.a) for w in got] == [
        ("onset", True, "p:x"),
        ("renewal", False, "p:x"),
    ]


def test_g6_settled_share_of_herding_land() -> None:
    """G-6 on a toy member: a herder polity holds the herding unit to 100, a settled one
    after (``g6_diag.g6_shares``; no run records the herding nodes yet)."""
    import g6_diag as g

    years = np.arange(g.T0, g.T1 + 1)
    owner = np.zeros((len(years), 2), dtype=np.int32)
    owner[:, 0] = np.where(years <= 100, 2, 1)
    owner[:, 1] = 1
    pol: dict[str, list[object]] = {"t": [], "polity": [], "population": [], "herders": []}
    for t in years:
        for p, h in (("p:s", 0.0), ("p:h", 80.0)):
            pol["t"].append(float(t))
            pol["polity"].append(p)
            pol["population"].append(100.0)
            pol["herders"].append(h)
    m = g.Member(0, owner, ["polity:none", "p:s", "p:h"], [], pol, {}, {}, {}, {})
    out = g.g6_shares(m, np.array([10.0, 0.0]))
    assert out is not None
    assert out["a_1"] == 0.0
    assert out["a_200"] == out["a_hold"] == out["a_max"] == 1.0
    assert out["b_200"] == 1.0
    del pol["herders"]
    assert g.g6_shares(m, np.array([10.0, 0.0])) is None
