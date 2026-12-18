"""Straits and land bridges (S0): closing and bridge levels by bisection on synthetic
windows, the states per level and the agreement rule."""

import math

import numpy as np
import pytest

from eranshahr.sealevel.straits import (
    PASSAGES,
    Passage,
    Window,
    agreement,
    bridge_level,
    closing_level,
    joined_at,
    passage_threshold,
    states,
)


def _two_seas() -> np.ndarray:
    """Two deep basins (west, east) joined by a channel whose sill is at -37.5 m, with
    land (+50 m) between them north and south of the channel."""
    z = np.full((9, 21), 50.0, dtype=np.float32)
    z[:, :8] = -500.0
    z[:, 13:] = -400.0
    z[4, 8:13] = [-60.0, -45.0, -37.5, -45.0, -60.0]
    return z


def test_closing_level() -> None:
    z = _two_seas()
    t = closing_level(z, (4, 2), (4, 18))
    assert t == pytest.approx(-37.5, abs=0.011)
    assert t >= -37.5  # open just above the sill
    # two cells of one basin are joined down to the basin floor (-500 m)
    assert closing_level(z, (4, 2), (4, 3)) == pytest.approx(-500.0, abs=0.011)
    assert math.isnan(closing_level(z, (4, 2), (4, 18), hi=-100.0))  # not joined at hi


def test_bridge_level() -> None:
    z = _two_seas()
    # land north (row 0..3) and south (row 5..8) of the channel, between the basins
    b = bridge_level(z, (0, 10), (8, 10))
    assert b == pytest.approx(-37.5, abs=0.011)
    assert b <= -37.5 + 0.011
    # 8-connectivity: a diagonal land pair joins land (and blocks 4-connected sea)
    d = np.full((3, 3), -10.0, dtype=np.float32)
    d[0, 0] = d[1, 1] = d[2, 2] = 5.0
    assert bridge_level(d, (0, 0), (2, 2)) == pytest.approx(5.0, abs=0.011)


def test_passage_threshold_and_states() -> None:
    z = _two_seas()
    win = Window(z, 10.0, 20.0, 1.0)
    strait = Passage("test", "strait", (10.0, 20.0, 31.0, 29.0), (10.0, 20.0, 12.0, 29.0),
                     (28.0, 20.0, 31.0, 29.0), (-40.0, -35.0))  # fmt: skip
    th = passage_threshold(strait, win)
    assert th.level == pytest.approx(-37.5, abs=0.011)
    assert th.probe_a_elev == -500.0
    assert th.probe_b_elev == -400.0
    assert agreement(th.level, strait.reference) == "agree"
    assert states("strait", th.level, [-40, -37, 0]) == [False, True, True]
    assert states("bridge", -37.5, [-40, -37, 0]) == [True, False, False]
    assert not joined_at("strait", math.nan, 0.0)
    with pytest.raises(ValueError, match="outside"):
        win.cells((0.0, 0.0, 1.0, 1.0))


def test_agreement_rule() -> None:
    assert agreement(-45.0, (-50.0, -40.0)) == "agree"
    assert agreement(-31.0, (-50.0, -40.0)) == "near"
    assert agreement(-20.0, (-50.0, -40.0)) == "disagree"
    assert agreement(-200.0, (-math.inf, -140.0)) == "agree"
    assert agreement(math.nan, (-50.0, -40.0)) == "disagree"
    assert agreement(-45.0, None) == "no reference"


def test_passages_are_well_formed() -> None:
    names = [p.name for p in PASSAGES]
    assert len(set(names)) == len(names)
    for p in PASSAGES:
        w, s, e, n = p.box
        for a in (p.probe_a, p.probe_b):
            assert w <= a[0] < a[2] <= e, p.name
            assert s <= a[1] < a[3] <= n, p.name
    kinds = {p.kind for p in PASSAGES}
    assert kinds == {"strait", "bridge"}
    required = ("Doggerland", "Sahul", "Sunda", "Beringia", "Bab el-Mandeb", "Lombok", "Bosporus")
    for word in required:
        assert any(word in n for n in names), word
