"""The 15" walk table (``sealevel.walk``, ``docs/p7-fix.md`` §3) on synthetic beds."""

from __future__ import annotations

import numpy as np
import pytest

from eranshahr.sealevel.walk import (
    FINE,
    ArcCells,
    Bed15,
    WalkTable,
    arc_cells,
    hop_pairs,
    walk_components,
    wet_gaps,
)

LEVELS = list(range(-140, 11))
TILE = 15 * FINE


def _bed(channel_bed: float = -50.0, *, inland: bool = False) -> Bed15:
    """Land at +100 m everywhere but a channel 10.00-10.05°E (12 cells) in the tile at
    0-15°E, 0-15°N; ``inland``: the channel is an inland basin of the 60" tables."""

    def tile(lo: int, la: int) -> np.ndarray:
        a = np.full((TILE, TILE), 100.0, dtype=np.float32)
        if (lo, la) == (0, 0):
            a[:, 10 * FINE : 10 * FINE + 12] = channel_bed
        return a

    mask = np.zeros((180 * 60, 360 * 60), dtype=bool)
    if inland:
        c = (180 + 10) * 60
        mask[:, c : c + 3] = True
    return Bed15(tile, mask)


def test_channel_between_land_is_wet_above_its_bed() -> None:
    cells = arc_cells(_bed(), (9.8, 5.0), (10.3, 5.0))
    gaps = wet_gaps(cells, LEVELS)
    wet = [lv for lv, g in zip(LEVELS, gaps, strict=True) if g > 0]
    assert wet == list(range(-49, 11))  # water where bed (-50) < L
    # 12 cells of 15" at 5°N: 0.05° of longitude
    expect = np.radians(0.05) * 6_371_007.18 * np.cos(np.radians(5.0))
    assert gaps[LEVELS.index(0)] == pytest.approx(expect, rel=1e-3)
    # the ends' own water does not count: from inside the channel there is no land before
    start_in_water = wet_gaps(arc_cells(_bed(), (10.02, 5.0), (10.3, 5.0)), LEVELS)
    assert not start_in_water.any()


def test_inland_basins_are_land_and_dry_land_is_dry() -> None:
    gaps = wet_gaps(arc_cells(_bed(inland=True), (9.8, 5.0), (10.3, 5.0)), LEVELS)
    assert not gaps.any()
    assert not wet_gaps(arc_cells(_bed(), (11.0, 5.0), (11.8, 5.3)), LEVELS).any()


def test_wet_gaps_intervals() -> None:
    """A cell is wet for eff < L <= min(max before, max after) (module docstring)."""
    cells = ArcCells(np.array([5.0, -3.0, 1.5, -20.0, 0.0]), np.ones(5))
    gaps = wet_gaps(cells, LEVELS)
    by = dict(zip(LEVELS, gaps, strict=True))
    # -3 (5 before, 1.5 after): wet -2..1; -20 (5 before, 0 after): wet -19..0;
    # 1.5 (5 before, 0 after): min 0 < 1.5, never wet
    assert by[-19] == 1.0
    assert by[-2] == 2.0
    assert by[0] == 2.0
    assert by[1] == 1.0
    # at 2 only the first cell is land: the water after it runs past the midpoint (2.5)
    # to the far end, so all of it counts (the far node is centred at sea)
    assert by[2] == 4.0
    assert by[6] == 5.0  # no land at all: the whole arc


def test_end_water_counts_only_past_the_midpoint() -> None:
    """Version 2 (``docs/p7-fix.md`` §3.2): an end's water is its own coast while land
    comes before the arc's midpoint; past it, it is sea between the nodes."""
    by = dict(
        zip(
            LEVELS,
            wet_gaps(ArcCells(np.array([-5.0, 10.0, 10.0, 10.0]), np.ones(4)), LEVELS),
            strict=True,
        )
    )
    assert by[0] == 0.0  # 1 m of the end's own water, land from 1 m (< mid 2 m)
    by = dict(
        zip(
            LEVELS,
            wet_gaps(
                ArcCells(
                    np.array([10.0, -5.0, -5.0, -5.0, 10.0]), np.array([1.0, 1.0, 1.0, 1.0, 0.0])
                ),
                LEVELS,
            ),
            strict=True,
        )
    )
    # the last stretch is a vertex pass (0 m): the arc ends at sea 3 m long from 1 m,
    # past the midpoint (2 m): wet with the 3 m
    assert by[0] == 3.0
    assert by[-6] == 0.0
    # through a real strait to a node centred at sea (the Gibraltar case): land then
    # 30 cells of water to the end
    cells = arc_cells(_bed(), (9.99, 5.0), (10.04, 5.0))
    g = wet_gaps(cells, LEVELS)
    assert g[LEVELS.index(0)] > 0.0


def test_hop_pairs_and_components() -> None:
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    pairs = hop_pairs(edges, 4, rings=2)
    assert pairs.tolist() == [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]]
    land = np.array([True, True, True, False])
    comp = walk_components(4, edges, np.array([True, False, True]), land)
    assert comp.tolist() == [0, 0, 2, -1]


def test_table_lookups() -> None:
    pairs = np.array([[0, 1], [0, 2], [1, 2]])
    gap = np.zeros((2, 3), dtype=np.float32)
    gap[1, 2] = 500.0
    wt = WalkTable(
        np.array([0, 1]),
        pairs,
        np.array([True, False, True]),
        gap,
        np.zeros((2, 3), dtype=np.int32),
    )
    assert wt.wet_lookup(1, np.array([2, 0]), np.array([1, 1])).tolist() == [True, False]
    assert not wt.wet_lookup(0, np.array([2]), np.array([1])).any()
    land = np.ones(3, dtype=bool)
    p, g = wt.strait_arcs(1, land, np.zeros((0, 2), dtype=np.int64))
    assert p.tolist() == [[1, 2]]
    assert g.tolist() == [500.0]
    p, _g = wt.strait_arcs(1, land, np.array([[2, 1]]))
    assert len(p) == 0


def test_walk_components_refine_the_s0_components() -> None:
    """Version 3: a dry edge joins only nodes of one S0 component (a node holding both
    shores of a strait goes with the shore S0 gives it)."""
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    land = np.ones(4, dtype=bool)
    dry = np.ones(3, dtype=bool)
    assert walk_components(4, edges, dry, land).tolist() == [0, 0, 0, 0]
    s0 = np.array([0, 0, 0, 3])  # node 3 is another land in S0
    assert walk_components(4, edges, dry, land, s0).tolist() == [0, 0, 0, 3]
    # never coarser than S0: a wet edge still splits one S0 component
    assert walk_components(4, edges, np.array([True, False, True]), land, s0).tolist() == [
        0,
        0,
        2,
        3,
    ]
