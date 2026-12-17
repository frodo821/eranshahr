"""The water grid of the current correction: components, openings, coast, connectivity
(``docs/ocean-currents.md`` §3 ①②, C-3)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from eranshahr.ocean.watergrid import (
    EARTH_RADIUS,
    Boundary,
    PlanarGeometry,
    SphericalGeometry,
    build_water_grid,
)

GEO = PlanarGeometry(100.0, 100.0)

# The 7 x 5 example: one computation cell of 7 x 5 fine cells between two all-water
# cells. Both variants have the same water area (8 fine cells) and the same openings
# (row 2 on the west and east edges); in the blocked one an isthmus at column 3 splits
# the channel.
OPEN_7X5 = [
    ".......",
    ".......",
    "~~~~~~~",
    "...~...",
    ".......",
]
BLOCKED_7X5 = [
    ".......",
    ".......",
    "~~~.~~~",
    "..~.~..",
    ".......",
]


def _mask(rows: list[str]) -> np.ndarray:
    """Rows as written top (north) to bottom; ``~`` water, ``.`` land; rows northward."""
    return np.array([[ch == "~" for ch in r] for r in rows[::-1]])


def _three_cells(middle: list[str]) -> np.ndarray:
    mid = _mask(middle)
    full = np.ones_like(mid)
    return np.concatenate([full, mid, full], axis=1)


@pytest.mark.parametrize(("middle", "joined"), [(OPEN_7X5, True), (BLOCKED_7X5, False)])
def test_open_and_blocked_7x5_cells_are_distinguished(middle: list[str], joined: bool) -> None:
    g = build_water_grid(_three_cells(middle), GEO, factor=(5, 7))
    mid = g.comp_cell == 1
    assert g.area[mid].sum() == pytest.approx(8 * 100.0 * 100.0)  # same water area
    op = g.openings
    west = (g.comp_cell[op.i] == 0) & (g.comp_cell[op.j] == 1)
    east = (g.comp_cell[op.i] == 1) & (g.comp_cell[op.j] == 2)
    assert op.width[west].sum() == op.width[east].sum() == pytest.approx(100.0)
    assert np.count_nonzero(mid) == (1 if joined else 2)
    bodies = g.coarse_bodies()
    assert bool(bodies[g.comp_cell == 0][0] == bodies[g.comp_cell == 2][0]) is joined
    assert g.connectivity_preserved()


def test_area_and_widths_are_conserved() -> None:
    rng = np.random.default_rng(3)
    water = rng.random((24, 30)) < 0.6
    fine = build_water_grid(water, GEO)
    coarse = build_water_grid(water, GEO, factor=(4, 6))
    assert coarse.area.sum() == pytest.approx(fine.area.sum())
    assert coarse.area.sum() == pytest.approx(coarse.total_fine_water_area())
    # every fine water-water face is either inside a component or in exactly one opening
    assert coarse.openings.width.sum() <= fine.openings.width.sum()
    assert coarse.openings.face_length.sum() == pytest.approx(coarse.openings.width.sum())
    # the coast does not depend on the coarsening, and is never counted as an opening
    assert coarse.coast.length.sum() == pytest.approx(fine.coast.length.sum())
    assert (
        len(coarse.openings)
        == np.unique(
            np.stack([coarse.openings.i, coarse.openings.j, coarse.openings.axis]), axis=1
        ).shape[1]
    )
    assert np.all(coarse.openings.i != coarse.openings.j)


@settings(max_examples=60, deadline=None)
@given(
    arrays(bool, (12, 12)),
    st.sampled_from([(1, 1), (2, 2), (3, 4), (4, 3), (6, 6), (12, 12)]),
    st.booleans(),
)
def test_coarsening_preserves_connectivity(
    water: np.ndarray, factor: tuple[int, int], periodic: bool
) -> None:
    g = build_water_grid(water, GEO, factor=factor, boundary=Boundary(periodic_x=periodic))
    assert g.connectivity_preserved()
    assert g.area.sum() == pytest.approx(water.sum() * 1e4)


def _basins(channel: str) -> np.ndarray:
    """Two 8 x 8 basins joined by a 1-fine-cell-wide channel along row 3 crossing a
    computation-cell edge (factor 4); ``channel`` is the channel row of columns 8..15."""
    water = np.zeros((8, 24), dtype=bool)
    water[:, :8] = True
    water[:, 16:] = True
    water[3, 8:16] = [ch == "~" for ch in channel]
    return water


def test_narrow_channel_stays_open_and_closed_channel_stays_closed() -> None:
    open_ = build_water_grid(_basins("~~~~~~~~"), GEO, factor=4)
    closed = build_water_grid(_basins("~~~~.~~~"), GEO, factor=4)
    for g, joined in ((open_, True), (closed, False)):
        assert g.connectivity_preserved()
        b = g.coarse_bodies()
        west, east = g.component[0, 0], g.component[0, -1]
        assert bool(b[west] == b[east]) is joined
    # the narrow channel's openings are one fine face wide
    op = open_.openings
    channel = np.isin(op.i, np.unique(open_.component[3, 8:16]))
    assert set(op.width[channel & (op.axis == 0)]) == {100.0}


def test_periodic_x_joins_across_the_antimeridian() -> None:
    water = np.zeros((4, 8), dtype=bool)
    water[1, :2] = True
    water[1, 6:] = True
    plain = build_water_grid(water, GEO, factor=2)
    wrap = build_water_grid(water, GEO, factor=2, boundary=Boundary(periodic_x=True))
    assert np.unique(plain.coarse_bodies()).size == 2
    assert np.unique(wrap.coarse_bodies()).size == 1
    assert len(wrap.outer) == len(plain.outer) - 2  # no west/east outer faces


def test_outer_edges_are_coast_or_open() -> None:
    water = np.ones((3, 4), dtype=bool)
    g = build_water_grid(water, GEO, boundary=Boundary(west="coast", north="coast"))
    assert len(g.coast) == 3 + 4
    assert len(g.outer) == 3 + 4
    west = g.coast.normal[:, 0] == -1.0
    assert west.sum() == 3
    assert np.all(g.coast.normal[g.coast.normal[:, 1] != 0][:, 1] == 1.0)


def test_coast_normals_point_from_sea_to_land() -> None:
    water = _mask(["~~~", "~.~", "~~~"])  # a one-cell island
    g = build_water_grid(water, GEO)
    assert len(g.coast) == 4
    cells = np.unravel_index(g.coast.cell, water.shape)
    centre = np.array([1, 1])
    for k in range(4):
        r, c = cells[0][k], cells[1][k]
        to_land = np.array([centre[1] - c, centre[0] - r], dtype=float)
        assert np.allclose(g.coast.normal[k], to_land)


def test_spherical_metrics() -> None:
    geo = SphericalGeometry(40.0, 10.0, 0.25, 0.25)
    g = build_water_grid(np.ones((8, 8), dtype=bool), geo, factor=4)
    r = EARTH_RADIUS
    band = r**2 * math.radians(2.0) * (math.sin(math.radians(12.0)) - math.sin(math.radians(10.0)))
    assert g.area.sum() == pytest.approx(band, rel=1e-12)
    ns = geo.ns_face(8)
    assert ns[0] == pytest.approx(r * math.radians(0.25) * math.cos(math.radians(10.0)))
    assert geo.coarse_dy(4) == pytest.approx(r * math.radians(1.0))
    with pytest.raises(ValueError, match="pole"):
        SphericalGeometry(0.0, 89.0, 1.0, 1.0).cell_area(3)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="divide"):
        build_water_grid(np.ones((5, 5), bool), GEO, factor=2)
    with pytest.raises(ValueError, match="2-D"):
        build_water_grid(np.ones(5, bool), GEO)
    with pytest.raises(ValueError, match="coast"):
        Boundary(west="land")  # type: ignore[arg-type]
