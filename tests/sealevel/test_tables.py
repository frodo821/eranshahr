"""Per-level tables, coastline events and era-current levels (S0) on a synthetic
periodic globe of 5-degree cells."""

from pathlib import Path

import numpy as np
import pytest

from eranshahr.sealevel.currents import ERA_LEVELS, era_level, era_level_use, load_era_solution
from eranshahr.sealevel.curve import SeaLevelCurve
from eranshahr.sealevel.events import coastline_events, partition_key, step_changes
from eranshahr.sealevel.tables import (
    BedGrid,
    NodeMap,
    SeaLevelTable,
    build_table,
    land_labels,
    sea_masks,
)

D = 5.0
NY, NX = 36, 72


def _globe() -> np.ndarray:
    """Rows from 90 S, columns from 180 W. Deep ocean; continents A (cols 10-21) and B
    (cols 24-35) split by a strait (col 22-23, -20 m: a bridge below -20 m); a sea inside
    A behind a -50 m sill (detached below -50 m); a pit in B at -30 m (inland); a
    continent C across the antimeridian (cols 68-71 and 0-3)."""
    z = np.full((NY, NX), -1000.0, dtype=np.float32)
    z[6:30, 10:22] = 100.0  # A
    z[6:30, 24:36] = 100.0  # B
    z[6:30, 22:24] = -20.0  # the strait between them
    z[12:16, 12:16] = -500.0  # the sea inside A ...
    z[16:20, 13] = -50.0  # ... behind its sill ...
    z[20:30, 13] = -50.0  # ... to the ocean south of A (rows 20-29, then row 30 is ocean)
    z[16:20, 30] = -30.0  # the pit in B (rows 16-19), closed
    z[22:28, 68:72] = 200.0  # C, west part
    z[22:28, 0:4] = 200.0  # C, east part
    return z


GRID = BedGrid(_globe(), -180.0, -90.0, D)


def _nodes(block: int) -> np.ndarray:
    db = D * block
    lat = np.radians(-90.0 + (np.arange(NY // block) + 0.5) * db)
    lon = np.radians(-180.0 + (np.arange(NX // block) + 0.5) * db)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(
        -1, 3
    )


def test_masks() -> None:
    former, _d, _i = sea_masks(GRID, 0.0)
    assert former[14, 14]
    assert not former[18, 30]
    oc, de, inl = sea_masks(GRID, -25.0, former=former)
    assert oc[14, 14]
    assert inl[18, 30]
    oc, de, inl = sea_masks(GRID, -60.0, former=former)
    assert not oc[14, 14]
    assert de[14, 14]
    assert not inl[14, 14]
    assert not (oc & de).any()
    assert not (oc & inl).any()
    assert not (de & inl).any()
    assert oc[18, 6]
    assert oc[0, 0]


def test_former_seeds_make_a_marginal_sea() -> None:
    """A sea joined today by a strait the grid closes (seeded): detached, not inland."""
    pit = (-180.0 + 30.5 * D, -90.0 + 17.5 * D)
    nm = NodeMap.build(GRID, _nodes(2), 2, strip=4)
    t = build_table(GRID, nm, range(-1, 1), former_seeds=(pit,))
    node = (16 // 2) * (NX // 2) + 30 // 2
    assert t.detached[t.index(0), node] == pytest.approx(0.5)
    assert t.inland[t.index(0), node] == 0.0


def test_ocean_and_land_wrap_the_antimeridian() -> None:
    z = np.full((10, 20), 10.0, dtype=np.float32)
    z[4, :2] = -10.0  # a channel at the west edge ...
    z[4, 15:] = -10.0  # ... reaching the seed only across the antimeridian
    g = BedGrid(z, -180.0, -90.0, 18.0)  # 10 x 20 cells of 18 degrees
    seed = (-180.0 + 16.5 * 18.0, -90.0 + 4.5 * 18.0)
    oc, _d, _i = sea_masks(g, 0.0, (seed,))
    assert oc[4, 0]
    assert oc[4, 1]
    flat = BedGrid(z, -180.0, -90.0, 18.0, periodic=False)
    oc2, _d, _i = sea_masks(flat, 0.0, (seed,))
    assert not oc2[4, 0]
    land = GRID.bed >= 0
    lab, n = land_labels(land, periodic=True)
    assert lab[24, 70] == lab[24, 1]  # C is one land across the antimeridian
    lab2, n2 = land_labels(land, periodic=False)
    assert lab2[24, 70] != lab2[24, 1]
    assert n2 == n + 1


def test_node_map_shares() -> None:
    nm = NodeMap.build(GRID, _nodes(2), 2, strip=4)
    assert nm.node_of_block.shape == (NY // 2, NX // 2)
    assert np.array_equal(nm.node_of_block.ravel(), np.arange(nm.n_nodes))  # node = block
    s = nm.sums(np.ones((NY, NX), dtype=bool))
    assert np.allclose(s, nm.node_weight)
    half = np.zeros((NY, NX), dtype=bool)
    half[:, ::2] = True
    assert np.allclose(nm.sums(half) / nm.node_weight, 0.5)


@pytest.fixture(scope="module")
def table() -> SeaLevelTable:
    nm = NodeMap.build(GRID, _nodes(2), 2, strip=4)
    return build_table(GRID, nm, range(-60, 1), former_seeds=())


def test_table_shares_depth_components(table: SeaLevelTable) -> None:
    nb = NX // 2

    def node(r: int, c: int) -> int:
        return (r // 2) * nb + c // 2

    k0 = table.index(0)
    deep = node(2, 2)
    assert table.ocean[k0, deep] == pytest.approx(1.0)
    assert table.depth[k0, deep] == pytest.approx(1000.0)
    assert table.ocean[k0, node(8, 16)] == 0.0  # A's interior
    assert table.inland[k0, node(16, 30)] == pytest.approx(0.5)  # the pit (col 30 of 30-31)
    assert table.land_fraction(0)[node(16, 30)] == pytest.approx(1.0)  # is land here
    k = table.index(-60)
    assert table.detached[k, node(14, 14)] == pytest.approx(1.0)
    assert table.land_fraction(-60, detached_water=False)[node(14, 14)] == pytest.approx(1.0)
    a, b, c_w, c_e = node(8, 16), node(8, 28), node(24, 70), node(24, 2)
    # the strait (cols 22-23) is water above -20 m: A and B apart; land at or below -20 m
    assert table.component[table.index(-19), a] != table.component[table.index(-19), b]
    assert table.component[table.index(-20), a] == table.component[table.index(-20), b]
    assert table.component[k0, c_w] == table.component[k0, c_e] >= 0
    assert table.component[k0, deep] == -1
    assert len(table.seconds) == len(table.levels) == 61


def test_save_load(table: SeaLevelTable, tmp_path: Path) -> None:
    p = tmp_path / "t.npz"
    table.save(p)
    back = SeaLevelTable.load(p)
    assert np.array_equal(back.component, table.component)
    assert np.array_equal(back.ocean, table.ocean)


def test_partition_key() -> None:
    comp = np.array([5, 5, 7, -1, 7], dtype=np.int32)
    land = np.array([True, True, True, False, True])
    assert partition_key(comp, land).tolist() == [0, 0, 2, -1, 2]
    other = np.array([9, 9, 3, -1, 3], dtype=np.int32)  # same partition, other names
    assert np.array_equal(partition_key(other, land), partition_key(comp, land))


def test_step_changes_and_events(table: SeaLevelTable) -> None:
    ch = step_changes(table)
    assert ch[-20].components
    assert not ch[-21].components
    # the sill floods at -50 -> -49 m; detached -> ocean (-51 -> -50 m) is no change of land
    assert ch[-50].fractions
    assert not ch[-51].fractions
    assert not ch[-40].fractions  # nothing between -40 and -39 m
    # a curve falling from 0 to -60 m over 6000 years and rising back
    age = np.array([0.0, 3000.0, 6000.0])
    level = np.array([0.0, -60.0, 0.0])
    z = np.zeros(3)
    curve = SeaLevelCurve(age, level, z, z, z)
    ev = coastline_events(curve, table, (1950 - 6000, 1950), changes=ch)
    assert len(ev.year) == 120  # 60 steps down and 60 up
    assert int(ev.components.sum()) == 2  # once each way across -20 m
    assert ev.count()["step_changes"] == 120


def test_era_levels() -> None:
    assert ERA_LEVELS == (0.0, -50.0, -100.0, -120.0)
    got = era_level([5.0, -24.9, -25.0, -75.0, -110.0, -110.1, -140.0])
    assert got.tolist() == [0.0, 0.0, 0.0, -50.0, -100.0, -120.0, -120.0]  # ties: higher
    age = np.array([0.0, 10_000.0])
    lv = np.array([0.0, -100.0])
    z = np.zeros(2)
    use = era_level_use(SeaLevelCurve(age, lv, z, z, z), (1950 - 10_000, 1950))
    assert use.switches == 2
    assert use.max_gap_m == pytest.approx(25.0, abs=0.02)
    calls: dict[str, object] = {}

    def loader(cache_dir: Path, kind: str, inputs: object, **kw: object) -> dict[str, np.ndarray]:
        calls.update(kw, kind=kind)
        return {"phi": np.zeros(1)}

    era, _arrays = load_era_solution(
        Path("."), {}, -63.0, month=7, ell=200e3, solver={"method": "splu"}, loader=loader
    )
    assert era == -50.0
    assert calls["level"] == -50.0
    assert calls["kind"] == "solution"
