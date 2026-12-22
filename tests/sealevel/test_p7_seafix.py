"""The sea fixes of ``docs/p7-sea.md``: coastal nodes independent of the edge order, the
islet of a third node only, the line-water product, the drift-table merge checks, the
cache check of ``p7_sea.py table`` and the split-sample tally."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import p7_sea  # noqa: E402
from eranshahr.sealevel.crossings import (  # noqa: E402
    CrossingLines,
    CrossingParams,
    LineWater,
    coastal_nodes,
    line_checks,
)
from eranshahr.sealevel.drift_arcs import DriftTable  # noqa: E402
from eranshahr.sealevel.tables import SeaLevelTable  # noqa: E402


def _star_table() -> tuple[SeaLevelTable, np.ndarray]:
    """Node 0 (land) joined to nodes 1-4; only node 2 holds water. The legacy update
    keeps node 0's last edge only."""
    n = 5
    ocean = np.zeros((1, n), np.float32)
    ocean[0, 2] = 0.5  # coastal land
    zero = np.zeros((1, n), np.float32)
    comp = np.zeros((1, n), np.int32)
    t = SeaLevelTable(np.array([0]), ocean, zero, zero.copy(), zero.copy(), comp, np.zeros(1))
    edges = np.array([[0, 1], [0, 2], [0, 3], [0, 4]], dtype=np.int64)
    return t, edges


def test_coastal_nodes_do_not_depend_on_the_edge_order() -> None:
    t, e = _star_table()
    rng = np.random.default_rng(0)
    want = coastal_nodes(t, e, order_free=True)
    assert want.tolist() == [True, False, True, False, False]
    for _ in range(20):
        perm = e[rng.permutation(len(e))]
        flip = rng.random(len(e)) < 0.5
        perm[flip] = perm[flip][:, ::-1]
        assert np.array_equal(coastal_nodes(t, perm, order_free=True), want)
    # the legacy extraction loses node 0 here (its last edge has no water)
    assert not coastal_nodes(t, e)[0]
    assert coastal_nodes(t, e[[0, 2, 3, 1]])[0]


def test_new_crossing_params_keep_the_old_spec() -> None:
    p = CrossingParams(cap="time", land_max_m=150e3)
    assert "coast_nodes" not in p.spec()
    assert "islet_land" not in p.spec()
    q = CrossingParams(cap="time", land_max_m=150e3, coast_nodes="all", islet_land="foreign")
    assert q.spec()["coast_nodes"] == "all"
    assert q.spec()["islet_land"] == "foreign"
    with pytest.raises(ValueError, match="coast_nodes"):
        CrossingParams(coast_nodes="x")
    with pytest.raises(ValueError, match="islet_land"):
        CrossingParams(islet_land="x")


def _one_line(states: np.ndarray, owner: np.ndarray) -> CrossingLines:
    n = len(states)
    z = np.zeros(n, np.float32)
    return CrossingLines(
        np.array([0], np.int32), np.array([1], np.int32), np.array([n * 1000.0]),
        np.array([0, n], np.int64), np.array([1000.0]), np.arange(n, dtype=np.int64), z, z, z,
        np.zeros(n, bool), (1, n), owner.astype(np.int32),
    )  # fmt: skip


def test_an_islet_is_land_of_a_third_node_only() -> None:
    """Water, 20 km of land, water, land: an islet of 20 km. When that land is the
    start node's own (its centre offshore), ``foreign`` walks it; when it is a third
    node's, both rules reject the line."""
    states = np.array([1] * 5 + [0] * 20 + [1] * 5 + [0] * 3, np.uint8)
    lf = np.ones(3)
    own = _one_line(states, np.array([0] * 25 + [1] * 8))
    third = _one_line(states, np.array([0] * 5 + [2] * 20 + [1] * 8))
    any_p = CrossingParams()
    foreign = CrossingParams(islet_land="foreign")
    assert not line_checks(own, states, lf, any_p)["ok"][0]
    assert line_checks(own, states, lf, foreign)["ok"][0]
    assert not line_checks(third, states, lf, foreign)["ok"][0]
    assert line_checks(third, states, lf, foreign)["islet"][0] == pytest.approx(20_000.0)
    no_owner = CrossingLines(*[getattr(own, f) for f in (
        "i", "j", "length", "offset", "ds", "cell", "bed", "ex", "ey", "black_sea",
        "grid_shape")])  # fmt: skip
    with pytest.raises(ValueError, match="nearest nodes"):
        line_checks(no_owner, states, lf, foreign)


def test_line_water_round_trip(tmp_path: Path) -> None:
    levels = np.array([-2, -1, 0])
    pairs = np.array([[0, 3], [1, 2], [4, 9]])
    water = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]], bool)
    lw = LineWater(levels, pairs, water, {"kind": "t"})
    lw.save(tmp_path / "lw.npz")
    back = LineWater.load(tmp_path / "lw.npz")
    assert np.array_equal(back.water, water)
    assert np.array_equal(back.pairs, pairs)
    assert back.seen(-1).tolist() == [[0, 3], [1, 2]]
    with pytest.raises(KeyError):
        back.seen(5)


def _part(month: int, dst: np.ndarray, n_particles: int = p7_sea.N_PARTICLES,
          level: int = 0) -> DriftTable:  # fmt: skip
    src = np.array([1, 1], np.int32)
    return DriftTable(
        level, src, dst.astype(np.int32), np.array([0, 1], np.int32),
        np.array([month, month], np.int8), np.array([5, 6], np.int32),
        np.array([10, 20], np.uint8), np.array([50, 50], np.uint8),
        np.array([60, 60], np.uint8), np.array([100.0, 200.0], np.float32), n_particles,
    )  # fmt: skip


def test_merge_checks_sources_targets_particles_and_months() -> None:
    src = np.array([1, 1])
    dst = np.array([2, 3])
    ok = p7_sea.merge_parts([_part(1, dst), _part(2, dst)], src, dst, 0, [1, 2])
    assert sorted(set(ok.month.tolist())) == [1, 2]
    assert len(ok.month) == 4
    # same sources, other targets: each part's 50 % would be tallied against the
    # wrong target (review #6)
    with pytest.raises(ValueError, match="targets"):
        p7_sea.merge_parts([_part(1, dst), _part(2, np.array([2, 4]))], src, dst, 0, [1, 2])
    with pytest.raises(ValueError, match="particles"):
        p7_sea.merge_parts([_part(1, dst), _part(2, dst, 50)], src, dst, 0, [1, 2])
    with pytest.raises(ValueError, match="months"):
        p7_sea.merge_parts([_part(1, dst), _part(1, dst)], src, dst, 0, [1, 2])
    with pytest.raises(ValueError, match="level"):
        p7_sea.merge_parts([_part(1, dst), _part(2, dst, level=-50)], src, dst, 0, [1, 2])
    with pytest.raises(ValueError, match="parts for the months"):
        p7_sea.merge_parts([_part(1, dst)], src, dst, 0, [1, 2])


def test_a_cached_table_must_hold_the_months_asked_for() -> None:
    src = np.array([1, 1])
    dst = np.array([2, 3])
    t = _part(7, dst)
    p7_sea.check_cached(t, 0, src, dst, (7,))
    with pytest.raises(SystemExit, match="months"):
        p7_sea.check_cached(t, 0, src, dst, p7_sea.ALL_MONTHS)  # a 1-month table as 12
    with pytest.raises(SystemExit, match="pairs"):
        p7_sea.check_cached(t, 0, src, np.array([2, 4]), (7,))
    assert p7_sea.table_months(None) == p7_sea.ALL_MONTHS
    assert p7_sea.table_months([3, 1]) == (1, 3)
    with pytest.raises(SystemExit):
        p7_sea.table_months([1, 1])


def test_split_tally_removes_the_selection_bias() -> None:
    """Twelve months with the same true chance: the best month on the same particles is
    biased up, the held-out half is not (on average); one certain month is found."""
    rng = np.random.default_rng(1)
    n = 100
    t = rng.binomial(n, 0.2, size=(4000, 12))
    out = p7_sea.split_tally(t, n, splits=10, seed=13)
    assert out["best_same_particles"] > 0.25
    assert out["select"] > 0.25
    assert out["held_out"] == pytest.approx(0.2, abs=0.01)
    sure = np.zeros((3, 12), np.int64)
    sure[:, 4] = n
    s = p7_sea.split_tally(sure, n, splits=3)
    assert s["held_out"] == 1.0
    assert s["select"] == 1.0
    assert s["pairs_held_out_ge_0.5"] == 3.0
    again = p7_sea.split_tally(t, n, splits=10, seed=13)
    assert again == out
