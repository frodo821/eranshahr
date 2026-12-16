"""The treaties' transfers in ``scripts/p6d_dist_analysis.py`` on a stored P6d ensemble
(review 2026-12-17; marker ``data``: needs the cached ``p6d_weary3_dist`` runs, written
before the ``cessions`` table, so the transfers are reconstructed)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eranshahr.analysis import Ensemble
from eranshahr.data import DataPaths

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def member() -> tuple[Any, dict[str, int]]:
    folder = DataPaths.default().cache_dir(
        "runs", "p6d_weary3_dist", "modelledonsetwearyfulltraced", "12ddf1a52de5"
    )
    if not (folder / "manifest.json").is_file():
        pytest.skip("needs the cached P6d §13.24 ensemble")
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from p6d_dist_analysis import load_member
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    ens = Ensemble.open(folder)
    units = sorted(set(ens.table(48, "borders")["unit"].to_pylist()))
    codes: dict[str, int] = {}
    return load_member(ens, 48, units, codes), codes


@pytest.mark.parametrize(
    ("war", "to", "n"),
    [("rome-sasanian war of 598", "polity:rome", 30), ("Arab conquest", "polity:rashidun", 5)],
)
def test_a_treaty_s_gains_are_all_its_owner_changes(
    member: tuple[Any, dict[str, int]], war: str, to: str, n: int
) -> None:
    """Seed 48: the peace of 599 gave Rome 30 units (counted 20: the event's region keeps
    20 ids) and the Arab conquest's peace of 633 the Rashidun 5 (counted 0)."""
    m, codes = member
    assert m.cessions == "reconstructed"
    w = next(w for w in m.wars if w.name == war)
    k = int(w.end - m.years[0])
    gained = (m.owner[k] == codes[to]) & (m.owner[k - 1] != codes[to])
    assert w.moved.get(to, 0) == int(np.sum(gained)) == n
    assert w.people.get(to, 0.0) > 0
