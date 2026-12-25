"""p7-fix2 (docs/p7-fix2.md, review §3.1): the Near-East crop persons count the farm persons
(the labour the production uses), not every person; the winter crops are counted apart."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import p7_swida  # noqa: E402


def test_the_farm_share_is_the_productions() -> None:
    """P7 has no cities (``simulate``: ``features={}``), so the farm labour is ``(1 -
    rural_nonfarm)`` of the people, as ``ProductionSystem`` sets ``farm``."""
    from eranshahr.engine.system import param
    from eranshahr.systems.production import ProductionParams

    basis = p7_swida.labour_basis("acct-h")
    assert basis["farm_share"] == pytest.approx(1.0 - float(param(ProductionParams.rural_nonfarm)))
    assert basis["farm_share"] == pytest.approx(0.9)
    assert set(basis["winter"]) == {"rain", "stream", "canal", "qanat"}


def _run(tmp: Path, names: list[str]) -> tuple[Path, dict[str, Any]]:
    """Three nodes, two in the Near-East box; 4 trace years; a snapshot at -2200."""
    run = tmp / "r"
    (run / "run").mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"variant": "acct-h"}))
    t = np.array([-6750.0, -6725.0, -6700.0, -2200.0])
    pop = np.tile([6000.0, 6000.0, 1e6], (4, 1))
    crop = np.array([[0.7, 0.7, 0.9], [0.85, 0.85, 0.9], [0.9, 0.9, 0.9], [0.95, 0.95, 0.9]])
    np.savez(run / "trace.npz", t=t, population=pop, crop_share=crop)
    sh = np.zeros((3, len(names)))
    sh[:, names.index("rain")] = 0.5  # winter
    sh[:, names.index("millet")] = 0.25  # summer
    np.savez(
        run / "run" / "snapshots.npz",
        **{
            "population@-2200.0": pop[3],
            "labour_shares@-2200.0": sh,
            "population.times": np.array([-2200.0]),
            "labour_shares.times": np.array([-2200.0]),
        },
    )
    g = {"lat": np.array([34.0, 35.0, 0.0]), "lon": np.array([40.0, 41.0, 0.0]), "n": 3}
    return run, g


def test_near_east_counts_farm_persons_and_the_winter_crops_apart(tmp_path: Path) -> None:
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    run, g = _run(tmp_path, names)
    ne = p7_swida.near_east_metrics(run, g)
    # registered basis (every person): 0.85 x 12,000 = 10,200 at -6725 (take-off there)
    assert ne["takeoff_all_persons"] == -6725.0
    assert ne["crop_persons_all_persons@-6500"] == pytest.approx(0.9 * 12000)  # at -6700
    # the farm persons: 9,180 at -6725 and 9,720 at -6700 (< 1e4), 10,260 at -2200
    assert ne["farm_share"] == pytest.approx(0.9)
    assert ne["takeoff"] == -2200.0
    assert ne["crop_persons@-2200"] == pytest.approx(0.95 * 0.9 * 12000)
    # the winter crops alone at the snapshot: 0.5 x 0.9 x 12,000
    assert ne["winter_crop_persons@-2200"] == pytest.approx(0.5 * 0.9 * 12000)
    assert "winter_crop_persons@-200" not in ne  # no snapshot there


def test_rejudge_replaces_only_the_near_east_section() -> None:
    import p7_fix2

    prereg = {"F": ("modal-a", "near_east/takeoff", -6775.0, -6675.0),
              "N": ("modal-b", "near_east/takeoff", -6600.0, 0.0),
              "W": ("modal-a", "swida/-200/world_pop", 0.0, 1.0)}  # fmt: skip
    old = {"x-modal-a": {"near_east": {"takeoff": -6725.0}, "swida": {}}}
    ne = {"x-modal-a": {"takeoff": -6700.0}, "x-modal-b": {"takeoff": None}}
    out = p7_fix2.rejudge(prereg, old, ne, ("/takeoff",))
    assert set(out) == {"F", "N"}  # only the near_east bands
    assert out["F"]["value"] == -6700.0
    assert out["F"]["pass"] is True
    assert out["N"]["pass"] is True  # a run only in the recomputed file
    assert old["x-modal-a"]["near_east"]["takeoff"] == -6725.0  # the input is not changed
