"""The observable pre-check (``scripts/prereg_check.py``, ``docs/p7-procedure.md``): a band
whose metric needs a name the variant does not record is ``missing``."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import prereg_check  # noqa: E402


def _run(tmp: Path, names: tuple[str, ...], year: float = -7199.0) -> Path:
    (tmp / "run").mkdir(parents=True)
    np.save(tmp / "mass.npy", np.ones(4))
    arrays: dict[str, Any] = {f"{n}@{year:.1f}": np.arange(4.0) for n in names}
    np.savez(tmp / "run" / "snapshots.npz", **arrays)
    return tmp


def _metrics(run: Path) -> dict[str, Any]:
    """A stage's metrics in the style of p7_swida: values only where the names exist."""
    snap = np.load(run / "run" / "snapshots.npz")
    out: dict[str, Any] = {"pop": float(snap["population@-200.0"].sum())}
    if "land_work_share@-200.0" in snap:
        out["a"] = float(np.median(snap["land_work_share@-200.0"]))
    v = snap["population@-200.0"]
    out["rare"] = float(v[v > 100].sum()) if (v > 100).any() else None
    return out


BANDS = {"P": ("modal-x", "pop", 0.0, 1.0), "W": ("modal-x", "a", 0.0, 1.0),
         "R": ("modal-x", "rare", 0.0, 1.0)}  # fmt: skip


def test_missing_name_is_caught(tmp_path: Path) -> None:
    run = _run(tmp_path, ("population",))
    res = prereg_check.judge_run(BANDS, _metrics, run)
    assert res["P"]["status"] == "ok"  # population@-200 is answered by the window's year
    assert res["W"]["status"] == "missing"
    assert res["W"]["not_recorded"] == ["land_work_share"]
    assert res["R"]["status"] == "empty"  # no value from the short window's state alone


def test_recorded_name_is_ok(tmp_path: Path) -> None:
    run = _run(tmp_path, ("population", "land_work_share"))
    res = prereg_check.judge_run(BANDS, _metrics, run)
    assert res["W"]["status"] == "ok"
    assert res["R"]["status"] == "empty"
    none_ok = prereg_check.judge_run(BANDS, _metrics, run, ("rare",))
    assert none_ok["R"]["status"] == "ok"


def test_error_and_np_load_restored(tmp_path: Path) -> None:
    run = _run(tmp_path, ())
    real = np.load
    res = prereg_check.judge_run(BANDS, _metrics, run)
    assert {r["status"] for r in res.values()} == {"error"}
    assert np.load is real


def test_check_groups_by_variant_and_maps(tmp_path: Path) -> None:
    runs = {"x": _run(tmp_path / "x", ("population",)),
            "x-snap": _run(tmp_path / "s", ("population", "land_work_share"))}  # fmt: skip

    class Mod:
        __name__ = "fake"
        PREREG = BANDS
        PRECHECK_NONE_OK = ("rare",)

        @staticmethod
        def run_metrics(run: Path) -> dict[str, Any]:
            return _metrics(run)

    def runner(v: str, name: str, t0: float, years: int) -> Path:
        assert name == f"pre-{v}"
        return runs[v]

    res = prereg_check.check(Mod, "pre", -400.0, 3, {}, runner)
    assert res["not_ok"] == ["W"]
    res = prereg_check.check(Mod, "pre", -400.0, 3, {"modal-x": "x-snap"}, runner)
    assert res["not_ok"] == []


@pytest.mark.parametrize("module", ["p7_swida", "p7_fix1"])
def test_stage_modules_expose_the_check(module: str) -> None:
    import importlib

    mod = importlib.import_module(module)
    assert callable(mod.run_metrics)
    for run, path, lo, hi in mod.PREREG.values():
        assert run.startswith("modal-")
        assert lo <= hi
        assert "/" in path
