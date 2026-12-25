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


# -- p7-fix2 (review §3.4): a missing key, an explicit None and a non-finite value differ ----


def _rec_metrics(run: Path) -> dict[str, Any]:
    return {"near_east": {"takeoff": None}, "nan": float("nan"), "inf": float("inf"),
            "x": 0.5}  # fmt: skip


def test_an_absent_path_is_not_ok_even_with_an_allowed_none_ending(tmp_path: Path) -> None:
    run = _run(tmp_path, ("population",))
    bands = {"T": ("modal-x", "near_east/takeoff", 0.0, 1.0),
             "TYPO": ("modal-x", "typo/takeoff", 0.0, 1.0),
             "EMPTY": ("modal-x", "typo/takeoff", 0.0, 1.0)}  # fmt: skip
    res = prereg_check.judge_run(bands, _rec_metrics, run, ("/takeoff",))
    assert res["T"]["status"] == "ok"  # an explicit None that is a value
    assert res["TYPO"]["status"] == "absent"
    res = prereg_check.judge_run(bands, lambda r: {}, run, ("/takeoff",))
    assert {r["status"] for r in res.values()} == {"absent"}


def test_explicit_none_and_non_finite_values(tmp_path: Path) -> None:
    run = _run(tmp_path, ("population",))
    bands = {"T": ("modal-x", "near_east/takeoff", 0.0, 1.0),
             "N": ("modal-x", "nan", 0.0, 1.0), "I": ("modal-x", "inf", 0.0, 1.0),
             "X": ("modal-x", "x", 0.0, 1.0)}  # fmt: skip
    res = prereg_check.judge_run(bands, _rec_metrics, run)
    assert res["T"]["status"] == "empty"  # None is not a value without PRECHECK_NONE_OK
    assert res["N"]["status"] == "nonfinite"
    assert res["I"]["status"] == "nonfinite"
    assert res["X"]["status"] == "ok"


def test_lookup_kinds() -> None:
    rec = {"a": {"b": None, "c": float("nan"), "d": 2.0, "e": {"f": 1}}}
    assert prereg_check.lookup(rec, "a/b") == ("none", None)
    assert prereg_check.lookup(rec, "a/c")[0] == "nonfinite"
    assert prereg_check.lookup(rec, "a/d") == ("value", 2.0)
    assert prereg_check.lookup(rec, "a/z") == ("absent", None)
    assert prereg_check.lookup(rec, "a/b/z") == ("absent", None)  # below an explicit None
    assert prereg_check.lookup(rec, "a/d/z") == ("absent", None)
    assert prereg_check.lookup(rec, "a/e") == ("value", {"f": 1})


def test_band_verdicts() -> None:
    rec = {"near_east": {"takeoff": None}, "nan": float("nan"), "x": 0.5}
    v = prereg_check.band_verdict
    assert v(rec, "near_east/takeoff", 0, 1, ("/takeoff",))["pass"] is True
    assert v(rec, "typo/takeoff", 0, 1, ("/takeoff",)) == {
        "value": None,
        "status": "absent",
        "pass": None,
    }
    assert v(rec, "near_east/takeoff", 0, 1, ())["pass"] is None
    assert v(rec, "nan", 0, 1, ())["status"] == "nonfinite"
    assert v(rec, "nan", 0, 1, ())["pass"] is None
    assert v(rec, "x", 0, 1, ())["pass"] is True
    assert v(rec, "x", 0.6, 1, ())["pass"] is False
    assert v(None, "x", 0, 1, ())["status"] == "no_run"


def test_swida_judge_does_not_pass_an_absent_takeoff() -> None:
    import p7_swida

    res = {"p7swida-modal-swS": {"near_east": {"takeoff": None}},
           "p7swida-modal-swA": {}}  # fmt: skip
    bands = {"NE": ("modal-swS", "near_east/takeoff", -6600.0, 0.0),
             "TYPO": ("modal-swS", "near_east/typo/takeoff", -6600.0, 0.0),
             "GONE": ("modal-swA", "near_east/takeoff", -6600.0, 0.0),
             "NORUN": ("modal-swX", "near_east/takeoff", -6600.0, 0.0)}  # fmt: skip
    out = p7_swida.judge(res, bands)
    assert out["NE"]["pass"] is True
    assert out["TYPO"]["pass"] is None
    assert out["TYPO"]["status"] == "absent"
    assert out["GONE"]["pass"] is None
    assert out["GONE"]["status"] == "absent"
    assert out["NORUN"]["pass"] is None
    assert out["NORUN"]["status"] == "no_run"


# -- p7-fix2 (review §3.4): a short window is reused only if it is the same window ----------


class _Launcher:
    """Stands in for ``p7_burn.py window``: writes the files a finished window has."""

    def __init__(self, root: Path) -> None:
        self.root, self.calls = root, 0

    def __call__(self, cmd: list[str]) -> None:
        import json

        self.calls += 1
        name = cmd[cmd.index("window") + 1]
        variant = cmd[cmd.index("--variant") + 1]
        t0, t1 = float(cmd[cmd.index("--t0") + 1]), float(cmd[cmd.index("--t1") + 1])
        snaps = [float(x) for x in cmd[cmd.index("--snap-at") + 1 :]]
        out = self.root / name
        (out / "run").mkdir(parents=True)
        meta = {"t0": t0, "t1": t1, "variant": variant, "changes": _changes(variant)}
        (out / "meta.json").write_text(json.dumps(meta))
        times: dict[str, Any] = {"population.times": np.array(snaps)}
        np.savez(out / "run" / "snapshots.npz", **times)
        (out / "summary.json").write_text("{}")


def _changes(variant: str) -> dict[str, Any]:
    return {"burn_variant": variant, "extra_snapshots": ["a"]}


def test_short_window_reuses_only_the_same_window(tmp_path: Path) -> None:
    launch = _Launcher(tmp_path)
    kw: dict[str, Any] = {"root": tmp_path, "launch": launch, "version": lambda: "v1",
                          "changes": _changes}  # fmt: skip
    out = prereg_check.short_window("acct-h", "pre-acct-h", -400.0, 3, **kw)
    assert launch.calls == 1
    assert (out / "precheck-window.json").exists()
    assert prereg_check.short_window("acct-h", "pre-acct-h", -400.0, 3, **kw) == out
    assert launch.calls == 1  # the same window: reused
    bad = [
        ("swA", -400.0, 3, kw),  # another variant under the same name
        ("acct-h", -7200.0, 3, kw),  # another start
        ("acct-h", -400.0, 50, kw),  # another length
        ("acct-h", -400.0, 3, {**kw, "version": lambda: "v2"}),  # another code
        ("acct-h", -400.0, 3, {**kw, "changes": lambda v: {"burn_variant": v}}),  # options
    ]
    for variant, t0, years, k in bad:
        with pytest.raises(SystemExit, match="differs"):
            prereg_check.short_window(variant, "pre-acct-h", t0, years, **k)
    assert launch.calls == 1


def test_short_window_refuses_an_unversioned_or_altered_window(tmp_path: Path) -> None:
    import json

    launch = _Launcher(tmp_path)
    kw: dict[str, Any] = {"root": tmp_path, "launch": launch, "version": lambda: None,
                          "changes": _changes}  # fmt: skip
    prereg_check.short_window("acct-h", "dirty", -400.0, 3, **kw)  # runs (code not committed)
    with pytest.raises(SystemExit, match="not committed"):  # but is never reused
        prereg_check.short_window("acct-h", "dirty", -400.0, 3, **kw)
    kw["version"] = lambda: "v1"
    launch(
        [
            "window",
            "old",
            "--variant",
            "acct-h",
            "--t0",
            "-400",
            "--t1",
            "-397",
            "--snap-at",
            "-398",
            "-397",
        ]
    )  # fmt: skip  (a window of before p7-fix2)
    with pytest.raises(SystemExit, match="no record"):
        prereg_check.short_window("acct-h", "old", -400.0, 3, **kw)
    out = prereg_check.short_window("acct-h", "snaps", -400.0, 3, **kw)
    times: dict[str, Any] = {"population.times": np.array([-397.0])}
    np.savez(out / "run" / "snapshots.npz", **times)
    with pytest.raises(SystemExit, match="differs"):  # the run's own snapshot list
        prereg_check.short_window("acct-h", "snaps", -400.0, 3, **kw)
    out = prereg_check.short_window("acct-h", "meta", -400.0, 3, **kw)
    meta = json.loads((out / "meta.json").read_text())
    (out / "meta.json").write_text(json.dumps({**meta, "variant": "swA"}))
    with pytest.raises(SystemExit, match="differs"):  # the run's own meta.json
        prereg_check.short_window("acct-h", "meta", -400.0, 3, **kw)
