"""The Modal plugin without Modal: job kinds, the upload plan's refusals, the comparison
and the cost formula. (Running on Modal is the smoke jobs of docs/p7-modal.md §4.)"""

import json
from pathlib import Path

import numpy as np
import pytest

from eranshahr import plugins
from eranshahr.data import DataPaths
from eranshahr_modal import jobs
from eranshahr_modal.backend import (
    ENVIRONMENT_ENV,
    PRICE_CPU_CORE_S,
    PRICE_MEM_GIB_S,
    ModalExecutor,
    call_failure,
    cost_usd,
    default_environment,
)
from eranshahr_modal.compare import compare_runs, drift_criteria
from eranshahr_modal.volume import plan_upload


def test_entry_point_is_registered() -> None:
    assert "modal" in plugins.names(plugins.EXECUTORS)
    info = {i.name: i for i in plugins.describe(plugins.EXECUTORS)}
    assert info["modal"].reference == "eranshahr_modal:ModalExecutor"


def test_p7_window_calls_the_burn_entry() -> None:
    job = jobs.p7_window("p7x", "both", t0=-7200, t1=-6900)
    assert job.script == "scripts/p7_burn.py"
    assert job.argv == ("window", "p7x", "--variant", "both", "--seed", "0",
                        "--t0", "-7200", "--t1", "-6900")  # fmt: skip
    assert job.outputs == ("runs/p7x",)
    assert job.overrides == ()


def test_drift_stage1_is_the_script_unless_smoke() -> None:
    full = jobs.drift_stage1((1, 2))
    assert full.argv == ("stage1", "--months", "1", "2")
    assert full.overrides == ()
    assert full.outputs == ("runs/p7-drift-stage1-r2",)
    smoke = jobs.drift_stage1((7,), share=0.001)
    assert smoke.overrides == (("p7_sea.STAGE1_SHARE", 0.001),)


def test_environment_defaults_to_staging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENVIRONMENT_ENV, raising=False)
    assert default_environment() == "staging"
    assert ModalExecutor().environment == "staging"
    monkeypatch.setenv(ENVIRONMENT_ENV, "elsewhere")
    assert ModalExecutor().environment == "elsewhere"
    assert ModalExecutor(environment="other").environment == "other"


def test_cost_formula() -> None:
    assert cost_usd(3600, 1.0, 2048) == pytest.approx(
        3600 * (PRICE_CPU_CORE_S + 2 * PRICE_MEM_GIB_S)
    )


def _data(tmp_path: Path) -> DataPaths:
    paths = DataPaths.under(tmp_path / "data")
    for rel in ("cache/fields/a.npz", "cache/reba2016/c.npz", "cache/hyde35/h.npz",
                "cache/hyde35_global/g.npz"):  # fmt: skip
        p = tmp_path / "data" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 10)
    side = {"licence": {"spdx": "CC-BY-4.0", "redistribution": "attribution"}}
    (tmp_path / "data" / "cache/fields/a.json").write_text(json.dumps(side))
    return paths


def test_plan_refuses_reba_and_hyde35(tmp_path: Path) -> None:
    paths = _data(tmp_path)
    reads = {rel: str(tmp_path / "data" / rel) for rel in
             ("cache/fields/a.npz", "cache/reba2016/c.npz", "cache/hyde35/h.npz",
              "cache/hyde35_global/g.npz", "cache/fields/")}  # fmt: skip
    (tmp_path / "reads.json").write_text(json.dumps(reads))
    plan = plan_upload([tmp_path / "reads.json"], paths)
    flags = {f["path"]: f["flag"] for f in plan["files"]}
    assert flags["cache/fields/a.npz"] is None
    assert flags["cache/reba2016/c.npz"] == "forbidden"
    assert flags["cache/hyde35/h.npz"] == "forbidden"
    assert flags["cache/hyde35_global/g.npz"] is None
    assert not plan["ok"]
    assert plan["total_bytes"] == 40


def _run(root: Path, scale: float, extra: dict[str, float]) -> Path:
    out = root / "out" / "runs" / "x"
    out.mkdir(parents=True)
    np.savez_compressed(out / "a.npz", p=np.array([1.0, 2.0]) * scale)
    (out / "meta.json").write_text(json.dumps({"v": 1.0 * scale, **extra}))
    return root


def test_compare_skips_volatile_records(tmp_path: Path) -> None:
    a = _run(tmp_path / "a", 1.0, {"seconds_total": 3.0})
    b = _run(tmp_path / "b", 1.0, {"seconds_total": 4.0})
    assert compare_runs(a, b)["identical"]
    c = _run(tmp_path / "c", 1.0 + 1e-12, {})
    res = compare_runs(a, c)
    assert not res["identical"]
    arr = res["files"]["runs/x/a.npz"]["arrays"]["p"]
    assert arr["max_rel"] == pytest.approx(1e-12, rel=1e-3)


def _table(path: Path, n4: list[int]) -> None:
    np.savez(path, src=np.array([0, 1]), dst=np.array([1, 0]), pair=np.array([0, 1]),
             month=np.array([7, 7]), node=np.array([5, 6]), n2=np.array([0, 0]),
             n4=np.array(n4), n7=np.array(n4), hours4=np.zeros(2),
             n_particles=np.array([100]))  # fmt: skip


def test_drift_criteria_counts_landing_changes(tmp_path: Path) -> None:
    for name, n4 in (("a", [10, 20]), ("b", [11, 20])):
        d = tmp_path / name / "out" / "runs" / "r"
        d.mkdir(parents=True)
        for i in range(2):
            _table(d / f"part-m07-{i}.npz", n4 if i == 0 else [10, 20])
    res = drift_criteria(tmp_path / "a", tmp_path / "b", "runs/r", n_settings=2)
    assert res["settings"][0]["particles_moved"] == 1  # one more in the 2-4 day class
    assert res["settings"][0]["particles"] == 200
    assert res["settings"][1]["particles_moved"] == 0
    assert res["share_max"] == pytest.approx(0.005)


class _Status:
    def __init__(self, name: str) -> None:
        self.name = name


class _Node:
    def __init__(self, call: str, status: str, children: list["_Node"] | None = None) -> None:
        self.function_call_id = call
        self.status = _Status(status)
        self.children = children or []


def test_call_failure_reads_the_call_graph() -> None:
    assert call_failure([_Node("fc-1", "PENDING")], "fc-1") is None
    assert call_failure([_Node("fc-1", "SUCCESS")], "fc-1") is None
    assert call_failure([_Node("fc-1", "FAILURE")], "fc-1") == "FAILURE"
    assert call_failure([_Node("fc-0", "PENDING", [_Node("fc-1", "TERMINATED")])], "fc-1") == (
        "TERMINATED"
    )
    assert call_failure([_Node("fc-2", "FAILURE")], "fc-1") is None  # another call
    assert call_failure([], "fc-1") is None
