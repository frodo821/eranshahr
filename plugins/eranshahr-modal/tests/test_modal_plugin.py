"""The Modal plugin without Modal: job kinds, the upload plan's refusals, the comparison
and the cost formula. (Running on Modal is the smoke jobs of docs/p7-modal.md §4.)"""

import json
from pathlib import Path
from typing import Any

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


# -- collect: a preemption is waited for, only a terminal failure is failed.json (p7-fix1) --


class _Call:
    """A ``modal.FunctionCall`` stand-in: ``get`` replays ``results`` (an exception is
    raised, a dict returned), the call graph replays ``statuses``."""

    def __init__(self, results: list[object], statuses: list[str]) -> None:
        self.results, self.statuses = list(results), list(statuses)

    def get(self, timeout: float | None = None) -> object:
        r = self.results.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r

    def get_call_graph(self) -> list[_Node]:
        return [_Node("fc-1", self.statuses.pop(0))]


META = {"call_id": "fc-1", "job_id": "j"}


def test_poll_waits_for_a_preempted_input_that_modal_restarts(tmp_path: Path) -> None:
    from eranshahr_modal.backend import poll_call

    rec = {"returncode": 0}
    call = _Call([TimeoutError(), TimeoutError(), TimeoutError(), rec],
                 ["FAILURE", "FAILURE", "PENDING"])  # fmt: skip
    assert poll_call(call, tmp_path, META, 0, 3600.0, now=0.0) is None
    assert (tmp_path / "preempt.json").exists()
    assert poll_call(call, tmp_path, META, 0, 3600.0, now=1800.0) is None  # within grace
    assert poll_call(call, tmp_path, META, 0, 3600.0, now=2400.0) is None  # restarted
    assert (tmp_path / "resumed.json").exists()
    assert poll_call(call, tmp_path, META, 0, 3600.0, now=9000.0) == rec
    assert not list(tmp_path.glob("failed*.json"))


def test_poll_gets_the_result_while_the_graph_still_says_failure(tmp_path: Path) -> None:
    """p7-swidA swV/swA: the graph said FAILURE; ``get`` later returned the restarted result."""
    from eranshahr_modal.backend import poll_call

    rec = {"returncode": 0}
    call = _Call([TimeoutError(), rec], ["FAILURE"])
    assert poll_call(call, tmp_path, META, 0, 3600.0, now=0.0) is None
    assert poll_call(call, tmp_path, META, 0, 3600.0, now=600.0) == rec
    assert not list(tmp_path.glob("failed*.json"))


def test_poll_fails_after_the_grace_and_on_the_calls_own_error(tmp_path: Path) -> None:
    """p7-sea L-100-m04: FAILURE and ``get`` timing out for ever: failed after the grace."""
    from eranshahr_modal.backend import JobFailedError, poll_call

    call = _Call([TimeoutError()] * 3, ["FAILURE"] * 3)
    assert poll_call(call, tmp_path, META, 0, 3600.0, now=0.0) is None
    assert poll_call(call, tmp_path, META, 0, 3600.0, now=3000.0) is None
    with pytest.raises(JobFailedError):
        poll_call(call, tmp_path, META, 0, 3600.0, now=3700.0)
    rec = json.loads((tmp_path / "failed.json").read_text())
    assert rec["failure"].startswith("FAILURE")
    assert rec["call_id"] == "fc-1"
    d2 = tmp_path / "b"
    d2.mkdir()
    with pytest.raises(JobFailedError):  # the call's own error (e.g. its timeout) at once
        poll_call(_Call([RuntimeError("Function timed out")], []), d2, META, 0, 3600.0, now=0.0)
    assert (d2 / "failed.json").exists()
    with pytest.raises(JobFailedError):  # a second failure record never overwrites the first
        poll_call(_Call([RuntimeError("again")], []), d2, META, 0, 3600.0, now=1.0)
    assert (d2 / "failed-2.json").exists()


def test_poll_keeps_waiting_when_the_graph_is_unreadable(tmp_path: Path) -> None:
    from eranshahr_modal.backend import poll_call

    class Broken(_Call):
        def get_call_graph(self) -> list[_Node]:
            raise OSError("graph")

    assert poll_call(Broken([TimeoutError()], []), tmp_path, META, 0, 1.0, now=1e9) is None
    assert list(tmp_path.iterdir()) == []


def test_watch_collects_until_done_or_failed(tmp_path: Path) -> None:
    from eranshahr_modal.backend import JobFailedError, watch

    a, b, c = (tmp_path / n for n in "abc")
    for d in (a, b, c):
        d.mkdir()
    (c / "meta.json").write_text("{}")
    plan: dict[str, list[Any]] = {
        "a": [None, None, {"wall_s": 1}],
        "b": [None, JobFailedError("x")],
    }

    class Ex:
        def collect(self, d: Path, timeout: float = 0, restart_grace_s: object = None) -> object:
            if (d / "meta.json").exists():
                return {}
            r = plan[d.name].pop(0)
            if isinstance(r, BaseException):
                raise r
            return r

    t = [0.0]
    states = watch(Ex(), [a, b, c], every_s=10.0, cap_s=100.0,
                   sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0],
                   log=lambda m: None)  # fmt: skip
    assert states == {str(a): "done", str(b): "failed", str(c): "done"}
    plan["a"] = [None] * 20
    states = watch(Ex(), [a], every_s=10.0, cap_s=25.0,
                   sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0],
                   log=lambda m: None)  # fmt: skip
    assert states == {str(a): "running"}  # the cap stops it


def test_finish_never_overwrites(tmp_path: Path) -> None:
    import hashlib

    data = b"abc"
    rec = {"files": {"out/x.bin": {"sha256": hashlib.sha256(data).hexdigest()}},
           "returncode": 0, "wall_s": 1.0, "cpu_s": 1.0, "max_rss_gb": 0.1,
           "container_s": 1.0, "machine": {}}  # fmt: skip
    meta = {"job_id": "j", "request": {"cpu": 1.0, "memory_mib": 1024}}

    class Vol:
        def read_file(self, path: str) -> list[bytes]:
            return [data]

    (tmp_path / "preempt.json").write_text("{}")
    out = ModalExecutor()._finish(dict(meta), rec, Vol(), tmp_path)
    assert (tmp_path / "out" / "x.bin").read_bytes() == data
    assert out["preemptions_seen"] == ["preempt.json"]
    with pytest.raises(FileExistsError):
        ModalExecutor()._finish(dict(meta), rec, Vol(), tmp_path)


def test_poll_keeps_waiting_on_a_client_connection_error(tmp_path: Path) -> None:
    from eranshahr_modal.backend import poll_call

    class ConnectionError(Exception):
        pass

    assert poll_call(_Call([ConnectionError("x")], []), tmp_path, META, 0, 1.0, now=0.0) is None
    assert poll_call(_Call([OSError("x")], []), tmp_path, META, 0, 1.0, now=0.0) is None
    assert list(tmp_path.iterdir()) == []


def test_watch_retries_an_error_and_fails_a_nonzero_job(tmp_path: Path) -> None:
    from eranshahr_modal.backend import watch

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    plan: dict[str, list[Any]] = {"a": [OSError("net"), {"wall_s": 1}], "b": ["rc"]}

    class Ex:
        def collect(self, d: Path, timeout: float = 0, restart_grace_s: object = None) -> object:
            r = plan[d.name].pop(0)
            if r == "rc":
                (d / "meta.json").write_text("{}")
                raise RuntimeError("job failed (1)")
            if isinstance(r, BaseException):
                raise r
            return r

    t = [0.0]
    states = watch(Ex(), [a, b], every_s=10.0, cap_s=100.0,
                   sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0],
                   log=lambda m: None)  # fmt: skip
    assert states == {str(a): "done", str(b): "failed"}


# -- _finish: receive into temporary names, verify, then commit (p7-fix2, review §3.2) -----


def _rec(data: bytes, rc: int = 0) -> dict[str, Any]:
    import hashlib

    return {"files": {"out/x.bin": {"sha256": hashlib.sha256(data).hexdigest()},
                      "log.txt": {"sha256": hashlib.sha256(b"log").hexdigest()}},
            "returncode": rc, "wall_s": 1.0, "cpu_s": 1.0, "max_rss_gb": 0.1,
            "container_s": 1.0, "machine": {}}  # fmt: skip


_META = {"job_id": "j", "request": {"cpu": 1.0, "memory_mib": 1024}}


class _Vol:
    """A results Volume: ``files`` by path; ``cut`` raises a connection error after the
    first chunk of that many reads (``None``: never)."""

    def __init__(self, files: dict[str, bytes], cut: int | None = None) -> None:
        self.files, self.cut, self.reads = files, cut, 0

    def read_file(self, path: str) -> Any:
        self.reads += 1
        data = self.files[path.split("/", 1)[1]]
        yield data[:1]
        if self.cut is not None and self.reads >= self.cut:
            raise ConnectionError("stream reset")
        yield data[1:]


def _files_of(run_dir: Path) -> list[str]:
    """The files under ``run_dir`` outside its hidden (temporary) directories."""
    rels = (p.relative_to(run_dir) for p in run_dir.rglob("*") if p.is_file())
    return sorted(str(r) for r in rels if not r.parts[0].startswith("."))


def test_finish_retries_after_an_interrupted_download(tmp_path: Path) -> None:
    data = b"abcdef"
    rec = _rec(data)
    vol = {"out/x.bin": data, "log.txt": b"log"}
    with pytest.raises(ConnectionError):
        ModalExecutor()._finish(dict(_META), rec, _Vol(vol, cut=1), tmp_path)
    assert _files_of(tmp_path) == []  # no remote.json, no partial file under a final name
    out = ModalExecutor()._finish(dict(_META), rec, _Vol(vol), tmp_path)
    assert (tmp_path / "out" / "x.bin").read_bytes() == data
    assert (tmp_path / "log.txt").read_bytes() == b"log"
    assert json.loads((tmp_path / "remote.json").read_text()) == rec
    assert out["returncode"] == 0
    assert (tmp_path / "meta.json").exists()


def test_finish_interrupted_after_some_files_resumes_the_same_record(tmp_path: Path) -> None:
    data = b"abcdef"
    rec = _rec(data)
    vol = {"out/x.bin": data, "log.txt": b"log"}
    with pytest.raises(ConnectionError):  # the second file breaks: nothing committed
        ModalExecutor()._finish(dict(_META), rec, _Vol(vol, cut=2), tmp_path)
    assert _files_of(tmp_path) == []
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x.bin").write_bytes(data)  # a committed file of the same record
    (tmp_path / "remote.json").write_text(json.dumps(rec, indent=1) + "\n")
    v = _Vol(vol)
    ModalExecutor()._finish(dict(_META), rec, v, tmp_path)
    assert v.reads == 1  # only the file not yet there
    assert (tmp_path / "meta.json").exists()


def test_finish_verification_failure_commits_nothing(tmp_path: Path) -> None:
    data = b"abcdef"
    rec = _rec(data)
    with pytest.raises(OSError, match="differs"):
        ModalExecutor()._finish(dict(_META), rec, _Vol({"out/x.bin": b"abcdeX", "log.txt": b"log"}),
                                tmp_path)  # fmt: skip
    assert _files_of(tmp_path) == []
    ModalExecutor()._finish(dict(_META), rec, _Vol({"out/x.bin": data, "log.txt": b"log"}),
                            tmp_path)  # fmt: skip
    assert (tmp_path / "out" / "x.bin").read_bytes() == data


def test_finish_refuses_the_same_name_with_other_content(tmp_path: Path) -> None:
    data = b"abcdef"
    rec = _rec(data)
    vol = _Vol({"out/x.bin": data, "log.txt": b"log"})
    a = tmp_path / "a"
    (a / "out").mkdir(parents=True)
    (a / "out" / "x.bin").write_bytes(b"other")
    with pytest.raises(FileExistsError, match="other bytes"):
        ModalExecutor()._finish(dict(_META), rec, vol, a)
    assert (a / "out" / "x.bin").read_bytes() == b"other"
    assert _files_of(a) == ["out/x.bin"]
    b = tmp_path / "b"
    b.mkdir()
    (b / "remote.json").write_text(json.dumps(_rec(b"another run")) + "\n")
    with pytest.raises(FileExistsError, match="another result record"):
        ModalExecutor()._finish(dict(_META), rec, vol, b)
    assert _files_of(b) == ["remote.json"]


# -- a failed job stays failed when it is collected again (p7-fix2, review §3.3) -----------


def test_nonzero_returncode_is_failed_first_and_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Collected again (``modal`` importable, as with ``--group modal``), a run dir whose job
    exited 7 was ``done``."""
    import sys
    import types

    from eranshahr_modal.backend import JobExitError, watch

    monkeypatch.setitem(sys.modules, "modal", types.ModuleType("modal"))

    data = b"abc"
    vol = _Vol({"out/x.bin": data, "log.txt": b"log"})
    with pytest.raises(JobExitError, match="7"):
        ModalExecutor()._finish(dict(_META), _rec(data, rc=7), vol, tmp_path)
    assert json.loads((tmp_path / "meta.json").read_text())["returncode"] == 7
    with pytest.raises(JobExitError, match="7"):
        ModalExecutor().collect(tmp_path)
    states = watch(ModalExecutor(), [tmp_path], every_s=1.0, cap_s=10.0, log=lambda m: None)
    assert states == {str(tmp_path): "failed"}
    ok = tmp_path / "ok"
    ok.mkdir()
    ModalExecutor()._finish(dict(_META), _rec(data), vol, ok)
    res = ModalExecutor().collect(ok)
    assert res is not None
    assert res["returncode"] == 0
    assert watch(ModalExecutor(), [ok], every_s=1.0, cap_s=10.0, log=lambda m: None) == {
        str(ok): "done"
    }
