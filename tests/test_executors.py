"""The script-job runner and the local executor's parts (``eranshahr.executors``)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from eranshahr import executors, plugins
from eranshahr.executors import FIXED_ENV, ScriptJob

SCRIPT = """
import argparse, json, os
from pathlib import Path
import numpy as np

SCALE = 1.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    a = ap.parse_args()
    data = Path(os.environ["ERANSHAHR_DATA_DIR"])
    x = np.load(data / "cache" / "inputs" / "x.npy")
    out = data / "cache" / "runs" / a.out
    out.mkdir(parents=True)
    np.save(out / "y.npy", x * SCALE)
    (out / "meta.json").write_text(json.dumps({"scale": SCALE}))

if __name__ == "__main__":
    raise SystemExit("not run as __main__")
"""


def _tree(tmp_path: Path) -> Path:
    tree = tmp_path / "tree"
    (tree / "scripts").mkdir(parents=True)
    (tree / "scripts" / "toy_job.py").write_text(SCRIPT)
    return tree


def _data(tmp_path: Path) -> Path:
    import numpy as np

    real = tmp_path / "real"
    (real / "cache" / "inputs").mkdir(parents=True)
    (real / "cache" / "runs" / "old").mkdir(parents=True)
    (real / "raw").mkdir()
    np.save(real / "cache" / "inputs" / "x.npy", np.arange(4.0))
    return real


def test_job_json_round_trip_and_checks() -> None:
    job = ScriptJob("scripts/a.py", ("x", "--y", "1"), ("runs/x",), (("a.B", 0.5),))
    assert ScriptJob.from_json(json.loads(json.dumps(job.to_json()))) == job
    with pytest.raises(ValueError, match="relative"):
        ScriptJob("/abs.py", (), ("runs/x",))
    with pytest.raises(ValueError, match="relative"):
        ScriptJob("scripts/a.py", (), ("../x",))
    with pytest.raises(ValueError, match="output"):
        ScriptJob("scripts/a.py", (), ())


def test_local_executor_is_the_builtin_plugin() -> None:
    assert "local" in plugins.names(plugins.EXECUTORS)
    ex = plugins.create(plugins.EXECUTORS, "local")
    assert isinstance(ex, executors.Executor)
    assert ex.name == "local"


def test_link_data_keeps_runs_private(tmp_path: Path) -> None:
    real = _data(tmp_path)
    work = tmp_path / "work"
    executors.link_data(real, work)
    assert (work / "cache" / "inputs").is_symlink()
    assert not (work / "cache" / "runs").is_symlink()
    assert list((work / "cache" / "runs").iterdir()) == []
    other = tmp_path / "other"
    executors.link_data(real, other, exclude=("cache/inputs",))
    assert not (other / "cache" / "inputs").exists()


def test_runner_in_a_subprocess_with_overrides_and_record(tmp_path: Path) -> None:
    import numpy as np

    tree = _tree(tmp_path)
    real = _data(tmp_path)
    work = tmp_path / "work" / "data"
    executors.link_data(real, work)
    job = ScriptJob("scripts/toy_job.py", ("toy",), ("runs/toy",), (("toy_job.SCALE", 2.0),))
    (tmp_path / "job.json").write_text(json.dumps(job.to_json()))
    runner = tmp_path / "runner" / "runner.py"
    runner.parent.mkdir()
    runner.write_bytes(Path(executors.__file__).read_bytes())
    env = {**os.environ, **FIXED_ENV, "ERANSHAHR_DATA_DIR": str(work)}
    subprocess.run(
        [sys.executable, str(runner), str(tmp_path / "job.json"), "--tree", str(tree),
         "--record", str(tmp_path / "reads.json")],
        cwd=tree, env=env, check=True,
    )  # fmt: skip
    executors.collect_outputs(job, work / "cache", tmp_path / "out")
    y = np.load(tmp_path / "out" / "runs" / "toy" / "y.npy")
    assert y.tolist() == [0.0, 2.0, 4.0, 6.0]
    reads = json.loads((tmp_path / "reads.json").read_text())
    assert "cache/inputs/x.npy" in reads
    assert Path(reads["cache/inputs/x.npy"]) == (real / "cache" / "inputs" / "x.npy").resolve()
    assert not any(k.startswith("cache/runs") for k in reads)
    digests = executors.file_digests(tmp_path / "out")
    assert set(digests) == {"runs/toy/y.npy", "runs/toy/meta.json"}


def test_runner_needs_the_fixed_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ERANSHAHR_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("PYTHONHASHSEED", "random")
    job = ScriptJob("scripts/toy_job.py", ("toy",), ("runs/toy",))
    with pytest.raises(RuntimeError, match="PYTHONHASHSEED"):
        executors.run_script_job(job, _tree(tmp_path))


def test_override_of_a_missing_attribute_fails(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    real = _data(tmp_path)
    work = tmp_path / "work" / "data"
    executors.link_data(real, work)
    job = ScriptJob("scripts/toy_job.py", ("toy",), ("runs/toy",), (("toy_job.NOPE", 1),))
    (tmp_path / "job.json").write_text(json.dumps(job.to_json()))
    env = {**os.environ, **FIXED_ENV, "ERANSHAHR_DATA_DIR": str(work)}
    proc = subprocess.run(
        [sys.executable, executors.__file__, str(tmp_path / "job.json"), "--tree", str(tree)],
        cwd=tree, env=env, capture_output=True, text=True,
    )  # fmt: skip
    assert proc.returncode != 0
    assert "missing attribute toy_job.NOPE" in proc.stderr


def test_materialize_and_resolve_a_commit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email="]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    (repo / "a.txt").write_text("one\n")
    subprocess.run([*git, "add", "a.txt"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-qm", "a"], cwd=repo, check=True)
    src = executors.resolve_source(str(repo), repo)
    assert len(src["commit"]) == 40
    assert executors.resolve_source("HEAD", repo)["commit"] == src["commit"]
    tree = executors.materialize(src["commit"], repo, tmp_path / "src")
    assert (tree / "a.txt").read_text() == "one\n"
    assert not (tree / ".git").exists()
    (repo / "a.txt").write_text("two\n")
    with pytest.raises(ValueError, match="uncommitted"):
        executors.resolve_source(str(repo), repo)


def test_machine_info_names_the_architecture() -> None:
    info = executors.machine_info()
    assert info["machine"]
    assert info["cpu_count"] >= 1
