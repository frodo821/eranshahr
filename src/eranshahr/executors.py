"""Execution backends for script jobs (``docs/p7-modal.md``, ``docs/global.md`` §5.5).

A **script job** (:class:`ScriptJob`) is one run of a repository script's ``main()``, e.g.
``scripts/p7_burn.py window <name> --variant both``, at a given **source** (a git commit
of this repository or of one of its worktrees). An **executor** runs the job somewhere and
puts what the job wrote (its ``outputs``, paths relative to the data cache) into a **new**
local run directory under ``data/cache/runs/`` with a ``meta.json`` recording the backend,
the source commit and the machine.

Executors are plugins of the group ``eranshahr.executors``. The built-in ``local``
executor runs the job in a subprocess on this machine; other backends (the optional
``eranshahr-modal`` plugin) live in separate packages. Nothing in the simulation uses an
executor: running a script directly, as before, is unchanged.

Every job runs in a **private data directory** whose ``cache/`` and ``raw/`` entries are
symbolic links to the real ones, except ``cache/runs``, which starts empty. A script that
writes to a fixed run name therefore never writes into an existing run directory; the
outputs are moved into the new run directory afterwards.

The part of this module below :func:`run_script_job` uses the standard library only: the
file is copied as it is into remote images as the job runner (``python executors.py
job.json``), so that a source commit that predates this module still runs unchanged.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "DATA_DIR_ENV",
    "FIXED_ENV",
    "Executor",
    "LocalExecutor",
    "ScriptJob",
    "file_digests",
    "machine_info",
    "materialize",
    "resolve_source",
    "run_script_job",
]

DATA_DIR_ENV = "ERANSHAHR_DATA_DIR"
FIXED_ENV: Mapping[str, str] = {
    "PYTHONHASHSEED": "0",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
"""The environment of every job on every backend: a fixed hash seed (set orders, as
``scripts/g4_identity.py``) and one BLAS/OpenMP thread (as ``run_ensemble``)."""


@dataclasses.dataclass(frozen=True)
class ScriptJob:
    """One call of a repository script's ``main()``.

    ``script``: repository-relative path (``scripts/p7_burn.py``); its directory and the
    repository root are put on ``sys.path`` and it is imported under its stem, so the
    script's ``if __name__ == "__main__"`` block does not run: ``main()`` is called with
    ``sys.argv = [script, *argv]``.

    ``outputs``: paths relative to the data cache that the job writes (``runs/<name>``);
    they are what comes back.

    ``overrides``: ``("<module>.<ATTRIBUTE>", <JSON value>)`` pairs set on imported
    modules before ``main()`` runs (smoke jobs only, e.g. a smaller share of pairs). Empty
    for production jobs: these run the script exactly as it is.
    """

    script: str
    argv: tuple[str, ...]
    outputs: tuple[str, ...]
    overrides: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for p in (self.script, *self.outputs):
            if Path(p).is_absolute() or ".." in Path(p).parts:
                raise ValueError(f"job paths must be relative and inside the tree: {p!r}")
        if not self.outputs:
            raise ValueError("a job needs at least one output")

    def to_json(self) -> dict[str, Any]:
        return {
            "script": self.script,
            "argv": list(self.argv),
            "outputs": list(self.outputs),
            "overrides": [[k, v] for k, v in self.overrides],
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> ScriptJob:
        return cls(
            str(d["script"]),
            tuple(str(a) for a in d["argv"]),
            tuple(str(o) for o in d["outputs"]),
            tuple((str(k), v) for k, v in d.get("overrides", [])),
        )


@runtime_checkable
class Executor(Protocol):
    """Runs a :class:`ScriptJob` at ``source`` and fills the new ``run_dir``."""

    name: str

    def run(self, job: ScriptJob, source: str, run_dir: Path) -> dict[str, Any]:
        """Run ``job`` at ``source`` (a commit, a branch or a worktree path), put its
        outputs under ``run_dir/out/<output>``, write ``run_dir/meta.json`` and return
        that record. ``run_dir`` must not exist."""
        ...


# -- sources ------------------------------------------------------------------------------


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def resolve_source(source: str, repo: Path) -> dict[str, str]:
    """The commit of ``source``: a worktree path (its ``HEAD``; refused when it has
    uncommitted changes to tracked files, which a commit could not reproduce) or a
    revision of ``repo``. Only reads the worktree."""
    p = Path(source).expanduser()
    if p.is_dir():
        commit = _git("rev-parse", "HEAD", cwd=p)
        dirty = _git("status", "--porcelain", "--untracked-files=no", cwd=p)
        if dirty:
            raise ValueError(f"{p} has uncommitted changes to tracked files; commit them first")
        branch = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=p)
        return {"commit": commit, "from": str(p.resolve()), "branch": branch}
    commit = _git("rev-parse", "--verify", f"{source}^{{commit}}", cwd=repo)
    return {"commit": commit, "from": source}


def materialize(commit: str, repo: Path, dest: Path) -> Path:
    """The tracked files of ``commit`` (``git archive``) in ``dest/<commit>`` (reused when
    present). No ``.git``: the tree is only that commit's files."""
    tree = dest / commit
    if (tree / ".materialized").is_file():
        return tree
    tmp = dest / f"{commit}.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "archive", "--format=tar", commit], cwd=repo, capture_output=True, check=True
    ).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive, check=True)
    (tmp / ".materialized").write_text(commit + "\n")
    os.replace(tmp, tree)
    return tree


# -- the local executor ----------------------------------------------------------------------


class LocalExecutor:
    """Runs the job in a subprocess here: the source commit is materialized under
    ``build/executors/src/`` of this checkout, with its own environment from its
    ``uv.lock`` (``uv sync --frozen --no-dev``), and reads the data of ``data_dir``."""

    name = "local"

    def __init__(
        self,
        repo: Path | None = None,
        data_dir: Path | None = None,
        exclude: tuple[str, ...] = (),
    ) -> None:
        self.repo = Path(repo or Path(__file__).resolve().parents[2])
        self.data_dir = Path(data_dir or os.environ.get(DATA_DIR_ENV) or self.repo / "data")
        self.exclude = tuple(exclude)
        """Data entries left out of the job's data directory (``cache/<source>``)."""

    def run(self, job: ScriptJob, source: str, run_dir: Path) -> dict[str, Any]:
        src = resolve_source(source, self.repo)
        run_dir = Path(run_dir).absolute()
        run_dir.mkdir(parents=True, exist_ok=False)
        tree = materialize(src["commit"], self.repo, self.repo / "build" / "executors" / "src")
        env = {**os.environ, **FIXED_ENV, "UV_PROJECT_ENVIRONMENT": str(tree / ".venv")}
        env.pop("VIRTUAL_ENV", None)
        subprocess.run(["uv", "sync", "--frozen", "--no-dev", "--quiet"], cwd=tree, env=env,
                       check=True)  # fmt: skip
        work = run_dir / "work" / "data"
        link_data(Path(self.data_dir).resolve(), work, self.exclude)
        env[DATA_DIR_ENV] = str(work)
        env["GIT_CEILING_DIRECTORIES"] = str(tree.parent)  # no git commit of this checkout
        (run_dir / "job.json").write_text(json.dumps(job.to_json(), indent=1) + "\n")
        runner = run_dir / "runner" / "runner.py"  # alone in its directory (sys.path[0])
        runner.parent.mkdir()
        shutil.copyfile(Path(__file__).resolve(), runner)
        python = tree / ".venv" / "bin" / "python"
        t0 = time.time()
        with (run_dir / "log.txt").open("w") as log:
            proc = subprocess.run(
                [str(python), str(runner), str(run_dir / "job.json"), "--tree", str(tree),
                 "--record", str(run_dir / "reads.json")],
                cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT,
            )  # fmt: skip
        wall = time.time() - t0
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        collect_outputs(job, work / "cache", run_dir / "out")
        meta = {
            "backend": "local",
            "job": job.to_json(),
            "source": src,
            "image": {"python": _venv_python(python), "uv_lock_sha256": _sha(tree / "uv.lock")},
            "machine": machine_info(),
            "env": dict(FIXED_ENV),
            "excluded": list(self.exclude),
            "returncode": proc.returncode,
            "wall_s": wall,
            "cpu_s": ru.ru_utime + ru.ru_stime,
            "max_rss_gb": _rss_gb(ru.ru_maxrss),
            "files": file_digests(run_dir / "out"),
        }
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        if proc.returncode != 0:
            raise RuntimeError(f"job failed ({proc.returncode}); see {run_dir / 'log.txt'}")
        return meta


def _venv_python(python: Path) -> str:
    return subprocess.run(
        [str(python), "-c", "import sys; print(sys.version.split()[0])"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- the runner (standard library only: copied into remote images) --------------------------


def _rss_gb(maxrss: int) -> float:
    """``ru_maxrss`` in GiB (bytes on macOS, KiB on Linux)."""
    return maxrss / (2**30 if sys.platform == "darwin" else 2**20)


def machine_info() -> dict[str, Any]:
    """The machine: OS, architecture, CPU model and flags of note, cores, memory."""
    out: dict[str, Any] = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    if sys.platform == "darwin":
        for key, name in (("cpu", "machdep.cpu.brand_string"), ("mem_bytes", "hw.memsize")):
            with contextlib.suppress(OSError, subprocess.CalledProcessError):
                out[key] = subprocess.run(
                    ["sysctl", "-n", name], capture_output=True, text=True, check=True
                ).stdout.strip()
    else:
        with contextlib.suppress(OSError):
            info = Path("/proc/cpuinfo").read_text()
            for line in info.splitlines():
                if line.startswith("model name") and "cpu" not in out:
                    out["cpu"] = line.split(":", 1)[1].strip()
                if line.startswith("flags") and "flags" not in out:
                    flags = set(line.split(":", 1)[1].split())
                    out["flags"] = sorted(f for f in flags if f.startswith(("avx", "fma")))
        with contextlib.suppress(OSError):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal"):
                    out["mem_total"] = line.split(":", 1)[1].strip()
        with contextlib.suppress(OSError):
            out["cgroup_cpu_max"] = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
        with contextlib.suppress(OSError):
            out["cgroup_memory_max"] = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    return out


def link_data(real: Path, work: Path, exclude: tuple[str, ...] = ()) -> None:
    """``work/{cache,raw}/<entry>`` -> ``real/{cache,raw}/<entry>`` for every entry,
    except ``cache/runs``, which is a new empty directory, and the ``exclude`` entries
    (``"cache/reba2016"``: a job runs as it would where those are absent)."""
    for part in ("cache", "raw"):
        (work / part).mkdir(parents=True, exist_ok=True)
        src = real / part
        if not src.is_dir():
            continue
        for entry in sorted(src.iterdir()):
            if part == "cache" and entry.name == "runs":
                continue
            if f"{part}/{entry.name}" in exclude:
                continue
            (work / part / entry.name).symlink_to(entry)
    (work / "cache" / "runs").mkdir(exist_ok=True)


def collect_outputs(job: ScriptJob, cache: Path, dest: Path) -> None:
    """Move each output (relative to the private ``cache``) to ``dest/<output>``."""
    for o in job.outputs:
        src = cache / o
        if not src.exists():
            continue
        target = dest / o
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(target))


def file_digests(root: Path) -> dict[str, dict[str, Any]]:
    """``relative path -> {"bytes", "sha256"}`` of every file under ``root``."""
    out: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            out[p.relative_to(root).as_posix()] = {"bytes": p.stat().st_size,
                                                  "sha256": h.hexdigest()}  # fmt: skip
    return out


@contextlib.contextmanager
def _recording(data_dir: Path, record: Path | None, tree: Path) -> Iterator[None]:
    """Record every file under ``data_dir`` opened for reading (``record``: JSON,
    ``path relative to data_dir -> real path``, the symbolic links of the private data
    directory resolved to the real files). Files read outside the data directory, the
    source ``tree`` and Python's installation (a script's fixed absolute path, e.g. an
    external drive) are recorded as ``"abs:<real path>"``."""
    if record is None:
        yield
        return
    seen: set[str] = set()

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open" and isinstance(args[0], str | bytes | os.PathLike):
            p = os.fsdecode(args[0])
            mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            writing = any(c in mode for c in "wax+") or flags & (os.O_WRONLY | os.O_RDWR)
            if not writing:
                seen.add(os.path.abspath(p))
        elif event == "os.listdir" and args and args[0] is not None:
            seen.add(os.path.abspath(os.fsdecode(args[0])) + os.sep)

    sys.addaudithook(hook)
    # GDAL opens its files in C (no audit event): note the paths given to the readers
    restore: list[tuple[Any, str, Any]] = []

    def note(path: Any) -> None:
        if isinstance(path, str | os.PathLike):
            p = os.fspath(path)
            if p.startswith("NETCDF:"):  # NETCDF:"<path>":<variable>
                p = p.split('"')[1] if '"' in p else p[7:].rsplit(":", 1)[0]
            seen.add(os.path.abspath(p))

    def wrap(owner: Any, attr: str) -> None:
        fn = getattr(owner, attr)

        def wrapped(path: Any, *a: Any, **k: Any) -> Any:
            note(path)
            return fn(path, *a, **k)

        restore.append((owner, attr, fn))
        setattr(owner, attr, wrapped)

    with contextlib.suppress(ImportError):
        import rasterio

        wrap(rasterio, "open")
    with contextlib.suppress(ImportError):
        import pyogrio.raw

        wrap(pyogrio.raw, "read")
    try:
        yield
    finally:
        for owner, attr, fn in restore:
            setattr(owner, attr, fn)
        # the entries of the private data directory and where their links point: a path
        # read through a resolved link (``Path.resolve()``) still counts
        entries: list[tuple[str, str]] = []
        for part in ("cache", "raw"):
            d = data_dir / part
            if d.is_dir():
                for e in d.iterdir():
                    entries.append((f"{part}/{e.name}", os.path.realpath(e)))
        entries.sort(key=lambda x: -len(x[1]))
        skip = tuple(
            os.path.realpath(x) + os.sep
            for x in {
                str(tree),
                sys.prefix,
                sys.base_prefix,
                sys.exec_prefix,
                "/dev",
                "/proc",
                "/sys",
                "/etc",
                "/usr",
                "/System",
                "/Library",
                "/private/etc",
                "/private/var",
                "/var",
                "/tmp",
                "/opt",
                "/lib",
                "/bin",
            }
        )
        rel: dict[str, str] = {}
        for p in sorted(seen):
            real = os.path.realpath(p.rstrip(os.sep))
            for name, target in entries:
                if real == target or real.startswith(target + os.sep):
                    key = name + real[len(target) :] + (os.sep if p.endswith(os.sep) else "")
                    rel[key] = real
                    break
            else:
                own = os.path.realpath(data_dir) + os.sep
                if not (real + os.sep).startswith((*skip, own)) and not p.endswith(os.sep):
                    rel["abs:" + real] = real
        record.write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n")


def run_script_job(job: ScriptJob, tree: Path, record: Path | None = None) -> None:
    """Run ``job`` in this process from the source tree ``tree`` (see :class:`ScriptJob`).
    The data directory is ``$ERANSHAHR_DATA_DIR``; the fixed environment must already be
    set (``PYTHONHASHSEED`` only works from the interpreter's start)."""
    for k, v in FIXED_ENV.items():
        if os.environ.get(k) != v:
            raise RuntimeError(f"the job environment needs {k}={v}")
    data_dir = Path(os.environ[DATA_DIR_ENV]).absolute()
    script = tree / job.script
    for p in (str(tree), str(script.parent)):
        if p not in sys.path:
            sys.path.insert(0, p)
    with _recording(data_dir, record, tree):
        module = importlib.import_module(script.stem)
        for target, value in job.overrides:
            mod_name, attr = target.rsplit(".", 1)
            mod = importlib.import_module(mod_name)
            if not hasattr(mod, attr):
                raise AttributeError(f"override of a missing attribute {target}")
            setattr(mod, attr, value)
        sys.argv = [job.script, *job.argv]
        module.main()


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Run one script job (eranshahr.executors).")
    ap.add_argument("job", help="the job as JSON (ScriptJob.to_json)")
    ap.add_argument("--tree", default=".", help="the source tree (default: the working dir)")
    ap.add_argument("--record", default=None, help="write the data files read to this JSON")
    args = ap.parse_args()
    job = ScriptJob.from_json(json.loads(Path(args.job).read_text()))
    run_script_job(job, Path(args.tree).resolve(), Path(args.record) if args.record else None)


if __name__ == "__main__":
    _main()
