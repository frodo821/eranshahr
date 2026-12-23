"""The Modal executor (``docs/p7-modal.md`` §3).

A job runs in one Modal container (one function call). The image is built from the
**source commit's own files and ``uv.lock``** (``git archive`` of the commit, ``uv sync
--frozen --no-dev``), so a branch commit runs unchanged; the job runner is this
checkout's :mod:`eranshahr.executors` file, which uses the standard library only. The
cached inputs are on a private Volume (``INPUTS_VOLUME``, mounted read only: a job that
would compute and cache something missing fails instead); the outputs are written to a
second Volume (``RESULTS_VOLUME``) and downloaded into the new local run directory, where
their SHA-256 digests are checked against the container's.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from eranshahr.executors import FIXED_ENV, ScriptJob, materialize, resolve_source

IMAGE_BUILDER = "2025.06"
"""Modal's image builder version (pinned: it fixes the base image's packages)."""
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", IMAGE_BUILDER)

ENVIRONMENT_ENV = "ERANSHAHR_MODAL_ENVIRONMENT"
DEFAULT_ENVIRONMENT = "staging"
"""The Modal environment of every app and Volume (the owner's decision 2026-12-20:
``staging`` of the ``live`` workspace). Override with ``$ERANSHAHR_MODAL_ENVIRONMENT`` or
``ModalExecutor(environment=...)``."""


def default_environment() -> str:
    """The Modal environment to use (:data:`DEFAULT_ENVIRONMENT` unless overridden)."""
    return os.environ.get(ENVIRONMENT_ENV) or DEFAULT_ENVIRONMENT


APP_NAME = "eranshahr-jobs"
INPUTS_VOLUME = "eranshahr-inputs"
RESULTS_VOLUME = "eranshahr-results"
PYTHON = "3.12"
"""The image's Python (the minor version of ``.python-version``; Modal's build)."""
UV_VERSION = "0.6.0"
"""The uv that installs the source's ``uv.lock`` (the local one)."""
RUNNER = "/opt/eranshahr-runner/runner.py"
CPU = 1.0
"""Physical cores requested (Modal bills the request or the use, whichever is larger)."""
MEMORY_MIB = 6144
"""Memory requested (a P7 window of 300 years peaked at 4.6 GB RSS on Modal)."""
TIMEOUT_S = 12 * 3600
"""A full P7 window (-7200 to 0) is estimated at ~4 h on Modal; Modal allows up to 24 h."""
PRICE_CPU_CORE_S = 0.0000131
"""US$ per physical core per second (modal.com/pricing, read 2026-12-20)."""
PRICE_MEM_GIB_S = 0.00000222
"""US$ per GiB per second (modal.com/pricing, read 2026-12-20)."""


def cost_usd(seconds: float, cpu: float, memory_mib: float) -> float:
    """The compute cost of ``seconds`` of one container at the requested size (the
    floor: a container that uses more than it requested is billed for the use)."""
    return seconds * (cpu * PRICE_CPU_CORE_S + memory_mib / 1024 * PRICE_MEM_GIB_S)


def _make_remote(runner_path: str) -> Any:
    """The function body run in the container. A closure, so that it is serialized by
    value: the container does not import this package (its ``eranshahr`` may be an
    older commit without :mod:`eranshahr.executors`)."""

    def script_job(job_json: dict[str, Any], job_id: str, results: Any) -> dict[str, Any]:
        """Run one job (the module docstring)."""
        import json as _json
        import os as _os
        import resource as _resource
        import shutil as _shutil
        import subprocess as _subprocess
        import sys as _sys
        import time as _time
        from pathlib import Path as _Path

        _sys.path.insert(0, str(_Path(runner_path).parent))
        import runner  # type: ignore[import-not-found,unused-ignore]

        t_start = _time.time()
        work = _Path("/work")
        data = work / "data"
        runner.link_data(_Path("/inputs"), data)
        # files a script reads at a fixed absolute path (uploaded under abs/<path>)
        absroot = _Path("/inputs/abs")
        if absroot.is_dir():
            for dp, _dn, fns in _os.walk(absroot):
                for fn in fns:
                    src = _Path(dp) / fn
                    dst = _Path("/") / src.relative_to(absroot)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists():
                        dst.symlink_to(src)
        job = runner.ScriptJob.from_json(job_json)
        (work / "job.json").write_text(_json.dumps(job_json))
        env = {**_os.environ, **runner.FIXED_ENV, runner.DATA_DIR_ENV: str(data)}
        t0 = _time.time()
        with (work / "log.txt").open("w") as log:
            proc = _subprocess.run(
                ["/repo/.venv/bin/python", runner_path, str(work / "job.json"), "--tree", "/repo",
                 "--record", str(work / "reads.json")],
                cwd="/repo", env=env, stdout=log, stderr=_subprocess.STDOUT,
            )  # fmt: skip
        wall = _time.time() - t0
        ru = _resource.getrusage(_resource.RUSAGE_CHILDREN)
        out = _Path("/results") / job_id
        out.mkdir(parents=True, exist_ok=True)
        runner.collect_outputs(job, data / "cache", out / "out")
        for name in ("log.txt", "reads.json"):
            if (work / name).is_file():
                _shutil.copyfile(work / name, out / name)
        rec = {
            "returncode": proc.returncode,
            "wall_s": wall,
            "cpu_s": ru.ru_utime + ru.ru_stime,
            "max_rss_gb": ru.ru_maxrss / 2**20,
            "machine": runner.machine_info(),
            "container_s": _time.time() - t_start,
            "started_at": t_start,  # the container's clock (epoch s): spawn to start
            "finished_at": _time.time(),
            "files": runner.file_digests(out),
        }
        (out / "remote.json").write_text(_json.dumps(rec, indent=1) + "\n")
        results.commit()
        return rec

    return script_job


def _make_probe(runner_path: str) -> Any:
    """A function that reports the container's machine and numerical libraries."""

    def probe() -> dict[str, Any]:
        import subprocess as _subprocess
        import sys as _sys
        from pathlib import Path as _Path

        _sys.path.insert(0, str(_Path(runner_path).parent))
        import runner  # type: ignore[import-not-found,unused-ignore]

        code = (
            "import json, sys, numpy, scipy; from numpy._core._multiarray_umath import "
            "__cpu_features__ as f; print(json.dumps({'python': sys.version, "
            "'numpy': numpy.__version__, 'scipy': scipy.__version__, "
            "'cpu_features': sorted(k for k, v in f.items() if v), "
            "'blas': numpy.show_config(mode='dicts')['Build Dependencies']['blas']}))"
        )
        out = _subprocess.run(
            ["/repo/.venv/bin/python", "-c", code], capture_output=True, text=True, check=True
        ).stdout
        return {"machine": runner.machine_info(), "libs": out}

    return probe


class ModalExecutor:
    """Runs a :class:`~eranshahr.executors.ScriptJob` in a Modal container."""

    name = "modal"

    def __init__(
        self,
        repo: Path | None = None,
        *,
        cpu: float = CPU,
        memory_mib: int = MEMORY_MIB,
        timeout_s: int = TIMEOUT_S,
        inputs: bool = True,
        environment: str | None = None,
    ) -> None:
        import eranshahr.executors as ex

        self.repo = Path(repo or Path(ex.__file__).resolve().parents[2])
        self.runner_file = Path(ex.__file__).resolve()
        self.cpu = cpu
        self.memory_mib = memory_mib
        self.timeout_s = timeout_s
        self.environment = environment or default_environment()
        """The Modal environment of the apps and Volumes."""
        self.inputs = inputs
        """Mount the inputs Volume (False: a job that reads no data, nothing uploaded)."""
        self._image: Any = None

    # -- image ----------------------------------------------------------------------------

    def image(self, tree: Path) -> Any:
        import modal

        return (
            modal.Image.debian_slim(python_version=PYTHON)
            .pip_install(f"uv=={UV_VERSION}")
            .add_local_dir(
                str(tree), "/repo", copy=True, ignore=[".venv", ".venv/**", ".materialized"]
            )
            .run_commands(
                "cd /repo && UV_PROJECT_ENVIRONMENT=/repo/.venv UV_PYTHON_DOWNLOADS=never "
                "uv sync --frozen --no-dev --compile-bytecode"
            )
            .env(dict(FIXED_ENV))
            .add_local_file(str(self.runner_file), RUNNER)
        )

    def _function(self, tree: Path) -> tuple[Any, Any, Any]:
        import modal

        app = modal.App(APP_NAME)
        results = modal.Volume.from_name(
            RESULTS_VOLUME, environment_name=self.environment, create_if_missing=True
        )
        volumes: dict[str, Any] = {"/results": results}
        if self.inputs:
            volumes["/inputs"] = modal.Volume.from_name(
                INPUTS_VOLUME, environment_name=self.environment
            ).read_only()
        image = self.image(tree)
        self._image = image
        fn = app.function(
            image=image,
            volumes=volumes,
            cpu=self.cpu,
            memory=self.memory_mib,
            timeout=self.timeout_s,
            serialized=True,
            name="script_job",
        )(_make_remote(RUNNER))
        return app, fn, results

    def _image_id(self) -> str | None:
        """The Modal image ID of the last image (once the app runs; None otherwise)."""
        try:
            return str(self._image.object_id)
        except Exception:
            return None

    def probe(self, source: str) -> dict[str, Any]:
        """The machine and numerical libraries of a container of ``source``'s image."""
        import modal

        src = resolve_source(source, self.repo)
        tree = materialize(src["commit"], self.repo, self.repo / "build" / "executors" / "src")
        app = modal.App(APP_NAME)
        self._image = self.image(tree)
        fn = app.function(image=self._image, cpu=0.25, memory=512, timeout=600,
                          serialized=True, name="probe")(_make_probe(RUNNER))  # fmt: skip
        with modal.enable_output(), app.run(environment_name=self.environment):
            out: dict[str, Any] = fn.remote()
            out["image_id"] = self._image_id()
        out["source"] = src
        return out

    # -- run --------------------------------------------------------------------------------

    def _start(self, job: ScriptJob, source: str, run_dir: Path) -> dict[str, Any]:
        src = resolve_source(source, self.repo)
        run_dir.mkdir(parents=True, exist_ok=False)
        tree = materialize(src["commit"], self.repo, self.repo / "build" / "executors" / "src")
        job_id = f"{run_dir.name}-{uuid.uuid4().hex[:8]}"
        meta: dict[str, Any] = {
            "backend": "modal",
            "job": job.to_json(),
            "job_id": job_id,
            "source": src,
            "image": {
                "builder": os.environ["MODAL_IMAGE_BUILDER_VERSION"],
                "python": PYTHON,
                "uv": UV_VERSION,
                "uv_lock_sha256": _sha(tree / "uv.lock"),
                "runner_sha256": _sha(self.runner_file),
            },
            "request": {"cpu": self.cpu, "memory_mib": self.memory_mib},
            "environment": self.environment,
            "volumes": {
                "inputs": INPUTS_VOLUME if self.inputs else None,
                "results": RESULTS_VOLUME,
            },
            "env": dict(FIXED_ENV),
        }
        (run_dir / "job.json").write_text(json.dumps(job.to_json(), indent=1) + "\n")
        return {"meta": meta, "tree": tree}

    def run(self, job: ScriptJob, source: str, run_dir: Path) -> dict[str, Any]:
        """Run ``job`` and wait (see :class:`~eranshahr.executors.Executor`)."""
        import modal

        run_dir = Path(run_dir).absolute()
        st = self._start(job, source, run_dir)
        meta: dict[str, Any] = st["meta"]
        app, fn, results = self._function(st["tree"])
        t0 = time.time()
        with modal.enable_output(), app.run(environment_name=self.environment):
            rec = fn.remote(job.to_json(), meta["job_id"], results)
            meta["image"]["id"] = self._image_id()
        meta["client_wall_s"] = time.time() - t0
        return self._finish(meta, rec, results, run_dir)

    def spawn(self, job: ScriptJob, source: str, run_dir: Path) -> dict[str, Any]:
        """Start ``job`` detached (the local process may exit); :meth:`collect` later."""
        import modal

        run_dir = Path(run_dir).absolute()
        st = self._start(job, source, run_dir)
        meta: dict[str, Any] = st["meta"]
        app, fn, results = self._function(st["tree"])
        with modal.enable_output(), app.run(detach=True, environment_name=self.environment):
            call = fn.spawn(job.to_json(), meta["job_id"], results)
            meta["image"]["id"] = self._image_id()
        meta["call_id"] = call.object_id
        meta["spawned_at"] = time.time()
        (run_dir / "pending.json").write_text(json.dumps(meta, indent=1) + "\n")
        return meta

    def collect(self, run_dir: Path, timeout: float | None = 0) -> dict[str, Any] | None:
        """The record of a spawned job when it has finished (None while it runs)."""
        import modal

        run_dir = Path(run_dir)
        meta = json.loads((run_dir / "pending.json").read_text())
        call = modal.FunctionCall.from_id(meta["call_id"])
        try:
            rec = call.get(timeout=timeout)
        except TimeoutError:
            # a preempted or killed call never returns: ``get`` only times out
            # (docs/p7-sea.md §7.5 2), so ask the call graph whether it has ended
            try:
                graph = call.get_call_graph()
            except Exception:  # best effort (Modal's own note): keep waiting
                return None
            status = call_failure(graph, meta["call_id"])
            if status is None:
                return None
            _record_failure(run_dir, meta, status)
            raise JobFailedError(
                f"call {meta['call_id']} ended with {status}; see failed.json"
            ) from None
        except Exception as exc:  # the call raised (e.g. the container's timeout)
            _record_failure(run_dir, meta, f"{type(exc).__name__}: {exc}")
            raise JobFailedError(f"call {meta['call_id']} failed: {exc!r}") from exc
        results = modal.Volume.from_name(
            RESULTS_VOLUME, environment_name=meta.get("environment", self.environment)
        )
        return self._finish(meta, rec, results, run_dir)

    def _finish(
        self, meta: dict[str, Any], rec: dict[str, Any], results: Any, run_dir: Path
    ) -> dict[str, Any]:
        job_id = meta["job_id"]
        (run_dir / "remote.json").write_text(json.dumps(rec, indent=1) + "\n")
        for rel, d in rec["files"].items():
            target = run_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with target.open("wb") as f:
                for chunk in results.read_file(f"{job_id}/{rel}"):
                    h.update(chunk)
                    f.write(chunk)
            if h.hexdigest() != d["sha256"]:
                raise OSError(f"{rel}: the download differs from the container's file")
        meta.update(
            returncode=rec["returncode"], wall_s=rec["wall_s"], cpu_s=rec["cpu_s"],
            max_rss_gb=rec["max_rss_gb"], container_s=rec["container_s"],
            machine=rec["machine"],
            files={k: v for k, v in rec["files"].items() if k.startswith("out/")},
            cost_usd_floor=cost_usd(rec["container_s"], meta["request"]["cpu"],
                                    meta["request"]["memory_mib"]),
        )  # fmt: skip
        meta["files"] = {k[len("out/") :]: v for k, v in meta["files"].items()}
        for k in ("started_at", "finished_at"):  # older containers do not record them
            if k in rec:
                meta[k] = rec[k]
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        if rec["returncode"] != 0:
            raise RuntimeError(f"job failed ({rec['returncode']}); see {run_dir / 'log.txt'}")
        return meta


class JobFailedError(RuntimeError):
    """A spawned call ended without a result (preempted, terminated, timed out)."""


FAILED_STATUSES = ("FAILURE", "INIT_FAILURE", "TERMINATED", "TIMEOUT")
"""The names of ``modal.types.InputStatus`` that end a call without a result."""


def call_failure(graph: Any, call_id: str) -> str | None:
    """The status name of ``call_id``'s input in the call graph ``graph`` (a list of
    ``InputInfo``-like nodes with ``function_call_id``, ``status`` and ``children``) if it
    is one of :data:`FAILED_STATUSES`, else ``None`` (pending, success or not found)."""
    stack = list(graph or ())
    while stack:
        node = stack.pop()
        if getattr(node, "function_call_id", None) == call_id:
            st = getattr(node, "status", None)
            name = getattr(st, "name", str(st))
            if name in FAILED_STATUSES:
                return str(name)
        stack.extend(getattr(node, "children", None) or ())
    return None


def _record_failure(run_dir: Path, meta: dict[str, Any], status: str) -> None:
    """Write ``failed.json`` (the pending record, the status and the time) to a new name
    in the run directory; nothing else in it is touched."""
    rec = dict(meta, failure=status, failed_seen_at=time.time())
    target = run_dir / "failed.json"
    if target.exists():  # never overwrite: number the later records
        i = 2
        while (run_dir / f"failed-{i}.json").exists():
            i += 1
        target = run_dir / f"failed-{i}.json"
    target.write_text(json.dumps(rec, indent=1) + "\n")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
