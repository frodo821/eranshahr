"""Ensembles: one scenario run once per seed, stored, resumed and summarised.

A member is a whole run with its own seed: the scenario's uncertain parameters
(``Scenario.realize``: stream ``("param", name)``), the systems' uncertain parameters
(``("param", "<system>.<field>")``) and the systems' random streams all follow from the
seed, so the members sample the uncertainty (requirements F6) and two ensembles run with
the same seeds share their random numbers member by member (common random numbers,
:mod:`eranshahr.analysis.compare`).

**Running.** :func:`run_ensemble` takes a *member factory* (:class:`MemberFactory`: a
picklable callable ``factory(seed) -> Simulation`` with ``describe()``, the scenario and
settings as plain data) and the seeds, and runs the members missing from the directory,
in this process (``workers=1``) or in ``workers`` processes (``spawn``: as with any
``multiprocessing`` use, a script must call it under ``if __name__ == "__main__":``, and
the factory and its scenario must be defined in a module or in that script, not
interactively, e.g. in a notebook cell, for workers to import them). A member's
outputs depend only on its seed, never on the worker count or the order members finish
in, and every summary reads the members in seed order: the results are the same for any
number of workers.

**Storage** (``directory``, by convention ``<runs>/<scenario>/<ensemble id>``,
:func:`ensemble_directory`)::

    manifest.json               scenario description, code version, seeds, members
    members/seed-<seed>/        one run (Simulation.write): tables, events, snapshots, run.json
    aggregate/<table>.parquet   per key and column: n, mean, q05, q50, q95 over the members
    aggregate/snapshots.npz     per snapshot "<var>@<t>:<stat>" over the members

A member is written to a temporary directory and renamed into place when complete, so
an interrupted ensemble holds only complete members; calling :func:`run_ensemble` again
with the same factory runs the missing ones (**resume**). A resume is refused
(``ValueError``, naming what changed) unless the run's identity (:func:`identity`) is the
one recorded in the manifest: the factory's description, the code (a hash of the
``eranshahr`` sources, and the git commit and dirty flag when in a checkout), the source
of the project modules the scenario and factory are defined in and import, transitively
(:func:`source_modules`: every imported module outside the standard library,
site-packages and ``eranshahr``), and the factory's inputs (``factory.inputs()`` if it
has one: the identity of the data it reads, e.g. cache keys). A run with a changed
scenario module, data or code would otherwise mix with the old members.

**Threads.** Worker processes run with one BLAS/OpenMP thread each (``threads=1``: the
``OMP_NUM_THREADS``-style variables are set for the workers unless already set), so
``workers`` processes do not oversubscribe the cores.

**Summaries.** :meth:`Ensemble.series` collects a value column of a table per member
(rows with the same key summed, e.g. the regions of a year), :meth:`Ensemble.field` a
snapshot per member; :class:`Series` and :func:`field_stats` give the mean and the
quantiles over the members (``numpy.quantile``, linear interpolation). How a table is
read is its :class:`~eranshahr.engine.output.TableSpec` (declared by the system that
writes it, stored in the Parquet file; :meth:`Ensemble.spec`): a key a member lacks is 0
for the table's zero-filled columns (sparse tables: trade flows, route usage) and
missing for the others (left out of that row's statistics); aggregates are keyed by the
spec's key columns.
"""

from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import hashlib
import importlib.util
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import sysconfig
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from eranshahr.data.cache import write_arrays
from eranshahr.engine.events import EventLog
from eranshahr.engine.output import TableSpec, read_snapshots, read_table_spec, snapshot_key
from eranshahr.engine.simulation import Simulation

__all__ = [
    "QUANTILES",
    "Ensemble",
    "MemberFactory",
    "Series",
    "builtin_table_specs",
    "code_version",
    "ensemble_directory",
    "ensemble_id",
    "field_stats",
    "identity",
    "run_ensemble",
    "source_modules",
]

QUANTILES: Final = (0.05, 0.5, 0.95)
MANIFEST: Final = "manifest.json"
MEMBERS: Final = "members"
AGGREGATE: Final = "aggregate"
THREAD_VARIABLES: Final = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
"""Environment variables that size the BLAS/OpenMP thread pools of a worker."""


@runtime_checkable
class MemberFactory(Protocol):
    """Builds the run of one member: ``factory(seed)`` returns a :class:`Simulation`
    ready to run; ``describe()`` states the scenario and settings as JSON-ready data
    (at least ``"scenario"``; ``"fingerprint"`` is checked against each run). The
    factory must be picklable to run in worker processes (a module-level class). It
    may also have ``inputs()``: the identity of the data it reads (JSON-ready; e.g.
    the data directory and cache keys), checked on resume."""

    def __call__(self, seed: int) -> Simulation: ...

    def describe(self) -> Mapping[str, Any]: ...


def _plain(data: Any) -> Any:
    """``data`` as it reads back from JSON (tuples to lists, keys sorted)."""
    return json.loads(json.dumps(data, sort_keys=True))


def code_version() -> dict[str, str]:
    """The code that runs: the package ``version``, ``source`` (a hash of every
    ``.py`` file of the ``eranshahr`` package, by relative path) and, when the package
    is in a git checkout, ``git`` (the commit, ``+dirty`` if tracked files of the
    checkout have local changes)."""
    import eranshahr

    root = Path(eranshahr.__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(path.read_bytes() + b"\0")
    out = {"version": eranshahr.__version__, "source": h.hexdigest()[:16]}
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        out["git"] = head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        pass
    return out


def _excluded_roots() -> tuple[Path, ...]:
    """The standard library, site-packages and the ``eranshahr`` package (hashed by
    :func:`code_version`): modules under these are not project sources."""
    import eranshahr

    paths = sysconfig.get_paths()
    roots = {paths[k] for k in ("stdlib", "platstdlib", "purelib", "platlib") if k in paths}
    roots |= {sys.prefix, sys.base_prefix, str(Path(eranshahr.__file__).parent)}
    return tuple(Path(r).resolve() for r in roots)


def _module_name(name: str) -> str:
    return "__main__" if name == "__mp_main__" else name


def _module_file(name: str, excluded: tuple[Path, ...]) -> Path | None:
    """The ``.py`` file of the module ``name`` if it is a project source."""
    mod = sys.modules.get(name)
    if name == "__main__":
        mod = sys.modules.get("__main__")
    file = getattr(mod, "__file__", None) if mod is not None else None
    if file is None and name != "__main__":
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError, AttributeError):
            return None
        file = spec.origin if spec is not None else None
    if not file or not str(file).endswith(".py"):
        return None
    path = Path(file).resolve()
    if any(path.is_relative_to(r) for r in excluded):
        return None
    return path


def _imports(path: Path, module: str) -> set[str]:
    """Absolute names of the modules ``path`` imports (and, for ``from m import x``,
    ``m.x`` in case ``x`` is a submodule)."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                try:
                    base = importlib.util.resolve_name("." * node.level + base, package)
                except (ImportError, ValueError):
                    continue
            if base:
                out.add(base)
                out.update(f"{base}.{a.name}" for a in node.names if a.name != "*")
    return out


def source_modules(*objects: Any) -> dict[str, str]:
    """``{module: hash}`` of the project modules behind ``objects`` (classes or
    instances): the module of every class in their MROs, of the classes their attributes
    hold (e.g. a factory's scenario), and every project module those import,
    transitively. Project modules are ``.py`` files outside the standard library,
    site-packages and ``eranshahr`` (see :func:`code_version`); a script run as
    ``__main__`` counts by its file."""
    classes: list[type] = []
    for obj in objects:
        found = [obj if isinstance(obj, type) else type(obj)]
        if not isinstance(obj, type):
            found.extend(v for v in vars(obj).values() if isinstance(v, type))
        for cls in found:
            classes.extend(cls.__mro__)
    excluded = _excluded_roots()
    todo = sorted({_module_name(c.__module__) for c in classes})
    out: dict[str, str] = {}
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        path = _module_file(name, excluded)
        if path is None:
            continue
        out[name] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        todo.extend(sorted(_imports(path, name) - seen))
    return dict(sorted(out.items()))


def identity(factory: MemberFactory) -> dict[str, Any]:
    """What a resume must match (module docstring): ``description``, ``code``,
    ``sources`` (:func:`source_modules` of the factory) and ``inputs``."""
    inputs = getattr(factory, "inputs", None)
    out: dict[str, Any] = _plain(
        {
            "description": dict(factory.describe()),
            "code": code_version(),
            "sources": source_modules(factory),
            "inputs": dict(inputs()) if callable(inputs) else {},
        }
    )
    return out


def _identity_changes(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    """What differs between a recorded identity and this run's."""
    out = []
    if old.get("description") != new["description"]:
        out.append(f"description {old.get('description')} -> {new['description']}")
    oc, nc = old.get("code", {}), new["code"]
    if oc.get("source") != nc["source"]:
        out.append(f"eranshahr source {oc.get('source')} -> {nc['source']}")
    if oc.get("git") != nc.get("git"):
        out.append(f"git {oc.get('git')} -> {nc.get('git')}")
    if "sources" not in old:
        out.append("no project-module hashes recorded")
    else:
        os_, ns = old["sources"], new["sources"]
        changed = sorted(k for k in set(os_) | set(ns) if os_.get(k) != ns.get(k))
        if changed:
            out.append(f"project modules {changed}")
    if old.get("inputs", {}) != new["inputs"]:
        out.append(f"inputs {old.get('inputs')} -> {new['inputs']}")
    return out


@contextlib.contextmanager
def _worker_threads(threads: int | None) -> Iterator[None]:
    """Set :data:`THREAD_VARIABLES` (those not already set) to ``threads`` while the
    workers start; they inherit the environment."""
    if threads is None:
        yield
        return
    added = [v for v in THREAD_VARIABLES if v not in os.environ]
    for v in added:
        os.environ[v] = str(threads)
    try:
        yield
    finally:
        for v in added:
            os.environ.pop(v, None)


def ensemble_id(description: Mapping[str, Any]) -> str:
    """A short hash of a factory's description (the default ensemble id)."""
    text = json.dumps(_plain(description), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def ensemble_directory(root: str | Path, factory: MemberFactory, name: str | None = None) -> Path:
    """``<root>/<scenario>/<name or ensemble_id(description)>``, the scenario being the
    last part of the description's ``"scenario"``, lower case."""
    desc = factory.describe()
    scenario = str(desc.get("scenario", "scenario")).rsplit(".", 1)[-1].lower()
    return Path(root) / scenario / (name or ensemble_id(desc))


def _member_dir(directory: Path, seed: int) -> Path:
    return directory / MEMBERS / f"seed-{seed}"


def _run_member(factory: MemberFactory, seed: int, directory: str) -> dict[str, Any]:
    """Run one member and move its outputs into place (in a worker or in-process)."""
    start = time.perf_counter()
    sim = factory(seed)
    expected = factory.describe().get("fingerprint")
    if expected is not None and sim.info.fingerprint != expected:
        raise ValueError(
            f"seed {seed}: the run's scenario fingerprint {sim.info.fingerprint} is not the "
            f"factory's {expected}"
        )
    sim.run()
    final = _member_dir(Path(directory), seed)
    tmp = final.with_name(f"{final.name}.tmp-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    sim.write(tmp)
    os.replace(tmp, final)
    return {"seed": seed, "seconds": round(time.perf_counter() - start, 3)}


def run_ensemble(
    factory: MemberFactory,
    seeds: Iterable[int],
    directory: str | Path,
    *,
    workers: int = 1,
    threads: int | None = 1,
    aggregate: bool = True,
    progress: Callable[[int, float], None] | None = None,
) -> Ensemble:
    """Run the members of ``seeds`` not yet in ``directory`` (module docstring) and
    return the :class:`Ensemble` (with its ``aggregate/`` files written unless
    ``aggregate=False``). ``threads``: BLAS/OpenMP threads per worker process (``None``:
    leave the environment alone). ``progress(seed, seconds)`` is called as members
    finish. Members that fail are reported together at the end (``RuntimeError``) after
    the others have finished; the completed ones stay for a resume."""
    out = Path(directory)
    wanted = sorted({int(s) for s in seeds})
    if not wanted or wanted[0] < 0:
        raise ValueError("need at least one non-negative seed")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    ident = identity(factory)
    manifest_path = out / MANIFEST
    old_seeds: list[int] = []
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        changes = _identity_changes(old, ident)
        if changes:
            raise ValueError(
                f"{out} was run with another scenario, code or data; not resuming (it would "
                f"mix runs). Changed: {'; '.join(changes)}. Use a new directory."
            )
        old_seeds = [int(s) for s in old["seeds"]]
    (out / MEMBERS).mkdir(parents=True, exist_ok=True)
    for stale in (out / MEMBERS).glob("*.tmp-*"):
        shutil.rmtree(stale)
    all_seeds = sorted(set(old_seeds) | set(wanted))
    _write_manifest(out, ident, all_seeds)
    todo = [s for s in wanted if not (_member_dir(out, s) / "run.json").exists()]
    failed: dict[int, str] = {}
    if workers == 1 or len(todo) <= 1:
        for s in todo:
            try:
                info = _run_member(factory, s, str(out))
            except Exception as exc:  # reported after the others
                failed[s] = repr(exc)
                continue
            if progress is not None:
                progress(s, info["seconds"])
    else:
        ctx = multiprocessing.get_context("spawn")
        with (
            _worker_threads(threads),
            concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool,
        ):
            futures = {pool.submit(_run_member, factory, s, str(out)): s for s in todo}
            for fut in concurrent.futures.as_completed(futures):
                s = futures[fut]
                try:
                    info = fut.result()
                except Exception as exc:
                    failed[s] = repr(exc)
                    continue
                if progress is not None:
                    progress(s, info["seconds"])
    _write_manifest(out, ident, all_seeds)
    if failed:
        hint = ""
        if any("BrokenProcessPool" in v for v in failed.values()):
            hint = (
                " (a worker process died: run from a script, the code that calls "
                'run_ensemble must be under `if __name__ == "__main__":`, and the factory '
                "and scenario must not be defined interactively; or use workers=1)"
            )
        raise RuntimeError(f"members failed: {failed}{hint}")
    ens = Ensemble.open(out)
    if aggregate:
        ens.aggregate()
    return ens


def _write_manifest(directory: Path, ident: Mapping[str, Any], seeds: Sequence[int]) -> None:
    members = []
    for s in seeds:
        run = _member_dir(directory, s) / "run.json"
        if run.exists():
            info = json.loads(run.read_text())
            members.append(
                {
                    "seed": s,
                    "fingerprint": info.get("fingerprint"),
                    "params": info.get("params", {}),
                    "timings_s": info.get("timings_s", {}),
                }
            )
    manifest = {**ident, "seeds": list(seeds), "members": members}
    tmp = directory / f"{MANIFEST}.tmp"
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    os.replace(tmp, directory / MANIFEST)


def _stat_names(qs: Sequence[float]) -> list[str]:
    return [f"q{round(100 * q):02d}" for q in qs]


def _stats(values: NDArray[np.float64], qs: Sequence[float]) -> dict[str, NDArray[np.float64]]:
    """Mean and quantiles over axis 0, NaN (missing) left out."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns stay NaN
        if np.isnan(values).any():
            out = {"mean": np.nanmean(values, axis=0)}
            q = np.nanquantile(values, list(qs), axis=0) if len(qs) else np.zeros((0,))
        else:
            out = {"mean": np.mean(values, axis=0)}
            q = np.quantile(values, list(qs), axis=0) if len(qs) else np.zeros((0,))
    for name, row in zip(_stat_names(qs), q, strict=True):
        out[name] = np.asarray(row, dtype=np.float64)
    out["n"] = np.sum(np.isfinite(values), axis=0).astype(np.float64)
    return out


def field_stats(
    values: NDArray[np.float64], qs: Sequence[float] = QUANTILES
) -> dict[str, NDArray[np.float64]]:
    """``mean``, ``q05``/``q50``/``q95`` (for ``qs``) and ``n`` over the members (axis
    0) of ``(members, ...)`` values."""
    return _stats(np.asarray(values, dtype=np.float64), qs)


@dataclass(frozen=True, eq=False)
class Series:
    """A value per member and key row: ``values[m, r]`` for ``seeds[m]`` and the key
    ``index[r]`` (a tuple of the ``keys`` columns, sorted); where a member has no such
    row, 0 if the column is zero-filled (``zero``), else NaN."""

    keys: tuple[str, ...]
    index: tuple[tuple[Any, ...], ...]
    seeds: tuple[int, ...]
    values: NDArray[np.float64]
    zero: bool = False

    def stats(self, qs: Sequence[float] = QUANTILES) -> dict[str, NDArray[np.float64]]:
        """Per row: ``mean``, the quantiles (``q05``, ...) and ``n`` (members)."""
        return _stats(self.values, qs)

    def rows(self, qs: Sequence[float] = QUANTILES) -> list[dict[str, Any]]:
        """One row per key with the statistics."""
        st = self.stats(qs)
        return [
            {**dict(zip(self.keys, k, strict=True)), **{n: float(v[i]) for n, v in st.items()}}
            for i, k in enumerate(self.index)
        ]

    def column(self, **key: Any) -> NDArray[np.float64]:
        """The members' values (``(members,)``) at the row with these key values."""
        want = tuple(key[k] for k in self.keys)
        return np.asarray(self.values[:, self.index.index(want)], dtype=np.float64)


def _matrix(
    directories: Sequence[Path],
    table: str,
    value: str,
    keys: Sequence[str],
    where: Mapping[str, Any] | None,
    zero: bool,
) -> tuple[pa.Table, NDArray[np.float64]]:
    """``value`` of ``table`` summed per key, for each run directory: the keys (sorted
    by column, numbers as numbers) and ``values[run, key]`` over the union of the keys
    (0 or NaN where a run lacks a key, per ``zero``)."""
    keys = list(keys)
    columns = list(dict.fromkeys([*keys, value, *(where or {})]))
    parts = []
    for m, d in enumerate(directories):
        path = d / f"{table}.parquet"
        if not path.exists() or value not in pq.read_schema(path).names:
            continue
        tab = pq.read_table(path, columns=columns)
        for c, v in (where or {}).items():
            tab = tab.filter(pc.equal(tab[c], v))
        tab = tab.filter(pc.is_valid(tab[value]))
        if tab.num_rows == 0:
            continue
        g = tab.group_by(keys, use_threads=False).aggregate([(value, "sum")])
        g = g.select([*keys, f"{value}_sum"])
        parts.append(g.append_column("_member", pa.array(np.full(g.num_rows, m, np.int64))))
    fill = 0.0 if zero else np.nan
    if not parts:
        return pa.table({k: pa.array([], pa.float64()) for k in keys}), np.full(
            (len(directories), 0), fill
        )
    data = pa.concat_tables(parts, promote_options="permissive")
    uniq = (
        data.select(keys)
        .group_by(keys, use_threads=False)
        .aggregate([])
        .sort_by([(k, "ascending") for k in keys])
    )
    uniq = uniq.append_column("_row", pa.array(np.arange(uniq.num_rows, dtype=np.int64)))
    joined = data.join(uniq, keys=keys, join_type="inner", use_threads=False)
    values = np.full((len(directories), uniq.num_rows), fill)
    x = joined[f"{value}_sum"].to_numpy(zero_copy_only=False).astype(np.float64)
    values[joined["_member"].to_numpy(), joined["_row"].to_numpy()] = x
    return uniq.select(keys), values


def _index(keys: pa.Table) -> tuple[tuple[Any, ...], ...]:
    return tuple(zip(*(keys[c].to_pylist() for c in keys.column_names), strict=True))


def builtin_table_specs() -> dict[str, TableSpec]:
    """The tables the built-in systems declare (``System.tables``): read for stored runs
    written before table specs were stored in the Parquet files."""
    import eranshahr.systems as systems
    from eranshahr.engine.system import System

    out: dict[str, TableSpec] = {}
    for name in getattr(systems, "__all__", ()):
        obj = getattr(systems, name, None)
        if isinstance(obj, type) and issubclass(obj, System):
            out.update(obj.tables)
    return out


@dataclass(frozen=True, eq=False)
class Ensemble:
    """A stored ensemble (see the module docstring): the complete members, in seed
    order."""

    directory: Path
    manifest: Mapping[str, Any]
    seeds: tuple[int, ...]

    @classmethod
    def open(cls, directory: str | Path) -> Ensemble:
        d = Path(directory)
        manifest = json.loads((d / MANIFEST).read_text())
        seeds = tuple(
            s
            for s in (int(x) for x in manifest["seeds"])
            if (_member_dir(d, s) / "run.json").exists()
        )
        return cls(d, manifest, seeds)

    @property
    def description(self) -> Mapping[str, Any]:
        out: Mapping[str, Any] = self.manifest["description"]
        return out

    def member(self, seed: int) -> Path:
        """The directory of the member ``seed``."""
        if seed not in self.seeds:
            raise KeyError(f"no complete member with seed {seed}")
        return _member_dir(self.directory, seed)

    def run_info(self, seed: int) -> dict[str, Any]:
        """The member's ``run.json``."""
        out: dict[str, Any] = json.loads((self.member(seed) / "run.json").read_text())
        return out

    def table(self, seed: int, name: str) -> pa.Table:
        """The member's output table ``name`` (an empty table if it has none)."""
        path = self.member(seed) / f"{name}.parquet"
        return pq.read_table(path) if path.exists() else pa.table({})

    def tables(self) -> tuple[str, ...]:
        """The table names of any member (``events`` excluded)."""
        names = {p.stem for s in self.seeds for p in self.member(s).glob("*.parquet")}
        return tuple(sorted(names - {"events"}))

    def _directories(self) -> list[Path]:
        return [self.member(s) for s in self.seeds]

    def spec(self, table: str) -> TableSpec:
        """How ``table`` is read: the :class:`TableSpec` stored in the members' files,
        else the one a built-in system declares (:func:`builtin_table_specs`, for runs
        stored before specs were), else an undeclared table's default: keyed by ``t``
        and its text columns, every numeric column a value, nothing zero-filled."""
        paths = [d / f"{table}.parquet" for d in self._directories()]
        paths = [p for p in paths if p.exists()]
        for p in paths:
            spec = read_table_spec(p)
            if spec is not None:
                return spec
        known = builtin_table_specs().get(table)
        if known is not None:
            return known
        if not paths:
            return TableSpec()
        schema = pq.read_schema(paths[0])
        text = tuple(f.name for f in schema if f.name != "t" and pa.types.is_string(f.type))
        return TableSpec(("t", *text))

    def events(self, seed: int) -> EventLog:
        """The member's event log, with the causes' provenance (``events.json``)."""
        return EventLog.from_records(json.loads((self.member(seed) / "events.json").read_text()))

    def snapshots(self, seed: int) -> dict[tuple[str, float], NDArray[Any]]:
        path = self.member(seed) / "snapshots.npz"
        return read_snapshots(path) if path.exists() else {}

    def series(
        self,
        table: str,
        value: str,
        *,
        keys: Sequence[str] = ("t",),
        where: Mapping[str, Any] | None = None,
    ) -> Series:
        """``value`` per member and key (rows matching ``where`` with the same ``keys``
        summed; a key a member lacks is 0 if ``value`` is zero-filled in the table's
        :meth:`spec`, else NaN; see :class:`Series`)."""
        zero = value in self.spec(table).zero
        uniq, vals = _matrix(self._directories(), table, value, keys, where, zero)
        return Series(tuple(keys), _index(uniq), self.seeds, vals, zero)

    def field(self, variable: str, t: float) -> NDArray[np.float64]:
        """The snapshot of ``variable`` at ``t`` per member, ``(members, nodes)``."""
        rows = []
        for s in self.seeds:
            snaps = self.snapshots(s)
            if (variable, float(t)) not in snaps:
                raise KeyError(f"seed {s} has no snapshot of {variable!r} at {t}")
            rows.append(np.asarray(snaps[(variable, float(t))], dtype=np.float64))
        return np.vstack(rows)

    def aggregate(self, qs: Sequence[float] = QUANTILES) -> Path:
        """Write ``aggregate/<table>.parquet`` (per table: its :meth:`spec`'s key
        columns, ``column`` (the value column), ``mean``, the quantiles and ``n``, for
        every value column) and ``aggregate/snapshots.npz``; returns the directory."""
        out = self.directory / AGGREGATE
        out.mkdir(exist_ok=True)
        dirs = self._directories()
        for name in self.tables():
            spec = self.spec(name)
            path = next(d / f"{name}.parquet" for d in dirs if (d / f"{name}.parquet").exists())
            schema = pq.read_schema(path)
            keys = [k for k in spec.keys if k in schema.names]
            pieces = []
            for v in spec.value_columns(schema):
                uniq, vals = _matrix(dirs, name, v, keys, None, v in spec.zero)
                tab = uniq.append_column("column", pa.array([v] * uniq.num_rows, pa.string()))
                for sname, arr in _stats(vals, qs).items():
                    tab = tab.append_column(sname, pa.array(arr, pa.float64()))
                pieces.append(tab)
            result = pa.concat_tables(pieces, promote_options="permissive") if pieces else None
            if result is None:
                result = pa.table({"column": pa.array([], pa.string())})
            meta = {b"eranshahr.table": spec.to_json().encode()}
            pq.write_table(result.replace_schema_metadata(meta), out / f"{name}.parquet")
        arrays: dict[str, NDArray[np.float64]] = {}
        keys0 = sorted(self.snapshots(self.seeds[0])) if self.seeds else []
        for var, t in keys0:
            for sname, arr in field_stats(self.field(var, t), qs).items():
                arrays[f"{snapshot_key(var, t)}:{sname}"] = arr
        if arrays:
            write_arrays(out / "snapshots.npz", arrays)
        return out
