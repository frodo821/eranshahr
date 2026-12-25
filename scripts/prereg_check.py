"""The observable pre-check (``docs/p7-procedure.md``): before a stage's pre-registration is
committed, every band must be measurable from what its registered variant records.

    uv run python scripts/prereg_check.py <module> <prefix> --out <check.json> \\
        [--t0 -400] [--years 3] [--map modal-swS=swS-snap ...]

``<module>`` is a stage's script module (e.g. ``p7_swida``) that defines

- ``PREREG``: band name -> ``(run suffix, metric path, low, high)`` (the judge's table);
- ``run_metrics(run) -> dict``: the record of one run that the metric paths index (the
  stage's own metric code, the same the judge reads);
- optionally ``PRECHECK_NONE_OK``: metric path endings whose ``None`` is a value (e.g. a
  take-off that never happened), and ``precheck_variant(suffix) -> variant`` (default: the
  suffix without ``modal-``, a key of ``p7_burn.VARIANTS``).

For each variant the bands use, a short local window of the variant (``p7_burn.py window``,
``--years`` years from ``--t0``, snapshots in the window) is run to the new run dir
``<prefix>-<variant>`` under ``data/cache/runs`` (an existing one with ``summary.json`` is
read, never rewritten). The stage's ``run_metrics`` then reads it with every time-keyed array
(``name@<year>`` in a run's ``.npz``) answered by the same name's array of the window: the
check is whether the variant **records** the name, not its value. A band is

- ``ok``: the metric path has a value;
- ``missing``: no value, and a value as soon as the names the run did not record (listed)
  are answered by a constant node array: the variant does not record what the band needs
  (the p7-swidA W1-W3 case);
- ``empty``: the record holds the path with an explicit ``None`` either way: the short
  window's state gives none, or a name not recorded is not a node array (the names not
  recorded are listed; read the band by hand);
- ``absent``: the record has no such path, also with the names not recorded answered (a
  typo in the path, or a section the metrics never write);
- ``nonfinite``: the value is NaN or infinite;
- ``error``: the metrics raised on the run.

Exit status 1 when a band is not ``ok``. An explicit ``None`` at a path ending in
``PRECHECK_NONE_OK`` counts as ``ok``; an absent path never does (p7-fix2).

A short window is reused only if it is verifiably the same window: its record
``precheck-window.json`` (written by this script next to the run) and the run's own
``meta.json`` and snapshot list must match the variant, the years, the snapshot list, the
variant's options and the code version asked for (p7-fix2); otherwise the check stops and
asks for a new prefix.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402


class AnyTime:
    """A run's ``.npz`` whose ``name@<year>`` keys are answered by ``name``'s array at any
    recorded year (the last); the names asked for but not recorded are added to
    ``missing``."""

    def __init__(self, npz: Any, missing: set[str], fill: Any = None) -> None:
        self._z = npz
        self._missing = missing
        self._fill = fill
        self.files = list(npz.files)
        self._by_name: dict[str, str] = {}
        for k in self.files:
            if "@" in k:
                self._by_name[k.split("@", 1)[0]] = k  # the last recorded year

    def _key(self, key: str) -> str | None:
        if key in self.files:
            return key
        if "@" in key:
            name = key.split("@", 1)[0]
            if name in self._by_name:
                return self._by_name[name]
        self._missing.add(key.split("@", 1)[0] if "@" in key else key)
        return None

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if self._key(key) is not None:
            return True
        return self._fill is not None and "@" in key

    def __getitem__(self, key: str) -> Any:
        k = self._key(key)
        if k is None:
            if self._fill is not None and "@" in key:
                return self._fill
            raise KeyError(key)
        return self._z[k]

    def get(self, key: str, default: Any = None) -> Any:
        k = self._key(key)
        return default if k is None else self._z[k]

    def keys(self) -> list[str]:
        return list(self.files)

    def __iter__(self) -> Iterator[str]:
        return iter(self.files)

    def close(self) -> None:
        self._z.close()

    def __enter__(self) -> AnyTime:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@contextlib.contextmanager
def any_time(run: Path, missing: set[str], fill: Any = None) -> Iterator[None]:
    """While active, ``np.load`` of a ``.npz`` under ``run`` returns :class:`AnyTime` (with
    ``fill`` for the names not recorded, if given)."""
    real = np.load
    root = Path(run).resolve()

    def load(file: Any, *a: Any, **k: Any) -> Any:
        out = real(file, *a, **k)
        try:
            under = Path(file).resolve().is_relative_to(root)
        except TypeError:
            under = False
        if under and hasattr(out, "files"):
            return AnyTime(out, missing, fill)
        return out

    np.load = load
    try:
        yield
    finally:
        np.load = real


def get_path(rec: Any, path: str) -> Any:
    cur: Any = rec
    for part in path.split("/"):
        if cur is None:
            return None
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


def lookup(rec: Any, path: str) -> tuple[str, Any]:
    """``(kind, value)`` of ``path`` (``a/b/c``) in the record ``rec``: ``"value"`` (a
    finite number or another object), ``"none"`` (the key is there with ``None``),
    ``"nonfinite"`` (NaN or infinite) or ``"absent"`` (no such key, also below an explicit
    ``None``)."""
    cur: Any = rec
    for part in path.split("/"):
        if not isinstance(cur, dict) or part not in cur:
            return "absent", None
        cur = cur[part]
    if cur is None:
        return "none", None
    if isinstance(cur, (int, float)) and not math.isfinite(float(cur)):
        return "nonfinite", cur
    return "value", cur


def band_verdict(
    rec: Any, path: str, lo: float, hi: float, none_ok: tuple[str, ...] = ()
) -> dict[str, Any]:
    """A judge's verdict of one band on one run's record ``rec`` (``None``: no such run):
    ``pass`` is ``lo <= value <= hi`` for a finite value, ``True`` for an explicit ``None``
    at a path ending in ``none_ok`` (e.g. a take-off that never happened), and ``None``
    (not judged) for no run, an absent path, a non-finite value or any other ``None``."""
    if rec is None:
        return {"value": None, "status": "no_run", "pass": None}
    kind, v = lookup(rec, path)
    if kind == "value":
        return {"value": v, "status": kind, "pass": bool(lo <= float(v) <= hi)}
    if kind == "none" and path.endswith(none_ok):
        return {"value": None, "status": kind, "pass": True}
    return {"value": v if kind == "nonfinite" else None, "status": kind, "pass": None}


def judge_run(
    bands: dict[str, tuple[str, str, float, float]],
    metrics: Callable[[Path], dict[str, Any]],
    run: Path,
    none_ok: tuple[str, ...] = (),
) -> dict[str, dict[str, Any]]:
    """The verdict of each band in ``bands`` (all on the same run ``run``)."""
    missing: set[str] = set()
    out: dict[str, dict[str, Any]] = {}
    try:
        with any_time(run, missing):
            rec = metrics(run)
    except Exception as exc:  # the stage's metrics on a short window
        for name, (_r, path, _lo, _hi) in bands.items():
            out[name] = {"path": path, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        return out
    filled: Any = None
    if missing and any(lookup(rec, b[1])[0] in ("none", "absent") for b in bands.values()):
        # which bands the names not recorded decide: answer them with a constant node array
        n = len(np.load(Path(run) / "mass.npy"))
        try:
            with any_time(run, set(), np.full(n, 0.5)):
                filled = metrics(run)
        except Exception:  # the stand-in has the wrong shape for some name
            filled = None
    for name, (_r, path, _lo, _hi) in bands.items():
        kind, _v = lookup(rec, path)
        fkind = None if filled is None else lookup(filled, path)[0]
        if kind == "value" or (kind == "none" and path.endswith(none_ok)):
            st = "ok"
        elif kind == "nonfinite":
            st = "nonfinite"
        elif fkind == "value":
            st = "missing"  # a value as soon as the names not recorded are there
        elif kind == "absent" and fkind in (None, "absent"):
            st = "absent"  # no such path at all (never ok, whatever none_ok says)
        else:
            st = "empty"
        out[name] = {"path": path, "status": st, "has_value": kind == "value",
                     "not_recorded": sorted(missing) if st != "ok" else []}  # fmt: skip
    return out


CODE_PATHS = ("src", "scripts", "scenarios", "pyproject.toml", "uv.lock")
"""The tracked paths whose content is a short window's code version."""
WINDOW_RECORD = "precheck-window.json"
"""The record of a short window, written next to its run (:func:`short_window`)."""


def code_version() -> str | None:
    """A digest of the committed :data:`CODE_PATHS` at ``HEAD`` (their tree entries), or
    ``None`` if any of them has an uncommitted change or an untracked file."""
    git = ["git", "-C", str(ROOT)]
    dirty = subprocess.run([*git, "status", "--porcelain", "--", *CODE_PATHS],
                           capture_output=True, text=True, check=True).stdout  # fmt: skip
    if dirty.strip():
        return None
    tree = subprocess.run([*git, "ls-tree", "-r", "HEAD", "--", *CODE_PATHS],
                          capture_output=True, text=True, check=True).stdout  # fmt: skip
    return hashlib.sha256(tree.encode()).hexdigest()


def _variant_changes(variant: str) -> dict[str, Any]:
    import p7_burn

    _sc, changes = p7_burn.scenario(variant)
    out: dict[str, Any] = changes
    return out


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))  # as a run's meta.json writes it


def _window_differences(out: Path, want: dict[str, Any]) -> list[str]:
    """What differs between the finished window ``out`` and the window ``want``."""
    rec_p = out / WINDOW_RECORD
    if not rec_p.exists():
        return [f"no record {WINDOW_RECORD} (a window of before p7-fix2)"]
    rec = json.loads(rec_p.read_text())
    if rec.get("code") is None:
        return ["its code was not committed when it ran"]
    diff = [f"{k}: {rec.get(k)!r} there, {want[k]!r} asked" for k in want
            if rec.get(k) != want[k]]  # fmt: skip
    meta = json.loads((out / "meta.json").read_text())
    for k, mk in (("variant", "variant"), ("t0", "t0"), ("t1", "t1"), ("changes", "changes")):
        if meta.get(mk) != want[k]:
            diff.append(f"meta.json {mk}: {meta.get(mk)!r} there, {want[k]!r} asked")
    with np.load(out / "run" / "snapshots.npz") as z:
        times = sorted({float(x) for k in z.files if k.endswith(".times") for x in z[k]})
    if times != want["snap_at"]:
        diff.append(f"snapshots: {times} there, {want['snap_at']} asked")
    return diff


def short_window(
    variant: str,
    name: str,
    t0: float,
    years: int,
    *,
    root: Path | None = None,
    launch: Callable[[list[str]], Any] | None = None,
    version: Callable[[], str | None] = code_version,
    changes: Callable[[str], dict[str, Any]] = _variant_changes,
) -> Path:
    """A ``years``-year local window of ``variant`` from ``t0`` with snapshots in it (the
    run dir ``<root>/<name>``, default ``data/cache/runs``). A finished one is reused only
    if it is the same window (module docstring), never rewritten; otherwise stop."""
    if root is None:
        from eranshahr.data import DataPaths

        root = DataPaths.default().cache_dir("runs")
    out: Path = Path(root) / name
    t1 = t0 + years
    want = {"variant": variant, "t0": float(t0), "t1": float(t1),
            "snap_at": [float(t1 - 1), float(t1)], "changes": _jsonable(changes(variant)),
            "code": version()}  # fmt: skip
    if (out / "summary.json").exists():
        diff = _window_differences(out, want)
        if want["code"] is None:
            diff.append("the code asked for is not committed")
        if diff:
            raise SystemExit(f"{out} differs from the window asked for (use a new prefix): "
                             + "; ".join(diff))  # fmt: skip
        return out
    if out.exists():
        raise SystemExit(f"{out} exists unfinished: use a new prefix")
    cmd = [sys.executable, str(ROOT / "scripts" / "p7_burn.py"), "window", name,
           "--variant", variant, "--t0", f"{t0:g}", "--t1", f"{t1:g}",
           "--snap-at", f"{t1 - 1:g}", f"{t1:g}"]  # fmt: skip
    if launch is None:
        subprocess.run(cmd, check=True, cwd=ROOT)
    else:
        launch(cmd)
    rec = out / WINDOW_RECORD
    if rec.exists():  # never overwrite
        raise FileExistsError(rec)
    rec.write_text(json.dumps(want, indent=1) + "\n")
    return out


def check(
    mod: Any,
    prefix: str,
    t0: float,
    years: int,
    mapping: dict[str, str],
    runner: Callable[[str, str, float, int], Path] = short_window,
) -> dict[str, Any]:
    """The observable pre-check of ``mod``'s ``PREREG`` (module docstring)."""
    prereg: dict[str, tuple[str, str, float, float]] = dict(mod.PREREG)
    none_ok = tuple(getattr(mod, "PRECHECK_NONE_OK", ()))
    variant_of = getattr(mod, "precheck_variant", None)

    def variant(suffix: str) -> str:
        if suffix in mapping:
            return mapping[suffix]
        if variant_of is not None:
            return str(variant_of(suffix))
        return suffix.removeprefix("modal-")

    by_variant: dict[str, dict[str, tuple[str, str, float, float]]] = {}
    for name, band in prereg.items():
        by_variant.setdefault(variant(band[0]), {})[name] = band
    bands: dict[str, Any] = {}
    runs: dict[str, str] = {}
    for v, bs in by_variant.items():
        run = runner(v, f"{prefix}-{v}", t0, years)
        runs[v] = str(run)
        for name, res in judge_run(bs, mod.run_metrics, run, none_ok).items():
            bands[name] = {"run": bs[name][0], "variant": v, **res}
    bad = sorted(n for n, b in bands.items() if b["status"] != "ok")
    return {"module": mod.__name__, "t0": t0, "years": years, "runs": runs,
            "bands": {n: bands[n] for n in prereg}, "not_ok": bad}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("module", help="the stage's script module (defines PREREG, run_metrics)")
    ap.add_argument("prefix", help="the short windows' run dirs: <prefix>-<variant>")
    ap.add_argument("--out", required=True, help="the report (a new file)")
    ap.add_argument("--t0", type=float, default=-400.0)
    ap.add_argument("--years", type=int, default=3)
    ap.add_argument("--map", action="append", default=[],
                    help="run suffix=variant (e.g. modal-swS=swS-snap)")  # fmt: skip
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    mapping = dict(m.split("=", 1) for m in args.map)
    mod = importlib.import_module(args.module)
    res = check(mod, args.prefix, args.t0, args.years, mapping)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for n, b in res["bands"].items():
        extra = ", ".join(b.get("not_recorded", [])) or b.get("error", "")
        print(f"{n:6s} {b['variant']:22s} {b['status']:8s} {b['path']}  {extra}")
    print("not ok:", res["not_ok"] or "none")
    sys.exit(1 if res["not_ok"] else 0)


if __name__ == "__main__":
    main()
