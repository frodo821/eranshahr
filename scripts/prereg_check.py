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
- ``empty``: no value either way: the short window's state gives none, or a name not
  recorded is not a node array (the names not recorded are listed; read the band by hand);
- ``error``: the metrics raised on the run.

Exit status 1 when a band is not ``ok`` (``PRECHECK_NONE_OK`` paths count as ``ok``).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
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
    if missing and any(get_path(rec, b[1]) is None for b in bands.values()):
        # which bands the names not recorded decide: answer them with a constant node array
        n = len(np.load(Path(run) / "mass.npy"))
        try:
            with any_time(run, set(), np.full(n, 0.5)):
                filled = metrics(run)
        except Exception:  # the stand-in has the wrong shape for some name
            filled = None
    for name, (_r, path, _lo, _hi) in bands.items():
        v = get_path(rec, path)
        if v is not None or path.endswith(none_ok):
            st = "ok"
        elif filled is not None and get_path(filled, path) is not None:
            st = "missing"  # a value as soon as the names not recorded are there
        else:
            st = "empty"
        out[name] = {"path": path, "status": st, "has_value": v is not None,
                     "not_recorded": sorted(missing) if st != "ok" else []}  # fmt: skip
    return out


def short_window(variant: str, name: str, t0: float, years: int) -> Path:
    """A ``years``-year local window of ``variant`` from ``t0`` with snapshots in it (the
    run dir ``data/cache/runs/<name>``; an existing finished one is reused, never rewritten)."""
    from eranshahr.data import DataPaths

    out: Path = DataPaths.default().cache_dir("runs") / name
    if (out / "summary.json").exists():
        return out
    if out.exists():
        raise SystemExit(f"{out} exists unfinished: use a new prefix")
    t1 = t0 + years
    cmd = [sys.executable, str(ROOT / "scripts" / "p7_burn.py"), "window", name,
           "--variant", variant, "--t0", f"{t0:g}", "--t1", f"{t1:g}",
           "--snap-at", f"{t1 - 1:g}", f"{t1:g}"]  # fmt: skip
    subprocess.run(cmd, check=True, cwd=ROOT)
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
