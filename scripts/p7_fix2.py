"""P7 fix2 (docs/p7-fix2.md): the Near-East metrics of saved runs recomputed with the farm
persons as the denominator (review §3.1), and the bands that read them judged again. Read
only: the runs are not touched; each output is a new file.

    uv run python scripts/p7_fix2.py near-east <out.json> <run> [...]
    uv run python scripts/p7_fix2.py rejudge <module> <old metrics.json> <near-east.json> <out.json>

``<run>`` is a run dir under ``data/cache/runs`` (a Modal run's ``<name>`` is read from
``<name>/out/runs/<name>``). ``rejudge`` replaces the ``near_east`` section of each run's
record in the old metrics with the recomputed one (a run only in the recomputed file is
added) and judges ``<module>``'s ``PREREG``
(``p7_swida`` or ``p7_fix1``) with ``p7_swida.judge``; only the bands whose path starts with
``near_east/`` are written (the others read sections that did not change).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def run_dir(root: Path, name: str) -> Path:
    """The run dir of ``name`` (a Modal run's output inside its job dir, if there)."""
    nested = root / name / "out" / "runs" / Path(name).name
    return nested if nested.is_dir() else root / name


def cmd_near_east(args: argparse.Namespace) -> None:
    import p7_swida
    from eranshahr.data import DataPaths

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    root = DataPaths.default().cache_dir("runs")
    g = p7_swida._geo()
    res = {Path(r).name: p7_swida.near_east_metrics(run_dir(root, r), g) for r in args.runs}
    out.write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items():
        w = v.get("winter_crop_persons@-2200", float("nan"))
        print(f"{k:36s} takeoff {v['takeoff']!s:>8s} "
              f"(all persons {v['takeoff_all_persons']!s:>8s})"
              f"  -2200: {v['crop_persons@-2200']:.6g} "
              f"({v['crop_persons_all_persons@-2200']:.6g})  winter -2200: {w:.6g}")  # fmt: skip


def rejudge(
    prereg: dict[str, tuple[str, str, float, float]],
    old: dict[str, Any],
    near_east: dict[str, Any],
    none_ok: tuple[str, ...],
) -> dict[str, Any]:
    """The ``near_east/`` bands of ``prereg`` judged on ``old`` with each run's
    ``near_east`` section replaced by ``near_east[run]`` (a run without one keeps no
    section: not judged; a run only in ``near_east`` is added with that section)."""
    import p7_swida

    res = {}
    for name in {**old, **near_east}:
        rec = {k: v for k, v in old.get(name, {}).items() if k != "near_east"}
        if name in near_east:
            rec["near_east"] = near_east[name]
        res[name] = rec
    bands = {k: b for k, b in prereg.items() if b[1].startswith("near_east/")}
    return p7_swida.judge(res, bands, none_ok)


def cmd_rejudge(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    mod = importlib.import_module(args.module)
    old = json.loads(Path(args.metrics).read_text())
    ne = json.loads(Path(args.near_east).read_text())
    res = rejudge(dict(mod.PREREG), old, ne, tuple(getattr(mod, "PRECHECK_NONE_OK", ())))
    out.write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items():
        print(f"{k:4s} {v['run']:22s} {v['value']!s:>12s} {v['band']} {v['pass']} {v['status']}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("near-east")
    n.add_argument("out")
    n.add_argument("runs", nargs="+")
    j = sub.add_parser("rejudge")
    j.add_argument("module")
    j.add_argument("metrics")
    j.add_argument("near_east")
    j.add_argument("out")
    args = ap.parse_args()
    {"near-east": cmd_near_east, "rejudge": cmd_rejudge}[args.cmd](args)


if __name__ == "__main__":
    main()
