"""G4 entry condition (``docs/global.md`` §6 G4): the regional runs are bit-identical
before and after a refactor.

    uv run python scripts/g4_identity.py run <out> [--which p4 p6d]
    uv run python scripts/g4_identity.py compare <a> <b>

``run`` writes the P4 baseline (``Baseline``, seed 1, 200-700), the P6d model mode
(``Modelled``, seed 0, 200-700), the P6c historical mode (``Historical``, seed 1,
200-700; G5) and the current ``ModelledOnset`` (``p6d_dist_trace.ModelledOnsetTraced``,
seed 0, 200-700, as ``runs/p6d_dist2``; G6) to ``<out>/<which>``; ``compare`` compares
every table (Parquet, by value with NaN equal), the snapshots and ``run.json`` (except the
scenario fingerprint and timings) of two such directories, or of one against a stored run.
The ``war_onset`` frontier lengths (and the hazards and event magnitudes from them) differ
in the last bit between two processes unless ``PYTHONHASHSEED`` is fixed (a sum over a
set's order); run both sides with ``PYTHONHASHSEED=0`` for a bit-level comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):  # the `scenarios` package and p6d_dist_trace
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402

RUNS = {
    "p4": ("scenarios.sasanian", "Baseline", 1),
    "p6d": ("scenarios.sasanian_borders", "Modelled", 0),
    "p6c": ("scenarios.sasanian_borders", "Historical", 1),
    "onset": ("p6d_dist_trace", "ModelledOnsetTraced", 0),
}


def run(out: Path, which: list[str]) -> None:
    import importlib

    from scenarios.sasanian import Members

    for w in which:
        mod, cls, seed = RUNS[w]
        scenario = getattr(importlib.import_module(mod), cls)
        t = time.perf_counter()
        sim = Members(scenario, 200.0, 700.0)(seed)
        sim.run()
        sim.write(out / w)
        print(f"{w}: {time.perf_counter() - t:.1f}s", flush=True)


_SKIP = {"fingerprint", "timings_s", "code", "seconds", "wall_seconds"}


def _strip(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in _SKIP}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def compare(a: Path, b: Path) -> bool:
    import pyarrow.parquet as pq

    ok = True
    names = sorted({p.name for p in a.iterdir()} | {p.name for p in b.iterdir()})
    for name in names:
        pa, pb = a / name, b / name
        if not (pa.exists() and pb.exists()):
            print(f"  {name}: only in {'a' if pa.exists() else 'b'}")
            ok = False
            continue
        if name.endswith(".parquet"):
            da, db = pq.read_table(pa), pq.read_table(pb)
            same = da.column_names == db.column_names and da.num_rows == db.num_rows
            if same:
                for c in da.column_names:
                    x = da.column(c).to_numpy(zero_copy_only=False)
                    y = db.column(c).to_numpy(zero_copy_only=False)
                    if x.dtype.kind == "f":
                        eq = np.array_equal(x, y, equal_nan=True)
                    else:
                        eq = da.column(c).to_pylist() == db.column(c).to_pylist()
                    if not eq:
                        same = False
                        print(f"  {name}: column {c} differs")
                        break
            else:
                print(f"  {name}: shape/columns {da.num_rows} {db.num_rows}")
            ok &= same
            print(f"  {name}: {'same' if same else 'DIFFERENT'}")
        elif name.endswith(".npz"):
            za, zb = np.load(pa), np.load(pb)
            same = sorted(za.files) == sorted(zb.files) and all(
                np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f") for k in za.files
            )
            ok &= same
            print(f"  {name}: {'same' if same else 'DIFFERENT'}")
        elif name == "run.json":
            ja, jb = _strip(json.loads(pa.read_text())), _strip(json.loads(pb.read_text()))
            same = ja == jb
            if not same:
                for k in sorted(set(ja) | set(jb)):
                    if ja.get(k) != jb.get(k):
                        print(f"  run.json: key {k} differs")
            ok &= same
            print(f"  {name}: {'same' if same else 'DIFFERENT'} (fingerprint, timings ignored)")
        elif name.endswith(".json"):
            same = json.loads(pa.read_text()) == json.loads(pb.read_text())
            ok &= same
            print(f"  {name}: {'same' if same else 'DIFFERENT'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--which", nargs="+", default=list(RUNS))
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.out, args.which)
        return 0
    ok = compare(args.a, args.b)
    print("IDENTICAL" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
