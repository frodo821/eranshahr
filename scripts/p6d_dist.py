"""The distributions the border model produces (``docs/p6-distributions.md``).

Runs (``--run``) an ensemble of :class:`~p6d_dist_trace.ModelledOnsetTraced` (the
``ModelledOnset`` of commit 989c18e with diagnostic tables only) into
``<data>/cache/runs/<tag>/``, then (``--analyse``) reads it and writes the figures
``<data>/cache/figures/p6d_dist_*.png`` and the numbers ``<tag>/dist.json``::

    uv run python scripts/p6d_dist.py --run --n 64 --workers 8
    uv run python scripts/p6d_dist.py --analyse

``--check`` runs seed 0 of the traced scenario in-process and compares its tables with a
stored ``ModelledOnset`` member (``--check-tag``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):  # the `scenarios` package and the sibling scripts
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import p6d_dist_trace  # noqa: E402
from eranshahr.analysis import Ensemble, ensemble_directory, run_ensemble  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from scenarios.sasanian import Members  # noqa: E402

T0, T1 = 200.0, 700.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--tag", default="p6d_dist")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--analyse", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-tag", default="p6d_onset7")
    parser.add_argument("--fig-prefix", default="p6d_dist", help="figure file name prefix")
    parser.add_argument(
        "--numbers", default="dist.json", help="the numbers' file name under the runs' tag"
    )
    parser.add_argument(
        "--out-tag",
        default=None,
        help="write the numbers under runs/<out-tag>/ (default: the runs' tag; keeps theirs)",
    )
    parser.add_argument(
        "--scenario", default="ModelledOnsetTraced", help="a class of p6d_dist_trace (§13.21)"
    )
    args = parser.parse_args(argv)
    paths = DataPaths.under(args.data_dir) if args.data_dir else DataPaths.default()
    runs = paths.cache_dir("runs", args.tag)
    factory = Members(getattr(p6d_dist_trace, args.scenario), t0=T0, t1=T1)
    start = time.perf_counter()

    def stamp(text: str) -> None:
        print(f"[{time.perf_counter() - start:7.1f} s] {text}", flush=True)

    if args.check:
        sim = factory(0)
        sim.run()
        stamp("traced seed 0")
        stored = Ensemble.open(
            next((paths.cache_dir("runs", args.check_tag) / "modelledonset").iterdir())
        )
        for tab in ("borders", "polity", "war_exhaustion", "cohesion", "war_beliefs"):
            same = sim.recorder.table(tab).equals(stored.table(0, tab))
            print(f"{tab}: {'same' if same else 'DIFFERENT'}")
    if args.run:
        directory = ensemble_directory(runs, factory)
        run_ensemble(
            factory,
            range(args.n),
            directory,
            workers=args.workers,
            progress=lambda s, sec: stamp(f"seed {s}: {sec:.0f} s"),
        )
        stamp(f"{args.n} members in {directory}")
    if args.analyse:
        import p6d_dist_analysis

        p6d_dist_analysis.FIG_PREFIX = args.fig_prefix
        out = paths.cache_dir("runs", args.out_tag) if args.out_tag else None
        p6d_dist_analysis.analyse(paths, runs, args.numbers, out)
        stamp("analysed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
