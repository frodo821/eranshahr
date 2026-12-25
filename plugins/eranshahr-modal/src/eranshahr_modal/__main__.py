"""Command line of the executor backends (``docs/p7-modal.md`` §5).

    python -m eranshahr_modal run --backend {local,modal} --source <rev|worktree> \\
        --name <new run dir> p7-window --variant both --t0 -7200 --t1 -6900
    python -m eranshahr_modal run ... drift-stage1 --months 7 [--share 0.001]
    python -m eranshahr_modal spawn ... | collect <run dir> [--wait s] [--grace s]
    python -m eranshahr_modal watch <run dir> ... [--every 600] [--cap-hours 30]
    python -m eranshahr_modal plan-upload <reads.json> ... [--upload]
    python -m eranshahr_modal compare <run a> <run b>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from eranshahr import plugins
from eranshahr.data import DataPaths
from eranshahr.executors import ScriptJob
from eranshahr_modal import jobs
from eranshahr_modal.backend import MEMORY_MIB, TIMEOUT_S


def _job(args: argparse.Namespace) -> ScriptJob:
    if args.kind == "p7-window":
        return jobs.p7_window(args.out or args.name, args.variant, seed=args.seed,
                              t0=args.t0, t1=args.t1)  # fmt: skip
    if args.kind == "drift-stage1":
        return jobs.drift_stage1(tuple(args.months), share=args.share, chunk=args.chunk)
    return jobs.script(args.script, tuple(args.arg), tuple(args.output))


def _executor(args: argparse.Namespace) -> Any:
    if args.backend == "modal":
        from eranshahr_modal.backend import ModalExecutor

        return ModalExecutor(cpu=args.cpu, memory_mib=args.memory, timeout_s=args.timeout,
                             inputs=not args.no_inputs,
                             environment=args.environment)  # fmt: skip
    if args.backend == "local":
        from eranshahr.executors import LocalExecutor

        return LocalExecutor(exclude=tuple(args.exclude))
    return plugins.create(plugins.EXECUTORS, args.backend)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "spawn"):
        r = sub.add_parser(name)
        r.add_argument("--backend", default="local")
        r.add_argument("--source", required=True, help="a commit, branch or worktree path")
        r.add_argument("--name", required=True, help="the new run dir under data/cache/runs")
        r.add_argument("--cpu", type=float, default=1.0)
        r.add_argument("--memory", type=int, default=MEMORY_MIB, help="MiB")
        r.add_argument("--timeout", type=int, default=TIMEOUT_S, help="seconds")
        r.add_argument("--no-inputs", action="store_true", help="a job that reads no data")
        r.add_argument("--exclude", action="append", default=[],
                       help="local: leave a data entry out (e.g. cache/reba2016)")  # fmt: skip
        k = r.add_subparsers(dest="kind", required=True)
        w = k.add_parser("p7-window")
        w.add_argument("--variant", required=True)
        w.add_argument("--out", default=None, help="the script's run name (default: --name)")
        w.add_argument("--seed", type=int, default=0)
        w.add_argument("--t0", type=float, default=-7200.0)
        w.add_argument("--t1", type=float, default=0.0)
        d = k.add_parser("drift-stage1")
        d.add_argument("--months", type=int, nargs="+", required=True)
        d.add_argument("--share", type=float, default=None, help="smoke: share of pairs")
        d.add_argument("--chunk", type=int, default=None, help="smoke: tasks run together")
        s = k.add_parser("script")
        s.add_argument("--script", required=True)
        s.add_argument("--output", action="append", required=True)
        s.add_argument("arg", nargs="*")
    pr = sub.add_parser("probe", help="the machine of a Modal container of the source")
    pr.add_argument("--source", required=True)
    c = sub.add_parser("collect")
    c.add_argument("run_dir")
    c.add_argument("--wait", type=float, default=0.0, help="seconds to wait")
    c.add_argument("--grace", type=float, default=None,
                   help="seconds a failed status may last before it counts (a preempted "
                        "input is restarted; default RESTART_GRACE_S)")  # fmt: skip
    wt = sub.add_parser("watch", help="collect run dirs until all end (self-terminating)")
    wt.add_argument("run_dirs", nargs="+")
    wt.add_argument("--every", type=float, default=600.0, help="seconds between polls")
    wt.add_argument(
        "--cap-hours", type=float, default=30.0, help="stop after this long (timeout + grace)"
    )
    wt.add_argument("--grace", type=float, default=None)
    p = sub.add_parser("plan-upload")
    p.add_argument("reads", nargs="+", help="reads.json of local runs of the jobs")
    p.add_argument("--upload", action="store_true", help="upload after the checks pass")
    p.add_argument("--verify", action="store_true", help="check the Volume against the plan")
    p.add_argument("--skip", action="append", default=[],
                   help="leave out paths with this prefix (e.g. cache/hydrorivers)")  # fmt: skip
    p.add_argument("--limit-gb", type=float, default=50.0)
    cmp = sub.add_parser("compare")
    cmp.add_argument("a")
    cmp.add_argument("b")
    cmp.add_argument("--out", default=None, help="write the differences as JSON")
    for sp in sub.choices.values():
        sp.add_argument(
            "--environment", default=None,
            help="Modal environment ($ERANSHAHR_MODAL_ENVIRONMENT, else staging)")  # fmt: skip
    args = ap.parse_args()

    runs = DataPaths.default().cache_dir("runs").absolute()
    if args.cmd in ("run", "spawn"):
        job = _job(args)
        ex = _executor(args)
        run_dir = runs / args.name
        meta = (ex.spawn if args.cmd == "spawn" else ex.run)(job, args.source, run_dir)
        keep = ("backend", "returncode", "wall_s", "cpu_s", "max_rss_gb", "cost_usd_floor",
                "call_id")  # fmt: skip
        print(json.dumps({k: meta.get(k) for k in keep}, indent=1))
    elif args.cmd == "probe":
        from eranshahr_modal.backend import ModalExecutor

        print(json.dumps(ModalExecutor(environment=args.environment).probe(args.source), indent=1))
    elif args.cmd == "collect":
        from eranshahr_modal.backend import JobExitError, JobFailedError, ModalExecutor

        try:
            res = ModalExecutor(environment=args.environment).collect(
                Path(args.run_dir), timeout=args.wait, restart_grace_s=args.grace
            )
        except (JobFailedError, JobExitError) as exc:  # terminal, or the job's exit code
            print(f"failed: {exc}")
            sys.exit(3)
        print("still running" if res is None else json.dumps(res.get("wall_s")))
    elif args.cmd == "watch":
        from eranshahr_modal.backend import ModalExecutor, watch

        ex = ModalExecutor(environment=args.environment)
        states = watch(ex, [Path(d) for d in args.run_dirs], every_s=args.every,
                       cap_s=args.cap_hours * 3600.0, grace_s=args.grace)  # fmt: skip
        vals = set(states.values())
        sys.exit(3 if "failed" in vals else 4 if "running" in vals else 0)
    elif args.cmd == "plan-upload":
        from eranshahr_modal.volume import plan_upload, print_plan, upload

        plan = plan_upload([Path(r) for r in args.reads], DataPaths.default(), tuple(args.skip))
        print_plan(plan)
        if not plan["ok"]:
            sys.exit("not uploading: " + "; ".join(plan["problems"]))
        if plan["total_bytes"] > args.limit_gb * 2**30:
            sys.exit(f"not uploading: over {args.limit_gb} GB")
        if args.upload:
            upload(plan, args.environment)
        if args.verify:
            from eranshahr_modal.volume import verify

            res = verify(plan, args.environment)
            print(json.dumps({k: v[:20] if isinstance(v, list) else v for k, v in res.items()}))
            if not res["ok"]:
                sys.exit("the Volume does not match the plan")
    elif args.cmd == "compare":
        from eranshahr_modal.compare import compare_runs

        res = compare_runs(Path(args.a), Path(args.b))
        text = json.dumps(res, indent=1, default=float)
        if args.out:
            Path(args.out).write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
