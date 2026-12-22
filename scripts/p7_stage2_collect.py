"""Self-terminating collector of the stage 2 Modal jobs (docs/p7-seafaring.md §18.5).

    uv run --group modal python scripts/p7_stage2_collect.py <log dir> <run dir> ...

Every ``--every`` seconds it collects the finished jobs (``ModalExecutor.collect``); when
all have returned 0 it merges them once (``p7_sea.py stage2-merge``) and exits. It also
exits after ``--hours`` or when a job has failed (no merge). It writes ``log.txt`` and
``status.json`` in the log dir and nothing else outside the run dirs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log_dir", type=Path)
    ap.add_argument("run_dirs", type=Path, nargs="+")
    ap.add_argument("--every", type=float, default=600.0)
    ap.add_argument("--hours", type=float, default=36.0)
    ap.add_argument("--reports", default="runs/p7-drift-stage2-merged")
    ap.add_argument(
        "--merge-arg", action="append", default=[], help="an extra stage2-merge argument"
    )
    args = ap.parse_args()
    from eranshahr_modal.backend import ModalExecutor

    args.log_dir.mkdir(parents=True, exist_ok=True)
    log = (args.log_dir / "log.txt").open("a")

    def say(msg: str) -> None:
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        log.flush()

    ex = ModalExecutor()
    end = time.time() + args.hours * 3600.0
    state: dict[str, str] = {}
    while True:
        for d in args.run_dirs:
            if state.get(d.name) in ("done", "failed"):
                continue
            if (d / "meta.json").is_file():
                rc = json.loads((d / "meta.json").read_text()).get("returncode")
                state[d.name] = "done" if rc == 0 else "failed"
                continue
            try:
                res = ex.collect(d, timeout=0)
            except Exception as e:  # a failed job (or a download error): record, go on
                state[d.name] = "failed"
                say(f"{d.name}: {type(e).__name__}: {e}")
                continue
            state[d.name] = "running" if res is None else "done"
            if res is not None:
                say(f"{d.name}: done, {res.get('wall_s', 0):.0f} s, RSS {res.get('max_rss_gb')}")
        counts = {k: sum(v == k for v in state.values()) for k in ("done", "running", "failed")}
        (args.log_dir / "status.json").write_text(
            json.dumps({"counts": counts, "jobs": state, "time": time.time()}, indent=1) + "\n"
        )
        if counts["failed"]:
            say(f"stopping: {counts['failed']} failed, no merge")
            break
        if counts["done"] == len(args.run_dirs):
            say("all collected: merging")
            cmd = ["uv", "run", "python", "scripts/p7_sea.py", "stage2-merge", "--reports",
                   args.reports, *args.merge_arg,
                   "--from", *(str(d) for d in args.run_dirs)]  # fmt: skip
            with (args.log_dir / "merge-log.txt").open("w") as f:
                rc = subprocess.run(
                    ["/usr/bin/time", "-l", *cmd], stdout=f, stderr=subprocess.STDOUT
                ).returncode
            say(f"merge returned {rc}")
            break
        if time.time() > end:
            say(f"stopping: {args.hours} h passed, {counts}")
            break
        time.sleep(args.every)
    log.close()
    sys.exit(0)


if __name__ == "__main__":
    main()
