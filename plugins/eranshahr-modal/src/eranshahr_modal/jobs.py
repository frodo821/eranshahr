"""The job kinds run on a backend now (``docs/p7-modal.md`` §2): a P7 window of p7-burn
and a stage-1 batch of the p7-drift tables. Each calls the branch's own script entry with
the arguments its documents give; nothing here changes what the script computes."""

from __future__ import annotations

from eranshahr.executors import ScriptJob

P7_WINDOW_SCRIPT = "scripts/p7_burn.py"
"""p7-burn's run script (``docs/p7-burn.md`` §4: ``p7_burn.py window <name> --variant``)."""
DRIFT_SCRIPT = "scripts/p7_sea.py"
"""p7-drift's script (``docs/p7-seafaring.md`` §17: ``p7_sea.py stage1 --months``)."""
DRIFT_STAGE1_REPORTS = "runs/p7-drift-stage1-r2"
"""Where ``p7_sea.py stage1`` writes (its ``STAGE1_REPORTS``, the §17.7 rerun's dir)."""


def p7_window(
    out: str, variant: str, *, seed: int = 0, t0: float = -7200.0, t1: float = 0.0
) -> ScriptJob:
    """``p7_burn.py window <out> --variant <variant> --seed --t0 --t1``; the script writes
    ``runs/<out>``. The defaults are the registered window (-7,200 to 0, seed 0)."""
    argv = ("window", out, "--variant", variant, "--seed", str(seed),
            "--t0", f"{t0:g}", "--t1", f"{t1:g}")  # fmt: skip
    return ScriptJob(P7_WINDOW_SCRIPT, argv, (f"runs/{out}",))


def drift_stage1(
    months: tuple[int, ...], *, share: float | None = None, chunk: int | None = None
) -> ScriptJob:
    """``p7_sea.py stage1 --months ...`` (the registered stage 1 when ``share`` and
    ``chunk`` are None). Smoke jobs only: ``share``, a smaller share of the pairs than
    §17.1's 10 % (drawn by the script's own ``stage1_pairs``); ``chunk``, the tasks run
    together (``STAGE1_CHUNK``; the tables do not depend on it, §17.6)."""
    argv = ("stage1", "--months", *(str(m) for m in months))
    overrides: tuple[tuple[str, object], ...] = ()
    if share is not None:
        overrides += (("p7_sea.STAGE1_SHARE", float(share)),)
    if chunk is not None:
        overrides += (("p7_sea.STAGE1_CHUNK", int(chunk)),)
    return ScriptJob(DRIFT_SCRIPT, argv, (DRIFT_STAGE1_REPORTS,), overrides)


def script(path: str, argv: tuple[str, ...], outputs: tuple[str, ...]) -> ScriptJob:
    """Any other script entry (e.g. stage 2 of the drift tables once it exists)."""
    return ScriptJob(path, argv, outputs)
