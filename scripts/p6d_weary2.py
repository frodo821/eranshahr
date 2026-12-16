"""The weariness of the war in the terms before and after §13.23's fixes
(``docs/p6-borders.md`` §13.23; analysis only): for each war year of the Rome-Persia
wars, the gap of the bargaining range without the weariness and each side's weariness
*as it acts on the terms*, from two stored ensembles: ``p6d_fix1_dist`` (§13.21:
``X_w = 1 - exp(-W_w)``) and ``p6d_weary2_dist`` (``weariness_stake``:
``X_w = 1 - exp(-r W_w Y / V)``). Writes ``<data>/cache/figures/p6d_weary2_terms.png``.

The stake rate ``r Y / V`` is not recorded; it is rebuilt from the cost of war of the
same ``war_beliefs`` row, ``c = r ΔW Y / (fitness V)``: ``r Y / V = c fitness / ΔW``
(``ΔW`` the side's material increment that year, ``fitness = 1 - X_p``; a crisis year's
halved fitness is not seen, so the rate is then twice too large). Each row's weariness is
checked by rebuilding the recorded ``range`` with it.

Usage: ``uv run python scripts/p6d_weary2.py [figure tag[:stake] ...]`` (default
``p6d_weary2_terms p6d_fix1_dist p6d_weary2_dist:stake``; ``:stake`` marks a run with
``weariness_stake``).
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from eranshahr.data import DataPaths

RP = frozenset(("polity:rome", "polity:sasanian"))
YEARS = 10


def weary_limits(lo: float, hi: float, xa: float, xb: float) -> tuple[float, float]:
    if xa > 0 and lo > 0:
        lo = (1.0 - xa) * lo
    if xb > 0 and hi < 1:
        hi = 1.0 - (1.0 - xb) * (1.0 - hi)
    return lo, hi


def rows(members: Path, stake: bool) -> list[dict[str, Any]]:
    """Per R-P war year with beliefs: year, gap, the two weariness values in the terms and
    the error of the rebuilt range."""
    out: list[dict[str, Any]] = []
    for m in sorted(members.glob("seed-*")):
        trace = {(r["t"], r["war"]): r for r in pq.read_table(m / "war_trace.parquet").to_pylist()}
        start: dict[str, float] = {}
        for t, w in sorted(trace):
            start.setdefault(w, t)
        ex = sorted(
            pq.read_table(m / "war_exhaustion.parquet").to_pylist(),
            key=lambda r: (r["polity"], r["t"]),
        )
        gain: dict[tuple[float, str], float] = {}
        w0: dict[str, float] = {}
        for r in ex:
            gain[(r["t"], r["polity"])] = r["weariness"] - w0.get(r["polity"], 0.0)
            w0[r["polity"]] = r["weariness"]
        for b in pq.read_table(m / "war_beliefs.parquet").to_pylist():
            t, w = b["t"], b["war"]
            now, after = trace.get((t, w)), trace.get((t + 1.0, w))
            if now is None or after is None or frozenset((now["a"], now["b"])) != RP:
                continue
            lo = b["expect_a"] - b["cost_a"] + b["paid_a"]
            hi = b["expect_b"] + b["cost_b"] - b["paid_b"]
            xs = []
            for side, cost in (("a", b["cost_a"]), ("b", b["cost_b"])):
                ww = -math.log(max(1e-300, 1.0 - after[f"political_{side}"]))
                if not stake:
                    xs.append(1.0 - math.exp(-ww))
                    continue
                g = gain.get((t, now[side]), 0.0)
                fit = 1.0 - min(after[f"material_{side}"], 0.9)
                xs.append(1.0 - math.exp(-cost * fit / g * ww) if g > 1e-9 else math.nan)
            if any(math.isnan(x) for x in xs):
                continue
            wl, wh = weary_limits(lo, hi, xs[0], xs[1])
            out.append(
                {
                    "year": int(t - start[w] + 1),
                    "gap": lo - hi,
                    "xa": xs[0],
                    "xb": xs[1],
                    "err": abs((wh - wl) - b["range"]),
                }
            )
    return out


def main() -> None:
    runs = DataPaths.default().cache / "runs"
    args = sys.argv[1:] or ["p6d_weary2_terms", "p6d_fix1_dist", "p6d_weary2_dist:stake"]
    name, tags = args[0], [(a.split(":")[0], a.endswith(":stake")) for a in args[1:]]
    colours = ("#257de0", "#f47230", "#00b894", "#f2a600")
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for (tag, stake), colour in zip(tags, colours, strict=False):
        data = rows(next((runs / tag).glob("*/*/members")), stake)
        err = np.array([r["err"] for r in data])
        print(f"{tag}: {len(data)} R-P war years; rebuilt: {np.mean(err < 1e-6):.3f}")
        by: dict[int, list[float]] = defaultdict(list)
        gaps: dict[int, list[float]] = defaultdict(list)
        for r in data:
            if r["year"] <= YEARS:
                by[r["year"]].append(max(r["xa"], r["xb"]))
                gaps[r["year"]].append(r["gap"] / (1.0 + r["gap"]) if r["gap"] > 0 else 0.0)
        ys = sorted(by)
        x = np.array([np.quantile(by[y], (0.25, 0.5, 0.75)) for y in ys])
        need = np.array([np.median(gaps[y]) for y in ys])
        for y, q_, n_ in zip(ys, x, need, strict=True):
            print(f"  year {y}: n {len(by[y])} more weary X {np.round(q_, 3)}  needed {n_:.3f}")
        ax.fill_between(ys, x[:, 0], x[:, 2], color=colour, alpha=0.18, lw=0)
        ax.plot(
            ys, x[:, 1], color=colour, lw=2, marker="o", ms=5, label=f"{tag}: $X_w$ in the terms"
        )
        ax.plot(
            ys, need, color=colour, lw=1.5, ls="--", label=f"{tag}: equal $X$ that closes the gap"
        )
    ax.set_xlabel("war year (Rome-Persia wars still at war, end of the year)")
    ax.set_ylabel("more weary side's $X_w$ (median, IQR)")
    ax.set_title("the weariness in the terms against the gap")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    figs = DataPaths.default().cache / "figures"
    path = figs / f"{name}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("figure:", path)


if __name__ == "__main__":
    main()
