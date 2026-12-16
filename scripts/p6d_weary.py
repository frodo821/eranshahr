"""Why the weariness of a war grows fast enough to end the wars in 2-3 years
(``docs/p6-borders.md`` §13.22; analysis only). Reads a stored ensemble of
:class:`~p6d_dist_trace.ModelledOnsetWearyTermsTraced` (or the pre-decision
``ModelledOnsetTraced``: ``runs/p6d_fix1_dist``) and writes
``<data>/cache/figures/p6d_weary_*.png`` and prints the numbers of §13.22.

- the weariness ``X_w`` of each Rome-Persia war by war year (``war_trace``);
- the year's increment of ``W`` split into casualties, occupation and the fiscal term
  (``war_exhaustion``; the casualties as the residual ``ΔW - occ - fiscal``, the fiscal
  term rebuilt from the clipped running sum of ``burden``);
- the gap of the bargaining range without the weariness (``war_beliefs``) and the equal
  ``X`` that closes it, ``1 - 1/(1 + gap)``;
- the exchange rate of ``W`` in the cost of war, ``c / ΔW = r Y / (fitness V)``, against
  the rate the weariness term implies (``X ≈ W``: 1).

Usage: ``uv run python scripts/p6d_weary.py [tag [figure prefix]]`` (``p6d_fix1_dist``,
``p6d_weary``).
"""

from __future__ import annotations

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
COLOURS = {"casualties": "#257de0", "occupation": "#f47230", "fiscal": "#00b894"}
YEARS = 8


def load(members: Path) -> dict[str, list[dict[str, Any]]]:
    """The war-year rows (trace and beliefs) and the polity-year increments of ``W``."""
    trace: list[dict[str, Any]] = []
    inc: list[dict[str, Any]] = []
    for m in sorted(members.glob("seed-*"), key=lambda p: int(p.name.split("-")[1])):
        seed = int(m.name.split("-")[1])
        rows = pq.read_table(m / "war_trace.parquet").to_pylist()
        beliefs = {
            (r["t"], r["war"]): r for r in pq.read_table(m / "war_beliefs.parquet").to_pylist()
        }
        start: dict[str, float] = {}
        for r in rows:
            start.setdefault(r["war"], r["t"])
        for r in rows:
            row = dict(r, seed=seed, year=r["t"] - start[r["war"]] + 1)
            row["rp"] = frozenset((r["a"], r["b"])) == RP
            b = beliefs.get((r["t"], r["war"]))
            if b is not None:
                row["lo"] = b["expect_a"] - b["cost_a"] + b["paid_a"]
                row["hi"] = b["expect_b"] + b["cost_b"] - b["paid_b"]
                row["cost_a"], row["cost_b"] = b["cost_a"], b["cost_b"]
            trace.append(row)
        ex = pq.read_table(m / "war_exhaustion.parquet").to_pylist()
        w_before: dict[str, float] = {}
        fiscal: dict[str, float] = {}
        for r in sorted(ex, key=lambda r: (r["polity"], r["t"])):
            p = r["polity"]
            if r["at_war"]:
                f0 = fiscal.get(p, 0.0)
                f1 = fiscal[p] = f0 + r["burden"]
                dw = r["weariness"] - w_before.get(p, 0.0)
                fis = max(0.0, f1) - max(0.0, f0)
                occ = r["occupied_share"]
                inc.append(
                    {"seed": seed, "t": r["t"], "polity": p, "dW": dw, "occupation": occ}
                    | {"fiscal": fis, "casualties": dw - occ - fis}
                )
            else:
                fiscal.pop(p, None)
            w_before[p] = r["weariness"]
    return {"trace": trace, "inc": inc}


def q(x: Any, ps: tuple[float, ...] = (0.25, 0.5, 0.75)) -> list[float]:
    return [round(float(v), 3) for v in np.quantile(np.asarray(x, dtype=float), ps)]


def main() -> None:
    runs = DataPaths.default().cache / "runs"
    root = runs / (sys.argv[1] if len(sys.argv) > 1 else "p6d_fix1_dist")
    prefix = sys.argv[2] if len(sys.argv) > 2 else "p6d_weary"
    members = next(root.glob("*/*/members"))
    d = load(members)
    trace, inc = d["trace"], d["inc"]
    rp = [r for r in trace if r["rp"]]

    # X by war year (the X in force at the year's peace decision: before its update)
    hi_side: dict[int, list[float]] = defaultdict(list)
    lo_side: dict[int, list[float]] = defaultdict(list)
    for r in rp:
        if r["year"] <= YEARS:
            xs = sorted((r["political_a"], r["political_b"]))
            lo_side[int(r["year"])].append(xs[0])
            hi_side[int(r["year"])].append(xs[1])
    print("X_w by war year (R-P; more weary side q25/50/75; less weary median):")
    for y in sorted(hi_side):
        print(f"  {y}: n {len(hi_side[y])}  {q(hi_side[y])}  {np.median(lo_side[y]):.3f}")

    # the gap without weariness at the end of the war's first year
    first = [r for r in rp if r["year"] == 1 and "lo" in r]
    gap = np.array([r["lo"] - r["hi"] for r in first])
    need = 1.0 - 1.0 / (1.0 + gap[gap > 0])
    demand = np.array([r["lo"] for r in first] + [1.0 - r["hi"] for r in first])
    print(f"gap (R-P, first year): q10/25/50/75/90 {q(gap, (0.1, 0.25, 0.5, 0.75, 0.9))}")
    print(f"  open without weariness {np.mean(gap <= 0):.2f}; equal X needed q25/50/75 {q(need)}")
    print(f"  each side's demand q25/50/75 {q(demand)}")

    # the increments of W
    print("increments of W per war year (mean; shares of the sum):")
    groups = {
        "Rome": [r for r in inc if r["polity"] == "polity:rome"],
        "Sasanians": [r for r in inc if r["polity"] == "polity:sasanian"],
        "others": [r for r in inc if r["polity"] not in RP],
    }
    for name, rows in groups.items():
        total = sum(r["dW"] for r in rows)
        parts = {k: sum(r[k] for r in rows) for k in COLOURS}
        share = " ".join(f"{k} {v / total:.2f}" for k, v in parts.items())
        occ0 = [r["fiscal"] for r in rows if r["occupation"] == 0]
        print(
            f"  {name}: n {len(rows)} mean ΔW {total / len(rows):.3f} ({share}); "
            f"fiscal when nothing occupied {np.mean(occ0):.3f}"
        )

    # the exchange rate of W in the cost of war
    dw = {(r["seed"], r["t"], r["polity"]): r["dW"] for r in inc}
    rate = []
    for r in rp:
        for side, c in (("a", r.get("cost_a")), ("b", r.get("cost_b"))):
            g = dw.get((r["seed"], r["t"], r[side]))
            if c and g and g > 1e-4:
                rate.append(c / g)
    print(f"c / ΔW (R-P): q10/50/90 {q(rate, (0.1, 0.5, 0.9))}")

    figs = DataPaths.default().cache / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    ys = sorted(hi_side)
    for vals, label, colour in (
        (hi_side, "more weary side", "#257de0"),
        (lo_side, "less weary side", "#f47230"),
    ):
        qs = np.array([np.quantile(vals[y], (0.25, 0.5, 0.75)) for y in ys])
        ax1.fill_between(ys, qs[:, 0], qs[:, 2], color=colour, alpha=0.18, lw=0)
        ax1.plot(ys, qs[:, 1], color=colour, lw=2, marker="o", ms=5, label=f"$X_w$, {label}")
    nq = np.quantile(need, (0.25, 0.5, 0.75))
    ax1.axhspan(nq[0], nq[2], color="#888888", alpha=0.15, lw=0)
    ax1.axhline(nq[1], color="#555555", lw=1.5, ls="--", label="equal $X$ that closes the gap")
    ax1.set_xlabel("war year (Rome-Persia wars, 64 members)")
    ax1.set_ylabel("$X_w = 1 - e^{-W_w}$ (median, IQR)")
    ax1.set_title("the weariness of the war against the gap it must close")
    ax1.legend(frameon=False, loc="upper left")
    ax1.grid(alpha=0.25)
    names = list(groups)
    bottom = np.zeros(len(names))
    for k, colour in COLOURS.items():
        v = np.array([np.mean([r[k] for r in groups[n]]) for n in names])
        ax2.bar(names, v, bottom=bottom, color=colour, width=0.55, label=k, edgecolor="white", lw=2)
        bottom += v
    ax2.set_ylabel("mean increment of $W$ per war year")
    ax2.set_title("what increments $W$ (weights 1, $w_{dur}$ = 0)")
    ax2.legend(frameon=False)
    ax2.grid(alpha=0.25, axis="y")
    fig.savefig(figs / f"{prefix}_growth.png", dpi=120)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    ax1.hist(gap, bins=40, color="#257de0", edgecolor="white")
    ax1.axvline(0, color="#555555", lw=1)
    ax1.set_xlabel("gap of the range without weariness, $lo - hi$ (R-P, first war year)")
    ax1.set_ylabel("wars")
    ax1.set_title("the gap the weariness must close")
    ax1.grid(alpha=0.25)
    ax2.hist(np.log10(rate), bins=50, color="#00b894", edgecolor="white")
    ax2.axvline(0, color="#555555", lw=1.5, ls="--")
    ax2.text(
        -0.05,
        ax2.get_ylim()[1] * 0.9,
        "weariness term: $X \\approx W$ (rate 1)",
        ha="right",
        fontsize=9,
    )
    ax2.set_xlabel(
        "$\\log_{10}$ of $c/\\Delta W = rY/(\\mathrm{fitness}\\,V)$ (stake units per unit of $W$)"
    )
    ax2.set_ylabel("side-years")
    ax2.set_title("the same $W$ in the cost of war")
    ax2.grid(alpha=0.25)
    fig.savefig(figs / f"{prefix}_scale.png", dpi=120)
    plt.close(fig)
    print("figures:", figs / f"{prefix}_growth.png", figs / f"{prefix}_scale.png")


if __name__ == "__main__":
    main()
