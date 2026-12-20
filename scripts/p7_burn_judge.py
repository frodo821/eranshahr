"""P7 burn: judge the pre-registered predictions Q1-Q11 (docs/p7-burn.md §6.3).

    uv run python scripts/p7_burn_judge.py <metrics.json> <prefix> [--out judge.json]

``metrics.json`` is the output of ``p7_burn.py metrics`` over the 8 variants; ``prefix``
is the run-name prefix (``p7burn-modal-``). The series are read from the run dirs named
in the metrics' ``win`` entries (``series.json`` next to ``trace.npz``). The criteria are
the registered ones and are not tuned here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SWIDDEN = ("roots", "milpa")
R_MAIN = 0.069


def _series(run: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((run / "series.json").read_text())
    return data


def _first_over(series: dict[str, Any], crop: str, level: float = 1e6) -> float | None:
    for t in sorted(series, key=float):
        if series[t].get("by_crop_persons", {}).get(crop, 0.0) > level:
            return float(t)
    return None


def _swidden_limit(burn: dict[str, Any], t: str) -> dict[str, float]:
    """B4 over the swidden-dominant farming nodes (crop:roots + crop:milpa)."""
    lim = burn[t]["limits"]
    rows = [lim[f"crop:{c}"] for c in SWIDDEN if f"crop:{c}" in lim]
    nn = sum(r["nodes"] for r in rows)
    pp = sum(r["persons"] for r in rows)
    out: dict[str, float] = {"nodes": nn, "persons": pp}
    for c in ("land", "labour", "moving"):
        out[f"{c}_node_share"] = (
            sum(r["nodes"] * r[c]["node_share"] for r in rows) / nn if nn else 0.0
        )
        out[f"{c}_person_share"] = (
            sum(r["persons"] * r[c]["person_share"] for r in rows) / pp if pp else 0.0
        )
    return out


def judge(metrics: dict[str, Any], prefix: str, runs: dict[str, Path]) -> dict[str, Any]:
    m = {k.removeprefix(prefix): v for k, v in metrics.items()}
    s = {v: _series(p) for v, p in runs.items()}

    def world(v: str, t: str = "0") -> float:
        return float(s[v][t]["population"])

    def americas(v: str, t: str = "0") -> float:
        return float(s[v][t]["regions"]["americas"]["population"])

    def sw(v: str, key: str, t: str = "-700") -> float | None:
        row = m[v]["burn"].get(t, {}).get("swidden")
        return None if row is None or key not in row else float(row[key])

    q: dict[str, Any] = {}
    vals = {v: sw(v, "dense_P_over_c_median") for v in ("fallow", "both")}
    q["Q1"] = {
        "values": vals,
        "pass": all(x is not None and 0.06 <= x <= 0.09 for x in vals.values()),
    }
    x = sw("fallow", "dense_persons_per_km2_system_land")
    q["Q2"] = {"value": x, "pass": x is not None and 27 <= x <= 40}
    a, b = americas("fallow"), americas("base")
    q["Q3"] = {"fallow": a, "base": b, "ratio": a / b, "pass": a < R_MAIN * b}
    a, b = world("burn"), world("base")
    q["Q4"] = {"burn": a, "base": b, "ratio": a / b, "pass": abs(a / b - 1) <= 0.10}
    a, b = americas("both"), americas("fallow")
    q["Q5"] = {"both": a, "fallow": b, "ratio": a / b, "pass": a > 2 * b}
    lim = _swidden_limit(m["both-e10"]["burn"], "-700")
    q["Q6"] = {"limits": lim, "pass": lim["land_node_share"] > 0.8}
    a, b = world("both-e01"), world("fallow")
    q["Q7"] = {"both-e01": a, "fallow": b, "ratio": a / b, "pass": abs(a / b - 1) <= 0.20}
    a2, b2 = sw("both", "dense_density_median"), sw("fallow", "dense_density_median")
    ok8 = a2 is not None and b2 is not None and abs(a2 / b2 - 1) <= 0.20
    q["Q8"] = {"both": a2, "fallow": b2, "ratio": None if not (a2 and b2) else a2 / b2, "pass": ok8}
    crops = sorted(
        {c for v in ("both", "both-h") for t in s[v] for c in s[v][t].get("by_crop_persons", {})}
        - set(SWIDDEN)
    )
    first = {c: (_first_over(s["both"], c), _first_over(s["both-h"], c)) for c in crops}
    shifts = {c: (None if a3 is None or b3 is None else b3 - a3) for c, (a3, b3) in first.items()}
    # a crop that crosses in one run and not in the other fails; never in both is skipped
    ok_shift = all(
        (a3 is None and b3 is None) or (sh is not None and abs(sh) <= 100)
        for (c, (a3, b3)), sh in zip(first.items(), shifts.values(), strict=True)
    )

    def g_persons(v: str) -> float:
        bc = s[v]["-2200"].get("by_crop_persons", {})
        return float(sum(p for c, p in bc.items() if c not in SWIDDEN))

    ratio9 = g_persons("both-h") / g_persons("both") if g_persons("both") > 0 else None
    q["Q9"] = {
        "first_year_1e6": {c: {"both": a3, "both-h": b3} for c, (a3, b3) in first.items()},
        "shift": shifts,
        "shift_pass": ok_shift,
        "g_persons_-2200": {"both": g_persons("both"), "both-h": g_persons("both-h")},
        "ratio": ratio9,
        "ratio_pass": ratio9 is not None and 1.5 <= ratio9 <= 3.0,
        "pass": ok_shift and ratio9 is not None and 1.5 <= ratio9 <= 3.0,
    }
    a, b = americas("fallow-const"), americas("fallow")
    q["Q10"] = {"fallow-const": a, "fallow": b, "ratio": a / b, "pass": a > b}
    q["Q11"] = {
        v: {t: _swidden_limit(m[v]["burn"], t) for t in ("-2200", "-700")}
        for v in ("base", "fallow", "both")
    }
    q["report_world"] = {v: {t: world(v, t) for t in ("-4200", "-2200", "0")} for v in s}
    q["report_americas"] = {v: {t: americas(v, t) for t in ("-4200", "-2200", "0")} for v in s}
    q["report_sahul"] = {
        v: {t: float(s[v][t]["regions"]["sahul"]["population"]) for t in ("-4200", "-2200", "0")}
        for v in s
    }
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("metrics")
    ap.add_argument("prefix")
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs (with series.json)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    metrics = json.loads(Path(args.metrics).read_text())
    runs = {Path(r).name.removeprefix(args.prefix): Path(r) for r in args.runs}
    res = judge(metrics, args.prefix, runs)
    text = json.dumps(res, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text + "\n")
    for k, v in res.items():
        if isinstance(v, dict) and "pass" in v:
            print(k, "PASS" if v["pass"] else "FAIL")


if __name__ == "__main__":
    main()
