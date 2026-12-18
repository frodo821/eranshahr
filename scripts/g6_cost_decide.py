"""The rule of ``docs/g6-expansion-diagnosis.md`` §20.3 (candidate 4's costs, fixed
before the runs): per costs condition, (1) the mandatory criteria, (2) T1 and T2 against
the baseline (as §18.2), (3) no v1.1 judgment worse than the stage's base X, (4) G-4
(1->101) better judged than X, or lower than X in ``criteria.need(n)`` seed pairs; (5)
the choice among the candidates.

    uv run python scripts/g6_cost_decide.py --x g6-hx-b3x --runs g6-hk-tax g6-hk-gar ...
        --base g6-hc-base --criteria g6-hk-criteria --analysis g6-hk-analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import criteria as cr  # noqa: E402
import g6_hold_decide as hd  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402

RANK = {cr.GO: 2, "境": 1, "否": 0}
PREFER = ("both", "gar", "tax")
"""Rule 5's tie order: K3 > K2 > K1."""


def judged(crit: dict[str, Any]) -> dict[str, str]:
    """The judgments of the mandatory and target criteria (not D, not 未判定)."""
    return {
        k: c["judgment"]
        for k, c in crit.items()
        if c.get("judgment") in RANK and c.get("kind") != "D"
    }


def g4_values(entry: dict[str, Any]) -> dict[int, float]:
    part = entry["criteria"]["G-4"]["parts"]["G-4 1-101"]
    return dict(zip(entry["seeds"], part["values"], strict=True))


def decide(
    x: str, run: str, base: str, crit: dict[str, Any], ana: dict[str, Any]
) -> dict[str, Any]:
    hold = hd.decide(base, run, crit, ana)  # mandatory, T1, T2 against the baseline
    jx, jr = judged(crit[x]["criteria"]), judged(crit[run]["criteria"])
    worse = [k for k in jx if k in jr and RANK[jr[k]] < RANK[jx[k]]]
    gx, gr = g4_values(crit[x]), g4_values(crit[run])
    seeds = sorted(set(gx) & set(gr))
    lower = sum(gr[s] < gx[s] for s in seeds)
    better = RANK[jr["G-4"]] > RANK[jx["G-4"]]
    effect = better or lower >= cr.need(len(seeds))
    ok = hold["mandatory"] and hold["T1"]["pass"] and hold["T2"]["pass"] and not worse and effect
    return {
        "mandatory": hold["mandatory"],
        "T1": hold["T1"],
        "T2": hold["T2"],
        "T3": hold["T3"],
        "T4": hold["T4"],
        "worse_than_x": worse,
        "G-4": {
            "x": [jx["G-4"], crit[x]["criteria"]["G-4"]["parts"]["G-4 1-101"]["median"]],
            "run": [jr["G-4"], crit[run]["criteria"]["G-4"]["parts"]["G-4 1-101"]["median"]],
            "pairs_lower": lower,
            "pairs": len(seeds),
            "better_judged": better,
        },
        "candidate": ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--criteria", required=True)
    ap.add_argument("--analysis", required=True)
    args = ap.parse_args()
    paths = DataPaths.default()
    crit = json.loads((paths.cache_dir("runs", args.criteria) / "criteria.json").read_text())
    ana = json.loads((paths.cache_dir("runs", args.analysis) / "holding.json").read_text())
    out: dict[str, Any] = {r: decide(args.x, r, args.base, crit, ana) for r in args.runs}
    cands = [r for r in args.runs if out[r]["candidate"]]

    def key(r: str) -> tuple[int, int]:
        kind = next((i for i, k in enumerate(PREFER) if r.endswith(k)), len(PREFER))
        return (-RANK[out[r]["G-4"]["run"][0]], kind)

    out["choice"] = min(cands, key=key) if cands else None
    text = json.dumps(out, indent=1, ensure_ascii=False, default=str)
    print(text)
    (paths.cache_dir("runs", args.analysis) / "cost_decision.json").write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
