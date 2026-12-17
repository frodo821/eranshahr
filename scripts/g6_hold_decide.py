"""The adoption rule of ``docs/g6-expansion-diagnosis.md`` §18.2 (fixed before the runs):
reads ``runs/<criteria>/criteria.json`` (``g6_diag.py --criteria``) and
``runs/<analysis>/holding.json`` (``g6_holding.py``) and prints, per condition, the
mandatory criteria, T1, T2 and the classifications T3, T4.

    uv run python scripts/g6_hold_decide.py --base g6-hc-base --runs g6-hc-b1 g6-hc-b2 ...
        [--criteria g6-hc-criteria] [--analysis g6-hc-analysis]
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
from eranshahr.data import DataPaths  # noqa: E402

MANDATORY = ("Z-1", "Z-2", "Z-3", "Z-4", "Z-5", "G-9", "G-10")


def need(n: int) -> int:
    return cr.need(n)


def mandatory(crit: dict[str, Any]) -> tuple[bool, list[str]]:
    """All mandatory criteria 合 (a Z is 否 as soon as one member has the artefact). Z-5,
    the identity with the parameters off, is judged by ``scripts/g4_identity.py`` at the
    stage, not from a run (未判定 here)."""
    bad = []
    for k in MANDATORY:
        if k == "Z-5":
            continue
        j = crit.get(k, {}).get("judgment")
        if j != cr.GO:
            bad.append(f"{k}: {j}")
    return not bad, bad


def decide(base: str, run: str, crit: dict[str, Any], ana: dict[str, Any]) -> dict[str, Any]:
    pr = ana["paired"][f"{run}_vs_{base}"]
    n = len(pr["seeds"])
    k = need(n)
    ok_m, bad = mandatory(crit[run]["criteria"]) if run in crit else (False, ["no criteria"])
    terc = ana[run].get("lost_25y_by_cost_tercile_pooled", {})
    t1_pool = terc.get("2", float("nan")) > terc.get("0", float("nan"))
    t1_pair = pr["lost_25y_hard_minus_easy"]["b_larger"]
    t2_pair = pr["lost_25y_easy"]["b_smaller"]
    t1 = t1_pool and t1_pair >= k
    t2 = t2_pair >= k

    def med(key: str, who: str) -> float:
        return float(ana[who]["spread"][key].get("median", float("nan")))

    dp = med("g6_prime_50y", run) - med("g6_prime_50y", base)
    ds = med("settled_50y", run) - med("settled_50y", base)
    gap_b = ana[run]["spread"]["gap_50y"].get("median")
    gap_a = ana[base]["spread"]["gap_50y"].get("median")
    if dp < -0.05 and ds > -0.05:
        t3 = "(a) pastoral selectively harder"
    elif dp < -0.05 and ds < -0.05:
        t3 = "(b) both harder"
    else:
        t3 = "(c) neither selective nor uniform"
    t4 = {
        key: (pr[key]["b_larger"], pr[key]["b_smaller"], pr[key]["same"])
        for key in ("born_holding", "wars_with_newborn", "peace_collapse", "polities_200")
    }
    indirect = any(pr[key]["b_larger"] >= k for key in ("born_holding", "wars_with_newborn"))
    return {
        "mandatory": ok_m,
        "mandatory_problems": bad,
        "T1": {"pass": t1, "pooled_tercile_lost25": terc, "pairs_hard_minus_easy_larger": t1_pair},
        "T2": {"pass": t2, "pairs_easy_smaller": t2_pair},
        "T3": {
            "class": t3,
            "d_pastoral_R50": round(dp, 4),
            "d_settled_R50": round(ds, 4),
            "gap_base": gap_a,
            "gap_run": gap_b,
        },
        "T4": {"pairs (larger, smaller, same)": t4, "indirect": indirect},
        "candidate": ok_m and t1 and t2,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--criteria", default="g6-hc-criteria")
    ap.add_argument("--analysis", default="g6-hc-analysis")
    args = ap.parse_args()
    paths = DataPaths.default()
    crit = json.loads((paths.cache_dir("runs", args.criteria) / "criteria.json").read_text())
    ana = json.loads((paths.cache_dir("runs", args.analysis) / "holding.json").read_text())
    out = {r: decide(args.base, r, crit, ana) for r in args.runs}
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    (paths.cache_dir("runs", args.analysis) / "decision.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False, default=str)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
