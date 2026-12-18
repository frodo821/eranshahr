"""Remaining issue 3 of ``docs/g6-expansion-diagnosis.md`` §18.10 (§19): why the 25-year
loss of ceded land is not monotone in the supply cost at the acquisition. Reads stored
global runs with ``holding_record`` only.

    uv run python scripts/g6_hold_issue3.py --runs data/cache/runs/g6-hc-b3 ...
        --cuts-from data/cache/runs/g6-hc-base [--out g6-hx-analysis]

Per run, pooled over the members, for the acquisitions (units an interstate peace ceded,
by year 175) in each tercile of the supply cost ``c/λ`` at the acquisition (``cost``, the
cuts of ``--cuts-from``; and, where recorded, of ``cost_hold`` on the same cuts):

- the land lost within 25 years, split by how it was lost (the year of the loss): the
  holding mechanism (the ``holding_units`` row of that year is ``lost``), a later peace
  (a ``cessions`` row of that year takes it from the receiver), a polity born in the run
  (``-rebels-``: a crisis's secession), and anything else (the receiver ended, unowned);
- the receiver at the acquisition: its load over capacity ``L/C`` (the ``holding`` row of
  the year), its soldiers, whether the peace was a collapse; the unit's ``κ`` at the loss
  and the years to it; the cost of the first ten years (``cost``, ``cost_hold``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402

import g6_cession as gc  # noqa: E402
import g6_diag as gd  # noqa: E402
import g6_holding as gh  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402

HOW = ("holding", "peace", "rebels", "other")


def q3(v: list[float]) -> list[float]:
    a = np.asarray([x for x in v if math.isfinite(x)], dtype=np.float64)
    return [round(float(x), 4) for x in np.quantile(a, (0.1, 0.5, 0.9))] if len(a) else []


def member_events(m: gd.Member, geo: gd.Geo) -> list[dict[str, Any]]:
    """One row per acquisition by year 175 (25 years observed)."""
    assert m.path is not None
    if not (m.path / "holding_units.parquet").exists():
        return []
    hu = gd.table(m.path, "holding_units")
    ho = gd.table(m.path, "holding")
    rows: dict[tuple[int, str], dict[str, Any]] = {}
    for i in range(len(hu["t"])):
        rows[(int(hu["t"][i]), hu["unit"][i])] = {k: hu[k][i] for k in hu}
    over = {
        (int(ho["t"][i]), ho["polity"][i]): (
            ho["load"][i] / ho["capacity"][i] if ho["capacity"][i] > 0 else math.inf
        )
        for i in range(len(ho["t"]))
    }
    ce = m.cessions
    taken_from: set[tuple[int, str, str]] = set()
    for i in range(len(ce.get("t", []))):
        taken_from.add((int(ce["t"][i]), ce["unit"][i], ce["owner_before"][i]))
    out = []
    for e in gc.acquisitions(m, np.zeros(len(geo.ids)), geo, gc.holding_costs(m)):
        if e.t > gd.T1 - 25:
            continue
        uid = geo.ids[e.unit]
        lost = not e.open and e.held < 25
        how = None
        y = e.t + e.held
        if lost:
            r = rows.get((y, uid))
            new = m.codes[m.owner[y - gd.T0, e.unit]] if m.owner[y - gd.T0, e.unit] >= 0 else ""
            if r is not None and bool(r["lost"]):
                how = "holding"
            elif (y, uid, e.receiver) in taken_from:
                how = "peace"
            elif gd.rebel(new):
                how = "rebels"
            else:
                how = "other"
        first = [rows.get((e.t + k, uid)) for k in range(10)]
        cost10 = [float(r["cost"]) for r in first if r is not None]
        hold10 = [float(r.get("cost_hold", r["cost"])) for r in first if r is not None]
        r0 = rows.get((e.t, uid))
        out.append(
            {
                "seed": m.seed,
                "land": e.land_km2,
                "cost": e.cost,
                "cost_hold": float(r0.get("cost_hold", r0["cost"])) if r0 else math.nan,
                "lost": lost,
                "how": how,
                "years": e.held if lost else math.nan,
                "kappa_at_loss": float(rows[(y, uid)]["kappa"])
                if lost and (y, uid) in rows
                else math.nan,
                "overload0": over.get((e.t, e.receiver), math.nan),
                "soldiers": e.soldiers,
                "collapse": e.collapse,
                "cost10_mean": float(np.mean(cost10)) if cost10 else math.nan,
                "hold10_mean": float(np.mean(hold10)) if hold10 else math.nan,
            }
        )
    return out


def by_tercile(ev: list[dict[str, Any]], key: str, cuts: list[float]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in (0, 1, 2):
        sel = [e for e in ev if gh.tercile(e[key], cuts) == k]
        land = sum(e["land"] for e in sel)
        if not sel or land <= 0:
            continue
        row: dict[str, Any] = {"events": len(sel), "land_km2": round(land)}
        row["lost_25y"] = round(sum(e["land"] for e in sel if e["lost"]) / land, 4)
        for h in HOW:
            row[f"lost_{h}"] = round(sum(e["land"] for e in sel if e["how"] == h) / land, 4)
        lost = [e for e in sel if e["lost"]]
        row["lost_in_year"] = round(sum(e["land"] for e in lost if e["years"] == 0) / land, 4)
        row["years_q"] = q3([e["years"] for e in lost])
        row["kappa_at_loss_q"] = q3([e["kappa_at_loss"] for e in lost])
        row["overload0_q"] = q3([e["overload0"] for e in sel])
        row["overloaded0_share"] = round(
            float(np.mean([e["overload0"] > 1 for e in sel if math.isfinite(e["overload0"])])), 4
        )
        row["soldiers_q"] = q3([e["soldiers"] for e in sel])
        row["collapse_share"] = round(float(np.mean([e["collapse"] for e in sel])), 4)
        row["cost10_q"] = q3([e["cost10_mean"] for e in sel])
        row["hold10_q"] = q3([e["hold10_mean"] for e in sel])
        out[str(k)] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    paths = DataPaths.default()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--cuts-from", type=Path, required=True)
    ap.add_argument("--out", default="g6-hx-analysis")
    args = ap.parse_args()
    out_dir = paths.cache_dir("runs", args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    geo = gd.load_geo(paths.cache_dir("runs", "g6-diag-analysis") / "geo.npz")
    cuts = gh.cost_cuts(args.cuts_from, geo)
    assert cuts is not None
    res: dict[str, Any] = {"cuts": cuts, "from": str(args.cuts_from)}
    for run in args.runs:
        ev: list[dict[str, Any]] = []
        for m in gd.members(run, geo):
            ev += member_events(m, geo)
        per: dict[str, Any] = {"events": len(ev), "cost": by_tercile(ev, "cost", cuts)}
        if any(e["cost_hold"] != e["cost"] for e in ev if math.isfinite(e["cost"])):
            per["cost_hold"] = by_tercile(ev, "cost_hold", cuts)
        hows: dict[str, float] = defaultdict(float)
        for e in ev:
            if e["how"]:
                hows[e["how"]] += e["land"]
        per["lost_by_how_land_km2"] = {k: round(v) for k, v in hows.items()}
        res[run.name] = per
        print(run.name, json.dumps(per["cost"], indent=None)[:2000], flush=True)
    f = out_dir / "issue3.json"
    f.write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
