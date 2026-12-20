"""Famine frequency of P7 window runs (``docs/p7-cap.md`` §2b.1, FM1-FM4; FM5 with the
probe). Observations, nothing judged.

    uv run python scripts/p7_cap_famine.py <out.json> <run> [<run> ...] [--probe npz]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

PERIODS = ((-7200.0, -6200.0), (-6200.0, -5200.0), (-5200.0, -4200.0))


def famine(run: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    dem = pq.read_table(run / "run" / "demography.parquet").to_pydict()
    ev = pq.read_table(run / "run" / "events.parquet").to_pydict()
    t, reg = np.asarray(dem["t"]), np.asarray(dem["region"])
    pop, fd = np.asarray(dem["population"]), np.asarray(dem["famine_deaths"])
    et, ek, er = np.asarray(ev["t"]), np.asarray(ev["kind"]), np.asarray(ev["region"])
    en = np.asarray(ev["n_nodes"])
    out: dict[str, Any] = {}
    for a, b in PERIODS:
        key = f"{a:g}..{b:g}"
        per: dict[str, Any] = {}
        for r in sorted(set(reg.tolist())):
            m = (reg == r) & (t >= a) & (t < b)
            years = int(m.sum())
            if years == 0 or pop[m].mean() < 1.0:
                continue
            e = (ek == "famine") & (er == r) & (et >= a) & (et < b)
            per[r] = {
                "mean_population": float(pop[m].mean()),
                "events_per_century": float(e.sum()) * 100.0 / years,
                "share_years_famine_deaths": float((fd[m] > 0).mean()),
                "famine_death_rate_per_1000_yr": float(fd[m].sum() / pop[m].sum() * 1000.0),
                "event_nodes_median": float(np.median(en[e])) if e.any() else None,
            }
        m = (t >= a) & (t < b)
        e = (ek == "famine") & (et >= a) & (et < b)
        per["_all"] = {
            "events_per_century": float(e.sum()) * 100.0 / (b - a),
            "famine_death_rate_per_1000_yr": float(fd[m].sum() / pop[m].sum() * 1000.0),
        }
        out[key] = per
    return out


def by_region(run: Path, probe: Path | None) -> dict[str, Any]:
    """FM2 by P7 region (the famine events' node lists) and FM5 (with the probe)."""
    import sys

    root = Path(__file__).resolve().parents[1]
    for p in (root, root / "scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from eranshahr.data import DataPaths
    from eranshahr.systems.arrival import region_nodes
    from p7_forage import load_inputs

    inputs = load_inputs(DataPaths.default())
    regions = region_nodes(inputs.mesh)
    n = inputs.mesh.n_nodes
    rid = np.full(n, -1)
    names = list(regions)
    for j, r in enumerate(names):
        rid[regions[r]] = j
    events = json.loads((run / "run" / "events.json").read_text())
    fam = [e for e in events if e.get("kind") == "famine"]
    pr = dict(np.load(probe)) if probe is not None else None
    out: dict[str, Any] = {}
    for a, b in PERIODS:
        key = f"{a:g}..{b:g}"
        years: dict[int, set[int]] = {j: set() for j in range(len(names))}
        node_years = np.zeros(n)
        for e in fam:
            if a <= e["t"] < b:
                nodes = np.asarray(e["nodes"], dtype=int)
                node_years[nodes] += 1
                for j in set(rid[nodes].tolist()):
                    if j >= 0:
                        years[j].add(int(e["t"]))
        per: dict[str, Any] = {}
        end = f"{b:g}"
        sat_share = None
        if pr is not None and f"{end}/mass" in pr:
            # the run's own state (its snapshots), the probe's arable land (x the scale)
            snap = np.load(run / "run" / "snapshots.npz")
            meta = json.loads((run / "meta.json").read_text())
            scale = (meta.get("changes") or {}).get("arable_scale") or 1.0
            ar = pr[f"{end}/f20f30/arable"] * scale
            crop = snap[f"cropland@{b:.1f}"]
            pop, sh = snap[f"population@{b:.1f}"], snap[f"labour_shares@{b:.1f}"]
            from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

            crops = [k for k, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
            farming = sh[:, crops].sum(axis=1) > 0
            sat = farming & (crop >= 0.99 * ar)
            sat_share = (pop, farming, sat)
            # extra (not pre-registered): node famine-years per century, saturated vs not
            per["_nodes"] = {
                "saturated": float(node_years[sat].mean() * 100.0 / (b - a)) if sat.any() else None,
                "farming_not_saturated": float(node_years[farming & ~sat].mean() * 100.0 / (b - a))
                if (farming & ~sat).any()
                else None,
                "not_farming_populated": float(
                    node_years[~farming & (pop > 0)].mean() * 100.0 / (b - a)
                ),
            }
        for j, r in enumerate(names):
            row: dict[str, Any] = {"famine_year_share": len(years[j]) / (b - a)}
            if sat_share is not None:
                pop, farming, sat = sat_share
                m = rid == j
                fp = pop[m & farming].sum()
                row["saturated_pop_share_of_farming"] = (
                    float(pop[m & sat].sum() / fp) if fp > 0 else None
                )
            per[r] = row
        out[key] = per
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--probe", default=None)
    a = ap.parse_args()
    probe = Path(a.probe) if a.probe else None
    res = {
        Path(r).name: {"domain": famine(Path(r)), "regions": by_region(Path(r), probe)}
        for r in a.runs
    }
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
