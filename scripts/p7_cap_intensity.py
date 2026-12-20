"""The pre-registered extra metrics of the intensity runs (``docs/p7-cap.md`` §2f.3) at
the snapshot times: ``A`` at the farming nodes (median, 90th percentile), persons per km²
of node area at the farming nodes, the saturated nodes (cropland >= 0.99 x arable) and the
nodes with labour in both a winter and a summer crop, and in two or more crops
(share > 0.001). Observations, nothing judged.

    uv run python scripts/p7_cap_intensity.py <out.json> --probe <npz> <run> [<run> ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

TIMES = (-6200.0, -5200.0, -4200.0)
WINTER = ("rain", "stream", "canal", "qanat")
SUMMER = ("paddy", "millet", "milpa", "andean")


def metrics(run: Path, probe: dict[str, Any]) -> dict[str, Any]:
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    crops = [k for k, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    win = [names.index(x) for x in WINTER]
    summ = [names.index(x) for x in SUMMER]
    snap = np.load(run / "run" / "snapshots.npz")
    meta = json.loads((run / "meta.json").read_text())
    scale = (meta.get("changes") or {}).get("arable_scale") or 1.0
    out: dict[str, Any] = {}
    for t in TIMES:
        key = f"{t:g}"
        mass = probe[f"{key}/mass"]
        ar = probe[f"{key}/f20f30/arable"] * scale
        pop = snap[f"population@{t:.1f}"]
        crop = snap[f"cropland@{t:.1f}"]
        sh = snap[f"labour_shares@{t:.1f}"]
        farming = sh[:, crops].sum(axis=1) > 0
        sat = farming & (crop >= 0.99 * ar)
        dens = pop / np.maximum(mass / 1e6, 1e-300)
        df = dens[farming] if farming.any() else np.full(1, np.nan)
        both = farming & (sh[:, win].sum(axis=1) > 1e-3) & (sh[:, summ].sum(axis=1) > 1e-3)
        row: dict[str, Any] = {
            "farming_nodes": int(farming.sum()),
            "saturated_nodes": int(sat.sum()),
            "population": float(pop.sum()),
            "population_saturated_share": float(pop[sat].sum() / max(pop.sum(), 1e-300)),
            "persons_per_km2_farming_median": float(np.median(df)),
            "persons_per_km2_farming_p90": float(np.percentile(df, 90)),
            "cropland_km2": float((crop * mass).sum() / 1e6),
            "nodes_winter_and_summer": int(both.sum()),
            "nodes_two_or_more_crops": int(((sh[:, crops] > 1e-3).sum(axis=1) > 1).sum()),
        }
        k_in = f"infield_cropland@{t:.1f}"
        if k_in in snap:  # §2n: the infield (local A >= 0.66) and the outfield, km²
            inner = snap[k_in] * mass / 1e6
            row["infield_km2"] = float(inner.sum())
            row["outfield_km2"] = float((crop * mass / 1e6).sum() - inner.sum())
        if (run / "known.npz").exists():  # §2n: the knowledge spread (nodes that know)
            kn = np.load(run / "known.npz")
            kk = f"known@{t:g}"
            if kk in kn:
                row["nodes_knowing"] = {
                    str(name): int(kn[kk][:, j].sum()) for j, name in enumerate(kn["keys"])
                }
        k = f"cultivation_intensity@{t:.1f}"
        if k in snap and farming.any():
            a = snap[k][farming]
            row["A_farming_median"] = float(np.median(a))
            row["A_farming_p90"] = float(np.percentile(a, 90))
        out[key] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--probe", required=True)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    probe = dict(np.load(args.probe))
    res = {Path(r).name: metrics(Path(r), probe) for r in args.runs}
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
