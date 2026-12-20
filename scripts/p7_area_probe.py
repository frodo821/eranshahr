"""Probe: how much the windows' component areas differ from the cached global system's
(docs/p7-seafaring.md §18.8). Builds each 5-degree window's water grid as
``window_flow`` does and records the relative differences of the inner components'
areas; computes no flow.

    python scripts/p7_area_probe.py --level 0 --out runs/<name> [--every 1]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p7_sea
from eranshahr.data import DataPaths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=1, help="every n-th water tile")
    args = ap.parse_args()
    from eranshahr.ocean.tiles import read_window
    from eranshahr.ocean.watergrid import Boundary, SphericalGeometry, build_water_grid

    paths = DataPaths.default()
    t0 = time.perf_counter()
    st = p7_sea._era_face_setup(paths, args.level)
    system, geometry, factor = st["system"], st["geo"], st["factor"]
    nyc, nxc = st["shape"][0] // factor, st["shape"][1] // factor
    nx = st["shape"][1]
    per = 20
    rows = []
    k = 0
    for ty in range(nyc // per):
        for tx in range(nxc // per):
            r0, r1 = ty * per, (ty + 1) * per
            c0, c1 = max(tx * per, 1), min((tx + 1) * per, nxc - 1)
            if not st["sea_m"](r0 * factor, r1 * factor, c0 * factor, c1 * factor).any():
                continue
            k += 1
            if (k - 1) % args.every:
                continue
            hr0, hr1 = max(r0 - 1, 0), min(r1 + 1, nyc)
            hc0, hc1 = max(c0 - 1, 0), min(c1 + 1, nxc)
            win = (hr0 * factor, hr1 * factor, hc0 * factor, hc1 * factor)
            sea = np.asarray(read_window(st["sea_m"], *win, nx), dtype=bool)
            # the window's geometry as window_flow builds it
            sub = SphericalGeometry(
                geometry.west + win[2] * geometry.dlon, geometry.south, geometry.dlon,
                geometry.dlat, geometry.radius, row0=geometry.row0 + win[0],
            )  # fmt: skip
            g = build_water_grid(sea, sub, factor=factor, boundary=Boundary())
            lnxc = hc1 - hc0
            lr, lc = np.divmod(g.comp_cell, lnxc)
            gcell = (lr + hr0) * nxc + (lc + hc0)
            start = np.searchsorted(g.comp_cell, g.comp_cell, side="left")
            gid = np.searchsorted(system.comp_cell, gcell, side="left") + (np.arange(g.n) - start)
            inner = (lr + hr0 >= r0) & (lr + hr0 < r1) & (lc + hc0 >= c0) & (lc + hc0 < c1)
            a_sys, a_win = system.area[gid[inner]], g.area[inner]
            rel = np.abs(a_win - a_sys) / np.abs(a_sys)
            i = int(np.argmax(rel)) if rel.size else 0
            rows.append({
                "tile": [ty, tx], "n": int(inner.sum()),
                "cells_match": bool(np.array_equal(system.comp_cell[gid], gcell)),
                "bit_equal": bool(np.array_equal(a_sys, a_win)),
                "n_diff": int((a_sys != a_win).sum()),
                "max_rel": float(rel.max()) if rel.size else 0.0,
                "area_at_max": float(a_sys[i]) if rel.size else 0.0,
                "min_area": float(a_sys.min()) if rel.size else 0.0,
            })  # fmt: skip
    out = paths.cache_dir(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rel_all = np.array([r["max_rel"] for r in rows])
    summary = {
        "level": args.level, "tiles": len(rows), "every": args.every,
        "tiles_not_bit_equal": int(sum(not r["bit_equal"] for r in rows)),
        "cells_mismatch": int(sum(not r["cells_match"] for r in rows)),
        "max_rel": float(rel_all.max()) if rel_all.size else 0.0,
        "quantiles_of_tile_max_rel": {
            q: float(np.quantile(rel_all, float(q))) for q in ("0.5", "0.9", "0.99", "1.0")
        } if rel_all.size else {},
        "seconds": time.perf_counter() - t0, "rows": rows,
    }  # fmt: skip
    (out / "area-probe.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
