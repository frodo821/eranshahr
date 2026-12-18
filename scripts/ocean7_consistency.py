"""Global 15' solution against regional 15' solutions (the global stage, task 1).

    uv run python scripts/ocean7_consistency.py [--out data/cache/runs/ocean7-consistency]

Regional: the step-3 pipeline (``build_water_grid`` + ``ReferenceFiller`` +
``CorrectionOperator``) at factor 60 (15') on the regional 15" sea masks of
``ocean4-domains`` (Red Sea: small, large, whole) and ``ocean5-lombok`` (small, large,
whole), whose outer edges are artificial (``d phi / dn = 0``). Reference: the GLORYS12V1
global 15.81 m layer for both (so only the domain differs). Global: the cached 15'
products (``scripts/ocean7_global.py``, direct solver). Sea levels 0, -50, -100, -120 m,
ell 50, 200, 500 km, months 1..12.

**Metric**: the correction transport across the strait section, ``T = sum W (phi_j -
phi_i) / d`` over the 15' y-openings across the section latitude in the section's
columns (m^3/s per m of depth, i.e. m^2/s; northward positive = into the Red Sea, out
of the Indian Ocean at Lombok). The reference part is the same in both and left out.

**Tolerance, set before running** (theory of ``(I - ell^2 Lap) phi = 0``): the regional
solution differs from the global one by the response to the flux the global solution
passes through the regional domain's artificial edges, ``F_edge = sum W |phi_j - phi_i|
/ d`` over the global openings crossing those edges (the regional problem sets it to
zero). That response decays like ``exp(-x / ell)`` with the distance ``x`` from the edge
(the half-line solution), and a reflection off the far coast at most doubles it, so

    |T_global - T_regional| <= 2 F_edge exp(-D / ell) + 1e-9 max|T|,

with ``D`` the distance from the section midpoint to the nearest water fine cell on the
domain's artificial edge. Expected from the earlier regional comparisons (``ell`` = 500
km was not converged in the regional domains): the relative differences grow with
``ell`` and shrink with ``D``; ell = 50 km agrees to round-off where ``D >> ell``.

Also per component: the difference of the corrected component gradient (m/s) against
the distance to the artificial edge in units of ell (diagnostic, no tolerance).
Outputs ``results.json`` and ``tables.md`` in ``--out`` (``data/cache``, not committed).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import ocean7_global as o7  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.sources.glorys import GLORYS_SUBSETS, read_currents  # noqa: E402
from eranshahr.ocean import (  # noqa: E402
    Boundary,
    CorrectionOperator,
    SphericalGeometry,
    build_water_grid,
    sample_reference,
)
from eranshahr.ocean.fill import ReferenceFiller  # noqa: E402
from eranshahr.ocean.globalfield import (  # noqa: E402
    DirectSolver,
    global_cache_dir,
    load_product,
)
from eranshahr.ocean.watergrid import EARTH_RADIUS  # noqa: E402

FACTOR = 60
LEVELS = (0.0, -50.0, -100.0, -120.0)
ELLS_KM = (50.0, 200.0, 500.0)
MONTHS = tuple(range(1, 13))
REGIONS: dict[str, dict[str, Any]] = {
    "red-sea": {
        "dir": "data/cache/runs/ocean4-domains",
        "domains": ("small", "large", "whole"),
        "section_lat": 12.75,
        "section_lon": (42.75, 43.75),
    },
    "lombok": {
        "dir": "data/cache/runs/ocean5-lombok",
        "domains": ("small", "large", "whole"),
        "section_lat": -8.5,
        "section_lon": (115.25, 116.5),
    },
}


def _hav(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS * np.arcsin(np.sqrt(np.minimum(a, 1.0)))


def section_transport(
    comp_cell: np.ndarray, ncols: int, op: dict[str, np.ndarray], phi: np.ndarray,
    row: int, col0: int, col1: int,
) -> float:  # fmt: skip
    """Sum of W (phi_j - phi_i) / d over the y-openings from computation row ``row - 1``
    to ``row`` in columns ``col0..col1 - 1`` (northward positive)."""
    r_i, c_i = np.divmod(comp_cell[op["i"]], ncols)
    sel = (op["axis"] == 1) & (r_i == row - 1) & (c_i >= col0) & (c_i < col1)
    i, j = op["i"][sel], op["j"][sel]
    return float((op["width"][sel] * (phi[j] - phi[i]) / op["dist"][sel]).sum())


def run_region(
    name: str, cfg: dict[str, Any], ref: Any, cache: Path, inputs: dict[str, Any]
) -> list[dict[str, Any]]:
    out = []
    nxc_g = o7.SHAPE[1] // FACTOR
    for level in LEVELS:
        sysg = load_product(cache, "system", inputs, level=level, factor=FACTOR)
        opg = {
            "i": sysg["op_i"], "j": sysg["op_j"], "axis": sysg["op_axis"].astype(np.int64),
            "width": sysg["op_width"], "dist": sysg["op_dist"],
        }  # fmt: skip
        cc_g = sysg["comp_cell"]
        phig = {
            (e, m): load_product(
                cache, "solution", inputs, level=level, factor=FACTOR, month=m,
                ell=e * 1e3, solver=DirectSolver.spec,
            )["phi"]
            for e in ELLS_KM
            for m in MONTHS
        }  # fmt: skip
        for dom in cfg["domains"]:
            t0 = time.perf_counter()
            d = np.load(Path(cfg["dir"]) / f"sea_{dom}_{int(level)}.npz")
            modern = np.load(Path(cfg["dir"]) / f"sea_{dom}_0.npz")["sea"]
            west, south, dlon, dlat = (float(x) for x in d["grid"])
            sea = d["sea"]
            geo = SphericalGeometry(west, south, dlon, dlat)
            ny, nx = sea.shape
            assert ny % FACTOR == 0
            assert nx % FACTOR == 0
            lon_c, lat_c = geo.centres(ny, nx)
            grid = build_water_grid(sea, geo, factor=FACTOR, boundary=Boundary())
            u1, v1, valid1 = sample_reference(ref, 1, lon_c, lat_c)
            filler = ReferenceFiller(grid, valid1, modern)
            resolved = filler.fill(u1, v1).resolved_water
            g2 = build_water_grid(resolved, geo, factor=FACTOR, boundary=Boundary())
            nxc_r = nx // FACTOR
            r_off = round((south + 90.0) * 4)
            c_off = round((west + 180.0) * 4)
            # global ids of the regional components (cell and rank), checked by area
            rr, cr = np.divmod(g2.comp_cell, nxc_r)
            gcell = (rr + r_off) * nxc_g + (cr + c_off)
            start = np.searchsorted(g2.comp_cell, g2.comp_cell, side="left")
            rank = np.arange(g2.n) - start
            gid = np.searchsorted(cc_g, gcell, side="left") + rank
            ok = (gid < cc_g.size) & (cc_g[np.minimum(gid, cc_g.size - 1)] == gcell)
            ok &= np.isclose(sysg["area"][np.minimum(gid, cc_g.size - 1)], g2.area, rtol=1e-9)
            ok &= sysg["resolved"][np.minimum(gid, cc_g.size - 1)]
            # the artificial edge: water fine cells on the outer ring
            ring = np.zeros_like(resolved)
            ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
            er, ec = np.nonzero(ring & resolved)
            lat0 = cfg["section_lat"]
            lon_mid = 0.5 * sum(cfg["section_lon"])
            dist_edge = (
                float(_hav(lon_mid, lat0, lon_c[ec], lat_c[er]).min()) if er.size else np.inf
            )
            # global openings crossing the regional domain's edge (inside <-> outside)
            ri, ci = np.divmod(cc_g[opg["i"]], nxc_g)
            rj, cj = np.divmod(cc_g[opg["j"]], nxc_g)
            nyc_r = ny // FACTOR

            def inside(
                r: Any, c: Any, r_off: int = r_off, c_off: int = c_off,
                nyc_r: int = nyc_r, nxc_r: int = nxc_r,
            ) -> Any:  # fmt: skip
                return (r >= r_off) & (r < r_off + nyc_r) & (c >= c_off) & (c < c_off + nxc_r)

            cross = inside(ri, ci) != inside(rj, cj)
            # the section in both grids
            row_g = round((lat0 + 90.0) * 4)
            col0_g = round((cfg["section_lon"][0] + 180.0) * 4)
            col1_g = round((cfg["section_lon"][1] + 180.0) * 4)
            opr = {
                "i": g2.openings.i, "j": g2.openings.j, "axis": g2.openings.axis,
                "width": g2.openings.width, "dist": g2.openings.dist,
            }  # fmt: skip
            # component distance to the edge (computation-cell centre to edge cells)
            clon = west + (cr + 0.5) * FACTOR * dlon
            clat = south + (rr + 0.5) * FACTOR * dlat
            if er.size:
                stride = max(1, er.size // 4000)
                elon, elat = lon_c[ec][::stride], lat_c[er][::stride]
                cdist = np.array(
                    [float(_hav(x, y, elon, elat).min()) for x, y in zip(clon, clat, strict=True)]
                )
            else:
                cdist = np.full(g2.n, np.inf)
            ops = {e: CorrectionOperator(g2, e * 1e3) for e in ELLS_KM}
            for m in MONTHS:
                u, v, _ = sample_reference(ref, m, lon_c, lat_c)
                q = filler.fill(u, v)
                u0, v0 = np.nan_to_num(q.u), np.nan_to_num(q.v)
                for e in ELLS_KM:
                    corr = ops[e].solve(u0, v0)
                    phig_m = phig[(e, m)]
                    t_r = section_transport(
                        g2.comp_cell, nxc_r, opr, corr.phi,
                        row_g - r_off, col0_g - c_off, col1_g - c_off,
                    )  # fmt: skip
                    t_g = section_transport(cc_g, nxc_g, opg, phig_m, row_g, col0_g, col1_g)
                    sel = cross
                    f_edge = float(
                        (
                            opg["width"][sel]
                            * np.abs(np.nan_to_num(phig_m[opg["j"][sel]] - phig_m[opg["i"][sel]]))
                            / opg["dist"][sel]
                        ).sum()
                    )
                    # component-gradient difference against the edge distance
                    gx_r, gy_r = corr.component_gradient()
                    rec = {
                        "region": name, "domain": dom, "level": level, "ell_km": e, "month": m,
                        "T_regional": t_r, "T_global": t_g, "F_edge": f_edge,
                        "D_m": dist_edge, "matched": float(ok.mean()),
                    }  # fmt: skip
                    # phi differences of matched components, by distance bins (in ell)
                    dphi = np.abs(corr.phi[ok] - phig_m[gid[ok]])
                    bins = np.array([0, 0.5, 1, 2, 3, 5, np.inf])
                    k = np.digitize(cdist[ok] / (e * 1e3), bins) - 1
                    scale = float(np.abs(phig_m[gid[ok]]).max()) if ok.any() else 1.0
                    rec["dphi_rel_by_dist"] = [
                        float(dphi[k == b].max() / scale) if (k == b).any() else None
                        for b in range(len(bins) - 1)
                    ]
                    rec["grad_max_regional"] = float(np.hypot(gx_r, gy_r).max())
                    out.append(rec)
            print(name, dom, level, f"{time.perf_counter() - t0:.0f}s", flush=True)
    return out


def evaluate(recs: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str, float, float], list[dict[str, Any]]] = {}
    for r in recs:
        groups.setdefault((r["region"], r["domain"], r["level"], r["ell_km"]), []).append(r)
    rows = []
    for (reg, dom, lv, e), rs in sorted(groups.items()):
        tmax = max(max(abs(r["T_global"]), abs(r["T_regional"])) for r in rs)
        worst = 0.0
        passed = True
        for r in rs:
            diff = abs(r["T_global"] - r["T_regional"])
            tol = 2 * r["F_edge"] * np.exp(-r["D_m"] / (e * 1e3)) + 1e-9 * tmax
            r["diff"], r["tol"] = diff, tol
            passed &= diff <= tol
            worst = max(worst, diff / tmax if tmax else 0.0)
        rows.append({
            "region": reg, "domain": dom, "level": lv, "ell_km": e,
            "D_km": rs[0]["D_m"] / 1e3, "exp_D_ell": float(np.exp(-rs[0]["D_m"] / (e * 1e3))),
            "max_rel_diff": worst, "max_abs_T": tmax,
            "max_diff_over_tol": max(r["diff"] / r["tol"] for r in rs),
            "pass": bool(passed),
        })  # fmt: skip
    return {"rows": rows, "all_pass": all(r["pass"] for r in rows)}


def tables(ev: dict[str, Any], recs: list[dict[str, Any]]) -> str:
    lines = [
        "# Global 15' vs regional 15'",
        "",
        "| region | domain | level | ell | D km | e^-D/l | max rel diff | max diff/tol | pass |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ev["rows"]:
        lines.append(
            f"| {r['region']} | {r['domain']} | {int(r['level'])} | {int(r['ell_km'])} | "
            f"{r['D_km']:.0f} | {r['exp_D_ell']:.2g} | {r['max_rel_diff']:.2e} | "
            f"{r['max_diff_over_tol']:.2g} | {r['pass']} |"
        )
    lines += ["", "## Section correction transport (10^3 m^2/s), months 1/6/8", ""]
    lines.append("| region | domain | level | ell | global 1/6/8 | regional 1/6/8 |")
    lines.append("|---|---|---|---|---|---|")
    key = {(r["region"], r["domain"], r["level"], r["ell_km"], r["month"]): r for r in recs}
    for reg in REGIONS:
        for dom in REGIONS[reg]["domains"]:
            for lv in LEVELS:
                for e in ELLS_KM:
                    rs = [key[(reg, dom, lv, e, m)] for m in (1, 6, 8)]
                    g = " / ".join(f"{r['T_global'] / 1e3:.2f}" for r in rs)
                    rr = " / ".join(f"{r['T_regional'] / 1e3:.2f}" for r in rs)
                    lines.append(f"| {reg} | {dom} | {int(lv)} | {int(e)} | {g} | {rr} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/cache/runs/ocean7-consistency")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = DataPaths.default()
    cache = global_cache_dir(paths)
    ref, _ = read_currents(paths.raw_dir("glorys12", GLORYS_SUBSETS["global"].filename))
    inputs = o7.inputs(ref.depth)
    recs: list[dict[str, Any]] = []
    for name, cfg in REGIONS.items():
        recs += run_region(name, cfg, ref, cache, inputs)
    ev = evaluate(recs)
    (out / "results.json").write_text(json.dumps({"records": recs, **ev}, indent=1, default=float))
    (out / "tables.md").write_text(tables(ev, recs))
    print(tables(ev, recs))


if __name__ == "__main__":
    main()
