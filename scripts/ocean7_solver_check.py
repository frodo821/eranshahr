"""The iterative solver against the direct one, and the polar rows and the dateline of
the global 15' system (the global stage, task 2).

    uv run python scripts/ocean7_solver_check.py regional|global|grid
        [--out data/cache/runs/ocean7-solver]

**Tolerances, set before running**: PCG (two-level preconditioner,
:mod:`eranshahr.ocean.iterative`, ``rtol`` = 1e-10 on ``||b - A x|| / ||b||``) is accepted
where, for every case, ``max |phi_pcg - phi_lu| <= 1e-8 max |phi_lu|`` and the corrected
normal velocity of every opening differs by at most 1e-6 m/s (``|delta (phi_j - phi_i)
/ d|``; far below the cm/s scales that matter for voyages).

- ``regional``: the Red Sea + Gulf of Aden and the Lombok wide area at 1' (factor 4) and
  4' (factor 16), sea levels 0 and -120 m (masks of ``ocean4-domains`` and
  ``ocean5-lombok``), ell 50/200/500 km, months 1 and 8, systems built in tiles; also
  diagonal scaling (Jacobi PCG) for the iteration count.
- ``global``: the global 15' system of each sea level present in the tile parts
  (``scripts/ocean7_global.py``), ell 50/200/500 km, months 1 and 8: direct against PCG,
  and PCG against the cached direct products.
- ``grid``: the polar rows and the antimeridian of the global 15' system at 0 m: the
  openings across 180 degrees against a non-periodic build of a strip straddling it,
  the polar ring, and the solution there.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

import ocean6_global as o6  # noqa: E402
import ocean7_global as o7  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.sources.glorys import (  # noqa: E402
    GLORYS_SUBSETS,
    Glorys12Climatology,
    load_currents,
    read_currents,
)
from eranshahr.ocean.globalfield import DirectSolver, global_cache_dir, load_product  # noqa: E402
from eranshahr.ocean.iterative import (  # noqa: E402
    JacobiPreconditioner,
    TwoLevelPreconditioner,
    aggregates,
    line_matrix,
    pcg,
)
from eranshahr.ocean.tiles import (  # noqa: E402
    ReferenceSampler,
    TiledReference,
    build_tiled_system,
    resolved_matrix,
)
from eranshahr.ocean.watergrid import Boundary, SphericalGeometry, build_water_grid  # noqa: E402

TOL_PHI = 1e-8
TOL_VEL = 1e-6
RTOL = 1e-10
ELLS_KM = (50.0, 200.0, 500.0)
MONTHS = (1, 8)
REGIONS = {
    "red-sea": ("data/cache/runs/ocean4-domains", ("red-sea-aden", (32.0, 8.0, 52.0, 30.0))),
    "lombok": ("data/cache/runs/ocean5-lombok", ("global", (105.0, -15.0, 135.0, 0.0))),
}


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def compare(system: Any, tr: TiledReference, bs: dict[tuple[float, int], np.ndarray],
            ncols: int, *, jacobi: bool = False) -> list[dict[str, Any]]:  # fmt: skip
    """Direct against PCG for the right-hand sides ``bs[(ell_km, month)]``."""
    res = tr.resolved
    keep = res
    new = np.cumsum(keep) - 1
    sel = keep[system.op_i]
    oi, oj, od = new[system.op_i[sel]], new[system.op_j[sel]], system.op_dist[sel]
    out = []
    for e in ELLS_KM:
        mat = resolved_matrix(system, res, e * 1e3)
        t = time.perf_counter()
        lu = spla.splu(mat)
        t_lu = time.perf_counter() - t
        lu_nnz = int(lu.L.nnz + lu.U.nnz)
        mat = mat.tocsr()
        t = time.perf_counter()
        agg = aggregates(system.comp_cell[res], ncols, oi, oj, 4)
        pre = TwoLevelPreconditioner(mat, line_matrix(system, e * 1e3, res), agg)
        t_pre = time.perf_counter() - t
        for (ek, m), b in bs.items():
            if ek != e:
                continue
            t = time.perf_counter()
            x_lu = lu.solve(b)
            t_solve = time.perf_counter() - t
            r = pcg(mat, b, pre, rtol=RTOL)
            dphi = float(np.abs(r.x - x_lu).max() / np.abs(x_lu).max())
            dvel = float(np.abs(((r.x - x_lu)[oj] - (r.x - x_lu)[oi]) / od).max())
            rec = {
                "ell_km": e, "month": m, "n": int(res.sum()), "lu_factor_s": t_lu,
                "lu_solve_s": t_solve, "lu_nnz": lu_nnz, "pcg_setup_s": t_pre,
                "pcg_iterations": r.iterations, "pcg_s": r.seconds,
                "pcg_true_rel_residual": r.true_rel_residual, "phi_rel_diff": dphi,
                "vel_diff": dvel, "line_nnz": pre.line_nnz, "coarse_nnz": pre.coarse_nnz,
                "aggregates": pre.nagg, "pass": dphi <= TOL_PHI and dvel <= TOL_VEL,
                "rss_gb": _rss(),
            }  # fmt: skip
            if jacobi:
                rj = pcg(mat, b, JacobiPreconditioner(mat), rtol=RTOL, max_iter=20000)
                rec["jacobi_iterations"] = rj.iterations
                rec["jacobi_converged"] = rj.converged
                rec["jacobi_s"] = rj.seconds
            out.append(rec)
            print(json.dumps(rec), flush=True)
        del lu, pre
    return out


def cmd_regional(out: Path) -> None:
    recs = []
    for region, (sea_dir, (subset, bbox)) in REGIONS.items():
        ref = load_currents(
            Glorys12Climatology(subset).extract(DataPaths.default(), "currents", bbox)
        )
        for level in (0.0, -120.0):
            d = np.load(Path(sea_dir) / f"sea_whole_{int(level)}.npz")
            modern = np.load(Path(sea_dir) / "sea_whole_0.npz")["sea"]
            west, south, dlon, dlat = (float(x) for x in d["grid"])
            geo = SphericalGeometry(west, south, dlon, dlat)
            for factor in (4, 16):
                sea = d["sea"]
                ny, nx = (sea.shape[0] // factor) * factor, (sea.shape[1] // factor) * factor
                sea, mod = sea[:ny, :nx], modern[:ny, :nx]

                def rd_sea(r0: int, r1: int, c0: int, c1: int, s: Any = sea) -> Any:
                    return s[r0:r1, c0:c1]

                def rd_mod(r0: int, r1: int, c0: int, c1: int, s: Any = mod) -> Any:
                    return s[r0:r1, c0:c1]

                system, terms = build_tiled_system(
                    rd_sea, rd_mod, sea.shape, geo, factor, (150, 150), ReferenceSampler.of(ref, 1)
                )
                tr = TiledReference(system, terms)
                bs = {}
                for m in MONTHS:
                    k = ref.index(m)
                    us, vs = ref.u[k].ravel(), ref.v[k].ravel()
                    s = tr.coast_sum(us, vs, tr.fill(us, vs))[tr.resolved]
                    for e in ELLS_KM:
                        bs[(e, m)] = -((e * 1e3) ** 2) * s
                for r in compare(system, tr, bs, nx // factor, jacobi=True):
                    recs.append({"region": region, "level": level, "factor": factor, **r})
    res = {"tol_phi": TOL_PHI, "tol_vel": TOL_VEL, "rtol": RTOL, "records": recs,
           "all_pass": all(r["pass"] for r in recs)}  # fmt: skip
    (out / "regional.json").write_text(json.dumps(res, indent=1))
    print("all_pass", res["all_pass"])


def cmd_global(out: Path, levels: list[float], work: Path) -> None:
    paths = DataPaths.default()
    cache = global_cache_dir(paths)
    ref, _ = read_currents(paths.raw_dir("glorys12", GLORYS_SUBSETS["global"].filename))
    inputs = o7.inputs(ref.depth)
    recs = []
    for level in levels:
        system, terms, _stats = o7.assemble_streaming(work, 60, level)
        tr = TiledReference(system, terms)
        bs = {}
        for m in MONTHS:
            k = ref.index(m)
            us, vs = ref.u[k].ravel(), ref.v[k].ravel()
            s = tr.coast_sum(us, vs, tr.fill(us, vs))[tr.resolved]
            for e in ELLS_KM:
                bs[(e, m)] = -((e * 1e3) ** 2) * s
        for r in compare(system, tr, bs, o7.SHAPE[1] // 60):
            stored = load_product(
                cache, "solution", inputs, level=level, factor=60, month=r["month"],
                ell=r["ell_km"] * 1e3, solver=DirectSolver.spec,
            )["phi"][tr.resolved]  # fmt: skip
            x_lu = spla.splu(resolved_matrix(system, tr.resolved, r["ell_km"] * 1e3)).solve(
                bs[(r["ell_km"], r["month"])]
            )
            r["stored_equals_direct"] = bool(np.array_equal(stored, x_lu))
            recs.append({"level": level, "factor": 60, **r})
    res = {"tol_phi": TOL_PHI, "tol_vel": TOL_VEL, "rtol": RTOL, "records": recs,
           "all_pass": all(r["pass"] for r in recs)}  # fmt: skip
    (out / "global.json").write_text(json.dumps(res, indent=1))
    print("all_pass", res["all_pass"])


def cmd_grid(out: Path, work: Path) -> None:
    """The antimeridian and the polar rows of the 0 m 15' system."""
    paths = DataPaths.default()
    cache = global_cache_dir(paths)
    ref, _ = read_currents(paths.raw_dir("glorys12", GLORYS_SUBSETS["global"].filename))
    inputs = o7.inputs(ref.depth)
    factor = 60
    sysg = load_product(cache, "system", inputs, level=0.0, factor=factor)
    nyc, nxc = o7.SHAPE[0] // factor, o7.SHAPE[1] // factor
    cc = sysg["comp_cell"]
    oi, oj, ax = sysg["op_i"], sysg["op_j"], sysg["op_axis"]
    ri, ci = np.divmod(cc[oi], nxc)
    _rj, cj = np.divmod(cc[oj], nxc)
    res: dict[str, Any] = {}
    # 1. openings across the antimeridian vs a non-periodic strip 179.5 E .. 180.5 E
    across = (ax == 0) & (ci == nxc - 1) & (cj == 0)
    masks = o6._Masks(work, 0.0)
    ncs = 2  # computation columns each side
    nx = o7.SHAPE[1]

    def read(r0: int, r1: int, c0: int, c1: int) -> Any:
        return masks(r0, r1, c0, c1)

    from eranshahr.ocean.tiles import read_window

    strip = np.asarray(
        read_window(read, 0, o7.SHAPE[0], nx - ncs * factor, nx + ncs * factor, nx), dtype=bool
    )
    geo = SphericalGeometry(180.0 - ncs * factor / 240.0, -90.0, 1 / 240, 1 / 240)
    g = build_water_grid(strip, geo, factor=factor, boundary=Boundary())
    _sr, sc = np.divmod(g.comp_cell[g.openings.i], 2 * ncs)
    mid = (g.openings.axis == 0) & (sc == ncs - 1)
    w_strip = np.sort(g.openings.width[mid])
    w_glob = np.sort(sysg["op_width"][across])
    res["antimeridian"] = {
        "openings_global": int(across.sum()),
        "openings_strip": int(mid.sum()),
        "widths_equal": bool(
            w_strip.size == w_glob.size and np.allclose(w_strip, w_glob, rtol=1e-12)
        ),
        "dist_equal": bool(
            np.allclose(np.sort(g.openings.dist[mid]), np.sort(sysg["op_dist"][across]), rtol=1e-12)
        ),
        "width_total_km": float(w_glob.sum() / 1e3),
    }
    # the solution across the antimeridian against the neighbouring meridians
    cont = {}
    for e in ELLS_KM:
        phi = load_product(cache, "solution", inputs, level=0.0, factor=factor, month=1,
                           ell=e * 1e3, solver=DirectSolver.spec)["phi"]  # fmt: skip
        gr = np.abs(phi[oj] - phi[oi]) / sysg["op_dist"]
        stats = {}
        for name, col in (("across_180", nxc - 1), ("179.75", nxc - 2), ("-179.75", 0)):
            sel = (ax == 0) & (ci == col)
            stats[name] = {
                "median": float(np.median(gr[sel])),
                "p99": float(np.quantile(gr[sel], 0.99)),
                "max": float(gr[sel].max()),
                "n": int(sel.sum()),
            }
        cont[str(int(e))] = stats
    res["antimeridian"]["correction_speed"] = cont
    # 2. the polar rows
    top = cc // nxc == nyc - 1
    k500 = (500e3) ** 2 * sysg["op_width"] / sysg["op_dist"]
    polar = {}
    for row in (nyc - 1, nyc - 2, nyc - 10, nyc // 2):
        selx = (ax == 0) & (ri == row)
        sely = (ax == 1) & (ri == row)
        comp = cc // nxc == row
        polar[str(row)] = {
            "lat_centre": -90 + (row + 0.5) * factor / 240,
            "components": int(comp.sum()),
            "x_openings": int(selx.sum()),
            "y_openings_to_north": int(sely.sum()),
            "min_dist_x_m": float(sysg["op_dist"][selx].min()) if selx.any() else None,
            "max_kx_over_area_ell500": float((k500[selx] / sysg["area"][oi[selx]]).max())
            if selx.any() else None,
            "max_ky_over_area_ell500": float((k500[sely] / sysg["area"][oi[sely]]).max())
            if sely.any() else None,
        }  # fmt: skip
    res["polar"] = polar
    res["top_row_ring_closed"] = bool(
        top.sum() == nxc and ((ax == 0) & (ri == nyc - 1)).sum() == nxc
    )
    sol = {}
    for e in ELLS_KM:
        s = load_product(cache, "solution", inputs, level=0.0, factor=factor, month=1,
                         ell=e * 1e3, solver=DirectSolver.spec)  # fmt: skip
        speed = np.hypot(s["u"], s["v"]).astype(np.float64)
        rows = cc // nxc
        sol[str(int(e))] = {
            f"rows_{a}_{b}": float(np.nanmax(speed[(rows >= a) & (rows < b)]))
            for a, b in ((nyc - 2, nyc), (nyc - 8, nyc - 2), (nyc - 40, nyc - 8))
        }
    res["polar_corrected_speed_max"] = sol
    (out / "grid.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("regional", "global", "grid"))
    ap.add_argument("--out", default="data/cache/runs/ocean7-solver")
    ap.add_argument("--levels", type=float, nargs="+", default=[0.0, -120.0])
    ap.add_argument("--work", default=str(o7.WORK))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "regional":
        cmd_regional(out)
    elif a.cmd == "global":
        cmd_global(out, a.levels, Path(a.work))
    else:
        cmd_grid(out, Path(a.work))


if __name__ == "__main__":
    main()
