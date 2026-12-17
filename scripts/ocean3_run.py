"""Ocean currents step ③ (``docs/ocean-currents.md`` §3 ③, §5): Bab el-Mandeb, monthly
reference flow corrected to the coast at several sea levels.

    uv run python scripts/ocean3_run.py [--out data/cache/runs/ocean3-bab-el-mandeb]
                                        [--workers 3] [--quick]

Topographic experiments, not era estimates: the modern GLORYS12V1 monthly climatology
(15.81 m level) on ETOPO 2022 15" terrain with the sea level set to 0, -50, -100 and
-120 m. For each sea level, domain (small 42-45 E x 11-14 N, large 40-48 E x 10-18 N),
computation grid (factor 4 = 1', factor 16 = 4' of the 15" mask; factor 1 = the 15" grid
itself on the small domain); step 4 adds the whole Red Sea and Gulf of Aden (32-52 E x
8-30 N, the wide area itself) and samples every domain from the ``red-sea-aden``
subset) and correction length ell (50, 200, 500 km, provisional):

- the sea is decided on a wide area (32-52 E x 8-30 N) from an open-ocean seed in the
  Gulf of Aden, then cut; whether the Red Sea stays connected is reported on the 15"
  grid and on block means of 1', 4', 5' and 15';
- the reference is sampled on the 15" cells, kept on the sea common to now and the era,
  filled harmonically over shared sea faces, unresolved bodies dropped;
- outputs per month: the normal-velocity line integral (m^2/s, positive into the Red
  Sea) across the strait section at 12.8 N between 42.9 and 43.7 E (land at both ends)
  before and after the correction, the share of that section and of the domain's water
  depending on filled values, the correction against distance from the coast,
  coast/residual checks; run time and peak memory of each task (a separate process).

Also the vertical structure of the modern strait flow in the 0-30 m subset (context for
the one-layer limits). Writes ``results.json``, ``tables.md`` and figures into ``--out``
(``data/cache``: never committed, by the repository rule; figures of derived fields
carry the credit "Contains modified Copernicus Marine Service information").
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import scipy.ndimage as ndi  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.grid import GridSpec  # noqa: E402
from eranshahr.data.sources import Etopo2022  # noqa: E402
from eranshahr.data.sources.base import load_raster  # noqa: E402
from eranshahr.data.sources.glorys import (  # noqa: E402
    Glorys12Climatology,
    load_currents,
    read_currents,
)
from eranshahr.ocean import (  # noqa: E402
    Boundary,
    CorrectionOperator,
    SphericalGeometry,
    build_water_grid,
    sample_reference,
)
from eranshahr.ocean.domain import Surface, block_mean_sea, sea_domain  # noqa: E402
from eranshahr.ocean.fill import Q0Class, ReferenceFiller  # noqa: E402
from eranshahr.ocean.watergrid import EARTH_RADIUS  # noqa: E402

REGIONS: dict[str, dict[str, Any]] = {
    "bab-el-mandeb": {
        "WIDE": (32.0, 8.0, 52.0, 30.0),
        "SEED": (50.0, 13.0),  # Gulf of Aden, ~2 km deep
        "PROBE": (38.0, 20.0),  # a deep point of the central Red Sea
        "PROBE_BOX": None,  # connectivity on the whole wide area
        "DOMAINS": {
            "small": (42.0, 11.0, 45.0, 14.0),
            "large": (40.0, 10.0, 48.0, 18.0),
            "whole": (32.0, 8.0, 52.0, 30.0),  # the whole Red Sea and Gulf of Aden (step 4)
        },
        "REFERENCE": ("red-sea-aden", (32.0, 8.0, 52.0, 30.0)),
        "SECTION_LAT": 12.8,  # coast to coast: 43.09-43.49 E on the 15" grid at 0 m
        "SECTION_LON": (42.9, 43.7),
        "VERTICAL": True,
    },
    "lombok": {
        "WIDE": (105.0, -15.0, 135.0, 0.0),
        "SEED": (110.0, -12.0),  # Indian Ocean south of Java, ~5 km deep
        # the strait's own connectivity: from its southern entrance to its northern one,
        # inside a box around the strait only (the basins also join through other straits)
        "PROBE": (115.85, -8.05),
        "PROBE_SEED": (115.85, -9.15),
        "PROBE_BOX": (115.2, -9.3, 116.4, -7.9),
        "DOMAINS": {
            "small": (114.0, -10.5, 118.0, -6.5),
            "large": (110.0, -14.0, 122.0, -3.0),
            "whole": (105.0, -15.0, 135.0, 0.0),
        },
        "REFERENCE": ("global", (105.0, -15.0, 135.0, 0.0)),
        "SECTION_LAT": -8.5,  # Bali (east coast ~115.6 E) to Lombok (west coast ~116.05 E)
        "SECTION_LON": (115.3, 116.4),
        "VERTICAL": False,
    },
}
REGION = "bab-el-mandeb"
WIDE: tuple[float, float, float, float] = REGIONS[REGION]["WIDE"]
SEED: tuple[float, float] = REGIONS[REGION]["SEED"]
PROBE: tuple[float, float] = REGIONS[REGION]["PROBE"]
PROBE_SEED: tuple[float, float] | None = None
PROBE_BOX: tuple[float, float, float, float] | None = None
DOMAINS: dict[str, tuple[float, float, float, float]] = REGIONS[REGION]["DOMAINS"]
REFERENCE: tuple[str, tuple[float, float, float, float]] = REGIONS[REGION]["REFERENCE"]
"""The GLORYS subset sampled for every domain (it covers them all; on the cells it shares
with the smaller subsets the values are the same dataset's)."""
SECTION_LAT: float = REGIONS[REGION]["SECTION_LAT"]
SECTION_LON: tuple[float, float] = REGIONS[REGION]["SECTION_LON"]
VERTICAL = True
LEVELS = (0.0, -50.0, -100.0, -120.0)
FACTORS = {"small": (1, 4, 16), "large": (4, 16), "whole": (4, 16)}
SERIAL = frozenset({"whole"})
"""Domains whose tasks run one at a time (memory: ~3-5 GB each)."""
ELLS_KM = (50.0, 200.0, 500.0)
MONTHS = tuple(range(1, 13))


def use_region(name: str) -> None:
    """Set the module's region settings (in every worker process too)."""
    global REGION, PROBE_SEED, PROBE_BOX
    cfg = REGIONS[name]
    REGION = name
    globals().update({k: v for k, v in cfg.items()})
    PROBE_SEED = cfg.get("PROBE_SEED")
    PROBE_BOX = cfg.get("PROBE_BOX")


BLOCK_FACTORS = {4: "1'", 16: "4'", 20: "5' (GLORYS 1/12)", 60: "15' (0.25)"}
DIST_BINS_KM = (0.0, 5.0, 10.0, 20.0, 50.0, 100.0, np.inf)


def _wide_elevation(paths: DataPaths) -> tuple[GridSpec, np.ndarray]:
    raster = load_raster(Etopo2022().extract(paths, "elevation", WIDE))
    return raster.grid, np.asarray(raster.values, dtype=np.float64).reshape(
        raster.grid.ny, raster.grid.nx
    )


def _trim(sea: np.ndarray, grid: GridSpec, k: int) -> tuple[np.ndarray, GridSpec]:
    ny, nx = (sea.shape[0] // k) * k, (sea.shape[1] // k) * k
    return sea[:ny, :nx], GridSpec(grid.west, grid.south, grid.dlon, grid.dlat, nx, ny)


def prepare(paths: DataPaths, out: Path) -> dict[str, Any]:
    """Sea domains of every level on the wide area, their cuts, and the strait status."""
    t0 = time.perf_counter()
    grid, z = _wide_elevation(paths)
    info: dict[str, Any] = {
        "wide_grid": [grid.west, grid.south, grid.dlon, grid.dlat, grid.nx, grid.ny],
        "seed_elevation_m": float(
            z[int((SEED[1] - grid.south) / grid.dlat), int((SEED[0] - grid.west) / grid.dlon)]
        ),
        "levels": {},
    }
    rj = int((PROBE[1] - grid.south) / grid.dlat)
    ri = int((PROBE[0] - grid.west) / grid.dlon)
    if PROBE_BOX is not None:
        # the strait alone: a sub-grid around it, seeded at its other entrance
        w0, s0, e0, n0 = PROBE_BOX
        i0, i1 = int((w0 - grid.west) / grid.dlon), int((e0 - grid.west) / grid.dlon)
        j0, j1 = int((s0 - grid.south) / grid.dlat), int((n0 - grid.south) / grid.dlat)
        pgrid = GridSpec(
            grid.west + i0 * grid.dlon,
            grid.south + j0 * grid.dlat,
            grid.dlon,
            grid.dlat,
            i1 - i0,
            j1 - j0,
        )
        pz = z[j0:j1, i0:i1]
        pseed = PROBE_SEED
        pj, pi = rj - j0, ri - i0
    else:
        pgrid, pz, pseed, pj, pi = grid, z, SEED, rj, ri

    def connected(level: float) -> bool:
        assert pseed is not None
        return bool(sea_domain(pgrid, pz, level, pseed).surface[pj, pi] == Surface.SEA)

    for level in LEVELS:
        d = sea_domain(grid, z, level, SEED)
        lv: dict[str, Any] = {"probe_connected_15s": connected(level)}
        blocks: dict[str, bool | None] = {}
        for k, name in BLOCK_FACTORS.items():
            ny, nx = (pgrid.ny // k) * k, (pgrid.nx // k) * k
            g2 = GridSpec(pgrid.west, pgrid.south, pgrid.dlon, pgrid.dlat, nx, ny)
            assert pseed is not None
            if pj // k >= ny // k or pi // k >= nx // k:
                blocks[name] = None
                continue
            c = block_mean_sea(g2, pz[:ny, :nx], level, pseed, k)
            blocks[name] = bool(c.surface[pj // k, pi // k] == Surface.SEA)
        lv["probe_connected_block_mean"] = blocks
        for dname, bbox in DOMAINS.items():
            cut = d.cut(bbox)
            np.savez_compressed(
                out / f"sea_{dname}_{int(level)}.npz",
                sea=cut.sea,
                lake=cut.surface == Surface.LAKE,
                grid=np.array([cut.grid.west, cut.grid.south, cut.grid.dlon, cut.grid.dlat]),
            )
            lv[f"{dname}_counts"] = cut.counts()
        info["levels"][str(int(level))] = lv
    # the sill: highest level at which the probe is cut off on the 15" grid (bisection)
    lo, hi = -1000.0, 0.0  # closed at lo, open at hi (checked)
    if not connected(lo):
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            if connected(mid):
                hi = mid
            else:
                lo = mid
        info["probe_closes_below_m"] = round(hi, 2)
    else:
        info["probe_closes_below_m"] = None
    info["prepare_seconds"] = time.perf_counter() - t0
    return info


def _section(grid: Any, lon_c: np.ndarray) -> tuple[np.ndarray, float]:
    """The y-openings on the computation-row boundary nearest SECTION_LAT within
    SECTION_LON, and that boundary's latitude."""
    ky, _kx = grid.factor
    geo = grid.geometry
    edges = geo.south + np.arange(0, grid.shape[0] + 1, ky) * geo.dlat
    b = int(np.argmin(np.abs(edges - SECTION_LAT)))
    op = grid.openings
    nxf = grid.shape[1]
    minus_row = op.face_minus // nxf
    col = op.face_minus % nxf
    fsel = (op.axis[op.face_open] == 1) & (minus_row == b * ky - 1)
    fsel &= (lon_c[col] > SECTION_LON[0]) & (lon_c[col] < SECTION_LON[1])
    return fsel, float(edges[b])


def run_task(args: tuple[str, float, int, str, str, str]) -> dict[str, Any]:
    dname, level, factor, outs, quick, region = args
    use_region(region)
    out = Path(outs)
    t_start = time.perf_counter()
    data = np.load(out / f"sea_{dname}_{int(level)}.npz")
    modern = np.load(out / f"sea_{dname}_0.npz")["sea"]
    west, south, dlon, dlat = (float(x) for x in data["grid"])
    sea, _g0 = _trim(data["sea"], GridSpec(west, south, dlon, dlat, *data["sea"].shape[::-1]), 16)
    modern = modern[: sea.shape[0], : sea.shape[1]]
    geo = SphericalGeometry(west, south, dlon, dlat)
    lon_c, lat_c = geo.centres(*sea.shape)
    paths = DataPaths.default()
    ref = load_currents(Glorys12Climatology(REFERENCE[0]).extract(paths, "currents", REFERENCE[1]))
    timing: dict[str, float] = {}
    t = time.perf_counter()
    grid = build_water_grid(sea, geo, factor=factor, boundary=Boundary())
    timing["water_grid_s"] = time.perf_counter() - t
    # unresolved bodies do not depend on the month (the reference's land mask is fixed)
    filled_by_month = {}
    t = time.perf_counter()
    filler = None
    for m in MONTHS:
        u, v, valid = sample_reference(ref, m, lon_c, lat_c)
        if filler is None:
            valid0 = valid
            filler = ReferenceFiller(grid, valid, modern)
        assert np.array_equal(valid, valid0), "the reference's valid cells vary by month"
        filled_by_month[m] = filler.fill(u, v)
    timing["fill_12_months_s"] = time.perf_counter() - t
    resolved = filled_by_month[1].resolved_water
    assert all(np.array_equal(f.resolved_water, resolved) for f in filled_by_month.values())
    t = time.perf_counter()
    g2 = build_water_grid(resolved, geo, factor=factor, boundary=Boundary())
    timing["water_grid_resolved_s"] = time.perf_counter() - t
    cell_area = geo.cell_area(sea.shape[0])
    f1 = filled_by_month[1]
    shares = f1.area_shares(cell_area)
    # distance from the coast (km) of each fine water cell; land outside the domain unknown
    dy_km = EARTH_RADIUS * np.radians(dlat) / 1e3
    dx_km = dy_km * np.cos(np.radians(lat_c.mean()))
    dist = ndi.distance_transform_edt(sea, sampling=(dy_km, dx_km))
    fsel, sec_lat = _section(g2, lon_c)
    op = g2.openings
    sec_open = np.unique(op.face_open[fsel])
    sec_width_m = float(op.face_length[fsel].sum())
    cls_flat = f1.cls.ravel()
    filled_faces = (cls_flat[op.face_minus[fsel]] != Q0Class.REFERENCE) | (
        cls_flat[op.face_plus[fsel]] != Q0Class.REFERENCE
    )
    sec_interp_share = (
        float(op.face_length[fsel][filled_faces].sum()) / sec_width_m if sec_width_m else None
    )
    res: dict[str, Any] = {
        "domain": dname,
        "level": level,
        "factor": factor,
        "fine_shape": list(sea.shape),
        "components": g2.n,
        "openings": len(g2.openings),
        "coast_fragments": len(g2.coast),
        "connectivity_preserved": g2.connectivity_preserved(),
        "water_area_km2": float(g2.area.sum() / 1e6),
        "shares": shares,
        "section_lat": sec_lat,
        "section_width_km": sec_width_m / 1e3,
        "section_interp_share": sec_interp_share,
        "ells": {},
    }
    comp = g2.component.ravel()
    wet = comp >= 0
    area_f = np.broadcast_to(cell_area[:, None], sea.shape).ravel()
    bins = np.digitize(dist.ravel()[wet], DIST_BINS_KM[1:-1])
    ells = ELLS_KM if quick != "1" else (200.0,)
    for ell_km in ells:
        t = time.perf_counter()
        operator = CorrectionOperator(g2, ell_km * 1e3)
        t_fact = time.perf_counter() - t
        months: dict[str, Any] = {}
        t = time.perf_counter()
        corr_bins = np.zeros((len(MONTHS), len(DIST_BINS_KM) - 1))
        q0_bins = np.zeros_like(corr_bins)
        for mi, m in enumerate(MONTHS):
            f = filled_by_month[m]
            c = operator.solve(np.nan_to_num(f.u), np.nan_to_num(f.v))
            ch = c.checks()
            before = float((op.width[sec_open] * c.opening_q0n[sec_open]).sum())
            after = float((op.width[sec_open] * c.opening_qn[sec_open]).sum())
            gx, gy = c.component_gradient()
            mag = np.hypot(gx, gy)[comp[wet]]
            q0mag = np.hypot(f.u.ravel()[wet], f.v.ravel()[wet])
            aw = area_f[wet]
            for b in range(len(DIST_BINS_KM) - 1):
                sel = bins == b
                if sel.any():
                    corr_bins[mi, b] = float((mag[sel] * aw[sel]).sum() / aw[sel].sum())
                    q0_bins[mi, b] = float((q0mag[sel] * aw[sel]).sum() / aw[sel].sum())
            months[str(m)] = {
                "section_before_m2s": before,
                "section_after_m2s": after,
                "max_coast_normal_before": ch["max_coast_normal_before"],
                "max_coast_normal_after": ch["max_coast_normal_after"],
                "relative_residual": ch["relative_residual"],
                "max_opening_correction": ch["max_opening_correction"],
            }
            if dname == "small" and factor == 16 and ell_km == 200.0 and m in (1, 8):
                np.savez_compressed(
                    out / f"map_{int(level)}_m{m}.npz",
                    u0=f.u,
                    v0=f.v,
                    gx=gx,
                    gy=gy,
                    comp=g2.component,
                    cls=f.cls,
                    grid=np.array([west, south, dlon, dlat]),
                )
        res["ells"][str(int(ell_km))] = {
            "factorise_s": t_fact,
            "solve_12_months_s": time.perf_counter() - t,
            "months": months,
            "corr_by_dist_mps": corr_bins.mean(axis=0).tolist(),
            "q0_by_dist_mps": q0_bins.mean(axis=0).tolist(),
        }
    res["timing"] = timing
    res["total_s"] = time.perf_counter() - t_start
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return res


def vertical_structure(paths: DataPaths) -> dict[str, Any]:
    """Mean northward velocity (into the Red Sea) of the GLORYS cells on the strait
    section (12.7-12.9 N, 43.05-43.55 E) per month and level of the 0-30 m subset."""
    src = Glorys12Climatology("bab-el-mandeb")
    (path,) = src.require(paths)
    src.check_file(path)
    base, info = read_currents(path)
    out: dict[str, Any] = {"levels_m": [round(z, 2) for z in info["depth_levels"]], "v": {}}
    for z in info["depth_levels"]:
        cur, _i = read_currents(path, depth=z)
        sel_y = (cur.lat > 12.7) & (cur.lat < 12.9)
        sel_x = (cur.lon > 43.05) & (cur.lon < 43.55)
        vals = []
        for m in MONTHS:
            v = cur.v[cur.index(m)][np.ix_(sel_y, sel_x)]
            vals.append(float(np.nanmean(v)) if np.isfinite(v).any() else None)
        out["v"][f"{z:.2f}"] = vals
    out["cells"] = int(
        np.isfinite(
            base.v[0][
                np.ix_(
                    (base.lat > 12.7) & (base.lat < 12.9), (base.lon > 43.05) & (base.lon < 43.55)
                )
            ]
        ).sum()
    )
    return out


def figures(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for level in LEVELS:
        fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
        for row, m in enumerate((1, 8)):
            p = out / f"map_{int(level)}_m{m}.npz"
            if not p.is_file():
                continue
            d = np.load(p)
            west, south, dlon, dlat = d["grid"]
            comp = d["comp"]
            ny, nx = comp.shape
            k = 16
            lon = west + (np.arange(nx) + 0.5) * dlon
            lat = south + (np.arange(ny) + 0.5) * dlat
            cls = d["cls"]
            for col, title in enumerate(("before (Q0)", "after (Q0 + grad phi)")):
                ax = axes[row, col]
                ax.imshow(
                    np.where(comp >= 0, cls, np.nan),
                    origin="lower",
                    extent=(lon[0], lon[-1], lat[0], lat[-1]),
                    cmap="Pastel1",
                    vmin=0,
                    vmax=8,
                    interpolation="nearest",
                )
                u = np.nan_to_num(d["u0"]).copy()
                v = np.nan_to_num(d["v0"]).copy()
                if col == 1:
                    cc = np.maximum(comp, 0)
                    u = u + np.where(comp >= 0, d["gx"][cc], 0.0)
                    v = v + np.where(comp >= 0, d["gy"][cc], 0.0)
                s = slice(k // 2, None, k)
                wet = comp[s, s] >= 0
                xx, yy = np.meshgrid(lon[s], lat[s])
                ax.quiver(xx[wet], yy[wet], u[s, s][wet], v[s, s][wet], scale=8, width=0.003)
                ax.set_title(f"sea level {int(level)} m, month {m}: {title}")
                ax.set_aspect(1 / np.cos(np.radians(float(lat.mean()))))
        fig.text(
            0.01,
            0.001,
            "Contains modified Copernicus Marine Service information "
            "(GLORYS12V1 climatology, doi:10.48670/moi-00021); terrain ETOPO 2022. "
            "Topographic experiment, not an era estimate.",
            fontsize=7,
        )
        fig.savefig(out / f"flow_{int(level)}.png", dpi=110)
        plt.close(fig)


def tables(results: dict[str, Any]) -> str:
    lines = [f"# Ocean steps 3-4: {REGION}", ""]
    prep = results["prepare"]
    lines += [f"## probe {PROBE} connected to the seed (box {PROBE_BOX})", ""]
    lines += ['| level (m) | 15" | ' + " | ".join(BLOCK_FACTORS.values()) + " |"]
    lines += ["|---" * (2 + len(BLOCK_FACTORS)) + "|"]
    for lv, d in prep["levels"].items():
        bm = d["probe_connected_block_mean"]
        lines += [
            f"| {lv} | {d['probe_connected_15s']} | "
            + " | ".join(str(bm[n]) for n in BLOCK_FACTORS.values())
            + " |"
        ]
    lines += ["", f"closes below: {prep['probe_closes_below_m']} m", ""]
    lines += ["## Section flux (m^2/s, + northward), Jan / Aug, before -> after", ""]
    lines += [
        "| domain | factor | level | ell km | Jan before | Jan after | Aug before | "
        "Aug after | interp share (section) | width km |"
    ]
    lines += ["|---" * 10 + "|"]
    for r in results["tasks"]:
        for ell, e in r["ells"].items():
            j, a = e["months"]["1"], e["months"]["8"]
            share = r["section_interp_share"]
            lines += [
                f"| {r['domain']} | {r['factor']} | {int(r['level'])} | {ell} | "
                f"{j['section_before_m2s']:.0f} | {j['section_after_m2s']:.0f} | "
                f"{a['section_before_m2s']:.0f} | {a['section_after_m2s']:.0f} | "
                f"{'-' if share is None else f'{share:.2f}'} | {r['section_width_km']:.1f} |"
            ]
    lines += ["", "## Timing and memory", ""]
    lines += [
        "| domain | factor | level | fine cells | unknowns | grid s | fill s | "
        "factorise s (per ell) | 12 solves s (per ell) | peak RSS MB |"
    ]
    lines += ["|---" * 10 + "|"]
    for r in results["tasks"]:
        fs = "/".join(f"{e['factorise_s']:.2f}" for e in r["ells"].values())
        ss = "/".join(f"{e['solve_12_months_s']:.2f}" for e in r["ells"].values())
        lines += [
            f"| {r['domain']} | {r['factor']} | {int(r['level'])} | "
            f"{r['fine_shape'][0] * r['fine_shape'][1]} | {r['components']} | "
            f"{r['timing']['water_grid_s'] + r['timing']['water_grid_resolved_s']:.1f} | "
            f"{r['timing']['fill_12_months_s']:.1f} | {fs} | {ss} | {r['peak_rss_mb']:.0f} |"
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="bab-el-mandeb", choices=sorted(REGIONS))
    ap.add_argument("--out", default="data/cache/runs/ocean3-bab-el-mandeb")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="one ell, for a smoke test")
    a = ap.parse_args()
    use_region(a.region)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = DataPaths.default()
    results: dict[str, Any] = {"region": REGION, "prepare": prepare(paths, out)}
    print(json.dumps(results["prepare"], indent=1), flush=True)
    tasks = [
        (dname, level, factor, str(out), "1" if a.quick else "0", REGION)
        for dname in DOMAINS
        for level in LEVELS
        for factor in FACTORS[dname]
    ]
    ctx = mp.get_context("spawn")
    results["tasks"] = []
    parallel = [t for t in tasks if t[0] not in SERIAL]
    serial = [t for t in tasks if t[0] in SERIAL]
    for batch, workers in ((parallel, a.workers), (serial, 1)):
        with ProcessPoolExecutor(workers, mp_context=ctx, max_tasks_per_child=1) as ex:
            for r in ex.map(run_task, batch):
                print(
                    r["domain"],
                    r["level"],
                    r["factor"],
                    f"{r['total_s']:.1f}s",
                    f"{r['peak_rss_mb']:.0f}MB",
                    flush=True,
                )
                results["tasks"].append(r)
    if VERTICAL:
        results["vertical"] = vertical_structure(paths)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "tables.md").write_text(tables(results))
    figures(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
