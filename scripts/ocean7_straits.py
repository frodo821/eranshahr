"""Global diagnostics (the global stage, task 4): which straits open or close over sea
levels 0 .. -120 m on ETOPO 2022 15", and crossing times through the global corrected
fields for a small set of crossings declared here before running.

    uv run python scripts/ocean7_straits.py openness [--out data/cache/runs/ocean7-straits]
    uv run python scripts/ocean7_straits.py crossings --factor 60 [--workers 3]

**Openness** (no fitting): a strait joins its two probe points (one in each basin) if
they are 4-connected through cells below the sea level inside the strait's box. The
closing level ``T`` (the sill: the highest elevation on the best path) is found by
bisection to 0.01 m; the strait is open at level ``L`` iff ``L > T``. Probes and boxes
are fixed below; a probe that is itself above the level counts as closed (its basin has
dried there).

**Crossings**: a straight great-circle line (or waypoints) between two coasts. At each
level the crossed water is the run of water cells along the line that contains its
middle point; the end points are the centres of the run's end cells (as the earlier
Bab el-Mandeb and Lombok crossings), so the distance shrinks with the sea. Voyages with
:func:`~eranshahr.ocean.voyage.voyage` (cell traversal, exact headway checks) through
:func:`~eranshahr.ocean.globalfield.window_flow` of the cached global solution: still
water, the uncorrected reference and the corrected flow for ell = 50, 200, 500 km
(provisional), 12 months, boat speeds 0.5, 1.0, 1.5 m/s (provisional), both directions.

**Undetermined (未判定), rules fixed before the full run**: the speeds at a crossing and
level are undetermined when (a) the strait's sill lies less than 30 m below the level
(``level - closing level < 30 m``, from :func:`openness`; the modern exchange layers at
Bab el-Mandeb lie in the top ~30 m and the reference is one layer at 15.81 m), or (b)
more than half of the crossing's water cells use filled (not kept) reference values, or
(c) a voyage reports ``undetermined`` (water without a reference). At lowered levels
every speed assumes the modern surface-flow pattern. (A first form of (a), the
shallowest water anywhere on the crossing, was dropped after a test on two months at
0 m: a crossing from coast to coast always ends in shallow water, so it flagged every
crossing; the share of the crossing shallower than 30 m is reported instead.)
Outputs in ``--out`` (``data/cache``, not committed).
"""

from __future__ import annotations

import argparse
import itertools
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
import scipy.ndimage as ndi  # noqa: E402

import ocean6_global as o6  # noqa: E402
import ocean7_global as o7  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.sources.glorys import GLORYS_SUBSETS, read_currents  # noqa: E402
from eranshahr.ocean.globalfield import (  # noqa: E402
    DirectSolver,
    global_cache_dir,
    load_product,
    pcg_spec,
    window_flow,
)
from eranshahr.ocean.tiles import ReferenceSampler, TiledReference  # noqa: E402
from eranshahr.ocean.voyage import CellState, leg_cells, voyage  # noqa: E402

FINE = 240  # fine cells per degree
LEVELS = (0.0, -50.0, -100.0, -120.0)
ELLS_KM = (50.0, 200.0, 500.0)
SPEEDS = (0.5, 1.0, 1.5)
MONTHS = tuple(range(1, 13))
MIN_DEPTH = 30.0
SYMBOL = {"cross_current": "横", "adverse": "×", "land": "陸", "undetermined": "未"}
FILLED_SHARE = 0.5

# name: box (W, S, E, N) and two basin boxes; each probe is the deepest cell of its basin
# box (so the closing level is the sill between the basins, not a probe's depth)
STRAITS: dict[str, tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]] = {
    "Bab el-Mandeb": ((41.0, 11.5, 45.5, 16.0), (41.5, 15.0, 42.5, 16.0), (44.0, 11.5, 45.5, 12.3)),
    "Hormuz": ((54.5, 24.5, 58.5, 27.5), (54.5, 25.5, 55.5, 26.8), (57.5, 24.5, 58.5, 25.5)),
    "Palk (Adam's Bridge)": (
        (78.5, 8.0, 80.5, 10.5),
        (78.5, 8.0, 79.5, 8.6),
        (79.2, 9.6, 79.9, 10.2),
    ),
    "Sunda": ((104.5, -7.5, 107.0, -5.0), (104.6, -7.5, 105.5, -6.8), (106.2, -5.5, 107.0, -5.0)),
    "Karimata": ((104.5, -5.5, 111.5, 2.5), (107.5, -5.0, 110.0, -4.5), (106.0, 1.0, 108.0, 2.0)),
    "Lombok": ((115.2, -9.3, 116.4, -7.9), (115.5, -9.3, 116.2, -9.0), (115.5, -8.1, 116.2, -7.9)),
    "Torres": (
        (140.5, -11.8, 145.0, -8.5),
        (140.5, -11.0, 141.3, -9.5),
        (144.0, -11.0, 145.0, -9.0),
    ),
    "Bass": (
        (143.0, -42.0, 150.0, -37.0),
        (143.0, -40.5, 144.0, -39.0),
        (149.0, -40.0, 150.0, -38.5),
    ),
    "Korea (Tsushima)": (
        (127.5, 32.5, 131.5, 36.5),
        (127.5, 32.5, 128.5, 33.2),
        (130.5, 35.8, 131.5, 36.5),
    ),
    "Tsugaru": ((139.0, 40.8, 142.0, 42.0), (139.0, 41.0, 139.6, 41.8), (141.5, 41.0, 142.0, 41.8)),
    "Bering": (
        (-173.0, 62.5, -165.0, 68.5),
        (-173.0, 62.5, -170.0, 63.5),
        (-170.0, 67.5, -167.0, 68.5),
    ),
    "Gibraltar": ((-7.0, 35.5, -4.5, 36.5), (-7.0, 35.5, -6.5, 36.0), (-5.0, 35.8, -4.5, 36.3)),
    "Dardanelles": ((25.5, 39.5, 28.0, 41.0), (25.5, 39.5, 26.0, 40.0), (27.4, 40.7, 27.9, 40.9)),
    "Bosporus": ((28.5, 40.6, 29.6, 41.5), (28.5, 40.7, 29.0, 40.9), (29.2, 41.3, 29.6, 41.5)),
}
"""Basins (A / B): Red Sea / Gulf of Aden; Persian Gulf / Gulf of Oman; Gulf of Mannar /
Palk Bay; Indian Ocean / Java Sea; Java Sea / South China Sea; Indian Ocean / Bali Sea;
Arafura Sea / Coral Sea; west / east of the Bass shelf; East China Sea / Sea of Japan;
Sea of Japan / Pacific; Bering Sea / Chukchi Sea; Atlantic / Mediterranean; Aegean /
Marmara; Marmara / Black Sea."""

# crossings: waypoints (lon, lat); the water run around the middle of the first leg is
# used for two-point crossings; ``STRAIT_OF`` names the strait whose sill rule (a) uses
CROSSINGS: dict[str, list[tuple[float, float]]] = {
    "Bab el-Mandeb (12.8 N)": [(42.90, 12.80), (43.70, 12.80)],
    "Lombok (8.5 S)": [(115.30, -8.50), (116.40, -8.50)],
    "Gibraltar": [(-5.58, 36.04), (-5.46, 35.86)],
    "Sunda": [(106.02, -5.95), (105.72, -5.84)],
    "Korea west channel": [(129.05, 35.12), (129.42, 34.60)],
    "Tsugaru": [(140.38, 41.22), (140.17, 41.44)],
    "Bass": [(146.40, -39.08), (146.66, -41.18)],
    "Bering": [(-171.50, 65.60), (-167.50, 65.60)],  # south of the Diomedes
    "Palk (Adam's Bridge)": [(79.40, 9.18), (79.75, 9.08)],
}


STRAIT_OF = {
    "Bab el-Mandeb (12.8 N)": "Bab el-Mandeb",
    "Lombok (8.5 S)": "Lombok",
    "Gibraltar": "Gibraltar",
    "Sunda": "Sunda",
    "Korea west channel": "Korea (Tsushima)",
    "Tsugaru": "Tsugaru",
    "Bass": "Bass",
    "Bering": "Bering",
    "Palk (Adam's Bridge)": "Palk (Adam's Bridge)",
}


class Elevation:
    """Fine ETOPO windows (rows northward) read from the 15" tiles (cached)."""

    def __init__(self) -> None:
        self.cache: dict[tuple[int, int], np.ndarray] = {}

    def tile(self, tr: int, tc: int) -> np.ndarray:
        if (tr, tc) not in self.cache:
            self.cache[(tr, tc)] = o6._elevation(tr, tc)
        return self.cache[(tr, tc)]

    def __call__(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        out = np.full((r1 - r0, c1 - c0), np.nan, dtype=np.float32)
        nt = o6.NT
        for tr in range(r0 // nt, (r1 - 1) // nt + 1):
            for tc in range(c0 // nt, (c1 - 1) // nt + 1):
                a0, a1 = max(r0, tr * nt), min(r1, (tr + 1) * nt)
                b0, b1 = max(c0, tc * nt), min(c1, (tc + 1) * nt)
                out[a0 - r0 : a1 - r0, b0 - c0 : b1 - c0] = self.tile(tr, tc)[
                    a0 - tr * nt : a1 - tr * nt, b0 - tc * nt : b1 - tc * nt
                ]
        return out


def _rc(lon: float, lat: float) -> tuple[int, int]:
    return int(np.floor((lat + 90.0) * FINE)), int(np.floor((lon + 180.0) * FINE))


def _box(box: tuple[float, ...]) -> tuple[int, int, int, int]:
    w, s, e, n = box
    return (
        round((s + 90) * FINE),
        round((n + 90) * FINE),
        round((w + 180) * FINE),
        round((e + 180) * FINE),
    )


def _deepest(z: np.ndarray, r0: int, c0: int, basin: tuple[float, ...]) -> tuple[int, int]:
    b0, b1, a0, a1 = _box(basin)
    sub = z[b0 - r0 : b1 - r0, a0 - c0 : a1 - c0]
    k = int(np.nanargmin(sub))
    r, c = divmod(k, sub.shape[1])
    return b0 - r0 + r, a0 - c0 + c


def openness(elev: Elevation) -> list[dict[str, Any]]:
    out = []
    for name, (box, basin_a, basin_b) in STRAITS.items():
        r0, r1, c0, c1 = _box(box)
        z = elev(r0, r1, c0, c1)
        pa, pb = _deepest(z, r0, c0, basin_a), _deepest(z, r0, c0, basin_b)

        def joined(
            level: float, z: np.ndarray = z, a: tuple[int, int] = pa, b: tuple[int, int] = pb
        ) -> bool:
            lab, _n = ndi.label(np.isfinite(z) & (z < level))
            return bool(lab[a] > 0 and lab[a] == lab[b])

        lo, hi = -2000.0, 100.0  # joined at hi, not at lo (checked)
        if not joined(hi) or joined(lo):
            t = float("nan")
        else:
            while hi - lo > 0.01:
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if joined(mid) else (mid, hi)
            t = hi  # open for levels above the sill (to 0.01 m)

        def lonlat(rc: tuple[int, int], r0: int = r0, c0: int = c0) -> tuple[float, float]:
            return (-180 + (c0 + rc[1] + 0.5) / FINE, -90 + (r0 + rc[0] + 0.5) / FINE)

        rec = {
            "strait": name, "box": box, "probe_a": lonlat(pa), "probe_b": lonlat(pb),
            "probe_a_elev": float(z[pa]), "probe_b_elev": float(z[pb]),
            "closing_level_m": t,
            "open": {str(int(lv)): bool(joined(lv)) for lv in LEVELS},
        }  # fmt: skip
        out.append(rec)
        print(json.dumps(rec), flush=True)
    return out


# ---------------------------------------------------------------------- crossings


def _gc_points(p0: tuple[float, float], p1: tuple[float, float], n: int) -> np.ndarray:
    def unit(lon: float, lat: float) -> np.ndarray:
        lam, phi = np.radians(lon), np.radians(lat)
        return np.array([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])

    a, b = unit(*p0), unit(*p1)
    om = np.arccos(np.clip(a @ b, -1, 1))
    f = np.linspace(0, 1, n)[:, None]
    v = (np.sin((1 - f) * om) * a + np.sin(f * om) * b) / np.sin(om)
    return np.stack([np.degrees(np.arctan2(v[:, 1], v[:, 0])), np.degrees(np.arcsin(v[:, 2]))], 1)


def _route(name: str, sea_at: Any) -> list[tuple[float, float]] | None:
    """The crossing's waypoints at a level: two-point crossings are cut to the water run
    around their middle (end cells' centres); ``None`` if the middle is land."""
    wps = CROSSINGS[name]
    if len(wps) > 2:
        return wps
    pts = _gc_points(wps[0], wps[1], 20001)
    wet = np.array([sea_at(lon, lat) for lon, lat in pts])
    mid = pts.shape[0] // 2
    if not wet[mid]:
        return None
    a = mid
    while a > 0 and wet[a - 1]:
        a -= 1
    b = mid
    while b < wet.size - 1 and wet[b + 1]:
        b += 1

    def centre(lon: float, lat: float) -> tuple[float, float]:
        r, c = _rc(lon, lat)
        return (-180 + (c + 0.5) / FINE, -90 + (r + 0.5) / FINE)

    return [centre(*pts[a]), centre(*pts[b])]


_G: dict[str, Any] = {}


def _init(factor: int, solver: str) -> None:
    paths = DataPaths.default()
    ref, _ = read_currents(paths.raw_dir("glorys12", GLORYS_SUBSETS["global"].filename))
    _G.update(
        ref=ref, factor=factor, cache=global_cache_dir(paths), inputs=o7.inputs(ref.depth),
        sampler=ReferenceSampler.of(ref, 1, wrap_lon=True),
        solver=DirectSolver.spec if solver == "direct" else pcg_spec(),
    )  # fmt: skip


def crossing_task(args: tuple[str, float]) -> dict[str, Any]:
    name, level = args
    t0 = time.perf_counter()
    factor = _G["factor"]
    ref, cache, inputs, sampler = _G["ref"], _G["cache"], _G["inputs"], _G["sampler"]
    sea_m = o6._Masks(o7.WORK, level)
    mod_m = o6._Masks(o7.WORK, 0.0)

    def sea_at(lon: float, lat: float) -> bool:
        r, c = _rc(lon, lat)
        return bool(sea_m(r, r + 1, c, c + 1)[0, 0])

    route = _route(name, sea_at)
    rec: dict[str, Any] = {"crossing": name, "level": level, "factor": factor, "route": route}
    if route is None:
        rec["status"] = "closed (land at the middle of the crossing)"
        return rec
    lons = [p[0] for p in route]
    lats = [p[1] for p in route]
    nyc, nxc = o7.SHAPE[0] // factor, o7.SHAPE[1] // factor
    deg = factor / FINE
    r0 = int(np.floor((min(lats) + 90) / deg)) - 1
    r1 = int(np.floor((max(lats) + 90) / deg)) + 2
    c0 = int(np.floor((min(lons) + 180) / deg)) - 1
    c1 = int(np.floor((max(lons) + 180) / deg)) + 2
    block = (max(r0, 0), min(r1, nyc), max(c0, 1), min(c1, nxc - 1))
    sysg = load_product(cache, "system", inputs, level=level, factor=factor)
    from eranshahr.ocean.tiles import CoarseSystem

    system = CoarseSystem(
        n=int(sysg["comp_cell"].size), comp_cell=sysg["comp_cell"], area=sysg["area"],
        op_i=sysg["op_i"], op_j=sysg["op_j"], op_axis=sysg["op_axis"].astype(np.int64),
        op_width=sysg["op_width"], op_dist=sysg["op_dist"],
    )  # fmt: skip
    resolved = sysg["resolved"]
    cvals = _G["cvals"][(level, factor)]
    elev = Elevation()
    fb = (block[0] * factor, block[1] * factor, block[2] * factor, block[3] * factor)
    z = elev(*fb)
    flows: dict[str, Any] = {}
    results: dict[str, Any] = {}
    for m in MONTHS:
        k = ref.index(m)
        us, vs = ref.u[k].ravel(), ref.v[k].ravel()
        base = dict(
            read_sea=sea_m, read_modern=mod_m, shape=o7.SHAPE, geometry=o7.GEO, factor=factor,
            block=block, system=system, resolved=resolved, cval=cvals[m], sampler=sampler,
            u_src=us, v_src=vs,
        )  # fmt: skip
        flows = {"reference": window_flow(**base)}
        for e in ELLS_KM:
            phi = load_product(
                cache, "solution", inputs, level=level, factor=factor, month=m, ell=e * 1e3,
                solver=_G["solver"],
            )["phi"]  # fmt: skip
            flows[f"ell{int(e)}"] = window_flow(**base, phi=np.nan_to_num(phi), ell=e * 1e3)
        if m == 1:
            # depth and filled share on the crossing's counted cells
            wf = flows["reference"]
            cells = np.concatenate(
                [
                    leg_cells(wf.flow.geometry, wf.flow.state, p, q).all_cells()
                    for p, q in itertools.pairwise(route)
                ]
            )
            ins = cells[:, 0] >= 0
            cr, cc = cells[ins, 0], cells[ins, 1]
            depth = level - z[cr, cc]
            st = wf.flow.state[cr, cc]
            # filled: resolved water whose fine reference is not the kept source value
            lon_c = o7.GEO.west + (fb[2] + cc + 0.5) / FINE
            lat_c = o7.GEO.south + (fb[0] + cr + 0.5) / FINE
            ix, _ = sampler.columns(lon_c)
            iy, _ = sampler.rows(lat_c)
            modern = mod_m(fb[0], fb[1], fb[2], fb[3])[cr, cc]
            kept = (st == CellState.WATER) & modern & sampler.valid[iy, ix]
            water = st != CellState.LAND
            rec["min_depth_m"] = (
                float(np.nanmin(np.where(water, depth, np.nan))) if water.any() else None
            )
            rec["filled_share"] = float(1 - kept[water].mean()) if water.any() else None
            rec["shallow_share"] = float((depth[water] < MIN_DEPTH).mean()) if water.any() else None
            rec["cells"] = int(cells.shape[0])
            rec["land_cells"] = int((st == CellState.LAND).sum())
        for direction, pts in (("fwd", route), ("back", route[::-1])):
            for sp in SPEEDS:
                key = f"{direction}|{sp}"
                still = voyage(flows["reference"].flow, pts, sp, still_water=True)
                results.setdefault(key, {}).setdefault("still", {})[m] = (
                    str(still.status),
                    still.time_s / 3600 if still.status == "ok" else None,
                )
                for fname, wf in flows.items():
                    vo = voyage(wf.flow, pts, sp)
                    results[key].setdefault(fname, {})[m] = (
                        str(vo.status),
                        vo.time_s / 3600 if vo.status == "ok" else None,
                    )
                rec.setdefault("distance_km", still.distance_m / 1e3)
    rec["results"] = results
    und = []
    sill = _G["sills"][STRAIT_OF[name]]
    rec["sill_depth_m"] = level - sill
    if level - sill < MIN_DEPTH:
        und.append(f"sill {level - sill:.1f} m below the level < {MIN_DEPTH:.0f} m")
    if rec.get("filled_share") is not None and rec["filled_share"] > FILLED_SHARE:
        und.append(f"filled reference on {100 * rec['filled_share']:.0f} % of the cells")
    if any(
        s == "undetermined" for r in results.values() for f in r.values() for s, _t in f.values()
    ):
        und.append("water without a reference value on the crossing")
    rec["undetermined_reasons"] = und
    rec["speeds_undetermined"] = bool(und)
    rec["seconds"] = time.perf_counter() - t0
    print(name, level, f"{rec['seconds']:.0f}s", und, flush=True)
    return rec


def _cvals(factor: int) -> dict[tuple[float, int], dict[int, np.ndarray]]:
    paths = DataPaths.default()
    ref, _ = read_currents(paths.raw_dir("glorys12", GLORYS_SUBSETS["global"].filename))
    out: dict[tuple[float, int], dict[int, np.ndarray]] = {}
    for level in LEVELS:
        system, terms, _s = o7.assemble_streaming(o7.WORK, factor, level)
        tr = TiledReference(system, terms)
        out[(level, factor)] = {
            m: tr.fill(ref.u[ref.index(m)].ravel(), ref.v[ref.index(m)].ravel()) for m in MONTHS
        }
        del system, terms, tr
    return out


def fmt(rec: dict[str, Any]) -> list[str]:
    lines = []
    if "results" not in rec:
        return [f"| {rec['crossing']} | {int(rec['level'])} | {rec['status']} |"]
    flag = " 未判定" if rec["speeds_undetermined"] else ""
    for key, flows in rec["results"].items():
        d, sp = key.split("|")
        if sp != "1.0":
            continue
        for fname in ("still", "reference", "ell50", "ell200", "ell500"):
            cells = []
            for m in MONTHS:
                s, t = flows[fname][m]
                cells.append(f"{t:.1f}" if s == "ok" else SYMBOL[s])
            if fname == "still":
                cells = cells[:1] + [""] * 11
            lines.append(
                f"| {rec['crossing']} {int(rec['level'])} m {d}{flag} | {fname} | "
                + " | ".join(cells)
                + " |"
            )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("openness", "crossings"))
    ap.add_argument("--out", default="data/cache/runs/ocean7-straits")
    ap.add_argument("--factor", type=int, default=60)
    ap.add_argument("--solver", choices=("direct", "pcg"), default="direct")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "openness":
        recs = openness(Elevation())
        (out / "openness.json").write_text(json.dumps(recs, indent=1))
        return
    t0 = time.perf_counter()
    _init(a.factor, a.solver)
    op = json.loads((out / "openness.json").read_text())
    _G["sills"] = {r["strait"]: r["closing_level_m"] for r in op}
    _G["cvals"] = _cvals(a.factor)
    print(f"setup {time.perf_counter() - t0:.0f}s", flush=True)
    tasks = [(n, lv) for n in CROSSINGS for lv in LEVELS]
    recs = [crossing_task(t) for t in tasks]
    tag = f"f{a.factor}_{a.solver}"
    (out / f"crossings_{tag}.json").write_text(json.dumps(recs, indent=1, default=str))
    lines = ["| crossing | flow | " + " | ".join(str(m) for m in MONTHS) + " |",
             "|---|---|" + "---|" * 12]  # fmt: skip
    for r in recs:
        lines += fmt(r)
    (out / f"crossings_{tag}.md").write_text("\n".join(lines) + "\n")
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
