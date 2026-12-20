"""The model's Kuroshio structure against literature sections (``docs/p7-seafaring.md``
§13, pre-registered). Analysis only: reads the 0 m era field the drift tracker uses (ell
200 km, 15' cell values, bilinear) and the 0 m 60" water mask; changes nothing.

    uv run python scripts/p7_kuroshio.py --out runs/p7-kuroshio

Writes ``data/cache/<out>/diagnosis.json``.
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

import p7_sea  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402

STEP_M = 1000.0
SPEED = 0.5
R_M = 6_371_000.0
# zonal sections from Taiwan's coast: name -> (lat, east end lon)
ZONAL = {
    "KTV1": (23.75, 124.0),
    "KTV2": (22.75, 124.0),
    "KTV3": (22.0, 124.0),
    "PCM1": (24.45, 123.7),
}
PN = ((124.5, 30.5), (128.2, 27.5))
# literature values (§13.1) and tolerances (§13.3)
LIT_SPEED = {"KTV1": 1.0, "KTV2": 1.2, "KTV3": 1.2, "PCM1": 1.0, "PN": 0.6}
SPEED_FACTOR = (0.7, 1.4)
POSITION_KM = (12.0, 103.0)
PN_DEPTH_M = (200.0, 1200.0)
NEAR_COAST_M = 10_000.0


def _gc(lon0: float, lat0: float, lon1: float, lat1: float) -> tuple[np.ndarray, ...]:
    """Points every STEP_M along the great circle 0 -> 1 and their distance from 0 (m)."""
    a = p7_sea.unit_vectors(np.array([lon0]), np.array([lat0]))[0]
    b = p7_sea.unit_vectors(np.array([lon1]), np.array([lat1]))[0]
    om = float(np.arccos(np.clip(a @ b, -1, 1)))
    n = int(om * R_M / STEP_M) + 1
    f = np.linspace(0.0, 1.0, n)
    pts = (np.sin((1 - f) * om)[:, None] * a + np.sin(f * om)[:, None] * b) / np.sin(om)
    lon = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    lat = np.degrees(np.arcsin(pts[:, 2]))
    return lon, lat, f * om * R_M


def zonal_section(mask: Any, lat: float, east: float) -> tuple[np.ndarray, ...]:
    """Water points of the parallel ``lat`` from Taiwan's east coast to ``east``; distance
    (m) from the coast (the first water point after Taiwan's land run)."""
    lon, la, dist = _gc(120.0, lat, east, lat)
    water = mask(lon, la)
    # Taiwan is the first land run from 120°E (water in the strait); islands east of it
    # (Lanyu at 22°N, Green Island) are not the coast
    first_land = int(np.argmax(~water))
    after = np.flatnonzero(water & (np.arange(len(lon)) > first_land))
    start = int(after[0])
    keep = water & (np.arange(len(lon)) >= start)
    return lon[keep], la[keep], dist[keep] - dist[start]


def section_stats(field: Any, lon: np.ndarray, lat: np.ndarray, dist: np.ndarray) -> dict[str, Any]:
    u, v = field(lon, lat, 0.0)
    spd = np.hypot(u, v)
    k = int(np.argmax(spd))
    fast = np.flatnonzero(spd > SPEED)
    out: dict[str, Any] = {
        "core_speed": float(spd[k]),
        "core_km": float(dist[k] / 1000),
        "core_lon": float(lon[k]),
        "core_lat": float(lat[k]),
        "band_width_km": float((dist[fast[-1]] - dist[fast[0]]) / 1000) if len(fast) else 0.0,
        "band_inner_km": float(dist[fast[0]] / 1000) if len(fast) else None,
        "band_outer_km": float(dist[fast[-1]] / 1000) if len(fast) else None,
    }
    return out


def depth_at(lon: float, lat: float) -> float:
    """ETOPO 60" bed (m, negative below sea level) at a point."""
    import rasterio
    from rasterio.windows import Window

    from eranshahr.data.sources.etopo import ETOPO_60S_FILE

    path = DataPaths.default().raw_dir("etopo", ETOPO_60S_FILE)
    with rasterio.open(path) as ds:
        r, c = ds.index(lon, lat)
        win = Window(c, r, 1, 1)
        return float(ds.read(1, window=win)[0, 0])


def near_coast(mask: Any, box: tuple[float, float, float, float]) -> tuple[np.ndarray, ...]:
    """Water 60" cells in ``box`` within NEAR_COAST_M of land (land cells from a box 0.2°
    larger) and the unit vector (east, north) towards the nearest land cell."""
    from eranshahr.ocean.drift import bearing

    w, s, e, n = box
    big = (w - 0.2, s - 0.2, e + 0.2, n + 0.2)
    ll, la = p7_sea._box_cells(mask, big)
    tree = p7_sea._tree(ll, la)
    d = mask.d
    c0, c1 = int((w - mask.west) / d), int((e - mask.west) / d)
    r0, r1 = int((s - mask.south) / d), int((n - mask.south) / d)
    rr, cc = np.nonzero(mask.water[r0:r1, c0:c1])
    wl = mask.west + (c0 + cc + 0.5) * d
    wa = mask.south + (r0 + rr + 0.5) * d
    dd, idx = tree.query(p7_sea.unit_vectors(wl, wa))
    keep = dd * R_M <= NEAR_COAST_M
    wl, wa, idx, dd = wl[keep], wa[keep], idx[keep], dd[keep]
    he, hn = bearing(wl, wa, ll[idx], la[idx])
    return wl, wa, he, hn, dd * R_M


def coast_stats(field: Any, cells: tuple[np.ndarray, ...]) -> dict[str, Any]:
    wl, wa, he, hn, dm = cells
    u, v = field(wl, wa, 0.0)
    on = u * he + v * hn
    spd = np.hypot(u, v)
    along = np.sqrt(np.maximum(spd**2 - on**2, 0.0))
    near3 = dm <= 3000.0
    return {
        "cells": len(wl),
        "onshore_median": float(np.median(on)),
        "onshore_mean": float(np.mean(on)),
        "share_onshore_gt_0.05": float(np.mean(on > 0.05)),
        "share_offshore_lt_-0.05": float(np.mean(on < -0.05)),
        "mean_abs_onshore_over_mean_along": float(np.mean(np.abs(on)) / max(np.mean(along), 1e-12)),
        "within_3km_onshore_median": float(np.median(on[near3])) if near3.any() else None,
        "within_3km_share_gt_0.05": float(np.mean(on[near3] > 0.05)) if near3.any() else None,
    }


def main() -> None:
    from eranshahr.ocean.drift import GridField
    from eranshahr.space.sphere import R_Q

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/p7-kuroshio")
    args = ap.parse_args()
    paths = DataPaths.default()
    t0 = time.perf_counter()
    mask = p7_sea.load_mask(paths, 0)
    current, era, fields = p7_sea.era_currents(paths, 0.0)
    months = {}
    us, vs = [], []
    for m in range(1, 13):
        f = current(m)
        months[m] = GridField(f.u.copy(), f.v.copy(), f.west, f.south, f.d, f.periodic)
        us.append(f.u)
        vs.append(f.v)
    with np.errstate(invalid="ignore"):
        annual = GridField(
            np.nanmean(np.stack(us), axis=0), np.nanmean(np.stack(vs), axis=0),
            -180.0, -90.0, 0.25, True,
        )  # fmt: skip
    sections: dict[str, tuple[np.ndarray, ...]] = {
        name: zonal_section(mask, lat, east) for name, (lat, east) in ZONAL.items()
    }
    lon, lat, dist = _gc(*PN[0], *PN[1])
    w = mask(lon, lat)
    sections["PN"] = (lon[w], lat[w], dist[w])
    out: dict[str, Any] = {"era_level": era, "fields": fields, "sections": {}, "judged": {}}
    for name, (lo, la, di) in sections.items():
        ann = section_stats(annual, lo, la, di)
        mon = {m: section_stats(months[m], lo, la, di) for m in months}
        if name == "PN":
            ann["core_bed_m"] = depth_at(ann["core_lon"], ann["core_lat"])
            for m in mon:
                mon[m]["core_bed_m"] = depth_at(mon[m]["core_lon"], mon[m]["core_lat"])
        out["sections"][name] = {
            "points": len(lo),
            "start": [float(lo[0]), float(la[0])],
            "end": [float(lo[-1]), float(la[-1])],
            "annual": ann,
            "monthly": mon,
            "monthly_range": {
                q: [
                    min(x[q] for x in mon.values() if x[q] is not None),
                    max(x[q] for x in mon.values() if x[q] is not None),
                ]
                for q in ("core_speed", "core_km", "band_width_km")
            },
        }
    # judgement (§13.3), the annual field
    j: dict[str, Any] = {}
    for key, names in (
        ("J1", ["KTV1"]),
        ("J2", ["KTV2", "KTV3"]),
        ("J3", ["PCM1"]),
        ("J4", ["PN"]),
    ):
        res = {}
        for nm in names:
            s = out["sections"][nm]["annual"]["core_speed"]
            lo_, hi_ = (LIT_SPEED[nm] * f for f in SPEED_FACTOR)
            res[nm] = {"model": s, "allowed": [lo_, hi_], "fits": bool(lo_ <= s <= hi_)}
        j[key] = res
    j["J5"] = {
        nm: {
            "model_km": out["sections"][nm]["annual"]["core_km"],
            "allowed": list(POSITION_KM),
            "fits": bool(
                POSITION_KM[0] <= out["sections"][nm]["annual"]["core_km"] <= POSITION_KM[1]
            ),
        }
        for nm in ("KTV1", "KTV2", "KTV3")
    }
    depth = -out["sections"]["PN"]["annual"]["core_bed_m"]
    j["J6"] = {"PN": {"model_depth_m": depth, "allowed": list(PN_DEPTH_M),
                      "fits": bool(PN_DEPTH_M[0] <= depth <= PN_DEPTH_M[1])}}  # fmt: skip
    out["judged"] = j
    # carried (diagnostic): the drifter release cells
    tw_lon, tw_lat = p7_sea._box_cells(mask, p7_sea.TAIWAN_BOX)
    keep = (tw_lat > 21.85) & (tw_lat < 25.35)
    tw = p7_sea._tree(tw_lon[keep], tw_lat[keep])
    wcells = near_coast(mask, p7_sea.TAIWAN_BOX)
    dist_tw = tw.query(p7_sea.unit_vectors(wcells[0], wcells[1]))[0] * R_Q
    rel = (dist_tw <= p7_sea.RELEASE_M) & (wcells[0] > p7_sea.TAIWAN_CENTRE_LON)
    rel_cells = tuple(c[rel] for c in wcells)
    carried: dict[str, Any] = {}
    for label, f in [("annual", annual)] + [(str(m), months[m]) for m in months]:
        lo, la = rel_cells[0], rel_cells[1]
        u, v = f(lo, la, 0.0)
        at = np.hypot(u, v) > SPEED
        # distance east along the parallel to the first point faster than 0.5 m/s (<= 300 km)
        steps = np.arange(0, 301) * 1000.0
        dlon = steps[None, :] / (111_195.0 * np.cos(np.radians(la))[:, None])
        glon = lo[:, None] + dlon
        glat = np.broadcast_to(la[:, None], glon.shape)
        gu, gv = f(glon.ravel(), glat.ravel(), 0.0)
        fast = (np.hypot(gu, gv) > SPEED).reshape(glon.shape)
        first = np.where(fast.any(axis=1), np.argmax(fast, axis=1), -1).astype(float)
        first[first < 0] = np.nan
        carried[label] = {
            "release_cells": len(lo),
            "share_at_cell_gt_0.5": float(np.mean(at)),
            "median_km_east_to_0.5": float(np.nanmedian(first)),
            "share_0.5_within_10km_east": float(np.mean(first <= 10)),
            "share_0.5_within_25km_east": float(np.mean(first <= 25)),
            "share_no_0.5_within_300km": float(np.mean(np.isnan(first))),
        }
    out["carried"] = carried
    # cross-shore flow at the coast (diagnostic, hypothesis 3)
    coasts = {
        "taiwan_release": rel_cells,
        "south_central_ryukyu": tuple(
            np.concatenate(z)
            for z in zip(*[near_coast(mask, b) for b in p7_sea.SOUTH_CENTRAL], strict=True)
        ),
        "north_ryukyu": near_coast(mask, p7_sea.NORTH[0]),
    }
    out["coast"] = {
        name: {label: coast_stats(f, cells)
               for label, f in [("annual", annual)] + [(str(m), months[m]) for m in months]}
        for name, cells in coasts.items()
    }  # fmt: skip
    out["seconds"] = time.perf_counter() - t0
    d = paths.cache_dir(args.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "diagnosis.json").write_text(
        json.dumps(out, indent=1, sort_keys=True, default=float) + "\n"
    )
    print(f"wrote {d / 'diagnosis.json'} ({out['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
