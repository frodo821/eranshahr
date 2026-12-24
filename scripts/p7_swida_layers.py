# ruff: noqa: N803, N806, RUF046, B023, E501
"""Static node layers for the P7 mesh: GLWD v2 water/wetland shares, distance-to-river
bands, and Beyer et al. (2020) open-biome / "easy land" shares.

    uv run python -I scripts/p7_swida_layers.py build    # compute and write the npz
    uv run python -I scripts/p7_swida_layers.py check    # print the checks of a built file

Output: ``data/cache/swida-layers/nodelayers-<key>.npz`` (``key`` = cache key of
:data:`SPEC` plus the mesh file stem); :func:`load_layers` finds and reads it. Never
overwrites an existing file.

Method (all per node of the P7 mesh, node order of the mesh):

* GLWD v2.0 "area by class (%)" grids (15", 180W-180E, 56S-84N, uint8 %, 255 = no data,
  i.e. ocean; no data is all-or-nothing across the 34 class grids). Per 15" pixel the
  class percents sum to 100..103 on land (rounding), so the pixel's GLWD land share is
  ``min(1, sum/100)`` and each class share is scaled by ``1 / max(1, sum/100)``.
  Shares are averaged 2x2 to 30" and weighted by the exact 30" cell area on a sphere of
  the mesh radius.
* Pixel -> node: the 2.5' cell centres are assigned to their nearest mesh node (Voronoi
  cell of the node; ``mesh.nearest_node``), and every 30" pixel takes its 2.5' cell's node.
* ``nu_water`` = lakes (01+02), ``nu_wet`` = 04..31, ``nu_salt`` = 32, ``nu_reservoir`` = 03,
  ``nu_paddy`` = 33, each over the node's GLWD land.
* River bands: HydroRIVERS reaches with UPLAND_SKM >= 10,000 km2 (as
  ``WaterParams.min_upland_km2``), densified to <= 0.0025 deg (<= 0.28 km) and rasterised
  on the global 30" grid. Per 10x10 deg tile (padded by >= 55 km in both directions,
  longitudes wrapped), ``distance_transform_edt`` with metric sampling at the tile's
  central latitude finds each pixel's nearest river pixel; the distance to that pixel is
  then recomputed exactly (equirectangular at the pair's mean latitude). Membership in the
  band of radius r is the soft ramp ``clip((r - d) / p + 1/2, 0, 1)`` with ``p`` the 30"
  meridional pixel size (0.927 km): for a straight line it gives a band of width 2r
  without the +1 pixel bias of a hard ``d <= r`` threshold on rasterised lines.
  ``band_share[:, k]`` = share of the node's non-water land (GLWD land minus lakes)
  within ``band_radii_km[k]``.
* Beyer 2020 BIOME4 biome (0.5 deg) at the slices with model year >= -10,100 (model
  year = 1950 - BP). Cells that are sea / water (NaN or 0) in a slice take the biome of
  the nearest land cell (grid-index distance) so every GLWD land pixel has a biome.
  ``open_share[t]`` = share of non-water land in biomes 12..27; ``easy_share[t]`` = share
  in the union of "open" and the 10 km river band (per pixel ``1`` if open, else the
  10 km soft membership).
* Nodes without GLWD land (``has_glwd`` False; south of 56S, north of 84N, open sea):
  ``nu_*`` = 0, band / open / easy shares = 1. Nodes with GLWD land but no non-water
  land (lake interiors): band / open / easy shares = 1 as well.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.cache import cache_key  # noqa: E402

GLWD_DIR = (
    "/Volumes/Transcend/eranshahr-data/raw/glwd2/area_by_class_pct/GLWD_v2_0_area_by_class_pct"
)
OUT_SUBDIR = "swida-layers"

SPEC: dict[str, Any] = {
    "name": "p7-swida-nodelayers",
    "version": 1,
    "glwd": {
        "product": "GLWD v2.0 area_by_class_pct (15 arc-second, uint8 %, 255 = no data)",
        "licence": "CC BY 4.0",
        "classes": {
            "water": [1, 2],
            "reservoir": [3],
            "wet": list(range(4, 32)),
            "salt": [32],
            "paddy": [33],
        },
        "land_rule": "min(1, sum of classes 00..33 / 100); classes scaled by 1/max(1, sum/100)",
        "aggregate": "2x2 mean to 30 arc-second",
    },
    "node_assignment": "2.5 arc-minute cell centre -> mesh.nearest_node (authalic)",
    "rivers": {
        "cache": "hydrorivers/reaches-d3fc39a33e9b35563dc6.npz",
        "min_upland_km2": 10_000.0,
        "densify_deg": 0.0025,
        "grid": "30 arc-second, 56S-84N",
    },
    "band_radii_km": [1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
    "band_rule": "soft ramp clip((r - d)/p + 0.5, 0, 1), p = 30-arcsec meridional pixel km",
    "distance": "per 10-deg tile EDT (pad >= 55 km, metric sampling at tile centre lat), "
    "exact equirectangular distance to the found nearest river pixel",
    "tile_deg": 10,
    "pad_km": 55.0,
    "beyer": {
        "file": "beyer2020/LateQuaternary_Environment.nc",
        "variable": "biome",
        "open_biomes": list(range(12, 28)),
        "min_model_year": -10_100.0,
        "missing_fill": "nearest land cell (biome 1..28) by grid index",
    },
    "easy_rule": "per 30-arcsec pixel: 1 if open biome else 10 km band membership",
    "no_glwd": "nu_* = 0, band/open/easy shares = 1",
}

N15 = 240  # 15" pixels per degree
N30 = 120
N25 = 24  # 2.5' cells per degree
GLWD_NORTH = 84.0
GLWD_SOUTH = -56.0
NROW30 = int((GLWD_NORTH - GLWD_SOUTH) * N30)  # 16800
NCOL30 = 360 * N30  # 43200


def _abs(p: Path) -> Path:
    return p if p.is_absolute() else ROOT / p


def _mesh(paths: DataPaths) -> tuple[Any, Path]:
    import s0_sealevel as s0

    return s0.p7_mesh(paths)


def output_path(paths: DataPaths, mesh_stem: str) -> Path:
    key = cache_key({"spec": SPEC, "mesh": mesh_stem})
    return _abs(Path(paths.cache)) / OUT_SUBDIR / f"nodelayers-{key}.npz"


def load_layers(
    paths: DataPaths | None = None, mesh_stem: str | None = None
) -> dict[str, np.ndarray]:
    """The layers of :data:`SPEC` on the P7 mesh (``mesh_stem``: the mesh file stem, found
    by loading the P7 mesh when omitted). ``FileNotFoundError`` if not built."""
    paths = paths or DataPaths.default()
    if mesh_stem is None:
        _, mpath = _mesh(paths)
        mesh_stem = Path(mpath).stem
    path = output_path(paths, mesh_stem)
    with np.load(path, allow_pickle=False) as data:
        return {k: np.array(data[k]) for k in data.files}


# --------------------------------------------------------------------------- inputs


def _river_raster(paths: DataPaths) -> tuple[np.ndarray, dict[str, float]]:
    """Global 30" uint8 raster (rows southward from 84N, cols eastward from 180W) of
    qualifying river lines."""
    import shapely

    from eranshahr.data.cache import read_arrays
    from eranshahr.data.world_water import WaterParams

    min_up = float(SPEC["rivers"]["min_upland_km2"])
    if WaterParams().min_upland_km2 != min_up:
        raise ValueError("SPEC min_upland_km2 differs from WaterParams.min_upland_km2")
    a = read_arrays(_abs(Path(paths.cache)) / SPEC["rivers"]["cache"])
    up = a["col.UPLAND_SKM"]
    sel = np.flatnonzero(up >= min_up)
    wkb, off = a["wkb"], a["wkb_offsets"]
    geoms = shapely.from_wkb([bytes(wkb[off[i] : off[i + 1]]) for i in sel])
    dense = shapely.segmentize(geoms, float(SPEC["rivers"]["densify_deg"]))
    xy = shapely.get_coordinates(dense)
    lon, lat = xy[:, 0], xy[:, 1]
    inside = (lat < GLWD_NORTH) & (lat >= GLWD_SOUTH)
    rows = np.floor((GLWD_NORTH - lat[inside]) * N30).astype(np.int64)
    cols = np.floor((lon[inside] + 180.0) * N30).astype(np.int64) % NCOL30
    rows = np.clip(rows, 0, NROW30 - 1)
    r = np.zeros((NROW30, NCOL30), dtype=np.uint8)
    r[rows, cols] = 1
    info = {
        "reaches": float(len(sel)),
        "length_km": float(a["col.LENGTH_KM"][sel].sum()),
        "points": float(len(xy)),
        "points_outside_grid": float((~inside).sum()),
        "river_pixels": float(r.sum(dtype=np.int64)),
    }
    return r, info


def _beyer_open(paths: DataPaths) -> tuple[np.ndarray, np.ndarray, Any]:
    """(times (T,), open (T, ny, nx) bool with rows northward, grid) of the chosen slices."""
    from scipy import ndimage

    from eranshahr.data.sources.beyer import read_beyer

    b = SPEC["beyer"]
    r = read_beyer(_abs(Path(paths.raw)) / b["file"], b["variable"])
    times = np.asarray(r.times, dtype=np.float64)
    keep = np.flatnonzero(times >= float(b["min_model_year"]))
    lo, hi = min(b["open_biomes"]), max(b["open_biomes"])
    out = np.zeros((len(keep), r.grid.ny, r.grid.nx), dtype=bool)
    for k, t in enumerate(keep):
        v = np.asarray(r.values[t], dtype=np.float64)
        bad = ~np.isfinite(v) | (v < 0.5)
        if bad.all():
            raise ValueError("Beyer slice without land")
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        filled = v[idx[0], idx[1]]
        out[k] = (filled >= lo - 0.5) & (filled <= hi + 0.5)
    return times[keep], out, r.grid


# --------------------------------------------------------------------------- tiles


def _read_glwd_tile(
    glwd: list[Any], col0: int, row0: int, size: int
) -> dict[str, np.ndarray] | None:
    """Class-group shares (15") of a tile; None if all no data."""
    from rasterio.windows import Window

    w = Window(col0, row0, size, size)
    a0 = glwd[0].read(1, window=w)
    if (a0 == 255).all():
        return None
    groups = {
        "water": [1, 2],
        "reservoir": [3],
        "wet": list(range(4, 32)),
        "salt": [32],
        "paddy": [33],
    }
    total = np.where(a0 == 255, 0, a0).astype(np.uint16)
    acc = {g: np.zeros((size, size), np.uint16) for g in groups}
    gof = {c: g for g, cs in groups.items() for c in cs}
    for c in range(1, 34):
        a = glwd[c].read(1, window=w)
        a = np.where(a == 255, 0, a).astype(np.uint16)
        total += a
        acc[gof[c]] += a
    s = total.astype(np.float32) / 100.0
    scale = 1.0 / np.maximum(1.0, s)
    out = {g: v.astype(np.float32) / 100.0 * scale for g, v in acc.items()}
    out["land"] = np.minimum(1.0, s)
    out["_over100"] = np.array([(total > 100).sum(), (total > 0).sum(), int(total.max())])
    return out


def _agg2(x: np.ndarray) -> np.ndarray:
    n = x.shape[0] // 2
    return x.reshape(n, 2, n, 2).mean(axis=(1, 3), dtype=np.float64)


def _tile_distance(river: np.ndarray, lat_n: float, lon_w: float, R: float) -> np.ndarray:
    """Distance (km) of each 30" pixel of the tile to the nearest river pixel (inf if
    none within the padded window)."""
    from scipy import ndimage

    td = int(SPEC["tile_deg"])
    n = td * N30
    pad_km = float(SPEC["pad_km"])
    dlat = math.radians(1.0 / N30)
    dy = R * dlat
    prow = int(math.ceil(pad_km / dy)) + 1
    lat_pole = min(89.0, max(abs(lat_n), abs(lat_n - td)) + (prow + 1) / N30)
    pcol = int(math.ceil(pad_km / (dy * math.cos(math.radians(lat_pole))))) + 1
    pcol = min(pcol, (NCOL30 - n) // 2)
    row0 = int(round((GLWD_NORTH - lat_n) * N30))
    col0 = int(round((lon_w + 180.0) * N30))
    rows = np.arange(row0 - prow, row0 + n + prow)
    cols = np.arange(col0 - pcol, col0 + n + pcol) % NCOL30
    valid = (rows >= 0) & (rows < NROW30)
    win = np.zeros((len(rows), len(cols)), dtype=bool)
    win[valid] = river[rows[valid]][:, cols].astype(bool)
    if not win.any():
        return np.full((n, n), np.inf)
    lat_c = lat_n - td / 2.0
    dx_c = dy * math.cos(math.radians(lat_c))
    idx = ndimage.distance_transform_edt(
        ~win, sampling=(dy, dx_c), return_distances=False, return_indices=True
    )
    fi = idx[0][prow : prow + n, pcol : pcol + n].astype(np.float64)
    fj = idx[1][prow : prow + n, pcol : pcol + n].astype(np.float64)
    ii, jj = np.meshgrid(
        np.arange(prow, prow + n, dtype=np.float64),
        np.arange(pcol, pcol + n, dtype=np.float64),
        indexing="ij",
    )
    top = lat_n + prow / N30  # latitude of the window's top edge
    lat_p = top - (ii + 0.5) / N30
    lat_f = top - (fi + 0.5) / N30
    phim = np.radians(0.5 * (lat_p + lat_f))
    d: np.ndarray = np.hypot((ii - fi) * dy, (jj - fj) * dy * np.cos(phim))
    return d


def _tile_nodes(mesh: Any, lat_n: float, lon_w: float) -> np.ndarray:
    from eranshahr.space.sphere import lonlat_to_unit

    td = int(SPEC["tile_deg"])
    m = td * N25
    lat = lat_n - (np.arange(m) + 0.5) / N25
    lon = lon_w + (np.arange(m) + 0.5) / N25
    lo, la = np.meshgrid(lon, lat)
    nodes = mesh.nearest_node(lonlat_to_unit(np.column_stack([lo.ravel(), la.ravel()])))
    k = N30 // N25
    out: np.ndarray = np.repeat(np.repeat(nodes.reshape(m, m), k, axis=0), k, axis=1)
    return out


# --------------------------------------------------------------------------- build


def build(paths: DataPaths, *, limit_tiles: int | None = None) -> Path:
    import rasterio

    t_start = time.perf_counter()
    mesh, mpath = _mesh(paths)
    out = output_path(paths, Path(mpath).stem)
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    N = mesh.n_nodes
    R = float(mesh.radius) / 1000.0
    radii = np.asarray(SPEC["band_radii_km"], dtype=np.float64)
    ramp = R * math.radians(1.0 / N30)

    print("rivers ...", flush=True)
    river, rinfo = _river_raster(paths)
    print(" ", rinfo, flush=True)
    print("beyer ...", flush=True)
    btimes, bopen, bgrid = _beyer_open(paths)
    T = len(btimes)
    print("  slices", btimes.tolist(), flush=True)
    if bgrid.dlon != 0.5 or bgrid.dlat != 0.5 or bgrid.west != -180.0:
        raise ValueError(f"unexpected Beyer grid {bgrid}")

    acc = {
        k: np.zeros(N) for k in ("land", "water", "reservoir", "wet", "salt", "paddy", "nonwater")
    }
    band = np.zeros((len(radii), N))
    open_a = np.zeros((T, N))
    easy_a = np.zeros((T, N))
    over = np.zeros(3, dtype=np.int64)
    k10 = int(np.flatnonzero(radii == 10.0)[0])

    td = int(SPEC["tile_deg"])
    n30 = td * N30
    glwd = [rasterio.open(f"{GLWD_DIR}/GLWD_v2_0_class_{c:02d}_pct.tif") for c in range(34)]
    try:
        for ds in glwd:
            if ds.width != 360 * N15 or ds.height != int((GLWD_NORTH - GLWD_SOUTH) * N15):
                raise ValueError(f"unexpected GLWD shape {ds.width}x{ds.height}")
            if abs(ds.transform.c + 180.0) > 1e-9 or abs(ds.transform.f - GLWD_NORTH) > 1e-6:
                raise ValueError(f"unexpected GLWD transform {ds.transform}")
        tiles = [
            (lat_n, lon_w)
            for lat_n in np.arange(GLWD_NORTH, GLWD_SOUTH, -td)
            for lon_w in range(-180, 180, td)
        ]
        if limit_tiles is not None:  # debug: a few land tiles around Africa / Europe
            tiles = [t for t in tiles if t[0] in (44.0, 4.0) and 0 <= t[1] < 40][:limit_tiles]
        done = 0
        for ti, (lat_n, lon_w) in enumerate(tiles):
            lat_n = float(lat_n)
            g = _read_glwd_tile(
                glwd, int((lon_w + 180) * N15), int(round((GLWD_NORTH - lat_n) * N15)), td * N15
            )
            if g is None:
                continue
            o = g.pop("_over100")
            over[:2] += o[:2]
            over[2] = max(over[2], o[2])
            # 30" shares and cell areas
            sh = {k: _agg2(v) for k, v in g.items()}
            lat_edges = lat_n - np.arange(n30 + 1) / N30
            area_row = (
                R
                * R
                * math.radians(1.0 / N30)
                * np.abs(np.sin(np.radians(lat_edges[:-1])) - np.sin(np.radians(lat_edges[1:])))
            )
            area = np.broadcast_to(area_row[:, None], (n30, n30))
            land = sh["land"] * area
            if not (land > 0).any():
                continue
            nonwater = np.clip(sh["land"] - sh["water"], 0.0, None) * area
            node = _tile_nodes(mesh, lat_n, float(lon_w)).ravel()
            m = (land > 0).ravel()
            nd = node[m]

            def add(w: np.ndarray) -> np.ndarray:
                return np.bincount(nd, weights=w.ravel()[m], minlength=N)

            acc["land"] += add(land)
            for k in ("water", "reservoir", "wet", "salt", "paddy"):
                acc[k] += add(sh[k] * area)
            acc["nonwater"] += add(nonwater)
            d = _tile_distance(river, lat_n, float(lon_w), R)
            memb10 = None
            for kr, r in enumerate(radii):
                f = np.clip((r - d) / ramp + 0.5, 0.0, 1.0)
                band[kr] += add(f * nonwater)
                if kr == k10:
                    memb10 = f
            assert memb10 is not None
            # Beyer cells of the tile's pixels
            lat_c = lat_n - (np.arange(n30) + 0.5) / N30
            lon_c = lon_w + (np.arange(n30) + 0.5) / N30
            bj = np.clip(
                np.floor((lat_c - bgrid.south) / bgrid.dlat).astype(np.int64), 0, bgrid.ny - 1
            )
            bi = np.clip(
                np.floor((lon_c - bgrid.west) / bgrid.dlon).astype(np.int64), 0, bgrid.nx - 1
            )
            for t in range(T):
                op = bopen[t][bj][:, bi]
                open_a[t] += add(op * nonwater)
                easy_a[t] += add(np.where(op, 1.0, memb10) * nonwater)
            done += 1
            if done % 20 == 0:
                print(
                    f"  tile {ti + 1}/{len(tiles)} ({lat_n:.0f}N {lon_w}E) land tiles {done} "
                    f"{time.perf_counter() - t_start:.0f} s",
                    flush=True,
                )
    finally:
        for ds in glwd:
            ds.close()

    land = acc["land"]
    has = land > 0
    nw = acc["nonwater"]
    hasnw = nw > 0

    def share(x: np.ndarray, den: np.ndarray, ok: np.ndarray, default: float) -> np.ndarray:
        return np.where(ok, x / np.where(ok, den, 1.0), default)

    res: dict[str, np.ndarray] = {
        "nu_water": share(acc["water"], land, has, 0.0),
        "nu_wet": share(acc["wet"], land, has, 0.0),
        "nu_salt": share(acc["salt"], land, has, 0.0),
        "nu_reservoir": share(acc["reservoir"], land, has, 0.0),
        "nu_paddy": share(acc["paddy"], land, has, 0.0),
        "glwd_land_km2": land,
        "glwd_nonwater_km2": nw,
        "band_radii_km": radii,
        "band_share": np.clip(share(band, nw, hasnw, 1.0).T, 0.0, 1.0),
        "beyer_times": btimes,
        "open_share": np.clip(share(open_a, nw, hasnw, 1.0), 0.0, 1.0),
        "easy_share": np.clip(share(easy_a, nw, hasnw, 1.0), 0.0, 1.0),
        "has_glwd": has,
    }
    for k, v in res.items():
        if v.dtype != bool:
            res[k] = np.ascontiguousarray(v, dtype=np.float64)
    elapsed = time.perf_counter() - t_start
    meta = {
        "spec": SPEC,
        "mesh": str(mpath),
        "rivers": rinfo,
        "elapsed_s": elapsed,
        "glwd_pixels_sum_over_100": int(over[0]),
        "glwd_land_pixels": int(over[1]),
        "glwd_max_sum": int(over[2]),
        "totals_km2": {k: float(v.sum()) for k, v in acc.items()},
    }
    res["meta_json"] = np.array(json.dumps(meta))
    if limit_tiles is not None:
        print(json.dumps({k: v for k, v in meta.items() if k != "spec"}, indent=1))
        print(f"debug run ({limit_tiles} tiles): nothing written")
        return out
    out.parent.mkdir(parents=False, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    with open(out, "xb") as fh:
        np.savez(fh, **res)  # type: ignore[arg-type]
    print(json.dumps({k: v for k, v in meta.items() if k != "spec"}, indent=1))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) in {elapsed:.0f} s")
    return out


# --------------------------------------------------------------------------- checks


def check(paths: DataPaths) -> None:
    from eranshahr.space.sphere import lonlat_to_unit, unit_to_lonlat

    mesh, mpath = _mesh(paths)
    L = load_layers(paths, Path(mpath).stem)
    meta = json.loads(str(L["meta_json"]))
    print("file", output_path(paths, Path(mpath).stem))
    for k, v in L.items():
        print(f"  {k:16s} {v.shape} {v.dtype}")
    print("meta", json.dumps({k: v for k, v in meta.items() if k != "spec"}, indent=1))
    lake = {
        "Victoria": (-1.0, 33.0),
        "Superior": (47.7, -87.5),
        "Caspian": (42.0, 50.5),
        "Baikal": (53.5, 108.0),
        "Tanganyika": (-6.0, 29.6),
        "Titicaca": (-15.8, -69.4),
        "Chad": (13.2, 14.0),
    }
    for nm, (la, lo) in lake.items():
        i = int(mesh.nearest_node(lonlat_to_unit(np.array([[lo, la]])))[0])
        print(
            f"  {nm:11s} node {i:6d} nu_water {L['nu_water'][i]:.3f} nu_wet {L['nu_wet'][i]:.3f} "
            f"land {L['glwd_land_km2'][i]:.0f} km2"
        )
    ll = unit_to_lonlat(mesh.nodes)
    has = L["has_glwd"]
    print(
        f"  nodes without GLWD land: {int((~has).sum())} of {mesh.n_nodes}; "
        f"lat<-56: {int(((~has) & (ll[:, 1] < -56)).sum())}, lat>84: {int(((~has) & (ll[:, 1] > 84)).sum())}, "
        f"in between: {int(((~has) & (ll[:, 1] >= -56) & (ll[:, 1] <= 84)).sum())}"
    )
    nw = L["glwd_nonwater_km2"]
    print(f"  nodes with GLWD land but no non-water land: {int((has & (nw <= 0)).sum())}")
    t = L["beyer_times"]
    k2 = int(np.argmin(np.abs(t + 2000.0)))
    boxes = {
        "trop S America": (-82, -20, -34, 12),
        "trop Africa": (-18, -20, 52, 12),
        "Sunda": (95, -11, 120, 8),
        "New Guinea": (130, -11, 151, 0),
        "Europe": (-10, 36, 40, 60),
    }
    print(f"  box means (weights: non-water GLWD land); easy/open at {t[k2]:.0f}")
    for nm, (w, s, e, n) in boxes.items():
        m = (ll[:, 0] >= w) & (ll[:, 0] < e) & (ll[:, 1] >= s) & (ll[:, 1] < n) & has
        wt = nw[m]
        bs = (L["band_share"][m] * wt[:, None]).sum(0) / wt.sum()
        print(
            f"  {nm:15s} bands "
            + " ".join(f"{x:.3f}" for x in bs)
            + f" | easy {np.sum(L['easy_share'][k2][m] * wt) / wt.sum():.3f}"
            + f" open {np.sum(L['open_share'][k2][m] * wt) / wt.sum():.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=["build", "check"])
    ap.add_argument("--limit-tiles", type=int, default=None, help="debug: first n tiles only")
    args = ap.parse_args()
    paths = DataPaths.default()
    if args.command == "build":
        build(paths, limit_tiles=args.limit_tiles)
    else:
        check(paths)


if __name__ == "__main__":
    main()
