"""P7 seafaring (``docs/p7-seafaring.md`` §10-§11): water masks, drift tables and the
drifter comparison on the P7 mesh. Exploratory products; nothing is tuned.

    uv run python scripts/p7_sea.py masks --levels 0 -50 -100 -120   # 60" water masks
    uv run python scripts/p7_sea.py table --level 0 --vp 0.25         # one drift table
    uv run python scripts/p7_sea.py drifter --K 0 2000 5000 15000     # Kaifu 2020 check

Products (not committed) go to ``data/cache/p7-sea/`` (a symlink to the external drive
when it exists); reports (JSON) to ``data/cache/runs/p7-sea/``.
"""

from __future__ import annotations

import argparse
import json
import math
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

import s0_sealevel as s0  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.cache import cache_key, read_arrays, write_arrays  # noqa: E402

PRODUCTS = "p7-sea"
REPORTS = "runs/p7-sea"
ELL = 200_000.0
K_MAIN = 5000.0
N_PARTICLES = 100
DRIFTER_PER_MONTH = 500
DRIFTER_DAYS = 20.0

# Kaifu et al. 2020 (docs/p7-seafaring.md §10.3)
KAIFU = {"crossed": 5 / 114, "approach_cs": 3 / 114, "approach_n": 8 / 114}
TOLERANCE = 3.0
TAIWAN_BOX = (119.9, 21.8, 122.1, 25.4)
TAIWAN_CENTRE_LON = 120.97
KUROSHIO_BOX = (119.0, 20.0, 135.0, 35.0)
KUROSHIO_SPEED = 0.5
SOUTH_CENTRAL = ((122.5, 23.8, 125.6, 25.1), (126.4, 25.7, 129.9, 28.6))
NORTH = ((128.8, 28.7, 131.4, 31.0),)
APPROACH_M = 20_000.0
RELEASE_M = 10_000.0
# the random flight (docs/p7-seafaring.md §12): main T_L and the "core" definition's offset
TL_MAIN_DAYS = 2.5
DAY_S = 86_400.0
CORE_OFFSET_M = 50_000.0


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def _report(paths: DataPaths, name: str, obj: Any) -> None:
    _report_to(paths, REPORTS, name, obj)


def _report_to(paths: DataPaths, reports: str, name: str, obj: Any) -> None:
    d = paths.cache_dir(reports)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")
    print(f"wrote {d / name}", flush=True)


def products_dir(paths: DataPaths) -> Path:
    d = paths.cache_dir(PRODUCTS)
    if not d.exists():
        ext = Path("/Volumes/Transcend/eranshahr-data/cache") / PRODUCTS
        if ext.parent.is_dir():
            ext.mkdir(parents=True, exist_ok=True)
            d.symlink_to(ext)
        else:
            d.mkdir(parents=True)
    if not d.resolve().is_dir():
        raise FileNotFoundError(f"{d} -> {d.resolve()}: is the external drive mounted?")
    return d


# ---------------------------------------------------------------------- masks


def mask_path(paths: DataPaths, level: int) -> Path:
    from eranshahr.data.sources.etopo import ETOPO_60S_FILE
    from eranshahr.sealevel.tables import MARGINAL_SEAS, OCEAN_SEED, TABLE_VERSION

    spec = {
        "kind": "p7-sea-water-mask",
        "etopo": ETOPO_60S_FILE,
        "level": int(level),
        "seeds": [list(OCEAN_SEED)],
        "former_seeds": [list(v) for v in MARGINAL_SEAS.values()],
        "table_version": TABLE_VERSION,
    }
    return products_dir(paths) / f"mask-{int(level)}-{cache_key(spec)}.npz"


def cmd_masks(paths: DataPaths, levels: list[int]) -> None:
    from eranshahr.sealevel.tables import MARGINAL_SEAS, OCEAN_SEED, sea_masks

    todo = [lv for lv in levels if not mask_path(paths, lv).is_file()]
    if not todo:
        print("cached")
        return
    t0 = time.perf_counter()
    grid = s0.etopo60()
    former, _d, _i = sea_masks(grid, 0.0, (OCEAN_SEED, *MARGINAL_SEAS.values()))
    for lv in todo:
        a = time.perf_counter()
        oc, de, _inl = sea_masks(grid, float(lv), (OCEAN_SEED,), former=former)
        water = oc | de
        write_arrays(
            mask_path(paths, lv),
            {"bits": np.packbits(water, axis=None), "shape": np.array(water.shape)},
        )
        print(f"level {lv}: {time.perf_counter() - a:.1f} s, water {water.mean():.3f}", flush=True)
    print(f"masks {time.perf_counter() - t0:.0f} s, RSS {_rss():.1f} GB")


def load_mask(paths: DataPaths, level: int) -> Any:
    from eranshahr.ocean.drift import MaskGrid

    a = read_arrays(mask_path(paths, level))
    shape = tuple(int(x) for x in a["shape"])
    water = np.unpackbits(a["bits"], count=shape[0] * shape[1]).astype(bool).reshape(shape)
    return MaskGrid(water, -180.0, -90.0, 1.0 / 60.0, periodic=True)


# ---------------------------------------------------------------------- fields


def era_currents(paths: DataPaths, level: float) -> Any:
    """``month -> GridField`` of the era level nearest ``level`` (ell 200 km)."""
    from eranshahr.ocean.drift import GridField
    from eranshahr.ocean.globalfield import global_cache_dir
    from eranshahr.sealevel.currents import era_field, era_level, index_products

    index = index_products(global_cache_dir(paths))
    lv = float(era_level(level))
    ef = era_field(index, lv)
    cache: dict[int, Any] = {}

    def current(month: int) -> Any:
        if month not in cache:
            u, v = ef.flow(month, ELL)
            cache.clear()
            cache[month] = GridField(
                u.reshape(720, 1440), v.reshape(720, 1440), -180.0, -90.0, 0.25, True
            )
        return cache[month]

    return current, lv, dict(sorted(index.keys.items()))


CURL_SETTINGS: tuple[tuple[float, float, float], ...] = (
    (math.sqrt(5000.0 / (2.5 * 86400.0)), math.sqrt(18.0 * 62.0) * 1e3, 2.5),
    (0.0, math.sqrt(18.0 * 62.0) * 1e3, 2.5),
    (math.sqrt(2000.0 / (2.5 * 86400.0)), math.sqrt(18.0 * 62.0) * 1e3, 2.5),
    (math.sqrt(15000.0 / (2.5 * 86400.0)), math.sqrt(18.0 * 62.0) * 1e3, 2.5),
    (math.sqrt(5000.0 / (2.5 * 86400.0)), 18_000.0, 2.5),
    (math.sqrt(5000.0 / (2.5 * 86400.0)), 62_000.0, 2.5),
    (math.sqrt(5000.0 / (2.5 * 86400.0)), math.sqrt(18.0 * 62.0) * 1e3, 1.7),
    (math.sqrt(5000.0 / (2.5 * 86400.0)), math.sqrt(18.0 * 62.0) * 1e3, 3.7),
)
"""Curl noise (§15): ``(sigma_u m/s, L m, T days)``. The first is the main; the second
(no noise, midpoint steps) a diagnostic; the rest are band ends (sensitivity only)."""
CURL_REALIZATIONS = 10
"""Noise realizations per month (50 particles each)."""
CURL_LAT0 = 27.5
"""Reference latitude of the noise (the centre of :data:`FACE_BOX`)."""

FACE_BOX = (118.0, 19.0, 136.0, 36.0)
"""The window of the face flow for the drifter comparison (W, S, E, N; whole 15' cells):
the Kuroshio box (§10.3) and the release and approach areas with a margin."""


def _era_face_setup(paths: DataPaths, level: float) -> dict[str, Any]:
    """The inputs of :func:`~eranshahr.ocean.globalfield.window_flow` for the cached
    corrected global field of the era level nearest ``level`` (assembled as
    ``scripts/ocean7_straits.py`` does)."""
    import ocean6_global as o6
    import ocean7_global as o7
    from eranshahr.data.cache import read_arrays
    from eranshahr.data.sources.glorys import GLORYS_SUBSETS, read_currents
    from eranshahr.ocean.globalfield import global_cache_dir
    from eranshahr.ocean.tiles import CoarseSystem, ReferenceSampler, TiledReference
    from eranshahr.sealevel.currents import era_level, index_products

    factor = 60
    lv = float(era_level(level))
    index = index_products(global_cache_dir(paths))
    ref, _ = read_currents(paths.raw_dir("glorys12", GLORYS_SUBSETS["global"].filename))
    sampler = ReferenceSampler.of(ref, 1, wrap_lon=True)
    system_a, terms, _st = o7.assemble_streaming(o7.WORK, factor, lv)
    tref = TiledReference(system_a, terms)
    sysg = read_arrays(index.system[lv])
    system = CoarseSystem(
        n=int(sysg["comp_cell"].size), comp_cell=sysg["comp_cell"], area=sysg["area"],
        op_i=sysg["op_i"], op_j=sysg["op_j"], op_axis=sysg["op_axis"].astype(np.int64),
        op_width=sysg["op_width"], op_dist=sysg["op_dist"],
    )  # fmt: skip
    if not np.array_equal(system.comp_cell, system_a.comp_cell):
        raise ValueError("the cached system and the assembled one differ")
    del system_a, terms
    return {
        "factor": factor, "lv": lv, "index": index, "ref": ref, "sampler": sampler,
        "tref": tref, "system": system, "resolved": np.asarray(sysg["resolved"], dtype=bool),
        "sea_m": o6._Masks(o7.WORK, lv), "mod_m": o6._Masks(o7.WORK, 0.0),
        "shape": o7.SHAPE, "geo": o7.GEO,
    }  # fmt: skip


def _era_month_inputs(st: dict[str, Any], month: int) -> dict[str, Any]:
    from eranshahr.data.cache import read_arrays

    k = st["ref"].index(month)
    us, vs = st["ref"].u[k].ravel(), st["ref"].v[k].ravel()
    cval = st["tref"].fill(us, vs)
    phi = read_arrays(st["index"].solution[(st["lv"], int(month), ELL)])["phi"]
    return {"us": us, "vs": vs, "cval": cval, "phi": np.nan_to_num(np.asarray(phi))}


def _era_window(st: dict[str, Any], mi: dict[str, Any], block: tuple[int, int, int, int]) -> Any:
    from eranshahr.ocean.globalfield import window_flow

    return window_flow(
        st["sea_m"], st["mod_m"], st["shape"], st["geo"], st["factor"], block, st["system"],
        st["resolved"], mi["cval"], st["sampler"], mi["us"], mi["vs"], phi=mi["phi"], ell=ELL,
        area_rtol=st.get("area_rtol"),
    )  # fmt: skip


def era_face_flows(
    paths: DataPaths, level: float, box: tuple[float, float, float, float] = FACE_BOX
) -> tuple[Any, dict[str, Any]]:
    """``month -> FaceFlowField``: the fine (15") Raviart-Thomas face flow of the cached
    corrected global field (the era level nearest ``level``, ell 200 km) in the window
    ``box``, as the voyages read it (:func:`~eranshahr.ocean.globalfield.window_flow`).
    Months are built when first asked for and kept (about 0.3 GB each); ``info`` records
    the timings."""
    from eranshahr.ocean.drift import FaceFlowField

    t0 = time.perf_counter()
    st = _era_face_setup(paths, level)
    w, s, e, n = box
    deg = 0.25
    block = (int((s + 90) / deg), int((n + 90) / deg), int((w + 180) / deg), int((e + 180) / deg))
    info: dict[str, Any] = {"era_level": st["lv"], "box": list(box), "block": list(block),
                            "setup_s": time.perf_counter() - t0, "month_s": {}}  # fmt: skip
    cache: dict[int, Any] = {}

    def field(month: int) -> Any:
        if month not in cache:
            t = time.perf_counter()
            cache[month] = FaceFlowField(_era_window(st, _era_month_inputs(st, month), block).flow)
            info["month_s"][month] = time.perf_counter() - t
        return cache[month]

    return field, info


def era_face_tiles(
    paths: DataPaths,
    level: float,
    tile_deg: float = 5.0,
    max_tiles: int = 160,
    area_rtol: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """``month -> TiledFaceField`` over the whole globe (§16): tiles of ``tile_deg``
    built when a particle first enters them, the 15' cell field (:func:`era_currents`)
    in the strip a window cannot cover (the first and last 15' columns at 180°). One
    month's inputs are kept at a time. ``area_rtol``: the windows' area check (§18.2;
    None: bit-equal)."""
    from eranshahr.ocean.drift import TiledFaceField

    t0 = time.perf_counter()
    st = _era_face_setup(paths, level)
    st["area_rtol"] = area_rtol
    cells, _lv, _f = era_currents(paths, level)
    per = round(tile_deg / 0.25)
    nyc, nxc = st["shape"][0] // st["factor"], st["shape"][1] // st["factor"]
    info: dict[str, Any] = {"era_level": st["lv"], "tile_deg": tile_deg,
                            "setup_s": time.perf_counter() - t0, "tile_s": []}  # fmt: skip
    current: dict[int, Any] = {}

    def field(month: int) -> Any:
        if month in current:
            return current[month]
        mi = _era_month_inputs(st, month)

        def build(ty: int, tx: int) -> Any:
            r0, r1 = max(ty * per, 0), min((ty + 1) * per, nyc)
            c0, c1 = max(tx * per, 1), min((tx + 1) * per, nxc - 1)
            if r0 >= r1 or c0 >= c1:
                return None
            f = st["factor"]
            if not st["sea_m"](r0 * f, r1 * f, c0 * f, c1 * f).any():
                return None
            t = time.perf_counter()
            flow = _era_window(st, mi, (r0, r1, c0, c1)).flow
            info["tile_s"].append(time.perf_counter() - t)
            return flow

        current.clear()
        current[month] = TiledFaceField(build, tile_deg, fallback=cells(month),
                                        max_tiles=max_tiles)  # fmt: skip
        return current[month]

    return field, info


def era5_wind(paths: DataPaths) -> tuple[Any, str]:
    """``month -> GridField`` of the ERA5 10 m wind climatology (``scripts/era5_winds.py``)
    and its file name; exits when it has not been built (no CDS key yet)."""
    from eranshahr.ocean.drift import GridField

    files = sorted(products_dir(paths).glob("era5-wind-clim-*.npz"))
    if len(files) != 1:
        raise SystemExit(
            "windage needs the ERA5 wind climatology (scripts/era5_winds.py download and "
            "climatology; docs/p7-seafaring.md §10.4)"
        )
    a = read_arrays(files[0])
    u = np.asarray(a["u"], dtype=np.float64)
    v = np.asarray(a["v"], dtype=np.float64)

    def wind(month: int) -> Any:
        return GridField(u[month - 1], v[month - 1], -180.125, -90.125, 0.25, True)

    return wind, files[0].name


# ---------------------------------------------------------------------- tables


COMPONENTS = ("s0", "walk")
"""``--components``: the land components that choose the pairs (ends in different
components) and judge the arrivals. ``s0``: the S0 table's (stage 1 and 2 as run);
``walk``: the walk table's, which the runtime uses (``EraCoast.components`` with the
walk table; ``docs/p7-sea.md``)."""


def table_inputs(
    paths: DataPaths, level: int, arcs: str = "time", components: str = "s0"
) -> dict[str, Any]:
    """The pairs of a drift table at ``level``: the directed rows of the crossing
    product ``arcs`` (``p7_land`` cap) whose ends lie in different ``components``
    (:data:`COMPONENTS`), unique and sorted."""
    import p7_land
    from eranshahr.sealevel.crossings import CrossingTable
    from eranshahr.sealevel.tables import SeaLevelTable
    from eranshahr.space.sphere import unit_to_lonlat

    if components not in COMPONENTS:
        raise ValueError(f"components must be one of {COMPONENTS}, got {components!r}")
    mesh, mpath = s0.p7_mesh(paths)
    tpath, _ = s0.table_path(paths, mpath, 5)
    table = SeaLevelTable.load(tpath)
    cpath, _f, _s = p7_land.products_path(paths, None, arcs)
    ct = CrossingTable.load(cpath)
    a = int(np.searchsorted(ct.level, level, side="left"))
    b = int(np.searchsorted(ct.level, level, side="right"))
    walk_key = None
    if components == "walk":
        import p7_fix

        wpath, _ws, _wm, _wt = p7_fix.walk_path(paths)
        walk = p7_fix.load_walk(paths)
        comp = walk.component[walk.index(level)]
        walk_key = wpath.stem
    else:
        comp = table.component[table.index(level)]
    src, dst = ct.src[a:b].astype(np.int64), ct.dst[a:b].astype(np.int64)
    inter = (comp[src] != comp[dst]) & (comp[src] >= 0) & (comp[dst] >= 0)
    pairs = np.unique(np.stack([src[inter], dst[inter]], axis=1), axis=0)
    land = np.flatnonzero(table.land_fraction(level) > 0).astype(np.int64)
    return {
        "mesh": mesh,
        "mesh_key": mpath.stem,
        "table_key": tpath.stem,
        "crossings_key": cpath.stem,
        "lonlat": unit_to_lonlat(np.asarray(mesh.nodes)),
        "src": pairs[:, 0],
        "dst": pairs[:, 1],
        "land": land,
        "components": comp,
        "components_kind": components,
        "walk_key": walk_key,
        "arcs": arcs,
    }


def table_spec(inp: dict[str, Any], level: int, prm: Any, fields: dict[str, str]) -> dict[str, Any]:
    from eranshahr.sealevel.drift_arcs import DRIFT_TABLE_VERSION

    return {
        "kind": "p7-sea-drift-table",
        "version": DRIFT_TABLE_VERSION,
        "level": int(level),
        "mesh": inp["mesh_key"],
        "table": inp["table_key"],
        "crossings": inp["crossings_key"],
        "fields": fields,
        "ell_m": ELL,
        # T_L enters the key only when used, so the random-walk tables keep their keys
        "drift": {
            k: float(v)
            for k, v in vars(prm).items()
            if not (k in ("lagrangian_time_s", "midpoint") and not v)
        },
        "n_particles": N_PARTICLES,
        "wind": None,
        "seed": 0,
        # new inputs enter the key only when not the stage 1/2 ones, so the old tables
        # keep their keys (docs/p7-sea.md)
        **(
            {"components": "walk", "walk": inp["walk_key"]}
            if inp.get("components_kind", "s0") != "s0"
            else {}
        ),
    }


ALL_MONTHS = tuple(range(1, 13))


def table_months(months: list[int] | None) -> tuple[int, ...]:
    """``--months`` as a sorted tuple of distinct months 1-12 (none given: all 12)."""
    if not months:
        return ALL_MONTHS
    out = tuple(sorted(set(int(m) for m in months)))
    if len(out) != len(months) or not all(1 <= m <= 12 for m in out):
        raise SystemExit(f"--months must be distinct months 1-12, got {months}")
    return out


def check_cached(table: Any, level: int, src: np.ndarray, dst: np.ndarray,
                 months: tuple[int, ...]) -> None:  # fmt: skip
    """A cached drift table must be of the level, pairs, particles and months asked for
    (a table built before the months entered the key may hold fewer months)."""
    problems = []
    if table.level != level:
        problems.append(f"level {table.level}")
    if not (np.array_equal(table.src, src) and np.array_equal(table.dst, dst)):
        problems.append("other pairs")
    if table.n_particles != N_PARTICLES:
        problems.append(f"{table.n_particles} particles")
    built = table.spec.get("months")
    got = (tuple(int(m) for m in built) if built is not None
           else tuple(int(m) for m in np.unique(table.month)))  # fmt: skip
    if got != months:
        problems.append(f"months {got} (recorded: {built is not None}), asked {months}")
    if problems:
        raise SystemExit(f"cached table does not match the request: {', '.join(problems)}")


def cmd_table(paths: DataPaths, args: argparse.Namespace) -> None:
    from eranshahr.ocean.drift import DriftParams
    from eranshahr.sealevel.drift_arcs import DriftTable, build_drift_table

    level = int(args.level)
    wind, wind_file = era5_wind(paths) if args.alpha > 0 else (None, None)
    t0 = time.perf_counter()
    inp = table_inputs(paths, level, args.arcs, args.components)
    water = load_mask(paths, level)
    current, era, fields = era_currents(paths, level)
    prm = DriftParams(
        paddle_speed=args.vp,
        diffusivity=args.K,
        windage=args.alpha,
        lagrangian_time_s=args.TL * 86_400.0,
    )
    spec = table_spec(inp, level, prm, fields)
    spec["era_level"] = era
    if wind_file is not None:
        spec["wind"] = wind_file
    months = table_months(args.months)
    if months != ALL_MONTHS:
        spec["months"] = list(months)  # 12 months: as before (the old keys stay)
    out = products_dir(paths) / f"drift-{level}-{cache_key(spec)}.npz"
    src, dst = inp["src"], inp["dst"]
    if out.is_file() and args.limit is None:
        check_cached(DriftTable.load(out), level, src, dst, months)
        print(f"cached: {out}")
        return
    if args.limit is not None:
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(src), size=min(args.limit, len(src)), replace=False))
        src, dst = src[keep], dst[keep]
    print(f"inputs {time.perf_counter() - t0:.1f} s: {len(src)} pairs, era {era}", flush=True)
    key: tuple[str, ...] = (f"vp={args.vp:g}", f"alpha={args.alpha:g}", f"K={args.K:g}")
    if args.TL > 0:
        key = (*key, f"TL={args.TL:g}d")
    table, stats = build_drift_table(
        level, src, dst, inp["lonlat"], inp["land"], water, current, prm,
        n_particles=N_PARTICLES, months=months, key=key, spec={**spec, "months": list(months)},
        wind=wind,
        progress=(lambda s: print(s, flush=True)) if args.verbose else None,
    )  # fmt: skip
    stats.update(
        level=level,
        vp=args.vp,
        K=args.K,
        alpha=args.alpha,
        months=list(months),
        rows=len(table.node),
        rss_gb=_rss(),
        total_s=time.perf_counter() - t0,
    )
    if args.limit is None:
        table.save(out)
        stats["file"] = out.name
        stats["bytes"] = out.stat().st_size
    else:
        tmp = paths.cache_dir(REPORTS) / "tmp-size.npz"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        table.save(tmp)
        stats["bytes_sample"] = tmp.stat().st_size
        tmp.unlink()
    stats.update(summarise(table, inp["components"]))
    name = f"table-{level}-vp{args.vp:g}-K{args.K:g}" + ("-sample" if args.limit else "") + ".json"
    _report(paths, name, stats)


# the stage 1 trial (docs/p7-seafaring.md §17): the §10.2 grid, the §15 main noise
STAGE1_ALPHA = (0.0, 0.02, 0.04)
STAGE1_VP = (0.0, 0.25, 0.5)
STAGE1_SHARE = 0.1
STAGE1_BATCH = 1000
STAGE1_CHUNK = 100
STAGE1_ORDER_DEG = 5.0
STAGE1_REPORTS = "runs/p7-drift-stage1-r2"
"""The rerun after the crash of 2026-12-20 (§17.7); the first run's dir
``runs/p7-drift-stage1`` is kept as it is."""
STAGE1_FACE_TILES = 80
"""Face-flow tiles held at once (implementation setting, §17.7: memory; a 100-task chunk
touches about 40 tiles in 7 days)."""


def stage1_settings() -> list[tuple[Any, tuple[str, ...]]]:
    """The nine drift settings of stage 1: midpoint steps, no ``K`` (the noise replaces
    it), keyed by ``v_p``, ``alpha`` and ``curl``."""
    from eranshahr.ocean.drift import DriftParams

    return [
        (
            DriftParams(paddle_speed=vp, windage=al, midpoint=True),
            (f"vp={vp:g}", f"alpha={al:g}", "curl"),
        )
        for al in STAGE1_ALPHA
        for vp in STAGE1_VP
    ]


def stage1_pairs(n: int) -> np.ndarray:
    """10 % of the pairs, drawn as ``table --limit`` does (seed 0, sorted)."""
    return share_pairs(n, STAGE1_SHARE)


STAGE1_RAMP_TILES = 400
"""Coast-ramp tiles held at once in stage 1 (``TiledCoastRamp``'s default)."""
# stage 2 (docs/p7-seafaring.md §18): the owner's alpha*, v_p* (§17.9), all pairs, the
# four era levels, run on Modal
STAGE2_ALPHA = 0.02
STAGE2_VP = 0.25
STAGE2_LEVELS = (0, -50, -100, -120)
STAGE2_REPORTS = "runs/p7-drift-stage2"
STAGE2_RAMP_TILES = 100
"""Coast-ramp tiles held at once (implementation setting, §18.3: memory)."""
STAGE2_AREA_RTOL = 1e-9
"""The windows' area check (§18.2, §18.8): systems cached on arm64 read on x86_64 (the
largest difference measured on Modal at 0 m: 9.2e-12, from the sin of the 15" rows)."""


def stage2_settings() -> list[tuple[Any, tuple[str, ...]]]:
    """(alpha*, v_p*) and (alpha*, 0) (§16.1: the intended voyages and the accidental
    drift), as stage 1 builds them (midpoint steps, curl noise)."""
    from eranshahr.ocean.drift import DriftParams

    return [
        (
            DriftParams(paddle_speed=vp, windage=STAGE2_ALPHA, midpoint=True),
            (f"vp={vp:g}", f"alpha={STAGE2_ALPHA:g}", "curl"),
        )
        for vp in (STAGE2_VP, 0.0)
    ]


def share_pairs(n: int, share: float) -> np.ndarray:
    """A share of the pairs, drawn as ``table --limit`` does (seed 0, sorted); all of
    them for share 1."""
    if share >= 1.0:
        return np.arange(n)
    rng = np.random.default_rng(0)
    return np.sort(rng.choice(n, size=round(share * n), replace=False))


def cmd_stage1(
    paths: DataPaths,
    months: list[int],
    verbose: bool,
    reports: str | None = None,
    ramp_tiles: int | None = None,
    area_rtol: float | None = None,
) -> None:
    """Stage 1 (§17): level 0, the nine settings, 10 % of the pairs, the months given,
    one month at a time; per month and setting a table ``part-mMM-<i>.npz`` and the
    month's record ``part-mMM.json`` (written last) in :data:`STAGE1_REPORTS`. A month
    whose record exists is skipped (resume after an interruption: months are
    independent, so the tables equal those of one uninterrupted run). ``reports``,
    ``ramp_tiles`` and ``area_rtol`` (§18.3's check) default to stage 1's."""
    run_stage(
        paths, 0, months, stage1_settings(), STAGE1_SHARE, reports or STAGE1_REPORTS,
        ramp_tiles or STAGE1_RAMP_TILES, area_rtol, "", verbose,
    )  # fmt: skip


def cmd_stage2(
    paths: DataPaths,
    level: int,
    months: list[int],
    reports: str,
    share: float,
    verbose: bool,
    arcs: str = "time",
    components: str = "s0",
) -> None:
    """Stage 2 (§18): one level, the two settings, all pairs (``share`` < 1: smoke
    runs), the months given; tables ``part-L<level>-mMM-<i>.npz`` in ``reports``."""
    if level not in STAGE2_LEVELS:
        raise SystemExit(f"stage 2 levels are {STAGE2_LEVELS}")
    run_stage(
        paths, level, months, stage2_settings(), share, reports, STAGE2_RAMP_TILES,
        STAGE2_AREA_RTOL, f"L{level}-", verbose, arcs, components,
    )  # fmt: skip


def run_stage(
    paths: DataPaths,
    level: int,
    months: list[int],
    settings: list[tuple[Any, tuple[str, ...]]],
    share: float,
    reports: str,
    ramp_tiles: int,
    area_rtol: float | None,
    prefix: str,
    verbose: bool,
    arcs: str = "time",
    components: str = "s0",
) -> None:
    """The tables of ``settings`` at ``level`` for a share of the pairs, one month at a
    time (stage 1 and 2; months whose record exists are skipped)."""
    from eranshahr.core.rng import RngStreams
    from eranshahr.ocean.curlnoise import BandedCurlNoise, TiledCoastRamp
    from eranshahr.sealevel.drift_arcs import build_drift_tables
    from eranshahr.space.sphere import R_Q

    sig, ell_m, t_days = CURL_SETTINGS[0]
    t0 = time.perf_counter()
    out_dir = paths.cache_dir(reports)
    out_dir.mkdir(parents=True, exist_ok=True)
    inp = table_inputs(paths, level, arcs, components)
    keep = share_pairs(len(inp["src"]), share)
    src, dst = inp["src"][keep], inp["dst"][keep]
    water = load_mask(paths, level)
    ramp = TiledCoastRamp(water.water, water.d, ell_m, R_Q, max_tiles=ramp_tiles)
    current, info = era_face_tiles(paths, level, max_tiles=STAGE1_FACE_TILES, area_rtol=area_rtol)
    wind, wind_file = era5_wind(paths)
    streams = RngStreams(0)

    def noise(m: int, b: int) -> Any:
        rng = streams.stream("drift-curl", str(level), str(m), str(b))
        f = BandedCurlNoise.make(
            sig, ell_m, t_days * DAY_S, ramp, rng, radius=R_Q, realizations=N_PARTICLES
        )
        return f.ensemble

    print(f"inputs {time.perf_counter() - t0:.1f} s: {len(src)} pairs", flush=True)
    for m in months:
        tag = f"{prefix}m{m:02d}"
        rec = out_dir / f"part-{tag}.json"
        if rec.is_file():
            try:
                json.loads(rec.read_text())
                print(f"month {m}: done before, skipped", flush=True)
                continue
            except ValueError:
                pass  # cut off while written: redo the month
        tm = time.perf_counter()
        n_tiles = len(info["tile_s"])
        res = build_drift_tables(
            level, src, dst, inp["lonlat"], inp["land"], water, current, settings,
            n_particles=N_PARTICLES, months=(m,), wind=wind, noise=noise,
            batch_tasks=STAGE1_BATCH, chunk_tasks=STAGE1_CHUNK, order_deg=STAGE1_ORDER_DEG,
            progress=(lambda s: print(s, flush=True)) if verbose else None,
        )  # fmt: skip
        rep: dict[str, Any] = {
            "level": level, "months": [m], "pairs": len(src), "wind": wind_file,
            "noise": {"sigma_u": sig, "L_m": ell_m, "T_days": t_days},
            "era_level": info["era_level"], "tiles_built": len(info["tile_s"]) - n_tiles,
            "tile_s": float(np.sum(info["tile_s"][n_tiles:])),
            "ramp_tiles_built_so_far": ramp.builds, "chunk_tasks": STAGE1_CHUNK,
            "face_tiles_held": STAGE1_FACE_TILES, "rss_gb": _rss(),
            "month_s": time.perf_counter() - tm, "settings": [],
        }  # fmt: skip
        if ramp_tiles != STAGE1_RAMP_TILES or area_rtol is not None or share != STAGE1_SHARE:
            rep.update(ramp_tiles_held=ramp_tiles, area_rtol=area_rtol, share=share)
        if arcs != "time" or components != "s0":
            rep.update(arcs=arcs, components=components)
        for i, ((_prm, key), (table, stats)) in enumerate(zip(settings, res, strict=True)):
            table.save(out_dir / f"part-{tag}-{i}.npz")
            rep["settings"].append({"key": list(key), **stats})
        _report_to(paths, reports, f"part-{tag}.json", rep)


def cmd_stage1_merge(paths: DataPaths, tags: list[str]) -> None:
    """Merge the parts of stage 1 and summarise each setting (§17.3)."""
    from eranshahr.sealevel.drift_arcs import DriftTable

    out_dir = paths.cache_dir(STAGE1_REPORTS)
    inp = table_inputs(paths, 0)
    keep = stage1_pairs(len(inp["src"]))
    rows: list[dict[str, Any]] = []
    for i, (_prm, key) in enumerate(stage1_settings()):
        parts = [DriftTable.load(out_dir / f"part-{t}-{i}.npz") for t in tags]
        table = merge_parts(
            parts, inp["src"][keep], inp["dst"][keep], 0, [int(t[1:]) for t in tags]
        )
        table.save(out_dir / f"table-{i}.npz")
        rows.append({"key": list(key), **summarise(table, inp["components"])})
    _report_to(paths, STAGE1_REPORTS, "summary.json", {"settings": rows})


def cmd_stage2_merge(
    paths: DataPaths,
    sources: list[Path],
    reports: str,
    arcs: str = "time",
    components: str = "s0",
) -> None:
    """Merge stage 2's parts (``part-L<level>-mMM-<i>.npz``, searched under the run
    dirs ``sources``) into one table per level and setting, all twelve months each, in
    ``reports``; summarise each (§17.3's measures)."""
    from eranshahr.sealevel.drift_arcs import DriftTable

    out_dir = paths.cache_dir(reports)
    out_dir.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    for d in sources:
        for f in sorted(Path(d).rglob("part-L*-m*-*.npz")):
            if f.name in found:
                raise ValueError(f"{f.name} in {found[f.name]} and {f}")
            found[f.name] = f
    rows: list[dict[str, Any]] = []
    for level in STAGE2_LEVELS:
        inp = table_inputs(paths, level, arcs, components)
        for i, (_prm, key) in enumerate(stage2_settings()):
            names = [f"part-L{level}-m{m:02d}-{i}.npz" for m in range(1, 13)]
            missing = [n for n in names if n not in found]
            if missing:
                raise ValueError(f"level {level}: missing {missing}")
            table = merge_parts([DriftTable.load(found[n]) for n in names], inp["src"],
                                inp["dst"], level, list(range(1, 13)))  # fmt: skip
            table.save(out_dir / f"table-L{level}-{i}.npz")
            rows.append({"level": level, "key": list(key), **summarise(table, inp["components"])})
    _report_to(paths, reports, "summary.json",
               {"settings": rows, "sources": [str(d) for d in sources], "arcs": arcs,
                "components": components})  # fmt: skip


def merge_parts(
    parts: list[Any], src: np.ndarray, dst: np.ndarray, level: int, months: list[int]
) -> Any:
    """One table from per-month parts of the same pairs: part ``k`` must be of
    ``level``, the pairs ``(src, dst)`` (sources **and** targets), ``N_PARTICLES``
    particles and hold no month but ``months[k]`` (``docs/p7-sea.md``); anything else
    stops the merge."""
    from eranshahr.sealevel.drift_arcs import DriftTable

    if len(parts) != len(months) or len(set(months)) != len(months):
        raise ValueError(f"{len(parts)} parts for the months {months}")
    for k, (p, m) in enumerate(zip(parts, months, strict=True)):
        bad = []
        if p.level != level:
            bad.append(f"level {p.level} != {level}")
        if not np.array_equal(p.src, src):
            bad.append("sources differ")
        if not np.array_equal(p.dst, dst):
            bad.append("targets differ")
        if p.n_particles != N_PARTICLES:
            bad.append(f"{p.n_particles} particles != {N_PARTICLES}")
        got = set(np.unique(p.month).tolist())
        if not got <= {m}:
            bad.append(f"months {sorted(got)} in the part of month {m}")
        if bad:
            raise ValueError(f"part {k} (month {m}): {'; '.join(bad)}")
    a = parts[0]
    cols = {
        c: np.concatenate([getattr(p, c) for p in parts])
        for c in ("pair", "month", "node", "n2", "n4", "n7", "hours4")
    }
    order = np.lexsort((cols["node"], cols["month"], cols["pair"]))
    c = {k: v[order] for k, v in cols.items()}
    return DriftTable(
        a.level, a.src, a.dst, c["pair"], c["month"], c["node"], c["n2"], c["n4"],
        c["n7"], c["hours4"], a.n_particles, {},
    )  # fmt: skip


def summarise(table: Any, comp: np.ndarray) -> dict[str, Any]:
    """Shares of particles (over all pairs and months) landing on the target's component,
    on another component, back home, lost; within 2, 4 and 7 days; and per pair the best
    month's share on the target's component within 4 days (quantiles)."""
    n_tasks_pairs = len(table.src)
    out: dict[str, Any] = {}
    pr = table.pair.astype(np.int64)
    node = table.node.astype(np.int64)
    tgt = comp[table.dst[pr]] == comp[node]
    home = comp[table.src[pr]] == comp[node]
    months = np.unique(table.month).size or 1
    total = float(n_tasks_pairs * months * table.n_particles)
    for name, cnt in (("2d", table.n2), ("4d", table.n4), ("7d", table.n7)):
        c = cnt.astype(np.float64)
        out[f"target_{name}"] = float(c[tgt].sum() / total)
        out[f"home_{name}"] = float(c[home].sum() / total)
        out[f"other_{name}"] = float(c[~tgt & ~home].sum() / total)
        out[f"lost_{name}"] = (
            1.0 - out[f"target_{name}"] - out[f"home_{name}"] - out[f"other_{name}"]
        )
    code = pr * 13 + table.month.astype(np.int64)
    per = np.bincount(code, weights=np.where(tgt, table.n4.astype(float), 0.0),
                      minlength=n_tasks_pairs * 13).reshape(n_tasks_pairs, 13)  # fmt: skip
    best = per.max(axis=1) / table.n_particles
    out["best_month_target_4d_quantiles"] = {
        q: float(np.quantile(best, float(q))) for q in ("0.1", "0.25", "0.5", "0.75", "0.9")
    }
    out["pairs_best_target_4d_ge_0.5"] = int((best >= 0.5).sum())
    out["pairs_best_target_4d_gt_0"] = int((best > 0).sum())
    out["pairs"] = n_tasks_pairs
    out["split_best_month_4d"] = split_tally(per[:, 1:].astype(np.int64), table.n_particles)
    return out


SPLITS = 60
SPLIT_SEED = 13


def split_tally(
    target: np.ndarray, n_particles: int, splits: int = SPLITS, seed: int = SPLIT_SEED
) -> dict[str, Any]:
    """The best month chosen and judged on different particles (``docs/p7-sea.md``):
    per pair and month the ``target`` particles of ``n_particles`` (``(pairs, 12)``) are
    split at random into two halves (hypergeometric: half the particles, without
    replacement); the month with the most target particles in the first half is chosen
    (ties: the earliest) and its share in the second half is the held-out share. Means
    over ``splits`` splits (``numpy`` generator ``seed``): the selection-half and
    held-out shares averaged over all pairs and over the pairs with any target particle
    in some month, and the pairs with a held-out share of at least 0.5."""
    rng = np.random.default_rng(seed)
    half = n_particles // 2
    t = np.asarray(target, dtype=np.int64)
    reached = t.sum(axis=1) > 0
    acc = {"select": 0.0, "held_out": 0.0, "select_reached": 0.0, "held_out_reached": 0.0,
           "pairs_held_out_ge_0.5": 0.0}  # fmt: skip
    rows = np.arange(len(t))
    for _ in range(splits):
        a = rng.hypergeometric(t, n_particles - t, half)
        m = np.argmax(a, axis=1)
        sel = a[rows, m] / half
        held = (t[rows, m] - a[rows, m]) / (n_particles - half)
        acc["select"] += float(sel.mean()) if len(t) else 0.0
        acc["held_out"] += float(held.mean()) if len(t) else 0.0
        acc["select_reached"] += float(sel[reached].mean()) if reached.any() else 0.0
        acc["held_out_reached"] += float(held[reached].mean()) if reached.any() else 0.0
        acc["pairs_held_out_ge_0.5"] += float((held >= 0.5).sum())
    out: dict[str, Any] = {k: v / splits for k, v in acc.items()}
    full = t.max(axis=1) / n_particles
    out.update(best_same_particles=float(full.mean()) if len(t) else 0.0,
               best_same_particles_reached=float(full[reached].mean()) if reached.any() else 0.0,
               pairs_reached=int(reached.sum()), splits=splits, seed=seed)  # fmt: skip
    return out


# ---------------------------------------------------------------------- drifters


def _box_cells(mask: Any, box: tuple[float, float, float, float]) -> tuple[np.ndarray, ...]:
    """Lon/lat of the land cells (0 m mask) inside ``box``."""
    w, s, e, n = box
    d = mask.d
    c0, c1 = int((w - mask.west) / d), int((e - mask.west) / d)
    r0, r1 = int((s - mask.south) / d), int((n - mask.south) / d)
    sub = ~mask.water[r0:r1, c0:c1]
    rr, cc = np.nonzero(sub)
    return mask.west + (c0 + cc + 0.5) * d, mask.south + (r0 + rr + 0.5) * d


def _tree(lon: np.ndarray, lat: np.ndarray) -> Any:
    from scipy.spatial import cKDTree

    return cKDTree(unit_vectors(lon, lat))


def unit_vectors(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Unit vectors of (lon, lat) on the sphere (the tracker's plain spherical frame)."""
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def cmd_drifter(
    paths: DataPaths,
    ks: list[float],
    tls_days: list[float] | None = None,
    crossing: str = "edge",
    reports: str = REPORTS,
    name: str = "drifter.json",
    field_kind: str = "cells",
    curl: bool = False,
) -> None:
    """The comparison with Kaifu et al. 2020 (docs/p7-seafaring.md §10.3; random flight
    and the crossing definitions §12). ``tls_days`` None: the random walk with each ``K``
    (the first comparison, unchanged); else the random flight with every (``K``, ``T_L``).
    ``crossing``: one of :data:`eranshahr.ocean.drifter_check.CROSSING_DEFINITIONS`.
    ``field_kind``: ``"cells"`` (the 15' cell values, bilinear: the first comparisons) or
    ``"faces"`` (the particles read the fine face flow, §14; the 15' cell field still
    gives the ``edge``/``core`` rows and the speed diagnostic). ``curl``: the curl-noise
    turbulence of §15 with each of :data:`CURL_SETTINGS` (``ks``/``tls_days`` unused),
    explicit midpoint steps of the total velocity."""
    from eranshahr.core.rng import RngStreams
    from eranshahr.ocean.curlnoise import CurlNoise, coast_ramp
    from eranshahr.ocean.drift import OUStep, destination
    from eranshahr.ocean.drifter_check import (
        CROSSING_DEFINITIONS,
        kuroshio_rows,
        offshore_of_core,
        offshore_of_edge,
        offshore_of_line,
    )
    from eranshahr.space.sphere import R_Q

    if crossing not in CROSSING_DEFINITIONS:
        raise SystemExit(f"--crossing must be one of {CROSSING_DEFINITIONS}")
    t0 = time.perf_counter()
    mask = load_mask(paths, 0)
    current, era, fields = era_currents(paths, 0.0)
    if field_kind not in ("cells", "faces"):
        raise SystemExit("--field must be cells or faces")
    faces, face_info = era_face_flows(paths, 0.0) if field_kind == "faces" else (None, None)
    # release cells: 0 m water within 10 km of Taiwan's land, east of its centre
    tw_lon, tw_lat = _box_cells(mask, TAIWAN_BOX)
    keep = (tw_lat > 21.85) & (tw_lat < 25.35)
    tw = _tree(tw_lon[keep], tw_lat[keep])
    w, s, e, n = TAIWAN_BOX
    d = mask.d
    c0, c1 = int((w - mask.west) / d), int((e - mask.west) / d)
    r0, r1 = int((s - mask.south) / d), int((n - mask.south) / d)
    rr, cc = np.nonzero(mask.water[r0:r1, c0:c1])
    wl = mask.west + (c0 + cc + 0.5) * d
    wa = mask.south + (r0 + rr + 0.5) * d
    dist, _ = tw.query(unit_vectors(wl, wa))
    near = (dist * R_Q <= RELEASE_M) & (wl > TAIWAN_CENTRE_LON)
    rel_lon, rel_lat = wl[near], wa[near]
    # islands to approach
    cs = [_box_cells(mask, b) for b in SOUTH_CENTRAL]
    cs_tree = _tree(np.concatenate([c[0] for c in cs]), np.concatenate([c[1] for c in cs]))
    nl, na = _box_cells(mask, NORTH[0])
    n_tree = _tree(nl, na)
    print(f"release cells {len(rel_lon)}, CS land cells {cs_tree.n}, N {n_tree.n}", flush=True)
    results: dict[str, Any] = {}
    streams = RngStreams(0)
    steps = int(DRIFTER_DAYS * 24)
    dt = 3600.0
    tl_list: list[float | None] = [None] if tls_days is None else list(tls_days)
    settings: list[tuple[float, float | None, tuple[float, float, float] | None]] = (
        [(k, tl, None) for k in ks for tl in tl_list]
        if not curl
        else [(0.0, None, cv) for cv in CURL_SETTINGS]
    )
    ramps: dict[float, Any] = {}
    curl_info: dict[str, Any] = {}
    if curl:
        fw, fs, fe, fn = FACE_BOX
        rc0, rc1 = round((fw - mask.west) / mask.d), round((fe - mask.west) / mask.d)
        rr0, rr1 = round((fs - mask.south) / mask.d), round((fn - mask.south) / mask.d)
        sub = mask.water[rr0:rr1, rc0:rc1]
        for _sig, ell_m, _t in CURL_SETTINGS:
            if ell_m not in ramps:
                ta = time.perf_counter()
                ramps[ell_m] = coast_ramp(sub, fw, fs, mask.d, ell_m, R_Q)
                curl_info.setdefault("ramp_s", {})[f"{ell_m:g}"] = time.perf_counter() - ta
        per = DRIFTER_PER_MONTH // CURL_REALIZATIONS
        real = np.arange(DRIFTER_PER_MONTH) // per
    core_speed: dict[int, float] = {}
    for k_diff, tl_days, cv in settings:
        if cv is not None:
            label = f"sigma={cv[0]:.4g},L={cv[1] / 1e3:.4g}km,T={cv[2]:g}d"
        elif tl_days is None:
            label = f"{k_diff:g}"
        else:
            label = f"K={k_diff:g},TL={tl_days:g}d"
        tallies = {"carried": 0, "crossed": 0, "approach_cs": 0, "approach_n": 0, "n": 0,
                   "landed": 0}  # fmt: skip
        if tl_days is not None or cv is not None:
            tallies.update(landed_6h=0, landed_1d=0)
        for m in range(1, 13):
            cur = current(m)
            rows = kuroshio_rows(cur.u, cur.v, KUROSHIO_BOX, KUROSHIO_SPEED)
            flow = cur if faces is None else faces(m)
            if face_info is not None and m not in face_info.setdefault("release", {}):
                # diagnostic: release cells off the face flow's water, and in > 0.5 m/s
                _u, _v, st = flow.flow.velocity(rel_lon, rel_lat)
                fu, fv = flow(rel_lon, rel_lat, 0.0)
                cu, cvv = cur(rel_lon, rel_lat, 0.0)
                face_info["release"][m] = {
                    "not_water": float(np.mean(st != 1)),
                    "fast_faces": float(np.mean(np.hypot(fu, fv) > KUROSHIO_SPEED)),
                    "fast_cells": float(np.mean(np.hypot(cu, cvv) > KUROSHIO_SPEED)),
                }
            if m not in core_speed:
                # diagnostic: the month's fastest cell off east Taiwan (22-25°N, 121-123°E)
                sp = np.hypot(np.nan_to_num(cur.u), np.nan_to_num(cur.v))
                ra, rb = int((22 + 90) / 0.25), int((25 + 90) / 0.25)
                ca, cb = int((121 + 180) / 0.25), int((123 + 180) / 0.25)
                core_speed[m] = float(sp[ra:rb, ca:cb].max())
            flight = tl_days is not None and k_diff > 0
            if cv is not None:
                # the release points of the §12.8/§14 main setting, then the noise
                # realizations: the same for every curl setting
                rng = streams.stream("drifter-flight", "K=5000", "TL=2.5", str(m))
            elif tl_days is None:
                rng = streams.stream("drifter", f"K={k_diff:g}", str(m))
            else:
                rng = streams.stream("drifter-flight", f"K={k_diff:g}", f"TL={tl_days:g}", str(m))
            pick = rng.integers(len(rel_lon), size=DRIFTER_PER_MONTH)
            lon = rel_lon[pick].copy()
            lat = rel_lat[pick].copy()
            if cv is not None:
                fields_n = [
                    CurlNoise.make(
                        cv[0],
                        cv[1],
                        cv[2] * DAY_S,
                        ramps[cv[1]],
                        rng,
                        lat0=CURL_LAT0,
                        lon0=127.0,
                        radius=R_Q,
                    )
                    for _ in range(CURL_REALIZATIONS)
                ]

                def turb(
                    lo: Any, la: Any, t: float, ids: Any, fn: list[Any] = fields_n
                ) -> tuple[Any, Any]:
                    ue = np.zeros(len(ids))
                    un = np.zeros(len(ids))
                    for j in np.unique(real[ids]):
                        sel = real[ids] == j
                        ue[sel], un[sel] = fn[j](lo[sel], la[sel], t)
                    return ue, un
            elif tl_days is None:
                noise = rng.standard_normal((steps, DRIFTER_PER_MONTH, 2))
                sig = np.sqrt(2 * k_diff * dt)
            else:
                init = rng.standard_normal((DRIFTER_PER_MONTH, 2))
                noise = rng.standard_normal((steps, DRIFTER_PER_MONTH, 4))
                if flight:
                    assert tl_days is not None
                    sigma2 = k_diff / (tl_days * DAY_S)
                    ou = OUStep.make(dt, tl_days * DAY_S, sigma2)
                    u_turb = np.sqrt(sigma2) * init
            alive = np.ones(DRIFTER_PER_MONTH, bool)
            carried = np.zeros(DRIFTER_PER_MONTH, bool)
            crossed = np.zeros(DRIFTER_PER_MONTH, bool)
            app_cs = np.zeros(DRIFTER_PER_MONTH, bool)
            app_n = np.zeros(DRIFTER_PER_MONTH, bool)
            landed = np.zeros(DRIFTER_PER_MONTH, bool)
            t_land = np.full(DRIFTER_PER_MONTH, np.inf)
            for st in range(steps + 1):
                # observe the current positions (all particles, landed ones stay put)
                uu, vv = flow(lon, lat, 0.0)
                carried |= np.hypot(uu, vv) > KUROSHIO_SPEED
                if crossing == "edge":
                    off = offshore_of_edge(lon, lat, rows)
                elif crossing == "line":
                    off = offshore_of_line(lon, lat)
                else:
                    off = offshore_of_core(lon, lat, rows, CORE_OFFSET_M)
                crossed |= carried & off
                uvec = unit_vectors(lon, lat)
                app_cs |= cs_tree.query(uvec)[0] * R_Q <= APPROACH_M
                app_n |= n_tree.query(uvec)[0] * R_Q <= APPROACH_M
                if st == steps:
                    break
                idx = np.flatnonzero(alive)
                if not len(idx):
                    break
                if cv is not None:
                    # explicit midpoint step of the mean flow plus the noise
                    tn = st * dt
                    ue, un = turb(lon[idx], lat[idx], tn, idx)
                    u1, v1 = uu[idx] + ue, vv[idx] + un
                    hx, hy = destination(lon[idx], lat[idx], 0.5 * u1 * dt, 0.5 * v1 * dt, R_Q)
                    um, vm = flow(hx, hy, 0.0)
                    ue, un = turb(hx, hy, tn + 0.5 * dt, idx)
                    de = (um + ue) * dt
                    dn = (vm + un) * dt
                elif tl_days is None:
                    de = uu[idx] * dt + sig * noise[st, idx, 0]
                    dn = vv[idx] * dt + sig * noise[st, idx, 1]
                elif flight:
                    ue, ye = ou.advance(u_turb[idx, 0], noise[st, idx, 0], noise[st, idx, 2])
                    un, yn = ou.advance(u_turb[idx, 1], noise[st, idx, 1], noise[st, idx, 3])
                    u_turb[idx, 0] = ue
                    u_turb[idx, 1] = un
                    de = uu[idx] * dt + ye
                    dn = vv[idx] * dt + yn
                else:
                    de = uu[idx] * dt
                    dn = vv[idx] * dt
                mx, my = destination(lon[idx], lat[idx], 0.5 * de, 0.5 * dn, R_Q)
                ex, ey = destination(lon[idx], lat[idx], de, dn, R_Q)
                mid_land = ~mask(mx, my)
                end_land = ~mid_land & ~mask(ex, ey)
                lon[idx] = np.where(mid_land, mx, ex)
                lat[idx] = np.where(mid_land, my, ey)
                hit = mid_land | end_land
                landed[idx[hit]] = True
                alive[idx[hit]] = False
                t_land[idx[hit]] = st * dt + np.where(mid_land[hit], 0.5 * dt, dt)
            tallies["n"] += DRIFTER_PER_MONTH
            tallies["carried"] += int(carried.sum())
            tallies["crossed"] += int((crossed & carried).sum())
            tallies["approach_cs"] += int((app_cs & carried).sum())
            tallies["approach_n"] += int((app_n & carried).sum())
            tallies["landed"] += int(landed.sum())
            if tl_days is not None or cv is not None:
                tallies["landed_6h"] += int((t_land <= 6 * 3600.0).sum())
                tallies["landed_1d"] += int((t_land <= DAY_S).sum())
        c = max(tallies["carried"], 1)
        shares = {q: tallies[q] / c for q in ("crossed", "approach_cs", "approach_n")}
        within = {q: bool(KAIFU[q] / TOLERANCE <= shares[q] <= KAIFU[q] * TOLERANCE) for q in KAIFU}
        results[label] = {
            "tallies": tallies,
            "shares": shares,
            "within_factor_3": within,
            "passes": all(within.values()),
        }
        if tl_days is not None:
            results[label]["sigma_u_m_s"] = float(np.sqrt(k_diff / (tl_days * DAY_S)))
        if cv is not None:
            results[label]["curl"] = {
                "sigma_u_m_s": cv[0],
                "L_m": cv[1],
                "T_days": cv[2],
                "K_equiv_m2_s": cv[0] ** 2 * cv[2] * DAY_S,
            }
        print(f"{label}: {json.dumps(results[label])}", flush=True)
    out = {
        "observed": KAIFU,
        "tolerance_factor": TOLERANCE,
        "era_level": era,
        "fields": fields,
        "release_cells": len(rel_lon),
        "per_month": DRIFTER_PER_MONTH,
        "days": DRIFTER_DAYS,
        "results": results,
        "seconds": time.perf_counter() - t0,
        "note": "alpha 0, v_p 0, step 1 h, the 0 m era field (ell 200 km); the step is the "
        "tracker's (eranshahr.ocean.drift), observed every hour",
    }
    if tls_days is not None:
        out["model"] = "random flight (OU velocity, exact steps; docs/p7-seafaring.md §12)"
        out["crossing"] = crossing
        out["core_offset_m"] = CORE_OFFSET_M if crossing == "core" else None
        out["main"] = {"K": K_MAIN, "TL_days": TL_MAIN_DAYS}
        out["field_max_speed_east_taiwan"] = core_speed
    elif crossing != "edge":
        out["crossing"] = crossing
    if curl:
        out["model"] = "curl noise (improved Perlin, coast ramp; docs/p7-seafaring.md §15)"
        out["crossing"] = crossing
        out["core_offset_m"] = CORE_OFFSET_M if crossing == "core" else None
        main = CURL_SETTINGS[0]
        out["main"] = {"sigma_u_m_s": main[0], "L_m": main[1], "T_days": main[2]}
        out["curl"] = {
            **curl_info,
            "realizations_per_month": CURL_REALIZATIONS,
            "lat0": CURL_LAT0,
            "ramp_width": "L",
            "steps": "explicit midpoint, 1 h",
        }
        out["field_max_speed_east_taiwan"] = core_speed
    if face_info is not None:
        out["field"] = "faces (fine Raviart-Thomas face flow, docs/p7-seafaring.md §14)"
        out["face_flow"] = face_info
    _report_to(paths, reports, name, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("masks")
    m.add_argument("--levels", type=int, nargs="+", default=[0, -50, -100, -120])
    t = sub.add_parser("table")
    t.add_argument("--level", type=int, required=True)
    t.add_argument("--vp", type=float, default=0.0)
    t.add_argument("--alpha", type=float, default=0.0)
    t.add_argument("--K", type=float, default=K_MAIN)
    t.add_argument("--TL", type=float, default=0.0, help="random flight T_L (days); 0: walk")
    t.add_argument("--months", type=int, nargs="*")
    t.add_argument("--limit", type=int, default=None, help="a random sample of pairs (timing)")
    t.add_argument("--arcs", default="time", help="crossing product (p7_land cap)")
    t.add_argument("--components", choices=COMPONENTS, default="s0")
    t.add_argument("--verbose", action="store_true")
    s1 = sub.add_parser("stage1", help="stage 1 of the drift tables (§17)")
    s1.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    s1.add_argument("--verbose", action="store_true")
    s1.add_argument("--reports", default=None, help="§18.3's check: another run dir")
    s1.add_argument("--ramp-tiles", type=int, default=None)
    s1.add_argument("--area-rtol", type=float, default=None)
    s2 = sub.add_parser("stage2", help="stage 2 of the drift tables (§18)")
    s2.add_argument("--level", type=int, required=True)
    s2.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    s2.add_argument("--reports", default=STAGE2_REPORTS)
    s2.add_argument("--share", type=float, default=1.0, help="smoke runs: a share of pairs")
    s2.add_argument("--verbose", action="store_true")
    s2.add_argument("--arcs", default="time", help="crossing product (p7_land cap)")
    s2.add_argument("--components", choices=COMPONENTS, default="s0")
    s2m = sub.add_parser("stage2-merge")
    s2m.add_argument("--from", dest="sources", type=Path, nargs="+", required=True)
    s2m.add_argument("--reports", required=True)
    s2m.add_argument("--arcs", default="time", help="crossing product (p7_land cap)")
    s2m.add_argument("--components", choices=COMPONENTS, default="s0")
    s1m = sub.add_parser("stage1-merge")
    s1m.add_argument("--tags", nargs="+", default=[f"m{m:02d}" for m in range(1, 13)])
    d = sub.add_parser("drifter")
    d.add_argument("--K", type=float, nargs="+", default=[0.0, 2000.0, 5000.0, 15000.0])
    d.add_argument(
        "--TL",
        type=float,
        nargs="+",
        default=None,
        help="random flight: Lagrangian time scales (days); omit for the random walk",
    )
    d.add_argument("--crossing", default="edge", help="edge (first comparison), line or core")
    d.add_argument("--reports", default=REPORTS, help="report directory under data/cache")
    d.add_argument("--name", default="drifter.json")
    d.add_argument("--field", default="cells", help="cells (15' values) or faces (§14)")
    d.add_argument("--curl", action="store_true", help="curl-noise turbulence (§15)")
    args = ap.parse_args()
    paths = DataPaths.default()
    if args.cmd == "masks":
        cmd_masks(paths, args.levels)
    elif args.cmd == "table":
        cmd_table(paths, args)
    elif args.cmd == "stage1":
        cmd_stage1(paths, args.months, args.verbose, args.reports, args.ramp_tiles,
                   args.area_rtol)  # fmt: skip
    elif args.cmd == "stage2":
        cmd_stage2(paths, args.level, args.months, args.reports, args.share, args.verbose,
                   args.arcs, args.components)  # fmt: skip
    elif args.cmd == "stage2-merge":
        cmd_stage2_merge(paths, args.sources, args.reports, args.arcs, args.components)
    elif args.cmd == "stage1-merge":
        cmd_stage1_merge(paths, args.tags)
    elif args.cmd == "drifter":
        cmd_drifter(
            paths, args.K, args.TL, args.crossing, args.reports, args.name, args.field, args.curl
        )


if __name__ == "__main__":
    main()
