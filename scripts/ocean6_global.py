"""A global 15' correction, built tile by tile from ETOPO 2022 15" (owner approval
2026-12-18, task 3): time and memory.

    uv run python scripts/ocean6_global.py [--levels 0 -120] [--solve-level 0]
        [--work /Volumes/Transcend/eranshahr-data/work/ocean6-global]
        [--out data/cache/runs/ocean6-global] [--workers 3]

Phases (each tile is one ETOPO 15" tile, 3600 x 3600 fine cells; 288 tiles):

A. per tile and level: the below-level mask, its labels and edge labels
   (:func:`~eranshahr.ocean.tiles.label_tile`);
B. the labels joined across tile edges and the antimeridian
   (:func:`~eranshahr.ocean.tiles.join_tiles`) from an open-ocean seed in the central
   Pacific; per tile the sea mask (re-labelled: labels are deterministic), written
   bit-packed to ``--work`` (the external drive; ~1.6 MB per tile and level);
C. the coarse system at 15' (factor 60, periodic in longitude) and the reference and
   coast terms (GLORYS12V1 15.81 m, global layer, month-1 valid cells, longitudes
   wrapped), in sub-tiles of 20 x 20 computation cells with a halo of one;
D. the coarse problem: :class:`~eranshahr.ocean.tiles.TiledReference`, then for
   ell = 50, 200, 500 km the factorisation of the matrix of the resolved components and
   the solutions of months 1 and 8; the relative residual ``|A phi - b| / |b|``.

Times, sizes and peak memory (each worker's and the main process's) go to ``--out``
(``data/cache``, not committed; contains modified Copernicus Marine Service
information); the 15' solutions are not kept.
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
import rasterio  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.sources.etopo import Etopo2022, tile_name  # noqa: E402
from eranshahr.data.sources.glorys import GLORYS_SUBSETS, read_currents  # noqa: E402
from eranshahr.ocean.tiles import (  # noqa: E402
    ReferenceSampler,
    TiledReference,
    assemble,
    build_tile_part,
    join_tiles,
    label_tile,
    resolved_matrix,
)
from eranshahr.ocean.watergrid import SphericalGeometry  # noqa: E402

FINE = 1.0 / 240.0
NT = 3600  # fine cells per ETOPO tile side
TROWS, TCOLS = 12, 24
FACTOR = 60
SUB = 20  # computation cells per sub-tile side
SHAPE = (TROWS * NT, TCOLS * NT)
SEED = (-150.0, 0.0)  # central Pacific
ELLS_KM = (50.0, 200.0, 500.0)
MONTHS = (1, 8)
GEO = SphericalGeometry(-180.0, -90.0, FINE, FINE)


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def _tile_path(tr: int, tc: int) -> Path:
    """ETOPO tile of tile row ``tr`` (from the south) and column ``tc`` (from 180 W)."""
    name = tile_name(-180 + 15 * tc, -90 + 15 * (tr + 1))
    src = Etopo2022()
    return src.locate(DataPaths.default(), src.filename(name))


def _elevation(tr: int, tc: int) -> np.ndarray:
    with rasterio.open(_tile_path(tr, tc)) as ds:
        if ds.width != NT or ds.height != NT:
            raise ValueError(f"unexpected tile size {ds.width} x {ds.height}")
        t = ds.transform
        if abs(t.c - (-180 + 15 * tc)) > 1e-9 or abs(t.f - (-90 + 15 * (tr + 1))) > 1e-9:
            raise ValueError(f"tile ({tr}, {tc}) is not where expected: {t}")
        z = ds.read(1)[::-1]  # rows northward
        nd = ds.nodata
    z = z.astype(np.float32, copy=False)
    if nd is not None:
        z = np.where(z == nd, np.nan, z)
    out: np.ndarray = z
    return out


def phase_a(args: tuple[int, int, tuple[float, ...]]) -> dict[str, Any]:
    tr, tc, levels = args
    t = time.perf_counter()
    z = _elevation(tr, tc)
    out: dict[str, Any] = {"tile": (tr, tc), "edges": {}}
    for lv in levels:
        _lab, e = label_tile(np.isfinite(z) & (z < lv))
        out["edges"][lv] = e
        if tr == int((SEED[1] + 90) // 15) and tc == int((SEED[0] + 180) // 15):
            j = int((SEED[1] - (-90 + 15 * tr)) / FINE)
            i = int((SEED[0] - (-180 + 15 * tc)) / FINE)
            out.setdefault("seed", {})[lv] = int(_lab[j, i])
    out["seconds"] = time.perf_counter() - t
    out["rss_gb"] = _rss()
    return out


def _mask_file(work: Path, lv: float, tr: int, tc: int) -> Path:
    return work / f"sea_{int(lv)}" / f"r{tr:02d}c{tc:02d}.npy"


def phase_b(args: tuple[int, int, dict[float, np.ndarray], str]) -> dict[str, Any]:
    tr, tc, sea_labels, work = args
    t = time.perf_counter()
    z = _elevation(tr, tc)
    counts = {}
    for lv, lab_sea in sea_labels.items():
        lab, _e = label_tile(np.isfinite(z) & (z < lv))
        sea = lab_sea[lab]
        p = _mask_file(Path(work), lv, tr, tc)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, np.packbits(sea, axis=None))
        counts[lv] = int(sea.sum())
    return {"tile": (tr, tc), "sea_cells": counts, "seconds": time.perf_counter() - t}


class _Masks:
    """Fine windows of the written sea masks (a few tiles cached)."""

    def __init__(self, work: Path, lv: float) -> None:
        self.work, self.lv = work, lv
        self.cache: dict[tuple[int, int], np.ndarray] = {}

    def tile(self, tr: int, tc: int) -> np.ndarray:
        key = (tr, tc)
        if key not in self.cache:
            if len(self.cache) > 12:
                self.cache.pop(next(iter(self.cache)))
            bits = np.load(_mask_file(self.work, self.lv, tr, tc))
            self.cache[key] = np.unpackbits(bits, count=NT * NT).reshape(NT, NT).astype(bool)
        return self.cache[key]

    def __call__(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        out = np.zeros((r1 - r0, c1 - c0), dtype=bool)
        for tr in range(r0 // NT, (r1 - 1) // NT + 1):
            for tc in range(c0 // NT, (c1 - 1) // NT + 1):
                a0, a1 = max(r0, tr * NT), min(r1, (tr + 1) * NT)
                b0, b1 = max(c0, tc * NT), min(c1, (tc + 1) * NT)
                out[a0 - r0 : a1 - r0, b0 - c0 : b1 - c0] = self.tile(tr, tc)[
                    a0 - tr * NT : a1 - tr * NT, b0 - tc * NT : b1 - tc * NT
                ]
        return out


_SAMPLER: ReferenceSampler | None = None


def _init(sampler: ReferenceSampler) -> None:
    global _SAMPLER
    _SAMPLER = sampler


def phase_c(args: tuple[int, int, float, str]) -> dict[str, Any]:
    tr, tc, lv, work = args
    t = time.perf_counter()
    sea, modern = _Masks(Path(work), lv), _Masks(Path(work), 0.0)
    per = NT // FACTOR
    parts = []
    for r0 in range(tr * per, (tr + 1) * per, SUB):
        for c0 in range(tc * per, (tc + 1) * per, SUB):
            parts.append(
                build_tile_part(
                    sea,
                    SHAPE,
                    GEO,
                    FACTOR,
                    (r0, r0 + SUB, c0, c0 + SUB),
                    periodic_x=True,
                    read_modern=modern,
                    reference=_SAMPLER,
                )
            )
    return {"tile": (tr, tc), "parts": parts, "seconds": time.perf_counter() - t, "rss_gb": _rss()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=float, nargs="+", default=[0.0, -120.0])
    ap.add_argument("--solve-level", type=float, default=0.0)
    ap.add_argument("--work", default="/Volumes/Transcend/eranshahr-data/work/ocean6-global")
    ap.add_argument("--out", default="data/cache/runs/ocean6-global")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-masks", action="store_true", help="reuse the masks in --work")
    a = ap.parse_args()
    levels = tuple(sorted(set(a.levels) | {0.0}, reverse=True))
    work, out = Path(a.work), Path(a.out)
    if not work.parent.parent.is_dir():
        raise SystemExit(f"{work.parent.parent} not found: is the external drive mounted?")
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    tiles = [(tr, tc) for tr in range(TROWS) for tc in range(TCOLS)]
    res: dict[str, Any] = {"levels": levels, "solve_level": a.solve_level, "workers": a.workers}
    t0 = time.perf_counter()
    if not a.skip_masks:
        with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
            ra = list(ex.map(phase_a, [(tr, tc, levels) for tr, tc in tiles]))
        res["phase_a_s"] = time.perf_counter() - t0
        res["phase_a_worker_rss_gb"] = max(r["rss_gb"] for r in ra)
        seed_rec = next(r for r in ra if "seed" in r)
        t = time.perf_counter()
        sea_labels: dict[tuple[int, int], dict[float, np.ndarray]] = {k: {} for k in tiles}
        res["labels"] = {}
        for lv in levels:
            edges = {r["tile"]: r["edges"][lv] for r in ra}
            sl = seed_rec["seed"][lv]
            joined = join_tiles(edges, (*seed_rec["tile"], sl), periodic_x=True)
            for k in tiles:
                sea_labels[k][lv] = joined[k]
            res["labels"][str(lv)] = int(sum(e.n for e in edges.values()))
        res["join_s"] = time.perf_counter() - t
        del ra
        t = time.perf_counter()
        with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
            rb = list(
                ex.map(phase_b, [(tr, tc, sea_labels[(tr, tc)], str(work)) for tr, tc in tiles])
            )
        res["phase_b_s"] = time.perf_counter() - t
        res["sea_cells"] = {str(lv): int(sum(r["sea_cells"][lv] for r in rb)) for lv in levels}
        print("masks", res["sea_cells"], f"{time.perf_counter() - t0:.0f}s", flush=True)
    # the reference (global layer read from the raw file; months needed only)
    t = time.perf_counter()
    path = DataPaths.default().raw_dir("glorys12", GLORYS_SUBSETS["global"].filename)
    ref, _info = read_currents(path)
    sampler = ReferenceSampler.of(ref, 1, wrap_lon=True)
    src = {
        m: (ref.u[ref.index(m)].ravel().copy(), ref.v[ref.index(m)].ravel().copy()) for m in MONTHS
    }
    del ref
    res["reference_read_s"] = time.perf_counter() - t
    lv = a.solve_level
    t = time.perf_counter()
    parts = []
    worker_rss = 0.0
    with ProcessPoolExecutor(
        a.workers, mp_context=ctx, initializer=_init, initargs=(sampler,)
    ) as ex:
        jobs = [(tr, tc, lv, str(work)) for tr, tc in tiles]
        for done, r in enumerate(ex.map(phase_c, jobs), 1):
            parts += r["parts"]
            worker_rss = max(worker_rss, r["rss_gb"])
            if done % 48 == 0:
                print(f"phase C {done}/{len(tiles)} {time.perf_counter() - t:.0f}s", flush=True)
    res["phase_c_s"] = time.perf_counter() - t
    res["phase_c_worker_rss_gb"] = worker_rss
    res["subtile_seconds_max"] = max(p.seconds for p in parts)
    t = time.perf_counter()
    system, terms = assemble(parts, SHAPE, FACTOR)
    del parts
    assert terms is not None
    res["assemble_s"] = time.perf_counter() - t
    res["components"] = system.n
    res["openings"] = int(system.op_i.size)
    res["fill_pairs"] = int(terms.fill_comp.size)
    res["coast_pairs"] = int(terms.coast_comp.size)
    t = time.perf_counter()
    tr_ = TiledReference(system, terms)
    res["reference_setup_s"] = time.perf_counter() - t
    res["resolved"] = int(tr_.resolved.sum())
    res["known"] = int(tr_.known.sum())
    res["solves"] = {}
    s_by_month = {}
    for m in MONTHS:
        t = time.perf_counter()
        cval = tr_.fill(*src[m])
        s_by_month[m] = tr_.coast_sum(*src[m], cval)[tr_.resolved]
        res[f"fill_month{m}_s"] = time.perf_counter() - t
    for e in ELLS_KM:
        t = time.perf_counter()
        mat = resolved_matrix(system, tr_.resolved, e * 1e3)
        lu = spla.splu(mat)
        rec: dict[str, Any] = {
            "factorise_s": time.perf_counter() - t,
            "lu_nnz": int(lu.L.nnz + lu.U.nnz),
            "matrix_nnz": int(mat.nnz),
            "rss_after_gb": _rss(),
        }
        for m in MONTHS:
            t = time.perf_counter()
            b = -((e * 1e3) ** 2) * s_by_month[m]
            phi = lu.solve(b)
            rec[f"solve_month{m}_s"] = time.perf_counter() - t
            rec[f"rel_residual_month{m}"] = float(
                np.abs(mat @ phi - b).max() / max(np.abs(b).max(), 1e-300)
            )
            rec[f"phi_absmax_month{m}"] = float(np.abs(phi).max())
        res["solves"][str(int(e))] = rec
        print("ell", e, rec, flush=True)
        del lu, mat
    res["total_s"] = time.perf_counter() - t0
    res["main_peak_rss_gb"] = _rss()
    (out / f"results_{int(lv)}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
