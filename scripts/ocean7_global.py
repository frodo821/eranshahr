"""Global corrected monthly surface currents (the global stage, owner 2026-12-18):
era sea masks, tile parts streamed to disk, assembly, solves and cached products.

    uv run python scripts/ocean7_global.py masks --levels -50 -100
    uv run python scripts/ocean7_global.py parts --level 0 --factor 60 [--workers 3]
    uv run python scripts/ocean7_global.py solve --level 0 --factor 60 [--solver direct]
        [--ells 50 200 500] [--months 1 .. 12]

``masks`` (phases A and B of ``scripts/ocean6_global.py``, unchanged): per ETOPO 15" tile
the below-level labels, joined across tile edges and the antimeridian from the seed in
the central Pacific (150 W, 0 N); the sea of each tile written bit-packed to ``--work``
(the external drive). Levels already written are skipped.

``parts`` (phase C): per ETOPO tile, the coarse system and reference/coast terms of its
computation cells (sub-tiles of ``--sub`` cells with a halo of one, periodic in
longitude), merged into one file per tile under ``--work/parts_f<factor>/sea_<level>/``
(``npz`` plus a JSON of sizes). Tiles already written are skipped (they are
deterministic).

``solve`` (phase D): the parts are assembled tile by tile into preallocated arrays (no
list of all parts is held), the reference read (GLORYS12V1 15.81 m global layer), and
:class:`~eranshahr.ocean.globalfield.FieldRunner` writes the products (system,
references, solutions) to ``data/cache/ocean-global`` (a link to the external drive),
skipping those already cached. Timings and peak memory go to ``--out``.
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
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import ocean6_global as o6  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.cache import SourceFile, file_sha256  # noqa: E402
from eranshahr.data.sources.glorys import (  # noqa: E402
    GLORYS_LICENCE,
    GLORYS_SUBSETS,
    read_currents,
)
from eranshahr.ocean.globalfield import (  # noqa: E402
    DirectSolver,
    FieldRunner,
    PCGSolver,
    global_cache_dir,
    pcg_spec,
)
from eranshahr.ocean.tiles import (  # noqa: E402
    CoarseSystem,
    ReferenceSampler,
    ReferenceTerms,
    TilePart,
    assemble_files,
    build_tile_part,
    join_tiles,
    merge_parts,
)

WORK = Path("/Volumes/Transcend/eranshahr-data/work/ocean6-global")
NT, TROWS, TCOLS = o6.NT, o6.TROWS, o6.TCOLS
SHAPE = o6.SHAPE
GEO = o6.GEO
TILES = [(tr, tc) for tr in range(TROWS) for tc in range(TCOLS)]


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def inputs(ref_depth: float) -> dict[str, Any]:
    """The key inputs shared by every product of the global field."""
    sub = GLORYS_SUBSETS["global"]
    manifest = ROOT / "docs" / "etopo-15s-global.sha256"
    return {
        "glorys": {
            "source": "glorys12",
            "dataset": "cmems_mod_glo_phy_my_0.083deg-climatology_P1M-m",
            "version": "202311",
            "file": sub.filename,
            "sha256": sub.sha256,
            "depth_m": ref_depth,
            "valid_month": 1,
        },
        "etopo": {
            "source": "etopo2022",
            "version": "2022 v1",
            "resolution": "15s",
            "kind": "surface",
            "manifest_sha256": file_sha256(manifest),
        },
        "terrain": "sea = elevation below the level, 4-connected to the seed; lakes excluded",
        "seed_lonlat": list(o6.SEED),
        "grid": {"fine_per_degree": 240, "shape": list(SHAPE), "west": -180.0, "south": -90.0},
        "boundary": "periodic in longitude; north edge at 90N (zero-length faces); "
        "south edge at 90S (land); no artificial edge",
        "interpolation": "source cell containing the fine-cell centre; kept on the sea "
        "common to now and the era where the month-1 source cell is valid; component "
        "mean of 3-D vectors; harmonic extension over openings (W/d) for components "
        "without kept cells; unresolved water bodies dropped",
    }


# ---------------------------------------------------------------------- masks


def cmd_masks(a: argparse.Namespace) -> None:
    work = Path(a.work)
    if not work.parent.parent.is_dir():
        raise SystemExit(f"{work.parent.parent} not found: is the external drive mounted?")
    todo = [
        lv
        for lv in a.levels
        if not all(
            (work / f"sea_{int(lv)}" / f"r{tr:02d}c{tc:02d}.npy").is_file() for tr, tc in TILES
        )
    ]
    if not todo:
        print("all masks present")
        return
    levels = tuple(todo)
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        ra = list(ex.map(o6.phase_a, [(tr, tc, levels) for tr, tc in TILES]))
    seed_rec = next(r for r in ra if "seed" in r)
    sea_labels: dict[tuple[int, int], dict[float, np.ndarray]] = {k: {} for k in TILES}
    for lv in levels:
        edges = {r["tile"]: r["edges"][lv] for r in ra}
        joined = join_tiles(edges, (*seed_rec["tile"], seed_rec["seed"][lv]), periodic_x=True)
        for k in TILES:
            sea_labels[k][lv] = joined[k]
    del ra
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        rb = list(
            ex.map(o6.phase_b, [(tr, tc, sea_labels[(tr, tc)], str(work)) for tr, tc in TILES])
        )
    out = {str(lv): int(sum(r["sea_cells"][lv] for r in rb)) for lv in levels}
    rec = {"levels": levels, "sea_cells": out, "seconds": time.perf_counter() - t0}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"masks_{'_'.join(str(int(x)) for x in levels)}.json").write_text(
        json.dumps(rec, indent=1)
    )
    print(json.dumps(rec), flush=True)


# ---------------------------------------------------------------------- parts


def _parts_dir(work: Path, factor: int, level: float) -> Path:
    return work / f"parts_f{factor}" / f"sea_{int(level)}"


def merge(parts: list[TilePart]) -> dict[str, np.ndarray]:
    return merge_parts(parts)


_SAMPLER: ReferenceSampler | None = None


def _init(sampler: ReferenceSampler) -> None:
    global _SAMPLER
    _SAMPLER = sampler


def phase_c(args: tuple[int, int, float, int, int, str]) -> dict[str, Any]:
    tr, tc, lv, factor, sub, work = args
    t = time.perf_counter()
    dest = _parts_dir(Path(work), factor, lv) / f"r{tr:02d}c{tc:02d}.npz"
    if dest.is_file() and dest.with_suffix(".json").is_file():
        return {"tile": (tr, tc), "skipped": True}
    sea, modern = o6._Masks(Path(work), lv), o6._Masks(Path(work), 0.0)
    per = NT // factor
    parts = []
    for r0 in range(tr * per, (tr + 1) * per, sub):
        for c0 in range(tc * per, (tc + 1) * per, sub):
            parts.append(
                build_tile_part(
                    sea, SHAPE, GEO, factor,
                    (r0, min(r0 + sub, (tr + 1) * per), c0, min(c0 + sub, (tc + 1) * per)),
                    periodic_x=True, read_modern=modern, reference=_SAMPLER,
                )
            )  # fmt: skip
    arrays = merge(parts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    save: Any = np.savez
    save(tmp, **arrays)
    tmp.replace(dest)
    sizes = {k: int(v.shape[0]) for k, v in arrays.items()}
    meta = {
        "sizes": sizes,
        "seconds": time.perf_counter() - t,
        "sub_max_s": max(p.seconds for p in parts),
        "rss_gb": _rss(),
        "bytes": dest.stat().st_size,
    }
    dest.with_suffix(".json").write_text(json.dumps(meta))
    return {"tile": (tr, tc), **meta}


def _sampler() -> tuple[ReferenceSampler, Any]:
    path = DataPaths.default().raw_dir("glorys12", GLORYS_SUBSETS["global"].filename)
    ref, _info = read_currents(path)
    return ReferenceSampler.of(ref, 1, wrap_lon=True), ref


def cmd_parts(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    sampler, ref = _sampler()
    del ref
    ctx = mp.get_context("spawn")
    jobs = [(tr, tc, a.level, a.factor, a.sub, a.work) for tr, tc in TILES]
    recs = []
    with ProcessPoolExecutor(
        a.workers, mp_context=ctx, initializer=_init, initargs=(sampler,)
    ) as ex:
        for done, r in enumerate(ex.map(phase_c, jobs), 1):
            recs.append(r)
            if done % 24 == 0:
                print(f"parts {done}/{len(jobs)} {time.perf_counter() - t0:.0f}s", flush=True)
    new = [r for r in recs if not r.get("skipped")]
    d = _parts_dir(Path(a.work), a.factor, a.level)
    total = sum(p.stat().st_size for p in d.glob("*.npz"))
    rec = {
        "level": a.level,
        "factor": a.factor,
        "sub": a.sub,
        "workers": a.workers,
        "seconds": time.perf_counter() - t0,
        "tiles_written": len(new),
        "worker_rss_gb": max((r["rss_gb"] for r in new), default=0.0),
        "tile_s_max": max((r["seconds"] for r in new), default=0.0),
        "sub_s_max": max((r["sub_max_s"] for r in new), default=0.0),
        "disk_bytes": total,
    }
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"parts_f{a.factor}_{int(a.level)}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


# ---------------------------------------------------------------------- assemble


def assemble_streaming(
    work: Path, factor: int, level: float
) -> tuple[CoarseSystem, ReferenceTerms, dict[str, Any]]:
    """The global system and terms from the tile files (:func:`assemble_files`, tiles in
    row-major order)."""
    t0 = time.perf_counter()
    d = _parts_dir(work, factor, level)
    files = [d / f"r{tr:02d}c{tc:02d}.npz" for tr, tc in TILES]
    system, terms = assemble_files(files, SHAPE, factor)
    stats = {
        "assemble_s": time.perf_counter() - t0,
        "components": system.n,
        "openings": int(system.op_i.size),
        "fill_pairs": int(terms.fill_comp.size),
        "coast_pairs": int(terms.coast_comp.size),
        "rss_after_assemble_gb": _rss(),
    }
    return system, terms, stats


# ---------------------------------------------------------------------- solve


def cmd_solve(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    paths = DataPaths.default()
    cache = Path(a.cache_dir) if a.cache_dir else global_cache_dir(paths)
    sub = GLORYS_SUBSETS["global"]
    path = paths.raw_dir("glorys12", sub.filename)
    ref, _info = read_currents(path)
    read_s = time.perf_counter() - t0
    system, terms, stats = assemble_streaming(Path(a.work), a.factor, a.level)
    stats["reference_read_s"] = read_s

    def source(m: int) -> tuple[np.ndarray, np.ndarray]:
        k = ref.index(m)
        return ref.u[k].ravel(), ref.v[k].ravel()

    ncols = SHAPE[1] // a.factor
    if a.solver == "direct":
        spec: dict[str, Any] = dict(DirectSolver.spec)

        def make(mat: Any, ell: float) -> Any:
            t = time.perf_counter()
            s = DirectSolver(mat)
            stats.setdefault("setup", []).append(
                {"ell": ell, "s": time.perf_counter() - t,
                 "lu_nnz": int(s.lu.L.nnz + s.lu.U.nnz), "rss_gb": _rss()}
            )  # fmt: skip
            return s
    else:
        spec = pcg_spec(a.block, a.rtol)

        def make(mat: Any, ell: float) -> Any:
            t = time.perf_counter()
            s = PCGSolver(system, runner.tref.resolved, ell, ncols, block=a.block, rtol=a.rtol)
            stats.setdefault("setup", []).append(
                {"ell": ell, "s": time.perf_counter() - t,
                 "line_nnz": s.precond.line_nnz, "coarse_nnz": s.precond.coarse_nnz,
                 "aggregates": s.precond.nagg, "rss_gb": _rss()}
            )  # fmt: skip
            return s

    t = time.perf_counter()
    runner = FieldRunner(
        cache_dir=cache,
        inputs=inputs(ref.depth),
        level=a.level,
        factor=a.factor,
        ncols=ncols,
        geometry=GEO,
        system=system,
        terms=terms,
        source=source,
        licence=GLORYS_LICENCE,
        provenance=(
            "Contains modified Copernicus Marine Service information (GLORYS12V1 "
            "GLOBAL_MULTIYEAR_PHY_001_030 monthly climatology, 15.81 m, DOI "
            '10.48670/moi-00021) on ETOPO 2022 15" terrain (NOAA NCEI, CC0): the '
            "reference flow corrected to the era coast (docs/ocean-currents.md)."
        ),
        source_files=(SourceFile(sub.filename, int(sub.size or 0), str(sub.sha256)),),
    )
    stats["reference_setup_s"] = time.perf_counter() - t
    stats["resolved"] = int(runner.tref.resolved.sum())
    stats["known"] = int(runner.tref.known.sum())
    t = time.perf_counter()
    log = runner.run(tuple(e * 1e3 for e in a.ells), tuple(a.months), make, spec)
    stats["solve_and_write_s"] = time.perf_counter() - t
    stats["log"] = log
    stats["total_s"] = time.perf_counter() - t0
    stats["peak_rss_gb"] = _rss()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"solve_f{a.factor}_{int(a.level)}_{a.solver}"
    (out / f"{tag}.json").write_text(json.dumps(stats, indent=1, default=float))
    print(json.dumps({k: v for k, v in stats.items() if k != "log"}, default=float), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--out", default="data/cache/runs/ocean7-global")
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("masks")
    m.add_argument("--levels", type=float, nargs="+", required=True)
    m.add_argument("--workers", type=int, default=3)
    p = sp.add_parser("parts")
    p.add_argument("--level", type=float, required=True)
    p.add_argument("--factor", type=int, required=True)
    p.add_argument("--sub", type=int, default=20)
    p.add_argument("--workers", type=int, default=3)
    s = sp.add_parser("solve")
    s.add_argument("--level", type=float, required=True)
    s.add_argument("--factor", type=int, required=True)
    s.add_argument("--solver", choices=("direct", "pcg"), default="direct")
    s.add_argument("--block", type=int, default=4)
    s.add_argument("--rtol", type=float, default=1e-10)
    s.add_argument("--ells", type=float, nargs="+", default=[50.0, 200.0, 500.0])
    s.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    s.add_argument("--cache-dir", default="", help="another product directory (tests)")
    a = ap.parse_args()
    {"masks": cmd_masks, "parts": cmd_parts, "solve": cmd_solve}[a.cmd](a)


if __name__ == "__main__":
    main()
