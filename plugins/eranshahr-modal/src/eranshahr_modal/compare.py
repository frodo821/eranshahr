"""Compare the outputs of two runs of the same job (``docs/p7-modal.md`` §4).

Values only: arrays of ``.npy``/``.npz`` files, columns of Parquet tables and the numbers
and strings of JSON files, never the bytes (zip time stamps, Parquet writer metadata).
Records of time, memory and host (:data:`VOLATILE`) are skipped. For every file: whether
all values are identical (NaN equal to NaN) and, when not, the largest absolute and
relative differences.

The criteria pre-registered in ``docs/p7-modal.md`` §4.2 are evaluated by
:func:`p7_window_criteria` and :func:`drift_criteria`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

VOLATILE = frozenset(
    {"seconds", "seconds_total", "seconds_per_100y", "timings_s", "build_s", "wall_seconds",
     "rss_gb", "month_s", "tile_s", "setup_s", "total_s", "code", "fingerprint", "inputs"}
)  # fmt: skip
"""JSON keys of times, memory, code versions and data paths (they differ between runs
by design): ``inputs`` holds cache keys and absolute paths of the data directory."""


def _outputs(run: Path) -> Path:
    return run / "out" if (run / "out").is_dir() else run


def _arrays(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".npy":
        return {"": np.load(path, allow_pickle=False)}
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        t = pq.read_table(path)
        return {c: np.asarray(t.column(c).to_numpy(zero_copy_only=False)) for c in t.column_names}
    raise ValueError(path)


def _array_diff(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    if a.shape != b.shape or a.dtype != b.dtype:
        return {"identical": False, "shape": [list(a.shape), list(b.shape)],
                "dtype": [str(a.dtype), str(b.dtype)]}  # fmt: skip
    if a.dtype.kind not in "fciub":
        same = bool(np.array_equal(a, b))
        return {"identical": same, "n_diff": int((a != b).sum()) if not same else 0}
    same_mask = (a == b) | (np.isnan(a) & np.isnan(b)) if a.dtype.kind in "fc" else a == b
    if bool(same_mask.all()):
        return {"identical": True}
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    d = np.abs(x - y)
    d[same_mask] = 0.0
    scale = np.maximum(np.abs(x), np.abs(y))
    rel = np.divide(d, scale, out=np.zeros_like(d), where=scale > 0)
    return {"identical": False, "n_diff": int((~same_mask).sum()), "n": int(a.size),
            "max_abs": float(np.nanmax(d)), "max_rel": float(np.nanmax(rel))}  # fmt: skip


def _json_diff(a: Any, b: Any, path: str, out: list[dict[str, Any]]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in VOLATILE:
                continue
            if k not in a or k not in b:
                out.append({"key": f"{path}/{k}", "missing": "a" if k not in a else "b"})
                continue
            _json_diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"key": path, "length": [len(a), len(b)]})
            return
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _json_diff(x, y, f"{path}/{i}", out)
    elif isinstance(a, int | float) and isinstance(b, int | float) and not isinstance(a, bool):
        if a != b and not (isinstance(a, float) and math.isnan(a) and math.isnan(b)):
            scale = max(abs(a), abs(b))
            out.append({"key": path, "a": a, "b": b, "abs": abs(a - b),
                        "rel": abs(a - b) / scale if scale else 0.0})  # fmt: skip
    elif a != b:
        out.append({"key": path, "a": a, "b": b})


def compare_runs(a: Path, b: Path) -> dict[str, Any]:
    """Per file of the two runs' outputs: ``identical`` and the differences."""
    ra, rb = _outputs(Path(a)), _outputs(Path(b))
    fa = {p.relative_to(ra).as_posix() for p in ra.rglob("*") if p.is_file()}
    fb = {p.relative_to(rb).as_posix() for p in rb.rglob("*") if p.is_file()}
    files: dict[str, Any] = {}
    for rel in sorted(fa | fb):
        if rel not in fa or rel not in fb:
            files[rel] = {"identical": False, "missing": "a" if rel not in fa else "b"}
            continue
        pa, pb = ra / rel, rb / rel
        if pa.suffix in (".npy", ".npz", ".parquet"):
            xa, xb = _arrays(pa), _arrays(pb)
            arrays = {k: _array_diff(xa[k], xb[k]) if k in xb else {"identical": False}
                      for k in sorted(xa)}  # fmt: skip
            for k in set(xb) - set(xa):
                arrays[k] = {"identical": False, "missing": "a"}
            bad = {k: v for k, v in arrays.items() if not v["identical"]}
            files[rel] = {"identical": not bad, "arrays": bad}
        elif pa.suffix == ".json":
            diffs: list[dict[str, Any]] = []
            _json_diff(json.loads(pa.read_text()), json.loads(pb.read_text()), "", diffs)
            files[rel] = {"identical": not diffs, "diffs": diffs[:50], "n_diffs": len(diffs)}
        else:
            files[rel] = {"identical": pa.read_bytes() == pb.read_bytes(), "bytes": True}
    return {"a": str(a), "b": str(b), "identical": all(f["identical"] for f in files.values()),
            "files": files}  # fmt: skip


# -- the pre-registered criteria (docs/p7-modal.md §4.2) -------------------------------------

P7_WORLD_REL_TOL = 1e-9
"""(ii) P7: the world population, at every 25-year record, relative difference."""
DRIFT_PARTICLE_TOL = 0.01
"""(ii) drift: ``Σ |Δ landing count| / particles`` per setting (:func:`drift_criteria`)."""


def _run_root(run: Path, name: str) -> Path:
    return _outputs(Path(run)) / name


def p7_window_criteria(a: Path, b: Path, out: str) -> dict[str, Any]:
    """The world population (``trace.npz``, every 25 years) and diagnostics."""
    za = np.load(_run_root(a, f"runs/{out}") / "trace.npz")
    zb = np.load(_run_root(b, f"runs/{out}") / "trace.npz")
    pa, pb = za["population"], zb["population"]
    wa, wb = pa.sum(axis=1), pb.sum(axis=1)
    rel_world = np.abs(wa - wb) / np.maximum(np.abs(wa), np.abs(wb))
    node = np.abs(pa - pb) / np.maximum(np.maximum(np.abs(pa), np.abs(pb)), 1e-300)
    known = za["known"] != zb["known"]
    crop = np.abs(za["crop_share"].astype(np.float64) - zb["crop_share"].astype(np.float64))
    return {
        "times": za["t"].tolist(),
        "world_rel": rel_world.tolist(),
        "world_rel_max": float(rel_world.max()),
        "pass": bool(rel_world.max() <= P7_WORLD_REL_TOL),
        "tolerance": P7_WORLD_REL_TOL,
        "node_rel_max": float(node.max()),
        "node_rel_p99_last": float(np.quantile(node[-1], 0.99)),
        "nodes_diff_last": int((pa[-1] != pb[-1]).sum()),
        "nodes": int(pa.shape[1]),
        "known_diff_cells": int(known.sum()),
        "crop_share_abs_max": float(crop.max()),
    }


def _landings(t: dict[str, np.ndarray]) -> dict[tuple[int, int, int], np.ndarray]:
    """``(pair, month, node) -> particles landed within 2, 2-4 and 4-7 days``."""
    c = np.stack([t["n2"], t["n4"] - t["n2"], t["n7"] - t["n4"]], axis=1).astype(np.int64)
    keys = zip(t["pair"].tolist(), t["month"].tolist(), t["node"].tolist(), strict=True)
    return {k: c[j] for j, k in enumerate(keys)}


def drift_criteria(a: Path, b: Path, reports: str, n_settings: int = 9) -> dict[str, Any]:
    """Per setting, the L1 distance of the two landing counts (per pair, month, node and
    day class 0-2, 2-4, 4-7 days), ``Σ |Δ count|``, over all particles released. A
    particle that lands elsewhere counts twice, one that lands or not once (an upper
    bound of twice the particles that differ). Every summary share of §17.3 differs by
    at most this share."""
    ra, rb = _run_root(a, reports), _run_root(b, reports)
    rows = []
    for i in range(n_settings):
        moved = 0
        total = 0
        for pa in sorted(ra.glob(f"part-m*-{i}.npz")):
            x = dict(np.load(pa))
            y = dict(np.load(rb / pa.name))
            la, lb = _landings(x), _landings(y)
            zero = np.zeros(3, dtype=np.int64)
            moved += sum(int(np.abs(la.get(k, zero) - lb.get(k, zero)).sum())
                         for k in set(la) | set(lb))  # fmt: skip
            months = int(np.unique(x["month"]).size) or 1
            total += int(x["src"].size) * months * int(np.asarray(x["n_particles"]).ravel()[0])
        share = moved / total if total else 0.0
        rows.append({"setting": i, "particles_moved": moved, "particles": total,
                     "share": share})  # fmt: skip
    worst = max(r["share"] for r in rows)
    return {"settings": rows, "share_max": worst, "tolerance": DRIFT_PARTICLE_TOL,
            "pass": bool(worst <= DRIFT_PARTICLE_TOL)}  # fmt: skip
