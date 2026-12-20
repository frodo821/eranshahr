"""Probabilistic voyage tables from the drift tracker (``docs/p7-seafaring.md`` §10.2):
per table level, (``v_p``, ``alpha``, ``K``) and directed pair ``(i, j)`` of coastal land
nodes in different land components, and per departure month, where ``N_p`` particles
released off ``i``'s coast towards ``j`` land within 2, 4 and 7 days. Off by default:
nothing reads them unless a scenario uses :class:`DriftOutcomes`.

**Release** (:func:`release_points`): along the great circle from node ``i``'s centre
to node ``j``'s, sampled every ``sample_m``, the first water point (the step's 60"
water: ocean or detached sea) starts the first water run; the particles start
``offshore_m`` beyond it, or at the middle of the run if it is shorter than twice
that. A pair without water on the line has no release point (skipped, counted).

**Landing** (:func:`landing_nodes`): a particle's landing point goes to the nearest land
node of the step (land fraction > 0), on the unit sphere.

**The table** (:class:`DriftTable`): the pairs ``src``/``dst`` and per row (pair, month,
landing node) the particles landed within 2, 4 and 7 days (``n2 <= n4 <= n7``) and the
sum of the landing times (hours) of those within 4 days; particles not counted in any
row of a (pair, month) were lost (no landfall within 7 days). Rows are sorted by
(pair, month, node).

:class:`DriftOutcomes` turns the tables into voyage outcomes for
:class:`~eranshahr.sealevel.voyages.SeaVoyages`: at a step, the table of the nearest
computed level; the month of a voyage from ``i`` aimed at ``j`` is the month with the
most particles landing on ``j``'s land component within the survival time ``T_s``
(ties: the earliest; owner's decision 3: the season is chosen); its landing
distribution is the particles landed within ``T_s`` per node over ``N_p``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from eranshahr.core.rng import RngStreams
from eranshahr.data.cache import read_arrays, write_arrays
from eranshahr.ocean.drift import (
    DAY,
    DriftParams,
    ParticleField,
    VectorField,
    WaterMask,
    drift,
    great_circle_m,
)
from eranshahr.sealevel.voyages import Outcome
from eranshahr.space.sphere import lonlat_to_unit

__all__ = [
    "BINS_S",
    "DRIFT_TABLE_VERSION",
    "DriftOutcomes",
    "DriftTable",
    "ReleasePlan",
    "build_drift_table",
    "build_drift_tables",
    "landing_nodes",
    "release_points",
]

DRIFT_TABLE_VERSION: Final = 1
BINS_S: Final = (2 * DAY, 4 * DAY, 7 * DAY)
"""The survival times a table can answer (s): 2, 4 (main) and 7 days."""

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class ReleasePlan:
    """Release points of directed pairs: ``lon``/``lat`` (NaN where ``ok`` is false)."""

    lon: FloatArray
    lat: FloatArray
    ok: NDArray[np.bool_]


def release_points(
    lon_i: FloatArray,
    lat_i: FloatArray,
    lon_j: FloatArray,
    lat_j: FloatArray,
    water: WaterMask,
    *,
    sample_m: float = 1000.0,
    offshore_m: float = 5000.0,
    chunk: int = 4000,
) -> ReleasePlan:
    """The release point of each pair ``i -> j`` (module docstring)."""
    n = len(lon_i)
    out_lon = np.full(n, np.nan)
    out_lat = np.full(n, np.nan)
    ok = np.zeros(n, dtype=bool)
    dist = great_circle_m(lon_i, lat_i, lon_j, lat_j)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        d = dist[a:b]
        m = int(np.ceil(d.max() / sample_m)) + 1 if b > a else 1
        s = np.arange(m, dtype=np.float64) * sample_m  # (m,)
        frac = np.clip(s[None, :] / np.maximum(d[:, None], 1e-9), 0.0, 1.0)
        valid = s[None, :] <= d[:, None]
        lo, la = _along(lon_i[a:b], lat_i[a:b], lon_j[a:b], lat_j[a:b], frac)
        w = water(lo.reshape(-1), la.reshape(-1)).reshape(lo.shape) & valid
        has = w.any(axis=1)
        first = np.argmax(w, axis=1)
        # end of the first water run: the first non-water sample after it
        after = ~w & (np.arange(m)[None, :] > first[:, None]) & valid
        end = np.where(after.any(axis=1), np.argmax(after, axis=1), valid.sum(axis=1))
        run = (end - first) * sample_m
        off = np.where(run >= 2 * offshore_m, offshore_m, 0.5 * run)
        pos = first * sample_m + off
        f = np.clip(pos / np.maximum(d, 1e-9), 0.0, 1.0)
        plo, pla = _along(lon_i[a:b], lat_i[a:b], lon_j[a:b], lat_j[a:b], f[:, None])
        good = has & water(plo[:, 0], pla[:, 0])
        out_lon[a:b] = np.where(good, plo[:, 0], np.nan)
        out_lat[a:b] = np.where(good, pla[:, 0], np.nan)
        ok[a:b] = good
    return ReleasePlan(out_lon, out_lat, ok)


def _along(
    lon0: FloatArray, lat0: FloatArray, lon1: FloatArray, lat1: FloatArray, frac: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Points at fractions ``frac`` ``(n, m)`` of the great circles from 0 to 1 (slerp)."""
    u0 = _unit(lon0, lat0)
    u1 = _unit(lon1, lat1)
    cosw = np.clip(np.sum(u0 * u1, axis=1), -1.0, 1.0)
    om = np.arccos(cosw)[:, None]
    so = np.sin(om)
    small = so < 1e-12
    safe = np.where(small, 1.0, so)
    a = np.where(small, 1.0 - frac, np.sin((1.0 - frac) * om) / safe)
    b = np.where(small, frac, np.sin(frac * om) / safe)
    p = a[..., None] * u0[:, None, :] + b[..., None] * u1[:, None, :]
    p /= np.linalg.norm(p, axis=-1, keepdims=True)
    lon = np.degrees(np.arctan2(p[..., 1], p[..., 0]))
    lat = np.degrees(np.arcsin(np.clip(p[..., 2], -1.0, 1.0)))
    return lon, lat


def _unit(lon: FloatArray, lat: FloatArray) -> FloatArray:
    lo, la = np.radians(np.asarray(lon, dtype=np.float64)), np.radians(np.asarray(lat))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def landing_nodes(
    lon: FloatArray, lat: FloatArray, tree: cKDTree, land_nodes: NDArray[np.int64]
) -> NDArray[np.int64]:
    """The nearest land node of each landing point (``tree`` over the land nodes' unit
    vectors, in the order of ``land_nodes``)."""
    if not len(lon):
        return np.zeros(0, dtype=np.int64)
    u = lonlat_to_unit(np.stack([lon, lat], axis=1))
    _d, idx = tree.query(u)
    out: NDArray[np.int64] = land_nodes[np.asarray(idx, dtype=np.int64)]
    return out


@dataclass(frozen=True, eq=False)
class DriftTable:
    """A drift table of one level and drift setting (module docstring)."""

    level: int
    src: NDArray[np.int32]
    dst: NDArray[np.int32]
    pair: NDArray[np.int32]
    month: NDArray[np.int8]
    node: NDArray[np.int32]
    n2: NDArray[np.uint8]
    n4: NDArray[np.uint8]
    n7: NDArray[np.uint8]
    hours4: NDArray[np.float32]
    n_particles: int
    spec: dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        write_arrays(
            path,
            {
                "level": np.array([self.level], dtype=np.int32),
                "src": self.src,
                "dst": self.dst,
                "pair": self.pair,
                "month": self.month,
                "node": self.node,
                "n2": self.n2,
                "n4": self.n4,
                "n7": self.n7,
                "hours4": self.hours4,
                "n_particles": np.array([self.n_particles], dtype=np.int32),
                "spec": np.frombuffer(json.dumps(self.spec, sort_keys=True).encode(), np.uint8),
            },
        )

    @classmethod
    def load(cls, path: Path) -> DriftTable:
        a = read_arrays(path)
        spec = json.loads(np.asarray(a["spec"], dtype=np.uint8).tobytes().decode())
        return cls(
            int(a["level"][0]), a["src"], a["dst"], a["pair"], a["month"], a["node"],
            a["n2"], a["n4"], a["n7"], a["hours4"], int(a["n_particles"][0]), spec,
        )  # fmt: skip

    def counts(self, survival_s: float) -> NDArray[np.uint8]:
        """The particles of each row landed within ``survival_s`` (one of :data:`BINS_S`)."""
        for b, arr in zip(BINS_S, (self.n2, self.n4, self.n7), strict=True):
            if abs(survival_s - b) < 1e-6:
                return arr
        raise ValueError(f"survival {survival_s} s is not one of the stored {BINS_S}")


def build_drift_table(
    level: int,
    src: NDArray[np.int64],
    dst: NDArray[np.int64],
    node_lonlat: FloatArray,
    land_nodes: NDArray[np.int64],
    water: WaterMask,
    current: Callable[[int], VectorField],
    params: DriftParams,
    *,
    n_particles: int = 100,
    months: Sequence[int] = tuple(range(1, 13)),
    seed: int = 0,
    key: Sequence[str] = (),
    wind: Callable[[int], VectorField] | None = None,
    batch_tasks: int = 1000,
    progress: Callable[[str], None] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> tuple[DriftTable, dict[str, Any]]:
    """The drift table of ``level`` for the pairs ``(src, dst)`` (module docstring).
    ``current(month)`` / ``wind(month)``: the month's fields; ``key``: the setting's
    part of every task's random-stream key (with the level, pair and month)."""
    if params.t_store_s < BINS_S[-1] - 1e-6:
        raise ValueError("the table needs drifts of at least 7 days")
    if n_particles > 255:
        raise ValueError("at most 255 particles per task (uint8 counts)")
    streams = RngStreams(seed)
    lon_n, lat_n = node_lonlat[:, 0], node_lonlat[:, 1]
    plan = release_points(lon_n[src], lat_n[src], lon_n[dst], lat_n[dst], water)
    tree = cKDTree(np.asarray(lonlat_to_unit(node_lonlat[land_nodes])))
    pairs = np.flatnonzero(plan.ok)
    rows: list[tuple[NDArray[Any], ...]] = []
    stats: dict[str, Any] = {
        "pairs": len(src),
        "released": len(pairs),
        "no_water": int((~plan.ok).sum()),
    }
    t_start = time.perf_counter()
    steps_done = 0
    for m in months:
        cur = current(m)
        wnd = wind(m) if wind is not None else None
        for a in range(0, len(pairs), batch_tasks):
            sel = pairs[a : a + batch_tasks]
            nt = len(sel)
            rngs = [
                streams.stream(*key, str(level), str(int(src[q])), str(int(dst[q])), str(m))
                for q in sel
            ]
            group = np.repeat(np.arange(nt), n_particles)
            q = sel[group]
            res = drift(
                plan.lon[q], plan.lat[q], (lon_n[dst[q]], lat_n[dst[q]]), cur, water, params,
                rngs, group=group, wind=wnd,
            )  # fmt: skip
            steps_done += nt * n_particles
            land = res.landed & (res.t_land <= BINS_S[-1] + 1e-6)
            if land.any():
                k = landing_nodes(res.lon[land], res.lat[land], tree, land_nodes)
                pr = q[land].astype(np.int64)
                tl = res.t_land[land]
                # aggregate per (pair, node)
                code = pr * (int(node_lonlat.shape[0]) + 1) + k
                uniq, inv = np.unique(code, return_inverse=True)
                n2 = np.bincount(inv, weights=(tl <= BINS_S[0] + 1e-6).astype(float))
                n4 = np.bincount(inv, weights=(tl <= BINS_S[1] + 1e-6).astype(float))
                n7 = np.bincount(inv)
                h4 = np.bincount(inv, weights=np.where(tl <= BINS_S[1] + 1e-6, tl / 3600.0, 0.0))
                up, un = np.divmod(uniq, int(node_lonlat.shape[0]) + 1)
                rows.append((up, np.full(len(up), m), un, n2, n4, n7, h4))
            if progress is not None:
                el = time.perf_counter() - t_start
                progress(
                    f"level {level} month {m} tasks {a + nt}/{len(pairs)}: "
                    f"{steps_done:,} particles in {el:.0f} s"
                )
    cols = [np.concatenate([r[c] for r in rows]) for c in range(7)] if rows else [np.zeros(0)] * 7
    order = np.lexsort((cols[2], cols[1], cols[0]))
    cols = [c[order] for c in cols]
    stats["seconds"] = time.perf_counter() - t_start
    stats["particles"] = steps_done
    table = DriftTable(
        level,
        np.asarray(src, dtype=np.int32),
        np.asarray(dst, dtype=np.int32),
        cols[0].astype(np.int32),
        cols[1].astype(np.int8),
        cols[2].astype(np.int32),
        cols[3].astype(np.uint8),
        cols[4].astype(np.uint8),
        cols[5].astype(np.uint8),
        cols[6].astype(np.float32),
        n_particles,
        dict(spec or {}),
    )
    return table, stats


class DriftOutcomes:
    """Voyage outcomes from drift tables (module docstring). ``tables``: one per computed
    level (one drift setting); ``components(level)``: the land components of a level."""

    def __init__(
        self,
        tables: Sequence[DriftTable],
        components: Callable[[int], NDArray[np.int32]],
        survival_s: float = BINS_S[1],
    ) -> None:
        if not tables:
            raise ValueError("no drift tables")
        self.tables = {t.level: t for t in tables}
        self.levels = np.array(sorted(self.tables), dtype=np.int64)
        self.components = components
        self.survival_s = float(survival_s)
        for t in tables:
            t.counts(self.survival_s)  # validates the survival time
        self._pairs: dict[int, dict[tuple[int, int], int]] = {}
        self._best: dict[tuple[int, int], Outcome] = {}

    def table_level(self, step: int) -> int:
        """The computed level nearest to ``step`` (ties: the higher)."""
        d = np.abs(self.levels - step)
        best = np.flatnonzero(d == d.min())
        return int(self.levels[best[-1]])

    def candidates(self, step: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        t = self.tables[self.table_level(step)]
        src, dst = t.src.astype(np.int64), t.dst.astype(np.int64)
        order = np.lexsort((dst, src))
        return src[order], dst[order]

    def outcome(self, step: int, src: int, dst: int) -> Outcome:
        lv = self.table_level(step)
        key = (lv, src * 10_000_000 + dst)
        hit = self._best.get(key)
        if hit is not None:
            return hit
        t = self.tables[lv]
        if lv not in self._pairs:
            self._pairs[lv] = {
                (int(a), int(b)): q for q, (a, b) in enumerate(zip(t.src, t.dst, strict=True))
            }
        q = self._pairs[lv].get((src, dst))
        empty = Outcome(np.zeros(0, dtype=np.int64), np.zeros(0))
        if q is None:
            self._best[key] = empty
            return empty
        a = int(np.searchsorted(t.pair, q, side="left"))
        b = int(np.searchsorted(t.pair, q, side="right"))
        if a == b:
            self._best[key] = empty
            return empty
        comp = self.components(lv)
        cnt = t.counts(self.survival_s)[a:b].astype(np.float64)
        months = t.month[a:b].astype(np.int64)
        nodes = t.node[a:b].astype(np.int64)
        on_target = comp[nodes] == comp[dst]
        per_month = np.bincount(months, weights=np.where(on_target, cnt, 0.0), minlength=13)
        m = int(np.argmax(per_month[1:])) + 1
        sel = (months == m) & (cnt > 0)
        out = Outcome(nodes[sel], cnt[sel] / float(t.n_particles))
        self._best[key] = out
        return out


def build_drift_tables(
    level: int,
    src: NDArray[np.int64],
    dst: NDArray[np.int64],
    node_lonlat: FloatArray,
    land_nodes: NDArray[np.int64],
    water: WaterMask,
    current: Callable[[int], VectorField],
    settings: Sequence[tuple[DriftParams, Sequence[str]]],
    *,
    n_particles: int = 100,
    months: Sequence[int] = tuple(range(1, 13)),
    seed: int = 0,
    wind: Callable[[int], VectorField] | None = None,
    noise: Callable[[int, int], ParticleField] | None = None,
    batch_tasks: int = 1000,
    chunk_tasks: int | None = None,
    order_deg: float | None = None,
    progress: Callable[[str], None] | None = None,
    specs: Sequence[Mapping[str, Any] | None] | None = None,
) -> list[tuple[DriftTable, dict[str, Any]]]:
    """:func:`build_drift_table` for several drift settings in one pass
    (``docs/p7-seafaring.md`` §16.5 item 4): per month, per batch of tasks, every
    setting in turn, so the month's fields (and the tiles a batch touches) serve all of
    them. Each setting's task streams are keyed as in :func:`build_drift_table` (its
    ``key``, the level, pair and month), so a setting's table does not depend on the
    others or on the batching. ``order_deg``: batch the pairs in the order of their
    release points' tiles of this size (row by row; ``None``: pair order).
    ``noise(month, batch)``: a turbulence added to the month's current, read as
    ``f(lon, lat, t, k)`` with ``k`` each particle's index within its task (0 ..
    ``n_particles`` - 1): an ensemble with one realization per particle of a task (§17),
    the same for every task of the batch and every setting. ``chunk_tasks``: drift a
    batch in chunks of this many tasks, every setting per chunk (fewer field tiles held at
    once; the tables do not change)."""
    for prm, _key in settings:
        if prm.t_store_s < BINS_S[-1] - 1e-6:
            raise ValueError("the table needs drifts of at least 7 days")
    if n_particles > 255:
        raise ValueError("at most 255 particles per task (uint8 counts)")
    streams = RngStreams(seed)
    lon_n, lat_n = node_lonlat[:, 0], node_lonlat[:, 1]
    plan = release_points(lon_n[src], lat_n[src], lon_n[dst], lat_n[dst], water)
    tree = cKDTree(np.asarray(lonlat_to_unit(node_lonlat[land_nodes])))
    pairs = np.flatnonzero(plan.ok)
    if order_deg is not None and len(pairs):
        ty = np.floor((plan.lat[pairs] + 90.0) / order_deg).astype(np.int64)
        tx = np.floor(((plan.lon[pairs] + 180.0) % 360.0) / order_deg).astype(np.int64)
        pairs = pairs[np.lexsort((pairs, tx, ty))]
    rows: list[list[tuple[NDArray[Any], ...]]] = [[] for _ in settings]
    steps_done = [0 for _ in settings]
    t_start = time.perf_counter()
    nnode = int(node_lonlat.shape[0]) + 1
    for m in months:
        cur = current(m)
        wnd = wind(m) if wind is not None else None
        for b, a in enumerate(range(0, len(pairs), batch_tasks)):
            batch = pairs[a : a + batch_tasks]
            nz: ParticleField | None = noise(m, b) if noise is not None else None
            step = len(batch) if chunk_tasks is None else max(1, int(chunk_tasks))
            for c in range(0, len(batch), step):
                sel = batch[c : c + step]
                nt = len(sel)
                group = np.repeat(np.arange(nt), n_particles)
                turb: ParticleField | None = None
                if nz is not None:
                    within = np.tile(np.arange(n_particles, dtype=np.int64), nt)

                    def turb(
                        x: FloatArray, y: FloatArray, t: float, k: NDArray[np.int64],
                        nz: ParticleField = nz, within: NDArray[np.int64] = within,
                    ) -> tuple[FloatArray, FloatArray]:  # fmt: skip
                        return nz(x, y, t, within[k])

                q = sel[group]
                for s_i, (prm, key) in enumerate(settings):
                    rngs = [
                        streams.stream(*key, str(level), str(int(src[r])), str(int(dst[r])), str(m))
                        for r in sel
                    ]
                    res = drift(
                        plan.lon[q], plan.lat[q], (lon_n[dst[q]], lat_n[dst[q]]), cur, water,
                        prm, rngs, group=group, wind=wnd, turbulence=turb,
                    )  # fmt: skip
                    steps_done[s_i] += nt * n_particles
                    land = res.landed & (res.t_land <= BINS_S[-1] + 1e-6)
                    if land.any():
                        k = landing_nodes(res.lon[land], res.lat[land], tree, land_nodes)
                        pr = q[land].astype(np.int64)
                        tl = res.t_land[land]
                        code = pr * nnode + k
                        uniq, inv = np.unique(code, return_inverse=True)
                        n2 = np.bincount(inv, weights=(tl <= BINS_S[0] + 1e-6).astype(float))
                        n4 = np.bincount(inv, weights=(tl <= BINS_S[1] + 1e-6).astype(float))
                        n7 = np.bincount(inv)
                        h4 = np.bincount(
                            inv, weights=np.where(tl <= BINS_S[1] + 1e-6, tl / 3600.0, 0.0)
                        )
                        up, un = np.divmod(uniq, nnode)
                        rows[s_i].append((up, np.full(len(up), m), un, n2, n4, n7, h4))
                if progress is not None:
                    el = time.perf_counter() - t_start
                    progress(
                        f"level {level} month {m} batch {b} tasks {a + c + nt}/{len(pairs)}: "
                        f"{sum(steps_done):,} particles in {el:.0f} s"
                    )
    out: list[tuple[DriftTable, dict[str, Any]]] = []
    for s_i, _setting in enumerate(settings):
        rs = rows[s_i]
        cols = [np.concatenate([r[c] for r in rs]) for c in range(7)] if rs else [np.zeros(0)] * 7
        order = np.lexsort((cols[2], cols[1], cols[0]))
        cols = [c[order] for c in cols]
        spec = specs[s_i] if specs is not None else None
        table = DriftTable(
            level,
            np.asarray(src, dtype=np.int32),
            np.asarray(dst, dtype=np.int32),
            cols[0].astype(np.int32),
            cols[1].astype(np.int8),
            cols[2].astype(np.int32),
            cols[3].astype(np.uint8),
            cols[4].astype(np.uint8),
            cols[5].astype(np.uint8),
            cols[6].astype(np.float32),
            n_particles,
            dict(spec) if spec is not None else {},
        )
        stats = {
            "pairs": len(src),
            "released": len(pairs),
            "no_water": int((~plan.ok).sum()),
            "seconds": time.perf_counter() - t_start,
            "particles": steps_done[s_i],
        }
        out.append((table, stats))
    return out
