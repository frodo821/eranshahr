"""The sea findings of the review of main 2b318f3 (``docs/p7-sea.md``): reproductions and
diagnoses on the real P7 tables. Read-only on every existing product and run; reports
(JSON) go to ``data/cache/runs/p7-seafix/``.

    uv run python scripts/p7_seafix.py coast      # coast-node extraction, edge order
    uv run python scripts/p7_seafix.py straits    # why the table holds no row for a strait arc
    uv run python scripts/p7_seafix.py drift      # stage 2 tallies with the walk components
    uv run python scripts/p7_seafix.py linewater  # build the line-water product (time2)

``straits`` takes the strait arcs the routing adds today (the walk table's wet pairs
the crossing table does not hold at the level, ``EraCoast.crossing_arcs``: time table,
walk table v3, ℓ 200 km, 1.0 m/s, cap 48 h) and, per pair, re-draws its 60" line exactly
as the crossing table did (``lines_of_pairs``, ``sea_masks``, ``line_checks``) to say why
the table holds no row: an end not a coastal node; the line dropped by the pre-filter;
at the level no water on the line, too much water, too much land, an islet, an end
without land; or the line is an arc but both directions were dropped by the store cap
(no passable month, or slower than ``T_store`` at every ``ell`` and speed).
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

from eranshahr.data import DataPaths  # noqa: E402

OUT = "runs/p7-seafix"
LEVELS = (0, -20, -40, -60, -80, -100, -120)
H = 3600.0


def _write(paths: DataPaths, name: str, obj: Any, out: str = OUT) -> None:
    d = paths.cache_dir(out)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")
    print(f"wrote {d / name}", flush=True)


# ---------------------------------------------------------------------- coast


def coast_counts(table: Any, edges: np.ndarray) -> dict[str, int]:
    """Coastal nodes with the legacy extraction in the edge order given, reversed, with
    the columns swapped, and with the order-independent extraction."""
    from eranshahr.sealevel.crossings import coastal_nodes

    e = np.asarray(edges, dtype=np.int64)
    fixed = coastal_nodes(table, e, order_free=True)
    legacy = coastal_nodes(table, e)
    return {
        "legacy": int(legacy.sum()),
        "legacy_reversed": int(coastal_nodes(table, e[::-1]).sum()),
        "legacy_swapped_columns": int(coastal_nodes(table, e[:, ::-1]).sum()),
        "fixed": int(fixed.sum()),
        "fixed_reversed": int(coastal_nodes(table, e[::-1], order_free=True).sum()),
        "legacy_not_fixed": int((legacy & ~fixed).sum()),
        "fixed_not_legacy": int((fixed & ~legacy).sum()),
    }


def cmd_coast(paths: DataPaths) -> None:
    import s0_sealevel as s0
    from eranshahr.sealevel.tables import SeaLevelTable

    mesh, mpath = s0.p7_mesh(paths)
    tpath, _ = s0.table_path(paths, mpath, 5)
    table = SeaLevelTable.load(tpath)
    out: dict[str, Any] = dict(coast_counts(table, np.asarray(mesh.edges, dtype=np.int64)))
    out.update(mesh=mpath.name, table=tpath.name, nodes=int(mesh.n_nodes))
    print(json.dumps(out, indent=1))
    _write(paths, "coast.json", out)


# ---------------------------------------------------------------------- line water


def line_water_path(paths: DataPaths) -> tuple[Path, dict[str, Any]]:
    """The line-water product of the walk table's wet pairs (``docs/p7-sea.md``)."""
    import p7_fix
    import p7_land
    from eranshahr.data.cache import cache_key
    from eranshahr.sealevel.crossings import CROSSINGS_VERSION

    wpath, _wspec, _mesh, _t = p7_fix.walk_path(paths)
    import s0_sealevel as s0

    _m, mpath = s0.p7_mesh(paths)
    tpath, _ = s0.table_path(paths, mpath, 5)
    spec = {
        "kind": "line-water",
        "version": CROSSINGS_VERSION,
        "mesh": mpath.stem,
        "table": tpath.name,
        "walk": wpath.name,
        "pairs": "walk pairs wet at some level",
        "sample_m": p7_land.crossing_params("time2").sample_m,
        "seeds": "S0 ocean seed, former sea at 0 m with the marginal seas (build_crossings)",
    }
    return paths.cache_dir("sealevel", f"line-water-{cache_key(spec)}.npz"), spec


def load_line_water(paths: DataPaths) -> Any:
    from eranshahr.sealevel.crossings import LineWater

    path, _spec = line_water_path(paths)
    return LineWater.load(path)


def cmd_linewater(paths: DataPaths) -> None:
    import p7_fix
    import p7_land
    import s0_sealevel as s0
    from eranshahr.sealevel.crossings import build_line_water

    path, spec = line_water_path(paths)
    if path.is_file():
        print(f"cached: {path}")
        return
    t0 = time.perf_counter()
    walk = p7_fix.load_walk(paths)
    mesh, _mpath = s0.p7_mesh(paths)
    pairs = walk.pairs[(walk.gap > 0).any(axis=0)]
    grid = s0.etopo60()
    lw = build_line_water(
        grid, np.asarray(mesh.nodes, dtype=np.float64), pairs, walk.levels.tolist(),
        p7_land.crossing_params("time2"), radius=float(mesh.radius), spec=spec,
        progress=lambda m: print(m, flush=True),
    )  # fmt: skip
    lw.save(path)
    out = {
        "file": str(path),
        "pairs": len(lw.pairs),
        "levels": [int(lw.levels[0]), int(lw.levels[-1])],
        "seen_per_level": {str(int(lv)): int(lw.water[k].sum()) for k, lv in enumerate(lw.levels)},
        "seconds": time.perf_counter() - t0,
        "spec": spec,
    }
    _write(paths, "line-water.json", out)


# ---------------------------------------------------------------------- straits


def _pair_key(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    lo = np.minimum(a, b).astype(np.int64)
    hi = np.maximum(a, b).astype(np.int64)
    out: np.ndarray = lo * n + hi
    return out


def strait_pairs(coast: Any, k: int, choice: Any) -> tuple[np.ndarray, np.ndarray]:
    """The strait arcs the routing adds at ``k`` (rows of ``crossing_arcs`` with month -1),
    as undirected pairs ``(lo, hi)`` and their 15" gap (m)."""
    arcs = coast.crossing_arcs(k, choice)
    st = arcs["month"] == -1
    src, dst, gap = arcs["src"][st], arcs["dst"][st], arcs["gap"][st]
    one = src < dst
    order = np.lexsort((dst[one], src[one]))
    return np.stack([src[one], dst[one]], 1)[order], gap[one][order]


def classify(
    chk: dict[str, np.ndarray],
    kept: np.ndarray,
    candidate: np.ndarray,
    fastest: np.ndarray | None,
    t_store: float,
) -> np.ndarray:
    """One cause per line (see the module docstring), in the order of the tests."""
    cause = np.full(len(kept), "", dtype=object)

    def put(mask: np.ndarray, name: str) -> None:
        free = cause == ""
        cause[mask & free] = name

    put(~chk["has_water"], "no_60s_water")
    put(~chk["ends_ok"], "end_not_land")
    put(~chk["gap_ok"], "gap_over_pre_filter")
    put(~chk["land_ok"], "land_over_max")
    put(~chk["islet_ok"], "islet_over_max")
    put(~kept, "pre_filter")
    put(~candidate, "not_candidate")
    if fastest is not None:
        put(~np.isfinite(fastest), "store_cap_impassable")
        put(np.isfinite(fastest) & (fastest > t_store * (1 + 1e-6)), "store_cap_slow")
    put(np.ones(len(kept), dtype=bool), "unexplained")
    return cause


def cmd_straits(paths: DataPaths, levels: tuple[int, ...], arcs: str = "time") -> None:
    import p7_land
    import s0_sealevel as s0
    from eranshahr.ocean.globalfield import global_cache_dir
    from eranshahr.sealevel.crossings import (
        arc_times,
        coastal_nodes,
        level_arcs,
        line_checks,
        line_gaps,
        lines_of_pairs,
        sample_states,
    )
    from eranshahr.sealevel.currents import ERA_LEVELS, era_field, era_level, index_products
    from eranshahr.sealevel.runtime import CrossingChoice
    from eranshahr.sealevel.tables import MARGINAL_SEAS, OCEAN_SEED, sea_masks
    from p7_forage import load_coast

    t0 = time.perf_counter()
    coast, keys = load_coast(paths, arcs=arcs, walk=True)
    ct, table, mesh = coast.crossings, coast.table, coast.mesh
    n = int(table.n_nodes)
    prm = p7_land.crossing_params(arcs)
    choice = CrossingChoice()
    edges = np.asarray(mesh.edges, dtype=np.int64)
    legacy = coastal_nodes(table, edges)
    fixed = coastal_nodes(table, edges, order_free=True)
    # the lowest level at which the table holds a pair (either direction)
    row_key = _pair_key(ct.src, ct.dst, n)
    uk, inv = np.unique(row_key, return_inverse=True)
    lowest = np.full(len(uk), 10_000, dtype=np.int64)
    np.minimum.at(lowest, inv, ct.level.astype(np.int64))
    del row_key, inv
    per_level = {k: strait_pairs(coast, k, choice) for k in levels}
    allp = np.unique(np.concatenate([per_level[k][0] for k in levels]), axis=0)
    grid = s0.etopo60()
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    radius = float(mesh.radius)
    from scipy.spatial import cKDTree

    owners = cKDTree(nodes) if prm.islet_land == "foreign" else None
    lines = lines_of_pairs(nodes, allp[:, 0].astype(np.int32), allp[:, 1].astype(np.int32),
                           grid, prm, radius, owners)  # fmt: skip
    print(f"inputs {time.perf_counter() - t0:.0f} s: {len(allp)} pairs", flush=True)
    seeds = (OCEAN_SEED,)
    former, _d, _i = sea_masks(grid, 0.0, (*seeds, *MARGINAL_SEAS.values()))
    lv_all = table.levels.tolist()
    oc, de, _i = sea_masks(grid, float(min(lv_all)), seeds, former=former)
    g_lo = line_gaps(lines, oc | de)
    oc, de, _i = sea_masks(grid, float(max(lv_all)), seeds, former=former)
    g_hi = line_gaps(lines, oc | de)
    del oc, de, _i
    kept = (
        (g_lo <= prm.gap_max_m * (1 + 1e-12))
        & (g_hi > 0)
        & (lines.length - g_hi <= prm.land_max_m * (1 + 1e-12))
    )
    index = index_products(global_cache_dir(paths))
    eras = tuple(sorted(ERA_LEVELS, reverse=True))
    fields: dict[float, Any] = {}
    out: dict[str, Any] = {
        "inputs": keys,
        "choice": {"ell_m": choice.ell_m, "speed": choice.speed, "cap_h": 48},
        "coastal_nodes": {"legacy": int(legacy.sum()), "fixed": int(fixed.sum())},
        "levels": {},
    }
    akey = _pair_key(allp[:, 0], allp[:, 1], n)
    pos_lo = np.searchsorted(uk, akey)
    pos_lo = np.minimum(pos_lo, len(uk) - 1)
    held_any = uk[pos_lo] == akey
    low_of = np.where(held_any, lowest[pos_lo], 10_000)
    detail: dict[str, Any] = {}
    for k in levels:
        t1 = time.perf_counter()
        pairs, gap15 = per_level[k]
        pk = _pair_key(pairs[:, 0], pairs[:, 1], n)
        sel = np.searchsorted(akey, pk)
        sub = lines.subset(np.isin(np.arange(len(allp)), sel))
        assert np.array_equal(sub.i, pairs[:, 0])
        assert np.array_equal(sub.j, pairs[:, 1])
        oc, de, _i = sea_masks(grid, float(k), seeds, former=former)
        st = sample_states(sub, oc, de)
        del oc, de, _i
        lf = table.land_fraction(k)
        chk = line_checks(sub, st, lf, prm)
        cand = legacy[pairs[:, 0]] & legacy[pairs[:, 1]]
        cand_fixed = fixed[pairs[:, 0]] & fixed[pairs[:, 1]]
        kp = kept[sel]
        # times of the lines that are arcs at k and pass the pre-filter
        era = float(era_level(float(k), eras))
        if era not in fields:
            fields.clear()
            fields[era] = era_field(index, era)
        geo_ok = chk["ok"] & kp
        fastest = np.full(len(pairs), np.inf)
        if geo_ok.any():
            gsub = sub.subset(geo_ok)
            st_g = sample_states_subset(sub, st, geo_ok)
            la = level_arcs(gsub, st_g, k, lf, fields[era].cells, prm)
            (at,) = arc_times(gsub, [la], fields[era], prm)
            f = at.time.reshape(2, -1, len(la.line)).min(axis=1)  # per direction
            both = f.min(axis=0)  # fastest of the two directions
            tmp = np.full(gsub.n_lines, np.inf)
            tmp[la.line] = both
            fastest[geo_ok] = tmp
        cause = classify(chk, kp, cand, fastest, prm.time_store_max_s)
        comp = coast.components(k)
        cross = comp[pairs[:, 0]] != comp[pairs[:, 1]]
        wk = _pair_key(coast.walk.pairs[:, 0], coast.walk.pairs[:, 1], n)
        is_edge = coast.walk.is_edge[np.searchsorted(wk, pk)]
        reach = reachability(coast, k, choice, pairs[(cause != "no_60s_water")])
        lower = low_of[sel] < k
        names, counts = np.unique(cause.astype(str), return_counts=True)
        by_cause = {str(a): int(b) for a, b in zip(names, counts, strict=True)}
        by_cause_lower = {str(a): int(((cause == a) & lower).sum()) for a in names}
        rec = {
            "strait_pairs": len(pairs),
            "strait_arcs_directed": int(2 * len(pairs)),
            "held_at_a_lower_level_pairs": int(lower.sum()),
            "held_at_a_lower_level_directed": int(2 * lower.sum()),
            "held_at_any_level_pairs": int(held_any[sel].sum()),
            "not_candidate_legacy": int((~cand).sum()),
            "not_candidate_fixed": int((~cand_fixed).sum()),
            "cause_pairs": by_cause,
            "cause_pairs_held_lower": by_cause_lower,
            "has_60s_water_pairs": int(chk["has_water"].sum()),
            "cause_pairs_between_components": {
                str(a): int(((cause == a) & cross).sum()) for a in names
            },
            "cause_pairs_mesh_edge": {str(a): int(((cause == a) & is_edge).sum()) for a in names},
            "reachability": reach,
            "no_water_gap15_over_10km_lat": _q(
                coast_lat(coast)[pairs[~chk["has_water"] & (gap15 > 10_000), 0]]
            ),
            "gap15_km_quantiles_no_water": _q(gap15[~chk["has_water"]] / 1e3),
            "gap15_km_quantiles_with_water": _q(gap15[chk["has_water"]] / 1e3),
            "gap60_km_quantiles_with_water": _q(chk["gap"][chk["has_water"]] / 1e3),
            "seconds": time.perf_counter() - t1,
        }
        out["levels"][str(k)] = rec
        detail[str(k)] = {
            "pairs": pairs.tolist(),
            "cause": cause.astype(str).tolist(),
            "gap15": gap15.tolist(),
            "gap60": chk["gap"].tolist(),
            "islet": chk["islet"].tolist(),
            "fastest_s": [float(x) for x in fastest],
        }
        print(f"level {k}: {json.dumps(rec)}", flush=True)
    out["seconds"] = time.perf_counter() - t0
    tag = "" if arcs == "time" else f"-{arcs}"
    _write(paths, f"straits{tag}.json", out)
    _write(paths, f"straits{tag}-detail.json", detail)


def coast_lat(coast: Any) -> np.ndarray:
    from eranshahr.space.sphere import unit_to_lonlat

    out: np.ndarray = unit_to_lonlat(np.asarray(coast.mesh.nodes))[:, 1]
    return out


def reachability(coast: Any, k: int, choice: Any, drop: np.ndarray) -> dict[str, int]:
    """Groups of land components joined by the routing's crossing arcs at ``k`` (all of
    them, and without the strait pairs ``drop``): the number of groups and of land nodes
    outside the group of the largest component."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    comp = coast.components(k)
    arcs = coast.crossing_arcs(k, choice)
    n = len(comp)
    land = comp >= 0
    nk = _pair_key(drop[:, 0], drop[:, 1], n) if len(drop) else np.zeros(0, np.int64)
    out: dict[str, int] = {}
    for name, cut in (("all", np.zeros(len(arcs["src"]), bool)),
                      ("without", np.isin(_pair_key(arcs["src"], arcs["dst"], n), nk)
                       & (arcs["month"] == -1))):  # fmt: skip
        s, d = arcs["src"][~cut], arcs["dst"][~cut]
        ok = land[s] & land[d]
        g = sp.coo_matrix((np.ones(int(ok.sum())), (comp[s[ok]], comp[d[ok]])), shape=(n, n))
        _c, lab = connected_components(g, directed=False)
        lab_land = lab[comp[land]]
        roots = np.unique(comp[land])
        big = np.bincount(lab_land).argmax()
        out[f"groups_{name}"] = int(np.unique(lab[roots]).size)
        out[f"nodes_outside_largest_{name}"] = int((lab_land != big).sum())
    return out


# ---------------------------------------------------------------------- drift


STAGE2_MERGED = "runs/p7-drift-stage2-merged"


def cmd_drift(paths: DataPaths, merged: str, arcs: str) -> None:
    """Stage 2's merged tables (``merged``) tallied with the S0 and the walk components
    (review #2: same particles, only the components change), the pairs the walk
    components would select from the crossing product ``arcs`` and how many of them the
    tables hold, and the split-sample tally (review §5.2)."""
    import p7_sea
    from eranshahr.sealevel.drift_arcs import DriftTable

    d = paths.cache_dir(merged)
    rows = []
    for level in p7_sea.STAGE2_LEVELS:
        s0i = p7_sea.table_inputs(paths, level, arcs, "s0")
        wki = p7_sea.table_inputs(paths, level, arcs, "walk")
        n = len(s0i["components"])
        for i, (_prm, key) in enumerate(p7_sea.stage2_settings()):
            t = DriftTable.load(d / f"table-L{level}-{i}.npz")
            tk = t.src.astype(np.int64) * n + t.dst.astype(np.int64)
            wk = wki["src"] * n + wki["dst"]
            rec: dict[str, Any] = {
                "level": level,
                "key": list(key),
                "table_pairs": len(t.src),
                "s0_pairs": len(s0i["src"]),
                "walk_pairs": len(wki["src"]),
                "walk_pairs_not_in_table": int((~np.isin(wk, tk)).sum()),
                "table_pairs_not_walk_selected": int((~np.isin(tk, wk)).sum()),
                "s0": p7_sea.summarise(t, s0i["components"]),
                "walk": p7_sea.summarise(t, wki["components"]),
            }
            rows.append(rec)
            print(f"L{level} {key}: ge0.5 s0 {rec['s0']['pairs_best_target_4d_ge_0.5']} "
                  f"walk {rec['walk']['pairs_best_target_4d_ge_0.5']}, walk pairs "
                  f"{rec['walk_pairs']} not in table {rec['walk_pairs_not_in_table']}; split "
                  f"{json.dumps(rec['s0']['split_best_month_4d'])}", flush=True)  # fmt: skip
    _write(paths, f"drift-{Path(merged).name}-{arcs}.json", {"merged": merged, "arcs": arcs,
                                                            "rows": rows})  # fmt: skip


# ---------------------------------------------------------------------- rebuild metrics


TABLE_COLUMNS = ("gap", "land", "flags", "era", "time", "month", "ok_months")
REACH_LEVELS = (0, -60, -120)


def _directed(arcs: dict[str, np.ndarray]) -> dict[str, int]:
    st = arcs["month"] == -1
    return {"table": int((~st).sum()), "strait": int(st.sum()), "all": len(st)}


def cmd_tables(paths: DataPaths) -> None:
    """The ``time2`` crossing table against the ``time`` table (rows per level, whether
    every old row is kept with the same values; the times to a relative difference, as
    a build of other levels differs in the last float32 bit, ``docs/p7-sea.md``) and the
    routing's arcs of the two input sets (``time`` with the legacy strait rule, ``time2``
    with the line water) at ℓ 200 km, 1.0 m/s, cap 48 h: table arcs, strait arcs, and
    the groups of land components joined by crossings (``docs/p7-sea.md`` §5)."""
    from eranshahr.sealevel.runtime import CrossingChoice
    from p7_forage import load_coast

    t0 = time.perf_counter()
    old, okeys = load_coast(paths, arcs="time", walk=True)
    new, nkeys = load_coast(paths, arcs="time2", walk=True)
    a, b = old.crossings, new.crossings
    n = int(old.table.n_nodes)
    out: dict[str, Any] = {"inputs_time": okeys, "inputs_time2": nkeys,
                           "rows": {"time": len(a.level), "time2": len(b.level)},
                           "spec_time2": b.spec, "levels": {}}  # fmt: skip
    kept_all, same_all, max_rel = True, True, 0.0
    choice = CrossingChoice()
    for lv in old.table.levels.tolist():
        ra, rb = a._range(lv), b._range(lv)
        ka = a.src[ra[0] : ra[1]].astype(np.int64) * n + a.dst[ra[0] : ra[1]]
        kb = b.src[rb[0] : rb[1]].astype(np.int64) * n + b.dst[rb[0] : rb[1]]
        pos = np.searchsorted(kb, ka)
        pos = np.minimum(pos, max(len(kb) - 1, 0))
        found = (kb[pos] == ka) if len(kb) else np.zeros(len(ka), bool)
        kept = bool(found.all())
        same = kept and all(
            np.array_equal(getattr(a, c)[ra[0] : ra[1]], getattr(b, c)[rb[0] : rb[1]][pos])
            for c in TABLE_COLUMNS
            if c != "time"
        )
        rel = 0.0
        if kept and len(ka):
            ta = a.time[ra[0] : ra[1]].astype(np.float64)
            tb = b.time[rb[0] : rb[1]][pos].astype(np.float64)
            same &= bool(np.array_equal(np.isfinite(ta), np.isfinite(tb)))
            fin = np.isfinite(ta) & np.isfinite(tb)
            rel = float((np.abs(ta - tb)[fin] / np.abs(ta[fin])).max(initial=0.0))
        kept_all &= kept
        same_all &= same
        max_rel = max(max_rel, rel)
        rec: dict[str, Any] = {"rows_time": len(ka), "rows_time2": len(kb),
                               "old_rows_kept": kept, "old_rows_same": same,
                               "time_max_rel_diff": rel}  # fmt: skip
        if lv in LEVELS:
            ao, an = old.crossing_arcs(lv, choice), new.crossing_arcs(lv, choice)
            rec["arcs_time"] = _directed(ao)
            rec["arcs_time2"] = _directed(an)
            comp = new.components(lv)
            for name, arcs in (("time", ao), ("time2", an)):
                rec[f"between_components_{name}"] = int(
                    (comp[arcs["src"]] != comp[arcs["dst"]]).sum()
                )
            if lv in REACH_LEVELS:
                rec["reach_time"] = reachability(old, lv, choice, np.zeros((0, 2), np.int64))
                rec["reach_time2"] = reachability(new, lv, choice, np.zeros((0, 2), np.int64))
        out["levels"][str(lv)] = rec
    out["old_rows_kept"] = kept_all
    out["old_rows_same"] = same_all
    out["time_max_rel_diff"] = max_rel
    out["seconds"] = time.perf_counter() - t0
    for lv in LEVELS:
        r = out["levels"][str(lv)]
        print(lv, json.dumps({k: v for k, v in r.items()}), flush=True)
    _write(paths, "tables.json", out)


def cmd_drift_compare(paths: DataPaths, old: str, new: str) -> None:
    """Per level and setting, the pairs both merged tables hold (stage 2 and the
    rebuild), tallied with the walk components: the best month's 4-day target share,
    its mean absolute difference and the pairs at or above 0.5 in each."""
    import p7_sea
    from eranshahr.sealevel.drift_arcs import DriftTable

    rows = []
    for level in p7_sea.STAGE2_LEVELS:
        comp = p7_sea.table_inputs(paths, level, "time", "walk")["components"]
        n = len(comp)
        for i, (_prm, key) in enumerate(p7_sea.stage2_settings()):
            ta = DriftTable.load(paths.cache_dir(old) / f"table-L{level}-{i}.npz")
            tb = DriftTable.load(paths.cache_dir(new) / f"table-L{level}-{i}.npz")
            ba, bb = _best(ta, comp), _best(tb, comp)
            ka = ta.src.astype(np.int64) * n + ta.dst
            kb = tb.src.astype(np.int64) * n + tb.dst
            common, ia, ib = np.intersect1d(ka, kb, return_indices=True)
            da, db = ba[ia], bb[ib]
            rows.append({
                "level": level, "key": list(key), "pairs_old": len(ka), "pairs_new": len(kb),
                "common": len(common), "old_only": len(ka) - len(common),
                "mean_abs_diff": float(np.abs(da - db).mean()) if len(common) else None,
                "ge_0.5_old_common": int((da >= 0.5).sum()),
                "ge_0.5_new_common": int((db >= 0.5).sum()),
                "ge_0.5_new_all": int((bb >= 0.5).sum()),
                "ge_0.5_new_only": int((np.delete(bb, ib) >= 0.5).sum()),
            })  # fmt: skip
            print(json.dumps(rows[-1]), flush=True)
    _write(paths, "drift-compare.json", {"old": old, "new": new, "rows": rows})


def _best(t: Any, comp: np.ndarray) -> np.ndarray:
    """Per pair the best month's share of particles on the target's component in 4 days."""
    pr = t.pair.astype(np.int64)
    tgt = comp[t.dst[pr]] == comp[t.node.astype(np.int64)]
    per = np.bincount(pr * 13 + t.month.astype(np.int64),
                      weights=np.where(tgt, t.n4.astype(float), 0.0),
                      minlength=len(t.src) * 13).reshape(len(t.src), 13)  # fmt: skip
    out: np.ndarray = per.max(axis=1) / t.n_particles
    return out


# ---------------------------------------------------------------------- judge

# pre-registered (docs/p7-sea.md §5, committed before the rebuild)
LEGACY_ROWS = 11_022_272
ROWS_BAND = (1.12, 1.60)  # time2 rows / time rows
ARCS_BAND = (1.12, 1.60)  # table arcs within 48 h at 0 m, time2 / time
STRAIT_R1 = {0: 1754, -20: 828, -40: 714, -60: 806, -80: 862, -100: 736, -120: 706}
REACH_LEGACY = {0: (184, 865), -60: (219, 997), -120: (221, 1043)}
REACH_SLACK = (5, 25)  # groups, nodes outside the largest group
DRIFT_PAIRS_OLD = {0: 70_380, -50: 59_291, -100: 44_601, -120: 42_467}
DRIFT_PAIRS_MAX = 1.6
COMMON_GE05_TOL = 0.10
COMMON_MAD_MAX = 0.03
SPLIT_RATIO = {"vp=0.25": (0.75, 0.95), "vp=0": (0.70, 0.95)}
LOST_BAND = (0.60, 0.80)
TIME_REL_MAX = 1e-6


def cmd_judge(paths: DataPaths) -> None:
    """The pre-registered judgements (``docs/p7-sea.md`` §5) from ``tables.json``,
    ``straits-time2.json``, ``drift-compare.json`` and the rebuild's ``summary.json``."""
    d = paths.cache_dir(OUT)

    def load(name: str) -> Any:
        f = d / name
        return json.loads(f.read_text()) if f.is_file() else None

    res: list[dict[str, Any]] = []

    def put(item: str, ok: bool | None, value: Any, want: str) -> None:
        res.append({"item": item, "pass": ok, "value": value, "want": want})

    tb = load("tables.json")
    if tb is not None:
        rows = tb["rows"]["time2"]
        put("P2 rows", ROWS_BAND[0] <= rows / LEGACY_ROWS <= ROWS_BAND[1], rows,
            f"{ROWS_BAND} x {LEGACY_ROWS}")  # fmt: skip
        put("P3 old rows kept, same values", bool(tb["old_rows_kept"] and tb["old_rows_same"]
            and tb["time_max_rel_diff"] <= TIME_REL_MAX),
            [tb["old_rows_kept"], tb["old_rows_same"], tb["time_max_rel_diff"]],
            f"kept, same, time rel <= {TIME_REL_MAX}")  # fmt: skip
        a0 = tb["levels"]["0"]
        r = a0["arcs_time2"]["table"] / a0["arcs_time"]["table"]
        put("P4 table arcs 0 m", ARCS_BAND[0] <= r <= ARCS_BAND[1], r, str(ARCS_BAND))
        for lv, want in STRAIT_R1.items():
            got = tb["levels"][str(lv)]["arcs_time2"]["strait"]
            put(f"P5 strait arcs {lv} m", got == want, got, str(want))
        for lv, (g, o) in REACH_LEGACY.items():
            rr = tb["levels"][str(lv)]["reach_time2"]
            ok = rr["groups_all"] <= g + REACH_SLACK[0] and (
                rr["nodes_outside_largest_all"] <= o + REACH_SLACK[1]
            )
            put(f"P6 reach {lv} m", ok, [rr["groups_all"], rr["nodes_outside_largest_all"]],
                f"<= ({g}+{REACH_SLACK[0]}, {o}+{REACH_SLACK[1]})")  # fmt: skip
    st = load("straits-time2.json")
    if st is not None:
        for lv, r in st["levels"].items():
            c = r["cause_pairs"]
            put(f"P7 strait causes {lv} m", set(c) <= {"no_60s_water"}, c, "only no_60s_water")
    dc = load("drift-compare.json")
    if dc is not None:
        for r in dc["rows"]:
            tag = f"{r['level']} m {r['key'][0]}"
            put(f"D1 pairs {tag}", r["old_only"] == 0 and
                r["pairs_new"] <= DRIFT_PAIRS_MAX * DRIFT_PAIRS_OLD[r["level"]]
                and r["pairs_new"] >= DRIFT_PAIRS_OLD[r["level"]],
                [r["pairs_new"], r["old_only"]],
                f"[{DRIFT_PAIRS_OLD[r['level']]}, x{DRIFT_PAIRS_MAX}], old_only 0")  # fmt: skip
            old, new = r["ge_0.5_old_common"], r["ge_0.5_new_common"]
            ok = abs(new - old) <= COMMON_GE05_TOL * max(old, 1)
            put(f"D2 common >=0.5 {tag}", ok, [old, new], f"within {COMMON_GE05_TOL:.0%}")
            put(f"D3 common mean |diff| {tag}", r["mean_abs_diff"] <= COMMON_MAD_MAX,
                r["mean_abs_diff"], f"<= {COMMON_MAD_MAX}")  # fmt: skip
    sm_path = paths.cache_dir("runs/p7-sea-drift-merged") / "summary.json"
    if sm_path.is_file():
        sm = json.loads(sm_path.read_text())
        for r in sm["settings"]:
            tag = f"{r['level']} m {r['key'][0]}"
            sp = r["split_best_month_4d"]
            ratio = sp["held_out_reached"] / sp["best_same_particles_reached"]
            lo, hi = SPLIT_RATIO[r["key"][0]]
            put(f"D4 split held-out < selection {tag}", sp["held_out"] < sp["select"],
                [sp["held_out"], sp["select"]], "held_out < select")  # fmt: skip
            put(f"D5 split ratio {tag}", lo <= ratio <= hi, ratio, f"[{lo}, {hi}]")
            put(f"D6 lost 7 d {tag}", LOST_BAND[0] <= r["lost_7d"] <= LOST_BAND[1],
                r["lost_7d"], str(LOST_BAND))  # fmt: skip
    for r in res:
        print(f"{r['item']}: {'PASS' if r['pass'] else 'FAIL'} {r['value']} (want {r['want']})")
    _write(paths, "judge.json", {"results": res})


def cmd_jobs(paths: DataPaths, prefix: str) -> None:
    """Per Modal job (run dirs ``runs/<prefix>*``): spawn, container start and finish
    (UTC), the wait from spawn to start, the container time, RSS and the cost floor."""
    import datetime as dt

    def utc(x: float | None) -> str | None:
        return None if x is None else dt.datetime.fromtimestamp(x, dt.UTC).isoformat()[:19]

    rows = []
    for d in sorted(paths.cache_dir("runs").glob(f"{prefix}*")):
        f = d / "meta.json"
        if not f.is_file():
            continue
        m = json.loads(f.read_text())
        st = m.get("started_at")
        rows.append({
            "job": d.name, "returncode": m.get("returncode"), "spawned": utc(m.get("spawned_at")),
            "started": utc(st), "finished": utc(m.get("finished_at")),
            "wait_s": None if st is None else st - m["spawned_at"],
            "container_h": m["container_s"] / 3600.0, "max_rss_gb": m["max_rss_gb"],
            "cost_usd_floor": m["cost_usd_floor"],
        })  # fmt: skip
    tot = {
        "jobs": len(rows),
        "container_h": sum(r["container_h"] for r in rows),
        "cost_usd_floor": sum(r["cost_usd_floor"] for r in rows),
        "container_h_range": [min((r["container_h"] for r in rows), default=None),
                              max((r["container_h"] for r in rows), default=None)],
        "max_rss_gb": max((r["max_rss_gb"] for r in rows), default=None),
        "first_spawn": min((r["spawned"] for r in rows), default=None),
        "last_finish": max((r["finished"] or "" for r in rows), default=None),
    }  # fmt: skip
    print(json.dumps(tot, indent=1))
    _write(paths, f"jobs-{prefix}.json", {"total": tot, "jobs": rows})


def sample_states_subset(lines: Any, states: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """``states`` (per sample of ``lines``) of the lines where ``keep``."""
    s_keep = np.repeat(keep, np.diff(lines.offset))
    out: np.ndarray = states[s_keep]
    return out


def _q(x: np.ndarray) -> dict[str, float] | None:
    if len(x) == 0:
        return None
    return {q: float(np.quantile(x, float(q))) for q in ("0", "0.25", "0.5", "0.75", "1")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("coast")
    sub.add_parser("linewater")
    sub.add_parser("tables")
    dc = sub.add_parser("drift-compare")
    dc.add_argument("--old", default=STAGE2_MERGED)
    dc.add_argument("--new", default="runs/p7-sea-drift-merged")
    sub.add_parser("judge")
    jb = sub.add_parser("jobs")
    jb.add_argument("--prefix", default="p7sea-drift-L")
    dr = sub.add_parser("drift")
    dr.add_argument("--merged", default=STAGE2_MERGED)
    dr.add_argument("--arcs", default="time")
    s = sub.add_parser("straits")
    s.add_argument("--levels", type=int, nargs="+", default=list(LEVELS))
    s.add_argument("--arcs", default="time")
    args = ap.parse_args()
    paths = DataPaths.default()
    if args.cmd == "coast":
        cmd_coast(paths)
    elif args.cmd == "linewater":
        cmd_linewater(paths)
    elif args.cmd == "drift":
        cmd_drift(paths, args.merged, args.arcs)
    elif args.cmd == "tables":
        cmd_tables(paths)
    elif args.cmd == "drift-compare":
        cmd_drift_compare(paths, args.old, args.new)
    elif args.cmd == "judge":
        cmd_judge(paths)
    elif args.cmd == "jobs":
        cmd_jobs(paths, args.prefix)
    elif args.cmd == "straits":
        cmd_straits(paths, tuple(args.levels), args.arcs)


if __name__ == "__main__":
    main()
