"""The review findings of main 7729f60..efb5ad6 (``docs/p7-integ.md``): reproductions on
the real P7 tables and the before/after comparison of short P7 windows. Read-only on
every existing product and run; outputs go to ``data/cache/runs/p7-integ/``.

    uv run python scripts/p7_integ.py straits          # #1 and #4 on the real tables
    uv run python scripts/p7_integ.py phi              # #2 on the real coast
    uv run python scripts/p7_integ.py compare <a> <b>  # two runs under runs/p7-integ

``straits`` re-creates the strait arcs of the code before the fix (the walk table's
strait arcs for the pairs without a crossing arc **within the cap**) next to the fixed
ones (the pairs the crossing table does not hold at the level at all), at ℓ 200 km and
1.0 m/s, caps 24 and 48 h.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402

OUT = "runs/p7-integ"
LEVELS = (0, -20, -40, -60, -80, -100, -120)
H = 3600.0


class _CappedView:
    """The crossing table as the code before the fix saw it for the strait arcs: only
    the arcs within the cap count as held."""

    def __init__(self, ct: Any, arcs: dict[str, np.ndarray]) -> None:
        self._ct = ct
        self._pairs = np.stack([arcs["src"], arcs["dst"]], 1).astype(np.int64)
        self.spec = ct.spec

    def pairs_at(self, level: int) -> np.ndarray:
        return self._pairs

    def time_cap(self, time_max_s: float | None = None) -> float:
        return float(self._ct.time_cap(time_max_s))


class _OldCoast:
    def __init__(self, coast: Any, view: _CappedView) -> None:
        self.mesh = coast.mesh
        self.crossings = view


def old_arcs(coast: Any, k: int, choice: Any) -> dict[str, np.ndarray]:
    """The routing's crossing arcs of the code before the fix (efb5ad6)."""
    from eranshahr.sealevel.runtime import _with_strait_arcs

    ct = coast.crossings
    arcs = ct.at(k, choice.ell_m, choice.speed, choice.time_max_s)
    land = coast.land_fraction(k) > 0
    out: dict[str, np.ndarray] = _with_strait_arcs(
        arcs,
        coast.walk,
        k,
        land,
        _OldCoast(coast, _CappedView(ct, arcs)),  # type: ignore[arg-type]
        choice,
    )
    return out


def _set(a: dict[str, np.ndarray]) -> set[tuple[int, int]]:
    return set(zip(a["src"].tolist(), a["dst"].tolist(), strict=True))


def cmd_straits(paths: DataPaths) -> None:
    from eranshahr.sealevel.runtime import CrossingChoice
    from p7_forage import load_coast

    coast, keys = load_coast(paths, arcs="time", walk=True)
    ct = coast.crossings
    n = coast.table.n_nodes
    e, s = ct.index(200e3, 1.0)
    # the lowest level at which each undirected pair has a row (its 60" line saw water)
    pk = np.minimum(ct.src, ct.dst).astype(np.int64) * n + np.maximum(ct.src, ct.dst)
    uniq, inv = np.unique(pk, return_inverse=True)
    lowest = np.full(len(uniq), np.iinfo(np.int64).max)
    np.minimum.at(lowest, inv, ct.level.astype(np.int64))
    out: dict[str, Any] = {"inputs": keys, "levels": {}}
    for lv in LEVELS:
        row: dict[str, Any] = {}
        a, b = ct._range(lv)
        held = set(
            (np.minimum(ct.src[a:b], ct.dst[a:b]).astype(np.int64) * n
             + np.maximum(ct.src[a:b], ct.dst[a:b])).tolist()
        )  # fmt: skip
        tab_time = {
            (int(x), int(y)): float(t)
            for x, y, t in zip(ct.src[a:b], ct.dst[a:b], ct.time[a:b, e, s], strict=True)
        }
        comp = coast.components(lv)
        sets = {}
        for cap_h in (24.0, 48.0):
            ch = CrossingChoice(time_max_s=cap_h * H)
            old = old_arcs(coast, lv, ch)
            new = coast.crossing_arcs(lv, ch)
            st_old = old["month"] < 0
            st_new = new["month"] < 0
            pkey = np.minimum(old["src"], old["dst"]) * n + np.maximum(old["src"], old["dst"])
            judged = np.isin(pkey[st_old], list(held))
            nk = np.minimum(new["src"], new["dst"]) * n + np.maximum(new["src"], new["dst"])
            pos = np.searchsorted(uniq, nk[st_new])
            pos = np.minimum(pos, len(uniq) - 1)
            below = (uniq[pos] == nk[st_new]) & (lowest[pos] < lv)
            examples = []
            for i in np.flatnonzero(st_old)[judged][:5].tolist():
                src, dst = int(old["src"][i]), int(old["dst"][i])
                examples.append(
                    {
                        "src": src,
                        "dst": dst,
                        "still_water_h": float(old["time"][i]) / H,
                        "table_h": tab_time.get((src, dst), float("nan")) / H,
                        "table_reverse_h": tab_time.get((dst, src), float("nan")) / H,
                    }
                )
            # #4: inter-component arcs of the routing vs the old voyage candidates
            inter_old = comp[old["src"]] != comp[old["dst"]]
            tab = ct.at(lv, 200e3, 1.0, cap_h * H)
            cand_old = _set({k: v[comp[tab["src"]] != comp[tab["dst"]]] for k, v in tab.items()})
            route_old = _set({k: v[inter_old] for k, v in old.items()})
            inter_new = comp[new["src"]] != comp[new["dst"]]
            route_new = _set({k: v[inter_new] for k, v in new.items()})
            row[f"{cap_h:g}h"] = {
                "old_strait_directed": int(st_old.sum()),
                "old_strait_judged_by_table": int(judged.sum()),
                "new_strait_directed": int(st_new.sum()),
                "new_strait_with_60s_water_at_a_lower_level": int(below.sum()),
                "old_examples_judged": examples,
                "routing_inter_old": len(route_old),
                "voyage_candidates_old": len(cand_old),
                "routing_inter_old_missing_from_candidates": len(route_old - cand_old),
                "routing_inter_new": len(route_new),
            }
            sets[cap_h] = (_set(old), _set(new))
        row["monotone_lost_24_to_48_old"] = len(sets[24.0][0] - sets[48.0][0])
        row["monotone_lost_24_to_48_new"] = len(sets[24.0][1] - sets[48.0][1])
        out["levels"][str(lv)] = row
        print(lv, json.dumps({k: v for k, v in row.items()}, default=float)[:600], flush=True)
    d = paths.cache_dir(OUT)
    d.mkdir(parents=True, exist_ok=True)
    (d / "straits.json").write_text(json.dumps(out, indent=1) + "\n")


def cmd_phi(paths: DataPaths) -> None:
    from eranshahr.mesh.assembly import lumped_mass_vector
    from eranshahr.systems.groups import PhiOperator, isotropic_weights
    from p7_forage import load_coast

    coast, keys = load_coast(paths, arcs="time", walk=True)
    mesh = coast.mesh
    area_all = np.asarray(lumped_mass_vector(mesh), dtype=np.float64)
    w = isotropic_weights(mesh, 150_000.0)
    edges = np.asarray(mesh.edges)
    out: dict[str, Any] = {"inputs": keys, "length_m": 150_000.0, "levels": {}}
    for lv in (0, -60, -120):
        lf = coast.land_fraction(lv)
        land = lf > 0
        area = area_all * lf
        comp = coast.components(lv)
        both = land[edges[:, 0]] & land[edges[:, 1]]
        across = both & (comp[edges[:, 0]] != comp[edges[:, 1]]) & (w > 0)
        walked = coast.walkable(lv, edges[:, 0], edges[:, 1])
        wet_same = both & ~walked & (comp[edges[:, 0]] == comp[edges[:, 1]]) & (w > 0)
        sizes = np.bincount(comp[land])
        alone = np.flatnonzero(land & (sizes[np.where(comp >= 0, comp, 0)] == 1))
        node = 7 if land[7] and sizes[comp[7]] == 1 else int(alone[0])
        pop = np.zeros(mesh.n_nodes)
        pop[node] = 1000.0
        old = PhiOperator(mesh, land, area, w)
        phi_old = old.solve(pop)
        new = PhiOperator(mesh, land, area, w, walked)
        phi_new = new.solve(pop)
        other = comp != comp[node]
        out["levels"][str(lv)] = {
            "land_edges": int(both.sum()),
            "positive_edges_between_components": int(across.sum()),
            "positive_wet_edges_within_a_component": int(wet_same.sum()),
            "node": node,
            "node_component_size": int(sizes[comp[node]]),
            "persons_elsewhere_old": float((area * phi_old)[other].sum()),
            "persons_elsewhere_new": float((area * phi_new)[other].sum()),
            "mass_error_old_own": old.mass_error(phi_old, pop),
            "mass_error_old_coast": old.mass_error(phi_old, pop, comp),
            "mass_error_new_coast": new.mass_error(phi_new, pop, comp),
        }
        print(lv, out["levels"][str(lv)], flush=True)
    d = paths.cache_dir(OUT)
    d.mkdir(parents=True, exist_ok=True)
    (d / "phi.json").write_text(json.dumps(out, indent=1) + "\n")


def _snaps(d: Path) -> dict[str, np.ndarray]:
    z = np.load(d / "run" / "snapshots.npz")
    return {k: np.asarray(z[k]) for k in z.files}


def cmd_compare(paths: DataPaths, a: str, b: str) -> None:
    """Two runs (forage or farm windows) under ``runs/p7-integ``: per snapshot the total
    population, the occupied nodes and the relative L1 difference of the fields."""
    da, db = paths.cache_dir(OUT, a), paths.cache_dir(OUT, b)
    sa, sb = _snaps(da), _snaps(db)
    rows = []
    for key in sorted(set(sa) & set(sb), key=lambda k: (k.split("@")[0], float(k.split("@")[1]))):
        x, y = sa[key].astype(np.float64), sb[key].astype(np.float64)
        row: dict[str, Any] = {"key": key, "identical": bool(np.array_equal(x, y))}
        if x.ndim == 1:
            row |= {
                "sum_a": float(x.sum()),
                "sum_b": float(y.sum()),
                "occupied_a": int((x >= 1).sum()) if key.startswith("population") else None,
                "occupied_b": int((y >= 1).sum()) if key.startswith("population") else None,
                "rel_l1": float(np.abs(x - y).sum() / max(np.abs(x).sum(), 1e-300)),
                "nodes_differ": int((x != y).sum()),
            }
        else:
            row |= {
                "rel_l1": float(np.abs(x - y).sum() / max(np.abs(x).sum(), 1e-300)),
                "rows_differ": int((x != y).any(axis=tuple(range(1, x.ndim))).sum()),
            }
        rows.append(row)
    out: dict[str, Any] = {"a": a, "b": b, "snapshots": rows}
    for name in ("summary.json",):
        if (da / name).is_file() and (db / name).is_file():
            ja, jb = json.loads((da / name).read_text()), json.loads((db / name).read_text())
            if "arrivals" in ja:
                out["arrivals"] = {"a": ja["arrivals"], "b": jb["arrivals"]}
            sa_ = ja.get("series_every_100")
            sb_ = jb.get("series_every_100")
            if sa_ and sb_:
                last = sorted(set(sa_) & set(sb_), key=float)[-1]
                out["farm_last"] = {"t": last, "a": sa_[last], "b": sb_[last]}
    for name in ("crop_knowledge.parquet",):
        if (da / "run" / name).is_file():
            import pyarrow.parquet as pq

            ta = pq.read_table(da / "run" / name).to_pydict()
            tb = pq.read_table(db / "run" / name).to_pydict()
            out["crop_knowledge_rows"] = {"a": len(ta["t"]), "b": len(tb["t"])}
            out["crop_knowledge_new"] = {
                "a": {c: float(sum(v for k, v in zip(ta["crop"], ta["new"], strict=True)
                                   if k == c)) for c in sorted(set(ta["crop"]))},
                "b": {c: float(sum(v for k, v in zip(tb["crop"], tb["new"], strict=True)
                                   if k == c)) for c in sorted(set(tb["crop"]))},
            }  # fmt: skip
    dest = paths.cache_dir(OUT, f"compare-{a}-vs-{b}.json")
    dest.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float)[:4000])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("straits")
    sub.add_parser("phi")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    paths = DataPaths.default()
    if args.cmd == "straits":
        cmd_straits(paths)
    elif args.cmd == "phi":
        cmd_phi(paths)
    else:
        cmd_compare(paths, args.a, args.b)


if __name__ == "__main__":
    main()
