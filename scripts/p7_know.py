"""P7 know: the ghost-knowledge diagnosis, the metrics and the judgement of
docs/p7-know.md.

    uv run python scripts/p7_know.py ghost <out.json> <run>
    uv run python scripts/p7_know.py metrics <out.json> <runs...> --ref <old width run>
    uv run python scripts/p7_know.py judge <metrics.json> <prefix> --out <judge.json>

Run dirs are full paths (the Modal ``out/runs/<name>``) or names under ``data/cache/runs``.
Read-only on the runs. The thresholds are the registered ones (docs/p7-know.md §6); they
are not tuned here.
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

HOLDERS = (0.0, 1.0, 5.0)
"""The population thresholds of the ghost counts (persons; 0: exactly empty)."""
FARMING = 0.05
"""A node farms when its crop labour share is above this (as ``p7_win.py``)."""
REGIONS = ("africa", "europe", "anatolia", "levant", "arabia", "south_asia", "east_asia",
           "japan", "sunda", "wallacea", "sahul", "north_asia", "beringia", "americas")  # fmt: skip


def _resolve(r: str) -> Path:
    from eranshahr.data import DataPaths

    p = Path(r)
    return p if p.is_absolute() else DataPaths.default().cache_dir("runs") / r


_GEO: dict[str, Any] = {}


def geo() -> dict[str, Any]:
    """The mesh, its regions, the era coast and the centre nodes (loaded once)."""
    if _GEO:
        return _GEO
    from eranshahr.data import DataPaths
    from eranshahr.data.domestication import DOMESTICATION_CENTRES, centre_nodes
    from eranshahr.data.metallurgy import METAL_CENTRES
    from eranshahr.systems.arrival import region_nodes
    from p7_forage import load_inputs

    inputs = load_inputs(DataPaths.default())
    mesh = inputs.mesh
    n = mesh.n_nodes
    crop_c = np.zeros(n, bool)
    for c in DOMESTICATION_CENTRES:
        crop_c[centre_nodes(c, mesh)] = True
    metal_c: dict[str, np.ndarray] = {}
    for mc in METAL_CENTRES:
        m = metal_c.setdefault(mc.key, np.zeros(n, bool))
        m[centre_nodes(mc, mesh)] = True
    _GEO.update(mesh=mesh, n=n, regions=region_nodes(mesh), coast=inputs.coast,
                crop_centres=crop_c, metal_centres=metal_c)  # fmt: skip
    return _GEO


def _land(t: float) -> np.ndarray:
    coast = geo()["coast"]
    out: np.ndarray = np.asarray(coast.land_fraction(coast.step(t)), dtype=np.float64) > 0
    return out


def _table(path: Path) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    if not path.exists():
        return {}
    tab = pq.read_table(path)
    return {c: np.asarray(tab.column(c).to_pylist(), dtype=object) for c in tab.column_names}


# -- the ghosts (docs/p7-know.md §1) --------------------------------------------------------


def ghost_metrics(run: Path) -> dict[str, Any]:
    """Nodes knowing a key (crop, or tool when the run has them) with a population at or
    below / below each threshold of :data:`HOLDERS`, every 25 years (``trace.npz``):
    the count at the end and its maximum, node-years, the nodes ever such a ghost, those
    on land at that time, at a crop centre, and the **reoccupied** ones (a ghost that later
    holds at least ``max(h, 1)`` persons while it kept a key throughout)."""
    g = geo()
    z = np.load(run / "trace.npz")
    t, pop, known = z["t"], z["population"], np.asarray(z["known"], dtype=bool)
    if "tools" in z.files:
        known = known | (np.asarray(z["tools"]) > 0)
    out: dict[str, Any] = {"known_nodes_end": int(known[-1].sum())}
    for h in HOLDERS:
        ghost = known & ((pop <= 0) if h == 0 else (pop < h))
        count = ghost.sum(axis=1)
        ever = np.flatnonzero(ghost.any(axis=0))
        first = np.argmax(ghost[:, ever], axis=0) if len(ever) else np.zeros(0, int)
        land_first = np.array([_land(float(t[i]))[n] for n, i in zip(ever, first, strict=True)],
                              dtype=bool)  # fmt: skip
        land_end = _land(float(t[-1]))
        end = np.flatnonzero(ghost[-1])
        reocc = []
        h2 = max(h, 1.0)
        for n, i in zip(ever, first, strict=True):
            kept = np.cumprod(known[i:, n]).astype(bool)  # kept a key from i on
            later = kept & (pop[i:, n] >= h2)
            later[0] = False
            if later.any():
                reocc.append(int(n))
        out[f"{h:g}"] = {
            "end": int(count[-1]),
            "end_on_land": int(land_end[end].sum()),
            "end_at_crop_centre": int(g["crop_centres"][end].sum()),
            "max": int(count.max()),
            "max_t": float(t[int(np.argmax(count))]),
            "node_years": float(count.sum() * 25.0),
            "ever": len(ever),
            "ever_on_land_when_first": int(land_first.sum()),
            "ever_at_crop_centre": int(g["crop_centres"][ever].sum()),
            "reoccupied": len(reocc),
            "reoccupied_pop_end": float(pop[-1, reocc].sum()) if reocc else 0.0,
        }
    return out


def per_key_ghosts(run: Path) -> dict[str, Any]:
    """Per crop key at the 500-year snapshots (``known.npz``): nodes knowing it and the
    ghosts among them (population below 1)."""
    if not (run / "known.npz").exists():
        return {}
    kz = np.load(run / "known.npz")
    snap = np.load(run / "run" / "snapshots.npz")
    keys = [str(k) for k in kz["keys"]]
    out: dict[str, Any] = {}
    for f in kz.files:
        if not f.startswith("known@"):
            continue
        t = float(f.split("@")[1])
        pk = f"population@{t:.1f}"
        if pk not in snap:
            continue
        kk, pop = kz[f], np.asarray(snap[pk])
        out[f"{t:g}"] = {keys[k]: [int(kk[:, k].sum()), int((kk[:, k] & (pop < 1)).sum())]
                         for k in range(len(keys)) if kk[:, k].any()}  # fmt: skip
    return out


def cmd_ghost(args: argparse.Namespace) -> None:
    run = _resolve(args.run)
    res = {"ghosts": ghost_metrics(run), "per_key": per_key_ghosts(run)}
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["ghosts"], indent=1))


# -- the metrics (docs/p7-know.md §6) -------------------------------------------------------


def population_metrics(run: Path) -> dict[str, Any]:
    s = json.loads((run / "series.json").read_text())
    out: dict[str, Any] = {}
    for t in ("-4200", "-2200", "-1000", "0"):
        if t in s:
            row = s[t]
            out[t] = {"world": float(row["population"]),
                      "regions": {r: float(v["population"]) for r, v in row["regions"].items()},
                      "known_nodes": dict(row["known_nodes"])}  # fmt: skip
    return out


def loss_metrics(run: Path) -> dict[str, Any]:
    """The lost node-keys over the run (crop and tool tables) by key."""
    out: dict[str, Any] = {}
    for name, col in (("crop_knowledge_loss", "crop"), ("tool_knowledge", "key")):
        d = _table(run / "run" / f"{name}.parquet")
        if not d or "lost" not in d:
            continue
        lost = np.array([0.0 if v is None else float(v) for v in d["lost"]])
        keys = d[col]
        out[name] = {str(k): float(lost[keys == k].sum()) for k in sorted(set(keys))
                     if lost[keys == k].sum() > 0}  # fmt: skip
    return out


def _box_nodes(box: tuple[float, float, float, float]) -> np.ndarray:
    """The mesh nodes in a lon/lat box (the nearest to its centre if none), as the
    centres (:func:`~eranshahr.data.domestication.centre_nodes`)."""
    from eranshahr.data.domestication import centre_nodes
    from eranshahr.data.metallurgy import MetalCentre

    w, so, e, n = box
    c = MetalCentre("iron", "box", ((w, so), (e, so), (e, n), (w, n)), "", 0.0, (0.0, 0.0),
                    None, ("",), "要確認")  # fmt: skip
    out: np.ndarray = centre_nodes(c, geo()["mesh"])
    return out


def tool_metrics(run: Path) -> dict[str, Any]:
    """The metal keys: per key the can-use and can-make counts at the end, the can-make
    nodes outside the key's centres, the share of the Old World's farming nodes (crop
    labour > :data:`FARMING` at the end; not the Americas or Sahul) that can use it, per
    region the first year with a can-use node (25-year trace) and the count at the end, in
    the Americas the copper nodes against the Old Copper Complex's centre nodes, and per
    comparison box (:data:`LIT_ARRIVAL`) the first year with a can-use node."""
    z = np.load(run / "trace.npz")
    if "tools" not in z.files:
        return {}
    g = geo()
    fin = np.load(run / "final_knowledge.npz", allow_pickle=False)
    keys = [str(k) for k in fin["tool_keys"]]
    t = z["t"]
    bits = np.asarray(z["tools"])
    farming = np.asarray(z["crop_share"][-1]) > FARMING
    old = np.ones(g["n"], bool)
    for r in ("americas", "sahul"):
        old[g["regions"][r]] = False
    out: dict[str, Any] = {}
    for k, key in enumerate(keys):
        use = (bits >> k) & 1 == 1  # (T, N)
        make = np.asarray(fin["tool_make"][:, k], dtype=bool)
        centres = g["metal_centres"].get(key, np.zeros(g["n"], bool))
        fo = farming & old
        row: dict[str, Any] = {
            "use_end": int(fin["tool_known"][:, k].sum()),
            "make_end": int(make.sum()),
            "make_outside_centres": int((make & ~centres).sum()),
            "centre_nodes": int(centres.sum()),
            "old_world_farming_end": int(fo.sum()),
            "old_world_farming_use_share_end": float((use[-1] & fo).sum() / max(fo.sum(), 1)),
            "series": {f"{t[i]:g}": int(use[i].sum()) for i in range(19, len(t), 20)},
            "regions": {},
            "boxes": {},
        }
        for r in REGIONS:
            m = np.zeros(g["n"], bool)
            m[g["regions"][r]] = True
            hit = np.flatnonzero((use & m[None, :]).any(axis=1))
            row["regions"][r] = {
                "first": float(t[hit[0]]) if len(hit) else None,
                "use_end": int((use[-1] & m).sum()),
                "farming_end": int((farming & m).sum()),
            }
        for (bkey, name), (box, _year, _label, _src) in LIT_ARRIVAL.items():
            if bkey != key:
                continue
            nodes = _box_nodes(box)
            hit = np.flatnonzero(use[:, nodes].any(axis=1))
            row["boxes"][name] = float(t[hit[0]]) if len(hit) else None
        out[key] = row
    return out


def same_arrays(a: Path, b: Path, name: str) -> bool | None:
    """Whether ``name`` (an ``.npz`` under the runs) has the same arrays in both."""
    pa, pb = a / name, b / name
    if not (pa.exists() and pb.exists()):
        return None
    za, zb = np.load(pa), np.load(pb)
    return sorted(za.files) == sorted(zb.files) and all(
        np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f") for k in za.files
    )


def same_trace(a: Path, b: Path, keys: tuple[str, ...] = ("population", "known")) -> bool:
    za, zb = np.load(a / "trace.npz"), np.load(b / "trace.npz")
    return all(np.array_equal(za[k], zb[k]) for k in keys)


def same_bytes(a: Path, b: Path) -> bool:
    import filecmp

    return filecmp.cmp(a, b, shallow=False)


def cmd_metrics(args: argparse.Namespace) -> None:
    runs = {_resolve(r).name: _resolve(r) for r in args.runs}
    res: dict[str, Any] = {}
    for name, run in runs.items():
        res[name] = {
            "population": population_metrics(run),
            "ghosts": ghost_metrics(run),
            "per_key": per_key_ghosts(run),
            "loss": loss_metrics(run),
            "tools": tool_metrics(run),
        }
    # the identities (docs/p7-know.md §6: K1-K3)
    ident: dict[str, Any] = {}
    by = {n.removeprefix(args.prefix): p for n, p in runs.items()}
    if args.ref and "width" in by:
        ref = _resolve(args.ref)
        ident["K1"] = {
            "snapshots_bytes": same_bytes(by["width"] / "run" / "snapshots.npz",
                                          ref / "run" / "snapshots.npz"),
            "trace": same_trace(by["width"], ref),
        }  # fmt: skip
    for a, b, k in (("know-noloss", "width", "K2"), ("know-loss", "know", "K3")):
        if a in by and b in by:
            ident[k] = {
                "snapshots": same_arrays(by[a] / "run", by[b] / "run", "snapshots.npz"),
                "trace": same_trace(by[a], by[b]),
                "known": same_arrays(by[a], by[b], "known.npz"),
            }
    res["_identity"] = ident
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")


# -- the judgement (docs/p7-know.md §6) -----------------------------------------------------


def _band(x: float | None, lo: float, hi: float) -> dict[str, Any]:
    return {"value": x, "band": [lo, hi], "pass": x is not None and lo <= x <= hi}


def judge(metrics: dict[str, Any], prefix: str) -> dict[str, Any]:
    """§6 as registered (before any run)."""
    ident = metrics.get("_identity", {})
    m = {k.removeprefix(prefix): v for k, v in metrics.items() if not k.startswith("_")}
    q: dict[str, Any] = {}

    def pop(v: str, where: str = "world", t: str = "0") -> float:
        row = m[v]["population"][t]
        return float(row["world"] if where == "world" else row["regions"][where])

    def r(a: float, b: float) -> float:
        return a / b if b else float("inf")

    # K1-K3: identities
    if "K1" in ident:
        q["K1"] = {**ident["K1"], "pass": all(bool(v) for v in ident["K1"].values())}
    for k in ("K2", "K3"):
        if k in ident:
            q[k] = {**ident[k], "pass": all(bool(v) for v in ident[k].values())}
    # K4: no ghosts with the holder loss on (implementation)
    for v, h in (("know", "1"), ("know-loss", "1"), ("know-h5", "5")):
        if v in m:
            g = m[v]["ghosts"][h]
            q[f"K4:{v}"] = {"max": g["max"], "reoccupied": g["reoccupied"],
                            "pass": g["max"] == 0 and g["reoccupied"] == 0}  # fmt: skip
    # K5-K8: the loss's effect on the crops and the population (know vs width)
    if "know" in m and "width" in m:
        q["K5"] = _band(r(pop("know"), pop("width")), *BANDS["K5"])
        big = [x for x, p in m["width"]["population"]["0"]["regions"].items()
               if p >= 1e6 and x in REGIONS]  # fmt: skip
        reg = {x: r(pop("know", x), pop("width", x)) for x in big}
        lo, hi = BANDS["K6"]
        q["K6"] = {"values": reg, "band": [lo, hi],
                   "pass": all(lo <= y <= hi for y in reg.values())}  # fmt: skip
        kn = {v: sum(m[v]["population"]["0"]["known_nodes"].values()) for v in ("know", "width")}
        q["K7"] = _band(r(kn["know"], kn["width"]), *BANDS["K7"])
        lost = sum(m["know"]["loss"].get("crop_knowledge_loss", {}).values())
        q["K8"] = _band(lost, *BANDS["K8"])
    if "know-h5" in m and "width" in m:
        q["K9"] = _band(r(pop("know-h5"), pop("width")), *BANDS["K9"])
    # T1-T6: the metal keys (know)
    if "know" in m and m["know"]["tools"]:
        tl = m["know"]["tools"]
        q["T1"] = {"values": {k: v["make_outside_centres"] for k, v in tl.items()},
                   "pass": all(v["make_outside_centres"] == 0 for v in tl.values())}  # fmt: skip
        sahul = {k: v["regions"]["sahul"]["use_end"] for k, v in tl.items()}
        q["T2"] = {"values": sahul, "pass": all(x == 0 for x in sahul.values())}
        am = {k: v["regions"]["americas"]["use_end"] for k, v in tl.items()}
        bound = AMERICAS_COPPER_FACTOR * occ_nodes()
        ok = am["bronze"] == 0 and am["iron"] == 0 and am["copper"] <= bound
        q["T3"] = {"values": am, "copper_bound": bound, "pass": ok}
        share = {k: v["old_world_farming_use_share_end"] for k, v in tl.items()}
        q["T4"] = {k: _band(share[k], *BANDS[f"T4:{k}"]) for k in share}
        q["T4"]["pass"] = all(v["pass"] for v in q["T4"].values() if isinstance(v, dict))
        comp: dict[str, Any] = {}
        for (key, name), (_box, year, label, src) in LIT_ARRIVAL.items():
            first = tl.get(key, {}).get("boxes", {}).get(name)
            comp[f"{key}:{name}"] = {
                "model": first, "literature": year, "label": label, "source": src,
                "earlier": None if first is None else first < year,
            }  # fmt: skip
        reached = [c for c in comp.values() if c["earlier"] is not None]
        sh = (sum(c["earlier"] for c in reached) / len(reached)) if reached else None
        q["T5"] = {"pairs": comp, "reached": len(reached), "earlier_share": sh,
                   "pass": sh is not None and sh >= BANDS["T5"][0]}  # fmt: skip
        if "know-noloss" in m and m["know-noloss"]["tools"]:
            nl = m["know-noloss"]["tools"]
            ratio = {k: r(tl[k]["use_end"], nl[k]["use_end"]) for k in tl}
            lo, hi = BANDS["T6"]
            q["T6"] = {"values": ratio, "band": [lo, hi],
                       "pass": all(lo <= x <= hi for x in ratio.values())}  # fmt: skip
    q["report_population"] = {v: m[v]["population"] for v in m}
    q["report_ghosts"] = {v: m[v]["ghosts"] for v in m}
    q["report_loss"] = {v: m[v]["loss"] for v in m}
    q["report_tools"] = {v: m[v]["tools"] for v in m if m[v]["tools"]}
    return q


BANDS: dict[str, tuple[float, float]] = {
    "K5": (0.98, 1.02),  # world 0 CE, know / width
    "K6": (0.95, 1.05),  # each region with >= 1e6 persons at 0 CE (width), know / width
    "K7": (0.97, 1.02),  # crop node-keys known at 0 CE, know / width
    "K8": (5.0, 1000.0),  # crop node-keys lost over the run (know)
    "K9": (0.97, 1.02),  # world 0 CE, know-h5 / width
    "T4:copper": (0.10, 0.40),  # Old World farming nodes that can use it at 0 CE (know)
    "T4:bronze": (0.10, 0.40),
    "T4:iron": (0.75, 1.0),
    "T5": (0.67, 1.0),  # share of the reached comparison boxes the model reaches earlier
    "T6": (0.95, 1.01),  # can-use nodes at 0 CE, know / know-noloss, per key
}
"""§6 (registered before any run; not changed after)."""
AMERICAS_COPPER_FACTOR = 1.5
"""T3: copper nodes in the Americas at 0 CE at most this times the Old Copper Complex's
centre nodes (its foragers carry nothing; §6)."""


def occ_nodes() -> int:
    """The Old Copper Complex's centre nodes on the P7 mesh."""
    from eranshahr.data.domestication import centre_nodes
    from eranshahr.data.metallurgy import METAL_CENTRES

    c = next(c for c in METAL_CENTRES if c.name.startswith("Old Copper Complex"))
    return len(centre_nodes(c, geo()["mesh"]))


LIT_ARRIVAL: dict[tuple[str, str], tuple[tuple[float, float, float, float], float, str, str]] = {
    # (key, box name): ((w, s, e, n), the literature's first year (CE, astronomical), label,
    # source) -- docs/p7-know.md §4.3: compared, not fitted
    ("copper", "southern_levant"): ((34.0, 29.5, 36.5, 33.5), -4500.0, "supported",
                                    "Garfinkel et al. 2014"),
    ("copper", "iranian_plateau"): ((54.0, 28.0, 58.0, 31.0), -4900.0, "range",
                                    "Garfinkel et al. 2014 / Radivojević & Roberts 2021 "
                                    "(smelting, not tools)"),
    ("copper", "baluchistan_indus"): ((66.0, 24.0, 75.0, 31.0), -3500.0, "range",
                                      "Kenoyer & Miller 1999"),
    ("copper", "gansu_qinghai"): ((95.0, 34.0, 104.0, 40.0), -2000.0, "range", "Mei 2003"),
    ("copper", "w_siberia"): ((60.0, 50.0, 90.0, 58.0), -2100.0, "range",
                              "Marchenko et al. 2017 (typology: 16th-15th c. BC)"),
    ("bronze", "central_europe"): ((10.0, 47.0, 20.0, 53.0), -2200.0, "placeholder",
                                   "Únětice, no source read"),
    ("bronze", "indus"): ((66.0, 24.0, 75.0, 31.0), -2600.0, "supported",
                          "Kenoyer & Miller 1999"),
    ("bronze", "khorat"): ((101.0, 14.0, 105.0, 18.5), -1100.0, "supported",
                           "Higham, Douka & Higham 2015"),
    ("iron", "iran_mesopotamia"): ((44.0, 29.0, 60.0, 38.0), -800.0, "range",
                                   "Erb-Satullo 2019 p. 568"),
    ("iron", "greece_hallstatt"): ((5.0, 37.0, 25.0, 52.0), -800.0, "placeholder",
                                   "no primary source read"),
    ("iron", "south_india"): ((74.0, 13.0, 78.0, 16.0), -1200.0, "range", "Hallur, secondary"),
    ("iron", "khorat"): ((101.0, 14.0, 105.0, 18.5), -630.0, "supported",
                         "Higham, Douka & Higham 2015"),
    ("iron", "korea"): ((124.0, 34.0, 130.0, 42.0), -300.0, "range", "web only"),
    ("iron", "n_kyushu"): ((129.0, 32.0, 132.0, 35.0), -350.0, "range", "Shoda 2010"),
    ("iron", "lejja"): ((7.2, 6.6, 7.6, 7.0), -200.0, "supported",
                        "Eze-Uzomaka et al. 2024 (uncalibrated BP)"),
    ("iron", "great_lakes_urewe"): ((28.8, -4.5, 32.0, 0.5), -500.0, "range",
                                    "Van Grunderbeek 1982; Clist 2021"),
    ("iron", "gabon"): ((9.0, -2.5, 14.5, 2.3), -400.0, "supported", "Clist 2021"),
    ("iron", "meroe"): ((33.5, 16.5, 34.0, 17.2), -600.0, "supported",
                        "Humphris & Scheibner 2017"),
    ("iron", "lower_congo_sangha"): ((13.0, -6.0, 18.5, 4.5), 30.0, "supported",
                                     "Clist et al. 2019, 2025"),
    ("iron", "southern_africa"): ((25.0, -30.0, 36.0, -15.0), 52.0, "supported",
                                  "Lander & Russell 2018"),
}  # fmt: skip
"""The literature's first working metal tools in regions without their own centre
(docs/p7-know.md §4.3): compared, not fitted. A year after 0 CE means "none before 0 CE"
(the model reaching it is earlier)."""


def cmd_judge(args: argparse.Namespace) -> None:
    metrics = json.loads(Path(args.metrics).read_text())
    res = judge(metrics, args.prefix)
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k, v in res.items():
        if isinstance(v, dict) and "pass" in v:
            print(k, "PASS" if v["pass"] else "FAIL")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("ghost")
    g.add_argument("out")
    g.add_argument("run")
    m = sub.add_parser("metrics")
    m.add_argument("out")
    m.add_argument("runs", nargs="+")
    m.add_argument("--prefix", default="p7know-modal-")
    m.add_argument("--ref", default=None, help="the old width run (K1)")
    j = sub.add_parser("judge")
    j.add_argument("metrics")
    j.add_argument("prefix")
    j.add_argument("--out", required=True)
    args = ap.parse_args()
    {"ghost": cmd_ghost, "metrics": cmd_metrics, "judge": cmd_judge}[args.cmd](args)


if __name__ == "__main__":
    main()
