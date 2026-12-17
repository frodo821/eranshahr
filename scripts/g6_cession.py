"""G6 fix 3 (candidate 8, ``docs/g6-expansion-diagnosis.md`` §16-§17): how much one peace
transfers, and how long the receiver keeps it. Reads stored global runs only; changes
nothing.

    uv run python scripts/g6_cession.py --runs data/cache/runs/g6-ren-ab data/cache/runs/g6-ren-herd
        [--paired-base data/cache/runs/g6-ren-herd] [--out g6-cession-analysis]

Per interstate peace that ceded land (the ``cessions`` table and the treaty event), from
the branch: whether it ended in the loser's collapse (the treaty's ``collapse of the
loser`` cause), the land ceded (km²) and its share of the giver's land, the population
ceded (estimated: the giver's population the year before times the ceded units' share of
the giver's units' population in the nearest snapshot, 0.5 / 100.5 / 200.5), the
receiver's population and soldiers the year before, the soldiers' ratio (receiver over
giver, the year before the war's start: G-5's year), the distance of the ceded units from
the receiver's capital is not recomputed here (``g6_diag.a_reach``).

Retention: per ceded unit, the years the receiver keeps owning it without a break (to the
first year another polity owns it, censored at 200), and who took it (the giver back, a
rebel of the receiver, another polity).

Writes ``data/cache/runs/<out>/cession.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402

import criteria as cr  # noqa: E402
import g6_diag as gd  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402

RATIO_BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 20.0), (20.0, math.inf))
"""Receiver over giver, soldiers the year before the war's start."""
SIZE_BINS = ((0.0, 1e6), (1e6, 1e7), (1e7, 3e7), (3e7, math.inf))
"""The receiver's population the year before the peace."""
KEEP_YEARS = (10, 25, 50)
SNAP_TIMES = (0.5, 100.5, 200.5)


def unit_pops(m: gd.Member, labels: np.ndarray, n_units: int) -> dict[float, np.ndarray]:
    assert m.path is not None
    z = np.load(m.path / "snapshots.npz")
    return {
        s: np.bincount(labels, weights=np.nan_to_num(z[f"population@{s}"]), minlength=n_units)
        for s in SNAP_TIMES
    }


def snap_for(t: float) -> float:
    return min(SNAP_TIMES, key=lambda s: abs(s - t))


def peaces_of(
    m: gd.Member, geo: gd.Geo, upop: dict[float, np.ndarray]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(peaces, ceded units) of a member: the interstate peaces with land ceded, and per
    ceded unit its retention."""
    ce = m.cessions
    by_war: dict[str, list[int]] = defaultdict(list)
    for i in range(len(ce.get("t", []))):
        by_war[ce["war"][i]].append(i)
    wars = {w.name: w for w in gd.wars_of(m)}
    caps = gd.capitals(m)
    none = m.code(gd.NONE)
    peaces, units = [], []
    for name, rows in by_war.items():
        w = wars.get(name)
        if w is None or w.kind == "civil" or w.treaty is None or w.start < gd.BRANCH:
            continue
        t = int(ce["t"][rows[0]])
        if t <= gd.BRANCH:
            continue
        collapsed = gd.cause(w.treaty, "collapse of the loser") is not None
        recv: dict[str, list[int]] = defaultdict(list)
        for i in rows:
            if ce["owner_before"][i] != ce["owner_after"][i]:
                recv[ce["owner_after"][i]].append(i)
        if not recv:
            continue
        # the main receiver (most land) and the giver(s)
        r = max(recv, key=lambda p: sum(geo.land[geo.col[ce["unit"][i]]] for i in recv[p]))
        givers = {ce["owner_before"][i] for i in recv[r]}
        g = max(
            givers,
            key=lambda p: sum(
                geo.land[geo.col[ce["unit"][i]]] for i in recv[r] if ce["owner_before"][i] == p
            ),
        )
        cols = [geo.col[ce["unit"][i]] for i in recv[r] if ce["owner_before"][i] == g]
        land = float(geo.land[cols].sum())
        kg = m.code(g)
        own_prev = m.owner[t - 1 - gd.T0]
        g_cols = np.flatnonzero(own_prev == kg)
        g_land = float(geo.land[g_cols].sum())
        kr = m.code(r)
        r_land = float(geo.land[own_prev == kr].sum())
        up = upop[snap_for(t)]
        g_pop_snap = float(up[g_cols].sum())
        share_pop = float(up[cols].sum() / g_pop_snap) if g_pop_snap > 0 else math.nan
        rg, rr = m.prow(g, t - 1), m.prow(r, t - 1)
        sg = m.prow(g, int(w.start) - 1)
        sr = m.prow(r, int(w.start) - 1)
        ratio = (
            sr["soldiers"] / sg["soldiers"]
            if sr and sg and sg["soldiers"] > 0
            else (math.inf if sr and sr["soldiers"] > 0 else math.nan)
        )
        g_pop = rg["population"] if rg else math.nan
        pop_ceded = share_pop * g_pop if math.isfinite(share_pop) else math.nan
        ws = gd.cause(w.treaty, "war score")
        cap = gd.capital_at(caps, r, t)
        dist = [gd.gc_km(geo, cap, geo.ids[c]) for c in cols] if cap and cap in geo.col else []
        p = {
            "seed": m.seed,
            "war": name,
            "t": t,
            "duration": t - w.start,
            "receiver": r,
            "giver": g,
            "collapse": collapsed,
            "giver_ended": not bool((m.owner[t - gd.T0] == kg).any()),
            "units": len(cols),
            "land_km2": land,
            "giver_land_share": land / g_land if g_land > 0 else math.nan,
            "receiver_land_km2": r_land,
            "land_over_receiver": land / r_land if r_land > 0 else math.nan,
            "pop_ceded": pop_ceded,
            "giver_pop_share": share_pop,
            "receiver_pop": rr["population"] if rr else math.nan,
            "receiver_soldiers": rr["soldiers"] if rr else math.nan,
            "pop_over_receiver_pop": pop_ceded / rr["population"]
            if rr and rr["population"] > 0
            else math.nan,
            "pop_over_receiver_soldiers": pop_ceded / rr["soldiers"]
            if rr and rr["soldiers"] > 0
            else math.nan,
            "ratio": ratio,
            "war_score": ws,
            "max_dist_km": max(dist) if dist else math.nan,
        }
        peaces.append(p)
        # retention of each ceded unit
        for c in cols:
            seq = m.owner[t - gd.T0 :, c]
            lost = np.flatnonzero(seq != kr)
            if len(lost):
                k = int(lost[0])
                taker = int(seq[k])
                tp = m.codes[taker] if taker >= 0 else gd.NONE
                how = (
                    "giver" if taker == kg else
                    "rebel of receiver" if tp.startswith(r + "-rebels-") else
                    "unowned" if taker == none else
                    "rebel (other)" if gd.rebel(tp) else "other polity"
                )  # fmt: skip
                units.append(
                    {
                        "seed": m.seed,
                        "t": t,
                        "collapse": collapsed,
                        "years": float(k),
                        "open": False,
                        "how": how,
                        "land": float(geo.land[c]),
                        "ratio": ratio,
                        "receiver": r,
                        "giver": g,
                        "dist": gd.gc_km(geo, cap, geo.ids[c])
                        if cap and cap in geo.col
                        else math.nan,
                    }
                )
            else:
                units.append(
                    {
                        "seed": m.seed,
                        "t": t,
                        "collapse": collapsed,
                        "years": float(len(seq)),
                        "open": True,
                        "how": "kept",
                        "land": float(geo.land[c]),
                        "ratio": ratio,
                        "receiver": r,
                        "giver": g,
                        "dist": gd.gc_km(geo, cap, geo.ids[c])
                        if cap and cap in geo.col
                        else math.nan,
                    }
                )
    return peaces, units


def qs(v: Sequence[float], q: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9)) -> list[float]:
    a = np.asarray([x for x in v if x is not None and math.isfinite(x)], dtype=np.float64)
    return [round(float(x), 4) for x in np.quantile(a, q)] if len(a) else []


def summarise_peaces(ps: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not ps:
        return {"peaces": 0}
    out: dict[str, Any] = {
        "peaces": len(ps),
        "land_km2_q": qs([p["land_km2"] for p in ps]),
        "land_total_Mkm2": round(sum(p["land_km2"] for p in ps) / 1e6, 3),
        "units_q": qs([p["units"] for p in ps]),
        "giver_land_share_q": qs([p["giver_land_share"] for p in ps]),
        "giver_land_share_ge_0.5": round(
            float(np.mean([p["giver_land_share"] >= 0.5 for p in ps])), 4
        ),
        "giver_ended": round(float(np.mean([p["giver_ended"] for p in ps])), 4),
        "land_over_receiver_q": qs([p["land_over_receiver"] for p in ps]),
        "pop_ceded_q": qs([p["pop_ceded"] for p in ps]),
        "pop_over_receiver_pop_q": qs([p["pop_over_receiver_pop"] for p in ps]),
        "pop_over_receiver_soldiers_q": qs([p["pop_over_receiver_soldiers"] for p in ps]),
        "max_dist_km_q": qs([p["max_dist_km"] for p in ps]),
        "duration_q": qs([p["duration"] for p in ps]),
    }
    return out


def land_weighted(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not units:
        return {"units": 0}
    yrs = np.array([u["years"] for u in units])
    wt = np.array([u["land"] for u in units])
    op = np.array([u["open"] for u in units])
    # the share kept at least N years among units ceded early enough to be observed N years
    t = np.array([u["t"] for u in units])
    out: dict[str, Any] = {"units": len(units), "land_Mkm2": round(float(wt.sum() / 1e6), 3)}
    for n in KEEP_YEARS:
        obs = t + n <= gd.T1 + 1
        if obs.any():
            out[f"kept_ge_{n}y"] = round(float(wt[obs & (yrs >= n)].sum() / wt[obs].sum()), 4)
    out["lost_within_5y"] = round(float(wt[(yrs <= 5) & ~op].sum() / wt.sum()), 4)
    out["open_at_200"] = round(float(wt[op].sum() / wt.sum()), 4)
    hows: dict[str, float] = defaultdict(float)
    for u in units:
        hows[u["how"]] += u["land"]
    out["how_lost_land_share"] = {k: round(v / wt.sum(), 4) for k, v in sorted(hows.items())}
    return out


def by_bins(
    rows: Sequence[dict[str, Any]], key: str, bins: Sequence[tuple[float, float]], f: Any
) -> dict[str, Any]:
    out = {}
    for lo, hi in bins:
        sel = (
            [r for r in rows if math.isfinite(r[key]) and lo <= r[key] < hi]
            if key != "ratio"
            else [
                r
                for r in rows
                if (r[key] == math.inf and hi == math.inf)
                or (math.isfinite(r[key]) and lo <= r[key] < hi)
            ]
        )
        out[f"{lo:g}-{hi:g}"] = f(sel)
    return out


def analyse(ms: Sequence[gd.Member], geo: gd.Geo, labels: np.ndarray) -> dict[str, Any]:
    peaces, units = [], []
    per_member: dict[int, dict[str, float]] = {}
    for m in ms:
        up = unit_pops(m, labels, len(geo.ids))
        p, u = peaces_of(m, geo, up)
        peaces += p
        units += u
        per_member[m.seed] = member_values(p, u)
    out: dict[str, Any] = {"members": len(ms)}
    for kind, sel in (
        ("all", lambda p: True),
        ("ordinary", lambda p: not p["collapse"]),
        ("collapse", lambda p: p["collapse"]),
    ):
        ps = [p for p in peaces if sel(p)]
        us = [u for u in units if sel(u)]
        out[kind] = {
            "peaces": summarise_peaces(ps),
            "retention": land_weighted(us),
            "by_ratio": by_bins(ps, "ratio", RATIO_BINS, summarise_peaces),
            "retention_by_ratio": by_bins(us, "ratio", RATIO_BINS, land_weighted),
            "by_receiver_pop": by_bins(ps, "receiver_pop", SIZE_BINS, summarise_peaces),
        }
    tot = sum(p["land_km2"] for p in peaces)
    out["collapse_land_share"] = (
        round(sum(p["land_km2"] for p in peaces if p["collapse"]) / tot, 4) if tot else math.nan
    )
    out["collapse_peace_share"] = (
        round(float(np.mean([p["collapse"] for p in peaces])), 4) if peaces else math.nan
    )
    # retention by distance from the receiver's capital
    out["retention_by_distance_km"] = by_bins(
        units, "dist", ((0, 1000), (1000, 2000), (2000, 3000), (3000, math.inf)), land_weighted
    )
    out["per_member"] = per_member
    return out


G6P_LAST_START = 150
"""G-6' (the v1.1 proposal, ``docs/evaluation-criteria.md`` §6 5): spells that start by
this year (observable for 50 years)."""
G6P_YEARS = (25, 50)
G6P_MAX = 0.25
"""G-6': the share of taken herding land held 50 years or more (【仮置】, not from runs)."""


def g6_prime_spells(m: gd.Member, herd: np.ndarray) -> list[tuple[float, float, float, bool]]:
    """G-6': the spells of one owner of herding land (``herd``, km² per unit at the branch)
    that start after the branch, by year ``G6P_LAST_START``, with a holder of ``h < 0.5``
    at the start: (length, herding land, the holder's h, open at 200)."""
    hs = gd.herder_shares(m)
    if hs is None:
        return []
    none = m.code(gd.NONE)
    cols = np.flatnonzero(herd > 0)
    own = m.owner[gd.BRANCH - gd.T0 :, cols]
    out = []
    for j, c_ in enumerate(cols.tolist()):
        seq = own[:, j]
        start = 0
        for i in range(1, len(seq) + 1):
            if i < len(seq) and seq[i] == seq[start]:
                continue
            c = int(seq[start])
            y0 = gd.BRANCH + start
            if c != none and start > 0 and y0 <= G6P_LAST_START:
                h = hs.get(y0, {}).get(m.codes[c])
                if h is not None and h < cr.SETTLED_HERDERS:
                    out.append((float(i - start), float(herd[c_]), float(h), i == len(seq)))
            start = i
    return out


def g6_prime(
    ms: Sequence[gd.Member], labels: np.ndarray, node_land: np.ndarray, n: int
) -> dict[str, Any]:
    per: list[float] = []
    per25: list[float] = []
    per_settled: list[float] = []
    by_seed: dict[int, float] = {}
    land: list[float] = []
    spells = 0
    for m in ms:
        assert m.path is not None
        herd = gd.herding_land(m.path, labels, node_land, n)
        if herd is None:
            continue
        sp = g6_prime_spells(m, herd)
        spells += len(sp)
        w = np.array([x[1] for x in sp])
        ln = np.array([x[0] for x in sp])
        hh = np.array([x[2] for x in sp])
        land.append(float(w.sum()))
        if w.sum() > 0:
            v = float(w[ln >= 50].sum() / w.sum())
            per.append(v)
            by_seed[m.seed] = v
            per25.append(float(w[ln >= 25].sum() / w.sum()))
            ws = w[hh < cr.G6D_MIXED]
            if ws.sum() > 0:
                per_settled.append(float(ws[ln[hh < cr.G6D_MIXED] >= 50].sum() / ws.sum()))
    return {
        "G-6' share >= 50y": cr.judge_r(per, cr.Range(0.0, G6P_MAX))
        if per
        else {"judgment": cr.NA},
        "share >= 25y": cr.spread(per25),
        "share >= 50y, h < 0.1": cr.spread(per_settled),
        "taken herding land per member (M km2, spells x land)": cr.spread([x / 1e6 for x in land]),
        "spells": spells,
        "per_seed": by_seed,
    }


def member_values(ps: Sequence[dict[str, Any]], us: Sequence[dict[str, Any]]) -> dict[str, float]:
    """One member's values for the paired comparison."""
    out: dict[str, float] = {}
    for kind, sel in (("ord", lambda p: not p["collapse"]), ("col", lambda p: p["collapse"])):
        x = [p for p in ps if sel(p)]
        out[f"{kind}_peaces"] = float(len(x))
        out[f"{kind}_land_Mkm2"] = sum(p["land_km2"] for p in x) / 1e6
        out[f"{kind}_land_per_peace_median_km2"] = (
            float(np.median([p["land_km2"] for p in x])) if x else math.nan
        )
    lw = land_weighted(us)
    for n in KEEP_YEARS:
        out[f"kept_ge_{n}y"] = lw.get(f"kept_ge_{n}y", math.nan)
    out["lost_within_5y"] = lw.get("lost_within_5y", math.nan)
    return out


def paired(a: dict[int, dict[str, float]], b: dict[int, dict[str, float]]) -> dict[str, Any]:
    seeds = sorted(set(a) & set(b))
    out: dict[str, Any] = {"seeds": seeds}
    for k in sorted({k for s in seeds for k in a[s]}):
        xa = [a[s].get(k, math.nan) for s in seeds]
        xb = [b[s].get(k, math.nan) for s in seeds]
        up = down = same = odd = 0
        for x, y in zip(xa, xb, strict=True):
            if not (math.isfinite(x) and math.isfinite(y)):
                same += not math.isfinite(x) and not math.isfinite(y)
                odd += math.isfinite(x) != math.isfinite(y)
            elif abs(y - x) <= 1e-9 * max(1.0, abs(x)):
                same += 1
            elif y > x:
                up += 1
            else:
                down += 1
        out[k] = {"median_a": cr.spread(xa).get("median"), "median_b": cr.spread(xb).get("median"),
                  "b_larger": up, "b_smaller": down, "same": same, "one_missing": odd}  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    paths = DataPaths.default()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--paired-base", type=Path, default=None)
    ap.add_argument("--out", default="g6-cession-analysis")
    args = ap.parse_args()
    out_dir = paths.cache_dir("runs", args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    geo = gd.load_geo(paths.cache_dir("runs", "g6-diag-analysis") / "geo.npz")
    crit_dir = paths.cache_dir("runs", "g6-criteria-analysis")
    labels = np.load(crit_dir / "nodes.npz")["labels"]
    f = out_dir / "cession.json"
    res: dict[str, Any] = json.loads(f.read_text()) if f.exists() else {}
    runs = list(args.runs)
    if args.paired_base is not None and args.paired_base not in runs:
        runs.insert(0, args.paired_base)
    for run in runs:
        ms = gd.members(run, geo)
        res[run.name] = {"run": str(run), **analyse(ms, geo, labels)}
        node_land = np.load(crit_dir / "nodes.npz")["land_km2"]
        res[run.name]["g6_prime"] = g6_prime(ms, labels, node_land, len(geo.ids))
        for sd, v in res[run.name]["g6_prime"]["per_seed"].items():
            res[run.name]["per_member"][sd]["g6_prime_50y"] = v
        print(f"{run.name}: {len(ms)} members", flush=True)
    if args.paired_base is not None:
        base = res[args.paired_base.name]["per_member"]
        res.setdefault("paired", {})
        for run in args.runs:
            if run == args.paired_base:
                continue
            bm = {int(k): v for k, v in base.items()}
            rm = {int(k): v for k, v in res[run.name]["per_member"].items()}
            res["paired"][f"{run.name}_vs_{args.paired_base.name}"] = paired(bm, rm)
    f.write_text(json.dumps(gd.strip(res), indent=1, default=str))
    print(f"wrote {f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
