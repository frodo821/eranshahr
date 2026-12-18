"""Candidate 4, first half (``docs/g6-expansion-diagnosis.md`` §18): the holding mechanism,
the births and ends of polities and the wars, per run, with the members' spread and the
paired comparison by seed against a base run. Reads stored global runs only.

    uv run python scripts/g6_holding.py --runs data/cache/runs/g6-hc-b1 ...
        --base data/cache/runs/g6-hc-base [--out g6-hc-analysis] [--cuts-from <run>]

Per run (``holding.json``), each value per member (spread: median, p10-p90) and pooled:

- **holding** (runs with ``holding_record``): the load and capacity per polity-year and
  their ratio; ``κ`` and the supply cost ``c/λ`` (and from the capital alone) of the units
  the mechanism took; the supply cost of new land against the capital-only cost by age.
- **acquisitions** (every run, the ``cessions`` table: units an interstate peace ceded):
  the years to the loss; the 25- and 50-year retention; by the supply cost at the
  acquisition (terciles cut on ``--cuts-from``, the base: T1 and T2 of §18.2); herding
  against settled land; the annual loss rate of core land (held since the branch) and of
  new land.
- **polities**: the number per year; the new ones by path (a holding failure, a crisis's
  secession), their units, life and end; the rebels' land (G-10's values come from
  ``g6_diag``).
- **wars**: interstate wars, their peaces by path (a collapse, an early peace, the war's
  end), the soldiers' ratio of the sides, the share with a new polity on a side, and G-5's
  wars (ratio >= 5) by class, new polity and path (``docs/evaluation-criteria.md`` G-5).
- **cap tallies** (§17 corrections): war length, wars per pair (re-wars), the loser's
  land and soldiers left after an ordinary peace, whether a pair's later war ends in a
  collapse.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402

import criteria as cr  # noqa: E402
import g6_cession as gc  # noqa: E402
import g6_diag as gd  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402

MOBILIZATION = 0.01  # PolityParams.mobilization (every global scenario)
RATIO_BINS = ((1.0, 2.0), (2.0, 5.0), (5.0, 20.0), (20.0, math.inf))
CHECK_YEARS = (50, 100, 150, 200)


def qs(v: Sequence[float], q: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9)) -> list[float]:
    a = np.asarray([x for x in v if x is not None and math.isfinite(x)], dtype=np.float64)
    return [round(float(x), 4) for x in np.quantile(a, q)] if len(a) else []


def path_of(treaty: dict[str, Any] | None, stopped: bool) -> str:
    """A peace's path: ``collapse`` (the loser collapsed), ``early`` (an early peace),
    ``end`` (at the war's end), ``stopped`` (a side ended, no peace)."""
    if treaty is None:
        return "stopped" if stopped else "open"
    if gd.cause(treaty, "collapse of the loser") is not None:
        return "collapse"
    return "early" if "(early peace" in treaty["summary"] else "end"


def births(m: gd.Member) -> dict[str, tuple[str, float, int]]:
    """The polities born after the branch: id -> (path, year, units)."""
    out: dict[str, tuple[str, float, int]] = {}
    for e in m.events:
        if e["kind"] == "holding_loss":
            for c in e["causes"]:
                if c["name"].startswith("independent "):
                    out[c["name"].split(" ", 1)[1]] = ("holding", e["t"], 0)
        elif e["kind"] == "secession" and " secede as " in e["summary"]:
            rb = e["summary"].split(" secede as ", 1)[1].split(" ", 1)[0]
            n = int(e["summary"].split(" units of ", 1)[0])
            out[rb] = ("crisis", e["t"], n)
    # holding births' units: the units they own the first year
    for p, (how, t, n) in list(out.items()):
        if how == "holding":
            k = m.code(p)
            n = int((m.owner[int(t) - gd.T0] == k).sum()) if k >= 0 else 0
            out[p] = (how, t, n)
    return out


def life(m: gd.Member, p: str) -> tuple[int, int, bool]:
    """(first, last year owning land, alive at the end)."""
    k = m.code(p)
    if k < 0:
        return -1, -1, False
    yrs = np.flatnonzero((m.owner == k).any(axis=1))
    if not len(yrs):
        return -1, -1, False
    return int(yrs[0]) + gd.T0, int(yrs[-1]) + gd.T0, int(yrs[-1]) + gd.T0 >= gd.T1


def end_path(m: gd.Member, p: str, last: int, collapse_years: set[tuple[str, int]]) -> str:
    """Who takes a dead polity's land (the year after its last): its parent, the polity
    its land came from by a holding failure's return, another polity, no one; ``collapse``
    if a peace that ended it in that year was a collapse."""
    if (p, last + 1) in collapse_years or (p, last) in collapse_years:
        return "collapse peace"
    k = m.code(p)
    cols = np.flatnonzero(m.owner[last - gd.T0] == k)
    if last + 1 > gd.T1 or not len(cols):
        return "unknown"
    nxt = Counter(int(x) for x in m.owner[last + 1 - gd.T0, cols])
    taker = m.codes[nxt.most_common(1)[0][0]] if nxt else gd.NONE
    if taker == gd.NONE:
        return "unowned"
    if taker == gd.parent(p):
        return "parent"
    return "other polity"


def polity_counts(m: gd.Member) -> np.ndarray:
    none = m.code(gd.NONE)
    out = np.zeros(gd.YEARS)
    for y in range(gd.YEARS):
        row = m.owner[y]
        out[y] = len({int(x) for x in np.unique(row) if x >= 0 and x != none})
    return out


def core_new_loss(
    m: gd.Member, es: Sequence[gc.Acquisition], land: np.ndarray
) -> tuple[float, float]:
    """The annual loss rate (land-weighted: land lost the next year / land-years held) of
    core land (held by its branch-year owner without a break since) and of new land
    (units an interstate peace ceded, while the receiver keeps them)."""
    o = m.owner
    none = m.code(gd.NONE)
    b = gd.BRANCH - gd.T0
    core = np.zeros_like(o, dtype=bool)
    same = (o[b:] == o[b]) & (o[b] != none)
    core[b:] = np.cumprod(same, axis=0).astype(bool)
    new = np.zeros_like(o, dtype=bool)
    for e in es:
        y0 = e.t - gd.T0
        new[y0 : y0 + e.held, e.unit] = True
    out = []
    for mask in (core & ~new, new):
        held = mask[:-1]
        lost = held & (o[1:] != o[:-1])
        den = float((held * land).sum())
        out.append(float((lost * land).sum()) / den if den > 0 else math.nan)
    return out[0], out[1]


def loss_share(es: Sequence[gc.Acquisition], n: int, weight: str = "land_km2") -> float:
    """Land-weighted share of the determined events lost within ``n`` years."""
    r = gc.retention(es, n, weight)
    return 1.0 - r if math.isfinite(r) else math.nan


def tercile(x: float, cuts: Sequence[float]) -> int:
    if not math.isfinite(x):
        return -1
    return int(np.searchsorted(np.asarray(cuts), x, side="right"))


def member_rows(
    m: gd.Member, geo: gd.Geo, herd: np.ndarray | None, cuts: Sequence[float] | None
) -> tuple[dict[str, float], dict[str, Any]]:
    """One member's values (for the spread and the pairs) and pooled rows."""
    v: dict[str, float] = {}
    pool: dict[str, Any] = defaultdict(list)
    land = geo.land
    hz = herd if herd is not None else np.zeros(len(geo.ids))
    es = gc.acquisitions(m, hz, geo, gc.holding_costs(m))
    es_obs = [e for e in es if e.t <= gd.T1 - 25]
    # ---- acquisitions
    v["acquisitions"] = float(len(es))
    v["lost_25y"] = loss_share(es_obs, 25)
    v["kept_50y"] = gc.retention([e for e in es if e.t <= 150], 50, "land_km2")
    v["lost_in_year"] = float(sum(e.held == 0 for e in es))
    lost = [e for e in es if not e.open]
    v["years_to_loss_median"] = float(np.median([e.held for e in lost])) if lost else math.nan
    pool["years_to_loss"] += [e.held for e in lost]
    if herd is not None:
        tg150 = [e for e in es if e.t <= 150]
        past = [e for e in tg150 if e.herding_km2 > 0]
        sett = gc.settled_events(tg150)
        v["R50_pastoral_all"] = gc.retention(past, 50)
        v["R50_settled_all"] = gc.retention(sett, 50, "land_km2")
        g6 = gc.g6_prime_member(es)
        v.update({k: g6[k] for k in ("g6_prime_50y", "g6_prime_25y", "settled_50y", "gap_50y")})
    c, n = core_new_loss(m, es, land)
    v["core_annual_loss"], v["new_annual_loss"] = c, n
    v["new_minus_core_annual_loss"] = n - c
    if cuts is not None:
        for k, name in ((0, "easy"), (2, "hard")):
            sel = [e for e in es_obs if tercile(e.cost, cuts) == k]
            v[f"lost_25y_{name}"] = loss_share(sel, 25)
        v["lost_25y_hard_minus_easy"] = v["lost_25y_hard"] - v["lost_25y_easy"]
        v["cost_known_share"] = (
            float(np.mean([math.isfinite(e.cost) for e in es_obs])) if es_obs else math.nan
        )
        pool["cost_events"] += [(e.cost, e.land_km2, gc.kept(e, 25)) for e in es_obs]
    # ---- the costs of holding (candidate 4, second half, §20): D only
    pol = m.polity
    if pol.get("t"):
        ms_ = np.asarray(pol["military_strength"], dtype=np.float64)
        sold = np.asarray(pol["soldiers"], dtype=np.float64)
        hs_ = np.asarray(pol.get("herder_soldiers", np.zeros(len(sold))), dtype=np.float64)
        pop_ = np.asarray(pol["population"], dtype=np.float64)
        hh = np.asarray(pol.get("herders", np.zeros(len(sold))), dtype=np.float64)
        cap_s = MOBILIZATION * (pop_ - hh)
        live = (cap_s > 0) & (np.asarray(pol["t"]) >= gd.BRANCH)
        bound = (sold - hs_)[live] < cap_s[live] * (1 - 1e-9)
        v["grain_bound_share"] = float(np.mean(bound)) if live.any() else math.nan
        if "garrison" in pol:
            gar = np.asarray(pol["garrison"], dtype=np.float64)
            on = gar > 0
            share = gar[on] / (ms_[on] + gar[on])
            v["garrison_share_median"] = float(np.median(share)) if on.any() else 0.0
            v["garrison_share_p90"] = float(np.quantile(share, 0.9)) if on.any() else 0.0
            v["garrison_total_share"] = float(gar.sum() / max((ms_ + gar).sum(), 1e-12))
        if "grain_integration_loss" in pol:
            lost_g = np.asarray(pol["grain_integration_loss"], dtype=np.float64)
            sur = np.asarray(pol["surplus"], dtype=np.float64)
            v["tax_integration_loss_share"] = float(lost_g.sum() / max(sur.sum(), 1e-12))
    # ---- polities
    pc = polity_counts(m)
    for y in CHECK_YEARS:
        v[f"polities_{y}"] = float(pc[y - gd.T0])
    pool["polity_series"].append(pc.tolist())
    br = births(m)
    wars = gd.wars_of(m)
    collapse_years: set[tuple[str, int]] = set()
    for w in wars:
        if w.treaty is not None and gd.cause(w.treaty, "collapse of the loser") is not None:
            for s in w.sides:
                collapse_years.add((s, int(w.end)))
    for how in ("holding", "crisis"):
        bs = {p: x for p, x in br.items() if x[0] == how}
        v[f"born_{how}"] = float(len(bs))
        v[f"born_{how}_units"] = float(sum(x[2] for x in bs.values()))
        lives: list[tuple[int, bool]] = []
        ends: Counter[str] = Counter()
        for p in bs:
            f, last, alive = life(m, p)
            if f < 0:
                ends["never held"] += 1
                continue
            lives.append((last - f + 1, alive))
            ends["alive at 200" if alive else end_path(m, p, last, collapse_years)] += 1
        dead = [d for d, a in lives if not a]
        v[f"born_{how}_life_median"] = float(np.median(dead)) if dead else math.nan
        v[f"born_{how}_alive_200"] = float(sum(a for _, a in lives))
        pool[f"born_{how}_life"] += [d for d, _ in lives]
        pool[f"born_{how}_end"].append(dict(ends))
    # ---- wars
    newborn = set(br)
    inter = [w for w in wars if w.kind != "civil" and w.start >= gd.BRANCH]
    v["wars"] = float(len(inter))
    paths = Counter(path_of(w.treaty, w.stopped is not None) for w in inter)
    for pk in ("collapse", "early", "end", "stopped", "open"):
        v[f"peace_{pk}"] = float(paths.get(pk, 0))
    v["wars_with_newborn"] = (
        float(np.mean([any(s in newborn for s in w.sides) for w in inter])) if inter else math.nan
    )
    gained: dict[tuple[str, str], float] = defaultdict(float)
    ce = m.cessions
    for i in range(len(ce.get("t", []))):
        x = land[geo.col[ce["unit"][i]]]
        gained[(ce["war"][i], ce["owner_after"][i])] += x
        gained[(ce["war"][i], ce["owner_before"][i])] -= x
    g5: list[dict[str, Any]] = []
    for w in inter:
        a, b = w.sides
        ra, rb = m.prow(a, int(w.start) - 1), m.prow(b, int(w.start) - 1)
        if ra is None or rb is None or max(ra["soldiers"], rb["soldiers"]) <= 0:
            continue
        ratio = max(ra["soldiers"], rb["soldiers"]) / max(min(ra["soldiers"], rb["soldiers"]), 1e-9)
        pool["ratios"].append(ratio)
        if w.treaty is None:
            continue
        big = a if ra["soldiers"] >= rb["soldiers"] else b
        small = b if big == a else a
        g5.append(
            {
                "ratio": ratio,
                "gained": gained[(w.name, big)] > 0,
                "ceded_any": any(gained[(w.name, s)] != 0 for s in w.sides),
                "newborn": a in newborn or b in newborn,
                "small_newborn": small in newborn,
                "path": path_of(w.treaty, False),
                "big_soldiers": max(ra["soldiers"], rb["soldiers"]),
                "small_soldiers": min(ra["soldiers"], rb["soldiers"]),
                "big_initiated": big == a,
                "small_from_big": gd.rebel(small) and gd.parent(small) == big,
                "big_lost": gained[(w.name, big)] < 0,
            }
        )
    for row in g5:
        row["seed"] = m.seed
    pool["g5"] += g5
    mid = [r for r in g5 if 5 <= r["ratio"] < 20]
    v["g5_5_20_wars"] = float(len(mid))
    v["g5_5_20_rate"] = float(np.mean([r["gained"] for r in mid])) if mid else math.nan
    big5 = [r for r in g5 if r["ratio"] >= 5]
    v["g5_wars"] = float(len(big5))
    v["g5_rate"] = float(np.mean([r["gained"] for r in big5])) if big5 else math.nan
    # ---- cap tallies: war length, wars per pair, after an ordinary peace
    pairs = Counter(frozenset(w.sides) for w in inter)
    v["wars_per_pair_mean"] = float(np.mean(list(pairs.values()))) if pairs else math.nan
    v["pairs_rewar_share"] = (
        float(np.mean([n_ > 1 for n_ in pairs.values()])) if pairs else math.nan
    )
    durations = [w.end - w.start for w in inter if w.treaty is not None]
    v["war_years_median"] = float(np.median(durations)) if durations else math.nan
    pool["durations"] += [
        (w.end - w.start, path_of(w.treaty, False)) for w in inter if w.treaty is not None
    ]
    seen: dict[frozenset[str], int] = defaultdict(int)
    for w in sorted(inter, key=lambda w: w.start):
        key = frozenset(w.sides)
        seen[key] += 1
        if w.treaty is None:
            continue
        pth = path_of(w.treaty, False)
        pool["collapse_by_order"].append((min(seen[key], 3), pth == "collapse"))
        if pth != "collapse":
            # after an ordinary peace: the loser's land and soldiers over the winner's
            a, b = w.sides
            t = int(w.end)
            if t + 1 > gd.T1:
                continue
            la, lb = m.area(a, geo, t), m.area(b, geo, t)
            sa, sb = m.prow(a, t), m.prow(b, t)
            if not (sa and sb) or min(sa["soldiers"], sb["soldiers"]) <= 0:
                continue
            ga, gb = gained[(w.name, a)], gained[(w.name, b)]
            win = a if ga >= gb else b
            ls, ws = (sb, sa) if win == a else (sa, sb)
            pool["after_ordinary"].append(
                {
                    "loser_over_winner_soldiers": ls["soldiers"] / ws["soldiers"],
                    "loser_land_km2": lb if win == a else la,
                }
            )
    return v, pool


def holding_tables(m: gd.Member) -> dict[str, Any] | None:
    assert m.path is not None
    if not (m.path / "holding.parquet").exists():
        return None
    h = gd.table(m.path, "holding")
    u = gd.table(m.path, "holding_units")
    load, cap = np.asarray(h["load"]), np.asarray(h["capacity"])
    ratio = np.divide(load, cap, out=np.full_like(load, np.inf), where=cap > 0)
    lost = np.asarray(u["lost"], dtype=bool)
    kap, cost, capc = np.asarray(u["kappa"]), np.asarray(u["cost"]), np.asarray(u["cost_capital"])
    age = np.asarray(u["age"])
    return {
        "ratio": ratio.tolist(),
        "load": load.tolist(),
        "cap": cap.tolist(),
        "overloaded": float(np.mean(load > cap)) if len(load) else math.nan,
        "unreachable_rows": int(np.sum(np.asarray(h["unreachable"]) > 0)),
        "lost_kappa": kap[lost].tolist(),
        "lost_cost": cost[lost].tolist(),
        "rows": len(kap),
        "units": {"age": age, "kappa": kap, "cost": cost, "cost_capital": capc},
    }


AGES = ((0, 0.5), (0.5, 2), (2, 5), (5, 10), (10, 25), (25, 1e9))


def integration_effect(u: dict[str, np.ndarray]) -> dict[str, Any]:
    """``_integrated_cost`` on the holding (§2.3 of the owner's instruction), pooled over
    the unit-years of new land: by age, the supply cost ``c/λ`` from the polity's sources
    against the capital alone, the factor ``φ / φ_capital = exp(c_cap - c)`` by which the
    integrated bases cut the load, the share of unit-years whose cost is their own
    source's ``-ln κ`` (the unit supplies itself), and the load factor ``(1 - κ)/φ``
    against ``1/φ_capital``."""
    age, kap, cost, capc = u["age"], u["kappa"], u["cost"], u["cost_capital"]
    out: dict[str, Any] = {"unit_years": len(age)}
    for lo, hi in AGES:
        sel = (age >= lo) & (age < hi)
        if not sel.any():
            continue
        c, cc, k = cost[sel], capc[sel], kap[sel]
        fin = np.isfinite(c) & np.isfinite(cc)
        selfb = (k > 0) & np.isclose(c, -np.log(np.where(k > 0, k, 1.0)), rtol=1e-9, atol=1e-12)
        out[f"age {lo:g}-{hi:g}"] = {
            "unit_years": int(sel.sum()),
            "kappa_median": round(float(np.median(k)), 4),
            "cost_q": qs(c.tolist()),
            "cost_capital_q": qs(cc.tolist()),
            "phi_gain_q": qs(np.exp(cc[fin] - c[fin]).tolist()),
            "self_supplied": round(float(np.mean(selfb)), 4),
            "load_factor_q": qs(((1 - k) * np.exp(c)).tolist()),
            "load_factor_capital_only_q": qs(((1 - k) * np.exp(cc)).tolist()),
        }
    return out


def analyse(
    run: Path, geo: gd.Geo, labels: np.ndarray, node_land: np.ndarray, cuts: Sequence[float] | None
) -> dict[str, Any]:
    ms = gd.members(run, geo)
    per: dict[int, dict[str, float]] = {}
    pool: dict[str, Any] = defaultdict(list)
    hold: dict[str, Any] = defaultdict(list)
    for m in ms:
        assert m.path is not None
        herd = gd.herding_land(m.path, labels, node_land, len(geo.ids))
        v, p = member_rows(m, geo, herd, cuts)
        ht = holding_tables(m)
        if ht is not None:
            v["holding_ratio_median"] = float(np.median(ht["ratio"])) if ht["ratio"] else math.nan
            v["holding_overloaded_share"] = ht["overloaded"]
            v["holding_lost_units"] = float(len(ht["lost_kappa"]))
            for k in ("ratio", "load", "cap", "lost_kappa", "lost_cost"):
                hold[k] += ht[k]
            hold["unreachable_rows"].append(ht["unreachable_rows"])
            for k, x in ht["units"].items():
                hold[f"u_{k}"].append(x)
        per[m.seed] = v
        for k, x in p.items():
            pool[k] += x
    keys = sorted({k for v in per.values() for k in v})
    out: dict[str, Any] = {
        "members": len(ms),
        "spread": {k: cr.spread([per[s].get(k, math.nan) for s in sorted(per)]) for k in keys},
        "per_member": per,
    }
    g5 = pool["g5"]

    def g5sum(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {"wars": len(rows), "rate": round(float(np.mean([r["gained"] for r in rows])), 4)
                if rows else math.nan}  # fmt: skip

    comp: dict[str, Any] = {}
    for lo, hi in RATIO_BINS:
        rows = [r for r in g5 if lo <= r["ratio"] < hi]
        comp[f"{lo:g}-{hi:g}"] = {
            "all": g5sum(rows),
            "with newborn": g5sum([r for r in rows if r["newborn"]]),
            "without newborn": g5sum([r for r in rows if not r["newborn"]]),
            "smaller side newborn": g5sum([r for r in rows if r["small_newborn"]]),
            "by path": {
                k: g5sum([r for r in rows if r["path"] == k]) for k in ("collapse", "early", "end")
            },
            "no cession at all": sum(not r["ceded_any"] for r in rows),
            "big side lost land": sum(r["big_lost"] for r in rows),
            "smaller side born of the bigger": g5sum([r for r in rows if r["small_from_big"]]),
            "big initiated": round(float(np.mean([r["big_initiated"] for r in rows])), 4)
            if rows
            else math.nan,
            "big soldiers q": qs([r["big_soldiers"] for r in rows]),
            "small soldiers q": qs([r["small_soldiers"] for r in rows]),
        }
    out["g5_composition"] = comp
    out["ratios_q"] = qs(pool["ratios"])
    out["years_to_loss_q"] = qs(pool["years_to_loss"])
    for how in ("holding", "crisis"):
        out[f"born_{how}_life_q"] = qs(pool[f"born_{how}_life"])
        ends: Counter[str] = Counter()
        for d in pool[f"born_{how}_end"]:
            ends.update(d)
        out[f"born_{how}_end"] = dict(ends)
    series = np.asarray(pool["polity_series"])
    if len(series):
        out["polity_series_median"] = np.median(series, axis=0)[::10].tolist()
    dur = pool["durations"]
    out["war_years_q_by_path"] = {
        k: qs([d for d, p in dur if p == k]) for k in ("collapse", "early", "end")
    }
    cbo = pool["collapse_by_order"]
    out["collapse_share_by_pair_war_order"] = {
        str(k): {
            "peaces": sum(1 for o, _ in cbo if o == k),
            "collapse_share": round(float(np.mean([c for o, c in cbo if o == k])), 4)
            if any(o == k for o, _ in cbo)
            else math.nan,
        }
        for k in (1, 2, 3)
    }
    ao = pool["after_ordinary"]
    out["after_ordinary_peace"] = {
        "peaces": len(ao),
        "loser_over_winner_soldiers_q": qs([r["loser_over_winner_soldiers"] for r in ao]),
        "loser_land_km2_q": qs([r["loser_land_km2"] for r in ao]),
    }
    ce = pool["cost_events"]
    if ce and cuts is not None:
        out["lost_25y_by_cost_tercile_pooled"] = {}
        for third in (0, 1, 2):
            tsel = [(a, kk) for c, a, kk in ce if tercile(c, cuts) == third and kk is not None]
            den = sum(a for a, _ in tsel)
            out["lost_25y_by_cost_tercile_pooled"][str(third)] = (
                round(sum(a for a, kk in tsel if not kk) / den, 4) if den else math.nan
            )
        out["cost_unknown_events"] = sum(not math.isfinite(c) for c, _, _ in ce)
    if hold:
        out["holding"] = {
            "ratio_q": qs(hold["ratio"]),
            "load_q": qs(hold["load"]),
            "cap_q": qs(hold["cap"]),
            "lost_kappa_q": qs(hold["lost_kappa"]),
            "lost_cost_q": qs(hold["lost_cost"]),
            "unreachable_rows": int(sum(hold["unreachable_rows"])),
            "integration": integration_effect(
                {
                    k: np.concatenate(hold[f"u_{k}"])
                    for k in ("age", "kappa", "cost", "cost_capital")
                }
            ),
        }
    return out


def cost_cuts(run: Path, geo: gd.Geo) -> list[float] | None:
    """The terciles of the supply cost at the acquisition, pooled over ``run``'s members."""
    vals: list[float] = []
    for m in gd.members(run, geo):
        es = gc.acquisitions(m, np.zeros(len(geo.ids)), geo, gc.holding_costs(m))
        vals += [e.cost for e in es if e.t <= gd.T1 - 25 and math.isfinite(e.cost)]
    if not vals:
        return None
    return [float(x) for x in np.quantile(vals, (1 / 3, 2 / 3))]


def paired(a: dict[int, dict[str, float]], b: dict[int, dict[str, float]]) -> dict[str, Any]:
    return gc.paired(a, b)


def main() -> int:
    ap = argparse.ArgumentParser()
    paths = DataPaths.default()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--base", type=Path, default=None)
    ap.add_argument("--cuts-from", type=Path, default=None)
    ap.add_argument("--out", default="g6-hc-analysis")
    args = ap.parse_args()
    out_dir = paths.cache_dir("runs", args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    geo = gd.load_geo(paths.cache_dir("runs", "g6-diag-analysis") / "geo.npz")
    crit = paths.cache_dir("runs", "g6-criteria-analysis") / "nodes.npz"
    labels, node_land = np.load(crit)["labels"], np.load(crit)["land_km2"]
    f = out_dir / "holding.json"
    res: dict[str, Any] = json.loads(f.read_text()) if f.exists() else {}
    cuts_run = args.cuts_from or args.base
    cuts = cost_cuts(cuts_run, geo) if cuts_run is not None else None
    res["cost_cuts"] = {"from": str(cuts_run), "cuts": cuts}
    runs = list(args.runs)
    if args.base is not None and args.base not in runs:
        runs.insert(0, args.base)
    for run in runs:
        res[run.name] = {"run": str(run), **analyse(run, geo, labels, node_land, cuts)}
        print(f"{run.name}: {res[run.name]['members']} members", flush=True)
    if args.base is not None:
        base = {int(k): v for k, v in res[args.base.name]["per_member"].items()}
        res.setdefault("paired", {})
        for run in args.runs:
            if run == args.base:
                continue
            rm = {int(k): v for k, v in res[run.name]["per_member"].items()}
            res["paired"][f"{run.name}_vs_{args.base.name}"] = paired(base, rm)
    f.write_text(json.dumps(gd.strip(res), indent=1, default=str))
    print(f"wrote {f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
