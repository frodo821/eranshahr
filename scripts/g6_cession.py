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

G-6' (``docs/evaluation-criteria.md`` v1.1, D; :func:`g6_prime_v11`): the share of the
herding land an interstate peace ceded to a receiver with herders under half its people
(by year 150) that the receiver then holds 50 years or more without a break, from the
``cessions`` table (a unit lost again in the peace's year counts, held 0 years); with
diagnostics 1 (25 years), 2 (the old spells from every change of owner, :func:`g6_prime`),
3 (pastoral minus settled land, also by strata) and 4 (by the receiver's herders).

Writes ``data/cache/runs/<out>/cession.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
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
"""G-6' (``docs/evaluation-criteria.md`` v1.1, D): acquisitions by this year (observable
for 50 years in a 200-year run)."""
G6P_YEARS = (25, 50)
G6P_REF = 0.25
"""The v1 draft's threshold, kept as a reference value only (v1.1: no pass/fail on it)."""
H_BINS = ((0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.01))
"""Diagnostic 4: the receiver's herders over its population at the acquisition."""
PERIODS = ((1, 50), (51, 100), (101, 150))


@dataclass(frozen=True)
class Acquisition:
    """One unit ceded by an interstate peace (a row of the ``cessions`` table): G-6''s
    event. ``held`` is the years the receiver owns it at the year's end without a break
    from the peace's year (0: lost in that year); ``None`` when the run ends before it is
    lost or held ``n`` years (undetermined, :func:`kept`)."""

    seed: int
    t: int
    unit: int
    receiver: str
    giver: str
    war: str
    collapse: bool
    h: float
    """The receiver's herders over its population, the ``polity`` row of the peace's year
    (as G-6 and the v1 draft of G-6'; ``h_before``: the year before)."""
    h_before: float
    herding_km2: float
    land_km2: float
    held: int
    open: bool
    """Never lost by the run's end (``held`` censored)."""
    soldiers: float
    """The receiver's soldiers the year before the peace (its power)."""
    dist_km: float
    """From the receiver's capital (great circle): the stand-in for the supply cost in
    runs without ``holding_units``."""
    cost: float
    """The supply cost ``c/λ`` at the acquisition (the ``holding_units`` row of the peace's
    year), NaN without it."""


def kept(e: Acquisition, n: int) -> bool | None:
    """Held ``n`` years or more (``True``), lost before (``False``), undetermined
    (``None``: still held at the run's end before ``n`` years)."""
    if e.held >= n:
        return True
    return None if e.open else False


def acquisitions(
    m: gd.Member, herd: np.ndarray, geo: gd.Geo, cost: dict[tuple[int, str], float] | None = None
) -> list[Acquisition]:
    """G-6''s events of a member: every unit an interstate peace ceded (the ``cessions``
    table, not the year-end owners: a unit lost again in the peace's year counts, held 0
    years), from the branch; a unit ceded twice is two events. ``herd``: herding land per
    unit (km², at the branch); ``cost``: ``(year, unit) -> c/λ`` from ``holding_units``."""
    ce = m.cessions
    if not ce.get("t"):
        return []
    hs = gd.herder_shares(m) or {}
    kinds = {w.name: w for w in gd.wars_of(m)}
    caps = gd.capitals(m)
    out = []
    for i in range(len(ce["t"])):
        before, after = ce["owner_before"][i], ce["owner_after"][i]
        if before == after:
            continue
        w = kinds.get(ce["war"][i])
        if w is None or w.kind == "civil" or ce["war"][i].startswith("civil war"):
            continue
        t = int(ce["t"][i])
        if t < gd.BRANCH:
            continue
        col = geo.col[ce["unit"][i]]
        k = m.code(after)
        seq = m.owner[t - gd.T0 :, col]
        lost = np.flatnonzero(seq != k)
        held = int(lost[0]) if len(lost) else len(seq)
        row = m.prow(after, t - 1)
        cap = gd.capital_at(caps, after, t)
        out.append(
            Acquisition(
                seed=m.seed,
                t=t,
                unit=col,
                receiver=after,
                giver=before,
                war=ce["war"][i],
                collapse=w.treaty is not None
                and gd.cause(w.treaty, "collapse of the loser") is not None,
                h=hs.get(t, {}).get(after, math.nan),
                h_before=hs.get(t - 1, {}).get(after, math.nan),
                herding_km2=float(herd[col]),
                land_km2=float(geo.land[col]),
                held=held,
                open=not len(lost),
                soldiers=float(row["soldiers"]) if row else math.nan,
                dist_km=gd.gc_km(geo, cap, ce["unit"][i]) if cap and cap in geo.col else math.nan,
                cost=(cost or {}).get((t, ce["unit"][i]), math.nan),
            )
        )
    return out


def targets(es: Sequence[Acquisition], h_key: str = "h") -> list[Acquisition]:
    """G-6''s set E: by ``G6P_LAST_START``, the receiver's herders under half its people
    (``h_key``: ``h``, the peace's year, or ``h_before``)."""
    return [
        e
        for e in es
        if e.t <= G6P_LAST_START
        and math.isfinite(getattr(e, h_key))
        and getattr(e, h_key) < cr.SETTLED_HERDERS
    ]


def retention(es: Sequence[Acquisition], n: int, weight: str = "herding_km2") -> float:
    """``Σ A_e 1[T_e ≥ n] / Σ A_e`` over the determined events with ``A_e > 0`` (NaN if
    none)."""
    num = den = 0.0
    for e in es:
        a = getattr(e, weight)
        k = kept(e, n)
        if a > 0 and k is not None:
            den += a
            num += a if k else 0.0
    return num / den if den > 0 else math.nan


def settled_events(es: Sequence[Acquisition]) -> list[Acquisition]:
    """Diagnostic 3's settled land: the events of units without herding land."""
    return [e for e in es if e.herding_km2 <= 0]


def stratified_gap(es: Sequence[Acquisition], n: int = 50) -> dict[str, Any]:
    """Diagnostic 3 with the conditions held alike: strata by the receiver's soldiers
    (terciles over ``es``), the supply cost (terciles of ``cost``, else of the capital
    distance), the period (``PERIODS``) and the receiver's herders (< 0.1, 0.1-0.5); in each
    stratum with both kinds of land ``R_p - R_s`` (land-weighted), combined with the
    Mantel-Haenszel weights ``A_p A_s / (A_p + A_s)``."""
    if not es:
        return {"gap": math.nan, "strata": 0}
    use_cost = sum(math.isfinite(e.cost) for e in es) >= 0.9 * len(es)
    dist = [e.cost if use_cost else e.dist_km for e in es]
    sold = [e.soldiers for e in es]

    def cuts(v: Sequence[float]) -> np.ndarray:
        a = np.asarray([x for x in v if math.isfinite(x)])
        return np.quantile(a, (1 / 3, 2 / 3)) if len(a) else np.array([math.nan, math.nan])

    cd, cs = cuts(dist), cuts(sold)

    def bin_of(x: float, c: np.ndarray) -> int:
        return -1 if not math.isfinite(x) else int(np.searchsorted(c, x, side="right"))

    strata: dict[tuple[int, ...], list[Acquisition]] = defaultdict(list)
    for e, d, so in zip(es, dist, sold, strict=True):
        per = next((k for k, (lo, hi) in enumerate(PERIODS) if lo <= e.t <= hi), -1)
        strata[(bin_of(so, cs), bin_of(d, cd), per, int(e.h >= cr.G6D_MIXED))].append(e)
    num = den = 0.0
    used = 0
    for group in strata.values():
        past = [e for e in group if e.herding_km2 > 0]
        sett = settled_events(group)
        rp, rs = retention(past, n), retention(sett, n, "land_km2")
        ap = sum(e.herding_km2 for e in past if kept(e, n) is not None)
        as_ = sum(e.land_km2 for e in sett if kept(e, n) is not None)
        if not (math.isfinite(rp) and math.isfinite(rs)):
            continue
        wt = ap * as_ / (ap + as_)
        num += wt * (rp - rs)
        den += wt
        used += 1
    return {
        "gap": num / den if den > 0 else math.nan,
        "strata": used,
        "of": len(strata),
        "supply": "cost" if use_cost else "capital distance (km)",
    }


def holding_costs(m: gd.Member) -> dict[tuple[int, str], float] | None:
    """``(year, unit) -> c/λ`` of the ``holding_units`` table (``holding_record``)."""
    assert m.path is not None
    f = m.path / "holding_units.parquet"
    if not f.exists():
        return None
    t = gd.table(m.path, "holding_units")
    return {(int(t["t"][i]), t["unit"][i]): float(t["cost"][i]) for i in range(len(t["t"]))}


def g6_prime_member(es: Sequence[Acquisition]) -> dict[str, float]:
    """One member's G-6' and diagnostics 1, 3, 4 (NaN where no event)."""
    tg = targets(es)
    out = {
        "g6_prime_50y": retention(tg, 50),
        "g6_prime_25y": retention(tg, 25),
        "g6_prime_50y_h_before": retention(targets(es, "h_before"), 50),
        "settled_50y": retention(settled_events(tg), 50, "land_km2"),
    }
    out["gap_50y"] = out["g6_prime_50y"] - out["settled_50y"]
    for lo, hi in H_BINS:
        sel = [e for e in es if e.t <= G6P_LAST_START and math.isfinite(e.h) and lo <= e.h < hi]
        out[f"h_{lo:g}-{hi:g}_50y"] = retention(sel, 50)
    return out


def g6_prime_spells(m: gd.Member, herd: np.ndarray) -> list[tuple[float, float, float, bool]]:
    """The old G-6' (v1 draft; v1.1 diagnostic 2): the spells of one owner of herding land
    (``herd``, km² per unit at the branch) that start after the branch, by year
    ``G6P_LAST_START``, with a holder of ``h < 0.5`` at the start (from the year-end owners:
    any change of owner starts a spell): (length, herding land, the holder's h, open at
    200)."""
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
        "G-6' share >= 50y (old, every change of owner)": cr.judge_r(per, cr.Range(0.0, G6P_REF))
        if per
        else {"judgment": cr.NA},
        "share >= 25y": cr.spread(per25),
        "share >= 50y, h < 0.1": cr.spread(per_settled),
        "taken herding land per member (M km2, spells x land)": cr.spread([x / 1e6 for x in land]),
        "spells": spells,
        "per_seed": by_seed,
    }


def g6_prime_v11(
    ms: Sequence[gd.Member], labels: np.ndarray, node_land: np.ndarray, geo: gd.Geo
) -> dict[str, Any]:
    """G-6' (v1.1, D) and its diagnostics over a run's members; the old G-6' (every change
    of owner, :func:`g6_prime`) is diagnostic 2."""
    per: dict[int, dict[str, float]] = {}
    pooled: list[Acquisition] = []
    counts = {"events": 0, "lost_in_year": 0, "undetermined_50y": 0}
    for m in ms:
        assert m.path is not None
        herd = gd.herding_land(m.path, labels, node_land, len(geo.ids))
        if herd is None:
            continue
        es = acquisitions(m, herd, geo, holding_costs(m))
        tg = [e for e in targets(es) if e.herding_km2 > 0]
        counts["events"] += len(tg)
        counts["lost_in_year"] += sum(e.held == 0 for e in tg)
        counts["undetermined_50y"] += sum(kept(e, 50) is None for e in tg)
        per[m.seed] = g6_prime_member(es)
        pooled += [e for e in es if e.t <= G6P_LAST_START]
    keys = sorted({k for v in per.values() for k in v})
    tg_all = targets(pooled)
    out: dict[str, Any] = {
        "G-6' (50y, D)": cr.spread([per[s]["g6_prime_50y"] for s in sorted(per)]),
        "reference 0.25 (v1 draft, not judged): members <= 0.25": sum(
            per[s]["g6_prime_50y"] <= G6P_REF for s in per
        ),
        "diag 1 (25y)": cr.spread([per[s]["g6_prime_25y"] for s in sorted(per)]),
        "diag 3 gap R50 pastoral - settled": cr.spread([per[s]["gap_50y"] for s in sorted(per)]),
        "settled R50": cr.spread([per[s]["settled_50y"] for s in sorted(per)]),
        "diag 3 stratified (pooled)": stratified_gap(
            [e for e in tg_all if e.herding_km2 > 0] + settled_events(tg_all)
        ),
        "diag 4 by receiver h (pooled)": {
            f"{lo:g}-{hi:g}": {
                "R50": retention([e for e in pooled if lo <= e.h < hi], 50),
                "events": sum(lo <= e.h < hi and e.herding_km2 > 0 for e in pooled),
            }
            for lo, hi in H_BINS
        },
        "G-6' with h the year before": cr.spread(
            [per[s]["g6_prime_50y_h_before"] for s in sorted(per)]
        ),
        "counts": counts,
        "per_member": {s: per[s] for s in sorted(per)},
        "keys": keys,
    }
    return out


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
            res[run.name]["per_member"][sd]["g6_prime_old_50y"] = v
        v11 = g6_prime_v11(ms, labels, node_land, geo)
        res[run.name]["g6_prime_v11"] = v11
        for sd, row in v11["per_member"].items():
            res[run.name]["per_member"].setdefault(sd, {}).update(row)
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
