# ruff: noqa: E501
"""G6 expansion diagnosis (``docs/g6-expansion-diagnosis.md``): what limits, or fails to
limit, territorial expansion in the global model mode. Reads stored runs only (``g6-r3``
and the ``g6-diag-*`` ensembles of ``scripts/g6_diag_run.py``); changes nothing.

    uv run python scripts/g6_diag.py [--run data/cache/runs/g6-r3]
    uv run python scripts/g6_diag.py --compare data/cache/runs/g6-r4 data/cache/runs/g6-dist-a ...
        [--compare-out g6-dist-analysis] [--compare-fig g6_dist_compare]

Writes ``data/cache/runs/g6-diag-analysis/diag.json`` and the figures
``data/cache/figures/g6_diag_*.png``.

Sections (keys of ``diag.json``):

- ``cap``: the soldiers' two limits (``polity.py``: ``min(grain / soldier_cost,
  mobilization · population)``), which binds, the army without the cap;
- ``battles``, ``occupations``, ``war_outcomes``: who wins, against the strength and
  population ratios;
- ``reach``: distance from the receiver's capital of the units ceded to it;
- ``frictions``: crises, secessions, civil wars, weariness and the army split against
  size; the onset hazard against the balance;
- ``flicker``: owner changes undone within 5 years, by mechanism;
- ``births``: polities born (rebels), their lives; unowned land;
- ``traces``: Han-Xiongnu and Satavahana per member and one member in detail;
- ``fronts``: the supply factor at the front (``g6-diag-trace``'s ``diag_fronts``);
- ``ablations``: headline numbers of every ``g6-diag-*`` run against ``g6-r3``'s same seeds.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402

T0, T1, BRANCH = 0, 200, 1
YEARS = T1 - T0 + 1
HAN, XIONGNU, SATA, PARTHIA, ROME = (
    "polity:han_dynasty",
    "polity:xiongnu",
    "polity:satavahana_dynasty",
    "polity:parthian_empire",
    "polity:roman_empire",
)
BIG = (
    HAN,
    ROME,
    PARTHIA,
    XIONGNU,
    SATA,
    "polity:indo_scythians",
    "polity:indo_parthians",
    "polity:yuezhi",
)
NONE = "polity:none"
SOLDIER_COST = 1500.0
MOBILIZATION = 0.01
R_EARTH = 6371.0


def rebel(p: str) -> bool:
    return "-rebels-" in p


def parent(p: str) -> str:
    """A rebel's direct parent (``polity:x-rebels-t-u`` -> ``polity:x``)."""
    return p.rsplit("-rebels-", 1)[0]


def short(p: str) -> str:
    return p.split(":", 1)[-1]


def q(v: Sequence[float], qs: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9)) -> list[float]:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    return [round(float(x), 4) for x in np.quantile(a, qs)] if len(a) else []


def med(v: Sequence[float]) -> float:
    a = [x for x in v if x is not None and np.isfinite(x)]
    return round(float(np.median(a)), 4) if a else math.nan


# ----------------------------------------------------------------------------- geography


@dataclass
class Geo:
    ids: list[str]
    col: dict[str, int]
    land: np.ndarray  # km²
    xyz: np.ndarray  # unit vectors of the land-weighted centres
    adj: dict[int, set[int]]


def load_geo(cache: Path) -> Geo:
    """Unit ids, land areas and centres (``g6_run.geography``), cached as npz."""
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        ids = [str(x) for x in z["ids"]]
        adj: dict[int, set[int]] = defaultdict(set)
        for i, j in z["edges"].tolist():
            adj[i].add(j)
            adj[j].add(i)
        return Geo(ids, {u: k for k, u in enumerate(ids)}, z["land"], z["xyz"], adj)
    from g6_run import geography
    from scenarios.world import world_inputs
    from scenarios.world_borders import world_history

    inputs = world_inputs()
    units = world_history(inputs).units
    g = geography(inputs, units)
    lon, lat = np.radians(g.lon), np.radians(g.lat)
    xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    col = {u: k for k, u in enumerate(g.ids)}
    edges = sorted(
        {(min(col[a], col[b]), max(col[a], col[b])) for a, bs in g.adj.items() for b in bs}
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, ids=np.array(g.ids), land=g.land / 1e6, xyz=xyz, edges=np.array(edges))
    return load_geo(cache)


def gc_km(geo: Geo, a: str, b: str) -> float:
    d = float(np.clip(geo.xyz[geo.col[a]] @ geo.xyz[geo.col[b]], -1, 1))
    return R_EARTH * math.acos(d)


def components(geo: Geo, cols: Sequence[int]) -> int:
    left = set(cols)
    n = 0
    while left:
        n += 1
        todo = [left.pop()]
        while todo:
            v = todo.pop()
            for w in geo.adj.get(v, ()):
                if w in left:
                    left.discard(w)
                    todo.append(w)
    return n


# ----------------------------------------------------------------------------- members


@dataclass
class Member:
    seed: int
    owner: np.ndarray  # (years, units) int codes
    codes: list[str]
    events: list[dict[str, Any]]
    polity: dict[str, list[Any]]
    cessions: dict[str, list[Any]]
    cohesion: dict[str, list[Any]]
    exhaustion: dict[str, list[Any]]
    onset: dict[str, list[Any]]
    extra: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    _pol: dict[tuple[int, str], dict[str, float]] | None = None

    def code(self, p: str) -> int:
        try:
            return self.codes.index(p)
        except ValueError:
            return -1

    def area(self, p: str, geo: Geo, year: int) -> float:
        c = self.code(p)
        return float(geo.land[self.owner[year - T0] == c].sum()) if c >= 0 else 0.0

    def prow(self, p: str, t: int) -> dict[str, float] | None:
        """The polity row of ``p`` at year ``t`` (else the latest before)."""
        if self._pol is None:
            self._pol = {}
            for i in range(len(self.polity["t"])):
                self._pol[(int(self.polity["t"][i]), self.polity["polity"][i])] = {
                    k: self.polity[k][i] for k in self.polity
                }
        for tt in range(t, T0 - 1, -1):
            r = self._pol.get((tt, p))
            if r is not None:
                return r
        return None


def table(d: Path, name: str) -> dict[str, list[Any]]:
    f = d / f"{name}.parquet"
    return pq.read_table(f).to_pydict() if f.exists() else {}


def load_member(d: Path, geo: Geo, extra: Sequence[str] = ()) -> Member:
    b = pq.read_table(d / "borders.parquet", columns=["t", "unit", "owner"])
    t = np.asarray(b["t"].to_numpy(), dtype=np.int64) - T0
    units = b["unit"].to_pylist()
    enc = b["owner"].dictionary_encode().combine_chunks()
    codes = [str(x) for x in enc.dictionary.to_pylist()]
    idx = enc.indices.to_numpy()
    owner = np.full((YEARS, len(geo.ids)), -1, dtype=np.int32)
    owner[t, [geo.col[u] for u in units]] = idx
    evs = json.loads((d / "events.json").read_text())
    evs = [e for e in evs if e["system"] == "borders"]
    m = Member(
        int(d.name.split("-")[1]),
        owner,
        codes,
        evs,
        table(d, "polity"),
        table(d, "cessions"),
        table(d, "cohesion"),
        table(d, "war_exhaustion"),
        table(d, "war_onset"),
    )
    for name in extra:
        m.extra[name] = table(d, name)
    return m


def members(run: Path, geo: Geo, extra: Sequence[str] = ()) -> list[Member]:
    ds = sorted(
        (d for d in (run / "members" / "members").glob("seed-*") if d.name.split("-")[1].isdigit()),
        key=lambda p: int(p.name.split("-")[1]),
    )
    return [load_member(d, geo, extra) for d in ds if (d / "run.json").exists()]


def cause(ev: dict[str, Any], name: str) -> Any:
    for c in ev["causes"]:
        if c["name"] == name:
            return c["value"]
    return None


def cause_prefix(ev: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {
        c["name"][len(prefix) :]: c["value"] for c in ev["causes"] if c["name"].startswith(prefix)
    }


@dataclass
class War:
    name: str
    sides: tuple[str, str]  # (initiator, target) for onsets
    start: float
    end: float
    kind: str  # onset, renewal, civil
    treaty: dict[str, Any] | None
    onset: dict[str, Any] | None
    stopped: dict[str, Any] | None = None
    """The ``war_stopped`` event if a side's end stopped the war (its time is ``end``)."""


def wars_of(m: Member) -> list[War]:
    """The member's wars, each to its peace or, if a side ended first, to the stop
    (runs before docs/p6-borders.md §13.26 1 still record a peace at the nominal end
    after the stop: it is not counted)."""
    treaties = {}
    stops: dict[str, dict[str, Any]] = {}
    for e in m.events:
        if e["kind"] == "treaty":
            treaties[e["summary"].split("peace ending ", 1)[1].split(": ", 1)[0]] = e
        elif e["kind"] == "war_stopped":
            stops.setdefault(e["summary"].split(" stops: ", 1)[0], e)

    def war(name: str, sides: tuple[str, str], t: float, kind: str, onset: Any) -> War:
        tr, st = treaties.get(name), stops.get(name)
        if st is not None and (tr is None or st["t"] < tr["t"]):
            return War(name, sides, t, st["t"], kind, None, onset, st)
        return War(name, sides, t, tr["t"] if tr else T1 + 1, kind, tr, onset)

    out = []
    for e in m.events:
        if e["kind"] == "war":
            name, rest = e["summary"].split(": ", 1)
            a = rest.split(" against ", 1)[0]
            b = rest.split(" against ", 1)[1].split(" until ", 1)[0]
            kind = "onset" if "(onset" in rest else "renewal"
            out.append(war(name, (a, b), e["t"], kind, e if kind == "onset" else None))
        elif e["kind"] == "secession" and " secede as " in e["summary"]:
            par = e["summary"].split(" units of ", 1)[1].split(" secede as ", 1)[0]
            rb = e["summary"].split(" secede as ", 1)[1].split(" ", 1)[0]
            out.append(war(f"civil war {rb}", (par, rb), e["t"], "civil", e))
    return out


def capitals(m: Member) -> dict[str, list[tuple[float, str]]]:
    out: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for e in m.events:
        if e["kind"] == "capital":
            p = e["summary"].split(" has its capital at ", 1)[0]
            u = e["summary"].split(" has its capital at ", 1)[1].split(" ", 1)[0]
            out[p].append((e["t"], u))
    return out


def capital_at(caps: dict[str, list[tuple[float, str]]], p: str, t: float) -> str | None:
    best = None
    for tt, u in caps.get(p, ()):
        if tt <= t + 1e-9:
            best = u
    return best


# ----------------------------------------------------------------------------- analyses


def a_cap(ms: Sequence[Member]) -> dict[str, Any]:
    """Which limit of the soldiers binds; the army without the 1 % cap."""
    rows = []
    for m in ms:
        pt = m.polity
        for i in range(len(pt["t"])):
            if pt["t"][i] < BRANCH or pt["population"][i] <= 0:
                continue
            pop, tax, sol = pt["population"][i], pt["tax"][i], pt["soldiers"][i]
            rows.append(
                (
                    m.seed,
                    int(pt["t"][i]),
                    pt["polity"][i],
                    pop,
                    max(tax, 0.0) / SOLDIER_COST,
                    MOBILIZATION * pop,
                    sol,
                )
            )
    pop = np.array([r[3] for r in rows])
    grain = np.array([r[4] for r in rows])
    cap = np.array([r[5] for r in rows])
    capped = grain > cap * (1 + 1e-9)
    out: dict[str, Any] = {
        "polity_years": len(rows),
        "cap_binds_share": float(capped.mean()),
        "cap_binds_share_pop_weighted": float((pop * capped).sum() / pop.sum()),
        "grain_over_cap_quantiles_when_capped": q((grain / cap)[capped]),
        "soldiers_per_person_when_grain_binds": q((grain / pop)[~capped]),
        "per_polity": {},
    }
    by: dict[str, list[tuple[float, float, float, bool]]] = defaultdict(list)
    for r, c in zip(rows, capped, strict=True):
        if r[2] in BIG:
            by[r[2]].append((r[3], r[4], r[5], bool(c)))
    for p, v in by.items():
        a = np.array(v)
        out["per_polity"][short(p)] = {
            "years": len(v),
            "cap_binds_share": float(a[:, 3].mean()),
            "pop_M_median": float(np.median(a[:, 0]) / 1e6),
            "soldiers_capped_k_median": float(np.median(np.minimum(a[:, 1], a[:, 2])) / 1e3),
            "soldiers_uncapped_k_median": float(np.median(a[:, 1]) / 1e3),
            "soldiers_per_person_median": float(np.median(np.minimum(a[:, 1], a[:, 2]) / a[:, 0])),
        }
    # concentration: log soldiers against log population (slope 1: an army in proportion)
    sol = np.minimum(grain, cap)
    ok = (sol > 0) & (pop > 0)
    out["slope_log_soldiers_on_log_pop"] = float(np.polyfit(np.log(pop[ok]), np.log(sol[ok]), 1)[0])
    out["_rows"] = rows
    return out


def a_battles(ms: Sequence[Member]) -> dict[str, Any]:
    pis, stronger_won, ratio, n_dec = [], [], [], 0
    for m in ms:
        for e in m.events:
            if e["kind"] == "battle_declined":
                n_dec += 1
            if e["kind"] != "battle":
                continue
            s = cause_prefix(e, "army strength ")
            if len(s) != 2:
                continue
            (pa, sa), (pb, sb) = s.items()
            winner = e["summary"].split(" defeats ", 1)[0]
            hi = pa if sa >= sb else pb
            pis.append(max(sa, sb) / (sa + sb) if sa + sb > 0 else 0.5)
            stronger_won.append(winner == hi)
            ratio.append(max(sa, sb) / max(min(sa, sb), 1e-9))
    pis_a = np.array(pis)
    return {
        "battles": len(pis),
        "declined": n_dec,
        "stronger_army_pi_quantiles": q(pis),
        "stronger_won_share": float(np.mean(stronger_won)),
        "pi_over_0.9_share": float((pis_a > 0.9).mean()),
        "army_ratio_quantiles": q(ratio),
    }


def a_occupations(ms: Sequence[Member]) -> dict[str, Any]:
    pis, ratio = [], []
    for m in ms:
        for e in m.events:
            if e["kind"] != "occupation":
                continue
            pis.append(cause(e, "pi"))
            sa, sd = cause(e, "S_attacker(x_u)"), cause(e, "S_defender(x_u)")
            if sa and sd:
                ratio.append(sa / sd)
    return {
        "occupations": len(pis),
        "pi_quantiles": q(pis),
        "attacker_over_defender_potential": q(ratio),
    }


def a_war_outcomes(ms: Sequence[Member], geo: Geo) -> dict[str, Any]:
    """Interstate wars with a treaty: who gains units, against the ratios at the start."""
    rows = []
    for m in ms:
        fights: Counter[str] = Counter()
        for e in m.events:
            if e["kind"] in ("occupation", "battle"):
                fights[e["summary"].split(" (", 1)[1].split(", ", 1)[0]] += 1
        ces: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        ce = m.cessions
        for i in range(len(ce.get("t", []))):
            ces[ce["war"][i]].append((ce["unit"][i], ce["owner_before"][i], ce["owner_after"][i]))
        for w in wars_of(m):
            if w.kind == "civil" or w.treaty is None or w.start < BRANCH:
                continue
            a, b = w.sides
            ra, rb = m.prow(a, int(w.start) - 1), m.prow(b, int(w.start) - 1)
            if ra is None or rb is None:
                continue
            ga = sum(geo.land[geo.col[u]] for u, ob, oa in ces[w.name] if oa == a and ob == b)
            gb = sum(geo.land[geo.col[u]] for u, ob, oa in ces[w.name] if oa == b and ob == a)
            na = sum(1 for _, ob, oa in ces[w.name] if oa == a)
            nb = sum(1 for _, ob, oa in ces[w.name] if oa == b)
            rows.append({
                "seed": m.seed, "war": w.name, "a": a, "b": b, "start": w.start, "end": w.end, "kind": w.kind,
                "str_a": ra["military_strength"], "str_b": rb["military_strength"],
                "pop_a": ra["population"], "pop_b": rb["population"],
                "gain_a_km2": ga, "gain_b_km2": gb, "units_a": na, "units_b": nb,
                "collapse": "collapse" in w.treaty["summary"] or cause(w.treaty, "collapse of the loser") is not None,
                "fights": fights[w.name],
                "balance": cause(w.onset, "balance") if w.onset else None,
            })  # fmt: skip
    decided = [r for r in rows if (r["units_a"] > 0) != (r["units_b"] > 0)]
    strong_gains = [(r["units_a"] > 0) == (r["str_a"] >= r["str_b"]) for r in decided]
    bins = [(1, 2), (2, 5), (5, 20), (20, 100), (100, math.inf)]
    by_bin = {}
    for lo, hi in bins:
        sel = [
            r
            for r in rows
            if lo <= max(r["str_a"], r["str_b"]) / max(min(r["str_a"], r["str_b"]), 1e-9) < hi
        ]
        dec = [r for r in sel if (r["units_a"] > 0) != (r["units_b"] > 0)]
        by_bin[f"{lo}-{hi}"] = {
            "wars": len(sel),
            "decided_share": len(dec) / len(sel) if sel else math.nan,
            "stronger_gains_share": float(
                np.mean([(r["units_a"] > 0) == (r["str_a"] >= r["str_b"]) for r in dec])
            )
            if dec
            else math.nan,
            "units_moved_median": med([r["units_a"] + r["units_b"] for r in sel]),
        }
    pop_gains = [(r["units_a"] > 0) == (r["pop_a"] >= r["pop_b"]) for r in decided]
    land = sum(r["gain_a_km2"] + r["gain_b_km2"] for r in rows)
    to_strong = sum(
        (r["gain_a_km2"] if r["str_a"] >= r["str_b"] else r["gain_b_km2"]) for r in rows
    )
    init_strong = [r["str_a"] >= r["str_b"] for r in rows if r["kind"] == "onset"]
    moved = [r for r in rows if r["units_a"] + r["units_b"] > 0]
    land_nofight = sum(r["gain_a_km2"] + r["gain_b_km2"] for r in moved if r["fights"] == 0)
    bal = [r["balance"] for r in rows if r["balance"] is not None]
    return {
        "wars_with_treaty": len(rows),
        "wars_moving_land_without_battle_or_occupation_share": float(
            np.mean([r["fights"] == 0 for r in moved])
        ),
        "land_moved_without_battle_or_occupation_share": land_nofight / land if land else math.nan,
        "onset_balance_at_clip_share": float(np.mean([(b <= 0.0101) or (b >= 0.9899) for b in bal]))
        if bal
        else math.nan,
        "onset_balance_outside_0.05_0.95_share": float(
            np.mean([(b < 0.05) or (b > 0.95) for b in bal])
        )
        if bal
        else math.nan,
        "decided_one_way_share": len(decided) / len(rows) if rows else math.nan,
        "no_transfer_share": float(np.mean([r["units_a"] + r["units_b"] == 0 for r in rows])),
        "stronger_gains_share_of_decided": float(np.mean(strong_gains)),
        "more_populous_gains_share_of_decided": float(np.mean(pop_gains)),
        "land_to_stronger_share": to_strong / land if land else math.nan,
        "onset_initiator_is_stronger_share": float(np.mean(init_strong))
        if init_strong
        else math.nan,
        "by_strength_ratio": by_bin,
        "strength_ratio_quantiles": q(
            [max(r["str_a"], r["str_b"]) / max(min(r["str_a"], r["str_b"]), 1e-9) for r in rows]
        ),
        "_rows": rows,
    }


def a_reach(ms: Sequence[Member], geo: Geo) -> dict[str, Any]:
    """Great-circle distance from the receiver's capital (at the treaty) to the units
    ceded to it; the extent (farthest owned unit from the capital) at 200."""
    d_all, d_big = [], defaultdict(list)
    radius = defaultdict(list)
    for m in ms:
        caps = capitals(m)
        ce = m.cessions
        for i in range(len(ce.get("t", []))):
            if ce["war"][i].startswith("civil"):
                continue
            to = ce["owner_after"][i]
            c = capital_at(caps, to, ce["t"][i])
            if c is None:
                continue
            d = gc_km(geo, c, ce["unit"][i])
            d_all.append(d)
            if to in BIG:
                d_big[short(to)].append(d)
        for p in (HAN, SATA, ROME, PARTHIA):
            c = capital_at(caps, p, T1)
            k = m.code(p)
            if c is None or k < 0:
                continue
            own = np.flatnonzero(m.owner[-1] == k)
            if len(own):
                radius[short(p)].append(max(gc_km(geo, c, geo.ids[j]) for j in own))
    return {
        "ceded_distance_km_quantiles": q(d_all),
        "ceded_over_1500km_share": float(np.mean(np.array(d_all) > 1500)) if d_all else math.nan,
        "per_receiver": {p: {"n": len(v), "q": q(v)} for p, v in d_big.items()},
        "extent_200_km": {p: q(v, (0.1, 0.5, 0.9)) for p, v in radius.items()},
    }


def a_frictions(ms: Sequence[Member], geo: Geo) -> dict[str, Any]:
    bins = [(1, 1), (2, 5), (6, 20), (21, 80), (81, 10_000)]

    def bin_of(n: int) -> str:
        for lo, hi in bins:
            if lo <= n <= hi:
                return f"{lo}-{hi}"
        return "0"

    crisis: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    kcoh = defaultdict(list)
    for m in ms:
        nunits = {}
        for y in range(YEARS):
            cnt = Counter(m.owner[y].tolist())
            nunits[y] = {m.codes[c]: n for c, n in cnt.items() if c >= 0}
        ce = m.cohesion
        for i in range(len(ce.get("t", []))):
            t = int(ce["t"][i])
            n = nunits[t - T0].get(ce["polity"][i], 0)
            b = bin_of(n)
            crisis[b][0] += 1
            crisis[b][1] += bool(ce["crisis_started"][i])
            kcoh[b].append(ce["cohesion"][i])
    # secessions per crisis, by size: share of the polity's units that leave
    sec_share = defaultdict(list)
    for m in ms:
        par_of = {}
        for e in m.events:
            if e["kind"] != "secession":
                continue
            s = e["summary"]
            n = int(s.split(" units of ", 1)[0])
            p = s.split(" units of ", 1)[1].split(" ", 1)[0]
            k = m.code(p)
            t = int(e["t"])
            owned = int((m.owner[t - T0 - 1] == k).sum()) if k >= 0 else 0
            if owned:
                sec_share[bin_of(owned)].append(n / owned)
            par_of[p] = owned
    # how scattered a revolt is: connected groups of the rebels' units the year it
    # forms (after the joins of that year), and their farthest two units
    comp, spread_km = defaultdict(list), defaultdict(list)
    for m in ms:
        for e in m.events:
            if e["kind"] != "secession" or " secede as " not in e["summary"]:
                continue
            s_ = e["summary"]
            p = s_.split(" units of ", 1)[1].split(" ", 1)[0]
            rb = s_.split(" secede as ", 1)[1].split(" ", 1)[0]
            k, kp = m.code(rb), m.code(p)
            t = int(e["t"])
            cols = np.flatnonzero(m.owner[t - T0] == k).tolist()
            if not cols or kp < 0:
                continue
            owned = int((m.owner[t - T0 - 1] == kp).sum())
            b = bin_of(owned)
            comp[b].append(components(geo, cols))
            xyz = geo.xyz[cols]
            spread_km[b].append(R_EARTH * float(np.arccos(np.clip(xyz @ xyz.T, -1, 1)).max()))
    # civil wars: outcome against the rebels' population share
    civ = []
    for m in ms:
        for w in wars_of(m):
            if w.kind != "civil":
                continue
            share = cause(w.onset, "population share") if w.onset else None
            if w.treaty is None:
                out = "stopped" if w.stopped else "open"
            elif cause(w.treaty, "rebels reunited") is not None:
                out = "reunited"
            else:
                out = "stands"
            civ.append((share, out, w.end - w.start))
    civ_bins = {}
    for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)):
        sel = [c for c in civ if c[0] is not None and lo <= c[0] < hi]
        civ_bins[f"{lo}-{hi}"] = {
            "n": len(sel),
            "reunited_share": float(np.mean([c[1] == "reunited" for c in sel]))
            if sel
            else math.nan,
            "length_median": med([c[2] for c in sel if c[1] != "open"]),
        }
    # weariness at the end of interstate wars: the larger and the smaller side
    xl, xs = [], []
    for m in ms:
        for w in wars_of(m):
            if w.kind == "civil" or w.treaty is None:
                continue
            ex = cause_prefix(w.treaty, "exhaustion ")
            a, b = w.sides
            ra, rb = m.prow(a, int(w.start) - 1), m.prow(b, int(w.start) - 1)
            if a not in ex or b not in ex or ra is None or rb is None:
                continue
            big, small = (a, b) if ra["military_strength"] >= rb["military_strength"] else (b, a)
            xl.append(ex[big])
            xs.append(ex[small])
    # simultaneous wars per polity-year (interstate and civil): the army split binds at k > 5
    kk: list[int] = []
    kk_big: dict[str, list[int]] = defaultdict(list)
    for m in ms:
        per: dict[tuple[str, int], int] = Counter()
        for w in wars_of(m):
            for y in range(int(w.start), int(min(w.end, T1 + 1))):
                for s in w.sides:
                    per[(s, y)] += 1
        for (s, _y), k in per.items():
            kk.append(k)
            if s in BIG:
                kk_big[short(s)].append(k)
    # the onset hazard against the balance |2π - 1| (π: a's contest chance)
    ons: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    for m in ms:
        on = m.onset
        for i in range(len(on.get("t", []))):
            if on["hazard"][i] <= 0:
                continue
            g = abs(2 * on["balance"][i] - 1)
            b = (
                "0-0.5"
                if g < 0.5
                else "0.5-0.9"
                if g < 0.9
                else "0.9-0.98"
                if g < 0.98
                else "0.98-1"
            )
            ons[b][0] += 1
            ons[b][1] += bool(on["started"][i])
    return {
        "crisis_start_rate_by_units": {k: {"polity_years": v[0], "rate": v[1] / v[0] if v[0] else math.nan, "cohesion_median": med(kcoh[k])} for k, v in sorted(crisis.items())},
        "seceding_share_of_units_by_size": {k: {"n": len(v), "q": q(v, (0.25, 0.5, 0.75))} for k, v in sorted(sec_share.items())},
        "revolt_groups_by_parent_size": {k: {"n": len(v), "groups_q": q(v, (0.25, 0.5, 0.75, 0.9)), "single_group_share": float(np.mean(np.array(v) == 1)), "span_km_q": q(spread_km[k], (0.25, 0.5, 0.75))} for k, v in sorted(comp.items())},
        "civil_wars": {"n": len(civ), "reunited_share": float(np.mean([c[1] == "reunited" for c in civ])), "stands_share": float(np.mean([c[1] == "stands" for c in civ])), "length_q": q([c[2] for c in civ if c[1] != "open"]), "by_rebel_population_share": civ_bins},
        "exhaustion_at_peace": {"stronger_side": q(xl), "weaker_side": q(xs), "n": len(xl)},
        "simultaneous_wars": {"share_k_over_5": float(np.mean(np.array(kk) > 5)), "share_k_ge_2": float(np.mean(np.array(kk) >= 2)), "max": int(max(kk)), "big": {p: {"q": q(v, (0.5, 0.9)), "max": max(v), "share_k_ge_2": float(np.mean(np.array(v) >= 2))} for p, v in kk_big.items()}},
        "onset_rate_by_imbalance": {k: {"pair_years": v[0], "rate": v[1] / v[0]} for k, v in sorted(ons.items())},
    }  # fmt: skip


def kind_of(pa: str, qb: str) -> str:
    """The kind of an owner change ``pa`` -> ``qb``."""
    if rebel(qb) and parent(qb) == pa:
        return "secession"
    if rebel(pa) and parent(pa) == qb:
        return "reunion"
    return "rebel-rebel/other" if rebel(pa) or rebel(qb) else "interstate"


def a_flicker(ms: Sequence[Member]) -> dict[str, Any]:
    """Owner changes undone within 5 years (A -> B -> A), by the first change's kind."""
    kinds_all: Counter[str] = Counter()
    kinds_back: Counter[str] = Counter()
    gaps: list[int] = []
    rome_back = rome_all = 0
    pair_same = 0
    for m in ms:
        o = m.owner
        for j in range(o.shape[1]):
            col = o[:, j]
            idx = (np.flatnonzero(col[1:] != col[:-1]) + 1).tolist()
            for a in idx:
                pa, qb = m.codes[col[a - 1]], m.codes[col[a]]
                kind = kind_of(pa, qb)
                kinds_all[kind] += 1
                if ROME in (pa, qb):
                    rome_all += 1
            for a, b in itertools.pairwise(idx):
                if b - a <= 5 and col[b] == col[a - 1]:
                    pa, qb = m.codes[col[a - 1]], m.codes[col[a]]
                    kind = kind_of(pa, qb)
                    kinds_back[kind] += 1
                    gaps.append(b - a)
                    if ROME in (pa, qb):
                        rome_back += 1
                    if kind == "interstate":
                        pair_same += 1
    nb, na = sum(kinds_back.values()), sum(kinds_all.values())
    return {
        "changes": na,
        "reverted_within_5y": nb,
        "reverted_share": nb / na,
        "changes_by_kind": {k: v / na for k, v in kinds_all.items()},
        "reverted_by_first_kind": {k: v / nb for k, v in kinds_back.items()},
        "revert_rate_by_kind": {k: kinds_back[k] / kinds_all[k] for k in kinds_all},
        "gap_years": dict(sorted(Counter(gaps).items())),
        "rome": {"changes": rome_all, "reverted": rome_back},
    }


def a_rome(ms: Sequence[Member]) -> dict[str, Any]:
    """Rome's crises and undone owner changes before and from the Antonine plague (165,
    a loss of people that raises the stress like any other loss)."""
    out: dict[str, Any] = {}
    for lo, hi in ((1, 165), (165, 201)):
        yrs = starts = 0
        kk, ss = [], []
        for m in ms:
            ce = m.cohesion
            for i in range(len(ce.get("t", []))):
                if ce["polity"][i] == ROME and lo <= ce["t"][i] < hi:
                    yrs += 1
                    starts += bool(ce["crisis_started"][i])
                    kk.append(ce["cohesion"][i])
                    ss.append(ce["loss"][i])
        back = 0
        for m in ms:
            o = m.owner
            for j in range(o.shape[1]):
                col = o[:, j]
                idx = (np.flatnonzero(col[1:] != col[:-1]) + 1).tolist()
                for a, b in itertools.pairwise(idx):
                    if (
                        b - a <= 5
                        and col[b] == col[a - 1]
                        and m.codes[col[a - 1]] == ROME
                        and lo <= a + T0 < hi
                    ):
                        back += 1
        out[f"{lo}-{hi - 1}"] = {
            "polity_years": yrs,
            "crisis_rate": starts / yrs if yrs else math.nan,
            "cohesion_q": q(kk, (0.1, 0.5, 0.9)),
            "loss_q": q(ss, (0.5, 0.9, 0.99)),
            "rome_units_undone_per_member_year": back / (len(ms) * (hi - lo)),
        }
    return out


def a_births(ms: Sequence[Member], geo: Geo) -> dict[str, Any]:
    founded: list[int] = []
    alive200: list[int] = []
    lives: list[int] = []
    fates: Counter[str] = Counter()
    none_to_owned = owned_to_none = 0
    none_land = []
    for m in ms:
        nk = m.code(NONE)
        o = m.owner
        b = o[BRANCH - T0]
        none_land.append((float(geo.land[b == nk].sum()), float(geo.land[o[-1] == nk].sum())))
        for y in range(BRANCH - T0 + 1, YEARS):
            none_to_owned += int(((o[y - 1] == nk) & (o[y] != nk)).sum())
            owned_to_none += int(((o[y - 1] != nk) & (o[y] == nk)).sum())
        rb = [k for k, p in enumerate(m.codes) if rebel(p)]
        founded.append(len(rb))
        alive200.append(sum(1 for k in rb if (o[-1] == k).any()))
        for k in rb:
            yrs = np.flatnonzero((o == k).any(axis=1))
            if not len(yrs):
                continue
            if (o[-1] == k).any():
                continue
            lives.append(int(yrs[-1] - yrs[0] + 1))
            last = yrs[-1]
            nxt = o[last + 1][o[last] == k]
            to = Counter(m.codes[x] for x in nxt.tolist()).most_common(1)[0][0]
            fates["to parent" if to == parent(m.codes[k]) else "to another polity"] += 1
    return {
        "rebel_polities_founded_per_member": q(founded, (0.1, 0.5, 0.9)),
        "rebels_alive_at_200_per_member": q(alive200, (0.1, 0.5, 0.9)),
        "rebel_lifetime_ended_q": q(lives),
        "rebel_fates": dict(fates),
        "unowned_to_owned_changes": none_to_owned,
        "owned_to_unowned_changes": owned_to_none,
        "unowned_land_km2_branch_200": none_land[0],
    }


def a_traces(ms: Sequence[Member], geo: Geo) -> dict[str, Any]:
    per = []
    for m in ms:
        kx, kp = m.code(XIONGNU), m.code(PARTHIA)
        x1, p1 = m.owner[BRANCH - T0] == kx, m.owner[BRANCH - T0] == kp

        def share(mask: np.ndarray, to: str, m: Member = m) -> float:
            return float(geo.land[mask & (m.owner[-1] == m.code(to))].sum() / geo.land[mask].sum())

        xe = np.flatnonzero((m.owner == kx).any(axis=1))
        pe = np.flatnonzero((m.owner == kp).any(axis=1))
        ws = wars_of(m)
        hx = [w for w in ws if set(w.sides) == {HAN, XIONGNU}]
        sw = [w for w in ws if SATA in w.sides and w.kind != "civil"]
        per.append({
            "seed": m.seed,
            "xiongnu_last_year": int(xe[-1]) + T0 if len(xe) else None,
            "xiongnu_land_to_han": share(x1, HAN),
            "parthia_last_year": int(pe[-1]) + T0 if len(pe) else None,
            "parthia_land_to_satavahana": share(p1, SATA),
            "han_xiongnu_wars": len(hx),
            "han_xiongnu_wars_by_xiongnu_initiated": sum(1 for w in hx if w.sides[0] == XIONGNU and w.kind == "onset"),
            "satavahana_wars": len(sw),
            "satavahana_opponents": dict(Counter(short(next(s for s in w.sides if s != SATA)) for w in sw)),
            "satavahana_area_1_100_200": [m.area(SATA, geo, 1), m.area(SATA, geo, 100), m.area(SATA, geo, 200)],
        })  # fmt: skip
    return {"per_member": per}


def detail(m: Member, geo: Geo, focus: str, others: set[str] | None = None) -> list[dict[str, Any]]:
    """Every interstate war of ``focus`` in member ``m`` (with ``others`` only, if given):
    start, end, initiator, the two sides' strength and population the year before, the
    units ceded each way, battles and occupations, the end."""
    ces: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    ce = m.cessions
    for i in range(len(ce.get("t", []))):
        ces[ce["war"][i]].append((ce["unit"][i], ce["owner_before"][i], ce["owner_after"][i]))
    occ: Counter[tuple[str, str]] = Counter()
    bat = defaultdict(list)
    for e in m.events:
        if e["kind"] == "occupation":
            war = e["summary"].split(" (", 1)[1].split(", army", 1)[0]
            occ[(war, e["summary"].split(" ", 1)[0])] += 1
        if e["kind"] == "battle":
            war = e["summary"].split(" (", 1)[1].split(", π", 1)[0]
            s = cause_prefix(e, "army strength ")
            bat[war].append(
                (e["summary"].split(" defeats ", 1)[0], {short(k): round(v) for k, v in s.items()})
            )
    out = []
    for w in wars_of(m):
        if focus not in w.sides or w.kind == "civil":
            continue
        other = next(s for s in w.sides if s != focus)
        if others is not None and other not in others:
            continue
        ra, rb = m.prow(focus, int(w.start) - 1), m.prow(other, int(w.start) - 1)
        g = [u for u, ob, oa in ces[w.name] if oa == focus]
        lst = [u for u, ob, oa in ces[w.name] if ob == focus]
        out.append({
            "war": w.name, "start": w.start, "end": w.end, "kind": w.kind, "initiator": short(w.sides[0]),
            "other": short(other),
            "focus_strength_k": round(ra["military_strength"] / 1e3, 1) if ra else None,
            "other_strength_k": round(rb["military_strength"] / 1e3, 2) if rb else None,
            "focus_pop_M": round(ra["population"] / 1e6, 2) if ra else None,
            "other_pop_M": round(rb["population"] / 1e6, 2) if rb else None,
            "focus_occupations": occ[(w.name, focus)], "other_occupations": occ[(w.name, other)],
            "battles": bat[w.name][:3],
            "units_gained": len(g), "km2_gained": round(sum(geo.land[geo.col[u]] for u in g)),
            "units_lost": len(lst),
            "end_how": (w.treaty["summary"].split("(", 1)[1].rstrip(")") if w.treaty else "stopped" if w.stopped else "open"),
            "focus_area_after_Mkm2": round(m.area(focus, geo, int(min(w.end, T1))) / 1e6, 2),
        })  # fmt: skip
    return out


def a_fronts(run: Path, geo: Geo) -> dict[str, Any]:
    ms = members(run, geo, ("diag_fronts", "diag_shares"))
    if not ms:
        return {}
    nearest: list[float] = []
    capital: list[float] = []
    cn: list[float] = []
    cc: list[float] = []
    lr_front: list[float] = []
    lr_str: list[float] = []
    big: defaultdict[str, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    shares_k: list[int] = []
    for m in ms:
        fr = m.extra["diag_fronts"]
        for i in range(len(fr.get("t", []))):
            if fr["civil"][i]:
                continue
            nearest.append(fr["supply_nearest"][i])
            capital.append(fr["supply_capital"][i])
            cn.append(fr["cost_nearest_km"][i])
            cc.append(fr["cost_capital_km"][i])
            s, se = (
                fr["strength"][i] * fr["fitness"][i],
                fr["strength_enemy"][i] * fr["fitness_enemy"][i],
            )
            if s > 0 and se > 0 and fr["pot"][i] > 0 and fr["pot_enemy"][i] > 0:
                lr_front.append(math.log10(fr["pot"][i] / fr["pot_enemy"][i]))
                lr_str.append(math.log10(s / se))
            p = fr["side"][i]
            if p in BIG:
                big[short(p)]["nearest"].append(fr["supply_nearest"][i])
                big[short(p)]["capital"].append(fr["supply_capital"][i])
                big[short(p)]["cost_capital_km"].append(fr["cost_capital_km"][i])
        sh = m.extra["diag_shares"]
        for i in range(len(sh.get("t", []))):
            shares_k.append(sh["wars"][i])
    lf, ls = np.array(lr_front), np.array(lr_str)
    return {
        "members": len(ms),
        "front_rows": len(nearest),
        "supply_nearest_q": q(nearest),
        "supply_capital_q": q(capital),
        "route_cost_nearest_km_q": q(cn),
        "route_cost_capital_km_q": q(cc),
        "log10_front_ratio_vs_strength_ratio": {"corr": float(np.corrcoef(lf, ls)[0, 1]), "slope": float(np.polyfit(ls, lf, 1)[0]), "front_q": q(lf.tolist()), "strength_q": q(ls.tolist())},
        "big": {p: {k: q(v, (0.25, 0.5, 0.75)) for k, v in d.items()} for p, d in big.items()},
        "share_k_over_5": float(np.mean(np.array(shares_k) > 5)),
    }  # fmt: skip


def headline(ms: Sequence[Member], geo: Geo) -> dict[str, Any]:
    out: dict[str, list[float]] = defaultdict(list)
    for m in ms:
        kx, kp, kh, ks = (m.code(p) for p in (XIONGNU, PARTHIA, HAN, SATA))
        b, e = m.owner[BRANCH - T0], m.owner[-1]
        x1, p1 = b == kx, b == kp
        out["xiongnu_alive_200"].append(float((e == kx).any()))
        out["xiongnu_land_to_han"].append(
            float(geo.land[x1 & (e == kh)].sum() / geo.land[x1].sum())
        )
        out["parthia_alive_200"].append(float((e == kp).any()))
        out["parthia_land_to_satavahana"].append(
            float(geo.land[p1 & (e == ks)].sum() / geo.land[p1].sum())
        )
        for p in (HAN, SATA, ROME):
            out[f"{short(p)}_Mkm2_200"].append(m.area(p, geo, 200) / 1e6)
        held = [c for c in np.unique(e).tolist() if m.codes[c] != NONE]
        out["polities_200"].append(len(held))
        out["largest_Mkm2_200"].append(max(float(geo.land[e == c].sum()) for c in held) / 1e6)
        own1 = b != m.code(NONE)
        out["turnover_1_101"].append(
            float(
                geo.land[
                    own1 & (m.owner[101 - T0] != b) & (m.owner[101 - T0] != m.code(NONE))
                ].sum()
                / geo.land[own1].sum()
            )
        )
        own100 = m.owner[100 - T0] != m.code(NONE)
        out["turnover_100_200"].append(
            float(
                geo.land[own100 & (e != m.owner[100 - T0]) & (e != m.code(NONE))].sum()
                / geo.land[own100].sum()
            )
        )
        ws = wars_of(m)
        out["interstate_wars"].append(sum(w.kind != "civil" for w in ws))
        out["civil_wars"].append(sum(w.kind == "civil" for w in ws))
        f = a_flicker([m])
        out["flicker_share"].append(f["reverted_share"])
    return {
        k: {"median": med(v), "min_max": [round(min(v), 3), round(max(v), 3)]}
        for k, v in out.items()
    } | {"members": len(ms)}


# ----------------------------------------------------------------------------- figures


def fig_cap(cap: dict[str, Any], wo: dict[str, Any], figs: Path) -> str:
    rows = cap["_rows"]
    pop = np.array([r[3] for r in rows])
    grain = np.array([r[4] for r in rows])
    cp = np.array([r[5] for r in rows])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    ax = axs[0]
    capped = grain > cp
    ax.scatter(
        pop[capped],
        grain[capped],
        s=2,
        color="#c0392b",
        alpha=0.25,
        label=f"cap binds ({capped.mean():.0%})",
    )
    ax.scatter(pop[~capped], grain[~capped], s=2, color="#2980b9", alpha=0.25, label="grain binds")
    xs = np.logspace(3, 8.2, 20)
    ax.plot(xs, 0.01 * xs, color="black", lw=1, label="cap: 1 % of population")
    for p, c in (
        (HAN, "#7f0000"),
        (XIONGNU, "#006d2c"),
        (SATA, "#ff7f00"),
        (PARTHIA, "#6a3d9a"),
        (ROME, "#525252"),
    ):
        sel = [k for k, r in enumerate(rows) if r[2] == p]
        ax.scatter(pop[sel], np.minimum(grain[sel], cp[sel]), s=6, color=c, label=short(p))
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="population",
        ylabel="soldiers (grain / 1500 kg; coloured: as fielded)",
        ylim=(10, 3e6),
        xlim=(1e3, 2e8),
    )
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title(
        "soldiers' two limits, every polity-year 1-200 (g6-r3, 16 members)", fontsize=9, loc="left"
    )
    ax = axs[1]
    r = wo["_rows"]
    lr = np.array([math.log10(max(x["str_a"], 1e-3) / max(x["str_b"], 1e-3)) for x in r])
    gain = np.array([(x["units_a"] - x["units_b"]) for x in r])
    ax.scatter(lr, gain, s=6, alpha=0.4, color="#2c3e50")
    ax.axhline(0, color="grey", lw=0.6)
    ax.axvline(0, color="grey", lw=0.6)
    ax.set(
        xlabel="log10 strength ratio (initiator / target), year before the war",
        ylabel="units ceded to the initiator - to the target",
    )
    ax.set_title(
        "interstate wars with a treaty: the stronger side takes the land", fontsize=9, loc="left"
    )
    path = figs / "g6_diag_strength.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path)


def fig_ablations(abl: dict[str, Any], figs: Path) -> str:
    keys = [
        "xiongnu_land_to_han",
        "parthia_land_to_satavahana",
        "satavahana_dynasty_Mkm2_200",
        "han_dynasty_Mkm2_200",
        "polities_200",
        "flicker_share",
        "turnover_1_101",
    ]
    runs = list(abl)
    fig, axs = plt.subplots(1, len(keys), figsize=(17, 3.6), layout="constrained")
    for ax, k in zip(axs, keys, strict=True):
        meds = [abl[r]["headline"][k]["median"] for r in runs]
        lo = [abl[r]["headline"][k]["min_max"][0] for r in runs]
        hi = [abl[r]["headline"][k]["min_max"][1] for r in runs]
        x = np.arange(len(runs))
        ax.bar(x, meds, color="#9ecae1")
        ax.errorbar(
            x,
            meds,
            yerr=[np.array(meds) - lo, np.array(hi) - meds],
            fmt="none",
            color="black",
            lw=0.8,
        )
        ax.set_xticks(x, runs, rotation=60, fontsize=7)
        ax.set_title(k, fontsize=8)
    fig.suptitle("G6 diagnosis: ablations (seeds 0-7; bars: median, lines: min-max)", fontsize=9)
    path = figs / "g6_diag_ablations.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path)


def herder_polities(ms: Sequence[Member], share: float = 0.5) -> list[str]:
    """The polities of the branch whose soldiers at the branch year are at least ``share``
    herders' soldiers (G6 fix 2: the ``herder_soldiers`` column; none without it), in
    any member (the branch's map and economy are the same in all)."""
    out: set[str] = set()
    for m in ms:
        pol = m.polity
        if "herder_soldiers" not in pol:
            return []
        for i in range(len(pol["t"])):
            if (
                int(pol["t"][i]) == BRANCH
                and pol["soldiers"][i] > 0
                and pol["herder_soldiers"][i] >= share * pol["soldiers"][i]
            ):
                out.add(pol["polity"][i])
    return sorted(out)


def a_herders(ms: Sequence[Member], geo: Geo, herders: Sequence[str]) -> dict[str, Any]:
    """G6 fix 2 (``docs/g6-expansion-diagnosis.md`` §15): the Xiongnu's soldiers per head
    and the Han:Xiongnu ratio (at the branch and at the onsets of their wars), the
    Xiongnu's last year with land, and the fate of the herder polities (``herders``: alive
    at 200, land at 1 and 200, soldiers at the branch)."""
    x_ratio, hx_branch, hx_onset, last = [], [], [], []
    fate: dict[str, dict[str, list[float]]] = {
        p: defaultdict(list) for p in (*herders, HAN, PARTHIA, SATA, ROME)
    }
    for m in ms:
        rx, rh = m.prow(XIONGNU, BRANCH), m.prow(HAN, BRANCH)
        if rx and rx["population"] > 0:
            x_ratio.append(rx["soldiers"] / rx["population"])
        if rx and rh and rx["soldiers"] > 0:
            hx_branch.append(rh["soldiers"] / rx["soldiers"])
        for w in wars_of(m):
            if set(w.sides) == {HAN, XIONGNU}:
                a, b = m.prow(HAN, int(w.start)), m.prow(XIONGNU, int(w.start))
                if a and b and b["soldiers"] > 0:
                    hx_onset.append(a["soldiers"] / b["soldiers"])
        kx = m.code(XIONGNU)
        xe = np.flatnonzero((m.owner == kx).any(axis=1)) if kx >= 0 else np.zeros(0, np.intp)
        last.append(float(xe[-1] + T0) if len(xe) else float(BRANCH))
        for p, d in fate.items():
            c = m.code(p)
            d["alive_200"].append(float(c >= 0 and bool((m.owner[-1] == c).any())))
            d["Mkm2_1"].append(m.area(p, geo, BRANCH) / 1e6)
            d["Mkm2_200"].append(m.area(p, geo, 200) / 1e6)
            r = m.prow(p, BRANCH)
            d["soldiers_1"].append(r["soldiers"] if r else math.nan)
            d["herder_soldiers_1"].append(r.get("herder_soldiers", 0.0) if r else math.nan)
            h = [m.prow(p, t) for t in (BRANCH, 100, 200)]
            d["soldiers_100"].append(h[1]["soldiers"] if h[1] and m.area(p, geo, 100) > 0 else 0.0)
    return {
        "xiongnu_soldiers_per_person_1": q(x_ratio),
        "han_to_xiongnu_soldiers_1": q(hx_branch),
        "han_to_xiongnu_soldiers_at_onsets": q(hx_onset),
        "han_xiongnu_wars": len(hx_onset),
        "xiongnu_last_year_with_land": q(last),
        "herder_polities": list(herders),
        "fate": {
            short(p): {
                "alive_200_members": int(sum(d["alive_200"])),
                **{k: q(v, (0.1, 0.5, 0.9)) for k, v in d.items() if k != "alive_200"},
            }
            for p, d in fate.items()
        },
    }


def member_seconds(run: Path) -> list[float]:
    """The members' wall times of the ensemble (``summary.json``; none if absent)."""
    f = run / "summary.json"
    if not f.exists():
        return []
    secs = json.loads(f.read_text()).get("ensemble", {}).get("member_seconds", {})
    return [float(v) for v in secs.values()]


def logit(x: float) -> float:
    x = min(max(x, 1e-9), 1 - 1e-9)
    return math.log(x / (1 - x))


def compare_runs(
    runs: Sequence[Path], geo: Geo, out_dir: Path, figs: Path, fig: str = "g6_dist_compare"
) -> dict[str, Any]:
    """The distance fixes (``docs/g6-expansion-diagnosis.md`` §12) and herder mobilisation
    (§15): each run's headline, war outcomes (land moved without fighting, land to the
    stronger), the distance of the ceded units from the receiver's capital, the herders
    (:func:`a_herders`, the herder polities taken from the first run with the
    ``herder_soldiers`` column) and the members' wall times; ``compare.json`` in
    ``out_dir`` and the figure ``<fig>.png`` (as ``g6_diag_ablations.png``)."""
    res: dict[str, Any] = {}
    loaded = [(run, members(run, geo)) for run in runs]
    herders: list[str] = []
    for _, ms in loaded:
        herders = herders or herder_polities(ms)
    for run, ms in loaded:
        if not ms:
            continue
        wo = a_war_outcomes(ms, geo)
        reach = a_reach(ms, geo)
        # the beliefs' prior: in a war's first recorded year without a signal both
        # expectations are the priors, biased +-b with independent noise: the mean of
        # their log-odds estimates the balance pi_0 (a proxy; wars with a battle or
        # siege in their first year are left out)
        priors = []
        pairs = []  # (prior proxy, whole balance at the onset), both of side a
        for m in ms:
            whole: dict[str, float] = {}
            for e in m.events:
                if e["kind"] == "war" and "(onset" in e["summary"]:
                    name, rest = e["summary"].split(": ", 1)
                    a = rest.split(" against ", 1)[0]
                    for c in e["causes"]:
                        if c["name"] == "balance" and c["value"] is not None:
                            who = str(c.get("detail", "")).split("'s contest", 1)[0]
                            whole[name] = c["value"] if who == a else 1.0 - c["value"]
            wb = table(run / "members" / "members" / f"seed-{m.seed}", "war_beliefs")
            seen: set[str] = set()
            for i in range(len(wb.get("t", []))):
                w = wb["war"][i]
                if w in seen or w.startswith("civil"):
                    continue
                seen.add(w)
                if wb["won_a"][i] + wb["won_b"][i] > 0:
                    continue
                ea = min(max(wb["expect_a"][i], 1e-9), 1 - 1e-9)
                eb = min(max(wb["expect_b"][i], 1e-9), 1 - 1e-9)
                lo = 0.5 * (math.log(ea / (1 - ea)) + math.log(eb / (1 - eb)))
                priors.append(1.0 / (1.0 + math.exp(-lo)))
                if w in whole:
                    pairs.append((priors[-1], whole[w]))
        stronger = [max(x, 1 - x) for x in priors]
        res[run.name] = {
            "headline": headline(ms, geo),
            "war_outcomes": {
                k: v for k, v in wo.items() if not k.startswith("_") and k != "by_strength_ratio"
            },
            "reach": reach,
            "prior_proxy": {
                "wars": len(priors),
                "stronger_side_quantiles": q(stronger),
                "over_0.95_share": float(np.mean(np.array(stronger) > 0.95))
                if priors
                else math.nan,
                "onset_wars_with_whole_balance": len(pairs),
                "abs_logodds_prior_minus_whole_quantiles": q(
                    [abs(logit(x) - logit(y)) for x, y in pairs]
                ),
                "logodds_corr_prior_whole": float(
                    np.corrcoef([logit(x) for x, _ in pairs], [logit(y) for _, y in pairs])[0, 1]
                )
                if len(pairs) > 2
                else math.nan,
                "whole_over_0.95_share": float(np.mean([max(y, 1 - y) > 0.95 for _, y in pairs]))
                if pairs
                else math.nan,
            },
            "traces": a_traces(ms, geo),
            "herders": a_herders(ms, geo, herders),
            "member_seconds": q(member_seconds(run)),
        }
        h = res[run.name]["headline"]
        h["nofight_share_of_land_moving_wars"] = {
            "median": wo["wars_moving_land_without_battle_or_occupation_share"],
            "min_max": [math.nan, math.nan],
        }
        h["ceded_distance_km_median"] = {
            "median": reach["ceded_distance_km_quantiles"][2],
            "min_max": [
                reach["ceded_distance_km_quantiles"][0],
                reach["ceded_distance_km_quantiles"][4],
            ],
        }
        print(f"compare {run.name}: {len(ms)} members", flush=True)
    keys = [
        "xiongnu_land_to_han",
        "parthia_land_to_satavahana",
        "satavahana_dynasty_Mkm2_200",
        "han_dynasty_Mkm2_200",
        "polities_200",
        "flicker_share",
        "turnover_1_101",
        "nofight_share_of_land_moving_wars",
        "ceded_distance_km_median",
    ]
    names = list(res)
    fg, axs = plt.subplots(1, len(keys), figsize=(20, 3.8), layout="constrained")
    for ax, k in zip(axs, keys, strict=True):
        meds = np.array([res[r]["headline"][k]["median"] for r in names])
        bot = np.array([res[r]["headline"][k]["min_max"][0] for r in names])
        top = np.array([res[r]["headline"][k]["min_max"][1] for r in names])
        x = np.arange(len(names))
        ax.bar(x, meds, color="#9ecae1")
        ok = np.isfinite(bot) & np.isfinite(top)
        if ok.any():
            ax.errorbar(x[ok], meds[ok], yerr=[meds[ok] - bot[ok], top[ok] - meds[ok]],
                        fmt="none", color="black", lw=0.8)  # fmt: skip
        ax.set_xticks(x, names, rotation=60, fontsize=7)
        ax.set_title(k, fontsize=8)
    fg.suptitle(
        f"{fig} (16 members; bars: median, lines: min-max; the ceded distance: "
        "p10-p90 of all cessions; no-fight share: pooled)",
        fontsize=9,
    )
    path = figs / f"{fig}.png"
    fg.savefig(path, dpi=140)
    plt.close(fg)
    out = {"runs": [str(r) for r in runs], "results": res, "figure": str(path)}
    (out_dir / "compare.json").write_text(json.dumps(strip(out), indent=1, default=str))
    print(f"wrote {out_dir / 'compare.json'} and {path}", flush=True)
    return out


# ----------------------------------------------------------------------------- main


def strip(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if not str(k).startswith("_")}
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    paths = DataPaths.default()
    ap.add_argument("--run", type=Path, default=paths.cache_dir("runs", "g6-r3"))
    ap.add_argument("--compare", type=Path, nargs="+", default=None,
                    help="only compare these runs (the distance fixes, §12): "
                    "e.g. runs/g6-r4 runs/g6-dist-a runs/g6-dist-b runs/g6-dist-ab")  # fmt: skip
    ap.add_argument("--compare-out", default="g6-dist-analysis",
                    help="the directory under runs/ of compare.json (keeps an earlier one's)")  # fmt: skip
    ap.add_argument("--compare-fig", default="g6_dist_compare",
                    help="the comparison figure's name (keeps an earlier one's)")  # fmt: skip
    args = ap.parse_args()
    out_dir = paths.cache_dir("runs", "g6-diag-analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = paths.cache_dir("figures")
    geo = load_geo(out_dir / "geo.npz")
    if args.compare:
        dist_dir = paths.cache_dir("runs", args.compare_out)
        dist_dir.mkdir(parents=True, exist_ok=True)
        compare_runs(args.compare, geo, dist_dir, figs, args.compare_fig)
        return 0
    ms = members(args.run, geo)
    print(f"{len(ms)} members of {args.run.name}", flush=True)
    res: dict[str, Any] = {"run": str(args.run), "members": len(ms)}
    res["cap"] = a_cap(ms)
    res["battles"] = a_battles(ms)
    res["occupations"] = a_occupations(ms)
    res["war_outcomes"] = a_war_outcomes(ms, geo)
    res["reach"] = a_reach(ms, geo)
    res["frictions"] = a_frictions(ms, geo)
    res["flicker"] = a_flicker(ms)
    res["births"] = a_births(ms, geo)
    res["rome"] = a_rome(ms)
    res["traces"] = a_traces(ms, geo)
    rep = {m.seed: m for m in ms}
    res["trace_detail"] = {
        f"seed {s}": {
            "han_vs_xiongnu": detail(rep[s], geo, HAN, {XIONGNU}),
            "satavahana": detail(rep[s], geo, SATA),
        }
        for s in (7, 0)
        if s in rep
    }
    res["figures"] = [fig_cap(res["cap"], res["war_outcomes"], figs)]
    base = {m.seed: m for m in ms}
    abl: dict[str, Any] = {}
    for name in ("trace", "nocap", "capital", "split"):
        run = paths.cache_dir("runs", f"g6-diag-{name}")
        if not (run / "members").exists():
            continue
        am = members(run, geo)
        if not am:
            continue
        seeds = [m.seed for m in am]
        if name == "trace":
            same = [bool(np.array_equal(m.owner, base[m.seed].owner)) for m in am if m.seed in base]
            abl["g6-r3 (same seeds)"] = {
                "headline": headline([base[s] for s in seeds if s in base], geo)
            }
            res["trace_identical_to_g6_r3"] = {
                "members": len(same),
                "identical_owner_matrices": sum(same),
            }
            res["fronts"] = a_fronts(run, geo)
        abl[f"g6-diag-{name}"] = {"headline": headline(am, geo)}
        if name != "trace":
            abl[f"g6-diag-{name}"]["cap"] = {
                k: v for k, v in a_cap(am).items() if k in ("cap_binds_share", "per_polity")
            }
            abl[f"g6-diag-{name}"]["war_outcomes"] = {
                k: v
                for k, v in a_war_outcomes(am, geo).items()
                if not k.startswith("_") and k != "by_strength_ratio"
            }
            abl[f"g6-diag-{name}"]["traces"] = a_traces(am, geo)
        print(f"ablation {name}: {len(am)} members", flush=True)
    res["ablations"] = abl
    if len(abl) > 1:
        res["figures"].append(fig_ablations(abl, figs))
    (out_dir / "diag.json").write_text(json.dumps(strip(res), indent=1, default=str))
    print(f"wrote {out_dir / 'diag.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
