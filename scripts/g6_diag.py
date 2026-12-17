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

import criteria as cr  # noqa: E402
from criteria import G6_HOLD_YEARS, SETTLED_HERDERS  # noqa: E402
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
    controller: np.ndarray | None = None  # (years, units) codes (of ``codes``), if loaded
    path: Path | None = None
    """The member's directory."""
    herding_land: np.ndarray | None = None
    """G-6: per unit, the land (km²) of its herding nodes at the branch, from the member's
    own ``herding_nodes`` table (:func:`herding_land`); ``None``: not recorded or not read."""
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


def load_member(d: Path, geo: Geo, extra: Sequence[str] = (), controller: bool = False) -> Member:
    b = pq.read_table(
        d / "borders.parquet",
        columns=["t", "unit", "owner", *(["controller"] if controller else [])],
    )
    t = np.asarray(b["t"].to_numpy(), dtype=np.int64) - T0
    units = b["unit"].to_pylist()
    enc = b["owner"].dictionary_encode().combine_chunks()
    codes = [str(x) for x in enc.dictionary.to_pylist()]
    idx = enc.indices.to_numpy()
    cols = [geo.col[u] for u in units]
    owner = np.full((YEARS, len(geo.ids)), -1, dtype=np.int32)
    owner[t, cols] = idx
    ctrl = None
    if controller:
        ce = b["controller"].dictionary_encode().combine_chunks()
        pos = {p: k for k, p in enumerate(codes)}
        for p in ce.dictionary.to_pylist():
            if str(p) not in pos:
                pos[str(p)] = len(codes)
                codes.append(str(p))
        remap = np.array([pos[str(p)] for p in ce.dictionary.to_pylist()], dtype=np.int32)
        ctrl = np.full_like(owner, -1)
        ctrl[t, cols] = remap[ce.indices.to_numpy()]
    evs = json.loads((d / "events.json").read_text())
    # the border model's events, and every war_stopped: runs before docs/p6-borders.md
    # §13.26 1 (g6-r4, g6-dist-*) have it from the war system only (review 2026-12-18, 3)
    evs = [e for e in evs if e["system"] == "borders" or e["kind"] == "war_stopped"]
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
        controller=ctrl,
        path=d,
    )
    for name in extra:
        m.extra[name] = table(d, name)
    return m


def members(
    run: Path, geo: Geo, extra: Sequence[str] = (), controller: bool = False
) -> list[Member]:
    ds = sorted(
        (d for d in (run / "members" / "members").glob("seed-*") if d.name.split("-")[1].isdigit()),
        key=lambda p: int(p.name.split("-")[1]),
    )
    return [load_member(d, geo, extra, controller) for d in ds if (d / "run.json").exists()]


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
        elif e["kind"] == "war_stopped":  # the first, of either system
            name = e["summary"].split(" stops: ", 1)[0]
            if name not in stops or e["t"] < stops[name]["t"]:
                stops[name] = e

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
    """Which limit of the settled soldiers binds; the army without the 1 % cap. With
    herder mobilisation (G6 fix 2, the ``herders`` columns) the cap is the settled one,
    ``mobilization · (population - herders)``, against the grain soldiers (``tax / cost``);
    the herders' soldiers come on top (review 2026-12-18, 4). ``cap_binds_share_old_rule``:
    whether the cap of the rule before fix 2 (``mobilization · population``) would bind."""
    rows = []
    for m in ms:
        pt = m.polity
        h_col = pt.get("herders")
        hs_col = pt.get("herder_soldiers")
        for i in range(len(pt["t"])):
            if pt["t"][i] < BRANCH or pt["population"][i] <= 0:
                continue
            pop, tax, sol = pt["population"][i], pt["tax"][i], pt["soldiers"][i]
            h = min(float(h_col[i]), pop) if h_col is not None else 0.0
            hs = float(hs_col[i]) if hs_col is not None else 0.0
            rows.append(
                (
                    m.seed,
                    int(pt["t"][i]),
                    pt["polity"][i],
                    pop,
                    max(tax, 0.0) / SOLDIER_COST,
                    MOBILIZATION * (pop - h),
                    sol,
                    hs,
                    MOBILIZATION * pop,
                )
            )
    pop = np.array([r[3] for r in rows])
    grain = np.array([r[4] for r in rows])
    cap = np.array([r[5] for r in rows])
    capped = grain > cap * (1 + 1e-9)
    old_cap = np.array([r[8] for r in rows])
    out: dict[str, Any] = {
        "polity_years": len(rows),
        "cap_binds_share": float(capped.mean()),
        "cap_binds_share_old_rule": float((grain > old_cap * (1 + 1e-9)).mean()),
        "herder_soldiers_share": float(
            sum(r[7] for r in rows) / max(sum(r[6] for r in rows), 1e-9)
        ),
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
    and the Han:Xiongnu ratio (at the branch and the year before the onsets of their wars), the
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
            if set(w.sides) == {HAN, XIONGNU}:  # the year before the onset (a_war_outcomes)
                a, b = m.prow(HAN, int(w.start) - 1), m.prow(XIONGNU, int(w.start) - 1)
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
    (:func:`a_herders`, the herder polities of any run with the ``herder_soldiers``
    column) and the members' wall times; ``compare.json`` in
    ``out_dir`` and the figure ``<fig>.png`` (as ``g6_diag_ablations.png``)."""
    res: dict[str, Any] = {}
    loaded = [(run, members(run, geo)) for run in runs]
    herders = sorted({p for _, ms in loaded for p in herder_polities(ms)})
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


# ----------------------------------------------------------------------------- criteria


@dataclass
class Reference:
    """What the criteria need beyond the runs (``world_reference``): the units (land
    km², latitude, longitude span, water), the adjacency with the pairs touching only across
    water, the client relations and the timeline's owners (years 0-200)."""

    ids: list[str]
    land: np.ndarray
    lat: np.ndarray
    lon_span: np.ndarray
    water: np.ndarray
    ia: np.ndarray
    ib: np.ndarray
    sea: np.ndarray  # per adjacency row
    relations: list[tuple[str, str, float, float]]
    tl_codes: list[str]
    tl_owner: np.ndarray  # (years, units)
    herding_land: np.ndarray | None = None
    """G-6: per unit, the land (km²) of its herding nodes at year 1; ``None``: not recorded."""


def world_reference(path: Path) -> Reference:
    """The globe's reference (:class:`Reference`), built once from the world inputs and the
    timeline (``g6_run.geography``, ``world_history``) and cached in ``path`` (npz). A
    ``herding.npz`` next to it (``unit``, ``land_km2``: the herding land per unit at year 1)
    gives G-6."""
    if not path.exists():
        from g6_run import geography, timeline_matrix
        from scenarios.world import world_inputs
        from scenarios.world_borders import world_history

        inputs = world_inputs()
        hist = world_history(inputs)
        g = geography(inputs, hist.units)
        col = {u: k for k, u in enumerate(g.ids)}
        pairs = sorted(
            {(min(col[a], col[b]), max(col[a], col[b])) for a, bs in g.adj.items() for b in bs}
        )
        sea = [frozenset((g.ids[i], g.ids[j])) in g.sea_pairs for i, j in pairs]
        rel = [r for r in hist.relations if r.kind == "client"]
        codes: dict[str, int] = {}
        tl = timeline_matrix(hist.timeline, hist.units, codes)
        tl_codes = [""] * len(codes)
        for k, v in codes.items():
            tl_codes[v] = k
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            ids=np.array(g.ids), land=g.land / 1e6, lat=g.lat, lon_span=g.lon_span, water=g.water,
            edges=np.array(pairs), sea=np.array(sea),
            rel_a=np.array([str(r.a) for r in rel]), rel_b=np.array([str(r.b) for r in rel]),
            rel_start=np.array([float(r.start) for r in rel]),
            rel_end=np.array([float(r.end) if r.end is not None else math.inf for r in rel]),
            tl_codes=np.array(tl_codes), tl_owner=tl,
        )  # fmt: skip
    z = np.load(path, allow_pickle=False)
    herding = None
    hf = path.parent / "herding.npz"
    if hf.exists():
        h = np.load(hf, allow_pickle=False)
        ids = [str(x) for x in z["ids"]]
        herding = np.zeros(len(ids))
        pos = {u: k for k, u in enumerate(ids)}
        for u, a in zip(h["unit"].tolist(), h["land_km2"].tolist(), strict=True):
            herding[pos[str(u)]] = a
    return Reference(
        [str(x) for x in z["ids"]], z["land"], z["lat"], z["lon_span"], z["water"].astype(bool),
        z["edges"][:, 0], z["edges"][:, 1], z["sea"].astype(bool),
        list(zip([str(x) for x in z["rel_a"]], [str(x) for x in z["rel_b"]],
                 z["rel_start"].tolist(), z["rel_end"].tolist(), strict=True)),
        [str(x) for x in z["tl_codes"]], z["tl_owner"], herding,
    )  # fmt: skip


def areas_by_code(owner: np.ndarray, land: np.ndarray, n: int, none: int) -> np.ndarray:
    """(years, codes) land (km²) per owner; the unowned column is 0."""
    out = np.stack([np.bincount(row, weights=land, minlength=n)[:n] for row in owner])
    if none >= 0:
        out[:, none] = 0.0
    return out


def turnover_of(owner: np.ndarray, land: np.ndarray, none: int, a: int, b: int) -> float:
    """The share of the land held at ``a`` that another polity (not unowned) holds at ``b``
    (``g6_run.turnover``)."""
    i, j = a - T0, b - T0
    held = owner[i] != none
    other = held & (owner[j] != owner[i]) & (owner[j] != none)
    tot = land[held].sum()
    return float(land[other].sum() / tot) if tot else math.nan


def timeline_values(ref: Reference) -> dict[str, float]:
    """The timeline's values of G-1, G-3, G-4 and G-12 (measured as in the model)."""
    none = ref.tl_codes.index(NONE) if NONE in ref.tl_codes else -1
    a = areas_by_code(ref.tl_owner, ref.land, len(ref.tl_codes), none)
    gain = (a[BRANCH + 50 :] - a[BRANCH:-50]).max()
    return {
        "polities_200": float((a[T1 - T0] > 0).sum()),
        "largest_200_Mkm2": float(a[T1 - T0].max() / 1e6),
        "largest_1_200_Mkm2": float(a[BRANCH - T0 :].max() / 1e6),
        "gain_50y_Mkm2": float(gain / 1e6),
        "turnover_1_101": turnover_of(ref.tl_owner, ref.land, none, 1, 101),
        "turnover_100_200": turnover_of(ref.tl_owner, ref.land, none, 100, 200),
        "turnover_0_100": turnover_of(ref.tl_owner, ref.land, none, 0, 100),
    }


def stop_audit(m: Member) -> tuple[int, int, int]:
    """Z-4 for a member: (stopped wars, events after a stop that count a stopped war or a
    gone side: a peace of the war, a war or peace with a gone side, the aggregate's end
    differing from the stop)."""
    stops: dict[str, dict[str, Any]] = {}
    for e in m.events:
        if e["kind"] == "war_stopped":
            n = e["summary"].split(" stops: ", 1)[0]
            if n not in stops or e["t"] < stops[n]["t"]:
                stops[n] = e
    bad = 0
    for n, st in stops.items():
        gone = st["summary"].split(" stops: ", 1)[1].split(" is no polity", 1)[0].split(", ")
        for e in m.events:
            if e["t"] <= st["t"] or e["kind"] not in ("war", "treaty"):
                continue
            sides = str(e.get("region", "")).split("|")
            own = (
                e["kind"] == "treaty"
                and e["summary"].split("peace ending ", 1)[-1].split(": ", 1)[0] == n
            )
            if own or any(g in sides for g in gone):
                bad += 1
    agg = sum(1 for w in wars_of(m) if w.name in stops and w.end != stops[w.name]["t"])
    return len(stops), bad, agg


def g5_rows(m: Member, geo: Geo) -> list[tuple[float, bool]]:
    """G-5: per interstate war ended by a peace (from the branch), the soldiers' ratio the
    year before the onset (the larger side over the smaller) and whether the larger side
    gained land on net by the peace (the ``cessions`` of the war, km²)."""
    ce = m.cessions
    gained: dict[tuple[str, str], float] = defaultdict(float)
    for i in range(len(ce.get("t", []))):
        a = geo.land[geo.col[ce["unit"][i]]]
        gained[(ce["war"][i], ce["owner_after"][i])] += a
        gained[(ce["war"][i], ce["owner_before"][i])] -= a
    out = []
    for w in wars_of(m):
        if w.kind == "civil" or w.treaty is None or w.start < BRANCH:
            continue
        a, b = w.sides
        ra, rb = m.prow(a, int(w.start) - 1), m.prow(b, int(w.start) - 1)
        if ra is None or rb is None:
            continue
        sa, sb = ra["soldiers"], rb["soldiers"]
        if max(sa, sb) <= 0:
            continue
        big = a if sa >= sb else b
        ratio = max(sa, sb) / max(min(sa, sb), 1e-9)
        out.append((ratio, gained[(w.name, big)] > 0))
    return out


def node_reference(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Per mesh node of the globe: the column of its unit (the units' order of
    ``g6_run.geography``, the runs' geography) and its land (km², the lumped mass times the
    land fraction, as the units' land); built once and cached in ``path`` (npz)."""
    if not path.exists():
        from eranshahr.mesh.assembly import lumped_mass_vector
        from scenarios.world import world_inputs
        from scenarios.world_borders import _land, world_history

        inputs = world_inputs()
        units = world_history(inputs).units
        mesh = inputs.area.mesh
        land = np.asarray(lumped_mass_vector(mesh)) * _land(inputs, 0.0) / 1e6
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, labels=np.asarray(units.labels, dtype=np.intp), land_km2=land,
                 ids=np.array([str(u) for u in units.ids]))  # fmt: skip
    z = np.load(path, allow_pickle=False)
    return z["labels"], z["land_km2"]


def herding_land(
    d: Path, labels: np.ndarray, node_land: np.ndarray, n_units: int
) -> np.ndarray | None:
    """G-6's herding region of a member (``docs/evaluation-criteria.md`` §3): per unit, the
    land (km²) of the nodes whose herding labour is at least ``HERDING_SHARE`` of the farm
    labour at the branch (the member's ``herding_nodes`` table, ``PolityParams.
    herding_record``); ``None`` if the member did not record it."""
    f = d / "herding_nodes.parquet"
    if not f.exists():
        return None
    t = pq.read_table(f).to_pydict()
    sel = [i for i in range(len(t["t"])) if int(t["t"][i]) == BRANCH]
    node = np.asarray([t["node"][i] for i in sel], dtype=np.intp)
    herd = np.asarray([t["herding"][i] for i in sel], dtype=np.float64)
    farm = np.asarray([t["farm"][i] for i in sel], dtype=np.float64)
    share = np.divide(herd, farm, out=np.zeros_like(herd), where=farm > 0)
    k = node[(herd > 0) & (share >= cr.HERDING_SHARE)]
    return np.bincount(labels[k], weights=node_land[k], minlength=n_units)


def herder_shares(m: Member) -> dict[int, dict[str, float]] | None:
    """Each polity's herders over its population per year (the ``polity`` table's
    ``herding``: the criteria's herders from the livelihoods, recorded whatever the herder
    mobilisation, ``PolityParams.herding_record``); ``None`` without the column (a run
    before the record: never the ``herders`` column, which only the mobilisation writes)."""
    pol = m.polity
    if "herding" not in pol:
        return None
    out: dict[int, dict[str, float]] = defaultdict(dict)
    for i in range(len(pol["t"])):
        pop = pol["population"][i]
        if pop > 0:  # a polity without people has no share (and is not settled)
            out[int(pol["t"][i])][pol["polity"][i]] = pol["herding"][i] / pop
    return out


def g6_shares(m: Member, herd: np.ndarray) -> dict[str, float] | None:
    """G-6 for a member: the share of the herding land (fixed at year 1) held by settled
    polities (herders / population < 0.5, :func:`herder_shares`), per year, over (a) all of
    it and (b) the part some polity held at year 1; ``None`` without the ``herding``
    column."""
    hs = herder_shares(m)
    if hs is None:
        return None
    settled: dict[int, set[int]] = defaultdict(set)
    for t, row in hs.items():
        for p, h in row.items():
            k = m.code(p)
            if k >= 0 and h < SETTLED_HERDERS:
                settled[t].add(k)
    none = m.code(NONE)
    held1 = m.owner[BRANCH - T0] != none
    tot_a, tot_b = herd.sum(), herd[held1].sum()
    share: dict[str, list[float]] = {"a": [], "b": []}
    for y in range(BRANCH, T1 + 1):
        s = np.isin(m.owner[y - T0], list(settled[y]))
        share["a"].append(float(herd[s].sum() / tot_a) if tot_a else math.nan)
        share["b"].append(float(herd[s & held1].sum() / tot_b) if tot_b else math.nan)
    lo, hi = (y - BRANCH for y in G6_HOLD_YEARS)
    out: dict[str, float] = {}
    for den, v in share.items():
        out[f"{den}_200"] = v[-1] - v[0]
        out[f"{den}_hold"] = float(np.mean(v[lo : hi + 1])) - v[0]
        out[f"{den}_max"] = max(v) - v[0]
        out[f"{den}_1"] = v[0]
    return out


def holder_class(h: float | None) -> str:
    """G-6 diagnostics: a holder by its herders' share of its population ``h``."""
    if h is None or not math.isfinite(h):
        return "unknown"
    if h >= SETTLED_HERDERS:
        return "herding"
    return "mixed" if h >= cr.G6D_MIXED else "settled"


HOLDERS = ("unowned", "herding", "mixed", "settled", "unknown")


def g6_diagnostics(ms: Sequence[Member], herds: Sequence[np.ndarray]) -> dict[str, Any]:
    """The G-6 diagnostics (D, nothing judged; ``docs/evaluation-results.md`` §9): over the
    members (each with its herding region ``herds``, km² per unit at the branch, and the
    ``herding`` column), (a) who holds the region: per year of ``G6D_YEARS`` the share held
    by unowned land, herding (``h >= 0.5``), mixed (``0.1 <= h < 0.5``, 【仮置】) and settled
    polities, by the same holder as at the branch, the holders' land-weighted mean ``h``,
    and the share unowned at the branch that some polity holds later; (b) the polities'
    herding dependence ``h`` (herders / population, continuous): at the branch, its
    distribution and the largest, and the year-1 holders' ``h`` at 1 and 200; (c) the
    continuous holdings (spells of one owner) of herding land by polities that are not
    herding-dependent (``h < 0.5`` at the spell's start), split into those held from the
    branch (kept) and those taken later (conquest): the herding land-weighted spell
    lengths, the shares reaching ``G6D_SPELLS`` years, and the share still open at 200."""
    years = list(cr.G6D_YEARS)
    by_year: dict[int, dict[str, list[float]]] = {y: defaultdict(list) for y in years}
    mean_h: dict[int, list[float]] = defaultdict(list)
    taken_unowned: list[float] = []
    h1_all: list[float] = []
    n_ge: dict[str, list[float]] = defaultdict(list)
    top: dict[str, list[float]] = defaultdict(list)
    holders1: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    spells: dict[str, list[tuple[int, float, float, bool]]] = {"kept": [], "taken": []}
    for m, herd in zip(ms, herds, strict=True):
        hs = herder_shares(m)
        if hs is None:
            continue
        none = m.code(NONE)
        tot = herd.sum()
        cols = np.flatnonzero(herd > 0)
        own = m.owner[:, cols]
        w = herd[cols]

        def h_of(
            code: int, t: int, hs: dict[int, dict[str, float]] = hs, m: Member = m
        ) -> float | None:
            return hs.get(t, {}).get(m.codes[code]) if code >= 0 else None

        for y in years:
            row = own[y - T0]
            share: dict[str, float] = dict.fromkeys((*HOLDERS, "same_as_branch"), 0.0)
            hw = hsum = 0.0
            for c, a in zip(row.tolist(), w.tolist(), strict=True):
                if c == none:
                    share["unowned"] += a
                    continue
                h = h_of(c, y)
                share[holder_class(h)] += a
                if h is not None:
                    hw += a * h
                    hsum += a
            share["same_as_branch"] = float(w[(row == own[BRANCH - T0]) & (row != none)].sum())
            for k, v in share.items():
                by_year[y][k].append(v / tot if tot else math.nan)
            mean_h[y].append(hw / hsum if hsum else math.nan)
        un1 = own[BRANCH - T0] == none
        later = (own[BRANCH - T0 + 1 :, :] != none).any(axis=0) & un1
        taken_unowned.append(float(w[later].sum() / w[un1].sum()) if w[un1].sum() else 0.0)
        # (b) the herding dependence at the branch
        row1 = hs.get(BRANCH, {})
        h1_all += list(row1.values())
        for cut in (0.05, cr.G6D_MIXED, 0.25, SETTLED_HERDERS):
            n_ge[f">= {cut:g}"].append(float(sum(h >= cut for h in row1.values())))
        for p, h in sorted(row1.items(), key=lambda x: -x[1])[:8]:
            top[p].append(h)
        for c in set(own[BRANCH - T0].tolist()) - {none}:
            p = m.codes[c]
            holders1[p]["h_1"].append(h_of(c, BRANCH) or 0.0)
            h200 = h_of(c, T1)
            holders1[p]["h_200"].append(h200 if h200 is not None else math.nan)
            holders1[p]["region_share_1"].append(float(w[own[BRANCH - T0] == c].sum() / tot))
            holders1[p]["region_share_200"].append(float(w[own[T1 - T0] == c].sum() / tot))
        # (c) spells of one owner, by non-herding-dependent holders
        for j in range(len(cols)):
            seq = own[BRANCH - T0 :, j]
            start = 0
            for i in range(1, len(seq) + 1):
                if i < len(seq) and seq[i] == seq[start]:
                    continue
                c = int(seq[start])
                if c != none:
                    h = h_of(c, BRANCH + start)
                    if h is not None and h < SETTLED_HERDERS:
                        kind = "kept" if start == 0 else "taken"
                        spells[kind].append((m.seed, float(i - start), float(w[j]), i == len(seq)))
                start = i
    out: dict[str, Any] = {
        "a_holders": {
            str(y): {k: cr.spread(v) for k, v in by_year[y].items()}
            for y in years
        },
        "a_holders_mean_h": {str(y): cr.spread(mean_h[y]) for y in years},
        "a_unowned_at_branch_taken_later": cr.spread(taken_unowned),
        "b_h_at_branch": {
            "polities": len(h1_all),
            "quantiles_all_members": q(h1_all, (0.5, 0.75, 0.9, 0.99, 1.0)),
            "polities_with_h_at_least": {k: cr.spread(v) for k, v in n_ge.items()},
            "largest": {p: round(float(np.median(v)), 4) for p, v in sorted(top.items(), key=lambda x: -np.median(x[1]))[:8]},
        },
        "b_branch_holders": {
            p: {k: round(float(np.nanmedian(v)), 4) if np.isfinite(v).any() else math.nan
                for k, v in d.items()} | {"members": len(d["h_1"])}
            for p, d in sorted(holders1.items(), key=lambda x: -np.median(x[1]["region_share_1"]))[:10]
        },
    }  # fmt: skip
    c_out: dict[str, Any] = {}
    for kind, sp in spells.items():
        if not sp:
            c_out[kind] = {"spells": 0}
            continue
        length = np.array([x[1] for x in sp])
        wt = np.array([x[2] for x in sp])
        open_ = np.array([x[3] for x in sp])
        order = np.argsort(length)
        cum = np.cumsum(wt[order]) / wt.sum()
        wq = [float(length[order][np.searchsorted(cum, qq)]) for qq in (0.1, 0.25, 0.5, 0.75, 0.9)]
        c_out[kind] = {
            "spells": len(sp),
            "members_with": len({x[0] for x in sp}),
            "length_quantiles_land_weighted": wq,
            **{f"share_ge_{y}y": round(float(wt[length >= y].sum() / wt.sum()), 4) for y in cr.G6D_SPELLS},
            "share_open_at_200": round(float(wt[open_].sum() / wt.sum()), 4),
        }  # fmt: skip
    out["c_spells_non_herding_dependent"] = c_out
    return out


def member_values(m: Member, geo: Geo, herd: np.ndarray | None) -> dict[str, float]:
    """The herder-relevant values of one member for the paired comparison
    (:func:`paired`): the Xiongnu (last year with land, alive at 200, herders' share at the
    branch), Han-Xiongnu (the first war's year, 201 if none; the soldiers' ratio at the
    branch), Sātavāhana and Parthia (area at 200, alive, Parthia's land of year 1 held by
    the Sātavāhana at 200), the polities at 200, and the G-6 diagnostics of the herding
    region at 200 (shares by holder type, the holders' mean herders' share)."""
    out: dict[str, float] = {}
    kx = m.code(XIONGNU)
    xe = np.flatnonzero((m.owner == kx).any(axis=1)) if kx >= 0 else np.zeros(0, np.intp)
    out["xiongnu_last_year"] = float(xe[-1] + T0) if len(xe) else float(BRANCH)
    out["xiongnu_alive_200"] = float(kx >= 0 and bool((m.owner[-1] == kx).any()))
    hw = [w.start for w in wars_of(m) if set(w.sides) == {HAN, XIONGNU} and w.start >= BRANCH]
    out["han_xiongnu_first_war"] = float(min(hw)) if hw else float(T1 + 1)
    rx, rh = m.prow(XIONGNU, BRANCH), m.prow(HAN, BRANCH)
    out["han_to_xiongnu_soldiers_1"] = (
        rh["soldiers"] / rx["soldiers"] if rx and rh and rx["soldiers"] > 0 else math.nan
    )
    out["satavahana_Mkm2_200"] = m.area(SATA, geo, T1) / 1e6
    kp, ks = m.code(PARTHIA), m.code(SATA)
    out["parthia_alive_200"] = float(kp >= 0 and bool((m.owner[-1] == kp).any()))
    p1 = m.owner[BRANCH - T0] == kp
    out["parthia_land_1_satavahana_200"] = (
        float(geo.land[p1 & (m.owner[-1] == ks)].sum() / geo.land[p1].sum())
        if kp >= 0 and p1.any()
        else math.nan
    )
    none = m.code(NONE)
    out["polities_200"] = float(len(set(np.unique(m.owner[-1]).tolist()) - {none}))
    hs = herder_shares(m)
    if hs is not None:
        out["xiongnu_h_1"] = hs.get(BRANCH, {}).get(XIONGNU, math.nan)
        if herd is not None and herd.sum() > 0:
            row = m.owner[T1 - T0]
            share: dict[str, float] = defaultdict(float)
            for c, a in zip(row.tolist(), herd.tolist(), strict=True):
                if a > 0:
                    cls = "unowned" if c == none else holder_class(hs.get(T1, {}).get(m.codes[c]))
                    share[cls] += a
            for k in ("unowned", "herding", "mixed", "settled"):
                out[f"region_200_{k}"] = share[k] / herd.sum()
    return out


def paired(a: Sequence[Member], b: Sequence[Member], geo: Geo) -> dict[str, Any]:
    """Member-paired comparison (same seed) of run ``b`` against run ``a``: per value of
    :func:`member_values`, the medians and the seeds where ``b`` is larger, smaller, equal
    (both not finite count as equal; one not finite is reported apart)."""
    va = {m.seed: member_values(m, geo, m.herding_land) for m in a}
    vb = {m.seed: member_values(m, geo, m.herding_land) for m in b}
    seeds = sorted(set(va) & set(vb))
    out: dict[str, Any] = {"seeds": seeds}
    for k in sorted({k for s in seeds for k in va[s]} & {k for s in seeds for k in vb[s]}):
        xa = [va[s].get(k, math.nan) for s in seeds]
        xb = [vb[s].get(k, math.nan) for s in seeds]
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
        out[k] = {
            "median_a": cr.spread(xa).get("median"),
            "median_b": cr.spread(xb).get("median"),
            "b_larger": up,
            "b_smaller": down,
            "same": same,
            "one_missing": odd,
            "a": [round(x, 4) for x in xa],
            "b": [round(x, 4) for x in xb],
        }
    return out


def a_criteria(ms: Sequence[Member], geo: Geo, ref: Reference, run: Path) -> dict[str, Any]:
    """The evaluation criteria v1 (``docs/evaluation-criteria.md`` §2-§3) of a global run:
    per ID the values per member, the members in range and the judgment (``criteria.py``).
    The members need the controllers (``members(..., controller=True)``)."""
    if ref.ids != geo.ids:
        raise ValueError("the reference's units differ from the runs' geography")
    tlv = timeline_values(ref)
    seeds = [m.seed for m in ms]
    v: dict[str, list[float]] = defaultdict(list)
    z1: list[int] = []
    z3: list[int] = []
    z3_rows = 0
    z4: list[int] = []
    z4_stops = z4_agg = 0
    contacts: list[tuple[int, cr.WarStart, str]] = []
    g5: list[tuple[int, float, bool]] = []
    g6: dict[str, list[float]] = defaultdict(list)
    herds: list[np.ndarray] = []
    big_names: list[str] = []
    polar = np.abs(ref.lat) > cr.POLAR_LAT
    dateline = ref.lon_span > 180.0
    for m in ms:
        assert m.controller is not None
        none = m.code(NONE)
        nc = len(m.codes)
        a = areas_by_code(m.owner, geo.land, nc, none)
        b1, e = BRANCH - T0, T1 - T0
        v["G-1"].append(float((a[e] > 0).sum()))
        alive1 = np.flatnonzero(a[b1] > 0)
        v["G-2"].append(float(np.mean(a[e, alive1] > 0)))
        v["G-3 largest"].append(float(a[e].max() / 1e6))
        v["G-3 gain 50y"].append(float((a[b1 + 50 :] - a[b1:-50]).max() / 1e6))
        v["G-4 1-101"].append(turnover_of(m.owner, geo.land, none, 1, 101))
        v["G-4 100-200"].append(turnover_of(m.owner, geo.land, none, 100, 200))
        rb = [k for k, p in enumerate(m.codes) if rebel(p)]
        tot = a[b1:].sum(axis=1)
        share = a[b1:, rb].sum(axis=1) / np.where(tot > 0, tot, 1.0) if rb else np.zeros(len(tot))
        v["G-10 200"].append(float(share[-1]))
        v["G-10 max"].append(float(share.max()))
        v["G-11"].append(a_flicker([m])["reverted_share"])
        ws = [w for w in wars_of(m) if w.kind != "civil" and w.start >= BRANCH]
        ended = [w.end - w.start for w in ws if w.end <= T1]
        v["G-9 1y"].append(float(np.mean(np.array(ended) <= 1)) if ended else math.nan)
        v["G-9 cap"].append(
            float(np.mean(np.array(ended) >= cr.CAP_YEARS - 1e-9)) if ended else math.nan
        )
        # G-7, G-8: the 12 largest polities of year 1 (the same map in every member)
        if not big_names:
            big_names = [m.codes[k] for k in np.argsort(-a[b1])[: cr.BIG_POLITIES] if a[b1, k] > 0]
        n_w = n_y = n_war = 0
        for p in big_names:
            k = m.code(p)
            alive = set((np.flatnonzero(a[b1:, k] > 0) + BRANCH).tolist()) if k >= 0 else set()
            if len(alive) < cr.BIG_MIN_YEARS:
                continue
            mine = [w for w in ws if p in w.sides and int(w.start) in alive]
            at = {
                y
                for w in ws
                if p in w.sides
                for y in range(int(w.start), int(max(min(w.end, T1 + 1), w.start + 1)))
            }
            n_w += len(mine)
            n_y += len(alive)
            n_war += len(at & alive)
        v["G-7"].append(100.0 * n_w / n_y if n_y else math.nan)
        v["G-8"].append(n_war / n_y if n_y else math.nan)
        g5 += [(m.seed, r, g) for r, g in g5_rows(m, geo)]
        herd = m.herding_land if m.herding_land is not None else ref.herding_land
        if herd is not None:
            herds.append(herd)
            sh = g6_shares(m, herd)
            for k_, x in (sh or {}).items():
                g6[k_].append(x)
        # Z-1: water, polar and date-line units ever owned or controlled
        held = ((m.owner != none) | (m.controller != none)).any(axis=0)
        z1.append(int((held & (ref.water | polar | dateline)).sum()))
        # Z-3: polities in the polity table (from the branch) holding no unit, > 1 year
        holders = [
            set(np.unique(m.owner[y]).tolist()) | set(np.unique(m.controller[y]).tolist())
            for y in range(YEARS)
        ]
        run_len: dict[str, int] = defaultdict(int)
        last: dict[str, int] = {}
        bad = 0
        pt = m.polity
        for i in sorted(range(len(pt["t"])), key=lambda i: pt["t"][i]):
            t, p = int(pt["t"][i]), pt["polity"][i]
            if t < BRANCH:
                continue
            if m.code(p) in holders[t - T0]:
                run_len[p] = 0
                continue
            z3_rows += 1
            run_len[p] = run_len[p] + 1 if last.get(p) == t - 1 else 1
            last[p] = t
            bad += run_len[p] == 2
        z3.append(bad)
        # Z-4
        n_stop, n_bad, n_agg = stop_audit(m)
        z4_stops += n_stop
        z4_agg += n_agg
        z4.append(n_bad + n_agg)
        # Z-2: both camps' land contact the year before each onset and renewal
        for w in cr.war_starts(m.events, lambda ev, k: ev[k]):
            if w.t < BRANCH:
                continue
            heads = cr.heads_at(m.codes, ref.relations, w.t)
            ca = {m.code(p) for p in cr.camp(w.a, heads)} - {-1}
            cb = {m.code(p) for p in cr.camp(w.b, heads)} - {-1}
            c = cr.contact(m.controller[int(w.t) - 1 - T0], ca, cb, ref.ia, ref.ib, ref.sea)
            contacts.append((m.seed, w, c))
    crit: dict[str, Any] = {}
    crit["Z-1"] = cr.criterion("Z-1", {"units": cr.judge_z(z1)})
    z2 = cr.audit_summary(contacts, seeds)
    crit["Z-2"] = cr.criterion(
        "Z-2",
        {"no land contact": z2["judgment"]},
        audit={k: x for k, x in z2.items() if k != "judgment"},
    )
    crit["Z-3"] = cr.criterion("Z-3", {"polities": cr.judge_z(z3)}, landless_polity_years=z3_rows)
    crit["Z-4"] = cr.criterion(
        "Z-4",
        {"after stop": cr.judge_z(z4)},
        stopped_wars=z4_stops,
        aggregate_end_mismatches=z4_agg,
    )
    crit["Z-5"] = cr.criterion(
        "Z-5",
        {
            "identity": cr.undecided(
                "not measurable from a run: scripts/g4_identity.py at the stage"
            )
        },
    )
    summ = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    crit["D-1"] = cr.criterion(
        "D-1", {}, timing=summ.get("timing", "not recorded in the run's summary.json")
    )
    for cid in ("G-1", "G-2", "G-7", "G-8", "G-11"):
        crit[cid] = cr.criterion(cid, {cid: cr.judge_r(v[cid], cr.RANGES[cid])})
    for cid, subs in (("G-3", ("largest", "gain 50y")), ("G-4", ("1-101", "100-200")),
                      ("G-9", ("1y", "cap")), ("G-10", ("200", "max"))):  # fmt: skip
        crit[cid] = cr.criterion(
            cid,
            {f"{cid} {s_}": cr.judge_r(v[f"{cid} {s_}"], cr.RANGES[f"{cid} {s_}"]) for s_ in subs},
        )
    crit["G-7"]["big_polities"] = big_names
    crit["G-8"]["big_polities"] = big_names
    # G-5 (D): the share of the larger side's net gains, by the soldiers' ratio
    bins = {}
    for lo, hi in (*cr.G5_BINS, (cr.G5_ASYMMETRIC, math.inf)):
        sel = [(s_, g) for s_, r, g in g5 if lo <= r < hi]
        per = [
            np.mean([g for s2, g in sel if s2 == s_])
            for s_ in seeds
            if any(s2 == s_ for s2, _ in sel)
        ]
        bins[f"{lo:g}-{hi:g}"] = {
            "wars": len(sel),
            "larger_gains_share": round(float(np.mean([g for _, g in sel])), 4)
            if sel
            else math.nan,
            "member_median": round(float(np.median(per)), 4) if per else math.nan,
        }
    crit["G-5"] = cr.criterion("G-5", {}, by_ratio=bins, guide=list(cr.G5_GUIDE),
                               soldiers="the year before the onset; wars ended by a peace")  # fmt: skip
    if len(herds) < len(ms):
        crit["G-6"] = cr.criterion("G-6", {"G-6": cr.undecided(
            "missing observation: the herding nodes of year 1 (the herding_nodes table, "
            "PolityParams.herding_record) are not recorded by this run")})  # fmt: skip
    elif not g6:
        crit["G-6"] = cr.criterion("G-6", {"G-6": cr.undecided(
            "missing observation: no herding column (PolityParams.herding_record): the settled "
            "polities need each polity's herders from the livelihoods per year")})  # fmt: skip
    else:
        same = all(np.array_equal(h, herds[0]) for h in herds)
        crit["G-6"] = cr.criterion(
            "G-6", {"G-6 (a)": cr.judge_r(g6["a_200"], cr.RANGES["G-6"])},
            denominator_b=cr.spread(g6["b_200"]), hold_181_200=cr.spread(g6["a_hold"]),
            yearly_max=cr.spread(g6["a_max"]), share_1=cr.spread(g6["a_1"]),
            herding_region={
                "same_in_every_member": bool(same),
                "land_Mkm2": cr.spread([float(h.sum() / 1e6) for h in herds]),
                "units": cr.spread([float((h > 0).sum()) for h in herds]),
                "max_unit_difference_km2": float(max(np.abs(h - herds[0]).max() for h in herds)),
            },
            diagnostics=g6_diagnostics(ms, herds),
        )  # fmt: skip
    hist = {
        "polities 200": ("G-1", tlv["polities_200"]),
        "largest 200": ("G-3 largest", tlv["largest_200_Mkm2"]),
        "turnover 1-101": ("G-4 1-101", tlv["turnover_1_101"]),
        "turnover 100-200": ("G-4 100-200", tlv["turnover_100_200"]),
    }
    crit["G-12"] = cr.criterion("G-12", {k: cr.judge_e(v[x], h) for k, (x, h) in hist.items()})
    return {"members": len(ms), "seeds": seeds, "timeline": tlv, "criteria": crit}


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
    ap.add_argument("--criteria", type=Path, nargs="+", default=None,
                    help="only the evaluation criteria v1 of these runs (docs/evaluation-criteria.md)")  # fmt: skip
    ap.add_argument("--criteria-out", default="g6-criteria-analysis",
                    help="the directory under runs/ of criteria.json and the reference")  # fmt: skip
    ap.add_argument("--paired", type=Path, nargs=2, default=None,
                    help="only the member-paired comparison of run B against run A (same seeds)")  # fmt: skip
    args = ap.parse_args()
    out_dir = paths.cache_dir("runs", "g6-diag-analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = paths.cache_dir("figures")
    geo = load_geo(out_dir / "geo.npz")
    if args.criteria:
        crit_dir = paths.cache_dir("runs", args.criteria_out)
        crit_dir.mkdir(parents=True, exist_ok=True)
        ref = world_reference(crit_dir / "reference.npz")
        f = crit_dir / "criteria.json"
        cres: dict[str, Any] = json.loads(f.read_text()) if f.exists() else {}
        labels, node_land = node_reference(crit_dir / "nodes.npz")
        node_ids = [str(x) for x in np.load(crit_dir / "nodes.npz")["ids"]]
        if node_ids != geo.ids:
            raise ValueError("the nodes' units differ from the runs' geography")
        for run in args.criteria:
            ms = members(run, geo, controller=True)
            for m in ms:
                if m.path is not None:
                    m.herding_land = herding_land(m.path, labels, node_land, len(geo.ids))
            cres[run.name] = {"run": str(run), **a_criteria(ms, geo, ref, run)}
            cres[run.name]["cap"] = {
                k: v for k, v in a_cap(ms).items() if not k.startswith("_") and k != "per_polity"
            }
            print(f"criteria {run.name}: {len(ms)} members", flush=True)
            for line in cr.table(cres[run.name]["criteria"]):
                print("  " + line, flush=True)
            f.write_text(json.dumps(cres, indent=1, default=str, ensure_ascii=False))
        print(f"wrote {f}", flush=True)
        return 0
    if args.paired:
        crit_dir = paths.cache_dir("runs", args.criteria_out)
        labels, node_land = node_reference(crit_dir / "nodes.npz")
        loaded = []
        for run in args.paired:
            ms = members(run, geo)
            for m in ms:
                if m.path is not None:
                    m.herding_land = herding_land(m.path, labels, node_land, len(geo.ids))
            loaded.append(ms)
        pres = paired(loaded[0], loaded[1], geo)
        f = crit_dir / f"paired_{args.paired[1].name}_vs_{args.paired[0].name}.json"
        f.write_text(json.dumps(pres, indent=1, default=str))
        for k, v in pres.items():
            if k != "seeds":
                print(f"  {k}: a {v['median_a']} b {v['median_b']}  b>a {v['b_larger']} "
                      f"b<a {v['b_smaller']} = {v['same']} ?{v['one_missing']}", flush=True)  # fmt: skip
        print(f"wrote {f}", flush=True)
        return 0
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
