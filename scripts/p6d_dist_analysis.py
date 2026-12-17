"""The analysis of ``scripts/p6d_dist.py`` (``docs/p6-distributions.md``): reads a stored
ensemble of :class:`~p6d_dist_trace.ModelledOnsetTraced`, writes the figures
``<data>/cache/figures/p6d_dist_*.png`` and the numbers ``<runs>/dist.json``.

The main window of the endogenous dynamics is 300-630 (``LO``-``HI``): war and peace
spells are censored at 630, so the boundary-forced regime after it (the Rashidun's entry
and the Arab conquest hook) does not enter the pooled distributions; it is described
apart (:func:`post630`).
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import criteria as cr
from eranshahr.analysis import Ensemble
from eranshahr.data import DataPaths
from eranshahr.state.borders import UNOWNED
from eranshahr.systems.border_model import BorderModelParams
from p6d_onset import driver, war_ends, wars
from scenarios.sasanian import ROME as ROME_ID
from scenarios.sasanian import build, places
from scenarios.sasanian_borders import (
    ARAB_CONQUEST,
    CLIENTS,
    ONSET_PARAMS,
    ROME_PERSIA_BEFORE,
    entry_units,
    history_data,
    units_at,
)
from scenarios.sasanian_borders import RASHIDUN as RASHIDUN_ID

LO, HI, T0, T1 = 300.0, 630.0, 200.0, 700.0
SAS, ROME, RASHIDUN = "polity:sasanian", "polity:rome", "polity:rashidun"
RP = frozenset((SAS, ROME))
WINDOWS = ((300, 350), (350, 400), (400, 450), (450, 500), (500, 550), (550, 600), (600, 630))
ENDS = ("information", "costs", "collapse", "weariness", "cap", "merged", "stopped", "open")
"""How a war ended; ``weariness``: only the weariness of the war shrinking the demands opened
the range (``war_weariness_terms``, §13.21; none at 989c18e); ``stopped``: a side ended
(``war_stopped``, ``docs/p6-borders.md`` §13.26 1; the end is the first of the peace, the
merge and the stop, :func:`p6d_onset.war_ends`)."""
FIG_PREFIX = "p6d_dist"
"""The figures' file name prefix (``scripts/p6d_dist.py --fig-prefix``)."""
END_COLOURS = {
    "information": "#2980b9",
    "costs": "#27ae60",
    "collapse": "#c0392b",
    "weariness": "#8e44ad",
    "cap": "#7f8c8d",
    "merged": "#f39c12",
    "stopped": "#2c3e50",
    "open": "#d5d8dc",
}
MAJOR = (SAS, ROME, "polity:armenia", "polity:lakhmid", "polity:ghassanid", RASHIDUN)
BOUNDARY = (
    "boundary inputs: Rome's external strength (constant, all years); Rashidun from 633; "
    "Arab conquest hook 633-652"
)


def rebel(p: str) -> bool:
    return "-rebels-" in p


def label(p: str) -> str:
    if rebel(p):
        return p.split(":", 1)[-1].split("-rebels-", 1)[0] + " rebels"
    return p.split(":", 1)[-1]


@dataclass
class WarSpell:
    name: str
    sides: frozenset[str]
    start: float
    end: float
    kind: str  # "onset", "renewal" or "hook"
    how: str  # one of ENDS
    initiator: str = ""
    moved: dict[str, int] = field(default_factory=dict)  # units gained per side at the peace
    people: dict[str, float] = field(default_factory=dict)  # their population per side
    balance: float = float("nan")  # the onset row's contest chance of sorted(sides)[0]


@dataclass
class MemberData:
    seed: int
    wars: list[WarSpell]
    civil: list[tuple[str, float, float, bool]]  # (rebel polity, start, end, ended)
    trace: dict[str, list[dict[str, Any]]]
    beliefs: dict[str, list[dict[str, Any]]]
    onset_rows: dict[str, np.ndarray]
    years: np.ndarray
    owner: np.ndarray  # (years, units) codes
    controller: np.ndarray
    codes: list[str]
    polities: dict[float, set[str]]
    first_last: dict[str, tuple[float, float]]
    cessions: str = "table"
    """Where the treaties' transfers come from: ``"table"`` (the ``cessions`` table, every
    transfer made) or ``"reconstructed"`` (:func:`reconstruct_cessions`, runs before it)."""
    ambiguous: int = 0
    """Units whose owner changed in a treaty year that the reconstruction could not
    attribute to one change for certain (``"reconstructed"`` only)."""
    ambiguous_wars: Counter[str] = field(default_factory=Counter)
    """Per treaty (war name), the ambiguous units it was a candidate for."""


def end_type(ev: Any) -> str:
    d = driver(ev)
    return {"end": "cap"}.get(d, d)


def reconstruct_cessions(
    evs: Sequence[Any],
    owner: np.ndarray,
    units: Sequence[str],
    codes: Mapping[str, int],
    involved: Counter[str] | None = None,
) -> tuple[dict[tuple[float, str], list[tuple[str, str]]], int]:
    """The treaties' transfers of a run written before the ``cessions`` table
    (2026-12-17): ``{(t, war): [(unit, new owner)]}`` and the number of ambiguous units.

    The units whose owner changed in a year (yearly ``owner``) are shared among the
    year's owner-changing changes, the treaties and the secessions (in a year the model
    applies its treaties, then a secession). A change's candidates for a unit: the
    changes whose ``border_change`` event lists it, and those whose list is truncated
    (the region keeps the first 20 ids, polities first; shorter than the magnitude).
    One candidate takes it. Of several, the ones that can receive the new owner: a
    secession its rebel or joined polities, a treaty its two sides (a client receiving
    for its patron is matched by elimination: the only treaty left). Otherwise the unit
    is ambiguous: it goes to the last treaty that lists it (its transfer stood; before
    the fix a later peace could cede a unit again), else the first candidate treaty, and
    is counted (``involved``: per candidate treaty, its ambiguous units)."""
    name_of = {c: p for p, c in codes.items()}
    sides: dict[str, set[str]] = {}
    for ev in evs:
        if ev.kind == "treaty":
            war = str(ev.summary).split("peace ending ", 1)[1].split(": ", 1)[0]
            sides[war] = set(str(ev.region).split("|"))
    # (war or "" for a secession, units listed, complete, polities it gives units to)
    by_year: dict[float, list[tuple[str, set[str], bool, set[str]]]] = defaultdict(list)
    for ev in evs:
        s = str(ev.summary)
        if ev.kind != "border_change":
            continue
        if s.startswith("treaty: treaty ending "):
            what = s.removeprefix("treaty: treaty ending ").rsplit(" (", 1)[0]
            receive = sides.get(what, set())
        elif s.startswith("secession: "):
            what = ""
            detail = s.removeprefix("secession: ").rsplit(" (", 1)[0]
            receive = {x.removesuffix(" (joined)").strip() for x in detail.split(", ")}
        else:
            continue
        region = [r for r in str(ev.region).split("|") if r]
        complete = len(region) >= round(float(ev.magnitude))
        listed = {r for r in region if r.startswith("unit:")}
        by_year[float(ev.t)].append((what, listed, complete, receive))
    out: dict[tuple[float, str], list[tuple[str, str]]] = defaultdict(list)
    ambiguous = 0
    for t, changes in sorted(by_year.items()):
        i = int(t - T0)
        if i < 1 or not any(what for what, *_ in changes):
            continue
        for j in np.flatnonzero(owner[i] != owner[i - 1]).tolist():
            u, new = units[j], name_of[int(owner[i, j])]
            cands = [c for c in changes if (u in c[1]) or not c[2]]
            if not cands:
                continue  # not a treaty's
            if len(cands) > 1:
                match = [c for c in cands if new in c[3]]
                if not match:  # a client receiving: the treaties no secession explains
                    match = [c for c in cands if c[0]]
                cands = match if match else cands
            if len(cands) == 1:
                what = cands[0][0]
            else:
                ambiguous += 1
                if involved is not None:
                    involved.update({c[0] for c in cands if c[0]})
                holding = [c[0] for c in cands if c[0] and u in c[1]]
                treaties = [c[0] for c in cands if c[0]]
                what = holding[-1] if holding else (treaties[0] if treaties else "")
            if what:
                out[(t, what)].append((u, new))
    return dict(out), ambiguous


def load_member(ens: Ensemble, seed: int, units: list[str], codes: dict[str, int]) -> MemberData:
    evs = list(ens.events(seed).events)
    ends = war_ends(evs)
    starts_onset: dict[str, str] = {}
    for ev in evs:
        s = str(ev.summary)
        if ev.kind == "war" and "(onset" in s:
            name, rest = s.split(": ", 1)
            starts_onset[name] = rest.split(" against ", 1)[0]

    def how_of(name: str) -> str:
        """How a war ended (one of ``ENDS``): the first of its peace, merge and stop."""
        if name not in ends:
            return "open"
        _, why, ev = ends[name]
        return end_type(ev) if why == "treaty" else why

    b = ens.table(seed, "borders").select(["t", "unit", "owner", "controller"]).to_pydict()
    years = np.arange(T0, T1 + 1.0)
    col = {u: k for k, u in enumerate(units)}
    owner = np.full((len(years), len(units)), -1, dtype=np.int32)
    controller = np.full((len(years), len(units)), -1, dtype=np.int32)
    for t, u, o, c in zip(b["t"], b["unit"], b["owner"], b["controller"], strict=True):
        i, j = int(t - T0), col[u]
        owner[i, j] = codes.setdefault(o, len(codes))
        controller[i, j] = codes.setdefault(c, len(codes))
    people: dict[tuple[float, str], float] = {}
    up = ens.table(seed, "unit_people").to_pydict()
    for t, u, n in zip(up["t"], up["unit"], up["people"], strict=True):
        people[(t, u)] = n
    onset = ens.table(seed, "war_onset").to_pydict()
    rows = {k: np.asarray(v) for k, v in onset.items()}
    # every transfer each treaty made (review 2026-12-17: the border_change region kept
    # only the first 20 ids, the Arab conquest got none)
    cess = ens.table(seed, "cessions")
    source, ambiguous, involved = "table", 0, Counter[str]()
    if "war" in cess.column_names:
        transfers: dict[tuple[float, str], list[tuple[str, str]]] = defaultdict(list)
        c = cess.select(["t", "war", "unit", "owner_after"]).to_pydict()
        for t, war, u, to in zip(c["t"], c["war"], c["unit"], c["owner_after"], strict=True):
            transfers[(float(t), war)].append((u, to))
    else:
        source = "reconstructed"
        transfers, ambiguous = reconstruct_cessions(evs, owner, units, codes, involved)

    def gains(w: WarSpell) -> WarSpell:
        for u, new in transfers.get((w.end, w.name), []):
            w.moved[new] = w.moved.get(new, 0) + 1
            w.people[new] = w.people.get(new, 0.0) + people.get((w.end, u), 0.0)
        return w

    out: list[WarSpell] = []
    for name, sides, a, e, is_onset in wars(evs):
        kind = "onset" if is_onset else ("renewal" if "renewal" in name else "hook")
        how = how_of(name)
        w = gains(WarSpell(name, sides, a, e, kind, how, starts_onset.get(name, "")))
        if kind == "onset":
            x, y = sorted(sides)
            hit = (rows["t"] == a) & (rows["a"] == x) & (rows["b"] == y) & rows["started"]
            if hit.any():
                w.balance = float(rows["balance"][hit][0])
        out.append(w)
    # hooks: the Arab conquest (not logged as a war event by the border model)
    ac = ends.get(ARAB_CONQUEST.name)
    out.append(
        gains(
            WarSpell(
                ARAB_CONQUEST.name,
                frozenset(ARAB_CONQUEST.sides),
                ARAB_CONQUEST.start,
                ac[0] if ac is not None else ARAB_CONQUEST.end,
                "hook",
                how_of(ARAB_CONQUEST.name),
            )
        )
    )
    civil = []
    for ev in evs:
        s = str(ev.summary)
        if ev.kind == "secession" and " secede as " in s:
            rb = s.split(" secede as ", 1)[1].split(" ", 1)[0]
            ce = ends.get(f"civil war {rb}")  # its peace or its stop (review 2026-12-18)
            civil.append((rb, float(ev.t), ce[0] if ce else T1, ce is not None))
    trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ens.table(seed, "war_trace").to_pylist():
        trace[r["war"]].append(r)
    beliefs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ens.table(seed, "war_beliefs").to_pylist():
        beliefs[r["war"]].append(r)
    pol = ens.table(seed, "polity").select(["t", "polity"]).to_pydict()
    polities: dict[float, set[str]] = defaultdict(set)
    first_last: dict[str, tuple[float, float]] = {}
    for t, p in zip(pol["t"], pol["polity"], strict=True):
        polities[t].add(p)
        f, last = first_last.get(p, (t, t))
        first_last[p] = (min(f, t), max(last, t))
    return MemberData(
        seed,
        out,
        civil,
        dict(trace),
        dict(beliefs),
        rows,
        years,
        owner,
        controller,
        [],
        dict(polities),
        first_last,
        source,
        ambiguous,
        involved,
    )


# -- statistics --------------------------------------------------------------------------


def km(durations: Sequence[float], events: Sequence[bool], horizon: int) -> dict[str, Any]:
    """Kaplan-Meier survival S(k) and the discrete hazard h(k) = d_k / n_k for integer
    durations k = 1..horizon, with the numbers at risk."""
    d = np.asarray(durations, dtype=np.float64)
    e = np.asarray(events, dtype=bool)
    s, surv, haz, risk, deaths = 1.0, [], [], [], []
    for k in range(1, horizon + 1):
        n = int((d >= k).sum())
        dk = int(((d == k) & e).sum())
        h = dk / n if n else float("nan")
        if n:
            s *= 1.0 - h
        surv.append(s)
        haz.append(h)
        risk.append(n)
        deaths.append(dk)
    return {"survival": surv, "hazard": haz, "risk": risk, "deaths": deaths}


def quantiles(v: Sequence[float], q: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9)) -> list[float]:
    a = np.asarray([x for x in v if np.isfinite(x)], dtype=np.float64)
    return [float(x) for x in np.quantile(a, q)] if len(a) else [float("nan")] * len(q)


def hazard_trend(
    haz: Sequence[float], risk: Sequence[int], deaths: Sequence[int]
) -> dict[str, float]:
    """A logistic fit of the discrete hazard on the duration k (weighted by the numbers at
    risk): the slope per year, its SE (a rising hazard: slope > 0)."""
    k = np.arange(1, len(haz) + 1, dtype=np.float64)
    n = np.asarray(risk, dtype=np.float64)
    d = np.asarray(deaths, dtype=np.float64)
    keep = n > 0
    k, n, d = k[keep], n[keep], d[keep]
    beta = np.zeros(2)
    x = np.column_stack([np.ones_like(k), k])
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-(x @ beta)))
        w = n * p * (1 - p)
        grad = x.T @ (d - n * p)
        hess = x.T @ (x * w[:, None])
        step = np.linalg.solve(hess + 1e-9 * np.eye(2), grad)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    cov = np.linalg.inv(hess)
    return {"slope": float(beta[1]), "se": float(math.sqrt(cov[1, 1]))}


def boot_median(
    values_by_member: Sequence[float], k: int, rng: np.random.Generator, n: int = 4000
) -> float:
    v = np.asarray([x for x in values_by_member if np.isfinite(x)], dtype=np.float64)
    if len(v) < k:
        return float("nan")
    meds = [np.median(rng.choice(v, size=k, replace=False)) for _ in range(n)]
    return float(np.std(meds))


# -- the analyses ------------------------------------------------------------------------


def in_window(w: WarSpell) -> bool:
    return LO <= w.start < HI


def state_pair(s: frozenset[str]) -> bool:
    return not any(rebel(p) for p in s)


def spells(members: Sequence[MemberData]) -> dict[str, Any]:
    """War and peace spells of the state pairs in the main window (censored at 630)."""
    out: dict[str, Any] = {}
    tests: tuple[tuple[str, Callable[[frozenset[str]], bool]], ...] = (
        ("Rome-Persia", lambda s: s == RP),
        ("other state pairs", lambda s: s != RP),
    )
    for who, test in tests:
        dur: list[float] = []
        ev: list[bool] = []
        how: list[str] = []
        peace: list[float] = []
        peace_ev: list[bool] = []
        gaps0 = 0
        for m in members:
            by_pair: dict[frozenset[str], list[WarSpell]] = defaultdict(list)
            for w in m.wars:
                if state_pair(w.sides) and test(w.sides) and w.kind != "hook":
                    by_pair[w.sides].append(w)
            for pair, ws in by_pair.items():
                ws.sort(key=lambda w: w.start)
                for w in ws:
                    if not in_window(w):
                        continue
                    ended = w.end <= HI and w.how not in ("open",)
                    dur.append(min(w.end, HI) - w.start)
                    ev.append(ended)
                    how.append(w.how if ended else "open")
                # peace spells: from each war's end in the window to the pair's next war
                # (a stopped war leaves no peace: a side is gone, criteria Z-4)
                prev_end = [w.end for w in ws if w.how != "stopped"]
                if pair == RP:  # the spell from the last war before the branch
                    prev_end = [ROME_PERSIA_BEFORE[-1].end, *prev_end]
                for e in prev_end:
                    if not LO - 5 <= e < HI:
                        continue
                    nxt = [w.start for w in ws if w.start >= e]
                    later = min(nxt) if nxt else None
                    if later is not None and later < HI:
                        peace.append(later - e)
                        peace_ev.append(True)
                        gaps0 += later - e < 1
                    else:
                        peace.append(HI - e)
                        peace_ev.append(False)
        out[who] = {
            "wars": len(dur),
            "war_km": km(dur, ev, 40),
            "war_quantiles": quantiles([d for d, e in zip(dur, ev, strict=True) if e]),
            "war_durations": dur,
            "war_events": ev,
            "how": how,
            "peace_km": km(peace, peace_ev, 120),
            "peace_quantiles": quantiles([d for d, e in zip(peace, peace_ev, strict=True) if e]),
            "peace_spells": peace,
            "peace_events": peace_ev,
            "peace_gap_under_1": gaps0,
        }
        out[who]["war_trend"] = hazard_trend(
            out[who]["war_km"]["hazard"][:30],
            out[who]["war_km"]["risk"][:30],
            out[who]["war_km"]["deaths"][:30],
        )
        out[who]["peace_trend"] = hazard_trend(
            out[who]["peace_km"]["hazard"][:60],
            out[who]["peace_km"]["risk"][:60],
            out[who]["peace_km"]["deaths"][:60],
        )
    return out


def pairs(members: Sequence[MemberData]) -> dict[str, Any]:
    """Per state pair: wars, years at war, and the clustering of onsets (Fano factor of
    the counts in 33-year bins, the CV of the intervals between starts)."""
    stats: dict[frozenset[str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for m in members:
        by_pair: dict[frozenset[str], list[WarSpell]] = defaultdict(list)
        for w in m.wars:
            if state_pair(w.sides) and w.kind != "hook" and in_window(w):
                by_pair[w.sides].append(w)
        for pair, ws in by_pair.items():
            starts = sorted(w.start for w in ws)
            years = {y for w in ws for y in range(int(w.start), int(min(w.end, HI)))}
            counts = np.histogram(starts, bins=np.linspace(LO, HI, 11))[0]
            st = stats[pair]
            st["wars"].append(len(ws))
            st["share_at_war"].append(len(years) / (HI - LO))
            st["fano"].append(
                float(counts.var() / counts.mean()) if counts.mean() > 0 else float("nan")
            )
            gaps = np.diff(starts)
            st["cv"].append(float(gaps.std() / gaps.mean()) if len(gaps) > 2 else float("nan"))
            st["members"].append(1.0)
    rows: list[dict[str, Any]] = []
    for pair, st in stats.items():
        rows.append(
            {
                "pair": " - ".join(sorted(label(p) for p in pair)),
                "members_with_war": len(st["members"]) / len(members),
                "wars_median": float(np.median(st["wars"])),
                "wars_q": quantiles(st["wars"], (0.1, 0.9)),
                "share_at_war_median": float(np.median(st["share_at_war"])),
                "fano_median": float(np.nanmedian(st["fano"]))
                if np.isfinite(st["fano"]).any()
                else float("nan"),
                "cv_median": float(np.nanmedian(st["cv"]))
                if np.isfinite(st["cv"]).any()
                else float("nan"),
            }
        )
    rows.sort(key=lambda r: -(float(r["members_with_war"]) * float(r["wars_median"])))
    return {"pairs": rows}


def termination(members: Sequence[MemberData], sp: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    bins = ((1, 2), (3, 5), (6, 10), (11, 20), (21, 30))
    for who in ("Rome-Persia", "other state pairs"):
        d = sp[who]
        table = {}
        for lo, hi in bins:
            sel = [
                h
                for x, h, e in zip(d["war_durations"], d["how"], d["war_events"], strict=True)
                if e and lo <= x <= hi
            ]
            c = Counter(sel)
            table[f"{lo}-{hi}"] = {k: c[k] / len(sel) if sel else float("nan") for k in ENDS} | {
                "n": len(sel)
            }
        ended = [h for h, e in zip(d["how"], d["war_events"], strict=True) if e]
        c = Counter(ended)
        out[who] = {
            "by_duration": table,
            "all": {k: c[k] / len(ended) for k in ENDS} | {"n": len(ended)},
        }
    # civil wars
    lengths = [e - s for m in members for _, s, e, ok in m.civil if ok and LO <= s < HI]
    out["civil"] = {"n": len(lengths), "quantiles": quantiles(lengths)}
    return out


def trajectories(members: Sequence[MemberData]) -> dict[str, Any]:
    """Rome-Persia wars in the window, through war years: the score of the side that ends
    ahead (the side gaining units, else the final score's sign), both sides' material and
    political exhaustion, and the bargaining range (information form)."""
    series: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    examples = []
    for m in members:
        for w in m.wars:
            if w.sides != RP or not in_window(w) or w.name not in m.trace:
                continue
            rows = sorted(m.trace[w.name], key=lambda r: r["t"])
            final = rows[-1]["score"]
            a = rows[-1]["a"]
            gains = {p: n for p, n in w.moved.items()}
            win_a = (
                gains.get(a, 0) > gains.get(next(iter(w.sides - {a})), 0) if gains else final >= 0
            )
            sign = 1.0 if win_a else -1.0
            br = {r["t"]: r["range"] for r in m.beliefs.get(w.name, [])}
            for r in rows:
                k = int(r["t"] - w.start)
                series["score (ahead side)"][k].append(sign * r["score"])
                wa, la = (
                    (r["material_a"], r["material_b"])
                    if win_a
                    else (r["material_b"], r["material_a"])
                )
                pa, pb = (
                    (r["political_a"], r["political_b"])
                    if win_a
                    else (r["political_b"], r["political_a"])
                )
                series["material X, ahead"][k].append(wa)
                series["material X, behind"][k].append(la)
                series["political X, ahead"][k].append(pa)
                series["political X, behind"][k].append(pb)
                if r["t"] in br:
                    series["bargaining range"][k].append(br[r["t"]])
            examples.append((m.seed, w, rows, sign, br))
    summary = {
        name: {
            str(k): [*quantiles(v, (0.1, 0.5, 0.9)), len(v)]
            for k, v in sorted(s.items())
            if len(v) >= 20
        }
        for name, s in series.items()
    }
    return {"summary": summary, "examples": examples}


def outcomes(members: Sequence[MemberData]) -> dict[str, Any]:
    units, people, win_vs_balance, init_wins = [], [], [], []
    for m in members:
        for w in m.wars:
            if w.sides != RP or not in_window(w) or w.end > HI:
                continue
            total = sum(w.moved.values())
            units.append(total)
            people.append(sum(w.people.values()) / 1e3)
            if w.moved and math.isfinite(w.balance):
                a = sorted(w.sides)[0]
                other = sorted(w.sides)[1]
                net = w.moved.get(a, 0) - w.moved.get(other, 0)
                if net != 0:
                    win_vs_balance.append((w.balance, net > 0))
            if w.initiator and w.moved:
                other = next(iter(w.sides - {w.initiator}))
                net = w.moved.get(w.initiator, 0) - w.moved.get(other, 0)
                if net != 0:
                    init_wins.append(net > 0)
    return {
        "units_q": quantiles(units),
        "units_zero_share": float(np.mean(np.asarray(units) == 0)) if units else float("nan"),
        "people_q": quantiles(people),
        "units": units,
        "people": people,
        "win_vs_balance": win_vs_balance,
        "initiator_wins": float(np.mean(init_wins)) if init_wins else float("nan"),
        "initiator_n": len(init_wins),
    }


def polities(members: Sequence[MemberData], codes: Mapping[str, int]) -> dict[str, Any]:
    years = members[0].years
    states, rebels = [], []
    for m in members:
        states.append(
            [sum(not rebel(p) and p != "polity:none" for p in m.polities.get(t, ())) for t in years]
        )
        rebels.append([sum(rebel(p) for p in m.polities.get(t, ())) for t in years])
    life_rebel = [
        last - first + 1
        for m in members
        for p, (first, last) in m.first_last.items()
        if rebel(p) and LO <= first < HI
    ]
    churn_owner = np.array([(m.owner[1:] != m.owner[:-1]).sum(axis=1) for m in members])
    churn_ctrl = np.array([(m.controller[1:] != m.controller[:-1]).sum(axis=1) for m in members])
    survive = {}
    for p in MAJOR:
        c = codes.get(p)
        survive[p] = (
            [float(np.mean([(m.owner[i] == c).any() for m in members])) for i in range(len(years))]
            if c is not None
            else [0.0] * len(years)
        )
    return {
        "years": years.tolist(),
        "states": np.array(states),
        "rebels": np.array(rebels),
        "rebel_lifetimes": life_rebel,
        "churn_owner": churn_owner,
        "churn_controller": churn_ctrl,
        "survival": survive,
    }


def onset_terms(members: Sequence[MemberData]) -> dict[str, Any]:
    """The realised contributions of the terms to ln h (pairs at peace, 300-630)."""
    p = BorderModelParams(**ONSET_PARAMS)

    def f(x: Any) -> float:
        return float(x)

    h0, l0, alpha, lcap = (
        f(p.onset_hazard),
        f(p.onset_length),
        f(p.onset_length_exponent),
        f(p.onset_length_cap),
    )
    comp: dict[str, list[np.ndarray]] = defaultdict(list)
    logh, started, rp_flag, renew, pair_id = [], [], [], [], []
    for m in members:
        r = m.onset_rows
        sel = (r["t"] >= LO) & (r["t"] < HI) & (r["hazard"] > 0)
        if not sel.any():
            continue
        g = {k: v[sel] for k, v in r.items()}
        comp["length"].append(alpha * np.log(np.minimum(g["length_km"] * 1e3 / l0, lcap)))
        comp["parity"].append(-f(p.onset_parity) * np.abs(2 * g["balance"] - 1))
        comp["shift"].append(f(p.onset_shift) * np.abs(g["shift"]))
        comp["rivalry"].append(f(p.onset_rivalry) * g["rivalry"])
        comp["claims"].append(f(p.onset_claims) * np.maximum(g["claims_a"], g["claims_b"]))
        comp["weakness"].append(f(p.onset_weakness) * (g["weakness_a"] + g["weakness_b"]))
        comp["food"].append(f(p.onset_food) * np.maximum(g["food_a"], g["food_b"]))
        comp["steppe"].append(f(p.onset_steppe) * g["steppe"])
        comp["fitness"].append(np.log(np.maximum(g["fitness_a"], g["fitness_b"])))
        logh.append(np.log(g["hazard"]))
        started.append(g["started"].astype(bool))
        rp_flag.append(((g["a"] == ROME) & (g["b"] == SAS)) | ((g["a"] == SAS) & (g["b"] == ROME)))
        renew.append(g["renewal_hazard"])
        pair_id.append(np.array([f"{a}|{b}" for a, b in zip(g["a"], g["b"], strict=True)]))
    c = {k: np.concatenate(v) for k, v in comp.items()}
    lh = np.concatenate(logh)
    st = np.concatenate(started)
    rp = np.concatenate(rp_flag)
    rn = np.concatenate(renew)
    pid = np.concatenate(pair_id)
    recon = math.log(h0) + sum(c.values())
    out: dict[str, Any] = {
        "rows": len(lh),
        "reconstruction_max_error": float(np.abs(recon - lh).max()),
        "onsets": int(st.sum()),
    }
    for who, sel in (("all pairs", np.ones_like(st)), ("Rome-Persia", rp), ("other pairs", ~rp)):
        v = float(lh[sel].var())
        shares = {
            k: float(np.cov(x[sel], lh[sel])[0, 1] / v) if v > 0 else float("nan")
            for k, x in c.items()
        }
        sd = {k: float(x[sel].std()) for k, x in c.items()}
        mean = {k: float(x[sel].mean()) for k, x in c.items()}
        lift = {
            k: float(x[sel & st].mean() - x[sel].mean()) if (sel & st).any() else float("nan")
            for k, x in c.items()
        }
        # between pairs (the pair's mean) versus within a pair over time
        between = {}
        for k, x in c.items():
            xs, ps = x[sel], pid[sel]
            means = {q: xs[ps == q].mean() for q in np.unique(ps)}
            mu = np.array([means[q] for q in ps])
            tot = xs.var()
            between[k] = float(mu.var() / tot) if tot > 0 else float("nan")
        out[who] = {
            "var_logh": v,
            "share_of_variance": shares,
            "sd": sd,
            "mean": mean,
            "lift_at_onset": lift,
            "between_pair_share": between,
            "rows": int(sel.sum()),
            "onsets": int((sel & st).sum()),
            "renewal_hazard_mean": float(rn[sel].mean()),
            "onset_hazard_mean": float(np.exp(lh[sel]).mean()),
        }
    # calibration: predicted yearly probability against the realised onset rate
    pr = 1 - np.exp(-np.exp(lh))
    edges = np.quantile(pr, np.linspace(0, 1, 11))
    cal = []
    for lo, hi in itertools.pairwise(edges):
        s = (pr >= lo) & (pr <= hi)
        cal.append((float(pr[s].mean()), float(st[s].mean()), int(s.sum())))
    out["calibration"] = cal
    out["components"] = c
    out["logh"] = lh
    out["rp"] = rp
    return out


def member_metrics(
    members: Sequence[MemberData],
    tl600: Mapping[str, str],
    units: list[str],
    area: np.ndarray,
    codes: Mapping[str, int],
) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    sas = codes.get(SAS)
    tl = np.array([tl600.get(u) == SAS for u in units])
    for m in members:
        rp = sorted((w for w in m.wars if w.sides == RP), key=lambda w: w.start)
        win = [w for w in rp if in_window(w)]
        years = {y for w in win for y in range(int(w.start), int(min(w.end, HI)))}
        ended = [w for w in win if w.end <= HI and w.how != "open"]
        gaps = [b.start - a.end for a, b in itertools.pairwise(rp) if LO <= b.start < HI]
        out["Rome-Persia wars"].append(len(win))
        out["Rome-Persia war-years"].append(len(years))
        out["war length (median)"].append(
            float(np.median([w.end - w.start for w in ended])) if ended else float("nan")
        )
        out["peace length (median)"].append(float(np.median(gaps)) if gaps else float("nan"))
        out["collapse share"].append(
            sum(w.how == "collapse" for w in ended) / len(ended) if ended else float("nan")
        )
        out["cap share"].append(
            sum(w.how == "cap" for w in ended) / len(ended) if ended else float("nan")
        )
        mine = m.owner[int(600 - T0)] == sas
        inter = area[mine & tl].sum()
        union = area[mine | tl].sum()
        out["Sasanian IoU 600"].append(float(inter / union) if union > 0 else float("nan"))
        civil = [c for c in m.civil if LO <= c[1] < HI]
        out["civil wars"].append(len(civil))
    return dict(out)


def divergence(members: Sequence[MemberData], area: np.ndarray, land: np.ndarray) -> dict[str, Any]:
    """The mean area share of land units whose owner differs between two members, by
    year (all pairs of members, or a sample of 300 pairs)."""
    rng = np.random.default_rng(0)
    pairs_ = list(itertools.combinations(range(len(members)), 2))
    if len(pairs_) > 300:
        pairs_ = [pairs_[i] for i in rng.choice(len(pairs_), 300, replace=False)]
    w = area * land
    w = w / w.sum()
    years = members[0].years
    d = np.zeros(len(years))
    for i, j in pairs_:
        d += ((members[i].owner != members[j].owner) * w).sum(axis=1)
    return {"years": years.tolist(), "owner_disagreement": (d / len(pairs_)).tolist()}


def icc(groups: Sequence[Sequence[float]]) -> float:
    """The share of the variance between the group (member) means: one-way ANOVA."""
    gs = [np.asarray(g, dtype=np.float64) for g in groups if len(g) > 1]
    if not gs:
        return float("nan")
    allv = np.concatenate(gs)
    grand = allv.mean()
    k, n = len(gs), len(allv)
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in gs)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in gs)
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - sum(len(g) ** 2 for g in gs) / n) / (k - 1)
    s2b = max(0.0, (msb - msw) / n0)
    return float(s2b / (s2b + msw))


def stationarity(members: Sequence[MemberData]) -> dict[str, Any]:
    """Statistics per 50-year window of the main window (and 630-700 apart, boundary-forced):
    member means, so a bootstrap over members gives the uncertainty."""
    rows: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    windows = (*WINDOWS, (630, 700))
    for m in members:
        for lo, hi in windows:
            key = f"{lo}-{hi}"
            ws = [w for w in m.wars if w.sides == RP and lo <= w.start < hi and w.kind != "hook"]
            ended = [w for w in ws if w.how != "open" and w.end <= (HI if hi <= HI else T1)]
            years = {
                y
                for w in m.wars
                if w.sides == RP
                for y in range(int(w.start), int(w.end))
                if lo <= y < hi
            }
            all_state = [
                w for w in m.wars if state_pair(w.sides) and lo <= w.start < hi and w.kind != "hook"
            ]
            r = m.onset_rows
            sel = (r["t"] >= lo) & (r["t"] < hi)
            civil = [c for c in m.civil if lo <= c[1] < hi]
            span = hi - lo
            rows[key]["RP war starts per century"].append(100 * len(ws) / span)
            rows[key]["RP share of years at war"].append(len(years) / span)
            rows[key]["RP war length (mean, wars ended by 630)"].append(
                float(np.mean([w.end - w.start for w in ended])) if ended else float("nan")
            )
            rows[key]["RP collapse share"].append(
                sum(w.how == "collapse" for w in ended) / len(ended) if ended else float("nan")
            )
            rows[key]["state-pair war starts per century"].append(100 * len(all_state) / span)
            rows[key]["mean onset hazard (pairs at peace)"].append(
                float(r["hazard"][sel].mean()) if sel.any() else float("nan")
            )
            rows[key]["civil wars per century"].append(100 * len(civil) / span)
    rng = np.random.default_rng(1)
    out: dict[str, Any] = {}
    for key, stats in rows.items():
        out[key] = {}
        for name, v in stats.items():
            a = np.asarray([x for x in v if np.isfinite(x)])
            if not len(a):
                out[key][name] = [float("nan")] * 3
                continue
            boots = [rng.choice(a, len(a)).mean() for _ in range(1000)]
            out[key][name] = [float(a.mean()), *np.quantile(boots, [0.05, 0.95]).tolist()]
    return out


def post630(members: Sequence[MemberData], codes: Mapping[str, int]) -> dict[str, Any]:
    ras = codes.get(RASHIDUN)
    sas = codes.get(SAS)
    wars_r, units_r, sas_alive = [], [], []
    for m in members:
        for w in m.wars:
            if RASHIDUN in w.sides:
                wars_r.append(
                    (
                        w.kind,
                        w.end - w.start,
                        w.how,
                        sum(w.moved.values()),
                        w.moved.get(RASHIDUN, 0),
                    )
                )
        units_r.append(
            [
                (int((m.owner[i] == ras).sum()) if ras is not None else 0)
                for i in range(len(m.years))
            ]
        )
        sas_alive.append([bool((m.owner[i] == sas).any()) for i in range(len(m.years))])
    kinds = Counter(k for k, *_ in wars_r)
    hows = Counter(h for _, _, h, *_ in wars_r)
    return {
        "rashidun_wars": len(wars_r),
        "per_member": len(wars_r) / len(members),
        "kinds": dict(kinds),
        "ends": dict(hows),
        "durations_q": quantiles([d for _, d, *_ in wars_r]),
        "units_moved_total": int(sum(x[3] for x in wars_r)),
        "units_to_rashidun": int(sum(x[4] for x in wars_r)),
        "rashidun_units_max_any_member": int(np.max(units_r)),
        "sasanian_alive_700": float(np.mean([s[-1] for s in sas_alive])),
        "sasanian_alive_660": float(np.mean([s[int(660 - T0)] for s in sas_alive])),
    }


# -- the evaluation criteria v1 (docs/evaluation-criteria.md §2, §4) ---------------------------


def regional_criteria(
    ens: Ensemble,
    members: Sequence[MemberData],
    h: Any,
    units: list[str],
    land: np.ndarray,
    codes: Mapping[str, int],
) -> dict[str, Any]:
    """The criteria of a regional run (``ModelledOnset``, 300-630): Z-1 (water units held),
    Z-2 (the camps' land contact the year before each onset and renewal, with the scenario's
    clients and gateways: Rome from the branch through its units of 300, the Rashidun from
    the Arab conquest through their entry units), Z-3 (polities without a unit for more
    than a year, the gateways apart), Z-4 (a stopped war or a gone side counted after the
    stop), L-1-L-3 (未判定: the history is 要確認; the members' distributions), L-4 (D) and
    L-5. Per ID the values per member, the members in range and the judgment."""
    col = {u: k for k, u in enumerate(units)}
    adj = h.units.adjacency()
    pairs = sorted(
        {
            (min(col[str(a)], col[str(b)]), max(col[str(a)], col[str(b)]))
            for a in adj
            for b in adj[a]
        }
    )
    ia = np.array([p[0] for p in pairs], dtype=np.intp)
    ib = np.array([p[1] for p in pairs], dtype=np.intp)
    water = ~land.astype(bool)
    relations = [
        (str(r.a), str(r.b), float(r.start), float(r.end) if r.end is not None else math.inf)
        for r in CLIENTS
    ]
    gateways = {
        ROME: (
            LO,
            np.array([col[str(u)] for u in units_at(h.timeline, ROME_ID, LO)], dtype=np.intp),
        ),
        RASHIDUN: (
            ARAB_CONQUEST.start,
            np.array([col[str(u)] for u in entry_units(h.timeline, RASHIDUN_ID)], dtype=np.intp),
        ),
    }
    none = codes.get(str(UNOWNED), -1)
    names = {c: p for p, c in codes.items()}
    seeds = [m.seed for m in members]
    z1, z3, z4 = [], [], []
    z3_rows = z4_stops = z4_agg = 0
    rows: list[tuple[int, cr.WarStart, str]] = []
    l1, l2, l3, l4 = [], [], [], []
    l5: dict[str, list[float]] = defaultdict(list)
    for m in members:
        evs = list(ens.events(m.seed).events)
        held = ((m.owner != none) | (m.controller != none)).any(axis=0)
        z1.append(int((held & water).sum()))
        # Z-3: the model's polities (after the branch) holding no unit, more than a year
        bad = 0
        run: dict[str, int] = defaultdict(int)
        for i, t in enumerate(m.years):
            if t <= LO:
                continue
            have = {names[c] for c in np.unique(m.owner[i]).tolist()} | {
                names[c] for c in np.unique(m.controller[i]).tolist()
            }
            for p in m.polities.get(float(t), ()):
                if p in gateways or p == str(UNOWNED):
                    continue
                if p in have:
                    run[p] = 0
                    continue
                z3_rows += 1
                run[p] += 1
                bad += run[p] == 2
        z3.append(bad)
        # Z-4
        ends = war_ends(evs)
        stops = {n: (t, ev) for n, (t, why, ev) in ends.items() if why == "stopped"}
        n_bad = 0
        for n, (ts, ev) in stops.items():
            gone = str(ev.summary).split(" stops: ", 1)[1].split(" is no polity", 1)[0].split(", ")
            for e in evs:
                if e.t <= ts or e.kind not in ("war", "treaty"):
                    continue
                own = (
                    e.kind == "treaty"
                    and str(e.summary).split("peace ending ", 1)[-1].split(": ", 1)[0] == n
                )
                if own or any(g in str(e.region).split("|") for g in gone):
                    n_bad += 1
        agg = sum(1 for w in m.wars if w.name in stops and w.end != stops[w.name][0])
        agg += sum(
            1
            for rb, _, e, _ in m.civil
            if f"civil war {rb}" in stops and e != stops[f"civil war {rb}"][0]
        )
        z4_stops += len(stops)
        z4_agg += agg
        z4.append(n_bad + agg)
        # Z-2
        for w in cr.war_starts(evs, lambda ev, k: getattr(ev, k)):
            heads = cr.heads_at(codes, relations, w.t)
            ca = {codes[p] for p in cr.camp(w.a, heads) if p in codes}
            cb = {codes[p] for p in cr.camp(w.b, heads) if p in codes}
            entries = {}
            for key, side, other in (("a", w.a, cb), ("b", w.b, ca)):
                g = heads.get(side, side)
                if g in gateways and w.t >= gateways[g][0] - 1e-9:
                    entries[key] = (gateways[g][1], other)
            row = m.controller[int(w.t - T0) - 1]
            rows.append((m.seed, w, cr.contact(row, ca, cb, ia, ib, water=water, entries=entries)))
        # L-1-L-5
        rp = [w for w in m.wars if w.sides == RP and in_window(w)]
        l1.append(float(len(rp)))
        l2.append(
            len({y for w in rp for y in range(int(w.start), int(max(min(w.end, HI), w.start + 1)))})
            / (HI - LO)
        )
        l3.append(max((min(w.end, HI) - w.start for w in rp), default=0.0))
        i630 = int(630 - T0)
        sas, rome = codes.get(SAS, -2), codes.get(ROME, -2)
        l4.append(
            float(
                int((m.owner[i630] == sas).sum()) > cr.SURVIVOR_UNITS
                and int((m.owner[i630] == rome).sum()) > cr.SURVIVOR_UNITS
            )
        )
        ended = [
            w.end - w.start for w in m.wars if w.kind != "hook" and in_window(w) and w.how != "open"
        ]
        l5["L-5 1y"].append(float(np.mean(np.array(ended) <= 1)) if ended else math.nan)
        l5["L-5 cap"].append(
            float(np.mean(np.array(ended) >= cr.CAP_YEARS - 1e-9)) if ended else math.nan
        )
    crit: dict[str, Any] = {}
    crit["Z-1"] = cr.criterion("Z-1", {"water units": cr.judge_z(z1)})
    z2 = cr.audit_summary(rows, seeds)
    crit["Z-2"] = cr.criterion(
        "Z-2",
        {"no land contact": z2["judgment"]},
        audit={k: v for k, v in z2.items() if k != "judgment"},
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
    why = "the historical value is not fixed (要確認, §6 1): the members' distribution only"
    crit["L-1"] = cr.criterion("L-1", {"L-1": cr.undecided(why, **cr.spread(l1))})
    crit["L-2"] = cr.criterion("L-2", {"L-2": cr.undecided(why, **cr.spread(l2))})
    crit["L-3"] = cr.criterion("L-3", {"L-3": cr.undecided(why, **cr.spread(l3))})
    crit["L-4"] = cr.criterion(
        "L-4", {}, both_survive_630_share=float(np.mean(l4)), members=len(l4)
    )
    crit["L-5"] = cr.criterion("L-5", {k: cr.judge_r(v, cr.RANGES[k]) for k, v in l5.items()})
    return {"members": len(members), "seeds": seeds, "criteria": crit}


# -- figures -----------------------------------------------------------------------------


def _save(fig: Any, figs: Path, name: str) -> Path:
    path = figs / f"{FIG_PREFIX}_{name}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def fig_spells(sp: Mapping[str, Any], figs: Path, kind: str) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    horizon = 40 if kind == "war" else 120
    for who, col in (("Rome-Persia", "#8e44ad"), ("other state pairs", "#16a085")):
        d = sp[who]
        dur = np.asarray(d[f"{kind}_durations" if kind == "war" else "peace_spells"])
        ev = np.asarray(d[f"{kind}_events"])
        axes[0].hist(
            dur[ev],
            bins=np.arange(0.5, horizon + 1.5, 1 if kind == "war" else 3),
            alpha=0.55,
            color=col,
            label=f"{who} (n={int(ev.sum())} ended, {int((~ev).sum())} censored)",
            density=True,
        )
        k = d[f"{kind}_km"]
        x = np.arange(1, horizon + 1)
        axes[1].step(x, k["survival"], where="post", color=col, label=who)
        h = np.asarray(k["hazard"], dtype=np.float64)
        risk = np.asarray(k["risk"])
        ok = risk >= 15
        se = np.sqrt(np.where(ok, h * (1 - h) / np.maximum(risk, 1), np.nan))
        axes[2].errorbar(
            x[ok],
            h[ok],
            yerr=se[ok],
            fmt="o-",
            ms=3,
            color=col,
            lw=1,
            label=(
                f"{who}: logit slope {d[f'{kind}_trend']['slope']:+.3f}"
                f"±{d[f'{kind}_trend']['se']:.3f}/yr"
            ),
        )
    if kind == "war":
        axes[0].axvline(30, color="k", ls=":", lw=1)
        axes[0].text(30.3, axes[0].get_ylim()[1] * 0.9, "30-yr cap", fontsize=8)
    axes[0].set_xlabel(f"{kind} length (years)")
    axes[0].set_ylabel("density (ended spells)")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("years")
    axes[1].set_ylabel("Kaplan-Meier survival")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    axes[2].set_xlabel(f"{kind} year k")
    axes[2].set_ylabel(
        f"empirical hazard of {'peace' if kind == 'war' else 'war'} in year k (at risk >= 15)"
    )
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    what = (
        "war spells (start 300-630, censored at 630)"
        if kind == "war"
        else "peace spells of a pair: end of a war to the pair's next war (censored at 630)"
    )
    fig.suptitle(f"ModelledOnset, 64 members: {what}", fontsize=11)
    return _save(fig, figs, f"{kind}_spells")


def fig_pairs(pr: Mapping[str, Any], figs: Path) -> Path:
    rows = [r for r in pr["pairs"] if r["members_with_war"] >= 0.25][:14]
    fig, axes = plt.subplots(
        1, 4, figsize=(17, 0.38 * len(rows) + 2), layout="constrained", sharey=True
    )
    y = np.arange(len(rows))[::-1]
    names = [r["pair"] for r in rows]
    axes[0].barh(y, [r["members_with_war"] for r in rows], color="#7f8c8d")
    axes[0].set_title("share of members with a war", fontsize=9)
    axes[1].barh(y, [r["wars_median"] for r in rows], color="#8e44ad")
    for yy, r in zip(y, rows, strict=True):
        axes[1].plot(r["wars_q"], [yy, yy], color="k", lw=1)
    axes[1].set_title("wars 300-630 (median, 10-90 %), members with one", fontsize=9)
    axes[2].barh(y, [r["share_at_war_median"] for r in rows], color="#c0392b")
    axes[2].set_title("share of years at war (median)", fontsize=9)
    axes[3].barh(
        y - 0.2,
        [r["fano_median"] for r in rows],
        height=0.4,
        color="#2980b9",
        label="Fano (33-yr bins)",
    )
    axes[3].barh(
        y + 0.2,
        [r["cv_median"] for r in rows],
        height=0.4,
        color="#f39c12",
        label="CV of intervals",
    )
    axes[3].axvline(1.0, color="k", ls=":", lw=1)
    axes[3].set_title("clustering (Poisson: 1)", fontsize=9)
    axes[3].legend(fontsize=8)
    axes[0].set_yticks(y, names, fontsize=8)
    fig.suptitle("state pairs (no rebels), ModelledOnset 64 members, 300-630", fontsize=11)
    return _save(fig, figs, "pairs")


def fig_termination(tm: Mapping[str, Any], figs: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained")
    for ax, who in zip(axes, ("Rome-Persia", "other state pairs"), strict=True):
        tab = tm[who]["by_duration"]
        keys = list(tab)
        bottom = np.zeros(len(keys))
        for e in ENDS[:-1]:
            v = np.array([tab[k][e] for k in keys])
            ax.bar(keys, v, bottom=bottom, color=END_COLOURS[e], label=e)
            bottom += np.nan_to_num(v)
        for i, k in enumerate(keys):
            ax.text(i, 1.01, f"n={tab[k]['n']}", ha="center", fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("war length (years)")
        ax.set_ylabel("share of the ended wars")
        al = tm[who]["all"]
        ax.set_title(
            f"{who}: all {al['n']} ended wars: "
            + ", ".join(f"{e} {al[e]:.2f}" for e in ENDS[:-1] if al[e] > 0),
            fontsize=9,
        )
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(
        "how wars end, by length (information: beliefs agree without the costs; costs: the costs "
        "open the range; cap: 30 years)",
        fontsize=10,
    )
    return _save(fig, figs, "termination")


def fig_trajectories(tr: Mapping[str, Any], figs: Path) -> Path:
    s = tr["summary"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4), layout="constrained")

    def band(ax: Any, name: str, col: str) -> None:
        if name not in s:
            return
        ks = np.array([int(k) for k in s[name]])
        q = np.array([s[name][str(k)][:3] for k in ks])
        ax.fill_between(ks, q[:, 0], q[:, 2], color=col, alpha=0.2)
        ax.plot(ks, q[:, 1], color=col, label=name)

    band(axes[0], "score (ahead side)", "#8e44ad")
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_title("war score of the side that ends ahead\n(median, 10-90 %)", fontsize=9)
    for name, col in (("material X, ahead", "#27ae60"), ("material X, behind", "#c0392b")):
        band(axes[1], name, col)
    axes[1].axhline(0.9, color="k", ls=":", lw=1)
    axes[1].set_title("material exhaustion (collapse at 0.9)", fontsize=9)
    for name, col in (("political X, ahead", "#27ae60"), ("political X, behind", "#c0392b")):
        band(axes[2], name, col)
    axes[2].set_title("political weariness of the war", fontsize=9)
    band(axes[3], "bargaining range", "#2980b9")
    axes[3].axhline(0, color="k", lw=0.6)
    axes[3].set_title("bargaining range (peace possible when >= 0)", fontsize=9)
    # extremes: the longest war and the war with the largest material X
    ex = tr["examples"]
    if ex:
        longest = max(ex, key=lambda e: e[1].end - e[1].start)
        worst = max(ex, key=lambda e: max(max(r["material_a"], r["material_b"]) for r in e[2]))
        for (seed, w, rows, sign, br), ls in ((longest, "--"), (worst, ":")):
            ks = [r["t"] - w.start for r in rows]
            lab = f"seed {seed} {w.name[:22]} ({w.how})"
            axes[0].plot(ks, [sign * r["score"] for r in rows], "k" + ls, lw=1, label=lab)
            axes[1].plot(ks, [max(r["material_a"], r["material_b"]) for r in rows], "k" + ls, lw=1)
            axes[2].plot(
                ks, [max(r["political_a"], r["political_b"]) for r in rows], "k" + ls, lw=1
            )
            axes[3].plot([t - w.start for t in br], list(br.values()), "k" + ls, lw=1)
    for ax in axes:
        ax.set_xlabel("war year")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(
        "Rome-Persia wars 300-630 through their years (bands: members' wars; black: the longest "
        "war, and the war reaching the largest material exhaustion)",
        fontsize=10,
    )
    return _save(fig, figs, "trajectories")


def fig_outcomes(oc: Mapping[str, Any], po: Mapping[str, Any], figs: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.6), layout="constrained")
    ax = axes[0, 0]
    ax.hist(oc["units"], bins=np.arange(-0.5, max(oc["units"] + [1]) + 1.5), color="#8e44ad")
    ax.set_xlabel("units changing owner at the peace (Rome-Persia, 300-630)")
    ax.set_title(
        f"median {oc['units_q'][2]:.0f}, 90 % {oc['units_q'][4]:.0f}; "
        f"none: {oc['units_zero_share']:.2f}",
        fontsize=9,
    )
    ax = axes[0, 1]
    v = np.asarray(oc["people"])
    ax.hist(v[v > 0], bins=30, color="#16a085")
    ax.set_xlabel("population of those units (thousands), wars ceding any")
    ax = axes[0, 2]
    wb = oc["win_vs_balance"]
    if wb:
        pi = np.array([x[0] for x in wb])
        won = np.array([x[1] for x in wb], dtype=float)
        edges = np.quantile(pi, np.linspace(0, 1, 7))
        mids, rate, n = [], [], []
        for lo, hi in itertools.pairwise(edges):
            s = (pi >= lo) & (pi <= hi)
            mids.append(pi[s].mean())
            rate.append(won[s].mean())
            n.append(s.sum())
        ax.plot(mids, rate, "o-", color="#c0392b")
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set_xlabel("contest chance pi of side a at the onset")
        ax.set_ylabel("share of wars side a gains units")
        ax.set_title(
            f"winner vs relative strength (n={len(wb)}); the initiator gains in "
            f"{oc['initiator_wins']:.2f} of {oc['initiator_n']}",
            fontsize=9,
        )
    years = np.asarray(po["years"])
    ax = axes[1, 0]
    for arr, col, lab in (
        (po["states"], "#2c3e50", "states"),
        (po["rebels"], "#e67e22", "rebel polities"),
    ):
        q = np.quantile(arr, [0.1, 0.5, 0.9], axis=0)
        ax.fill_between(years, q[0], q[2], color=col, alpha=0.2)
        ax.plot(years, q[1], color=col, label=lab)
    ax.axvline(LO, color="k", ls="--", lw=0.8)
    ax.axvspan(633, 652, color="#27ae60", alpha=0.12, label="Arab conquest hook")
    ax.set_title("polities alive (median, 10-90 %)", fontsize=9)
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for arr, col, lab in (
        (po["churn_owner"], "#2c3e50", "owner changes"),
        (po["churn_controller"], "#e67e22", "controller changes"),
    ):
        ax.plot(years[1:], arr.mean(axis=0), color=col, lw=0.8, label=f"{lab} (member mean)")
    ax.axvline(LO, color="k", ls="--", lw=0.8)
    ax.axvspan(633, 652, color="#27ae60", alpha=0.12)
    ax.set_ylabel("units a year")
    ax.set_title("border churn", fontsize=9)
    ax.legend(fontsize=8)
    ax = axes[1, 2]
    for p, v in po["survival"].items():
        ax.plot(years, v, label=label(p))
    ax.axvline(LO, color="k", ls="--", lw=0.8)
    ax.axvspan(633, 652, color="#27ae60", alpha=0.12)
    ax.set_title("share of members where the polity owns a unit", fontsize=9)
    ax.legend(fontsize=8)
    fig.suptitle(
        "outcomes, ModelledOnset 64 members (rebel polity lifetimes, 300-630: median "
        f"{np.median(po['rebel_lifetimes']):.0f} yr)",
        fontsize=11,
    )
    return _save(fig, figs, "outcomes")


def fig_onset(on: Mapping[str, Any], figs: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), layout="constrained")
    names = list(on["components"])
    x = np.arange(len(names))
    for k, (who, col) in enumerate((("Rome-Persia", "#8e44ad"), ("other pairs", "#16a085"))):
        sh = [on[who]["share_of_variance"][n] for n in names]
        axes[0].bar(
            x + (k - 0.5) * 0.4,
            sh,
            width=0.4,
            color=col,
            label=f"{who} (var ln h {on[who]['var_logh']:.2f})",
        )
    axes[0].set_xticks(x, names, rotation=30, fontsize=8)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_title("share of the variance of ln h: cov(term, ln h) / var(ln h)", fontsize=9)
    axes[0].legend(fontsize=8)
    c = on["components"]
    data = [c[n] for n in names]
    axes[1].boxplot(data, tick_labels=names, showfliers=False, widths=0.5)
    axes[1].tick_params(axis="x", rotation=30, labelsize=8)
    axes[1].set_title(
        "realised term values (contribution to ln h), pair-years at peace", fontsize=9
    )
    axes[1].axhline(0, color="k", lw=0.6)
    cal = on["calibration"]
    axes[2].loglog([a for a, _, _ in cal], [max(b, 1e-5) for _, b, _ in cal], "o-")
    lim = [min(a for a, _, _ in cal) * 0.7, max(a for a, _, _ in cal) * 1.5]
    axes[2].plot(lim, lim, "k:", lw=1)
    axes[2].set_xlabel("onset probability a year (deciles)")
    axes[2].set_ylabel("realised onsets a pair-year")
    axes[2].set_title(f"calibration ({on['onsets']} onsets in {on['rows']} pair-years)", fontsize=9)
    fig.suptitle(
        "onset hazard terms, pairs at peace 300-630 (ln h = ln h0 + sum of the terms)", fontsize=11
    )
    return _save(fig, figs, "onset")


def fig_ensemble(
    mm: Mapping[str, list[float]],
    boot8: Mapping[str, float],
    dv: Mapping[str, Any],
    iccs: Mapping[str, float],
    figs: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), layout="constrained")
    years = np.asarray(dv["years"])
    axes[0].plot(years, dv["owner_disagreement"], color="#2c3e50")
    axes[0].axvline(LO, color="k", ls="--", lw=0.8)
    axes[0].axvspan(
        633,
        652,
        color="#27ae60",
        alpha=0.15,
        label="Rashidun enters 633, Arab conquest hook 633-652",
    )
    axes[0].set_ylabel("land area share with a different owner")
    axes[0].set_title(
        "divergence of two members (mean over pairs of members)\n"
        "Rome's external strength acts in every year after 300",
        fontsize=9,
    )
    axes[0].legend(fontsize=8)
    names = list(mm)
    z = []
    for n in names:
        v = np.asarray([x for x in mm[n] if np.isfinite(x)])
        med = np.median(v)
        sd = v.std()
        z.append((n, med, sd, boot8[n]))
    y = np.arange(len(z))[::-1]
    axes[1].barh(
        y + 0.2,
        [b / s if s else np.nan for _, _, s, b in z],
        height=0.4,
        color="#c0392b",
        label="SD of an 8-member median / SD across members",
    )
    axes[1].barh(
        y - 0.2,
        [b / abs(m) if m else np.nan for _, m, _, b in z],
        height=0.4,
        color="#2980b9",
        label="SD of an 8-member median / |64-member median|",
    )
    axes[1].set_yticks(y, [n for n, *_ in z], fontsize=8)
    axes[1].legend(fontsize=8)
    axes[1].set_title("how much an 8-member median moves", fontsize=9)
    keys = list(iccs)
    axes[2].bar(keys, [iccs[k] for k in keys], color="#7f8c8d")
    axes[2].set_ylim(0, 1)
    axes[2].tick_params(axis="x", rotation=20, labelsize=8)
    axes[2].set_title("between-member share of the variance (ICC)", fontsize=9)
    fig.suptitle("ensemble structure, ModelledOnset 64 members", fontsize=11)
    return _save(fig, figs, "ensemble")


def fig_stationarity(stn: Mapping[str, Any], figs: Path) -> Path:
    keys = list(next(iter(stn.values())))
    fig, axes = plt.subplots(2, 4, figsize=(19, 7.6), layout="constrained")
    wins = list(stn)
    for ax, k in zip(axes.flat, keys, strict=False):
        mid = [(int(w.split("-")[0]) + int(w.split("-")[1])) / 2 for w in wins]
        v = np.array([stn[w][k] for w in wins])
        main = np.array([int(w.split("-")[0]) < HI for w in wins])
        ax.errorbar(
            np.array(mid)[main],
            v[main, 0],
            yerr=[v[main, 0] - v[main, 1], v[main, 2] - v[main, 0]],
            fmt="o-",
            color="#2c3e50",
            capsize=3,
        )
        ax.errorbar(
            np.array(mid)[~main],
            v[~main, 0],
            yerr=[v[~main, 0] - v[~main, 1], v[~main, 2] - v[~main, 0]],
            fmt="s",
            color="#27ae60",
            capsize=3,
            label="630-700 (boundary-forced)",
        )
        ax.axvspan(633, 652, color="#27ae60", alpha=0.12)
        ax.set_title(k, fontsize=9)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    for ax in list(axes.flat)[len(keys) :]:
        ax.axis("off")
    fig.suptitle(
        "stationarity: 50-year windows (member means, 90 % bootstrap over members); " + BOUNDARY,
        fontsize=10,
    )
    return _save(fig, figs, "stationarity")


def fig_post630(p6: Mapping[str, Any], po: Mapping[str, Any], figs: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    years = np.asarray(po["years"])
    for p in (SAS, RASHIDUN, ROME):
        ax.plot(years, po["survival"][p], label=label(p))
    ax.axvspan(633, 652, color="#27ae60", alpha=0.12, label="Arab conquest hook")
    ax.set_xlim(600, 700)
    ax.set_title(
        f"after 630 (boundary-forced): Rashidun wars {p6['rashidun_wars']} "
        f"({p6['per_member']:.2f}/member), units to the Rashidun {p6['units_to_rashidun']}",
        fontsize=9,
    )
    ax.set_ylabel("share of members where the polity owns a unit")
    ax.legend(fontsize=8)
    return _save(fig, figs, "post630")


def dyad(members: Sequence[MemberData], codes: Mapping[str, int]) -> dict[str, Any]:
    """The Rome-Persia dyad: units each side owns, how often one side is (almost) off the
    map, Rome's contest chance at the onsets, and the onset terms through a peace."""
    years = members[0].years
    rc, sc = codes[ROME], codes[SAS]
    rome = np.array([(m.owner == rc).sum(axis=1) for m in members])
    sas = np.array([(m.owner == sc).sum(axis=1) for m in members])
    gone_r = rome <= 5
    gone_s = (sas <= 15) & ~gone_r
    rome_pi = [
        w.balance if sorted(w.sides)[0] == ROME else 1.0 - w.balance
        for m in members
        for w in m.wars
        if w.sides == RP and in_window(w) and not math.isnan(w.balance)
    ]
    gains: Counter[str] = Counter()
    for m in members:
        for w in m.wars:
            if w.sides == RP and in_window(w) and w.how != "open":
                gr, gs = w.moved.get(ROME, 0), w.moved.get(SAS, 0)
                gains["rome" if gr > gs else "sasanian" if gs > gr else "none"] += 1
    by: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for m in members:
        r = m.onset_rows
        sel = (r["t"] >= LO) & (r["t"] < HI)
        sel &= ((r["a"] == ROME) & (r["b"] == SAS)) | ((r["a"] == SAS) & (r["b"] == ROME))
        ends = np.array(sorted(w.end for w in m.wars if w.sides == RP))
        for t, hz, rn, rv, wk in zip(
            r["t"][sel],
            r["hazard"][sel],
            r["renewal_hazard"][sel],
            r["rivalry"][sel],
            (r["weakness_a"] + r["weakness_b"])[sel],
            strict=True,
        ):
            prev = ends[ends <= t]
            if not len(prev):
                continue
            k = int(t - prev[-1]) + 1
            if k > 60:
                continue
            for name, v in (("onset", hz), ("renewal", rn), ("rivalry", rv), ("weakness", wk)):
                by[k][name].append(float(v))
    ks = sorted(by)
    return {
        "years": years.tolist(),
        "rome_q": np.percentile(rome, (10, 50, 90), axis=0).tolist(),
        "sas_q": np.percentile(sas, (10, 50, 90), axis=0).tolist(),
        "share_rome_gone": gone_r.mean(axis=0).tolist(),
        "share_sas_rump": gone_s.mean(axis=0).tolist(),
        "at": {
            str(y): {
                "rome<=5": float(gone_r[:, int(y - T0)].mean()),
                "sasanian<=15": float(gone_s[:, int(y - T0)].mean()),
            }
            for y in (400, 500, 600, 630)
        },
        "rome_pi_q": quantiles(rome_pi),
        "rome_pi": rome_pi,
        "gains": dict(gains),
        "peace_year": ks,
        "peace_terms": {
            name: [float(np.mean(by[k][name])) for k in ks]
            for name in ("onset", "renewal", "rivalry", "weakness")
        },
        "peace_n": [len(by[k]["onset"]) for k in ks],
    }


def fig_dyad(dy: Mapping[str, Any], figs: Path) -> Path:
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6), layout="constrained")
    years = np.asarray(dy["years"])
    ax = axes[0]
    for key, name, colour in (("rome_q", "Rome", "#e67e22"), ("sas_q", "Sasanian", "#2980b9")):
        lo, mid, hi = (np.asarray(v) for v in dy[key])
        ax.fill_between(years, lo, hi, color=colour, alpha=0.2)
        ax.plot(years, mid, color=colour, label=f"{name} (median, 10-90 %)")
    ax.axvline(LO, color="k", ls="--", lw=0.8)
    ax.axvspan(633, 652, color="#27ae60", alpha=0.12)
    ax.set_title("units owned (Rome's external strength is constant)", fontsize=9)
    ax.legend(fontsize=8)
    ax = axes[1]
    gr, gs = np.asarray(dy["share_rome_gone"]), np.asarray(dy["share_sas_rump"])
    ax.stackplot(
        years,
        gr,
        gs,
        1.0 - gr - gs,
        labels=["Rome <= 5 units", "Sasanian <= 15 units", "both on the map"],
        colors=("#e67e22", "#2980b9", "#bdc3c7"),
        alpha=0.8,
    )
    ax.axvline(LO, color="k", ls="--", lw=0.8)
    ax.axvspan(633, 652, color="#27ae60", alpha=0.12)
    ax.set_xlim(LO - 20, T1)
    ax.set_ylim(0, 1)
    ax.set_title("share of members by the state of the dyad", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[2]
    ax.hist(dy["rome_pi"], bins=np.linspace(0, 1, 26), color="#e67e22", alpha=0.8)
    ax.axvline(0.5, color="k", lw=0.8, ls=":")
    g = dy["gains"]
    ax.set_title(
        "Rome's contest chance at the Rome-Persia onsets 300-630\n"
        f"units gained at the peace: Sasanian {g.get('sasanian', 0)}, "
        f"Rome {g.get('rome', 0)}, neither {g.get('none', 0)} wars",
        fontsize=9,
    )
    ax.set_xlabel("pi (Rome)")
    ax = axes[3]
    k = np.asarray(dy["peace_year"])
    pt = dy["peace_terms"]
    ax.plot(k, pt["onset"], label="onset hazard h", color="#8e44ad")
    ax.plot(k, pt["renewal"], label="truce renewal hazard", color="#16a085")
    ax.set_ylabel("hazard a year")
    ax.set_xlabel("peace year k (Rome-Persia, 300-630)")
    ax2 = ax.twinx()
    ax2.plot(k, pt["rivalry"], ls="--", color="#c0392b", label="rivalry R")
    ax2.plot(k, pt["weakness"], ls=":", color="#7f8c8d", label="weakness w_a + w_b")
    ax2.set_ylabel("term value")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)
    ax.set_title("what falls through a Rome-Persia peace (pair-year means)", fontsize=9)
    fig.suptitle("the Rome-Persia dyad, ModelledOnset 64 members", fontsize=11)
    return _save(fig, figs, "dyad")


# -- entry -------------------------------------------------------------------------------


def analyse(
    paths: DataPaths, runs: Path, numbers_name: str = "dist.json", out: Path | None = None
) -> dict[str, Any]:
    """The figures (``FIG_PREFIX``) and the numbers ``<out or runs>/<numbers_name>`` (with
    the evaluation criteria, :func:`regional_criteria`)."""
    figs = paths.cache_dir("figures")
    figs.mkdir(parents=True, exist_ok=True)
    directory = next(p.parent for p in sorted(runs.glob("*/*/manifest.json")))
    ens = Ensemble.open(directory)
    area_ = build(paths)
    h = history_data(area_, places(paths), paths)
    units = [str(u) for u in h.units.ids]
    area = np.array([float(h.units.geometry(u).area) for u in h.units.ids])
    land = np.array([not h.units.properties(u).get("water") for u in h.units.ids])
    tl600 = {str(u): str(p) for u, p in h.timeline.owner_at(600.0).items()}
    codes: dict[str, int] = {}
    members = [load_member(ens, s, units, codes) for s in ens.seeds]
    print(f"{len(members)} members loaded", flush=True)
    sp = spells(members)
    pr = pairs(members)
    tm = termination(members, sp)
    tr = trajectories(members)
    oc = outcomes(members)
    po = polities(members, codes)
    on = onset_terms(members)
    mm = member_metrics(members, tl600, units, area * land, codes)
    rng = np.random.default_rng(2)
    boot8 = {k: boot_median(v, 8, rng) for k, v in mm.items()}
    dv = divergence(members, area, land)
    iccs: dict[str, float] = {}
    kinds: tuple[tuple[str, Callable[[WarSpell], bool]], ...] = (
        ("RP war length", lambda w: w.sides == RP),
        ("other war length", lambda w: w.sides != RP and state_pair(w.sides)),
    )
    for who, test in kinds:
        iccs[who] = icc(
            [
                [
                    w.end - w.start
                    for w in m.wars
                    if test(w) and in_window(w) and w.end <= HI and w.how != "open"
                ]
                for m in members
            ]
        )
    iccs["RP peace length"] = icc(
        [
            [
                b.start - a.end
                for a, b in itertools.pairwise(
                    sorted((w for w in m.wars if w.sides == RP), key=lambda w: w.start)
                )
                if LO <= b.start < HI
            ]
            for m in members
        ]
    )
    iccs["civil war length"] = icc(
        [[e - s for _, s, e, ok in m.civil if ok and LO <= s < HI] for m in members]
    )
    stn = stationarity(members)
    p6 = post630(members, codes)
    dy = dyad(members, codes)
    paths_out = [
        fig_spells(sp, figs, "war"),
        fig_spells(sp, figs, "peace"),
        fig_pairs(pr, figs),
        fig_termination(tm, figs),
        fig_trajectories(tr, figs),
        fig_outcomes(oc, po, figs),
        fig_onset(on, figs),
        fig_ensemble(mm, boot8, dv, iccs, figs),
        fig_stationarity(stn, figs),
        fig_post630(p6, po, figs),
        fig_dyad(dy, figs),
    ]
    # artefacts: caps and thresholds
    rp = sp["Rome-Persia"]
    durs = np.asarray(rp["war_durations"])
    evs = np.asarray(rp["war_events"])
    collapse_x = []
    for m in members:
        for w in m.wars:
            if w.how == "collapse" and in_window(w) and w.name in m.trace:
                last = max(m.trace[w.name], key=lambda r: r["t"])
                collapse_x.append(max(last["material_a"], last["material_b"]))
    length_capped = []
    for m in members:
        r = m.onset_rows
        sel = (r["t"] >= LO) & (r["t"] < HI)
        length_capped.append(
            float(np.mean(r["length_km"][sel] * 1e3 >= 3.0 * 1e6)) if sel.any() else float("nan")
        )
    numbers = {
        "members": len(members),
        "cessions": {
            "source": sorted({m.cessions for m in members}),
            "ambiguous_units": int(sum(m.ambiguous for m in members)),
            "ambiguous_members": int(sum(m.ambiguous > 0 for m in members)),
            # the ambiguous units the R-P wars of the window and the Rashidun's wars were
            # candidates for (their counts may be off by these at most)
            "ambiguous_RP_window": int(
                sum(
                    m.ambiguous_wars.get(w.name, 0)
                    for m in members
                    for w in m.wars
                    if w.sides == RP and in_window(w) and w.end <= HI
                )
            ),
            "ambiguous_rashidun": int(
                sum(
                    m.ambiguous_wars.get(w.name, 0)
                    for m in members
                    for w in m.wars
                    if RASHIDUN in w.sides
                )
            ),
        },
        "spells": {
            who: {
                k: v
                for k, v in d.items()
                if k
                not in (
                    "war_durations",
                    "war_events",
                    "how",
                    "peace_spells",
                    "peace_events",
                    "war_km",
                    "peace_km",
                )
            }
            | {
                "war_hazard_first10": d["war_km"]["hazard"][:10],
                "war_risk_first10": d["war_km"]["risk"][:10],
                "peace_hazard_first20": d["peace_km"]["hazard"][:20],
                "war_survival_10_20_30": [d["war_km"]["survival"][i] for i in (9, 19, 29)],
                "peace_survival_5_10_20_40": [d["peace_km"]["survival"][i] for i in (4, 9, 19, 39)],
            }
            for who, d in sp.items()
        },
        "pairs": pr["pairs"][:12],
        "termination": tm,
        "trajectories": tr["summary"],
        "outcomes": {k: v for k, v in oc.items() if k not in ("units", "people", "win_vs_balance")},
        "rebel_lifetimes_q": quantiles(po["rebel_lifetimes"]),
        "states_alive_q_at": {
            str(y): quantiles(po["states"][:, int(y - T0)], (0.1, 0.5, 0.9))
            for y in (300, 400, 500, 600, 630, 700)
        },
        "rebels_alive_mean_300_630": float(po["rebels"][:, int(LO - T0) : int(HI - T0)].mean()),
        "churn_owner_mean_300_630": float(po["churn_owner"][:, int(LO - T0) : int(HI - T0)].mean()),
        "churn_controller_mean_300_630": float(
            po["churn_controller"][:, int(LO - T0) : int(HI - T0)].mean()
        ),
        "survival_630_700": {p: [v[int(630 - T0)], v[-1]] for p, v in po["survival"].items()},
        "onset": {k: v for k, v in on.items() if k not in ("components", "logh", "rp")},
        "member_metrics": {
            k: {
                "median": float(np.nanmedian(v)),
                "sd": float(np.nanstd(v)),
                "q10_90": quantiles(v, (0.1, 0.9)),
                "sd_of_8_median": boot8[k],
            }
            for k, v in mm.items()
        },
        "icc": iccs,
        "divergence_at": {
            str(y): dv["owner_disagreement"][int(y - T0)]
            for y in (300, 310, 325, 350, 400, 500, 600, 630, 650, 700)
        },
        "stationarity": stn,
        "post630": p6,
        "dyad": {k: v for k, v in dy.items() if k in ("at", "rome_pi_q", "gains")}
        | {
            "peace_terms_k1_5_10_20_40": {
                n: [
                    v[dy["peace_year"].index(k)]
                    for k in (1, 5, 10, 20, 40)
                    if k in dy["peace_year"]
                ]
                for n, v in dy["peace_terms"].items()
            }
        },
        "artefacts": {
            "RP wars at the 30-year cap": int(((durs >= 30) & evs).sum()),
            "RP ended wars": int(evs.sum()),
            "RP peace gaps under one year": rp["peace_gap_under_1"],
            "other peace gaps under one year": sp["other state pairs"]["peace_gap_under_1"],
            "material X at collapse q": quantiles(collapse_x),
            "pair-years with the frontier length at its cap": float(np.nanmean(length_capped)),
        },
        "figures": [str(p) for p in paths_out],
    }
    numbers["criteria"] = regional_criteria(ens, members, h, units, land, codes)
    for line in cr.table(numbers["criteria"]["criteria"]):
        print("  " + line, flush=True)
    dest = out or runs
    dest.mkdir(parents=True, exist_ok=True)
    (dest / numbers_name).write_text(
        json.dumps(numbers, indent=1, default=float, ensure_ascii=False)
    )
    for p in paths_out:
        print(p)
    return numbers
