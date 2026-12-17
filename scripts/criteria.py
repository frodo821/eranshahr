"""The evaluation criteria v1 (``docs/evaluation-criteria.md``): the thresholds (the one
place they live in the code, the same values as the document), the judgments (§1: Z, R, E,
D and 未判定, the 2/3 rule, p10-p90, the escalation to 32 and 64 members) and the war-contact
audit of Z-2, shared by ``scripts/g6_diag.py`` (global) and ``scripts/p6d_dist_analysis.py``
(regional). Nothing here is fitted: a threshold changes only by the owner's decision (§0,
principle 3), recorded in the document's §7.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

GO, BORDER, FAIL, NA = "合", "境", "否", "未判定"
"""The judgments (§1)."""

# -- the thresholds (docs/evaluation-criteria.md §2-§4) -------------------------------------

POLAR_LAT = 66.0
"""Z-1: units beyond this latitude (degrees) are never held."""

TIMELINE_POLITIES_200 = 27
"""G-1: the timeline's polities at 200 (Cliopatria, the order of magnitude only)."""
TIMELINE_RANGE = (0.5, 2.0)
"""G-1, G-4: the range around a timeline value (0.5-2 times)."""
SURVIVAL_200 = (0.40, 0.65)
"""G-2: the survival to 200 of the polities of year 1 (Arbesman 2011, Ciliberti 2025)."""
TIMELINE_LARGEST_MKM2 = 5.2
"""G-3: the timeline's largest polity, 1-200 (M km²)."""
TIMELINE_GAIN_50Y_MKM2 = 3.5
"""G-3: the timeline's largest gain of a polity's area in 50 years (M km²)."""
RUNAWAY_FACTOR = 1.5
"""G-3: the factor over the timeline (【仮置】)."""
TIMELINE_TURNOVER = {(1, 101): 0.14, (100, 200): 0.15}
"""G-4: the timeline's land turnover for the same year pairs as the model."""
G5_BINS = ((1.0, 2.0), (2.0, 5.0), (5.0, 20.0), (20.0, math.inf))
"""G-5: the bins of the soldiers' ratio (the year before the onset)."""
G5_ASYMMETRIC = 5.0
"""G-5: the ratio of an asymmetric war (Arreguín-Toft 2001)."""
G5_GUIDE = (0.6, 0.9)
"""G-5: the guide (【仮置】, D: not judged)."""
HERDING_SHARE = 0.5
"""G-6: a node is a herding node if its herding labour is at least this share (at year 1)."""
SETTLED_HERDERS = 0.5
"""G-6: a polity is settled if its herders are less than this share of its population."""
G6_MAX_DIFF = 0.25
"""G-6: the share of the herding land held by settled polities may rise by at most this
between 1 and 200 (【仮置】)."""
G6_HOLD_YEARS = (181, 200)
"""G-6: the years of the mean (holding, a diagnostic)."""
G6D_MIXED = 0.1
"""G-6 diagnostics (D): a polity with herders at least this share of its population (and
under ``SETTLED_HERDERS``) is mixed, below it settled (【仮置】: a cut for reading only)."""
G6D_YEARS = (1, 25, 50, 100, 150, 200)
"""G-6 diagnostics (D): the years of the herding region's holders by type."""
G6D_SPELLS = (25, 50)
"""G-6 diagnostics (D): the lengths (years) of a continuous holding of herding land read
as kept (【仮置】: the owner's example of 2026-12-18)."""
BIG_POLITIES = 12
"""G-7, G-8: the largest polities at year 1 (``docs/war-onset-survey.md`` §7.1)."""
BIG_MIN_YEARS = 10
"""G-7, G-8: a big polity counts in a member if it holds land at least this many years."""
ONSETS_PER_CENTURY = (3.0, 8.0)
"""G-7: wars begun per big polity and century (``docs/war-onset-survey.md`` §7.1)."""
WAR_YEAR_SHARE = (0.23, 0.71)
"""G-8: the share of a big polity's years at war (Hoffman 2012)."""
ONE_YEAR_SHARE_MAX = 0.7
"""G-9, L-5: the share of the wars that end within one year is less than this."""
CAP_YEARS = 30.0
"""G-9, L-5: the wars' length cap (``onset_max_years``, ``renewal_max_years``)."""
CAP_SHARE_MAX = 0.1
"""G-9, L-5: the share of the wars at the cap is less than this."""
REBEL_SHARE_MAX = 0.5
"""G-10: the rebels' share of the held land is less than this (at 200 and every year)."""
FLICKER_MAX = 0.15
"""G-11: the share of owner changes undone within ``FLICKER_YEARS`` (【仮置】)."""
FLICKER_YEARS = 5
SURVIVOR_UNITS = 5
"""L-4: a side survives at 630 if it owns more than this many units."""

REQUIRED = frozenset({"Z-1", "Z-2", "Z-3", "Z-4", "Z-5", "G-9", "G-10", "L-5"})
"""The criteria that must pass (必須); the others are targets (目標) or diagnostics."""
KINDS = {
    **{f"Z-{i}": "Z" for i in range(1, 6)},
    "D-1": "D",
    "G-1": "R",
    "G-2": "R",
    "G-3": "R",
    "G-4": "R",
    "G-5": "D",
    "G-6": "R",
    "G-7": "R",
    "G-8": "R",
    "G-9": "R",
    "G-10": "R",
    "G-11": "R",
    "G-12": "E",
    "L-1": "E",
    "L-2": "E",
    "L-3": "E",
    "L-4": "D",
    "L-5": "R",
}
ESCALATE_BAND = 2
"""§1: an R judgment is near the line if its members in range are within this of 2/3."""
ESCALATE_EDGE = 0.05
"""§1: ... or its median (an E: the history) is within this share of the width of an edge."""


@dataclass(frozen=True)
class Range:
    """A range of an R criterion; ``None``: no bound on that side (the quantities are
    non-negative, so a one-sided range's width is measured from 0)."""

    lo: float | None = None
    hi: float | None = None
    hi_strict: bool = False

    def __contains__(self, x: object) -> bool:
        if not isinstance(x, (int, float)) or not math.isfinite(x):
            return False
        if self.lo is not None and x < self.lo:
            return False
        if self.hi is not None:
            return x < self.hi if self.hi_strict else x <= self.hi
        return True

    @property
    def width(self) -> float:
        lo = self.lo if self.lo is not None else 0.0
        return (self.hi if self.hi is not None else math.inf) - lo

    def text(self) -> str:
        lo = f"{self.lo:g}" if self.lo is not None else ""
        hi = f"{self.hi:g}" if self.hi is not None else ""
        if not lo:
            return f"{'<' if self.hi_strict else '<='} {hi}"
        return f"{lo}-{hi}" if hi else f">= {lo}"


def timeline_range(value: float) -> Range:
    return Range(TIMELINE_RANGE[0] * value, TIMELINE_RANGE[1] * value)


RANGES: Mapping[str, Range] = {
    "G-1": timeline_range(TIMELINE_POLITIES_200),
    "G-2": Range(*SURVIVAL_200),
    "G-3 largest": Range(hi=RUNAWAY_FACTOR * TIMELINE_LARGEST_MKM2),
    "G-3 gain 50y": Range(hi=RUNAWAY_FACTOR * TIMELINE_GAIN_50Y_MKM2),
    "G-4 1-101": timeline_range(TIMELINE_TURNOVER[(1, 101)]),
    "G-4 100-200": timeline_range(TIMELINE_TURNOVER[(100, 200)]),
    "G-6": Range(hi=G6_MAX_DIFF),
    "G-7": Range(*ONSETS_PER_CENTURY),
    "G-8": Range(*WAR_YEAR_SHARE),
    "G-9 1y": Range(hi=ONE_YEAR_SHARE_MAX, hi_strict=True),
    "G-9 cap": Range(hi=CAP_SHARE_MAX, hi_strict=True),
    "G-10 200": Range(hi=REBEL_SHARE_MAX, hi_strict=True),
    "G-10 max": Range(hi=REBEL_SHARE_MAX, hi_strict=True),
    "G-11": Range(hi=FLICKER_MAX),
    "L-5 1y": Range(hi=ONE_YEAR_SHARE_MAX, hi_strict=True),
    "L-5 cap": Range(hi=CAP_SHARE_MAX, hi_strict=True),
}
"""The ranges of the R criteria (sub-criteria: the ID and a name)."""


# -- the judgments (§1) -----------------------------------------------------------------------


def need(n: int) -> int:
    """Members in range for 合: 2/3 of ``n`` (16 -> 11, 32 -> 22, 64 -> 43)."""
    return math.ceil(2 * n / 3 - 1e-9)


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd) if math.isfinite(x) else float("nan")


def spread(values: Sequence[float]) -> dict[str, Any]:
    """The members' distribution: median, p10, p90 (linear), min, max and the values."""
    a = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=np.float64)
    if not len(a):
        return {"members": len(values), "finite": 0}
    p10, med, p90 = np.quantile(a, (0.1, 0.5, 0.9))
    return {
        "members": len(values),
        "finite": len(a),
        "median": _r(med),
        "p10": _r(p10),
        "p90": _r(p90),
        "min": _r(a.min()),
        "max": _r(a.max()),
        "values": [_r(x) if x is not None else float("nan") for x in values],
    }


def judge_r(values: Sequence[float], rng: Range) -> dict[str, Any]:
    """An R judgment (§1): 合 if the median is in the range and at least 2/3 of the
    members are, 境 if the median is but fewer members are, 否 if the median is not;
    ``near``: the escalation rule's band (members within ±2 of the 2/3 line, or the median
    within 5 % of the range's width of a bound)."""
    out = spread(values) | {"range": rng.text()}
    if not out.get("finite"):
        return out | {"judgment": NA, "reason": "no value", "near": False}
    n = len(values)
    inside = sum(x in rng for x in values)
    med = out["median"]
    k = need(n)
    j = FAIL if med not in rng else GO if inside >= k else BORDER
    edges = [b for b in (rng.lo, rng.hi) if b is not None]
    near = abs(inside - k) <= ESCALATE_BAND or any(
        abs(med - b) <= ESCALATE_EDGE * rng.width for b in edges
    )
    return out | {"in_range": inside, "need": k, "judgment": j, "near": bool(near)}


def judge_z(counts: Sequence[int]) -> dict[str, Any]:
    """A Z judgment: 合 if no member has the artefact, else 否; ``near`` if only one has."""
    hit = sum(c > 0 for c in counts)
    return {
        "per_member": [int(c) for c in counts],
        "total": int(sum(counts)),
        "members_with": hit,
        "members": len(counts),
        "judgment": GO if hit == 0 else FAIL,
        "near": hit == 1,
    }


def judge_e(values: Sequence[float], history: float) -> dict[str, Any]:
    """An E judgment: 合 if the history is within the members' p10-p90, 境 if within
    min-max, else 否; ``near`` if it is within 5 % of the p10-p90 width of p10 or p90."""
    out = spread(values) | {"history": history}
    if not out.get("finite") or not math.isfinite(history):
        return out | {"judgment": NA, "reason": "no value", "near": False}
    p10, p90, lo, hi = out["p10"], out["p90"], out["min"], out["max"]
    if p10 <= history <= p90:
        j = GO
    elif lo <= history <= hi:
        j = BORDER
    else:
        j = FAIL
    w = ESCALATE_EDGE * (p90 - p10)
    near = min(abs(history - p10), abs(history - p90)) <= w
    return out | {"judgment": j, "near": bool(near)}


def undecided(reason: str, **extra: Any) -> dict[str, Any]:
    return {"judgment": NA, "reason": reason, "near": False} | extra


def worst(parts: Iterable[Mapping[str, Any]]) -> str:
    """The judgment of a criterion with several parts: 否 if any part is, else 未判定 if
    any part is, else 境 if any part is, else 合."""
    js = [p["judgment"] for p in parts]
    for j in (FAIL, NA, BORDER):
        if j in js:
            return j
    return GO


def criterion(cid: str, parts: Mapping[str, Mapping[str, Any]], **extra: Any) -> dict[str, Any]:
    """One criterion's entry: its kind, whether it must pass, its parts' judgments, the
    criterion's (:func:`worst`) and ``escalate`` (§1: a part near the line, for a criterion
    that must pass; a target the stage is fixing is flagged by the report, not here)."""
    kind = KINDS[cid.split(" ")[0]]
    if kind == "D":
        return {"kind": kind, "required": False, "judgment": "D", "parts": dict(parts)} | extra
    j = worst(parts.values())
    near = any(p.get("near") for p in parts.values())
    return {
        "kind": kind,
        "required": cid in REQUIRED,
        "judgment": j,
        "near": near,
        "escalate": bool(near and cid in REQUIRED),
        "parts": dict(parts),
    } | extra


def table(crit: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """One line per criterion: ID, judgment, the parts' medians/totals."""
    lines = []
    for cid, c in crit.items():
        bits = []
        for name, p in c.get("parts", {}).items():
            if "median" in p:
                extra = f" {p['in_range']}/{p['members']}" if "in_range" in p else ""
                bits.append(f"{name}={p['median']:g}{extra}")
            elif "total" in p:
                bits.append(f"{name}={p['total']} in {p['members_with']}/{p['members']}")
            elif p.get("judgment") == NA:
                bits.append(f"{name}: {p.get('reason', '')[:60]}")
        flag = " ESCALATE" if c.get("escalate") else (" near" if c.get("near") else "")
        lines.append(f"{cid:5s} {c['judgment']}{flag}  " + "; ".join(bits))
    return lines


# -- Z-2: the land contact of a war's two camps ------------------------------------------------

CONTACT_KINDS = ("land", "water", "none", "absent")
"""``land``: a unit of one camp borders one of the other over land; ``water``: they border
only across water (the globe's sea pairs; regionally, a common water unit); ``none``: no
border at all; ``absent``: a camp controlled no unit (and, a gateway, none of its entries)."""


def camp(side: str, heads: Mapping[str, str]) -> set[str]:
    """A side's camp: every polity whose head (its patron if an active client, else
    itself) is the side's head (the border model's ``_heads``, ``clients_fight``)."""
    h = heads.get(side, side)
    return {p for p, q in heads.items() if q == h} | {side, h}


def heads_at(
    polities: Iterable[str], relations: Sequence[tuple[str, str, float, float]], t: float
) -> dict[str, str]:
    """Each polity's head at ``t``: its patron if a client relation ``(client, patron,
    start, end)`` holds (``start <= t < end``) and both are polities then."""
    ps = set(polities)
    out = {p: p for p in ps}
    for a, b, start, end in relations:
        if a in ps and b in ps and start <= t < end:
            out[a] = b
    return out


def contact(
    row: NDArray[np.integer[Any]],
    a: Iterable[int],
    b: Iterable[int],
    ia: NDArray[np.intp],
    ib: NDArray[np.intp],
    sea: NDArray[np.bool_] | None = None,
    water: NDArray[np.bool_] | None = None,
    entries: Mapping[str, tuple[NDArray[np.intp], set[int]]] | None = None,
) -> str:
    """The contact of two camps (controller codes ``a``, ``b``) on the map ``row`` (a
    controller code per unit; the year before the war): one of :data:`CONTACT_KINDS`.
    ``ia``, ``ib``: the units' adjacency (one row per touching pair); ``sea``: per pair,
    whether the two touch only across water (the globe); ``water``: per unit, a water unit
    (regional: two camps bordering the same water unit touch across water). ``entries``:
    a gateway without units (regional): ``{"a" or "b": (its entry units, its camp)}``, it
    borders the camp that controls one of its entry units (``_frontiers``)."""
    sa = np.isin(row, np.fromiter(a, dtype=np.int64))
    sb = np.isin(row, np.fromiter(b, dtype=np.int64))
    for key, (mine, other) in ((("a"), (sa, sb)), (("b"), (sb, sa))):
        if not mine.any() and entries and key in entries:
            cols, _ = entries[key]
            return "land" if other[cols].any() else "none"
    if not sa.any() or not sb.any():
        return "absent"
    e = (sa[ia] & sb[ib]) | (sb[ia] & sa[ib])
    if e.any():
        if sea is None or (e & ~sea).any():
            return "land"
        return "water"
    if water is not None:
        wa = np.zeros(len(row), dtype=bool)
        wb = np.zeros(len(row), dtype=bool)
        for x, y in ((ia, ib), (ib, ia)):
            wa[y[sa[x] & water[y]]] = True
            wb[y[sb[x] & water[y]]] = True
        if (wa & wb).any():
            return "water"
    return "none"


RECORDED_KINDS = ("land", "vassal", "none", "same camp")
"""The contact the border model records at each onset and renewal decision (the event's
cause ``contact``, the tables ``war_onset`` and ``war_renewal``; ``docs/p6-borders.md``
§13.27): ``land`` (the two sides touch), ``vassal`` (their camps touch through a client),
``none``, ``same camp``. A war may start only at ``land`` or ``vassal``."""
RECORDED_OK = ("land", "vassal")


@dataclass
class WarStart:
    """A war's start for the contact audit: the year, onset or renewal, the two sides, the
    name, whether the year changed no border (the previous year's map stands) and the
    contact the model recorded at the decision (``None``: a run before the record)."""

    t: float
    kind: str
    a: str
    b: str
    name: str
    quiet: bool
    recorded: str | None = None


def recorded_contact(causes: Iterable[Any]) -> str | None:
    """The cause ``contact``'s detail of a war event (causes as stored: dicts, or
    :class:`~eranshahr.engine.events.Cause`); ``None`` if the run did not record it."""
    for c in causes or ():
        name = c["name"] if isinstance(c, Mapping) else c.name
        if name == "contact":
            return str(c["detail"] if isinstance(c, Mapping) else c.detail)
    return None


def war_starts(evs: Sequence[Any], get: Callable[[Any, str], Any]) -> list[WarStart]:
    """The border model's war starts (onsets and renewals) of a member's events (``get``:
    a field of an event)."""
    changed = {float(get(e, "t")) for e in evs if get(e, "kind") == "border_change"}
    out = []
    for e in evs:
        if get(e, "kind") != "war" or get(e, "system") != "borders":
            continue
        s = str(get(e, "summary"))
        a, b = str(get(e, "region")).split("|")
        t = float(get(e, "t"))
        out.append(
            WarStart(
                t, "onset" if "(onset" in s else "renewal", a, b, s.split(": ", 1)[0],
                t not in changed, recorded_contact(get(e, "causes")),
            )
        )  # fmt: skip
    return out


def no_contact(w: WarStart, reconstructed: str) -> bool:
    """Whether a war start had no land contact (Z-2): by the model's record at the
    decision when there is one, else by the reconstruction from the previous year's map
    (``none`` or ``water``; ``absent`` is reported apart)."""
    if w.recorded is not None:
        return w.recorded not in RECORDED_OK
    return reconstructed in ("none", "water")


def audit_summary(
    rows: Sequence[tuple[int, WarStart, str]], seeds: Sequence[int]
) -> dict[str, Any]:
    """Z-2 from the audited war starts ``(seed, start, reconstructed contact)``: counts per
    kind (onset, renewal) and reconstructed contact, of those the starts in a year without a
    border change; the model's record at the decision (``recorded``: per kind and contact,
    and the starts the reconstruction calls without contact that the record has in contact);
    the judgment (:func:`no_contact`: the record where there is one, ``source`` says which),
    the examples."""
    out: dict[str, Any] = {}
    for kind in ("onset", "renewal"):
        sel = [r for r in rows if r[1].kind == kind]
        out[kind] = {c: sum(r[2] == c for r in sel) for c in CONTACT_KINDS} | {"n": len(sel)}
        out[kind]["quiet_year"] = {
            c: sum(r[2] == c and r[1].quiet for r in sel) for c in CONTACT_KINDS
        }
        rec = [r for r in sel if r[1].recorded is not None]
        out[kind]["recorded"] = {c: sum(r[1].recorded == c for r in rec) for c in RECORDED_KINDS}
        out[kind]["recorded"]["missing"] = len(sel) - len(rec)
        out[kind]["recorded"]["reconstruction_none_or_water"] = sum(
            r[2] in ("none", "water") for r in rec
        )
    n_rec = sum(r[1].recorded is not None for r in rows)
    out["source"] = (
        "decision-time record"
        if rows and n_rec == len(rows)
        else "reconstruction (previous year's map)"
        if not n_rec
        else "mixed"
    )
    per = [sum(1 for s, w, c in rows if s == seed and no_contact(w, c)) for seed in seeds]
    out["judgment"] = judge_z(per)
    out["examples"] = [
        (s, w.t, w.name, w.recorded if w.recorded is not None else c)
        for s, w, c in rows
        if no_contact(w, c)
    ][:12]
    return out
