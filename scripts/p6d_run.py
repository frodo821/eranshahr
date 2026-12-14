"""P6d run: the border model from a branch point (300) against the historical timeline.

Run from the repository root (the study area, HYDE and Cliopatria in the cache)::

    uv run python scripts/p6d_run.py [--n 8] [--workers 5]

Runs three ensembles of ``--n`` members with the same seeds (common random numbers),
200-700 CE (``docs/p6-borders.md`` §8.2-2/3):

- ``Historical``: the corrected Cliopatria timeline replayed (P6c);
- ``Modelled``: the timeline until 300, then the border model with the wars as
  assumptions (the Roman-Persian wars of the P4 baseline and the Arab conquest) and the
  model's own peace rule;
- ``ModelledOutcomes``: the same with the historical outcome of each war (the winner
  keeps what it occupied), the units chosen by the model.

The model's parameters are the design's defaults: nothing is tuned to the history.
Prints, per ensemble and against the timeline: the ownership IoU per polity (unit area
weighted) at key years, the area per polity, the population per polity (paired with the
historical members: model minus historical, same seed), the timing of four events (the
363 cession, the 591 cession, the fall of Ctesiphon, the end of the Sasanian empire) and,
for the outcomes mode, the overlap of the units ceded in 363 and 591 with the
historical ones. Writes ``<data>/cache/runs/p6d/summary.json`` and the figures
``p6d_series.png`` (area per polity: the timeline and the members' 5-95 % band),
``p6d_iou.png`` (IoU per polity over time) and ``p6d_ownership.png`` (per unit, the
share of members in which the Sasanians own it) to ``<data>/cache/figures/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # make the repository's `scenarios` package importable
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from eranshahr.analysis import Ensemble, ensemble_directory, run_ensemble  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from scenarios.sasanian import Members, build, places  # noqa: E402
from scenarios.sasanian_borders import (  # noqa: E402
    RASHIDUN,
    UMAYYADS,
    Historical,
    Modelled,
    ModelledInformation,
    ModelledInformationOutcomes,
    ModelledOutcomes,
    history_data,
    model_wars,
)
from scenarios.sasanian_cities import CITIES  # noqa: E402

T0, T1 = 200.0, 700.0
YEARS = (350.0, 365.0, 400.0, 450.0, 500.0, 550.0, 600.0, 640.0, 660.0, 700.0)
SAS, ROME, ARAB = "polity:sasanian", "polity:rome", "arab"
MAIN = (SAS, ROME, ARAB, "polity:armenia", "polity:lakhmid")
ARABS = {str(RASHIDUN), str(UMAYYADS)}
COLOURS = {SAS: "#c0392b", ROME: "#8e44ad", ARAB: "#27ae60"}
SCENARIOS = (
    Historical,
    Modelled,
    ModelledInformation,
    ModelledOutcomes,
    ModelledInformationOutcomes,
)
MODELS = tuple(c.__name__ for c in SCENARIOS[1:])
OUTCOMES = next(m for m in MODELS if m.endswith("Outcomes"))  # the outcomes mode drawn


def war_label(treaty: Any) -> str:
    """The war a treaty ends; civil wars grouped by parent ("civil wars of <parent>")."""
    war = str(treaty.summary).split("peace ending ", 1)[1].split(": ", 1)[0]
    if war.startswith("civil war "):
        return f"civil wars of {str(treaty.region).split('|', 1)[0]}"
    if " renewal " in war:
        return f"{war.split(' renewal ', 1)[0]} (renewals)"
    return war


def war_spells(evs: Sequence[Any], dyad: frozenset[str]) -> list[tuple[str, float, float]]:
    """The wars between the two polities of ``dyad`` in one member: (name, start, end),
    the hooks from their start and the renewed truces (§13.15) from theirs, each to its
    peace, its merger into a hook, or the end of the run."""
    starts: dict[str, float] = {
        w.name: w.start for w in model_wars() if frozenset(map(str, w.sides)) == dyad
    }
    ends: dict[str, float] = {}
    for ev in evs:
        if ev.kind == "war" and ev.system == "borders" and set(str(ev.region).split("|")) == dyad:
            starts[str(ev.summary).split(": ", 1)[0]] = ev.t
        elif ev.kind == "treaty":
            ends[str(ev.summary).split("peace ending ", 1)[1].split(": ", 1)[0]] = ev.t
        elif ev.kind == "war_merged":
            ends[str(ev.summary).split(" goes on as ", 1)[0]] = ev.t
    return sorted(
        ((n, t0, ends.get(n, T1)) for n, t0 in starts.items() if t0 < T1), key=lambda x: x[1]
    )


def war_years(spells: Sequence[tuple[str, float, float]], lo: float, hi: float) -> float:
    """Years in [lo, hi) with at least one of ``spells`` going on."""
    years = {y for _, a, b in spells for y in range(int(a), int(b)) if lo <= y < hi}
    return float(len(years))


def merged(p: str) -> str:
    """The Rashidun and their successors the Umayyads as one polity (the model has no
    successions)."""
    return ARAB if p in ARABS else p


def owners_by_year(ens: Ensemble, seed: int) -> dict[float, dict[str, str]]:
    t = ens.table(seed, "borders").select(["t", "unit", "owner"]).to_pydict()
    out: dict[float, dict[str, str]] = {}
    for year, unit, owner in zip(t["t"], t["unit"], t["owner"], strict=True):
        out.setdefault(float(year), {})[unit] = merged(owner)
    return out


def population(ens: Ensemble, seed: int) -> dict[tuple[float, str], float]:
    t = ens.table(seed, "polity").select(["t", "polity", "population"]).to_pydict()
    out: dict[tuple[float, str], float] = {}
    for year, p, v in zip(t["t"], t["polity"], t["population"], strict=True):
        key = (float(year), merged(p))
        out[key] = out.get(key, 0.0) + float(v)
    return out


def iou(a: Mapping[str, str], b: Mapping[str, str], area: Mapping[str, float], p: str) -> float:
    """Unit-area weighted IoU of polity ``p`` between two ownerships (NaN if neither)."""
    both = sum(area[u] for u in area if a.get(u) == p and b.get(u) == p)
    either = sum(area[u] for u in area if a.get(u) == p or b.get(u) == p)
    return both / either if either > 0 else float("nan")


def areas(owners: Mapping[str, str], area: Mapping[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for u, p in owners.items():
        if u in area:  # land units only
            out[p] = out.get(p, 0.0) + area[u]
    return out


def q(values: Sequence[float]) -> str:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if not len(v):
        return "     -     "
    lo, med, hi = np.quantile(v, [0.05, 0.5, 0.95])
    return f"{med:6.2f} [{lo:5.2f}-{hi:5.2f}]"


def changed_units(tl_owner: Any, polity: str, before: float, after: float) -> list[str]:
    """Units owned by ``polity`` at ``after`` that were not at ``before`` (timeline)."""
    a, b = tl_owner(before), tl_owner(after)
    return sorted(str(u) for u in a if merged(str(b[u])) == polity and merged(str(a[u])) != polity)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--tag", default="p6d", help="name of the runs and figures")
    parser.add_argument(
        "--analyse-only",
        action="store_true",
        help="use the stored ensembles as they are (no runs, no identity check): analyse",
    )
    args = parser.parse_args(argv)
    paths = DataPaths.under(args.data_dir) if args.data_dir else DataPaths.default()
    figs = paths.cache_dir("figures")
    figs.mkdir(parents=True, exist_ok=True)
    runs = paths.cache_dir("runs", args.tag)
    start = time.perf_counter()

    def stamp(text: str) -> None:
        print(f"[{time.perf_counter() - start:7.1f} s] {text}", flush=True)

    area = build(paths)
    gazetteer = places(paths)
    h = history_data(area, gazetteer, paths)
    units, tl = h.units, h.timeline
    land = {str(u) for u in units.ids if not units.properties(u).get("water")}
    unit_area = {str(u): float(units.geometry(u).area) for u in units.ids if str(u) in land}

    def tl_owner(t: float) -> dict[str, str]:
        return {str(u): merged(str(p)) for u, p in tl.owner_at(t).items() if str(u) in land}

    stamp(f"units {len(units.ids)} ({len(land)} land), timeline breaks {len(tl.breaks)}")

    ens: dict[str, Ensemble] = {}
    for cls in SCENARIOS:
        factory = Members(cls, t0=T0, t1=T1)
        directory = ensemble_directory(runs, factory)

        def progress(seed: int, seconds: float, name: str = cls.__name__) -> None:
            stamp(f"{name} seed {seed}: {seconds:.0f} s")

        if args.analyse_only:
            ens[cls.__name__] = Ensemble.open(directory)
        else:
            ens[cls.__name__] = run_ensemble(
                factory, range(args.n), directory, workers=args.workers, progress=progress
            )
        stamp(f"{cls.__name__}: {len(ens[cls.__name__].seeds)} members in {directory}")
    seeds = list(ens["Historical"].seeds)
    owners = {name: [owners_by_year(e, s) for s in seeds] for name, e in ens.items()}
    pops = {name: [population(e, s) for s in seeds] for name, e in ens.items()}

    # the historical members replay the timeline exactly (P6c's check, per member)
    mismatch = 0
    for o in owners["Historical"]:
        for year in YEARS:
            expected = tl_owner(year)
            mismatch += sum(o[year].get(u) != p for u, p in expected.items())
    print(f"\nhistorical members against the timeline at {len(YEARS)} years: {mismatch} mismatches")

    summary: dict[str, Any] = {"n": len(seeds), "years": list(YEARS), "iou": {}, "area": {}}
    print("\nownership IoU against the timeline (unit area weighted; median [5-95 %])")
    for name in MODELS:
        print(f"  {name}")
        summary["iou"][name] = {}
        for p in MAIN[:3]:
            row = []
            for year in YEARS:
                vals = [iou(o[year], tl_owner(year), unit_area, p) for o in owners[name]]
                row.append(vals)
            summary["iou"][name][p] = [[float(v) for v in r] for r in row]
            print(
                f"    {p:16s} "
                + "  ".join(f"{y:.0f}: {q(r)}" for y, r in zip(YEARS, row, strict=True))
            )

    print(f"\narea per polity (10^3 km2): timeline | {' | '.join(MODELS)} (median [5-95 %])")
    for p in MAIN:
        print(f"  {p}")
        summary["area"][p] = {}
        for year in YEARS:
            ref = areas(tl_owner(year), unit_area).get(p, 0.0) / 1e9
            cols = []
            for name in MODELS:
                vals = [areas(o[year], unit_area).get(p, 0.0) / 1e9 for o in owners[name]]
                cols.append(vals)
            summary["area"][p][str(year)] = {
                "timeline": ref,
                **dict(zip(MODELS, cols, strict=True)),
            }
            print(f"    {year:5.0f}: {ref:7.0f} | " + " | ".join(q(c) for c in cols))

    print(
        "\npopulation per polity (millions): historical members | model minus historical (paired)"
    )
    summary["population"] = {}
    for p in MAIN[:3]:
        print(f"  {p}")
        summary["population"][p] = {}
        for year in YEARS:
            hist = [d.get((year, p), 0.0) / 1e6 for d in pops["Historical"]]
            line = f"    {year:5.0f}: {q(hist)}"
            summary["population"][p][str(year)] = {"Historical": hist}
            for name in MODELS:
                diff = [
                    m.get((year, p), 0.0) / 1e6 - hh for m, hh in zip(pops[name], hist, strict=True)
                ]
                below = np.mean([d < 0 for d in diff])
                summary["population"][p][str(year)][name] = diff
                line += f" | {name[8:] or 'model'}: {q(diff)} P(<0) {below:.2f}"
            print(line)

    # event timing (the model's year minus the history's)
    lonlat = next(c.lonlat for c in CITIES if c.key == "ctesiphon")
    ctesiphon = int(units.locate(area.config.projection.forward(np.asarray([lonlat])))[0])
    events: dict[str, tuple[list[str], str, float, float, str]] = {
        "363 cession to Persia": (
            changed_units(tl_owner, SAS, 362.0, 364.0),
            SAS,
            363.0,
            337.0,
            "hold",
        ),
        "591 cession to Rome": (
            changed_units(tl_owner, ROME, 590.0, 593.0),
            ROME,
            591.0,
            572.0,
            "hold",
        ),
        "fall of Ctesiphon": ([str(units.ids[ctesiphon])], ARAB, 637.0, 633.0, "hold"),
        "end of the Sasanians": (sorted(land), SAS, 651.0, 633.0, "end"),
    }
    print(
        "\nevent timing: the model's year minus the history's "
        "(median [5-95 %], members without the event)"
    )
    summary["timing"] = {}
    for label_, (us, p, ref_t, after, how) in events.items():
        print(f"  {label_} ({len(us)} units, {ref_t:.0f})")
        summary["timing"][label_] = {"units": us, "reference": ref_t}
        for name in MODELS:
            errs = []
            missing = 0
            for o in owners[name]:
                times = sorted(o)
                if how == "end":
                    held = [
                        t for t in times if t >= after and not any(o[t].get(u) == p for u in us)
                    ]
                    found = held[0] if held else None
                else:
                    found = None
                    for t in times:
                        if t >= after and sum(o[t].get(u) == p for u in us) >= 0.5 * len(us):
                            found = t
                            break
                if found is None:
                    missing += 1
                else:
                    errs.append(found - ref_t)
            summary["timing"][label_][name] = {"errors": errs, "missing": missing}
            print(f"    {name:17s} {q(errs)}  missing {missing}/{len(seeds)}")

    # war exhaustion (§13.1): early peaces and the exhaustion at the peace
    print("\ntreaties (the model's peaces; median year [5-95 %], early = before the hook's end)")
    summary["treaties"] = {}
    for name in MODELS:
        e = ens[name]
        rows: dict[str, list[float]] = {}
        early: dict[str, int] = {}
        scores: dict[str, list[float]] = {}
        ceded_n: dict[str, list[float]] = {}
        for s in seeds:
            for ev in e.events(s):
                if ev.kind != "treaty":
                    continue
                war = war_label(ev)
                rows.setdefault(war, []).append(ev.t)
                early[war] = early.get(war, 0) + ("before" in ev.summary)
                ceded_n.setdefault(war, []).append(float(ev.magnitude or 0.0))
                for c in ev.causes:
                    if c.name == "war score" and c.value is not None:
                        scores.setdefault(war, []).append(float(c.value))
        summary["treaties"][name] = {
            "t": rows,
            "early": early,
            "war_score": scores,
            "units_ceded": ceded_n,
        }
        print(f"  {name}")
        for war in sorted(rows, key=lambda w: float(np.median(rows[w]))):
            extra = f"  score {q(scores[war])}" if war in scores else ""
            print(
                f"    {war:22s} {q(rows[war])}  early {early[war]}/{len(rows[war])}"
                f"  ceded {q(ceded_n[war])}{extra}"
            )
    print("\nexhaustion X of the Sasanians and Rome (median over members)")
    summary["exhaustion"] = {}
    for name in MODELS:
        e = ens[name]
        tabs = [e.table(s, "war_exhaustion").to_pylist() for s in seeds]
        if not any(tabs):
            continue
        summary["exhaustion"][name] = {}
        line = f"  {name:17s}"
        for p in (SAS, ROME):
            med = {}
            for year in (360.0, 400.0, 530.0, 590.0, 628.0, 640.0):
                vals = [
                    float(
                        next(
                            (r["exhaustion"] for r in rows_ if r["t"] == year and r["polity"] == p),
                            0.0,
                        )
                    )
                    for rows_ in tabs
                ]
                med[year] = float(np.median(vals))
            summary["exhaustion"][name][p] = med
            line += f" | {p[7:]} " + " ".join(f"{y:.0f}:{v:.2f}" for y, v in med.items())
        print(line)

    # cohesion and succession crises (§13.3): crises and secessions, and the 628-632 check
    print("\nsuccession crises and secessions (per member: median [5-95 %])")
    summary["crises"] = {}
    for name in MODELS:
        e = ens[name]
        per: dict[str, list[float]] = {"crises": [], "sas_crises": [], "secessions": []}
        window: list[list[float]] = []
        k_sas: dict[float, list[float]] = {}
        for s in seeds:
            evs = list(e.events(s))
            crises = [ev for ev in evs if ev.kind == "succession_crisis"]
            per["crises"].append(float(len(crises)))
            sas = [ev for ev in crises if ev.region == SAS]
            per["sas_crises"].append(float(len(sas)))
            per["secessions"].append(float(sum(ev.kind == "secession" for ev in evs)))
            window.append([ev.t for ev in sas if 626.0 <= ev.t <= 634.0])
            for r in e.table(s, "cohesion").to_pylist():
                if r["polity"] == SAS and r["t"] in (500.0, 540.0, 550.0, 600.0, 628.0, 632.0):
                    k_sas.setdefault(r["t"], []).append(float(r["cohesion"]))
        hits = sum(bool(w) for w in window)
        summary["crises"][name] = {**per, "sasanian_crisis_626_634": window}
        if not any(per["crises"]):
            continue
        print(
            f"  {name:18s} crises {q(per['crises'])}  Sasanian {q(per['sas_crises'])}"
            f"  secessions {q(per['secessions'])}  Sasanian crisis in 626-634: {hits}/{len(seeds)}"
        )
        if k_sas:
            print(
                "    Sasanian cohesion "
                + "  ".join(f"{t:.0f}: {q(v)}" for t, v in sorted(k_sas.items()))
            )

    # war durations and war-crisis coincidence (the 591 pattern: a belligerent's crisis
    # during the war, and the peace's score from the crisis side)
    print("\nwar durations (years, median [5-95 %]) and war-crisis coincidence")
    starts = {w.name: w.start for w in model_wars()}
    summary["durations"] = {}
    for name in MODELS:
        e = ens[name]
        dur: dict[str, list[float]] = {}
        hits = 0
        n_treaties = 0
        crisis_scores: list[float] = []
        rate: dict[str, list[float]] = {}  # battles per war-year, per member
        declined: dict[str, list[float]] = {}
        for s in seeds:
            evs = list(e.events(s))
            n_battles: dict[str, int] = {}
            n_declined: dict[str, int] = {}
            for ev in evs:
                if ev.kind in ("battle", "battle_declined") and " (" in ev.summary:
                    war_ = ev.summary.rsplit(" (", 1)[1].split(",", 1)[0]
                    into = n_battles if ev.kind == "battle" else n_declined
                    into[war_] = into.get(war_, 0) + 1
            spells: dict[str, list[tuple[float, float]]] = {}
            for ev in evs:
                if ev.kind == "succession_crisis" and " until " in ev.summary:
                    end = float(ev.summary.split(" until ", 1)[1].split(" ", 1)[0])
                    spells.setdefault(str(ev.region), []).append((ev.t, end))
            for ev in evs:
                if ev.kind != "treaty":
                    continue
                war = war_label(ev)
                if war not in starts:
                    continue
                dur.setdefault(war, []).append(ev.t - starts[war])
                years_ = max(ev.t - starts[war], 1.0)
                rate.setdefault(war, []).append(n_battles.get(war, 0) / years_)
                declined.setdefault(war, []).append(float(n_declined.get(war, 0)))
                n_treaties += 1
                sides = str(ev.region).split("|")
                score = next((c.value for c in ev.causes if c.name == "war score"), None)
                for k, side in enumerate(sides):
                    if any(a0 < ev.t and a1 > starts[war] for a0, a1 in spells.get(side, [])):
                        hits += 1
                        if score is not None:
                            crisis_scores.append(float(score) if k == 0 else -float(score))
                        break
        summary["durations"][name] = {
            "years": dur,
            "coincident": hits,
            "treaties": n_treaties,
            "crisis_side_score": crisis_scores,
            "battles_per_year": rate,
            "declined": declined,
        }
        print(f"  {name}")
        print(
            "    "
            + "  ".join(
                f"{w[:14]}: {q(v)}" for w, v in sorted(dur.items(), key=lambda kv: starts[kv[0]])
            )
        )
        print(
            "    battles/war-year "
            + "  ".join(
                f"{w[:14]}: {q(v)}" for w, v in sorted(rate.items(), key=lambda kv: starts[kv[0]])
            )
        )
        print(
            "    battles declined "
            + "  ".join(
                f"{w[:14]}: {q(v)}"
                for w, v in sorted(declined.items(), key=lambda kv: starts[kv[0]])
            )
        )
        print(
            f"    treaties with a belligerent in crisis during the war: {hits}/{n_treaties};"
            f" war score of the crisis side {q(crisis_scores)}"
        )

    # truce and renewal (§13.15): renewed wars, the truces before them, the Rome-Persia
    # war-years and the 337-363 stretch (separate wars and truces in it)
    print("\ntruce and renewal (per member: median [5-95 %])")
    rp = frozenset((ROME, SAS))
    hooks = [(w.name, w.start, w.end) for w in model_wars() if frozenset(map(str, w.sides)) == rp]
    hist_years = war_years(hooks, 300.0, 630.0)
    print(f"  history (the hooks): Rome-Persia war-years 300-630 {hist_years:.0f}")
    summary["renewal"] = {"history_war_years": hist_years}
    for name in MODELS:
        e = ens[name]
        rn: dict[str, list[float]] = {
            k: []
            for k in (
                "renewals",
                "rp_renewals",
                "merged",
                "rp_war_years",
                "wars_337_363",
                "truces_337_363",
                "truce_years",
                "renewal_years",
            )
        }
        for s in seeds:
            evs = list(e.events(s))
            ren = [ev for ev in evs if ev.kind == "war" and ev.system == "borders"]
            rn["renewals"].append(float(len(ren)))
            rn["rp_renewals"].append(float(sum(set(str(ev.region).split("|")) == rp for ev in ren)))
            rn["merged"].append(float(sum(ev.kind == "war_merged" for ev in evs)))
            for ev in ren:
                for c in ev.causes:
                    if c.name == "years since the peace" and c.value is not None:
                        rn["truce_years"].append(float(c.value))
            rp_spells = war_spells(evs, rp)
            rn["rp_war_years"].append(war_years(rp_spells, 300.0, 630.0))
            inside = [x for x in rp_spells if x[1] < 363.0 and x[2] > 337.0]
            rn["wars_337_363"].append(float(len(inside)))
            rn["truces_337_363"].append(float(sum(337.0 <= x[2] < 363.0 for x in inside)))
            rn["renewal_years"] += [b - a for n, a, b in rp_spells if " renewal " in n]
        summary["renewal"][name] = rn
        print(
            f"  {name:18s} renewals {q(rn['renewals'])} (Rome-Persia {q(rn['rp_renewals'])},"
            f" merged into a hook {q(rn['merged'])}); truce before a renewal"
            f" {q(rn['truce_years'])} yr; Rome-Persia renewal length {q(rn['renewal_years'])}"
            f" yr\n    Rome-Persia war-years 300-630 {q(rn['rp_war_years'])}"
            f" (history {hist_years:.0f}); 337-363: wars {q(rn['wars_337_363'])},"
            f" truces {q(rn['truces_337_363'])}"
        )

    # the information peace hazard (§13.8): signals before the peace, lull years, and the
    # disagreement left at the end of each war
    print("\nbeliefs (information hazard): per war, median [5-95 %] over members")
    summary["beliefs"] = {}
    for name in MODELS:
        e = ens[name]
        tabs = [e.table(s, "war_beliefs").to_pylist() for s in seeds]
        if not any(tabs):
            continue
        bel: dict[str, dict[str, list[float]]] = {}
        for rows_ in tabs:
            by: dict[str, list[dict[str, Any]]] = {}
            for r in rows_:
                by.setdefault(str(r["war"]), []).append(r)
            for war, rs in by.items():
                if war not in starts:
                    continue
                rs.sort(key=lambda r: float(r["t"]))
                n = [float(r["won_a"]) + float(r["won_b"]) for r in rs]
                lulls = sum(1 for k, v in enumerate(n) if v == (n[k - 1] if k else 0.0))
                d = bel.setdefault(
                    war, {"signals": [], "lulls": [], "gap": [], "range": [], "paid": []}
                )
                d["signals"].append(n[-1])
                d["lulls"].append(float(lulls))
                d["gap"].append(abs(float(rs[-1]["expect_a"]) - float(rs[-1]["expect_b"])))
                d["range"].append(float(rs[-1]["range"]))
                d["paid"].append(
                    float(rs[-1].get("paid_a", 0.0) or 0.0)
                    + float(rs[-1].get("paid_b", 0.0) or 0.0)
                )
        summary["beliefs"][name] = bel
        print(f"  {name}")
        for war, d in sorted(bel.items(), key=lambda kv: starts[kv[0]]):
            print(
                f"    {war[:14]:14s} signals {q(d['signals'])}  lull years {q(d['lulls'])}"
                f"  last |E_a-E_b| {q(d['gap'])}  last range {q(d['range'])}"
                f"  last d_a+d_b {q(d['paid'])}"
            )

    # outcomes only: which units the treaties cede, against the history's (§8.2-3)
    print("\nunits ceded at the peace against the history's (Jaccard; median [5-95 %])")
    summary["cession_overlap"] = {}
    for label_, (p, before, after_t) in {
        "363 (Shapur II's war)": (SAS, 363.0, 364.0),
        "591-592 (war of 572-591)": (ROME, 591.0, 593.0),
    }.items():
        ref_units = set(changed_units(tl_owner, p, before - 1.0, after_t))
        print(f"  {label_}: history cedes {len(ref_units)} units")
        summary["cession_overlap"][label_] = {"history": sorted(ref_units)}
        for name in MODELS:
            vals, sizes = [], []
            for o in owners[name]:
                got = {u for u in o[after_t] if o[after_t][u] == p and o[before - 1.0].get(u) != p}
                union = got | ref_units
                vals.append(len(got & ref_units) / len(union) if union else float("nan"))
                sizes.append(len(got))
            summary["cession_overlap"][label_][name] = {"jaccard": vals, "ceded": sizes}
            print(f"    {name:17s} Jaccard {q(vals)}; units ceded {q(sizes)}")

    (runs / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

    # figures
    years_all = sorted(owners["Modelled"][0])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
    for ax, p in zip(axes, (SAS, ROME, ARAB), strict=True):
        ref_line = [areas(tl_owner(t), unit_area).get(p, 0.0) / 1e9 for t in years_all]
        ax.plot(years_all, ref_line, color="k", lw=1.5, label="timeline")
        for name, colour in (("Modelled", COLOURS[p]), (OUTCOMES, "#2c3e50")):
            grid = np.array(
                [
                    [areas(o[t], unit_area).get(p, 0.0) / 1e9 for t in years_all]
                    for o in owners[name]
                ]
            )
            lo, med, hi = np.quantile(grid, [0.05, 0.5, 0.95], axis=0)
            ax.fill_between(years_all, lo, hi, color=colour, alpha=0.2)
            ax.plot(years_all, med, color=colour, lw=1.0, label=f"{name} (median, 5-95 %)")
        ax.axvline(300.0, color="grey", ls=":", lw=0.8)
        ax.set_title(f"{p}: area (10^3 km2)")
        ax.set_xlabel("year CE")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / f"{args.tag}_series.png", dpi=130)
    plt.close(fig)

    dense = [float(t) for t in range(300, 701, 10)]
    fig, ax = plt.subplots(figsize=(9, 4))
    for p in (SAS, ROME, ARAB):
        for name, ls in (("Modelled", "-"), (OUTCOMES, "--")):
            grid = np.array(
                [[iou(o[t], tl_owner(t), unit_area, p) for t in dense] for o in owners[name]]
            )
            med = np.nanmedian(grid, axis=0)
            ax.plot(dense, med, color=COLOURS[p], ls=ls, label=f"{p} {name}")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("IoU with the timeline (median)")
    ax.set_xlabel("year CE")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figs / f"{args.tag}_iou.png", dpi=130)
    plt.close(fig)

    show = (400.0, 600.0, 640.0, 700.0)
    fig, axes = plt.subplots(2, len(show), figsize=(4 * len(show), 7))
    polys = {u: units.geometry(u) for u in units.ids}
    for col, year in enumerate(show):
        hist_owner = tl_owner(year)
        for r, (title, share) in enumerate(
            (
                ("timeline", {u: float(hist_owner.get(u) == SAS) for u in unit_area}),
                (
                    "Modelled: P(Sasanian)",
                    {
                        u: float(np.mean([o[year].get(u) == SAS for o in owners["Modelled"]]))
                        for u in unit_area
                    },
                ),
            )
        ):
            ax = axes[r, col]
            verts, colours = [], []
            for u, g in polys.items():
                if str(u) not in unit_area:
                    continue
                for part in getattr(g, "geoms", [g]):
                    verts.append(np.asarray(part.exterior.coords) / 1e3)
                    colours.append(plt.cm.Reds(0.15 + 0.8 * share[str(u)]))
            ax.add_collection(
                PolyCollection(verts, facecolors=colours, edgecolors="white", linewidths=0.2)
            )
            ax.autoscale_view()
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{title}, {year:.0f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / f"{args.tag}_ownership.png", dpi=130)
    plt.close(fig)
    stamp(f"figures in {figs}")
    return 1 if mismatch else 0


if __name__ == "__main__":
    raise SystemExit(main())
