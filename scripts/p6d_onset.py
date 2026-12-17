"""P6d.3 run: war onset (``docs/p6-borders.md`` §13.16) and its one-term-at-a-time ablation.

Run from the repository root (the study area, HYDE, CHELSA and Cliopatria in the cache)::

    uv run python scripts/p6d_onset.py [--n 8] [--workers 8] [--tag p6d_onset]

Runs ``ModelledOnset`` (branch 300: no Roman-Persian war hooks, the wars come from the
onset hazard and the renewed truces) and its nine ablations ``ModelledOnsetNo<Term>``
(one term of the hazard neutral each) with the same seeds (common random numbers),
200-700 CE, and prints the survey's §7.2 checks per scenario (median [5-95 %] over the
members): the Roman-Persian wars and war-years in 300-630, the peace lengths between
them, onset wars per polity and century, the share of onsets that fall in the opponent's
succession crisis (against the chance share), and the Sasanians' survival and ownership
IoU against the timeline at 400, 500 and 600; then, per check, the term whose removal
moves the median most. Nothing is tuned. Writes ``<data>/cache/runs/<tag>/summary.json``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # make the repository's `scenarios` package importable
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eranshahr.analysis import Ensemble, ensemble_directory, run_ensemble  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from scenarios.sasanian import Members, build, places  # noqa: E402
from scenarios.sasanian_borders import (  # noqa: E402
    ModelledOnset,
    ModelledOnsetNoClaims,
    ModelledOnsetNoFitness,
    ModelledOnsetNoFood,
    ModelledOnsetNoLength,
    ModelledOnsetNoParity,
    ModelledOnsetNoRivalry,
    ModelledOnsetNoShift,
    ModelledOnsetNoSteppe,
    ModelledOnsetNoWeakness,
    ModelledOnsetProduct,
    history_data,
)

T0, T1 = 200.0, 700.0
LO, HI = 300.0, 630.0
YEARS = (400.0, 500.0, 600.0)
SAS, ROME = "polity:sasanian", "polity:rome"
RP = frozenset((SAS, ROME))
SCENARIOS = (
    ModelledOnset,
    ModelledOnsetNoLength,
    ModelledOnsetNoParity,
    ModelledOnsetNoShift,
    ModelledOnsetNoRivalry,
    ModelledOnsetNoClaims,
    ModelledOnsetNoWeakness,
    ModelledOnsetNoFood,
    ModelledOnsetNoSteppe,
    ModelledOnsetNoFitness,
    ModelledOnsetProduct,
)
HISTORY = {  # survey §7.2 (Dodgeon & Lieu 1991; Greatrex & Lieu 2002; counts 要確認)
    "rp_wars": "~9 (5-15)",
    "rp_war_years": "~110-130 (60-160)",
    "peace_median": "~15",
}


END_REASONS = ("treaty", "merged", "stopped")
"""How a war's end is recorded, in the order that wins a tie (a peace in the year of the
stop is the peace; ``docs/evaluation-criteria.md`` G-9, L-5)."""


def war_ends(evs: Sequence[Any]) -> dict[str, tuple[float, str, Any]]:
    """Each war's end: the first of its peace (``treaty``), its merge into a hook
    (``war_merged``) and its stop (``war_stopped``: a side is no longer a polity of the run,
    ``docs/p6-borders.md`` §13.26 1; emitted by the war system or the border model, the
    first counts): ``{name: (t, reason, event)}``. Runs before the stop fix still record a
    peace at the nominal end after the stop: the stop is the end."""
    seen: dict[str, dict[str, tuple[float, Any]]] = defaultdict(dict)
    for ev in evs:
        s = str(ev.summary)
        if ev.kind == "treaty":
            name, why = s.split("peace ending ", 1)[1].split(": ", 1)[0], "treaty"
        elif ev.kind == "war_merged":
            name, why = s.split(" goes on as ", 1)[0], "merged"
        elif ev.kind == "war_stopped":
            name, why = s.split(" stops: ", 1)[0], "stopped"
        else:
            continue
        if why not in seen[name] or float(ev.t) < seen[name][why][0]:
            seen[name][why] = (float(ev.t), ev)
    out = {}
    for name, d in seen.items():
        why = min(d, key=lambda k: (d[k][0], END_REASONS.index(k)))
        out[name] = (d[why][0], why, d[why][1])
    return out


def wars(evs: Sequence[Any]) -> list[tuple[str, frozenset[str], float, float, bool]]:
    """The border model's own wars of a member (renewed truces and onsets; the hooks
    are not logged by the border model): (name, sides, start, end, onset); the end is the
    first of the peace, the merge and the stop (:func:`war_ends`), ``T1`` if none."""
    starts: dict[str, tuple[frozenset[str], float, bool]] = {}
    for ev in evs:
        if ev.kind == "war" and ev.system == "borders":
            name = str(ev.summary).split(": ", 1)[0]
            sides = frozenset(str(ev.region).split("|"))
            starts[name] = (sides, ev.t, "(onset" in str(ev.summary))
    ends = war_ends(evs)
    return sorted(
        ((n, s, t0, ends[n][0] if n in ends else T1, o) for n, (s, t0, o) in starts.items()),
        key=lambda x: x[2],
    )


def initiators(evs: Sequence[Any]) -> dict[str, str]:
    """Onset war name -> initiator (the first side of its summary)."""
    out = {}
    for ev in evs:
        if ev.kind == "war" and ev.system == "borders" and "(onset" in str(ev.summary):
            name, rest = str(ev.summary).split(": ", 1)
            out[name] = rest.split(" against ", 1)[0]
    return out


def crises(evs: Sequence[Any]) -> dict[str, list[tuple[float, float]]]:
    """Succession crises per polity: [(start, end)]."""
    out: dict[str, list[tuple[float, float]]] = {}
    for ev in evs:
        if ev.kind == "succession_crisis":
            end = float(str(ev.summary).split(" until ", 1)[1].split(" ", 1)[0])
            out.setdefault(str(ev.region), []).append((ev.t, end))
    return out


CRISIS_PENALTY = 0.5  # BorderModelParams.crisis_penalty (the default of every scenario here)
WAR_MORTALITY = 0.01  # DemographyParams.war_mortality (the default of every scenario here)
PRODUCT = re.compile(r"X=([\d.]+), ([\d.]+); war score ([+-][\d.]+)")
INFORMATION = re.compile(
    r"beliefs ([\d.]+), ([\d.]+); costs ([\d.e+-]+), ([\d.e+-]+); paid ([\d.]+), ([\d.]+)"
)
DRIVERS = ("collapse", "weariness", "score", "crisis", "information", "costs", "end")


def driver(ev: Any) -> str:
    """What made a treaty (§13.19): ``collapse`` (a side's material exhaustion), the war's
    end (``end``), or for an early peace the largest term of the willingness ``u`` summed
    over both sides as ``-ln(1 - .)`` (``weariness``: this war's ``X``; ``score``: the
    loser's ``|s|``; ``crisis``), or with beliefs whether they agree without the costs
    (``information``: ``E_a - E_b + d_a + d_b <= 0``), the costs open the range
    (``costs``) or only the weariness of the war shrinking the demands does
    (``weariness``, §13.21; the detail's two-decimal rounding counts as costs)."""
    summary = str(ev.summary)
    if "collapse before" in summary:
        return "collapse"
    cause = next((c for c in ev.causes if c.name == "early peace" and c.detail), None)
    if cause is None:
        return "end"
    detail = str(cause.detail)
    m = INFORMATION.search(detail)
    if m:
        ea, eb, ca, cb, da, db = (float(v) for v in m.groups())
        if ea - eb + da + db <= 0:
            return "information"
        # the costs open the range by themselves, else the weariness of the war (§13.21)
        opened = ea - ca + da <= eb + cb - db + 0.005
        return "costs" if opened or "weary" not in detail else "weariness"
    m = PRODUCT.search(detail)
    if not m:
        return "end"
    xa, xb, sc = (float(v) for v in m.groups())
    terms = {
        "weariness": -math.log(max(1e-12, 1 - xa)) - math.log(max(1e-12, 1 - xb)),
        "score": -math.log(max(1e-12, 1 - min(abs(sc), 0.999999))),
        "crisis": detail.count("crisis in ") * -math.log(1 - CRISIS_PENALTY),
    }
    return max(terms, key=lambda k: terms[k])


def in_crisis(c: Mapping[str, list[tuple[float, float]]], p: str, t: float) -> bool:
    return any(a - 1e-9 <= t < b - 1e-9 for a, b in c.get(p, ()))


def iou(a: Mapping[str, str], b: Mapping[str, str], area: Mapping[str, float], p: str) -> float:
    both = sum(area[u] for u in area if a.get(u) == p and b.get(u) == p)
    either = sum(area[u] for u in area if a.get(u) == p or b.get(u) == p)
    return both / either if either > 0 else float("nan")


def member(
    ens: Ensemble,
    seed: int,
    tl_owner: Mapping[float, Mapping[str, str]],
    area: Mapping[str, float],
) -> dict[str, Any]:
    """The checks of one member."""
    evs = ens.events(seed).events
    ws = wars(evs)
    rp = [w for w in ws if w[1] == RP]
    rp_in = [w for w in rp if LO <= w[2] < HI]
    years = {y for _, _, a, b, _ in rp for y in range(int(a), int(b)) if LO <= y < HI}
    gaps = [b[2] - a[3] for a, b in itertools.pairwise(rp) if LO <= b[2] < HI]
    rp_names = {w[0] for w in rp_in}
    ended = [
        driver(ev)
        for ev in evs
        if ev.kind == "treaty"
        and str(ev.summary).split("peace ending ", 1)[1].split(": ", 1)[0] in rp_names
    ]
    onsets = [w for w in ws if w[4] and w[2] >= LO]
    per: dict[str, int] = {}
    for w in onsets:
        for s in w[1]:
            per[s] = per.get(s, 0) + 1
    t = ens.table(seed, "polity").select(["t", "polity"]).to_pydict()
    alive = {(float(y), p) for y, p in zip(t["t"], t["polity"], strict=True) if y >= LO}
    centuries = len(alive) / 100.0
    c = crises(evs)
    who = initiators(evs)
    hit = [in_crisis(c, next(iter(w[1] - {who[w[0]]}), ""), w[2]) for w in onsets if w[0] in who]
    rows = ens.table(seed, "war_onset").select(["t", "a", "b"]).to_pydict()
    chance = [
        (in_crisis(c, a, y) + in_crisis(c, b, y)) / 2.0
        for y, a, b in zip(rows["t"], rows["a"], rows["b"], strict=True)
        if y >= LO
    ]
    b = ens.table(seed, "borders").select(["t", "unit", "owner"]).to_pydict()
    owners: dict[float, dict[str, str]] = {}
    for y, u, o in zip(b["t"], b["unit"], b["owner"], strict=True):
        if float(y) in YEARS:
            owners.setdefault(float(y), {})[u] = o
    losses = ens.table(seed, "war_losses")
    civil_deaths = 0.0
    if losses.num_rows:  # §13.21: demography's war deaths ~ war_mortality x exposure
        lr = losses.select(["civil", "exposure"]).to_pydict()
        civil_deaths = WAR_MORTALITY * sum(
            x for c, x in zip(lr["civil"], lr["exposure"], strict=True) if c
        )
    dem = ens.table(seed, "demography").select(["war_deaths"]).to_pydict()
    war_deaths = float(sum(dem["war_deaths"]))
    civil_wars = sum(1 for ev in evs if ev.kind == "secession" and "secede as" in str(ev.summary))
    return {
        "civil_deaths": civil_deaths,
        "war_deaths": war_deaths,
        "civil_wars": civil_wars,
        "rp_wars": len(rp_in),
        "rp_war_years": len(years),
        "rp_onsets": sum(1 for w in rp_in if w[4]),
        "peace": gaps,
        "lengths": [b - a for _, _, a, b, _ in rp_in],
        "drivers": ended,
        "onsets": len(onsets),
        "onsets_per_polity_century": 2.0 * len(onsets) / centuries if centuries else 0.0,
        "sas_onsets_per_century": per.get(SAS, 0) / ((T1 - LO) / 100.0),
        "rome_onsets_per_century": per.get(ROME, 0) / ((T1 - LO) / 100.0),
        "crisis_share": float(np.mean(hit)) if hit else float("nan"),
        "crisis_chance": float(np.mean(chance)) if chance else float("nan"),
        "sas_alive": {y: any(o == SAS for o in owners[y].values()) for y in YEARS},
        "sas_iou": {y: iou(owners[y], tl_owner[y], area, SAS) for y in YEARS},
    }


def q(values: Sequence[float]) -> tuple[float, float, float]:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if not len(v):
        return (float("nan"),) * 3
    lo, med, hi = np.quantile(v, [0.05, 0.5, 0.95])
    return float(med), float(lo), float(hi)


def fmt(m: tuple[float, float, float], digits: int = 1) -> str:
    return f"{m[0]:.{digits}f} [{m[1]:.{digits}f}-{m[2]:.{digits}f}]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tag", default="p6d_onset", help="name of the runs")
    parser.add_argument("--analyse-only", action="store_true", help="use the stored runs")
    args = parser.parse_args(argv)
    paths = DataPaths.under(args.data_dir) if args.data_dir else DataPaths.default()
    runs = paths.cache_dir("runs", args.tag)
    start = time.perf_counter()

    def stamp(text: str) -> None:
        print(f"[{time.perf_counter() - start:7.1f} s] {text}", flush=True)

    area = build(paths)
    h = history_data(area, places(paths), paths)
    units, tl = h.units, h.timeline
    land = {str(u) for u in units.ids if not units.properties(u).get("water")}
    unit_area = {str(u): float(units.geometry(u).area) for u in units.ids if str(u) in land}
    tl_owner = {
        y: {str(u): str(p) for u, p in tl.owner_at(y).items() if str(u) in land} for y in YEARS
    }

    results: dict[str, list[dict[str, Any]]] = {}
    for cls in SCENARIOS:
        factory = Members(cls, t0=T0, t1=T1)
        directory = ensemble_directory(runs, factory)

        def progress(seed: int, seconds: float, name: str = cls.__name__) -> None:
            stamp(f"{name} seed {seed}: {seconds:.0f} s")

        if args.analyse_only:
            if not directory.exists():  # runs of earlier code: the scenario's only ensemble
                found = sorted(p for p in directory.parent.glob("*") if p.is_dir())
                if len(found) != 1:
                    stamp(f"{cls.__name__}: no single stored ensemble, skipped")
                    continue
                directory = found[0]
            ens = Ensemble.open(directory)
        else:
            ens = run_ensemble(
                factory, range(args.n), directory, workers=args.workers, progress=progress
            )
        results[cls.__name__] = [member(ens, s, tl_owner, unit_area) for s in ens.seeds]
        stamp(f"{cls.__name__}: {len(ens.seeds)} members in {directory}")

    def summary(rs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        peace = [g for r in rs for g in r["peace"]]
        out: dict[str, Any] = {
            k: q([r[k] for r in rs])
            for k in (
                "rp_wars",
                "rp_war_years",
                "rp_onsets",
                "onsets",
                "onsets_per_polity_century",
                "sas_onsets_per_century",
                "rome_onsets_per_century",
                "crisis_share",
                "crisis_chance",
                "civil_deaths",
                "war_deaths",
                "civil_wars",
            )
        }
        out["peace"] = (
            tuple(float(x) for x in np.quantile(peace, [0.5, 0.25, 0.75]))
            if peace
            else (float("nan"),) * 3
        )
        out["peace_n"] = len(peace)
        lengths = [x for r in rs for x in r["lengths"]]
        out["length"] = (
            tuple(float(x) for x in np.quantile(lengths, [0.5, 0.25, 0.75]))
            if lengths
            else (float("nan"),) * 3
        )
        drivers = [d for r in rs for d in r["drivers"]]
        out["drivers_n"] = len(drivers)
        for d in DRIVERS:
            out[f"by_{d}"] = drivers.count(d) / len(drivers) if drivers else float("nan")
        for y in YEARS:
            out[f"sas_alive_{y:.0f}"] = float(np.mean([r["sas_alive"][y] for r in rs]))
            out[f"sas_iou_{y:.0f}"] = q([r["sas_iou"][y] for r in rs])
        return out

    table = {name: summary(rs) for name, rs in results.items()}
    print(f"\nhistory (survey §7.2): {HISTORY}")
    print("median [5-95 %] over the members; peace: median [quartiles] pooled")
    keys = (
        ("rp_wars", "R-P wars 300-630", 1),
        ("rp_war_years", "R-P war-years", 0),
        ("length", "R-P war length (yr)", 1),
        ("peace", "R-P peace (yr)", 1),
        ("onsets_per_polity_century", "onsets/polity/century", 2),
        ("sas_onsets_per_century", "Sasanian onsets/century", 1),
        ("crisis_share", "onsets in target crisis", 2),
        ("crisis_chance", "  chance", 2),
        *((f"sas_iou_{y:.0f}", f"Sasanian IoU {y:.0f}", 2) for y in YEARS),
        ("civil_wars", "civil wars (secessions)", 0),
        ("civil_deaths", "civil-war deaths", 0),
        ("war_deaths", "all war deaths", 0),
    )
    for name, s in table.items():
        print(f"\n{name}")
        for k, label, d in keys:
            print(f"  {label:26s} {fmt(s[k], d)}")
        ends = ", ".join(f"{d} {s[f'by_{d}']:.2f}" for d in DRIVERS if s[f"by_{d}"] > 0)
        print(f"  {'R-P peaces (n ' + str(s['drivers_n']) + ')':26s} {ends}")
        alive = ", ".join(f"{y:.0f}: {s[f'sas_alive_{y:.0f}']:.2f}" for y in YEARS)
        print(f"  {'Sasanians alive':26s} {alive}")
    base = table[SCENARIOS[0].__name__]
    print("\nthe ablation moving each check's median most (vs ModelledOnset)")
    for k, label, d in keys:
        deltas = {
            n: s[k][0] - base[k][0] for n, s in table.items() if n.startswith("ModelledOnsetNo")
        }
        finite = {n: v for n, v in deltas.items() if np.isfinite(v)}
        if finite:
            n = max(finite, key=lambda x: abs(finite[x]))
            print(f"  {label:26s} {n.removeprefix('ModelledOnset')}: {finite[n]:+.{d}f}")
    runs.mkdir(parents=True, exist_ok=True)
    name = "summary.json" if not args.analyse_only else "summary-reanalysis.json"
    (runs / name).write_text(json.dumps(table, indent=1, default=str))
    stamp(f"summary in {runs / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
