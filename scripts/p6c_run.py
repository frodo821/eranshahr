"""P6c run: the Sasanian study area 200-700 CE with historical borders.

Run from the repository root (the study area, HYDE and Cliopatria must be in the cache or
``data/raw``; ``--download`` fetches Pleiades and Cliopatria if absent)::

    uv run python scripts/p6c_run.py

Builds the administrative units and the Cliopatria timeline (``scenarios.sasanian_borders``),
prints the units, the break years, the curated events against the dataset's dates (the
event-timing error of the raw timeline), the representation error (IoU per polity of the
units against the Cliopatria polygons, at key years), then runs the baseline with
``HistoricalBorders`` 200-700, checks that the run's ownership equals the timeline at every
break, and prints area and population per polity per century. Writes the run to
``<data>/cache/runs/p6c/historical/`` and the figures ``p6c_ownership.png`` (ownership maps
at key years), ``p6c_series.png`` (area and population per polity) and ``p6c_iou.png`` to
``<data>/cache/figures/``.
"""

from __future__ import annotations

import argparse
import sys
import time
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
from matplotlib.patches import Rectangle  # noqa: E402

from eranshahr.analysis.borders import (  # noqa: E402
    event_timing_errors,
    first_holding_time,
    first_losing_time,
    iou_series,
    series_by_polity,
)
from eranshahr.core.time import label  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.features.ids import FeatureId  # noqa: E402
from eranshahr.state.borders import POLITY_STATE, UNOWNED  # noqa: E402
from scenarios.sasanian import PERIOD, build, places, simulate  # noqa: E402
from scenarios.sasanian_borders import Historical, HistoryData, history_data  # noqa: E402

KEY_YEARS = (250.0, 362.0, 365.0, 400.0, 500.0, 600.0, 620.0, 640.0, 646.0, 700.0)
CENTURIES = (200.0, 300.0, 400.0, 500.0, 600.0, 700.0)
KM = 1e-3
COLOURS = {
    "polity:sasanian": "#c0392b",
    "polity:parthian": "#e67e22",
    "polity:rome": "#8e44ad",
    "polity:rashidun": "#27ae60",
    "polity:umayyad": "#16a085",
    "polity:armenia": "#2980b9",
    "polity:lakhmid": "#d4ac0d",
    "polity:ghassanid": "#a04000",
    "polity:hun": "#7f8c8d",
    "polity:hephthalite": "#5d6d7e",
    "polity:dabuyid": "#f1948a",
    str(UNOWNED): "#ecf0f1",
}
OTHER = "#b2babb"


def colour(p: str) -> str:
    return COLOURS.get(p, OTHER)


def short(p: str) -> str:
    return p.split(":", 1)[1]


def raw_event_dates(h: HistoryData) -> tuple[dict[str, float | None], dict[str, float]]:
    """For each curated event that gives its units to a polity (``to``): when the raw
    dataset timeline does the same, against the event's date. If ``to`` already held most
    of the units just before the event in the corrected timeline (the event prolongs a
    hold, e.g. the Sasanian east 644-650), the comparison is instead when the raw timeline
    takes most of them from ``to`` against the event's ``until``. Keys
    ``"<event> (start)"`` / ``"<event> (end)"``."""
    observed: dict[str, float | None] = {}
    reference: dict[str, float] = {}
    tl, raw = h.timeline, h.raw
    for name, e in tl.events.items():
        k = tl.index_at(e.t)
        us = [u for u in tl.units if tl.origin[k].get(u) == name]
        if e.to is None or not us:
            continue
        before = tl.owners[max(k - 1, 0)]  # the corrected owners just before the event
        if sum(before[u] == e.to for u in us) >= 0.5 * len(us):
            key = f"{name} (end)"
            reference[key] = e.until
            observed[key] = first_losing_time(raw.breaks, raw.owners, us, e.to, after=e.t - 30.0)
        else:
            key = f"{name} (start)"
            reference[key] = e.t
            observed[key] = first_holding_time(raw.breaks, raw.owners, us, e.to, after=e.t - 30.0)
    return observed, reference


def draw_owners(ax: Any, units: Any, owners: dict[str, str], title: str) -> None:
    polys, colours = [], []
    for u in units.ids:
        g = units.geometry(u)
        for part in getattr(g, "geoms", [g]):
            polys.append(np.asarray(part.exterior.coords) * KM)
            colours.append(colour(str(owners[u])))
    ax.add_collection(PolyCollection(polys, facecolors=colours, edgecolors="white", linewidths=0.3))
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--download", action="store_true", help="fetch Pleiades, Cliopatria")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--t1", type=float, default=PERIOD[1])
    args = parser.parse_args(argv)
    paths = DataPaths.under(args.data_dir) if args.data_dir else DataPaths.default()
    figs = paths.cache_dir("figures")
    figs.mkdir(parents=True, exist_ok=True)
    runs = paths.cache_dir("runs", "p6c")
    start = time.perf_counter()

    def stamp(text: str) -> None:
        print(f"[{time.perf_counter() - start:7.1f} s] {text}", flush=True)

    area = build(paths)
    gazetteer = places(paths, download=args.download)
    h = history_data(area, gazetteer, paths, download=args.download)
    units = h.units
    unit_area = {str(u): float(units.geometry(u).area) for u in units.ids}
    stamp(
        f"units {len(units.ids)} (median {np.median(list(unit_area.values())) / 1e6:,.0f} km2); "
        f"Cliopatria rows {len(h.rows)}; breaks raw {len(h.raw.breaks)}, "
        f"curated {len(h.timeline.breaks)}; relations {len(h.relations)}"
    )

    # -- curated events against the dataset -------------------------------------------
    observed, reference = raw_event_dates(h)
    errors = event_timing_errors(observed, reference)
    print("\ncurated events (date, units) and the raw dataset's date for them:")
    for name, e in h.timeline.events.items():
        k = h.timeline.index_at(e.t)
        n = sum(1 for u in units.ids if h.timeline.origin[k].get(u) == name)
        print(f"  {label(e.t):>7}-{label(e.until):<7} {name:<48} {n:3d} units")
    print("event-timing error of the raw timeline (raw - curated, years):")
    for key, err in errors.items():
        raw = observed[key]
        raw_text = "never" if raw is None else label(raw)
        print(f"  {key:<56} curated {label(reference[key]):>7}  raw {raw_text:>7}  {err:+.0f}")

    # -- representation error ---------------------------------------------------------
    domain = units.domain()  # the land the units cover
    iou_years = (250.0, 300.0, 400.0, 500.0, 600.0, 640.0, 680.0)
    iou = iou_series(units, h.raw.owner_at, h.rows, iou_years, domain)
    main_polities = tuple(
        FeatureId(p)
        for p in ("polity:sasanian", "polity:rome", "polity:rashidun", "polity:umayyad")
    )
    print("\nIoU of the units with the Cliopatria polygons (raw timeline; area, in the domain):")
    print("  " + "year".rjust(6) + "".join(f"{short(p):>11}" for p in main_polities))
    for y, d in iou.items():
        cells = "".join(f"{d[p]:11.2f}" if p in d else f"{'-':>11}" for p in main_polities)
        print(f"  {label(y):>6}{cells}")

    # -- the run ------------------------------------------------------------------------
    t = time.perf_counter()
    sim = simulate(area, Historical, seed=args.seed, t1=args.t1, places=gazetteer)
    border_system = next(s for s in sim.systems if s.name == "borders")
    sim.run()
    stamp(f"historical run {PERIOD[0]:g}-{args.t1:g}: {time.perf_counter() - t:.1f} s")
    stamp(sim.timings_text())
    sim.write(runs / "historical")
    history = border_system.history
    mismatches = [
        b
        for b, own in zip(h.timeline.breaks, h.timeline.owners, strict=True)
        if b <= args.t1 and dict(history.at(b).owner) != dict(own)
    ]
    final = sim.state[POLITY_STATE].value
    print(
        f"\nrun ownership vs timeline at {sum(b <= args.t1 for b in h.timeline.breaks)} breaks: "
        f"{len(mismatches)} mismatches; border changes applied {len(history) - 1}; "
        f"active polities at the end: {', '.join(short(p) for p in final.active)}"
    )

    series = series_by_polity(sim.recorder.rows("borders"), sim.recorder.rows("polity"), unit_area)
    print("\narea (1000 km2) and population (M) per polity at the start of each century:")
    shown = [p for p in series if p != str(UNOWNED) and max(series[p]["area"]) > 0]
    for c in CENTURIES:
        if c > args.t1:
            break
        parts: list[str] = []
        for p in shown:
            s = series[p]
            if c in s["t"]:
                i = s["t"].index(c)
                if s["area"][i] > 0:
                    parts.append(
                        f"{short(p)} {s['area'][i] / 1e9:,.0f} / {s['population'][i] / 1e6:.2f}"
                    )
        print(f"  {label(c):>6}  " + "; ".join(parts))

    # -- figures ------------------------------------------------------------------------
    years = [y for y in KEY_YEARS if y <= args.t1] or [PERIOD[0]]
    cols = 5
    rows_n = (len(years) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 2.6 * rows_n))
    for ax, y in zip(np.ravel(axes), years, strict=False):
        draw_owners(ax, units, dict(history.at(y).owner), label(y))
    for ax in np.ravel(axes)[len(years) :]:
        ax.axis("off")
    legend = [p for p in COLOURS if any(p in o.values() for o in h.timeline.owners)]
    fig.legend(
        handles=[Rectangle((0, 0), 1, 1, color=colour(p)) for p in legend],
        labels=[short(p) for p in legend],
        loc="lower center",
        ncol=len(legend),
        fontsize=8,
    )
    fig.suptitle("P6c historical borders: unit ownership (Cliopatria v0.2.2 + curated events)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    path = figs / "p6c_ownership.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    stamp(f"wrote {path}")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for p in shown:
        s = series[p]
        if max(s["area"]) < 50e9:  # the small polities clutter the plot
            continue
        a1.plot(s["t"], np.asarray(s["area"]) / 1e9, color=colour(p), label=short(p))
        a2.plot(s["t"], np.asarray(s["population"]) / 1e6, color=colour(p), label=short(p))
    a1.set_ylabel("area (1000 km2)")
    a2.set_ylabel("population (M)")
    a2.set_xlabel("year CE")
    a1.legend(fontsize=8, ncol=4)
    for e in h.timeline.events.values():
        for ax in (a1, a2):
            ax.axvline(e.t, color="0.8", lw=0.6, zorder=0)
    fig.suptitle(f"P6c: area and population per polity (historical borders, seed {args.seed})")
    fig.tight_layout()
    path = figs / "p6c_series.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    stamp(f"wrote {path}")

    dense = np.arange(PERIOD[0], args.t1 + 1, 10.0)
    iou_dense = iou_series(units, h.raw.owner_at, h.rows, dense, domain)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for p in main_polities:
        ys = [iou_dense[y].get(p, np.nan) for y in iou_dense]
        ax.plot(list(iou_dense), ys, color=colour(p), label=short(p))
    ax.set_ylim(0, 1)
    ax.set_ylabel("IoU units vs polygons")
    ax.legend(fontsize=8)
    ax.set_title("P6c: representation error of the units (raw timeline vs Cliopatria)")
    fig.tight_layout()
    path = figs / "p6c_iou.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    stamp(f"wrote {path}")
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
