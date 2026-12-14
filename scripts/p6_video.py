"""P6 video: the historical timeline and one model member side by side, a frame a year.

Run from the repository root after ``scripts/p6d_run.py`` (its stored ensembles are read)::

    uv run python scripts/p6_video.py               # stills, then the video
    uv run python scripts/p6_video.py --stills-only

Left: the historical member (the Cliopatria timeline with the curated events). Right: one
member of :class:`~scenarios.sasanian_borders.Modelled` (the border model, the "product"
peace form, the same seed): by default the member of the stored ensemble whose Sasanian
area is closest to the ensemble median (mean absolute difference over the years after the
branch). That member is run once more with the border model's diagnostic ``armies``
table (``army_table``; the run is otherwise the same, which is checked against the stored
member), for the armies' positions, trails and sieges.

Each frame: unit ownership in the colours of the P6c/P6d figures (rebels and other new
polities in a pastel palette), occupied units (controller not the owner) hatched in the
occupier's colour, armies as markers (size: condition) with the year's march as a trail,
battles as bursts, sieges as rings, units changing hands by treaty flashing; an event
ticker from the causal event log (wars, renewed truces and their mergers into hooks, peaces
with units ceded, battles between states, succession crises, secessions, polities
ending), fading; below, the population (millions) of the Sasanians, Rome, the Arabs and
the others in both runs with a moving cursor.

Writes ``<name>.mp4`` (``--name``, default ``p6_video``; H.264, yuv420p, 1920x1080) and
the stills ``<name>_<year>.png`` to ``<data>/cache/figures/``; the rerun member to
``<data>/cache/runs/p6_video/<tag>/seed-<seed>/`` (``--tag``: the runs read; reused when
there, ``--rerun`` runs it again). The model is the current code's: run it with the
``--tag`` of runs made with the same code (the script reports whether the rerun's borders
equal the stored member's).
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # make the repository's `scenarios` package importable
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from eranshahr.analysis import Ensemble, run_ensemble  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.systems.border_model import BorderModelParams  # noqa: E402
from scenarios.sasanian import Members, build, places  # noqa: E402
from scenarios.sasanian_borders import Modelled, history_data  # noqa: E402
from scenarios.sasanian_cities import CITIES  # noqa: E402

T0, T1 = 200.0, 700.0
BRANCH = 300.0
STILLS = (363.0, 591.0, 640.0)
FPS = 11
KM = 1e-3
SAS, ROME = "polity:sasanian", "polity:rome"
ARABS = ("polity:rashidun", "polity:umayyad")
COLOURS = {  # as scripts/p6c_run.py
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
    "polity:none": "#ecf0f1",
}
OTHER = "#b2babb"
NEW = (  # rebels and other polities the model founds: creams, peaches and tans
    "#f9e79f",
    "#fad7a0",
    "#f5cba7",
    "#fcf3cf",
    "#f8c471",
    "#edbb99",
    "#fdebd0",
    "#e5c494",
)
GROUPS = (("Sasanian", "#c0392b"), ("Rome", "#8e44ad"), ("Arab", "#27ae60"), ("others", "#7f8c8d"))
FADE = (1.0, 0.75, 0.5, 0.3)  # ticker lines by age in years
BURST = (1.0, 0.45, 0.2)  # battles and cessions by age in years


class ModelledArmies(Modelled):
    """:class:`Modelled` with the border model's diagnostic ``armies`` table."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(army_table=True)


def base_polity(p: str) -> str:
    return p.split("-rebels-", 1)[0]


def colour(p: str) -> str:
    if p in COLOURS:
        return COLOURS[p]
    if "-rebels-" in p:
        return NEW[sum(map(ord, p)) % len(NEW)]
    return OTHER


def name(p: str) -> str:
    if "-rebels-" in p:
        return f"{name(base_polity(p))} rebels"
    return p.split(":", 1)[-1].replace("_", " ").title()


def group(p: str) -> str:
    if p == SAS:
        return "Sasanian"
    if p == ROME:
        return "Rome"
    if p in ARABS:
        return "Arab"
    return "others"


def names_in(text: str) -> str:
    return re.sub(r"polity:[\w\-.]+", lambda m: name(m.group(0)), text)


class Run:
    """One member's frames: owners and controllers per year, armies, events, population."""

    def __init__(self, ens: Ensemble, seed: int, label: str) -> None:
        self.label = label
        b = ens.table(seed, "borders").to_pydict()
        self.owner: dict[float, dict[str, str]] = defaultdict(dict)
        self.controller: dict[float, dict[str, str]] = defaultdict(dict)
        for t, u, o, c in zip(b["t"], b["unit"], b["owner"], b["controller"], strict=True):
            self.owner[t][u] = o
            self.controller[t][u] = c
        self.armies: dict[float, list[dict[str, Any]]] = defaultdict(list)
        if "armies" in ens.tables():
            for r in ens.table(seed, "armies").to_pylist():
                self.armies[r["t"]].append(r)
        self.events = list(ens.events(seed).events)
        pop: dict[str, dict[float, float]] = {g: defaultdict(float) for g, _ in GROUPS}
        p = ens.table(seed, "polity").select(["t", "polity", "population"]).to_pydict()
        for t, pol, n in zip(p["t"], p["polity"], p["population"], strict=True):
            pop[group(pol)][t] += n / 1e6
        self.years = sorted(self.owner)
        self.population = {g: np.array([pop[g][t] for t in self.years]) for g, _ in GROUPS}
        self.by_year: dict[float, list[Any]] = defaultdict(list)
        for e in self.events:
            self.by_year[float(e.t)].append(e)

    def battles(self, year: float) -> list[Any]:
        return [e for e in self.by_year.get(year, []) if e.kind == "battle"]

    def ceded(self, year: float) -> set[str]:
        """Units changing hands by a treaty between states (not civil wars) in ``year``."""
        out: set[str] = set()
        for e in self.by_year.get(year, []):
            s = e.summary
            if e.kind == "border_change" and s.startswith("treaty:") and "civil war" not in s:
                out.update(r for r in str(e.region).split("|") if r.startswith("unit:"))
        return out

    def ticker(self, year: float, near: Mapping[str, str]) -> list[str]:
        lines: list[str] = []
        secessions: dict[str, int] = defaultdict(int)
        rebels_end = 0
        for e in self.by_year.get(year, []):
            s, k = str(e.summary), e.kind
            if k == "war":
                lines.append("War: " + names_in(s.split(" until ")[0]))
            elif k == "treaty" and "civil war" not in s:
                lines.append("Peace: " + names_in(s.split(" (")[0].removeprefix("peace ending ")))
            elif k == "border_change" and not s.startswith(
                ("timeline:", "relation:", "campaign:", "secession:", "treaty: treaty", "end:")
            ):
                text = names_in(s.replace(" or polities", ""))
                lines.append(text[:1].upper() + text[1:])
            elif k == "battle" and "civil war" not in s:
                where = near.get(str(e.region), str(e.region))
                lines.append(f"Battle {where}: " + names_in(s.split(" at ")[0]))
            elif k == "succession_crisis" and "-rebels-" not in str(e.region):
                lines.append(f"Succession crisis: {name(str(e.region))}")
            elif k == "secession":
                parent = base_polity(str(e.region))
                secessions[parent] += max(1, s.count("-rebels-"))
            elif k == "polity_ended":
                if "-rebels-" in s:
                    rebels_end += s.count("-rebels-") or 1
                else:
                    lines.append("Ends: " + names_in(s))
            elif k == "war_merged":
                lines.append("Merged: " + names_in(s.split(" (", 1)[0]))
            elif k == "polity_founded":
                lines.append("Founded: " + names_in(s))
        for parent, n in sorted(secessions.items()):
            lines.append(f"Secession: {n} province{'s' * (n > 1)} of {name(parent)} revolt")
        if rebels_end:
            lines.append(f"{rebels_end} rebel polit{'ies' if rebels_end > 1 else 'y'} end")
        return [f"{year:.0f}  {line}"[:96] for line in lines]


def representative(ens: Ensemble, area: Mapping[str, float]) -> tuple[int, dict[int, float]]:
    """The member whose Sasanian area is closest to the ensemble median (mean absolute
    difference over the years after the branch, thousand km²)."""
    series: dict[int, dict[float, float]] = {}
    for s in ens.seeds:
        t = ens.table(s, "borders").select(["t", "unit", "owner"]).to_pydict()
        a: dict[float, float] = defaultdict(float)
        for y, u, o in zip(t["t"], t["unit"], t["owner"], strict=True):
            if o == SAS and y >= BRANCH:
                a[y] += area.get(u, 0.0)
        series[s] = a
    seeds = sorted(series)
    years = sorted(series[seeds[0]])
    m = np.array([[series[s].get(y, 0.0) for y in years] for s in seeds])
    dev = np.mean(np.abs(m - np.median(m, axis=0)), axis=1) / 1e9
    return seeds[int(np.argmin(dev))], {s: float(d) for s, d in zip(seeds, dev, strict=True)}


def stored(runs: Path, scenario: str) -> Ensemble:
    """The latest stored ensemble of ``scenario`` under ``runs``."""
    found = sorted((runs / scenario).glob("*/manifest.json"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit(f"no stored {scenario} ensemble under {runs}: run scripts/p6d_run.py")
    return Ensemble.open(found[-1].parent)


class Panel:
    """A map panel: the units, the hatching, armies, bursts, rings and the ticker."""

    def __init__(self, ax: Any, ids: Sequence[str], verts: Sequence[Any], title: str) -> None:
        self.ax, self.ids = ax, ids
        self.verts = verts
        self.coll = PolyCollection(
            [v for vs in verts for v in vs], edgecolors="white", linewidths=0.3
        )
        self.parts = [len(vs) for vs in verts]
        ax.add_collection(self.coll)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=14)
        self.dynamic: list[Any] = []

    def clear(self) -> None:
        for a in self.dynamic:
            a.remove()
        self.dynamic = []

    def owners(self, owner: Mapping[str, str], controller: Mapping[str, str]) -> None:
        cols = [colour(owner.get(u, "polity:none")) for u in self.ids]
        self.coll.set_facecolor(
            [c for c, n in zip(cols, self.parts, strict=True) for _ in range(n)]
        )
        occupied: dict[str, list[Any]] = defaultdict(list)
        for u, vs in zip(self.ids, self.verts, strict=True):
            c = controller.get(u)
            if c is not None and c != owner.get(u):
                occupied[c].extend(vs)
        for c, vs in occupied.items():
            h = PolyCollection(
                vs,
                facecolors="none",
                edgecolors=colour(c),
                linewidths=0.8,
                hatch="////",
                hatchcolor=colour(c),
            )
            self.ax.add_collection(h)
            self.dynamic.append(h)

    def flash(self, units: set[str], alpha: float) -> None:
        vs = [v for u, part in zip(self.ids, self.verts, strict=True) if u in units for v in part]
        if vs:
            f = PolyCollection(vs, facecolors="none", edgecolors="#f4d03f", linewidths=3.0)
            f.set_alpha(alpha)
            self.ax.add_collection(f)
            self.dynamic.append(f)

    def add(self, artist: Any) -> None:
        self.dynamic.append(artist)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--tag", default="p6d10", help="the p6d_run.py runs to read")
    parser.add_argument("--name", default="p6_video", help="name of the video and stills")
    parser.add_argument("--seed", type=int, default=None, help="default: the median member")
    parser.add_argument("--stills-only", action="store_true")
    parser.add_argument("--rerun", action="store_true", help="run the model member again")
    parser.add_argument("--stills", type=float, nargs="*", default=list(STILLS))
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg")
    args = parser.parse_args(argv)
    paths = DataPaths.under(args.data_dir) if args.data_dir else DataPaths.default()
    figs = paths.cache_dir("figures")
    figs.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    def stamp(text: str) -> None:
        print(f"[{time.perf_counter() - start:7.1f} s] {text}", flush=True)

    area = build(paths)
    h = history_data(area, places(paths), paths)
    units = h.units
    ids = [str(u) for u in units.ids]
    unit_area = {str(u): float(units.geometry(u).area) for u in units.ids}
    verts = []
    reps = {}
    for u in units.ids:
        g = units.geometry(u)
        verts.append([np.asarray(p.exterior.coords) * KM for p in getattr(g, "geoms", [g])])
        reps[str(u)] = np.asarray(g.representative_point().coords[0]) * KM
    # each unit named by the city in it, or the nearest within 150 km
    xy = area.config.projection.forward(np.asarray([c.lonlat for c in CITIES])) * KM
    near: dict[str, str] = {}
    for key, here in reps.items():
        d = np.hypot(*(xy - here).T)
        k = int(np.argmin(d))
        if d[k] < 150.0:
            near[key] = "near " + CITIES[k].name.split(" (")[0]

    runs = paths.cache_dir("runs", args.tag)
    hist_ens = stored(runs, "historical")
    model_ens = stored(runs, "modelled")
    pick, dev = representative(model_ens, unit_area)
    seed = pick if args.seed is None else args.seed
    stamp(
        "Sasanian area, mean |member - median| after the branch (thousand km2): "
        + ", ".join(f"seed {s} {d:.0f}" for s, d in dev.items())
        + f"; drawn: seed {seed}"
    )
    factory = Members(ModelledArmies, t0=T0, t1=T1)
    # the member is run once per seed (the script itself is part of a run's identity, so
    # a stored member is reused as it is; --rerun runs it again)
    video_runs = paths.cache_dir("runs", "p6_video", args.tag, f"seed-{seed}")
    if args.rerun and video_runs.exists():
        shutil.rmtree(video_runs)
    if (video_runs / "members" / f"seed-{seed}" / "run.json").exists():
        rerun = Ensemble.open(video_runs)
    else:
        rerun = run_ensemble(
            factory,
            [seed],
            video_runs,
            progress=lambda s, sec: stamp(f"ModelledArmies seed {s}: {sec:.0f} s"),
        )
    same = rerun.table(seed, "borders").equals(model_ens.table(seed, "borders"))
    stamp(f"the rerun's borders equal the stored member's: {same}")
    hist = Run(hist_ens, seed, "Historical (timeline)")
    model = Run(rerun, seed, f"Model (Modelled, product peace, seed {seed}; runs {args.tag})")

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(3.6, 1.0),
        left=0.035,
        right=0.99,
        top=0.85,
        bottom=0.04,
        hspace=0.1,
        wspace=0.02,
    )
    panels = [
        Panel(fig.add_subplot(grid[0, k]), ids, verts, run.label)
        for k, run in enumerate((hist, model))
    ]
    year_text = fig.text(0.5, 0.965, "", ha="center", va="center", fontsize=28, weight="bold")
    shown = sorted(
        {p for r in (hist, model) for o in r.owner.values() for p in o.values() if p in COLOURS}
        - {"polity:none"}
    )
    handles: list[Any] = [Patch(facecolor=colour(p), label=name(p)) for p in shown]
    handles += [
        Patch(facecolor=OTHER, label="other"),
        Patch(facecolor=NEW[0], label="rebels / new polities"),
        Patch(
            facecolor="white", edgecolor="black", hatch="////", label="occupied (hatch: occupier)"
        ),
        Line2D([], [], marker="o", ls="-", color="k", mfc="w", label="army + year's march"),
        Line2D([], [], marker="*", ls="", color="#f39c12", ms=14, label="battle"),
        Line2D([], [], marker="o", ls="", mfc="none", mec="k", ms=12, label="siege"),
        Patch(facecolor="none", edgecolor="#f4d03f", lw=3, label="ceded by treaty"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=(len(handles) + 1) // 2,
        fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, 0.935),
    )
    pax = fig.add_subplot(grid[1, :])
    years = np.array(hist.years)
    lines = []
    for g, c in GROUPS:
        for run, ls in ((hist, "-"), (model, "--")):
            ys = run.population[g]
            pax.plot(run.years, ys, ls, color=c, alpha=0.15, lw=1.2)
            (ln,) = pax.plot([], [], ls, color=c, lw=2.2, label=f"{g} ({run.label.split(' ')[0]})")
            lines.append((ln, run, g))
    cursor = pax.axvline(T0, color="k", lw=1)
    pax.set_xlim(T0, T1)
    pax.set_ylabel("population (M)")
    pax.legend(ncol=8, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    pax.grid(alpha=0.3)

    def draw(year: float) -> None:
        year_text.set_text(f"{year:.0f} CE")
        for panel, run in zip(panels, (hist, model), strict=True):
            panel.clear()
            t = max(y for y in run.years if y <= year)
            panel.owners(run.owner[t], run.controller[t])
            for age, alpha in enumerate(BURST):
                panel.flash(run.ceded(year - age), alpha)
            ax = panel.ax
            for k, r in enumerate(
                sorted(run.armies.get(year, []), key=lambda r: (r["war"], r["side"]))
            ):
                c = colour(r["side"])
                off = np.array([12.0, 12.0]) * (1 if k % 2 else -1)
                pts = np.array([reps[u] for u in r["trail"].split(";")]) + off
                if len(pts) > 1:
                    (tr,) = ax.plot(pts[:, 0], pts[:, 1], "-", color=c, lw=2.2, alpha=0.9)
                    panel.add(tr)
                size = 60 + 240 * float(r["condition"])
                for s_, ec, lw in ((size + 160, "black", 0.0), (size, "white", 2.0)):
                    panel.add(
                        ax.scatter(
                            *pts[-1],
                            s=s_,
                            c=c if ec == "white" else ec,
                            edgecolors=ec,
                            linewidths=lw,
                            zorder=5,
                        )
                    )
                if r["besieged"]:
                    q = reps[r["besieged"]]
                    for ec, lw in (("white", 5.0), ("black", 2.0)):
                        panel.add(
                            ax.scatter(
                                *q,
                                s=900,
                                facecolors="none",
                                edgecolors=ec,
                                linewidths=lw,
                                zorder=4,
                            )
                        )
            for age, alpha in enumerate(BURST):
                for e in run.battles(year - age):
                    at = reps.get(str(e.region))
                    if at is not None:
                        panel.add(
                            ax.scatter(
                                *at,
                                s=900 * (1 - 0.3 * age),
                                marker="*",
                                c="#f39c12",
                                edgecolors="#7b241c",
                                linewidths=1.0,
                                alpha=alpha,
                                zorder=6,
                            )
                        )
            text = []
            for age, alpha in enumerate(FADE):
                for line in run.ticker(year - age, near):
                    text.append((line, alpha))
            text = text[:8]
            for i, (line, alpha) in enumerate(reversed(text)):
                tx = ax.text(
                    0.01,
                    0.01 + 0.033 * i,
                    line,
                    transform=ax.transAxes,
                    fontsize=10,
                    family="monospace",
                    alpha=alpha,
                    zorder=7,
                    bbox={
                        "facecolor": "white",
                        "alpha": 0.55 * alpha,
                        "edgecolor": "none",
                        "pad": 1,
                    },
                )
                panel.add(tx)
        for ln, run, g in lines:
            k = int(np.searchsorted(run.years, year, side="right"))
            ln.set_data(run.years[:k], run.population[g][:k])
        cursor.set_xdata([year, year])

    for y in args.stills:
        draw(y)
        out = figs / f"{args.name}_{y:.0f}.png"
        fig.savefig(out, dpi=100)
        stamp(f"still {out}")
    if args.stills_only:
        return 0
    plt.rcParams["animation.ffmpeg_path"] = args.ffmpeg
    writer = FFMpegWriter(
        fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"]
    )
    out = figs / f"{args.name}.mp4"
    frames = [y for y in years if T0 <= y <= T1]
    with writer.saving(fig, str(out), dpi=100):
        for i, y in enumerate(frames):
            draw(float(y))
            writer.grab_frame()
            if i % 50 == 0:
                stamp(f"frame {i}/{len(frames)} ({y:.0f})")
    stamp(f"{out}: {len(frames)} frames, {len(frames) / args.fps:.1f} s at {args.fps} fps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
