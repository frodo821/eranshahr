"""Figures of the onset runs (§13.20): Mercator border maps, war timelines, metric spreads.

Run from the repository root after ``scripts/p6d_onset.py`` (its stored ensembles are
read; nothing is run)::

    uv run python scripts/p6d_onset_figs.py --tag p6d_onset7
    uv run python scripts/p6d_onset_figs.py --tag p6d_onset7 --video

Writes to ``<data>/cache/figures/`` with the prefix ``<tag>_``:

- ``maps.png``: the representative member of ``ModelledOnset`` (its Sasanian area closest
  to the ensemble median, as ``scripts/p6_video.py``) in the Mercator projection at
  250, 350, 450, 550 and 650 CE, with the historical timeline below: owners in the P6c/P6d
  colours, occupied units hatched in the occupier's colour, the fronts of the wars active
  that year (borders between the controllers of two sides at war) in black;
- ``maps.mp4`` (``--video``): the same map, a frame a year from 200 to 700;
- ``timeline.png``: wars per year 200-700, Rome-Persia for every member against the
  historical wars (the hooks and the wars before the branch), and the other pairs with
  the most war-years in the representative member;
- ``metrics.png``: the members' Rome-Persia war count, war length, peace length,
  collapse share and Sasanian IoU 600 for the runs compared (``--compare``:
  ``label=tag/scenario`` items).
"""

from __future__ import annotations

import argparse
import itertools
import shutil
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):  # the `scenarios` package and the sibling scripts
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from eranshahr.analysis import Ensemble  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.viz import plane_to_mercator  # noqa: E402
from p6_video import COLOURS, NEW, OTHER, colour, name, representative  # noqa: E402
from p6d_onset import LO, RP, driver, iou, wars  # noqa: E402
from scenarios.sasanian import build, places  # noqa: E402
from scenarios.sasanian_borders import (  # noqa: E402
    ARAB_CONQUEST,
    ROME_PERSIA_BEFORE,
    history_data,
    model_wars,
)

T0, T1 = 200.0, 700.0
SNAPSHOTS = (250.0, 350.0, 450.0, 550.0, 650.0)
KM = 1e-3
COMPARE = (
    "onset5=p6d_onset5/modelledonset",
    "onset6 product=p6d_onset6/modelledonset",
    "onset6 information=p6d_onset6/modelledonsetinformation",
    "onset7=p6d_onset7/modelledonset",
    "onset7 product=p6d_onset7/modelledonsetproduct",
)


def stored(directory: Path) -> Ensemble:
    """The only (else the latest) stored ensemble under ``directory``."""
    found = sorted(directory.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit(f"no stored ensemble under {directory}")
    return Ensemble.open(found[-1].parent)


class Member:
    """One member's owners and controllers per year and its wars (with the hooks)."""

    def __init__(self, ens: Ensemble, seed: int) -> None:
        b = ens.table(seed, "borders").select(["t", "unit", "owner", "controller"]).to_pydict()
        self.owner: dict[float, dict[str, str]] = defaultdict(dict)
        self.controller: dict[float, dict[str, str]] = defaultdict(dict)
        for t, u, o, c in zip(b["t"], b["unit"], b["owner"], b["controller"], strict=True):
            self.owner[t][u] = o
            self.controller[t][u] = c
        self.years = sorted(self.owner)
        self.events = list(ens.events(seed).events)
        # the model's own wars after the branch, and the hooks it keeps (the Arab conquest)
        own = [(n, s, a, b) for n, s, a, b, _ in wars(self.events) if a >= LO]
        self.wars = own + [
            (ARAB_CONQUEST.name, frozenset(ARAB_CONQUEST.sides), ARAB_CONQUEST.start, end)
            for end in [self._hook_end(ARAB_CONQUEST.name, ARAB_CONQUEST.end)]
        ]

    def _hook_end(self, war: str, end: float) -> float:
        for ev in self.events:
            if ev.kind == "treaty" and f"peace ending {war}:" in str(ev.summary):
                return float(ev.t)
        return end

    def at_war(self, year: float) -> list[frozenset[str]]:
        return [s for _, s, a, b in self.wars if a <= year < b]


def history_wars() -> list[tuple[str, frozenset[str], float, float]]:
    """The historical wars of the scenario: Rome-Persia before the branch, the hooks."""
    out = [
        (w.name, frozenset(w.sides), w.start, w.end) for w in (*ROME_PERSIA_BEFORE, *model_wars())
    ]
    return sorted(out, key=lambda w: w[2])


class MapPanel:
    """Units in Mercator with owners, occupation hatching and the war fronts."""

    def __init__(
        self,
        ax: Any,
        ids: Sequence[str],
        verts: Sequence[list[np.ndarray]],
        edges: Sequence[tuple[str, str, np.ndarray]],
    ) -> None:
        self.ax, self.ids, self.verts, self.edges = ax, ids, verts, edges
        self.parts = [len(v) for v in verts]
        self.coll = PolyCollection(
            [v for vs in verts for v in vs], edgecolors="white", linewidths=0.25
        )
        ax.add_collection(self.coll)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        self.dynamic: list[Any] = []

    def draw(
        self,
        owner: Mapping[str, str],
        controller: Mapping[str, str],
        fighting: Sequence[frozenset[str]],
    ) -> int:
        """Draw a year; returns the number of front segments."""
        for a in self.dynamic:
            a.remove()
        self.dynamic = []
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
                linewidths=0.6,
                hatch="////",
                hatchcolor=colour(c),
            )
            self.ax.add_collection(h)
            self.dynamic.append(h)
        segs = []
        for u, v, line in self.edges:
            cu, cv = controller.get(u), controller.get(v)
            if cu and cv and cu != cv and frozenset((cu, cv)) in fighting:
                segs.append(line)
        if segs:
            fr = LineCollection(segs, colors="black", linewidths=2.2)
            self.ax.add_collection(fr)
            self.dynamic.append(fr)
        return len(segs)


Geometry = tuple[Any, list[str], list[list[np.ndarray]], list[tuple[str, str, np.ndarray]]]


def geometry(paths: DataPaths) -> Geometry:
    """The study area's units in Mercator (km): ids, polygon vertices, shared borders."""
    area = build(paths)
    h = history_data(area, places(paths), paths)
    proj = area.config.projection
    ids = [str(u) for u in h.units.ids]
    geoms = [h.units.geometry(u) for u in h.units.ids]
    verts = [
        [plane_to_mercator(np.asarray(p.exterior.coords), proj) * KM for p in shapely.get_parts(g)]
        for g in geoms
    ]
    tree = shapely.STRtree(geoms)
    edges: list[tuple[str, str, np.ndarray]] = []
    for i, g in enumerate(geoms):
        for j in tree.query(g, predicate="touches"):
            if j <= i:
                continue
            shared = shapely.line_merge(shapely.intersection(g.boundary, geoms[j].boundary))
            for part in shapely.get_parts(shared):
                c = shapely.get_coordinates(part)
                if len(c) > 1:
                    edges.append((ids[i], ids[int(j)], plane_to_mercator(c, proj) * KM))
    return h, ids, verts, edges


def describe(fighting: Sequence[frozenset[str]]) -> str:
    """The wars between states by name, the civil wars (with rebels) counted."""
    states = [s for s in fighting if not any("-rebels-" in p for p in s)]
    civil = len(fighting) - len(states)
    text = ", ".join(" - ".join(sorted(name(p) for p in s)) for s in states)
    if civil:
        text += f"{'; ' if text else ''}{civil} civil war{'s' * (civil > 1)}"
    return text or "no war"


def legend(fig: Any, shown: Sequence[str], y: float) -> None:
    handles: list[Any] = [Patch(facecolor=colour(p), label=name(p)) for p in shown]
    handles += [
        Patch(facecolor=OTHER, label="other"),
        Patch(facecolor=NEW[0], label="rebels / new polities"),
        Patch(facecolor="white", edgecolor="black", hatch="////", label="occupied"),
        Patch(facecolor="black", label="war front"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=min(len(handles), 9),
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, y),
    )


def maps(
    figs: Path,
    tag: str,
    member: Member,
    seed: int,
    hist: Member,
    geo: Geometry,
) -> Path:
    _h, ids, verts, edges = geo
    fig, axes = plt.subplots(2, len(SNAPSHOTS), figsize=(4.2 * len(SNAPSHOTS), 7.4))
    shown: set[str] = set()
    for k, year in enumerate(SNAPSHOTS):
        for row, (run, label) in enumerate(
            ((member, f"ModelledOnset seed {seed}"), (hist, "timeline (history)"))
        ):
            ax = axes[row, k]
            panel = MapPanel(ax, ids, verts, edges)
            t = max(y for y in run.years if y <= year)
            n = panel.draw(run.owner[t], run.controller[t], run.at_war(year))
            shown |= {p for p in run.owner[t].values() if p in COLOURS} - {"polity:none"}
            ax.set_title(
                f"{year:.0f} CE, {label}\n{describe(run.at_war(year))}"
                + (f" ({n} front segments)" if n else ""),
                fontsize=8,
            )
    legend(fig, sorted(shown), 0.075)
    fig.suptitle(
        f"{tag}: borders in Mercator (top: the model; bottom: the historical timeline with "
        "its hook wars)",
        y=0.985,
        fontsize=11,
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.08, wspace=0.03, hspace=0.2)
    path = figs / f"{tag}_maps.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def video(
    figs: Path,
    tag: str,
    member: Member,
    seed: int,
    geo: Geometry,
    ffmpeg: str,
) -> Path:
    _h, ids, verts, edges = geo
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_axes((0.01, 0.01, 0.98, 0.86))
    panel = MapPanel(ax, ids, verts, edges)
    shown = sorted(
        {p for o in member.owner.values() for p in o.values() if p in COLOURS} - {"polity:none"}
    )
    legend(fig, shown, 0.995)
    title = fig.text(0.5, 0.9, "", ha="center", fontsize=14)
    path = figs / f"{tag}_maps.mp4"
    plt.rcParams["animation.ffmpeg_path"] = ffmpeg
    writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(path), dpi=100):
        for year in member.years:
            if not T0 <= year <= T1:
                continue
            fighting = member.at_war(year)
            panel.draw(member.owner[year], member.controller[year], fighting)
            title.set_text(
                f"{year:.0f} CE  ModelledOnset seed {seed} ({tag}, Mercator)   "
                + describe(fighting)
            )
            writer.grab_frame()
    plt.close(fig)
    return path


def timeline(figs: Path, tag: str, ens: Ensemble, rep: int) -> Path:
    history = history_wars()
    members = {s: Member(ens, s) for s in ens.seeds}
    # the pairs of states (no rebels) with the most war-years in the representative
    # member, Rome-Persia apart, and each main polity's civil wars in one row
    years: dict[frozenset[str], float] = defaultdict(float)
    for _, s, a, b in members[rep].wars:
        if s != RP and not any("-rebels-" in p for p in s):
            years[s] += min(b, T1) - max(a, T0)
    pairs = sorted(years, key=lambda s: -years[s])[:6]
    rows: list[tuple[str, list[tuple[float, float, str]], str]] = []
    rows.append(
        ("history: Rome-Persia", [(a, b, n) for n, s, a, b in history if s == RP], "#7f8c8d")
    )
    for seed, m in members.items():
        rows.append(
            (
                f"seed {seed}{' (shown)' if seed == rep else ''}: Rome-Persia",
                [(a, b, n) for n, sides, a, b in m.wars if sides == RP],
                "#8e44ad",
            )
        )
    for pair in pairs:
        label = " - ".join(sorted(name(p) for p in pair))
        hist_bars = [(a, b, n) for n, s, a, b in history if s == pair]
        if hist_bars:
            rows.append((f"history: {label}", hist_bars, "#7f8c8d"))
        other = sorted(pair - {"polity:sasanian"}) or sorted(pair)
        rows.append(
            (
                f"seed {rep}: {label}",
                [(a, b, n) for n, s, a, b in members[rep].wars if s == pair],
                colour(other[0]),
            )
        )
    for main in ("polity:sasanian", "polity:rome"):
        civil = [
            (a, b, n)
            for n, s, a, b in members[rep].wars
            if any(p.startswith(main + "-rebels-") for p in s)
        ]
        if civil:
            rows.append((f"seed {rep}: {name(main)} civil wars (any)", civil, NEW[4]))
    fig, ax = plt.subplots(figsize=(14, 0.36 * len(rows) + 1.6), layout="constrained")
    hist_rp = [(a, b) for _, s, a, b in history if s == RP]
    for k, (label, bars, col) in enumerate(rows):
        y = len(rows) - 1 - k
        if "Rome-Persia" in label and not label.startswith("history"):
            for a, b in hist_rp:  # the historical wars behind every member's row
                ax.barh(y, b - a, left=a, height=0.9, color="#d5d8dc", zorder=1)
        ax.barh(y, 1.0, left=T0, height=0.0)
        for a, b, _n in bars:
            a, b = max(a, T0), min(b, T1)
            if b > a:
                ax.barh(y, b - a, left=a, height=0.55, color=col, zorder=2)
    ax.axvline(LO, color="k", lw=1, ls="--")
    ax.text(LO + 2, len(rows) - 0.4, "branch 300", fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=8)
    ax.set_xlim(T0, T1)
    ax.set_xlabel("year CE")
    ax.grid(axis="x", alpha=0.3)
    ax.set_title(
        f"{tag}: wars (bars) and peace (gaps), ModelledOnset; grey: historical wars (behind "
        "each member's Rome-Persia row; before 300 every member follows history)",
        fontsize=10,
    )
    path = figs / f"{tag}_timeline.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def member_metrics(
    ens: Ensemble, seed: int, tl_owner: Mapping[str, str], area: Mapping[str, float]
) -> dict[str, float]:
    evs = ens.events(seed).events
    ws = [w for w in wars(evs) if w[1] == RP and LO <= w[2] < 630.0]
    names = {w[0] for w in ws}
    drivers = [
        driver(ev)
        for ev in evs
        if ev.kind == "treaty"
        and str(ev.summary).split("peace ending ", 1)[1].split(": ", 1)[0] in names
    ]
    rp = sorted((w for w in wars(evs) if w[1] == RP), key=lambda w: w[2])
    gaps = [b[2] - a[3] for a, b in itertools.pairwise(rp) if LO <= b[2] < 630.0]
    b = ens.table(seed, "borders").select(["t", "unit", "owner"]).to_pydict()
    own = {u: o for t, u, o in zip(b["t"], b["unit"], b["owner"], strict=True) if t == 600.0}
    return {
        "Rome-Persia wars 300-630": float(len(ws)),
        "war length (yr, member median)": float(np.median([w[3] - w[2] for w in ws]))
        if ws
        else float("nan"),
        "peace length (yr, member median)": float(np.median(gaps)) if gaps else float("nan"),
        "collapse share of peaces": drivers.count("collapse") / len(drivers)
        if drivers
        else float("nan"),
        "Sasanian IoU 600": iou(own, tl_owner, area, "polity:sasanian"),
    }


def metrics(figs: Path, tag: str, runs_root: Path, h: Any, compare: Sequence[str]) -> Path:
    units = h.units
    land = {str(u) for u in units.ids if not units.properties(u).get("water")}
    area = {str(u): float(units.geometry(u).area) for u in units.ids if str(u) in land}
    tl = {str(u): str(p) for u, p in h.timeline.owner_at(600.0).items() if str(u) in land}
    data: dict[str, list[dict[str, float]]] = {}
    for item in compare:
        label, where = item.split("=", 1)
        directory = runs_root / where
        if not directory.exists():
            print(f"skipped {label}: no {directory}")
            continue
        ens = stored(directory)
        data[label] = [member_metrics(ens, s, tl, area) for s in ens.seeds]
    keys = list(next(iter(data.values()))[0])
    history = {"Rome-Persia wars 300-630": 9.0, "peace length (yr, member median)": 15.0}
    fig, axes = plt.subplots(1, len(keys), figsize=(4.0 * len(keys), 4.6), layout="constrained")
    labels = list(data)
    for ax, k in zip(axes, keys, strict=True):
        vals = [[m[k] for m in data[lab] if np.isfinite(m[k])] for lab in labels]
        ax.boxplot(vals, tick_labels=labels, widths=0.5, showfliers=False)
        rng = np.random.default_rng(0)
        for i, v in enumerate(vals):
            ax.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(v)), v, s=14, alpha=0.7, zorder=3)
        if k in history:
            ax.axhline(history[k], color="#c0392b", ls="--", lw=1)
            ax.text(0.6, history[k], " history ~", color="#c0392b", fontsize=8, va="bottom")
        ax.set_title(k, fontsize=10)
        ax.tick_params(axis="x", labelrotation=35, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"{tag}: per-member checks of ModelledOnset (8 members each; box: quartiles, "
        "whiskers 1.5 IQR, dots: members)",
        fontsize=11,
    )
    path = figs / f"{tag}_metrics.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--tag", default="p6d_onset7", help="the p6d_onset.py runs to draw")
    parser.add_argument("--seed", type=int, default=None, help="default: the median member")
    parser.add_argument("--video", action="store_true", help="also the yearly map video")
    parser.add_argument("--compare", nargs="*", default=list(COMPARE))
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg")
    args = parser.parse_args(argv)
    paths = DataPaths.under(args.data_dir) if args.data_dir else DataPaths.default()
    figs = paths.cache_dir("figures")
    figs.mkdir(parents=True, exist_ok=True)
    runs_root = paths.cache_dir("runs")
    ens = stored(runs_root / args.tag / "modelledonset")
    geo = geometry(paths)
    h = geo[0]
    unit_area = {str(u): float(h.units.geometry(u).area) for u in h.units.ids}
    pick, dev = representative(ens, unit_area)
    seed = pick if args.seed is None else args.seed
    print(
        "Sasanian area, mean |member - median| (thousand km2): "
        + ", ".join(f"seed {s} {d:.0f}" for s, d in dev.items())
        + f"; drawn: seed {seed}",
        flush=True,
    )
    member = Member(ens, seed)
    out = []
    historical = runs_root / "p6d12" / "historical"  # the timeline member (any p6d run)
    if historical.exists():
        hist_ens = stored(historical)
        hist = Member(hist_ens, hist_ens.seeds[0])
        hist.wars = history_wars()
        out.append(maps(figs, args.tag, member, seed, hist, geo))
    out.append(timeline(figs, args.tag, ens, seed))
    out.append(metrics(figs, args.tag, runs_root, h, args.compare))
    if args.video:
        out.append(video(figs, args.tag, member, seed, geo, args.ffmpeg))
    for p in out:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
