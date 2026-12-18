# ruff: noqa: E501  (report tables and figure panels: long format strings)
"""G6 validation (``docs/global.md`` §6 G6): the border, war and peace model of the
regional ``ModelledOnset`` on the globe, branching from the G5 historical mode at 1 CE,
0-200 CE. Nothing is fitted: history is one draw, the run asks whether anything is
*obviously wrong* (the plausibility checklist of ``docs/global.md`` §6 G6).

    uv run python scripts/g6_run.py [--n 16] [--workers 5] [--out data/cache/runs/g6-r4] [--fig g6r4]
    uv run python scripts/g6_run.py --timing        # one member each, historical and model
    uv run python scripts/g6_run.py --analyse-only
    uv run python scripts/g6_run.py --variant a --out data/cache/runs/g6-dist-a --fig g6da
    uv run python scripts/g6_run.py --variant ab+herd --out data/cache/runs/g6-herd --fig g6h

1. **Timing** (``--timing``): in one process, seed 0 of ``WorldHistorical`` (G5), of
   ``WorldModelled`` without the distance fixes (``g6-r4``'s model) and with them (G6),
   0 -> 200, back to back, twice (the budget: the historical mode +25 %).
2. **Ensemble** of ``--n`` members of ``WorldModelled``.
3. **Analysis**: polities (counts, lifetimes, sizes, rebels), wars (frequency per pair and
   per polity, war and peace lengths, termination, onset terms), territory turnover,
   population, between-member spread and stationarity, the checklist's artefact tests
   (flicker, caps, the date line, the poles, water), the Near East against the regional
   ``ModelledOnset`` distributions (``runs/p6d_dist2/dist.json``), and the polities' areas
   against the G5 timeline (supporting only).
4. Figures ``data/cache/figures/<fig>_*.png`` (and ``<fig>_polities.mp4``; ``--fig``, default
   ``g6``: the first runs' figures; ``g6r4`` for ``runs/g6-r4``).

Writes ``summary.json`` to ``--out`` (``--analyse-only --summary-out PATH``: to PATH instead).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):  # the `scenarios` package and the sibling scripts
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

import criteria as cr  # noqa: E402
from eranshahr.analysis import Ensemble, run_ensemble  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.landmask import land_fraction_raster  # noqa: E402
from eranshahr.data.sources.base import load_raster  # noqa: E402
from eranshahr.data.world import WORLD_BBOX  # noqa: E402
from eranshahr.mesh.assembly import lumped_mass_vector  # noqa: E402
from eranshahr.space.sphere import unit_to_lonlat  # noqa: E402
from eranshahr.state.borders import UNOWNED  # noqa: E402
from eranshahr.systems.border_model import BorderModelParams  # noqa: E402
from eranshahr.viz import equal_earth  # noqa: E402
from p6d_onset import driver, wars  # noqa: E402
from scenarios.world import WorldMembers, world_inputs  # noqa: E402
from scenarios.world_borders import WorldHistorical, _land, world_history  # noqa: E402
from scenarios.world_model import (  # noqa: E402
    BRANCH,
    WORLD_HERDER_PARAMS,
    WORLD_ONSET_PARAMS,
    WorldModelled,
    WorldModelledPreHolding,
    world_model_params,
)

T0, T1 = 0.0, 200.0
YEARS = np.arange(T0, T1 + 1.0)
SNAP = (0.5, 100.5, 200.5)
SNAP_VARS = ("population", "food_ratio")
ROME, PARTHIA, HAN = "polity:roman_empire", "polity:parthian_empire", "polity:han_dynasty"
NEAR_EAST = (25.0, 65.0, 20.0, 45.0)
"""Lon/lat box of the regional comparison (the Sasanian study area 38-62 E widened to
Anatolia and Egypt's edge): a war is in the Near East if both sides' land then lies
mostly inside."""
WINDOWS = ((1, 50), (50, 100), (100, 150), (150, 200))
ENDS = ("information", "costs", "collapse", "weariness", "cap", "merged", "stopped", "open")
END_COLOURS = {
    "information": "#2980b9", "costs": "#27ae60", "collapse": "#c0392b", "weariness": "#8e44ad",
    "cap": "#7f8c8d", "merged": "#f39c12", "stopped": "#2c3e50", "open": "#d5d8dc",
}  # fmt: skip
P = BorderModelParams(**WORLD_ONSET_PARAMS)
CAP_YEARS = float(P.onset_max_years)  # type: ignore[arg-type]
FIG = "g6"
FIGURES = True
MOBILIZATION = 0.01  # PolityParams.mobilization (every scenario here)
SOLDIER_COST = 1500.0  # PolityParams.soldier_cost, kg of grain a year


# The variants below are the models of saved runs. Since 2026-12-18 ``WorldModelled``
# holds new land (B3', ``WORLD_HOLDING_PARAMS``); every variant from before pins the model
# it was run with: ``WorldModelledPreHolding`` (no holding, herders without
# ``mobilizable``) and ``world_model_params(holding=False, ...)``, so ``--variant X``
# reproduces its saved members.


def _params(**kw: Any) -> BorderModelParams:
    """``world_model_params`` without the default holding (the variants' explicit form)."""
    return world_model_params(holding=False, **kw)


class WorldModelledDistance(WorldModelledPreHolding):
    """G6 fix 1 (a)+(b), no herder mobilisation: the model of ``runs/g6-dist-ab``."""

    herder_params: ClassVar[Mapping[str, Any]] = {}


class WorldModelledFront(WorldModelledDistance):
    """G6 fix 1(a) alone: the peace's balance at the front (``runs/g6-dist-a``)."""

    model_params = _params(supply_integration=False)


class WorldModelledSupply(WorldModelledDistance):
    """G6 fix 1(b) alone: supply bases that grow with the years held (``runs/g6-dist-b``)."""

    model_params = _params(front_balance=False)


class WorldModelledNoDistance(WorldModelledDistance):
    """Neither distance fix: the model of ``runs/g6-r4``."""

    model_params = _params(front_balance=False, supply_integration=False)


class WorldModelledHerdFed(WorldModelledPreHolding):
    """G6 fix 2, the logistics alone (``runs/g6-feed``): the herders' soldiers are fed by
    their herds (no grain) but mobilised at the settled share (``mobilization`` 0.01)."""

    herder_params: ClassVar[Mapping[str, Any]] = {
        **WORLD_HERDER_PARAMS,
        "herder_mobilization": 0.01,
    }


class WorldModelledAllHerders(WorldModelledPreHolding):
    """G6 fix 2 with every herder counted (``herder_threshold`` 0; owner decision, §14.8)."""

    herder_params: ClassVar[Mapping[str, Any]] = {**WORLD_HERDER_PARAMS, "herder_threshold": 0.0}


CESSION_AREA_CAP_M2 = 1.0e11
"""G6 fix 3 (1): the land one peace can cede, 100,000 km² (【仮置】 the order of one
province or commandery, ``docs/g6-expansion-diagnosis.md`` §16.3; not from the runs)."""


class WorldModelledAreaCap(WorldModelledPreHolding):
    """G6 fix 3 (1): an area cap on one ordinary peace (a collapse is exempt)."""

    model_params = _params(cession_area_cap=CESSION_AREA_CAP_M2)


class WorldModelledPeopleCap(WorldModelledPreHolding):
    """G6 fix 3 (2): the people one ordinary peace cedes are at most the winner's garrison
    capacity (a collapse is exempt)."""

    model_params = _params(cession_people_cap=True)


class WorldModelledHolding(WorldModelledPreHolding):
    """G6 fix 3 (3): holding capacity: new land over the garrison capacity is lost (back
    to its former owner, or independent), for ordinary and collapse cessions alike."""

    model_params = _params(holding_capacity=True)


HOLD = {"holding_capacity": True, "holding_record": True}
"""Candidate 8 (3) with the holding tables (a diagnostic: the run is the same either way)."""
RAISED = {**WORLD_HERDER_PARAMS, "mobilizable": True}
"""The polity system writes the herders it raises (the potential resistance's ``H``)."""


class WorldModelledHoldBase(WorldModelledPreHolding):
    """Holding capacity, the baseline of ``docs/g6-expansion-diagnosis.md`` §18: candidate 8
    (3) as ``runs/g6-ces-hold``, with the holding tables."""

    model_params = _params(**HOLD)


class WorldModelledHoldB1(WorldModelledPreHolding):
    """B1: the load in potential resistance, the capacity in soldiers."""

    model_params = _params(**HOLD, holding_resistance=True)
    herder_params: ClassVar[Mapping[str, Any]] = RAISED


class WorldModelledHoldB2(WorldModelledPreHolding):
    """B2: the load in people (as now), the units lost by supply cost."""

    model_params = _params(**HOLD, holding_supply_order=True)


class WorldModelledHoldB3(WorldModelledPreHolding):
    """B3: B1 and B2."""

    model_params = _params(**HOLD, holding_resistance=True, holding_supply_order=True)
    herder_params: ClassVar[Mapping[str, Any]] = RAISED


class WorldModelledHoldB4(WorldModelledPreHolding):
    """B4: B3, and new land raised only as far as it is integrated."""

    model_params = _params(
        **HOLD, holding_resistance=True, holding_supply_order=True, holding_mobilization=True
    )
    herder_params: ClassVar[Mapping[str, Any]] = {**RAISED, "integrated_mobilization": True}


class WorldModelledHoldB3x(WorldModelledPreHolding):
    """B3' (``docs/g6-expansion-diagnosis.md`` §19): B3 with the new unit no supply source
    of its own holding (``holding_exclude_self``: κ counted once). The model of
    ``WorldModelled``'s default since 2026-12-18 (``--variant default``), here pinned."""

    model_params = _params(
        **HOLD, holding_resistance=True, holding_supply_order=True, holding_exclude_self=True
    )
    herder_params: ClassVar[Mapping[str, Any]] = RAISED


B3 = {**HOLD, "holding_resistance": True, "holding_supply_order": True}
B3X = {**B3, "holding_exclude_self": True}


def _border(base: Mapping[str, Any], tax: bool, gar: bool) -> BorderModelParams:
    return _params(**base, holding_taxation=tax, holding_garrison=gar)


def _polity(tax: bool, gar: bool) -> dict[str, Any]:
    return {**RAISED, "integrated_taxation": tax, "garrison_drain": gar}


class WorldModelledHoldB3xTax(WorldModelledPreHolding):
    """K1 of ``docs/g6-expansion-diagnosis.md`` §20 on B3': new land taxed as integrated."""

    model_params = _border(B3X, True, False)
    herder_params: ClassVar[Mapping[str, Any]] = _polity(True, False)


class WorldModelledHoldB3xGar(WorldModelledPreHolding):
    """K2 of §20 on B3': the garrison of new land out of the strength."""

    model_params = _border(B3X, False, True)
    herder_params: ClassVar[Mapping[str, Any]] = _polity(False, True)


class WorldModelledHoldB3xBoth(WorldModelledPreHolding):
    """K3 of §20 on B3': K1 and K2."""

    model_params = _border(B3X, True, True)
    herder_params: ClassVar[Mapping[str, Any]] = _polity(True, True)


class WorldModelledHoldB3Tax(WorldModelledPreHolding):
    """K1 of §20 on B3."""

    model_params = _border(B3, True, False)
    herder_params: ClassVar[Mapping[str, Any]] = _polity(True, False)


class WorldModelledHoldB3Gar(WorldModelledPreHolding):
    """K2 of §20 on B3."""

    model_params = _border(B3, False, True)
    herder_params: ClassVar[Mapping[str, Any]] = _polity(False, True)


class WorldModelledHoldB3Both(WorldModelledPreHolding):
    """K3 of §20 on B3."""

    model_params = _border(B3, True, True)
    herder_params: ClassVar[Mapping[str, Any]] = _polity(True, True)


COSTS: dict[str, type[WorldModelled]] = {
    "hold-b3x-tax": WorldModelledHoldB3xTax,
    "hold-b3x-gar": WorldModelledHoldB3xGar,
    "hold-b3x-both": WorldModelledHoldB3xBoth,
    "hold-b3-tax": WorldModelledHoldB3Tax,
    "hold-b3-gar": WorldModelledHoldB3Gar,
    "hold-b3-both": WorldModelledHoldB3Both,
}
"""``--variant hold-b3x-tax`` etc.: K1-K3 of §20 on B3' (or on B3). Module-level classes:
the ensemble's workers unpickle the scenario class by name."""


VARIANTS: dict[str, type[WorldModelled]] = {
    **COSTS,
    "hold-base": WorldModelledHoldBase,
    "hold-b1": WorldModelledHoldB1,
    "hold-b2": WorldModelledHoldB2,
    "hold-b3": WorldModelledHoldB3,
    "hold-b4": WorldModelledHoldB4,
    "hold-b3x": WorldModelledHoldB3x,
    "ab+herd+area": WorldModelledAreaCap,
    "ab+herd+people": WorldModelledPeopleCap,
    "ab+herd+hold": WorldModelledHolding,
    "ab": WorldModelledDistance,
    "a": WorldModelledFront,
    "b": WorldModelledSupply,
    "none": WorldModelledNoDistance,
    "ab+herd": WorldModelledPreHolding,
    "default": WorldModelled,
    "ab+feed": WorldModelledHerdFed,
    "ab+herd0": WorldModelledAllHerders,
}
"""``--variant``: the distance fixes (G6 fix 1, ``docs/g6-expansion-diagnosis.md`` §11),
herder mobilisation (G6 fix 2, §14) and holding (G6 fix 3, §16-§20). ``default`` is
:class:`WorldModelled` (since 2026-12-18 B3', the model of ``hold-b3x``); ``ab+herd`` its
default before (``runs/g6-ren-herd``), ``ab`` the model of ``runs/g6-dist-ab``."""


def say_factory(t0: float) -> Callable[[str], None]:
    def say(text: str) -> None:
        print(f"[{time.perf_counter() - t0:7.1f}s] {text}", flush=True)

    return say


def rebel(p: str) -> bool:
    return "-rebels-" in p


def root_of(p: str) -> str:
    """A rebel's first ancestor (``polity:x-rebels-...`` -> ``polity:x``)."""
    return p.split("-rebels-", 1)[0]


def name(p: str) -> str:
    if rebel(p):
        return root_of(p).split(":", 1)[-1].replace("_", " ") + " rebels"
    return p.split(":", 1)[-1].replace("_", " ")


def q(v: Sequence[float], qs: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9)) -> list[float]:
    a = np.asarray([x for x in v if np.isfinite(x)], dtype=np.float64)
    return [float(x) for x in np.quantile(a, qs)] if len(a) else [math.nan] * len(qs)


def spread(v: Sequence[float]) -> dict[str, Any]:
    a = np.asarray([x for x in v if np.isfinite(x)], dtype=np.float64)
    if not len(a):
        return {"median": math.nan}
    return {"median": float(np.median(a)), "q10_90": [float(np.quantile(a, 0.1)), float(np.quantile(a, 0.9))],
            "min_max": [float(a.min()), float(a.max())], "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0}  # fmt: skip


def icc(groups: Sequence[Sequence[float]]) -> float:
    """Share of the variance between the group (member) means (one-way ANOVA)."""
    gs = [np.asarray(g, dtype=np.float64) for g in groups if len(g) > 1]
    if len(gs) < 2:
        return math.nan
    allv = np.concatenate(gs)
    grand = allv.mean()
    k, n = len(gs), len(allv)
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in gs)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in gs)
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - sum(len(g) ** 2 for g in gs) / n) / (k - 1)
    s2b = max(0.0, (msb - msw) / n0)
    return float(s2b / (s2b + msw)) if s2b + msw > 0 else math.nan


# ----------------------------------------------------------------------------- the world


@dataclass
class Geo:
    """The units: ids, land area (m²), land-weighted lon/lat, water, adjacency, the unit
    pairs that touch only across water."""

    ids: list[str]
    land: NDArray[np.float64]
    lon: NDArray[np.float64]
    lat: NDArray[np.float64]
    water: NDArray[np.bool_]
    lon_span: NDArray[np.float64]
    adj: dict[str, set[str]]
    sea_pairs: set[frozenset[str]]
    contact_km: dict[frozenset[str], tuple[float, float]]
    """Per touching land-unit pair: (km of the dual boundary over land, over water)."""


def geography(inputs: Any, units: Any) -> Geo:
    mesh = inputs.area.mesh
    landf = _land(inputs, 0.0)
    m = np.asarray(lumped_mass_vector(mesh)) * landf
    ll = unit_to_lonlat(mesh.nodes)
    ids = [str(u) for u in units.ids]
    n = len(ids)
    land = np.bincount(units.labels, weights=m, minlength=n)
    v = np.zeros((n, 3))
    np.add.at(v, units.labels, mesh.nodes * np.maximum(m, 1e-9)[:, None])
    v /= np.linalg.norm(v, axis=1)[:, None]
    lon = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
    span = np.zeros(n)
    for k, u in enumerate(units.ids):
        x = ll[units.nodes_of(u), 0]
        span[k] = float(x.max() - x.min()) if len(x) else 0.0
    water = np.array([bool(units.properties(u).get("water")) for u in units.ids])
    adj = {str(u): {str(w) for w in units.adjacency()[u]} for u in units.ids}
    # contacts across water: mesh edges between two land units' nodes whose great circle
    # runs over water at 1/4, 1/2 and 3/4 of its length (the 5' Natural Earth land
    # fraction raster of the inputs, < 0.5 at all three points)
    lfr = load_raster(land_fraction_raster(DataPaths.default(), WORLD_BBOX))
    g = lfr.grid
    e = np.asarray(mesh.edges)
    la, lb = units.labels[e[:, 0]], units.labels[e[:, 1]]
    cross = (la != lb) & ~water[la] & ~water[lb]
    pa, pb = mesh.nodes[e[cross, 0]], mesh.nodes[e[cross, 1]]
    wet_at = np.ones(len(pa), dtype=bool)
    for f in (0.25, 0.5, 0.75):
        pt = (1.0 - f) * pa + f * pb
        pt /= np.linalg.norm(pt, axis=1)[:, None]
        lonlat = unit_to_lonlat(pt)
        i = np.clip(((lonlat[:, 0] - g.west) / g.dlon).astype(np.int64), 0, g.nx - 1)
        j = np.clip(((lonlat[:, 1] - g.south) / g.dlat).astype(np.int64), 0, g.ny - 1)
        wet_at &= np.nan_to_num(lfr.values[0, j, i]) < 0.5
    chord = np.linalg.norm(pa - pb, axis=1) / mesh.radius
    seglen = 2.0 * mesh.radius * np.arcsin(np.clip(chord / 2, 0, 1))
    contact: dict[frozenset[str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for ia, ib, over, sl in zip(
        la[cross].tolist(), lb[cross].tolist(), wet_at.tolist(), seglen.tolist(), strict=True
    ):
        key = frozenset((ids[ia], ids[ib]))
        contact[key][1 if over else 0] += sl / 1e3
    sea = {k for k, (lnd, wet) in contact.items() if lnd == 0.0 and wet > 0}
    return Geo(
        ids, land, lon, lat, water, span, adj, sea, {k: (v_[0], v_[1]) for k, v_ in contact.items()}
    )


# ----------------------------------------------------------------------------- members


@dataclass
class Spell:
    name: str
    sides: frozenset[str]
    start: float
    end: float  # T1 + 1 if open; the stop if a side ended first (how "stopped")
    kind: str  # onset, renewal, civil
    how: str
    initiator: str = ""
    parent: str = ""  # civil wars: the polity the rebels seceded from (also a rebel or not)
    stop: str = ""  # stopped wars: the side gone and why (the war_stopped event)


@dataclass
class Member:
    seed: int
    owner: NDArray[np.int32]  # (years, units) polity codes
    controller: NDArray[np.int32]
    spells: list[Spell]
    onset: dict[str, NDArray[Any]]
    polity_rows: dict[tuple[float, str], dict[str, Any]]
    crises: int
    secessions: int
    joins: int
    capitals: int
    events: Counter[str] = field(default_factory=Counter)
    cessions: list[tuple[float, str, str, str, str]] = field(default_factory=list)
    events_list: list[Any] = field(default_factory=list)


def load_member(ens: Ensemble, seed: int, geo: Geo, codes: dict[str, int]) -> Member:
    evs = list(ens.events(seed).events)
    col = {u: k for k, u in enumerate(geo.ids)}
    b = ens.table(seed, "borders").select(["t", "unit", "owner", "controller"]).to_pydict()
    owner = np.full((len(YEARS), len(geo.ids)), -1, dtype=np.int32)
    controller = np.full_like(owner, -1)
    for t, u, o, c in zip(b["t"], b["unit"], b["owner"], b["controller"], strict=True):
        i, j = int(t - T0), col[u]
        owner[i, j] = codes.setdefault(o, len(codes))
        controller[i, j] = codes.setdefault(c, len(codes))
    treaties: dict[str, Any] = {}
    stopped: dict[str, Any] = {}
    merged: set[str] = set()
    init: dict[str, str] = {}
    for ev in evs:
        s = str(ev.summary)
        if ev.kind == "treaty":
            treaties[s.split("peace ending ", 1)[1].split(": ", 1)[0]] = ev
        elif ev.kind == "war_stopped":
            stopped.setdefault(s.split(" stops: ", 1)[0], ev)
        elif ev.kind == "war_merged":
            merged.add(s.split(" goes on as ", 1)[0])
        elif ev.kind == "war" and ev.system == "borders" and "(onset" in s:
            nm, rest = s.split(": ", 1)
            init[nm] = rest.split(" against ", 1)[0]

    def ending(nm: str, open_end: float) -> tuple[float, str, str]:
        """A war's end, how it ended and, if stopped, why: a war a side's end stopped
        ends there (runs before docs/p6-borders.md §13.26 1 still record a peace at the
        nominal end after the stop: it is not counted)."""
        tr, st = treaties.get(nm), stopped.get(nm)
        if st is not None and (tr is None or float(st.t) < float(tr.t)):
            why = next((str(c.detail) for c in st.causes if str(c.name).endswith(" gone")), "")
            return float(st.t), "stopped", why
        if tr is not None:
            return float(tr.t), {"end": "cap"}.get(driver(tr), driver(tr)), ""
        return open_end, "open", ""

    spells: list[Spell] = []
    for nm, sides, a, e, is_onset in wars(evs):
        end, how, why = ending(nm, T1 + 1.0)
        if how == "open" and nm in merged:
            end, how = e, "merged"
        spells.append(
            Spell(
                nm,
                sides,
                float(a),
                end,
                "onset" if is_onset else "renewal",
                how,
                init.get(nm, ""),
                stop=why,
            )
        )
    secessions = joins = crises = capitals = 0
    for ev in evs:
        s = str(ev.summary)
        if ev.kind == "secession" and " secede as " in s:
            secessions += 1
            # the parent from the summary ("n units of <parent> secede as <rebels> ..."):
            # the event's region is the rebels only
            parent = s.split(" units of ", 1)[1].split(" secede as ", 1)[0]
            rb = s.split(" secede as ", 1)[1].split(" ", 1)[0]
            end, how, why = ending(f"civil war {rb}", T1 + 1.0)
            spells.append(Spell(f"civil war {rb}", frozenset((parent, rb)), float(ev.t), end,
                                "civil", how, parent=parent, stop=why))  # fmt: skip
        elif ev.kind == "secession":
            joins += 1
        elif ev.kind == "succession_crisis":
            crises += 1
        elif ev.kind == "capital":
            capitals += 1
    onset = {k: np.asarray(v) for k, v in ens.table(seed, "war_onset").to_pydict().items()}
    rows: dict[tuple[float, str], dict[str, Any]] = {}
    pt = ens.table(seed, "polity")
    cols = ["t", "polity", "population", "soldiers", "military_strength", "at_war", "tax"]
    cols += [c for c in ("herders", "herder_soldiers") if c in pt.column_names]
    for r in pt.select(cols).to_pylist():
        rows[(float(r["t"]), str(r["polity"]))] = r
    cess = ens.table(seed, "cessions")
    cl: list[tuple[float, str, str, str, str]] = []
    if "war" in cess.column_names:
        c = cess.select(["t", "war", "unit", "owner_before", "owner_after"]).to_pydict()
        cl = list(
            zip(c["t"], c["war"], c["unit"], c["owner_before"], c["owner_after"], strict=True)
        )
    return Member(seed, owner, controller, spells, onset, rows, crises, secessions, joins, capitals,
                  Counter(ev.kind for ev in evs), cl, evs)  # fmt: skip


# ----------------------------------------------------------------------------- statistics


def by_pair(ws: Sequence[Spell]) -> dict[frozenset[str], list[Spell]]:
    """A member's wars per pair, each pair's in the order of their starts."""
    by: dict[frozenset[str], list[Spell]] = defaultdict(list)
    for w in sorted(ws, key=lambda w: w.start):
        by[w.sides].append(w)
    return by


def peace_spells(ws: Sequence[Spell]) -> list[float]:
    """The peace spells of a member: per pair, from one war's end to the pair's next."""
    return [
        y.start - x.end
        for pw in by_pair(ws).values()
        for x, y in itertools.pairwise(pw)
        if x.how != "open"
    ]


def polity_counts(
    owner: NDArray[np.int32], none: int, codes_r: Sequence[str]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Per year: polities holding land, and of those rebels (born in the run)."""
    n = np.zeros(len(owner), dtype=np.int64)
    r = np.zeros(len(owner), dtype=np.int64)
    for i, row in enumerate(owner):
        ps = set(np.unique(row).tolist()) - {none}
        n[i] = len(ps)
        r[i] = sum(rebel(codes_r[p]) for p in ps)
    return n, r


def areas(owner: NDArray[np.int32], land: NDArray[np.float64], n_codes: int) -> NDArray[np.float64]:
    """(years, codes) land area (km²) per owner."""
    out = np.zeros((len(owner), n_codes))
    for i, row in enumerate(owner):
        out[i] = np.bincount(row, weights=land, minlength=n_codes)[:n_codes] / 1e6
    return out


def lifetimes(area: NDArray[np.float64], codes_r: Sequence[str], none: int) -> dict[str, Any]:
    """First and last year each polity holds land; survival of the branch's polities."""
    held = area > 0
    out: dict[str, Any] = {"initial": {}, "rebels": []}
    b = int(BRANCH - T0)
    for c in range(area.shape[1]):
        if c == none or not held[:, c].any():
            continue
        yrs = np.flatnonzero(held[:, c])
        first, last = int(yrs[0]), int(yrs[-1])
        p = codes_r[c]
        if held[b, c] and not rebel(p):
            out["initial"][p] = {"survives": bool(held[-1, c]), "last": last + T0}
        elif rebel(p):
            out["rebels"].append((last - first + 1, bool(held[-1, c])))
    return out


def flicker(owner: NDArray[np.int32], none: int, window: int = 5) -> dict[str, float]:
    """Owner changes of a unit back to its previous owner within ``window`` years."""
    changes = back = 0
    flips: Counter[int] = Counter()
    for j in range(owner.shape[1]):
        col = owner[:, j]
        idx = np.flatnonzero(col[1:] != col[:-1]) + 1
        changes += len(idx)
        flips[len(idx)] += 1
        for a, b in itertools.pairwise(idx.tolist()):
            if b - a <= window and col[b] == col[a - 1]:
                back += 1
    many = sum(v for k, v in flips.items() if k >= 6)
    return {"changes": changes, "reverted_within_5y": back, "share": back / changes if changes else 0.0,
            "units_changing_6_or_more": many}  # fmt: skip


def turnover(
    owner: NDArray[np.int32], land: NDArray[np.float64], none: int, a: int, b: int
) -> dict[str, float]:
    """Share of the land held by a polity at year ``a`` that another polity (not none)
    holds at ``b``, and the share that changed owner at least once in between."""
    i, j = a - int(T0), b - int(T0)
    held = owner[i] != none
    tot = land[held].sum()
    other = held & (owner[j] != owner[i]) & (owner[j] != none)
    ever = held & (owner[i : j + 1] != owner[i]).any(axis=0)
    return {"net": float(land[other].sum() / tot) if tot else math.nan,
            "ever": float(land[ever].sum() / tot) if tot else math.nan}  # fmt: skip


def timeline_matrix(tl: Any, units: Any, codes: dict[str, int]) -> NDArray[np.int32]:
    out = np.zeros((len(YEARS), len(units.ids)), dtype=np.int32)
    for i, y in enumerate(YEARS):
        own = tl.owner_at(float(y))
        out[i] = [codes.setdefault(str(own[u]), len(codes)) for u in units.ids]
    return out


def side_centre(
    m: Member, geo: Geo, codes: dict[str, int], p: str, t: float
) -> tuple[float, float] | None:
    c = codes.get(p)
    if c is None:
        return None
    i = int(min(max(t, T0), T1) - T0)
    sel = m.owner[i] == c
    if not sel.any():
        return None
    w = geo.land[sel]
    if w.sum() <= 0:
        return None
    v = np.column_stack([np.cos(np.radians(geo.lat[sel])) * np.cos(np.radians(geo.lon[sel])),
                         np.cos(np.radians(geo.lat[sel])) * np.sin(np.radians(geo.lon[sel])),
                         np.sin(np.radians(geo.lat[sel]))])  # fmt: skip
    s = (v * w[:, None]).sum(axis=0)
    return float(np.degrees(np.arctan2(s[1], s[0]))), float(
        np.degrees(np.arcsin(s[2] / np.linalg.norm(s)))
    )


def in_box(c: tuple[float, float] | None, box: tuple[float, float, float, float]) -> bool:
    return c is not None and box[0] <= c[0] <= box[1] and box[2] <= c[1] <= box[3]


def onset_terms(
    members: Sequence[Member],
    sel_fn: Callable[[Member, dict[str, NDArray[Any]]], NDArray[np.bool_]] | None = None,
) -> dict[str, Any]:
    """The realised contributions of the terms to ln h (peaceful neighbouring pairs), as
    ``p6d_dist_analysis.onset_terms``."""

    def f(x: Any) -> float:
        return float(x)

    h0, l0, alpha, lcap = (
        f(P.onset_hazard),
        f(P.onset_length),
        f(P.onset_length_exponent),
        f(P.onset_length_cap),
    )
    comp: dict[str, list[NDArray[np.float64]]] = defaultdict(list)
    logh, started = [], []
    for m in members:
        g = m.onset
        if not len(g.get("t", [])):
            continue
        sel = g["hazard"] > 0
        if sel_fn is not None:
            sel &= sel_fn(m, g)
        g = {k: v[sel] for k, v in g.items()}
        comp["length"].append(alpha * np.log(np.minimum(g["length_km"] * 1e3 / l0, lcap)))
        comp["parity"].append(-f(P.onset_parity) * np.abs(2 * g["balance"] - 1))
        comp["shift"].append(f(P.onset_shift) * np.abs(g["shift"]))
        comp["rivalry"].append(f(P.onset_rivalry) * g["rivalry"])
        comp["claims"].append(f(P.onset_claims) * np.maximum(g["claims_a"], g["claims_b"]))
        comp["weakness"].append(f(P.onset_weakness) * (g["weakness_a"] + g["weakness_b"]))
        comp["food"].append(f(P.onset_food) * np.maximum(g["food_a"], g["food_b"]))
        comp["steppe"].append(f(P.onset_steppe) * g["steppe"])
        comp["fitness"].append(np.log(np.maximum(g["fitness_a"], g["fitness_b"])))
        logh.append(np.log(g["hazard"]))
        started.append(g["started"].astype(bool))
    if not logh:
        return {"rows": 0}
    c = {k: np.concatenate(v) for k, v in comp.items()}
    lh, st = np.concatenate(logh), np.concatenate(started)
    var = float(lh.var())
    recon = math.log(h0) + sum(c.values())
    return {
        "rows": len(lh), "onsets": int(st.sum()), "onset_rate": float(st.mean()),
        "reconstruction_max_error": float(np.abs(recon - lh).max()),
        "var_logh": var, "mean_hazard": float(np.exp(lh).mean()),
        "share_of_variance": {k: float(np.cov(x, lh)[0, 1] / var) if var > 0 else math.nan for k, x in c.items()},
        "lift_at_onset": {k: float(x[st].mean() - x.mean()) if st.any() else math.nan for k, x in c.items()},
        "mean": {k: float(x.mean()) for k, x in c.items()},
        "length_cap_share": float((c["length"] >= alpha * math.log(lcap) - 1e-12).mean()),
    }  # fmt: skip


def cap_binding(rows: Mapping[tuple[float, str], Mapping[str, Any]]) -> tuple[float, float]:
    """The share of a member's polity-years (from the branch, people > 0) whose settled
    soldiers reach the settled cap, ``soldiers - herder_soldiers >= mobilization ·
    (population - herders)`` (the current model; without the herder columns: all
    soldiers and people), and the share whose grain soldiers would reach the cap of the
    rule before herder mobilisation, ``tax / soldier_cost >= mobilization · population``
    (review 2026-12-18, 4)."""
    now, old = [], []
    for (t, _), r in rows.items():
        if t < BRANCH or r["population"] <= 0:
            continue
        h, hs = r.get("herders") or 0.0, r.get("herder_soldiers") or 0.0
        now.append(r["soldiers"] - hs >= MOBILIZATION * (r["population"] - h) * (1 - 1e-6))
        old.append(r["tax"] / SOLDIER_COST >= MOBILIZATION * r["population"] * (1 - 1e-6))
    return (float(np.mean(now)), float(np.mean(old))) if now else (math.nan, math.nan)


# ----------------------------------------------------------------------------- analysis


def analyse(
    out: Path, figs: Path, say: Callable[[str], None], summary: dict[str, Any]
) -> dict[str, Any]:
    inputs = world_inputs()
    hist = world_history(inputs)
    units = hist.units
    geo = geography(inputs, units)
    say(
        f"geography: {len(geo.ids)} units, {len(geo.sea_pairs)} land-unit pairs touching only across water"
    )
    ens = Ensemble.open(out / "members")
    seeds = sorted(int(d.name.split("-")[1]) for d in (out / "members" / "members").glob("seed-*"))
    codes: dict[str, int] = {str(UNOWNED): 0}
    members = [load_member(ens, s, geo, codes) for s in seeds]
    tlm = timeline_matrix(hist.timeline, units, codes)
    codes_r = [""] * len(codes)
    for k, v in codes.items():
        codes_r[v] = k
    none = codes[str(UNOWNED)]
    nc = len(codes)
    say(f"{len(members)} members loaded")
    land_owned0 = geo.land[tlm[int(BRANCH)] != none].sum() / 1e6

    # -- polities -------------------------------------------------------------------------
    counts = [polity_counts(m.owner, none, codes_r) for m in members]
    tl_count, _ = polity_counts(tlm, none, codes_r)
    ar = [areas(m.owner, geo.land, nc) for m in members]
    tl_area = areas(tlm, geo.land, nc)
    largest = [a[:, 1:].max(axis=1) for a in ar]
    gain50 = []
    for a in ar:
        g = a[50:] - a[:-50]
        g[:, none] = -np.inf
        gain50.append(float(g.max()))
    tlg = tl_area[50:] - tl_area[:-50]
    tlg[:, none] = -np.inf
    life = [lifetimes(a, codes_r, none) for a in ar]
    tl_life = lifetimes(tl_area, codes_r, none)
    rebel_share = [
        float(sum(a[-1, c] for c in range(nc) if rebel(codes_r[c])) / max(a[-1, 1:].sum(), 1e-9))
        for a in ar
    ]
    surv = [np.mean([v["survives"] for v in lf["initial"].values()]) for lf in life]
    rebel_life = [x for lf in life for x, alive in lf["rebels"] if not alive]
    summary["polities"] = {
        "count_branch": int(counts[0][0][int(BRANCH)]), "count_timeline_branch": int(tl_count[int(BRANCH)]),
        "count_200": spread([c[0][-1] for c in counts]), "count_200_timeline": int(tl_count[-1]),
        "count_min_max_over_run": [int(min(c[0][int(BRANCH):].min() for c in counts)), int(max(c[0].max() for c in counts))],
        "rebels_200": spread([c[1][-1] for c in counts]),
        "rebel_land_share_200": spread(rebel_share),
        "initial_surviving_200": spread(surv),
        "initial_surviving_200_timeline": float(np.mean([v["survives"] for v in tl_life["initial"].values()])),
        "rebel_lifetimes_ended": q(rebel_life),
        "rebel_polities_per_member": spread([len(lf["rebels"]) for lf in life]),
        "largest_km2_200": spread([float(x[-1]) for x in largest]), "largest_km2_timeline_max": float(tl_area[:, 1:].max()),
        "largest_km2_ever": spread([float(x.max()) for x in largest]),
        "max_gain_50y_km2": spread(gain50), "max_gain_50y_km2_timeline": float(tlg.max()),
        "owned_land_km2_branch": float(land_owned0),
    }  # fmt: skip
    say("polities: " + json.dumps(summary["polities"])[:400])

    # -- wars -------------------------------------------------------------------------------
    inter = [[w for w in m.spells if w.kind != "civil" and w.start >= BRANCH] for m in members]
    civil = [[w for w in m.spells if w.kind == "civil"] for m in members]
    lengths = [w.end - w.start for ws in inter for w in ws if w.how != "open"]
    open_ = sum(w.how == "open" for ws in inter for w in ws)
    civ_len = [w.end - w.start for ws in civil for w in ws if w.how != "open"]
    # peace spells per pair: from one war's end to the pair's next war
    peace: list[float] = []
    pair_wars: list[int] = []
    for ws in inter:
        peace += peace_spells(ws)
        pair_wars += [len(pw) for pw in by_pair(ws).values()]
    term = Counter(w.how for ws in inter for w in ws)
    nt = sum(term.values())
    by_dur: dict[str, Counter[str]] = defaultdict(Counter)
    for ws in inter:
        for w in ws:
            if w.how == "open":
                continue
            d = w.end - w.start
            k = (
                "1-2"
                if d <= 2
                else "3-5"
                if d <= 5
                else "6-10"
                if d <= 10
                else "11-20"
                if d <= 20
                else "21-30"
            )
            by_dur[k][w.how] += 1
    # per polity: onsets per century, share of years at war (initial polities, by size)
    big = sorted(
        (c for c in range(nc) if c != none and tl_area[int(BRANCH), c] > 0),
        key=lambda c: -tl_area[int(BRANCH), c],
    )[:12]
    big_names = [codes_r[c] for c in big]
    per_pol_onsets: dict[str, list[float]] = defaultdict(list)
    per_pol_war_share: dict[str, list[float]] = defaultdict(list)
    for ws, a in zip(inter, ar, strict=True):
        for c in big:
            p = codes_r[c]
            alive = np.flatnonzero(a[int(BRANCH) :, c] > 0)
            yrs = len(alive)
            if yrs < 10:
                continue
            n_on = sum(1 for w in ws if p in w.sides and w.kind == "onset")
            at = set()
            for w in ws:
                if p in w.sides:
                    at |= set(range(int(w.start), int(min(w.end, T1 + 1))))
            per_pol_onsets[p].append(100.0 * n_on / yrs)
            per_pol_war_share[p].append(len(at & {int(BRANCH) + int(x) for x in alive}) / yrs)
    all_on = [x for v in per_pol_onsets.values() for x in v]
    all_sh = [x for v in per_pol_war_share.values() for x in v]
    onset_rows = sum(len(m.onset.get("t", [])) for m in members)
    onset_n = sum(int(np.sum(m.onset["started"])) for m in members if len(m.onset.get("t", [])))
    # every polity: wars it took part in per century of its life (all polities, rebels too)
    pol_years = Counter[str]()
    pol_wars = Counter[str]()
    for m, ws, a in zip(members, inter, ar, strict=True):
        for c in range(nc):
            if c != none:
                pol_years[f"{m.seed}|{codes_r[c]}"] += int((a[int(BRANCH) :, c] > 0).sum())
        for w in ws:
            for s in w.sides:
                pol_wars[f"{m.seed}|{s}"] += 1
    rate_all = [100.0 * pol_wars[k] / y for k, y in pol_years.items() if y >= 20]
    summary["wars"] = {
        "interstate_wars_per_member": spread([len(ws) for ws in inter]),
        "onset_share": float(np.mean([w.kind == "onset" for ws in inter for w in ws])) if lengths else math.nan,
        "civil_wars_per_member": spread([len(c) for c in civil]),
        "war_length_quantiles": q(lengths), "war_length_n": len(lengths), "open_at_200": open_,
        "war_length_1y_share": float(np.mean(np.asarray(lengths) <= 1)) if lengths else math.nan,
        "war_length_cap_share": float(np.mean(np.asarray(lengths) >= CAP_YEARS - 1e-9)) if lengths else math.nan,
        "war_length_over_10_20": [float(np.mean(np.asarray(lengths) > 10)), float(np.mean(np.asarray(lengths) > 20))] if lengths else [],
        "civil_length_quantiles": q(civ_len),
        "peace_length_quantiles": q(peace), "peace_n": len(peace),
        "wars_per_warring_pair": q(pair_wars),
        "termination": {k: term[k] / nt for k in ENDS if nt} | {"n": nt},
        "termination_by_duration": {k: {e: v[e] / sum(v.values()) for e in ENDS if v[e]} | {"n": sum(v.values())} for k, v in sorted(by_dur.items())},
        "civil_termination": {k: v / max(1, sum(1 for c in civil for _ in c)) for k, v in Counter(w.how for c in civil for w in c).items()},
        "big_polities": big_names,
        "onsets_per_polity_century_big": spread(all_on),
        "onsets_per_polity_century_big_by_polity": {p: float(np.median(v)) for p, v in per_pol_onsets.items()},
        "war_year_share_big": spread(all_sh),
        "war_year_share_big_by_polity": {p: float(np.median(v)) for p, v in per_pol_war_share.items()},
        "wars_per_polity_century_all": spread(rate_all),
        "onset_rate_per_peaceful_pair_year": onset_n / onset_rows if onset_rows else math.nan,
        "peaceful_pair_years_per_member": onset_rows / max(1, len(members)),
        "crises_per_member": spread([m.crises for m in members]),
        "secessions_per_member": spread([m.secessions for m in members]),
        "joins_per_member": spread([m.joins for m in members]),
    }  # fmt: skip
    say("wars: " + json.dumps(summary["wars"])[:600])

    # -- territory, population ---------------------------------------------------------------
    summary["territory"] = {
        "model_1_101": spread([turnover(m.owner, geo.land, none, 1, 101)["net"] for m in members]),
        "model_100_200": spread([turnover(m.owner, geo.land, none, 100, 200)["net"] for m in members]),
        "model_ever_1_101": spread([turnover(m.owner, geo.land, none, 1, 101)["ever"] for m in members]),
        "model_ever_100_200": spread([turnover(m.owner, geo.land, none, 100, 200)["ever"] for m in members]),
        "timeline_1_101": turnover(tlm, geo.land, none, 1, 101), "timeline_100_200": turnover(tlm, geo.land, none, 100, 200),
        "timeline_0_100": turnover(tlm, geo.land, none, 0, 100),  # the pair reported before 2026-12-18
        "cessions_per_member": spread([len(m.cessions) for m in members]),
    }  # fmt: skip
    pops = [
        [r["population"] for (t, p), r in m.polity_rows.items() if t == T1 and r["population"] > 0]
        for m in members
    ]
    pops_all = [x for v in pops for x in v]
    capped = [cap_binding(m.polity_rows) for m in members]
    summary["population"] = {
        "per_polity_200_quantiles": q(pops_all), "max_200": spread([max(v) for v in pops if v]),
        "over_10M_200": spread([sum(x > 1e7 for x in v) for v in pops]),
        "mobilisation_cap_binding_share": spread([c[0] for c in capped]),
        "mobilisation_cap_binding_share_old_rule": spread([c[1] for c in capped]),
    }  # fmt: skip

    # -- checks: flicker, the date line, the poles, water -----------------------------------
    fl = [flicker(m.owner, none) for m in members]
    dl = np.flatnonzero(geo.lon_span > 180.0)
    polar = np.flatnonzero(np.abs(geo.lat) > 66.0)
    wet = np.flatnonzero(geo.water)

    def ever_owned(idx: int) -> int:
        """Members in which unit ``idx`` was ever owned by a polity."""
        return sum(int((m.owner[:, idx] != none).any()) for m in members)

    sea_wars = []
    for m, ws in zip(members, inter, strict=True):
        for w in ws:
            sa, sb = sorted(w.sides)
            ca, cb = codes.get(sa), codes.get(sb)
            i = int(w.start - T0)
            ua = {geo.ids[k] for k in np.flatnonzero(m.controller[i] == ca)}
            ub = {geo.ids[k] for k in np.flatnonzero(m.controller[i] == cb)}
            touch = [(u, v) for u in ua for v in geo.adj[u] if v in ub]
            if touch and all(frozenset(x) in geo.sea_pairs for x in touch):
                sea_wars.append(
                    (m.seed, w.name, sorted({frozenset(x) for x in touch}, key=str)[:3])
                )
    # Z-2 (docs/evaluation-criteria.md): both camps' land contact the year before each onset
    # and renewal (the check above sees only the wars whose sides touch at the start)
    col = {u: k for k, u in enumerate(geo.ids)}
    pairs_ = sorted(
        {(min(col[a], col[b]), max(col[a], col[b])) for a, bs in geo.adj.items() for b in bs}
    )
    ia = np.array([x for x, _ in pairs_], dtype=np.intp)
    ib = np.array([y for _, y in pairs_], dtype=np.intp)
    sea = np.array([frozenset((geo.ids[x], geo.ids[y])) in geo.sea_pairs for x, y in pairs_])
    rel = [(str(r.a), str(r.b), float(r.start), float(r.end) if r.end is not None else math.inf)
           for r in hist.relations if r.kind == "client"]  # fmt: skip
    audit: list[tuple[int, cr.WarStart, str]] = []
    for m in members:
        for st in cr.war_starts(m.events_list, lambda ev, k: getattr(ev, k)):
            if st.t < BRANCH:
                continue
            heads = cr.heads_at(codes, rel, st.t)
            camp_a = {codes[p] for p in cr.camp(st.a, heads) if p in codes}
            camp_b = {codes[p] for p in cr.camp(st.b, heads) if p in codes}
            row = m.controller[int(st.t - T0) - 1]
            audit.append((m.seed, st, cr.contact(row, camp_a, camp_b, ia, ib, sea)))
    contact = cr.audit_summary(audit, [m.seed for m in members])
    summary["checks"] = {
        "war_contact_audit": {k: v for k, v in contact.items() if k != "judgment"}
        | {"members_with_wars_without_land_contact": contact["judgment"]["members_with"]},
        "flicker_reverted_share": spread([f["share"] for f in fl]), "flicker_changes": spread([f["changes"] for f in fl]),
        "units_changing_owner_6_or_more": spread([f["units_changing_6_or_more"] for f in fl]),
        "dateline_units": [geo.ids[k] for k in dl], "dateline_units_ever_owned": sum(ever_owned(int(k)) for k in dl),
        "polar_units": len(polar), "polar_units_ever_owned": sum(ever_owned(int(k)) for k in polar),
        "water_units_ever_owned": sum(ever_owned(int(k)) for k in wet),
        "sea_only_pairs": len(geo.sea_pairs),
        "wars_across_water_only": len(sea_wars), "wars_across_water_examples": [(s, n, [sorted(x) for x in t]) for s, n, t in sea_wars[:6]],
        "wars_across_water_per_member": spread([sum(1 for s, *_ in sea_wars if s == m.seed) for m in members]),
        "length_cap_share_of_pair_years": onset_terms(members).get("length_cap_share", math.nan),
    }  # fmt: skip
    say("checks: " + json.dumps(summary["checks"])[:600])

    # -- onset terms, stationarity, between members ---------------------------------------------
    on = onset_terms(members)
    summary["onset_terms"] = on
    stn: dict[str, dict[str, list[float]]] = {}
    for lo, hi in WINDOWS:
        wrow: dict[str, list[float]] = defaultdict(list)
        for m, ws, cs, a in zip(members, inter, civil, ar, strict=True):
            span = hi - lo
            pyears: int = int((a[lo:hi, 1:] > 0).sum())  # polity-years
            starts = [w for w in ws if lo <= w.start < hi]
            wrow["war starts per polity-century"].append(100.0 * 2 * len(starts) / max(pyears, 1))
            yset: set[str] = set()
            for w in ws:
                for s in w.sides:
                    for y in range(max(lo, int(w.start)), min(hi, int(min(w.end, T1 + 1)))):
                        yset.add(f"{s}|{y}")
            wrow["share of polity-years at war"].append(len(yset) / max(pyears, 1))
            ended = [w for w in starts if w.how != "open" and w.end <= hi]
            wrow["war length (mean, ended in window)"].append(
                float(np.mean([w.end - w.start for w in ended])) if ended else math.nan
            )
            wrow["collapse share"].append(
                float(np.mean([w.how == "collapse" for w in ended])) if ended else math.nan
            )
            og = m.onset
            sel = (og["t"] >= lo) & (og["t"] < hi)
            wrow["mean onset hazard (pairs at peace)"].append(
                float(og["hazard"][sel].mean()) if sel.any() else math.nan
            )
            wrow["civil wars per century"].append(
                100.0 * sum(lo <= c.start < hi for c in cs) / span
            )
            wrow["polities holding land (mean)"].append(
                float((a[lo:hi, 1:] > 0).sum(axis=1).mean())
            )
        stn[f"{lo}-{hi}"] = {
            k: [float(np.nanmean(v)), float(np.nanmin(v)), float(np.nanmax(v))]
            for k, v in wrow.items()
        }
    summary["stationarity"] = stn
    per_member: dict[str, list[float]] = {
        "interstate wars": [len(ws) for ws in inter], "civil wars": [len(c) for c in civil],
        "polities at 200": [int(c[0][-1]) for c in counts], "largest polity km2 at 200": [float(x[-1]) for x in largest],
        "war length (median)": [float(np.median([w.end - w.start for w in ws if w.how != "open"])) if ws else math.nan for ws in inter],
        "collapse share": [float(np.mean([w.how == "collapse" for w in ws if w.how != "open"])) if ws else math.nan for ws in inter],
    }  # fmt: skip
    summary["members"] = {k: spread(v) for k, v in per_member.items()}
    summary["members"]["icc_war_length"] = icc(
        [[w.end - w.start for w in ws if w.how != "open"] for ws in inter]
    )
    # the peace spells of each member as in the peace-length distribution above: per pair,
    # from one war's end to the pair's next war (not consecutive wars of the whole list)
    summary["members"]["icc_peace_length"] = icc([peace_spells(ws) for ws in inter])
    # divergence: of the land some polity owned at year 1 (the same map in every member),
    # the share whose owner differs between two members (docs/global.md §6 G6)
    held1 = members[0].owner[int(BRANCH - T0)] != none
    w_land = np.where(held1, geo.land, 0.0) / geo.land[held1].sum()
    div = np.zeros(len(YEARS))
    pairs_ = list(itertools.combinations(range(len(members)), 2))
    for i, j in pairs_:
        div += ((members[i].owner != members[j].owner) * w_land).sum(axis=1)
    summary["members"]["owner_disagreement"] = {
        str(int(y)): float(div[int(y)] / max(1, len(pairs_)))
        for y in (1, 10, 25, 50, 100, 150, 200)
    }
    summary["members"]["owner_disagreement_of"] = "land owned at year 1"

    # -- the Near East against the regional ModelledOnset ----------------------------------------
    ne_spells: list[Spell] = []
    rp: list[Spell] = []
    for m, ws in zip(members, inter, strict=True):
        for w in ws:
            if w.sides == frozenset((ROME, PARTHIA)):
                rp.append(w)
            elif all(in_box(side_centre(m, geo, codes, s, w.start), NEAR_EAST) for s in w.sides):
                ne_spells.append(w)
    rp_by_m = [[w for w in ws if w.sides == frozenset((ROME, PARTHIA))] for ws in inter]
    rp_peace = [
        b.start - a.end
        for v in rp_by_m
        for a, b in itertools.pairwise(sorted(v, key=lambda w: w.start))
        if a.how != "open"
    ]
    reg = json.loads((DataPaths.default().cache_dir("runs", "p6d_dist2") / "dist.json").read_text())
    ne_civil = [
        c
        for m, cs in zip(members, civil, strict=True)
        for c in cs
        if in_box(side_centre(m, geo, codes, c.parent, c.start), NEAR_EAST)
    ]
    ne_terms = onset_terms(
        members,
        lambda m, g: np.array(
            [
                all(in_box(side_centre(m, geo, codes, str(s), float(t)), NEAR_EAST) for s in (a, b))
                for t, a, b in zip(g["t"], g["a"], g["b"], strict=True)
            ],
            dtype=bool,
        ),
    )
    summary["near_east"] = {
        "rome_parthia": {
            "wars_per_member": spread([len(v) for v in rp_by_m]),
            "wars_per_century": spread([100.0 * len(v) / (T1 - BRANCH) for v in rp_by_m]),
            "war_years_share": spread([len({y for w in v for y in range(int(w.start), int(min(w.end, T1 + 1)))}) / (T1 - BRANCH) for v in rp_by_m]),
            "war_length_quantiles": q([w.end - w.start for w in rp if w.how != "open"]),
            "peace_length_quantiles": q(rp_peace),
            "termination": {k: v / max(1, len(rp)) for k, v in Counter(w.how for w in rp).items()},
            "n": len(rp),
        },
        "other_pairs": {
            "n": len(ne_spells), "war_length_quantiles": q([w.end - w.start for w in ne_spells if w.how != "open"]),
            "termination": {k: v / max(1, len(ne_spells)) for k, v in Counter(w.how for w in ne_spells).items()},
        },
        "civil": {"n": len(ne_civil), "length_quantiles": q([c.end - c.start for c in ne_civil if c.how != "open"])},
        "onset_terms": {k: ne_terms.get(k) for k in ("rows", "onsets", "onset_rate", "mean_hazard", "share_of_variance")},
        "regional_p6d_dist2": {
            "rome_persia_wars_per_member_300_630": reg["member_metrics"]["Rome-Persia wars"]["median"],
            "rome_persia_wars_per_century": reg["member_metrics"]["Rome-Persia wars"]["median"] / 3.3,
            "rome_persia_war_years_share": reg["member_metrics"]["Rome-Persia war-years"]["median"] / 330.0,
            "rome_persia_war_length_quantiles": reg["spells"]["Rome-Persia"]["war_quantiles"],
            "rome_persia_peace_length_quantiles": reg["spells"]["Rome-Persia"]["peace_quantiles"],
            "other_pairs_war_length_quantiles": reg["spells"]["other state pairs"]["war_quantiles"],
            "termination_rome_persia": reg["termination"]["Rome-Persia"]["all"],
            "termination_other": reg["termination"]["other state pairs"]["all"],
            "civil_length_quantiles": reg["termination"]["civil"]["quantiles"],
            "civil_wars_per_member_300_630": reg["member_metrics"]["civil wars"]["median"],
            "onset_share_of_variance_rome_persia": reg.get("onset", {}).get("Rome-Persia", {}).get("share_of_variance"),
            "onset_share_of_variance_other": reg.get("onset", {}).get("other pairs", {}).get("share_of_variance"),
        },
    }  # fmt: skip

    # -- area trajectories against the G5 timeline (supporting) ----------------------------------
    traj = {}
    for c in big[:10]:
        p = codes_r[c]
        traj[p] = {"timeline": [float(tl_area[int(y), c]) for y in (1, 50, 100, 150, 200)],
                   "model_median": [float(np.median([a[int(y), c] for a in ar])) for y in (1, 50, 100, 150, 200)],
                   "model_q10_90": [[float(np.quantile([a[int(y), c] for a in ar], x)) for x in (0.1, 0.9)] for y in (1, 50, 100, 150, 200)]}  # fmt: skip
    summary["area_trajectories_km2"] = traj

    # -- figures ---------------------------------------------------------------------------------
    rep = int(np.argsort([c[0][-1] for c in counts])[len(counts) // 2])
    summary["representative_member"] = members[rep].seed
    if not FIGURES:
        return summary
    made = figures(figs, inputs, units, hist, geo, members, codes, codes_r, none, rep, counts, tl_count,
                   ar, tl_area, big, inter, civil, lengths, peace, by_dur, on, stn, reg, summary, say)  # fmt: skip
    summary["figures"] = made
    return summary


# ----------------------------------------------------------------------------- figures


def figures(figs: Path, inputs: Any, units: Any, hist: Any, geo: Geo, members: Sequence[Member],
            codes: dict[str, int], codes_r: Sequence[str], none: int, rep: int, counts: Sequence[Any],
            tl_count: NDArray[np.int64], ar: Sequence[NDArray[np.float64]], tl_area: NDArray[np.float64],
            big: Sequence[int], inter: Sequence[Sequence[Spell]], civil: Sequence[Sequence[Spell]],
            lengths: Sequence[float], peace: Sequence[float], by_dur: Mapping[str, Counter[str]],
            on: Mapping[str, Any], stn: Mapping[str, Any], reg: Mapping[str, Any], summary: Mapping[str, Any],
            say: Callable[[str], None]) -> list[str]:  # fmt: skip
    from matplotlib.collections import PolyCollection

    import g5_run

    made: list[str] = []
    mesh = inputs.area.mesh
    radius = mesh.radius
    qd, qnode = g5_run._dual_cells(mesh)
    polys, qidx = g5_run._project_quads(qd, radius)
    lab = units.labels[qnode[qidx]]
    m = members[rep]
    palette = ["#8dd3c7", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#fccde5", "#bc80bd", "#ccebc5", "#ffed6f",
               "#a6cee3", "#b2df8a", "#fdbf6f", "#cab2d6", "#e5c494", "#66c2a5", "#fc8d62", "#8da0cb"]  # fmt: skip

    def colour(p: str) -> str:
        if p == str(UNOWNED):
            return g5_run.NONE
        if not rebel(p) and p in g5_run.COLOURS:
            return g5_run.COLOURS[p]
        h = sum(ord(ch) * (k + 1) for k, ch in enumerate(p)) % len(palette)
        return palette[h]

    def face_colours(own_row: NDArray[np.int32]) -> list[str]:
        per = [
            g5_run.WATER if geo.water[k] else colour(codes_r[int(own_row[k])])
            for k in range(len(own_row))
        ]
        return [per[k] for k in lab]

    def borders(ax: Any, own_row: NDArray[np.int32], lw: float = 0.35) -> None:
        """Polity borders: the dual segments between nodes of different owners."""
        from matplotlib.collections import LineCollection

        e = np.asarray(mesh.edges)
        et = np.asarray(mesh.edge_triangles)
        cen = mesh.nodes[np.asarray(mesh.triangles)].mean(axis=1)
        o = own_row[units.labels]
        diff = (
            (o[e[:, 0]] != o[e[:, 1]])
            & ~geo.water[units.labels[e[:, 0]]]
            & ~geo.water[units.labels[e[:, 1]]]
        )
        segs = []
        for side in (0, 1):
            sel = diff & (et[:, side] >= 0)
            mid = 0.5 * (mesh.nodes[e[sel, 0]] + mesh.nodes[e[sel, 1]])
            pts = np.stack([mid, cen[et[sel, side]]], axis=1)
            pts /= np.linalg.norm(pts, axis=2, keepdims=True)
            xy = (equal_earth(pts.reshape(-1, 3), radius=radius) / 1e3).reshape(-1, 2, 2)
            segs += list(xy[np.abs(xy[:, 0, 0] - xy[:, 1, 0]) < 2000])
        ax.add_collection(LineCollection(segs, colors="#222222", linewidths=lw))

    def labels(
        ax: Any,
        own_row: NDArray[np.int32],
        box: tuple[float, float, float, float],
        min_units: int = 3,
    ) -> None:
        own = {u: codes_r[int(own_row[k])] for k, u in enumerate(units.ids)}
        g5_run._labels(
            ax,
            mesh,
            units,
            {u: (UNOWNED if p == str(UNOWNED) else p) for u, p in own.items()},
            min_units,
            box,
        )

    old = g5_run._box_limits(radius, -18.0, 150.0, -12.0, 62.0)
    w_km, h_km = old[1] - old[0], old[3] - old[2]
    years = (1, 50, 100, 150, 200)
    fig, axes = plt.subplots(
        len(years), 1, figsize=(12, len(years) * 12 * h_km / w_km + 1.0), layout="constrained"
    )
    for ax, y in zip(axes, years, strict=True):
        row = m.owner[int(y - T0)]
        ax.add_collection(PolyCollection(polys, facecolors=face_colours(row), edgecolors="none"))
        borders(ax, row)
        ax.set_xlim(old[0], old[1])
        ax.set_ylim(old[2], old[3])
        ax.set_aspect("equal")
        ax.set_axis_off()
        labels(ax, row, old)
        n_pol = len(set(row.tolist()) - {none})
        n_reb = sum(rebel(codes_r[p]) for p in set(row.tolist()) - {none})
        ax.set_title(
            f"year {y}: {n_pol} polities hold land ({n_reb} born of revolts in the run)",
            fontsize=10,
            loc="left",
        )
    fig.suptitle(f"G6 model mode, member {m.seed} (the median polity count at 200): owners after the 1 CE branch. "
                 "Light grey: no polity (stays so: no war into unowned land). Black lines: polity borders.", fontsize=9)  # fmt: skip
    path = figs / f"{FIG}_polities.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    made.append(str(path))
    say(f"figure {path.name}")

    # polity count over time
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    for c in counts:
        a1.plot(YEARS, c[0], color="#9ecae1", lw=0.8)
    a1.plot(
        YEARS,
        np.median([c[0] for c in counts], axis=0),
        color="#08519c",
        lw=2,
        label=f"model, median of {len(counts)}",
    )
    a1.step(YEARS, tl_count, where="post", color="black", lw=1.4, label="Cliopatria timeline (G5)")
    a1.axvline(BRANCH, color="#888888", ls="--", lw=0.8)
    a1.set_xlabel("year CE")
    a1.set_ylabel("polities holding land")
    a1.legend(frameon=False, fontsize=8)
    a1.set_title("polity count (thin: members)", fontsize=10, loc="left")
    for c in counts:
        a2.plot(YEARS, c[1], color="#fdae6b", lw=0.8)
    a2.plot(
        YEARS,
        np.median([c[1] for c in counts], axis=0),
        color="#d94801",
        lw=2,
        label="rebel polities (born in the run)",
    )
    reb_share = [
        np.array(
            [
                a[i, [k for k in range(a.shape[1]) if rebel(codes_r[k])]].sum()
                / max(a[i, 1:].sum(), 1e-9)
                for i in range(len(YEARS))
            ]
        )
        for a in ar
    ]
    a3 = a2.twinx()
    a3.plot(
        YEARS,
        np.median(reb_share, axis=0),
        color="#54278f",
        lw=1.6,
        label="their share of owned land (right)",
    )
    a3.set_ylim(0, 1)
    a2.set_xlabel("year CE")
    a2.set_ylabel("rebel polities")
    a2.legend(frameon=False, fontsize=8, loc="upper left")
    a3.legend(frameon=False, fontsize=8, loc="upper right")
    a2.set_title("polities born of revolts", fontsize=10, loc="left")
    for ax in (a1, a2):
        for sp in ("top",):
            ax.spines[sp].set_visible(False)
    path = figs / f"{FIG}_polity_count.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    made.append(str(path))
    say(f"figure {path.name}")

    # war timeline (representative member) and active wars across members
    ws = sorted(inter[rep], key=lambda w: (min(w.sides), w.start))
    pairs = sorted({w.sides for w in ws}, key=lambda s: min(w.start for w in ws if w.sides == s))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 0.2 * len(pairs) + 4.5), layout="constrained",
                                 gridspec_kw={"height_ratios": (max(len(pairs), 4) * 0.2, 2.2)})  # fmt: skip
    yk = {s: k for k, s in enumerate(pairs)}
    for w in ws:
        a1.barh(
            yk[w.sides],
            min(w.end, T1 + 1) - w.start,
            left=w.start,
            height=0.75,
            color=END_COLOURS.get(w.how, "#999999"),
        )
    a1.set_yticks(
        range(len(pairs)), [" - ".join(name(s) for s in sorted(p)) for p in pairs], fontsize=6
    )
    a1.invert_yaxis()
    a1.set_xlim(0, T1 + 1)
    a1.set_title(
        f"member {members[rep].seed}: wars between states (bars coloured by how they ended)",
        fontsize=10,
        loc="left",
    )
    for k in ENDS:
        a1.bar(0, 0, color=END_COLOURS[k], label=k)
    a1.legend(frameon=False, fontsize=7, ncol=7, loc="lower right")
    act = np.array([[sum(w.start <= y < w.end for w in v) for y in YEARS] for v in inter])
    civ = np.array([[sum(c.start <= y < c.end for c in v) for y in YEARS] for v in civil])
    for arr, colr, lab_ in (
        (act, "#2171b5", "wars between states"),
        (civ, "#cb181d", "civil wars"),
    ):
        a2.fill_between(
            YEARS,
            np.quantile(arr, 0.1, axis=0),
            np.quantile(arr, 0.9, axis=0),
            color=colr,
            alpha=0.2,
            lw=0,
        )
        a2.plot(
            YEARS,
            np.median(arr, axis=0),
            color=colr,
            lw=1.8,
            label=f"{lab_} (median, 10-90 % band)",
        )
    a2.set_xlim(0, T1 + 1)
    a2.set_xlabel("year CE")
    a2.set_ylabel("wars going on")
    a2.legend(frameon=False, fontsize=8)
    a2.set_title(f"across {len(inter)} members", fontsize=10, loc="left")
    path = figs / f"{FIG}_wars.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    made.append(str(path))
    say(f"figure {path.name}")

    # distributions
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5), layout="constrained")
    ax = axs[0, 0]
    bins = np.arange(0.5, 32.5, 1.0)
    ax.hist(
        lengths,
        bins=bins,
        color="#4292c6",
        alpha=0.85,
        label=f"globe, wars between states (n={len(lengths)})",
    )
    rq = reg["spells"]["Rome-Persia"]["war_quantiles"]
    oq = reg["spells"]["other state pairs"]["war_quantiles"]
    for v, ls in zip(rq, (":", "--", "-", "--", ":"), strict=True):
        ax.axvline(v, color="#c0392b", ls=ls, lw=1)
    for v, ls in zip(oq, (":", "--", "-", "--", ":"), strict=True):
        ax.axvline(v + 0.15, color="#7f8c8d", ls=ls, lw=1)
    ax.set_xlabel("war length (years)")
    ax.set_ylabel("wars (pooled)")
    ax.set_title(
        "war length; red: regional R-P quantiles\n(10/25/50/75/90), grey: regional other pairs",
        fontsize=9,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=7)
    ax = axs[0, 1]
    ax.hist(
        peace,
        bins=np.arange(-0.5, 101, 2.0),
        color="#41ab5d",
        alpha=0.85,
        label=f"globe (n={len(peace)})",
    )
    for v, ls in zip(
        reg["spells"]["Rome-Persia"]["peace_quantiles"], (":", "--", "-", "--", ":"), strict=True
    ):
        ax.axvline(v, color="#c0392b", ls=ls, lw=1)
    ax.set_xlabel("peace between two wars of the same pair (years)")
    ax.set_title("peace length; red: regional R-P quantiles", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax = axs[0, 2]
    keys = ["1-2", "3-5", "6-10", "11-20", "21-30"]
    bottom = np.zeros(len(keys) + 2)
    lab_x = [*keys, "all (globe)", "R-P (region)"]
    tot = Counter[str]()
    for k in keys:
        tot.update(by_dur.get(k, Counter()))
    regt = reg["termination"]["Rome-Persia"]["all"]
    for e in ENDS[:5]:
        vals = [
            by_dur.get(k, Counter())[e] / max(1, sum(by_dur.get(k, Counter()).values()))
            for k in keys
        ]
        vals += [tot[e] / max(1, sum(tot.values())), regt.get(e, 0.0)]
        ax.bar(range(len(lab_x)), vals, bottom=bottom, color=END_COLOURS[e], label=e)
        bottom += np.array(vals)
    ax.set_xticks(range(len(lab_x)), lab_x, fontsize=7, rotation=20)
    ax.set_ylabel("share of wars")
    ax.set_title("how wars end, by length (years)", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax = axs[1, 0]
    terms = list(on["share_of_variance"])
    gv = [on["share_of_variance"][t] for t in terms]
    rv_d = reg.get("onset", {}).get("other pairs", {}).get("share_of_variance", {})
    rv = [rv_d.get(t, math.nan) for t in terms]
    x = np.arange(len(terms))
    ax.bar(x - 0.2, gv, width=0.4, color="#6a51a3", label="globe, all pairs")
    ax.bar(x + 0.2, rv, width=0.4, color="#bcbddc", label="region, other pairs (p6d_dist2)")
    ax.axhline(0, color="#555555", lw=0.6)
    ax.set_xticks(x, terms, fontsize=7, rotation=30)
    ax.set_ylabel("share of var(ln h)")
    ax.set_title("onset hazard: which term carries the variance", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax = axs[1, 1]
    wl = list(stn)
    xs = np.arange(len(wl))
    for k, colr in (
        ("war starts per polity-century", "#2171b5"),
        ("civil wars per century", "#cb181d"),
    ):
        v = np.array([stn[w][k] for w in wl])
        ax.errorbar(
            xs,
            v[:, 0],
            yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
            color=colr,
            marker="o",
            capsize=3,
            label=k,
        )
    ax2 = ax.twinx()
    v = np.array([stn[w]["share of polity-years at war"] for w in wl])
    ax2.errorbar(
        xs + 0.08,
        v[:, 0],
        yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
        color="#238b45",
        marker="s",
        capsize=3,
        label="share of polity-years at war (right)",
    )
    ax2.set_ylim(0, 1)
    ax.set_xticks(xs, wl)
    ax.set_title("stationarity: member means (bars: member min-max)", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax2.legend(frameon=False, fontsize=7, loc="upper right")
    ax = axs[1, 2]
    mm = summary["members"]
    names_ = ["interstate wars", "civil wars", "polities at 200"]
    data = [[len(v) for v in inter], [len(v) for v in civil], [int(c[0][-1]) for c in counts]]
    ax.boxplot(data, tick_labels=names_, widths=0.5)
    for kk, d in enumerate(data):
        ax.scatter(
            np.full(len(d), kk + 1) + np.linspace(-0.12, 0.12, len(d)),
            d,
            s=10,
            color="#555555",
            zorder=3,
        )
    ax.set_title(
        f"between members (n={len(inter)}); ICC war length {mm['icc_war_length']:.2f}",
        fontsize=9,
        loc="left",
    )
    for a_ in axs.ravel():
        for sp in ("top",):
            a_.spines[sp].set_visible(False)
    fig.suptitle(
        "G6: the model's own distributions on the globe (1-200 CE) against the regional ModelledOnset (300-630, p6d_dist2)",
        fontsize=10,
    )
    path = figs / f"{FIG}_distributions.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    made.append(str(path))
    say(f"figure {path.name}")

    # area trajectories against the G5 timeline (supporting only)
    sel = list(big[:12])
    nrow = 3
    fig, axs = plt.subplots(nrow, 4, figsize=(15, 9), layout="constrained", sharex=True)
    for ax, c in zip(axs.ravel(), sel, strict=False):
        for a in ar:
            ax.plot(YEARS, a[:, c] / 1e6, color="#9ecae1", lw=0.7)
        ax.plot(YEARS, np.median([a[:, c] for a in ar], axis=0) / 1e6, color="#08519c", lw=1.8)
        ax.step(YEARS, tl_area[:, c] / 1e6, where="post", color="black", lw=1.2)
        ax.set_title(name(codes_r[c]), fontsize=9, loc="left")
        ax.set_ylim(bottom=0)
    for ax in axs[-1]:
        ax.set_xlabel("year CE")
    for ax in axs[:, 0]:
        ax.set_ylabel("land (M km²)")
    fig.suptitle("G6: land of the twelve largest polities of 1 CE (blue: members and median; black: the G5 historical timeline). "
                 "Supporting information, not a target.", fontsize=10)  # fmt: skip
    path = figs / f"{FIG}_areas.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    made.append(str(path))
    say(f"figure {path.name}")

    # animation of the representative member (every 2 years)
    try:
        from matplotlib.animation import FFMpegWriter

        fig, ax = plt.subplots(figsize=(12, 12 * h_km / w_km + 0.4), layout="constrained")
        writer = FFMpegWriter(fps=6, bitrate=2400)
        path = figs / f"{FIG}_polities.mp4"
        with writer.saving(fig, str(path), dpi=90):
            for y in range(0, int(T1) + 1, 2):
                ax.clear()
                row = m.owner[y]
                ax.add_collection(
                    PolyCollection(polys, facecolors=face_colours(row), edgecolors="none")
                )
                borders(ax, row, lw=0.3)
                ax.set_xlim(old[0], old[1])
                ax.set_ylim(old[2], old[3])
                ax.set_aspect("equal")
                ax.set_axis_off()
                labels(ax, row, old, 4)
                ax.set_title(
                    f"G6 member {m.seed}, year {y} ({'timeline' if y < BRANCH else 'model'})",
                    fontsize=10,
                    loc="left",
                )
                writer.grab_frame()
        plt.close(fig)
        made.append(str(path))
        say(f"animation {path.name}")
    except Exception as exc:  # the animation is optional
        say(f"no animation: {exc}")
    return made


# ----------------------------------------------------------------------------- main


def timing(say: Callable[[str], None]) -> dict[str, Any]:
    """Seed 0 of the historical mode and of the model mode, 0 -> 200, in one process
    (the inputs, units and timeline built first, outside both)."""
    from scenarios.world import simulate

    t = time.perf_counter()
    inputs = world_inputs()
    world_history(inputs)
    out: dict[str, Any] = {"inputs_and_units_s": time.perf_counter() - t}
    for cls in (WorldHistorical, WorldModelledNoDistance, WorldModelledDistance, WorldModelled) * 2:
        sim = simulate(inputs, cls, seed=0)
        t = time.perf_counter()
        sim.run()
        wall = time.perf_counter() - t
        key = cls.__name__
        out.setdefault(key, []).append(
            {"wall_s": wall, "systems_s": {k: float(v) for k, v in sim.timings.items()}}
        )
        say(f"{key}: {wall:.1f}s {dict((k, round(float(v), 1)) for k, v in sim.timings.items())}")
    h = min(r["wall_s"] for r in out["WorldHistorical"])
    mo = min(r["wall_s"] for r in out["WorldModelled"])
    out["ratio_run"] = mo / h
    out["ratio_member"] = (mo + out["inputs_and_units_s"]) / (h + out["inputs_and_units_s"])
    nd = min(r["wall_s"] for r in out["WorldModelledNoDistance"])
    out["ratio_run_no_distance"] = nd / h
    dist = min(r["wall_s"] for r in out["WorldModelledDistance"])
    out["ratio_run_no_herders"] = dist / h
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--first-seed", type=int, default=0, help="seeds first-seed .. first-seed+n-1")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--timing", action="store_true", help="only the timing of one member each")
    ap.add_argument("--fig", default=FIG, help="prefix of the figures (keeps an earlier run's)")
    ap.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="with --analyse-only: write the summary here (keeps the run's summary.json)",
    )
    ap.add_argument("--no-figures", action="store_true", help="the numbers only")  # fmt: skip
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="default",
                    help="default (WorldModelled: B3', = hold-b3x); ab+herd (g6-ren-herd), ab+feed, ab+herd0; ab (g6-rev-ab), a, b, none (g6-rev-none); hold-*")  # fmt: skip
    args = ap.parse_args()
    globals()["FIG"] = args.fig
    paths = DataPaths.default()
    out = args.out or paths.cache_dir("runs", "g6-r4")
    out.mkdir(parents=True, exist_ok=True)
    figs = paths.cache_dir("figures")
    figs.mkdir(parents=True, exist_ok=True)
    say = say_factory(time.perf_counter())
    summary_path = out / "summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if args.timing:
        summary["timing"] = timing(say)
        summary_path.write_text(json.dumps(summary, indent=1, default=str))
        return 0
    if not args.analyse_only:
        factory = WorldMembers(
            VARIANTS[args.variant], snapshot_times=SNAP, snapshot_variables=SNAP_VARS
        )
        secs: dict[int, float] = {}

        def progress(seed: int, s: float) -> None:
            secs[seed] = s
            say(f"member {seed} done in {s:.1f}s")

        t = time.perf_counter()
        seeds = range(args.first_seed, args.first_seed + args.n)
        run_ensemble(factory, seeds, out / "members", workers=args.workers, progress=progress)
        summary["ensemble"] = {"members": args.n, "first_seed": args.first_seed,
                               "workers": args.workers, "variant": args.variant,
                               "wall_seconds": time.perf_counter() - t, "member_seconds": secs}  # fmt: skip
        summary_path.write_text(json.dumps(summary, indent=1, default=str))
    if args.summary_out is not None:
        summary_path = args.summary_out
        summary_path.parent.mkdir(parents=True, exist_ok=True)
    globals()["FIGURES"] = not args.no_figures
    summary = analyse(out, figs, say, summary)
    summary_path.write_text(json.dumps(summary, indent=1, default=str))
    say(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
