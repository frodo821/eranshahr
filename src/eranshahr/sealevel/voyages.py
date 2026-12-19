"""Sea crossings as discrete events (option E of ``docs/p7-seafaring.md`` §6.0, values
pre-registered in §10.1). Off by default: a scenario opts in by using
:class:`VoyageCrossings` instead of :class:`~eranshahr.sealevel.runtime.SeaCrossings`
and adding the :class:`SeaVoyages` system.

**No leakage** (:class:`VoyageCrossings`, an effect): the routing of the era coast with
the crossing arcs that join **different land components** removed (arcs within one
component, e.g. across a bay, stay). Local exchange and migration then never move anyone
across the sea: without a path between components, the backward-Euler exchange and the
migration reach stop at the coast, so no small positive number of people appears beyond
it (tested).

**Voyages** (:class:`SeaVoyages`, each year, after migration):

1. *Launches*: every source node ``i`` (a candidate of the outcome table at the year's
   step with population ``N_i >= g``) launches ``A_i ~ Poisson(r N_i / N_ref * dt)``
   parties of ``g`` persons (fewer if the node runs short: launches stop when
   ``N_i < g``).
2. *Target and month*: one of ``i``'s candidate targets, uniformly; the outcome table
   picks the month (:class:`VoyageOutcomes`).
3. *Outcome*: one draw from the table's landing distribution: a land node ``k`` of
   another component (an **arrival**), of the source's own component (the party
   **returns**: its persons are put at ``k``), or none (**lost** at sea: all die). A
   landing node without habitable land at the year's step counts as lost.
4. *Founding*: arrivals on a component holding fewer than ``empty_below`` persons
   (before this year's arrivals) are founders. ``"branching"``: each party survives
   with ``1 - (d/b)^g`` (the ultimate extinction probability of a linear birth-death
   process started at ``g``, Kendall 1948), ``b`` and ``d`` the model's own vital rates
   at the food saturation ``φ_sat`` (``vital_rates``); ``"threshold"``: the founders of
   a component survive together if they number at least ``N_q`` this year, else all
   die (Bird et al. 2019's quasi-extinction threshold). Arrivals on a peopled component
   join it.

Persons are conserved except the lost and the failed founders (recorded). Random draws
come from one keyed stream per year (``ctx.substream(year)``) in a fixed order (sources
by node index, launches in order), so they do not depend on any other system's draws.

**Outcome tables** (:class:`VoyageOutcomes`): :class:`ArcOutcomes` is the upper-bound
version (c): the passable crossing arcs of the coast's table (``ell``, speed, time cap)
between different components, each reaching its target with probability 1.
:class:`~eranshahr.sealevel.drift_arcs.DriftOutcomes` reads the drift tables.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext, param
from eranshahr.features.base import EffectContext
from eranshahr.sealevel.runtime import CROSSING_LABEL, CrossingChoice, EraCoast, SeaCrossings
from eranshahr.space.routing import RoutingGraph
from eranshahr.systems.common import POPULATION
from eranshahr.systems.demography import DemographyParams, vital_rates

__all__ = [
    "FOUNDING_RULES",
    "ArcOutcomes",
    "Outcome",
    "SeaVoyages",
    "VoyageCrossings",
    "VoyageOutcomes",
    "VoyageParams",
    "extinction_ratio",
]

FOUNDING_RULES: Final = ("branching", "threshold")


@dataclass(frozen=True)
class VoyageParams:
    """The pre-registered values of option E (``docs/p7-seafaring.md`` §10.1)."""

    party: float = 10.0
    """``g`` (persons per voyage; band 5, 50)."""
    launch_rate: float = 0.05
    """``r`` (voyages per year per ``launch_per`` persons on a source node; band 0.01,
    0.25)."""
    launch_per: float = 1000.0
    """``N_ref``."""
    founding: str = "branching"
    """``"branching"`` (main) or ``"threshold"``."""
    threshold: float = 20.0
    """``N_q`` of the ``"threshold"`` rule."""
    empty_below: float = 1.0
    """A component with fewer persons is empty (its arrivals are founders)."""
    demography: DemographyParams = field(default_factory=DemographyParams)
    """Whose vital rates the ``"branching"`` rule uses (the scenario's)."""
    event_min: float = 1.0
    """Founders (persons) that make a ``sea_founding`` event."""

    def __post_init__(self) -> None:
        if self.founding not in FOUNDING_RULES:
            raise ValueError(f"founding must be one of {FOUNDING_RULES}, got {self.founding!r}")
        if not (self.party > 0 and self.launch_per > 0 and self.launch_rate >= 0):
            raise ValueError("party and launch_per must be positive, launch_rate >= 0")


def extinction_ratio(demography: DemographyParams) -> float:
    """``d / b`` of the model's vital rates on empty land (food per person at the
    saturation ``φ_sat``)."""
    phi = np.array([float(param(demography.food_saturation))])
    b, d = vital_rates(phi, demography)
    return float(d[0] / b[0])


@dataclass(frozen=True, eq=False)
class Outcome:
    """Where one voyage ends: landing ``nodes`` with probabilities ``prob`` (the rest,
    ``1 - Σ prob``, is lost at sea)."""

    nodes: NDArray[np.int64]
    prob: NDArray[np.float64]


class VoyageOutcomes(Protocol):
    """Candidate targets and voyage outcomes at a table step."""

    def candidates(self, step: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """``(src, dst)``: the directed candidate pairs (different land components),
        sorted by ``(src, dst)``."""
        ...

    def outcome(self, step: int, src: int, dst: int) -> Outcome:
        """The landing distribution of a voyage from ``src`` aimed at ``dst``."""
        ...


class ArcOutcomes:
    """Version (c), the upper bound: the passable crossing arcs between different land
    components reach their target with probability 1 (module docstring)."""

    def __init__(self, coast: EraCoast, choice: CrossingChoice | None = None) -> None:
        if coast.crossings is None:
            raise ValueError("the coast has no crossing table")
        self.coast = coast
        self.choice = choice or CrossingChoice()
        self._cache: dict[int, tuple[NDArray[np.int64], NDArray[np.int64]]] = {}

    def candidates(self, step: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        if step not in self._cache:
            c = self.choice
            assert self.coast.crossings is not None
            arcs = self.coast.crossings.at(step, c.ell_m, c.speed, c.time_max_s)
            src, dst = arcs["src"].astype(np.int64), arcs["dst"].astype(np.int64)
            if c.undetermined == "closed":
                from eranshahr.sealevel.crossings import FLAG_BITS

                keep = (arcs["flags"] & FLAG_BITS["undetermined"]) == 0
                src, dst = src[keep], dst[keep]
            comp = self.coast.components(step)
            inter = (comp[src] != comp[dst]) & (comp[src] >= 0) & (comp[dst] >= 0)
            src, dst = src[inter], dst[inter]
            order = np.lexsort((dst, src))
            self._cache[step] = (src[order], dst[order])
        return self._cache[step]

    def outcome(self, step: int, src: int, dst: int) -> Outcome:
        return Outcome(np.array([dst], dtype=np.int64), np.ones(1))


class VoyageCrossings(SeaCrossings):
    """:class:`~eranshahr.sealevel.runtime.SeaCrossings` without the crossing arcs that
    join different land components (module docstring)."""

    name = "sea_crossings"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VoyageCrossings) and super().__eq__(other)

    def __hash__(self) -> int:
        return hash(("voyage", super().__hash__()))

    def routing_key(self, t: float) -> Hashable:
        return super().routing_key(t)

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        out = super().routing(graph, ctx)
        arcs = out.arcs_labelled(CROSSING_LABEL)
        if not len(arcs):
            return out
        comp = self.coast.components(self.coast.step(ctx.t))
        a = out.arcs[arcs]
        inter = comp[a[:, 0]] != comp[a[:, 1]]
        return out.without_arcs(arcs[inter]) if inter.any() else out


class SeaVoyages(System):
    """Sea crossings as discrete events (module docstring)."""

    tables = MappingProxyType({"sea_voyages": TableSpec(("t",))})

    def __init__(
        self,
        coast: EraCoast,
        outcomes: VoyageOutcomes,
        params: VoyageParams | None = None,
        *,
        name: str = "sea_voyages",
        after: tuple[str, ...] = ("local_exchange", "migration"),
    ) -> None:
        self.coast = coast
        self.outcomes = outcomes
        self.params = params or VoyageParams()
        self.name = name
        self.inputs = (POPULATION,)
        self.outputs = (POPULATION,)
        self.after = after
        self.step = 1.0
        self._ratio = extinction_ratio(self.params.demography)

    def checkpoint_static(self) -> dict[str, object]:
        """Static parts a checkpoint refers to by name."""
        return {"coast": self.coast, "outcomes": self.outcomes}

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        p = self.params
        t = ctx.t
        k = self.coast.step(t)
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        new, rec, founded = voyage_year(
            pop,
            self.coast.components(k),
            self.coast.habitable(t) > 0,
            self.outcomes,
            k,
            p,
            self._ratio,
            ctx.substream(int(np.floor(t))),
            ctx.dt,
        )
        ctx.record("sea_voyages", step=float(k), **rec)
        for comp_id, node, persons in founded:
            if persons >= p.event_min:
                ctx.log.event(
                    "sea_founding",
                    f"{persons:.0f} founders settle land component {comp_id} at node {node}",
                    magnitude=persons,
                    unit="persons",
                    nodes=np.array([node], dtype=np.intp),
                )
        return {POPULATION: new} if rec["launches"] > 0 else {}


def voyage_year(
    population: NDArray[np.float64],
    components: NDArray[np.int32],
    habitable: NDArray[np.bool_],
    outcomes: VoyageOutcomes,
    step: int,
    params: VoyageParams,
    ratio: float,
    rng: np.random.Generator,
    dt: float = 1.0,
) -> tuple[NDArray[np.float64], dict[str, float], list[tuple[int, int, float]]]:
    """One year of voyages (module docstring): the new population, the record (counts
    and persons) and the foundings ``(component, node, persons)``."""
    p = params
    pop = np.asarray(population, dtype=np.float64).copy()
    comp = np.asarray(components)
    g = float(p.party)
    rec = {
        "launches": 0.0,
        "sent": 0.0,
        "lost": 0.0,
        "returned": 0.0,
        "arrived": 0.0,
        "joined": 0.0,
        "founders": 0.0,
        "founded": 0.0,
        "failed": 0.0,
    }
    src, dst = outcomes.candidates(step)
    if not len(src):
        return pop, rec, []
    starts = np.flatnonzero(np.r_[True, src[1:] != src[:-1]])
    ends = np.r_[starts[1:], len(src)]
    nodes = src[starts]
    able = pop[nodes] >= g
    if not able.any():
        return pop, rec, []
    n_comp = int(comp.max()) + 1 if len(comp) else 0
    comp_pop = np.bincount(np.where(comp >= 0, comp, n_comp), weights=pop, minlength=n_comp + 1)[
        :n_comp
    ]
    lam = p.launch_rate * pop[nodes] / p.launch_per * dt
    counts = rng.poisson(np.where(able, lam, 0.0))
    arrivals: list[tuple[int, int]] = []  # (node, launch order)
    for s, a, b, cnt in zip(
        nodes.tolist(), starts.tolist(), ends.tolist(), counts.tolist(), strict=True
    ):
        for _ in range(int(cnt)):
            if pop[s] < g:
                break
            j = int(dst[a + int(rng.integers(b - a))])
            out = outcomes.outcome(step, s, j)
            u = float(rng.random())
            pop[s] -= g
            rec["launches"] += 1
            rec["sent"] += g
            cum = np.cumsum(out.prob)
            hit = int(np.searchsorted(cum, u, side="right"))
            if hit >= len(out.nodes):
                rec["lost"] += g
                continue
            kn = int(out.nodes[hit])
            if not habitable[kn] or comp[kn] < 0:
                rec["lost"] += g
                continue
            if comp[kn] == comp[s]:
                pop[kn] += g
                rec["returned"] += g
                continue
            arrivals.append((kn, len(arrivals)))
    founded: list[tuple[int, int, float]] = []
    if arrivals:
        rec["arrived"] = g * len(arrivals)
        by_comp: dict[int, list[int]] = {}
        for kn, _o in arrivals:
            by_comp.setdefault(int(comp[kn]), []).append(kn)
        surv = 1.0 - ratio**g
        for c in sorted(by_comp):
            landed = by_comp[c]
            if comp_pop[c] >= p.empty_below:
                for kn in landed:
                    pop[kn] += g
                rec["joined"] += g * len(landed)
                continue
            rec["founders"] += g * len(landed)
            if p.founding == "branching":
                ok = [kn for kn in landed if float(rng.random()) < surv]
            else:
                ok = landed if g * len(landed) >= p.threshold else []
            for kn in ok:
                pop[kn] += g
            rec["failed"] += g * (len(landed) - len(ok))
            if ok:
                rec["founded"] += 1
                founded.append((c, ok[0], g * len(ok)))
    return pop, rec, founded
