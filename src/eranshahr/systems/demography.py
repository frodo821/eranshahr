"""Demography: births and deaths driven by food per person (Malthusian), and mortality
shocks.

Per node and step ``dt`` (years), with population ``P`` and the food ratio ``φ = F /
(need P)`` from production (food per person over the need), war pressure ``w`` from the
war system (same year: it runs first):

1. **famine**: shortfall ``d = max(0, 1 - φ / φ_f)`` (a ratio above ``φ_f`` is absorbed
   by stores and thinner rations); survivors ``s_f = exp(-μ_f d dt)``;
2. **war**: ``s_w = exp(-μ_w w dt)``;
3. **epidemics** (:class:`MortalityShock` hooks: a time window, an annual death rate and
   a region, a set of polities or fixed nodes): ``s_e = Π (1 - rate)^dt`` over active
   shocks covering the node;
4. **births and deaths** of the survivors ``P' = P s_f s_w s_e`` respond to food per
   person (:func:`vital_rates`)::

       b(φ) = b0 min(φ, φ_sat)^η_b,     d(φ) = max(d_min, d0 max(φ, φ_min)^(-η_d)),
       P'' = P' exp((b - d) dt)

   with ``b0 = d0``: the population is stationary when food per person is the need
   (``φ = 1``), grows above it (faster up to ``φ_sat``) and shrinks below it. The floor
   ``d_min`` (default ``0``, none) caps the growth at ``b0 φ_sat^η_b - d_min``. The
   population therefore tends to the subsistence population ``K*`` that production
   reports (``carrying_capacity``), which is not an input here (a famine event cites
   ``population / food_capacity`` over the famine nodes).

During the first ``spin_up`` years (a scenario option) there are no famine deaths and
births equal deaths: exchange and migration relax the initial population map toward
what the land feeds before the vital rates start.

Deaths are attributed in that order (famine, war, epidemic; the background balance of
births and deaths is ``growth``). Per polity (the main face of each node) and step the
system records a row of ``demography`` (population, growth, births, deaths by cause) and
logs a ``famine`` event when famine deaths reach ``famine_event_min``, explaining it
with the food ratio, the harvest factors and the climate and land-use inputs (with their
provenance) over the famine nodes, and an ``epidemic`` event per active shock. The new
population's provenance gains the assumption sources (overrides, interventions) of the
food it lived on.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.core.uncertain import Param
from eranshahr.engine.events import Cause, cause_of
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext, Update, param
from eranshahr.features.base import Region
from eranshahr.features.ids import FeatureId
from eranshahr.layers.names import IRRIGATION_SUPPLY, LAND_FRACTION, PRECIPITATION, TEMPERATURE
from eranshahr.state.variables import NodalProvenance, assumptions, with_assumptions_of
from eranshahr.systems.common import (
    FAMINE_THRESHOLD,
    FOOD_CAPACITY,
    FOOD_RATIO,
    HARVEST,
    POLITIES,
    POLITY_STATE,
    POPULATION,
    VITAL,
    WAR_PRESSURE,
    cached,
    membership,
    polity_state,
    regions,
)
from eranshahr.systems.production import Harvest

__all__ = ["DemographyParams", "DemographySystem", "MortalityShock", "vital_rates"]


@dataclass(frozen=True)
class MortalityShock:
    """An epidemic (or any mortality) hook: during ``[start, end)`` the nodes inside
    ``region`` (or of the ``polities``, or among ``nodes``; everywhere if none; the
    intersection if several) lose ``rate`` of their population per year (a named polity
    that no longer exists, as in a model mode where it fell, covers no node). ``nodes``:
    fixed mesh nodes, whoever holds them (G6: the historical Roman Empire of a year).
    ``detail`` cites the assumption."""

    name: str
    start: float
    end: float
    rate: float
    region: Region | None = None
    polities: tuple[FeatureId, ...] = ()
    detail: str = ""
    nodes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.start < self.end:
            raise ValueError(f"shock {self.name!r}: start must be before end")
        if not 0 <= self.rate < 1:
            raise ValueError(f"shock {self.name!r}: rate must be in [0, 1)")

    def active(self, t: float) -> bool:
        return self.start <= t < self.end

    @property
    def source(self) -> Source:
        return Source(SourceKind.OVERRIDE, self.name, self.detail or f"{self.rate:g}/yr")


@dataclass(frozen=True)
class DemographyParams:
    """Parameters of :class:`DemographySystem` (see the module docstring)."""

    birth_rate: Param = 0.04
    """``b0 = d0`` (per year): crude birth (and death) rate at subsistence (pre-modern
    agrarian populations: 35-45 per 1000)."""
    fertility_elasticity: Param = 0.3
    """``η_b``: births rise with food per person (late marriage, lactation)."""
    mortality_elasticity: Param = 0.5
    """``η_d``: deaths fall with food per person."""
    food_saturation: Param = 1.5
    """``φ_sat``: food per person above this does not raise births further."""
    food_floor: Param = 0.2
    """``φ_min``: the background mortality stops rising below this (famine takes over)."""
    mortality_floor: Param = 0.0
    """``d_min`` (per year): the background death rate does not fall below this however
    much food there is (``0``: no floor, the default). P7-surv: the crude death rate of the
    lowest-mortality pre-industrial life table read (``docs/p7-surv.md``)."""
    famine_threshold: Param = FAMINE_THRESHOLD
    """``φ_f``."""
    spin_up: Param = 0.0
    """Years from the start without births, deaths or famine (people only move)."""
    famine_mortality: Param = 0.3
    """``μ_f`` (per year at a total failure)."""
    war_mortality: Param = 0.01
    """``μ_w`` (per year at war pressure 1)."""
    shocks: tuple[MortalityShock, ...] = ()
    famine_event_min: float = 1_000.0
    """Famine deaths (persons) in a polity and step that make an event."""
    polities: str = POLITIES
    vital_state: bool = False
    """Write the state ``vital`` (each node's births and deaths of the step, persons; P7-5's
    population groups read it). A record: the population is the same either way."""


def vital_rates(
    phi: NDArray[np.float64], params: DemographyParams
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Birth and death rates (per year) at the food ratios ``phi`` (module docstring)."""
    b0 = param(params.birth_rate)
    f = np.asarray(phi, dtype=np.float64)
    births = b0 * np.minimum(np.maximum(f, 0.0), param(params.food_saturation)) ** param(
        params.fertility_elasticity
    )
    deaths = b0 * np.maximum(f, param(params.food_floor)) ** (-param(params.mortality_elasticity))
    d_min = param(params.mortality_floor)
    if d_min > 0.0:
        deaths = np.maximum(deaths, d_min)
    return births, deaths


class DemographySystem(System):
    """Growth and mortality (see the module docstring)."""

    tables = MappingProxyType({"demography": TableSpec(("t", "region"))})

    def __init__(self, params: DemographyParams | None = None, *, name: str = "demography"):
        self.params = params or DemographyParams()
        self.name = name
        self.inputs = (FOOD_RATIO, HARVEST)
        self.optional = (FOOD_CAPACITY, WAR_PRESSURE, POLITY_STATE)
        self.outputs = (POPULATION, VITAL) if self.params.vital_state else (POPULATION,)
        self.step = 1.0

    def _shock_mask(self, ctx: SystemContext, shock: MortalityShock) -> NDArray[np.bool_]:
        def make() -> NDArray[np.bool_]:
            n = ctx.mesh.n_nodes
            mask = np.ones(n, dtype=bool)
            if shock.region is not None:
                from eranshahr.features.base import region_mask

                mask &= np.asarray(
                    region_mask(shock.region)(ctx.t, ctx.mesh.sample_points), dtype=bool
                )
            if shock.polities:
                m = membership(ctx, self.params.polities)
                if m is None:
                    raise KeyError(f"shock {shock.name!r} names polities but there is no layer")
                sel = np.zeros(n, dtype=bool)
                for f in shock.polities:
                    if f in m.ids:  # a polity that no longer exists (model mode) has no nodes
                        sel[m.nodes_of(f)] = True
                mask &= sel
            if shock.nodes:
                sel = np.zeros(n, dtype=bool)
                sel[np.asarray(shock.nodes, dtype=np.intp)] = True
                mask &= sel
            return mask

        polities = (
            (polity_state(ctx) or ctx.world.features.get(self.params.polities))
            if shock.polities
            else None
        )
        out: NDArray[np.bool_] = cached(
            self, ("shock_mask", shock.name), make, deps=(ctx.mesh, polities)
        )
        return out

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        p = self.params
        dt = ctx.dt
        pop_var = ctx.state.var(POPULATION)
        pop = np.asarray(pop_var.value, dtype=np.float64)
        k = (
            np.asarray(ctx.state[FOOD_CAPACITY], dtype=np.float64)
            if FOOD_CAPACITY in ctx.state
            else np.zeros_like(pop)
        )
        phi = np.asarray(ctx.state[FOOD_RATIO], dtype=np.float64)
        harvest: Harvest = ctx.state[HARVEST]
        war = (
            np.asarray(ctx.state[WAR_PRESSURE], dtype=np.float64)
            if WAR_PRESSURE in ctx.state
            else np.zeros_like(pop)
        )
        phi_c = param(p.famine_threshold)
        # spin-up: the first years only move people (exchange, migration), so the initial
        # map relaxes toward what the land feeds before anyone is born or starves
        relaxing = ctx.t < ctx.t0 + float(param(p.spin_up))
        deficit = np.zeros_like(pop) if relaxing else np.maximum(0.0, 1.0 - phi / phi_c)
        s_f = np.exp(-param(p.famine_mortality) * deficit * dt)
        s_w = np.exp(-param(p.war_mortality) * np.clip(war, 0.0, 1.0) * dt)
        s_e = np.ones_like(pop)
        active = [s for s in p.shocks if s.active(ctx.t)]
        for shock in active:
            mask = self._shock_mask(ctx, shock)
            s_e[mask] *= (1.0 - shock.rate) ** dt
        after_f = pop * s_f
        after_w = after_f * s_w
        survivors = after_w * s_e
        famine_deaths = pop - after_f
        war_deaths = after_f - after_w
        epidemic_deaths = after_w - survivors
        births, deaths = vital_rates(np.where((pop > 0) & (not relaxing), phi, 1.0), p)
        new = survivors * np.exp((births - deaths) * dt)
        growth = new - survivors

        prov = pop_var.provenance
        nodal = (
            prov
            if isinstance(prov, NodalProvenance)
            else NodalProvenance.uniform(
                len(pop), prov or Provenance.of(Source(SourceKind.MODEL, self.name))
            )
        )
        k_prov = ctx.state.var(FOOD_RATIO).provenance
        if isinstance(k_prov, NodalProvenance):
            nodal = with_assumptions_of(nodal, k_prov)
        for shock in active:
            nodal = nodal.with_source(shock.source, np.flatnonzero(self._shock_mask(ctx, shock)))

        for region, nodes in regions(ctx, p.polities):
            ctx.record(
                "demography",
                region=region,
                population=float(new[nodes].sum()),
                growth=float(growth[nodes].sum()),
                births=float((survivors[nodes] * births[nodes]).sum() * dt),
                famine_deaths=float(famine_deaths[nodes].sum()),
                war_deaths=float(war_deaths[nodes].sum()),
                epidemic_deaths=float(epidemic_deaths[nodes].sum()),
            )
            fd = float(famine_deaths[nodes].sum())
            if fd >= p.famine_event_min:
                where = nodes[(deficit[nodes] > 0) & (pop[nodes] > 0)]
                self._famine_event(ctx, region, where, fd, pop, k, phi, harvest)
        for shock in active:
            mask = self._shock_mask(ctx, shock)
            ctx.log.event(
                "epidemic",
                f"{shock.name}: {shock.rate:.1%}/yr mortality",
                magnitude=float(epidemic_deaths[mask].sum()),
                unit="persons",
                nodes=np.flatnonzero(mask),
                causes=(
                    Cause(
                        shock.name,
                        shock.rate,
                        "1/yr",
                        shock.detail or "mortality shock",
                        (Provenance.of(shock.source),),
                    ),
                ),
            )
        if p.vital_state:
            born = survivors * births * dt
            return {
                POPULATION: Update(new, nodal),
                VITAL: {"births": born, "deaths": pop + born - new},
            }
        return {POPULATION: Update(new, nodal)}

    def _famine_event(
        self,
        ctx: SystemContext,
        region: str,
        nodes: NDArray[np.intp],
        deaths: float,
        pop: NDArray[np.float64],
        k: NDArray[np.float64],
        phi: NDArray[np.float64],
        harvest: Harvest,
    ) -> None:
        w = pop[nodes]
        # the assumptions behind the food (this year's inputs and the labour shares
        # shaped in earlier years, e.g. fields abandoned in a drought that has ended)
        fr = ctx.state.var(FOOD_RATIO).provenance
        behind = (
            tuple(h for h in fr.distinct(nodes) if assumptions(h))
            if isinstance(fr, NodalProvenance)
            else ()
        )
        causes: list[Cause] = [
            cause_of(
                "food_ratio",
                phi[nodes],
                w,
                detail="food / need, population-weighted",
                provenance=behind,
            ),
            cause_of(
                "harvest_factor", harvest.harvest_factor[nodes], w, detail="this year's weather"
            ),
            cause_of(
                "population_over_capacity",
                np.array([pop[nodes].sum() / max(float(k[nodes].sum()), 1e-300)]),
                np.ones(1),
                detail="population / capacity over the famine nodes",
            ),
            cause_of("water_factor", harvest.water_factor[nodes], w, detail="rain-fed"),
            cause_of("temperature_factor", harvest.temperature_factor[nodes], w),
            cause_of("irrigated_share", harvest.irrigated_share[nodes], w),
        ]
        for name, unit in (
            (PRECIPITATION.name, "mm/yr"),
            (TEMPERATURE.name, "degC"),
            (IRRIGATION_SUPPLY.name, ""),
        ):
            s = harvest.samples.get(name)
            if s is None:
                continue
            hist = NodalProvenance.of_sample(s).distinct(nodes)
            causes.append(cause_of(name, s.values[nodes], w, unit=unit, provenance=hist))
        # the land (water levels) only when an assumption moved it at these nodes
        s = harvest.samples.get(LAND_FRACTION.name)
        if s is not None:
            hist = NodalProvenance.of_sample(s).distinct(nodes)
            if any(assumptions(h) for h in hist):
                causes.append(cause_of(LAND_FRACTION.name, s.values[nodes], w, provenance=hist))
        ctx.log.event(
            "famine",
            f"famine at {len(nodes)} nodes",
            magnitude=deaths,
            unit="persons",
            region=region,
            nodes=nodes,
            causes=causes,
        )
