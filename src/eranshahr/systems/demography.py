"""Demography: logistic growth towards the carrying capacity, and mortality shocks.

Per node and step ``dt`` (years), with population ``P``, carrying capacity ``K`` and food
ratio ``φ`` from production, war pressure ``w`` from the war system (same year: it runs
first):

1. **famine**: shortfall ``d = max(0, 1 - φ / φ_c)`` (a ratio above ``φ_c`` is absorbed
   by stores and thinner rations); survivors ``s_f = exp(-μ_f d dt)``;
2. **war**: ``s_w = exp(-μ_w w dt)``;
3. **epidemics** (:class:`MortalityShock` hooks: a time window, an annual death rate and
   a region or a set of polities): ``s_e = Π (1 - rate)^dt`` over active shocks covering
   the node;
4. **growth** of the survivors ``P' = P s_f s_w s_e`` below the capacity, by the exact
   logistic solution (non-negative, stable for any ``dt``)::

       P'' = K P' e^{r dt} / (K + P' (e^{r dt} - 1))     if P' < K,   else  P'' = P'

   (above ``K`` there is no growth; famine brings it down in bad years).

Deaths are attributed in that order (famine, war, epidemic). Per polity (the main face
of each node) and step the system records a row of ``demography`` (population, growth,
deaths by cause) and logs a ``famine`` event when famine deaths reach
``famine_event_min``, explaining it with the food ratio, the harvest factors and the
climate and land-use inputs (with their provenance) over the famine nodes, and an
``epidemic`` event per active shock. The new population's provenance gains the
assumption sources (overrides, interventions) of the carrying capacity it grew towards.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.core.uncertain import Param
from eranshahr.engine.events import Cause, cause_of
from eranshahr.engine.system import System, SystemContext, Update, param
from eranshahr.features.base import Region
from eranshahr.features.ids import FeatureId
from eranshahr.layers.names import IRRIGATION_SUPPLY, LAND_FRACTION, PRECIPITATION, TEMPERATURE
from eranshahr.state.variables import NodalProvenance, assumptions, with_assumptions_of
from eranshahr.systems.common import (
    CARRYING_CAPACITY,
    FOOD_RATIO,
    HARVEST,
    POLITIES,
    POPULATION,
    WAR_PRESSURE,
    membership,
    regions,
)
from eranshahr.systems.production import Harvest

__all__ = ["DemographyParams", "DemographySystem", "MortalityShock", "logistic"]


@dataclass(frozen=True)
class MortalityShock:
    """An epidemic (or any mortality) hook: during ``[start, end)`` the nodes inside
    ``region`` (or of the ``polities``; everywhere if neither) lose ``rate`` of their
    population per year. ``detail`` cites the assumption."""

    name: str
    start: float
    end: float
    rate: float
    region: Region | None = None
    polities: tuple[FeatureId, ...] = ()
    detail: str = ""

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

    growth_rate: Param = 0.005
    """``r`` (per year): intrinsic growth of a pre-modern population with room to grow."""
    famine_threshold: Param = 0.9
    """``φ_c``."""
    famine_mortality: Param = 0.3
    """``μ_f`` (per year at a total failure)."""
    war_mortality: Param = 0.01
    """``μ_w`` (per year at war pressure 1)."""
    shocks: tuple[MortalityShock, ...] = ()
    famine_event_min: float = 1_000.0
    """Famine deaths (persons) in a polity and step that make an event."""
    polities: str = POLITIES


def logistic(
    p: NDArray[np.float64], k: NDArray[np.float64], r: float, dt: float
) -> NDArray[np.float64]:
    """Exact logistic growth over ``dt`` where ``p < k`` (``p`` unchanged elsewhere)."""
    g = math.exp(r * dt)
    grow = (p < k) & (k > 0)
    out = np.array(p, dtype=np.float64)
    pk = p[grow]
    kk = k[grow]
    out[grow] = kk * pk * g / (kk + pk * (g - 1.0))
    return out


class DemographySystem(System):
    """Growth and mortality (see the module docstring)."""

    def __init__(self, params: DemographyParams | None = None, *, name: str = "demography"):
        self.params = params or DemographyParams()
        self.name = name
        self.inputs = (CARRYING_CAPACITY, FOOD_RATIO, HARVEST)
        self.optional = (WAR_PRESSURE,)
        self.outputs = (POPULATION,)
        self.step = 1.0
        self._masks: dict[tuple[str, int], NDArray[np.bool_]] = {}

    def _shock_mask(self, ctx: SystemContext, shock: MortalityShock) -> NDArray[np.bool_]:
        def make() -> NDArray[np.bool_]:
            n = ctx.mesh.n_nodes
            mask = np.ones(n, dtype=bool)
            if shock.region is not None:
                from eranshahr.features.base import region_mask

                mask &= np.asarray(region_mask(shock.region)(ctx.t, ctx.mesh.nodes), dtype=bool)
            if shock.polities:
                m = membership(ctx, self.params.polities)
                if m is None:
                    raise KeyError(f"shock {shock.name!r} names polities but there is no layer")
                sel = np.zeros(n, dtype=bool)
                for f in shock.polities:
                    sel[m.nodes_of(f)] = True
                mask &= sel
            return mask

        key = (shock.name, id(ctx.mesh))
        if key not in self._masks:
            self._masks[key] = make()
        return self._masks[key]

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        p = self.params
        dt = ctx.dt
        pop_var = ctx.state.var(POPULATION)
        pop = np.asarray(pop_var.value, dtype=np.float64)
        k = np.asarray(ctx.state[CARRYING_CAPACITY], dtype=np.float64)
        phi = np.asarray(ctx.state[FOOD_RATIO], dtype=np.float64)
        harvest: Harvest = ctx.state[HARVEST]
        war = (
            np.asarray(ctx.state[WAR_PRESSURE], dtype=np.float64)
            if WAR_PRESSURE in ctx.state
            else np.zeros_like(pop)
        )
        phi_c = param(p.famine_threshold)
        deficit = np.maximum(0.0, 1.0 - phi / phi_c)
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
        new = logistic(survivors, k, param(p.growth_rate), dt)
        growth = new - survivors

        prov = pop_var.provenance
        nodal = (
            prov
            if isinstance(prov, NodalProvenance)
            else NodalProvenance.uniform(
                len(pop), prov or Provenance.of(Source(SourceKind.MODEL, self.name))
            )
        )
        k_prov = ctx.state.var(CARRYING_CAPACITY).provenance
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
        causes: list[Cause] = [
            cause_of("food_ratio", phi[nodes], w, detail="food / need, population-weighted"),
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
