"""Agricultural production and carrying capacity.

Per mesh node ``i`` (area ``m_i``, its lumped mass) and year:

**Yield** of cropland (kg grain equivalent per m² per year, net of fallow and seed)::

    y = y_max * tech * soil * f_T(T) * [ (1 - ι) f_W(P) + ι ψ s ]

- ``f_T``: temperature suitability, a trapezoid of the mean annual temperature ``T``
  (°C): 0 below ``T0``, rising to 1 at ``T1``, 1 up to ``T2``, falling to 0 at ``T3``;
- ``f_W = clip((P - P_min) / (P_opt - P_min), 0, 1)``: rain-fed water factor of the annual
  precipitation ``P`` (mm/yr);
- ``ι``: irrigated share of the cropland, ``clip(irrigated_fraction / cropland_fraction,
  0, 1)``; ``irrigated_fraction`` is HYDE's, raised near rivers by the ``irrigation``
  effect (:mod:`eranshahr.features.irrigation`);
- ``ψ``: irrigated yield relative to the best rain-fed yield; ``s``: irrigation supply,
  the layer ``irrigation_supply`` (1 = normal river discharge; a drought scenario lowers
  it), 1 if absent;
- ``tech``: the polity's ``tech`` property (share-weighted at border nodes), 1 without a
  polity layer; ``soil``: the ``soil_fertility`` layer, 1 if absent.

**Carrying capacity** (persons per node, an average year)::

    K = y * C * m / need + d_past * L * m * f_past(P)

with ``C`` the cropland fraction (HYDE, held at the land-use year: the cultivated land is
not an outcome of the run), ``L`` the land fraction, ``need`` the grain a person needs
per year, ``d_past`` the density pastoralism supports on good rangeland and
``f_past = clip((P - P0_past) / (P1_past - P0_past), 0, 1)``.

**Calibration residual** (optional, ``calibrate=True``): at the start the model's
capacity cannot explain every person HYDE places (qanat irrigation, transhumant
pastoralism, crafts and trade, cities fed from afar). A fixed residual capacity::

    K_res = max(0, P(t0) / u_ref - K(t0))

(``u_ref``: the occupancy ``P / K`` assumed where the model falls short) is added to
``K`` for the whole run (the state ``capacity_residual``); it does not respond to the
climate, so counterfactuals act on the modelled part only. Its total is reported in the
``production`` table (``residual``) so the share of the population the model explains
stays visible.

**This year's food**: the harvest varies around ``K`` by a factor ``ε`` (lognormal,
mean 1, log-sd ``σ_h``) drawn per climate cell (squares of side ``cell``) from the
system's random stream; farming needs hands, so the food produced is::

    F = need * ε K * min(1, P_pop / (ℓ K))

(``ℓ``: the share of the capacity whose labour suffices to work all the land).
``food_ratio = F / (need * P_pop)`` and ``surplus = max(0, F - need * P_pop)``.

Outputs (state): ``capacity_residual`` (at the start), ``carrying_capacity``, ``food``,
``food_ratio``, ``surplus`` (nodal, provenance: the assumption sources of the layers they
were computed from) and
``harvest`` (a :class:`Harvest`: the factors and the layer samples behind them, for
explaining famines). Defaults (:class:`ProductionParams`) are order-of-magnitude values
for pre-modern Near-Eastern agriculture; see ``docs/p4-engine.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.uncertain import Param
from eranshahr.engine.system import System, SystemContext, Update, param
from eranshahr.layers.base import Sample
from eranshahr.layers.names import (
    CROPLAND_FRACTION,
    IRRIGATED_FRACTION,
    IRRIGATION_SUPPLY,
    LAND_FRACTION,
    PRECIPITATION,
    SOIL_FERTILITY,
    TEMPERATURE,
)
from eranshahr.state.variables import NodalProvenance, with_assumptions_of
from eranshahr.systems.common import (
    CAPACITY_RESIDUAL,
    CARRYING_CAPACITY,
    FOOD,
    FOOD_RATIO,
    HARVEST,
    POLITIES,
    POPULATION,
    SURPLUS,
    membership,
)

__all__ = ["Harvest", "ProductionParams", "ProductionSystem", "trapezoid", "water_factor"]


@dataclass(frozen=True)
class ProductionParams:
    """Parameters of :class:`ProductionSystem` (see the module docstring)."""

    yield_max: Param = 0.02
    """``y_max``: net rain-fed yield in optimal conditions, kg m-2 yr-1 (200 kg/ha/yr:
    ~500 kg/ha gross, half the land fallow each year, a fifth kept as seed; calibrated,
    see ``docs/p4-engine.md``)."""
    irrigated_ratio: Param = 1.6
    """``ψ``: irrigated yield over the best rain-fed yield."""
    need: Param = 250.0
    """Grain equivalent a person needs per year (kg)."""
    precip_min: Param = 150.0
    precip_opt: Param = 550.0
    temp: tuple[float, float, float, float] = (0.0, 8.0, 26.0, 33.0)
    """``(T0, T1, T2, T3)`` of the temperature trapezoid (°C)."""
    pastoral_density: Param = 1.0e-6
    """``d_past``: persons per m² on good rangeland (1 per km²)."""
    pastoral_precip: tuple[float, float] = (50.0, 300.0)
    """``(P0_past, P1_past)`` (mm/yr)."""
    labour_share: Param = 0.25
    """``ℓ``."""
    harvest_sd: Param = 0.15
    """``σ_h``: log-sd of the yearly harvest factor."""
    harvest_cell: Param = 200_000.0
    """Side of the climate cells sharing one harvest factor (m)."""
    land_use_year: float | None = None
    """Year at which cropland and irrigated fractions are read (``None``: the run start)."""
    polities: str = POLITIES
    """Feature layer giving ``tech`` (ignored if absent)."""
    calibrate: bool = False
    """Add the calibration residual ``K_res`` (see the module docstring)."""
    reference_occupancy: Param = 0.9
    """``u_ref``."""


@dataclass(frozen=True, eq=False)
class Harvest:
    """The drivers of one year's harvest at every node: factor arrays (``(N,)``) and
    the layer samples (with provenance) they come from, by layer name."""

    temperature_factor: NDArray[np.float64]
    water_factor: NDArray[np.float64]
    irrigated_share: NDArray[np.float64]
    harvest_factor: NDArray[np.float64]
    samples: Mapping[str, Sample] = field(default_factory=dict)


def trapezoid(
    x: NDArray[np.float64], a: float, b: float, c: float, d: float
) -> NDArray[np.float64]:
    """0 below ``a``, linear to 1 at ``b``, 1 to ``c``, linear to 0 at ``d``."""
    up = np.clip((x - a) / max(b - a, 1e-12), 0.0, 1.0)
    down = np.clip((d - x) / max(d - c, 1e-12), 0.0, 1.0)
    out: NDArray[np.float64] = np.minimum(up, down)
    return out


def water_factor(p: NDArray[np.float64], p_min: float, p_opt: float) -> NDArray[np.float64]:
    out: NDArray[np.float64] = np.clip((p - p_min) / max(p_opt - p_min, 1e-12), 0.0, 1.0)
    return out


class ProductionSystem(System):
    """Production and carrying capacity (see the module docstring)."""

    def __init__(self, params: ProductionParams | None = None, *, name: str = "production"):
        self.params = params or ProductionParams()
        self.name = name
        self.lagged = (POPULATION, CAPACITY_RESIDUAL)
        self.outputs = (CARRYING_CAPACITY, FOOD, FOOD_RATIO, SURPLUS, HARVEST, CAPACITY_RESIDUAL)
        self.step = 1.0

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        n = ctx.mesh.n_nodes
        if not self.params.calibrate:
            return {CAPACITY_RESIDUAL: np.zeros(n)}
        k, _, prov = self.capacity(ctx)
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        res = np.maximum(0.0, pop / param(self.params.reference_occupancy) - k)
        return {CAPACITY_RESIDUAL: Update(res, prov)}

    def _land_use(self, ctx: SystemContext) -> tuple[Sample, Sample]:
        year = self.params.land_use_year
        t = ctx.t0 if year is None else float(year)
        return ctx.sample(CROPLAND_FRACTION.name, t), ctx.sample(IRRIGATED_FRACTION.name, t)

    def capacity(self, ctx: SystemContext) -> tuple[NDArray[np.float64], Harvest, NodalProvenance]:
        """The carrying capacity (persons per node) and its drivers at ``ctx.t`` (no
        harvest noise: ``harvest_factor`` is 1)."""
        p = self.params
        n = ctx.mesh.n_nodes
        mass = ctx.mass
        temp = ctx.sample(TEMPERATURE.name)
        prec = ctx.sample(PRECIPITATION.name)
        crop, irr = self._land_use(ctx)
        land = ctx.sample(LAND_FRACTION.name) if ctx.has_layer(LAND_FRACTION.name) else None
        samples: dict[str, Sample] = {
            TEMPERATURE.name: temp,
            PRECIPITATION.name: prec,
            CROPLAND_FRACTION.name: crop,
            IRRIGATED_FRACTION.name: irr,
        }
        supply = np.ones(n)
        if ctx.has_layer(IRRIGATION_SUPPLY.name):
            s = ctx.sample(IRRIGATION_SUPPLY.name)
            samples[IRRIGATION_SUPPLY.name] = s
            supply = np.clip(s.values, 0.0, None)
        soil = np.ones(n)
        if ctx.has_layer(SOIL_FERTILITY.name):
            s = ctx.sample(SOIL_FERTILITY.name)
            samples[SOIL_FERTILITY.name] = s
            soil = np.clip(s.values, 0.0, None)
        tech = np.ones(n)
        m = membership(ctx, p.polities)
        if m is not None:
            tech = m.node_property("tech")
        f_t = trapezoid(temp.values, *p.temp)
        f_w = water_factor(prec.values, param(p.precip_min), param(p.precip_opt))
        c = np.clip(crop.values, 0.0, 1.0)
        iota = np.where(c > 0, np.clip(irr.values / np.maximum(c, 1e-300), 0.0, 1.0), 0.0)
        y = (
            param(p.yield_max)
            * tech
            * soil
            * f_t
            * ((1.0 - iota) * f_w + iota * param(p.irrigated_ratio) * supply)
        )
        need = param(p.need)
        k_farm = y * c * mass / need
        lf = np.clip(land.values, 0.0, 1.0) if land is not None else np.ones(n)
        if land is not None:
            samples[LAND_FRACTION.name] = land
        p0, p1 = p.pastoral_precip
        k_past = param(p.pastoral_density) * lf * mass * water_factor(prec.values, p0, p1)
        k = k_farm + k_past
        prov = NodalProvenance.uniform(n, _model_origin(self.name))
        for s in samples.values():
            prov = with_assumptions_of(prov, NodalProvenance.of_sample(s))
        harvest = Harvest(f_t, f_w, iota, np.ones(n), samples)
        return k, harvest, prov

    def _harvest_factor(self, ctx: SystemContext) -> NDArray[np.float64]:
        sd = param(self.params.harvest_sd)
        n = ctx.mesh.n_nodes
        if sd <= 0:
            return np.ones(n)
        cell = param(self.params.harvest_cell)
        ij = np.floor(ctx.mesh.nodes / cell).astype(np.int64)
        keys, inverse = np.unique(ij, axis=0, return_inverse=True)
        z = ctx.rng.standard_normal(len(keys))
        eps = np.exp(sd * z - 0.5 * sd * sd)
        out: NDArray[np.float64] = eps[np.asarray(inverse).reshape(-1)]
        return out

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        k_model, harvest, prov = self.capacity(ctx)
        residual = np.asarray(ctx.state[CAPACITY_RESIDUAL], dtype=np.float64)
        k = k_model + residual
        eps = self._harvest_factor(ctx)
        harvest = Harvest(
            harvest.temperature_factor,
            harvest.water_factor,
            harvest.irrigated_share,
            eps,
            harvest.samples,
        )
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        need = param(self.params.need)
        ell = param(self.params.labour_share)
        work = np.where(k > 0, np.minimum(1.0, pop / np.maximum(ell * k, 1e-300)), 0.0)
        food = need * eps * k * work
        demand = need * pop
        ratio = np.where(demand > 0, food / np.maximum(demand, 1e-300), 1e9)
        surplus = np.maximum(0.0, food - demand)
        ctx.record(
            "production",
            capacity=float(k.sum()),
            residual=float(residual.sum()),
            food=float(food.sum()),
            surplus=float(surplus.sum()),
            population=float(pop.sum()),
            harvest_factor=float((eps * k).sum() / max(k.sum(), 1e-300)),
        )
        return {
            CARRYING_CAPACITY: Update(k, prov),
            FOOD: Update(food, prov),
            FOOD_RATIO: Update(ratio, prov),
            SURPLUS: Update(surplus, prov),
            HARVEST: harvest,
        }  # the residual is unchanged (written once, at the start)


def _model_origin(name: str) -> Any:
    from eranshahr.core.provenance import Provenance, Source, SourceKind

    return Provenance.of(Source(SourceKind.MODEL, name))
