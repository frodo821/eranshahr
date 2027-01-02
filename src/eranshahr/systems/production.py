"""Food production by livelihood: land potential, labour with diminishing returns, the
allocation of labour, food per person and the subsistence population.

Per mesh node ``i`` (area ``m_i``, its lumped mass) and year, the people living there
are city dwellers, rural non-farm and farm labour. A city's people live **in its
extent** (its area feature, cut onto the nodes as area fractions ``w_ci / A_c``): node
``i`` has room for ``Ū_i = Σ_c U_c w_ci / A_c`` dwellers (``U_c`` the curated size, a
prior), and ``L_i = min(P_i, Ū_i)`` of its people live there; a share ``σ_t`` of them
farm the fields outside the walls (peri-urban farmers), the rest are townsfolk. The
other ``P - L`` people are rural, a share ``σ_nf`` of them non-farm (crafts, clergy,
transport); farm labour is ``H = σ_t L + (1 - σ_nf)(P - L)`` (whole households). A
city is as large as the people at its extent: its size is an outcome of what feeds
them, not a target that draws people from the countryside.
Farm labour is shared among the **livelihoods** ``k`` the land and water allow, each
with a production function in land and labour (Cobb-Douglas, diminishing returns)::

    Y_k = Λ_k (H_k / H°_k)^(1 - a_k)       (kg grain equivalent per year)

- ``Λ_k`` the **land potential**: the output of the livelihood's land worked at the
  reference labour intensity (climate, water and soil set it, as below);
- ``H°_k`` the **reference labour**: the persons that intensity takes, from the labour
  days a hectare needs ``ℓ_k`` and the days a person (dependants included) works a
  year ``D``: ``H°_k = area_k ℓ_k / (10⁴ D)``. ``q_k = Λ_k / H°_k`` is the output per
  person at the reference intensity (``Y = A Λ^a H^(1-a)`` with ``A = q^(1-a)``);
- ``a_k`` the land elasticity: more hands raise output by ``(1 - a_k)`` per cent per
  per cent, so output per person falls as people crowd the land.

The livelihoods (``LIVELIHOODS``; ``C`` HYDE's cropland fraction at the land-use year,
capped by the land fraction ``L``; ``ι`` its irrigated share, raised near rivers by the
``irrigation`` effect; ``x_s`` the share irrigated from small streams, ``g_w`` from
groundwater; ``f_T`` the
temperature trapezoid, ``f_W = clip((P - P_min)/(P_opt - P_min), 0, 1)``; ``tech`` and
``soil`` multiply every crop)::

    rain      winter cereals, rain-fed:  Λ = y_max f_T f_W            · (1 - ι - x_s - g_w) C m
    canal     winter cereals, river and canal irrigation:
                                         Λ = y_max ψ s f_T            · ι C m (1 - δ h)
    stream    valley floors, terraces and orchards watered from small streams and
              snowmelt:                  Λ = y_max ψ f_T              · x_s C m (1 - δ h)
    qanat     winter cereals, qanats and springs:
                                         Λ = y_max ψ f_T              · g_w C m (1 - δ h)
    summer    rice and summer crops (warm and watered: summer rain or rivers):
                                         Λ = y_S f_S(T) · [wet(P) (1 - ι - x_s - g_w) + r_S s ι] C m
    dates     date-palm groves of the hot irrigated lowlands:
                                         Λ = y_D h(T) δ (s ι + x_s + g_w) C m
    pastoral  herds on the land not under crops, all year: H° = the persons the
              year-round forage carries (below) less those displaced by transhumants,
              Λ = q_P H°
    transhumant  herds summering on snow-bound mountain pasture and wintering on
              lower pasture within reach (below), Λ = q_P H°
    fish      landed catch: Λ = fish_grain Σ yield area, H° = Λ / q_F

``wet(P) = clip((P - P_opt)/(P_wet - P_opt), 0, 1)`` (summer rain, the Caspian rice
lowlands), ``f_S`` and ``h`` linear ramps of the mean temperature (``summer_temp``,
``date_temp``), ``r_S`` the share of river-irrigated land with summer water, ``δ`` the
share of hot irrigated land under palms, ``s`` the irrigation supply (layer
``irrigation_supply``, 1 normally; a drought lowers it).

**Small streams and snowmelt.** The large rivers (the river feature, thinned to large
upland areas) irrigate through ``ι``; the valley floors and piedmonts are watered by
small streams. Runoff ``Q_i = c(T) max(0, P_i - P_r) m_i L_i`` (m³/yr; ``c`` rises from
``c_rain`` to ``c_snow`` as the mean temperature falls from ``T_rain`` to ``T_snow``:
snowmelt-fed mountain streams) is routed down the same receivers as groundwater; what
reaches a node on a large river joins the river (no double counting with ``ι``). At a
node with cropland, slope below ``s_max,s`` (terraces) and not on a salt flat, weirs and
channels divert ``min(η_s (1 - wet(P)) A_i, w (1 - ι) C_i m_i)`` (cereals are irrigated
where summers are dry; summer-rain land grows rice); ``x_s`` is the diverted share of the
cropland. A drought lowers the runoff at once.

**Groundwater (qanats, springs, oases).** Precipitation recharges aquifers,
``R_i = ρ max(0, P_i - P_r) m_i L_i`` (m³/yr). Groundwater flows down the terrain: each
node drains to its steepest-descent mesh neighbour (none at a pit or the domain edge),
and the water arriving at a node is its recharge plus what its upslope neighbours
passed on (``A_i = R_i + Σ_{j -> i} (A_j - E_j)``, computed by drainage levels: all the
nodes whose upslope nodes are done at once, :func:`drainage_levels`). At a node with
cropland, slope below ``s_max``, irrigation worth having (``ψ > f_W``) and not on a salt
flat, the extraction is
``E_i = min(η (1 - wet(P)) A_i, w (1 - ι - x_s) C_i m_i)``; ``g_w = E_i / (w C_i
m_i)``. No aquifer storage is modelled: a drought lowers it at once.

**Pastoralism.** Forage is the Miami-model net primary production ``NPP = min(3000 (1 -
e^{-0.000664 P}), 3000 / (1 + e^{1.315 - 0.119 T}))`` g m-2 yr-1 (Lieth 1975), less
closed forest (``g`` falls from 1 at ``P_forest`` to ``g_min`` at ``P_closed``; no
forest below ``T_tree``), times the usable share ``a(P)`` (0 at ``P_a0``, 1 at
``P_a1``: aridity) and nothing on salt flats (nodes within ``h_salt`` above the sink of
an arid closed basin, :func:`salt_flats`; no groundwater there either). ``φ_past`` is
the share of NPP the herds can use year in, year out and ``F_person`` the forage of the
herd one person lives from: the forage of a node carries ``S_i = forage φ_past /
F_person`` persons.

**Transhumance (yaylaq / qishlaq).** A share ``u(T)`` of the forage (1 below ``T_s0``,
0 above ``T_s1`` mean annual temperature) is snow-bound in winter and carries herds
only in summer (``S_alp = u S``); the rest carries resident herds (``S_low = (1 - u)
S``). Summer nodes form ranges by mesh adjacency; every node within the route cost
``R_t`` of a range (cheapest path on the routing graph) can winter its herds
(:func:`summer_ranges`). A range ``g`` keeps ``x_g = 2 min(S_g, ω W_g)`` transhumant
persons (half a year on each pasture; ``S_g`` its summer forage persons, ``W_g`` the
resident forage persons of its winter pastures, ``ω`` the share herds may take): a
mountain pasture adds people only if there is winter pasture for them, and the
transhumants displace ``x_g / 2`` residents of the winter pastures. The population of a
node is the **seasonal average**: a transhumant household counts half at its summer
nodes (by their forage) and half at its winter nodes (by the forage it takes)
(:func:`transhumance`). Mountain mixed economies (terraces and orchards with
transhumance) are the livelihoods of a node together, the allocation below sharing its
labour among them.

**Fishing.** Open water within ``r_fish`` of a landing (the nearest node at least half
land) yields fish landed there: ``y_fish`` on the shelf (depth up to ``d_shelf``),
``deep_ratio`` of that beyond, times the layer ``fish_productivity``; rivers yield
``y_river`` per m² of channel.

**Allocation of labour.** The equilibrium shares ``H`` so that the marginal products
``MP_k = (1 - a_k) Y_k / H_k = (1 - a_k) q_k (H°_k / H_k)^a_k`` are equal (the
output-maximising allocation, as households move to the better-paying livelihood): for a
common ``w``, ``H_k(w) = H°_k ((1 - a_k) q_k / w)^(1/a_k)``, and ``Σ_k H_k(w) = H`` is
solved by bisection on ``log w`` (:func:`allocate`). ``w`` is the marginal product of
labour, a wage. A scenario may fix the shares instead (``labour_shares``).

**Transitions between livelihoods** (P4.5). Labour does not jump to the equilibrium:
the shares ``s_k`` of the farm labour (state ``labour_shares``, ``(N, K)``) move each
year toward the livelihoods with higher marginal products (:func:`labour_transition`)::

    ds_k/dt = Σ_j ρ_jk (σ_k s_j - σ_j s_k) + ε (m_k - s_k)

with labour's factor shares ``σ_k = s_k MP_k / w̄ = (1 - a_k) Y_k / Σ_j (1 - a_j) Y_j``
(``w̄ = Σ s_k MP_k``), ``ρ_jk = 1 / T`` of the livelihood the flow goes to (its
``transition_years``: canals, qanats and palms take years, rain-fed fields one or two),
``ε`` the ``entry_rate`` and ``m_k = H°_k / Σ H°``. With one rate this is the replicator
equation ``ds_k/dt = r s_k (MP_k - w̄) / w̄``; the flows are antisymmetric, so ``Σ s_k =
1``, and without entry the stationary point is :func:`allocate`'s. A year's output uses
the shares at its start (at the first run, the equilibrium); a livelihood the land no
longer has releases its share at once. ``transition_years=None`` reallocates to the
equilibrium every year (before P4.5).

**Seed, fodder and losses.** ``Λ_k`` is the gross harvest potential. Of an average
gross harvest a share ``1/r_k`` is seed (``r_k`` the yield/seed ratio), ``f_k`` feeds
the plough oxen and ``l_k`` is lost in threshing and storage, leaving the net share
``nu_k = 1 - 1/r_k - f_k - l_k``; the allocation and ``K*`` use the net potential ``nu_k
Λ_k``. In a year with harvest factor ``ε`` (lognormal, mean 1, log-sd ``σ_h``, shared
by the nodes of a climate cell) the losses are ``l_k ε G_k`` but the seed and fodder are
those of an average year (``G_k`` the average gross output), so a bad year cuts the net
harder than the harvest.

**Food.** A share ``θ`` of the net harvest ``Y`` is taken as rent and tax (``R_i = θ
Y_i``); the producers keep the rest. The rent first feeds the
non-farm people where it is raised (``R_loc = min(R, need N)``, ``N`` the townsfolk
and rural non-farm); the townsfolk it cannot feed there are each city's demand, met
from the rest of the rent around it, reaching city ``c`` with the accessibility ``a_ic
= exp(-c_ic / λ_g)`` (``c_ic`` the cheapest route cost) split by the pull ``D_c a_ic``::

    o_ic = R'_i a_ic D_c a_ic / Σ_c' D_c' a_ic',   I_c = min(D_c, Σ_i o_ic)

and the exports ``X_i`` are the offers scaled to what was taken. What is left, ``G = R
- R_loc - X``, is the **state's grain** (the polities' tax base: soldiers, court,
elites): it first fills the node's **granary** up to ``κ need P`` (stock ``S``, losing
``δ_g S`` a year), and the rest is handed to the polity (``surplus``), which pays its
soldiers in grain and exports the remainder (:mod:`eranshahr.systems.polity`). When food falls below
``φ_r need P`` the granary is opened, up to that level (famine relief). Food is ``F =
(1 - θ) Y + R_loc + I + drawn``, the food ratio ``φ = F / (need P)``. No kg is made or
lost: ``ε G = seed + fodder + losses + F + to the state + ΔS + spoiled + X - I`` (``X =
I`` in total), and the polity splits what it gets into its soldiers' grain and exports.
A broken or dearer route cuts a city's imports and starves it.

**Food capacity** (``food_capacity``, every year; the pressure ``P / K_f`` of local
exchange and migration): the population whose food per person would be the need in an
average year with the current labour shares, by three Newton steps in ``log P`` from the
population (:func:`food_capacity`).

**Subsistence population** (the carrying capacity, a diagnostic at ``t0`` and every
``capacity_interval`` years): the population ``K*`` at which food per person is exactly
``need`` in an average year (``ε = 1``), with this year's town room and imports and the
labour at the equilibrium allocation (or the fixed labour shares, if given):
``(1 - θ) Y(H) + min(θ Y(H), need (P - H)) + I = need P`` with ``P`` the people of
labour ``H``. Townsfolk at a node count only up to its room, so land
potential where extra people would not farm is not counted; a node with no land feeds
only what it imports (``K* = I / need``). Bisection in the wage (equal marginal
products) or in ``H`` (fixed shares).

**The land potential** is recomputed only when its inputs have changed: the
precipitation or temperature by more than ``land_change``
(:meth:`ProductionSystem.land_drift`), any other input at all; otherwise the last
computation is used with this year's samples.

Outputs (state): ``carrying_capacity`` (``K*``, when computed), ``food_capacity``,
``labour_shares`` (with the provenance of the year that set them, which the next
year's food inherits), ``food``,
``food_ratio``, ``surplus``
(nodal, with the assumption sources of the layers behind them), ``livelihoods`` (a
:class:`Livelihoods`) and ``harvest`` (a :class:`Harvest`, for explaining famines);
``granary`` (the stock, kg); tables ``production`` (totals: output and labour by
livelihood, farm share, the food balance, capacity) and ``provisioning`` (per city).
Defaults and sources: :class:`ProductionParams` and ``docs/p4-engine.md`` §3.1.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from eranshahr.core.uncertain import Param
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext, Update, param
from eranshahr.layers.base import Sample
from eranshahr.layers.names import (
    CROPLAND_FRACTION,
    ELEVATION,
    IRRIGATED_FRACTION,
    IRRIGATION_SUPPLY,
    LAND_FRACTION,
    PRECIPITATION,
    SOIL_FERTILITY,
    TEMPERATURE,
    WATER_DEPTH,
)
from eranshahr.state.variables import NodalProvenance, with_assumptions_of
from eranshahr.systems.common import (
    CARRYING_CAPACITY,
    FAMINE_THRESHOLD,
    FOOD,
    FOOD_CAPACITY,
    FOOD_RATIO,
    GRANARY,
    HARVEST,
    KNOWN_CROPS,
    LABOUR_SHARES,
    LIVELIHOODS,
    POLITIES,
    POLITY_STATE,
    POPULATION,
    SURPLUS,
    Pin,
    cached,
    membership,
)
from eranshahr.systems.livelihoods import (
    REGIONAL_LIVELIHOODS,
    LandContext,
    Livelihood,
    miami_npp,
    ramp,
    resolve_table,
    trapezoid,
    water_factor,
)

__all__ = [
    "FISH_PRODUCTIVITY",
    "LIVELIHOODS",
    "SUMMER_SHARES",
    "DrainageLevels",
    "Harvest",
    "Livelihoods",
    "ProductionParams",
    "ProductionSystem",
    "allocate",
    "closed_basins",
    "downslope",
    "drainage_levels",
    "factor_shares",
    "food_capacity",
    "groundwater_extraction",
    "labour_transition",
    "labour_weights",
    "low_cap",
    "miami_npp",
    "output",
    "people_of_labour",
    "ramp",
    "salt_flats",
    "seasonal_subsistence",
    "subsistence_population",
    "summer_ranges",
    "transhumance",
    "trapezoid",
    "water_factor",
]

FISH_PRODUCTIVITY = "fish_productivity"
"""Optional layer: fish yield of open water relative to the default (1)."""

NAMES: Final = tuple(lv.name for lv in REGIONAL_LIVELIHOODS)
"""The regional livelihoods (:data:`~eranshahr.systems.livelihoods.REGIONAL_LIVELIHOODS`,
the default table), in the order of the module docstring."""


@dataclass(frozen=True)
class ProductionParams:
    """Parameters of :class:`ProductionSystem` (see the module docstring; sources and
    ranges in ``docs/p4-engine.md`` §3.1)."""

    # crops
    yield_max: Param = 0.02
    """``y_max`` (kg m-2 yr-1 of cropland): gross dry-farming yield in optimal conditions
    (400 kg/ha sown, half the land fallow each year; seed, fodder and losses are
    deducted after, see ``seed_ratio``). Calibrated within the range 400-600 kg/ha."""
    irrigated_ratio: Param = 2.0
    """``ψ``: irrigated over the best dry-farming yield (no fallow failure, higher seed
    returns)."""
    summer_yield: Param = 0.04
    """``y_S`` (kg m-2 yr-1 of cropland, gross, grain-eq): rice and summer crops."""
    summer_temp: tuple[float, float] = (10.0, 16.0)
    """``f_S``: 0 below the first, 1 above the second mean temperature (°C)."""
    summer_irrigated: Param = 0.2
    """``r_S``: share of river-irrigated land with summer water."""
    date_yield: Param = 0.25
    """``y_D`` (kg grain-eq m-2 yr-1): dates (5 t/ha fresh, 0.8 grain-eq per kg,
    allowing for young palms)."""
    date_temp: tuple[float, float] = (21.0, 24.0)
    """``h``: the date climate (mean temperature, °C)."""
    date_share: Param = 0.1
    """``δ``: share of hot irrigated land under palms."""
    need: Param = 250.0
    """Grain equivalent a person needs per year (kg)."""
    # the livelihoods
    livelihoods: tuple[Livelihood | str, ...] = REGIONAL_LIVELIHOODS
    """The livelihood table (:mod:`eranshahr.systems.livelihoods`; a plugin name stands
    for its livelihood): the potentials, elasticities, deductions, transition years and
    labour days, in the column order of ``labour_shares``. Default: the nine regional
    livelihoods of P4."""
    # overrides of the table's columns (``None``: the table's values)
    seed_ratio: tuple[float, ...] | None = None
    """``r_k``: yield over seed (``inf``: nothing sown), table order. Default (regional):
    dry farming 1:4-1:6, irrigated Mesopotamian barley 1:10-1:20, rice 1:20
    (``docs/p4-engine.md`` §3.1)."""
    fodder_share: tuple[float, ...] | None = None
    """``f_k``: share of an average gross harvest fed to the plough oxen (and the
    water-lifting animals), table order."""
    post_harvest_loss: tuple[float, ...] | None = None
    """``l_k``: share of the harvest lost in threshing, drying and storage (pests,
    damp), table order."""
    precip_min: Param = 150.0
    precip_opt: Param = 550.0
    precip_wet: Param = 1000.0
    """``P_wet``: precipitation (mm/yr) with ample summer rain."""
    temp: tuple[float, float, float, float] = (0.0, 8.0, 26.0, 33.0)
    """``(T0, T1, T2, T3)`` of the temperature trapezoid of winter cereals (°C)."""
    # labour
    work_days: Param = 100.0
    """``D``: days a person (dependants included) works the land a year (~0.4 workers
    per person, 250 days)."""
    labour_days: tuple[Param, ...] | None = None
    """``ℓ_k`` (days per hectare a year) of the crops (the livelihoods of the table with
    ``labour_days``, in table order; regional: rain, canal, stream, qanat, summer,
    dates)."""
    elasticity: tuple[Param, ...] | None = None
    """``a_k``, the land elasticity of each livelihood (table order): tree crops (dates)
    and herds yield what the trees and the forage give, whatever the hands."""
    pastoral_output: Param = 400.0
    """``q_P`` (kg grain-eq per person a year) of a household with the reference herd."""
    fish_output: Param = 500.0
    """``q_F`` (kg grain-eq per person a year) of a fishing household."""
    rural_nonfarm: Param = 0.1
    """``σ_nf``: share of the rural population not working the land or herds."""
    labour_shares: tuple[float, ...] | None = None
    """Fixed shares of farm labour per livelihood (table order, renormalised over
    the livelihoods a node has); ``None``: the shares move toward equal marginal
    products (``transition_years``)."""
    transition_years: tuple[Param, ...] | None = None
    """``T_k`` (years, table order; ``None``: the table's): how long it takes to take up
    livelihood ``k`` (break and sow dry fields; dig the distributaries and level the
    fields; build weirs and terraces; dig a qanat; level paddies; wait for palms to bear;
    breed the herds; get boats and nets); labour moves toward ``k`` at the rate ``1 /
    T_k``."""
    reallocate_each_year: bool = False
    """Reallocate labour to equal marginal products every year (before P4.5) instead of
    the transitions."""
    entry_rate: Param = 0.001
    """``ε`` (per year): labour trying livelihoods in proportion to their reference labour,
    so that a livelihood with no labour (newly irrigated or uncovered land) can start."""
    capacity_interval: float | None = 50.0
    """Years between computations of the subsistence population ``K*`` (a diagnostic,
    written to ``carrying_capacity``; at ``t0`` and every ``capacity_interval`` years
    after); ``None``: only at ``t0``; 0: every year."""
    land_change: float | None = 0.02
    """Recompute the land potential when the precipitation or temperature has changed by
    more than this share of the narrowest ramp they enter (``max |ΔP| / 150 mm``,
    ``|ΔT| / 3 °C`` over the nodes), or any other input at all, since it was last
    computed; ``None``: every year."""
    # groundwater
    recharge_coefficient: Param = 0.1
    """``ρ``: share of precipitation above ``P_r`` recharging aquifers."""
    recharge_threshold: Param = 100.0
    """``P_r`` (mm/yr)."""
    extraction_efficiency: Param = 0.3
    """``η``: share of the passing groundwater qanats and wells capture."""
    water_duty: Param = 0.8
    """``w`` (m/yr): irrigation water per m² of irrigated cropland (8,000 m³/ha)."""
    qanat_max_slope: Param = 0.05
    """``s_max`` (m/m): steepest node slope where qanats are dug."""
    # small streams and snowmelt (surface water not in the large rivers)
    runoff_coefficient: tuple[float, float] = (0.03, 0.3)
    """``(c_rain, c_snow)``: share of precipitation above ``P_r`` running off in
    streams that flow long enough to irrigate, in a rain climate (most rain runoff in
    dry lands comes in flash floods down ephemeral wadis) and where snowmelt feeds
    perennial streams."""
    snow_temp: tuple[float, float] = (4.0, 12.0)
    """``(T_snow, T_rain)`` (°C mean annual): snowmelt-dominated below the first, rain
    above the second (the runoff coefficient is interpolated)."""
    stream_efficiency: Param = 0.3
    """``η_s``: share of the passing stream water weirs and channels divert."""
    stream_max_slope: Param = 0.15
    """``s_max,s`` (m/m): steepest node slope irrigated from streams (terraces)."""
    # transhumance (yaylaq / qishlaq)
    winter_temp: tuple[float, float] = (5.0, 10.0)
    """``(T_s0, T_s1)`` (°C mean annual): the share of the forage usable only in summer
    (snow-bound in winter) falls from 1 at the first to 0 at the second."""
    transhumance_range: Param = 200_000.0
    """``R_t`` (route cost, metre-equivalents): farthest winter pasture from a summer
    pasture."""
    winter_share: Param = 0.5
    """``ω``: share of a winter pasture's forage the transhumant herds may use."""
    # pastoralism
    pastoral_offtake: Param = 0.011
    """``φ_past``: share of NPP the herds use year in, year out."""
    forage_per_person: Param = 10_000.0
    """``F_person`` (kg DM/yr): forage of the herd a person lives from (~4 TLU)."""
    forest_precip: tuple[float, float] = (600.0, 1000.0)
    """``(P_forest, P_closed)`` (mm/yr)."""
    forest_grazing: Param = 0.3
    """``g_min``: grazing under closed forest relative to open land."""
    forest_temp: tuple[float, float] = (4.0, 8.0)
    """``(T_tree, T_forest)`` (°C): no closed forest below ``T_tree``."""
    pastoral_precip: tuple[float, float] = (50.0, 200.0)
    """``(P_a0, P_a1)`` (mm/yr): the usable share of the forage rises from 0 to 1."""
    # salt flats (playas and kavirs)
    salt_relief: Param = 50.0
    """``h_salt`` (m)."""
    salt_precip: Param = 200.0
    """``P_salt`` (mm/yr): a closed basin is arid if its sink gets less."""
    salt_basin: Param = 2.0e9
    """``A_salt`` (m²): smallest basin with a salt flat (smaller pits are mesh noise)."""
    # fishing
    fish_yield: Param = 0.001
    """``y_fish`` (kg/m²/yr = 1 t/km²/yr) on the shelf."""
    shelf_depth: Param = 50.0
    """``d_shelf`` (m)."""
    deep_ratio: Param = 0.2
    river_fish_yield: Param = 0.005
    """``y_river`` (kg/m²/yr of channel)."""
    fish_range: Param = 15_000.0
    """``r_fish`` (m)."""
    fish_grain: Param = 0.3
    """Grain equivalent of 1 kg of fresh fish (kg)."""
    rivers: str = "rivers"
    # urban provisioning
    cities: str = "cities"
    """The city feature layer (no urban population nor provisioning if absent)."""
    town_farmers: Param = 0.2
    """``σ_pu``: share of a city's people who farm the land outside the walls
    (peri-urban farmers living in the city)."""
    rent_share: Param = 0.25
    """``θ``: share of the net harvest taken from the producers as rent and tax
    (landlords, temples, the state; the Sasanian land tax after Khosrow I's reform was
    1/6-1/3 of the crop by land quality, plus dues). It feeds the non-farm people
    (rural non-farm, townsfolk); what is left is the state's grain: the granaries,
    then the polity (soldiers), then exported."""
    granary_size: Param = 0.25
    """``κ``: granary capacity in years of the node's need."""
    granary_spoilage: Param = 0.1
    """``δ_g``: share of the granary stock lost each year (pests, damp)."""
    relief_threshold: Param = FAMINE_THRESHOLD
    """``φ_r``: granaries are opened when food per person falls below this share of the
    need (famine relief), and only up to it."""
    supply_scale: Param = 150_000.0
    """``λ_g`` (route cost, metre-equivalents)."""
    # the year's harvest
    harvest_sd: Param = 0.15
    """``σ_h``: log-sd of the yearly harvest factor."""
    harvest_cell: Param = 200_000.0
    """Side of the climate cells sharing one harvest factor (m)."""
    land_use_year: float | None = None
    """Year at which cropland and irrigated fractions are read (``None``: the run start)."""
    polities: str = POLITIES
    """Feature layer giving ``tech`` (ignored if absent)."""
    # the global run (G4)
    world: Any = None
    """The global land parameters (:class:`~eranshahr.systems.livelihoods_world.WorldLandParams`)
    the global livelihoods read; ``None``: the regional rules (and the defaults of that
    class where a global livelihood is in the table)."""
    transition_groups: bool = False
    """Off by default (then nothing changes): the labour transition's stiff nodes take the
    largest substep count of their own group (``world.data["transition_groups"]``, ``(N,)``
    integer ids) instead of all such nodes one count: the batched representative settlements
    of the entry (:func:`~eranshahr.systems.entry.judge_batch`), each a group, get what
    each would get on its own mesh."""
    active_nodes: bool = False
    """P7 (``docs/p7-land.md`` §5.2; off by default, then nothing changes): advance the
    labour shares and compute the food capacity only at the **active nodes** (people
    there or at a mesh neighbour); the other nodes keep their last shares and food
    capacity. Every node is computed in the first run and whenever the land potential is
    recomputed. An approximation (not bit-identical at the active nodes either: the
    transition's stiff nodes share one substep count); refused with cities."""
    crop_knowledge: bool = False
    """P7-4 (``docs/p7-agri.md``; off by default, then nothing changes): the global
    livelihoods read the crop knowledge (state ``known_crops``, written by
    :class:`~eranshahr.systems.agriculture.CropKnowledge`) in place of the layers
    ``crop_availability[<key>]`` of its keys; the knowledge is an input of the land
    potential (a change recomputes it)."""
    ice_layer: str | None = None
    """P7-3 (``docs/p7-forage.md`` §2; the owner's decision of 2026-12-18: 「氷に覆われた
    ノードについては狩猟採集以外のリソースを減らして対応する」; off by default, then nothing
    changes): the name of an ice-share layer (``ice_fraction``, 0-1). The land potential
    and reference labour of every livelihood not in :attr:`ice_exempt` are multiplied by
    ``1 - ice`` (crops and herds lose the ice-covered share of the land); the exempt ones
    keep theirs, set by the climate alone (the ``hunter`` density falls to 0 on the cold
    ice-sheet interiors through its NPP and temperature ramps). Nobody is moved off the
    ice. The land potential is recomputed when the ice share at some node has changed by
    more than ``land_change`` since the last computation (it is linear in ``1 - ice``)."""
    ice_exempt: tuple[str, ...] = ("hunter", "fish")
    """The livelihoods :attr:`ice_layer` leaves alone: hunting and gathering and the
    fishing of the coastal belt (foraging; the belt is water, not the ice-covered land;
    frozen seas are already cut by ``fish_ice_temp``)."""
    cropland: Any = None
    """P7 (``docs/p7-crop.md``; off by default, then nothing changes): a
    :class:`~eranshahr.systems.cropland.CroplandParams`. The cropland is not read from
    the ``cropland_fraction`` layer but follows the farm labour: the area the crop labour
    works at the reference intensity, bounded by the arable land (land, ice-free, gentle
    slopes), with a seed field where a crop is known (written as the state ``cropland``).
    The crop livelihoods then skip the :attr:`ice_layer` rule (their cropland is already
    off the ice)."""
    intensity_cap: Param | None = None
    """Diagnostic only (``docs/p7-cap.md``; off by default, then nothing changes): the crop
    livelihoods (those with ``labour_days``) gain nothing from labour beyond ``H / H° =``
    this value on their land (no intensification past it: the output stays ``Λ x^(1 -
    a)``, the marginal product is 0 there, so the labour transition moves the extra
    labour to other livelihoods, and ``K_f`` and ``K*`` count the idle people the food
    feeds). Not a mechanism of the model: a counterfactual of the carrying-capacity
    study. The first year's equal-marginal-product allocation ignores it."""
    labour_cap: Mapping[str, float] | None = None
    """The low-input cap of ``docs/p7-returns-design.md`` §3.2 (``docs/p7-scale.md`` step 3;
    ``None``, the default: off, nothing changes): livelihood name → the dimensionless ratio
    ``b/q`` (``> 0``). A named livelihood produces ``Y = min{Λ r^(1-a), b H}`` with ``b = (b/q)
    Λ/H°`` at each node (``r = H/H°``): what one person-year of labour can handle. The output,
    the labour weights ``W = H MP`` of the factor shares and the labour transition (right
    derivative at the kink), the mean wage ``Σ W / N_f``, the first year's allocation (labour
    at a common price, :func:`allocate`) and both capacities (``K_f`` and ``K*`` as the upper
    end of the feasible interval by bisection, :func:`food_capacity`,
    :func:`subsistence_population`) all read the same function. An empty mapping caps nothing
    but uses those capacity and allocation methods (the numerical control). Not with
    :attr:`intensity_cap` or the two-season economy."""
    seasons: Mapping[str, str] | None = None
    """Seasonal labour (``docs/p7-cap.md`` §2k; ``None``, the default: one labour budget a
    year): livelihood name → ``"winter"`` or ``"summer"`` (the rest year-round). At a node
    with both a winter and a summer livelihood, each season has the whole farm labour:
    the winter economy is the winter livelihoods and half of each year-round one (half
    its potential, the same reference labour), the summer economy likewise; each has its
    own labour shares (the summer ones in the state :data:`SUMMER_SHARES`), transition,
    output, ``K_f`` and ``K*``. Elsewhere nothing changes."""
    season_days: str = "full"
    """The days of the two seasons (``docs/p7-ret.md`` §2): ``"full"`` (the default, as
    ``docs/p7-cap.md`` §2k): each season's labour is the farm persons' whole year, ``D`` days
    each (the reference labour is ``ℓ P / D`` in every season), so a node's realised days can
    reach ``2 D N_f``; ``"annual"``: one budget of ``D N_f`` days a year shared by the winter,
    summer and year-round rows, each crop's days against its actual cultivation days
    ``ℓ P`` (no two-season economy; no season lengths are assumed). The person-day
    budget (``IntensityParams.budget``) is always ``"annual"``."""
    state_grain: str = "export"
    """Where the state's grain left after the granaries goes (``docs/global.md`` §4.4,
    §7 の 12): ``"export"`` (regional: handed to the polity, the rest leaves the study
    area) or ``"elite"`` (global: the ruling households eat it; the share that reaches a
    city by the provisioning accessibility is eaten in the city, the rest where it was
    raised)."""


SUMMER_SHARES: Final = "labour_shares_summer"
"""State: the summer economy's labour shares ``(N, K)`` at the nodes with two seasons
(:attr:`ProductionParams.seasons`; 0 elsewhere)."""


def seasonal_subsistence(
    winter: NDArray[np.float64],
    summer: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: Any,
    need: float,
    imports: Any = 0.0,
    *,
    rent_share: Any = 0.0,
    nonfarm: float = 0.0,
    town: Any = 0.0,
    town_farmers: float = 1.0,
    iterations: int = 60,
    low_ratio: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``K*`` with two seasons (:attr:`ProductionParams.seasons`): the farm labour ``H``
    works both the ``winter`` and the ``summer`` potentials (``(K, N)`` each), each by
    equal marginal products; the root of the food gap of :func:`subsistence_population`
    by bisection on ``log H`` (the food is concave in ``H``). ``low_ratio`` (``(K,)``,
    :attr:`ProductionSystem.labour_cap`): each season's low-input cap from its own potential
    (:func:`low_cap`), the upper end of the feasible set."""
    n = winter.shape[1]
    imp = np.broadcast_to(np.asarray(imports, dtype=np.float64), (n,))
    u = np.broadcast_to(np.asarray(town, dtype=np.float64), (n,))
    a_k = np.asarray(alpha, dtype=np.float64)
    lows: tuple[NDArray[np.float64] | None, NDArray[np.float64] | None] = (None, None)
    if low_ratio is not None:
        lows = (low_cap(winter, reference, low_ratio), low_cap(summer, reference, low_ratio))

    def gap(t: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        h = np.exp(t)
        y = np.zeros(n)
        for lam, low in zip((winter, summer), lows, strict=True):
            lab, _ = allocate(lam, reference, a_k, h, low=low)
            y = y + output(lam, reference, a_k, lab, low=low).sum(axis=0)
        pop = people_of_labour(h, nonfarm, u, town_farmers)
        fed = (1.0 - rent_share) * y + np.minimum(rent_share * y, need * (pop - h)) + imp
        return fed - need * pop, pop

    if low_ratio is not None:  # the upper end of the feasible set (docs/p7-scale-review.md §1)

        def surplus(pop: NDArray[np.float64]) -> NDArray[np.float64]:
            h = farm_labour(pop, nonfarm, u, town_farmers)
            y = np.zeros(n)
            for lam, low in zip((winter, summer), lows, strict=True):
                lab, _ = allocate(lam, reference, a_k, h, low=low)
                y = y + output(lam, reference, a_k, lab, low=low).sum(axis=0)
            fed = (1.0 - rent_share) * y + np.minimum(rent_share * y, need * (pop - h)) + imp
            out: NDArray[np.float64] = fed - need * pop * (1.0 - CAPACITY_TOL)
            return out

        return _sup_feasible(surplus, np.array(u, dtype=np.float64), SUBSISTENCE_LOG_P)
    lo, hi = np.full(n, -30.0), np.full(n, 40.0)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        g, _ = gap(mid)
        ok = g >= 0
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    _, pop = gap(lo)
    return pop


LAND_PRECIP_SCALE: Final = 150.0
"""mm/yr: the precipitation scale of :meth:`ProductionSystem.land_drift`."""
LAND_TEMP_SCALE: Final = 3.0
"""°C: the temperature scale of :meth:`ProductionSystem.land_drift`."""


@dataclass(frozen=True, eq=False)
class Harvest:
    """The drivers of one year's harvest at every node: factor arrays (``(N,)``) and
    the layer samples (with provenance) they come from, by layer name."""

    temperature_factor: NDArray[np.float64]
    water_factor: NDArray[np.float64]
    irrigated_share: NDArray[np.float64]
    harvest_factor: NDArray[np.float64]
    samples: Mapping[str, Sample] = field(default_factory=dict)
    groundwater_share: NDArray[np.float64] | None = None
    stream_share: NDArray[np.float64] | None = None


@dataclass(frozen=True, eq=False)
class Livelihoods:
    """Livelihoods at every node (``(K, N)`` arrays, ``K = len(names)``): net land
    potential ``potential`` (``nu Λ``, kg/yr: net of seed, fodder and losses), reference
    labour ``reference`` (``H°``, persons), ``alpha`` (``(K,)``), ``labour`` (``H_k``,
    persons) and average-year net ``output`` (``Y_k``, kg/yr); per node the
    labour-weighted marginal product ``wage`` (kg per person a year; the common one at
    equal marginal products), ``urban`` and rural ``nonfarm`` persons, the subsistence
    population ``capacity`` (``K*``, as last computed: see ``capacity_interval``),
    ``exports`` and ``imports`` (kg/yr); ``city_imports`` (kg/yr) per city and the
    ``food_capacity`` (``K_f``, persons) per node."""

    names: tuple[str, ...]
    potential: NDArray[np.float64]
    reference: NDArray[np.float64]
    alpha: NDArray[np.float64]
    labour: NDArray[np.float64]
    output: NDArray[np.float64]
    wage: NDArray[np.float64]
    urban: NDArray[np.float64]
    nonfarm: NDArray[np.float64]
    capacity: NDArray[np.float64]
    exports: NDArray[np.float64]
    imports: NDArray[np.float64]
    city_imports: Mapping[Any, float] = field(default_factory=dict)
    food_capacity: NDArray[np.float64] | None = None

    def index(self, name: str) -> int:
        return self.names.index(name)

    def __getitem__(self, name: str) -> NDArray[np.float64]:
        """Average-year output (kg/yr) of the livelihood ``name``."""
        out: NDArray[np.float64] = self.output[self.index(name)]
        return out

    @property
    def farm(self) -> NDArray[np.float64]:
        """Farm (and herding, fishing) labour per node, persons."""
        out: NDArray[np.float64] = self.labour.sum(axis=0)
        return out

    def capacity_by(self) -> dict[str, NDArray[np.float64]]:
        """``K*`` split by livelihood in proportion to this year's output (persons):
        what each livelihood feeds of the subsistence population."""
        tot = self.output.sum(axis=0)
        share = np.where(tot > 0, self.output / np.where(tot > 0, tot, 1.0), 0.0)
        return {n: self.capacity * share[k] for k, n in enumerate(self.names)}


def _cap_kn(cap: Any, shape: tuple[int, ...]) -> NDArray[np.float64]:
    """The diagnostic intensity cap as a ``(K, N)`` array (from ``(K,)`` or ``(K, N)``)."""
    c = np.asarray(cap, dtype=np.float64)
    if c.ndim == 1 and len(shape) == 2:
        c = c[:, None]
    out: NDArray[np.float64] = np.broadcast_to(c, shape)
    return out


def low_cap(
    potential: NDArray[np.float64], reference: NDArray[np.float64], ratio: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``b = (b/q) Λ/H°`` (``(K, N)``) of :attr:`ProductionParams.labour_cap` from the ratios
    ``(K,)``; ``inf`` where a row has no cap, no land or no reference labour."""
    lam = np.asarray(potential, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    r = np.asarray(ratio, dtype=np.float64)[:, None]
    ok = (lam > 0) & (ref > 0) & np.isfinite(r)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(ok, r * lam / np.where(ok, ref, 1.0), np.inf)
    out: NDArray[np.float64] = b
    return out


def output(
    potential: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: NDArray[np.float64],
    labour: NDArray[np.float64],
    cap: NDArray[np.float64] | None = None,
    low: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``Y = Λ (H / H°)^(1 - a)`` elementwise (``alpha`` broadcast along the first axis
    of ``(K, N)`` arrays); 0 without land or labour. ``cap`` (``(K,)``, diagnostic
    :attr:`ProductionParams.intensity_cap`): ``H / H°`` counts at most this much. ``low``
    (``(K, N)``, :func:`low_cap`): ``Y = min{Λ r^(1-a), b H}`` where finite."""
    lam = np.asarray(potential, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    h = np.asarray(labour, dtype=np.float64)
    a = np.asarray(alpha, dtype=np.float64)
    if a.ndim == 1 and lam.ndim == 2:
        a = a[:, None]
    ok = (lam > 0) & (ref > 0) & (h > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ok, h / np.where(ok, ref, 1.0), 1.0)
        if cap is not None:
            ratio = np.minimum(ratio, _cap_kn(cap, lam.shape))
        y = lam * np.power(ratio, 1.0 - a)
        if low is not None:
            b = np.asarray(low, dtype=np.float64)
            y = np.where(np.isfinite(b), np.minimum(y, b * h), y)
    out: NDArray[np.float64] = np.where(ok, y, 0.0)
    return out


@dataclass(frozen=True, eq=False)
class _Pairs:
    """The (livelihood, node) pairs with land and reference labour, flattened."""

    k: NDArray[np.intp]
    node: NDArray[np.intp]
    n: int
    log_ref: NDArray[np.float64]
    log_lam: NDArray[np.float64]
    log_c: NDArray[np.float64]
    alpha: NDArray[np.float64]

    @classmethod
    def of(cls, potential: Any, reference: Any, alpha: Any) -> _Pairs:
        lam = np.asarray(potential, dtype=np.float64)
        ref = np.asarray(reference, dtype=np.float64)
        k, node = np.nonzero((lam > 0) & (ref > 0))
        a = np.asarray(alpha, dtype=np.float64)[k]
        lam_p, ref_p = lam[k, node], ref[k, node]
        return cls(
            k.astype(np.intp),
            node.astype(np.intp),
            lam.shape[1],
            np.log(ref_p),
            np.log(lam_p),
            np.log((1.0 - a) * lam_p / ref_p),
            a,
        )

    def at(self, log_w: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Labour ``H_k(w) = H°_k (c_k / w)^(1/a_k)`` and output per pair at the node
        wages ``exp(log_w)``."""
        lr = np.minimum((self.log_c - log_w[self.node]) / self.alpha, 700.0)
        h = np.exp(np.minimum(self.log_ref + lr, 700.0))
        y = np.exp(np.minimum(self.log_lam + (1.0 - self.alpha) * lr, 700.0))
        return h, y

    def per_node(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        out: NDArray[np.float64] = np.bincount(self.node, weights=values, minlength=self.n)
        return out

    def unflatten(self, values: NDArray[np.float64], shape: tuple[int, int]) -> NDArray[np.float64]:
        out = np.zeros(shape)
        out[self.k, self.node] = values
        return out


def allocate(
    potential: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: Any,
    labour: NDArray[np.float64],
    shares: Any = None,
    iterations: int = 50,
    low: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Share ``labour`` (``(N,)``) among the livelihoods (``(K, N)`` potentials and
    reference labour, ``(K,)`` elasticities) so that their marginal products are equal
    (module docstring); returns the labour ``(K, N)`` and the common marginal product
    ``w`` (``(N,)``; 0 where there is no labour or no livelihood). With ``shares``
    (``(K,)``) the labour is split in those proportions over the livelihoods a node has
    and ``w`` is the labour-weighted marginal product. ``low`` (``(K, N)``, :func:`low_cap`):
    the capped rows (:func:`_allocate_low`)."""
    if low is not None:
        return _allocate_low(potential, reference, alpha, labour, shares, low)
    lam = np.asarray(potential, dtype=np.float64)
    shape = lam.shape
    a_k = np.asarray(alpha, dtype=np.float64)
    h_tot = np.asarray(labour, dtype=np.float64)
    pairs = _Pairs.of(potential, reference, alpha)
    has = pairs.per_node(np.ones(len(pairs.k))) > 0
    run = (h_tot > 0) & has
    if not run.any():
        return np.zeros(shape), np.zeros(shape[1])
    if shares is not None:
        s = np.asarray(shares, dtype=np.float64)[pairs.k]
        tot = pairs.per_node(s)
        h_p = np.where(tot[pairs.node] > 0, s / np.maximum(tot[pairs.node], 1e-300), 0.0)
        h_p = h_p * h_tot[pairs.node]
        out = pairs.unflatten(h_p, shape)
        y = output(potential, reference, a_k, out)
        mp = np.where(out > 0, (1.0 - a_k[:, None]) * y / np.where(out > 0, out, 1.0), 0.0)
        w = np.where(h_tot > 0, (mp * out).sum(axis=0) / np.where(h_tot > 0, h_tot, 1.0), 0.0)
        return out, w
    log_h = np.log(np.where(run, h_tot, 1.0))[pairs.node]
    kk = float(shape[0])
    hi = np.full(pairs.n, -np.inf)
    lo = np.full(pairs.n, np.inf)
    np.maximum.at(hi, pairs.node, pairs.log_c + pairs.alpha * (pairs.log_ref - log_h + np.log(kk)))
    np.minimum.at(lo, pairs.node, pairs.log_c + pairs.alpha * (pairs.log_ref - log_h))
    hi = np.where(run, hi, 0.0)
    lo = np.where(run, lo, 0.0)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        h, _ = pairs.at(mid)
        more = pairs.per_node(h) > h_tot  # too much labour demanded: the wage must rise
        lo = np.where(more, mid, lo)
        hi = np.where(more, hi, mid)
    mid = 0.5 * (lo + hi)
    h, _ = pairs.at(mid)
    tot = pairs.per_node(h)
    scale = np.where(run & (tot > 0), h_tot / np.where(tot > 0, tot, 1.0), 0.0)
    return pairs.unflatten(h * scale[pairs.node], shape), np.where(run, np.exp(mid), 0.0)


def _demand_low(
    pairs: _Pairs, b: NDArray[np.float64], log_w: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The labour each pair takes at the node prices ``exp(log_w)`` with the cap ``b`` per pair
    (``docs/p7-returns-design.md`` §3.4: 0 above ``b``, ``H*`` on ``[(1-a) b, b]``, the model's
    ``H° ((1-a) q / w)^(1/a)`` below ``(1-a) b``)."""
    lw = log_w[pairs.node]
    h_in, _ = pairs.at(log_w)
    capped = np.isfinite(b)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_b = np.log(np.where(capped, b, 1.0))
        # H* = H° (q / b)^(1/a), q = Λ / H°
        h_star = np.exp(
            np.minimum(pairs.log_ref + (pairs.log_lam - pairs.log_ref - log_b) / pairs.alpha, 700.0)
        )
    on_kink = capped & (lw >= np.log1p(-pairs.alpha) + log_b) & (lw <= log_b)
    above = capped & (lw > log_b)
    out: NDArray[np.float64] = np.where(above, 0.0, np.where(on_kink, h_star, h_in))
    return out


def _allocate_low(
    potential: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: Any,
    labour: NDArray[np.float64],
    shares: Any,
    low: NDArray[np.float64],
    iterations: int = 80,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """:func:`allocate` with the low-input cap (``docs/p7-returns-design.md`` §3.4): the labour
    at a common price ``w`` per node maximising ``Σ Y_k(H_k) - w H_k`` with ``Σ H_k`` the
    node's labour, by bisection on ``log w``; where the total falls in a jump (``w = b``) the
    labour is interpolated between the two ends of the last bracket, so the rows at their
    kink share what is left in proportion to their ``H*``. ``w``: that price (with
    ``shares``: the labour-weighted marginal product ``Σ W / H``)."""
    lam = np.asarray(potential, dtype=np.float64)
    shape = lam.shape
    a_k = np.asarray(alpha, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    h_tot = np.asarray(labour, dtype=np.float64)
    b_kn = np.asarray(low, dtype=np.float64)
    pairs = _Pairs.of(potential, reference, alpha)
    has = pairs.per_node(np.ones(len(pairs.k))) > 0
    run = (h_tot > 0) & has
    if not run.any():
        return np.zeros(shape), np.zeros(shape[1])
    if shares is not None:
        s = np.asarray(shares, dtype=np.float64)[pairs.k]
        tot = pairs.per_node(s)
        h_p = np.where(tot[pairs.node] > 0, s / np.maximum(tot[pairs.node], 1e-300), 0.0)
        out = pairs.unflatten(h_p * h_tot[pairs.node], shape)
        wt = labour_weights(lam, ref, a_k, out, b_kn)
        w = np.where(h_tot > 0, wt.sum(axis=0) / np.where(h_tot > 0, h_tot, 1.0), 0.0)
        return out, w
    b = b_kn[pairs.k, pairs.node]
    log_h = np.log(np.where(run, h_tot, 1.0))[pairs.node]
    kk = float(shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        log_b = np.where(np.isfinite(b), np.log(np.where(np.isfinite(b), b, 1.0)), np.nan)
    hi_c = pairs.log_c + pairs.alpha * (pairs.log_ref - log_h + np.log(kk))
    hi_c = np.where(np.isfinite(b), np.maximum(hi_c, log_b + 1e-9), hi_c)
    lo_c = pairs.log_c + pairs.alpha * (pairs.log_ref - log_h)
    lo_c = np.where(np.isfinite(b), np.minimum(lo_c, np.log1p(-pairs.alpha) + log_b - 1e-9), lo_c)
    hi = np.full(pairs.n, -np.inf)
    lo = np.full(pairs.n, np.inf)
    np.maximum.at(hi, pairs.node, hi_c)
    np.minimum.at(lo, pairs.node, lo_c)
    hi = np.where(run, hi, 0.0)
    lo = np.where(run, lo, 0.0)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        more = pairs.per_node(_demand_low(pairs, b, mid)) > h_tot  # the price must rise
        lo = np.where(more, mid, lo)
        hi = np.where(more, hi, mid)
    d_lo = _demand_low(pairs, b, lo)  # demand >= total
    d_hi = _demand_low(pairs, b, hi)  # demand <= total
    t_lo, t_hi = pairs.per_node(d_lo), pairs.per_node(d_hi)
    span = t_lo - t_hi
    f = np.where(span > 0, (h_tot - t_hi) / np.where(span > 0, span, 1.0), 0.0)
    h = d_hi + f[pairs.node] * (d_lo - d_hi)
    tot = pairs.per_node(h)
    scale = np.where(run & (tot > 0), h_tot / np.where(tot > 0, tot, 1.0), 0.0)
    w = np.where(run, np.exp(0.5 * (lo + hi)), 0.0)
    return pairs.unflatten(h * scale[pairs.node], shape), w


def labour_weights(
    potential: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: Any,
    labour: NDArray[np.float64],
    low: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``W = H MP`` (``(K, N)``, ``docs/p7-returns-design.md`` §3.3): ``(1 - a) Y`` on the
    model's side, ``Y = b H`` where the low-input cap binds (the right derivative at the
    kink: ``b H < Λ r^(1-a)`` strictly); 0 without output."""
    a = np.asarray(alpha, dtype=np.float64)[:, None]
    y_free = output(potential, reference, alpha, labour)
    w_free = (1.0 - a) * y_free
    if low is None:
        out: NDArray[np.float64] = w_free
        return out
    b = np.asarray(low, dtype=np.float64)
    h = np.asarray(labour, dtype=np.float64)
    fin = np.isfinite(b)
    lin = np.where(fin, np.where(fin, b, 0.0) * h, np.inf)
    res: NDArray[np.float64] = np.where(lin < y_free, lin, w_free)
    return res


def factor_shares(
    potential: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: Any,
    shares: NDArray[np.float64],
    labour: NDArray[np.float64],
    cap: NDArray[np.float64] | None = None,
    low: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Labour's factor shares ``σ_k = (1 - a_k) Y_k / Σ_j (1 - a_j) Y_j = s_k MP_k / w̄``
    (``(K, N)``) at the labour shares ``shares`` (``(K, N)``) of the farm labour
    ``labour`` (``(N,)``); 0 at a node without output. ``σ = s`` where the marginal
    products are equal. ``cap`` (``(K,)``, diagnostic): a livelihood worked beyond ``H /
    H° = cap`` has marginal product 0 (``σ = 0``). ``low`` (``(K, N)``, :func:`low_cap`): a
    row where the cap binds weighs ``W = Y = b H`` (:func:`labour_weights`)."""
    lam = np.asarray(potential, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    a = np.asarray(alpha, dtype=np.float64)[:, None]
    s = np.asarray(shares, dtype=np.float64)
    h = np.asarray(labour, dtype=np.float64)[None, :]
    ok = (lam > 0) & (ref > 0) & (s > 0) & (h > 0)
    if cap is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            over = s * h > _cap_kn(cap, lam.shape) * ref
        ok = ok & ~over
    with np.errstate(divide="ignore", invalid="ignore"):
        log_g = np.where(
            ok,
            np.log(np.where(ok, (1.0 - a) * lam, 1.0))
            + (1.0 - a) * np.log(np.where(ok, s * h / np.where(ok, ref, 1.0), 1.0)),
            -np.inf,
        )
        if low is not None:  # the rows where b H < Λ r^(1-a): log W = log(b H)
            b = np.asarray(low, dtype=np.float64)
            fin = ok & np.isfinite(b)
            log_lin = np.log(np.where(fin, b * s * h, 1.0))
            log_y = np.log(np.where(ok, lam, 1.0)) + (1.0 - a) * np.log(
                np.where(ok, s * h / np.where(ok, ref, 1.0), 1.0)
            )
            log_g = np.where(fin & (log_lin < log_y), log_lin, log_g)
    top = log_g.max(axis=0)
    g = np.where(ok, np.exp(log_g - np.where(np.isfinite(top), top, 0.0)[None, :]), 0.0)
    tot = g.sum(axis=0)
    out: NDArray[np.float64] = np.where(tot > 0, g / np.where(tot > 0, tot, 1.0), 0.0)
    return out


TRANSITION_CFL: Final = 0.75
"""Largest ``h λ`` of a substep of :func:`labour_transition` (``λ`` the node's stiffness;
``h (r_max + ε) <= 1`` keeps the shares non-negative, three quarters of it for accuracy,
see ``docs/p4-engine.md`` §3.1)."""
TRANSITION_SHARE_TOL: Final = 1e-3
"""Shares below this count as this in the stiffness of :func:`labour_transition`: a
livelihood whose factor share is smaller than it does not force small substeps (its
share is accurate to about this; the shares stay non-negative regardless)."""
CLEARING_BISECTIONS: Final = 48
"""Bisection steps of the clearing days funded for the growth of the system land
(``docs/p7-entry.md`` §1.4; relative precision about ``2⁻⁴⁸``)."""
TRANSITION_MAX_SUBSTEPS: Final = 64
"""Most substeps of a node in one call of :func:`labour_transition`."""


def labour_transition(
    shares: NDArray[np.float64],
    potential: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: Any,
    labour: NDArray[np.float64],
    rates: Any,
    entry: float,
    dt: float,
    *,
    min_labour: float = 1.0,
    cap: NDArray[np.float64] | None = None,
    groups: NDArray[np.intp] | None = None,
    entry_weights: NDArray[np.float64] | None = None,
    revert_entry: bool = False,
    low: NDArray[np.float64] | None = None,
    recorder: Any = None,
    substep_factor: int | np.integer[Any] = 1,
) -> tuple[NDArray[np.float64], int]:
    """Advance the labour shares (``(K, N)``) by ``dt`` years toward the livelihoods with
    higher marginal products (module docstring): ``ds_k/dt = Σ_j ρ_jk (σ_k s_j - σ_j
    s_k) + ε (m_k - s_k)`` with ``σ`` the :func:`factor_shares`, ``ρ_jk`` the rate
    ``rates`` (``(K,)``, per year) of the livelihood the flow goes to, ``m_k = H°_k /
    Σ H°`` and ``ε = entry``. Livelihoods a node does not have (no land or reference
    labour) get share 0 and the rest is renormalised; a node whose shares were all on
    such livelihoods starts from ``m``. The labour is floored at ``min_labour`` so that
    empty nodes have shares too.

    Integrated by the three-stage strong-stability-preserving Runge-Kutta scheme (each
    stage a convex combination of forward Euler steps, which keep the shares
    non-negative and summing to 1 while ``h (r_max + ε) <= 1``). A node's substep ``h``
    keeps ``h λ <=`` :data:`TRANSITION_CFL` with the stiffness ``λ = r_max max(1,
    max_k σ_k / (s_k + δ))`` at the start (a livelihood far below its equilibrium share grows
    fast; ``δ`` = :data:`TRANSITION_SHARE_TOL`) and ``h (r_max + ε) <= 1``, in a power
    of two of substeps up to :data:`TRANSITION_MAX_SUBSTEPS` (the nodes needing more than
    one all take the largest such count). Returns the new shares and
    the largest number of substeps any node took (0 if ``dt`` or the rates are 0).
    ``cap`` (``(K,)``, diagnostic :attr:`ProductionParams.intensity_cap`): as in
    :func:`factor_shares`, no marginal product beyond ``H / H° = cap``. ``groups`` (``(N,)``
    integer ids, ``None`` by default: all nodes one group, as before): the nodes needing
    more than one substep take the largest count within their own group (nodes of
    independent problems batched on one mesh, :func:`~eranshahr.systems.entry.judge_batch`;
    each node's integration is row-wise, so a group gets the substeps it would get alone).
    ``entry_weights`` (``(K, N)``, ``None`` by default: ``H°``): the weights of the entry
    term's ``m`` (``docs/p7-rep.md`` R3: the herds without labour left out), normalised over
    the livelihoods a node has; a node whose weights are all 0 takes ``m``. ``revert_entry``
    (``docs/p7-returns-design.md`` §5.2, default ``False``): a node whose shares were all on
    livelihoods it does not have starts from those entry weights instead of ``m``. ``low``
    (``(K, N)``, :func:`low_cap`): the factor shares with the low-input cap's labour weights,
    recomputed every substage (:func:`labour_weights`). ``recorder`` (diagnostic,
    ``docs/p7-flow.md`` §3, ``None`` by default): an object with a boolean ``mask`` ``(N,)`` and
    the methods ``begin(shares, s)`` (the shares given and those the integration starts from,
    ``(K, N)``), ``substep(nodes, h, stages, x_new, x_clipped)`` (per substep of the masked
    nodes: the three stages' pairwise flows ``F[j, k]`` (``j -> k``, per year), entry inflows
    ``ε m`` and outflows ``ε s``) and ``end(out, out_normalised)``; it changes nothing.
    ``substep_factor`` (diagnostic, default 1): the substep counts multiplied by this; a
    positive integer (anything else raises ``ValueError``)."""
    lam = np.asarray(potential, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    a_k = np.asarray(alpha, dtype=np.float64)
    r = np.asarray(rates, dtype=np.float64)
    k_n = lam.shape[0]
    if r.shape != (k_n,) or np.any(r < 0) or entry < 0:
        raise ValueError(f"need {k_n} non-negative rates and entry, got {r}, {entry}")
    if (
        isinstance(substep_factor, bool)
        or not isinstance(substep_factor, (int, np.integer))
        or substep_factor < 1
    ):
        raise ValueError(f"substep_factor must be a positive integer, got {substep_factor!r}")
    avail = (lam > 0) & (ref > 0)
    w_ref = np.where(avail, ref, 0.0)
    tot_ref = w_ref.sum(axis=0)
    m = np.where(tot_ref > 0, w_ref / np.where(tot_ref > 0, tot_ref, 1.0), 0.0)
    m_entry = m
    if entry_weights is not None:  # docs/p7-rep.md R3
        w_e = np.where(avail, np.clip(np.asarray(entry_weights, dtype=np.float64), 0.0, None), 0.0)
        tot_e = w_e.sum(axis=0)
        m_entry = np.where(tot_e > 0, w_e / np.where(tot_e > 0, tot_e, 1.0), m)
    s = np.where(avail, np.clip(np.asarray(shares, dtype=np.float64), 0.0, None), 0.0)
    tot = s.sum(axis=0)
    s = np.where(tot > 0, s / np.where(tot > 0, tot, 1.0), m_entry if revert_entry else m)
    h = np.maximum(np.asarray(labour, dtype=np.float64), min_labour)
    rate = (float(r.max()) if k_n else 0.0) + entry
    if recorder is not None:
        recorder.begin(np.asarray(shares, dtype=np.float64), s)
    if rate <= 0 or dt <= 0:
        if recorder is not None:
            recorder.end(s, s)
        return s, 0
    cap_kn = None if cap is None else _cap_kn(cap, lam.shape)
    sig = factor_shares(lam, ref, a_k, s, h, cap_kn, low)
    # stiffness: a livelihood grows faster the farther below its equilibrium share it
    # is; the substep also keeps h (r_max + ε) <= 1 (positivity)
    stiff = r.max(initial=0.0) * np.maximum(1.0, sig / (s + TRANSITION_SHARE_TOL)).max(
        axis=0, initial=0.0
    )
    need = np.maximum(dt * stiff / TRANSITION_CFL, dt * rate)
    n_sub = 2 ** np.ceil(np.log2(np.maximum(need, 1.0) - 1e-9)).clip(0, None).astype(np.int64)
    n_sub = np.minimum(n_sub, TRANSITION_MAX_SUBSTEPS)
    if substep_factor != 1:  # diagnostic (docs/p7-flow.md §4)
        n_sub = n_sub * substep_factor
    r_row = r[None, :]
    b_row = (1.0 - a_k)[None, :]
    out = s.copy()
    # only nodes with two or more livelihoods move (one livelihood keeps share 1); two
    # groups: the nodes needing one substep, and the rest at the largest count among
    # them (few nodes: fewer, larger array operations). Rows are nodes (contiguous
    # sorts and sums per node)
    moving = avail.sum(axis=0) >= 2
    runs = [(1, np.flatnonzero(moving & (n_sub == 1)))]
    stiff_nodes = np.flatnonzero(moving & (n_sub > 1))
    if len(stiff_nodes) and groups is None:
        runs.append((int(n_sub[stiff_nodes].max()), stiff_nodes))
    elif len(stiff_nodes):  # the largest count within each group, then by count
        gid = np.asarray(groups)[stiff_nodes]
        top: dict[int, int] = {}
        for g_, c_ in zip(gid.tolist(), n_sub[stiff_nodes].tolist(), strict=True):
            top[g_] = max(top.get(g_, 0), int(c_))
        counts = np.array([top[g_] for g_ in gid.tolist()], dtype=np.int64)
        for c_ in sorted(set(counts.tolist())):
            runs.append((int(c_), stiff_nodes[counts == c_]))
    for n, sel in runs:
        if not len(sel):
            continue
        m_s = np.ascontiguousarray(m_entry[:, sel].T)
        ok = np.ascontiguousarray(avail[:, sel].T)
        # log((1 - a) Y_k) = c_k + (1 - a_k) log s_k (factor_shares with the constant
        # part taken out of the substeps)
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.where(
                ok,
                np.log(np.where(ok, b_row * lam[:, sel].T, 1.0))
                + b_row
                * np.log(np.where(ok, h[sel][:, None] / np.where(ok, ref[:, sel].T, 1.0), 1.0)),
                0.0,
            )
        rates_n = np.broadcast_to(r_row, ok.shape)
        want = None if recorder is None else np.asarray(recorder.mask, dtype=bool)[sel]
        stages: list[tuple[NDArray[np.float64], ...]] = []
        lin_c = y_c = None
        if low is not None:  # log(b h) and log(Λ (h/H°)^(1-a)): the cap binds where b h x < Y
            b_s = np.ascontiguousarray(np.asarray(low, dtype=np.float64)[:, sel].T)
            fin = ok & np.isfinite(b_s)
            with np.errstate(divide="ignore", invalid="ignore"):
                lin_c = np.where(fin, np.log(np.where(fin, b_s * h[sel][:, None], 1.0)), np.inf)
                y_c = np.where(
                    ok,
                    np.log(np.where(ok, lam[:, sel].T, 1.0))
                    + b_row
                    * np.log(np.where(ok, h[sel][:, None] / np.where(ok, ref[:, sel].T, 1.0), 1.0)),
                    0.0,
                )
        limit = None
        if cap_kn is not None:  # the share beyond which a livelihood's MP is 0 (diagnostic)
            with np.errstate(divide="ignore", invalid="ignore"):
                limit = np.where(
                    ok,
                    cap_kn[:, sel].T * ref[:, sel].T / h[sel][:, None],
                    np.inf,
                )

        def rhs(x: NDArray[np.float64]) -> NDArray[np.float64]:
            # Σ_j ρ_jk (σ_k s_j - σ_j s_k) in O(K) per node: with the livelihoods in
            # order of MP / w̄ = σ / s, the flows into k come from the lower ones at
            # k's rate, those out of k go to the higher ones at their rates
            pos = ok & (x > 0)  # noqa: B023
            if limit is not None:  # noqa: B023
                pos = pos & (x <= limit)  # noqa: B023
            lg = np.where(pos, c + b_row * np.log(np.where(pos, x, 1.0)), -np.inf)  # noqa: B023
            if lin_c is not None and y_c is not None:  # noqa: B023
                lx = np.log(np.where(pos, x, 1.0))
                ll = lin_c + lx  # noqa: B023
                lg = np.where(pos & (ll < y_c + b_row * lx), ll, lg)  # noqa: B023
            top = lg.max(axis=1, keepdims=True)
            g = np.where(pos, np.exp(lg - np.where(np.isfinite(top), top, 0.0)), 0.0)
            tot_g = g.sum(axis=1, keepdims=True)
            sg = np.where(tot_g > 0, g / np.where(tot_g > 0, tot_g, 1.0), 0.0)
            key = np.where(x > 0, sg / np.where(x > 0, x, 1.0), 0.0)
            order = np.argsort(key, axis=1, kind="stable")
            xs = np.take_along_axis(x, order, axis=1)
            ss = np.take_along_axis(sg, order, axis=1)
            rs = np.take_along_axis(rates_n, order, axis=1)  # noqa: B023
            below_s = np.cumsum(xs, axis=1) - xs
            below_g = np.cumsum(ss, axis=1) - ss
            rx, rg = rs * xs, rs * ss
            above_rs = rx.sum(axis=1, keepdims=True) - np.cumsum(rx, axis=1)
            above_rg = rg.sum(axis=1, keepdims=True) - np.cumsum(rg, axis=1)
            ds = rs * (ss * below_s - xs * below_g) + ss * above_rs - xs * above_rg
            d = np.empty_like(ds)
            np.put_along_axis(d, order, ds, axis=1)
            out_d: NDArray[np.float64] = d + entry * (m_s - x)  # noqa: B023
            if want is not None and want.any():  # noqa: B023 (diagnostic: pairwise flows)
                xw, sw, rw = x[want], sg[want], rates_n[want]  # noqa: B023
                o_w = order[want]  # noqa: B023
                rank = np.empty_like(o_w)
                np.put_along_axis(rank, o_w, np.tile(np.arange(x.shape[1]), (len(xw), 1)), axis=1)
                flow = np.where(
                    rank[:, :, None] < rank[:, None, :],
                    rw[:, None, :]
                    * (sw[:, None, :] * xw[:, :, None] - sw[:, :, None] * xw[:, None, :]),
                    0.0,
                )
                stages.append((flow, entry * m_s[want], entry * xw))  # noqa: B023
            return out_d

        x = np.ascontiguousarray(s[:, sel].T)
        hs = dt / n
        for _ in range(n):
            stages.clear()
            x1 = x + hs * rhs(x)
            x2 = 0.75 * x + 0.25 * (x1 + hs * rhs(x1))
            x = x / 3.0 + 2.0 / 3.0 * (x2 + hs * rhs(x2))
            x_new = x
            x = np.where(ok, np.maximum(x, 0.0), 0.0)  # round-off only
            if want is not None and want.any():
                recorder.substep(sel[want], hs, list(stages), x_new[want], x[want])
        out[:, sel] = x.T
    tot = out.sum(axis=0)
    raw = out
    out = np.where(tot > 0, out / np.where(tot > 0, tot, 1.0), 0.0)
    if recorder is not None:
        recorder.end(raw, out)
    return out, int(n_sub.max(initial=0))


def food_capacity(
    potential: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: Any,
    shares: NDArray[np.float64],
    population: NDArray[np.float64],
    need: float,
    imports: Any = 0.0,
    *,
    rent_share: Any = 0.0,
    nonfarm: float = 0.0,
    town: Any = 0.0,
    town_farmers: float = 1.0,
    min_population: float = 1.0,
    steps: int = 3,
    cap: NDArray[np.float64] | None = None,
    low: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``K_f``: the persons the node's food would feed at the need in an average year
    with the labour ``shares`` (``(K, N)``) held: the root of ``F̄(P) = need P`` (``F̄ =
    (1 - θ) Y + min(θ Y, need (P - H)) + I``, as in :func:`subsistence_population`) by
    ``steps`` Newton steps in ``x = log P`` from the population (floored at
    ``min_population``, so empty land has a capacity): ``x += log φ̄ / (1 - β)`` with
    ``φ̄ = F̄ / (need P)`` the food per person over the need and ``β = d log F̄ / d log P``
    (exact derivative). ``log F̄`` is a log-sum of exponentials of ``x``, convex, so the
    steps approach the root from below. ``u = P / K_f > 1`` where food per person falls
    short of the need. A node without land feeds ``I / need``. ``cap`` (``(K,)``,
    diagnostic :attr:`ProductionParams.intensity_cap`): ``H_k / H°_k`` counts at most
    this much (the output and its derivative stop growing there). ``low`` (``(K, N)``,
    :func:`low_cap`): the low-input cap; ``K_f`` is then the upper end of the feasible set
    by bisection (:func:`_capacity_low`; a linear segment makes the Newton steps unreliable)."""
    if low is not None:
        return _capacity_low(
            potential, reference, alpha, shares, need, imports, rent_share=rent_share,
            nonfarm=nonfarm, town=town, town_farmers=town_farmers, low=low,
        )  # fmt: skip
    lam = np.asarray(potential, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    a = np.asarray(alpha, dtype=np.float64)[:, None]
    s = np.asarray(shares, dtype=np.float64)
    n = lam.shape[1]
    imp = np.broadcast_to(np.asarray(imports, dtype=np.float64), (n,))
    u = np.broadcast_to(np.asarray(town, dtype=np.float64), (n,))
    ok = (lam > 0) & (ref > 0) & (s > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        base = np.where(
            ok,
            np.log(np.where(ok, lam, 1.0))
            + (1.0 - a) * np.log(np.where(ok, s / np.where(ok, ref, 1.0), 1.0)),
            -np.inf,
        )
    log_cap = log_s = log_lam = None
    if cap is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            log_cap = np.log(_cap_kn(cap, lam.shape))
            log_s = np.where(ok, np.log(np.where(ok, s / np.where(ok, ref, 1.0), 1.0)), 0.0)
            log_lam = np.where(ok, np.log(np.where(ok, lam, 1.0)), -np.inf)

    def food(pop: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``F̄`` and ``P dF̄/dP``."""
        inside = pop < u
        dwell = np.where(inside, pop, u)
        h = town_farmers * dwell + (1.0 - nonfarm) * (pop - dwell)
        dh = np.where(inside, town_farmers, 1.0 - nonfarm) * pop  # P dH/dP
        log_h = np.log(np.maximum(h, 1e-300))[None, :]
        if log_cap is None:
            y_k = np.where(ok, np.exp(np.minimum(base + (1.0 - a) * log_h, 700.0)), 0.0)
            grows = y_k
        else:  # diagnostic: base + (1 - a) log h is log Λ + (1 - a) log(H_k / H°_k)
            log_r = log_s + log_h
            capped = log_r > log_cap
            lr = np.minimum(log_r, log_cap)
            y_k = np.where(ok, np.exp(np.minimum(log_lam + (1.0 - a) * lr, 700.0)), 0.0)
            grows = np.where(capped, 0.0, y_k)
        y = y_k.sum(axis=0)
        dy = ((1.0 - a) * grows).sum(axis=0) * dh / np.maximum(h, 1e-300)  # P dY/dP
        nf = need * (pop - h)
        covered = rent_share * y >= nf  # the rent feeds the non-farm people
        f = (1.0 - rent_share) * y + np.where(covered, nf, rent_share * y) + imp
        df = (1.0 - rent_share) * dy + np.where(covered, need * (pop - dh), rent_share * dy)
        return f, df

    x = np.log(np.maximum(np.asarray(population, dtype=np.float64), min_population))
    for _ in range(steps):
        p = np.exp(x)
        f, df = food(p)
        pos = f > 0
        beta = np.where(pos, df / np.where(pos, f, 1.0), 0.0)
        log_phi = np.where(pos, np.log(np.where(pos, f, 1.0) / (need * p)), 0.0)
        x = x + np.clip(log_phi / np.maximum(1.0 - beta, 0.05), -20.0, 20.0)
    f, _ = food(np.exp(x))
    out: NDArray[np.float64] = np.where(f > 0, np.exp(x), 0.0)
    return out


CAPACITY_SEARCH: Final = 90
"""Golden-section steps of :func:`_sup_feasible` (the largest surplus of a piece)."""
CAPACITY_BISECTIONS: Final = 60
"""Bisection steps of :func:`_sup_feasible` (the right end of a piece's feasible interval)."""
CAPACITY_TOL: Final = 1e-12
"""Relative tolerance of ``food >= need P`` with the low-input cap (a linear segment's food
equals the need up to rounding)."""
CAPACITY_LOG_P: Final = (float(np.log(1e-3)), float(np.log(1e12)))
"""``log P`` range of :func:`_capacity_low` (persons)."""
SUBSISTENCE_LOG_P: Final = (-30.0, 40.0)
"""``log P`` range of :func:`_subsistence_low` and of :func:`seasonal_subsistence` with the
low-input cap."""


def _sup_feasible(
    surplus: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    town: NDArray[np.float64],
    log_range: tuple[float, float],
) -> NDArray[np.float64]:
    """``sup{P: surplus(P) >= 0}`` per node (``docs/p7-scale-review.md`` §1) for a ``surplus``
    that is concave in ``P`` on each side of the town's room ``town`` (``(N,)``; the farm
    labour is linear in ``P`` on each side, the food concave in the labour): on each piece of
    ``exp(log_range)`` split at ``town``, the largest surplus by golden section on ``log P``
    (concave in ``P``, so unimodal in ``log P``), then, where it is ``>= 0``, the right end of
    the feasible interval by bisection from there (on a flat zero segment the upper end). The
    upper piece wins where it is feasible; 0 where neither is; the range's top where it is
    feasible."""
    u = np.asarray(town, dtype=np.float64)
    n = u.shape[0]
    x0, x1 = log_range
    with np.errstate(divide="ignore"):
        log_u = np.log(np.maximum(u, 0.0))
    split = np.clip(log_u, x0, x1)
    out = np.zeros(n)
    found = np.zeros(n, dtype=bool)
    g_ratio = 0.5 * (np.sqrt(5.0) - 1.0)
    for lo_e, hi_e in ((split, np.full(n, x1)), (np.full(n, x0), split)):  # upper piece first
        live = (hi_e > lo_e) & ~found
        if not live.any():
            continue
        a, b = lo_e.copy(), hi_e.copy()
        c = b - g_ratio * (b - a)
        d = a + g_ratio * (b - a)
        gc, gd = surplus(np.exp(c)), surplus(np.exp(d))
        for _ in range(CAPACITY_SEARCH):
            left = gc >= gd  # the maximum is in [a, d]
            b = np.where(left, d, b)
            a = np.where(left, a, c)
            d_new = np.where(left, c, a + g_ratio * (b - a))
            c_new = np.where(left, b - g_ratio * (b - a), d)
            g_new = surplus(np.exp(np.where(left, c_new, d_new)))
            gc, gd = np.where(left, g_new, gd), np.where(left, gc, g_new)
            c, d = c_new, d_new
        cand = np.stack([lo_e, c, d, hi_e])
        vals = np.stack([surplus(np.exp(lo_e)), gc, gd, surplus(np.exp(hi_e))])
        best = np.argmax(vals, axis=0)
        x_best = np.take_along_axis(cand, best[None, :], axis=0)[0]
        g_best = np.take_along_axis(vals, best[None, :], axis=0)[0]
        ok = live & (g_best >= 0)
        if not ok.any():
            continue
        end_ok = surplus(np.exp(hi_e)) >= 0
        lo, hi = x_best.copy(), hi_e.copy()
        for _ in range(CAPACITY_BISECTIONS):
            mid = 0.5 * (lo + hi)
            good = surplus(np.exp(mid)) >= 0
            lo = np.where(good, mid, lo)
            hi = np.where(good, hi, mid)
        right = np.where(end_ok, hi_e, lo)
        out = np.where(ok, np.exp(right), out)
        found = found | ok
    return out


def _capacity_low(
    potential: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: Any,
    shares: NDArray[np.float64],
    need: float,
    imports: Any = 0.0,
    *,
    rent_share: Any = 0.0,
    nonfarm: float = 0.0,
    town: Any = 0.0,
    town_farmers: float = 1.0,
    low: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``K_f = sup{P > 0: F(P) >= need P}`` with the shares held (``docs/p7-returns-design.md``
    §3.4) by :func:`_sup_feasible` over ``P`` in ``10^-3 .. 10^12`` (:data:`CAPACITY_LOG_P`); 0
    where nothing is feasible; the top where it is feasible."""
    lam = np.asarray(potential, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    s = np.asarray(shares, dtype=np.float64)
    n = lam.shape[1]
    imp = np.broadcast_to(np.asarray(imports, dtype=np.float64), (n,))
    u = np.broadcast_to(np.asarray(town, dtype=np.float64), (n,))
    tau = np.broadcast_to(np.asarray(rent_share, dtype=np.float64), (n,))

    def surplus(pop: NDArray[np.float64]) -> NDArray[np.float64]:
        dwell = np.minimum(pop, u)
        h = town_farmers * dwell + (1.0 - nonfarm) * (pop - dwell)
        y = output(lam, ref, alpha, s * h[None, :], low=low).sum(axis=0)
        f = (1.0 - tau) * y + np.minimum(tau * y, need * (pop - h)) + imp
        out: NDArray[np.float64] = f - need * pop * (1.0 - CAPACITY_TOL)
        return out

    return _sup_feasible(surplus, np.array(u, dtype=np.float64), CAPACITY_LOG_P)


def people_of_labour(
    labour: NDArray[np.float64], nonfarm: float, town: Any = 0.0, town_farmers: float = 1.0
) -> NDArray[np.float64]:
    """The population ``P`` whose farm labour is ``labour``: at a node with room for
    ``town`` city dwellers (``Ū``), of whom a share ``town_farmers`` farm, and a rural
    non-farm share ``nonfarm`` of the others, ``H = σ_pu min(P, Ū) + (1 - σ_nf)(P -
    min(P, Ū))``, inverted (module docstring)."""
    h = np.asarray(labour, dtype=np.float64)
    u = np.broadcast_to(np.asarray(town, dtype=np.float64), h.shape)
    switch = town_farmers * u
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = np.where(town_farmers > 0, h / max(town_farmers, 1e-300), np.inf)
    out: NDArray[np.float64] = np.where(h < switch, inside, u + (h - switch) / (1.0 - nonfarm))
    return out


def subsistence_population(
    potential: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: Any,
    need: float,
    imports: Any = 0.0,
    *,
    rent_share: Any = 0.0,
    nonfarm: float = 0.0,
    town: Any = 0.0,
    town_farmers: float = 1.0,
    shares: Any = None,
    iterations: int = 60,
    cap: NDArray[np.float64] | None = None,
    low: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``K*``: the population whose food per person is ``need`` in an average year
    (module docstring): farm labour ``H`` allocated by equal marginal products (or the
    fixed ``shares``), ``P = people_of_labour(H)``, the producers keep ``(1 - θ) Y``,
    the rent ``θ Y`` feeds the non-farm people ``P - H`` up to their need and the
    ``imports`` (kg/yr) feed the townsfolk: ``(1 - θ) Y + min(θ Y, need (P - H)) + I =
    need P``. Food falls short of need for every ``H`` beyond the root and exceeds it
    before (the root is unique for a concave output), so the root is found by bisection
    on a parameter that grows with ``H`` (``-log w`` for equal marginal products,
    ``log H`` for fixed shares). ``cap`` (``(K,)``, diagnostic
    :attr:`ProductionParams.intensity_cap`): ``H_k / H°_k`` counts at most this much;
    where food is left over with every livelihood at its cap, the idle people it feeds
    count too (``K* = (Y + I) / need``; exact without towns). ``low`` (``(K, N)``,
    :func:`low_cap`): the low-input cap; the bisection is then on ``log H`` with the labour
    allocated at a common price (:func:`allocate`), to the upper end of the feasible set
    (``docs/p7-returns-design.md`` §3.4: a linear segment can feed exactly the need over an
    interval)."""
    if low is not None:
        return _subsistence_low(
            potential, reference, alpha, need, imports, rent_share=rent_share,
            nonfarm=nonfarm, town=town, town_farmers=town_farmers, shares=shares, low=low,
        )  # fmt: skip
    lam = np.asarray(potential, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    a_k = np.asarray(alpha, dtype=np.float64)
    n = lam.shape[1]
    imp = np.broadcast_to(np.asarray(imports, dtype=np.float64), (n,))
    u = np.broadcast_to(np.asarray(town, dtype=np.float64), (n,))
    pairs = _Pairs.of(lam, ref, a_k)
    has = pairs.per_node(np.ones(len(pairs.k))) > 0
    log_cap = None
    if cap is not None:
        with np.errstate(divide="ignore"):
            log_cap = np.log(_cap_kn(cap, lam.shape))[pairs.k, pairs.node]
    if shares is not None:
        s_p = np.asarray(shares, dtype=np.float64)[pairs.k]
        tot = pairs.per_node(s_p)
        s_p = np.where(tot[pairs.node] > 0, s_p / np.maximum(tot[pairs.node], 1e-300), 0.0)

        def at(t: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            h_tot = np.exp(t)
            h_p = s_p * h_tot[pairs.node]
            with np.errstate(divide="ignore"):
                lr = np.where(h_p > 0, np.log(np.maximum(h_p, 1e-300)) - pairs.log_ref, -np.inf)
            if log_cap is not None:
                lr = np.minimum(lr, log_cap)
            y_p = np.exp(np.minimum(pairs.log_lam + (1.0 - pairs.alpha) * lr, 700.0))
            return h_tot, pairs.per_node(y_p)

        lo, hi = np.full(n, -30.0), np.full(n, 40.0)
    else:

        def at(t: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            if log_cap is not None:  # labour beyond the cap earns nothing: none goes there
                lr = np.minimum((pairs.log_c - (-t)[pairs.node]) / pairs.alpha, log_cap)
                h_c = np.exp(np.minimum(pairs.log_ref + lr, 700.0))
                y_c = np.exp(np.minimum(pairs.log_lam + (1.0 - pairs.alpha) * lr, 700.0))
                return pairs.per_node(h_c), pairs.per_node(y_c)
            h_p, y_p = pairs.at(-t)
            return pairs.per_node(h_p), pairs.per_node(y_p)

        mid0 = np.log(max(need, 1e-300))
        lo, hi = np.full(n, -mid0 - 40.0), np.full(n, -mid0 + 40.0)

    def gap(t: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        h, y = at(t)
        pop = people_of_labour(h, nonfarm, u, town_farmers)
        fed = (1.0 - rent_share) * y + np.minimum(rent_share * y, need * (pop - h)) + imp
        return fed - need * pop, pop

    top = hi.copy()
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        g, _ = gap(mid)
        ok = g >= 0  # still fed: more people fit
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    _, pop = gap(lo)
    if log_cap is not None:  # every livelihood at its cap and food left: idle people
        _, y_top = at(top)
        g_top, _ = gap(top)
        pop = np.where(g_top >= 0, np.maximum(pop, (y_top + imp) / max(need, 1e-300)), pop)
    out: NDArray[np.float64] = np.where(has, pop, imp / max(need, 1e-300))
    return out


def _subsistence_low(
    potential: NDArray[np.float64],
    reference: NDArray[np.float64],
    alpha: Any,
    need: float,
    imports: Any = 0.0,
    *,
    rent_share: Any = 0.0,
    nonfarm: float = 0.0,
    town: Any = 0.0,
    town_farmers: float = 1.0,
    shares: Any = None,
    low: NDArray[np.float64],
) -> NDArray[np.float64]:
    """:func:`subsistence_population` with the low-input cap: the largest ``P`` whose food
    covers the need (:func:`_sup_feasible` over ``P``, :data:`SUBSISTENCE_LOG_P`), the farm
    labour ``H(P)`` allocated at a common price (or by the fixed ``shares``) with
    :func:`allocate`; 0 where nothing is feasible."""
    lam = np.asarray(potential, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    a_k = np.asarray(alpha, dtype=np.float64)
    n = lam.shape[1]
    imp = np.broadcast_to(np.asarray(imports, dtype=np.float64), (n,))
    u = np.broadcast_to(np.asarray(town, dtype=np.float64), (n,))
    tau = np.broadcast_to(np.asarray(rent_share, dtype=np.float64), (n,))
    has = ((lam > 0) & (ref > 0)).any(axis=0)

    def surplus(pop: NDArray[np.float64]) -> NDArray[np.float64]:
        h = farm_labour(pop, nonfarm, u, town_farmers)
        lab, _ = allocate(lam, ref, a_k, h, shares, low=low)
        y = output(lam, ref, a_k, lab, low=low).sum(axis=0)
        fed = (1.0 - tau) * y + np.minimum(tau * y, need * (pop - h)) + imp
        out: NDArray[np.float64] = fed - need * pop * (1.0 - CAPACITY_TOL)
        return out

    pop = _sup_feasible(surplus, np.array(u, dtype=np.float64), SUBSISTENCE_LOG_P)
    res: NDArray[np.float64] = np.where(has, pop, imp / max(need, 1e-300))
    return res


def farm_labour(
    population: NDArray[np.float64], nonfarm: float, town: Any = 0.0, town_farmers: float = 1.0
) -> NDArray[np.float64]:
    """The farm labour ``H = σ_pu min(P, Ū) + (1 - σ_nf)(P - min(P, Ū))`` of the population
    ``P`` (the inverse of :func:`people_of_labour`)."""
    pop = np.asarray(population, dtype=np.float64)
    u = np.broadcast_to(np.asarray(town, dtype=np.float64), pop.shape)
    dwell = np.minimum(pop, u)
    out: NDArray[np.float64] = town_farmers * dwell + (1.0 - nonfarm) * (pop - dwell)
    return out


def downslope(mesh: Any, z: NDArray[np.float64]) -> NDArray[np.intp]:
    """Each node's steepest-descent mesh neighbour (``-1`` at a pit)."""
    e = np.asarray(mesh.edges, dtype=np.intp)
    if getattr(mesh, "is_sphere", False):
        length = np.asarray(mesh.edge_lengths, dtype=np.float64)
    else:
        length = np.hypot(*(mesh.nodes[e[:, 1]] - mesh.nodes[e[:, 0]]).T)
    drop = (z[e[:, 0]] - z[e[:, 1]]) / np.maximum(length, 1e-9)
    tail = np.r_[e[:, 0], e[:, 1]]
    head = np.r_[e[:, 1], e[:, 0]]
    grade = np.r_[drop, -drop]
    order = np.lexsort((head, -grade, tail))  # per tail: steepest first, then lowest id
    tail, head, grade = tail[order], head[order], grade[order]
    first = np.ones(len(tail), dtype=bool)
    first[1:] = tail[1:] != tail[:-1]
    out = np.full(len(z), -1, dtype=np.intp)
    ok = first & (grade > 0)
    out[tail[ok]] = head[ok]
    return out


@dataclass(frozen=True, eq=False)
class DrainageLevels:
    """The nodes of a receiver forest grouped by level: a node's level is one more than
    the highest level of the nodes draining to it (0 where none do), so every node comes
    after all of its upslope nodes and no node drains to another of its own level.
    ``nodes[bounds[l]:bounds[l + 1]]`` are the nodes of level ``l`` (ascending ids).

    The order is valid for any receivers that keep a subset of these drainage links
    (e.g. some cut to ``-1``): routing along them level by level is exact."""

    nodes: NDArray[np.intp]
    bounds: NDArray[np.intp]

    @property
    def n_levels(self) -> int:
        return len(self.bounds) - 1

    def level(self, k: int) -> NDArray[np.intp]:
        """The nodes of level ``k``."""
        return self.nodes[self.bounds[k] : self.bounds[k + 1]]


def drainage_levels(receiver: NDArray[np.intp]) -> DrainageLevels:
    """:class:`DrainageLevels` of ``receiver`` (``-1`` = drains nowhere), found by
    peeling the nodes nothing drains to (Kahn's order, one numpy step per level).
    Raises ``ValueError`` if the receivers have a cycle."""
    rec = np.asarray(receiver, dtype=np.intp)
    n = len(rec)
    links = rec >= 0
    waiting = np.bincount(rec[links], minlength=n)
    frontier = np.flatnonzero(waiting == 0)
    parts: list[NDArray[np.intp]] = []
    while len(frontier):
        parts.append(frontier)
        down = rec[frontier]
        down = down[down >= 0]
        if not len(down):
            break
        hit, count = np.unique(down, return_counts=True)
        waiting[hit] -= count
        frontier = hit[waiting[hit] == 0]
    nodes = np.concatenate(parts) if parts else np.zeros(0, np.intp)
    if len(nodes) != n:
        raise ValueError("the receivers have a cycle")
    bounds = np.cumsum([0] + [len(q) for q in parts]).astype(np.intp)
    for a in (nodes, bounds):
        a.setflags(write=False)
    return DrainageLevels(nodes.astype(np.intp), bounds)


def closed_basins(
    receiver: NDArray[np.intp], area: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Per node: the terminal node its downslope path ends at (a pit or a node on the
    domain edge) and, per terminal node, the area draining to it (``area`` summed).
    The terminal is found by pointer doubling (``t <- t[t]``, ``log2`` of the longest
    path steps)."""
    rec = np.asarray(receiver, dtype=np.intp)
    term = np.where(rec >= 0, rec, np.arange(len(rec), dtype=np.intp))
    while True:
        nxt = term[term]
        if np.array_equal(nxt, term):
            break
        term = nxt
    basin = np.bincount(term, weights=np.asarray(area, dtype=np.float64), minlength=len(term))
    return term, basin


def salt_flats(
    z: NDArray[np.float64],
    terminal: NDArray[np.intp],
    basin: NDArray[np.float64],
    interior: NDArray[np.bool_],
    land: NDArray[np.float64],
    precipitation: NDArray[np.float64],
    relief: float,
    arid: float,
    min_basin: float,
) -> NDArray[np.bool_]:
    """Nodes within ``relief`` above the sink of a closed basin (the sink inside the
    domain, on land, draining at least ``min_basin``) whose sink gets less than ``arid``
    precipitation: the kavirs, playas and sabkhas where evaporation leaves salt."""
    sink = terminal
    out: NDArray[np.bool_] = (
        interior[sink]
        & (land[sink] > 0.5)
        & (basin[sink] >= min_basin)
        & (precipitation[sink] < arid)
        & (z - z[sink] <= relief)
    )
    return out


def groundwater_extraction(
    recharge: NDArray[np.float64],
    receiver: NDArray[np.intp],
    efficiency: NDArray[np.float64],
    demand: NDArray[np.float64],
    *,
    levels: DrainageLevels | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Route ``recharge`` (m³/yr per node) down ``receiver``; at each node extract
    ``min(efficiency * arriving, demand)`` and pass the rest on. Returns the arriving
    water and the extraction per node.

    The extraction is not linear in the water, so the routing goes by drainage levels
    (:func:`drainage_levels` of ``receiver``, or ``levels`` of receivers it keeps a
    subset of): all nodes of a level at once, each level after the ones draining to it
    (the same sums as node by node in order of descending elevation, up to rounding)."""
    rec = np.asarray(receiver, dtype=np.intp)
    lv = drainage_levels(rec) if levels is None else levels
    arriving = np.array(recharge, dtype=np.float64)
    eff = np.asarray(efficiency, dtype=np.float64)
    dem = np.asarray(demand, dtype=np.float64)
    taken = np.zeros(len(arriving))
    for k in range(lv.n_levels):
        i = lv.level(k)
        a = arriving[i]
        e = np.minimum(eff[i] * a, dem[i])
        taken[i] = e
        j = rec[i]
        on = j >= 0
        if on.any():
            np.add.at(arriving, j[on], (a - e)[on])
    return arriving, taken


def summer_ranges(
    edges: NDArray[np.intp], summer: NDArray[np.bool_], graph: Any, reach: float
) -> NDArray[np.intp]:
    """The summer range each node belongs to (``-1``: none): the summer nodes (mask
    ``summer``) form ranges by mesh adjacency (``edges``, ``(E, 2)``); every other node
    joins the range of its cheapest summer node on ``graph`` (a CSR matrix of route costs
    whose first ``len(summer)`` vertices are the mesh nodes) if within ``reach``."""
    n = len(summer)
    out = np.full(n, -1, dtype=np.intp)
    idx = np.flatnonzero(summer)
    if not len(idx):
        return out
    e = np.asarray(edges, dtype=np.intp)
    both = summer[e[:, 0]] & summer[e[:, 1]]
    adj = scipy.sparse.coo_matrix(
        (np.ones(int(both.sum())), (e[both, 0], e[both, 1])), shape=(n, n)
    ).tocsr()
    _, comp = scipy.sparse.csgraph.connected_components(adj, directed=False)
    dist, _, src = scipy.sparse.csgraph.dijkstra(
        graph, directed=True, indices=idx, limit=reach, min_only=True, return_predecessors=True
    )
    dist, src = np.asarray(dist)[:n], np.asarray(src)[:n]
    ok = np.isfinite(dist) & (src >= 0)
    out[ok] = comp[src[ok]]
    out[idx] = comp[idx]
    return out


def transhumance(
    alpine: NDArray[np.float64],
    lowland: NDArray[np.float64],
    ranges: NDArray[np.intp],
    winter_share: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Transhumant herders per node and the resident herders they displace (persons,
    module docstring). ``alpine``: persons the summer-only forage of a node would carry
    year-round; ``lowland``: persons its year-round forage carries; ``ranges``: from
    :func:`summer_ranges`. Per range ``g`` the herds number ``x_g = 2 min(S_g, ω W_g)``
    (half a year on each pasture); a transhumant household counts half at the summer
    nodes (by their forage) and half at the winter nodes (by the forage it uses)."""
    a = np.asarray(alpine, dtype=np.float64)
    low = np.asarray(lowland, dtype=np.float64)
    n = len(a)
    ok = ranges >= 0
    if not ok.any():
        return np.zeros(n), np.zeros(n)
    g = np.where(ok, ranges, 0)
    m = int(g.max()) + 1
    s_g = np.bincount(g[ok], weights=a[ok], minlength=m)
    w_g = np.bincount(g[ok], weights=low[ok], minlength=m)
    half = np.minimum(s_g, winter_share * w_g)  # x_g / 2
    summer_part = np.where(s_g > 0, half / np.maximum(s_g, 1e-300), 0.0)
    winter_part = np.where(w_g > 0, half / np.maximum(w_g, 1e-300), 0.0)
    used = np.where(ok, winter_part[g] * low, 0.0)
    herders = np.where(ok, summer_part[g] * a, 0.0) + used
    return herders, used


def sphere_cells(nodes: NDArray[np.float64], cell: float, radius: float) -> NDArray[np.int64]:
    """Cells of side about ``cell`` (m) on the sphere for unit vectors ``nodes``: bands of
    latitude ``cell`` wide (on the authalic sphere), each cut into
    ``max(1, round(2 π R cos φ_mid / cell))`` equal slices of longitude (``φ_mid`` the
    band's middle latitude), so cells keep their size toward the poles. ``(N, 2)``
    integer cell indices (band, slice)."""
    from eranshahr.space.sphere import unit_to_lonlat

    ll = unit_to_lonlat(np.asarray(nodes, dtype=np.float64))
    dlat = np.degrees(cell / radius)
    band = np.floor((ll[:, 1] + 90.0) / dlat).astype(np.int64)
    mid = np.radians(np.clip(-90.0 + (band + 0.5) * dlat, -90.0, 90.0))
    slices = np.maximum(1, np.round(2.0 * np.pi * radius * np.cos(mid) / cell)).astype(np.int64)
    frac = np.mod(ll[:, 0] + 180.0, 360.0) / 360.0
    out: NDArray[np.int64] = np.stack(
        [band, np.minimum(np.floor(frac * slices).astype(np.int64), slices - 1)], axis=1
    )
    return out


class ProductionSystem(System):
    """Production by livelihood, food and the subsistence population (see the module
    docstring)."""

    tables = MappingProxyType(
        {
            "production": TableSpec(("t",)),
            "provisioning": TableSpec(("t", "city")),
        }
    )

    def __init__(self, params: ProductionParams | None = None, *, name: str = "production"):
        self.params = params or ProductionParams()
        self.name = name
        self.lagged = (POPULATION,)
        self.optional = (
            (POLITY_STATE, KNOWN_CROPS) if self.params.crop_knowledge else (POLITY_STATE,)
        )
        self.outputs = (
            CARRYING_CAPACITY,
            FOOD,
            FOOD_CAPACITY,
            FOOD_RATIO,
            SURPLUS,
            GRANARY,
            HARVEST,
            LABOUR_SHARES,
            LIVELIHOODS,
        )
        if self.params.cropland is not None:  # P7: the cropland follows the farm labour
            from eranshahr.systems.cropland import CROPLAND

            self.outputs = (*self.outputs, CROPLAND)
            if getattr(self.params.cropland, "intensity", None) is not None:
                from eranshahr.systems.cropland import INFIELD, INTENSITY

                self.outputs = (*self.outputs, INTENSITY)
                if self.params.cropland.intensity.infield is not None:  # §2n
                    self.outputs = (*self.outputs, INFIELD)
                    if getattr(self.params.cropland.intensity, "diagnostics", False):
                        from eranshahr.systems.cropland import INFIELD_EDGE, INFIELD_TERRITORY

                        self.outputs = (*self.outputs, INFIELD_EDGE, INFIELD_TERRITORY)
                ip = self.params.cropland.intensity
                if getattr(ip, "fallow", None) is not None or getattr(ip, "burn", None) is not None:
                    from eranshahr.systems.fallow import (
                        CROPPED,
                        FALLOW,
                        FERTILITY,
                        OMEGA,
                        VEGETATION,
                    )

                    self.outputs = (*self.outputs, CROPPED, FALLOW, VEGETATION, FERTILITY, OMEGA)
                    if getattr(getattr(ip, "burn", None), "burnt_only", False):
                        from eranshahr.systems.fallow import BURN_SHARE  # docs/p7-choice.md

                        self.outputs = (*self.outputs, BURN_SHARE)
                if getattr(ip, "clearing", None) is not None:  # docs/p7-swidA.md
                    from eranshahr.systems.clearing import (
                        CLEARED_BACK,
                        CLEARED_NEW,
                        CLEARING_LABOUR,
                        CLEARING_SHARE,
                        CLEARING_WANTED,
                    )

                    self.outputs = (*self.outputs, CLEARING_LABOUR, CLEARING_SHARE,
                                    CLEARING_WANTED, CLEARED_NEW, CLEARED_BACK)  # fmt: skip
                if getattr(ip, "labour_split", None) is not None:
                    from eranshahr.systems.clearing import LAND_WORK_SHARE

                    self.outputs = (*self.outputs, LAND_WORK_SHARE)
                if getattr(ip, "budget", None) is not None:  # docs/p7-ret.md
                    from eranshahr.systems.clearing import (
                        BUDGET_LEDGER,
                        CLEARED_BACK,
                        CLEARED_NEW,
                        CLEARING_LABOUR,
                        CLEARING_SHARE,
                        CLEARING_WANTED,
                        LAND_SPLIT,
                    )

                    self.outputs = (*self.outputs, CLEARING_LABOUR, CLEARING_SHARE,
                                    CLEARING_WANTED, CLEARED_NEW, CLEARED_BACK, LAND_SPLIT,
                                    BUDGET_LEDGER)  # fmt: skip
                if (
                    getattr(ip, "clearing", None) is not None
                    or getattr(ip, "easy", None) is not None
                    or getattr(ip, "budget", None) is not None
                ):
                    from eranshahr.systems.knowledge import KNOWN_TOOLS

                    self.optional = (*self.optional, KNOWN_TOOLS)
        if self.params.seasons is not None:  # docs/p7-cap.md §2k
            self.outputs = (*self.outputs, SUMMER_SHARES)
        self.step = 1.0
        self.land_computed: list[float] = []
        """Times the land potential was computed (not taken from the last computation)."""
        self._land_memo: _LandMemo | None = None
        self._full_memo: _LandMemo | None = None  # the intensity's land on all arable
        self._whole = False  # docs/p7-acct.md: the next land() in whole-land mode
        self._last_parts: Any = None
        self._parts_out: Any = None
        self._full_parts: Any = None
        self._people: Any = None  # docs/p7-acct.md: the nodes with farm persons
        self._gentle: NDArray[np.float64] = np.ones(0)  # the intensity over the land
        self._fallow_out: dict[str, NDArray[np.float64]] | None = None  # docs/p7-burn.md
        self._infield_diag: dict[str, NDArray[np.float64]] | None = None  # docs/p7-theta.md
        self._omega: NDArray[np.float64] = np.ones(0)
        # docs/p7-swidA.md (all unused while its options are off)
        self._swida = False
        self._free_land: Any = None
        self._iron: Any = None
        self._labour_factor: Any = None
        self._n_land: Any = None
        self._settle_workers: Any = None
        self._a_prev: Any = None
        self._h_crop: Any = None
        self._wet: Any = None
        self._territory: Any = None
        self._cost_band: Any = None
        self._used_share: Any = None
        self._seed_rows: Any = None
        self._system_act: Any = None
        self._nu_settle: Any = None
        # docs/p7-ret.md (unused while the budget is off)
        self._budget: Any = None
        self._entry_prev: Any = None
        self.entry_record: dict[int, Any] = {}
        self.entry_herd_record: dict[int, Any] = {}  # docs/p7-rep.md R3: the herd decisions
        self._herd_lam: Any = None
        self.entry_log: list[dict[str, Any]] = []
        self._split: Any = None
        self._h_clear: Any = None
        self._budget_burn: dict[str, NDArray[np.float64]] | None = None
        self._budget_stock: dict[str, NDArray[np.float64]] | None = None
        self._crop_days: Any = None
        self._cult_cap: Any = None
        self._season_idle: Any = None
        self._land_extra: dict[str, Any] | None = None
        self._capacity: NDArray[np.float64] | None = None
        self._k_food: NDArray[np.float64] | None = None
        self._neighbours: Any = None

    @property
    def table(self) -> tuple[Livelihood, ...]:
        """The livelihood table (plugin names resolved), cached per parameters."""
        key = id(self.params)
        memo = self.__dict__.get("_table")
        if memo is None or memo[0] != key or memo[1] is not self.params:
            memo = (key, self.params, resolve_table(tuple(self.params.livelihoods)))
            self.__dict__["_table"] = memo
        out: tuple[Livelihood, ...] = memo[2]
        return out

    @property
    def names(self) -> tuple[str, ...]:
        """The livelihood names, in table order."""
        return tuple(lv.name for lv in self.table)

    def _column(self, override: Any, attr: str) -> list[Any]:
        """A column of the table, or its override (checked for length)."""
        k = len(self.table)
        if override is None:
            return [getattr(lv, attr) for lv in self.table]
        values = list(override)
        if len(values) != k:
            raise ValueError(f"need {k} values of {attr} (one per livelihood), got {len(values)}")
        return values

    @property
    def deductions(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """``(1 / r_k, f_k, l_k)``: seed, fodder and loss shares of the average gross
        harvest (table order)."""
        p = self.params
        k = len(self.table)
        try:
            r = np.array(self._column(p.seed_ratio, "seed_ratio"), dtype=np.float64)
            f = np.array(self._column(p.fodder_share, "fodder_share"), dtype=np.float64)
            loss = np.array(
                self._column(p.post_harvest_loss, "post_harvest_loss"), dtype=np.float64
            )
        except ValueError as exc:
            raise ValueError(f"need {k} seed ratios, fodder shares and losses") from exc
        if np.any(r <= 1) or np.any(f < 0) or np.any(loss < 0) or np.any(loss >= 1):
            raise ValueError("need seed ratios > 1, fodder >= 0 and losses in [0, 1)")
        seed = 1.0 / r
        if np.any(seed + f + loss >= 1):
            raise ValueError("seed, fodder and losses take the whole harvest")
        return seed, f, loss

    @property
    def net_share(self) -> NDArray[np.float64]:
        """``nu_k = 1 - 1/r_k - f_k - l_k``: the net share of an average gross harvest."""
        seed, f, loss = self.deductions
        out: NDArray[np.float64] = 1.0 - seed - f - loss
        return out

    @property
    def rates(self) -> NDArray[np.float64] | None:
        """``r_k = 1 / T_k`` (per year, table order), ``None`` without transitions
        (``reallocate_each_year``)."""
        if self.params.reallocate_each_year:
            return None
        k = len(self.table)
        years = self._column(self.params.transition_years, "transition_years")
        t = np.array([float(param(x)) for x in years], dtype=np.float64)
        if t.shape != (k,) or not np.all(t > 0):
            raise ValueError(f"need {k} positive transition_years, got {t}")
        out: NDArray[np.float64] = 1.0 / t
        return out

    @property
    def alpha(self) -> NDArray[np.float64]:
        k = len(self.table)
        values = self._column(self.params.elasticity, "elasticity")
        a = np.array([float(param(x)) for x in values], dtype=np.float64)
        if a.shape != (k,) or not np.all((a > 0) & (a < 1)):
            raise ValueError(f"need {k} elasticities in (0, 1), got {a}")
        return a

    @property
    def intensity_cap(self) -> NDArray[np.float64] | None:
        """``(K,)``: :attr:`ProductionParams.intensity_cap` at the crop livelihoods, ``inf``
        elsewhere; ``None`` when off."""
        x = self.params.intensity_cap
        if x is None:
            return None
        v = float(param(x))
        if not v > 0:
            raise ValueError(f"intensity_cap must be positive, got {v}")
        out: NDArray[np.float64] = np.array(
            [v if lv.labour_days is not None else np.inf for lv in self.table], dtype=np.float64
        )
        return out

    @property
    def labour_cap(self) -> NDArray[np.float64] | None:
        """``(K,)``: :attr:`ProductionParams.labour_cap` (``b/q``) by livelihood, ``inf`` for
        the livelihoods it does not name; ``None`` when off."""
        x = self.params.labour_cap
        if x is None:
            return None
        names = self.names
        bad = set(x) - set(names)
        if bad:
            raise ValueError(f"labour_cap names unknown livelihoods: {sorted(bad)}")
        if any(not float(v) > 0 for v in x.values()):
            raise ValueError(f"labour_cap ratios must be positive, got {dict(x)}")
        if self.params.intensity_cap is not None:
            raise ValueError("labour_cap and intensity_cap do not combine")
        out: NDArray[np.float64] = np.array(
            [float(x[nm]) if nm in x else np.inf for nm in names], dtype=np.float64
        )
        return out

    @property
    def labour_days(self) -> NDArray[np.float64]:
        """``ℓ_k`` per livelihood (table order; NaN where the potential gives the
        reference labour)."""
        crops = [i for i, lv in enumerate(self.table) if lv.labour_days is not None]
        out = np.full(len(self.table), np.nan)
        days = self.params.labour_days
        values: list[Any]
        if days is None:
            values = [self.table[i].labour_days for i in crops]
        else:
            values = list(days)
            if len(values) != len(crops):
                raise ValueError(f"need {len(crops)} positive labour_days, got {values}")
        d = np.asarray([float(param(x)) for x in values if x is not None], dtype=np.float64)
        if np.any(d <= 0):
            raise ValueError(f"need {len(crops)} positive labour_days, got {d}")
        out[crops] = d
        return out

    def _land_use(self, ctx: SystemContext) -> tuple[Sample, Sample]:
        year = self.params.land_use_year
        t = ctx.t0 if year is None else float(year)
        return ctx.sample(CROPLAND_FRACTION.name, t), ctx.sample(IRRIGATED_FRACTION.name, t)

    def _terrain(self, ctx: SystemContext) -> tuple[NDArray[np.intp], DrainageLevels, Any]:
        """Receivers, their drainage levels and node slopes of the elevation at ``t0``."""
        mesh = ctx.mesh

        def make() -> tuple[NDArray[np.intp], DrainageLevels, Any]:
            from eranshahr.mesh.fields import MeshField
            from eranshahr.space.cost import node_slopes

            if not ctx.has_layer(ELEVATION.name):
                n = mesh.n_nodes
                rec = np.full(n, -1, np.intp)
                return rec, drainage_levels(rec), np.zeros(n)
            z = np.asarray(ctx.values(ELEVATION.name, ctx.t0), dtype=np.float64)
            rec = downslope(mesh, z)
            return rec, drainage_levels(rec), node_slopes(MeshField(mesh, z))

        elevation = ctx.world.layers.get(ELEVATION.name)
        out: tuple[NDArray[np.intp], DrainageLevels, Any] = cached(
            mesh, ("terrain", ctx.t0), make, deps=(elevation,)
        )
        return out

    def _basins(self, ctx: SystemContext) -> Any:
        """Elevation, terminal node and basin area (m²) per node, and the interior mask
        (not on the domain edge), cached per mesh and elevation layer."""
        mesh = ctx.mesh

        def make() -> Any:
            n = mesh.n_nodes
            interior = np.ones(n, dtype=bool)
            interior[np.asarray(mesh.boundary_nodes, dtype=np.intp)] = False
            if not ctx.has_layer(ELEVATION.name):
                return np.zeros(n), np.arange(n, dtype=np.intp), np.zeros(n), interior
            rec, _, _ = self._terrain(ctx)
            z = np.asarray(ctx.values(ELEVATION.name, ctx.t0), dtype=np.float64)
            term, basin = closed_basins(rec, np.asarray(ctx.mass, dtype=np.float64))
            return z, term, basin, interior

        elevation = ctx.world.layers.get(ELEVATION.name)
        return cached(mesh, ("basins", ctx.t0), make, deps=(elevation,))

    def _summer_ranges(self, ctx: SystemContext, summer: NDArray[np.bool_]) -> NDArray[np.intp]:
        """:func:`summer_ranges` on the routing graph, cached per graph and mask."""
        n = ctx.mesh.n_nodes
        if not summer.any():
            return np.full(n, -1, dtype=np.intp)
        graph = ctx.graph
        reach = param(self.params.transhumance_range)

        def make() -> NDArray[np.intp]:
            return summer_ranges(np.asarray(ctx.mesh.edges), summer, graph.to_csgraph(), reach)

        key = ("summer_ranges", reach, hashlib.sha1(np.packbits(summer).tobytes()).hexdigest())
        out: NDArray[np.intp] = cached(graph, key, make)
        return out

    def _fish_area(self, ctx: SystemContext, land: NDArray[np.float64]) -> Any:
        """Per node: water area (m²) landed there, split shelf / deep, and the river
        channel area (m²), cached per world."""
        p = self.params
        mesh = ctx.mesh
        mass = ctx.mass
        n = mesh.n_nodes

        def make() -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
            shelf, deep, river = np.zeros(n), np.zeros(n), np.zeros(n)
            depth = (
                np.asarray(ctx.values(WATER_DEPTH.name), dtype=np.float64)
                if ctx.has_layer(WATER_DEPTH.name)
                else np.zeros(n)
            )
            prod = (
                np.clip(np.asarray(ctx.values(FISH_PRODUCTIVITY), dtype=np.float64), 0.0, None)
                if ctx.has_layer(FISH_PRODUCTIVITY)
                else np.ones(n)
            )
            water = (1.0 - land) * mass * prod
            landing = np.flatnonzero(land >= 0.5)
            wet = np.flatnonzero(water > 0)
            if len(landing) and len(wet):
                d, k = cKDTree(mesh.positions[landing]).query(mesh.positions[wet])
                ok = d <= param(p.fish_range)
                dst = landing[k[ok]]
                src = wet[ok]
                on_shelf = depth[src] <= param(p.shelf_depth)
                np.add.at(shelf, dst[on_shelf], water[src][on_shelf])
                np.add.at(deep, dst[~on_shelf], water[src][~on_shelf])
            rivers: Any = ctx.world.features.get(p.rivers)
            if rivers is not None and len(getattr(rivers, "ids", ())) > 0:
                tree = cKDTree(mesh.xy)
                for e in rivers.ids:
                    pts, s = rivers.centreline(e)
                    if len(s) < 2:
                        continue
                    mid = 0.5 * (pts[1:] + pts[:-1])
                    ds = np.diff(s)
                    w = rivers.width(e, 0.5 * (s[1:] + s[:-1]))
                    _, k = tree.query(mid)
                    np.add.at(river, k, w * ds)
            return shelf, deep, river

        key = ("fish", ctx.t0, param(p.fish_range), param(p.shelf_depth), p.rivers)
        out: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] = cached(
            ctx.world, key, make
        )
        return out

    def land(
        self,
        ctx: SystemContext,
        cropland: NDArray[np.float64] | None = None,
        water_base: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], Harvest, NodalProvenance]:
        """Land potential ``Λ`` (kg/yr) and reference labour ``H°`` (persons), ``(K, N)``
        in table order, the harvest drivers (no noise yet) and the provenance. The
        potential is taken from its last computation while the precipitation and
        temperature have changed by at most ``land_change`` (:meth:`land_drift`) and the
        other inputs (land use, land fraction, irrigation supply, soil, tech, the world
        and, with transhumance, the routing graph) not at all; the samples and their
        provenance are this year's. ``cropland`` (P7, :attr:`ProductionParams.cropland`):
        the cropland share per node in place of the ``cropland_fraction`` layer;
        ``water_base``: the land the watered shares are shares of (``None``: the cropland)."""
        p = self.params
        n = ctx.mesh.n_nodes
        if cropland is None:
            crop, irr = self._land_use(ctx)
        else:  # P7: the cropland of the farm labour (a model value), not the layer
            crop = Sample.uniform(
                np.asarray(cropland, dtype=np.float64), _model_origin(f"{self.name}.cropland")
            )
            year = p.land_use_year
            irr = ctx.sample(IRRIGATED_FRACTION.name, ctx.t0 if year is None else float(year))
        samples: dict[str, Sample] = {
            TEMPERATURE.name: ctx.sample(TEMPERATURE.name),
            PRECIPITATION.name: ctx.sample(PRECIPITATION.name),
            CROPLAND_FRACTION.name: crop,
            IRRIGATED_FRACTION.name: irr,
        }
        for name in (IRRIGATION_SUPPLY.name, SOIL_FERTILITY.name, LAND_FRACTION.name):
            if ctx.has_layer(name):
                samples[name] = ctx.sample(name)
        tech = np.ones(n)
        m = membership(ctx, p.polities)
        if m is not None:
            tech = np.asarray(m.node_property("tech"), dtype=np.float64)
        digest = hashlib.sha1(repr((ctx.t0, sorted(samples))).encode())
        for name in sorted(samples):
            if name not in (TEMPERATURE.name, PRECIPITATION.name):
                digest.update(np.ascontiguousarray(samples[name].values, dtype=np.float64))
        digest.update(np.ascontiguousarray(tech))
        known = None
        if p.crop_knowledge:
            if KNOWN_CROPS not in ctx.state:
                raise ValueError("crop_knowledge needs the crop knowledge system (known_crops)")
            known = ctx.state[KNOWN_CROPS]
            digest.update(repr(known.keys).encode())
            digest.update(np.ascontiguousarray(known.known))
        if water_base is not None:
            digest.update(np.ascontiguousarray(water_base, dtype=np.float64))
        if self._land_extra is not None:  # docs/p7-swidA.md
            for name in sorted(self._land_extra):
                digest.update(name.encode())
                digest.update(np.ascontiguousarray(self._land_extra[name], dtype=np.float64))
        if self._whole:  # docs/p7-acct.md
            digest.update(b"whole_land")
        ramp = getattr(p.world, "yield_ramp", None)
        if ramp is not None:  # docs/p7-yield.md: y_i(t) changes the yields with the year
            from eranshahr.systems.livelihoods_world import ramp_factor

            digest.update(
                repr(sorted((k, ramp_factor(ramp, k, ctx.t)) for k in ramp.points)).encode()
            )
        key = digest.hexdigest()
        prc = np.asarray(samples[PRECIPITATION.name].values, dtype=np.float64)
        tmp = np.asarray(samples[TEMPERATURE.name].values, dtype=np.float64)
        ice = self._ice(ctx)
        memo = self._land_memo
        if (
            p.land_change is None
            or memo is None
            or memo.key != key
            or not memo.world.holds(ctx.world)
            or not memo.mesh.holds(ctx.mesh)
            or (memo.graph is not None and memo.graph is not ctx.graph)
            or self.land_drift(memo.precipitation, memo.temperature, prc, tmp) > p.land_change
            or (ice is not None and _ice_drift(memo.ice, ice) > p.land_change)
        ):
            lam, ref, harvest, uses_graph = self._potentials(
                ctx, samples, tech, known, ice, water_base
            )
            parts = self._parts_out
            memo = _LandMemo(
                key,
                Pin(ctx.world),
                Pin(ctx.mesh),
                prc,
                tmp,
                lam,
                ref,
                harvest,
                ctx.graph if uses_graph else None,
                ice,
                parts,
            )
            self._land_memo = memo
            self.land_computed.append(ctx.t)
        prov = NodalProvenance.uniform(n, _model_origin(self.name))
        for smp in samples.values():
            prov = with_assumptions_of(prov, NodalProvenance.of_sample(smp))
        harvest = dataclasses.replace(memo.harvest, samples=samples)
        self._last_parts = memo.parts
        return memo.potential, memo.reference, harvest, prov

    def land_drift(
        self,
        precipitation0: NDArray[np.float64],
        temperature0: NDArray[np.float64],
        precipitation: NDArray[np.float64],
        temperature: NDArray[np.float64],
    ) -> float:
        """How far the climate has moved since the land potential was computed: the
        largest ``|ΔP| / 150 mm`` and ``|ΔT| / 3 °C`` over the nodes, the changes over the
        widths of the narrowest precipitation and temperature ramps of the potentials
        (the usable share of the forage, 50-200 mm; the date climate, 21-24 °C): a
        tolerance bounds the change of every ramp to that share of its range."""
        dp = np.abs(np.asarray(precipitation, dtype=np.float64) - precipitation0)
        dt = np.abs(np.asarray(temperature, dtype=np.float64) - temperature0)
        return float(
            max(dp.max(initial=0.0) / LAND_PRECIP_SCALE, dt.max(initial=0.0) / LAND_TEMP_SCALE)
        )

    def _ice(self, ctx: SystemContext) -> NDArray[np.float64] | None:
        """The ice share at the nodes (:attr:`ProductionParams.ice_layer`; ``None``: off or
        no such layer)."""
        name = self.params.ice_layer
        if name is None or not ctx.has_layer(name):
            return None
        v = np.asarray(ctx.values(name), dtype=np.float64)
        out: NDArray[np.float64] = np.clip(np.nan_to_num(v), 0.0, 1.0)
        return out

    def _potentials(
        self,
        ctx: SystemContext,
        samples: Mapping[str, Sample],
        tech: NDArray[np.float64],
        known: Any = None,
        ice: NDArray[np.float64] | None = None,
        water_base: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], Harvest, bool]:
        """:meth:`land` computed from the samples: ``Λ``, ``H°`` (``(K, N)``, table order),
        the harvest drivers (without samples) and whether the routing graph was used
        (transhumance): each livelihood's potential on one shared
        :class:`~eranshahr.systems.livelihoods.LandContext`."""
        p = self.params
        n = ctx.mesh.n_nodes
        env = LandContext(self, ctx, samples, tech)
        if known is not None:  # P7-4: the crop knowledge replaces the availability layers
            env.extra["known"] = known
        if water_base is not None:  # P7 cropland, water="arable"
            env.extra["water_base"] = water_base
        if self._land_extra is not None:  # docs/p7-swidA.md
            env.extra.update(self._land_extra)
        self._parts_out = None
        if self._whole:  # docs/p7-acct.md: each crop on all of its land, by land class
            from eranshahr.systems.livelihoods_world import LAND_PARTS, WHOLE_LAND

            env.extra[WHOLE_LAND] = True
            env.extra[LAND_PARTS] = {}
        table = self.table
        days = self.labour_days
        work = param(p.work_days)
        lam = np.zeros((len(table), n))
        ref = np.zeros((len(table), n))
        for k, lv in enumerate(table):
            lam_k, x = lv.potential(env)
            lam[k] = lam_k
            ref[k] = x * days[k] / (1e4 * work) if lv.labour_days is not None else x
        if env.global_rules:  # where people lived at all (livelihoods_world)
            inhabited = env.world.avail(env.world.p.inhabited)
            lam *= inhabited
            ref *= inhabited
            if self._whole:
                from eranshahr.systems.livelihoods_world import LAND_PARTS

                self._parts_out = {
                    nm: [(c, lm * inhabited, ar * inhabited) for c, lm, ar in rows]
                    for nm, rows in env.extra[LAND_PARTS].items()
                }
        elif self._whole:
            from eranshahr.systems.livelihoods_world import LAND_PARTS

            self._parts_out = dict(env.extra.get(LAND_PARTS, {}))
        if ice is not None:  # P7-3: the ice-covered land grows no crops nor herds
            free = 1.0 - ice
            exempt = set(p.ice_exempt)
            if p.cropland is not None:  # P7: the cropland is already off the ice
                exempt |= {lv.name for lv in table if lv.labour_days is not None}
            for k, lv in enumerate(table):
                if lv.name not in exempt:
                    lam[k] *= free
                    ref[k] *= free
        for arr in (lam, ref):
            arr.setflags(write=False)
        harvest = Harvest(env.f_t, env.f_w, env.iota, np.ones(n), {}, env.gamma, env.chi)
        return lam, ref, harvest, env.uses_graph

    # -- people -----------------------------------------------------------------------

    def towns(self, ctx: SystemContext) -> tuple[Any, NDArray[np.float64], NDArray[np.float64]]:
        """City ids, the curated (prior) populations ``U_c`` of the cities standing at
        ``t`` and the ``(C, N)`` room for city dwellers: ``U_c w_ci / A_c`` with ``w_ci``
        the exact cut weights of the city's extent (its area in node ``i``'s share)."""
        cities = ctx.world.features.get(self.params.cities)
        n = ctx.mesh.n_nodes
        if cities is None or not getattr(cities, "ids", ()):
            return (), np.zeros(0), np.zeros((0, n))
        ids = tuple(cities.ids)
        u = np.zeros(len(ids))
        for k, f in enumerate(ids):
            props = cities.properties(f)
            active = (
                float(props.get("founded", -np.inf))
                <= ctx.t
                < float(props.get("abandoned", np.inf))
            )
            u[k] = float(props.get("population", 0.0)) if active else 0.0

        def make() -> NDArray[np.float64]:
            from eranshahr.features.cut import cut_matrix

            if hasattr(cities, "node_shares"):  # point sites (global): at their node
                w = np.asarray(cities.node_shares(ctx.mesh), dtype=np.float64)
            else:
                w = cut_matrix(ctx.mesh, [cities.geometry(f) for f in ids]).toarray()
            area = w.sum(axis=1, keepdims=True)
            out: NDArray[np.float64] = np.where(area > 0, w / np.maximum(area, 1e-300), 0.0)
            return out

        share = cached(ctx.mesh, ("city_extents",), make, deps=(cities,))
        return ids, u, u[:, None] * share

    def urban(
        self, ctx: SystemContext, pop: NDArray[np.float64]
    ) -> tuple[Any, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """City ids, the room per node ``Ū`` (``(N,)``), the city dwellers ``L = min(P,
        Ū)`` per node and, per city, its dwellers at each node (``(C, N)``): the people at
        the nodes of a city's extent live in it, up to its curated size (the prior);
        a city grows or shrinks with the people there."""
        ids, _, room = self.towns(ctx)
        n = len(pop)
        if not len(ids):
            return ids, np.zeros(n), np.zeros(n), np.zeros((0, n))
        cap = room.sum(axis=0)
        dwellers = np.minimum(pop, cap)
        frac = np.where(cap > 0, room / np.maximum(cap, 1e-300), 0.0)
        return ids, cap, dwellers, frac * dwellers[None, :]

    def _supply_costs(self, ctx: SystemContext, cities: Any) -> tuple[Any, NDArray[np.intp], Any]:
        """City ids, city nodes, and ``(C, N)`` route costs from each mesh node to each
        city (cached per routing graph)."""
        graph = ctx.graph
        limit = 8.0 * param(self.params.supply_scale)

        def make() -> tuple[Any, NDArray[np.intp], Any]:
            ids = tuple(cities.ids)
            if not ids:
                return ids, np.zeros(0, np.intp), np.zeros((0, ctx.mesh.n_nodes))
            if hasattr(cities, "nodes"):  # point sites (global): their nodes
                nodes = np.asarray(cities.nodes(ctx.mesh), dtype=np.intp)
            else:
                pts = np.array(
                    [
                        shapely.get_coordinates(cities.geometry(f).representative_point())[0]
                        for f in ids
                    ]
                ).reshape(-1, 2)
                nodes = graph.nearest_nodes(pts)
            back = scipy.sparse.csr_matrix(graph.to_csgraph().T)
            dist = scipy.sparse.csgraph.dijkstra(back, directed=True, indices=nodes, limit=limit)
            return ids, nodes.astype(np.intp), np.asarray(dist)[:, : ctx.mesh.n_nodes]

        out: tuple[Any, NDArray[np.intp], Any] = cached(
            graph, ("supply", limit), make, deps=(cities,)
        )
        return out

    def provision(
        self, ctx: SystemContext, rent: NDArray[np.float64], demand: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Exports per node (kg), imports per city (kg) and the ``(C, N)`` flows, for the
        ``rent`` collected per node and each city's ``demand`` (kg; module docstring)."""
        p = self.params
        n = len(rent)
        cities = ctx.world.features.get(p.cities)
        if cities is None or not getattr(cities, "ids", ()) or not len(demand):
            return np.zeros(n), np.zeros(len(demand)), np.zeros((len(demand), n))
        a = self._access(ctx, cities)
        pull = demand[:, None] * a
        tot = pull.sum(axis=0)
        split = np.where(tot > 0, pull / np.where(tot > 0, tot, 1.0), 0.0)
        offer = np.clip(rent, 0.0, None)[None, :] * a * split
        offered = offer.sum(axis=1)
        taken = np.minimum(demand, offered)
        scale = np.where(offered > 0, taken / np.where(offered > 0, offered, 1.0), 0.0)
        flow = offer * scale[:, None]
        return flow.sum(axis=0), taken, flow

    def _access(self, ctx: SystemContext, cities: Any) -> NDArray[np.float64]:
        """``(C, N)`` accessibility ``a_ic = exp(-c_ic / λ_g)`` (0 beyond the cut-off),
        cached per routing graph."""
        _, _, cost = self._supply_costs(ctx, cities)
        lam_g = param(self.params.supply_scale)

        def make() -> NDArray[np.float64]:
            with np.errstate(over="ignore", invalid="ignore"):
                out: NDArray[np.float64] = np.where(np.isfinite(cost), np.exp(-cost / lam_g), 0.0)
            return out

        # accessibility per routing graph (the costs are cached on it)
        a: NDArray[np.float64] = cached(ctx.graph, ("supply_access", lam_g), make, deps=(cities,))
        return a

    def elite_grain(
        self,
        ctx: SystemContext,
        grain: NDArray[np.float64],
        dwellers_of: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Where the ruling households eat the state's ``grain`` (``state_grain =
        "elite"``, ``docs/global.md`` §4.4): the share ``r_i = Σ_c a_ic D_c a_ic / Σ_c' D_c'
        a_ic'`` of node ``i``'s grain goes to the cities by the provisioning accessibility
        (``D_c`` the city's dwellers: the elite live in proportion to a city's size), split
        over each city's nodes by its dwellers there; the rest is eaten where it was
        raised. Returns the grain eaten locally and that arriving from elsewhere (kg per
        node), and ``r``. No kg is made or lost."""
        n = len(grain)
        cities = ctx.world.features.get(self.params.cities)
        size = dwellers_of.sum(axis=1) if len(dwellers_of) else np.zeros(0)
        if cities is None or not getattr(cities, "ids", ()) or not np.any(size > 0):
            return grain.copy(), np.zeros(n), np.zeros(n)
        a = self._access(ctx, cities)
        pull = size[:, None] * a
        tot = pull.sum(axis=0)
        split = np.where(tot > 0, pull / np.where(tot > 0, tot, 1.0), 0.0)
        w = a * split  # (C, N): the share of a node's grain each city gets
        reach = w.sum(axis=0)
        to_city = w @ np.clip(grain, 0.0, None)
        at = np.where(size[:, None] > 0, dwellers_of / np.where(size > 0, size, 1.0)[:, None], 0.0)
        arrived = at.T @ to_city
        return grain * (1.0 - reach), arrived, reach

    # -- the year -----------------------------------------------------------------------

    def _harvest_factor(self, ctx: SystemContext) -> NDArray[np.float64]:
        sd = param(self.params.harvest_sd)
        n = ctx.mesh.n_nodes
        if sd <= 0:
            return np.ones(n)
        cell = param(self.params.harvest_cell)

        def make() -> tuple[int, NDArray[np.intp]]:
            mesh = ctx.mesh
            if mesh.is_sphere and mesh.chart is None:
                ij = sphere_cells(mesh.nodes, cell, mesh.radius)
            else:
                ij = np.floor(mesh.xy / cell).astype(np.int64)
            keys, inverse = np.unique(ij, axis=0, return_inverse=True)
            return len(keys), np.asarray(inverse, dtype=np.intp).reshape(-1)

        n_cells, inverse = cached(ctx.mesh, ("harvest_cells", cell), make)
        z = ctx.rng.standard_normal(n_cells)
        eps = np.exp(sd * z - 0.5 * sd * sd)
        out: NDArray[np.float64] = eps[inverse]
        return out

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        self.land_computed = []
        self._land_memo = None
        self._full_memo = None
        self._capacity = None
        self._k_food = None
        return {}

    def _transition_groups(self, ctx: SystemContext) -> NDArray[np.intp] | None:
        """The node groups of :attr:`ProductionParams.transition_groups` (``None`` when off)."""
        if not self.params.transition_groups:
            return None
        return np.asarray(ctx.world.data["transition_groups"], dtype=np.intp)

    def _active(self, ctx: SystemContext, pop: NDArray[np.float64]) -> NDArray[np.intp] | None:
        """The active nodes (:attr:`ProductionParams.active_nodes`), or ``None`` for all."""
        if not self.params.active_nodes:
            return None
        cities = ctx.world.features.get(self.params.cities)
        if cities is not None and len(getattr(cities, "ids", ())) > 0:
            raise ValueError("active_nodes needs a world without cities")
        if (
            self._k_food is None
            or len(self._k_food) != len(pop)
            or (self.land_computed and self.land_computed[-1] == ctx.t)
        ):
            return None
        if self._neighbours is None:
            e = np.asarray(ctx.mesh.edges, dtype=np.intp)
            n = len(pop)
            self._neighbours = scipy.sparse.coo_matrix(
                (np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                shape=(n, n),
            ).tocsr()
        live = (pop > 0).astype(np.float64)
        out: NDArray[np.intp] = np.flatnonzero((live + self._neighbours @ live) > 0).astype(np.intp)
        return None if len(out) == len(pop) else out

    def _shares(
        self,
        ctx: SystemContext,
        lam: NDArray[np.float64],
        ref: NDArray[np.float64],
        alpha: NDArray[np.float64],
        farm: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """This year's labour shares ``(K, N)``: the state's, or at the first run the
        equal-marginal-product allocation (of at least one person's labour)."""
        if LABOUR_SHARES in ctx.state:
            s = np.asarray(ctx.state[LABOUR_SHARES], dtype=np.float64)
            if s.shape != (len(farm), len(self.table)):
                raise ValueError(
                    f"{LABOUR_SHARES} has shape {s.shape}, need {(len(farm), len(self.table))}"
                )
            return s.T
        h = np.maximum(farm, 1.0)
        ratio = self.labour_cap
        low = None if ratio is None else low_cap(lam, ref, ratio)
        labour, _ = allocate(lam, ref, alpha, h, low=low)
        out: NDArray[np.float64] = labour / h[None, :]
        return out

    def _capacity_due(self, ctx: SystemContext) -> bool:
        every = self.params.capacity_interval
        if self._capacity is None or abs(ctx.t - ctx.t0) < 1e-6:
            return True
        if every is None:
            return False
        if every <= 0:
            return True
        k = (ctx.t - ctx.t0) / every
        return abs(k - round(k)) * every < 1e-6

    def _cropland(
        self, ctx: SystemContext
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """P7 (:attr:`ProductionParams.cropland`, :mod:`eranshahr.systems.cropland`): the
        cropland the potential reads (the worked cropland or the seed, whichever is
        larger), the worked cropland (state ``cropland``) and the arable share, from the
        population and labour shares at the start of the year."""
        from eranshahr.systems.cropland import (
            CROPLAND,
            CroplandParams,
            arable_fraction,
            area_per_person,
            crop_keys,
            cropland_step,
            seed_mask,
            worked_area,
        )

        p = self.params
        cp = p.cropland
        if not isinstance(cp, CroplandParams):
            raise TypeError(f"cropland must be a CroplandParams, got {type(cp).__name__}")
        n = ctx.mesh.n_nodes
        k = len(self.table)
        mass = np.asarray(ctx.mass, dtype=np.float64)
        pop = np.clip(np.asarray(ctx.state[POPULATION], dtype=np.float64), 0.0, None)
        sigma = param(p.rural_nonfarm)
        _, _, dwellers, _ = self.urban(ctx, pop)
        farm = param(p.town_farmers) * dwellers + (1.0 - sigma) * (pop - dwellers)
        if LABOUR_SHARES in ctx.state:
            shares = np.asarray(ctx.state[LABOUR_SHARES], dtype=np.float64)
            if shares.shape != (n, k):
                raise ValueError(f"{LABOUR_SHARES} has shape {shares.shape}, need {(n, k)}")
        else:  # the first year: nobody farms yet (the allocation starts on the seed)
            shares = np.zeros((n, k))
        per_person = area_per_person(self.labour_days, param(p.work_days))
        land = (
            np.asarray(ctx.values(LAND_FRACTION.name), dtype=np.float64)
            if ctx.has_layer(LAND_FRACTION.name)
            else np.ones(n)
        )
        gentle = None
        if cp.slope_layer is not None and ctx.has_layer(cp.slope_layer):
            gentle = np.asarray(ctx.values(cp.slope_layer), dtype=np.float64)
        arable = arable_fraction(land, self._ice(ctx), gentle)
        if cp.arable_scale is not None:  # diagnostic (docs/p7-cap.md)
            scale = float(param(cp.arable_scale))
            if not 0 < scale <= 1:
                raise ValueError(f"arable_scale must be in (0, 1], got {scale}")
            arable = arable * scale
        if cp.intensity is not None:  # the potential on all of Ω (split later)
            if cp.intensity.over == "land":  # Ω: the ice-free land; the gentle share kept
                self._gentle = np.ones(n) if gentle is None else np.clip(
                    np.nan_to_num(gentle, nan=1.0), 0.0, 1.0)  # fmt: skip
                free = arable_fraction(land, self._ice(ctx), None)
                self._free_land = free
                if getattr(cp, "non_farm", None) is not None:  # docs/p7-swidA.md
                    nw, nwet, nsalt = self._non_farm_shares(ctx)
                    free = free * np.clip(1.0 - nw - nwet - nsalt, 0.0, 1.0)
                return free, free, free
            return arable, arable, arable
        safe = np.where(mass > 0, mass, 1.0)
        target = np.where(
            mass > 0, np.minimum(worked_area(shares, farm, per_person) / safe, arable), 0.0
        )
        prev = np.asarray(ctx.state[CROPLAND], dtype=np.float64) if CROPLAND in ctx.state else None
        if cp.stock is None:
            worked = np.minimum(
                cropland_step(
                    prev, target, param(cp.clearing_years), param(cp.abandon_years), ctx.dt
                ),
                arable,
            )
        else:  # the owner's candidate (docs/p7-cap.md §5): a stock with upkeep
            from eranshahr.systems.cropland import stock_step

            crops = per_person > 0
            density = np.where(mass > 0, shares[:, crops].sum(axis=1) * farm / (safe / 1e6), 0.0)
            sp = cp.stock
            worked = np.minimum(
                stock_step(
                    prev,
                    density,
                    float(param(sp.efficiency)),
                    float(param(sp.upkeep)),
                    float(param(sp.reversion)),
                    ctx.dt,
                ),
                arable,
            )
        known = None
        if p.crop_knowledge:  # the seed where a crop is known (else everywhere)
            if KNOWN_CROPS not in ctx.state:
                raise ValueError("crop_knowledge needs the crop knowledge system (known_crops)")
            known = ctx.state[KNOWN_CROPS]
        seeded = seed_mask(known, crop_keys(self.table), n)
        seed = np.where(
            seeded & (mass > 0), np.minimum(self._seed_area(ctx, farm) / safe, arable), 0.0
        )
        used: NDArray[np.float64] = np.maximum(worked, seed)
        return used, worked, arable

    def _seed_area(self, ctx: SystemContext, farm: NDArray[np.float64]) -> Any:
        """The seed field target ``B`` (m², a scalar or ``(N,)``) of
        :attr:`~eranshahr.systems.cropland.CroplandParams.seed_rule`: ``seed_area`` (the
        default ``"fixed"``: the scalar, as before), times ``N_f / m`` with ``"settlements"``
        (``farm`` the farm persons at the start of the year), times the world's
        ``data["seed_scale"]`` where it has one (``docs/p7-returns-design.md`` §2.1-§2.2)."""
        cp = self.params.cropland
        out: Any = param(cp.seed_area)
        if getattr(cp, "seed_rule", "fixed") == "settlements":
            m = float(cp.intensity.infield.settlement)
            out = out * np.clip(np.asarray(farm, dtype=np.float64), 0.0, None) / m
        scale = ctx.world.data.get("seed_scale")
        if scale is not None:
            out = out * np.asarray(scale, dtype=np.float64)
        return out

    def _swida_land(self) -> bool:
        """``docs/p7-swidA.md``: whether the other livelihoods' land changes (non-farm land
        or the hunters on the fallow)."""
        cp = self.params.cropland
        return (
            cp is not None
            and cp.intensity is not None
            and (
                getattr(cp, "non_farm", None) is not None
                or getattr(cp.intensity, "forage_fallow", None) is not None
            )
        )

    def _other_land(
        self, ctx: SystemContext, crop_used: NDArray[np.float64]
    ) -> dict[str, NDArray[np.float64]]:
        """``docs/p7-swidA.md``: the land of the livelihoods other than the crops, shares of
        the node: ``lf_net = lf (1 - nu_w)`` with the non-farm land, and the hunters'
        ``lf_net - nu_s - P - (1 - w_F) F`` (``forage_fallow``) or ``lf_net - nu_s - c``."""
        from eranshahr.systems.fallow import CROPPED, FALLOW

        cp = self.params.cropland
        n = ctx.mesh.n_nodes
        lf = (
            np.clip(np.asarray(ctx.values(LAND_FRACTION.name), dtype=np.float64), 0.0, 1.0)
            if ctx.has_layer(LAND_FRACTION.name)
            else np.ones(n)
        )
        settle = np.zeros(n)
        if getattr(cp, "non_farm", None) is not None:
            nw, _nwet, _ns = self._non_farm_shares(ctx)
            lf = lf * (1.0 - nw)
            if self._nu_settle is not None:
                settle = self._nu_settle
        out: dict[str, NDArray[np.float64]] = {"lf_net": lf}
        w_f = getattr(cp.intensity, "forage_fallow", None)
        fb = self._fallow_out
        if w_f is not None:
            if fb is None or CROPPED not in fb:
                raise ValueError("forage_fallow needs the fallow")
            om = np.asarray(self._omega, dtype=np.float64)
            p_node = np.asarray(fb[CROPPED]).sum(axis=1) * om
            f_node = np.asarray(fb[FALLOW]).sum(axis=1) * om
            hunt = lf - settle - p_node - (1.0 - float(w_f)) * f_node
        else:
            hunt = lf - settle - np.asarray(crop_used, dtype=np.float64)
        out["hunt_land"] = np.clip(hunt, 0.0, 1.0)
        return out

    def _non_farm_shares(
        self, ctx: SystemContext
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """``nu_w``, ``nu_wet`` and ``nu_salt`` ``(N,)``: the node land's shares under lakes,
        wetland and salt pans (``docs/p7-swidA.md``; 0 where a layer is missing)."""
        nf = self.params.cropland.non_farm
        n = ctx.mesh.n_nodes
        out = []
        for name in (nf.water, nf.wet, nf.salt):
            if ctx.has_layer(name):
                v = np.asarray(ctx.values(name), dtype=np.float64)
                out.append(np.clip(np.nan_to_num(v), 0.0, 1.0))
            else:
                out.append(np.zeros(n))
        return out[0], out[1], out[2]

    def _swida_setup(
        self,
        ctx: SystemContext,
        lam: NDArray[np.float64],
        ref: NDArray[np.float64],
        gross: NDArray[np.float64],
        h: NDArray[np.float64],
        farm: NDArray[np.float64],
        workers: NDArray[np.float64],
        arable: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """``docs/p7-swidA.md``: the year's tools, land workers, non-farm land and easy
        land (``self._iron``, ``self._labour_factor``, ``self._n_land``, ``self._a_prev``,
        ``self._wet``, ``self._territory``, ``self._cost_band``); scales the crops'
        potentials ``lam``, ``ref``, ``gross`` (in place) to this year's dry land and
        returns ``Ω`` (the dry land plus the wetland paddy may use)."""
        from eranshahr.systems.clearing import CLEARING_SHARE, LAND_WORK_SHARE

        p = self.params
        cp = p.cropland
        ip = cp.intensity
        n = len(farm)
        crops = np.array([lv.labour_days is not None for lv in self.table])
        self._iron = None
        self._labour_factor = None
        self._n_land = np.zeros(n)
        self._a_prev = None
        self._h_crop = None
        self._wet = None
        self._territory = None
        self._cost_band = None
        self._used_share = np.zeros(n)
        self._seed_rows = None
        self._nu_settle = None
        clearing, easy = getattr(ip, "clearing", None), getattr(ip, "easy", None)
        if clearing is not None or easy is not None:
            from eranshahr.systems.knowledge import KNOWN_TOOLS

            iron = np.zeros(n, dtype=bool)
            if KNOWN_TOOLS in ctx.state:
                kt = ctx.state[KNOWN_TOOLS]
                keys = [getattr(clearing, "iron_key", "iron")]
                if clearing is not None and clearing.bronze_as_iron:
                    keys.append(clearing.bronze_key)
                for key in keys:
                    if key in kt.keys:
                        iron |= np.asarray(kt.known[:, kt.index(key)], dtype=bool)
            self._iron = iron
        ls = getattr(ip, "labour_split", None)
        if ls is not None:
            if ip.workers != "farm" or not getattr(ip, "land_once", False):
                raise ValueError("labour_split needs workers='farm' and land_once")
            h_crop = h[crops].sum(axis=0)
            a_prev = np.full(n, float(ls.initial))
            if LAND_WORK_SHARE in ctx.state:
                av = np.asarray(ctx.state[LAND_WORK_SHARE], dtype=np.float64)
                if av.shape == (n,):
                    a_prev = av
            q_prev = np.zeros(n)  # last year's clearing share of the land workers' days
            if CLEARING_SHARE in ctx.state:
                qv = np.asarray(ctx.state[CLEARING_SHARE], dtype=np.float64)
                if qv.shape == (n,):
                    q_prev = np.clip(qv, 0.0, 1.0)
            # the settlements are the crop workers' (H_crop / m), each with m a (1 - q)
            # land workers at upkeep (docs/p7-swidA.md, owner decision 2026-12-23)
            base = h_crop
            if ls.pioneer:  # at least one settlement where a crop is known
                from eranshahr.systems.cropland import crop_keys, seed_mask

                known = ctx.state[KNOWN_CROPS] if p.crop_knowledge else None
                knows = seed_mask(known, crop_keys(self.table), n)
                m_set = float(ip.infield.settlement)
                base = np.where(knows, np.maximum(h_crop, np.minimum(m_set, farm)), h_crop)
            n_a = a_prev * base
            self._settle_workers = base
            self._labour_factor = np.where(base > 0, a_prev * (1.0 - q_prev), 0.0)
            self._n_land = n_a
            self._a_prev = a_prev
            self._h_crop = h[crops]
        elif clearing is not None:
            raise ValueError("clearing needs labour_split")
        omega = arable
        nf = getattr(cp, "non_farm", None)
        if nf is not None:
            if not getattr(ip, "land_once", False) or ip.over != "land":
                raise ValueError("non_farm needs over='land' and land_once")
            mass = np.asarray(ctx.mass, dtype=np.float64)
            pop = np.clip(np.asarray(ctx.state[POPULATION], dtype=np.float64), 0.0, None)
            _nw, nwet, _ns = self._non_farm_shares(ctx)
            ice = self._ice(ctx)
            free_ice = 1.0 if ice is None else 1.0 - ice
            settle = np.where(mass > 0, pop * float(nf.settlement_m2) / np.where(
                mass > 0, mass, 1.0), 0.0) * free_ice  # fmt: skip
            self._nu_settle = settle
            dry = np.clip(arable - settle, 0.0, None)
            scale = np.where(arable > 0, dry / np.where(arable > 0, arable, 1.0), 0.0)
            lam[crops] *= scale[None, :]
            ref[crops] *= scale[None, :]
            gross[crops] *= scale[None, :]
            if self._full_parts:
                self._full_parts = {
                    nm: [(c, lm * scale, ar * scale) for c, lm, ar in rows]
                    for nm, rows in self._full_parts.items()
                }
            self._wet = self._free_land * nwet
            omega = dry + self._wet
        if easy is not None:
            if easy.mode == "fixed":
                e = np.ones(n)
                if ctx.has_layer(easy.easy):
                    e = np.clip(np.nan_to_num(np.asarray(ctx.values(easy.easy), dtype=np.float64),
                                              nan=1.0), 0.0, 1.0)  # fmt: skip
                assert self._iron is not None
                self._territory = np.where(self._iron, 1.0, e)
            else:
                if clearing is None:
                    raise ValueError("easy mode 'cost' needs clearing")
                band = np.zeros(n)
                if ctx.has_layer(easy.band):
                    raw = np.asarray(ctx.values(easy.band), dtype=np.float64)
                    band = np.clip(np.nan_to_num(raw), 0.0, 1.0)
                self._cost_band = band
        return omega

    def _budget_setup(
        self, ctx: SystemContext, h: NDArray[np.float64], farm: NDArray[np.float64]
    ) -> None:
        """``docs/p7-ret.md``: the year's chosen split of the crop enterprise's days
        (``self._split``, ``(N, 2)``: clearing and upkeep fractions), the clearing days
        ``H_clear`` (``self._h_clear``), the upkeep factor ``H_maint / (D N_f)`` of the
        settlements' ``m`` (``self._labour_factor``) and the tools (``self._iron``)."""
        from eranshahr.systems.clearing import LAND_SPLIT

        p = self.params
        ip = p.cropland.intensity
        bud = self._budget
        if (
            ip.infield is None
            or not getattr(ip, "land_once", False)
            or ip.workers != "farm"
            or ip.fallow is None
        ):
            raise ValueError("the budget needs the infield, land_once, workers=farm, the fallow")
        if any(getattr(ip, k, None) is not None for k in ("labour_split", "clearing", "easy")):
            raise ValueError("the budget does not combine with labour_split, clearing or easy")
        n = len(farm)
        split = None
        if LAND_SPLIT in ctx.state:
            sv = np.asarray(ctx.state[LAND_SPLIT], dtype=np.float64)
            if sv.shape == (n, 2):
                split = sv
        if split is None:
            if bud.initial is None:
                raise ValueError("the budget needs the land_split state or BudgetParams.initial")
            split = np.broadcast_to(np.asarray(bud.initial, dtype=np.float64), (n, 2)).copy()
        split = np.clip(split, 0.0, 1.0)
        if np.any(split.sum(axis=1) > 1.0 + 1e-12):
            raise ValueError("land_split: the clearing and upkeep fractions exceed 1")
        crops = np.array([lv.labour_days is not None for lv in self.table])
        work = float(param(p.work_days))
        h_crop = np.clip(h[crops], 0.0, None).sum(axis=0)
        self._split = split
        self._crop_days = h_crop * work
        self._h_clear = split[:, 0] * h_crop * work
        h_maint = split[:, 1] * h_crop * work
        avail = work * farm
        self._labour_factor = np.where(avail > 0, h_maint / np.where(avail > 0, avail, 1.0), 0.0)
        self._n_land = self._h_clear / float(bud.clearing.work_days)
        self._seed_rows = None
        self._budget_burn = None
        self._budget_stock = {}
        iron = np.zeros(n, dtype=bool)
        from eranshahr.systems.knowledge import KNOWN_TOOLS

        if KNOWN_TOOLS in ctx.state:
            kt = ctx.state[KNOWN_TOOLS]
            keys = [bud.clearing.iron_key]
            if bud.clearing.bronze_as_iron:
                keys.append(bud.clearing.bronze_key)
            for key in keys:
                if key in kt.keys:
                    iron |= np.asarray(kt.known[:, kt.index(key)], dtype=bool)
        self._iron = iron
        self._cost_band = None
        self._cult_cap = None
        if bud.season_layer is not None and ctx.has_layer(bud.season_layer):
            lgp = np.nan_to_num(np.asarray(ctx.values(bud.season_layer), dtype=np.float64))
            self._cult_cap = avail * np.clip(lgp / 365.0, 0.0, 1.0)

    def _intensity_split(
        self,
        ctx: SystemContext,
        lam: NDArray[np.float64],
        ref: NDArray[np.float64],
        gross: NDArray[np.float64],
        alpha: NDArray[np.float64],
        farm: NDArray[np.float64],
        arable: NDArray[np.float64],
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """The owner's equation with ``A`` the cultivation intensity (``docs/p7-cap.md``
        §2f): this year's ``A`` from the crop labour per km² of arable land at the start of
        the year, the planting shares ``w`` that maximise the food given that labour (and
        the entry labour, so a crop without labour can start) and the potentials of the
        planted shares ``w_i clamp(A - g_i, 0, 1)`` of the arable land (the potentials on
        all the arable land scaled: linear in the area). Returns the scaled net and gross
        potentials and reference labour, the cropland share and ``A``."""
        from eranshahr.systems.cropland import (
            INTENSITY,
            crop_keys,
            plant_shares,
            seed_mask,
            stock_step,
        )

        p = self.params
        cp = p.cropland
        ip = cp.intensity
        n = len(farm)
        crops = np.array([lv.labour_days is not None for lv in self.table])
        mass = np.asarray(ctx.mass, dtype=np.float64)
        safe = np.where(mass > 0, mass, 1.0)
        shares = self._shares(ctx, lam, ref, alpha, farm)
        h = shares * farm[None, :]
        arable_km2 = arable * mass / 1e6
        workers = farm if ip.workers == "farm" else h[crops].sum(axis=0)
        density = np.where(arable_km2 > 0, workers / np.where(
            arable_km2 > 0, arable_km2, 1.0), 0.0)  # fmt: skip
        prev = (
            np.asarray(ctx.state[INTENSITY], dtype=np.float64) if INTENSITY in ctx.state else None
        )
        sp = ip.stock
        upkeep: Any = float(param(sp.upkeep))
        steep_upkeep = ip.over == "land" and ip.steep_upkeep is not None
        if steep_upkeep:  # δ_c(x): the steep share costs f times the upkeep (§2j)
            upkeep = upkeep * (self._gentle + (1.0 - self._gentle) * float(ip.steep_upkeep))
        names = [lv.name for lv, c in zip(self.table, crops, strict=True) if c]
        g = np.array([float(ip.thresholds.get(nm, 0.0)) for nm in names])
        self._people = farm > 0 if getattr(ip, "inhabited_only", False) else None
        self._swida = any(
            getattr(x, y, None) is not None
            for x, y in ((ip, "clearing"), (ip, "labour_split"), (ip, "easy"), (cp, "non_farm"))
        )
        self._budget = getattr(ip, "budget", None)
        if self._budget is not None:  # docs/p7-ret.md: one person-day budget
            if self._swida:
                raise ValueError("the budget does not combine with docs/p7-swidA.md's split")
            self._budget_setup(ctx, h, farm)
        if self._swida:  # docs/p7-swidA.md
            lam, ref, gross = lam.copy(), ref.copy(), gross.copy()
            arable = self._swida_setup(ctx, lam, ref, gross, h, farm, workers, arable)
            arable_km2 = arable * mass / 1e6
            if getattr(ip, "labour_split", None) is not None:  # settlements = H_crop / m
                workers = self._settle_workers
        self._omega = arable  # Ω's share of the node (a diagnostic of docs/p7-burn.md)
        if getattr(ip, "land_once", False) and ip.infield is None:
            raise ValueError("land_once needs the infield profile")
        if ip.infield is not None:  # ∂δ/∂S: the intensity profile around the settlements
            return self._infield_split(
                ctx, lam, ref, gross, farm, workers, arable, arable_km2, prev, upkeep, g
            )
        theta = self._fertility(ctx, n)
        if theta is None:
            a_now = stock_step(
                prev, density, float(param(sp.efficiency)), upkeep, float(param(sp.reversion)),
                ctx.dt,
            )  # fmt: skip
        else:  # docs/p7-burn.md: the burning's fertility θ in Ȧ
            from eranshahr.systems.fallow import intensity_step

            a_now = intensity_step(
                prev, density, float(param(sp.efficiency)), upkeep, float(param(sp.reversion)),
                theta, ctx.dt,
            )  # fmt: skip
        if ip.width:
            from eranshahr.systems.fallow import crop_sigma

            planted = crop_sigma(a_now[None, :], g[:, None], True)
        else:
            planted = np.clip(a_now[None, :] - g[:, None], 0.0, 1.0)
        if ip.over == "land" and not steep_upkeep:  # the steep share's threshold (§2i)
            gs = self._gentle
            steep = np.clip(a_now[None, :] - g[:, None] - ip.steep_shift, 0.0, 1.0)
            planted = gs[None, :] * planted + (1.0 - gs[None, :]) * steep
        known = ctx.state[KNOWN_CROPS] if p.crop_knowledge else None
        seeded = seed_mask(known, crop_keys(self.table), n) & (mass > 0) & (arable > 0)
        if self._people is not None:  # docs/p7-acct.md: no seed field where nobody lives
            seeded = seeded & self._people
        seed = np.where(
            seeded,
            np.minimum(self._seed_area(ctx, farm) / safe / np.where(arable > 0, arable, 1.0), 1.0),
            0.0,
        )
        planted = np.maximum(planted, seed[None, :])
        big_l, big_r, a = lam[crops], ref[crops], alpha[crops]
        ok = (big_l > 0) & (big_r > 0) & (planted > 0)
        r_sum = big_r.sum(axis=0)
        entry = param(p.entry_rate) * farm[None, :] * big_r / np.where(r_sum > 0, r_sum, 1.0)
        he = h[crops] + entry
        with np.errstate(divide="ignore", invalid="ignore"):
            log_c = (
                np.log(big_l)
                + (a[:, None] - 1.0) * np.log(big_r)
                + a[:, None] * np.log(planted)
                + (1.0 - a[:, None]) * np.log(he)
            )
        log_c = np.where(ok & np.isfinite(log_c), log_c, -np.inf)
        phi = self._choice_factor(ctx, names, n)
        if phi is not None and ip.planting != "proportional":
            raise ValueError("the fallow in the crop choice needs planting='proportional'")
        if ip.planting == "proportional":
            # c_i = nu_i Λ_i / (need × arable km²): persons a km² of crop i feeds at the
            # reference labour; need and the area are common to a node, so w ~ Λ_i σ_i
            pk = np.where(ok, big_l * planted, 0.0)
            if phi is not None:  # docs/p7-choice.md: p_i = y_i φ_i σ
                pk = pk * phi
            tot = pk.sum(axis=0)
            w = np.where(tot[None, :] > 0, pk / np.where(tot > 0, tot, 1.0)[None, :], 0.0)
        else:
            w = plant_shares(log_c, a)
        f = w * planted  # the share of the arable land each crop is planted on
        lam, ref, gross = lam.copy(), ref.copy(), gross.copy()
        cropped = self._fallow_burn(ctx, f, names)  # docs/p7-burn.md (f itself when off)
        lam[crops] *= cropped
        ref[crops] *= cropped
        gross[crops] *= cropped
        crop_share = f.sum(axis=0) * arable
        return lam, ref, gross, crop_share, a_now

    def _infield_split(
        self,
        ctx: SystemContext,
        lam: NDArray[np.float64],
        ref: NDArray[np.float64],
        gross: NDArray[np.float64],
        farm: NDArray[np.float64],
        workers: NDArray[np.float64],
        arable: NDArray[np.float64],
        arable_km2: NDArray[np.float64],
        prev: NDArray[np.float64] | None,
        upkeep: Any,
        g: NDArray[np.float64],
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """:meth:`_intensity_split` with ``∂δ/∂S`` (``docs/p7-cap.md`` §2n,
        :func:`~eranshahr.systems.cropland.infield_plant`): the planted shares of ``Ω``
        from the settlements' intensity profiles, the seed field where a crop is known
        but not planted. Stores the infield share for :data:`INFIELD`."""
        from eranshahr.systems.cropland import (
            StockParams,
            crop_keys,
            infield_plant,
            seed_mask,
        )

        p = self.params
        cp = p.cropland
        ip = cp.intensity
        if ip.planting != "proportional":
            raise ValueError("the infield profile needs planting='proportional'")
        n = len(farm)
        crops = np.array([lv.labour_days is not None for lv in self.table])
        mass = np.asarray(ctx.mass, dtype=np.float64)
        safe = np.where(mass > 0, mass, 1.0)
        sp = ip.stock
        d_c = float(param(sp.upkeep))
        stock = StockParams(float(param(sp.efficiency)), d_c, float(param(sp.reversion)))
        steep = np.broadcast_to(np.asarray(upkeep, dtype=np.float64) / d_c, (n,))
        names = [lv.name for lv, c in zip(self.table, crops, strict=True) if c]
        if getattr(ip, "land_once", False):  # docs/p7-acct.md
            return self._infield_once(
                ctx, lam, ref, gross, farm, workers, arable, arable_km2, prev, stock, steep, g
            )
        big_l, big_r = lam[crops], ref[crops]
        pot = np.where((big_l > 0) & (big_r > 0), big_l, 0.0)
        phi = self._choice_factor(ctx, names, n)
        if phi is not None:  # docs/p7-choice.md: p_i = y_i φ_i σ (the weights and the edge)
            pot = pot * phi
        diag: dict[str, NDArray[np.float64]] | None = (
            {} if getattr(ip, "diagnostics", False) else None
        )
        f, a_now, inner = infield_plant(
            workers, arable_km2, pot, g, steep, prev, stock, ip.infield, ctx.dt,
            width=ip.width, fertility=self._fertility(ctx, n), diagnostics=diag,
        )  # fmt: skip
        self._infield_diag = diag  # docs/p7-theta.md
        known = ctx.state[KNOWN_CROPS] if p.crop_knowledge else None
        seeded = seed_mask(known, crop_keys(self.table), n) & (mass > 0) & (arable > 0)
        if self._people is not None:  # docs/p7-acct.md: no seed field where nobody lives
            seeded = seeded & self._people
        seed = np.where(
            seeded,
            np.minimum(self._seed_area(ctx, farm) / safe / np.where(arable > 0, arable, 1.0), 1.0),
            0.0,
        )
        n_ok = np.maximum((pot > 0).sum(axis=0), 1)
        f = np.where(pot > 0, np.maximum(f, (seed / n_ok)[None, :]), 0.0)
        tot = f.sum(axis=0)
        f = np.where(tot[None, :] > 1.0, f / np.where(tot > 1.0, tot, 1.0)[None, :], f)
        lam, ref, gross = lam.copy(), ref.copy(), gross.copy()
        cropped = self._fallow_burn(ctx, f, names)  # docs/p7-burn.md (f itself when off)
        lam[crops] *= cropped
        ref[crops] *= cropped
        gross[crops] *= cropped
        self._infield = inner * arable
        return lam, ref, gross, f.sum(axis=0) * arable, a_now

    def _infield_once(
        self,
        ctx: SystemContext,
        lam: NDArray[np.float64],
        ref: NDArray[np.float64],
        gross: NDArray[np.float64],
        farm: NDArray[np.float64],
        workers: NDArray[np.float64],
        arable: NDArray[np.float64],
        arable_km2: NDArray[np.float64],
        prev: NDArray[np.float64] | None,
        stock: Any,
        steep: NDArray[np.float64],
        g: NDArray[np.float64],
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """:meth:`_infield_split` with the land allocated once (``docs/p7-acct.md``,
        :attr:`~eranshahr.systems.cropland.IntensityParams.land_once`). ``gross`` and
        ``ref`` hold each crop on all of its land (whole-land mode, no ``crop_choice``) and
        ``self._full_parts`` the same per land class (rain-fed, irrigated; a crop without
        parts is its own class: streams, qanats, the palm groves). Per crop and class: the
        yield per m² ``y`` and the class's share of ``Ω``. The infield shares each class's
        land among its crops by ``p = (y φ)^m σ`` (``m`` = ``choice_exponent``), so the
        planted share of a crop is the land its food and its reference labour come from:
        ``Λ_i = Σ_class y f``, ``H°_i = ℓ_i Σ_class f / (10⁴ D)`` (m² of ``Ω`` times ``f``),
        then the fallow's cropped part as before."""
        from eranshahr.systems.cropland import crop_keys, infield_plant, seed_mask

        p = self.params
        cp = p.cropland
        ip = cp.intensity
        n = len(farm)
        crops = np.array([lv.labour_days is not None for lv in self.table])
        rows_k = np.flatnonzero(crops)
        names = [self.table[k].name for k in rows_k]
        mass = np.asarray(ctx.mass, dtype=np.float64)
        safe = np.where(mass > 0, mass, 1.0)
        om_m2 = arable * mass
        om_safe = np.where(om_m2 > 0, om_m2, 1.0)
        days = self.labour_days
        work = float(param(p.work_days))
        seed_s, fodder_s, loss_s = self.deductions
        nu = 1.0 - seed_s - fodder_s - loss_s
        parts = self._full_parts or {}
        pair_crop: list[int] = []
        pair_cls: list[str] = []
        ys: list[NDArray[np.float64]] = []
        class_area: dict[str, NDArray[np.float64]] = {}
        for ci, k in enumerate(rows_k):
            nm = self.table[k].name
            entries = parts.get(nm)
            if not entries:  # its own land class (its land is not shared)
                area_k = np.asarray(ref[k], dtype=np.float64) * 1e4 * work / float(days[k])
                entries = [(f"own:{nm}", np.asarray(gross[k], dtype=np.float64), area_k)]
            for cl, lm, ar in entries:
                ar = np.asarray(ar, dtype=np.float64)
                ok = ar > 0
                lm = np.asarray(lm, dtype=np.float64)
                ys.append(np.where(ok, lm / np.where(ok, ar, 1.0), 0.0))
                class_area[cl] = np.maximum(class_area.get(cl, np.zeros(n)), ar)
                pair_crop.append(ci)
                pair_cls.append(cl)
        if self._swida and self._wet is not None:  # docs/p7-swidA.md: wetland, paddy only
            nf = p.cropland.non_farm
            wet_m2 = self._wet * mass
            for ci, k in enumerate(rows_k):
                nm = self.table[k].name
                if nm not in nf.wet_crops:
                    continue
                own = [ys[j] for j, c in enumerate(pair_crop) if c == ci]
                if not own:
                    continue
                ys.append(np.max(np.stack(own), axis=0))  # its best yield per m² (【仮置】)
                class_area["wetland"] = wet_m2
                pair_crop.append(ci)
                pair_cls.append("wetland")
        cls_names = list(class_area)
        cls_idx = np.array([cls_names.index(c) for c in pair_cls], dtype=np.int64)
        share = np.stack([np.clip(class_area[c] / om_safe, 0.0, 1.0) for c in cls_names])
        share = np.where(om_m2[None, :] > 0, share, 0.0)
        pc = np.array(pair_crop, dtype=np.int64)
        y_gross = np.stack(ys)  # (P, N) kg/m² of the class
        y_net = nu[rows_k][pc][:, None] * y_gross
        food = np.where(share[cls_idx] > 0, y_net, 0.0)
        phi = self._choice_factor(ctx, names, n)
        if phi is not None:  # docs/p7-choice.md: p_i = y_i φ_i σ
            food = food * phi[pc]
        m = float(param(getattr(ip, "choice_exponent", 1.0)))
        weights = None if m == 1.0 else np.power(food, m)
        diag: dict[str, NDArray[np.float64]] | None = (
            {} if getattr(ip, "diagnostics", False) else None
        )
        fert = self._fertility(ctx, n)
        swida: dict[str, Any] = {}
        if self._swida:
            swida = {"labour_factor": self._labour_factor, "territory_share": self._territory}
        elif self._budget is not None:  # docs/p7-ret.md: m H_maint / (D N_f)
            swida = {"labour_factor": self._labour_factor, "stock_out": self._budget_stock}
        f_pair, a_now, inner = infield_plant(
            workers, arable_km2, food, g[pc], steep, prev, stock, ip.infield, ctx.dt,
            width=ip.width, fertility=fert, diagnostics=diag,
            classes=cls_idx, class_share=share, weights=weights, **swida,
        )  # fmt: skip
        self._infield_diag = diag
        kc = len(rows_k)

        def by_crop(x: NDArray[np.float64]) -> NDArray[np.float64]:
            out = np.zeros((kc, n))
            np.add.at(out, pc, x)
            return out

        eta = None
        ls = getattr(ip, "labour_split", None)
        if self._swida and ls is not None:  # η_i = ∂ln c_i*/∂ln N_A (docs/p7-swidA.md)
            c_pm = []
            for sgn in (1.0, -1.0):
                fac = self._labour_factor * (1.0 + sgn * float(ls.step))
                fp_s, _, _ = infield_plant(
                    workers, arable_km2, food, g[pc], steep, prev, stock, ip.infield,
                    ctx.dt, width=ip.width, fertility=fert, classes=cls_idx,
                    class_share=share, weights=weights, labour_factor=fac,
                    territory_share=self._territory, steady=True,
                )  # fmt: skip
                c_pm.append(by_crop(fp_s))
            cl = getattr(ip, "clearing", None)
            if cl is not None:  # the steady state's clearing budget (docs/p7-swidA.md)
                from eranshahr.systems.clearing import clearing_days

                tp_, tf_ = self._fallow_taus(ctx, names, n)
                burned_ = getattr(ip.burn, "burned", ()) if ip.burn is not None else ()
                pays = np.array([cl.all_crops or nm in burned_ for nm in names])
                turn = np.where((tf_ > 0) & pays[:, None], 1.0 / (tp_ + tf_), 0.0)
                iron = self._iron if self._iron is not None else np.zeros(n, dtype=bool)
                forest = np.ones(n)
                if cl.open_required and not ctx.has_layer(cl.open_layer):
                    raise ValueError(f"the open share layer {cl.open_layer!r} is missing")
                if cl.open_layer is not None and ctx.has_layer(cl.open_layer):
                    s_o = np.asarray(ctx.values(cl.open_layer), dtype=np.float64)
                    forest = 1.0 - np.clip(np.nan_to_num(s_o), 0.0, 1.0)
                d_r = clearing_days(cl.x_regrown * forest, iron, cl)
                om_ha = arable * mass / 1e4
                for j, sgn in enumerate((1.0, -1.0)):
                    budget = cl.season_share * cl.work_days * self._n_land * (
                        1.0 + sgn * float(ls.step))  # fmt: skip
                    cost = (c_pm[j] * turn).sum(axis=0) * om_ha * d_r
                    over = cost > budget
                    r = np.where(over, budget / np.where(over, cost, 1.0), 1.0)
                    c_pm[j] = np.where(turn > 0, c_pm[j] * r[None, :], c_pm[j])
            hi, lo = c_pm
            dl = np.log1p(float(ls.step)) - np.log1p(-float(ls.step))
            ok_e = (hi > 0) & (lo > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                eta = np.where(ok_e, (np.log(np.where(ok_e, hi, 1.0))
                                      - np.log(np.where(ok_e, lo, 1.0))) / dl, 0.0)  # fmt: skip
        if self._swida and self._cost_band is not None:  # B(ii): s* of Ω
            m_set = float(ip.infield.settlement)
            disc = np.pi * float(ip.infield.territory_km) ** 2
            om_km2 = np.where(arable_km2 > 0, arable_km2, np.inf)
            self._used_share = np.clip(workers / m_set * disc / om_km2, 0.0, 1.0)

        # the seed field where a crop is known (and, with inhabited_only, people live)
        known = ctx.state[KNOWN_CROPS] if p.crop_knowledge else None
        seeded = seed_mask(known, crop_keys(self.table), n) & (mass > 0) & (arable > 0)
        if self._people is not None:
            seeded = seeded & self._people
        seed = np.where(
            seeded,
            np.minimum(self._seed_area(ctx, farm) / safe / np.where(arable > 0, arable, 1.0), 1.0),
            0.0,
        )
        ok_pair = food > 0
        crop_ok = by_crop(ok_pair.astype(np.float64)) > 0
        n_ok = np.maximum(crop_ok.sum(axis=0), 1)
        lack = np.where(crop_ok, np.clip((seed / n_ok)[None, :] - by_crop(f_pair), 0.0, None), 0.0)
        w_cls = np.where(ok_pair, share[cls_idx], 0.0)
        w_tot = by_crop(w_cls)
        spread = np.where(w_tot[pc] > 0, w_cls / np.where(w_tot[pc] > 0, w_tot[pc], 1.0), 0.0)
        f_pair = np.where(ok_pair, f_pair + lack[pc] * spread, 0.0)
        for j in range(len(cls_names)):  # no class planted beyond its share
            rows = cls_idx == j
            tot = f_pair[rows].sum(axis=0)
            over = tot > share[j]
            f_pair[rows] = np.where(
                over[None, :], f_pair[rows] * share[j] / np.where(over, tot, 1.0), f_pair[rows]
            )
        f = by_crop(f_pair)
        has = f > 0
        fs = np.where(has, f, 1.0)
        gross_eff = np.where(has, om_m2[None, :] * by_crop(y_gross * f_pair) / fs, 0.0)
        days_c = days[rows_k]
        if self._swida and ls is not None:  # ℓ_cult = ℓ (1 - s_land) (docs/p7-swidA.md)
            days_c = days_c * np.array([1.0 - float(ls.land_share.get(nm, 0.0)) for nm in names])
        bud = self._budget
        if bud is not None:  # docs/p7-ret.md: the land work is paid apart
            days_c = days_c * np.array([1.0 - float(bud.land_share.get(nm, 0.0)) for nm in names])
        ref_area = np.where(ok_pair, (days_c / (1e4 * work))[pc][:, None], 0.0)
        ref_eff = np.where(has, om_m2[None, :] * by_crop(ref_area * f_pair) / fs, 0.0)
        lam, ref, gross = lam.copy(), ref.copy(), gross.copy()
        if self._swida or bud is not None:  # the seed field per crop
            self._seed_rows = np.where(crop_ok, (seed / n_ok)[None, :], 0.0)
            if bud is not None:  # docs/p7-ret.md: no seed field without crop days
                self._seed_rows = np.where(self._crop_days[None, :] > 0, self._seed_rows, 0.0)
        if bud is not None:  # docs/p7-ret.md: no crop days, no planting (no land, no fire)
            f = np.where(self._crop_days[None, :] > 0, f, 0.0)
        cropped = self._fallow_burn(ctx, f, names)  # docs/p7-burn.md (f itself when off)
        if self._swida and self._system_act is not None:  # only the land cleared
            f = self._system_act
        gross[crops] = gross_eff * cropped
        lam[crops] = nu[rows_k][:, None] * gross_eff * cropped
        ref[crops] = ref_eff * cropped
        if self._swida and ls is not None and self._a_prev is not None:
            self._land_work(lam, ref, gross, crops, eta, ls)
        if bud is not None:  # the crop enterprise cultivates (1 - f_c - f_m) of its days
            cult = np.clip(1.0 - self._split.sum(axis=1), 0.0, 1.0)
            fac = np.power(cult[None, :], 1.0 - self.alpha[crops][:, None])
            lam[crops] = lam[crops] * fac
            gross[crops] = gross[crops] * fac
            self._season_idle = np.zeros_like(cult)
            if self._cult_cap is not None:  # the growing period's cap on cultivation days
                days_cult = cult * self._crop_days
                fit = np.where(
                    days_cult > self._cult_cap,
                    self._cult_cap / np.where(days_cult > 0, days_cult, 1.0),
                    1.0,
                )
                fac = np.power(fit[None, :], 1.0 - self.alpha[crops][:, None])
                lam[crops] = lam[crops] * fac
                gross[crops] = gross[crops] * fac
                self._season_idle = days_cult * (1.0 - fit)
        self._infield = inner * arable
        return lam, ref, gross, f.sum(axis=0) * arable, a_now

    def _land_work(
        self,
        lam: NDArray[np.float64],
        ref: NDArray[np.float64],
        gross: NDArray[np.float64],
        crops: NDArray[np.bool_],
        eta: NDArray[np.float64] | None,
        ls: Any,
    ) -> None:
        """``docs/p7-swidA.md``: the cultivators ``N_c = (1 - a) H`` of this year's ``a``
        (last year's choice): ``Λ_i`` times ``(1 - a)^(1 - alpha_i)`` (in place); next year's
        ``a`` (:func:`~eranshahr.systems.clearing.land_work_share`) into the year's states."""
        from eranshahr.systems.clearing import LAND_WORK_SHARE, land_work_share

        a_prev = self._a_prev
        al = self.alpha[crops]
        y0 = output(lam[crops], ref[crops], al, self._h_crop)
        e = np.zeros_like(y0) if eta is None else eta
        a_star = land_work_share(y0, al, e, ls.mu(), a_prev, ls.iterations)
        rates = self.rates
        if rates is None:
            a_new = a_star
        else:  # a moves toward a* at the crops' labour rate (weighted by their labour)
            h = np.clip(self._h_crop, 0.0, None)
            tot = h.sum(axis=0)
            r_c = rates[crops][:, None]
            rate = np.where(tot > 0, (h * r_c).sum(axis=0) / np.where(tot > 0, tot, 1.0),
                            float(rates[crops].mean()))  # fmt: skip
            a_new = a_star + (a_prev - a_star) * np.exp(-rate * 1.0)
        fac = np.power(1.0 - a_prev[None, :], 1.0 - al[:, None])
        lam[crops] = lam[crops] * fac
        gross[crops] = gross[crops] * fac
        if self._fallow_out is None:
            self._fallow_out = {}
        self._fallow_out[LAND_WORK_SHARE] = a_new

    def _fertility(self, ctx: SystemContext, n: int) -> NDArray[np.float64] | None:
        """``θ`` of the last year's burning (``docs/p7-burn.md``); ``None`` with burning
        off (the intensity then follows ``stock_step`` exactly as before)."""
        if self.params.cropland.intensity.burn is None:
            return None
        from eranshahr.systems.fallow import FERTILITY

        if FERTILITY in ctx.state:
            th = np.asarray(ctx.state[FERTILITY], dtype=np.float64)
            if th.shape == (n,):
                if getattr(self.params.cropland.intensity.burn, "burnt_only", False):
                    from eranshahr.systems.fallow import BURN_SHARE  # docs/p7-choice.md

                    s_b = np.zeros(n)
                    if BURN_SHARE in ctx.state:
                        sb = np.asarray(ctx.state[BURN_SHARE], dtype=np.float64)
                        if sb.shape == (n,):
                            s_b = sb
                    return th * s_b
                return th
        return np.zeros(n)

    def _fallow_taus(
        self, ctx: SystemContext, names: list[str], n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``τ_p`` and ``τ_f`` ``(K_c, N)`` of the crop systems (``docs/p7-burn.md``):
        ``τ_p`` 1 and ``τ_f`` 0 where a crop has no fallow (or the fallow is off)."""
        fp = self.params.cropland.intensity.fallow
        kc = len(names)
        tau_p = np.ones((kc, n))
        tau_f = np.zeros((kc, n))
        if fp is not None:
            from eranshahr.systems.fallow import regrowth_rate

            prc = np.asarray(ctx.values(PRECIPITATION.name), dtype=np.float64)
            tmp = np.asarray(ctx.values(TEMPERATURE.name), dtype=np.float64)
            rho_f = regrowth_rate(fp.regrowth, prc, tmp)
            for i, nm in enumerate(names):
                tp = fp.cropping_years.get(nm)
                if tp is None:
                    continue
                tau_p[i] = tp
                if fp.fallow_years is not None:
                    tau_f[i] = float(fp.fallow_years.get(nm, 0.0))
                else:
                    tau_f[i] = float(fp.chi.get(nm, 0.0)) / rho_f
        return tau_p, tau_f

    def _choice_factor(
        self, ctx: SystemContext, names: list[str], n: int
    ) -> NDArray[np.float64] | None:
        """``φ_i = τ_p/(τ_p + τ_{f,i})`` ``(K_c, N)`` for the crop choice
        (:attr:`~eranshahr.systems.fallow.FallowParams.choice`, ``docs/p7-choice.md``);
        ``None`` when the option (or the fallow) is off."""
        fp = self.params.cropland.intensity.fallow
        if fp is None or not getattr(fp, "choice", False):
            return None
        from eranshahr.systems.fallow import cropped_share

        return cropped_share(*self._fallow_taus(ctx, names, n))

    def _fallow_burn(
        self, ctx: SystemContext, system: NDArray[np.float64], names: list[str]
    ) -> NDArray[np.float64]:
        """The cropped land ``P_i`` ``(K_c, N)`` of the system land ``c_i`` = ``system``
        (``docs/p7-burn.md``, :mod:`eranshahr.systems.fallow`) and the year's states in
        ``self._fallow_out``. Both options off: ``system`` itself (nothing stored)."""
        ip = self.params.cropland.intensity
        fp, bp = ip.fallow, ip.burn
        self._fallow_out = None
        self._system_act = None
        if fp is None and bp is None:
            return system
        if (
            getattr(ip, "clearing", None) is not None
            or getattr(fp, "transfer", False)
            or getattr(bp, "split_vegetation", False)
            or getattr(ip, "budget", None) is not None
        ):  # docs/p7-swidA.md, docs/p7-ret.md
            return self._clear_burn(ctx, system, names)
        from eranshahr.systems.fallow import (
            CROPPED,
            FALLOW,
            FERTILITY,
            OMEGA,
            VEGETATION,
            fallow_step,
            regrowth_rate,
            vegetation_step,
        )

        kc, n = system.shape
        dt = float(ctx.dt)
        p0 = system.copy()
        f0 = np.zeros_like(system)
        if CROPPED in ctx.state and FALLOW in ctx.state:
            pa = np.asarray(ctx.state[CROPPED], dtype=np.float64)
            fa = np.asarray(ctx.state[FALLOW], dtype=np.float64)
            if pa.shape == (n, kc) and fa.shape == (n, kc):
                p0, f0 = pa.T.copy(), fa.T.copy()
        prc = np.asarray(ctx.values(PRECIPITATION.name), dtype=np.float64)
        tmp = np.asarray(ctx.values(TEMPERATURE.name), dtype=np.float64)
        tau_p, tau_f = self._fallow_taus(ctx, names, n)
        burned = np.array([bp is not None and nm in bp.burned for nm in names], dtype=bool)
        if fp is not None and getattr(fp, "pooled", False):  # docs/p7-acct.md
            cropped, fallow, back, opened = _pooled_fallow(
                p0, f0, system, tau_p, tau_f, dt, _fallow_rules(fp, names, burned)
            )
        else:
            cropped, fallow, back = fallow_step(p0, f0, system, tau_p, tau_f, dt)
            opened = np.clip(system - (p0 + f0), 0.0, None)  # (ċ)₊ dt
        out: dict[str, NDArray[np.float64]] = {
            CROPPED: np.ascontiguousarray(cropped.T),
            FALLOW: np.ascontiguousarray(fallow.T),
        }
        if bp is not None:
            rho_b = regrowth_rate(bp.regrowth, prc, tmp)
            fire = ((opened + back) * burned[:, None]).sum(axis=0) / dt
            if self._people is not None:  # docs/p7-acct.md: nobody lives here, no fire
                fire = np.where(self._people, fire, 0.0)
            unused = np.clip(1.0 - cropped.sum(axis=0), 0.0, 1.0)
            lam = np.where(unused > 0, fire / np.where(unused > 0, unused, 1.0), 0.0)
            x0 = unused.copy()  # mature vegetation where none is recorded
            if VEGETATION in ctx.state:
                xs = np.asarray(ctx.state[VEGETATION], dtype=np.float64)
                if xs.shape == (n,):
                    x0 = xs
            x_cap = np.minimum(np.clip(x0, 0.0, None), unused)
            out[VEGETATION] = vegetation_step(x_cap, unused, rho_b, lam, dt)
            theta = float(bp.conversion) * lam * x_cap  # θ = ε Γ, Γ = λ V
            if getattr(bp, "per_area", False):  # docs/p7-theta.md: θ/c per system land
                c_b = (system * burned[:, None]).sum(axis=0)
                theta = np.where(c_b > 0, theta / np.where(c_b > 0, c_b, 1.0), 0.0)
            out[FERTILITY] = theta
            if getattr(bp, "burnt_only", False):  # docs/p7-choice.md: s_b = Σ_b c_b / Σ c
                from eranshahr.systems.fallow import BURN_SHARE

                c_all = system.sum(axis=0)
                c_bb = (system * burned[:, None]).sum(axis=0)
                out[BURN_SHARE] = np.where(
                    c_all > 0, np.clip(c_bb / np.where(c_all > 0, c_all, 1.0), 0.0, 1.0), 0.0
                )
        else:
            out[VEGETATION] = np.zeros(n)
            out[FERTILITY] = np.zeros(n)
        out[OMEGA] = np.asarray(self._omega, dtype=np.float64)
        self._fallow_out = out
        return cropped

    def _clear_burn(
        self, ctx: SystemContext, system: NDArray[np.float64], names: list[str]
    ) -> NDArray[np.float64]:
        """:meth:`_fallow_burn` with the clearing of ``docs/p7-swidA.md``: the wanted
        clearing (fallow back to cropping, fallow passed between pools with ``transfer``,
        new land) funded in that order from the land workers' clearing season
        (:class:`~eranshahr.systems.clearing.ClearingParams`; all of it without), the
        unfunded fallow kept fallow and the unfunded new land left out of the system land
        (``self._system_act``), the vegetation and ``θ`` from the land actually cleared
        (with ``split_vegetation``: ``Γ = V_n C_n + V_r C_r + x̄_F T_F``)."""
        from eranshahr.systems.clearing import (
            CLEARED_BACK,
            CLEARED_NEW,
            CLEARING_LABOUR,
            CLEARING_SHARE,
            CLEARING_WANTED,
            ClearingParams,
            clearing_days,
            new_land_vegetation,
        )
        from eranshahr.systems.fallow import (
            CROPPED,
            FALLOW,
            FERTILITY,
            OMEGA,
            VEGETATION,
            fallow_step,
            regrowth_rate,
            vegetation_step,
        )

        ip = self.params.cropland.intensity
        fp, bp = ip.fallow, ip.burn
        cp: Any = getattr(ip, "clearing", None)
        bud: Any = getattr(ip, "budget", None)
        if bud is not None:  # docs/p7-ret.md: the clearing costs of the budget
            cp = bud.clearing
        cfg = cp if cp is not None else ClearingParams()
        kc, n = system.shape
        dt = float(ctx.dt)
        p0 = system.copy()
        f0 = np.zeros_like(system)
        if CROPPED in ctx.state and FALLOW in ctx.state:
            pa = np.asarray(ctx.state[CROPPED], dtype=np.float64)
            fa = np.asarray(ctx.state[FALLOW], dtype=np.float64)
            if pa.shape == (n, kc) and fa.shape == (n, kc):
                p0, f0 = pa.T.copy(), fa.T.copy()
        prc = np.asarray(ctx.values(PRECIPITATION.name), dtype=np.float64)
        tmp = np.asarray(ctx.values(TEMPERATURE.name), dtype=np.float64)
        tau_p, tau_f = self._fallow_taus(ctx, names, n)
        burned = np.array([bp is not None and nm in bp.burned for nm in names], dtype=bool)
        transfer = bool(getattr(fp, "transfer", False))
        if transfer and not getattr(fp, "pooled", False):
            raise ValueError("transfer needs the pooled fallow")
        pooled = fp is not None and getattr(fp, "pooled", False)
        groups = _fallow_rules(fp, names, burned) if pooled else []

        def dynamics(c1: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
            if pooled:
                return _pooled_fallow(p0, f0, c1, tau_p, tau_f, dt, groups)
            cr, fa, bk = fallow_step(p0, f0, c1, tau_p, tau_f, dt)
            return cr, fa, bk, np.clip(c1 - (p0 + f0), 0.0, None)

        cropped, fallow, back, opened = dynamics(system)
        rel = rel_p = np.zeros(n)
        if transfer:  # the land the shrinking pools release (P and F in proportion)
            for rows in groups:
                c1 = system[rows].sum(axis=0)
                pg0, fg0 = p0[rows].sum(axis=0), f0[rows].sum(axis=0)
                c0 = pg0 + fg0
                out_g = np.clip(c0 - c1, 0.0, None)
                rel = rel + out_g
                rel_p = rel_p + np.where(c0 > 0, out_g * pg0 / np.where(c0 > 0, c0, 1.0), 0.0)
        want_new = opened.sum(axis=0)
        moved = np.minimum(rel, want_new)  # the released land taken by growing pools
        tau = np.where(want_new > 0, moved / np.where(want_new > 0, want_new, 1.0), 0.0)
        pi_p = np.where(rel > 0, rel_p / np.where(rel > 0, rel, 1.0), 0.0)
        t_free = opened * (tau * pi_p)[None, :]  # cropped land passed on: no clearing
        t_fal = opened * (tau * (1.0 - pi_p))[None, :]  # fallow passed on
        new = opened - t_free - t_fal  # new land
        # the vegetation at the start of the year: x_n outside the fallow (V_n)
        unused0 = np.clip(1.0 - p0.sum(axis=0), 0.0, 1.0)
        x_start = unused0.copy()
        if VEGETATION in ctx.state:
            xs = np.asarray(ctx.state[VEGETATION], dtype=np.float64)
            if xs.shape == (n,):
                x_start = xs
        x_start = np.minimum(np.clip(x_start, 0.0, None), unused0)
        x_f = cfg.x_fallow
        v_n = new_land_vegetation(x_start, f0.sum(axis=0), unused0, x_f)
        v_r = cfg.x_regrown
        om_ha = np.asarray(self._omega, dtype=np.float64) * np.asarray(ctx.mass) / 1e4
        spent = wanted = np.zeros(n)
        free_new = np.zeros_like(system)  # the exempt seed field's new land (docs/p7-ret.md)
        seed_paid = np.zeros(n)
        if cp is not None:
            iron = self._iron if self._iron is not None else np.zeros(n, dtype=bool)
            forest = np.ones(n)
            if cp.open_required and not ctx.has_layer(cp.open_layer):
                raise ValueError(f"the open share layer {cp.open_layer!r} is missing")
            if cp.open_layer is not None and ctx.has_layer(cp.open_layer):
                s_o = np.asarray(ctx.values(cp.open_layer), dtype=np.float64)
                forest = 1.0 - np.clip(np.nan_to_num(s_o), 0.0, 1.0)
            days_new = clearing_days(v_n * forest, iron, cp)
            band = self._cost_band
            if band is not None:  # B(ii): the band's new land at V_r, cheapest first
                d_in = clearing_days(v_r * forest, iron, cp)
                s_use = np.clip(self._used_share, 0.0, 1.0)
                inside = np.minimum(s_use, band)
                mean = (inside * d_in + (s_use - inside) * days_new) / np.where(
                    s_use > 0, s_use, 1.0
                )
                days_new = np.where(s_use > 0, mean, np.where(band > 0, d_in, days_new))
            days_back = clearing_days(v_r * forest, iron, cp)
            days_tf = clearing_days(x_f * forest, iron, cp)
            pays = burned if not cp.all_crops else np.ones(kc, dtype=bool)
            pay = pays[:, None]
            seed = self._seed_rows if self._seed_rows is not None else np.zeros_like(system)
            # the seed field is a household's first field: not charged
            seed_need = np.clip(seed - (p0 + f0), 0.0, None)
            free_seed = seed_need
            if bud is not None:  # docs/p7-ret.md: the seed field is funded like any land
                free_seed = np.zeros_like(seed_need)
            new_paid = np.where(pay, np.clip(new - free_seed, 0.0, None), 0.0)
            free_new = new - new_paid
            tf_paid = np.where(pay, t_fal, 0.0)
            w_tf = tf_paid.sum(axis=0) * om_ha * days_tf
            w_new = new_paid.sum(axis=0) * om_ha * days_new
            if bud is None:
                budget = cp.season_share * cp.work_days * self._n_land
            else:  # H_clear, within the clearing season of the farm persons
                budget = np.asarray(self._h_clear, dtype=np.float64)
                if bud.season_cap:
                    work = float(param(self.params.work_days))
                    pop = np.clip(np.asarray(ctx.state[POPULATION], dtype=np.float64), 0.0, None)
                    _, _, dw, _ = self.urban(ctx, pop)
                    farm = param(self.params.town_farmers) * dw + (
                        1.0 - param(self.params.rural_nonfarm)) * (pop - dw)  # fmt: skip
                    budget = np.minimum(budget, cp.season_share * work * farm)
            budget = np.clip(np.asarray(budget, dtype=np.float64), 0.0, None)
            # docs/p7-entry.md §1.4: the fallow coming back within the year depends on how
            # much of the wanted growth is realised (ċ constant in the year), so the
            # returning fallow is paid on the system actually realised. x = the days funded
            # for the growth (passed-on fallow first, then new land, the order of `fund`);
            # the cost C(x) = w_back(x) + x rises with x; the largest affordable x is found by
            # bisection (exact where everything or nothing of the growth is funded)
            w_grow = w_tf + w_new

            def realised(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
                r_t = np.where(w_tf > 0, np.clip(x / np.where(w_tf > 0, w_tf, 1.0), 0, 1), 1.0)
                r_n = np.where(
                    w_new > 0,
                    np.clip((x - w_tf) / np.where(w_new > 0, w_new, 1.0), 0.0, 1.0),
                    1.0,
                )
                lost = tf_paid * (1.0 - r_t)[None, :] + new_paid * (1.0 - r_n)[None, :]
                sys_x = np.clip(system - lost, 0.0, None) if (lost > 0).any() else system
                cr, fa, bk, _ = dynamics(sys_x)
                w_b = np.where(pay, bk, 0.0).sum(axis=0) * om_ha * days_back
                return r_t, r_n, sys_x, cr, fa, bk, w_b

            full = realised(w_grow)
            none_ = realised(np.zeros(n))
            all_ok = full[6] + w_grow <= budget
            back_short = none_[6] >= budget
            lo, hi = np.zeros(n), w_grow.copy()
            mid_nodes = ~(all_ok | back_short)
            if mid_nodes.any():
                for _ in range(CLEARING_BISECTIONS):
                    mid = 0.5 * (lo + hi)
                    ok = realised(mid)[6] + mid <= budget
                    lo = np.where(mid_nodes & ok, mid, lo)
                    hi = np.where(mid_nodes & ~ok, mid, hi)
            x_star = np.where(all_ok, w_grow, np.where(back_short, 0.0, lo))
            r_tf, r_new, system, cropped, fallow, back, w_back = realised(x_star)
            r_back = np.where(
                back_short & (w_back > 0), budget / np.where(w_back > 0, w_back, 1.0), 1.0
            )
            r_back = np.clip(r_back, 0.0, 1.0)
            spent = np.minimum(r_back * w_back + x_star, np.maximum(budget, 0.0))
            if bud is not None:
                seed_paid = (np.minimum(new_paid, seed_need).sum(axis=0) * r_new) * om_ha
            wanted = full[6] + w_grow
            t_fal = t_fal - tf_paid * (1.0 - r_tf)[None, :]
            new = new - new_paid * (1.0 - r_new)[None, :]
            # the returning fallow not cleared stays fallow
            lost_back = np.where(pay, back * (1.0 - r_back)[None, :], 0.0)
            # the unfunded return is not cleared at all; the part that left cropping again
            # within the year is fallow already (docs/p7-swidA.md 訂正 2026-12-25: it was
            # capped by the land still cropped and the rest counted as cleared and burned)
            back = back - lost_back
            lost_back = np.minimum(lost_back, cropped)
            cropped = cropped - lost_back
            fallow = fallow + lost_back
        system_act = cropped + fallow
        self._system_act = system_act
        out: dict[str, NDArray[np.float64]] = {
            CROPPED: np.ascontiguousarray(cropped.T),
            FALLOW: np.ascontiguousarray(fallow.T),
        }
        if bud is not None:  # docs/p7-ret.md
            self._budget_burn = {
                "fire_seed": np.zeros(n),
                "fire_paid": np.zeros(n),
                "clear_spent": spent,
                "seed_free_ha": free_new.sum(axis=0) * om_ha,
                "seed_paid_ha": seed_paid,
            }
        if cp is not None:
            out[CLEARING_LABOUR] = spent
            d_a = cp.work_days * self._n_land
            out[CLEARING_SHARE] = np.where(d_a > 0, spent / np.where(d_a > 0, d_a, 1.0), 0.0)
            out[CLEARING_WANTED] = wanted
            out[CLEARED_NEW] = ((new + t_fal).sum(axis=0)) * om_ha
            out[CLEARED_BACK] = back.sum(axis=0) * om_ha
        if bp is not None:
            rho_b = regrowth_rate(bp.regrowth, prc, tmp)
            unused = np.clip(1.0 - cropped.sum(axis=0), 0.0, 1.0)
            x0 = unused.copy()
            if VEGETATION in ctx.state:
                xs = np.asarray(ctx.state[VEGETATION], dtype=np.float64)
                if xs.shape == (n,):
                    x0 = xs
            x_cap = np.minimum(np.clip(x0, 0.0, None), unused)
            b = burned[:, None]
            if getattr(bp, "split_vegetation", False):
                gamma = (
                    v_n * (new * b).sum(axis=0)
                    + v_r * (back * b).sum(axis=0)
                    + x_f * (t_fal * b).sum(axis=0)
                ) / dt
                if bud is not None:  # the exempt seed field's part (before the cap)
                    g_seed = v_n * (free_new * b).sum(axis=0) / dt
                if self._people is not None:
                    gamma = np.where(self._people, gamma, 0.0)
                gamma_w = gamma
                gamma = np.minimum(gamma, x_cap / dt)
                lam = np.where(x_cap > 0, gamma / np.where(x_cap > 0, x_cap, 1.0), 0.0)
                theta = float(bp.conversion) * gamma
            else:
                fire = ((new + t_fal + back) * b).sum(axis=0) / dt
                if bud is not None:
                    g_seed = (free_new * b).sum(axis=0) / dt  # area for now
                if self._people is not None:
                    fire = np.where(self._people, fire, 0.0)
                gamma_w = fire
                lam = np.where(unused > 0, fire / np.where(unused > 0, unused, 1.0), 0.0)
                theta = float(bp.conversion) * lam * x_cap
                if bud is not None:
                    gamma = lam * x_cap
            if bud is not None:  # Γ split by the exempt seed field and the paid clearing
                if self._people is not None:
                    g_seed = np.where(self._people, g_seed, 0.0)
                frac = np.where(gamma_w > 0, g_seed / np.where(gamma_w > 0, gamma_w, 1.0), 0.0)
                assert self._budget_burn is not None
                self._budget_burn["fire_seed"] = frac * gamma
                self._budget_burn["fire_paid"] = (1.0 - frac) * gamma
            out[VEGETATION] = vegetation_step(x_cap, unused, rho_b, lam, dt)
            if getattr(bp, "per_area", False):
                c_b = (system_act * b).sum(axis=0)
                theta = np.where(c_b > 0, theta / np.where(c_b > 0, c_b, 1.0), 0.0)
            out[FERTILITY] = theta
            if getattr(bp, "burnt_only", False):
                from eranshahr.systems.fallow import BURN_SHARE

                c_all = system_act.sum(axis=0)
                c_bb = (system_act * b).sum(axis=0)
                out[BURN_SHARE] = np.where(
                    c_all > 0, np.clip(c_bb / np.where(c_all > 0, c_all, 1.0), 0.0, 1.0), 0.0
                )
        else:
            out[VEGETATION] = np.zeros(n)
            out[FERTILITY] = np.zeros(n)
        out[OMEGA] = np.asarray(self._omega, dtype=np.float64)
        self._fallow_out = out
        return cropped

    def _seasonal(
        self,
        ctx: SystemContext,
        lam: NDArray[np.float64],
        ref: NDArray[np.float64],
        alpha: NDArray[np.float64],
        farm: NDArray[np.float64],
        shares: NDArray[np.float64],
        rates: Any,
    ) -> _Seasonal | None:
        """The two-season economies at the nodes with both a winter and a summer
        livelihood (:attr:`ProductionParams.seasons`), or ``None`` if there are none."""
        p = self.params
        seasons = p.seasons or {}
        bad = set(seasons.values()) - {"winter", "summer"}
        if bad:
            raise ValueError(f"seasons must be 'winter' or 'summer', got {sorted(bad)}")
        if p.labour_shares is not None or rates is None or self.intensity_cap is not None:
            raise ValueError("seasons need the labour transition (and no intensity_cap)")
        names = self.names
        win = np.array([seasons.get(nm) == "winter" for nm in names])
        sum_ = np.array([seasons.get(nm) == "summer" for nm in names])
        year = ~(win | sum_)
        has = (lam > 0) & (ref > 0)
        nodes = np.flatnonzero(has[win].any(axis=0) & has[sum_].any(axis=0))
        if not len(nodes):
            return None
        lam_o, ref_o, h = lam[:, nodes], ref[:, nodes], farm[nodes]
        half = np.where(year, 0.5, 1.0)[:, None]
        lam_w = np.where(sum_[:, None], 0.0, lam_o * half)
        lam_s = np.where(win[:, None], 0.0, lam_o * half)
        held = shares[:, nodes]  # the merged state: winter and year-round, summer rows
        s_w0 = np.where(sum_[:, None], 0.0, held)
        if SUMMER_SHARES in ctx.state:
            s_s0 = np.asarray(ctx.state[SUMMER_SHARES], dtype=np.float64)[nodes].T
        else:
            s_s0 = np.zeros_like(held)
        s_s0 = np.where(s_s0.sum(axis=0)[None, :] > 0, s_s0, np.where(win[:, None], 0.0, held))
        entry = param(p.entry_rate)
        groups = self._transition_groups(ctx)
        ratio = self.labour_cap  # docs/p7-scale.md step 3: each season's cap from its potential
        low_w = None if ratio is None else low_cap(lam_w, ref_o, ratio)
        low_s = None if ratio is None else low_cap(lam_s, ref_o, ratio)
        out_s = []
        for lam_x, s0, low_x in ((lam_w, s_w0, low_w), (lam_s, s_s0, low_s)):
            now, _ = labour_transition(s0, lam_x, ref_o, alpha, h, rates, 0.0, 0.0, low=low_x)
            g_o = None if groups is None else groups[nodes]
            nxt, _ = labour_transition(
                now, lam_x, ref_o, alpha, h, rates, entry, ctx.dt, groups=g_o, low=low_x
            )
            out_s.append((now, nxt))
        (s_w, n_w), (s_s, n_s) = out_s
        y_w = output(lam_w, ref_o, alpha, s_w * h[None, :], low=low_w)
        y_s = output(lam_s, ref_o, alpha, s_s * h[None, :], low=low_s)
        y = y_w + y_s
        labour = (
            np.where(win[:, None], s_w, np.where(sum_[:, None], s_s, 0.5 * (s_w + s_s)))
            * h[None, :]
        )
        if ratio is None:
            wage = np.where(
                h > 0, ((1.0 - alpha)[:, None] * y).sum(axis=0) / np.maximum(h, 1e-300), 0.0
            )
        else:  # Σ W / N_f over both seasons
            w_k = labour_weights(lam_w, ref_o, alpha, s_w * h[None, :], low_w) + labour_weights(
                lam_s, ref_o, alpha, s_s * h[None, :], low_s
            )
            wage = np.where(h > 0, w_k.sum(axis=0) / np.maximum(h, 1e-300), 0.0)
        merged = np.where(sum_[:, None], s_s, s_w)
        merged_next = np.where(sum_[:, None], n_s, n_w)
        return _Seasonal(nodes, lam_w, lam_s, s_w, s_s, n_s, merged, merged_next, labour, y, wage)

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        p = self.params
        crop_used = crop_worked = arable = None
        if p.cropland is not None:  # P7: the cropland follows the farm labour
            crop_used, crop_worked, arable = self._cropland(ctx)
        water = None
        if arable is not None and p.cropland.water == "arable":
            water = arable
        intensity_on = p.cropland is not None and p.cropland.intensity is not None
        if intensity_on:  # the crops' potentials on all the arable land (own memo)
            kept, self._land_memo = self._land_memo, self._full_memo
            self._whole = bool(getattr(p.cropland.intensity, "land_once", False))
            try:
                gross_lam, ref, harvest, prov = self.land(ctx, crop_used, water)
            finally:
                self._whole = False
            self._full_parts = self._last_parts
            self._full_memo, self._land_memo = self._land_memo, kept
        else:
            gross_lam, ref, harvest, prov = self.land(ctx, crop_used, water)
        full_gross = gross_lam  # docs/p7-entry.md: the crops' potentials on all the arable land
        land_prov = prov
        if LABOUR_SHARES in ctx.state:
            # this year's labour was set at the end of last year from last year's land:
            # the food carries that year's assumptions too (the fields a drought made
            # people leave are still short the year it ends), not older ones
            held = ctx.state.var(LABOUR_SHARES).provenance
            if isinstance(held, NodalProvenance) and len(held) == len(prov):
                prov = with_assumptions_of(prov, held)
        alpha = self.alpha
        cap: Any = self.intensity_cap  # diagnostic, None by default
        if cap is not None and crop_worked is not None and arable is not None:
            # with the cropland from labour, only where the cropland is at the arable bound
            # (elsewhere more labour opens more land next year: not intensification)
            full = (arable > 0) & (crop_worked >= arable * (1.0 - 1e-9))
            cap = np.where(full[None, :], cap[:, None], np.inf)
        seed_s, fodder_s, loss_s = self.deductions
        nu = 1.0 - seed_s - fodder_s - loss_s
        lam = nu[:, None] * gross_lam  # net of seed, fodder and losses in an average year
        pop = np.clip(np.asarray(ctx.state[POPULATION], dtype=np.float64), 0.0, None)
        n = len(pop)
        need = param(p.need)
        sigma = param(p.rural_nonfarm)
        if not 0 <= sigma < 1:
            raise ValueError(f"rural_nonfarm must be in [0, 1), got {sigma}")
        s_pu = param(p.town_farmers)
        if not 0 < s_pu <= 1:
            raise ValueError(f"town_farmers must be in (0, 1], got {s_pu}")
        theta = param(p.rent_share)
        if not 0 <= theta < 1:
            raise ValueError(f"rent_share must be in [0, 1), got {theta}")
        # who lives where: city dwellers (some farm), rural non-farm, farm households
        ids, room, dwellers, dwellers_of = self.urban(ctx, pop)
        townsfolk = (1.0 - s_pu) * dwellers
        rural = pop - dwellers
        nonfarm = townsfolk + sigma * rural
        farm = s_pu * dwellers + (1.0 - sigma) * rural
        intensity = None
        if p.cropland is not None and p.cropland.intensity is not None and arable is not None:
            if cap is not None:
                raise ValueError("intensity_cap and the cultivation intensity do not combine")
            lam, ref, gross_lam, crop_used, intensity = self._intensity_split(
                ctx, lam, ref, gross_lam, alpha, farm, arable
            )
            crop_worked = crop_used
            # the other livelihoods on the land outside this year's cropland
            self._land_extra = self._other_land(ctx, crop_used) if self._swida_land() else None
            try:
                other_gross, other_ref, harvest, _ = self.land(ctx, crop_used, water)
            finally:
                self._land_extra = None
            other = np.array([lv.labour_days is None for lv in self.table])
            gross_lam[other] = other_gross[other]
            ref[other] = other_ref[other]
            lam[other] = nu[other, None] * other_gross[other]
        rates = self.rates
        substeps = 0
        active = self._active(ctx, pop)
        cap_ratio = self.labour_cap  # docs/p7-scale.md step 3 (None by default)
        low = None if cap_ratio is None else low_cap(lam, ref, cap_ratio)
        if p.labour_shares is not None or rates is None:
            # fixed shares, or equal marginal products every year (before P4.5)
            labour, wage = allocate(lam, ref, alpha, farm, p.labour_shares, low=low)
            shares = np.where(farm > 0, labour / np.maximum(farm, 1e-300), 0.0)
            next_shares = shares
        else:
            if self._budget is not None and LABOUR_SHARES in ctx.state:
                # docs/p7-ret.md: the chosen days as they are (a livelihood without land
                # this year keeps its days, idle; they are not handed to the others)
                shares = self._shares(ctx, lam, ref, alpha, farm)
            else:
                shares, _ = labour_transition(
                    self._shares(ctx, lam, ref, alpha, farm),
                    lam,
                    ref,
                    alpha,
                    farm,
                    rates,
                    0.0,
                    0.0,
                    cap=cap,
                    low=low,
                )
            labour = shares * farm[None, :]
            groups = self._transition_groups(ctx)
            e_w = None
            revert = False
            if intensity is not None and getattr(self._budget, "herd_entry", False):
                # docs/p7-rep.md R3: no start of the herds from labour-free land
                from eranshahr.systems.entry import herd_rows

                herds = herd_rows(self.table)
                idle = np.clip(shares[herds], 0.0, None).sum(axis=0) <= 0
                e_w = np.where(herds[:, None] & idle[None, :], 0.0, ref)
                revert = bool(getattr(self._budget, "herd_revert", False))  # design §5.2
            if active is None:
                next_shares, substeps = labour_transition(
                    shares, lam, ref, alpha, farm, rates, param(p.entry_rate), ctx.dt, cap=cap,
                    groups=groups, entry_weights=e_w, revert_entry=revert, low=low,
                )  # fmt: skip
            else:
                next_shares = shares.copy()
                next_shares[:, active], substeps = labour_transition(
                    shares[:, active],
                    lam[:, active],
                    ref[:, active],
                    alpha,
                    farm[active],
                    rates,
                    param(p.entry_rate),
                    ctx.dt,
                    cap=None if cap is None else _cap_kn(cap, lam.shape)[:, active],
                    groups=None if groups is None else groups[active],
                    entry_weights=None if e_w is None else e_w[:, active],
                    revert_entry=revert,
                    low=None if low is None else low[:, active],
                )
        y = output(lam, ref, alpha, labour, cap, low)  # average-year net output
        if low is not None and p.labour_shares is None and rates is not None:
            # docs/p7-returns-design.md §3.3: w̄ = Σ W / N_f with the cap's labour weights
            w_k = labour_weights(lam, ref, alpha, labour, low)
            wage = np.where(farm > 0, w_k.sum(axis=0) / np.maximum(farm, 1e-300), 0.0)
        elif p.labour_shares is None and rates is not None:
            # the labour-weighted marginal product: Σ_k (1 - a_k) Y_k / H
            y_mp = y
            if cap is not None:  # no marginal product beyond the cap (diagnostic)
                with np.errstate(invalid="ignore"):  # inf x 0 (no land): not over
                    y_mp = np.where(labour > _cap_kn(cap, labour.shape) * ref, 0.0, y)
            wage = np.where(
                farm > 0,
                ((1.0 - alpha)[:, None] * y_mp).sum(axis=0) / np.maximum(farm, 1e-300),
                0.0,
            )
        season = None
        if p.season_days not in ("full", "annual"):
            raise ValueError(f"season_days must be 'full' or 'annual', got {p.season_days!r}")
        two_seasons = p.season_days == "full" and self._budget is None
        if p.seasons is not None and two_seasons:  # docs/p7-cap.md §2k (docs/p7-ret.md §2)
            season = self._seasonal(ctx, lam, ref, alpha, farm, shares, rates)
            if season is not None:
                o = season.nodes
                shares = shares.copy()
                next_shares = next_shares.copy()
                labour = labour.copy()
                y = y.copy()
                wage = np.asarray(wage, dtype=np.float64).copy()
                shares[:, o], next_shares[:, o] = season.merged, season.merged_next
                labour[:, o], y[:, o], wage[o] = season.labour, season.output, season.wage
        entry_split = None
        bud_entry = getattr(self._budget, "entry", None) if intensity is not None else None
        if bud_entry is not None and LABOUR_SHARES in ctx.state and arable is not None:
            # docs/p7-rep.md R3: the herds' potential this year (outside the cropland; the
            # crops' full_gross has none for them under land_once)
            self._herd_lam = lam if getattr(self._budget, "herd_entry", False) else None
            next_shares, entry_split = self._entry(ctx, shares, next_shares, full_gross, farm,
                                                   arable)  # fmt: skip
        eps = self._harvest_factor(ctx)
        y_gross = y / nu[:, None]
        gross = eps[None, :] * y_gross
        # losses scale with this year's harvest; seed and fodder are what an average
        # year needs, taken before the producers eat (a bad year hits the net harder)
        lost = loss_s[:, None] * gross
        seed = np.minimum(seed_s[:, None] * y_gross, gross - lost)
        fodder = np.minimum(fodder_s[:, None] * y_gross, gross - lost - seed)
        produced = (gross - lost - seed - fodder).sum(axis=0)
        # rent: feeds the non-farm people here first, then the cities, then the state
        rent = theta * produced
        local = np.minimum(rent, need * nonfarm)
        unfed = need * nonfarm - local
        town_unfed = np.where(nonfarm > 0, unfed * townsfolk / np.maximum(nonfarm, 1e-300), 0.0)
        if len(ids):
            of = np.where(
                dwellers[None, :] > 0, dwellers_of / np.maximum(dwellers, 1e-300)[None, :], 0.0
            )
            want = of * town_unfed[None, :]  # (C, N): each city's unfed townsfolk (kg)
            demand = want.sum(axis=1)
        else:
            want = np.zeros((0, n))
            demand = np.zeros(0)
        exports, city_imports, flow = self.provision(ctx, rent - local, demand)
        got = np.where(demand > 0, city_imports / np.maximum(demand, 1e-300), 0.0)
        imports = (want * got[:, None]).sum(axis=0) if len(ids) else np.zeros(n)
        state_grain = rent - local - exports  # the tax base
        # granaries: spoil, fill from the state's grain up to capacity, relieve shortfalls;
        # the rest is handed to the polity (soldiers; the remainder is exported)
        stock0 = (
            np.asarray(ctx.state[GRANARY], dtype=np.float64)
            if GRANARY in ctx.state
            else np.zeros(n)
        )
        spoiled = param(p.granary_spoilage) * stock0
        stock = stock0 - spoiled
        capacity = param(p.granary_size) * need * pop
        stored = np.minimum(state_grain, np.maximum(0.0, capacity - stock))
        stock = stock + stored
        eaten = (1.0 - theta) * produced + local + imports
        demand_food = need * pop
        # relief only in famine: up to the famine threshold, not to the full need
        relief = param(p.relief_threshold) * demand_food
        drawn = np.minimum(stock, np.maximum(0.0, relief - eaten))
        stock = stock - drawn
        food = eaten + drawn
        to_state = state_grain - stored
        rent_k: Any = theta
        imports_k = imports
        elite_local = elite_in = np.zeros(n)
        if p.state_grain == "elite":
            # the ruling households eat the state's grain: in the cities it reaches,
            # the rest where it was raised (docs/global.md §4.4)
            elite_local, elite_in, reach = self.elite_grain(ctx, to_state, dwellers_of)
            food = food + elite_local + elite_in
            rent_k = theta * reach  # the rent that leaves a node, for the capacities
            imports_k = imports + elite_in
        elif p.state_grain != "export":
            raise ValueError(f"state_grain must be 'export' or 'elite', got {p.state_grain!r}")
        ratio = np.where(demand_food > 0, food / np.maximum(demand_food, 1e-300), 1e9)
        if active is None:
            k_food = food_capacity(
                lam,
                ref,
                alpha,
                shares,
                pop,
                need,
                imports_k,
                rent_share=rent_k,
                nonfarm=sigma,
                town=room,
                town_farmers=s_pu,
                cap=cap,
                low=low,
            )
        else:
            assert self._k_food is not None

            def cols(x: Any) -> Any:
                a = np.asarray(x)
                return a[..., active] if a.ndim and a.shape[-1] == n else x

            k_food = self._k_food.copy()
            k_food[active] = food_capacity(
                lam[:, active],
                ref[:, active],
                alpha,
                shares[:, active],
                pop[active],
                need,
                cols(imports_k),
                rent_share=cols(rent_k),
                nonfarm=sigma,
                town=cols(room),
                town_farmers=s_pu,
                cap=None if cap is None else _cap_kn(cap, lam.shape)[:, active],
                low=None if low is None else low[:, active],
            )
        if p.active_nodes:
            self._k_food = np.asarray(k_food, dtype=np.float64).copy()
        capacity_now = self._capacity_due(ctx)
        if capacity_now:
            self._capacity = subsistence_population(
                lam,
                ref,
                alpha,
                need,
                imports_k,
                rent_share=rent_k,
                nonfarm=sigma,
                town=room,
                town_farmers=s_pu,
                shares=p.labour_shares,
                cap=cap,
                low=low,
            )
        if season is not None:  # the two-season capacities (docs/p7-cap.md §2k)
            o = season.nodes
            two = np.concatenate([season.winter_potential, season.summer_potential])
            two_ref = np.concatenate([ref[:, o], ref[:, o]])
            low_two = (
                None if cap_ratio is None else low_cap(two, two_ref, np.r_[cap_ratio, cap_ratio])
            )
            k_food = np.asarray(k_food, dtype=np.float64).copy()
            k_food[o] = food_capacity(
                two,
                np.concatenate([ref[:, o], ref[:, o]]),
                np.concatenate([alpha, alpha]),
                np.concatenate([season.winter_shares, season.summer_shares]),
                pop[o],
                need,
                np.asarray(imports_k)[o] if np.ndim(imports_k) else imports_k,
                rent_share=np.asarray(rent_k)[o] if np.ndim(rent_k) else rent_k,
                nonfarm=sigma,
                town=room[o],
                town_farmers=s_pu,
                low=low_two,
            )
            if p.active_nodes:
                self._k_food = k_food.copy()
            if capacity_now:
                assert self._capacity is not None
                self._capacity = np.asarray(self._capacity, dtype=np.float64).copy()
                self._capacity[o] = seasonal_subsistence(
                    season.winter_potential,
                    season.summer_potential,
                    ref[:, o],
                    alpha,
                    need,
                    np.asarray(imports_k)[o] if np.ndim(imports_k) else imports_k,
                    rent_share=np.asarray(rent_k)[o] if np.ndim(rent_k) else rent_k,
                    nonfarm=sigma,
                    town=room[o],
                    town_farmers=s_pu,
                    low_ratio=cap_ratio,
                )
        k_star = self._capacity
        assert k_star is not None
        for c, f in enumerate(ids):
            fl = flow[c]
            ctx.record(
                "provisioning",
                city=str(f),
                dwellers=float(dwellers_of[c].sum()),
                demand=float(demand[c]),
                imports=float(city_imports[c]),
                harvest_factor=float((fl @ eps) / fl.sum()) if fl.sum() > 0 else 1.0,
            )
        live = Livelihoods(
            self.names,
            lam,
            ref,
            alpha,
            labour,
            y,
            wage,
            townsfolk,
            sigma * rural,
            k_star,
            exports,
            imports,
            dict(zip(ids, city_imports.tolist(), strict=True)),
            k_food,
        )
        harvest = dataclasses.replace(harvest, harvest_factor=eps)
        total_pop = float(pop.sum())
        row: dict[str, float] = {
            "capacity": float(k_star.sum()) if capacity_now else float("nan"),
            "food_capacity": float(k_food.sum()),
            "transition_substeps": float(substeps),
            "land_computed": float(bool(self.land_computed) and self.land_computed[-1] == ctx.t),
            "population": total_pop,
            "urban": float(townsfolk.sum()),
            "city_dwellers": float(dwellers.sum()),
            "farm_share": float(labour.sum()) / max(total_pop, 1e-300),
            "food_per_person": float(food.sum()) / max(total_pop, 1e-300),
            "harvest_factor": float(gross.sum() / max(y_gross.sum(), 1e-300)),
            # the food balance (kg): production = seed + fodder + losses + food + to the
            # state + stock change + spoiled + exports - imports
            "production": float(gross.sum()),
            "seed": float(seed.sum()),
            "fodder": float(fodder.sum()),
            "losses": float(lost.sum()),
            "net_production": float(produced.sum()),
            "eaten_by_producers": float(((1.0 - theta) * produced).sum()),
            "eaten_nonfarm_local": float(local.sum()),
            "exports": float(exports.sum()),
            "imports": float(imports.sum()),
            "granary_drawn": float(drawn.sum()),
            "food": float(food.sum()),
            "to_state": float(to_state.sum()),
            "granary_in": float(stored.sum()),
            "granary_spoiled": float(spoiled.sum()),
            "granary_stock": float(stock.sum()),
            "state_grain": float(state_grain.sum()),
        }
        if p.state_grain == "elite":
            row["elite_local"] = float(elite_local.sum())
            row["elite_cities"] = float(elite_in.sum())
        if crop_worked is not None and crop_used is not None and arable is not None:
            mass = np.asarray(ctx.mass, dtype=np.float64)
            row["cropland"] = float((crop_worked * mass).sum())  # m², worked
            row["cropland_potential"] = float((crop_used * mass).sum())  # m², with the seed
            row["arable"] = float((arable * mass).sum())  # m²
        for k, name in enumerate(self.names):
            row[f"output_{name}"] = float(y[k].sum())
            row[f"gross_{name}"] = float(y_gross[k].sum())
            row[f"labour_{name}"] = float(labour[k].sum())
        ctx.record("production", **row)
        out: dict[str, Any] = {
            FOOD: Update(food, prov),
            FOOD_CAPACITY: Update(k_food, prov),
            FOOD_RATIO: Update(ratio, prov),
            SURPLUS: Update(to_state, prov),
            GRANARY: stock,
            HARVEST: harvest,
            LABOUR_SHARES: Update(np.ascontiguousarray(next_shares.T), land_prov),
            LIVELIHOODS: live,
        }
        if capacity_now:
            out[CARRYING_CAPACITY] = Update(k_star, prov)
        if crop_worked is not None:
            from eranshahr.systems.cropland import CROPLAND

            out[CROPLAND] = Update(crop_worked, land_prov)
        if intensity is not None:
            from eranshahr.systems.cropland import INTENSITY

            out[INTENSITY] = Update(intensity, land_prov)
            if p.cropland is not None and p.cropland.intensity.infield is not None:
                from eranshahr.systems.cropland import INFIELD

                out[INFIELD] = Update(self._infield, land_prov)
                diag = getattr(self, "_infield_diag", None)
                if diag is not None:  # docs/p7-theta.md
                    for key, val in diag.items():
                        out[key] = Update(val, land_prov)
            fb = getattr(self, "_fallow_out", None)
            if fb is not None:  # docs/p7-burn.md
                for key, val in fb.items():
                    out[key] = Update(val, land_prov)
        if p.seasons is not None:
            summer = np.zeros((n, len(self.table)))
            if season is not None:
                summer[season.nodes] = season.summer_next.T
            out[SUMMER_SHARES] = Update(summer, land_prov)
        if intensity is not None and self._budget is not None:  # docs/p7-ret.md
            from eranshahr.systems.clearing import BUDGET_LEDGER, LAND_SPLIT

            split_out = self._split if entry_split is None else entry_split
            out[LAND_SPLIT] = Update(np.ascontiguousarray(split_out), land_prov)
            out[BUDGET_LEDGER] = Update(self._ledger(farm, labour, lam, ref), land_prov)
        return out

    def _entry(
        self,
        ctx: SystemContext,
        shares: NDArray[np.float64],
        next_shares: NDArray[np.float64],
        full_gross: NDArray[np.float64],
        farm: NDArray[np.float64],
        arable: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``docs/p7-entry.md``, :mod:`eranshahr.systems.entry`: the nodes whose crop
        enterprise has no days are judged (when :func:`~eranshahr.systems.entry.triggered`:
        their crop knowledge or tools changed, the first run, with ``trigger="land"`` also a
        land recompute; counts and time in :attr:`entry_log`) and those with entry get the
        crop share ``1/m`` next year (the other livelihoods give it up in proportion) and the
        entry's land split. Returns next year's shares ``(K, N)`` and the land split ``(N, 2)``;
        the decisions in :attr:`entry_record` (node -> :func:`~eranshahr.systems.entry.judge`).
        With ``BudgetParams.herd_entry`` (``docs/p7-rep.md`` R3) the nodes whose herds have no
        labour are judged too (the herds apart from the crops; decisions in
        :attr:`entry_herd_record`) and those with entry get the herd share ``1/m`` (from the
        livelihoods outside the herds, in proportion)."""
        from eranshahr.systems.entry import (
            herd_candidates,
            herd_rows,
            judge,
            judge_batch,
            moved_herd,
            triggered,
        )
        from eranshahr.systems.knowledge import KNOWN_TOOLS

        n = len(farm)
        crops = np.array([lv.labour_days is not None for lv in self.table])
        known = ctx.state.get(KNOWN_CROPS, None)
        knows = np.zeros((len(self.table), n), dtype=bool)
        for k in np.flatnonzero(crops):
            key = self.table[k].crop
            if known is None or key is None:
                knows[k] = True
            elif key in known.keys:
                knows[k] = np.asarray(known.known[:, known.index(key)], dtype=bool)
        rows = knows & (np.asarray(full_gross) > 0)
        zero = np.clip(shares[crops], 0.0, None).sum(axis=0) <= 0
        cand = zero & rows.any(axis=0) & (farm > 0) & (arable > 0)
        kc = None if known is None else np.asarray(known.known, dtype=bool).copy()
        kt = None
        if KNOWN_TOOLS in ctx.state:
            kt = np.asarray(ctx.state[KNOWN_TOOLS].known, dtype=bool).copy()
        land_now = bool(self.land_computed) and abs(self.land_computed[-1] - ctx.t) < 1e-9
        ep = self._budget.entry
        trig = triggered(self._entry_prev, (kc, kt), n, land_recomputed=land_now,
                         trigger=ep.trigger)  # fmt: skip
        self._entry_prev = (kc, kt)
        m = float(self.params.cropland.intensity.infield.settlement)
        delta = 1.0 / m
        out = next_shares.copy()
        split = np.asarray(self._split, dtype=np.float64).copy()
        self.entry_record = {}
        judged = np.flatnonzero(cand & trig)
        start = time.perf_counter()
        asks = [(int(node), float(farm[node]), float(arable[node]),
                 [int(k) for k in np.flatnonzero(rows[:, node])]) for node in judged]  # fmt: skip
        herd_on = bool(getattr(self._budget, "herd_entry", False))
        judged_h = np.zeros(0, dtype=np.intp)
        if herd_on:  # docs/p7-rep.md R3: the herds judged like the crops (their own decision)
            herds = herd_rows(self.table)
            knows_h = np.zeros((len(self.table), n), dtype=bool)
            for k in np.flatnonzero(herds):
                key = self.table[k].crop
                if known is None:
                    knows_h[k] = True
                elif key in known.keys:
                    knows_h[k] = np.asarray(known.known[:, known.index(key)], dtype=bool)
            rows_h = knows_h & (np.asarray(self._herd_lam) > 0)
            idle_h = np.clip(shares[herds], 0.0, None).sum(axis=0) <= 0
            need_arable = not getattr(self._budget, "herd_without_arable", False)  # §5.2
            cand_h = herd_candidates(idle_h, rows_h, farm, arable, need_arable)
            judged_h = np.flatnonzero(cand_h & trig)
            asks = asks + [(int(node), float(farm[node]), float(arable[node]),
                            [int(k) for k in np.flatnonzero(rows_h[:, node])])
                           for node in judged_h]  # fmt: skip
        # docs/p7-alloc.md §4: with ``batch`` the same decisions on one mesh
        done = judge_batch(self, ctx, asks) if ep.batch else [judge(self, ctx, *a) for a in asks]
        done_h = done[len(judged) :]
        done = done[: len(judged)]
        for node, res in zip(judged, done, strict=True):
            self.entry_record[int(node)] = res
            if res["crop"] is None:
                continue
            col = np.where(crops, 0.0, np.clip(out[:, node], 0.0, None))
            tot = float(col.sum())
            if tot < delta:
                continue
            col = col * (1.0 - delta / tot)
            col[res["crop"]] = delta
            out[:, node] = col
            split[node] = res["q"][:2]
        self.entry_herd_record = {}
        for node, res in zip(judged_h, done_h, strict=True):  # docs/p7-rep.md R3
            self.entry_herd_record[int(node)] = res
            if res["crop"] is None:
                continue
            if float(np.where(herds, 0.0, np.clip(out[:, node], 0.0, None)).sum()) < delta:
                continue
            out[:, node] = moved_herd(out[:, node], herds, int(res["crop"]), delta)
        log = {  # docs/p7-trig.md: counts and wall time (not state)
            "t": float(ctx.t), "candidates": int(cand.sum()), "judged": len(judged),
            "entered": sum(r["crop"] is not None for r in self.entry_record.values()),
            "land_recomputed": land_now, "seconds": time.perf_counter() - start,
        }  # fmt: skip
        if herd_on:
            log["herd_candidates"] = int(cand_h.sum())
            log["herd_judged"] = len(judged_h)
            log["herd_entered"] = sum(
                r["crop"] is not None for r in self.entry_herd_record.values()
            )
        self.entry_log.append(log)
        return out, split

    def _ledger(
        self,
        farm: NDArray[np.float64],
        labour: NDArray[np.float64],
        lam: NDArray[np.float64],
        ref: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """``docs/p7-ret.md``: the year's realised person-days and land
        (:data:`~eranshahr.systems.clearing.LEDGER_COLUMNS`) ``(N, C)``."""
        from eranshahr.systems.clearing import LEDGER_COLUMNS

        p = self.params
        n = len(farm)
        work = float(param(p.work_days))
        crops = np.array([lv.labour_days is not None for lv in self.table])
        has = (lam > 0) & (ref > 0)
        days = np.clip(labour, 0.0, None) * work
        split = self._split
        crop_days = days[crops].sum(axis=0)
        cult_k = days[crops] * np.clip(1.0 - split.sum(axis=1), 0.0, 1.0)[None, :]
        burn = self._budget_burn or {}
        zero = np.zeros(n)
        spent = np.asarray(burn.get("clear_spent", zero), dtype=np.float64)
        chosen = split[:, 0] * crop_days
        seasons = p.seasons or {}
        win = np.array([seasons.get(lv.name) == "winter" for lv in self.table])
        summ = np.array([seasons.get(lv.name) == "summer" for lv in self.table])
        total = days.sum(axis=0)
        stock = (self._budget_stock or {}).get("infield_stock", zero)
        cult_on = np.where(has[crops], cult_k, 0.0).sum(axis=0)
        s_idle = zero if self._season_idle is None else np.asarray(self._season_idle)
        s_idle = np.minimum(np.where(cult_on > 0, s_idle, 0.0), cult_on)
        cols = {
            "available": work * farm,
            "clear_chosen": chosen,
            "clear_spent": spent,
            "clear_idle": np.clip(chosen - spent, 0.0, None),
            "maint": split[:, 1] * crop_days,
            "cult": cult_on - s_idle,
            "cult_idle": np.where(has[crops], 0.0, cult_k).sum(axis=0) + s_idle,
            "other": np.where(has[~crops], days[~crops], 0.0).sum(axis=0),
            "other_idle": np.where(has[~crops], 0.0, days[~crops]).sum(axis=0),
            "days_winter_rows": days[win].sum(axis=0),
            "days_summer_rows": days[summ].sum(axis=0),
            "days_year_rows": days[~(win | summ)].sum(axis=0),
            "over": np.clip(total - work * farm, 0.0, None),
            "seed_free_ha": burn.get("seed_free_ha", zero),
            "seed_paid_ha": burn.get("seed_paid_ha", zero),
            "fire_seed": burn.get("fire_seed", zero),
            "fire_paid": burn.get("fire_paid", zero),
            "infield_stock": stock,
            "season_idle": s_idle,
        }
        return np.ascontiguousarray(
            np.stack([np.asarray(cols[c], dtype=np.float64) for c in LEDGER_COLUMNS], axis=1)
        )


@dataclass(frozen=True, eq=False)
class _Seasonal:
    """The two-season economies of :meth:`ProductionSystem._seasonal` at ``nodes``
    (columns): the winter and summer potentials, this year's and next year's shares, the
    merged shares (summer rows from the summer economy), the labour (persons; year-round
    livelihoods the mean of the seasons), the output and the wage (both seasons)."""

    nodes: NDArray[np.intp]
    winter_potential: NDArray[np.float64]
    summer_potential: NDArray[np.float64]
    winter_shares: NDArray[np.float64]
    summer_shares: NDArray[np.float64]
    summer_next: NDArray[np.float64]
    merged: NDArray[np.float64]
    merged_next: NDArray[np.float64]
    labour: NDArray[np.float64]
    output: NDArray[np.float64]
    wage: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class _LandMemo:
    """The last land computation: the key of its exact inputs (the samples other than
    the climate, by value), the world and mesh it was made for (pinned: the same
    objects, not just equal ids), the precipitation and temperature it used, its results
    and the routing graph it used (or ``None``)."""

    key: str
    world: Pin
    mesh: Pin
    precipitation: NDArray[np.float64]
    temperature: NDArray[np.float64]
    potential: NDArray[np.float64]
    reference: NDArray[np.float64]
    harvest: Harvest
    graph: Any
    ice: NDArray[np.float64] | None = None
    """The ice share it used (:attr:`ProductionParams.ice_layer`), or ``None``."""
    parts: Any = None
    """Whole-land mode (``docs/p7-acct.md``): the crops' potentials per land class."""


def _fallow_rules(fp: Any, names: list[str], burned: NDArray[np.bool_]) -> list[NDArray[np.int64]]:
    """The groups of crop systems with the same fallow rule (``docs/p7-acct.md``): the
    same ``τ_p``, ``χ`` (or constant ``τ_f``) and burning."""
    keys: list[tuple[Any, ...]] = []
    for nm, b in zip(names, burned, strict=True):
        tf = (fp.fallow_years or {}).get(nm) if fp.fallow_years is not None else fp.chi.get(nm)
        keys.append((fp.cropping_years.get(nm), tf, bool(b)))
    out: list[NDArray[np.int64]] = []
    for key in dict.fromkeys(keys):
        out.append(np.array([i for i, k in enumerate(keys) if k == key], dtype=np.int64))
    return out


def _pooled_fallow(
    p0: NDArray[np.float64],
    f0: NDArray[np.float64],
    system: NDArray[np.float64],
    tau_p: NDArray[np.float64],
    tau_f: NDArray[np.float64],
    dt: float,
    groups: list[NDArray[np.int64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """:func:`~eranshahr.systems.fallow.fallow_step` on the land of each group of crop
    systems with the same fallow rule (``docs/p7-acct.md``): the land keeps its cropped
    and fallow history when its crop changes within the group, so only the group's net
    growth is new land; ``P`` and ``F`` go back to the crops in proportion to their system
    land. Returns ``P``, ``F``, the land back from fallow and the new land ``(ċ)₊ dt``
    ``(K_c, N)`` (each group's on its crops in proportion to their system land)."""
    from eranshahr.systems.fallow import fallow_step

    cropped = np.zeros_like(system)
    fallow = np.zeros_like(system)
    back = np.zeros_like(system)
    opened = np.zeros_like(system)
    for rows in groups:
        c1 = system[rows].sum(axis=0)
        pg0, fg0 = p0[rows].sum(axis=0), f0[rows].sum(axis=0)
        r0 = int(rows[0])
        pg, fg, bg = fallow_step(pg0, fg0, c1, tau_p[r0], tau_f[r0], dt)
        og = np.clip(c1 - (pg0 + fg0), 0.0, None)
        w = np.where(c1 > 0, system[rows] / np.where(c1 > 0, c1, 1.0), 0.0)
        c0 = pg0 + fg0  # all of a group's land gone: what came back was last year's
        w0 = np.where(c0 > 0, (p0[rows] + f0[rows]) / np.where(c0 > 0, c0, 1.0), 0.0)
        cropped[rows] = w * pg
        fallow[rows] = w * fg
        back[rows] = np.where(c1 > 0, w, w0) * bg
        opened[rows] = w * og
    return cropped, fallow, back, opened


def _ice_drift(before: NDArray[np.float64] | None, now: NDArray[np.float64]) -> float:
    """The largest change of the ice share at a node (inf without a previous one)."""
    if before is None or before.shape != now.shape:
        return float("inf")
    return float(np.abs(now - before).max(initial=0.0))


def _model_origin(name: str) -> Any:
    from eranshahr.core.provenance import Provenance, Source, SourceKind

    return Provenance.of(Source(SourceKind.MODEL, name))
