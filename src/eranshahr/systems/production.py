"""Food production and carrying capacity, by source.

Per mesh node ``i`` (area ``m_i``, its lumped mass) and year the capacity (persons fed
in an average year) is the sum of what each source feeds, every one a documented model
with scenario parameters (:class:`ProductionParams`); nothing is fitted per node::

    K = K_rain + K_irr + K_gw + K_past + K_fish - X + I

**Cropland** (``C``, HYDE's cropland fraction held at the land-use year: the cultivated
land is not an outcome of the run). Net yield (kg grain equivalent per m² of cropland
per year, after fallow and seed)::

    y_rain = y_max * tech * soil * f_T(T) * f_W(P) * κ(P)          rain-fed
    y_irr  = y_max * tech * soil * f_T(T) * ψ * s                  irrigated

- ``f_T``: temperature trapezoid of the mean annual temperature ``T`` (°C): 0 below
  ``T0``, 1 from ``T1`` to ``T2``, 0 above ``T3``;
- ``f_W = clip((P - P_min) / (P_opt - P_min), 0, 1)``, ``P`` precipitation (mm/yr);
- ``κ(P) = 1 + (κ_max - 1) clip((P - P_opt) / (P_wet - P_opt), 0, 1)``: **cropping
  intensity**. ``y_max`` is the yield of dry farming with half the land in bare fallow
  each year; where rain allows, land is cropped every year (and wet lowlands grow rice):
  up to ``κ_max = 2`` crops per fallow cycle at ``P_wet``. This is why the humid Caspian
  lowlands feed far more people per cropland than the dry-farmed plateau;
- ``ψ``: irrigated yield over the best rain-fed (dry-farming) yield; ``s`` the
  irrigation supply (layer ``irrigation_supply``, 1 normal; a drought lowers it).

``K_rain = y_rain (1 - ι - g_w) C m / need`` and ``K_irr = y_irr ι C m / need``, with
``ι`` the irrigated share of the cropland from HYDE (river and canal irrigation,
raised near rivers by the ``irrigation`` effect) and ``g_w`` the share irrigated from
groundwater:

**Groundwater (qanats, springs, oases).** Precipitation recharges aquifers,
``R_i = ρ max(0, P_i - P_r) m_i L_i`` (m³/yr, ``L`` the land fraction). Groundwater
flows down the terrain: each node drains to its steepest-descent mesh neighbour (none
at a pit or the domain edge), and the water arriving at a node is its recharge plus
what its upslope neighbours passed on
(``A_i = R_i + Σ_{j -> i} (A_j - E_j)``, computed in order of descending elevation).
At a node with cropland, slope below ``s_max`` (alluvial fans and plains, where qanats
and wells are dug; mountain slopes only recharge), and irrigation worth having
(``ψ > f_W κ``: irrigated beats rain-fed at full supply) and not on a salt flat, the
extraction is ``E_i = min(η A_i, w (1 - ι) C_i m_i)``, ``η`` the
extraction efficiency (the share of the passing groundwater the qanats capture), ``w``
the irrigation water duty (m/yr); ``g_w = E_i / (w C_i m_i)``. This is mountain-front
recharge reaching piedmont qanats and the springs of desert oases (Yazd, Kerman,
Tabas: their water falls on the mountains); it responds to the climate with the
precipitation (no aquifer storage is modelled: a drought lowers it at once).
``K_gw = y_irr g_w C m / need`` (with ``s = 1``: rivers do not feed qanats).

**Pastoralism.** On the land not under crops, forage is the Miami-model net primary
production ``NPP = min(3000 (1 - e^{-0.000664 P}), 3000 / (1 + e^{1.315 - 0.119 T}))``
g m-2 yr-1 dry matter (Lieth 1975), less closed forest (``g`` falls linearly from 1
at ``P_forest`` to ``g_min`` at ``P_closed``: the Hyrcanian forests; no forest below
``T_tree``, above the treeline), times the usable share ``a(P)`` (0 at ``P_a0``, 1 at
``P_a1``: aridity) and nothing on salt flats (``salt``: nodes within ``h_salt`` above
the sink of an arid closed basin, :func:`salt_flats`; also no groundwater there)::

    K_past = max(L - C, 0) m * NPP * g(P, T) * a(P) * (1 - salt) * φ_past / F_person

``φ_past`` the share of NPP turned into herders' food through livestock (above-ground
share × proper use × offtake) and ``F_person`` the forage one pastoralist's herd eats
(about 4 tropical livestock units of 2.3 t DM/yr each). Defaults give 0.5-3 persons/km²
in desert to steppe, the order of nomad densities.

**Fishing.** Open water within ``r_fish`` of a landing (the nearest node at least half
land) yields fish landed there: ``y_fish`` (kg/m²/yr) on the shelf (depth up to
``d_shelf``), ``deep_ratio`` of that beyond, times the layer ``fish_productivity``
(1 if absent: a scenario sets 0 for hypersaline Urmia). Rivers yield ``y_river`` per
m² of channel (width × length of the river layer, landed at the nearest node). Fish is
converted to grain equivalent by ``fish_grain`` (energy of fresh fish / grain)::

    K_fish = fish_grain * Σ yield * area / need

**Urban provisioning** (``cities`` feature layer present; the cities' ``population``
property is their urban population ``U_c``, needing food grown elsewhere). A share
``τ`` (rents, taxes, the market) of each node's food production (rain-fed, irrigated,
groundwater, pastoral, fish) is available to cities, reaching city ``c`` with the
accessibility ``a_ic = exp(-c_ic / λ_g)`` (``c_ic`` the cheapest route cost from the
node to the city on the routing graph: roads, rivers downstream, the sea) split among
cities by their pull ``U_c a_ic``::

    o_ic = τ K_i a_ic * U_c a_ic / Σ_c' U_c' a_ic'
    I_c  = min(U_c, Σ_i o_ic)            imports of city c (persons fed)
    X_i  = Σ_c o_ic I_c / Σ_j o_jc       exports of node i

so total capacity is conserved, and a broken route (a war, a blocked river, a moved
road) raises ``c_ic``, cuts the city's imports and starves it.

**This year's food.** The harvest varies around ``K`` by a factor ``ε`` (lognormal,
mean 1, log-sd ``σ_h``) per climate cell; farming needs hands::

    F = need * [ε (K - I) min(1, P_pop / (ℓ (K - I))) + ε_I I]

``ε_I`` the export-weighted harvest factor of a city's suppliers; ``food_ratio = F /
(need P_pop)``, ``surplus = max(0, F - need P_pop)``.

Outputs (state): ``carrying_capacity``, ``food``, ``food_ratio``, ``surplus`` (nodal,
with the assumption sources of the layers behind them), ``capacity_sources`` (a
:class:`CapacitySources`: the terms above per node) and ``harvest`` (a
:class:`Harvest`, for explaining famines); table ``production`` (totals by source) and
``provisioning`` (per city: demand, imports, mean supply cost). Defaults: see
:class:`ProductionParams` and ``docs/p4-engine.md`` §2.1.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from eranshahr.core.uncertain import Param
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
    CAPACITY_SOURCES,
    CARRYING_CAPACITY,
    FOOD,
    FOOD_RATIO,
    HARVEST,
    POLITIES,
    POPULATION,
    SURPLUS,
    cached,
    membership,
)

__all__ = [
    "FISH_PRODUCTIVITY",
    "SOURCES",
    "CapacitySources",
    "Harvest",
    "ProductionParams",
    "ProductionSystem",
    "closed_basins",
    "cropping_intensity",
    "groundwater_extraction",
    "miami_npp",
    "salt_flats",
    "trapezoid",
    "water_factor",
]

FISH_PRODUCTIVITY = "fish_productivity"
"""Optional layer: fish yield of open water relative to the default (1)."""

SOURCES = ("rainfed", "irrigated", "groundwater", "pastoral", "fish", "exports", "imports")
"""The terms of :class:`CapacitySources`, in the order of the module docstring."""


@dataclass(frozen=True)
class ProductionParams:
    """Parameters of :class:`ProductionSystem` (see the module docstring)."""

    yield_max: Param = 0.015
    """``y_max``: net dry-farming yield in optimal conditions, kg m-2 yr-1 (200 kg/ha/yr:
    ~500-600 kg/ha gross, half the land fallow each year, a fifth kept as seed)."""
    irrigated_ratio: Param = 1.6
    """``ψ``: irrigated yield over the best dry-farming yield."""
    need: Param = 250.0
    """Grain equivalent a person needs per year (kg)."""
    precip_min: Param = 150.0
    precip_opt: Param = 550.0
    precip_wet: Param = 1000.0
    """``P_wet``: precipitation (mm/yr) of full cropping intensity."""
    intensity_max: Param = 2.0
    """``κ_max``: crops per dry-farming fallow cycle where rain is ample."""
    temp: tuple[float, float, float, float] = (0.0, 8.0, 26.0, 33.0)
    """``(T0, T1, T2, T3)`` of the temperature trapezoid (°C)."""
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
    # pastoralism
    pastoral_offtake: Param = 0.025
    """``φ_past``: share of NPP becoming herders' food."""
    forage_per_person: Param = 10_000.0
    """``F_person`` (kg DM/yr)."""
    forest_precip: tuple[float, float] = (600.0, 1000.0)
    """``(P_forest, P_closed)`` (mm/yr)."""
    forest_grazing: Param = 0.3
    """``g_min``: grazing under closed forest relative to open land."""
    forest_temp: tuple[float, float] = (4.0, 8.0)
    """``(T_tree, T_forest)`` (°C): no closed forest below ``T_tree`` (above the treeline:
    alpine summer pastures), full forest effect from ``T_forest``."""
    pastoral_precip: tuple[float, float] = (50.0, 200.0)
    """``(P_a0, P_a1)`` (mm/yr): the usable share of the forage rises from 0 to 1 between
    them (aridity: below ~200 mm grazing is ephemeral and tied to scarce wells)."""
    # salt flats (playas and kavirs)
    salt_relief: Param = 50.0
    """``h_salt`` (m): nodes this close above the terminal sink of an arid closed basin
    are salt flats (no pasture, saline groundwater)."""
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
    """The city feature layer (no provisioning if absent)."""
    marketed_share: Param = 0.2
    """``τ``."""
    supply_scale: Param = 150_000.0
    """``λ_g`` (route cost, metre-equivalents)."""
    # the year's harvest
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


@dataclass(frozen=True, eq=False)
class CapacitySources:
    """The capacity terms (persons per node) of the module docstring: ``rainfed``,
    ``irrigated``, ``groundwater``, ``pastoral``, ``fish``, ``exports`` (>= 0, taken
    away) and ``imports`` (>= 0, at city nodes); ``city_imports`` per city id."""

    rainfed: NDArray[np.float64]
    irrigated: NDArray[np.float64]
    groundwater: NDArray[np.float64]
    pastoral: NDArray[np.float64]
    fish: NDArray[np.float64]
    exports: NDArray[np.float64]
    imports: NDArray[np.float64]
    city_imports: Mapping[Any, float] = field(default_factory=dict)

    @property
    def local(self) -> NDArray[np.float64]:
        """What the node's own land and water feed."""
        out: NDArray[np.float64] = (
            self.rainfed + self.irrigated + self.groundwater + self.pastoral + self.fish
        )
        return out

    @property
    def total(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.local - self.exports + self.imports
        return out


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


def cropping_intensity(
    p: NDArray[np.float64], p_opt: float, p_wet: float, k_max: float
) -> NDArray[np.float64]:
    """``κ(P)``: 1 up to ``p_opt``, linear to ``k_max`` at ``p_wet``."""
    out: NDArray[np.float64] = 1.0 + (k_max - 1.0) * np.clip(
        (p - p_opt) / max(p_wet - p_opt, 1e-12), 0.0, 1.0
    )
    return out


def miami_npp(p: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Miami-model net primary production (Lieth 1975), kg DM m-2 yr-1."""
    npp_p = 3000.0 * (1.0 - np.exp(-0.000664 * np.clip(p, 0.0, None)))
    npp_t = 3000.0 / (1.0 + np.exp(1.315 - 0.119 * t))
    out: NDArray[np.float64] = 1e-3 * np.minimum(npp_p, npp_t)
    return out


def downslope(mesh: Any, z: NDArray[np.float64]) -> NDArray[np.intp]:
    """Each node's steepest-descent mesh neighbour (``-1`` at a pit)."""
    e = np.asarray(mesh.edges, dtype=np.intp)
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


def closed_basins(
    receiver: NDArray[np.intp], order: NDArray[np.intp], area: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Per node: the terminal node its downslope path ends at (a pit or a node on the
    domain edge) and, per terminal node, the area draining to it (``area`` summed;
    ``order`` upslope first, as for :func:`groundwater_extraction`)."""
    term = np.arange(len(receiver), dtype=np.intp)
    rec = receiver.tolist()
    t = term.tolist()
    for i in order[::-1].tolist():  # downslope first
        j = rec[i]
        if j >= 0:
            t[i] = t[j]
    term = np.asarray(t, dtype=np.intp)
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
    order: NDArray[np.intp],
    efficiency: NDArray[np.float64],
    demand: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Route ``recharge`` (m³/yr per node) down ``receiver`` in ``order`` (upslope
    first); at each node extract ``min(efficiency * arriving, demand)``. Returns the
    arriving water and the extraction per node."""
    arriving = np.asarray(recharge, dtype=np.float64).copy()
    rec = receiver.tolist()
    eff = efficiency.tolist()
    dem = demand.tolist()
    arr = arriving.tolist()
    tk = [0.0] * len(arr)
    for i in order.tolist():
        a = arr[i]
        e = min(eff[i] * a, dem[i])
        tk[i] = e
        j = rec[i]
        if j >= 0:
            arr[j] += a - e
    return np.array(arr), np.array(tk)


class ProductionSystem(System):
    """Production and carrying capacity by source (see the module docstring)."""

    def __init__(self, params: ProductionParams | None = None, *, name: str = "production"):
        self.params = params or ProductionParams()
        self.name = name
        self.lagged = (POPULATION,)
        self.outputs = (CARRYING_CAPACITY, FOOD, FOOD_RATIO, SURPLUS, HARVEST, CAPACITY_SOURCES)
        self.step = 1.0

    def _land_use(self, ctx: SystemContext) -> tuple[Sample, Sample]:
        year = self.params.land_use_year
        t = ctx.t0 if year is None else float(year)
        return ctx.sample(CROPLAND_FRACTION.name, t), ctx.sample(IRRIGATED_FRACTION.name, t)

    # -- sources ----------------------------------------------------------------------

    def _terrain(self, ctx: SystemContext) -> tuple[NDArray[np.intp], NDArray[np.intp], Any]:
        """Receivers, upslope-first order and node slopes of the elevation at ``t0``."""
        mesh = ctx.mesh

        def make() -> tuple[NDArray[np.intp], NDArray[np.intp], Any]:
            from eranshahr.mesh.fields import MeshField
            from eranshahr.space.cost import node_slopes

            if not ctx.has_layer(ELEVATION.name):
                n = mesh.n_nodes
                return np.full(n, -1, np.intp), np.arange(n, dtype=np.intp), np.zeros(n)
            z = np.asarray(ctx.values(ELEVATION.name, ctx.t0), dtype=np.float64)
            rec = downslope(mesh, z)
            order = np.argsort(-z, kind="stable").astype(np.intp)
            return rec, order, node_slopes(MeshField(mesh, z))

        key = ("terrain", id(ctx.world.layers.get(ELEVATION.name)), ctx.t0)
        out: tuple[NDArray[np.intp], NDArray[np.intp], Any] = cached(mesh, key, make)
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
            rec, order, _ = self._terrain(ctx)
            z = np.asarray(ctx.values(ELEVATION.name, ctx.t0), dtype=np.float64)
            term, basin = closed_basins(rec, order, np.asarray(ctx.mass, dtype=np.float64))
            return z, term, basin, interior

        key = ("basins", id(ctx.world.layers.get(ELEVATION.name)), ctx.t0)
        return cached(mesh, key, make)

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
                d, k = cKDTree(mesh.nodes[landing]).query(mesh.nodes[wet])
                ok = d <= param(p.fish_range)
                dst = landing[k[ok]]
                src = wet[ok]
                on_shelf = depth[src] <= param(p.shelf_depth)
                np.add.at(shelf, dst[on_shelf], water[src][on_shelf])
                np.add.at(deep, dst[~on_shelf], water[src][~on_shelf])
            rivers: Any = ctx.world.features.get(p.rivers)
            if rivers is not None and len(getattr(rivers, "ids", ())) > 0:
                tree = cKDTree(mesh.nodes)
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

        key = ("fish", id(ctx.world), ctx.t0)
        out: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] = cached(
            ctx.world, key, make
        )
        return out

    def capacity(self, ctx: SystemContext) -> tuple[CapacitySources, Harvest, NodalProvenance]:
        """The local capacity by source and its drivers at ``ctx.t`` (no harvest noise,
        no provisioning: ``exports`` and ``imports`` are 0)."""
        p = self.params
        n = ctx.mesh.n_nodes
        mass = ctx.mass
        temp = ctx.sample(TEMPERATURE.name)
        prec = ctx.sample(PRECIPITATION.name)
        crop, irr = self._land_use(ctx)
        land_s = ctx.sample(LAND_FRACTION.name) if ctx.has_layer(LAND_FRACTION.name) else None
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
        prc = np.asarray(prec.values, dtype=np.float64)
        tmp = np.asarray(temp.values, dtype=np.float64)
        f_t = trapezoid(tmp, *p.temp)
        f_w = water_factor(prc, param(p.precip_min), param(p.precip_opt))
        kappa = cropping_intensity(
            prc, param(p.precip_opt), param(p.precip_wet), param(p.intensity_max)
        )
        lf = np.clip(land_s.values, 0.0, 1.0) if land_s is not None else np.ones(n)
        # cropland is a share of the node's whole area: never more than its land
        c = np.minimum(np.clip(crop.values, 0.0, 1.0), lf)
        iota = np.where(c > 0, np.clip(irr.values / np.maximum(c, 1e-300), 0.0, 1.0), 0.0)
        base = param(p.yield_max) * tech * soil * f_t
        psi = param(p.irrigated_ratio)
        need = param(p.need)
        if land_s is not None:
            samples[LAND_FRACTION.name] = land_s

        # salt flats: no pasture, saline groundwater
        rec, order, slope = self._terrain(ctx)
        z, term, basin, interior = self._basins(ctx)
        salt = salt_flats(
            z,
            term,
            basin,
            interior,
            lf,
            prc,
            param(p.salt_relief),
            param(p.salt_precip),
            param(p.salt_basin),
        )
        fresh = (~salt).astype(np.float64)

        # groundwater
        recharge = (
            param(p.recharge_coefficient)
            * np.maximum(0.0, prc - param(p.recharge_threshold))
            * 1e-3
            * mass
            * lf
        )
        worth = psi > f_w * kappa
        eff = np.where(
            (slope <= param(p.qanat_max_slope)) & (c > 0) & worth & ~salt,
            param(p.extraction_efficiency),
            0.0,
        )
        duty = param(p.water_duty)
        demand = duty * (1.0 - iota) * c * mass
        _, taken = groundwater_extraction(recharge, rec, order, eff, demand)
        gamma = np.where(c * mass > 0, taken / np.maximum(duty * c * mass, 1e-300), 0.0)
        gamma = np.clip(gamma, 0.0, 1.0 - iota)

        k_rain = base * f_w * kappa * (1.0 - iota - gamma) * c * mass / need
        k_irr = base * psi * supply * iota * c * mass / need
        k_gw = base * psi * gamma * c * mass / need

        # pastoralism
        f0, f1 = p.forest_precip
        t0, t1 = p.forest_temp
        forest = np.clip((prc - f0) / max(f1 - f0, 1e-12), 0, 1) * np.clip(
            (tmp - t0) / max(t1 - t0, 1e-12), 0, 1
        )
        g = 1.0 - (1.0 - param(p.forest_grazing)) * forest
        a0, a1 = p.pastoral_precip
        arid = np.clip((prc - a0) / max(a1 - a0, 1e-12), 0, 1)
        k_past = (
            np.maximum(lf - c, 0.0)  # the land not under crops
            * mass
            * miami_npp(prc, tmp)
            * g
            * arid
            * fresh
            * param(p.pastoral_offtake)
            / param(p.forage_per_person)
        )

        # fishing
        shelf, deep, river = self._fish_area(ctx, lf)
        fish_kg = (
            param(p.fish_yield) * (shelf + param(p.deep_ratio) * deep)
            + param(p.river_fish_yield) * river
        )
        k_fish = param(p.fish_grain) * fish_kg / need

        zero = np.zeros(n)
        sources = CapacitySources(k_rain, k_irr, k_gw, k_past, k_fish, zero, zero.copy())
        prov = NodalProvenance.uniform(n, _model_origin(self.name))
        for s in samples.values():
            prov = with_assumptions_of(prov, NodalProvenance.of_sample(s))
        harvest = Harvest(f_t, f_w, iota, np.ones(n), samples, gamma)
        return sources, harvest, prov

    # -- urban provisioning -----------------------------------------------------------

    def _supply_costs(self, ctx: SystemContext, cities: Any) -> tuple[Any, NDArray[np.intp], Any]:
        """City ids, city nodes, and ``(C, N)`` route costs from each mesh node to each
        city (cached per routing graph)."""
        graph = ctx.graph
        limit = 8.0 * param(self.params.supply_scale)

        def make() -> tuple[Any, NDArray[np.intp], Any]:
            ids = tuple(cities.ids)
            if not ids:
                return ids, np.zeros(0, np.intp), np.zeros((0, ctx.mesh.n_nodes))
            pts = np.array(
                [shapely.get_coordinates(cities.geometry(f).representative_point())[0] for f in ids]
            ).reshape(-1, 2)
            nodes = graph.nearest_nodes(pts)
            back = scipy.sparse.csr_matrix(graph.to_csgraph().T)
            dist = scipy.sparse.csgraph.dijkstra(back, directed=True, indices=nodes, limit=limit)
            return ids, nodes.astype(np.intp), np.asarray(dist)[:, : ctx.mesh.n_nodes]

        key = ("supply", id(cities), limit)
        out: tuple[Any, NDArray[np.intp], Any] = cached(graph, key, make)
        return out

    def provision(
        self, ctx: SystemContext, local: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], dict[Any, float]]:
        """Exports per node, imports per node, the ``(C, N)`` export matrix and imports
        per city, for the local capacity ``local`` (module docstring)."""
        p = self.params
        n = len(local)
        cities = ctx.world.features.get(p.cities)
        if cities is None or not getattr(cities, "ids", ()):
            return np.zeros(n), np.zeros(n), np.zeros((0, n)), {}
        ids, nodes, cost = self._supply_costs(ctx, cities)
        u = np.zeros(len(ids))
        for k, f in enumerate(ids):
            props = cities.properties(f)
            active = (
                float(props.get("founded", -np.inf))
                <= ctx.t
                < float(props.get("abandoned", np.inf))
            )
            u[k] = float(props.get("population", 0.0)) if active else 0.0
        with np.errstate(over="ignore", invalid="ignore"):
            a = np.where(np.isfinite(cost), np.exp(-cost / param(p.supply_scale)), 0.0)
        pull = u[:, None] * a
        tot = pull.sum(axis=0)
        split = np.where(tot > 0, pull / np.where(tot > 0, tot, 1.0), 0.0)
        offer = param(p.marketed_share) * np.clip(local, 0.0, None)[None, :] * a * split
        offered = offer.sum(axis=1)
        imports_c = np.minimum(u, offered)
        scale = np.where(offered > 0, imports_c / np.where(offered > 0, offered, 1.0), 0.0)
        flow = offer * scale[:, None]
        exports = flow.sum(axis=0)
        imports = np.zeros(n)
        np.add.at(imports, nodes, imports_c)
        return exports, imports, flow, dict(zip(ids, imports_c.tolist(), strict=True))

    # -- the year -----------------------------------------------------------------------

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

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        return {}

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        sources, harvest, prov = self.capacity(ctx)
        local = sources.local
        exports, imports, flow, city_imports = self.provision(ctx, local)
        sources = CapacitySources(
            sources.rainfed,
            sources.irrigated,
            sources.groundwater,
            sources.pastoral,
            sources.fish,
            exports,
            imports,
            city_imports,
        )
        own = local - exports
        k = own + imports
        eps = self._harvest_factor(ctx)
        harvest = Harvest(
            harvest.temperature_factor,
            harvest.water_factor,
            harvest.irrigated_share,
            eps,
            harvest.samples,
            harvest.groundwater_share,
        )
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        need = param(self.params.need)
        ell = param(self.params.labour_share)
        work = np.where(own > 0, np.minimum(1.0, pop / np.maximum(ell * own, 1e-300)), 0.0)
        eps_imp = np.ones(len(k))
        if flow.size:
            got = flow.sum(axis=1)
            mean_eps = np.where(got > 0, (flow @ eps) / np.where(got > 0, got, 1.0), 1.0)
            ids, nodes, _ = self._supply_costs(ctx, ctx.world.features[self.params.cities])
            w = np.zeros(len(k))
            acc = np.zeros(len(k))
            np.add.at(acc, nodes, mean_eps * got)
            np.add.at(w, nodes, got)
            eps_imp = np.where(w > 0, acc / np.where(w > 0, w, 1.0), 1.0)
            for c, f in enumerate(ids):
                ctx.record(
                    "provisioning",
                    city=str(f),
                    imports=float(got[c]),
                    harvest_factor=float(mean_eps[c]),
                )
        food = need * (eps * own * work + eps_imp * imports)
        demand = need * pop
        ratio = np.where(demand > 0, food / np.maximum(demand, 1e-300), 1e9)
        surplus = np.maximum(0.0, food - demand)
        ctx.record(
            "production",
            capacity=float(k.sum()),
            rainfed=float(sources.rainfed.sum()),
            irrigated=float(sources.irrigated.sum()),
            groundwater=float(sources.groundwater.sum()),
            pastoral=float(sources.pastoral.sum()),
            fish=float(sources.fish.sum()),
            urban_imports=float(imports.sum()),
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
            CAPACITY_SOURCES: sources,
        }


def _model_origin(name: str) -> Any:
    from eranshahr.core.provenance import Provenance, Source, SourceKind

    return Provenance.of(Source(SourceKind.MODEL, name))
