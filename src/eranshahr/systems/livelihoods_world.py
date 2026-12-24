"""The global livelihood table (G4, ``docs/global.md`` §4.2).

:data:`WORLD_LIVELIHOODS` extends the regional set to the world around 1 CE. Its
parameters are :class:`WorldLandParams` (``ProductionParams.world``). What changes
against the regional rules (:mod:`eranshahr.systems.livelihoods`):

**Seasons.** CHELSA's precipitation of the warmest and coldest quarters (bio18, bio19)
give the summer-rain share ``r = P_wq / (P_wq + P_cq)`` (layer ``summer_rain_share``,
clipped to [0, 1]; ``docs/global.md`` §4.2). The rain of the cool season available to
winter cereals is ``P_w = P min(1, 2 (1 - r))`` and that of the warm season available to
summer crops ``P_s = P min(1, 2 r)``: an even split (``r = 1/2``) leaves both the whole
annual rain, a winter-rain (Mediterranean) climate leaves summer crops almost none, a
monsoon climate leaves winter cereals almost none. Without the layer ``r = 1/2``.

**Field crops share the cropland.** HYDE's cropland is an input (§1.3). Its rain-fed part
``R = (1 - ι - χ - g_w) C m`` is shared among the rain-fed field crops ``k`` available at
the node (winter cereals ``rain``, ``millet``, rain-fed ``paddy``, ``roots``, ``milpa``,
``andean``) in proportion to ``v_k^m`` (``v_k`` the crop's gross yield per m² there,
``m`` = ``crop_choice``: as ``m`` grows the best crop takes all the land): ``area_k = R
v_k^m / Σ_j v_j^m``, ``Λ_k = v_k area_k``. The irrigated cropland (outside the palm
groves) is shared the same way among ``canal`` (winter cereals), irrigated ``paddy`` and
irrigated ``milpa``. So no m² is counted twice (the regional ``summer`` grows on the land
of ``rain`` as a second crop; the global table has no ``summer``).

**Whole-land mode** (``docs/p7-acct.md`` §3.1). With ``env.extra[WHOLE_LAND]`` set (the
production's ``IntensityParams.land_once``) each crop gets the whole land of its pool
instead of the ``v^m`` share, and when ``env.extra[LAND_PARTS]`` is a dict each crop's
potential and area are recorded per land class (``RAINFED``, ``IRRIGATED``; streams,
qanats and groves record none and are their own classes). The intensity's infield then
shares each class's land once among its crops. Without the key nothing changes.

**Crop availability.** Each crop's yield is multiplied by its layer
``crop_availability[<crop>]`` (:mod:`eranshahr.data.crop_ranges`: 0/1 by literature
ranges); a missing layer counts as available everywhere. With the crop knowledge of P7-4
(``ProductionParams.crop_knowledge``) the state ``known_crops`` replaces the layers of its
keys (:mod:`eranshahr.systems.agriculture`).

**Water and terrain below the node.** Small streams and qanats need the slope of the
ground; at 100 km the node slope is flat everywhere, so the global rules weight them by
the node's land share with slope below ``stream_max_slope`` / ``qanat_max_slope`` from
the sub-node terrain layers (``land_slope_fraction_below[0.15]`` and ``[0.05]``; §4.3).
Paddies need flat land: rain-fed paddy yields are multiplied by the share below 0.05.
River irrigation is the river band (§2.9), an override of ``irrigated_fraction`` made by
the scenario (:mod:`eranshahr.data.world_water`). Fishing waters are the layers
``fish_shelf_area``, ``fish_deep_area`` and ``river_channel_area`` (m² per node; §4.3,
the 15 km fishing range as a coastal belt).

**Herds** (``pastoral``, ``transhumant``) keep where livestock are known
(``crop_availability[livestock]``), not under closed tropical forest
(``herd_tropical_*``). **Fish** are caught in the open-water season only
(``fish_ice_temp``).

**Hunter-gatherers** (``hunter``, §7 の 8) live on the land not under crops at the
density ``ρ = ρ_max 10^(-s (1 - ramp(NPP; n0, n1))) ramp(NPP; 0, n0)
(1 - d ramp(T; T_p0, T_p1)) ramp(T; T_i0, T_i1)`` persons/m²: log-linear in the
productivity (Miami NPP as for the herds), ``s`` decades from ``n0`` to ``n1`` (the
ethnographic densities span about two decades from deserts and the boreal forest,
0.005-0.05 per km², to the productive temperate and tropical lands, 0.1-0.5; Binford
2001, Kelly 2013), cut by the pathogen burden of hot climates by up to ``d`` (Tallavaara,
Eronen & Luoto 2018: density rising with productivity, falling with pathogen stress),
nothing on ice. Placeholder values. ``H° = ρ (L - C) m``, ``Λ = q_H H°`` with
``q_H = need / (1 - σ_nf)``: the reference density is the subsistence density.

**Where people lived** at all: every potential is multiplied by the availability
``crop_availability[inhabited]`` (:data:`~eranshahr.data.crop_ranges.CROPS_1CE`: no one in
Antarctica, New Zealand or remote Oceania around 1 CE; a missing layer: everywhere).

**Yield ramp** ``y_i(t)`` (``docs/p7-yield.md``, :class:`YieldRamp`, off by default:
``WorldLandParams.yield_ramp`` is ``None``): each crop's yield per m² is the table's mature
value times ``r_k(t)``, a factor of the calendar year per knowledge key ``k`` (the crop of
the livelihood), interpolated geometrically (linear in ``ln r``) between dated points and
constant outside them. It multiplies the yields ``v_k`` before the cropland is shared (the
crop choice sees the ramped yields) and the date groves' potential.

The yields and climate ranges of the new crops are **placeholders** (【仮置】, sources in
the docstrings and ``docs/global.md`` §6 G4): orders of magnitude from the literature,
not fitted to any region.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from itertools import pairwise
from math import inf
from typing import Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.uncertain import Param
from eranshahr.engine.system import param
from eranshahr.layers.names import ELEVATION
from eranshahr.systems.livelihoods import (
    LandContext,
    Livelihood,
    miami_npp,
    ramp,
    trapezoid,
    water_factor,
)

__all__ = [
    "IRRIGATED",
    "LAND_PARTS",
    "RAINFED",
    "SUMMER_RAIN_SHARE",
    "WHOLE_LAND",
    "WORLD_LIVELIHOODS",
    "WorldLand",
    "WorldLandParams",
    "YieldRamp",
    "crop_layer",
    "ramp_factor",
]

WHOLE_LAND: Final = "whole_land"
"""``LandContext.extra`` flag (``docs/p7-acct.md``): the field crops do not share the
cropland (no ``crop_choice``): each gets all of its rain-fed or irrigated land, so its
potential is its yield on all the land it can use (the cultivation intensity then
allocates that land once). Off unless set."""
LAND_PARTS: Final = "land_parts"
"""``LandContext.extra`` key (whole-land mode): a dict that receives, per field crop, its
``(class, Λ, area)`` on each land class (:data:`RAINFED`, :data:`IRRIGATED`)."""
RAINFED: Final = "rainfed"
IRRIGATED: Final = "irrigated"
SUMMER_RAIN_SHARE: Final = "summer_rain_share"
"""Layer: the summer-rain share ``r = P_wq / (P_wq + P_cq)`` (module docstring)."""
FISH_SHELF_AREA: Final = "fish_shelf_area"
FISH_DEEP_AREA: Final = "fish_deep_area"
RIVER_CHANNEL_AREA: Final = "river_channel_area"


def crop_layer(crop: str) -> str:
    return f"crop_availability[{crop}]"


@dataclass(frozen=True)
class YieldRamp:
    """``y_i(t) = y_i r_k(t)`` (module docstring, ``docs/p7-yield.md``): ``points[k]`` the
    dated factors ``((year, r), ...)`` of knowledge key ``k`` (calendar years, ascending;
    ``r > 0``, the share of the table's mature yield). Between two points ``ln r`` is
    linear in the year; before the first and after the last the factor is constant. A key
    without points keeps its full yield (``r = 1``)."""

    points: Mapping[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for key, pts in self.points.items():
            if not pts:
                raise ValueError(f"yield ramp {key!r} has no points")
            years = [float(t) for t, _ in pts]
            if any(b <= a for a, b in pairwise(years)):
                raise ValueError(f"yield ramp {key!r}: the years must ascend, got {years}")
            if any(not float(r) > 0.0 for _, r in pts):
                raise ValueError(f"yield ramp {key!r}: the factors must be positive")


def ramp_factor(ramp: YieldRamp | None, key: str, t: float) -> float:
    """``r_k(t)`` (:class:`YieldRamp`); 1 without a ramp or without points for ``key``."""
    if ramp is None or key not in ramp.points:
        return 1.0
    pts = ramp.points[key]
    years = np.array([float(y) for y, _ in pts])
    logs = np.log(np.array([float(r) for _, r in pts]))
    return float(np.exp(np.interp(float(t), years, logs)))


@dataclass(frozen=True)
class WorldLandParams:
    """Parameters of the global livelihoods (module docstring). Yields are gross, kg
    grain-equivalent per m² of cropland a year (fallow included); temperatures are mean
    annual (°C), precipitation mm/yr of the season named."""

    crop_choice: Param = 4.0
    """``m``: field crops share the cropland in proportion to ``v^m`` (【仮置】)."""
    yield_ramp: YieldRamp | None = None
    """``y_i(t)`` (:class:`YieldRamp`, ``docs/p7-yield.md``); ``None``: the mature yields
    from the crop's first year (the default)."""
    winter_crop: str = "winter_cereals"
    # paddy rice
    paddy_yield: Param = 0.1
    """1 t/ha a year (early paddy rice, milled-equivalent; Bray 1986; 【仮置】)."""
    paddy_temp: tuple[float, float] = (12.0, 18.0)
    paddy_water: tuple[float, float] = (600.0, 1200.0)
    """Warm-season rain ``P_s`` for rain-fed paddies (0 to 1)."""
    paddy_flat: str = "land_slope_fraction_below[0.05]"
    # summer cereals: millets and sorghum
    millet_yield: Param = 0.05
    """500 kg/ha a year (Han millet; sorghum and pearl millet of the Sahel and India;
    Bray 1984; 【仮置】)."""
    millet_temp: tuple[float, float] = (6.0, 12.0)
    millet_water: tuple[float, float] = (200.0, 500.0)
    # tropical roots, tubers and tree crops, swidden
    roots_yield: Param = 0.12
    """1.2 t/ha grain-eq a year of the cropland (yams, taro, bananas; dry matter a fifth to
    a third of the fresh weight; 【仮置】)."""
    roots_temp: tuple[float, float] = (17.0, 22.0)
    roots_water: tuple[float, float] = (700.0, 1400.0)
    # milpa: maize, beans, squash
    milpa_yield: Param = 0.08
    """800 kg/ha a year (pre-Columbian maize 0.6-1.4 t/ha; Sanders, Parsons & Santley
    1979; 【仮置】)."""
    milpa_temp: tuple[float, float, float, float] = (8.0, 15.0, 28.0, 34.0)
    milpa_water: tuple[float, float] = (250.0, 700.0)
    # Andean agro-pastoralism: potato, quinoa
    andean_yield: Param = 0.06
    """600 kg/ha grain-eq a year (potatoes with long sectoral fallows; 【仮置】)."""
    andean_temp: tuple[float, float, float, float] = (2.0, 7.0, 15.0, 21.0)
    andean_water: tuple[float, float] = (250.0, 700.0)
    # small streams and qanats: the sub-node slope shares
    stream_slope: str = "land_slope_fraction_below[0.15]"
    qanat_slope: str = "land_slope_fraction_below[0.05]"
    # herds
    livestock: str = "livestock"
    herd_tropical_precip: tuple[float, float] = (1000.0, 2500.0)
    herd_tropical_temp: tuple[float, float] = (18.0, 22.0)
    """Closed tropical forest carries no herds: the forage falls to 0 between these
    rainfalls (mm/yr; the savanna-forest transition of Staver, Archibald & Levin 2011)
    where the climate is tropical (°C; 【仮置】). The regional ``forest_grazing`` rule
    (0.3 of open land under closed forest) was drawn for Iran's temperate forests."""
    # hunter-gatherers
    hunter_density: Param = 3e-7
    """``ρ_max`` (persons/m², 0.3 per km²): hunter-gatherers in the most productive land
    (Binford 2001; Kelly 2013: terrestrial hunter-gatherers about 0.005-0.5 per km²;
    【仮置】)."""
    hunter_npp: tuple[float, float] = (0.1, 1.5)
    """``(n0, n1)`` kg DM m-2 yr-1: the density is ``ρ_max`` from ``n1`` (temperate and
    tropical forest), ``s`` decades lower at ``n0`` (deserts, tundra) and falls linearly
    to 0 below."""
    hunter_decades: Param = 2.0
    """``s``: the decades of density from ``n0`` to ``n1`` (Binford 2001; 【仮置】)."""
    hunter_pathogen_temp: tuple[float, float] = (20.0, 27.0)
    hunter_pathogen_drop: Param = 0.5
    """``d``: the pathogen burden of hot climates halves the density (【仮置】)."""
    hunter_ice_temp: tuple[float, float] = (-18.0, -12.0)
    """``(T_i0, T_i1)``: no one on the ice sheets (Antarctica, Greenland's interior)."""
    # environmental limits of the ranges (crop_ranges: the polygons are the diffusion
    # limits only); False: none (the first ranges, boxes with the limits drawn in)
    range_rules: bool = True
    date_summer_rain: tuple[float, float] = (100.0, 300.0)
    """Warm-season rain ``P_s`` (mm) from which the date palm fails: 1 below the first, 0
    above the second. Zaid & de Wet 2002 (FAO PPP 156 Rev. 1, ch. IV, "Rainfall") give no
    annual or seasonal limit: rain at pollination and ripening does the harm ("the amount
    of any particular rain is of less importance than the conditions under which it
    occurs"), and a season is rated by the rain of August-October, good to average under
    50 mm in each month, very poor over 50 mm in all three. ``P_s`` (the warm half's rain,
    the whole annual rain for an even split) is not that quarter; 100-300 mm of ``P_s``
    is about 25-150 mm a quarter. 【仮置】 (the form; the 50 mm a month is the source's)."""
    qanat_precip: tuple[float, float] = (300.0, 500.0)
    """Annual rain (mm) from which qanats are not worth digging (perennial streams and
    rain-fed fields instead): three quarters of Syria's qanats lie at 100-300 mm and all at
    or below the 500 mm isohyet, as the major Iranian systems at 100-300 mm (Lightfoot
    1996, J. Arid Environ. 33:321, p. 328, Fig. 4; Beaumont 1989, p. 27). The ramp between
    is 【仮置】."""
    tsetse: str = "tsetse"
    """The range layer of the fly (Africa south of the Sahara)."""
    tsetse_precip: tuple[float, float] = (500.0, 1000.0)
    tsetse_temp: tuple[float, float] = (17.0, 19.0)
    """The tsetse envelope (Pollock 1982, FAO Training Manual for Tsetse Control Personnel,
    vol. 2): rain, from the Sudan zone (500-1000 mm, *G. morsitans* in patches, riverine
    flies only along rivers; p. 9) to the 1000 mm the riverine *G. p. gambiensis* follows
    (p. 46); warmth, *G. morsitans* where the mean annual temperature is 19-28 °C (p. 25),
    no normal active life under about 17 °C (p. 4; *G. pallidipes* not above 2000 m, p. 40).
    The ramps between the cited values are 【仮置】. Ford 1971 is the classic synthesis;
    Rogers & Randolph 1993 fit the distribution statistically and give no thresholds."""
    tsetse_drop: Param = 0.9
    """The herds lost where the fly lives (trypanotolerant breeds and small stock keep a
    little; 【仮置】)."""
    camelids: str = "camelids"
    """The range layer of the Andean herds (llamas and alpacas, no Old World stock)."""
    camelid_elevation: tuple[float, float] = (2000.0, 3500.0)
    """Elevation (m) over which the Andean herds go from none to all: herding of the puna
    (about 3800-4800 m; Flannery, Marcus & Reynolds 1989 study the herders of the punas of
    Ayacucho) and the high valleys. No source gives a ramp, and llamas were also kept lower
    (on the north coast of Peru, Shimada & Shimada 1985, contested): 【仮置】."""
    inhabited: str = "inhabited"
    """The availability layer of where people lived (``crop_availability[inhabited]``)."""
    # fishing
    fish_shelf: str = FISH_SHELF_AREA
    fish_deep: str = FISH_DEEP_AREA
    river_channel: str = RIVER_CHANNEL_AREA
    fish_ice_temp: tuple[float, float] = (-10.0, 0.0)
    """The open-water season: the fishing waters count in full where the annual mean
    temperature is above ``T1`` (°C) and not at all below ``T0`` (sea and river ice most
    of the year; 【仮置】)."""


class WorldLand:
    """The global quantities on top of a :class:`LandContext` (seasons, availability,
    field-crop shares), computed once per land computation."""

    def __init__(self, env: LandContext) -> None:
        self.env = env
        w = env.params.world
        self.p: WorldLandParams = w if isinstance(w, WorldLandParams) else WorldLandParams()

    def avail(self, crop: str) -> NDArray[np.float64]:
        known = self.env.extra.get("known")  # P7-4: the crop knowledge, when on
        if known is not None and crop in known.keys:
            out_k: NDArray[np.float64] = known.column(crop)
            return out_k
        v = self.env.layer(crop_layer(crop))
        if v is None:
            return np.ones(self.env.n)
        out: NDArray[np.float64] = np.clip(v, 0.0, 1.0)
        return out

    def ramp(self, key: str) -> float:
        """``r_k(t)`` of this year (:class:`YieldRamp`; 1 when off)."""
        return ramp_factor(self.p.yield_ramp, key, float(self.env.ctx.t))

    @cached_property
    def date_climate(self) -> NDArray[np.float64]:
        """Where the date palm fruits: dry warm seasons (``range_rules``)."""
        if not self.p.range_rules:
            return np.ones(self.env.n)
        out: NDArray[np.float64] = 1.0 - ramp(self.p_summer, *self.p.date_summer_rain)
        return out

    @cached_property
    def qanat_climate(self) -> NDArray[np.float64]:
        """Where qanats are dug: arid and semi-arid land (``range_rules``)."""
        if not self.p.range_rules:
            return np.ones(self.env.n)
        out: NDArray[np.float64] = 1.0 - ramp(self.env.prc, *self.p.qanat_precip)
        return out

    @cached_property
    def tsetse_free(self) -> NDArray[np.float64]:
        """The share of the herds the tsetse fly leaves (``range_rules``)."""
        if not self.p.range_rules:
            return np.ones(self.env.n)
        q = self.p
        region = self.env.layer(crop_layer(q.tsetse))  # missing: no fly anywhere
        if region is None:
            return np.ones(self.env.n)
        fly = (
            np.clip(region, 0.0, 1.0)
            * ramp(self.env.prc, *q.tsetse_precip)
            * ramp(self.env.tmp, *q.tsetse_temp)
        )
        out: NDArray[np.float64] = 1.0 - param(q.tsetse_drop) * fly
        return out

    @cached_property
    def camelid_highland(self) -> NDArray[np.float64]:
        """The share of the herds the Andean range keeps: the highlands (``range_rules``)."""
        region = self.env.layer(crop_layer(self.p.camelids))
        if not self.p.range_rules or region is None:
            return np.ones(self.env.n)
        z = self.env.layer(ELEVATION.name)
        high = np.ones(self.env.n) if z is None else ramp(z, *self.p.camelid_elevation)
        out: NDArray[np.float64] = 1.0 - np.clip(region, 0.0, 1.0) * (1.0 - high)
        return out

    @cached_property
    def herd_limits(self) -> NDArray[np.float64]:
        """The environmental limits of the herds: the tsetse fly, the camelids' highlands."""
        out: NDArray[np.float64] = self.tsetse_free * self.camelid_highland
        return out

    def share_layer(self, name: str) -> NDArray[np.float64]:
        v = self.env.layer(name)
        if v is None:
            return np.ones(self.env.n)
        out: NDArray[np.float64] = np.clip(np.nan_to_num(v, nan=1.0), 0.0, 1.0)
        return out

    @cached_property
    def summer_share(self) -> NDArray[np.float64]:
        v = self.env.layer(SUMMER_RAIN_SHARE)
        if v is None:
            return np.full(self.env.n, 0.5)
        out: NDArray[np.float64] = np.clip(np.nan_to_num(v, nan=0.5), 0.0, 1.0)
        return out

    @cached_property
    def p_winter(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.env.prc * np.minimum(1.0, 2.0 * (1.0 - self.summer_share))
        return out

    @cached_property
    def p_summer(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.env.prc * np.minimum(1.0, 2.0 * self.summer_share)
        return out

    # -- yields per m² (gross, before the land share) ------------------------------------

    @cached_property
    def v_rain(self) -> NDArray[np.float64]:
        e = self.env
        p = e.params
        f_w = water_factor(self.p_winter, param(p.precip_min), param(p.precip_opt))
        out: NDArray[np.float64] = (
            param(p.yield_max) * e.crops * e.f_t * f_w * self.avail(self.p.winter_crop)
        )
        if self.p.yield_ramp is not None:  # docs/p7-yield.md
            out = out * self.ramp(self.p.winter_crop)
        return out

    @cached_property
    def paddy_climate(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = (
            param(self.p.paddy_yield) * self.env.crops * ramp(self.env.tmp, *self.p.paddy_temp)
        ) * self.avail("rice")
        if self.p.yield_ramp is not None:  # docs/p7-yield.md
            out = out * self.ramp("rice")
        return out

    @cached_property
    def v_paddy_rain(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = (
            self.paddy_climate
            * ramp(self.p_summer, *self.p.paddy_water)
            * self.share_layer(self.p.paddy_flat)
        )
        return out

    @cached_property
    def v_millet(self) -> NDArray[np.float64]:
        e, q = self.env, self.p
        out: NDArray[np.float64] = (
            param(q.millet_yield)
            * e.crops
            * ramp(e.tmp, *q.millet_temp)
            * water_factor(self.p_summer, *q.millet_water)
            * self.avail("millet")
        )
        if q.yield_ramp is not None:  # docs/p7-yield.md
            out = out * self.ramp("millet")
        return out

    @cached_property
    def v_roots(self) -> NDArray[np.float64]:
        e, q = self.env, self.p
        out: NDArray[np.float64] = (
            param(q.roots_yield)
            * e.crops
            * ramp(e.tmp, *q.roots_temp)
            * ramp(e.prc, *q.roots_water)
            * self.avail("roots")
        )
        if q.yield_ramp is not None:  # docs/p7-yield.md
            out = out * self.ramp("roots")
        return out

    @cached_property
    def milpa_climate(self) -> NDArray[np.float64]:
        e, q = self.env, self.p
        out: NDArray[np.float64] = (
            param(q.milpa_yield) * e.crops * trapezoid(e.tmp, *q.milpa_temp) * self.avail("maize")
        )
        if q.yield_ramp is not None:  # docs/p7-yield.md
            out = out * self.ramp("maize")
        return out

    @cached_property
    def v_milpa(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.milpa_climate * water_factor(
            self.p_summer, *self.p.milpa_water
        )
        return out

    @cached_property
    def v_andean(self) -> NDArray[np.float64]:
        e, q = self.env, self.p
        out: NDArray[np.float64] = (
            param(q.andean_yield)
            * e.crops
            * trapezoid(e.tmp, *q.andean_temp)
            * water_factor(e.prc, *q.andean_water)
            * self.avail("potato")
        )
        if q.yield_ramp is not None:  # docs/p7-yield.md
            out = out * self.ramp("potato")
        return out

    @cached_property
    def v_canal(self) -> NDArray[np.float64]:
        e = self.env
        out: NDArray[np.float64] = (
            param(e.params.yield_max) * e.psi * e.crops * e.f_t * self.avail(self.p.winter_crop)
        )
        if self.p.yield_ramp is not None:  # docs/p7-yield.md
            out = out * self.ramp(self.p.winter_crop)
        return out

    # -- the shares of the cropland --------------------------------------------------------

    def _shares(self, yields: dict[str, NDArray[np.float64]]) -> dict[str, NDArray[np.float64]]:
        if self.env.extra.get(WHOLE_LAND):  # docs/p7-acct.md: each crop on all of its land
            return {k: np.where(v > 0, 1.0, 0.0) for k, v in yields.items()}
        m = param(self.p.crop_choice)
        top = np.max(np.stack(list(yields.values())), axis=0)
        scale = np.where(top > 0, top, 1.0)
        w = {k: np.where(top > 0, (v / scale) ** m, 0.0) for k, v in yields.items()}
        tot = np.sum(np.stack(list(w.values())), axis=0)
        return {k: np.where(tot > 0, v / np.where(tot > 0, tot, 1.0), 0.0) for k, v in w.items()}

    @cached_property
    def rainfed(self) -> dict[str, NDArray[np.float64]]:
        """The rain-fed cropland of each field crop (m²)."""
        y = {
            "rain": self.v_rain,
            "millet": self.v_millet,
            "paddy": self.v_paddy_rain,
            "roots": self.v_roots,
            "milpa": self.v_milpa,
            "andean": self.v_andean,
        }
        return {k: s * self.env.dry for k, s in self._shares(y).items()}

    @cached_property
    def irrigated(self) -> dict[str, NDArray[np.float64]]:
        """The river- and canal-irrigated cropland of each irrigated crop (m², outside
        the palm groves)."""
        e = self.env
        land = e.iota * e.cm * (1.0 - param(e.params.date_share) * e.hot)
        y = {"canal": self.v_canal, "paddy": self.paddy_climate, "milpa": self.milpa_climate}
        return {k: s * land for k, s in self._shares(y).items()}


def _part(
    e: LandContext, name: str, cls: str, lam: NDArray[np.float64], area: NDArray[np.float64]
) -> None:
    """Record one land class of a crop's potential (:data:`LAND_PARTS`, whole-land mode)."""
    parts = e.extra.get(LAND_PARTS)
    if parts is not None:
        parts.setdefault(name, []).append((cls, lam, area))


def _world(e: LandContext) -> WorldLand:
    w = e.world
    assert isinstance(w, WorldLand)
    return w


def _rain(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w = _world(e)
    area = w.rainfed["rain"]
    _part(e, "rain", RAINFED, w.v_rain * area, area)
    return w.v_rain * area, area


def _canal(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w = _world(e)
    area = w.irrigated["canal"]
    _part(e, "canal", IRRIGATED, w.v_canal * e.supply * area, area)
    return w.v_canal * e.supply * area, area


def _stream(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w = _world(e)
    area = e.chi * e.cm * (1.0 - param(e.params.date_share) * e.hot)
    return w.v_canal * area, area


def _qanat(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w = _world(e)
    area = (
        e.gamma * e.cm * (1.0 - param(e.params.date_share) * e.hot) * w.avail("qanat")
        * w.qanat_climate
    )  # fmt: skip
    return w.v_canal * area, area


def _paddy(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w = _world(e)
    rain, irr = w.rainfed["paddy"], w.irrigated["paddy"]
    _part(e, "paddy", RAINFED, w.v_paddy_rain * rain, rain)
    _part(e, "paddy", IRRIGATED, w.paddy_climate * e.supply * irr, irr)
    return w.v_paddy_rain * rain + w.paddy_climate * e.supply * irr, rain + irr


def _millet(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w = _world(e)
    area = w.rainfed["millet"]
    _part(e, "millet", RAINFED, w.v_millet * area, area)
    return w.v_millet * area, area


def _roots(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w = _world(e)
    area = w.rainfed["roots"]
    _part(e, "roots", RAINFED, w.v_roots * area, area)
    return w.v_roots * area, area


def _milpa(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w = _world(e)
    rain, irr = w.rainfed["milpa"], w.irrigated["milpa"]
    _part(e, "milpa", RAINFED, w.v_milpa * rain, rain)
    _part(e, "milpa", IRRIGATED, w.milpa_climate * e.supply * irr, irr)
    return w.v_milpa * rain + w.milpa_climate * e.supply * irr, rain + irr


def _andean(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w = _world(e)
    area = w.rainfed["andean"]
    _part(e, "andean", RAINFED, w.v_andean * area, area)
    return w.v_andean * area, area


def _dates(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    from eranshahr.systems.livelihoods import REGIONAL_LIVELIHOODS

    dates = next(lv for lv in REGIONAL_LIVELIHOODS if lv.name == "dates")
    lam, ref = dates.potential(e)
    if e.global_rules:
        w = _world(e)
        if w.p.yield_ramp is not None:  # docs/p7-yield.md
            lam = lam * w.ramp("date_palm")
    return lam, ref


def _hunter(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w = _world(e)
    q = w.p
    npp = miami_npp(e.prc, e.tmp)
    n0, n1 = q.hunter_npp
    rho = (
        param(q.hunter_density)
        * np.power(10.0, -param(q.hunter_decades) * (1.0 - ramp(npp, n0, n1)))
        * ramp(npp, 0.0, n0)
        * (1.0 - param(q.hunter_pathogen_drop) * ramp(e.tmp, *q.hunter_pathogen_temp))
        * ramp(e.tmp, *q.hunter_ice_temp)
    )
    hunt = e.extra.get("hunt_land")  # docs/p7-swidA.md: the hunters' own land
    land = np.maximum(e.lf - e.c, 0.0) if hunt is None else np.asarray(hunt, dtype=np.float64)
    ref = rho * land * e.mass
    q_h = param(e.params.need) / (1.0 - param(e.params.rural_nonfarm))
    return q_h * ref, ref


def _from_regional(name: str) -> Livelihood:
    from eranshahr.systems.livelihoods import REGIONAL_LIVELIHOODS

    return next(lv for lv in REGIONAL_LIVELIHOODS if lv.name == name)


_G4: Final = "docs/global.md §6 G4 【仮置】"
_rain_r, _canal_r, _stream_r, _qanat_r = (
    _from_regional(n) for n in ("rain", "canal", "stream", "qanat")
)
WORLD_LIVELIHOODS: Final[tuple[Livelihood, ...]] = (
    Livelihood(
        "rain", _rain, 0.7, 5.0, 0.1, 0.1, 2.0, 40.0, "winter_cereals",
        "winter cereals, rain-fed (cool-season rain)", _rain_r.source,
    ),
    Livelihood(
        "canal", _canal, 0.6, 15.0, 0.08, 0.1, 10.0, 90.0, "winter_cereals",
        "winter cereals on river- and canal-irrigated land", _canal_r.source,
    ),
    Livelihood(
        "stream", _stream, 0.6, 10.0, 0.05, 0.1, 8.0, 120.0, "winter_cereals",
        "small streams and snowmelt (sub-node slope share)", _stream_r.source,
    ),
    Livelihood(
        "qanat", _qanat, 0.6, 10.0, 0.08, 0.1, 15.0, 100.0, "qanat",
        "qanats and springs (sub-node slope share; where qanats are known)", _qanat_r.source,
    ),
    Livelihood(
        "paddy", _paddy, 0.5, 20.0, 0.05, 0.1, 6.0, 200.0, "rice",
        "wet rice, rain-fed (summer rain, flat land) and irrigated", _G4,
    ),
    Livelihood(
        "millet", _millet, 0.7, 20.0, 0.05, 0.1, 2.0, 60.0, "millet",
        "summer cereals, rain-fed: millets, sorghum (warm-season rain)", _G4,
    ),
    Livelihood(
        "roots", _roots, 0.7, 10.0, 0.0, 0.2, 3.0, 150.0, "roots",
        "tropical roots, tubers and tree crops, swidden", _G4,
    ),
    Livelihood(
        "milpa", _milpa, 0.65, 50.0, 0.0, 0.1, 2.0, 80.0, "maize",
        "maize, beans and squash (New World)", _G4,
    ),
    Livelihood(
        "andean", _andean, 0.65, 6.0, 0.0, 0.15, 5.0, 120.0, "potato",
        "potatoes and quinoa of the Andean highlands", _G4,
    ),
    Livelihood(
        "dates", _dates, 0.85, inf, 0.0, 0.1, 8.0, 150.0, "date_palm",
        "date-palm groves of the hot irrigated lowlands", _from_regional("dates").source,
    ),
    Livelihood(
        "pastoral", _from_regional("pastoral").potential, 0.85, inf, 0.0, 0.0, 5.0, None,
        "livestock", "herds on the land not under crops, all year (where livestock are known)",
        _from_regional("pastoral").source,
    ),
    Livelihood(
        "transhumant", _from_regional("transhumant").potential, 0.85, inf, 0.0, 0.0, 5.0,
        None, "livestock", "herds between summer and winter pastures",
        _from_regional("transhumant").source,
    ),
    Livelihood(
        "hunter", _hunter, 0.85, inf, 0.0, 0.0, 2.0, None, None,
        "hunting and gathering on the land not under crops", _G4,
    ),
    Livelihood(
        "fish", _from_regional("fish").potential, 0.8, inf, 0.0, 0.0, 2.0, None, None,
        "landed catch (coastal belt, lakes and rivers)", _from_regional("fish").source,
    ),
)  # fmt: skip
"""The global table (module docstring)."""


def _named(name: str) -> Livelihood:
    return next(lv for lv in WORLD_LIVELIHOODS if lv.name == name)


# plugin factories (group ``eranshahr.livelihoods``) of the livelihoods new in G4
def PADDY() -> Livelihood:  # noqa: N802
    return _named("paddy")


def MILLET() -> Livelihood:  # noqa: N802
    return _named("millet")


def ROOTS() -> Livelihood:  # noqa: N802
    return _named("roots")


def MILPA() -> Livelihood:  # noqa: N802
    return _named("milpa")


def ANDEAN() -> Livelihood:  # noqa: N802
    return _named("andean")


def HUNTER() -> Livelihood:  # noqa: N802
    return _named("hunter")
