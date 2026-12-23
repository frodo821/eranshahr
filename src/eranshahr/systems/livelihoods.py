"""The livelihood table of the production system (G4, ``docs/global.md`` §4.2).

A :class:`Livelihood` is one row of the table: its name, its **land potential** (a
function of a :class:`LandContext`: the year's layer samples and the quantities the
livelihoods share), its land elasticity ``a_k``, the deductions from its gross harvest
(yield/seed ratio, fodder, post-harvest losses), how long it takes to take up
(``transition_years``) and, for crops, the labour days a hectare needs. The production
system (:mod:`eranshahr.systems.production`) runs on whatever table its parameters name
(``ProductionParams.livelihoods``); the column order of ``labour_shares`` is the table's.

The potential function returns ``(Λ, x)``: the gross land potential ``Λ`` (kg grain-eq a
year per node) and either the crop **area** (m², when ``labour_days`` is set: the
reference labour is ``H° = area ℓ / (10⁴ D)``) or the reference labour ``H°`` itself
(persons, herds and fishing).

Tables:

- :data:`REGIONAL_LIVELIHOODS`: the nine livelihoods of P4 in their order (``rain``,
  ``canal``, ``stream``, ``qanat``, ``summer``, ``dates``, ``pastoral``, ``transhumant``,
  ``fish``), the formulas of the production module docstring. The default of
  ``ProductionParams``: regional runs are bit-identical to the code before the table.
- :data:`~eranshahr.systems.livelihoods_world.WORLD_LIVELIHOODS` (G4): the global set.

Livelihoods are also plugins: the entry-point group ``eranshahr.livelihoods`` (factory
returning a :class:`Livelihood`); a table may name them by plugin name (``"paddy"``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from math import inf
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.uncertain import Param
from eranshahr.engine.system import SystemContext, param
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

if TYPE_CHECKING:
    from eranshahr.systems.production import ProductionParams, ProductionSystem

__all__ = [
    "REGIONAL_LIVELIHOODS",
    "LandContext",
    "Livelihood",
    "resolve_table",
]

type Potential = Callable[["LandContext"], tuple[NDArray[np.float64], NDArray[np.float64]]]


@dataclass(frozen=True)
class Livelihood:
    """One livelihood (module docstring). Values may be :class:`~eranshahr.core.uncertain.Param`
    (realised with the production system's parameters: stream
    ``production.livelihoods[<name>].<field>``)."""

    name: str
    potential: Potential
    elasticity: Param
    """``a_k`` in (0, 1)."""
    seed_ratio: float = inf
    """``r_k`` (> 1; ``inf``: nothing sown)."""
    fodder_share: float = 0.0
    post_harvest_loss: float = 0.0
    transition_years: Param = 2.0
    """``T_k`` (years): labour moves toward the livelihood at the rate ``1 / T_k``."""
    labour_days: Param | None = None
    """``ℓ_k`` (days per hectare a year) of a crop; ``None``: the potential gives the
    reference labour itself."""
    crop: str | None = None
    """The crop availability layer the potential reads (``crop_availability[<crop>]``),
    for the record (``None``: none)."""
    description: str = ""
    source: str = ""
    """Where the defaults come from (``docs/references.md``); 【仮置】 marks placeholders."""

    def __post_init__(self) -> None:
        if not self.name or self.name != self.name.strip():
            raise ValueError(f"invalid livelihood name {self.name!r}")


def resolve_table(entries: tuple[Livelihood | str, ...]) -> tuple[Livelihood, ...]:
    """The table with plugin names (group ``eranshahr.livelihoods``) replaced by their
    livelihoods; ``ValueError`` on an empty table or a repeated name."""
    from eranshahr import plugins

    out: list[Livelihood] = []
    for e in entries:
        if isinstance(e, Livelihood):
            out.append(e)
            continue
        obj = plugins.create(plugins.LIVELIHOODS, e)
        if not isinstance(obj, Livelihood):
            raise TypeError(f"livelihood plugin {e!r} returned {type(obj).__name__}")
        out.append(obj)
    names = [lv.name for lv in out]
    if not out or len(set(names)) != len(names):
        raise ValueError(f"need a non-empty table of distinct livelihoods, got {names}")
    return tuple(out)


def ramp(x: NDArray[np.float64], lo: float, hi: float) -> NDArray[np.float64]:
    """0 below ``lo``, linear to 1 at ``hi``."""
    out: NDArray[np.float64] = np.clip((x - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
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


def miami_npp(p: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Miami-model net primary production (Lieth 1975), kg DM m-2 yr-1."""
    npp_p = 3000.0 * (1.0 - np.exp(-0.000664 * np.clip(p, 0.0, None)))
    npp_t = 3000.0 / (1.0 + np.exp(1.315 - 0.119 * t))
    out: NDArray[np.float64] = 1e-3 * np.minimum(npp_p, npp_t)
    return out


@dataclass(eq=False)
class LandContext:
    """The inputs of one land-potential computation and the quantities several
    livelihoods share, computed once on first use (``cached_property``): the year's
    samples, ``tech``, the cropland ``c`` (capped by the land fraction), its irrigated
    share ``ι``, the shares watered by small streams ``χ`` and groundwater ``g_w``, the
    rain-fed cropland, the forage and the transhumance, the fishing waters.
    ``uses_graph`` is set when a potential used the routing graph."""

    system: ProductionSystem
    ctx: SystemContext
    samples: Mapping[str, Sample]
    tech: NDArray[np.float64]
    uses_graph: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
    """Room for plugin livelihoods to share their own intermediate results."""

    @property
    def params(self) -> ProductionParams:
        return self.system.params

    @cached_property
    def n(self) -> int:
        return int(self.ctx.mesh.n_nodes)

    @cached_property
    def mass(self) -> NDArray[np.float64]:
        return np.asarray(self.ctx.mass, dtype=np.float64)

    def layer(self, name: str) -> NDArray[np.float64] | None:
        """The year's values of an optional layer (``None`` if the world has none)."""
        if name in self.samples:
            return np.asarray(self.samples[name].values, dtype=np.float64)
        if not self.ctx.has_layer(name):
            return None
        return np.asarray(self.ctx.values(name), dtype=np.float64)

    # -- climate and land ---------------------------------------------------------------

    @cached_property
    def tmp(self) -> NDArray[np.float64]:
        return np.asarray(self.samples[TEMPERATURE.name].values, dtype=np.float64)

    @cached_property
    def prc(self) -> NDArray[np.float64]:
        return np.asarray(self.samples[PRECIPITATION.name].values, dtype=np.float64)

    @cached_property
    def supply(self) -> NDArray[np.float64]:
        if IRRIGATION_SUPPLY.name in self.samples:
            out: NDArray[np.float64] = np.clip(
                self.samples[IRRIGATION_SUPPLY.name].values, 0.0, None
            )
            return out
        return np.ones(self.n)

    @cached_property
    def soil(self) -> NDArray[np.float64]:
        if SOIL_FERTILITY.name in self.samples:
            out: NDArray[np.float64] = np.clip(self.samples[SOIL_FERTILITY.name].values, 0.0, None)
            return out
        return np.ones(self.n)

    @cached_property
    def f_t(self) -> NDArray[np.float64]:
        return trapezoid(self.tmp, *self.params.temp)

    @cached_property
    def f_w(self) -> NDArray[np.float64]:
        p = self.params
        return water_factor(self.prc, param(p.precip_min), param(p.precip_opt))

    @cached_property
    def lf(self) -> NDArray[np.float64]:
        net = self.extra.get("lf_net")  # docs/p7-swidA.md: the land net of the lakes
        if net is not None:
            out0: NDArray[np.float64] = np.clip(np.asarray(net, dtype=np.float64), 0.0, 1.0)
            return out0
        land_s = self.samples.get(LAND_FRACTION.name)
        if land_s is None:
            return np.ones(self.n)
        out: NDArray[np.float64] = np.clip(land_s.values, 0.0, 1.0)
        return out

    @cached_property
    def c(self) -> NDArray[np.float64]:
        """Cropland: a share of the node's whole area, never more than its land."""
        out: NDArray[np.float64] = np.minimum(
            np.clip(self.samples[CROPLAND_FRACTION.name].values, 0.0, 1.0), self.lf
        )
        return out

    @cached_property
    def water_base(self) -> NDArray[np.float64]:
        """The land whose watered share is the cropland's watered share: the cropland
        itself (the rule of G4), or with P7's cropland ``water="arable"`` the arable share
        (``extra["water_base"]``: the fields are spread over the arable land, so a share
        of them as large as the arable land's lies by the streams)."""
        base = self.extra.get("water_base")
        if base is None:
            return self.c
        out: NDArray[np.float64] = np.maximum(np.asarray(base, dtype=np.float64), self.c)
        return out

    @cached_property
    def iota(self) -> NDArray[np.float64]:
        c = self.c
        base = self.water_base
        irr = self.samples[IRRIGATED_FRACTION.name]
        out: NDArray[np.float64] = np.where(
            c > 0, np.clip(irr.values / np.maximum(base, 1e-300), 0.0, 1.0), 0.0
        )
        return out

    @cached_property
    def psi(self) -> float:
        return param(self.params.irrigated_ratio)

    @cached_property
    def crops(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.tech * self.soil
        return out

    @cached_property
    def wet(self) -> NDArray[np.float64]:
        """``wet(P)``: summer rain (precipitation from ``P_opt`` to ``P_wet``)."""
        p = self.params
        return ramp(self.prc, param(p.precip_opt), param(p.precip_wet))

    @cached_property
    def hot(self) -> NDArray[np.float64]:
        """The date climate ``h`` (global rules: where the date palm is known)."""
        out = ramp(self.tmp, *self.params.date_temp)
        if self.global_rules:
            out = out * self.world.avail("date_palm") * self.world.date_climate
        return out

    @property
    def global_rules(self) -> bool:
        """Whether the global rules apply (``ProductionParams.world`` is set)."""
        return self.params.world is not None

    @property
    def world(self) -> Any:
        """The :class:`~eranshahr.systems.livelihoods_world.WorldLand` of this context."""
        from eranshahr.systems.livelihoods_world import WorldLand

        w = self.extra.get("world")
        if w is None:
            w = self.extra["world"] = WorldLand(self)
        return w

    # -- terrain and water -------------------------------------------------------------

    @cached_property
    def terrain(self) -> tuple[NDArray[np.intp], Any, Any]:
        return self.system._terrain(self.ctx)

    @cached_property
    def salt(self) -> NDArray[np.bool_]:
        from eranshahr.systems.production import salt_flats

        p = self.params
        z, term, basin, interior = self.system._basins(self.ctx)
        out: NDArray[np.bool_] = salt_flats(
            z,
            term,
            basin,
            interior,
            self.lf,
            self.prc,
            param(p.salt_relief),
            param(p.salt_precip),
            param(p.salt_basin),
        )
        return out

    @cached_property
    def fish_waters(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Per node: the shelf and deep water landed there and the river channel area (m²);
        global rules: the layers of :mod:`eranshahr.data.world_water` where present."""
        if self.global_rules:
            q = self.world.p
            got = [self.layer(name) for name in (q.fish_shelf, q.fish_deep, q.river_channel)]
            present = [v for v in got if v is not None]
            if len(present) == len(got):
                # the open-water season: frozen seas and rivers are not fished most of the year
                open_water = ramp(self.tmp, *q.fish_ice_temp)
                shelf, deep, river = (
                    np.clip(np.nan_to_num(v), 0.0, None) * open_water for v in present
                )
                return shelf, deep, river
        out: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] = (
            self.system._fish_area(self.ctx, self.lf)
        )
        return out

    def stream_suitable(self) -> NDArray[np.float64]:
        """Where small streams may be diverted (the regional rule: node slope at most
        ``stream_max_slope``), as a 0/1 weight (a plugin or the global table may return
        a share of the node)."""
        if self.global_rules:
            out_g: NDArray[np.float64] = self.world.share_layer(self.world.p.stream_slope)
            return out_g
        _, _, slope = self.terrain
        out: NDArray[np.float64] = (slope <= param(self.params.stream_max_slope)).astype(np.float64)
        return out

    def qanat_suitable(self) -> NDArray[np.float64]:
        """Where qanats may be dug (node slope at most ``qanat_max_slope``), 0/1; global
        rules: the node's land share with slope below it."""
        if self.global_rules:
            out_g: NDArray[np.float64] = self.world.share_layer(self.world.p.qanat_slope)
            return out_g
        _, _, slope = self.terrain
        out: NDArray[np.float64] = (slope <= param(self.params.qanat_max_slope)).astype(np.float64)
        return out

    @cached_property
    def chi(self) -> NDArray[np.float64]:
        """``χ``: the share of the cropland watered by small streams and snowmelt (runoff
        routed down the terrain like groundwater; the large rivers, nodes with a river
        channel, take what reaches them)."""
        from eranshahr.systems.production import groundwater_extraction

        p = self.params
        rec, levels, _ = self.terrain
        prc, tmp, mass, lf, c = self.prc, self.tmp, self.mass, self.lf, self.water_base
        c_rain, c_snow = p.runoff_coefficient
        snow = 1.0 - ramp(tmp, *p.snow_temp)
        runoff = (
            (param(c_rain) + (param(c_snow) - param(c_rain)) * snow)
            * np.maximum(0.0, prc - param(p.recharge_threshold))
            * 1e-3
            * mass
            * lf
        )
        _, _, river_area = self.fish_waters
        stream_rec = np.where(river_area > 0, -1, rec)
        duty = param(p.water_duty)
        # winter cereals are irrigated where summers are dry; in summer-rain lands (the
        # Caspian lowland, the Hyrcanian slopes) the water goes to rice, under ``summer``
        eff_s = self.stream_efficiency(river_area)
        _, diverted = groundwater_extraction(
            runoff, stream_rec, eff_s, duty * (1.0 - self.iota) * c * mass, levels=levels
        )
        chi = np.where(c * mass > 0, diverted / np.maximum(duty * c * mass, 1e-300), 0.0)
        out: NDArray[np.float64] = np.clip(chi, 0.0, 1.0 - self.iota)
        return out

    def stream_efficiency(self, river_area: NDArray[np.float64]) -> NDArray[np.float64]:
        p = self.params
        ok = (self.stream_suitable() > 0) & (self.c > 0) & (river_area <= 0) & ~self.salt
        out: NDArray[np.float64] = np.where(
            ok, param(p.stream_efficiency) * (1.0 - self.dry_season), 0.0
        )
        if self.global_rules:
            out = out * self.stream_suitable()
        return out

    @cached_property
    def dry_season(self) -> NDArray[np.float64]:
        """Where the water of small streams and qanats goes to summer crops instead
        (regional: ``wet(P)``; global rules: the same ramp of the warm-season rain)."""
        if self.global_rules:
            p = self.params
            return ramp(self.world.p_summer, param(p.precip_opt), param(p.precip_wet))
        return self.wet

    @cached_property
    def gamma(self) -> NDArray[np.float64]:
        """``g_w``: the share of the cropland watered from groundwater (qanats, springs)."""
        from eranshahr.systems.production import groundwater_extraction

        p = self.params
        rec, levels, _ = self.terrain
        prc, mass, lf, c = self.prc, self.mass, self.lf, self.water_base
        recharge = (
            param(p.recharge_coefficient)
            * np.maximum(0.0, prc - param(p.recharge_threshold))
            * 1e-3
            * mass
            * lf
        )
        ok = (self.qanat_suitable() > 0) & (self.c > 0) & (self.psi > self.f_w) & ~self.salt
        eff = np.where(ok, param(p.extraction_efficiency) * (1.0 - self.dry_season), 0.0)
        if self.global_rules:
            eff = eff * self.qanat_suitable()
        duty = param(p.water_duty)
        demand = duty * (1.0 - self.iota - self.chi) * c * mass
        _, taken = groundwater_extraction(recharge, rec, eff, demand, levels=levels)
        gamma = np.where(c * mass > 0, taken / np.maximum(duty * c * mass, 1e-300), 0.0)
        out: NDArray[np.float64] = np.clip(gamma, 0.0, 1.0 - self.iota - self.chi)
        return out

    @cached_property
    def cm(self) -> NDArray[np.float64]:
        """Cropland area (m²)."""
        out: NDArray[np.float64] = self.c * self.mass
        return out

    @cached_property
    def dry(self) -> NDArray[np.float64]:
        """Rain-fed cropland (m²)."""
        out: NDArray[np.float64] = (1.0 - self.iota - self.chi - self.gamma) * self.cm
        return out

    # -- herds ---------------------------------------------------------------------------

    @cached_property
    def forage(self) -> NDArray[np.float64]:
        """The persons the year-round forage of the land not under crops carries at the
        reference herd (before transhumance)."""
        p = self.params
        prc, tmp = self.prc, self.tmp
        f0, f1 = p.forest_precip
        t0, t1 = p.forest_temp
        forest = ramp(prc, f0, f1) * ramp(tmp, t0, t1)
        g = 1.0 - (1.0 - param(p.forest_grazing)) * forest
        arid = ramp(prc, *p.pastoral_precip)
        out: NDArray[np.float64] = (
            np.maximum(self.lf - self.c, 0.0)
            * self.mass
            * miami_npp(prc, tmp)
            * g
            * arid
            * (~self.salt)
            * param(p.pastoral_offtake)
            / param(p.forage_per_person)
        )
        return out

    @cached_property
    def herd_forage(self) -> NDArray[np.float64]:
        """The forage persons where herds are kept (regional: everywhere; global rules:
        where livestock are known, and not under closed tropical forest)."""
        if self.global_rules:
            q = self.world.p
            tropical = ramp(self.prc, *q.herd_tropical_precip) * ramp(
                self.tmp, *q.herd_tropical_temp
            )
            out: NDArray[np.float64] = (
                self.forage
                * self.world.avail(q.livestock)
                * (1.0 - tropical)
                * self.world.herd_limits
            )
            return out
        return self.forage

    @cached_property
    def herds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(resident, transhumant)`` herders: the reference labour of ``pastoral`` and
        ``transhumant`` (snow-bound pastures carry herds only in summer, paired with
        winter pastures within reach)."""
        from eranshahr.systems.production import transhumance

        p = self.params
        forage = self.herd_forage
        summer_only = 1.0 - ramp(self.tmp, *p.winter_temp)
        alpine = summer_only * forage
        lowland = forage - alpine
        summer = (summer_only > 0) & (alpine > 0)
        ranges = self.system._summer_ranges(self.ctx, summer)
        herders, displaced = transhumance(alpine, lowland, ranges, param(p.winter_share))
        if summer.any():
            self.uses_graph = True
        return lowland - displaced, herders


# -- the regional potentials (the formulas of the production module docstring) ----------


def _rain(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    y_max = param(e.params.yield_max)
    return y_max * e.crops * e.f_t * e.f_w * e.dry, e.dry


def _irrigated_area(e: LandContext, share: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cropland watered with ``share`` outside the palm groves."""
    out: NDArray[np.float64] = share * e.cm * (1.0 - param(e.params.date_share) * e.hot)
    return out


def _canal(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    area = _irrigated_area(e, e.iota)
    y_max = param(e.params.yield_max)
    return y_max * e.psi * e.crops * e.f_t * e.supply * area, area


def _stream(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    area = _irrigated_area(e, e.chi)
    y_max = param(e.params.yield_max)
    return y_max * e.psi * e.crops * e.f_t * area, area


def _qanat(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    area = _irrigated_area(e, e.gamma)
    y_max = param(e.params.yield_max)
    return y_max * e.psi * e.crops * e.f_t * area, area


def _summer(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    p = e.params
    r_s = param(p.summer_irrigated)
    area = e.wet * e.dry + r_s * e.iota * e.cm
    land = e.wet * e.dry + r_s * e.supply * e.iota * e.cm
    lam = param(p.summer_yield) * e.crops * ramp(e.tmp, *p.summer_temp) * land
    return lam, area


def _dates(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    p = e.params
    delta = param(p.date_share)
    area = delta * e.hot * (e.iota + e.chi + e.gamma) * e.cm
    lam = (
        param(p.date_yield) * e.crops * e.hot * delta * (e.supply * e.iota + e.chi + e.gamma) * e.cm
    )
    return lam, area


def _pastoral(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ref = e.herds[0]
    return param(e.params.pastoral_output) * ref, ref


def _transhumant(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ref = e.herds[1]
    return param(e.params.pastoral_output) * ref, ref


def _fish(e: LandContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    p = e.params
    shelf, deep, river = e.fish_waters
    fish_kg = (
        param(p.fish_yield) * (shelf + param(p.deep_ratio) * deep)
        + param(p.river_fish_yield) * river
    )
    lam = param(p.fish_grain) * fish_kg
    return lam, lam / param(p.fish_output)


_P4: Final = "docs/p4-engine.md §3.1"
REGIONAL_LIVELIHOODS: Final[tuple[Livelihood, ...]] = (
    Livelihood(
        "rain", _rain, 0.7, 5.0, 0.1, 0.1, 2.0, 40.0, None,
        "winter cereals, rain-fed", _P4,
    ),
    Livelihood(
        "canal", _canal, 0.6, 15.0, 0.08, 0.1, 10.0, 90.0, None,
        "winter cereals, river and canal irrigation", _P4,
    ),
    Livelihood(
        "stream", _stream, 0.6, 10.0, 0.05, 0.1, 8.0, 120.0, None,
        "valley floors, terraces and orchards watered from small streams and snowmelt", _P4,
    ),
    Livelihood(
        "qanat", _qanat, 0.6, 10.0, 0.08, 0.1, 15.0, 100.0, None,
        "winter cereals, qanats and springs", _P4,
    ),
    Livelihood(
        "summer", _summer, 0.5, 20.0, 0.05, 0.1, 4.0, 200.0, None,
        "rice and summer crops (summer rain or rivers)", _P4,
    ),
    Livelihood(
        "dates", _dates, 0.85, inf, 0.0, 0.1, 8.0, 150.0, None,
        "date-palm groves of the hot irrigated lowlands", _P4,
    ),
    Livelihood(
        "pastoral", _pastoral, 0.85, inf, 0.0, 0.0, 5.0, None, None,
        "herds on the land not under crops, all year", _P4,
    ),
    Livelihood(
        "transhumant", _transhumant, 0.85, inf, 0.0, 0.0, 5.0, None, None,
        "herds summering on mountain pasture and wintering on lower pasture", _P4,
    ),
    Livelihood("fish", _fish, 0.8, inf, 0.0, 0.0, 2.0, None, None, "landed catch", _P4),
)  # fmt: skip
"""The nine livelihoods of P4 (the default table)."""


def regional(name: str) -> Callable[[], Livelihood]:
    """A plugin factory of the regional livelihood ``name``."""

    def make() -> Livelihood:
        return next(lv for lv in REGIONAL_LIVELIHOODS if lv.name == name)

    return make


# plugin factories of the regional livelihoods (group ``eranshahr.livelihoods``)
RAIN: Final = regional("rain")
CANAL: Final = regional("canal")
STREAM: Final = regional("stream")
QANAT: Final = regional("qanat")
SUMMER: Final = regional("summer")
DATES: Final = regional("dates")
PASTORAL: Final = regional("pastoral")
TRANSHUMANT: Final = regional("transhumant")
FISH: Final = regional("fish")
