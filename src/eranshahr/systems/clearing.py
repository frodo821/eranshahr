"""Clearing labour and tools, the land-work split, non-farm land and the easily cleared
land (P7, ``docs/p7-swidA.md``). All off by default: :class:`~eranshahr.systems.cropland.
IntensityParams` and :class:`~eranshahr.systems.cropland.CroplandParams` use them only when
their ``clearing``, ``labour_split``, ``easy`` or ``non_farm`` is set.

**A. Clearing cost** (:class:`ClearingParams`, per node and year, labour days): one hectare
of vegetation ``v`` (the share of the mature forest's biomass) costs
``ℓ(tool, v) = ℓ₁ v^gamma R_tool(v) / h_d`` days (:func:`clearing_days`), with ``R_iron = 1``
and ``R_stone(v) = R₁ v^β`` (``R₁`` at ``v = 1``, ``R_x`` at ``v = x_t``). Bronze is stone
unless :attr:`ClearingParams.bronze_as_iron`; copper is stone.

The year's wanted clearing (the land back from fallow ``C_r*``, the fallow passed between
fallow rules ``T_F`` and the new land ``C_n*``) is funded in that order from the budget
``s_c D N_A`` (:func:`fund`); what is not funded is not cleared: returning fallow stays
fallow and new land does not enter the system land. Only the cleared land is planted and
burned.

**Land-work split** (:class:`LabourSplitParams`): the crop labour ``H_crop`` splits into the
land workers ``N_A = a H_crop`` (clearing, then the upkeep of the intensity) and the
cultivators ``N_c = (1 - a) H_crop``; ``a`` equalises the cultivators' marginal product with
the land workers' discounted steady-state marginal product (:func:`land_work_share`).

**Non-farm land** (:class:`NonFarmParams`): lakes, salt pans and the settlements' ground are
not farmed; wetland only by paddy.

**Easily cleared land** (:class:`EasyLandParams`): ``"fixed"`` restricts the territory of
a settlement without usable iron to the node's easy share ``e`` (river bands and open
vegetation); ``"cost"`` prices new land inside the river band as regrown vegetation.

**One person-day budget** (:class:`BudgetParams`, ``docs/p7-ret.md``; off by default): the
farm persons' year ``D N_f`` (person-days) is spent on clearing ``H_clear``, the upkeep of
the intensity ``H_maint``, the crops' cultivation ``H_cult,i`` and the other livelihoods
``H_other,j``, each day once. The crop livelihoods' labour shares are the crop
enterprise's (clearing, upkeep and cultivation together); the state :data:`LAND_SPLIT` holds
the clearing's and the upkeep's fractions of it. The settlements stay ``N_f / m`` (their
count and territory), the centre intensity's labour is ``H_maint / (D N_f)`` of ``m``, the
clearing is funded from ``H_clear`` only (the unspent days are idle; the seed field too: no
land and no fire without days) and the cultivation's reference labour is ``(1 - s_land) ℓ P``.
Where ``ProductionParams.seasons`` gives two seasons, the year's days are one budget (no
season gets a whole year of days). The realised days are kept in
:data:`BUDGET_LEDGER`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "BAND_SHARE",
    "BUDGET_LEDGER",
    "CLEARED_BACK",
    "CLEARED_NEW",
    "CLEARING_LABOUR",
    "CLEARING_SHARE",
    "CLEARING_WANTED",
    "EASY_SHARE",
    "LAND_SPLIT",
    "LAND_WORK_SHARE",
    "LEDGER_COLUMNS",
    "NU_SALT",
    "NU_WATER",
    "NU_WET",
    "OPEN_SHARE",
    "BudgetParams",
    "ClearingParams",
    "EasyLandParams",
    "LabourSplitParams",
    "NonFarmParams",
    "clearing_days",
    "fallow_mean_vegetation",
    "fund",
    "land_work_share",
    "new_land_vegetation",
]

CLEARING_LABOUR: Final = "clearing_labour"
"""State: the labour days spent clearing in the year, ``(N,)`` (:class:`ClearingParams`)."""
CLEARING_SHARE: Final = "clearing_share"
"""State: ``q``, the share of the land workers' days spent clearing in the year, ``(N,)``
(the next year's upkeep labour is ``N_A (1 - q)``)."""
CLEARING_WANTED: Final = "clearing_wanted"
"""State: the labour days the wanted clearing would have cost, ``(N,)`` (a diagnostic)."""
CLEARED_NEW: Final = "cleared_new"
"""State: the new land cleared in the year (ha, with the fallow passed between rules),
``(N,)`` (a diagnostic)."""
CLEARED_BACK: Final = "cleared_back"
"""State: the fallow cleared again in the year (ha), ``(N,)`` (a diagnostic)."""
LAND_WORK_SHARE: Final = "land_work_share"
"""State: ``a``, the land workers' share of the crop labour for the next year, ``(N,)``."""
NU_WATER: Final = "swida_nu_water"
"""Layer: the node land's share under lakes (GLWD v2 classes 01 and 02)."""
NU_WET: Final = "swida_nu_wet"
"""Layer: the node land's share under wetland (GLWD v2 classes 04-31)."""
NU_SALT: Final = "swida_nu_salt"
"""Layer: the node land's share under salt pans (GLWD v2 class 32)."""
EASY_SHARE: Final = "swida_easy_share"
"""Layer: the easy share ``e`` of the node's land (within ``r_b`` of a river or open
vegetation; time-varying)."""
OPEN_SHARE: Final = "swida_open_share"
"""Layer: the share of the node's land under open (non-forest) vegetation (BIOME4 12-27 of
Beyer et al. 2020; time-varying)."""
BAND_SHARE: Final = "swida_band_share"
"""Layer: the node's land share within ``r_b`` of a river (static)."""
LAND_SPLIT: Final = "land_split"
"""State (:class:`BudgetParams`): the clearing's and the upkeep's fractions of the crop
enterprise's labour, ``(N, 2)``, for the year it is read (chosen: the year's allocation of
the crop livelihoods' days is ``H_clear = f_c H_crop``, ``H_maint = f_m H_crop`` and
``H_cult,i = (1 - f_c - f_m) H_i``)."""
BUDGET_LEDGER: Final = "budget_ledger"
"""State (:class:`BudgetParams`): the year's realised person-days and land per node,
``(N, len(LEDGER_COLUMNS))`` (columns :data:`LEDGER_COLUMNS`)."""
LEDGER_COLUMNS: Final = (
    "available",  # D N_f (person-days)
    "clear_chosen",  # H_clear allocated
    "clear_spent",  # the days the funded clearing cost
    "clear_idle",  # H_clear - spent (not reused in the year)
    "maint",  # H_maint
    "cult",  # Σ H_cult,i on crops with land this year
    "cult_idle",  # cultivation days of crops without land this year
    "other",  # Σ H_other,j on livelihoods with land this year
    "other_idle",  # days of other livelihoods without land this year
    "days_winter_rows",  # the realised days of the winter-season rows
    "days_summer_rows",  # ... of the summer-season rows
    "days_year_rows",  # ... of the year-round rows (counted once)
    "over",  # realised days beyond D N_f (> 0 only where two seasons each get a year)
    "seed_free_ha",  # new seed-field land opened without clearing days (0: paid)
    "seed_paid_ha",  # new seed-field land realised under the budget (zero unit cost included)
    "fire_seed",  # Γ of seed-field land opened without days (0 with the budget)
    "fire_paid",  # Γ of the land cleared with days (share of Ω per year)
    "infield_stock",  # Σ A ds of the settlements' discs over Ω (the intensity's land)
    "season_idle",  # cultivation days beyond the growing period's cap (in cult_idle)
)
"""The columns of :data:`BUDGET_LEDGER` (person-days, ha, or shares of ``Ω``)."""


@dataclass(frozen=True)
class ClearingParams:
    """The clearing cost and budget (module docstring, ``docs/p7-swidA.md`` §2)."""

    mature_hours: float = 290.0
    """``ℓ₁`` (person-hours per ha): iron tools, mature forest (Carneiro 1979b)."""
    exponent: float = 1.0
    """``gamma``: the cost ∝ ``v^gamma`` (【仮置】)."""
    stone_ratio: float = 7.5
    """``R₁``: stone over iron at ``v = 1`` (Carneiro 1979b)."""
    stone_ratio_regrown: float = 4.4
    """``R_stone`` at ``v = x_t`` (Townsend 1969 via Carneiro; range only)."""
    hours_per_day: float = 5.0
    """``h_d`` (hours of clearing work in a labour day; 【仮置】)."""
    season_share: float = 5.0 / 12.0
    """``s_c``: the clearing season's share of the land workers' year."""
    work_days: float = 100.0
    """``D`` (days per person and year): the production's ``work_days``."""
    x_start: float = 0.1
    """``x_0``: the vegetation at the end of cropping (the fallow rule's)."""
    x_regrown: float = 0.4
    """``x_t = V_r``: the vegetation of the fallow when it is cleared again."""
    bronze_as_iron: bool = False
    """Bronze tools clear as iron (【仮置】; default: as stone)."""
    all_crops: bool = True
    """Every crop pays for its new land; ``False``: only the burned crops."""
    iron_key: str = "iron"
    bronze_key: str = "bronze"
    open_layer: str | None = None
    """A layer of the node's open (non-forest) share ``s_o``: the vegetation cleared is the
    forest's, ``v (1 - s_o)`` (open land is cleared at no cost); ``None``: ``v`` as the
    fallow rule's vegetation (the mature forest everywhere)."""
    open_required: bool = False
    """``docs/p7-rep.md``: with :attr:`open_layer`, a world without that layer is an error
    (``False``, default: the layer missing, ``v`` as without :attr:`open_layer`, as before:
    the swidA ``swA`` variants and the budget variants of ``docs/p7-budget.md`` §4.3 ran so)."""

    def __post_init__(self) -> None:
        if self.open_required and self.open_layer is None:
            raise ValueError("open_required needs an open_layer")
        if not 0 < self.x_start < self.x_regrown < 1:
            raise ValueError("need 0 < x_start < x_regrown < 1")
        if min(self.mature_hours, self.stone_ratio, self.stone_ratio_regrown) <= 0:
            raise ValueError("mature_hours and the stone ratios must be > 0")
        if self.hours_per_day <= 0 or not 0 < self.season_share <= 1 or self.work_days <= 0:
            raise ValueError("need hours_per_day > 0, 0 < season_share <= 1, work_days > 0")

    @property
    def stone_exponent(self) -> float:
        """``β = ln(R₁/R_x)/ln(1/x_t)`` (the two points)."""
        return float(
            np.log(self.stone_ratio / self.stone_ratio_regrown) / np.log(1.0 / self.x_regrown)
        )

    @property
    def x_fallow(self) -> float:
        """``x̄_F``: the mean vegetation of the fallow (:func:`fallow_mean_vegetation`)."""
        return fallow_mean_vegetation(self.x_start, self.x_regrown)


def fallow_mean_vegetation(x_0: float, x_t: float) -> float:
    """``x̄_F = ln[(1 - x_0)/(1 - x_t)] / χ``: the time mean of the logistic regrowth from
    ``x_0`` to ``x_t`` (``χ = ln[x_t(1 - x_0)/(x_0(1 - x_t))]``)."""
    chi = np.log(x_t * (1.0 - x_0) / (x_0 * (1.0 - x_t)))
    return float(np.log((1.0 - x_0) / (1.0 - x_t)) / chi)


def clearing_days(v: ArrayLike, iron: ArrayLike, p: ClearingParams) -> NDArray[np.float64]:
    """``ℓ(tool, v) = ℓ₁ v^gamma R_tool(v) / h_d`` (days per ha); ``iron`` 0/1 (or bool)."""
    vv = np.clip(np.asarray(v, dtype=np.float64), 0.0, 1.0)
    it = np.asarray(iron, dtype=bool)
    stone = p.stone_ratio * np.power(vv, p.stone_exponent)
    r = np.where(it, 1.0, stone)
    out: NDArray[np.float64] = p.mature_hours * np.power(vv, p.exponent) * r / p.hours_per_day
    return out


def new_land_vegetation(
    x: ArrayLike, fallow: ArrayLike, unused: ArrayLike, x_fallow: float
) -> NDArray[np.float64]:
    """``V_n = x_n = clip((x - x̄_F F)/(u - F), 0, 1)``: the vegetation of the unused land
    outside the fallow (shares of ``Ω``); 0 where there is none."""
    xx = np.asarray(x, dtype=np.float64)
    ff = np.asarray(fallow, dtype=np.float64)
    uu = np.asarray(unused, dtype=np.float64)
    room = uu - ff
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(room > 1e-12, (xx - x_fallow * ff) / np.where(room > 1e-12, room, 1.0), 0.0)
    res: NDArray[np.float64] = np.clip(out, 0.0, 1.0)
    return res


def fund(
    budget: NDArray[np.float64], tiers: Sequence[NDArray[np.float64]]
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
    """The funded share ``r`` ``(N,)`` of each tier of wanted labour days ``(N,)`` (in
    order: each tier is paid in full before the next, the last one funded takes the same
    share at all its uses) and the days spent ``(N,)``."""
    left = np.clip(np.asarray(budget, dtype=np.float64), 0.0, None).copy()
    spent = np.zeros_like(left)
    out: list[NDArray[np.float64]] = []
    for want in tiers:
        w = np.clip(np.asarray(want, dtype=np.float64), 0.0, None)
        r = np.where(w > 0, np.minimum(1.0, left / np.where(w > 0, w, 1.0)), 1.0)
        paid = r * w
        left = np.clip(left - paid, 0.0, None)
        spent = spent + paid
        out.append(r)
    return out, spent


@dataclass(frozen=True)
class LabourSplitParams:
    """``N_A = a H_crop`` and ``N_c = (1 - a) H_crop`` (module docstring)."""

    land_share: Mapping[str, float] = field(default_factory=dict)
    """``s_land,i``: the land work's share of crop ``i``'s labour days ``ℓ_i`` (clearing,
    burning, tillage, fencing); the cultivation labour is ``ℓ_i (1 - s_land,i)``."""
    discount: str = "tau_s"
    """``μ``: ``"tau_s"``, ``1 - exp(-2 κ δ_c τ_s)`` with ``τ_s = 1/(κ δ_c)`` (the gain the
    land workers reach in ``τ_s`` years); ``"none"``: ``μ = 1``."""
    step: float = 0.05
    """The relative step of ``N_A`` in ``η_i = ∂ln P_i*/∂ln N_A`` (central difference)."""
    initial: float = 0.5
    """``a`` of a node with no previous value (【仮置】; endogenous from the first year)."""
    iterations: int = 8
    """Fixed-point iterations of ``a`` (the crops' ``alpha`` differ)."""
    pioneer: bool = False
    """The first settlement: where a crop is known, the settlements are
    ``max(H_crop, min(m, N_f)) / m`` and ``N_A = a`` times the same (the pioneer village's
    land workers come from the farm persons not yet in the crops); ``False``: ``H_crop / m``.
    Without it a node's crop land is proportional to its crop labour and the crop share 0 is
    a stable fixed point of the labour choice (docs/p7-swidA.md)."""

    def __post_init__(self) -> None:
        if self.discount not in ("tau_s", "none"):
            raise ValueError(f"discount must be 'tau_s' or 'none', got {self.discount!r}")
        if not 0 < self.step < 1 or not 0 < self.initial < 1:
            raise ValueError("need 0 < step < 1 and 0 < initial < 1")
        for k, v in self.land_share.items():
            if not 0 <= v < 1:
                raise ValueError(f"land_share[{k!r}] must be in [0, 1), got {v}")

    def mu(self) -> float:
        """``μ`` (:attr:`discount`)."""
        if self.discount == "none":
            return 1.0
        return float(1.0 - np.exp(-2.0))  # 2 κ δ_c τ_s with τ_s = 1/(κ δ_c)


def land_work_share(
    y0: NDArray[np.float64],
    alpha: NDArray[np.float64],
    eta: NDArray[np.float64],
    mu: float,
    start: NDArray[np.float64],
    iterations: int = 8,
) -> NDArray[np.float64]:
    """``a`` ``(N,)`` with ``a/(1 - a) = μ Σ alpha_i Y_i η_i / Σ (1 - alpha_i) Y_i`` and
    ``Y_i = Y_i⁰ (1 - a)^(1 - alpha_i)`` (``y0`` ``(K, N)`` the crops' output with all the crop
    labour cultivating, ``alpha`` ``(K,)``, ``eta`` ``(K, N)``); ``start`` where no crop
    yields."""
    al = np.asarray(alpha, dtype=np.float64)[:, None]
    y = np.clip(np.asarray(y0, dtype=np.float64), 0.0, None)
    et = np.clip(np.asarray(eta, dtype=np.float64), 0.0, None)
    a = np.clip(np.asarray(start, dtype=np.float64), 0.0, 0.999).copy()
    has = ((1.0 - al) * y).sum(axis=0) > 0
    for _ in range(max(int(iterations), 1)):
        yi = y * np.power(1.0 - a[None, :], 1.0 - al)
        num = mu * (al * yi * et).sum(axis=0)
        den = ((1.0 - al) * yi).sum(axis=0)
        ratio = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        a = np.where(has, ratio / (1.0 + ratio), a)
    out: NDArray[np.float64] = np.clip(a, 0.0, 0.999)
    return out


@dataclass(frozen=True)
class BudgetParams:
    """One person-day budget (module docstring; ``docs/p7-ret.md``). Needs the infield,
    ``land_once``, ``workers="farm"`` and the fallow; not with ``labour_split``,
    ``clearing`` or ``easy`` of ``docs/p7-swidA.md``."""

    land_share: Mapping[str, float] = field(default_factory=dict)
    """``s_land,i``: the share of crop ``i``'s labour days ``ℓ_i`` that is land work (paid
    from ``H_clear`` and ``H_maint``); the cultivation's reference labour is
    ``(1 - s_land,i) ℓ_i P_i``. Not a floor of any allocation."""
    clearing: ClearingParams = field(default_factory=ClearingParams)
    """The clearing cost per ha (:func:`clearing_days`) and the clearing season ``s_c``."""
    season_cap: bool = True
    """``H_clear`` is spent within the clearing season, at most ``s_c D N_f`` days (the rest
    idle); ``False``: no seasonal cap."""
    season_layer: str | None = None
    """A node layer of the growing period (days a year; e.g. :func:`growing_period`): the
    crops' cultivation days are at most ``D N_f LGP / 365`` (the farm persons' year in the
    growing period), the rest idle (``docs/p7-ret.md`` §2); ``None`` (default) or a missing
    layer: no cap."""
    initial: tuple[float, float] | None = None
    """``(f_c, f_m)`` where :data:`LAND_SPLIT` is not in the state; ``None``: the state
    must hold it (no default value is assumed)."""
    entry: Any = None
    """:class:`~eranshahr.systems.entry.EntryParams`: the entry of the crops from zero labour
    (``docs/p7-entry.md``, candidate A, provisional); ``None`` (default): none (a node whose
    crop enterprise has no days stays without crops)."""
    herd_entry: bool = False
    """``docs/p7-rep.md`` R3: the herds start like the crops. Where a node's herd livelihoods
    (:func:`~eranshahr.systems.entry.herd_rows`) have no labour they are left out of the
    entry term's ``m`` of the labour transition, and with :attr:`entry` they are judged
    (:mod:`eranshahr.systems.entry`); ``False`` (default): the herds enter by ``ε m_k``."""
    herd_revert: bool = False
    """``docs/p7-returns-design.md`` §5.2 (with :attr:`herd_entry`): a node whose shares were
    all on livelihoods it no longer has restarts from the entry weights (the herds without
    labour left out) instead of ``m`` (``H°``), so no herd starts there unjudged; ``False``
    (default): ``m``, the herds can start there (the recorded exception, ``docs/p7-scale.md``)."""
    herd_without_arable: bool = False
    """``docs/p7-returns-design.md`` §5.2 (with :attr:`herd_entry` and :attr:`entry`): the herd
    candidates need farm persons and pasture but no arable land; ``False`` (default): arable
    land too (a node with pasture and no arable land is not judged for the herds)."""

    def __post_init__(self) -> None:
        if (self.herd_revert or self.herd_without_arable) and not self.herd_entry:
            raise ValueError("herd_revert and herd_without_arable need herd_entry")
        for k, v in self.land_share.items():
            if not 0 <= v < 1:
                raise ValueError(f"land_share[{k!r}] must be in [0, 1), got {v}")
        if self.initial is not None:
            fc, fm = self.initial
            if fc < 0 or fm < 0 or fc + fm > 1:
                raise ValueError(f"initial needs f_c, f_m >= 0, f_c + f_m <= 1: {self.initial}")
        if not self.clearing.all_crops:
            raise ValueError("the budget needs every crop to pay for its land (all_crops)")


@dataclass(frozen=True)
class NonFarmParams:
    """Land no crop uses (module docstring): ``Ω_k = L (1 - ice)(1 - nu_w - nu_salt - nu_s -
    [k ≠ paddy] nu_wet)``; the lakes leave every land livelihood, the settlements' ground the
    hunters too."""

    settlement_m2: float = 100.0
    """``a_s`` (m² per person): the settlements' ground (100 persons/ha; range only)."""
    wet_crops: tuple[str, ...] = ("paddy",)
    """The crops that use wetland."""
    water: str = NU_WATER
    wet: str = NU_WET
    salt: str = NU_SALT

    def __post_init__(self) -> None:
        if self.settlement_m2 < 0:
            raise ValueError("settlement_m2 must be >= 0")


@dataclass(frozen=True)
class EasyLandParams:
    """The easily cleared land (module docstring): ``"fixed"`` (B(i)) or ``"cost"``
    (B(ii), needs :class:`ClearingParams`)."""

    mode: str = "fixed"
    easy: str = EASY_SHARE
    band: str = BAND_SHARE

    def __post_init__(self) -> None:
        if self.mode not in ("fixed", "cost"):
            raise ValueError(f"mode must be 'fixed' or 'cost', got {self.mode!r}")
