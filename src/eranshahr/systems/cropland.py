"""Cropland from farm labour (P7, ``docs/p7-crop.md``). Off by default: production reads
the cropland of a layer (``cropland_fraction``, HYDE in the regional and global runs)
unless ``ProductionParams.cropland`` is set.

P7 has no cropland input (no HYDE, ``docs/p7-design.md`` §1): the cropland follows from
the labour the farmers put into the crops. Per node ``i`` and crop livelihood ``k`` (the
livelihoods with ``labour_days``):

- the **area a person works** at the reference intensity ``ā_k = 10⁴ D / ℓ_k`` (m²; the
  G4 reference labour ``H°_k = area_k ℓ_k / (10⁴ D)`` solved for the area, no new value);
- the **area the labour asks for** ``W_i = Σ_k H_ik ā_k`` with ``H_ik = s_ik F_i`` (the
  labour shares at the start of the year times the farm persons);
- the **target cropland** ``C*_i m_i = min(A_i m_i, W_i)``, ``A_i = L_i (1 - ice_i) g_i``
  the arable share: land, ice-free, and (optionally) the share of the node with gentle
  slopes (a layer such as ``slope_fraction_below[0.15]``);
- the **cropland** ``C_i``: ``C*_i`` at once (default), or with clearing and abandonment
  lags ``C(t) = C(t-1) + (C* - C(t-1)) (1 - exp(-1/τ))``, ``τ`` = ``clearing_years``
  when it grows and ``abandon_years`` when it shrinks (0: at once);
- the **seed**: with no cropland the crops have no potential and no labour can start, so
  where a crop is known (the crop keys of the crop livelihoods in ``known_crops``; every
  node with arable land without the crop knowledge) the potential reads at least
  ``min(a_seed / m_i, A_i)`` (one household's first field). The cropland recorded
  (state ``cropland``) is ``C_i``, the worked area, without the seed.

The watered shares of the cropland (rivers, small streams, groundwater) are G4's shares
of the cropland, or with ``water="arable"`` the shares of the arable land. The fallow is
in the G4 yields and labour days (per m² of cropland, fallow included), so no separate
fallow factor. Values: ``docs/p7-crop.md`` §1.6.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import exp
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.uncertain import Param

__all__ = [
    "CROPLAND",
    "INFIELD",
    "INFIELD_EDGE",
    "INFIELD_TERRITORY",
    "INTENSITY",
    "CroplandParams",
    "InfieldParams",
    "IntensityParams",
    "StockParams",
    "arable_fraction",
    "area_per_person",
    "crop_keys",
    "cropland_step",
    "infield_plant",
    "plant_shares",
    "seed_mask",
    "stock_step",
    "worked_area",
]

CROPLAND: Final = "cropland"
"""State: the worked cropland per node as a share of the node's area, ``(N,)``
(:class:`CroplandParams`; the seed of the potential not included)."""


@dataclass(frozen=True)
class StockParams:
    """The owner's candidate equation of the cultivated share ``A`` of a node (2026-12-19,
    ``docs/p7-cap.md`` §5): ``dA/dt = (upsilon / δ_c) n / A - κ δ_c A`` with ``n`` the crop
    labour per km² of the node. Units: ``δ_c`` person-days of upkeep per ha a year,
    ``κ δ_c`` per year, ``upsilon`` such that ``upsilon n / δ_c`` is per year. Off by default."""

    efficiency: Param = 2.64e-3
    """``upsilon`` (【仮置】, docs/p7-cap.md §2d)."""
    upkeep: Param = 165.0
    """``δ_c`` (person-days/ha/yr, docs/p7-cap.md §2d)."""
    reversion: Param = 1.0 / (165.0 * 25.0)
    """``κ`` (``κ δ_c = 1 / τ_s``, docs/p7-cap.md §2d)."""


SEED_RULES: Final = ("fixed", "settlements")
"""The rules of :attr:`CroplandParams.seed_rule`."""
INTENSITY: Final = "cultivation_intensity"
"""State: the cultivation intensity ``A`` per node, ``(N,)`` (:class:`IntensityParams`;
dimensionless, how continuously the arable land is worked)."""


INFIELD_EDGE: Final = "infield_edge"
"""State (diagnostic, :attr:`IntensityParams.diagnostics`): the share of a settlement's
territory inside the edge of its chosen disc, ``(N,)`` (1: the disc is the whole
territory; 0 where no settlement farms), ``docs/p7-theta.md``."""
INFIELD_TERRITORY: Final = "infield_territory"
"""State (diagnostic): a settlement's territory over the walking disc ``π d_max²``,
``(N,)`` (below 1: the node's land per settlement squeezes the territory; 1 where no
settlement farms), ``docs/p7-theta.md``."""


INFIELD: Final = "infield_cropland"
"""State: the planted share of the node's area where the local intensity is at least
:attr:`InfieldParams.infield_intensity` (the infield), ``(N,)`` (:class:`InfieldParams`)."""


@dataclass(frozen=True)
class InfieldParams:
    """``∂δ/∂S`` (the owner's remark 2026-12-19, ``docs/p7-cap.md`` §2n): the upkeep of a
    field rises with its distance ``d`` from the settlement, ``δ(d) = δ_c u (1 + d/d₀)``
    (``u`` the node's steep factor). The farm persons ``N`` of a node live in ``N / m``
    settlements of ``m``; each works a disc of area ``s_e`` (at most the walking territory
    ``π d_max²`` or the node's land per settlement) with the labour density
    ``ℓ(s) ∝ 1/δ̂(s)²`` that maximises the planted area of one crop, so the local
    intensity is ``A(s) = A₀ / δ̂(s)²`` (``δ̂ = δ/δ_c``); the edge ``s_e`` maximises the
    food of the year (proportional planting shares at each point). ``A₀`` follows
    :func:`stock_step` toward its target. Off by default."""

    settlement: float = 100.0
    """``m``: farm persons per settlement."""
    reach_km: float = 1.0
    """``d₀`` (km): the distance at which the upkeep doubles."""
    territory_km: float = 5.0
    """``d_max`` (km): the walking limit of a settlement's fields."""
    grid: int = 32
    """Rings of the disc (the first inside ``1e-5`` of the territory, then geometric)."""
    infield_intensity: float = 0.66
    """``A`` at or above which a field counts as infield (the diagnostic :data:`INFIELD`)."""

    def __post_init__(self) -> None:
        if self.settlement <= 0 or self.reach_km <= 0 or self.territory_km <= 0:
            raise ValueError("settlement, reach_km and territory_km must be > 0")
        if self.grid < 2:
            raise ValueError(f"grid must be >= 2, got {self.grid}")


def infield_plant(
    workers: NDArray[np.float64],
    omega_km2: NDArray[np.float64],
    potential: NDArray[np.float64],
    thresholds: NDArray[np.float64],
    steep: NDArray[np.float64],
    previous: NDArray[np.float64] | None,
    stock: StockParams,
    infield: InfieldParams,
    dt: float = 1.0,
    width: bool = False,
    fertility: NDArray[np.float64] | None = None,
    diagnostics: dict[str, NDArray[np.float64]] | None = None,
    classes: NDArray[np.int64] | None = None,
    class_share: NDArray[np.float64] | None = None,
    weights: NDArray[np.float64] | None = None,
    labour_factor: NDArray[np.float64] | None = None,
    territory_share: NDArray[np.float64] | None = None,
    steady: bool = False,
    stock_out: dict[str, NDArray[np.float64]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The planted shares of ``Ω`` per crop ``(K, N)``, the settlement intensity ``A₀``
    ``(N,)`` and the infield share of ``Ω`` ``(N,)`` (:class:`InfieldParams`).

    ``workers`` farm persons, ``omega_km2`` the area ``Ω``, ``potential`` ``(K, N)`` the
    crops' food on all of ``Ω`` (the proportional weights), ``thresholds`` ``g_i``,
    ``steep`` the node's upkeep factor ``u``. With ``k² = upsilon / (κ δ_c²)`` (``A*² / n``
    of :func:`stock_step`) and ``J(s_e) = ∫₀^{s_e} δ̂⁻² ds``, the budget gives the target
    ``A₀*² = k² m / J(s_e)``. ``width``: the per-crop width ``h_i`` (:func:`~eranshahr.
    systems.fallow.crop_sigma`); ``fertility`` ``θ`` ``(N,)`` (1/yr): ``A₀`` follows
    :func:`~eranshahr.systems.fallow.intensity_step` and the target is ``A₀*`` with ``θ``
    (``None``: :func:`stock_step`, as before). ``diagnostics``: a dict that receives
    :data:`INFIELD_EDGE` and :data:`INFIELD_TERRITORY` (nothing else changes).

    Land classes (``docs/p7-acct.md``; ``classes`` ``None``: one class, all of ``Ω``, as
    before): row ``r`` of ``potential`` is a crop on the land class ``classes[r]``, which
    covers ``class_share[classes[r]]`` ``(J, N)`` of ``Ω`` (spread evenly over the
    territory); ``potential`` is then the food per unit area of that class. In each ring
    the crops of a class share the class's land by ``w = p / Σ_class p`` and are planted on
    ``w σ`` of it, so a class is never planted beyond its share. ``weights`` ``(K, N)``:
    the ``p`` of the shares in place of ``potential`` (which stays the food of the edge
    choice); ``None``: ``potential``.

    ``docs/p7-swidA.md`` (all ``None``/``False`` by default: as before):
    ``labour_factor`` ``(N,)`` the land workers' share ``φ`` of a settlement's ``m``
    (``a (1 - q)`` with the labour split), so the target is ``A₀*² = k² m φ / J``;
    ``territory_share`` ``(N,)`` the share ``e`` of ``Ω`` a settlement's territory may use
    (``min(π d_max², e Ω / settlements)``); ``steady``: ``A₀`` is its target (the
    equilibrium), not one step toward it.

    ``stock_out`` (``docs/p7-ret.md``; ``None`` by default): a dict that receives
    ``"infield_stock"`` ``(N,)``, the intensity summed over the settlements' chosen discs,
    ``Σ A(s) ds`` over ``Ω`` (nothing else changes)."""
    w_n = np.clip(np.asarray(workers, dtype=np.float64), 0.0, None)
    om = np.asarray(omega_km2, dtype=np.float64)
    pot = np.asarray(potential, dtype=np.float64)
    g = np.asarray(thresholds, dtype=np.float64)[:, None]
    k_crops, n = pot.shape
    from eranshahr.engine.system import param

    eff, d_c, rev = (float(param(x)) for x in (stock.efficiency, stock.upkeep, stock.reversion))
    k2 = eff / (rev * d_c**2)
    m = float(infield.settlement)
    planted = np.zeros((k_crops, n))
    infield_share = np.zeros(n)
    prev = None if previous is None else np.asarray(previous, dtype=np.float64)
    act = np.flatnonzero((w_n > 0) & (om > 0) & (pot > 0).any(axis=0))
    theta = None if fertility is None else np.clip(np.asarray(fertility, dtype=np.float64), 0, None)

    phi = None if labour_factor is None else np.clip(
        np.asarray(labour_factor, dtype=np.float64), 0.0, None)  # fmt: skip

    def step(target: NDArray[np.float64]) -> NDArray[np.float64]:
        if steady:  # the equilibrium A* of the target (docs/p7-swidA.md)
            b = rev * d_c
            th = np.zeros_like(target) if theta is None else theta
            return np.asarray(
                (th + np.sqrt(th**2 + 4.0 * b * b * k2 * target)) / (2.0 * b), dtype=np.float64
            )
        if theta is None:
            return stock_step(prev, target, eff, d_c, rev, dt)
        from eranshahr.systems.fallow import intensity_step

        return intensity_step(prev, target, eff, d_c, rev, theta, dt)

    if diagnostics is not None:
        diagnostics[INFIELD_EDGE] = np.zeros(n)
        diagnostics[INFIELD_TERRITORY] = np.ones(n)
    if stock_out is not None:
        stock_out["infield_stock"] = np.zeros(n)
    if not len(act):
        target = np.zeros(n)
        a_out = step(target)
        return planted, a_out, infield_share
    settlements = w_n[act] / m
    om_t = om[act]
    if territory_share is not None:  # docs/p7-swidA.md B(i): the easy share e of Ω
        om_t = om_t * np.clip(np.asarray(territory_share, dtype=np.float64)[act], 0.0, 1.0)
    territory = np.minimum(np.pi * infield.territory_km**2, om_t / settlements)
    gg = infield.grid
    # the share of the territory inside ring j: 0, then geometric from 1e-5 to 1 (the
    # best disc of a small settlement is a tiny share of a walking territory)
    edges = np.concatenate(([0.0], np.geomspace(1e-5, 1.0, gg)))
    s_lo = edges[:-1, None] * territory[None, :]
    s_hi = edges[1:, None] * territory[None, :]
    ds = s_hi - s_lo  # (G, n_act)
    d_mid = np.sqrt(0.5 * (s_lo + s_hi) / np.pi)
    dhat = np.asarray(steep, dtype=np.float64)[act][None, :] * (1.0 + d_mid / infield.reach_km)
    q = ds / dhat**2
    big_j = np.cumsum(q, axis=0)  # J at each edge (G, n_act)
    p_a = pot[:, act]
    cls = None if classes is None else np.asarray(classes, dtype=np.int64)
    a_cls: Any = None
    wt_a: Any = None
    members: list[NDArray[np.int64]] = []
    if cls is not None:  # docs/p7-acct.md: the land classes
        if class_share is None or len(cls) != k_crops:
            raise ValueError("classes need one class per row and class_share")
        a_cls = np.asarray(class_share, dtype=np.float64)[cls][:, act]  # (K, n_act)
        wt_a = p_a if weights is None else np.asarray(weights, dtype=np.float64)[:, act]
        members = [np.flatnonzero(cls == j) for j in np.unique(cls)]

    def rings(a_centre: NDArray[np.float64], e: NDArray[np.int64]) -> Any:
        a_loc = a_centre[None, :] / dhat**2
        inside = np.arange(gg)[:, None] <= e[None, :]
        a_loc = np.where(inside, a_loc, 0.0)
        if width:
            from eranshahr.systems.fallow import crop_sigma

            sig = crop_sigma(a_loc[None, :, :], g[:, :, None], True)
        else:
            sig = np.clip(a_loc[None, :, :] - g[:, :, None], 0.0, 1.0)  # (K, G, n_act)
        if cls is not None:  # each class's land shared by its crops (docs/p7-acct.md)
            pk = wt_a[:, None, :] * sig
            tot = np.empty_like(pk)
            for rows in members:
                tot[rows] = pk[rows].sum(axis=0)[None, :, :]
            w = np.where(tot > 0, pk / np.where(tot > 0, tot, 1.0), 0.0)
            return a_loc, w * sig  # planted share of each ring's class land per row
        pk = p_a[:, None, :] * sig
        tot = pk.sum(axis=0)
        w = np.where(tot > 0, pk / np.where(tot > 0, tot, 1.0), 0.0)
        share = w * sig  # planted share of each ring's land per crop
        return a_loc, share

    best = np.full(len(act), -1.0)
    best_e = np.zeros(len(act), dtype=np.int64)
    th_act = None if theta is None else theta[act]
    m_a: Any = m if phi is None else m * phi[act]  # docs/p7-swidA.md: m φ
    for e in range(gg):
        if th_act is None:
            a_c = np.sqrt(k2 * m_a / big_j[e])
        else:  # A₀* of Ȧ = a/A + θ - bA, a/b = k² m/J
            b = rev * d_c
            a_c = (th_act + np.sqrt(th_act**2 + 4.0 * b * b * k2 * m_a / big_j[e])) / (2.0 * b)
        _, share = rings(a_c, np.full(len(act), e))
        if cls is not None:
            share = share * a_cls[:, None, :]  # shares of the ring's land (docs/p7-acct.md)
        food = (p_a[:, None, :] * share * ds[None, :, :]).sum(axis=(0, 1))
        better = food > best
        best = np.where(better, food, best)
        best_e = np.where(better, e, best_e)
    density = np.zeros(n)  # the labour per km² of the chosen disc, ``m / J``: A₀*² = k² m/J
    density[act] = m_a / big_j[best_e, np.arange(len(act))]
    a_out = step(density)
    a_loc, share = rings(a_out[act], best_e)
    if cls is not None:
        share = share * a_cls[:, None, :]
    area = (share * ds[None, :, :]).sum(axis=1) * settlements[None, :]
    planted[:, act] = area / om[act][None, :]
    inner = (a_loc >= infield.infield_intensity)[None, :, :]
    infield_share[act] = (share * ds[None, :, :] * inner).sum(axis=(0, 1)) * settlements / om[act]
    if stock_out is not None:
        stock_out["infield_stock"][act] = (a_loc * ds).sum(axis=0) * settlements / om[act]
    if diagnostics is not None:
        diagnostics[INFIELD_EDGE][act] = edges[best_e + 1]
        diagnostics[INFIELD_TERRITORY][act] = territory / (np.pi * infield.territory_km**2)
    return planted, a_out, infield_share


@dataclass(frozen=True)
class IntensityParams:
    """The owner's equation read with ``A`` as a cultivation intensity (2026-12-19,
    ``docs/p7-cap.md`` §2f): ``A`` follows :func:`stock_step` with ``n`` the crop labour
    per km² of arable land; crop ``i`` is planted on the share ``w_i clamp(A - g_i, 0, 1)``
    of the arable land, with ``w`` (``Σ w ≤ 1``) the food-maximising planting shares of
    the year (:func:`plant_shares`). Off by default."""

    stock: StockParams = field(default_factory=lambda: StockParams())
    """``upsilon``, ``δ_c`` and ``κ`` of the equation."""
    thresholds: Mapping[str, float] = field(default_factory=dict)
    """``g_i`` by livelihood name (dimensionless; missing: 0)."""
    planting: str = "optimal"
    """How ``w`` is set: ``"optimal"`` (the food-maximising shares, :func:`plant_shares`,
    §2f) or ``"proportional"`` (the owner's rule, §2h: ``w_i = p_i / Σ p_k`` with
    ``p_i = c_i clamp(A - g_i, 0, 1)``, ``c_i`` the persons a km² of crop ``i`` feeds)."""

    over: str = "arable"
    """``Ω``: ``"arable"`` (the gentle ice-free land, §2f-§2h) or ``"land"`` (the owner's
    reading, §2i: the ice-free land of the node, ``A`` uniform on it; on its steep share,
    slope ``≥ 0.15``, crop ``i`` needs ``A > g_i + steep_shift``)."""
    steep_shift: float = 0.66
    """``Δg`` of the steep share with ``over="land"`` (【仮置】, §2i; withdrawn, §2j)."""
    steep_upkeep: float | None = None
    """With ``over="land"``: ``f``, the upkeep of the steep share (slope ``≥ 0.15``) over
    the gentle share's (§2j). The node's upkeep is ``δ_c (s_g + (1 - s_g) f)`` and no
    threshold shift is used; ``None``: the threshold shift :attr:`steep_shift`."""

    infield: InfieldParams | None = None
    """``∂δ/∂S`` (§2n): the upkeep rises with the distance from the settlement and the
    intensity is a profile within the node (:func:`infield_plant`; with
    ``planting="proportional"``); ``None``: ``A`` uniform on ``Ω``."""

    workers: str = "crops"
    """``∂N``: ``"crops"`` (the crop labour, §2f) or ``"farm"`` (all the farm workers,
    the owner's decision 2026-12-19, §2k), per km² of ``Ω``."""

    fallow: Any = None
    """The fallow of the crop systems (:class:`~eranshahr.systems.fallow.FallowParams`,
    ``docs/p7-burn.md``): the planted share is the system land ``c_i`` and the food comes
    from its cropped part ``P_i``; ``None``: all of it is cropped."""
    burn: Any = None
    """Burning (:class:`~eranshahr.systems.fallow.BurnParams`, ``docs/p7-burn.md``): the
    vegetation of the unused land and the fertility ``θ`` its burning adds to ``Ȧ`` (the
    previous year's burning); ``None``: no ``θ``."""
    width: bool = False
    """``h_i = |1 - g_i|`` (``docs/p7-notation.md``): crop ``i`` covers its share at
    ``σ((A - g_i)/h_i)`` (a step at ``g_i = 1``); ``False``: ``σ(A - g_i)``."""
    diagnostics: bool = False
    """Store :data:`INFIELD_EDGE` and :data:`INFIELD_TERRITORY` (with ``infield``; a
    diagnostic only, ``docs/p7-theta.md``). Off by default."""
    land_once: bool = False
    """``docs/p7-acct.md`` (with ``infield``): each crop's potential and reference labour
    are its yield per m² on the land class it can use (rain-fed, irrigated; streams,
    qanats and palm groves each their own), with no ``crop_choice`` sharing, and the
    infield allocates each class's land among its crops once (``p = (y φ)^m σ``), so the
    planted share is the land the food and the reference labour come from. ``False``
    (default): the potentials on the land ``crop_choice`` gave each crop, times the
    planted share."""
    choice_exponent: Param = 1.0
    """``m`` of ``p = (y φ)^m σ`` with :attr:`land_once` (1: the notation,
    ``docs/p7-notation.md``; 4: ``crop_choice``'s sharpness on the per-m² yields)."""
    inhabited_only: bool = False
    """``docs/p7-acct.md``: no seed field and no burning where no farm person lives (the
    vegetation regrows; ``docs/p7-burn.md``: no people, ``λ = 0``). ``False``
    (default): the seed field wherever a crop is known, its clearing burned."""
    clearing: Any = None
    """``docs/p7-swidA.md`` A: the clearing labour and tools
    (:class:`~eranshahr.systems.clearing.ClearingParams`; needs ``labour_split``,
    ``land_once`` and the fallow); ``None`` (default): the land is cleared for free."""
    labour_split: Any = None
    """``docs/p7-swidA.md``: the land workers ``N_A`` and the cultivators ``N_c``
    (:class:`~eranshahr.systems.clearing.LabourSplitParams`; needs ``land_once`` and
    ``workers="farm"``); ``None`` (default): all the farm persons drive ``A`` and all the
    crop labour cultivates."""
    easy: Any = None
    """``docs/p7-swidA.md`` B: the easily cleared land
    (:class:`~eranshahr.systems.clearing.EasyLandParams`); ``None`` (default): off."""
    forage_fallow: float | None = None
    """``docs/p7-swidA.md``: the hunters' land is ``lf - nu_s - P - (1 - w_F) F`` with this
    ``w_F`` (the fallow's weight; needs the fallow); ``None`` (default): ``lf - c``."""
    budget: Any = None
    """``docs/p7-ret.md``: one person-day budget for clearing, upkeep, cultivation and the
    other livelihoods (:class:`~eranshahr.systems.clearing.BudgetParams`; needs the
    infield, ``land_once``, ``workers="farm"`` and the fallow); ``None`` (default): all the
    farm persons drive ``A`` and the land is cleared for free."""

    def __post_init__(self) -> None:
        if self.workers not in ("crops", "farm"):
            raise ValueError(f"workers must be 'crops' or 'farm', got {self.workers!r}")
        if self.over not in ("arable", "land"):
            raise ValueError(f"over must be 'arable' or 'land', got {self.over!r}")
        if self.planting not in ("optimal", "proportional"):
            raise ValueError(f"planting must be 'optimal' or 'proportional', got {self.planting!r}")


@dataclass(frozen=True)
class CroplandParams:
    """The cropland from farm labour (module docstring; values ``docs/p7-crop.md`` §1.6)."""

    seed_area: Param = 1e4
    """``a_seed`` (m²): the cropland the potential reads where a crop is known but nobody
    farms yet (one household's first field, 1 ha; 【仮置】)."""
    seed_rule: str = "fixed"
    """The node's seed field target ``B_N`` (``docs/p7-returns-design.md`` §2.2):
    ``"fixed"`` (default) :attr:`seed_area` per node; ``"settlements"`` :attr:`seed_area`
    times ``N_f / m`` (the farm persons at the start of the year over the settlement size
    ``m`` of the intensity's infield; fractional settlements as the expected area, not
    rounded up). A world's ``data["seed_scale"]`` (``(N,)``, the representative settlement
    of :mod:`eranshahr.systems.entry` with ``EntryParams.scale``) multiplies it."""
    clearing_years: Param = 0.0
    """``τ_c`` (years): the lag of the cropland growing toward the labour's area (0: at
    once; the take-up of a crop is already ``transition_years``)."""
    abandon_years: Param = 0.0
    """``τ_a`` (years): the lag of the cropland shrinking (0: at once)."""
    slope_layer: str | None = None
    """A layer of the node's share with gentle slopes (e.g. ``slope_fraction_below[0.15]``)
    multiplying the arable share; ``None`` or a missing layer: 1."""
    water: str = "cropland"
    """Of what the watered shares (rivers ``ι``, small streams ``χ``, groundwater ``g_w``)
    are shares: ``"cropland"`` (G4's rule: the water goes to the cropland first, so a
    small cropland with ample runoff is watered whole) or ``"arable"`` (the fields are
    spread over the arable land: the cropland's watered share is the arable land's)."""

    arable_scale: Param | None = None
    """Diagnostic only (``docs/p7-cap.md``; ``None``, the default: nothing changes): a
    uniform factor on the arable share ``A`` (a stand-in for the land the climate and
    slope allow but the soil does not; not a mechanism of the model)."""

    stock: StockParams | None = None
    """The owner's candidate (``docs/p7-cap.md`` §5; ``None``, the default: the rule
    above): the cropland is a stock moved by opening and abandonment, :func:`stock_step`,
    in place of the area the labour works."""

    intensity: IntensityParams | None = None
    """The owner's equation with ``A`` the cultivation intensity (``docs/p7-cap.md`` §2f;
    ``None``, the default: the rule above). Replaces the worked area and :attr:`stock`."""
    non_farm: Any = None
    """``docs/p7-swidA.md``: the land no crop uses
    (:class:`~eranshahr.systems.clearing.NonFarmParams`; with ``intensity`` over the land
    and ``land_once``); ``None`` (default): all the ice-free land."""

    def __post_init__(self) -> None:
        if self.water not in ("cropland", "arable"):
            raise ValueError(f"water must be 'cropland' or 'arable', got {self.water!r}")
        if self.seed_rule not in SEED_RULES:
            raise ValueError(f"seed_rule must be one of {SEED_RULES}, got {self.seed_rule!r}")
        if self.seed_rule != "fixed" and (self.intensity is None or self.intensity.infield is None):
            raise ValueError("seed_rule='settlements' needs the intensity's infield (m)")


def area_per_person(labour_days: NDArray[np.float64], work_days: float) -> NDArray[np.float64]:
    """``ā_k = 10⁴ D / ℓ_k`` (m² per person) of the crop livelihoods, 0 for the others
    (``ℓ_k`` NaN)."""
    days = np.asarray(labour_days, dtype=np.float64)
    crops = np.isfinite(days) & (days > 0)
    out: NDArray[np.float64] = np.where(crops, 1e4 * work_days / np.where(crops, days, 1.0), 0.0)
    return out


def worked_area(
    shares: NDArray[np.float64], farm: NDArray[np.float64], per_person: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``W_i = Σ_k s_ik F_i ā_k`` (m²): ``shares`` ``(N, K)``, ``farm`` ``(N,)``."""
    s = np.asarray(shares, dtype=np.float64)
    out: NDArray[np.float64] = (s @ np.asarray(per_person, dtype=np.float64)) * np.asarray(
        farm, dtype=np.float64
    )
    return out


def arable_fraction(
    land: NDArray[np.float64],
    ice: NDArray[np.float64] | None = None,
    gentle: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``A = L (1 - ice) g`` (each clipped to [0, 1]; a missing factor is 1)."""
    out = np.clip(np.nan_to_num(np.asarray(land, dtype=np.float64)), 0.0, 1.0)
    if ice is not None:
        out = out * (1.0 - np.clip(np.nan_to_num(np.asarray(ice, dtype=np.float64)), 0.0, 1.0))
    if gentle is not None:
        g = np.clip(np.nan_to_num(np.asarray(gentle, dtype=np.float64), nan=1.0), 0.0, 1.0)
        out = out * g
    result: NDArray[np.float64] = out
    return result


def cropland_step(
    previous: NDArray[np.float64] | None,
    target: NDArray[np.float64],
    clearing_years: float,
    abandon_years: float,
    dt: float = 1.0,
) -> NDArray[np.float64]:
    """The cropland after one step toward ``target`` (module docstring; ``previous``
    ``None``: the target)."""
    target = np.asarray(target, dtype=np.float64)
    if previous is None or (clearing_years <= 0 and abandon_years <= 0):
        return target.copy()
    prev = np.asarray(previous, dtype=np.float64)
    if prev.shape != target.shape:
        return target.copy()

    def rate(tau: float) -> float:
        return 1.0 if tau <= 0 else 1.0 - exp(-dt / tau)

    r = np.where(target > prev, rate(clearing_years), rate(abandon_years))
    out: NDArray[np.float64] = prev + (target - prev) * r
    return out


def stock_step(
    previous: NDArray[np.float64] | None,
    labour_density: NDArray[np.float64],
    efficiency: float,
    upkeep: float | NDArray[np.float64],
    reversion: float,
    dt: float = 1.0,
) -> NDArray[np.float64]:
    """One step of ``dA/dt = (upsilon / δ_c) n / A - κ δ_c A`` (:class:`StockParams`), solved
    exactly: ``u = A²`` obeys ``du/dt = 2 upsilon n / δ_c - 2 κ δ_c u``, so ``u`` relaxes to
    ``u* = upsilon n / (κ δ_c²)`` at the rate ``2 κ δ_c`` (``n`` held over the step; no
    singularity at ``A = 0``). Not bounded here (the caller bounds by the arable share)."""
    n = np.clip(np.asarray(labour_density, dtype=np.float64), 0.0, None)
    d = np.asarray(upkeep, dtype=np.float64)  # a number, or per node (``δ_c(x)``)
    if efficiency < 0 or np.any(d <= 0) or reversion <= 0:
        raise ValueError("need efficiency >= 0, upkeep > 0 and reversion > 0")
    u_star = efficiency * n / (reversion * d**2)
    u0 = np.zeros_like(n) if previous is None else np.asarray(previous, dtype=np.float64) ** 2
    decay = np.exp(-2.0 * reversion * d * dt)
    out: NDArray[np.float64] = np.sqrt(u_star + (u0 - u_star) * decay)
    return out


def plant_shares(
    log_c: NDArray[np.float64], alpha: NDArray[np.float64], iterations: int = 100
) -> NDArray[np.float64]:
    """The planting shares ``w`` ``(K, N)`` that maximise ``Σ_i c_i w_i^{a_i}`` with
    ``w ≥ 0`` and ``Σ_i w_i = 1`` (concave, one solution): ``w_i = (a_i c_i / μ)^{1/(1-a_i)}``
    with ``μ`` found by bisection on ``log μ``. ``log_c = -inf``: not a candidate (``w`` 0);
    a node with no candidate gets ``w`` 0."""
    a = np.asarray(alpha, dtype=np.float64)[:, None]
    if np.any((a <= 0) | (a >= 1)):
        raise ValueError("need 0 < a < 1")
    ok = np.isfinite(log_c)
    lac = np.where(ok, np.log(a) + np.where(ok, log_c, 0.0), 0.0)
    any_ok = ok.any(axis=0)
    lo = np.where(any_ok, np.where(ok, lac, np.inf).min(axis=0) - 200.0, 0.0)
    hi = np.where(any_ok, np.where(ok, lac, -np.inf).max(axis=0) + 200.0, 0.0)

    def total(x: NDArray[np.float64]) -> NDArray[np.float64]:
        e = np.clip((lac - x[None, :]) / (1.0 - a), -700.0, 700.0)
        out: NDArray[np.float64] = np.where(ok, np.exp(e), 0.0).sum(axis=0)
        return out

    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        big = total(mid) > 1.0
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    x = 0.5 * (lo + hi)
    w = np.where(ok, np.exp(np.clip((lac - x[None, :]) / (1.0 - a), -700.0, 700.0)), 0.0)
    tot = w.sum(axis=0)
    w = np.where(tot[None, :] > 0, w / np.where(tot > 0, tot, 1.0)[None, :], 0.0)
    return w


def crop_keys(table: Sequence[Any]) -> tuple[str, ...]:
    """The crop keys of the crop livelihoods (``labour_days`` set, ``crop`` named)."""
    keys: list[str] = []
    for lv in table:
        if lv.labour_days is not None and lv.crop is not None and lv.crop not in keys:
            keys.append(lv.crop)
    return tuple(keys)


def seed_mask(known: Any, keys: Sequence[str], n: int) -> NDArray[np.bool_]:
    """Where the seed applies: the nodes knowing one of ``keys`` (``known`` a
    :class:`~eranshahr.systems.agriculture.KnownCrops`), every node without one."""
    if known is None:
        return np.ones(n, dtype=bool)
    cols = [known.index(k) for k in keys if k in known.keys]
    if not cols:
        return np.zeros(n, dtype=bool)
    out: NDArray[np.bool_] = np.asarray(known.known[:, cols], dtype=bool).any(axis=1)
    return out
