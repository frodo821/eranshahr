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
    "INTENSITY",
    "CroplandParams",
    "IntensityParams",
    "StockParams",
    "arable_fraction",
    "area_per_person",
    "crop_keys",
    "cropland_step",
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


INTENSITY: Final = "cultivation_intensity"
"""State: the cultivation intensity ``A`` per node, ``(N,)`` (:class:`IntensityParams`;
dimensionless, how continuously the arable land is worked)."""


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

    workers: str = "crops"
    """``∂N``: ``"crops"`` (the crop labour, §2f) or ``"farm"`` (all the farm workers,
    the owner's decision 2026-12-19, §2k), per km² of ``Ω``."""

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

    def __post_init__(self) -> None:
        if self.water not in ("cropland", "arable"):
            raise ValueError(f"water must be 'cropland' or 'arable', got {self.water!r}")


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
