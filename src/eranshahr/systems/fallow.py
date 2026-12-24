"""Fallow, vegetation and burning (P7, ``docs/p7-burn.md``; notation ``docs/p7-notation.md``).
Off by default: :class:`~eranshahr.systems.cropland.IntensityParams` uses these only when
its ``fallow``, ``burn`` or ``width`` is set.

Per node and crop system ``i`` (shares of the land ``Ω`` the intensity is defined on):

- the **system land** ``c_i`` (cropped and fallow) is the planted share the intensity gives
  (``w_i σ((A - g_i)/h_i)``);
- the **cropped** ``P_i`` and **fallow** ``F_i`` land, ``P_i + F_i = c_i``::

      Ṗ = (ċ)₊ - (P/c)(ċ)₋ - P/τ_p + F/τ_f
      Ḟ = P/τ_p - (F/c)(ċ)₋ - F/τ_f

  new land enters cropped, shrinking land leaves ``P`` and ``F`` in proportion, and the
  steady state is ``P/c = τ_p/(τ_p + τ_f)`` (Ruthenberg's ``R``). ``τ_f = 0``: ``P = c``.
  The food comes from ``P`` (:func:`fallow_step`, exact with ``ċ`` constant in the year);
- the **fallow length** ``τ_{f,i} = χ_i / ρ`` with ``χ_i = ln[x_t(1 - x_0)/(x_0(1 - x_t))]``
  (:func:`chi`): a plot is burned again when its vegetation, regrowing logistically from
  ``x_0`` at the rate ``ρ``, reaches ``x_t``. No per-plot vegetation is simulated;
- the **vegetation** ``x = V/V_eq`` on the unused land ``u = 1 - Σ_i P_i``::

      ẋ = ρ x (1 - x/u) - λ x,   λ = [Σ_b (ċ_b)₊ + Σ_b F_b/τ_{f,b}] / u

  over the burned crop systems ``b`` (:func:`vegetation_step`, exact with ``λ`` and ``u``
  constant in the year; ``x ≤ u``). With no people ``λ = 0``;
- the **fertility** ``θ = ε Γ``, ``Γ = λ V`` (``V_eq`` = 1: ``ε`` per unit of the land's
  mature vegetation), enters the intensity only:
  ``Ȧ = (upsilon/δ) ∂N/A + θ - κ δ A`` (:func:`intensity_step`), never the yield.

Two options of ``docs/p7-choice.md`` (both off by default):

- :attr:`BurnParams.burnt_only`: ``θ`` in ``Ȧ`` is weighted by the burned crops' share of
  the node's system land, ``s_b = Σ_b c_b / Σ_i c_i`` (:data:`BURN_SHARE`), so crops that
  are not burned do not take the fertility of the burning;
- :attr:`FallowParams.choice`: the crop choice weighs each crop by its steady-state
  cropped share ``φ_i = τ_p/(τ_p + τ_{f,i})`` (:func:`cropped_share`):
  ``p_i = y_i φ_i σ((A - g_i)/h_i)``, the food per unit of system land (``φ`` = 1 where
  ``τ_f = 0``).

The burned biomass is the unused land's mean ``x/u`` per area (the u-level vegetation),
not the plot's ``x_t``: the plot rule only times the return of fallow to cropping, so the
vegetation is counted once.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "BURN_SHARE",
    "CROPPED",
    "FALLOW",
    "FERTILITY",
    "OMEGA",
    "VEGETATION",
    "BurnParams",
    "FallowParams",
    "RegrowthParams",
    "chi",
    "crop_sigma",
    "cropped_share",
    "fallow_step",
    "intensity_step",
    "regrowth_rate",
    "vegetation_step",
]

BURN_SHARE: Final = "burn_share"
"""State (:attr:`BurnParams.burnt_only`): ``s_b = Σ_b c_b / Σ_i c_i`` per node, ``(N,)``,
the burned crops' share of the node's system land in the year of the burning (0 where no
land is planted); the next year's ``Ȧ`` takes ``s_b θ``."""
CROPPED: Final = "cropped_land"
"""State: ``P_i`` per node and crop livelihood, ``(N, K_crops)``, shares of ``Ω``."""
FALLOW: Final = "fallow_land"
"""State: ``F_i`` per node and crop livelihood, ``(N, K_crops)``, shares of ``Ω``."""
FERTILITY: Final = "burn_fertility"
"""State: ``θ`` per node, ``(N,)`` (1/yr), the fertility of the year's burning (it enters
the next year's ``Ȧ``)."""
OMEGA: Final = "intensity_land"
"""State (diagnostic): ``Ω``'s share of the node, ``(N,)``."""
VEGETATION: Final = "vegetation"
"""State: ``x = V/V_eq`` per node, ``(N,)``, as a share of ``Ω`` (``x ≤ u``)."""


def chi(x_t: float, x_0: float) -> float:
    """``χ = ln[x_t(1 - x_0)/(x_0(1 - x_t))]``: the regrowth time from ``x_0`` to ``x_t``
    in units of ``1/ρ`` (logistic ``ẋ = ρ x (1 - x)``). Needs ``0 < x_0 ≤ x_t < 1``
    (``χ → ∞`` as ``x_0 → 0`` or ``x_t → 1``)."""
    if not 0.0 < x_0 <= x_t < 1.0:
        raise ValueError(f"need 0 < x_0 <= x_t < 1, got x_0={x_0}, x_t={x_t}")
    return float(np.log(x_t * (1.0 - x_0) / (x_0 * (1.0 - x_t))))


@dataclass(frozen=True)
class RegrowthParams:
    """``ρ(env)`` (1/yr): the logistic rate of the vegetation's regrowth,
    ``ρ = rate · water(P) · warmth(T)`` with ``water`` rising linearly from ``dry`` at
    ``precip[0]`` to 1 at ``precip[1]`` (mm/yr) and ``warmth`` from ``cold`` at
    ``temp[0]`` to 1 at ``temp[1]`` (°C). Values ``docs/p7-burn.md`` §3."""

    rate: float = 0.05
    """``ρ`` of humid tropical forest (1/yr)."""
    precip: tuple[float, float] = (1000.0, 2000.0)
    dry: float = 0.5
    temp: tuple[float, float] = (0.0, 20.0)
    cold: float = 0.5

    def __post_init__(self) -> None:
        if self.rate <= 0 or not 0 < self.dry <= 1 or not 0 < self.cold <= 1:
            raise ValueError("need rate > 0 and dry, cold in (0, 1]")


def _ramp(v: NDArray[np.float64], lo: float, hi: float, floor: float) -> NDArray[np.float64]:
    if hi <= lo:
        out0: NDArray[np.float64] = np.where(v >= hi, 1.0, floor)
        return out0
    s = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    out: NDArray[np.float64] = floor + (1.0 - floor) * s
    return out


def regrowth_rate(
    params: RegrowthParams, precipitation: NDArray[np.float64], temperature: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``ρ`` per node (:class:`RegrowthParams`)."""
    prc = np.nan_to_num(np.asarray(precipitation, dtype=np.float64))
    tmp = np.nan_to_num(np.asarray(temperature, dtype=np.float64))
    out: NDArray[np.float64] = (
        params.rate * _ramp(prc, *params.precip, params.dry) * _ramp(tmp, *params.temp, params.cold)
    )
    return out


@dataclass(frozen=True)
class FallowParams:
    """The fallow of the crop systems (module docstring). Off by default."""

    cropping_years: Mapping[str, float] = field(default_factory=dict)
    """``τ_p`` (years) by crop livelihood name; missing: no fallow (``P = c``)."""
    chi: Mapping[str, float] = field(default_factory=dict)
    """``χ_i`` by crop livelihood name (``τ_f = χ_i/ρ``); missing or 0: ``τ_f = 0``."""
    fallow_years: Mapping[str, float] | None = None
    """Comparison: a constant ``τ_f`` (years) by crop name in place of ``χ_i/ρ``."""
    regrowth: RegrowthParams = field(default_factory=RegrowthParams)
    choice: bool = False
    """The crop choice weighs crop ``i`` by ``φ_i = τ_p/(τ_p + τ_{f,i})`` (the steady-state
    cropped share of its system land, :func:`cropped_share`): ``p_i = y_i φ_i σ``
    (``docs/p7-choice.md``). ``False``: ``p_i = y_i σ`` as before."""
    pooled: bool = False
    """``docs/p7-acct.md``: the cropped and fallow land of the crop systems with the same
    fallow rule (``τ_p``, ``χ`` or ``τ_f``, burned or not) is one pool: a field that
    changes crop within the pool keeps its history, so only the pool's net growth is new
    land (cleared and burned). ``False`` (default): each crop system on its own."""
    transfer: bool = False
    """``docs/p7-swidA.md`` (with ``pooled``): the land a shrinking pool releases is taken
    first by the node's growing pools; its cropped part needs no clearing (nor fire), its
    fallow part is cleared (and burned, if the receiving crop burns) as fallow of mean
    vegetation ``x̄_F``; only the rest is new land. ``False`` (default): every pool's net
    growth is new land."""

    def __post_init__(self) -> None:
        for name, v in self.cropping_years.items():
            if v <= 0:
                raise ValueError(f"cropping_years[{name!r}] must be > 0, got {v}")
        for name, v in self.chi.items():
            if v < 0:
                raise ValueError(f"chi[{name!r}] must be >= 0, got {v}")
        for name, v in (self.fallow_years or {}).items():
            if v < 0:
                raise ValueError(f"fallow_years[{name!r}] must be >= 0, got {v}")


@dataclass(frozen=True)
class BurnParams:
    """Burning and the fertility it gives (module docstring). Off by default."""

    conversion: float = 1.0
    """``ε``: the intensity one burn of the whole land's mature vegetation gives (【仮置】)."""
    burned: tuple[str, ...] = ()
    """The crop livelihoods whose new land and returning fallow are burned."""
    regrowth: RegrowthParams = field(default_factory=RegrowthParams)
    """``ρ`` of the vegetation (the same as the fallow's when both are on)."""
    per_area: bool = False
    """``Ȧ`` takes ``θ/c`` with ``c`` the burned crops' system land (``Σ P + F``, share of
    ``Ω``): the fertility per hectare of the system instead of per hectare of the node
    (``docs/p7-theta.md``). ``False``: ``θ`` as in ``docs/p7-burn.md``."""
    burnt_only: bool = False
    """``Ȧ`` takes ``s_b θ`` with ``s_b`` the burned crops' share of the node's system land
    (:data:`BURN_SHARE`): the fertility reaches the burned crops only, not the crops of the
    node that are not burned (``docs/p7-choice.md``). ``False``: all of ``θ``."""
    split_vegetation: bool = False
    """``docs/p7-swidA.md`` §2.2: the burned biomass is ``Γ = V_n C_n + V_r C_r`` (the new
    land at the vegetation outside the fallow ``x_n``, the returning fallow at ``x_t``)
    and the vegetation loses ``Γ`` (``λ = Γ/x``). ``False`` (default): the unused land's
    mean ``x/u`` for both."""

    def __post_init__(self) -> None:
        if self.conversion < 0:
            raise ValueError(f"conversion must be >= 0, got {self.conversion}")


def crop_sigma(a: ArrayLike, g: ArrayLike, width: bool) -> NDArray[np.float64]:
    """``σ((A - g)/h)`` with ``h = |1 - g|`` (``width``; a step at ``g = 1``: 1 if
    ``A ≥ g``) or ``σ(A - g)`` (``h`` = 1, the default). ``a`` and ``g`` broadcast."""
    a = np.asarray(a, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if not width:
        out0: NDArray[np.float64] = np.clip(a - g, 0.0, 1.0)
        return out0
    h = np.abs(1.0 - g)
    step = h <= 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        ramp = np.clip((a - g) / np.where(step, 1.0, h), 0.0, 1.0)
    out: NDArray[np.float64] = np.where(step, (a >= g).astype(np.float64), ramp)
    return out


def cropped_share(tau_p: ArrayLike, tau_f: ArrayLike) -> NDArray[np.float64]:
    """``φ = τ_p/(τ_p + τ_f)``: the steady-state cropped share ``P/c`` of a crop system's
    land (Ruthenberg's ``R``); 1 where ``τ_f ≤ 0`` (no fallow)."""
    tp = np.asarray(tau_p, dtype=np.float64)
    tf = np.asarray(tau_f, dtype=np.float64)
    none = tf <= 0.0
    tps = np.where(none, 1.0, tp)
    out: NDArray[np.float64] = np.where(none, 1.0, tps / (tps + np.where(none, 1.0, tf)))
    return out


def fallow_step(
    cropped: NDArray[np.float64],
    fallow: NDArray[np.float64],
    system: NDArray[np.float64],
    tau_p: ArrayLike,
    tau_f: ArrayLike,
    dt: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """One step of the fallow equations (module docstring), exact with ``ċ`` constant:
    ``c`` moves linearly from ``P + F`` to ``system``. Returns ``P``, ``F`` at the end and
    the land returned from fallow to cropping in the step, ``∫ F/τ_f dt``.

    Growth (``ċ = g ≥ 0``): ``Q = P - R c`` obeys ``Q̇ = g(1 - R) - k Q`` with
    ``R = τ_p/(τ_p + τ_f)``, ``k = 1/τ_p + 1/τ_f``. Shrinking: the ratio ``r = P/c`` obeys
    ``ṙ = -k (r - R)`` (the loss takes ``P`` and ``F`` in proportion). ``τ_f = 0``: ``P = c``."""
    p0 = np.clip(np.asarray(cropped, dtype=np.float64), 0.0, None)
    f0 = np.clip(np.asarray(fallow, dtype=np.float64), 0.0, None)
    c1 = np.clip(np.asarray(system, dtype=np.float64), 0.0, None)
    tp = np.broadcast_to(np.asarray(tau_p, dtype=np.float64), c1.shape)
    tf = np.broadcast_to(np.asarray(tau_f, dtype=np.float64), c1.shape)
    c0 = p0 + f0
    none = tf <= 0.0  # no fallow: P = c
    tps = np.where(none, 1.0, tp)
    tfs = np.where(none, 1.0, tf)
    big_r = tps / (tps + tfs)
    k = 1.0 / tps + 1.0 / tfs
    e = np.exp(-k * dt)
    e1 = (1.0 - e) / k  # ∫₀^dt e^{-ks} ds
    e2 = (1.0 - e * (1.0 + k * dt)) / k**2  # ∫₀^dt s e^{-ks} ds
    grow = c1 >= c0
    g = (c1 - c0) / dt
    # growth
    q0 = p0 - big_r * c0
    q1 = q0 * e + g * (1.0 - big_r) * e1
    p_g = big_r * c1 + q1
    int_q = q0 * e1 + g * (1.0 - big_r) * (dt - e1) / k
    int_f_g = (1.0 - big_r) * (c0 * dt + 0.5 * g * dt**2) - int_q
    # shrinking (s = -g > 0)
    safe = np.where(c0 > 0, c0, 1.0)
    r0 = np.where(c0 > 0, p0 / safe, big_r)
    r1 = big_r + (r0 - big_r) * e
    p_s = r1 * c1
    s = -g
    int_f_s = (1.0 - big_r) * (c0 * dt - 0.5 * s * dt**2) - (r0 - big_r) * (c0 * e1 - s * e2)
    p1 = np.where(grow, p_g, p_s)
    int_f = np.where(grow, int_f_g, int_f_s)
    p1 = np.clip(np.where(none, c1, p1), 0.0, c1)
    f1 = c1 - p1
    back = np.where(none, 0.0, np.clip(int_f, 0.0, None) / tfs)
    return p1, f1, back


def vegetation_step(
    x: NDArray[np.float64],
    unused: NDArray[np.float64],
    rho: ArrayLike,
    lam: ArrayLike,
    dt: float = 1.0,
) -> NDArray[np.float64]:
    """One step of ``ẋ = ρ x (1 - x/u) - λ x``, exact with ``u``, ``ρ``, ``λ`` constant
    (a Bernoulli equation: ``ẋ = r x - (ρ/u) x²``, ``r = ρ - λ``). ``x`` is first capped by
    ``u`` (the land cropped this year has no vegetation); ``u = 0``: ``x = 0``."""
    u = np.clip(np.asarray(unused, dtype=np.float64), 0.0, 1.0)
    x0 = np.clip(np.minimum(np.asarray(x, dtype=np.float64), u), 0.0, None)
    rho_ = np.broadcast_to(np.asarray(rho, dtype=np.float64), u.shape)
    lam_ = np.broadcast_to(np.asarray(lam, dtype=np.float64), u.shape)
    r = rho_ - lam_
    kk = np.where(u > 0, rho_ / np.where(u > 0, u, 1.0), 0.0)
    small = np.abs(r * dt) < 1e-9
    with np.errstate(over="ignore", invalid="ignore"):
        er = np.exp(np.clip(r * dt, -700.0, 700.0))
        # x(t) = x0 e^{rt} / (1 + k x0 (e^{rt} - 1)/r)
        frac = np.where(small, dt, (er - 1.0) / np.where(small, 1.0, r))
        out = x0 * er / (1.0 + kk * x0 * frac)
    out = np.where(u > 0, np.clip(np.nan_to_num(out), 0.0, u), 0.0)
    return np.asarray(out, dtype=np.float64)


def intensity_step(
    previous: NDArray[np.float64] | None,
    labour_density: NDArray[np.float64],
    efficiency: float,
    upkeep: float | NDArray[np.float64],
    reversion: float,
    fertility: NDArray[np.float64],
    dt: float = 1.0,
    iterations: int = 80,
) -> NDArray[np.float64]:
    """One step of ``Ȧ = a/A + θ - b A`` (``a = upsilon n/δ``, ``b = κ δ``, ``θ`` the fertility),
    exact with ``a``, ``θ``, ``b`` constant: ``A`` moves monotonically to
    ``A* = (θ + √(θ² + 4ab))/(2b)`` and ``G(A) = A₊ ln|A - A₊| - A₋ ln(A - A₋)`` (roots
    ``A₊ > 0 ≥ A₋``) falls by ``b (A₊ - A₋) dt``; ``A`` is found by bisection between the
    old value and ``A*``. ``θ = 0`` gives :func:`~eranshahr.systems.cropland.stock_step`'s
    trajectory (not bit for bit: use that function when burning is off)."""
    n = np.clip(np.asarray(labour_density, dtype=np.float64), 0.0, None)
    d = np.asarray(upkeep, dtype=np.float64)
    th = np.clip(np.broadcast_to(np.asarray(fertility, dtype=np.float64), n.shape), 0.0, None)
    if efficiency < 0 or np.any(d <= 0) or reversion <= 0:
        raise ValueError("need efficiency >= 0, upkeep > 0 and reversion > 0")
    a = np.broadcast_to(efficiency * n / d, n.shape)
    b = np.broadcast_to(reversion * d, n.shape)
    disc = np.sqrt(th**2 + 4.0 * a * b)
    a_hi = (th + disc) / (2.0 * b)
    a_lo = (th - disc) / (2.0 * b)  # ≤ 0
    prev = np.zeros_like(n) if previous is None else np.asarray(previous, dtype=np.float64)
    a0 = np.broadcast_to(np.clip(prev, 0.0, None), n.shape)

    def big_g(v: NDArray[np.float64]) -> NDArray[np.float64]:
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = a_hi * np.log(np.abs(v - a_hi))
            t2 = np.where(a_lo < 0, a_lo * np.log(np.where(v - a_lo > 0, v - a_lo, 1.0)), 0.0)
        out: NDArray[np.float64] = t1 - t2
        return out

    target = big_g(a0) - b * (a_hi - a_lo) * dt
    lo = np.minimum(a0, a_hi)
    hi = np.maximum(a0, a_hi)
    up = a0 < a_hi  # A rises toward A*: G falls as A rises
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        gm = big_g(mid)
        # rising: G decreasing in A on (A₋, A₊), so G(mid) > target → mid too small
        # falling: G increasing in A on (A₊, ∞), so G(mid) > target → mid too large
        too_small = np.where(up, gm > target, gm < target)
        lo = np.where(too_small, mid, lo)
        hi = np.where(too_small, hi, mid)
    out = 0.5 * (lo + hi)
    out = np.where(np.abs(a0 - a_hi) <= 1e-15, a_hi, out)
    out = np.where(a_hi <= 0.0, a0 * np.exp(-b * dt), out)  # no labour, no fertility
    return np.asarray(np.clip(out, 0.0, None), dtype=np.float64)
