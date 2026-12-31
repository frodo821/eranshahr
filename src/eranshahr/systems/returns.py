"""The returns of ``docs/p7-returns-design.md`` §3-§4 as pure functions (``docs/p7-scale.md``):
the production function with a cap on what a person-year can handle, its marginal products and
labour weights, the labour at a price and the allocation of a labour total, the carrying
capacity as the upper end of the feasible interval, and the gains of the four paths. Nothing
in the model calls these yet (``docs/p7-scale.md`` steps 3-4 wire them in, off by default).

For a livelihood with potential ``Λ`` (the average-year net output at the reference labour
``H°``), ``q = Λ/H°``, ``r = H/H°`` and land elasticity ``0 < a < 1``:

    Y(H) = min{Λ r^(1-a), b H},  r* = (q/b)^(1/a),  H* = H° r*.

``b`` (kg per person-year, ``> 0``; ``inf``: no cap, the model's ``Λ r^(1-a)``) is what one
person-year of labour can produce. Without land, reference labour or labour the output is 0.
The marginal product is ``b`` left of ``H*`` and ``(1-a) q r^(-a)`` right of it (both one-sided
derivatives are kept at the kink); the labour weight ``W = H MP`` uses the right derivative at
the kink (``docs/p7-returns-design.md`` §3.3: ``W = Y`` on the linear side, ``(1-a) Y`` on the
model's side).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

PATHS: Final = ("0", "C", "L", "CL")
"""The four paths of ``docs/p7-returns-design.md`` §4.1: neither, the winter crop, the herd,
both (the crop moved first, then the herd)."""
FEASIBLE_TOL: Final = 1e-12
"""Relative tolerance of ``food >= need n`` in :func:`capacity` (the linear segment's food
equals the need up to rounding)."""


def _arrays(*xs: Any) -> tuple[NDArray[np.float64], ...]:
    out = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in xs))
    return tuple(np.array(x, dtype=np.float64) for x in out)


def kink(potential: Any, reference: Any, alpha: Any, cap: Any) -> NDArray[np.float64]:
    """``H* = H° (q/b)^(1/a)`` (0 with no cap or no land)."""
    lam, ref, a, b = _arrays(potential, reference, alpha, cap)
    ok = (lam > 0) & (ref > 0) & np.isfinite(b) & (b > 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = lam / np.where(ok, ref, 1.0)
        h = ref * np.power(q / np.where(ok, b, 1.0), 1.0 / a)
    out: NDArray[np.float64] = np.where(ok, h, 0.0)
    return out


def capped_output(potential: Any, reference: Any, alpha: Any, labour: Any, cap: Any) -> Any:
    """``Y = min{Λ (H/H°)^(1-a), b H}`` elementwise; 0 without land, reference labour or labour."""
    lam, ref, a, h, b = _arrays(potential, reference, alpha, labour, cap)
    ok = (lam > 0) & (ref > 0) & (h > 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        y = lam * np.power(np.where(ok, h / np.where(ok, ref, 1.0), 1.0), 1.0 - a)
        y = np.where(np.isfinite(b), np.minimum(y, b * h), y)
    return np.where(ok, y, 0.0)


def capped_marginal(
    potential: Any, reference: Any, alpha: Any, labour: Any, cap: Any
) -> tuple[Any, Any]:
    """The left and right marginal products ``dY/dH`` at ``H > 0`` (0 without land): ``b``
    below the kink ``H*``, ``(1-a) q r^(-a)`` above it, at it ``b`` (left) and ``(1-a) b``
    (right)."""
    lam, ref, a, h, b = _arrays(potential, reference, alpha, labour, cap)
    ok = (lam > 0) & (ref > 0) & (h > 0)
    hs = kink(lam, ref, a, b)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = lam / np.where(ok, ref, 1.0)
        model = (1.0 - a) * q * np.power(np.where(ok, h / np.where(ok, ref, 1.0), 1.0), -a)
    capped = np.isfinite(b)
    left = np.where(capped & (h <= hs), b, model)
    right = np.where(capped & (h < hs), b, model)
    return np.where(ok, left, 0.0), np.where(ok, right, 0.0)


def labour_weight(potential: Any, reference: Any, alpha: Any, labour: Any, cap: Any) -> Any:
    """``W = H MP`` with the right derivative at the kink: ``Y`` on the linear side, ``(1-a) Y``
    on the model's side; 0 without labour (``docs/p7-returns-design.md`` §3.3)."""
    _, right = capped_marginal(potential, reference, alpha, labour, cap)
    h = np.asarray(labour, dtype=np.float64)
    return np.where(h > 0, h * right, 0.0)


def labour_at_price(
    wage: float, potential: Any, reference: Any, alpha: Any, cap: Any
) -> tuple[Any, Any]:
    """The labour maximising ``Y(H) - w H`` at the price ``w > 0`` as an interval ``(low,
    high)`` (``docs/p7-returns-design.md`` §3.4): ``0`` above ``b``, ``[0, H*]`` at ``b``,
    ``H*`` on ``[(1-a) b, b)``, ``H° ((1-a) q / w)^(1/a)`` below ``(1-a) b``; 0 without land."""
    if not wage > 0:
        raise ValueError(f"the price must be positive, got {wage}")
    lam, ref, a, b = _arrays(potential, reference, alpha, cap)
    ok = (lam > 0) & (ref > 0)
    hs = kink(lam, ref, a, b)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = lam / np.where(ok, ref, 1.0)
        inner = ref * np.power((1.0 - a) * q / wage, 1.0 / a)
    capped = np.isfinite(b)
    lo = np.where(capped & (wage >= (1.0 - a) * b), np.where(wage < b, hs, 0.0), inner)
    hi = np.where(capped & (wage >= (1.0 - a) * b), np.where(wage <= b, hs, 0.0), inner)
    return np.where(ok, lo, 0.0), np.where(ok, hi, 0.0)


def allocate_at_price(
    potential: Any,
    reference: Any,
    alpha: Any,
    cap: Any,
    total: float,
    *,
    available: Any = None,
    fixed: Any = None,
    iterations: int = 200,
) -> tuple[NDArray[np.float64], float]:
    """Share ``total`` labour among the rows (``(K,)``) at a common price ``w`` (the output's
    maximum for these concave functions): ``Σ H_k(w) = total``. Rows not ``available`` get 0;
    rows with a finite ``fixed`` value keep it (the rest of the total is shared). Where the
    total falls in the jump at ``w = b`` the rows at their kink share what is left in
    proportion to their ``H*``. Returns the labour and ``w`` (0 with nothing to share)."""
    lam, ref, a, b = _arrays(potential, reference, alpha, cap)
    k = lam.shape[0]
    av = np.ones(k, dtype=bool) if available is None else np.asarray(available, dtype=bool)
    fx = np.full(k, np.nan) if fixed is None else np.asarray(fixed, dtype=np.float64)
    is_fixed = np.isfinite(fx)
    free = av & ~is_fixed & (lam > 0) & (ref > 0)
    out = np.where(is_fixed, fx, 0.0)
    rest = float(total) - float(out.sum())
    if rest < -1e-12 * max(abs(float(total)), 1.0):
        raise ValueError(f"the fixed rows ({out.sum()}) exceed the total ({total})")
    if rest <= 0 or not free.any():
        return out, 0.0
    lam_f, ref_f, a_f, b_f = lam[free], ref[free], a[free], b[free]

    def demand(w: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        lo, hi = labour_at_price(w, lam_f, ref_f, a_f, b_f)
        return np.asarray(lo), np.asarray(hi)

    for w in sorted({float(x) for x in b_f[np.isfinite(b_f)]}):
        lo, hi = demand(w)
        if lo.sum() <= rest <= hi.sum():  # in the jump at w = b: the kinked rows share
            jump = hi > lo
            left = rest - float(lo[~jump].sum())
            share = np.where(jump, hi, 0.0)
            h = np.where(jump, left * share / share.sum(), lo)
            out[free] = h
            return out, w
    q = lam_f / ref_f
    top = float(np.max(np.where(np.isfinite(b_f), b_f, (1.0 - a_f) * q)))
    lw_lo = np.log(top) - 200.0  # demand above the total
    lw_hi = np.log(top) + 50.0  # demand below it (each row's labour shrinks with w)
    for _ in range(iterations):
        mid = 0.5 * (lw_lo + lw_hi)
        lo, _ = demand(float(np.exp(mid)))
        if lo.sum() > rest:
            lw_lo = mid
        else:
            lw_hi = mid
    w = float(np.exp(0.5 * (lw_lo + lw_hi)))
    lo, _ = demand(w)
    tot = float(lo.sum())
    out[free] = lo * (rest / tot) if tot > 0 else lo
    return out, w


def food_supply(
    output: float, persons: float, farm: float, need: float, rent: float = 0.0, food_in: float = 0.0
) -> float:
    """``F(n) = (1 - τ) Y + min{τ Y, d (n - N_f)} + I`` (``docs/p7-returns-design.md`` §3.4)."""
    return (1.0 - rent) * output + min(rent * output, need * (persons - farm)) + food_in


def capacity(
    food: Callable[[float], float],
    need: float,
    n_max: float,
    *,
    grid: int = 256,
    bisections: int = 100,
) -> tuple[float, bool]:
    """``K = sup{n in [0, n_max]: food(n) >= need n}`` (``docs/p7-returns-design.md`` §3.4):
    the largest feasible point of a grid of ``(0, n_max]`` (monotonicity is not assumed), then
    the bisection to the next infeasible grid point; 0 if no positive point is feasible.
    Returns ``K`` and whether ``n_max`` itself is feasible (``K`` may lie beyond it)."""
    if not need > 0 or not n_max > 0:
        raise ValueError("need and n_max must be positive")

    def ok(n: float) -> bool:
        return food(n) >= need * n * (1.0 - FEASIBLE_TOL)

    pts = np.linspace(0.0, n_max, grid + 1)[1:]
    good = [ok(float(x)) for x in pts]
    if not any(good):
        lo, hi = 0.0, float(pts[0])
    else:
        i = max(j for j, g in enumerate(good) if g)
        if i == len(pts) - 1:
            return float(n_max), True
        lo, hi = float(pts[i]), float(pts[i + 1])
    for _ in range(bisections):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    if lo == 0.0 and not ok(hi):
        return 0.0, False
    return lo, False


def path_gains(q: Mapping[str, float]) -> dict[str, float]:
    """The gains of the four paths (``docs/p7-returns-design.md`` §4.2) from their ``Q``:
    ``Δ_C^0 = Q_C - Q_0``, ``Δ_C^L = Q_CL - Q_L``, ``Δ_L^0 = Q_L - Q_0``, ``Δ_L^C = Q_CL - Q_C``
    and ``J`` both ways (``Δ_C^L - Δ_C^0`` and ``Δ_L^C - Δ_L^0``)."""
    d_c0 = q["C"] - q["0"]
    d_cl = q["CL"] - q["L"]
    d_l0 = q["L"] - q["0"]
    d_lc = q["CL"] - q["C"]
    return {"C|0": d_c0, "C|L": d_cl, "L|0": d_l0, "L|C": d_lc,
            "J_crop": d_cl - d_c0, "J_herd": d_lc - d_l0}  # fmt: skip


def gain_per_day(
    dq: float, moved_days: list[float], beta: float = 1.0
) -> tuple[float | None, float | None]:
    """``G_initial = ΔQ / ΔD_0`` and ``G_day = ΔQ / Σ_t β^t ΔD_t`` (``docs/p7-returns-design.md``
    §4.2; ``None`` where the denominator is 0)."""
    d = np.asarray(moved_days, dtype=np.float64)
    first = float(d[0]) if len(d) else 0.0
    total = float((d * beta ** np.arange(len(d))).sum())
    return (dq / first if first != 0 else None, dq / total if total != 0 else None)
