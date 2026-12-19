"""Lagrangian drift of rafts and canoes through the era currents (P7 seafaring,
``docs/p7-seafaring.md`` §6.1-6.2 and §10). Off by default: nothing reads it unless asked.

**The equation** (one particle, position ``x`` on the sphere, time ``t`` since launch)::

    dx = [ Q(x, t) + alpha W(x, t) + χ(t) v_p ĥ(x) ] dt + sqrt(2 K) dB

- ``Q``: the surface current (m/s, east/north), any :data:`VectorField`; the era fields
  are :class:`GridField` (cell-centre values on a lon/lat grid, bilinear between the
  centres of the cells that hold a value, zero where none of the four does);
- ``W``: the 10 m wind (m/s) and ``alpha`` the windage (leeway) coefficient;
- ``v_p``: the paddling speed through the water, along ``ĥ``, the initial great-circle
  bearing from the particle to its target (re-aimed every step: no crabbing against the
  current); ``χ(t)`` is the paddling share of the step: the boat paddles during the first
  ``D`` of every ``paddle_period_s`` (``D`` = ``paddle_share``) and rests the rest, so the
  mean of ``χ`` over a period is exactly ``D``;
- ``K``: a horizontal diffusivity (m²/s) for what the monthly means lack (eddies, daily
  winds); ``dB`` independent standard Wiener increments east and north.

**Random flight** (``lagrangian_time_s`` = ``T_L`` > 0; ``docs/p7-seafaring.md`` §12): the
noise term is replaced by a velocity with memory, ``dx = [Q + alpha W + χ v_p ĥ + u'] dt``,
each component of ``u'`` an Ornstein-Uhlenbeck process ``du' = -u'/T_L dt + sqrt(2 σ² /
T_L) dB`` with ``σ² = K / T_L`` (homogeneous: no well-mixed drift correction, as known
from Thomson 1987, not read), started from its stationary law ``N(0, σ²)``. The
single-particle dispersion is then Taylor's (1921) ``2 σ² T_L [t - T_L (1 -
exp(-t/T_L))]`` per axis: ballistic ``σ² t²`` for ``t << T_L`` and diffusive ``2 K t``
for ``t >> T_L`` (tested). ``u'`` and its integral over a step are drawn exactly for
any step (Gillespie 1996, Eq. 3.5: :class:`OUStep`), so the limits hold at any ``dt``.
``u'`` keeps its east/north components across a step (the rotation of the local frame
over a few km is neglected). ``T_L`` = 0 is the random walk above, unchanged.

**Integration** (Euler-Maruyama, step ``dt_s``): the displacement ``d = u dt + sqrt(2 K
dt) ξ`` (metres east/north, ``u`` evaluated at the start of the step) is applied as a
great-circle step of length ``|d|`` along the bearing of ``d`` (sphere of radius
``radius_m``). A uniform flow along the equator is therefore integrated exactly, and a
diffusion-only cloud spreads with variance ``2 K t`` per axis (tested).

**Landfall**: a particle whose step midpoint or end lies on land (``water(lon, lat)``
false) lands there, at ``t + dt/2`` or ``t + dt`` respectively, and stops; its landing
point is that point. Particles still at sea at ``t_store_s`` are lost (no landfall).
Who landed where is the caller's business (:mod:`eranshahr.sealevel.voyages` maps the
point to the nearest land node).

**Randomness**: each task (a group of ``n`` particles with one start, target and field)
takes its own generator and draws all its noise at once, ``(n_steps, n, 2)`` (random
flight: first the initial velocities ``(n, 2)``, then ``(n_steps, n, 4)``): a task's
result depends only on its generator, not on how tasks are batched (tested).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.ocean.voyage import CellState, FaceFlow
from eranshahr.space.sphere import R_Q

__all__ = [
    "DriftParams",
    "DriftResult",
    "FaceFlowField",
    "GridField",
    "MaskGrid",
    "OUStep",
    "ParticleField",
    "TiledFaceField",
    "VectorField",
    "WaterMask",
    "bearing",
    "destination",
    "drift",
    "great_circle_m",
    "paddle_share_of_step",
    "zero_field",
]

type FloatArray = NDArray[np.float64]
type VectorField = Callable[[FloatArray, FloatArray, float], tuple[FloatArray, FloatArray]]
"""``(lon, lat, t_s) -> (u_east, v_north)`` in m/s (zero where there is no value)."""
type ParticleField = Callable[
    [FloatArray, FloatArray, float, NDArray[np.int64]], tuple[FloatArray, FloatArray]
]
"""A velocity read with the particles' indices (``drift(..., turbulence=...)``)."""
type WaterMask = Callable[[FloatArray, FloatArray], NDArray[np.bool_]]
"""``(lon, lat) -> water`` (``False``: land, where a particle lands)."""

DAY: Final = 86_400.0


def zero_field(lon: FloatArray, lat: FloatArray, t_s: float) -> tuple[FloatArray, FloatArray]:
    """No flow."""
    z = np.zeros(np.shape(lon))
    return z, z.copy()


@dataclass(frozen=True)
class DriftParams:
    """The values of the drift equation (module docstring); their bands and sources are
    pre-registered in ``docs/p7-seafaring.md`` §10."""

    dt_s: float = 3600.0
    """Time step (s)."""
    t_store_s: float = 7.0 * DAY
    """Longest drift followed (s): the upper end of the survival band (2-7 days)."""
    windage: float = 0.0
    """``alpha`` (the leeway share of the 10 m wind)."""
    diffusivity: float = 0.0
    """``K`` (m²/s)."""
    lagrangian_time_s: float = 0.0
    """``T_L`` (s): 0 the random walk with ``K``; > 0 the random flight with ``σ² = K /
    T_L`` (module docstring)."""
    paddle_speed: float = 0.0
    """``v_p`` (m/s through the water)."""
    paddle_share: float = 0.8
    """``D``: the share of each period spent paddling."""
    paddle_period_s: float = DAY
    """The paddling cycle: paddle the first ``D`` of it, rest the rest."""
    radius_m: float = R_Q
    midpoint: bool = False
    """Explicit midpoint steps of the velocity (current, turbulence, wind, paddling):
    the velocity at the start moves to the step's midpoint (time ``t + dt/2``), the
    velocity there makes the step (``docs/p7-seafaring.md`` §15.2: Euler steps gather
    particles at the edges of eddies). The paddling share is the step's; the random
    parts (``K``) are added as before. False: Euler (unchanged)."""

    def __post_init__(self) -> None:
        if not (self.dt_s > 0 and self.t_store_s > 0):
            raise ValueError("dt_s and t_store_s must be positive")
        if (
            self.diffusivity < 0
            or self.paddle_speed < 0
            or self.windage < 0
            or self.lagrangian_time_s < 0
        ):
            raise ValueError(
                "diffusivity, paddle_speed, windage and lagrangian_time_s must be non-negative"
            )
        if not 0.0 <= self.paddle_share <= 1.0:
            raise ValueError("paddle_share must be in [0, 1]")

    @property
    def n_steps(self) -> int:
        return math.ceil(self.t_store_s / self.dt_s - 1e-9)


@dataclass(frozen=True, eq=False)
class DriftResult:
    """Per particle: ``landed``, the landing time ``t_land`` (s; ``inf`` if lost) and the
    landing point ``lon``/``lat`` (the last position at sea if lost)."""

    landed: NDArray[np.bool_]
    t_land: FloatArray
    lon: FloatArray
    lat: FloatArray


# ---------------------------------------------------------------------- the sphere


def great_circle_m(
    lon0: ArrayLike, lat0: ArrayLike, lon1: ArrayLike, lat1: ArrayLike, radius: float = R_Q
) -> FloatArray:
    """Great-circle distance (m, haversine)."""
    p0, p1 = np.radians(lat0), np.radians(lat1)
    dl = np.radians(np.asarray(lon1, dtype=np.float64) - np.asarray(lon0, dtype=np.float64))
    h = np.sin((p1 - p0) / 2) ** 2 + np.cos(p0) * np.cos(p1) * np.sin(dl / 2) ** 2
    out: FloatArray = 2.0 * radius * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
    return out


def bearing(
    lon0: ArrayLike, lat0: ArrayLike, lon1: ArrayLike, lat1: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """The unit vector (east, north) of the initial great-circle bearing from point 0 to
    point 1 (``(0, 0)`` where they coincide)."""
    p0, p1 = np.radians(lat0), np.radians(lat1)
    dl = np.radians(np.asarray(lon1, dtype=np.float64) - np.asarray(lon0, dtype=np.float64))
    e = np.sin(dl) * np.cos(p1)
    n = np.cos(p0) * np.sin(p1) - np.sin(p0) * np.cos(p1) * np.cos(dl)
    norm = np.hypot(e, n)
    ok = norm > 1e-15
    safe = np.where(ok, norm, 1.0)
    return np.where(ok, e / safe, 0.0), np.where(ok, n / safe, 0.0)


def destination(
    lon: ArrayLike, lat: ArrayLike, de: ArrayLike, dn: ArrayLike, radius: float = R_Q
) -> tuple[FloatArray, FloatArray]:
    """The point reached by a great-circle step of ``(de, dn)`` metres (east, north at the
    start): length ``hypot(de, dn)`` along that bearing. Longitudes in [-180, 180)."""
    p1 = np.radians(np.asarray(lat, dtype=np.float64))
    l1 = np.radians(np.asarray(lon, dtype=np.float64))
    de = np.asarray(de, dtype=np.float64)
    dn = np.asarray(dn, dtype=np.float64)
    delta = np.hypot(de, dn) / radius
    theta = np.arctan2(de, dn)
    sp1, cp1, sd, cd = np.sin(p1), np.cos(p1), np.sin(delta), np.cos(delta)
    sp2 = np.clip(sp1 * cd + cp1 * sd * np.cos(theta), -1.0, 1.0)
    p2 = np.arcsin(sp2)
    l2 = l1 + np.arctan2(np.sin(theta) * sd * cp1, cd - sp1 * sp2)
    lon2 = (np.degrees(l2) + 180.0) % 360.0 - 180.0
    return lon2, np.degrees(p2)


def paddle_share_of_step(t0: float, dt: float, share: float, period: float) -> float:
    """The share of ``[t0, t0 + dt)`` that falls in the paddling part ``[0, share *
    period)`` of each period."""
    if share >= 1.0:
        return 1.0
    if share <= 0.0:
        return 0.0
    on = share * period

    def cum(t: float) -> float:  # paddling time in [0, t)
        k, r = divmod(t, period)
        return k * on + min(r, on)

    return (cum(t0 + dt) - cum(t0)) / dt


# ---------------------------------------------------------------------- random flight


@dataclass(frozen=True)
class OUStep:
    """The exact update over ``dt`` of an Ornstein-Uhlenbeck velocity ``u`` (relaxation
    time ``T``, stationary variance ``σ²``) and its integral ``y`` (the displacement),
    Gillespie (1996) Eq. 3.5 with ``c = 2 σ² / T``::

        u1 = μ u0 + s_u n1
        y  = T (1 - μ) u0 + (κ / s_u) n1 + sqrt(s_y² - κ² / s_u²) n2

    ``μ = exp(-dt/T)``, ``s_u² = σ² (1 - μ²)``, ``s_y² = σ² T² (2 dt/T - 3 + 4 μ - μ²)``,
    ``κ = σ² T (1 - μ)²`` (the covariance of ``u1`` and ``y``); ``n1``, ``n2`` independent
    unit normals."""

    mu: float
    drift: float
    """``T (1 - μ)``."""
    s_u: float
    k_n1: float
    """``κ / s_u``."""
    k_n2: float
    """``sqrt(s_y² - κ² / s_u²)``."""

    @classmethod
    def make(cls, dt: float, t_l: float, sigma2: float) -> OUStep:
        if not (dt > 0 and t_l > 0 and sigma2 >= 0):
            raise ValueError("dt and T_L must be positive and σ² non-negative")
        s = dt / t_l
        em1 = math.expm1(-s)  # μ - 1
        mu = 1.0 + em1
        one_minus_mu = -em1
        var_u = sigma2 * one_minus_mu * (1.0 + mu)
        # 2 s - 3 + 4 μ - μ² = 2 s + 4 (μ - 1) - (μ² - 1), without cancellation
        f = 2.0 * s + 4.0 * em1 - math.expm1(-2.0 * s)
        var_y = sigma2 * t_l * t_l * f
        cov = sigma2 * t_l * one_minus_mu * one_minus_mu
        s_u = math.sqrt(var_u)
        k1 = cov / s_u if s_u > 0 else 0.0
        k2 = math.sqrt(max(var_y - k1 * k1, 0.0))
        return cls(mu, t_l * one_minus_mu, s_u, k1, k2)

    def advance(
        self, u0: FloatArray, n1: ArrayLike, n2: ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        """``(u1, y)`` from ``u0`` and the unit normals ``n1``, ``n2``."""
        n1 = np.asarray(n1, dtype=np.float64)
        n2 = np.asarray(n2, dtype=np.float64)
        u1 = self.mu * u0 + self.s_u * n1
        y = self.drift * u0 + self.k_n1 * n1 + self.k_n2 * n2
        return u1, y


# ---------------------------------------------------------------------- gridded fields


@dataclass(frozen=True, eq=False)
class GridField:
    """A vector field given at the centres of a regular lon/lat grid: ``u``, ``v``
    ``(ny, nx)`` (or ``(n_times, ny, nx)`` with ``times_s``, used piecewise constant:
    the last time not after ``t``), cell size ``d`` degrees from (``west``, ``south``),
    rows northward, NaN where there is no value; ``periodic`` in longitude. Bilinear
    between the four nearest centres, over those that hold a value (weights renormalised);
    zero where none does."""

    u: FloatArray
    v: FloatArray
    west: float
    south: float
    d: float
    periodic: bool = True
    times_s: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.u.shape != self.v.shape:
            raise ValueError("u and v must have the same shape")

    def _layer(self, t_s: float) -> tuple[FloatArray, FloatArray]:
        if self.u.ndim == 2:
            return self.u, self.v
        k = max(0, int(np.searchsorted(np.asarray(self.times_s), t_s, side="right")) - 1)
        return self.u[k], self.v[k]

    def __call__(
        self, lon: FloatArray, lat: FloatArray, t_s: float
    ) -> tuple[FloatArray, FloatArray]:
        u, v = self._layer(t_s)
        ny, nx = u.shape
        fx = (np.asarray(lon, dtype=np.float64) - self.west) / self.d - 0.5
        fy = (np.asarray(lat, dtype=np.float64) - self.south) / self.d - 0.5
        c0 = np.floor(fx).astype(np.int64)
        r0 = np.floor(fy).astype(np.int64)
        sx = fx - c0
        sy = fy - r0
        out_u = np.zeros(np.shape(fx))
        out_v = np.zeros(np.shape(fx))
        wsum = np.zeros(np.shape(fx))
        for dr, dc, w in (
            (0, 0, (1 - sx) * (1 - sy)),
            (0, 1, sx * (1 - sy)),
            (1, 0, (1 - sx) * sy),
            (1, 1, sx * sy),
        ):
            r = r0 + dr
            c = c0 + dc
            c = c % nx if self.periodic else c
            inside = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
            rr, cc = np.where(inside, r, 0), np.where(inside, c, 0)
            uu, vv = u[rr, cc], v[rr, cc]
            ok = inside & np.isfinite(uu) & np.isfinite(vv)
            ww = np.where(ok, w, 0.0)
            out_u += ww * np.where(ok, uu, 0.0)
            out_v += ww * np.where(ok, vv, 0.0)
            wsum += ww
        has = wsum > 0
        safe = np.where(has, wsum, 1.0)
        return np.where(has, out_u / safe, 0.0), np.where(has, out_v / safe, 0.0)


@dataclass(frozen=True, eq=False)
class MaskGrid:
    """A water mask on a regular lon/lat grid (cells of ``d`` degrees from (``west``,
    ``south``), rows northward; ``periodic`` in longitude): a point is water when its
    cell is; outside the grid is land."""

    water: NDArray[np.bool_]
    west: float
    south: float
    d: float
    periodic: bool = True

    def __call__(self, lon: FloatArray, lat: FloatArray) -> NDArray[np.bool_]:
        ny, nx = self.water.shape
        c = np.floor((np.asarray(lon, dtype=np.float64) - self.west) / self.d).astype(np.int64)
        r = np.floor((np.asarray(lat, dtype=np.float64) - self.south) / self.d).astype(np.int64)
        if self.periodic:
            c %= nx
        inside = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        out: NDArray[np.bool_] = inside & self.water[np.where(inside, r, 0), np.where(inside, c, 0)]
        return out


@dataclass(frozen=True, eq=False)
class FaceFlowField:
    """The current as the voyages see it: the Raviart-Thomas flow of a fine face flow
    (:class:`~eranshahr.ocean.voyage.FaceFlow`, e.g. a window of the corrected global
    field from :func:`~eranshahr.ocean.globalfield.window_flow`), read with
    :meth:`FaceFlow.velocity` itself. It keeps the face fluxes, so the flow normal to a
    coast face of the corrected field is exactly zero (``docs/p7-seafaring.md`` §14).
    Zero outside the window, on its land cells and on water without a value (where
    :class:`GridField` is zero too). Longitudes are taken as given (the window must not
    cross the antimeridian)."""

    flow: FaceFlow

    def __call__(
        self, lon: FloatArray, lat: FloatArray, t_s: float
    ) -> tuple[FloatArray, FloatArray]:
        u, v, state = self.flow.velocity(lon, lat)
        wet = state == CellState.WATER
        return np.where(wet, u, 0.0), np.where(wet, v, 0.0)


class TiledFaceField:
    """The face flow of :class:`FaceFlowField` over many windows (tiles), built when a
    point first falls in them (``docs/p7-seafaring.md`` §16). Tile ``(ty, tx)`` covers
    ``[west + tx d, west + (tx + 1) d) x [south + ty d, ...)``; ``build(ty, tx)`` returns
    its :class:`~eranshahr.ocean.voyage.FaceFlow` (``None``: no water, zero flow). Neighbouring
    windows of one global solution share their edge faces (each window is built with a
    halo), so the normal flow is continuous across tile edges. Points outside the built
    flow's extent (e.g. a strip a window cannot cover at the grid's west/east edge) use
    ``fallback`` (zero if ``None``). At most ``max_tiles`` tiles are kept (least recently
    used dropped; ``builds`` counts every build)."""

    def __init__(
        self,
        build: Callable[[int, int], FaceFlow | None],
        tile_deg: float,
        *,
        west: float = -180.0,
        south: float = -90.0,
        fallback: VectorField | None = None,
        max_tiles: int = 128,
    ) -> None:
        if not (tile_deg > 0 and max_tiles > 0):
            raise ValueError("tiles need a positive size and cache")
        self.build, self.d, self.west, self.south = build, tile_deg, west, south
        self.fallback, self.max_tiles = fallback, max_tiles
        self.cache: OrderedDict[tuple[int, int], FaceFlow | None] = OrderedDict()
        self.builds = 0

    def tile(self, ty: int, tx: int) -> FaceFlow | None:
        key = (ty, tx)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        flow = self.build(ty, tx)
        self.builds += 1
        self.cache[key] = flow
        if len(self.cache) > self.max_tiles:
            self.cache.popitem(last=False)
        return flow

    def __call__(
        self, lon: FloatArray, lat: FloatArray, t_s: float
    ) -> tuple[FloatArray, FloatArray]:
        x = np.asarray(lon, dtype=np.float64)
        y = np.asarray(lat, dtype=np.float64)
        u = np.zeros(x.shape)
        v = np.zeros(x.shape)
        tx = np.floor((x - self.west) / self.d).astype(np.int64)
        ty = np.floor((y - self.south) / self.d).astype(np.int64)
        out = np.zeros(x.shape, dtype=bool)
        xf, yf, tyf, txf = x.ravel(), y.ravel(), ty.ravel(), tx.ravel()
        uf, vf, of = u.ravel(), v.ravel(), out.ravel()
        code = tyf * (1 << 32) + txf
        order = np.argsort(code, kind="stable")
        sc = code[order]
        cuts = np.flatnonzero(np.diff(sc)) + 1
        starts = np.concatenate([[0], cuts])
        ends = np.concatenate([cuts, [sc.size]])
        for a0, a1 in zip(starts.tolist(), ends.tolist(), strict=True):
            sel = order[a0:a1]
            flow = self.tile(int(tyf[sel[0]]), int(txf[sel[0]]))
            if flow is None:  # no water in the tile: zero
                continue
            # FaceFlow.velocity's formula, with its own locate (outside: the fallback)
            r, c, fs, ft = flow.locate(xf[sel], yf[sel])
            inside = r >= 0
            rr, cc = np.where(inside, r, 0), np.where(inside, c, 0)
            wet = inside & (flow.state[rr, cc] == CellState.WATER)
            fu = flow.ux[rr, cc] * (1 - fs) + flow.ux[rr, cc + 1] * fs
            fv = flow.vy[rr, cc] * (1 - ft) + flow.vy[rr + 1, cc] * ft
            uf[sel] = np.where(wet, fu, 0.0)
            vf[sel] = np.where(wet, fv, 0.0)
            of[sel] = ~inside
        u, v, out = uf.reshape(x.shape), vf.reshape(x.shape), of.reshape(x.shape)
        if self.fallback is not None and out.any():
            fu, fv = self.fallback(x[out], y[out], t_s)
            u[out], v[out] = fu, fv
        return u, v


# ---------------------------------------------------------------------- the integrator


def drift(
    lon0: ArrayLike,
    lat0: ArrayLike,
    target: tuple[ArrayLike, ArrayLike] | None,
    current: VectorField,
    water: WaterMask,
    params: DriftParams,
    rngs: Sequence[np.random.Generator] | None = None,
    *,
    group: ArrayLike | None = None,
    wind: VectorField | None = None,
    turbulence: ParticleField | None = None,
) -> DriftResult:
    """Drift the particles starting at (``lon0``, ``lat0``) (module docstring).

    ``target``: per particle the (lon, lat) it paddles towards (needed when
    ``paddle_speed`` > 0). ``rngs`` and ``group``: the particles form tasks ``group[k]``
    (0 .. len(rngs) - 1, each task's particles in order); task ``g`` draws all its noise
    from ``rngs[g]`` (needed when ``diffusivity`` > 0). ``wind``: needed when
    ``windage`` > 0. ``turbulence(lon, lat, t, k)``: a velocity added to the current,
    read with the particles' indices ``k`` (e.g. each particle its own realization of a
    noise; ``docs/p7-seafaring.md`` §17). None: nothing added (unchanged)."""
    p = params
    lon = np.array(lon0, dtype=np.float64).reshape(-1)
    lat = np.array(lat0, dtype=np.float64).reshape(-1)
    n = len(lon)
    if lat.shape != lon.shape:
        raise ValueError("lon0 and lat0 must have the same length")
    paddling = p.paddle_speed > 0 and p.paddle_share > 0
    if paddling:
        if target is None:
            raise ValueError("paddling needs a target per particle")
        tlon = np.broadcast_to(np.asarray(target[0], dtype=np.float64), (n,))
        tlat = np.broadcast_to(np.asarray(target[1], dtype=np.float64), (n,))
    if p.windage > 0 and wind is None:
        raise ValueError("windage needs a wind field")
    steps = p.n_steps
    flight = p.lagrangian_time_s > 0
    noise: NDArray[np.float32] | None = None
    u_turb: FloatArray | None = None
    ou_full: OUStep | None = None
    if p.diffusivity > 0:
        if rngs is None:
            raise ValueError("diffusion needs the tasks' generators")
        grp = np.zeros(n, np.int64) if group is None else np.asarray(group, dtype=np.int64)
        if len(grp) != n:
            raise ValueError("group must give one task per particle")
        order = np.argsort(grp, kind="stable")
        counts = np.bincount(grp, minlength=len(rngs))
        noise = np.empty((steps, n, 4 if flight else 2), dtype=np.float32)
        init = np.empty((n, 2), dtype=np.float32) if flight else None
        start = 0
        for g, cnt in enumerate(counts.tolist()):
            if cnt:
                idx = order[start : start + cnt]
                if init is not None:
                    init[idx, :] = rngs[g].standard_normal((cnt, 2), dtype=np.float32)
                noise[:, idx, :] = rngs[g].standard_normal(
                    (steps, cnt, noise.shape[2]), dtype=np.float32
                )
                start += cnt
        if init is not None:
            sigma2 = p.diffusivity / p.lagrangian_time_s
            u_turb = math.sqrt(sigma2) * init.astype(np.float64)
            ou_full = OUStep.make(p.dt_s, p.lagrangian_time_s, sigma2)
    landed = np.zeros(n, dtype=bool)
    t_land = np.full(n, np.inf)
    active = np.flatnonzero(water(lon, lat))
    # a particle starting on land lands at once
    on_land = np.setdiff1d(np.arange(n), active)
    landed[on_land] = True
    t_land[on_land] = 0.0
    sig = math.sqrt(2.0 * p.diffusivity * p.dt_s)
    for k in range(steps):
        if not len(active):
            break
        t = k * p.dt_s
        dt = min(p.dt_s, p.t_store_s - t)
        x, y = lon[active], lat[active]
        chi = paddle_share_of_step(t, dt, p.paddle_share, p.paddle_period_s) if paddling else 0.0

        def velocity(
            xx: FloatArray, yy: FloatArray, tt: float, act: NDArray[np.int64] = active,
            c: float = chi,
        ) -> tuple[FloatArray, FloatArray]:  # fmt: skip
            u, v = current(xx, yy, tt)
            if turbulence is not None:
                tu, tv = turbulence(xx, yy, tt, act)
                u = u + tu
                v = v + tv
            if p.windage > 0 and wind is not None:
                wu, wv = wind(xx, yy, tt)
                u = u + p.windage * wu
                v = v + p.windage * wv
            if c > 0:
                he, hn = bearing(xx, yy, tlon[act], tlat[act])
                u = u + c * p.paddle_speed * he
                v = v + c * p.paddle_speed * hn
            return u, v

        u, v = velocity(x, y, t)
        if p.midpoint:
            hx, hy = destination(x, y, 0.5 * u * dt, 0.5 * v * dt, p.radius_m)
            u, v = velocity(hx, hy, t + 0.5 * dt)
        de = u * dt
        dn = v * dt
        if noise is not None and u_turb is not None:
            ou = (
                ou_full
                if ou_full is not None and dt == p.dt_s
                else OUStep.make(dt, p.lagrangian_time_s, p.diffusivity / p.lagrangian_time_s)
            )
            nk = noise[k, active]
            ue, ye = ou.advance(u_turb[active, 0], nk[:, 0], nk[:, 2])
            un, yn = ou.advance(u_turb[active, 1], nk[:, 1], nk[:, 3])
            u_turb[active, 0] = ue
            u_turb[active, 1] = un
            de = de + ye
            dn = dn + yn
        elif noise is not None:
            s = sig * math.sqrt(dt / p.dt_s)
            de = de + s * noise[k, active, 0]
            dn = dn + s * noise[k, active, 1]
        mx, my = destination(x, y, 0.5 * de, 0.5 * dn, p.radius_m)
        ex, ey = destination(x, y, de, dn, p.radius_m)
        mid_land = ~water(mx, my)
        end_land = ~mid_land & ~water(ex, ey)
        nx_ = np.where(mid_land, mx, ex)
        ny_ = np.where(mid_land, my, ey)
        lon[active] = nx_
        lat[active] = ny_
        hit = mid_land | end_land
        if hit.any():
            idx = active[hit]
            landed[idx] = True
            t_land[idx] = t + np.where(mid_land[hit], 0.5 * dt, dt)
            active = active[~hit]
    return DriftResult(landed, t_land, lon, lat)
