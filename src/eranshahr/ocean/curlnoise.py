"""Curl noise: a divergence-free random velocity field for the drift tracker
(``docs/p7-seafaring.md`` §15; off unless a caller builds one).

**Noise.** Improved Perlin noise in three dimensions (Perlin 2002, *ACM TOG* 21:681-682,
§3): gradients at the integer lattice, hashed by a permutation ``P`` of 0..255; the 12
cube-edge directions (``P`` modulo 12); the fade ``6t^5 - 15t^4 + 10t^3``. The two horizontal
coordinates are space, the third is time. :func:`improved_noise` returns the value and
its analytic derivatives (no finite differences).

**Velocity.** A stream function ``psi`` on the sphere, ``u = (1/R) dpsi/dphi``,
``v = -(1/(R cos phi)) dpsi/dlambda`` (east, north): the spherical divergence of such a
field is zero for any smooth ``psi`` (Bridson, Hourihan & Nordenstam 2007, *ACM TOG*
26(3):46, §2.1 eq. 2, in the plane). The noise is read in Mercator coordinates scaled at a
reference latitude ``phi0`` (``xi = R c0 (lambda - lambda0) / l``, ``eta = R c0
(y(phi) - y(phi0)) / l`` with ``y = ln tan(pi/4 + phi/2)``, ``c0 = cos phi0``), so the
field is isotropic; its length scale is ``l cos(phi) / c0`` (within 9 % of ``l`` over
19-36°N for ``phi0`` = 27.5°). With

    psi = S l w(phi) r(lambda, phi) N(xi, eta, t / tau),   w = cos(phi) / c0,

the velocity is ``u = S r N_eta + (S l / R)(w r_phi + w' r) N``, ``v = -S r N_xi -
(S l w / (R cos phi)) r_lambda N``: away from coasts ``(S N_eta, -S N_xi)``, the same
amplitude at every latitude. ``S``, ``l`` and ``tau`` come from the targets ``sigma_u``
(rms of one component), ``L`` (longitudinal integral length) and ``T`` (integral time at a
fixed point) through the measured constants :data:`NOISE_SIGMA`, :data:`NOISE_LENGTH` and
:data:`NOISE_TIME` (``tests/ocean/test_curl_noise.py`` re-measures them).

**Coasts** (Bridson et al. 2007 §2.4, eq. 3-4). ``r`` is the smooth ramp ``15/8 x -
10/8 x^3 + 3/8 x^5`` of ``x = d / d0`` (1 for ``x >= 1``) on a lon/lat grid of cell
centres (:class:`CoastRamp`), read bilinearly with the bilinear interpolant's own
derivatives. ``d`` is the distance from a water cell's centre to the nearest land cell's
centre less ``sqrt(2)`` cells (0 on land and on the 8 neighbours of land), or the
distance to the grid's edge if that is smaller. Hence ``psi`` is exactly 0 on every land
cell and its boundary (all four corners of every bilinear patch touching a land cell are
0): the noise velocity there is 0, so its normal component on the coast is 0. ``psi`` is
continuous, so the flux through any closed curve is 0 (no sources, also across patch
edges). The noise is frozen in space and evolves in time only (it is not carried by the
mean flow).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

__all__ = [
    "NOISE_LENGTH",
    "NOISE_SIGMA",
    "NOISE_TIME",
    "CoastRamp",
    "CurlNoise",
    "SumField",
    "coast_ramp",
    "improved_noise",
    "ramp",
]

type FloatArray = NDArray[np.float64]

NOISE_SIGMA: Final = 0.7060
"""rms of one horizontal derivative of :func:`improved_noise` (per lattice unit), over
uniform points and permutations. Measured: 256 permutations x 40,000 points (seed
20261219); ``tests/ocean/test_curl_noise.py`` re-measures all three constants."""
NOISE_LENGTH: Final = 0.5172
"""Longitudinal integral length of the velocity ``(N_eta, -N_xi)`` in lattice units
(``int_0^2 f(r) dr``; ``f`` is 0 beyond 2 units: no shared lattice corners). Measured."""
NOISE_TIME: Final = 0.5193
"""Integral time of one velocity component at a fixed point, in lattice units of the
time axis (``int_0^2 rho(s) ds``), the mean over permutations. Measured. One
realization's own value varies with its permutation (sd 0.049, 9 %: the time axis is
hashed last, so neighbouring time lattice points use adjacent entries of ``P``); the
length varies by 1.3 %."""

_GRAD: Final = np.array(
    [
        (1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0),
        (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
        (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
    ],
    dtype=np.float64,
)  # fmt: skip
"""Perlin 2002 §3: the 12 cube-edge directions, chosen by ``P`` modulo 12 (the paper's
padding to 16 is a speed device; it gives the y derivative more weight than the x one)."""


def _fade(t: FloatArray) -> tuple[FloatArray, FloatArray]:
    return t * t * t * (t * (t * 6 - 15) + 10), 30 * t * t * (t * (t - 2) + 1)


def improved_noise(
    perm: NDArray[np.int64], x: FloatArray, y: FloatArray, z: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Improved Perlin noise ``N`` at ``(x, y, z)`` and its derivatives ``(N, N_x, N_y,
    N_z)``. ``perm`` is a permutation of 0..255 (period 256 in each coordinate)."""
    p = np.concatenate([perm, perm])
    fx, fy, fz = np.floor(x), np.floor(y), np.floor(z)
    xi = fx.astype(np.int64) & 255
    yi = fy.astype(np.int64) & 255
    zi = fz.astype(np.int64) & 255
    x0, y0, z0 = x - fx, y - fy, z - fz
    u, du = _fade(x0)
    v, dv = _fade(y0)
    w, dw = _fade(z0)
    a = p[xi] + yi
    b = p[xi + 1] + yi
    aa, ab, ba, bb = p[a] + zi, p[a + 1] + zi, p[b] + zi, p[b + 1] + zi
    hashes = (p[aa], p[ba], p[ab], p[bb], p[aa + 1], p[ba + 1], p[ab + 1], p[bb + 1])
    # corners in order 000, 100, 010, 110, 001, 101, 011, 111
    offs = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1))
    g = []
    n = []
    for h, (ox, oy, oz) in zip(hashes, offs, strict=True):
        gv = _GRAD[h % 12]
        g.append(gv)
        n.append(gv[:, 0] * (x0 - ox) + gv[:, 1] * (y0 - oy) + gv[:, 2] * (z0 - oz))
    n000, n100, n010, n110, n001, n101, n011, n111 = n
    k1 = n100 - n000
    k2 = n010 - n000
    k3 = n001 - n000
    k4 = n000 - n100 - n010 + n110
    k5 = n000 - n010 - n001 + n011
    k6 = n000 - n100 - n001 + n101
    k7 = -n000 + n100 + n010 - n110 + n001 - n101 - n011 + n111
    val = n000 + k1 * u + k2 * v + k3 * w + k4 * u * v + k5 * v * w + k6 * w * u + k7 * u * v * w
    # gradient: trilinear (faded) interpolation of the corner gradients + fade terms
    g000, g100, g010, g110, g001, g101, g011, g111 = g
    gi = (
        g000
        + (g100 - g000) * u[:, None]
        + (g010 - g000) * v[:, None]
        + (g001 - g000) * w[:, None]
        + (g000 - g100 - g010 + g110) * (u * v)[:, None]
        + (g000 - g010 - g001 + g011) * (v * w)[:, None]
        + (g000 - g100 - g001 + g101) * (w * u)[:, None]
        + (-g000 + g100 + g010 - g110 + g001 - g101 - g011 + g111) * (u * v * w)[:, None]
    )
    nx = gi[:, 0] + du * (k1 + k4 * v + k6 * w + k7 * v * w)
    ny = gi[:, 1] + dv * (k2 + k5 * w + k4 * u + k7 * w * u)
    nz = gi[:, 2] + dw * (k3 + k6 * u + k5 * v + k7 * u * v)
    return val, nx, ny, nz


def ramp(x: FloatArray) -> FloatArray:
    """Bridson et al. 2007 eq. 4 for ``x >= 0``: ``15/8 x - 10/8 x^3 + 3/8 x^5``, 1 above 1."""
    t = np.clip(x, 0.0, 1.0)
    out: FloatArray = (15 * t - 10 * t**3 + 3 * t**5) / 8
    return out


@dataclass(frozen=True, eq=False)
class CoastRamp:
    """Ramp values ``r`` at the centres of a lon/lat grid (rows northward, cells of ``d``
    degrees from ``west``, ``south``); read bilinearly between centres, 0 outside."""

    r: FloatArray
    west: float
    south: float
    d: float

    def __call__(
        self, lon: FloatArray, lat: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(r, dr/dlambda, dr/dphi)`` (derivatives per radian) at the points."""
        ny, nx = self.r.shape
        fx = (np.asarray(lon, dtype=np.float64) - self.west) / self.d - 0.5
        fy = (np.asarray(lat, dtype=np.float64) - self.south) / self.d - 0.5
        inside = (fx >= 0) & (fx <= nx - 1) & (fy >= 0) & (fy <= ny - 1)
        c = np.clip(np.floor(fx).astype(np.int64), 0, nx - 2)
        rr = np.clip(np.floor(fy).astype(np.int64), 0, ny - 2)
        s = np.clip(fx - c, 0.0, 1.0)
        t = np.clip(fy - rr, 0.0, 1.0)
        a, b = self.r[rr, c], self.r[rr, c + 1]
        e, f = self.r[rr + 1, c], self.r[rr + 1, c + 1]
        val = (a * (1 - s) + b * s) * (1 - t) + (e * (1 - s) + f * s) * t
        ds = ((b - a) * (1 - t) + (f - e) * t) / math.radians(self.d)
        dt = ((e - a) * (1 - s) + (f - b) * s) / math.radians(self.d)
        z = np.zeros_like(val)
        return np.where(inside, val, z), np.where(inside, ds, z), np.where(inside, dt, z)


def coast_ramp(
    water: NDArray[np.bool_],
    west: float,
    south: float,
    d: float,
    width_m: float,
    radius: float,
) -> CoastRamp:
    """The :class:`CoastRamp` of a water mask (module docstring): ``r = ramp(dist / d0)``
    with ``d0 = width_m``; 0 on land and the 8 neighbours of land."""
    w = np.asarray(water, dtype=bool)
    ny, nx = w.shape
    lon = west + (np.arange(nx) + 0.5) * d
    lat = south + (np.arange(ny) + 0.5) * d
    near = binary_dilation(~w, structure=np.ones((3, 3), bool))
    r = np.zeros(w.shape)
    rr, cc = np.nonzero(~near)
    if rr.size:
        lam, phi = np.radians(lon[cc]), np.radians(lat[rr])
        # distance to the grid's edge (the field ends there)
        de = np.minimum(np.radians(lat[rr] - south), np.radians(south + ny * d - lat[rr]))
        dw = np.minimum(np.radians(lon[cc] - west), np.radians(west + nx * d - lon[cc]))
        dist = radius * np.minimum(de, dw * np.cos(phi))
        lr, lc = np.nonzero(~w)
        if lr.size:
            lp, ll = np.radians(lat[lr]), np.radians(lon[lc])
            tree = cKDTree(np.c_[np.cos(lp) * np.cos(ll), np.cos(lp) * np.sin(ll), np.sin(lp)])
            q = np.c_[np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)]
            chord, _ = tree.query(q)
            arc = 2 * radius * np.arcsin(np.clip(chord / 2, 0, 1))
            cell = radius * math.radians(d) * math.sqrt(2)
            dist = np.minimum(dist, np.maximum(arc - cell, 0.0))
        r[rr, cc] = ramp(dist / width_m)
    return CoastRamp(r, west, south, d)


@dataclass(frozen=True, eq=False)
class CurlNoise:
    """The curl-noise velocity (module docstring) as a vector field ``(lon, lat, t) ->
    (u, v)`` (m/s). ``perm``/``offset`` make one realization."""

    sigma_u: float
    length_m: float
    time_s: float
    coast: CoastRamp | None
    perm: NDArray[np.int64]
    offset: tuple[float, float, float]
    lat0: float
    lon0: float
    radius: float

    @classmethod
    def make(
        cls,
        sigma_u: float,
        length_m: float,
        time_s: float,
        coast: CoastRamp | None,
        rng: np.random.Generator,
        *,
        lat0: float,
        lon0: float,
        radius: float,
    ) -> CurlNoise:
        if not (sigma_u >= 0 and length_m > 0 and time_s > 0):
            raise ValueError("curl noise needs sigma_u >= 0 and positive length and time")
        perm = rng.permutation(256).astype(np.int64)
        off = rng.uniform(0.0, 256.0, 3)
        return cls(sigma_u, length_m, time_s, coast, perm,
                   (float(off[0]), float(off[1]), float(off[2])), lat0, lon0, radius)  # fmt: skip

    def __call__(
        self, lon: FloatArray, lat: FloatArray, t_s: float
    ) -> tuple[FloatArray, FloatArray]:
        lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
        lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
        rad = self.radius
        ell = self.length_m / NOISE_LENGTH
        amp = self.sigma_u / NOISE_SIGMA
        tau = self.time_s / NOISE_TIME
        phi0 = math.radians(self.lat0)
        c0 = math.cos(phi0)
        lam = np.radians(lon - self.lon0)
        phi = np.radians(lat)
        ym = np.log(np.tan(np.pi / 4 + phi / 2)) - math.log(math.tan(math.pi / 4 + phi0 / 2))
        k = rad * c0 / ell
        xi = k * lam + self.offset[0]
        eta = k * ym + self.offset[1]
        zz = np.full_like(xi, t_s / tau + self.offset[2])
        n, n_xi, n_eta, _ = improved_noise(self.perm, xi, eta, zz)
        cphi = np.cos(phi)
        wgt = cphi / c0
        dw = -np.sin(phi) / c0
        if self.coast is None:
            r, r_lam, r_phi = np.ones_like(n), np.zeros_like(n), np.zeros_like(n)
        else:
            r, r_lam, r_phi = self.coast(lon, lat)
        u = amp * r * n_eta + amp * ell / rad * (wgt * r_phi + dw * r) * n
        v = -amp * r * n_xi - amp * ell * wgt / (rad * cphi) * r_lam * n
        return u, v


@dataclass(frozen=True, eq=False)
class SumField:
    """The sum of two vector fields."""

    a: object
    b: object

    def __call__(
        self, lon: FloatArray, lat: FloatArray, t_s: float
    ) -> tuple[FloatArray, FloatArray]:
        ua, va = self.a(lon, lat, t_s)  # type: ignore[operator]
        ub, vb = self.b(lon, lat, t_s)  # type: ignore[operator]
        return ua + ub, va + vb
