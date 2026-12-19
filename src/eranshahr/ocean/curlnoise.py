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
from collections import OrderedDict
from collections.abc import Callable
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
    "BandedCurlNoise",
    "CoastRamp",
    "CurlNoise",
    "SumField",
    "TiledCoastRamp",
    "band_centres",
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
    perm: NDArray[np.int64],
    x: FloatArray,
    y: FloatArray,
    z: FloatArray,
    period_x: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Improved Perlin noise ``N`` at ``(x, y, z)`` and its derivatives ``(N, N_x, N_y,
    N_z)``. ``perm`` is a permutation of 0..255 (period 256 in each coordinate).
    ``period_x``: the lattice index in ``x`` is taken modulo this first, so the noise has
    exactly this period in ``x`` (§16.5 item 3: whole turns of longitude)."""
    p = np.concatenate([perm, perm])
    fx, fy, fz = np.floor(x), np.floor(y), np.floor(z)
    xi = fx.astype(np.int64) & 255
    yi = fy.astype(np.int64) & 255
    zi = fz.astype(np.int64) & 255
    x0, y0, z0 = x - fx, y - fy, z - fz
    u, du = _fade(x0)
    v, dv = _fade(y0)
    w, dw = _fade(z0)
    if period_x is None:
        a = p[xi] + yi
        b = p[xi + 1] + yi
    else:
        ix = fx.astype(np.int64) % period_x
        a = p[ix & 255] + yi
        b = p[((ix + 1) % period_x) & 255] + yi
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
    *,
    edge: bool = True,
) -> CoastRamp:
    """The :class:`CoastRamp` of a water mask (module docstring): ``r = ramp(dist / d0)``
    with ``d0 = width_m``; 0 on land and the 8 neighbours of land. ``edge``: the grid's
    edge counts as a coast (the field ends there); False for tiles of a larger grid."""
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
        dist = radius * np.minimum(de, dw * np.cos(phi)) if edge else np.full(rr.size, np.inf)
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


type RampField = Callable[[FloatArray, FloatArray], tuple[FloatArray, FloatArray, FloatArray]]
"""``(lon, lat) -> (r, dr/dlambda, dr/dphi)``: a :class:`CoastRamp` or :class:`TiledCoastRamp`."""


class TiledCoastRamp:
    """The coast ramp of a global water mask (cells of ``d`` degrees from 180°W, 90°S,
    rows northward, periodic in longitude) in tiles of ``tile_deg``, built when first
    read (``docs/p7-seafaring.md`` §16.5 item 2). A tile's ramp is computed on the tile
    with a halo wider than ``width_m`` plus two cells (no edge taper; rows beyond the
    poles count as water) and kept with one cell around the tile, so the bilinear reading
    is continuous across tile edges and equal to the ramp of the whole mask."""

    def __init__(
        self,
        water: NDArray[np.bool_],
        d: float,
        width_m: float,
        radius: float,
        *,
        tile_deg: float = 5.0,
        max_tiles: int = 400,
    ) -> None:
        self.water, self.d, self.width_m, self.radius = water, d, width_m, radius
        self.per = round(tile_deg / d)
        if abs(self.per * d - tile_deg) > 1e-9:
            raise ValueError("tiles must be whole cells")
        self.tile_deg, self.max_tiles = tile_deg, max_tiles
        self.cache: OrderedDict[tuple[int, int], CoastRamp] = OrderedDict()
        self.builds = 0

    def tile(self, ty: int, tx: int) -> CoastRamp:
        key = (ty, tx)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        ny, nx = self.water.shape
        cell_m = self.radius * math.radians(self.d)
        hr = math.ceil((self.width_m + 2 * cell_m) / cell_m) + 1
        r0, r1 = ty * self.per - hr, (ty + 1) * self.per + hr
        lat_hi = min(max(abs(-90 + r0 * self.d), abs(-90 + r1 * self.d)), 85.0)
        hc = min(math.ceil(hr / math.cos(math.radians(lat_hi))), nx // 2)
        c0, c1 = tx * self.per - hc, (tx + 1) * self.per + hc
        rows = np.arange(r0, r1)
        inside = (rows >= 0) & (rows < ny)
        sub = np.ones((rows.size, c1 - c0), dtype=bool)
        cols = np.arange(c0, c1) % nx
        sub[inside] = self.water[rows[inside]][:, cols]
        west = -180.0 + c0 * self.d
        south = -90.0 + r0 * self.d
        full = coast_ramp(sub, west, south, self.d, self.width_m, self.radius, edge=False)
        a, b = hr - 1, hr + self.per + 1
        e, f = hc - 1, hc + self.per + 1
        ramp_t = CoastRamp(full.r[a:b, e:f].copy(), west + e * self.d, south + a * self.d, self.d)
        self.builds += 1
        self.cache[key] = ramp_t
        if len(self.cache) > self.max_tiles:
            self.cache.popitem(last=False)
        return ramp_t

    def __call__(
        self, lon: FloatArray, lat: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        x = (np.asarray(lon, dtype=np.float64) + 180.0) % 360.0 - 180.0
        y = np.asarray(lat, dtype=np.float64)
        r = np.zeros(x.shape)
        rl = np.zeros(x.shape)
        rp = np.zeros(x.shape)
        tx = np.floor((x + 180.0) / self.tile_deg).astype(np.int64)
        ty = np.floor((y + 90.0) / self.tile_deg).astype(np.int64)
        code = ty * 100_000 + tx
        order = np.argsort(code, kind="stable")
        sc = code[order]
        cuts = np.flatnonzero(np.diff(sc)) + 1
        for a0, a1 in zip(
            np.concatenate([[0], cuts]).tolist(), np.concatenate([cuts, [sc.size]]).tolist(),
            strict=True,
        ):  # fmt: skip
            sel = order[a0:a1]
            rt = self.tile(int(ty[sel[0]]), int(tx[sel[0]]))
            r[sel], rl[sel], rp[sel] = rt(x[sel], y[sel])
        return r, rl, rp


def band_centres(
    ell_m: float = 33_400.0 / 0.5172,
    radius: float = 6_371_008.8,
    *,
    max_lat: float = 75.0,
    ratio: float = 0.06,
    min_width: float = 5.0,
    max_step_deg: float = 10.0,
) -> FloatArray:
    """Latitudes of the noise bands (§16.5 item 3): from the equator poleward, the next
    centre is ``dy`` further in Mercator ``y``: ``sin(phi) dy <= ratio`` at the next
    centre (a band's length scale ``cos(phi) / cos(phi_k)`` within ``ratio`` of its own),
    but never narrower than ``min_width`` lattice lengths ``ell_m`` (``R cos(phi) dy >=
    min_width ell``: the cross-fade's derivative adds to the north derivative a variance
    of about ``0.19 (ell / width)^2`` of the field's, < 1 % here), at most
    ``max_step_deg`` of latitude, up to ``max_lat``; mirrored south. Where the width
    rule wins, the two cross-faded bands' length scales lie on both sides of the true
    one, so their mixture stays close to it (tested)."""
    ys = [0.0]
    ymax = _merc(math.radians(max_lat))
    dmax = _merc(math.radians(max_step_deg))
    while ys[-1] < ymax:
        dy = dmax
        for _ in range(20):
            phi = _imerc(ys[-1] + dy)
            wide = min_width * ell_m / (radius * math.cos(phi))
            dy = min(dmax, max(ratio / max(math.sin(phi), 1e-9), wide))
        if ys[-1] + 1.5 * dy >= ymax:  # the last step to the cap (not a sliver)
            ys.append(ymax)
            break
        ys.append(ys[-1] + dy)
    north = np.degrees([_imerc(y) for y in ys])
    return np.concatenate([-north[:0:-1], north])


def _merc(phi: float) -> float:
    return math.log(math.tan(math.pi / 4 + phi / 2))


def _imerc(y: float) -> float:
    return 2 * math.atan(math.exp(y)) - math.pi / 2


@dataclass(frozen=True, eq=False)
class BandedCurlNoise:
    """Curl noise for the whole globe (§16.5 item 3): bands of latitude (centres
    :func:`band_centres`), each an independent noise of :class:`CurlNoise`'s form with its
    own reference latitude and a whole number of lattice units around the globe (period
    in longitude, no seam at 180°). Neighbouring bands are cross-faded in Mercator ``y``
    with weights ``cos^2``/``sin^2``, divided by the root of their sum of squares (the
    variance is kept). ``psi`` is smooth, so the velocity stays divergence-free; the
    weights' derivatives enter the velocity exactly. Beyond the outer centres the outer
    band alone (its length scale then shrinks as ``cos(phi)``).

    An ensemble (``make(..., realizations=n)``): ``n`` realizations that differ by their
    lattice offsets (independent, uniform over the lattice's period in every direction:
    each is a translate of the same stationary noise, so it has the same statistics);
    read them with :meth:`ensemble`, giving each point its realization
    (``docs/p7-seafaring.md`` §17: one per particle of a task)."""

    sigma_u: float
    length_m: float
    time_s: float
    coast: RampField | None
    radius: float
    lat_c: FloatArray
    y_c: FloatArray
    n_x: NDArray[np.int64]
    perms: NDArray[np.int64]
    offsets: FloatArray

    @classmethod
    def make(
        cls,
        sigma_u: float,
        length_m: float,
        time_s: float,
        coast: RampField | None,
        rng: np.random.Generator,
        *,
        radius: float,
        centres: FloatArray | None = None,
        realizations: int | None = None,
    ) -> BandedCurlNoise:
        if not (sigma_u >= 0 and length_m > 0 and time_s > 0):
            raise ValueError("curl noise needs sigma_u >= 0 and positive length and time")
        ell = length_m / NOISE_LENGTH
        lat_c = (
            band_centres(ell, radius) if centres is None else np.asarray(centres, dtype=np.float64)
        )
        nb = lat_c.size
        n_x = np.maximum(8, np.round(2 * np.pi * radius * np.cos(np.radians(lat_c)) / ell))
        perms = np.stack([rng.permutation(256) for _ in range(nb)]).astype(np.int64)
        offsets = rng.uniform(
            0.0, 256.0, (nb, 3) if realizations is None else (nb, int(realizations), 3)
        )
        y_c = np.log(np.tan(np.pi / 4 + np.radians(lat_c) / 2))
        return cls(sigma_u, length_m, time_s, coast, radius, lat_c, y_c,
                   n_x.astype(np.int64), perms, offsets)  # fmt: skip

    def _band(
        self,
        k: int,
        lam: FloatArray,
        phi: FloatArray,
        y: FloatArray,
        t_s: float,
        real: NDArray[np.int64] | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(psi_k, dpsi_k/dlambda, dpsi_k/dphi)`` of band ``k`` (amplitude ``S``)."""
        amp = self.sigma_u / NOISE_SIGMA
        tau = self.time_s / NOISE_TIME
        c0 = math.cos(math.radians(float(self.lat_c[k])))
        kx = float(self.n_x[k]) / (2 * math.pi)
        lk = self.radius * c0 / kx
        if real is None:
            o = self.offsets[k]
            xi = kx * lam + o[0]
            eta = kx * (y - self.y_c[k]) + o[1]
            zz = np.full_like(xi, t_s / tau + o[2])
        else:
            oe = self.offsets[k][real]
            xi = kx * lam + oe[:, 0] * (float(self.n_x[k]) / 256.0)
            eta = kx * (y - self.y_c[k]) + oe[:, 1]
            zz = t_s / tau + oe[:, 2]
        n, n_xi, n_eta, _ = improved_noise(self.perms[k], xi, eta, zz, int(self.n_x[k]))
        cphi = np.cos(phi)
        w = cphi / c0
        dw = -np.sin(phi) / c0
        psi = amp * lk * w * n
        d_phi = amp * lk * (dw * n + w * n_eta * kx / cphi)
        d_lam = amp * lk * w * n_xi * kx
        return psi, d_lam, d_phi

    def __call__(
        self, lon: FloatArray, lat: FloatArray, t_s: float
    ) -> tuple[FloatArray, FloatArray]:
        if self.offsets.ndim != 2:
            raise ValueError("an ensemble is read with ensemble(lon, lat, t, real)")
        return self._read(lon, lat, t_s, None)

    def ensemble(
        self, lon: FloatArray, lat: FloatArray, t_s: float, real: NDArray[np.int64]
    ) -> tuple[FloatArray, FloatArray]:
        """The velocity at each point in its realization ``real`` (0 .. n - 1)."""
        if self.offsets.ndim != 3:
            raise ValueError("not an ensemble (make(..., realizations=n))")
        r = np.atleast_1d(np.asarray(real, dtype=np.int64))
        return self._read(lon, lat, t_s, r)

    def _read(
        self, lon: FloatArray, lat: FloatArray, t_s: float, real: NDArray[np.int64] | None
    ) -> tuple[FloatArray, FloatArray]:
        lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
        lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
        lam = np.radians((lon + 180.0) % 360.0 - 180.0)
        phi = np.radians(np.clip(lat, -89.9, 89.9))
        y = np.log(np.tan(np.pi / 4 + phi / 2))
        nb = self.y_c.size
        j = np.clip(np.searchsorted(self.y_c, y, side="right") - 1, 0, nb - 2)
        y0, y1 = self.y_c[j], self.y_c[j + 1]
        s = np.clip((y - y0) / (y1 - y0), 0.0, 1.0)
        a0 = np.cos(np.pi * s / 2) ** 2
        a1 = np.sin(np.pi * s / 2) ** 2
        da0 = -(np.pi / 2) * np.sin(np.pi * s)
        da1 = -da0
        inner = (y > y0) & (y < y1)
        da0 = np.where(inner, da0, 0.0) / (y1 - y0)
        da1 = np.where(inner, da1, 0.0) / (y1 - y0)
        norm = np.sqrt(a0 * a0 + a1 * a1)
        dnorm = (a0 * da0 + a1 * da1) / norm
        b = (a0 / norm, a1 / norm)
        db = ((da0 * norm - a0 * dnorm) / norm**2, (da1 * norm - a1 * dnorm) / norm**2)
        cphi = np.cos(phi)
        psi = np.zeros_like(lam)
        p_lam = np.zeros_like(lam)
        p_phi = np.zeros_like(lam)
        for side in (0, 1):
            band = j + side
            wgt, dwgt = b[side], db[side] / cphi  # d/dphi = d/dy / cos(phi)
            use = wgt > 0
            for k in np.unique(band[use]).tolist():
                sel = np.flatnonzero(use & (band == k))
                rs = None if real is None else real[sel]
                pk, lk, fk = self._band(k, lam[sel], phi[sel], y[sel], t_s, rs)
                psi[sel] += wgt[sel] * pk
                p_lam[sel] += wgt[sel] * lk
                p_phi[sel] += wgt[sel] * fk + dwgt[sel] * pk
        if self.coast is not None:
            r, r_lam, r_phi = self.coast(lon, lat)
            p_lam = r * p_lam + r_lam * psi
            p_phi = r * p_phi + r_phi * psi
        u = p_phi / self.radius
        v = -p_lam / (self.radius * cphi)
        return u, v
