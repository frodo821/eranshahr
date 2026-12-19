"""The sphere: unit vectors, the authalic sphere and great-circle geometry (G1,
``docs/global.md`` §2.2).

Global coordinates are **unit vectors** ``(n, 3)`` float64 (:data:`SpherePoints`); lengths
and areas are those on a sphere of radius ``R`` (metres, m²), by default the **authalic
sphere** of WGS 84, ``R_q`` (:data:`R_Q`): longitude/latitude map to the sphere through the
authalic latitude ``β(φ)``, so an ellipsoidal area equals the spherical area of its image
**exactly** (the property the LAEA plane had: HYDE totals are conserved). Great-circle
distances differ from ellipsoidal geodesics by at most ~0.5 %.

Conventions: ``(lon, lat)`` in degrees, longitude east, latitude **geodetic** (WGS 84) on
input and output, as everywhere in eranshahr; ``x`` towards (0°, 0°), ``y`` towards
(90° E, 0°), ``z`` towards the north pole.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "LATITUDE_VERSION",
    "R_Q",
    "WGS84_A",
    "WGS84_F",
    "SpherePoints",
    "arc_length",
    "as_sphere_points",
    "authalic_latitude",
    "central_angle",
    "geodetic_latitude",
    "lonlat_to_unit",
    "spherical_polygon_area",
    "spherical_triangle_area",
    "unit_to_lonlat",
]

type SpherePoints = NDArray[np.float64]
"""Points on the unit sphere, shape ``(n, 3)``."""

LATITUDE_VERSION: Final = 2
"""Version of the authalic/geodetic latitude conversion (:func:`authalic_latitude`,
:func:`geodetic_latitude`, hence :func:`lonlat_to_unit` and :func:`unit_to_lonlat`).
1: Snyder's series and a Newton step on ``q`` (to 894651c); 2: the colatitude form
poleward of 45 degrees (``docs/p7-fix.md`` §1.2; bit-identical at or below 45 degrees).
The cache keys of the global fields whose content depends on it record it
(``docs/p7-fix.md`` §9)."""

WGS84_A: Final = 6_378_137.0
"""WGS 84 semi-major axis (m)."""
WGS84_F: Final = 1.0 / 298.257223563
"""WGS 84 flattening."""

_E2: Final = WGS84_F * (2.0 - WGS84_F)
_E: Final = math.sqrt(_E2)


def _q(sin_phi: NDArray[np.float64]) -> NDArray[np.float64]:
    """``q(φ)`` (Snyder 1987, eq. 3-12) from ``sin φ``."""
    s = sin_phi
    out: NDArray[np.float64] = (1.0 - _E2) * (
        s / (1.0 - _E2 * s * s) - np.log((1.0 - _E * s) / (1.0 + _E * s)) / (2.0 * _E)
    )
    return out


_QP: Final = float(_q(np.array([1.0]))[0])

R_Q: Final = WGS84_A * math.sqrt(_QP / 2.0)
"""Radius of the authalic sphere of WGS 84 (m), ``a sqrt(q_p / 2)`` ≈ 6,371,007.18 m: its
area equals the ellipsoid's."""


_POLAR: Final = 45.0
"""Latitude (degrees) above which the conversions work in **colatitude** (see
:func:`_qp_minus_q`). Below it ``sin`` is the well-conditioned variable (``d β / d sin β =
1 / cos β`` ≤ √2) and the original formulas are kept bit for bit; above it the
complement ``1 - sin`` is. 45° is where the two condition numbers cross (the usual
asin/acos switch), not a fitted value."""


def _qp_minus_q(chi: NDArray[np.float64]) -> NDArray[np.float64]:
    """``q_p - q(φ)`` from the colatitude ``χ = π/2 - φ`` (radians, ``0 ≤ χ ≤ π/2``),
    without cancellation: with ``s = sin φ = cos χ`` and ``1 - s = 2 sin²(χ/2)``,
    ``q_p - q = (1 - s)(1 + e² s) / (1 - e² s²) + (1 - e²) atanh(e (1 - s) / (1 - e² s)) / e``
    (from ``q = (1 - e²)(s / (1 - e² s²) + atanh(e s) / e)`` and the subtraction
    formula of ``atanh``). It is ~``χ²`` near the pole, with relative accuracy."""
    s = np.cos(chi)
    one_minus_s = 2.0 * np.sin(chi / 2.0) ** 2
    out: NDArray[np.float64] = (
        one_minus_s * (1.0 + _E2 * s) / (1.0 - _E2 * s * s)
        + (1.0 - _E2) * np.arctanh(_E * one_minus_s / (1.0 - _E2 * s)) / _E
    )
    return out


def _beta_colatitude(chi: NDArray[np.float64]) -> NDArray[np.float64]:
    """Authalic colatitude (radians) of the geodetic colatitude ``chi`` (radians):
    ``sin β = 1 - d / q_p`` and ``cos β = sqrt(d (2 q_p - d)) / q_p`` with ``d = q_p - q``,
    so ``π/2 - β = atan2(sqrt(d (2 q_p - d)), q_p - d)``: no ``arcsin`` near 1."""
    d = _qp_minus_q(chi)
    out: NDArray[np.float64] = np.arctan2(np.sqrt(d * (2.0 * _QP - d)), _QP - d)
    return out


def authalic_latitude(lat: ArrayLike) -> NDArray[np.float64]:
    """Authalic latitude ``β`` (degrees) of geodetic latitude ``φ`` (degrees):
    ``sin β = q(φ) / q_p``. Odd, monotonic, ``β(±90) = ±90``. Above :data:`_POLAR` it is
    computed in colatitude (:func:`_beta_colatitude`), accurate to round-off up to the
    poles (``arcsin`` of ``q / q_p`` loses half the digits there)."""
    lat_arr = np.asarray(lat, dtype=np.float64)
    phi = np.radians(lat_arr)
    ratio = np.clip(_q(np.sin(phi)) / _QP, -1.0, 1.0)
    out: NDArray[np.float64] = np.degrees(np.arcsin(ratio))
    polar = np.abs(lat_arr) > _POLAR
    if np.any(polar):
        a = np.abs(lat_arr[polar])
        chi = np.radians(90.0 - a)  # exact in degrees (Sterbenz: 45 < a <= 90)
        out = np.array(out, dtype=np.float64)  # (a 0-d result is read-only)
        out[polar] = np.copysign(90.0 - np.degrees(_beta_colatitude(chi)), lat_arr[polar])
        out = out[()] if out.ndim == 0 else out  # (a scalar stays a scalar)
    return out


def geodetic_latitude(beta: ArrayLike) -> NDArray[np.float64]:
    """Inverse of :func:`authalic_latitude` (degrees in, degrees out): the series of
    Snyder (1987, eq. 3-18) refined by Newton steps on ``q(φ) = q_p sin β`` to round-off.
    Above :data:`_POLAR` the same series and Newton steps are taken in **colatitude** on
    ``q_p - q(φ) = q_p (1 - sin β)`` (:func:`_geodetic_colatitude`): the latitude form's
    step divides a residual of absolute error ~``q_p ε`` by ``dq/dφ ∝ cos φ`` and is
    ill-conditioned near the poles."""
    beta_arr = np.asarray(beta, dtype=np.float64)
    out = _geodetic_latitude_low(beta_arr)
    polar = np.abs(beta_arr) > _POLAR
    if np.any(polar):
        a = np.abs(beta_arr[polar])
        chi_b = np.radians(90.0 - a)  # exact in degrees (Sterbenz: 45 < a <= 90)
        out = np.array(out, dtype=np.float64)
        out[polar] = np.copysign(90.0 - np.degrees(_geodetic_colatitude(chi_b)), beta_arr[polar])
        out = out[()] if out.ndim == 0 else out
    return out


def _geodetic_colatitude(chi_b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Geodetic colatitude ``χ`` (radians) of the authalic colatitude ``chi_b`` (radians,
    ``0 ≤ chi_b < π/4``). Snyder's series in colatitude (``sin 2kβ = ±sin 2kχ_β``), then
    Newton steps on ``f(χ) = (q_p - q)(χ) - q_p (1 - cos χ_β)`` with
    ``f'(χ) = 2 (1 - e²) sin χ / (1 - e² cos² χ)²``. Every term is proportional to ``χ``
    or ``χ²``, so the relative accuracy holds down to ``χ = 0``."""
    e2, e4, e6 = _E2, _E2**2, _E2**3
    chi = (
        chi_b
        - (e2 / 3.0 + 31.0 * e4 / 180.0 + 517.0 * e6 / 5040.0) * np.sin(2.0 * chi_b)
        + (23.0 * e4 / 360.0 + 251.0 * e6 / 3780.0) * np.sin(4.0 * chi_b)
        - (761.0 * e6 / 45360.0) * np.sin(6.0 * chi_b)
    )
    target = _QP * 2.0 * np.sin(chi_b / 2.0) ** 2
    for _ in range(3):
        s = np.cos(chi)
        dfd = 2.0 * (1.0 - _E2) * np.sin(chi) / (1.0 - _E2 * s * s) ** 2
        resid = _qp_minus_q(chi) - target
        chi = chi - np.where(dfd > 0.0, resid / np.where(dfd > 0.0, dfd, 1.0), 0.0)
    out: NDArray[np.float64] = np.clip(chi, 0.0, np.pi / 2)
    return out


def _geodetic_latitude_low(beta: NDArray[np.float64]) -> NDArray[np.float64]:
    """The latitude form of :func:`geodetic_latitude` (exact original code path)."""
    b = np.radians(beta)
    e2, e4, e6 = _E2, _E2**2, _E2**3
    phi = (
        b
        + (e2 / 3.0 + 31.0 * e4 / 180.0 + 517.0 * e6 / 5040.0) * np.sin(2.0 * b)
        + (23.0 * e4 / 360.0 + 251.0 * e6 / 3780.0) * np.sin(4.0 * b)
        + (761.0 * e6 / 45360.0) * np.sin(6.0 * b)
    )
    target = _QP * np.sin(b)
    for _ in range(3):
        s = np.sin(phi)
        c = np.cos(phi)
        # dq/dφ = 2 (1 - e²) cos φ / (1 - e² sin² φ)²
        dq = 2.0 * (1.0 - _E2) * c / (1.0 - _E2 * s * s) ** 2
        step = np.where(np.abs(c) > 1e-12, (target - _q(s)) / np.where(dq == 0, 1.0, dq), 0.0)
        phi = phi + step
    phi = np.clip(phi, -np.pi / 2, np.pi / 2)
    out: NDArray[np.float64] = np.degrees(phi)
    return out


def _lonlat(lonlat: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(lonlat, dtype=np.float64)
    if arr.ndim == 1 and arr.shape == (2,):
        arr = arr.reshape(1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"lon/lat must have shape (n, 2), got {arr.shape}")
    if np.any(np.abs(arr[:, 1]) > 90.0) or np.any(np.abs(arr[:, 0]) > 360.0):
        raise ValueError("longitude must be within [-360, 360] and latitude [-90, 90]")
    return arr


def lonlat_to_unit(lonlat: ArrayLike, *, authalic: bool = True) -> SpherePoints:
    """``(n, 2)`` longitude / geodetic latitude (degrees) -> ``(n, 3)`` unit vectors on the
    authalic sphere (``authalic=False``: the latitude is used as a spherical latitude)."""
    ll = _lonlat(lonlat)
    lam = np.radians(ll[:, 0])
    lat = authalic_latitude(ll[:, 1]) if authalic else ll[:, 1]
    beta = np.radians(lat)
    cb = np.cos(beta)
    out: SpherePoints = np.column_stack([cb * np.cos(lam), cb * np.sin(lam), np.sin(beta)])
    return out


def unit_to_lonlat(points: ArrayLike, *, authalic: bool = True) -> NDArray[np.float64]:
    """Inverse of :func:`lonlat_to_unit`: ``(n, 3)`` vectors (normalised here) ->
    ``(n, 2)`` longitude in ``(-180, 180]`` and geodetic latitude (degrees)."""
    u = as_sphere_points(points, normalise=True)
    lon = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
    beta = np.degrees(np.arctan2(u[:, 2], np.hypot(u[:, 0], u[:, 1])))
    lat = geodetic_latitude(beta) if authalic else beta
    out: NDArray[np.float64] = np.column_stack([lon, lat])
    return out


def as_sphere_points(points: ArrayLike, *, normalise: bool = False) -> SpherePoints:
    """``points`` as a float array ``(n, 3)`` (a single ``(3,)`` point is reshaped).
    ``normalise``: scale every row to unit length (``ValueError`` for a zero vector)."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1 and arr.shape == (3,):
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"sphere points must have shape (n, 3), got {arr.shape}")
    if normalise:
        norm = np.linalg.norm(arr, axis=1)
        if np.any(~np.isfinite(norm)) or np.any(norm == 0):
            raise ValueError("sphere points must be finite non-zero vectors")
        arr = arr / norm[:, None]
    return arr


def central_angle(a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Angle (radians) between unit vectors ``a`` and ``b`` (row by row), accurate for
    small and large angles: ``atan2(|a × b|, a · b)``."""
    u = np.asarray(a, dtype=np.float64)
    v = np.asarray(b, dtype=np.float64)
    out: NDArray[np.float64] = np.arctan2(
        np.linalg.norm(np.cross(u, v), axis=-1), np.einsum("...i,...i->...", u, v)
    )
    return out


def arc_length(a: ArrayLike, b: ArrayLike, radius: float = R_Q) -> NDArray[np.float64]:
    """Great-circle distance (metres) between unit vectors ``a`` and ``b``."""
    out: NDArray[np.float64] = radius * central_angle(a, b)
    return out


def spherical_triangle_area(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> NDArray[np.float64]:
    """Solid angle (steradians; times ``R²`` for m²) of the geodesic triangles ``(a, b, c)``
    (unit vectors, row by row), by Van Oosterom & Strackee (1983):
    ``2 atan2(|a · (b × c)|, 1 + a·b + b·c + c·a)``. Unsigned."""
    u, v, w = (np.asarray(x, dtype=np.float64) for x in (a, b, c))
    det = np.einsum("...i,...i->...", u, np.cross(v, w))
    den = (
        1.0
        + np.einsum("...i,...i->...", u, v)
        + np.einsum("...i,...i->...", v, w)
        + np.einsum("...i,...i->...", w, u)
    )
    out: NDArray[np.float64] = 2.0 * np.arctan2(np.abs(det), den)
    return out


def spherical_polygon_area(rings: ArrayLike) -> NDArray[np.float64]:
    """Solid angles (steradians) of geodesic polygons ``(n, k, 3)`` (``k`` unit-vector
    vertices each, counter-clockwise seen from outside, not closed, smaller than a
    hemisphere): signed fan of triangles from each polygon's normalised vertex mean."""
    r = np.asarray(rings, dtype=np.float64)
    if r.ndim != 3 or r.shape[2] != 3:
        raise ValueError(f"rings must have shape (n, k, 3), got {r.shape}")
    c = r.mean(axis=1)
    c = c / np.linalg.norm(c, axis=1)[:, None]
    nxt = np.roll(r, -1, axis=1)
    cc = np.broadcast_to(c[:, None, :], r.shape)
    tri = spherical_triangle_area(cc, r, nxt)
    sign = np.sign(np.einsum("nki,nki->nk", cc, np.cross(r, nxt)))
    out: NDArray[np.float64] = (sign * tri).sum(axis=1)
    return out
