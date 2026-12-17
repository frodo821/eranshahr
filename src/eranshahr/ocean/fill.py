"""Reference flow on an era's sea: keep, fill or leave undetermined
(``docs/ocean-currents.md`` §3 ②).

Given the fine cells' sampled reference (``u``, ``v``, ``valid``), the modern sea mask
and a :class:`~eranshahr.ocean.watergrid.WaterGrid` of the era's sea, every water cell
gets a class (:class:`Q0Class`):

- ``REFERENCE``: sea now and in the era, with a valid reference value (kept as it is);
- ``MISSING``: sea now and in the era, but the reference has no value there (e.g. the
  source model's coarser coast);
- ``NEW_SEA``: sea in the era but land (or lake) now: the modern reference does not
  apply directly;
- ``UNRESOLVED`` (未判定): in a water body with no reference value at all;
- ``LAND``.

Filling is a harmonic extension over **shared sea faces only**: on the graph of water
components joined by their openings (weights ``W_ij / d_ij``), components holding valid
cells take the mean of those cells, the others solve the discrete Laplace equation. Each
water body is filled from its own values only, so nothing crosses land; a body with no
value stays ``UNRESOLVED`` (NaN). With ``factor=1`` this is the harmonic extension on the
fine grid itself.

On a sphere the extension acts on 3-D Cartesian vectors: local (east, north) components
are turned into tangent vectors (:func:`east_north_to_xyz`), extended component-wise,
and projected back onto the tangent plane of each filled cell
(:func:`xyz_to_east_north`), so fields across the antimeridian or near a pole are not
mixed in inconsistent local frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from eranshahr.ocean.watergrid import SphericalGeometry, WaterGrid

__all__ = [
    "FilledReference",
    "Q0Class",
    "ReferenceFiller",
    "east_north_to_xyz",
    "fill_reference",
    "xyz_to_east_north",
]

type FloatArray = NDArray[np.float64]


class Q0Class(IntEnum):
    LAND = 0
    REFERENCE = 1
    MISSING = 2
    NEW_SEA = 3
    UNRESOLVED = 4


def _basis(lon: Any, lat: Any) -> tuple[FloatArray, FloatArray]:
    lam = np.radians(np.asarray(lon, dtype=np.float64))
    phi = np.radians(np.asarray(lat, dtype=np.float64))
    east = np.stack([-np.sin(lam), np.cos(lam), np.zeros_like(lam)], axis=-1)
    north = np.stack([-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)], axis=-1)
    return east, north


def east_north_to_xyz(u: Any, v: Any, lon: Any, lat: Any) -> FloatArray:
    """3-D tangent vectors (``(..., 3)``) of local east/north components at lon/lat."""
    east, north = _basis(lon, lat)
    out: FloatArray = (
        np.asarray(u, dtype=np.float64)[..., None] * east
        + np.asarray(v, dtype=np.float64)[..., None] * north
    )
    return out


def xyz_to_east_north(vec: Any, lon: Any, lat: Any) -> tuple[FloatArray, FloatArray]:
    """Projection of 3-D vectors onto the tangent plane at lon/lat: (east, north)."""
    east, north = _basis(lon, lat)
    w = np.asarray(vec, dtype=np.float64)
    return (w * east).sum(axis=-1), (w * north).sum(axis=-1)


@dataclass(frozen=True, slots=True)
class FilledReference:
    """The fine-cell reference flow after keeping/filling and the class of each cell."""

    u: FloatArray
    v: FloatArray
    cls: NDArray[np.int8]

    @property
    def resolved_water(self) -> NDArray[np.bool_]:
        """Water cells with a value (the cells to solve on)."""
        out: NDArray[np.bool_] = (self.cls != Q0Class.LAND) & (self.cls != Q0Class.UNRESOLVED)
        return out

    def area_shares(self, cell_area: FloatArray) -> dict[str, float]:
        """Share of the water area in each class (``cell_area`` per row)."""
        a = np.broadcast_to(np.asarray(cell_area)[:, None], self.cls.shape)
        water = self.cls != Q0Class.LAND
        total = float(a[water].sum())
        return {
            c.name.lower(): float(a[self.cls == c].sum()) / total if total else 0.0
            for c in Q0Class
            if c is not Q0Class.LAND
        }


class ReferenceFiller:
    """The fixed part of :func:`fill_reference` for one grid, set of valid cells and
    modern sea: classes, the known components and the factorised Laplacian of the
    unknown ones. :meth:`fill` then serves every month whose valid cells are the same
    (a reference's land mask does not change with the month)."""

    def __init__(self, grid: WaterGrid, valid: Any, modern_sea: Any | None = None) -> None:
        shape = grid.shape
        water = grid.water
        ok = np.asarray(valid, dtype=bool)
        modern = water if modern_sea is None else np.asarray(modern_sea, dtype=bool)
        if ok.shape != shape or modern.shape != shape:
            raise ValueError(f"valid and modern_sea must have the fine shape {shape}")
        self.grid = grid
        self.keep = (ok & modern & water).ravel()
        comp = grid.component.ravel()
        self._comp = comp
        n = grid.n
        self._count = np.bincount(comp[self.keep], minlength=n).astype(np.float64)
        known = self._count > 0
        bodies = grid.coarse_bodies()
        body_known = np.zeros(int(bodies.max()) + 1 if n else 0, dtype=bool)
        body_known[bodies[known]] = True
        self.resolved = body_known[bodies] if n else np.zeros(0, bool)
        unknown = self.resolved & ~known
        self._kidx = np.flatnonzero(known)
        self._uidx = np.flatnonzero(unknown)
        self._lu: Any = None
        if self._uidx.size:
            op = grid.openings
            wgt = op.width / op.dist
            lap = sp.coo_matrix(
                (
                    np.concatenate([wgt, wgt, -wgt, -wgt]),
                    (
                        np.concatenate([op.i, op.j, op.i, op.j]),
                        np.concatenate([op.i, op.j, op.j, op.i]),
                    ),
                ),
                shape=(n, n),
            ).tocsr()
            rows = lap[self._uidx]
            self._lu = spla.splu(rows[:, self._uidx].tocsc())
            self._a_uk = rows[:, self._kidx]
        self.spherical = isinstance(grid.geometry, SphericalGeometry)
        lon_c, lat_c = grid.geometry.centres(*shape)
        self._lon = np.broadcast_to(lon_c[None, :], shape).ravel()
        self._lat = np.broadcast_to(lat_c[:, None], shape).ravel()
        wf = comp >= 0
        self._res_cell = wf & self.resolved[np.maximum(comp, 0)]
        cls = np.full(comp.size, Q0Class.LAND, dtype=np.int8)
        m = modern.ravel()
        cls[wf & m] = Q0Class.MISSING
        cls[wf & ~m] = Q0Class.NEW_SEA
        cls[self.keep] = Q0Class.REFERENCE
        cls[wf & ~self._res_cell] = Q0Class.UNRESOLVED
        self.cls = cls.reshape(shape)

    def fill(self, u: Any, v: Any) -> FilledReference:
        """Keep the valid values of ``(u, v)`` and fill the rest (module docstring)."""
        shape = self.grid.shape
        uu = np.asarray(u, dtype=np.float64).ravel()
        vv = np.asarray(v, dtype=np.float64).ravel()
        if uu.size != self._comp.size or vv.size != self._comp.size:
            raise ValueError(f"u, v must have the fine shape {shape}")
        k, comp, n = self.keep, self._comp, self.grid.n
        if not (np.isfinite(uu[k]).all() and np.isfinite(vv[k]).all()):
            raise ValueError("a cell marked valid has a non-finite value")
        if self.spherical:
            vals = east_north_to_xyz(uu[k], vv[k], self._lon[k], self._lat[k])
        else:
            vals = np.stack([uu[k], vv[k]], axis=-1)
        cval = np.zeros((n, vals.shape[1]))
        known = self._count > 0
        for d in range(vals.shape[1]):
            cval[:, d] = np.bincount(comp[k], weights=vals[:, d], minlength=n)
        cval[known] /= self._count[known, None]
        if self._lu is not None:
            for d in range(vals.shape[1]):
                cval[self._uidx, d] = self._lu.solve(-(self._a_uk @ cval[self._kidx, d]))
        cc = np.maximum(comp, 0)
        if self.spherical:  # each filled cell: its component's vector on its own plane
            fu, fv = xyz_to_east_north(cval[cc], self._lon, self._lat)
        else:
            fu, fv = cval[cc, 0], cval[cc, 1]
        out_u = np.full(comp.size, np.nan)
        out_v = np.full(comp.size, np.nan)
        r = self._res_cell
        out_u[r] = fu[r]
        out_v[r] = fv[r]
        out_u[k] = uu[k]
        out_v[k] = vv[k]
        return FilledReference(out_u.reshape(shape), out_v.reshape(shape), self.cls.copy())


def fill_reference(
    grid: WaterGrid,
    u: Any,
    v: Any,
    valid: Any,
    modern_sea: Any | None = None,
) -> FilledReference:
    """Keep, fill or leave undetermined the reference on ``grid``'s water (module
    docstring). ``modern_sea`` (fine mask; default: all water is modern sea) limits the
    kept values to the sea common to both times."""
    uu = np.asarray(u, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    if uu.shape != grid.shape or vv.shape != grid.shape:
        raise ValueError(f"u, v must have the fine shape {grid.shape}")
    ok = np.asarray(valid, dtype=bool) & np.isfinite(uu) & np.isfinite(vv)
    return ReferenceFiller(grid, ok, modern_sea).fill(uu, vv)
