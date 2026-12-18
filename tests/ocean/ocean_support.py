"""Shared synthetic cases of the ocean tests (on the pytest ``pythonpath``)."""

from __future__ import annotations

from typing import Any

import numpy as np

from eranshahr.ocean.watergrid import SphericalGeometry


def _islands(shape: tuple[int, int], seed: int, land: float) -> Any:
    rng = np.random.default_rng(seed)
    w = rng.random(shape) > land
    # a few larger blocks so that computation cells split into several components
    for _ in range(12):
        r, c = rng.integers(0, shape[0] - 6), rng.integers(0, shape[1] - 6)
        w[r : r + rng.integers(1, 6), c : c + rng.integers(1, 6)] = False
    return w


def _ref_case(periodic: bool) -> Any:
    """A spherical fine grid (factor 4), its era and modern seas, and a 1/2-resolution
    source with missing cells: kept, missing, new sea and an unresolved island lake."""
    from eranshahr.ocean.reference import MonthlyCurrents

    nxf = 192 if periodic else 96
    d = 360.0 / nxf if periodic else 0.25
    geo = SphericalGeometry(-180.0 if periodic else 30.0, -20.0, d, 0.25)
    shape = (64, nxf)
    era = _islands(shape, 21, 0.15)
    modern = era.copy()
    rng = np.random.default_rng(4)
    modern[rng.random(shape) < 0.08] = False  # new sea of the era
    era[30:40, 40:52] = False
    era[33:37, 44:48] = True  # an enclosed lake: no source value there
    lon_c, lat_c = geo.centres(*shape)
    # source cells of 2 fine cells, centred like a real grid
    slon = lon_c[0] + 0.5 * d + 2 * d * np.arange(nxf // 2) - 0.5 * d
    slat = lat_c[0] + 0.125 + 0.5 * np.arange(32) - 0.125
    u = rng.normal(0.0, 0.4, (2, 32, nxf // 2))
    v = rng.normal(0.0, 0.4, (2, 32, nxf // 2))
    hole = rng.random((32, nxf // 2)) < 0.1
    hole[15:20, 20:26] = True  # covers the lake
    u[:, hole] = np.nan
    v[:, hole] = np.nan
    ref = MonthlyCurrents(slon, slat, (1, 8), u, v, 15.0)
    return geo, shape, era, modern, ref
