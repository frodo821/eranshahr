"""The correction system built tile by tile equals the whole-grid one, bit for bit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from eranshahr.ocean import PlanarGeometry, build_water_grid
from eranshahr.ocean.tiles import build_coarse_system, correction_matrix
from eranshahr.ocean.watergrid import SphericalGeometry


def _islands(shape: tuple[int, int], seed: int, land: float) -> Any:
    rng = np.random.default_rng(seed)
    w = rng.random(shape) > land
    # a few larger blocks so that computation cells split into several components
    for _ in range(12):
        r, c = rng.integers(0, shape[0] - 6), rng.integers(0, shape[1] - 6)
        w[r : r + rng.integers(1, 6), c : c + rng.integers(1, 6)] = False
    return w


@pytest.mark.parametrize(
    ("geometry", "factor", "tile"),
    [
        (PlanarGeometry(500.0, 700.0), 4, (3, 5)),
        (PlanarGeometry(500.0, 700.0), (2, 3), (4, 4)),
        (PlanarGeometry(500.0, 700.0), 4, (100, 100)),  # one tile
        (SphericalGeometry(100.0, -20.0, 1 / 240, 1 / 240), 4, (2, 7)),
        (SphericalGeometry(100.0, 60.0, 1 / 60, 1 / 60), 8, (3, 3)),
    ],
)
def test_tiled_system_equals_whole_grid(geometry: Any, factor: Any, tile: tuple[int, int]) -> None:
    ky, kx = (factor, factor) if isinstance(factor, int) else factor
    shape = (ky * 13, kx * 17)
    water = _islands(shape, 5, 0.25)
    whole = build_water_grid(water, geometry, factor=factor)

    def read(r0: int, r1: int, c0: int, c1: int) -> Any:
        return water[r0:r1, c0:c1]

    tiled = build_coarse_system(read, shape, geometry, factor, tile)
    assert tiled.n == whole.n
    np.testing.assert_array_equal(tiled.comp_cell, whole.comp_cell)
    np.testing.assert_array_equal(tiled.area, whole.area)
    op = whole.openings
    np.testing.assert_array_equal(tiled.op_i, op.i)
    np.testing.assert_array_equal(tiled.op_j, op.j)
    np.testing.assert_array_equal(tiled.op_axis, op.axis)
    np.testing.assert_array_equal(tiled.op_width, op.width)
    np.testing.assert_array_equal(tiled.op_dist, op.dist)
    a, b = correction_matrix(tiled, 50e3), correction_matrix(whole, 50e3)
    assert (a != b).nnz == 0
    assert tiled.stats["tiles"] == -(-13 // tile[0]) * -(-17 // tile[1])


def test_matrix_matches_the_correction_operator() -> None:
    from eranshahr.ocean import CorrectionOperator

    geo = PlanarGeometry(1_000.0, 1_000.0)
    water = _islands((32, 40), 9, 0.2)
    g = build_water_grid(water, geo, factor=4)
    assert (correction_matrix(g, 20e3) != CorrectionOperator(g, 20e3).matrix).nnz == 0
