"""The correction system built tile by tile equals the whole-grid one, bit for bit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse.linalg as spla
from ocean_support import _islands, _ref_case

from eranshahr.ocean import PlanarGeometry, build_water_grid
from eranshahr.ocean.tiles import build_coarse_system, correction_matrix
from eranshahr.ocean.watergrid import SphericalGeometry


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


# --- periodic grids, the sea domain and the reference terms in tiles ---


def test_periodic_tiled_system_equals_whole_grid() -> None:
    from eranshahr.ocean import Boundary

    geo = SphericalGeometry(-180.0, -30.0, 2.0, 2.0)  # 180 columns: the whole circle
    shape = (4 * 7, 180)
    water = _islands(shape, 11, 0.3)
    water[:, 0] = water[:, -1] = True  # channels across the antimeridian
    whole = build_water_grid(water, geo, factor=4, boundary=Boundary(periodic_x=True))
    for tile in ((3, 10), (7, 45), (2, 7)):
        tiled = build_coarse_system(
            lambda r0, r1, c0, c1: water[r0:r1, c0:c1], shape, geo, 4, tile, periodic_x=True
        )
        assert tiled.n == whole.n
        np.testing.assert_array_equal(tiled.area, whole.area)
        np.testing.assert_array_equal(tiled.op_i, whole.openings.i)
        np.testing.assert_array_equal(tiled.op_j, whole.openings.j)
        np.testing.assert_array_equal(tiled.op_width, whole.openings.width)
        np.testing.assert_array_equal(tiled.op_dist, whole.openings.dist)
        assert (correction_matrix(tiled, 3e5) != correction_matrix(whole, 3e5)).nnz == 0
    # openings across the antimeridian exist (minus side: the last computation column)
    nxc = 180 // 4
    assert ((whole.comp_cell[whole.openings.i] % nxc == nxc - 1)
            & (whole.comp_cell[whole.openings.j] % nxc == 0)).any()  # fmt: skip


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("tile", [(7, 9), (16, 5), (100, 100)])
def test_tiled_sea_domain_equals_whole(periodic: bool, tile: tuple[int, int]) -> None:
    from eranshahr.data.grid import GridSpec
    from eranshahr.ocean.domain import sea_domain
    from eranshahr.ocean.tiles import tiled_sea_domain

    rng = np.random.default_rng(3)
    z = rng.normal(0.0, 1.0, (40, 60))
    z = (z + np.roll(z, 1, 0) + np.roll(z, 1, 1)) / 3  # some structure
    grid = GridSpec(0.0, 0.0, 1.0, 1.0, 60, 40)
    level = float(np.quantile(z, 0.55))
    below = np.isfinite(z) & (z < level)
    import scipy.ndimage as ndi

    lab, _n = ndi.label(below)
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    sr, sc = (int(x[0]) for x in np.nonzero(lab == big))
    whole = sea_domain(grid, z, level, (sc + 0.5, sr + 0.5), periodic_x=periodic).sea
    tiled = tiled_sea_domain(
        lambda r0, r1, c0, c1: below[r0:r1, c0:c1], (40, 60), (sr, sc), tile, periodic_x=periodic
    )
    np.testing.assert_array_equal(tiled, whole)
    assert whole.sum() > 200
    assert (below & ~whole).sum() > 50  # a real test: lakes exist


@pytest.mark.parametrize("periodic", [False, True])
def test_tiled_reference_and_coast_terms_match_whole(periodic: bool) -> None:
    from eranshahr.ocean import Boundary, CorrectionOperator, sample_reference
    from eranshahr.ocean.fill import Q0Class, ReferenceFiller, xyz_to_east_north
    from eranshahr.ocean.tiles import (
        ReferenceSampler,
        TiledReference,
        build_tiled_system,
        resolved_matrix,
    )

    geo, shape, era, modern, ref = _ref_case(periodic)
    bnd = Boundary(periodic_x=periodic)
    lon_c, lat_c = geo.centres(*shape)
    grid = build_water_grid(era, geo, factor=4, boundary=bnd)
    u1, v1, valid1 = sample_reference(ref, 1, lon_c, lat_c)
    filler = ReferenceFiller(grid, valid1, modern)
    first = filler.fill(u1, v1)
    resolved = first.resolved_water
    assert (first.cls == Q0Class.UNRESOLVED).any()
    assert (first.cls == Q0Class.NEW_SEA).any()
    assert (first.cls == Q0Class.MISSING).any()
    g2 = build_water_grid(resolved, geo, factor=4, boundary=bnd)
    system, terms = build_tiled_system(
        lambda r0, r1, c0, c1: era[r0:r1, c0:c1],
        lambda r0, r1, c0, c1: modern[r0:r1, c0:c1],
        shape,
        geo,
        4,
        (5, 7),
        ReferenceSampler.of(ref, 1),
        periodic_x=periodic,
    )
    tr = TiledReference(system, terms)
    assert tr.resolved.sum() == g2.n
    ell = 150e3
    m_whole = CorrectionOperator(g2, ell)
    assert (resolved_matrix(system, tr.resolved, ell) != m_whole.matrix).nnz == 0
    for month in (1, 8):
        k = ref.index(month)
        u, v, _ = sample_reference(ref, month, lon_c, lat_c)
        q = filler.fill(u, v)
        # the fill: every filled fine cell is its component's vector on its own plane
        cval = tr.fill(ref.u[k].ravel(), ref.v[k].ravel())
        comp = grid.component
        filled = resolved & (first.cls != Q0Class.REFERENCE)
        fu, fv = xyz_to_east_north(
            cval[comp[filled]],
            np.broadcast_to(lon_c[None, :], shape)[filled],
            np.broadcast_to(lat_c[:, None], shape)[filled],
        )
        np.testing.assert_allclose(fu, q.u[filled], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(fv, q.v[filled], rtol=1e-12, atol=1e-14)
        # the right-hand side and the solution
        u0, v0 = np.nan_to_num(q.u), np.nan_to_num(q.v)
        b_whole = m_whole.rhs(u0, v0)
        b_tiled = -(ell**2) * tr.coast_sum(ref.u[k].ravel(), ref.v[k].ravel(), cval)[tr.resolved]
        scale = np.abs(b_whole).max()
        assert np.abs(b_tiled - b_whole).max() <= 1e-12 * scale
        phi_whole = m_whole.solve(u0, v0).phi
        phi_tiled = spla.splu(resolved_matrix(system, tr.resolved, ell)).solve(b_tiled)
        assert np.abs(phi_tiled - phi_whole).max() <= 1e-10 * np.abs(phi_whole).max()
        # the component gradient (coast moments + openings) matches the whole grid's
        corr = m_whole.solve(u0, v0)
        gx_w, gy_w = corr.component_gradient()
        phi_full = np.zeros(system.n)
        phi_full[tr.resolved] = phi_tiled
        mom = tr.coast_moments(ref.u[k].ravel(), ref.v[k].ravel(), cval)
        gx_t, gy_t = tr.component_gradient(phi_full, mom)
        gscale = max(np.abs(gx_w).max(), np.abs(gy_w).max())
        assert gscale > 0
        assert np.abs(gx_t[tr.resolved] - gx_w).max() <= 1e-9 * gscale
        assert np.abs(gy_t[tr.resolved] - gy_w).max() <= 1e-9 * gscale


@pytest.mark.parametrize("periodic", [False, True])
def test_assembly_from_files_equals_in_memory(periodic: bool, tmp_path: Any) -> None:
    import json

    from eranshahr.ocean.tiles import (
        ReferenceSampler,
        _blocks,
        assemble,
        assemble_files,
        build_tile_part,
        merge_parts,
    )

    geo, shape, era, modern, ref = _ref_case(periodic)
    blocks = _blocks(shape, 4, (5, 7))
    parts = [
        build_tile_part(
            lambda r0, r1, c0, c1: era[r0:r1, c0:c1], shape, geo, 4, b, periodic_x=periodic,
            read_modern=lambda r0, r1, c0, c1: modern[r0:r1, c0:c1],
            reference=ReferenceSampler.of(ref, 1),
        )
        for b in blocks
    ]  # fmt: skip
    system, terms = assemble(parts, shape, 4)
    files = []
    for k in range(0, len(parts), 3):  # several parts per file, as the global run
        arrays = merge_parts(parts[k : k + 3])
        f = tmp_path / f"p{k:03d}.npz"
        save: Any = np.savez
        save(f, **arrays)
        f.with_suffix(".json").write_text(
            json.dumps({"sizes": {n: int(v.shape[0]) for n, v in arrays.items()}})
        )
        files.append(f)
    s2, t2 = assemble_files(files, shape, 4)
    assert terms is not None
    for name in ("comp_cell", "area", "op_i", "op_j", "op_axis", "op_width", "op_dist"):
        np.testing.assert_array_equal(getattr(s2, name), getattr(system, name))
    for name in terms.__dataclass_fields__:
        a, b = getattr(t2, name), getattr(terms, name)
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=0, err_msg=name)
