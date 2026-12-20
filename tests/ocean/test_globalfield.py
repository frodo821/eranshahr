"""The iterative solver, the fine windows of a global solution and the cached global
field (``docs/ocean-currents.md`` §5, the global stage)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse.linalg as spla
from ocean_support import _islands, _ref_case

from eranshahr.data.cache import read_arrays
from eranshahr.data.paths import DataPaths
from eranshahr.ocean import CorrectionOperator, build_water_grid, sample_reference
from eranshahr.ocean.fill import ReferenceFiller
from eranshahr.ocean.globalfield import (
    DirectSolver,
    FieldRunner,
    PCGSolver,
    field_spec,
    global_cache_dir,
    pcg_spec,
    window_flow,
)
from eranshahr.ocean.iterative import (
    JacobiPreconditioner,
    TwoLevelPreconditioner,
    aggregates,
    line_matrix,
    pcg,
)
from eranshahr.ocean.tiles import (
    ReferenceSampler,
    TiledReference,
    build_coarse_system,
    build_tiled_system,
    resolved_matrix,
)
from eranshahr.ocean.voyage import CellState, face_flow
from eranshahr.ocean.watergrid import SphericalGeometry


def _polar_system(ell: float) -> tuple[Any, Any, int]:
    """A periodic grid from 60 N to the pole (the polar rows' strong x couplings)."""
    geo = SphericalGeometry(-180.0, 60.0, 1.0, 0.5)
    shape = (60, 360)
    water = _islands(shape, 7, 0.2)
    water[:, :] |= np.arange(60)[:, None] >= 50  # open polar cap
    system = build_coarse_system(
        lambda r0, r1, c0, c1: water[r0:r1, c0:c1], shape, geo, 2, (10, 40), periodic_x=True
    )
    return system, geo, 360 // 2


@pytest.mark.parametrize("ell", [50e3, 500e3])
def test_pcg_matches_the_direct_solver_with_polar_rows(ell: float) -> None:
    system, _geo, ncols = _polar_system(ell)
    mat = resolved_matrix(system, np.ones(system.n, bool), ell).tocsr()
    rng = np.random.default_rng(1)
    b = rng.normal(size=system.n) * 1e12
    x_lu = spla.splu(mat.tocsc()).solve(b)
    agg = aggregates(system.comp_cell, ncols, system.op_i, system.op_j, 4)
    # aggregates never join components that the openings do not join inside a block
    assert agg.max() + 1 >= system.n // 16
    pre = TwoLevelPreconditioner(mat, line_matrix(system, ell), agg)
    res = pcg(mat, b, pre, rtol=1e-12)
    assert res.converged
    assert res.true_rel_residual <= 1e-11
    assert np.abs(res.x - x_lu).max() <= 1e-9 * np.abs(x_lu).max()
    # the two-level preconditioner needs far fewer iterations than diagonal scaling
    jac = pcg(mat, b, JacobiPreconditioner(mat), rtol=1e-12, max_iter=20000)
    assert res.iterations * 5 < jac.iterations
    # deterministic
    again = pcg(mat, b, pre, rtol=1e-12)
    assert np.array_equal(again.x, res.x)


def _whole_and_tiled(ell: float) -> dict[str, Any]:
    geo, shape, era, modern, ref = _ref_case(False)
    lon_c, lat_c = geo.centres(*shape)
    grid = build_water_grid(era, geo, factor=4)
    u1, v1, valid1 = sample_reference(ref, 1, lon_c, lat_c)
    filler = ReferenceFiller(grid, valid1, modern)
    resolved = filler.fill(u1, v1).resolved_water
    g2 = build_water_grid(resolved, geo, factor=4)
    op = CorrectionOperator(g2, ell)
    system, terms = build_tiled_system(
        lambda r0, r1, c0, c1: era[r0:r1, c0:c1],
        lambda r0, r1, c0, c1: modern[r0:r1, c0:c1],
        shape,
        geo,
        4,
        (5, 7),
        ReferenceSampler.of(ref, 1),
    )
    return dict(
        geo=geo, shape=shape, era=era, modern=modern, ref=ref, filler=filler, g2=g2, op=op,
        resolved=resolved, system=system, terms=terms, tr=TiledReference(system, terms),
    )  # fmt: skip


@pytest.mark.parametrize("corrected", [False, True])
def test_window_flow_equals_the_whole_grid_flow(corrected: bool) -> None:
    ell = 120e3
    c = _whole_and_tiled(ell)
    geo, shape, ref, tr, system = c["geo"], c["shape"], c["ref"], c["tr"], c["system"]
    lon_c, lat_c = geo.centres(*shape)
    month = 8
    k = ref.index(month)
    us, vs = ref.u[k].ravel(), ref.v[k].ravel()
    u, v, _ = sample_reference(ref, month, lon_c, lat_c)
    q = c["filler"].fill(u, v)
    u0, v0 = np.nan_to_num(q.u), np.nan_to_num(q.v)
    unres = c["era"] & ~c["resolved"]
    corr = c["op"].solve(u0, v0) if corrected else None
    whole = face_flow(u0, v0, c["resolved"], geo, correction=corr, undetermined=unres)
    cval = tr.fill(us, vs)
    phi = None
    if corrected:
        b = -(ell**2) * tr.coast_sum(us, vs, cval)[tr.resolved]
        phi = np.zeros(system.n)
        phi[tr.resolved] = spla.splu(resolved_matrix(system, tr.resolved, ell)).solve(b)
    for block in ((2, 9, 1, 7), (5, 15, 9, 23), (0, 16, 1, 23)):
        wf = window_flow(
            lambda r0, r1, c0, c1: c["era"][r0:r1, c0:c1],
            lambda r0, r1, c0, c1: c["modern"][r0:r1, c0:c1],
            shape, geo, 4, block, system, tr.resolved, cval, ReferenceSampler.of(ref, 1),
            us, vs, phi=phi, ell=ell if corrected else None,
        )  # fmt: skip
        a0, a1, b0, b1 = wf.fine_block
        np.testing.assert_array_equal(wf.flow.state, whole.state[a0:a1, b0:b1])
        for got, want in (
            (wf.flow.ux, whole.ux[a0:a1, b0 : b1 + 1]),
            (wf.flow.vy, whole.vy[a0 : a1 + 1, b0:b1]),
        ):
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
            ok = ~np.isnan(want)
            assert np.abs(got[ok] - want[ok]).max() <= 1e-9 * np.abs(want[ok]).max()
        assert (wf.flow.state == CellState.UNDETERMINED).any() == (
            whole.state[a0:a1, b0:b1] == CellState.UNDETERMINED
        ).any()
    with pytest.raises(ValueError, match="west/east edge"):
        window_flow(
            lambda r0, r1, c0, c1: c["era"][r0:r1, c0:c1],
            lambda r0, r1, c0, c1: c["modern"][r0:r1, c0:c1],
            shape, geo, 4, (0, 4, 0, 4), system, tr.resolved, cval,
            ReferenceSampler.of(ref, 1), us, vs,
        )  # fmt: skip


def test_window_flow_area_tolerance() -> None:
    """Bit-equal areas by default; ``area_rtol`` accepts last-bit differences only
    (``docs/p7-seafaring.md`` §18.2)."""
    import dataclasses

    c = _whole_and_tiled(120e3)
    geo, shape, ref, tr, system = c["geo"], c["shape"], c["ref"], c["tr"], c["system"]
    us, vs = ref.u[ref.index(8)].ravel(), ref.v[ref.index(8)].ravel()
    cval = tr.fill(us, vs)

    def run(sys: Any, rtol: float | None) -> Any:
        return window_flow(
            lambda r0, r1, c0, c1: c["era"][r0:r1, c0:c1],
            lambda r0, r1, c0, c1: c["modern"][r0:r1, c0:c1],
            shape, geo, 4, (2, 9, 1, 7), sys, tr.resolved, cval,
            ReferenceSampler.of(ref, 1), us, vs, area_rtol=rtol,
        )  # fmt: skip

    base = run(system, None)
    for shift, ok in ((1e-14, True), (1e-9, False)):
        moved = dataclasses.replace(system, area=system.area * (1 + shift))
        with pytest.raises(ValueError, match="areas differ"):
            run(moved, None)
        if ok:
            got = run(moved, 1e-12)
            np.testing.assert_array_equal(got.flow.ux, base.flow.ux)
            np.testing.assert_array_equal(got.flow.vy, base.flow.vy)
        else:
            with pytest.raises(ValueError, match="areas differ"):
                run(moved, 1e-12)


def _runner(tmp: Path, case: dict[str, Any]) -> FieldRunner:
    from eranshahr.data.sources.glorys import GLORYS_LICENCE

    ref = case["ref"]

    def source(m: int) -> tuple[Any, Any]:
        k = ref.index(m)
        return ref.u[k].ravel(), ref.v[k].ravel()

    return FieldRunner(
        cache_dir=tmp,
        inputs={"test": "synthetic"},
        level=0.0,
        factor=4,
        ncols=case["shape"][1] // 4,
        geometry=case["geo"],
        system=case["system"],
        terms=case["terms"],
        source=source,
        licence=GLORYS_LICENCE,
        provenance="test",
    )


def _all_arrays(d: Path) -> dict[str, Any]:
    return {p.name: read_arrays(p) for p in sorted(d.glob("*.npz"))}


@pytest.mark.parametrize("solver", ["direct", "pcg"])
def test_products_do_not_depend_on_month_order_or_cache(tmp_path: Path, solver: str) -> None:
    case = _whole_and_tiled(100e3)
    ncols = case["shape"][1] // 4
    if solver == "direct":
        spec: dict[str, Any] = DirectSolver.spec

        def make(mat: Any, ell: float) -> Any:
            return DirectSolver(mat)
    else:
        spec = pcg_spec(4, 1e-12)

        def make(mat: Any, ell: float) -> Any:
            return PCGSolver(case["system"], case["tr"].resolved, ell, ncols, rtol=1e-12)

    ells = (50e3, 500e3)
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for d in (a, b, c):
        d.mkdir()
    _runner(a, case).run(ells, (1, 8), make, spec)
    _runner(b, case).run(ells[::-1], (8, 1), make, spec)
    # c: some products already cached (copied from a), the rest computed
    first = sorted(a.glob("ocean-global-solution-*.npz"))[0]
    for p in (first, first.with_suffix(".json")):
        shutil.copy(p, c / p.name)
    log = _runner(c, case).run(ells, (1, 8), make, spec)
    assert len(log) == 3  # one of the four solutions was cached
    got_a, got_b, got_c = _all_arrays(a), _all_arrays(b), _all_arrays(c)
    assert set(got_a) == set(got_b) == set(got_c)
    assert len(got_a) == 1 + 2 + 4  # system, 2 references, 4 solutions
    for name, arrs in got_a.items():
        for key, val in arrs.items():
            assert np.array_equal(val, got_b[name][key], equal_nan=True), (name, key)
            assert np.array_equal(val, got_c[name][key], equal_nan=True), (name, key)
    # the stored solution is the whole-grid one
    sol = next(v for k, v in got_a.items() if "solution" in k)
    assert np.isfinite(sol["phi"][case["tr"].resolved]).all()


def test_component_velocity_matches_the_whole_grid() -> None:
    ell = 80e3
    c = _whole_and_tiled(ell)
    geo, shape, ref, tr, system = c["geo"], c["shape"], c["ref"], c["tr"], c["system"]
    lon_c, lat_c = geo.centres(*shape)
    k = ref.index(1)
    us, vs = ref.u[k].ravel(), ref.v[k].ravel()
    u, v, _ = sample_reference(ref, 1, lon_c, lat_c)
    q = c["filler"].fill(u, v)
    corr = c["op"].solve(np.nan_to_num(q.u), np.nan_to_num(q.v))
    gx_w, gy_w = corr.component_gradient()
    cval = tr.fill(us, vs)
    b = -(ell**2) * tr.coast_sum(us, vs, cval)[tr.resolved]
    phi = np.zeros(system.n)
    phi[tr.resolved] = spla.splu(resolved_matrix(system, tr.resolved, ell)).solve(b)
    gx, gy = tr.component_gradient(phi, tr.coast_moments(us, vs, cval))
    scale = np.abs(gx_w).max()
    assert np.abs(gx[tr.resolved] - gx_w).max() <= 1e-9 * scale
    assert np.abs(gy[tr.resolved] - gy_w).max() <= 1e-9 * scale


def test_field_spec_keys_every_input() -> None:
    from eranshahr.data.cache import cache_key

    base = field_spec("solution", {"a": 1}, level=0.0, factor=60, month=1, ell=5e4,
                      solver={"method": "splu"})  # fmt: skip
    variants = [
        field_spec("solution", {"a": 2}, level=0.0, factor=60, month=1, ell=5e4,
                   solver={"method": "splu"}),
        field_spec("solution", {"a": 1}, level=-50.0, factor=60, month=1, ell=5e4,
                   solver={"method": "splu"}),
        field_spec("solution", {"a": 1}, level=0.0, factor=16, month=1, ell=5e4,
                   solver={"method": "splu"}),
        field_spec("solution", {"a": 1}, level=0.0, factor=60, month=2, ell=5e4,
                   solver={"method": "splu"}),
        field_spec("solution", {"a": 1}, level=0.0, factor=60, month=1, ell=2e5,
                   solver={"method": "splu"}),
        field_spec("solution", {"a": 1}, level=0.0, factor=60, month=1, ell=5e4,
                   solver={"method": "pcg"}),
    ]  # fmt: skip
    keys = {cache_key(s) for s in [base, *variants]}
    assert len(keys) == 1 + len(variants)
    with pytest.raises(ValueError, match="month"):
        field_spec("solution", {}, level=0.0, factor=60, month=13, ell=5e4, solver={})
    with pytest.raises(ValueError, match="ell"):
        field_spec("solution", {}, level=0.0, factor=60, month=1, ell=None, solver={})


def test_cache_dir_fails_clearly_without_the_drive(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    with pytest.raises(FileNotFoundError, match="external drive"):
        global_cache_dir(paths)
    paths.cache.mkdir(parents=True)
    (paths.cache / "ocean-global").symlink_to(tmp_path / "not-mounted" / "cache")
    with pytest.raises(FileNotFoundError, match="external drive"):
        global_cache_dir(paths)
    (tmp_path / "not-mounted" / "cache").mkdir(parents=True)
    assert global_cache_dir(paths).is_dir()


def test_window_flow_locates_points_like_the_whole_grid() -> None:
    c = _whole_and_tiled(100e3)
    geo, shape, ref, tr, system = c["geo"], c["shape"], c["ref"], c["tr"], c["system"]
    k = ref.index(1)
    us, vs = ref.u[k].ravel(), ref.v[k].ravel()
    wf = window_flow(
        lambda r0, r1, c0, c1: c["era"][r0:r1, c0:c1],
        lambda r0, r1, c0, c1: c["modern"][r0:r1, c0:c1],
        shape, geo, 4, (5, 12, 3, 20), system, tr.resolved, tr.fill(us, vs),
        ReferenceSampler.of(ref, 1), us, vs,
    )  # fmt: skip
    lon_c, lat_c = geo.centres(*shape)
    a0, _a1, b0, _b1 = wf.fine_block
    r, cc, _s, _t = wf.flow.locate(lon_c[b0 + 3], lat_c[a0 + 5])
    assert (int(r), int(cc)) == (5, 3)
