"""GLORYS12V1 climatology source and the reference flow sampled for the current
correction (``docs/ocean-currents.md`` §3 ②). The automatic tests use a small synthetic
netCDF file; the ``data``-marked test reads the real Bab el-Mandeb subset."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.io import netcdf_file

from eranshahr.data import DataPaths, ManualDownloadRequired
from eranshahr.data.licence import Redistribution
from eranshahr.data.source import IntegrityError, get_source
from eranshahr.data.sources.glorys import (
    GLORYS_LICENCE,
    GLORYS_SUBSETS,
    Glorys12Climatology,
    cf_month,
    load_currents,
    read_currents,
)
from eranshahr.ocean import (
    Boundary,
    CorrectionOperator,
    MonthlyCurrents,
    SphericalGeometry,
    build_water_grid,
    sample_reference,
)

SCALE = 0.001
FILL = -32767
DEPTHS = [0.494, 5.078, 13.467, 15.810, 29.445]
LON = 41.0 + np.arange(5) / 12
LAT = 11.0 + np.arange(4) / 12
# hours since 1950-01-01 of the first day of each month of 2004, written out of order
HOURS = {
    m: (np.datetime64(f"2004-{m:02d}-01") - np.datetime64("1950-01-01")).astype(int) * 24
    for m in range(1, 13)
}
ORDER = [3, 1, 2, 12, 4, 5, 6, 7, 8, 9, 10, 11]


def _value(var: str, month: int, k: int, j: int, i: int) -> float:
    """Distinct, decodable test values (m/s): sign of vo opposite to uo."""
    base = month * 0.01 + k * 0.1 + j * 0.001 + i * 0.0001
    return base if var == "uo" else -base


def _write(path: Path, *, lat_descending: bool = False) -> None:
    lat = LAT[::-1] if lat_descending else LAT
    with netcdf_file(path, "w") as f:
        f.createDimension("time", 12)
        f.createDimension("depth", len(DEPTHS))
        f.createDimension("latitude", lat.size)
        f.createDimension("longitude", LON.size)
        t = f.createVariable("time", "f8", ("time",))
        t[:] = [HOURS[m] for m in ORDER]
        t.units = b"hours since 1950-01-01"
        t.calendar = b"gregorian"
        t.axis = b"T"
        d = f.createVariable("depth", "f4", ("depth",))
        d[:] = DEPTHS
        d.units = b"m"
        d.positive = b"down"
        d.axis = b"Z"
        y = f.createVariable("latitude", "f4", ("latitude",))
        y[:] = lat
        y.units = b"degrees_north"
        y.standard_name = b"latitude"
        x = f.createVariable("longitude", "f4", ("longitude",))
        x[:] = LON
        x.units = b"degrees_east"
        x.standard_name = b"longitude"
        for var in ("uo", "vo"):
            v = f.createVariable(var, "i2", ("time", "depth", "latitude", "longitude"))
            data = np.empty((12, len(DEPTHS), lat.size, LON.size), dtype=np.int16)
            for ti, m in enumerate(ORDER):
                for k in range(len(DEPTHS)):
                    for jj, la in enumerate(lat):
                        j = int(np.argmin(np.abs(LAT - la)))
                        for i in range(LON.size):
                            data[ti, k, jj, i] = round(_value(var, m, k, j, i) / SCALE)
            data[:, :, :, 0] = FILL  # a land column
            v[:] = data
            v.scale_factor = SCALE
            v.add_offset = 0.0
            v._FillValue = np.int16(FILL)
            v.units = b"m s-1"


@pytest.mark.parametrize("descending", [False, True])
def test_reads_months_by_value_level_and_missing(tmp_path: Path, descending: bool) -> None:
    path = tmp_path / "clim.nc"
    _write(path, lat_descending=descending)
    cur, info = read_currents(path)
    assert cur.months == tuple(range(1, 13))
    assert info["level"] == pytest.approx(15.810, abs=1e-3)  # nearest to 15 m
    assert cur.depth == pytest.approx(15.810, abs=1e-3)
    np.testing.assert_allclose(cur.lon, LON, atol=1e-5)
    np.testing.assert_allclose(cur.lat, LAT, atol=1e-5)  # increasing either way
    assert np.isnan(cur.u[:, :, 0]).all()
    assert np.isnan(cur.v[:, :, 0]).all()
    for m in (1, 12, 7):
        k = cur.index(m)
        assert cur.u[k, 2, 3] == pytest.approx(_value("uo", m, 3, 2, 3), abs=SCALE)
        assert cur.v[k, 2, 3] == pytest.approx(_value("vo", m, 3, 2, 3), abs=SCALE)
    # December is not January: months are mapped by the time values, not their order
    assert cur.u[11, 1, 1] - cur.u[0, 1, 1] == pytest.approx(0.11, abs=2 * SCALE)
    shallow, info2 = read_currents(path, depth=0.0)
    assert info2["level"] == pytest.approx(0.494, abs=1e-3)
    assert shallow.u[0, 2, 3] == pytest.approx(_value("uo", 1, 0, 2, 3), abs=SCALE)


def test_bbox_crop(tmp_path: Path) -> None:
    path = tmp_path / "clim.nc"
    _write(path)
    cur, _info = read_currents(path, bbox=(41.1, 11.05, 41.3, 11.2))
    np.testing.assert_allclose(cur.lon, LON[2:4], atol=1e-5)
    np.testing.assert_allclose(cur.lat, LAT[1:3], atol=1e-5)
    assert cur.u[0, 0, 0] == pytest.approx(_value("uo", 1, 3, 1, 2), abs=SCALE)


def test_cf_month() -> None:
    assert cf_month(473352, "hours since 1950-01-01") == 1
    assert cf_month(481392, "hours since 1950-01-01 00:00:00", "gregorian") == 12
    assert cf_month(31, "days since 2004-01-01") == 2
    with pytest.raises(ValueError, match="calendar"):
        cf_month(0, "days since 2004-01-01", "360_day")


def test_sample_reference_and_solve(tmp_path: Path) -> None:
    path = tmp_path / "clim.nc"
    _write(path)
    cur, _info = read_currents(path)
    fine = 4  # fine cells per source cell
    geo = SphericalGeometry(LON[0] - 1 / 24, LAT[0] - 1 / 24, 1 / 12 / fine, 1 / 12 / fine)
    ny, nx = LAT.size * fine, LON.size * fine
    lon, lat = geo.centres(ny, nx)
    u, v, valid = sample_reference(cur, 7, lon, lat)
    assert valid.shape == (ny, nx)
    assert not valid[:, :fine].any()
    assert valid[:, fine:].all()
    assert u[5, 9] == cur.u[cur.index(7), 1, 2]
    # outside the source grid: invalid
    _u, _v, ok = sample_reference(cur, 7, [30.0], [11.0])
    assert not ok.any()
    # the source's missing column is land here; the rest is solved
    water = valid.copy()
    g = build_water_grid(water, geo, factor=fine, boundary=Boundary())
    c = CorrectionOperator(g, 20_000.0).solve(np.nan_to_num(u), np.nan_to_num(v))
    assert c.relative_residual() < 1e-10
    with pytest.raises(ValueError, match="missing"):
        CorrectionOperator(build_water_grid(np.ones((ny, nx), bool), geo), 2e4).solve(u, v)


def test_monthly_currents_validation() -> None:
    z = np.zeros((2, 2, 3))
    MonthlyCurrents(np.arange(3.0), np.arange(2.0), (1, 2), z, z, 15.0)
    with pytest.raises(ValueError, match="shape"):
        MonthlyCurrents(np.arange(3.0), np.arange(2.0), (1,), z, z, 15.0)
    with pytest.raises(ValueError, match="months"):
        MonthlyCurrents(np.arange(3.0), np.arange(2.0), (1, 1), z, z, 15.0)
    with pytest.raises(ValueError, match="regular"):
        MonthlyCurrents(np.array([0.0, 1.0, 3.0]), np.arange(2.0), (1, 2), z, z, 15.0)


def test_source_contract_and_licence(tmp_path: Path) -> None:
    src = get_source("glorys12")
    assert isinstance(src, Glorys12Climatology)
    assert src.version == "202311"
    assert GLORYS_LICENCE.redistribution is Redistribution.RESTRICTED
    assert "10.48670/moi-00021" in GLORYS_LICENCE.citation
    paths = DataPaths.under(tmp_path)
    with pytest.raises(ManualDownloadRequired) as info:
        src.fetch(paths)
    message = str(info.value)
    assert "copernicusmarine subset" in message
    assert GLORYS_SUBSETS["bab-el-mandeb"].filename in message
    assert "--minimum-depth 0 --maximum-depth 30" in message
    with pytest.raises(ValueError, match="times"):
        src.extract(paths, "currents", (41, 11, 45, 15), times=[1.0])


def test_unmounted_drive_is_reported(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path / "data")
    paths.raw.mkdir(parents=True)
    os.symlink(tmp_path / "no-such-volume" / "glorys12", paths.raw / "glorys12")
    with pytest.raises(FileNotFoundError, match="mounted"):
        Glorys12Climatology().require(paths)


def test_a_different_file_is_refused(tmp_path: Path) -> None:
    src = Glorys12Climatology()
    path = tmp_path / src.subset.filename
    _write(path)
    with pytest.raises(IntegrityError):
        src.check_file(path)


@pytest.mark.data
def test_real_bab_el_mandeb_subset() -> None:
    paths = DataPaths.default()
    src = Glorys12Climatology()
    (path,) = src.required_files(paths)
    if not path.is_file():
        pytest.skip(f"raw file missing (external drive mounted?): {path}")
    cur = load_currents(src.extract(paths, "currents", (41.0, 11.0, 45.0, 15.0)))
    assert cur.months == tuple(range(1, 13))
    assert cur.depth == pytest.approx(15.81, abs=0.01)
    assert cur.u.shape == (12, 49, 49)
    counts = cur.valid_count()
    assert len(set(counts.values())) == 1
    assert 0 < counts[1] < 49 * 49
    # in the strait (43.4 E, 12.6 N) the 15.8 m flow runs into the Red Sea (north-west)
    # in winter and out of it (south-east) in summer
    i = int(np.argmin(np.abs(cur.lon - 43.4)))
    j = int(np.argmin(np.abs(cur.lat - 12.6)))
    into_red_sea = (-cur.u[:, j, i] + cur.v[:, j, i]) / np.sqrt(2)
    assert into_red_sea[cur.index(1)] > 0.2
    assert into_red_sea[cur.index(12)] > 0.2
    assert into_red_sea[cur.index(7)] < -0.2
    assert into_red_sea[cur.index(8)] < -0.2
