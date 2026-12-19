"""The ERA5 wind source (``eranshahr.data.sources.era5``): request, size and the
climatology's averaging and grid order, on synthetic years (no download)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eranshahr.data.sources import era5
from eranshahr.ocean.drift import GridField


def test_request_and_size() -> None:
    r = era5.request(1993)
    assert r["year"] == ["1993"]
    assert r["month"] == [f"{m:02d}" for m in range(1, 13)]
    assert r["variable"] == list(era5.ERA5_VARIABLES)
    with pytest.raises(ValueError, match="outside"):
        era5.request(2020)
    est = era5.size_estimate()
    assert est["fields"] == 24 * 12 * 2
    assert est["float32_bytes"] < 5e9  # under the stop line
    assert "10.24381/cds.f17050d7" in era5.ERA5_LICENCE.attribution


def test_climatology_means_and_reorders(tmp_path: Path, monkeypatch: Any) -> None:
    lat = np.array([90.0, 0.0, -90.0])  # southward, as the files
    lon = np.array([0.0, 90.0, 180.0, 270.0])
    for y in era5.ERA5_YEARS:
        era5.year_file(tmp_path, y).write_bytes(b"")

    def fake(path: Path) -> tuple[np.ndarray, ...]:
        y = int(path.stem.rsplit("-", 1)[1])
        u = np.zeros((12, 3, 4)) + (y - 1993) + np.arange(12)[:, None, None] * 100
        u[:, 0, :] += 1000  # north row
        u[:, :, 3] += 10  # 270 E = -90
        return u, -u, lat, lon

    monkeypatch.setattr(era5, "_read_year", fake)
    clim = era5.wind_climatology(tmp_path)
    assert clim["lat"].tolist() == [-90.0, 0.0, 90.0]
    assert clim["lon"].tolist() == [-180.0, -90.0, 0.0, 90.0]
    mean_year = np.mean(np.arange(24))
    assert clim["u"][2, 0, 2] == pytest.approx(mean_year + 200)  # March, south row, 0 E
    assert clim["u"][0, 2, 1] == pytest.approx(mean_year + 1010)  # north row, -90
    assert np.array_equal(clim["v"], -clim["u"])
    # the documented GridField frame puts cell centres on the grid points
    f = GridField(clim["u"][0].astype(float), clim["v"][0].astype(float), -225.0, -135.0, 90.0)
    uu, _ = f(np.array([-90.0]), np.array([90.0]), 0.0)
    assert uu[0] == pytest.approx(mean_year + 1010)


def test_missing_year_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download"):
        era5.wind_climatology(tmp_path)
