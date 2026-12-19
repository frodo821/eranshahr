"""ERA5 monthly-mean 10 m winds (Copernicus Climate Change Service), the wind of the drift
tracker's windage (``docs/p7-seafaring.md`` §10.4).

Dataset ``reanalysis-era5-single-levels-monthly-means`` of the C3S Climate Data Store,
product type ``monthly_averaged_reanalysis``, variables ``10m_u_component_of_wind`` and
``10m_v_component_of_wind`` (m/s, east and north), 0.25° global, **1993-01 to 2016-12**
(the GLORYS12V1 climatology period of the currents). One netCDF file per year
(:func:`year_file`), downloaded with ``cdsapi`` by ``scripts/era5_winds.py``; the API key
lives in the owner's ``~/.cdsapirc`` and is never read, printed or stored by this code.

**The climatology** (:func:`wind_climatology`): for each calendar month the mean of its
24 monthly means, on the file's grid (rows reordered northward, longitudes shifted to
start at -180), as ``u``, ``v`` ``(12, 721, 1440)`` float32 cell-centre values; the
cell centres are at ``-180 + 0.25 k`` (longitude) and ``-90 + 0.25 r`` (latitude), i.e.
a :class:`~eranshahr.ocean.drift.GridField` with ``west = -180.125``, ``south =
-90.125`` and ``d = 0.25``. The leeway of a floating object is linear in the wind, so the
monthly-mean drift is ``alpha`` times the monthly-mean wind; the day-to-day spread is not
represented (``K`` stands for it).

Licence: Copernicus products are free to use; the owner decided (2026-12-18) to treat them
as carrying no restriction beyond attribution. Attribution (:data:`ERA5_LICENCE`): the
credit line, the dataset DOI and Hersbach et al. (2020). Raw and derived data stay out of
git (repository rule).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.data.licence import Licence, Redistribution

__all__ = [
    "ERA5_CREDIT",
    "ERA5_DATASET",
    "ERA5_DOI_URL",
    "ERA5_LICENCE",
    "ERA5_VARIABLES",
    "ERA5_YEARS",
    "request",
    "size_estimate",
    "wind_climatology",
    "year_file",
]

ERA5_DATASET: Final = "reanalysis-era5-single-levels-monthly-means"
ERA5_VARIABLES: Final = ("10m_u_component_of_wind", "10m_v_component_of_wind")
ERA5_YEARS: Final = tuple(range(1993, 2017))
ERA5_DOI_URL: Final = "https://doi.org/10.24381/cds.f17050d7"
ERA5_CREDIT: Final = "Contains modified Copernicus Climate Change Service information [1993-2016]"
ERA5_LICENCE: Final = Licence(
    spdx="LicenseRef-Copernicus-C3S",
    attribution=f"{ERA5_CREDIT}; {ERA5_DOI_URL}",
    citation=(
        "Hersbach, H., et al. (2019): ERA5 monthly averaged data on single levels from 1940 "
        "to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS), "
        "doi:10.24381/cds.f17050d7. Hersbach, H., et al. (2020): The ERA5 global "
        "reanalysis. Q. J. R. Meteorol. Soc. 146:1999-2049, doi:10.1002/qj.3803"
    ),
    redistribution=Redistribution.ATTRIBUTION,
    url="https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means",
    notes=(
        "Treated as carrying no restriction beyond attribution (owner's decision, "
        "2026-12-18). The exact wording of the credit line follows the Copernicus licence "
        "as recalled, not read here (要確認). Data stay out of git."
    ),
)


def request(year: int) -> dict[str, Any]:
    """The CDS API request of one year (12 monthly means, both components)."""
    if year not in ERA5_YEARS:
        raise ValueError(f"year {year} is outside {ERA5_YEARS[0]}-{ERA5_YEARS[-1]}")
    return {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": list(ERA5_VARIABLES),
        "year": [str(year)],
        "month": [f"{m:02d}" for m in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def year_file(directory: Path, year: int) -> Path:
    return directory / f"era5-monthly-10m-wind-{year}.nc"


def size_estimate() -> dict[str, float]:
    """The uncompressed size (bytes) of the 24 years as float32 (an upper estimate of the
    download: the CDS netCDF files are compressed)."""
    cells = 1440 * 721
    fields = len(ERA5_YEARS) * 12 * len(ERA5_VARIABLES)
    return {"fields": float(fields), "float32_bytes": float(cells * 4 * fields)}


def _read_year(
    path: Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[Any], NDArray[Any]]:
    """``u10``, ``v10`` ``(12, ny, nx)`` and the latitudes and longitudes of one file."""
    import rasterio

    out: dict[str, NDArray[np.float64]] = {}
    lat = lon = None
    for var in ("u10", "v10"):
        with rasterio.open(f'netcdf:"{path}":{var}') as ds:
            a = ds.read().astype(np.float64)
            scale = ds.scales[0] if ds.scales else 1.0
            offset = ds.offsets[0] if ds.offsets else 0.0
            nd = ds.nodata
            if nd is not None:
                a = np.where(a == nd, np.nan, a)
            a = a * scale + offset
            t = ds.transform
            lon = t.c + (np.arange(ds.width) + 0.5) * t.a
            lat = t.f + (np.arange(ds.height) + 0.5) * t.e
        if a.shape[0] != 12:
            raise ValueError(f"{path}: {a.shape[0]} months of {var}, expected 12")
        out[var] = a
    if lat is None or lon is None:
        raise ValueError(f"{path}: no grid")
    return out["u10"], out["v10"], lat, lon


def wind_climatology(directory: Path) -> dict[str, NDArray[np.float32]]:
    """The 12-month climatology of the downloaded years (module docstring)."""
    su = sv = None
    lat0 = lon0 = None
    for y in ERA5_YEARS:
        path = year_file(directory, y)
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing (scripts/era5_winds.py download)")
        u, v, lat, lon = _read_year(path)
        if lat0 is None:
            lat0, lon0 = lat, lon
        elif lon0 is None or not (np.allclose(lat, lat0) and np.allclose(lon, lon0)):
            raise ValueError(f"{path}: grid differs from the first year's")
        su = u if su is None else su + u
        sv = v if sv is None else sv + v
    if su is None or sv is None or lat0 is None or lon0 is None:
        raise ValueError("no years read")
    n = float(len(ERA5_YEARS))
    u, v = su / n, sv / n
    # rows northward; longitudes from -180
    rows = np.argsort(lat0)
    lon_w = ((lon0 + 180.0) % 360.0) - 180.0
    cols = np.argsort(lon_w, kind="stable")
    u = u[:, rows][:, :, cols]
    v = v[:, rows][:, :, cols]
    return {
        "u": u.astype(np.float32),
        "v": v.astype(np.float32),
        "lat": lat0[rows].astype(np.float64).astype(np.float32),
        "lon": lon_w[cols].astype(np.float32),
    }
