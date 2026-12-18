"""Synthetic raw files in the formats of the built-in sources (for tests and examples).

Each writer puts a small file where the corresponding source expects it under
``DataPaths.raw``, in the same format as the real dataset (GeoTIFF, netCDF, zipped
shapefile, GRWL tile arrays), so the whole pipeline (fetch checks, extraction, caching,
projection, river building) runs offline on data whose answers are known.
"""

from __future__ import annotations

import os
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyogrio
import rasterio
import shapely
from numpy.typing import ArrayLike
from rasterio.transform import from_origin
from scipy.io import netcdf_file

from eranshahr.data.cache import write_arrays
from eranshahr.data.paths import DataPaths
from eranshahr.data.sources.beyer import BEYER_FILE
from eranshahr.data.sources.chelsa import ChelsaTrace21k
from eranshahr.data.sources.etopo import Etopo2022
from eranshahr.data.sources.grwl import GRWL_COLUMNS, Grwl, tile_bounds, tiles_for
from eranshahr.data.sources.hydrorivers import HydroRivers
from eranshahr.data.sources.reba import REBA_FILES

__all__ = [
    "SyntheticCity",
    "SyntheticReach",
    "write_beyer",
    "write_chelsa",
    "write_etopo_global",
    "write_etopo_tile",
    "write_geotiff",
    "write_grwl",
    "write_hyde",
    "write_hydrorivers",
    "write_naturalearth",
    "write_naturalearth_lakes",
    "write_reba",
]


def write_geotiff(
    path: str | os.PathLike[str],
    values: ArrayLike,
    *,
    west: float,
    north: float,
    dlon: float,
    dlat: float,
    nodata: float | None = None,
    crs: str = "EPSG:4326",
) -> Path:
    """A one-band float32 lon/lat GeoTIFF; ``values`` north-up ``(ny, nx)``."""
    arr = np.asarray(values, dtype=np.float32)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        target,
        "w",
        driver="GTiff",
        width=arr.shape[1],
        height=arr.shape[0],
        count=1,
        dtype="float32",
        crs=crs,
        transform=from_origin(west, north, dlon, dlat),
        nodata=nodata,
    ) as ds:
        ds.write(arr, 1)
    return target


def write_chelsa(
    paths: DataPaths,
    variable: str,
    time_id: int,
    values: ArrayLike,
    *,
    west: float,
    north: float,
    res: float,
) -> Path:
    """A (regional, not global) CHELSA-TraCE21k file for ``variable`` and ``time_id``."""
    src = ChelsaTrace21k()
    return write_geotiff(
        paths.raw_dir(src.id, src.filename(variable, time_id)),
        values,
        west=west,
        north=north,
        dlon=res,
        dlat=res,
    )


def write_etopo_tile(
    paths: DataPaths, tile: str, values: ArrayLike, *, nodata: float = -99999.0
) -> Path:
    """An ETOPO tile (15 degrees square, any resolution) named like ``N45E030``."""
    arr = np.asarray(values, dtype=np.float32)
    lat_n = int(tile[1:3]) * (1 if tile[0] == "N" else -1)
    lon_w = int(tile[4:7]) * (1 if tile[3] == "E" else -1)
    res = 15.0 / arr.shape[0]
    src = Etopo2022()
    return write_geotiff(
        paths.raw_dir(src.id, src.filename(tile)),
        arr,
        west=lon_w,
        north=lat_n,
        dlon=res,
        dlat=res,
        nodata=nodata,
    )


def write_etopo_global(paths: DataPaths, values: ArrayLike, *, nodata: float = -99999.0) -> Path:
    """The global ETOPO 60" file (any resolution: ``values`` north-up ``(ny, nx)`` over
    -180..180, -90..90)."""
    arr = np.asarray(values, dtype=np.float32)
    src = Etopo2022("60s")
    return write_geotiff(
        paths.raw_dir(src.id, src.filename("")),
        arr,
        west=-180.0,
        north=90.0,
        dlon=360.0 / arr.shape[1],
        dlat=180.0 / arr.shape[0],
        nodata=nodata,
    )


def write_hyde(
    paths: DataPaths,
    variant: str,
    variable: str,
    years: Sequence[float],
    values: ArrayLike,
    *,
    west: float,
    north: float,
    res: float,
    units: str,
    name: str | None = None,
    time_units: str = "years since 0000-01-01 00:00:00",
    fill: float = -9999.0,
    source: str | None = None,
) -> Path:
    """A HYDE-style netCDF (classic format) with one 3-D variable ``(time, lat, lon)``;
    ``values`` ``(T, ny, nx)`` north-up; NaN is written as ``fill``; ``source``: the
    global attribute naming the estimate (``gbc2025_7apr_upper`` in HYDE 3.5)."""
    arr = np.asarray(values, dtype=np.float32)
    nt, ny, nx = arr.shape
    target = paths.raw_dir("hyde35", variant, f"{variable}.nc")
    target.parent.mkdir(parents=True, exist_ok=True)
    f = netcdf_file(target, "w")
    try:
        if source is not None:
            f.source = source
        f.createDimension("time", nt)
        f.createDimension("lat", ny)
        f.createDimension("lon", nx)
        t = f.createVariable("time", "f8", ("time",))
        t[:] = np.asarray(years, dtype=np.float64)
        t.units = time_units
        lat = f.createVariable("lat", "f8", ("lat",))
        lat[:] = north - res * (np.arange(ny) + 0.5)
        lat.units = "degrees_north"
        lon = f.createVariable("lon", "f8", ("lon",))
        lon[:] = west + res * (np.arange(nx) + 0.5)
        lon.units = "degrees_east"
        v = f.createVariable(name or variable, "f4", ("time", "lat", "lon"))
        v[:] = np.where(np.isnan(arr), np.float32(fill), arr)
        v.units = units
        v._FillValue = np.float32(fill)
    finally:
        f.close()
    return target


@dataclass(frozen=True, slots=True)
class SyntheticReach:
    """One HydroRIVERS reach: ``coords`` lon/lat digitised downstream."""

    hyriv_id: int
    next_down: int
    coords: Sequence[tuple[float, float]]
    upland_km2: float
    discharge: float
    order: int = 1
    main_riv: int = 0
    endorheic: int = 0


def _write_zipped_shapefile(
    zip_path: Path, folder: str, layer: str, geoms: Sequence[Any], fields: Mapping[str, Any]
) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        shp = Path(tmp) / f"{layer}.shp"
        names = list(fields)
        geom_type = shapely.get_type_id(geoms[0]) if geoms else 2
        kind = {1: "LineString", 2: "LineString", 3: "Polygon", 5: "MultiLineString"}.get(
            int(geom_type), "Polygon"
        )
        if any(g.geom_type == "MultiPolygon" for g in geoms):
            kind = "MultiPolygon"
        pyogrio.raw.write(
            shp,
            shapely.to_wkb(np.asarray(geoms, dtype=object)),
            [np.asarray(fields[n]) for n in names],
            names,
            driver="ESRI Shapefile",
            geometry_type=kind,
            crs="EPSG:4326",
        )
        with zipfile.ZipFile(zip_path, "w") as zf:
            for part in sorted(Path(tmp).iterdir()):
                zf.write(part, f"{folder}{part.name}")
    return zip_path


def write_hydrorivers(
    paths: DataPaths, reaches: Sequence[SyntheticReach], *, region: str = "eu"
) -> Path:
    """A HydroRIVERS zip (shapefile inside the ``HydroRIVERS_v10_<region>_shp/``
    folder) with the given reaches."""
    src = HydroRivers(region)
    geoms = [shapely.LineString(r.coords) for r in reaches]
    fields = {
        "HYRIV_ID": np.array([r.hyriv_id for r in reaches], dtype=np.int32),
        "NEXT_DOWN": np.array([r.next_down for r in reaches], dtype=np.int32),
        "MAIN_RIV": np.array([r.main_riv for r in reaches], dtype=np.int32),
        "LENGTH_KM": np.array([shapely.LineString(r.coords).length * 100 for r in reaches]),
        "UPLAND_SKM": np.array([r.upland_km2 for r in reaches], dtype=np.float64),
        "DIS_AV_CMS": np.array([r.discharge for r in reaches], dtype=np.float64),
        "ORD_STRA": np.array([r.order for r in reaches], dtype=np.int32),
        "ORD_FLOW": np.array([r.order for r in reaches], dtype=np.int32),
        "ENDORHEIC": np.array([r.endorheic for r in reaches], dtype=np.int32),
    }
    return _write_zipped_shapefile(
        paths.raw_dir(src.id, src.filename),
        f"HydroRIVERS_v10_{region}_shp/",
        f"HydroRIVERS_v10_{region}",
        geoms,
        fields,
    )


def write_naturalearth(
    paths: DataPaths, *, coastline: Sequence[Any], land: Sequence[Any]
) -> tuple[Path, Path]:
    """``ne_10m_coastline.zip`` (lines) and ``ne_10m_land.zip`` (polygons)."""
    out = []
    for layer, geoms in (("coastline", coastline), ("land", land)):
        fields: dict[str, Any] = {"scalerank": np.zeros(len(geoms), dtype=np.int32)}
        out.append(
            _write_zipped_shapefile(
                paths.raw_dir("naturalearth", f"ne_10m_{layer}.zip"),
                "",
                f"ne_10m_{layer}",
                list(geoms),
                fields,
            )
        )
    return out[0], out[1]


def write_naturalearth_lakes(
    paths: DataPaths, lakes: Sequence[Any], featurecla: Sequence[str]
) -> Path:
    """``ne_10m_lakes.zip``: lake polygons with their ``featurecla`` (``"Lake"``,
    ``"Reservoir"``, ...) and ``scalerank`` (the row index)."""
    fields: dict[str, Any] = {
        "featurecla": np.asarray(list(featurecla), dtype=object),
        "scalerank": np.arange(len(lakes), dtype=np.int32),
    }
    return _write_zipped_shapefile(
        paths.raw_dir("naturalearth", "ne_10m_lakes.zip"), "", "ne_10m_lakes", list(lakes), fields
    )


def write_grwl(
    paths: DataPaths,
    bbox: Sequence[float],
    *,
    lon: ArrayLike,
    lat: ArrayLike,
    width_m: ArrayLike,
    lake_flag: ArrayLike | None = None,
) -> tuple[Path, ...]:
    """Fetched GRWL tiles (as ``Grwl.fetch`` stores them) for every tile over ``bbox``,
    holding the given centreline points (tiles without points are written empty)."""
    lo, la, w = (np.asarray(a, dtype=np.float64) for a in (lon, lat, width_m))
    flag = np.zeros(len(lo)) if lake_flag is None else np.asarray(lake_flag, dtype=np.float64)
    src = Grwl()
    out = []
    for tile in tiles_for(bbox):
        x0, y0, x1, y1 = tile_bounds(tile)
        inside = (lo >= x0) & (lo < x1) & (la >= y0) & (la < y1)
        cols = {
            "lon": lo[inside],
            "lat": la[inside],
            "width_m": w[inside],
            "lakeFlag": flag[inside],
            "nchannels": np.ones(int(inside.sum())),
        }
        assert set(cols) == set(GRWL_COLUMNS)
        path = src.tile_path(paths, tile)
        write_arrays(path, cols)
        out.append(path)
    return tuple(out)


@dataclass(frozen=True)
class SyntheticCity:
    """One row of a synthetic Reba et al. file: populations by year column (``"BC_100"``,
    ``"AD_1"``, ...)."""

    name: str
    lon: float
    lat: float
    populations: Mapping[str, float]
    other_names: str = ""
    country: str = "Nowhere"
    certainty: int = 1


def write_reba(paths: DataPaths, dataset: str, cities: Sequence[SyntheticCity]) -> Path:
    """The Reba et al. CSV of ``dataset`` (``"chandler"``, ...) in the real files' form:
    wide year columns in the order first seen, Windows-1252, CRLF line ends, a no-break
    space after each latitude (as in some real rows)."""
    columns: list[str] = []
    for c in cities:
        columns.extend(k for k in c.populations if k not in columns)
    lines = [",".join(["City", "OtherName", "Country", "Latitude", "Longitude", "Certainty"])]
    lines[0] += "".join(f",{k}" for k in columns)
    for c in cities:
        other = f'"{c.other_names}"' if "," in c.other_names else c.other_names
        cells = [c.name, other, c.country, f"{c.lat}\xa0", f"{c.lon}", str(c.certainty)]
        cells += [f"{c.populations[k]:g}" if k in c.populations else "" for k in columns]
        lines.append(",".join(cells))
    path = paths.raw_dir("reba2016", REBA_FILES[dataset].filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("cp1252"))
    return path


def write_beyer(
    paths: DataPaths,
    since: Sequence[float],
    variables: Mapping[str, ArrayLike],
    *,
    res: float = 10.0,
    fill: float = 9.969209968386869e36,
) -> Path:
    """A Beyer et al. (2020)-style netCDF (classic format) on a ``res``-degree grid over
    180°W-180°E, 60°S-90°N: each of ``variables`` (``BIO1``, ``biome``...) is ``(T, ny,
    nx)`` north-up for the slices at ``since`` (years since present); NaN is written as
    ``fill`` (the sea). The latitude axis runs north to south as in the real file."""
    nx, ny = round(360 / res), round(150 / res)
    target = paths.raw_dir("beyer2020", BEYER_FILE)
    target.parent.mkdir(parents=True, exist_ok=True)
    f = netcdf_file(target, "w")
    try:
        f.createDimension("time", len(since))
        f.createDimension("latitude", ny)
        f.createDimension("longitude", nx)
        t = f.createVariable("time", "f8", ("time",))
        t[:] = np.asarray(since, dtype=np.float64)
        t.units = "years since present"
        lat = f.createVariable("latitude", "f8", ("latitude",))
        lat[:] = 90.0 - res * (np.arange(ny) + 0.5)
        lat.units = "degrees_north"
        lon = f.createVariable("longitude", "f8", ("longitude",))
        lon[:] = -180.0 + res * (np.arange(nx) + 0.5)
        lon.units = "degrees_east"
        for name, values in variables.items():
            arr = np.asarray(values, dtype=np.float32)
            if arr.shape != (len(since), ny, nx):
                raise ValueError(f"{name}: expected {(len(since), ny, nx)}, got {arr.shape}")
            v = f.createVariable(name, "f4", ("time", "latitude", "longitude"))
            v[:] = np.where(np.isnan(arr), np.float32(fill), arr)
            v._FillValue = np.float32(fill)
    finally:
        f.close()
    return target
