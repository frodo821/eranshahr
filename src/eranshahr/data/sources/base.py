"""Shared machinery of the built-in data sources: the :class:`SourceBase` class
(fetching, presence checks, the extract-and-cache pattern) and readers for GeoTIFF and
netCDF rasters on lon/lat grids."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import rasterio
import rasterio.windows
from numpy.typing import NDArray

from eranshahr.data.cache import Product, SourceFile, read_product, write_product
from eranshahr.data.grid import GeoRaster, GridSpec, block_mean, check_bbox
from eranshahr.data.licence import Licence
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import ManualDownload, ManualDownloadRequired, RemoteFile, fetch_files
from eranshahr.data.vector import VectorTable

__all__ = [
    "STRIP_CELLS",
    "ExtractResult",
    "NetcdfInfo",
    "SourceBase",
    "decode_times",
    "load_raster",
    "load_vector",
    "netcdf_info",
    "raster_arrays",
    "read_geotiff",
    "read_geotiff_blocks",
    "read_netcdf",
    "window_cells",
]


@dataclass(frozen=True, slots=True)
class ExtractResult:
    """What a source's ``_compute`` returns for :meth:`SourceBase.cached`."""

    arrays: Mapping[str, NDArray[Any]]
    provenance: str
    source_files: tuple[Path, ...]
    attrs: Mapping[str, object] = field(default_factory=dict)


class SourceBase:
    """Implements the :class:`~eranshahr.data.source.DataSource` plumbing; subclasses
    set the class attributes and implement ``remote_files``/``required_files`` and
    ``extract``."""

    id: str = ""
    version: str = ""
    title: str = ""
    licence: Licence
    variables: tuple[str, ...] = ()
    manual: ManualDownload | None = None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(id={self.id!r}, version={self.version!r})"

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        return ()

    def required_files(
        self, paths: DataPaths, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[Path, ...]:
        """Local raw files the selection needs (default: the remote files' targets)."""
        return tuple(paths.raw_dir(self.id, f.filename) for f in self.remote_files(variable, times))

    def check_variable(self, variable: str) -> str:
        if variable not in self.variables:
            raise ValueError(f"{self.id}: unknown variable {variable!r}; have {self.variables}")
        return variable

    def require(
        self, paths: DataPaths, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[Path, ...]:
        """The required raw files, or ``FileNotFoundError`` (``ManualDownloadRequired``
        for manual sources) naming the missing ones and how to get them."""
        files = self.required_files(paths, variable, times)
        missing = [p for p in files if not p.is_file()]
        if missing:
            if self.manual is not None:
                raise ManualDownloadRequired(self.manual, paths, [p.name for p in missing])
            names = ", ".join(str(p) for p in missing)
            raise FileNotFoundError(
                f"{self.id} {self.version}: missing raw file(s) {names}; download them with "
                f"get_source({self.id!r}).fetch(paths, ...)"
            )
        return files

    def fetch(
        self,
        paths: DataPaths,
        variable: str | None = None,
        times: Sequence[float] | None = None,
    ) -> tuple[Path, ...]:
        if self.manual is not None:
            return self.require(paths, variable, times)
        return fetch_files(self.id, self.remote_files(variable, times), paths)

    def spec(
        self,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None,
        options: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """The cache-key inputs of a product."""
        return {
            "source": self.id,
            "version": self.version,
            "variable": variable,
            "bbox": [float(v) for v in check_bbox(bbox)],
            "times": None if times is None else [float(t) for t in times],
            "options": dict(options or {}),
        }

    def cache_name(self, spec: Mapping[str, object]) -> str:
        """The directory under ``cache/`` holding the product of ``spec`` (default: the
        source id). Not part of the key."""
        return self.id

    def cached(
        self,
        paths: DataPaths,
        spec: Mapping[str, object],
        compute: Callable[[], ExtractResult],
    ) -> Product:
        """The cached product for ``spec`` (in ``cache/<cache_name(spec)>``), computing
        and writing it if absent."""
        stem = f"{spec['variable']}"
        cache_dir = paths.cache_dir(self.cache_name(spec))
        found = read_product(cache_dir, stem, spec)
        if found is not None:
            return found
        result = compute()
        root = paths.raw_dir(self.id)
        return write_product(
            cache_dir,
            stem,
            spec,
            result.arrays,
            licence=self.licence,
            provenance=result.provenance,
            source_files=[SourceFile.of(p, root) for p in result.source_files],
            attrs=result.attrs,
        )


# ------------------------------------------------------------------ raster products


def raster_arrays(raster: GeoRaster) -> tuple[dict[str, NDArray[Any]], dict[str, object]]:
    """A :class:`GeoRaster` as cache arrays (``values``, ``times``) and attrs (grid,
    units, static)."""
    g = raster.grid
    arrays: dict[str, NDArray[Any]] = {
        "values": np.asarray(raster.values, dtype=np.float32),
        "times": np.asarray(raster.times if raster.times is not None else [], dtype=np.float64),
    }
    attrs: dict[str, object] = {
        "grid": {
            "west": g.west,
            "south": g.south,
            "dlon": g.dlon,
            "dlat": g.dlat,
            "nx": g.nx,
            "ny": g.ny,
        },
        "units": raster.units,
        "static": raster.times is None,
    }
    return arrays, attrs


def load_raster(product: Product) -> GeoRaster:
    """The :class:`GeoRaster` stored in a raster product."""
    arrays = product.arrays()
    g = product.attrs["grid"]
    grid = GridSpec(
        float(g["west"]),
        float(g["south"]),
        float(g["dlon"]),
        float(g["dlat"]),
        int(g["nx"]),
        int(g["ny"]),
    )
    times = None if product.attrs.get("static") else arrays["times"].tolist()
    return GeoRaster(grid, arrays["values"], times, str(product.attrs.get("units", "")))


def load_vector(product: Product) -> VectorTable:
    """The :class:`VectorTable` stored in a vector product."""
    return VectorTable.from_arrays(product.arrays())


def _grid_of(ds: Any) -> tuple[GridSpec, bool]:
    """The dataset's lon/lat grid and whether its rows run north to south."""
    t = ds.transform
    if t.b != 0 or t.d != 0 or t.a <= 0 or t.e == 0:
        raise ValueError(f"{ds.name}: not an axis-aligned lon/lat grid ({t})")
    crs = ds.crs
    if crs is not None and not crs.is_geographic:
        raise ValueError(f"{ds.name}: expected geographic coordinates, got {crs}")
    if t.e < 0:
        return GridSpec(t.c, t.f + t.e * ds.height, t.a, -t.e, ds.width, ds.height), True
    return GridSpec(t.c, t.f, t.a, t.e, ds.width, ds.height), False


def _read_rows(
    ds: Any,
    grid: GridSpec,
    north_up: bool,
    pieces: Sequence[tuple[int, int, int, int]],
    rows: tuple[int, int],
    band: int,
) -> NDArray[np.float32]:
    """Grid rows ``rows[0] <= j < rows[1]`` (northward) of ``band`` over the column
    ranges of ``pieces`` (concatenated west to east): nodata as NaN, scale/offset
    applied, rows northward."""
    j0, j1 = rows
    parts = []
    for i0, _pj0, i1, _pj1 in pieces:
        row0 = grid.ny - j1 if north_up else j0
        window = rasterio.windows.Window(i0, row0, i1 - i0, j1 - j0)
        data = ds.read(band, window=window, masked=True)
        arr = np.ma.filled(data.astype(np.float32), np.nan)
        nodata = ds.nodatavals[band - 1]
        if nodata is not None and not np.isnan(nodata):
            arr[arr == np.float32(nodata)] = np.nan
        scale = ds.scales[band - 1] if ds.scales else 1.0
        offset = ds.offsets[band - 1] if ds.offsets else 0.0
        if scale != 1.0 or offset != 0.0:
            arr = (arr * scale + offset).astype(np.float32)
        parts.append(arr[::-1] if north_up else arr)
    out: NDArray[np.float32] = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
    return out


def _read_window(
    ds: Any, bbox: Sequence[float], bands: Sequence[int], align: int
) -> tuple[GridSpec, NDArray[np.float32]]:
    """``(grid, values (T, ny, nx) rows northward)`` of the window covering ``bbox``;
    nodata becomes NaN and band scales/offsets are applied. On a grid that goes around
    the globe, a ``bbox`` across the antimeridian is read in two pieces
    (:meth:`~eranshahr.data.grid.GridSpec.windows`)."""
    grid, north_up = _grid_of(ds)
    out_grid, pieces = grid.windows(bbox, align=align)
    j0, j1 = pieces[0][1], pieces[0][3]
    out = np.empty((len(bands), j1 - j0, out_grid.nx), dtype=np.float32)
    for k, band in enumerate(bands):
        out[k] = _read_rows(ds, grid, north_up, pieces, (j0, j1), band)
    return out_grid, out


STRIP_CELLS: Final = 1 << 24
"""Cells read at a time by :func:`read_geotiff_blocks` (16 M: ~64 MB as float32)."""


def window_cells(path: Path, bbox: Sequence[float], *, align: int = 1) -> int:
    """Number of cells of the window of a lon/lat GeoTIFF covering ``bbox``."""
    with rasterio.open(path) as ds:
        grid, _north_up = _grid_of(ds)
    full, _pieces = grid.windows(bbox, align=align)
    return full.nx * full.ny


def read_geotiff_blocks(
    path: Path, bbox: Sequence[float], factor: int, *, band: int = 1
) -> tuple[GridSpec, NDArray[np.float32]]:
    """The window of a lon/lat GeoTIFF band covering ``bbox`` (aligned to ``factor``),
    block-averaged by ``factor`` (:func:`~eranshahr.data.grid.block_mean`: NaN cells
    ignored), read in strips of whole block rows (about :data:`STRIP_CELLS` cells at a
    time) so a global 30" file never sits in memory whole. Gives the same bytes as
    ``GeoRaster(*read_geotiff(path, bbox, align=factor)).aggregate(factor)``."""
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    with rasterio.open(path) as ds:
        grid, north_up = _grid_of(ds)
        full, pieces = grid.windows(bbox, align=factor)
        nyb, nxb = full.ny // factor, full.nx // factor
        if nyb == 0 or nxb == 0:
            raise ValueError(f"window {full.ny}x{full.nx} is smaller than one {factor}-block")
        out = np.empty((nyb, nxb), dtype=np.float32)
        step = max(1, STRIP_CELLS // (full.nx * factor))
        j0 = pieces[0][1]
        for b0 in range(0, nyb, step):
            b1 = min(nyb, b0 + step)
            rows = (j0 + b0 * factor, j0 + b1 * factor)
            strip = _read_rows(ds, grid, north_up, pieces, rows, band)
            out[b0:b1] = block_mean(strip, factor)
    blocks = GridSpec(full.west, full.south, full.dlon * factor, full.dlat * factor, nxb, nyb)
    return blocks, out


def read_geotiff(
    path: Path, bbox: Sequence[float], *, align: int = 1, band: int = 1
) -> tuple[GridSpec, NDArray[np.float32]]:
    """The window of a lon/lat GeoTIFF band covering ``bbox`` (rows northward, NaN for
    nodata, scale/offset applied): ``(grid, values (ny, nx))``."""
    with rasterio.open(path) as ds:
        grid, values = _read_window(ds, bbox, [band], align)
    return grid, values[0]


_YEAR_LENGTH: Final = {
    "365_day": 365.0,
    "noleap": 365.0,
    "366_day": 366.0,
    "all_leap": 366.0,
    "360_day": 360.0,
}

_TIME_UNITS = re.compile(r"^\s*(\w+)\s+since\s+(-?\d+)(?:-(\d+)-(\d+))?", re.IGNORECASE)


def decode_times(values: Sequence[float], units: str, calendar: str = "standard") -> list[float]:
    """CF-style time coordinate values to astronomical years.

    ``"years since Y[-M-D...]"`` (also ``common_years``): ``Y + value`` (calendar
    details ignored: data are annual). ``"days since Y-M-D"``: ``Y + (M-1)/12 + (D-1)/L +
    value / L`` where ``L`` is the year length of the CF ``calendar`` (365 for
    ``365_day``/``noleap``, 366 for ``366_day``/``all_leap``, 360 for ``360_day``, else
    365.2425), so long axes do not drift (HYDE uses ``365_day`` over 12,000 years).
    No ``since`` (``"year"``, ``"years"``, empty): the values are
    years already. Year numbers are taken as astronomical (year 0 exists).
    """
    vals = [float(v) for v in values]
    unit = units.strip()
    m = _TIME_UNITS.match(unit)
    if m is None:
        if unit.lower() in ("", "year", "years", "yr", "a", "year ce", "years ce"):
            return vals
        raise ValueError(f"unsupported time units {units!r}")
    kind, year = m.group(1).lower(), float(m.group(2))
    month = float(m.group(3)) if m.group(3) else 1.0
    day = float(m.group(4)) if m.group(4) else 1.0
    if kind in ("year", "years", "common_year", "common_years", "yr"):
        return [year + v for v in vals]
    if kind in ("day", "days"):
        length = _YEAR_LENGTH.get(calendar.strip().lower(), 365.2425)
        start = year + (month - 1) / 12 + (day - 1) / length
        return [start + v / length for v in vals]
    raise ValueError(f"unsupported time units {units!r}")


@dataclass(frozen=True, slots=True)
class NetcdfInfo:
    """What :func:`netcdf_info` finds about one variable of a netCDF file."""

    variable: str
    times: tuple[float, ...]
    units: str
    time_units: str


def netcdf_info(path: Path, candidates: Sequence[str]) -> NetcdfInfo:
    """Find the first of ``candidates`` (variable names) in a netCDF file (or its only
    3-D variable) and its time axis (astronomical years) and units."""
    name = _netcdf_variable(path, candidates)
    with rasterio.open(f'NETCDF:"{path}":{name}') as ds:
        tags = ds.tags()
        raw = [ds.tags(b).get("NETCDF_DIM_time") for b in range(1, ds.count + 1)]
        units = tags.get(f"{name}#units", "")
    time_units = tags.get("time#units", "")
    calendar = tags.get("time#calendar", "standard")
    if any(r is None for r in raw):
        times: list[float] = [0.0] if len(raw) == 1 else []
        if not times:
            raise ValueError(f"{path}:{name}: no time dimension")
    else:
        times = decode_times([float(r) for r in raw if r is not None], time_units, calendar)
    return NetcdfInfo(name, tuple(times), units, time_units)


def _netcdf_variable(path: Path, candidates: Sequence[str]) -> str:
    with rasterio.open(path) as ds:
        subs = list(ds.subdatasets)
        if not subs:  # a file with a single variable opens directly
            tags = ds.tags(1)
            only = tags.get("NETCDF_VARNAME")
            if only is None:
                raise ValueError(f"{path}: not a netCDF file with variables")
            return str(only)
    names = [s.rsplit(":", 1)[-1] for s in subs]
    for cand in candidates:
        if cand in names:
            return cand
    if len(names) == 1:
        return str(names[0])
    raise ValueError(f"{path}: none of {list(candidates)} among variables {names}")


def read_netcdf(
    path: Path, variable: str, bbox: Sequence[float], bands: Sequence[int]
) -> tuple[GridSpec, NDArray[np.float32]]:
    """Window of ``variable`` covering ``bbox`` for the 1-based ``bands`` (time steps):
    ``(grid, values (T, ny, nx) rows northward)``. The file must be on a lon/lat grid
    (a missing CRS is taken as lon/lat)."""
    with rasterio.open(f'NETCDF:"{path}":{variable}') as ds:
        return _read_window(ds, bbox, bands, 1)
