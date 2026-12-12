"""HYDE 3.5 (History Database of the Global Environment): population and land use since
10,000 BCE, 5' grid, with lower and upper uncertainty estimates.

**Manual download.** The data package (doi:10.24416/UU01-F45D44, Utrecht University
Yoda) sits behind a bot wall and cannot be fetched by a script: download the netCDF files
in a browser and put them in ``<raw>/hyde35/<variant>/`` (``base``, ``lower``, ``upper``).
A missing file raises :class:`~eranshahr.data.source.ManualDownloadRequired` whose message
gives these instructions.

One netCDF file per variable holds every time step (``population_density.nc``,
``cropland.nc``, ``total_irrigated.nc``) on a 5' lon/lat grid. Time steps are 1000 years
before 0 CE, 100 years from 0 to 1700 CE, then finer. The files encode a year label
``Y`` (negative = BCE, as the files' comment says) as ``(Y - 1) * 365`` days since
1-05-01 in a ``365_day`` calendar; :func:`hyde_year` recovers the label and converts it
to an astronomical year (``-1000`` = 1000 BCE = ``-999``; HYDE's nominal "0 AD" is kept
as ``0``).

Units are converted to the standard layers (:mod:`eranshahr.layers.names`):

- ``population_density``: inhabitants per km² -> persons per m² (x 1e-6);
- ``cropland``, ``total_irrigated``: area per cell (km²) -> fraction of the cell's area
  (dimensionless; divided by the cell's ellipsoidal area), so it integrates to an area.
  Already-fractional data (``1``, ``fraction``, ``%``) are accepted too.

Uncertainty: the ``lower`` and ``upper`` variants bound the estimate. See
:func:`eranshahr.data.layers.blend_layers` for a layer interpolating between them by a
parameter ``q`` in [0, 1], which a scenario can declare uncertain.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.data.cache import Product
from eranshahr.data.grid import GeoRaster, GridSpec, cell_areas
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import ManualDownload
from eranshahr.data.sources.base import (
    ExtractResult,
    SourceBase,
    netcdf_info,
    raster_arrays,
    read_netcdf,
)

__all__ = [
    "HYDE_DOI_URL",
    "HYDE_LICENCE",
    "HYDE_VARIANTS",
    "Hyde35",
    "convert_units",
    "hyde_year",
    "select_times",
]

HYDE_DOI_URL: Final = "https://doi.org/10.24416/UU01-F45D44"
HYDE_VARIANTS: Final = ("base", "lower", "upper")

HYDE_LICENCE: Final = Licence(
    spdx="CC-BY-4.0",
    attribution="HYDE 3.5, Klein Goldewijk et al., Utrecht University / PBL",
    citation=(
        "Klein Goldewijk, K. et al. (2024): HYDE 3.5. Utrecht University, "
        "doi:10.24416/UU01-F45D44; Klein Goldewijk, K., Beusen, A., Doelman, J., "
        "Stehfest, E. (2017): Anthropogenic land use estimates for the Holocene - HYDE 3.2. "
        "Earth System Science Data 9, 927-953, doi:10.5194/essd-9-927-2017"
    ),
    redistribution=Redistribution.ATTRIBUTION,
    url=HYDE_DOI_URL,
)

_FILES: Final = MappingProxyType(
    {
        "population_density": "population_density.nc",
        "cropland": "cropland.nc",
        "total_irrigated": "total_irrigated.nc",
    }
)
_NAMES: Final = MappingProxyType(
    {
        "population_density": ("population_density", "popd", "popdens"),
        "cropland": ("cropland", "cropland_area", "crop"),
        "total_irrigated": ("total_irrigated", "tot_irri", "irrigated"),
    }
)
_TARGET_UNITS: Final = MappingProxyType(
    {"population_density": "m-2", "cropland": "1", "total_irrigated": "1"}
)

_DENSITY_UNITS: Final = {
    "capita_per_km**2": 1e-6,  # HYDE 3.5 netCDF
    "capita per km**2": 1e-6,
    "inhabitants/km2": 1e-6,
    "inhabitants km-2": 1e-6,
    "inhabitants/km^2": 1e-6,
    "inhabitants per km2": 1e-6,
    "persons/km2": 1e-6,
    "people/km2": 1e-6,
    "cap/km2": 1e-6,
    "km-2": 1e-6,
    "1/km2": 1e-6,
    "inhabitants/m2": 1.0,
    "m-2": 1.0,
}
_AREA_UNITS: Final = {"km2", "km^2", "km**2", "km2/gridcell", "km2 per gridcell", "km2/cell"}
_FRACTION_UNITS: Final = {"1": 1.0, "fraction": 1.0, "-": 1.0, "%": 0.01, "percent": 0.01}


def hyde_year(decoded: float) -> float:
    """Astronomical year of a HYDE time step from its decoded CF time (see the module
    docstring): the label is ``floor(decoded)``; BCE labels shift by one."""
    label = math.floor(decoded + 1e-6)
    return float(label + 1 if label < 0 else label)


def convert_units(
    variable: str, values: NDArray[np.float32], units: str, grid: GridSpec
) -> NDArray[np.float32]:
    """HYDE values (``(T, ny, nx)``, rows northward on ``grid``) in their file ``units``
    to the standard units (see the module docstring). Unknown units are a
    ``ValueError`` (never guessed)."""
    u = " ".join(units.strip().lower().split())
    if variable == "population_density":
        if u not in _DENSITY_UNITS:
            raise ValueError(f"HYDE population_density: unsupported units {units!r}")
        return (values.astype(np.float64) * _DENSITY_UNITS[u]).astype(np.float32)
    if u in _AREA_UNITS:
        km2 = cell_areas(grid.south, grid.dlat, grid.ny, grid.dlon) / 1e6
        return (values.astype(np.float64) / km2[None, :, None]).astype(np.float32)
    if u in _FRACTION_UNITS:
        return (values.astype(np.float64) * _FRACTION_UNITS[u]).astype(np.float32)
    raise ValueError(f"HYDE {variable}: unsupported units {units!r}")


def select_times(available: Sequence[float], times: Sequence[float]) -> tuple[int, ...]:
    """Indices of the ``available`` time steps needed for ``times``: every step inside
    ``[min(times), max(times)]`` plus the nearest step before and after it (so values in
    between can be interpolated). ``ValueError`` if the range is not covered."""
    av = np.asarray(available, dtype=np.float64)
    lo, hi = float(min(times)), float(max(times))
    if lo < av.min() or hi > av.max():
        raise ValueError(f"times [{lo}, {hi}] outside the data's [{av.min()}, {av.max()}]")
    first = int(np.flatnonzero(av <= lo).max())
    last = int(np.flatnonzero(av >= hi).min())
    return tuple(range(first, last + 1))


class Hyde35(SourceBase):
    """HYDE 3.5 for one uncertainty ``variant`` (``base``, ``lower`` or ``upper``)."""

    id = "hyde35"
    version = "3.5"
    title = "HYDE 3.5 population and land use (5 arc-minutes)"
    licence = HYDE_LICENCE
    variables = tuple(_FILES)

    def __init__(self, variant: str = "base") -> None:
        if variant not in HYDE_VARIANTS:
            raise ValueError(f"HYDE variant must be one of {HYDE_VARIANTS}, got {variant!r}")
        self.variant = variant
        self.manual: ManualDownload | None = ManualDownload(
            landing_url=HYDE_DOI_URL,
            directory=f"{self.id}/{variant}",
            files=tuple(_FILES.values()),
            instructions=(
                "(Utrecht University Yoda; a browser check blocks scripts.)\n"
                f"Open the data package and its netCDF files for the '{variant}' estimate\n"
                "(base = baseline, lower / upper = the uncertainty bounds), and download\n"
                "the files listed below (population_density.nc at least)."
            ),
        )

    def __repr__(self) -> str:
        return f"Hyde35(variant={self.variant!r})"

    def required_files(
        self, paths: DataPaths, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[Path, ...]:
        variables = self.variables if variable is None else (self.check_variable(variable),)
        return tuple(paths.raw_dir(self.id, self.variant, _FILES[v]) for v in variables)

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
    ) -> Product:
        """Crop ``variable`` of this variant to ``bbox`` for the native time steps needed
        by ``times`` (all steps if ``None``; see :func:`select_times`), in standard
        units."""
        self.check_variable(variable)
        # The key is built from the request alone, so a cached product is found without the
        # raw files (which users may delete after extraction).
        requested = None if times is None else [float(min(times)), float(max(times))]
        spec = self.spec(f"{variable}.{self.variant}", bbox, requested, {"variant": self.variant})

        def compute() -> ExtractResult:
            (path,) = self.require(paths, variable)
            info = netcdf_info(path, _NAMES[variable])
            available = [hyde_year(t) for t in info.times]
            idx = tuple(range(len(available))) if times is None else select_times(available, times)
            years = [hyde_year(info.times[i]) for i in idx]
            grid, values = read_netcdf(path, info.variable, bbox, [i + 1 for i in idx])
            converted = convert_units(variable, values, info.units, grid)
            raster = GeoRaster(grid, converted, years, _TARGET_UNITS[variable])
            arrays, attrs = raster_arrays(raster)
            attrs.update(
                {"variant": self.variant, "file_units": info.units, "file_variable": info.variable}
            )
            prov = (
                f"HYDE {self.version} {self.variant} {variable} ({info.units} -> "
                f"{_TARGET_UNITS[variable]}), years {years[0]:g}..{years[-1]:g}"
            )
            return ExtractResult(arrays, prov, (path,), attrs)

        return self.cached(paths, spec, compute)

    def variants(self) -> Mapping[str, Hyde35]:
        """One source per variant."""
        return {v: Hyde35(v) for v in HYDE_VARIANTS}
