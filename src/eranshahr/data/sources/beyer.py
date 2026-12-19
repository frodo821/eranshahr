"""Beyer, Krapp & Manica (2020): Late Quaternary climate, bioclimate and vegetation
(0.5°, 120 ka to the present, 72 time slices).

One netCDF-4 file ``LateQuaternary_Environment.nc`` (figshare 10.6084/m9.figshare.12293345,
version 4; 1,333,236,636 bytes; :data:`BEYER_FILE`) on a 0.5° lon/lat grid of 720 x 300
cells (180°W-180°E, 60°S-90°N; no Antarctica), pinned by size and SHA-256. The time axis
``time`` is in "years since present", -120000 .. 0: every 2,000 years from 120 ka to 22 ka,
every 1,000 years from 21 ka (72 slices). The sea (the land of each slice follows the
Spratt & Lisiecki 2016 sea level on ETOPO1) is missing (``_FillValue``); land ice
(ICE-6G) is biome 28 with NPP and LAI 0. The second file of the record,
``LateQuaternary_MonthlyNPP.nc`` (103,117,712 bytes, :data:`BEYER_NPP_FILE`), is pinned
too but not read here.

Variables (``extract``):

=================  ==========================================================  ============
variable           meaning                                                     units
=================  ==========================================================  ============
``BIO1``           annual mean temperature                                     degC
``BIO12``          annual precipitation (the sum of the monthly values)        mm yr-1
``BIO18``          precipitation of the warmest quarter                        mm quarter-1
``BIO19``          precipitation of the coldest quarter                        mm quarter-1
``npp``            BIOME4 annual net primary production                        g C m-2 yr-1
``lai``            BIOME4 leaf area index                                      1
``biome``          BIOME4 biome (0 water bodies, 1-27 vegetation, 28 land ice)  category
``land_ice``       1 where ``biome`` is 28 (land ice), 0 on other land          1
``land``           1 where the slice has data (land), 0 at sea (from ``BIO1``)  1
=================  ==========================================================  ============

Every product holds all 72 slices on the whole grid (``bbox`` and ``times`` are not used
for selection: the key keeps the whole-grid box and no times). Slice times are
astronomical years ``1950 + years since present`` (:func:`slice_year`): "present" is
taken as 1950 CE, the radiocarbon "BP" convention also used for the sea-level curve
(``docs/sea-level.md`` §1.2); the record does not define it (要確認).

**Time and ice (checked 2026-12-18, ``docs/p7-fix.md`` §2).** The file's ``time`` values
are ascending, -120000 .. 0 "years since present", band by band as read here; the land
ice area of the slices peaks at 26 ka (28.5 M km², north of 60°S) and is smallest in the
late Holocene (3.65 M km²), as the LGM and the present require. The paper (Methods) sets
biome 28 where ICE-6G covers the cell "at the relevant points in time" and does not say
how the ice of the slices before ICE-6G's first frame (26 ka) was made; their ice masks
resemble the deglacial slices of about the same land area (sea level), and the 120 ka
slice has 7.95 M km² of ice, 0.64 M km² of it in Fennoscandia (5-40°E, 55-72°N), under an
interglacial climate (mean BIO1 on those ice cells +0.7 °C). This is in the data, not in
the reading: the Eemian ice of the 120 ka slice is a property of the record.

**Licence**: the figshare API's licence field is empty for every version, but the
DataCite records of the dataset DOI (versions 1-4 and the concept DOI), registered by
figshare, state CC BY 4.0 (checked 2026-12-18). Treated as CC BY 4.0 (attribution); the
empty figshare field is noted (要確認 with the authors if the data are ever
redistributed).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import rasterio

from eranshahr.data.cache import Product
from eranshahr.data.grid import GeoRaster
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import RemoteFile
from eranshahr.data.sources.base import ExtractResult, SourceBase, raster_arrays, read_netcdf

__all__ = [
    "BEYER_BIOME_ICE",
    "BEYER_FILE",
    "BEYER_LICENCE",
    "BEYER_NPP_FILE",
    "BEYER_PRESENT_YEAR",
    "Beyer2020",
    "read_beyer",
    "slice_year",
]

BEYER_FILE: Final = "LateQuaternary_Environment.nc"
BEYER_URL: Final = "https://ndownloader.figshare.com/files/22659026"
BEYER_SIZE: Final = 1_333_236_636
BEYER_SHA256: Final = "7312280854bab9e95f8721c80050c0889b29ad3087a00bd264e7500d33d19857"
BEYER_NPP_FILE: Final = "LateQuaternary_MonthlyNPP.nc"
BEYER_NPP_URL: Final = "https://ndownloader.figshare.com/files/28567032"
BEYER_NPP_SIZE: Final = 103_117_712
BEYER_NPP_SHA256: Final = "b0b9498b26ceee5f08ed6654e47da401eb9b9228d9e6520c8a0b93ca566d020f"
"""Sizes and SHA-256 of the files fetched on 2026-12-18 (figshare v4; their MD5s match the
record's ``computed_md5``)."""
BEYER_PRESENT_YEAR: Final = 1950.0
"""Astronomical year of "present" (time 0 of the file; module docstring)."""
BEYER_BIOME_ICE: Final = 28
"""The BIOME4 class "Land ice"."""

BEYER_LICENCE: Final = Licence(
    spdx="CC-BY-4.0",
    attribution=(
        "Beyer, R. M., Krapp, M. & Manica, A. (2020); data: Beyer, R. (2021), Late "
        "Quaternary climate, bioclimate and vegetation (v4), figshare, "
        "doi:10.6084/m9.figshare.12293345.v4"
    ),
    citation=(
        "Beyer, R. M., Krapp, M. & Manica, A. (2020). High-resolution terrestrial climate, "
        "bioclimate and vegetation for the last 120,000 years. Scientific Data 7, 236. "
        "doi:10.1038/s41597-020-0552-1. Data: figshare, doi:10.6084/m9.figshare.12293345.v4"
    ),
    redistribution=Redistribution.ATTRIBUTION,
    url="https://doi.org/10.6084/m9.figshare.12293345.v4",
    notes=(
        "figshare's licence field is empty; the DataCite records of the DOI (v1-v4, concept) "
        "state CC BY 4.0 (checked 2026-12-18). 要確認 before redistributing."
    ),
)

_UNITS: Final = {
    "BIO1": "degC",
    "BIO12": "kg m-2 yr-1",
    "BIO18": "kg m-2 quarter-1",
    "BIO19": "kg m-2 quarter-1",
    "npp": "g C m-2 yr-1",
    "lai": "1",
    "biome": "category",
    "land_ice": "1",
    "land": "1",
}
_DERIVED: Final = {"land_ice": "biome", "land": "BIO1"}


def slice_year(years_since_present: float) -> float:
    """The astronomical year of a slice at ``years_since_present`` (negative in the past)."""
    return BEYER_PRESENT_YEAR + float(years_since_present)


def read_beyer(path: str | Path, variable: str) -> GeoRaster:
    """All slices of ``variable`` of the file (``land_ice``: from ``biome``; ``land``:
    from ``BIO1``): a :class:`GeoRaster` with rows northward, NaN at sea (``land``: 0),
    times in astronomical years (:func:`slice_year`), increasing."""
    name = _DERIVED.get(variable, variable)
    sub = f'NETCDF:"{path}":{name}'
    with rasterio.open(sub) as ds:
        count = ds.count
        raw = [ds.tags(b).get("NETCDF_DIM_time") for b in range(1, count + 1)]
        dims = ds.tags().get("NETCDF_DIM_EXTRA", "")
    if dims.strip("{}") != "time" or any(r is None for r in raw):
        raise ValueError(f"{path}:{name}: expected one time dimension, got {dims!r}")
    since = np.array([float(r) for r in raw if r is not None])
    order = np.argsort(since, kind="stable")
    if np.any(np.diff(since[order]) <= 0):
        raise ValueError(f"{path}:{name}: repeated slice times")
    grid, values = read_netcdf(
        Path(path), name, (-180.0, -90.0, 180.0, 90.0), list(range(1, count + 1))
    )
    values = values[order]
    if variable == "land_ice":
        ice = np.where(np.isfinite(values), (values == BEYER_BIOME_ICE).astype(np.float32), np.nan)
        values = ice.astype(np.float32)
    elif variable == "land":
        values = np.isfinite(values).astype(np.float32)
    times = [slice_year(s) for s in since[order]]
    return GeoRaster(grid, values, times, _UNITS[variable])


class Beyer2020(SourceBase):
    """The Late Quaternary environment of Beyer et al. (2020) (module docstring)."""

    id = "beyer2020"
    version = "figshare-v4"
    title = "Beyer, Krapp & Manica (2020) Late Quaternary climate, bioclimate and vegetation"
    licence = BEYER_LICENCE
    variables = ("BIO1", "BIO12", "BIO18", "BIO19", "npp", "lai", "biome", "land_ice", "land")

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        main = RemoteFile(BEYER_URL, BEYER_FILE, BEYER_SIZE, BEYER_SHA256)
        if variable is not None:
            return (main,)
        return (main, RemoteFile(BEYER_NPP_URL, BEYER_NPP_FILE, BEYER_NPP_SIZE, BEYER_NPP_SHA256))

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float] = (-180.0, -90.0, 180.0, 90.0),
        times: Sequence[float] | None = None,
    ) -> Product:
        """Every slice of ``variable`` on the whole grid (module docstring)."""
        self.check_variable(variable)
        spec = self.spec(variable, (-180.0, -90.0, 180.0, 90.0), None)

        def compute() -> ExtractResult:
            (path,) = self.require(paths, variable)
            raster = read_beyer(path, variable)
            arrays, attrs = raster_arrays(raster)
            prov = (
                f"Beyer et al. 2020 {variable} ({BEYER_FILE}, figshare v4), "
                f"{len(raster.times or [])} slices, years since present + {BEYER_PRESENT_YEAR:g}"
            )
            return ExtractResult(arrays, prov, (path,), attrs)

        return self.cached(paths, spec, compute)
