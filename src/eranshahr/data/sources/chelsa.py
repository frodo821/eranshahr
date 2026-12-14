"""CHELSA-TraCE21k v1.0: downscaled palaeoclimate (30", centennial means, 21 ka to now).

Files: ``CHELSA_TraCE21k_<var>_<timeID>_V1.0.tif``, global GeoTIFFs on EPSG:4326 at 30",
float32, no scale/offset; climate is filled over the sea (no nodata). Variables used:
``bio01`` (annual mean temperature, °C), ``bio12`` (annual precipitation, mm/yr, the
same number as kg m⁻² yr⁻¹) and (G2, ``docs/global.md`` §4.2: to tell summer rains from
winter rains) ``bio18`` and ``bio19``, the precipitation of the warmest and of the
coldest quarter (mm per quarter, kg m⁻² per quarter).

Time: ``timeID`` ``n`` is the mean of the century of astronomical years
``100(n-1) .. 100(n-1)+99`` (:func:`time_id`: ``n = floor(Y / 100) + 1``; ID 0 is
-100..-1 and negative IDs continue backwards; ID 20 is 1900-1990). A slice is dated at
the century's middle, ``100(n-1) + 50`` (:func:`snapshot_year`; 1945 for ID 20).

Download: whole global files (bio01 ~536 MB, bio12 ~402 MB, bio18 ~208 MB, bio19
~179 MB each) into ``<raw>/chelsa/``, then ``extract`` crops a window (optionally
block-averaged) and caches it. A window of more than :data:`BLOCK_READ_CELLS` cells (the
globe: 43200 x 20880 = 9e8) is read in strips of block rows and averaged strip by strip
(``aggregate=10`` gives the global 5' product, ``docs/global.md`` §3.1), so the whole
file is never in memory; smaller (regional) windows are read whole as before.

Licence: the EnviDat record states CC BY-SA 4.0 in its licence field but CC BY 2.0 in
its description; we treat it as CC-BY-SA-4.0 (the more restrictive) for anything we
redistribute and note the ambiguity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np

from eranshahr.data.cache import Product
from eranshahr.data.grid import GeoRaster
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import RemoteFile
from eranshahr.data.sources.base import (
    ExtractResult,
    SourceBase,
    raster_arrays,
    read_geotiff,
    read_geotiff_blocks,
    window_cells,
)

__all__ = [
    "BLOCK_READ_CELLS",
    "CHELSA_LICENCE",
    "CHELSA_URL",
    "ChelsaTrace21k",
    "snapshot_year",
    "time_id",
    "time_id_span",
    "time_ids",
]

CHELSA_URL: Final = (
    "https://os.zhdk.cloud.switch.ch/chelsav1/chelsa_trace/bio/CHELSA_TraCE21k_{var}_{id}_V1.0.tif"
)

CHELSA_LICENCE: Final = Licence(
    spdx="CC-BY-SA-4.0",
    attribution="CHELSA-TraCE21k v1.0 (Karger et al. 2023), EnviDat",
    citation=(
        "Karger, D. N., Nobis, M. P., Normand, S., Graham, C. H., Zimmermann, N. E. (2023): "
        "CHELSA-TraCE21k - high-resolution (1 km) downscaled transient temperature and "
        "precipitation data since the Last Glacial Maximum. Climate of the Past, "
        "doi:10.5194/cp-2021-30. Data: doi:10.16904/envidat.211"
    ),
    redistribution=Redistribution.SHARE_ALIKE,
    url="https://www.envidat.ch/#/metadata/chelsa_trace",
    notes=(
        "licence ambiguous: the EnviDat licence field says CC BY-SA 4.0, the description "
        "CC BY 2.0; treated as CC BY-SA 4.0"
    ),
)

BLOCK_READ_CELLS: Final = 1 << 26
"""Windows with more cells than this (67 M) are read and block-averaged in strips."""

_MIN_ID: Final = -200
_MAX_ID: Final = 20


def time_id(year: float) -> int:
    """The CHELSA-TraCE21k ``timeID`` whose century contains astronomical ``year``."""
    if not math.isfinite(year):
        raise ValueError(f"year must be finite, got {year}")
    n = math.floor(year / 100) + 1
    if not _MIN_ID <= n <= _MAX_ID:
        raise ValueError(f"year {year} outside CHELSA-TraCE21k (IDs {_MIN_ID}..{_MAX_ID})")
    return n


def time_id_span(n: int) -> tuple[int, int]:
    """First and last astronomical year averaged in ``timeID`` ``n``."""
    if not _MIN_ID <= n <= _MAX_ID:
        raise ValueError(f"timeID {n} outside {_MIN_ID}..{_MAX_ID}")
    if n == _MAX_ID:
        return 1900, 1990
    return 100 * (n - 1), 100 * (n - 1) + 99


def snapshot_year(n: int) -> float:
    """The year a ``timeID`` slice is dated at: the middle of its century
    (``100(n-1) + 50``; 1945 for ID 20)."""
    lo, _hi = time_id_span(n)
    return 1945.0 if n == _MAX_ID else float(lo + 50)


def time_ids(times: Sequence[float]) -> tuple[int, ...]:
    """The IDs needed to cover ``times``: every ID from that of ``min(times)`` to that of
    ``max(times)`` (so a period's interpolation has both neighbours' centuries)."""
    if len(times) == 0:
        raise ValueError("need at least one time")
    lo, hi = time_id(min(times)), time_id(max(times))
    return tuple(range(lo, hi + 1))


class ChelsaTrace21k(SourceBase):
    """The CHELSA-TraCE21k v1.0 data source (``bio01``, ``bio12``, ``bio18``, ``bio19``)."""

    id = "chelsa"
    version = "1.0"
    title = "CHELSA-TraCE21k v1.0 bioclimatic variables (30 arc-seconds, centennial)"
    licence = CHELSA_LICENCE
    variables = ("bio01", "bio12", "bio18", "bio19")
    units: Final = {
        "bio01": "degC",
        "bio12": "kg m-2 yr-1",
        "bio18": "kg m-2 quarter-1",
        "bio19": "kg m-2 quarter-1",
    }

    def filename(self, variable: str, n: int) -> str:
        return f"CHELSA_TraCE21k_{variable}_{n}_V1.0.tif"

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        if times is None:
            raise ValueError(f"{self.id}: give the times to fetch (files are 0.2-0.54 GB each)")
        variables = self.variables if variable is None else (self.check_variable(variable),)
        return tuple(
            RemoteFile(CHELSA_URL.format(var=v, id=n), self.filename(v, n))
            for v in variables
            for n in time_ids(times)
        )

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
        *,
        aggregate: int = 1,
    ) -> Product:
        """Crop the slices covering ``times`` (``timeID`` of ``min(times)`` to that of
        ``max(times)``) to ``bbox``, block-averaged by ``aggregate`` (``2``: 1' cells).
        Values in the standard units (°C, kg m⁻² yr⁻¹); slice times are
        :func:`snapshot_year`."""
        self.check_variable(variable)
        if times is None:
            raise ValueError(f"{self.id}: extract needs times")
        ids = time_ids(times)
        spec = self.spec(variable, bbox, [float(n) for n in ids], {"aggregate": aggregate})

        def compute() -> ExtractResult:
            files = self.require(paths, variable, times)
            in_blocks = window_cells(Path(files[0]), bbox, align=aggregate) > BLOCK_READ_CELLS
            slices = []
            grid = None
            for path in files:
                if in_blocks:
                    g, values = read_geotiff_blocks(Path(path), bbox, aggregate)
                else:
                    g, values = read_geotiff(Path(path), bbox, align=aggregate)
                if grid is not None and g != grid:
                    raise ValueError(f"{path}: grid {g} differs from {grid}")
                grid = g
                slices.append(values)
            assert grid is not None
            raster = GeoRaster(
                grid, np.stack(slices), [snapshot_year(n) for n in ids], self.units[variable]
            )
            if not in_blocks:
                raster = raster.aggregate(aggregate)
            arrays, attrs = raster_arrays(raster)
            attrs["time_ids"] = list(ids)
            prov = (
                f"CHELSA-TraCE21k v{self.version} {variable} timeID {ids[0]}..{ids[-1]} "
                f"(century means dated mid-century), bbox {tuple(bbox)}, "
                f"block mean x{aggregate}"
            )
            return ExtractResult(arrays, prov, files, attrs)

        return self.cached(paths, spec, compute)
