"""HydroRIVERS v1.0 (HydroSHEDS): vectorised river reaches with topology and discharge.

The ``eu`` region file (Europe and the Middle East) covers the Sasanian study area; the
nine regions (:data:`HYDRORIVERS_REGIONS`: ``af`` Africa, ``ar`` North American Arctic,
``as`` Asia, ``au`` Australasia, ``eu`` Europe and the Middle East, ``gr`` Greenland,
``na`` North and Central America, ``sa`` South America, ``si`` Siberia; 555 MB together)
cover the globe (``HydroRivers(HYDRORIVERS_REGIONS)``, G2). Reach ids are unique across
regions. Each
reach is a line digitised **downstream** with ``HYRIV_ID``, ``NEXT_DOWN`` (the next reach
downstream, 0 at an outlet, i.e. the sea or an endorheic sink), ``MAIN_RIV`` (the outlet
reach's id), ``LENGTH_KM``, ``UPLAND_SKM`` (upstream area, km²), ``DIS_AV_CMS`` (long-term
mean discharge, m³/s, modelled), ``ORD_STRA`` (Strahler order), ``ORD_FLOW`` and
``ENDORHEIC``. There is no width (widths come from GRWL, :mod:`.grwl`).

These are **modern** courses (SRTM-era hydrography): the Euphrates and Tigris ran
elsewhere in antiquity, and canals and dams changed the lower plains. Scenarios override
the river layer where history differs.

Licence: the custom "HydroSHEDS v1 License Agreement" (the same for every region): free
use, but redistribution only inside derivative works (never the data stand-alone), with
attribution. Everything derived from it is marked ``restricted``.

Cache keys: one region keeps its option ``"region": "<code>"``; several regions are the
option ``"region": [<codes in the given order>]``, so the regional keys are unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np

from eranshahr.data.cache import Product
from eranshahr.data.grid import check_bbox
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import RemoteFile
from eranshahr.data.sources.base import ExtractResult, SourceBase
from eranshahr.data.vector import VectorTable, read_vector_wrapped

__all__ = [
    "HYDRORIVERS_COLUMNS",
    "HYDRORIVERS_LICENCE",
    "HYDRORIVERS_REGIONS",
    "HYDRORIVERS_URL",
    "HydroRivers",
]

HYDRORIVERS_URL: Final = (
    "https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_{region}_shp.zip"
)
HYDRORIVERS_REGIONS: Final = ("af", "ar", "as", "au", "eu", "gr", "na", "sa", "si")
"""The nine regions of HydroRIVERS v1.0 (together the globe below 60° S excluded)."""
HYDRORIVERS_COLUMNS: Final = (
    "HYRIV_ID",
    "NEXT_DOWN",
    "MAIN_RIV",
    "LENGTH_KM",
    "UPLAND_SKM",
    "DIS_AV_CMS",
    "ORD_STRA",
    "ORD_FLOW",
    "ENDORHEIC",
)

HYDRORIVERS_LICENCE: Final = Licence(
    spdx="LicenseRef-HydroSHEDS-v1",
    attribution=(
        "HydroRIVERS v1.0 (Lehner & Grill 2013), HydroSHEDS, WWF; https://www.hydrosheds.org"
    ),
    citation=(
        "Lehner, B., Grill, G. (2013): Global river hydrography and network routing: "
        "baseline data and new approaches to study the world's large river systems. "
        "Hydrological Processes 27(15), 2171-2186, doi:10.1002/hyp.9740"
    ),
    redistribution=Redistribution.RESTRICTED,
    url="https://www.hydrosheds.org/terms-of-use",
    notes=(
        "HydroSHEDS v1 License Agreement: free use; redistribution only as part of a "
        "derivative work, never the data stand-alone; attribution required"
    ),
)


class HydroRivers(SourceBase):
    """HydroRIVERS v1.0 for one ``region`` (default ``eu``) or several (a sequence, e.g.
    :data:`HYDRORIVERS_REGIONS` for the globe); variable ``reaches``."""

    id = "hydrorivers"
    version = "1.0"
    title = "HydroRIVERS v1.0 river reaches"
    licence = HYDRORIVERS_LICENCE
    variables = ("reaches",)

    def __init__(self, region: str | Sequence[str] = "eu") -> None:
        regions = (region,) if isinstance(region, str) else tuple(region)
        if not regions or len(set(regions)) != len(regions):
            raise ValueError(f"regions must be distinct and not empty, got {region!r}")
        unknown = [r for r in regions if r not in HYDRORIVERS_REGIONS]
        if unknown:
            raise ValueError(f"unknown HydroRIVERS regions {unknown}; have {HYDRORIVERS_REGIONS}")
        self.regions = regions
        self.region = regions[0] if isinstance(region, str) else "+".join(regions)
        """The region code, or the codes joined by ``+``."""

    def __repr__(self) -> str:
        if len(self.regions) == 1 and self.region in HYDRORIVERS_REGIONS:
            return f"HydroRivers(region={self.region!r})"
        return f"HydroRivers(region={self.regions!r})"

    @staticmethod
    def region_filename(region: str) -> str:
        return f"HydroRIVERS_v10_{region}_shp.zip"

    @property
    def filename(self) -> str:
        """The zip of a single-region source."""
        if len(self.regions) != 1:
            raise ValueError(f"{self!r} has several files; see remote_files()")
        return self.region_filename(self.regions[0])

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        return tuple(
            RemoteFile(HYDRORIVERS_URL.format(region=r), self.region_filename(r))
            for r in self.regions
        )

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
        *,
        min_upland_km2: float = 1000.0,
    ) -> Product:
        """Reaches intersecting ``bbox`` with ``UPLAND_SKM >= min_upland_km2`` (lon/lat
        lines; region by region in the given order, file order within), with
        :data:`HYDRORIVERS_COLUMNS`. A ``bbox`` across the antimeridian (east up to 360)
        gets the reaches east of it shifted by +360 degrees. Static (``times`` ignored)."""
        self.check_variable(variable)
        bbox = check_bbox(bbox)
        region: str | list[str] = self.region if len(self.regions) == 1 else list(self.regions)
        spec = self.spec(
            variable, bbox, None, {"region": region, "min_upland_km2": float(min_upland_km2)}
        )

        def compute() -> ExtractResult:
            zips = self.require(paths)
            tables = []
            for r, zip_path in zip(self.regions, zips, strict=True):
                shp = f"HydroRIVERS_v10_{r}_shp/HydroRIVERS_v10_{r}.shp"
                tables.append(
                    read_vector_wrapped(
                        f"/vsizip/{zip_path.resolve()}/{shp}",
                        bbox=bbox,
                        where=f"UPLAND_SKM >= {float(min_upland_km2)!r}",
                        columns=HYDRORIVERS_COLUMNS,
                    )
                )
            table = tables[0] if len(tables) == 1 else VectorTable.concat(tables)
            if bbox[2] > 180.0:  # a reach touching the antimeridian is in both pieces
                _ids, first = np.unique(table["HYRIV_ID"], return_index=True)
                table = table.select(np.sort(first))
            names = self.region if len(self.regions) == 1 else ",".join(self.regions)
            prov = (
                f"HydroRIVERS v{self.version} {names}: {len(table)} reaches with "
                f"UPLAND_SKM >= {min_upland_km2:g} km2 intersecting {bbox}"
            )
            return ExtractResult(table.to_arrays(), prov, zips, {"count": len(table)})

        return self.cached(paths, spec, compute)
