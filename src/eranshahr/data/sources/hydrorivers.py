"""HydroRIVERS v1.0 (HydroSHEDS): vectorised river reaches with topology and discharge.

The ``eu`` region file (Europe and the Middle East) covers the Sasanian study area. Each
reach is a line digitised **downstream** with ``HYRIV_ID``, ``NEXT_DOWN`` (the next reach
downstream, 0 at an outlet, i.e. the sea or an endorheic sink), ``MAIN_RIV`` (the outlet
reach's id), ``LENGTH_KM``, ``UPLAND_SKM`` (upstream area, km²), ``DIS_AV_CMS`` (long-term
mean discharge, m³/s, modelled), ``ORD_STRA`` (Strahler order), ``ORD_FLOW`` and
``ENDORHEIC``. There is no width (widths come from GRWL, :mod:`.grwl`).

These are **modern** courses (SRTM-era hydrography): the Euphrates and Tigris ran
elsewhere in antiquity, and canals and dams changed the lower plains. Scenarios override
the river layer where history differs.

Licence: the custom "HydroSHEDS v1 License Agreement": free use, but redistribution only
inside derivative works (never the data stand-alone), with attribution. Everything
derived from it is marked ``restricted``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from eranshahr.data.cache import Product
from eranshahr.data.grid import check_bbox
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import RemoteFile
from eranshahr.data.sources.base import ExtractResult, SourceBase
from eranshahr.data.vector import read_vector

__all__ = ["HYDRORIVERS_COLUMNS", "HYDRORIVERS_LICENCE", "HYDRORIVERS_URL", "HydroRivers"]

HYDRORIVERS_URL: Final = (
    "https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_{region}_shp.zip"
)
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
    """HydroRIVERS v1.0 for one ``region`` (default ``eu``); variable ``reaches``."""

    id = "hydrorivers"
    version = "1.0"
    title = "HydroRIVERS v1.0 river reaches"
    licence = HYDRORIVERS_LICENCE
    variables = ("reaches",)

    def __init__(self, region: str = "eu") -> None:
        self.region = region

    def __repr__(self) -> str:
        return f"HydroRivers(region={self.region!r})"

    @property
    def filename(self) -> str:
        return f"HydroRIVERS_v10_{self.region}_shp.zip"

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        return (RemoteFile(HYDRORIVERS_URL.format(region=self.region), self.filename),)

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
        lines, file order), with :data:`HYDRORIVERS_COLUMNS`. Static (``times`` ignored)."""
        self.check_variable(variable)
        bbox = check_bbox(bbox)
        spec = self.spec(
            variable, bbox, None, {"region": self.region, "min_upland_km2": float(min_upland_km2)}
        )

        def compute() -> ExtractResult:
            (zip_path,) = self.require(paths)
            shp = f"HydroRIVERS_v10_{self.region}_shp/HydroRIVERS_v10_{self.region}.shp"
            table = read_vector(
                f"/vsizip/{zip_path.resolve()}/{shp}",
                bbox=bbox,
                where=f"UPLAND_SKM >= {float(min_upland_km2)!r}",
                columns=HYDRORIVERS_COLUMNS,
            )
            prov = (
                f"HydroRIVERS v{self.version} {self.region}: {len(table)} reaches with "
                f"UPLAND_SKM >= {min_upland_km2:g} km2 intersecting {bbox}"
            )
            return ExtractResult(table.to_arrays(), prov, (zip_path,), {"count": len(table)})

        return self.cached(paths, spec, compute)
