"""Historical data: sources, licences, caching, and layers on the mesh (P3).

- :mod:`~eranshahr.data.licence`: :class:`Licence`, :class:`Redistribution`,
  :func:`licences_of`, :func:`licence_report`, :func:`check_export`.
- :mod:`~eranshahr.data.paths`: :class:`DataPaths` (``raw`` and ``cache`` directories).
- :mod:`~eranshahr.data.source`: the :class:`DataSource` plugin protocol
  (``eranshahr.datasources``), :class:`RemoteFile`, :class:`ManualDownload`,
  :func:`get_source`, resumable checked :func:`download`.
- :mod:`~eranshahr.data.cache`: deterministic products (``.npz`` + JSON sidecar).
- :mod:`~eranshahr.data.grid`: lon/lat rasters (:class:`GeoRaster`) and their
  projection onto a planar mesh (:class:`GridProjector`).
- :mod:`~eranshahr.data.layers`: :class:`HistoricalLayer`, :func:`blend_layers`.
- :mod:`~eranshahr.data.rivers`: :func:`build_river_network` (HydroRIVERS + GRWL).
- :mod:`~eranshahr.data.coast`: coastline/river constraint curves, land fraction.
- :mod:`~eranshahr.data.study_area`: :func:`build_study_area`.
- :mod:`~eranshahr.data.sources`: the built-in sources (CHELSA-TraCE21k, ETOPO 2022,
  HYDE 3.5, HydroRIVERS, GRWL, Natural Earth).

See ``docs/p3-data.md``.
"""

from eranshahr.data.cache import Product
from eranshahr.data.grid import GeoRaster, GridProjector, GridSpec
from eranshahr.data.layers import HistoricalLayer, blend_layers
from eranshahr.data.licence import (
    Licence,
    LicenceReport,
    Licensed,
    Redistribution,
    RestrictedDataError,
    RestrictedDataWarning,
    check_export,
    licence_report,
    licences_of,
)
from eranshahr.data.paths import DataPaths
from eranshahr.data.rivers import RiverData, RiverOptions, build_river_network
from eranshahr.data.source import (
    DataSource,
    ManualDownload,
    ManualDownloadRequired,
    RemoteFile,
    available_sources,
    get_source,
)
from eranshahr.data.study_area import StudyArea, StudyAreaConfig, build_study_area

__all__ = [
    "DataPaths",
    "DataSource",
    "GeoRaster",
    "GridProjector",
    "GridSpec",
    "HistoricalLayer",
    "Licence",
    "LicenceReport",
    "Licensed",
    "ManualDownload",
    "ManualDownloadRequired",
    "Product",
    "Redistribution",
    "RemoteFile",
    "RestrictedDataError",
    "RestrictedDataWarning",
    "RiverData",
    "RiverOptions",
    "StudyArea",
    "StudyAreaConfig",
    "available_sources",
    "blend_layers",
    "build_river_network",
    "build_study_area",
    "check_export",
    "get_source",
    "licence_report",
    "licences_of",
]
