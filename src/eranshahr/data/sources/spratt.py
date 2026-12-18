"""Spratt & Lisiecki (2016): a Late Pleistocene sea-level stack (0-798 ka, 1 kyr steps).

The scaled first principal component of seven sea-level reconstructions over 0-430 ka
(``short``) and of five over 0-798 ka (``long``), in metres above modern sea level, with a
bootstrap standard deviation and a 95 % interval (lower, upper bounds; not symmetric
about the stack). One tab-separated text file of the NOAA/WDS Paleoclimatology archive
(NCEI template v4, 51,519 bytes; :data:`SPRATT_FILE`), pinned by size and SHA-256.

Variable ``stack``: arrays ``age_ka`` (calendar kyr before 1950, ascending from 0) and,
for each record ``r`` in ``("short", "long")``, ``<r>_level``, ``<r>_sigma``,
``<r>_lower95``, ``<r>_upper95`` (m; NaN where the file has none: the short stack stops
at 430 ka). The curve is global: ``bbox`` and ``times`` are not used (the key keeps
them only for the protocol). :func:`read_stack` parses the file.

**Licence (要確認)**: the NCEI file and its DataCite record (dataset DOI
10.25921/rd66-5820) state no licence, only "please cite the original publication, the
NOAA landing page, the dataset and publication DOIs and the date accessed"; the paper is
CC BY 3.0 (Crossref). Until the terms are confirmed the data are treated as
``restricted`` (kept local, never committed or redistributed); the citation is given.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.data.cache import Product
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import RemoteFile
from eranshahr.data.sources.base import ExtractResult, SourceBase

__all__ = [
    "SPRATT_FILE",
    "SPRATT_LICENCE",
    "SPRATT_RECORDS",
    "SPRATT_URL",
    "SprattLisiecki2016",
    "read_stack",
]

SPRATT_FILE: Final = "spratt2016-noaa.txt"
SPRATT_URL: Final = (
    "https://www.ncei.noaa.gov/pub/data/paleo/contributions_by_author/spratt2016/" + SPRATT_FILE
)
SPRATT_SIZE: Final = 51_519
SPRATT_SHA256: Final = "02f56f02f709b70ac70fe5e403326272e19b42bf34ee9b1bba3b8322e1375dc1"
"""Size and SHA-256 of the file fetched on 2026-12-18 (``File_Last_Modified_Date``
2024-08-16 in its header)."""
SPRATT_RECORDS: Final = ("short", "long")
_COLUMNS: Final = {
    "short": ("SeaLev_shortPC1", "SeaLev_shortPC1_err_sig", "SeaLev_shortPC1_err_lo",
              "SeaLev_shortPC1_err_up"),
    "long": ("SeaLev_longPC1", "SeaLev_longPC1_err_sig", "SeaLev_longPC1_err_lo",
             "SeaLev_longPC1_err_up"),
}  # fmt: skip
_FIELDS: Final = ("level", "sigma", "lower95", "upper95")

SPRATT_LICENCE: Final = Licence(
    spdx="LicenseRef-NOAA-NCEI-unstated",
    attribution=(
        "Spratt, R. M. & Lisiecki, L. E. (2016), sea-level stack; NOAA/WDS Paleoclimatology "
        "(NCEI), doi:10.25921/rd66-5820"
    ),
    citation=(
        "Spratt, R. M. & Lisiecki, L. E. (2016). A Late Pleistocene sea level stack. Climate "
        "of the Past 12, 1079-1092. doi:10.5194/cp-12-1079-2016. Data: NOAA/WDS "
        "Paleoclimatology, Global Sea Level Reconstruction using Stacked Records from "
        "0-800 ka, doi:10.25921/rd66-5820, https://www.ncei.noaa.gov/access/paleo-search/"
        "study/19982 (accessed 2026-12-18)"
    ),
    redistribution=Redistribution.RESTRICTED,
    url="https://www.ncei.noaa.gov/access/paleo-search/study/19982",
    notes=(
        "No licence stated by NCEI or DataCite (要確認); citation requested. Treated as "
        "restricted until confirmed: keep local, do not redistribute."
    ),
)


def read_stack(path: str | Path) -> dict[str, NDArray[np.float64]]:
    """The stack's columns (module docstring) from the NCEI text file."""
    header: list[str] | None = None
    rows: list[list[float]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.strip().split("\t")
        if header is None:
            header = cells
            continue
        rows.append([float(c) for c in cells])
    if header is None or not rows:
        raise ValueError(f"{path}: no data lines")
    data = np.array(rows, dtype=np.float64)
    if data.shape[1] != len(header):
        raise ValueError(f"{path}: {data.shape[1]} columns, header has {len(header)}")
    col = {name: k for k, name in enumerate(header)}
    out: dict[str, NDArray[np.float64]] = {"age_ka": data[:, col["age_calkaBP"]]}
    for rec, names in _COLUMNS.items():
        for field, name in zip(_FIELDS, names, strict=True):
            out[f"{rec}_{field}"] = data[:, col[name]]
    age = out["age_ka"]
    if not (age[0] == 0.0 and np.all(np.diff(age) > 0)):
        raise ValueError(f"{path}: ages must start at 0 and increase")
    return out


class SprattLisiecki2016(SourceBase):
    """The sea-level stack of Spratt & Lisiecki (2016) (module docstring)."""

    id = "spratt2016"
    version = "ncei-2024-08-16"
    title = "Spratt & Lisiecki (2016) Late Pleistocene sea-level stack (NOAA/WDS)"
    licence = SPRATT_LICENCE
    variables = ("stack",)

    @property
    def filename(self) -> str:
        return SPRATT_FILE

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        return (RemoteFile(SPRATT_URL, SPRATT_FILE, SPRATT_SIZE, SPRATT_SHA256),)

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float] = (-180.0, -90.0, 180.0, 90.0),
        times: Sequence[float] | None = None,
    ) -> Product:
        self.check_variable(variable)
        spec = self.spec(variable, (-180.0, -90.0, 180.0, 90.0), None)

        def compute() -> ExtractResult:
            (path,) = self.require(paths, variable)
            arrays: Mapping[str, NDArray[Any]] = read_stack(path)
            return ExtractResult(
                arrays,
                f"Spratt & Lisiecki 2016 sea-level stack ({SPRATT_FILE}, NCEI)",
                (path,),
                {"units": "m above modern sea level", "age": "calendar kyr BP (1950)"},
            )

        return self.cached(paths, spec, compute)
