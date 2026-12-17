"""GLORYS12V1 monthly climatology of currents (Copernicus Marine), the reference flow of
the ocean-current model (``docs/ocean-currents.md`` §3 ②).

Product GLOBAL_MULTIYEAR_PHY_001_030 (Global Ocean Physics Reanalysis, Mercator Ocean
International, doi:10.48670/moi-00021), dataset
``cmems_mod_glo_phy_my_0.083deg-climatology_P1M-m``, version ``202311``: 12 monthly
means over **1993-01 to 2016-12** (the dataset's ``climatology_bounds``; its time axis is
labelled 2004-01-01 .. 2004-12-01), 1/12 degree (4320 x 2041, 80 S - 90 N), 50 depth
levels. Variables ``uo`` (eastward) and ``vo`` (northward), m/s, stored as int16 with a
scale factor and ``_FillValue`` (land/below the sea floor).

**Download by the Copernicus Marine CLI** (an account is needed; the credentials stay in
the CLI's own configuration, never in this repository): the files are subsets cut by
``copernicusmarine subset``, so this is a manual source whose
:class:`~eranshahr.data.source.ManualDownloadRequired` message gives the exact command.
Only named subsets are known (:data:`GLORYS_SUBSETS`, pinned by size and SHA-256),
including the global 15.81 m level (``global``, 0.42 GB).

**Storage**: the raw directory ``raw/glorys12`` may be a symlink to an external drive;
when the drive is not mounted, :meth:`Glorys12Climatology.require` raises
``FileNotFoundError`` saying so.

Variable ``currents``: ``extract(paths, "currents", bbox, depth=15.0)`` reads ``uo`` and
``vo`` at the depth level nearest ``depth`` (default 15 m, the drogue depth of the
drifter climatologies it is compared with; the subset's levels are 0.49 .. 29.44 m and
the nearest to 15 m is 15.81 m), maps the time axis to calendar months by its values
(not its order) and crops to the cells whose centres lie in ``bbox``.
:func:`load_currents` turns the product into a
:class:`~eranshahr.ocean.reference.MonthlyCurrents` (NaN where missing).
:func:`read_currents` reads a file directly (no cache).

Licence: the Copernicus Marine Licence Agreement, no restriction other than the credit
(class ``attribution``; confirmed by the project owner on 2026-12-18): the credit line
:data:`GLORYS_CREDIT` (``GLORYS_CREDIT_MODIFIED`` for derived fields), the product DOI
and the scientific reference (Lellouche et al. 2021), all in :data:`GLORYS_LICENCE`. The
data still stay out of git (repository rule).
"""

from __future__ import annotations

import datetime as dt
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import rasterio
from numpy.typing import NDArray

from eranshahr.data.cache import Product, file_sha256
from eranshahr.data.grid import check_bbox
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import IntegrityError, ManualDownload
from eranshahr.data.sources.base import ExtractResult, SourceBase
from eranshahr.ocean.reference import MonthlyCurrents

__all__ = [
    "DEFAULT_DEPTH",
    "GLORYS_CLIMATOLOGY_PERIOD",
    "GLORYS_CREDIT",
    "GLORYS_CREDIT_MODIFIED",
    "GLORYS_DATASET_ID",
    "GLORYS_DOI_URL",
    "GLORYS_LICENCE",
    "GLORYS_SUBSETS",
    "GLORYS_VERSION",
    "Glorys12Climatology",
    "GlorysSubset",
    "load_currents",
    "read_currents",
]

GLORYS_DATASET_ID: Final = "cmems_mod_glo_phy_my_0.083deg-climatology_P1M-m"
GLORYS_PRODUCT_ID: Final = "GLOBAL_MULTIYEAR_PHY_001_030"
GLORYS_VERSION: Final = "202311"
GLORYS_DOI_URL: Final = "https://doi.org/10.48670/moi-00021"
GLORYS_CLIMATOLOGY_PERIOD: Final = ("1993-01-01", "2016-12-31")
"""Averaging period of every month (``climatology_bounds`` of the dataset: e.g. January
spans 1993-01-01 .. 2016-01-31, December 1993-12-01 .. 2016-12-31)."""
DEFAULT_DEPTH: Final = 15.0
"""Target depth (m) of the default level: the drogue centre of the drifter climatologies."""

GLORYS_CREDIT: Final = "Generated using E.U. Copernicus Marine Service Information"
"""Credit line of the Copernicus Marine Licence Agreement for products used as they are."""
GLORYS_CREDIT_MODIFIED: Final = "Contains modified Copernicus Marine Service information"
"""Credit line for derived fields (e.g. the coast-corrected flows of :mod:`eranshahr.ocean`)."""

GLORYS_LICENCE: Final = Licence(
    spdx="LicenseRef-Copernicus-Marine",
    attribution=(
        f"{GLORYS_CREDIT}; https://doi.org/10.48670/moi-00021 (derived fields: "
        f"{GLORYS_CREDIT_MODIFIED})"
    ),
    citation=(
        "E.U. Copernicus Marine Service Information (CMEMS): Global Ocean Physics "
        "Reanalysis, GLOBAL_MULTIYEAR_PHY_001_030, dataset "
        "cmems_mod_glo_phy_my_0.083deg-climatology_P1M-m, version 202311. Marine Data "
        "Store, doi:10.48670/moi-00021. "
        "Lellouche, J.-M., et al. (2021): The Copernicus Global 1/12° Oceanic and Sea Ice "
        "GLORYS12 Reanalysis. Front. Earth Sci. 9:698876, doi:10.3389/feart.2021.698876"
    ),
    redistribution=Redistribution.ATTRIBUTION,
    url="https://marine.copernicus.eu/user-corner/service-commitments-and-licence",
    notes=(
        "Copernicus Marine Licence Agreement: no restriction other than the credit "
        "(confirmed by the project owner, 2026-12-18). Three elements: the credit line, "
        "the product DOI and the scientific reference (Lellouche et al. 2021). The file "
        "metadata gives the credit as 'E.U. Copernicus Marine Service Information "
        "(CMEMS)'; the exact 'Generated using' / 'Contains modified' wording is from the "
        "licence agreement as recalled, not read here. Raw and derived data stay out of git "
        "(repository rule)."
    ),
)


@dataclass(frozen=True, slots=True)
class GlorysSubset:
    """A subset cut with ``copernicusmarine subset``: its lon/lat box, depth range
    (m), file name under ``raw/glorys12`` and pinned size/SHA-256."""

    name: str
    bbox: tuple[float, float, float, float]
    depth_range: tuple[float, float]
    filename: str
    size: int | None = None
    sha256: str | None = None

    def command(self, directory: Path | str) -> str:
        w, s, e, n = self.bbox
        return (
            f"uvx --with h5py copernicusmarine subset --dataset-id {GLORYS_DATASET_ID} "
            f"--dataset-version {GLORYS_VERSION} --variable uo --variable vo "
            f"--minimum-longitude {w:g} --maximum-longitude {e:g} "
            f"--minimum-latitude {s:g} --maximum-latitude {n:g} "
            f"--minimum-depth {self.depth_range[0]:g} --maximum-depth {self.depth_range[1]:g} "
            f"--output-directory {directory} --output-filename {self.filename}"
        )


GLORYS_SUBSETS: Final = {
    "bab-el-mandeb": GlorysSubset(
        "bab-el-mandeb",
        (41.0, 11.0, 45.0, 15.0),
        (0.0, 30.0),
        "glorys12-clim_202311_uo-vo_41-45E_11-15N_0-30m.nc",
        1756352,
        "fbe82b189aa033f551b45eef2a4b369ba1d1d739ae13b1593b6d806fea078969",
    ),
    "bab-el-mandeb-wide": GlorysSubset(
        "bab-el-mandeb-wide",
        (39.5, 9.5, 48.5, 18.5),
        (15.0, 16.0),
        "glorys12-clim_202311_uo-vo_39.5-48.5E_9.5-18.5N_15.8m.nc",
        597928,
        "ef4bc99e588dcb2e02c700d089afaad1ed92492081d5fec691d23d0302c99382",
    ),
    "red-sea-aden": GlorysSubset(
        "red-sea-aden",
        (32.0, 8.0, 52.0, 30.0),
        (15.0, 16.0),
        "glorys12-clim_202311_uo-vo_32-52E_8-30N_15.8m.nc",
        3095208,
        "dd0eeec4a3e37c1356668341dc3f6747798978375d5d393dfd616f302b9c814e",
    ),
    "global": GlorysSubset(
        "global",
        (-180.0, -80.0, 179.9166717529297, 90.0),
        (15.0, 16.0),
        "glorys12-clim_202311_uo-vo_global_15.8m.nc",
        423274498,
        "3ba6c35202c53bbaab3b639b5db4f50928420731070868aa9610357aaa171bc9",
    ),
}
"""Known subsets (downloaded 2026-12-18 with copernicusmarine 2.3.0, 12 months each):
``bab-el-mandeb`` 49 x 49 cells, 15 levels 0.49 .. 29.44 m; ``bab-el-mandeb-wide``
109 x 109 cells, ``red-sea-aden`` (the whole Red Sea and Gulf of Aden) 241 x 265 cells and
``global`` (the whole product grid, 4320 x 2041 cells), the 15.81 m level only."""


_TIME_UNITS = re.compile(
    r"^\s*(seconds|minutes|hours|days)\s+since\s+(\d+)-(\d+)-(\d+)"
    r"(?:[ T](\d+):(\d+)(?::(\d+(?:\.\d*)?))?)?",
    re.IGNORECASE,
)


def cf_month(value: float, units: str, calendar: str = "standard") -> int:
    """Calendar month (1-12) of a CF time value (``<unit> since Y-M-D[ h:m:s]`` in a
    Gregorian calendar)."""
    if calendar.strip().lower() not in ("standard", "gregorian", "proleptic_gregorian"):
        raise ValueError(f"unsupported calendar {calendar!r}")
    m = _TIME_UNITS.match(units)
    if m is None:
        raise ValueError(f"unsupported time units {units!r}")
    unit = m.group(1).lower()
    base = dt.datetime(
        int(m.group(2)),
        int(m.group(3)),
        int(m.group(4)),
        int(m.group(5) or 0),
        int(m.group(6) or 0),
        int(float(m.group(7) or 0)),
    )
    t = base + dt.timedelta(**{unit: float(value)})
    return t.month


def _values(tag: str) -> list[float]:
    return [float(x) for x in tag.strip("{}").split(",") if x.strip()]


def read_currents(
    path: Path,
    *,
    depth: float = DEFAULT_DEPTH,
    bbox: Sequence[float] | None = None,
) -> tuple[MonthlyCurrents, dict[str, Any]]:
    """Read ``uo``/``vo`` of a GLORYS (or any CF ``time x depth x lat x lon``) netCDF
    file at the level nearest ``depth``: the field (months sorted 1..12, latitudes
    increasing, NaN missing) and facts about the file (levels, chosen level)."""
    if not depth >= 0:
        raise ValueError(f"depth must be >= 0 m, got {depth}")
    fields: dict[str, NDArray[np.float64]] = {}
    info: dict[str, Any] = {}
    lon = lat = np.zeros(0)
    months: list[int] = []
    for var in ("uo", "vo"):
        with rasterio.open(f'NETCDF:"{path}":{var}') as ds:
            tags = ds.tags()
            levels = _values(tags.get("NETCDF_DIM_depth_VALUES", ""))
            if not levels:
                raise ValueError(f"{path}:{var}: no depth axis")
            level = min(levels, key=lambda z: (abs(z - depth), z))
            t_units = tags.get("time#units", "")
            calendar = tags.get("time#calendar", "standard")
            by_month: dict[int, int] = {}
            for b in range(1, ds.count + 1):
                bt = ds.tags(b)
                if abs(float(bt["NETCDF_DIM_depth"]) - level) > 1e-3 * max(1.0, level):
                    continue
                month = cf_month(float(bt["NETCDF_DIM_time"]), t_units, calendar)
                if month in by_month:
                    raise ValueError(f"{path}:{var}: two time steps in month {month}")
                by_month[month] = b
            t = ds.transform
            if t.b != 0 or t.d != 0 or t.a <= 0 or t.e == 0:
                raise ValueError(f"{path}:{var}: not an axis-aligned lon/lat grid")
            x = t.c + (np.arange(ds.width) + 0.5) * t.a
            y = t.f + (np.arange(ds.height) + 0.5) * t.e
            ix = np.arange(ds.width)
            iy = np.arange(ds.height)
            if bbox is not None:
                w, s, e, n = check_bbox(bbox)
                tol = 1e-6
                ix = np.flatnonzero((x >= w - tol) & (x <= e + tol))
                iy = np.flatnonzero((y >= s - tol) & (y <= n + tol))
                if ix.size == 0 or iy.size == 0:
                    raise ValueError(f"bbox {tuple(bbox)} holds no cell centre of {path}")
            window = rasterio.windows.Window(
                int(ix[0]), int(iy[0]), int(ix[-1] - ix[0] + 1), int(iy[-1] - iy[0] + 1)
            )
            order = sorted(by_month)
            out = np.empty((len(order), iy.size, ix.size), dtype=np.float64)
            for k, mth in enumerate(order):
                b = by_month[mth]
                data = ds.read(b, window=window, masked=True)
                arr = np.ma.filled(data.astype(np.float64), np.nan)
                nodata = ds.nodatavals[b - 1]
                if nodata is not None and not np.isnan(nodata):
                    raw = np.ma.getdata(data)
                    arr[raw == nodata] = np.nan
                scale = ds.scales[b - 1] if ds.scales else 1.0
                offset = ds.offsets[b - 1] if ds.offsets else 0.0
                out[k] = arr * scale + offset
            ys = y[iy]
            if t.e < 0:  # north-up rows: flip to northward
                out = out[:, ::-1, :]
                ys = ys[::-1]
            fields[var] = out
            if var == "uo":
                lon, lat, months = x[ix], ys, order
                info = {
                    "depth_levels": levels,
                    "level": level,
                    "units": tags.get("uo#units", ""),
                    "time_units": t_units,
                }
            elif order != months:
                raise ValueError(f"{path}: uo and vo have different months")
    current = MonthlyCurrents(
        lon=np.asarray(lon, dtype=np.float64),
        lat=np.asarray(lat, dtype=np.float64),
        months=tuple(months),
        u=fields["uo"],
        v=fields["vo"],
        depth=float(info["level"]),
        source=f"{path.name} level {info['level']:.4g} m",
    )
    return current, info


class Glorys12Climatology(SourceBase):
    """GLORYS12V1 monthly climatology of ``uo``/``vo`` (variable ``currents``)."""

    id = "glorys12"
    version = GLORYS_VERSION
    title = "GLORYS12V1 monthly climatology of currents (Copernicus Marine)"
    licence = GLORYS_LICENCE
    variables = ("currents",)

    def __init__(self, subset: str = "bab-el-mandeb") -> None:
        if subset not in GLORYS_SUBSETS:
            raise ValueError(f"unknown subset {subset!r}; have {sorted(GLORYS_SUBSETS)}")
        self.subset = GLORYS_SUBSETS[subset]
        self.manual = ManualDownload(
            landing_url="https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030",
            directory=self.id,
            files=(self.subset.filename,),
            instructions=(
                "Log in once with `uvx copernicusmarine login` (credentials stay in the\n"
                "CLI's own configuration), then run:\n"
                f"  {self.subset.command(f'<raw>/{self.id}')}"
            ),
        )

    def __repr__(self) -> str:
        return f"Glorys12Climatology(subset={self.subset.name!r})"

    def required_files(
        self, paths: DataPaths, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[Path, ...]:
        return (paths.raw_dir(self.id, self.subset.filename),)

    def require(
        self, paths: DataPaths, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[Path, ...]:
        """As :meth:`SourceBase.require`, but first say so if ``raw/glorys12`` is a link
        to a directory that is not there (an external drive that is not mounted)."""
        d = paths.raw_dir(self.id)
        if d.is_symlink() and not d.exists():
            raise FileNotFoundError(
                f"{d} links to {os.readlink(d)}, which does not exist: "
                "is the external data drive mounted?"
            )
        return super().require(paths, variable, times)

    def check_file(self, path: Path) -> None:
        """``IntegrityError`` if ``path`` is not the pinned subset file."""
        sub = self.subset
        if sub.size is not None and path.stat().st_size != sub.size:
            raise IntegrityError(f"{path}: size {path.stat().st_size} != pinned {sub.size}")
        if sub.sha256 is not None and file_sha256(path) != sub.sha256:
            raise IntegrityError(f"{path}: SHA-256 differs from the pinned subset file")

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
        *,
        depth: float = DEFAULT_DEPTH,
    ) -> Product:
        """Monthly ``u``/``v`` at the level nearest ``depth`` in ``bbox`` (module
        docstring). ``times`` must be ``None`` (all 12 months)."""
        self.check_variable(variable)
        if times is not None:
            raise ValueError("glorys12: times must be None (the 12 climatological months)")
        bbox = check_bbox(bbox)
        spec = self.spec(variable, bbox, None, {"subset": self.subset.name, "depth": float(depth)})

        def compute() -> ExtractResult:
            (path,) = self.require(paths)
            self.check_file(path)
            cur, info = read_currents(path, depth=depth, bbox=bbox)
            arrays: dict[str, NDArray[Any]] = {
                "u": cur.u.astype(np.float32),
                "v": cur.v.astype(np.float32),
                "lon": cur.lon,
                "lat": cur.lat,
                "months": np.asarray(cur.months, dtype=np.int64),
            }
            attrs = {
                "depth": cur.depth,
                "depth_levels": [float(z) for z in info["depth_levels"]],
                "subset": self.subset.name,
                "climatology_period": list(GLORYS_CLIMATOLOGY_PERIOD),
                "dataset": GLORYS_DATASET_ID,
            }
            prov = (
                f"{GLORYS_DATASET_ID} {GLORYS_VERSION} ({GLORYS_PRODUCT_ID}), subset "
                f"{self.subset.name}, level {cur.depth:.4g} m, bbox {bbox}"
            )
            return ExtractResult(arrays, prov, (path,), attrs)

        return self.cached(paths, spec, compute)


def load_currents(product: Product) -> MonthlyCurrents:
    """The :class:`~eranshahr.ocean.reference.MonthlyCurrents` of a ``currents`` product."""
    a = product.arrays()
    return MonthlyCurrents(
        lon=np.asarray(a["lon"], dtype=np.float64),
        lat=np.asarray(a["lat"], dtype=np.float64),
        months=tuple(int(m) for m in a["months"]),
        u=np.asarray(a["u"], dtype=np.float64),
        v=np.asarray(a["v"], dtype=np.float64),
        depth=float(product.attrs["depth"]),
        source=f"glorys12 {GLORYS_VERSION} {product.attrs['subset']} "
        f"level {float(product.attrs['depth']):.4g} m",
    )
