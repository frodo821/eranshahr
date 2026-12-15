"""Reba, Reitsma & Seto (2016): geocoded city populations, 3700 BCE to 2000 CE.

"Spatializing 6,000 years of global urbanization from 3700 BC to AD 2000", Scientific
Data 3, 160034 (doi:10.1038/sdata.2016.34): the city populations of Chandler (1987) and
Modelski (2003), transcribed and geocoded. Three CSV files, version 2 (the authors' own
public figshare copies, no login; the same data are on NASA SEDAC as
``CIESIN_SEDAC_USPAT_HUP``, doi:10.7927/H4ZG6QBX, behind an Earthdata login):

========================  ===========================  ===================================
variable                  file                         content
========================  ===========================  ===================================
``chandler``              ``chandlerV2.csv``           1,597 cities, 2250 BCE - 1975 CE
``modelski_ancient``      ``modelskiAncientV2.csv``    154 cities, 3700 BCE - 1000 CE
``modelski_modern``       ``modelskiModernV2.csv``     293 cities, 2000 CE
========================  ===========================  ===================================

The files are wide (one column per year, ``BC_n``/``AD_n``), Windows-1252, with stray
no-break spaces around some coordinates (stripped). Years become astronomical
(``BC_n`` is ``1 - n``: 1 BCE is year 0).

**Licence: NC-SA. The data (raw files and every product derived from them, including the
cached extracts) must not be redistributed.** The SEDAC terms: free to use, copy, adapt
"for non-commercial purposes, without restriction, as long as clear attribution of the
source is provided and all distributions carry the same share-alike provision". The
figshare copies carry no licence of their own, so these terms are taken to apply. The
owner's decision (``docs/global.md`` §7 q9) is to use them locally only. The *code* here
stays MIT. :data:`REBA_LICENCE` is ``restricted``, so exports that include these
products are flagged.

Variables ``chandler``, ``modelski_ancient``, ``modelski_modern``: the observations
(one row per city and year with a population) of the cities in the bbox (a bbox across
the antimeridian, east up to 360, takes the cities east of 180 with +360 degrees), in
``times`` = ``(first, last)`` (inclusive; ``None``: every year). The result is a
:class:`~eranshahr.data.vector.VectorTable` of points (lon/lat), ordered by city and
year, with numeric columns:

- ``city``: the 1-based row of the city in its file;
- ``year``;
- ``population``;
- ``certainty``: the geocoding rank, 1 (exact) to 3 (uncertain).

The per-row ``meta`` (``name``, ``other_names``, ``country``, ``dataset``) is read with
:func:`city_meta`.

Variable ``city_seeds``: one point per city for a period (``times``, required). It takes
the cities of ``datasets`` (default Chandler and Modelski's ancient cities) that have an
observation within ``window`` years of the period, with the observation nearest to the
period (ties: nearest to its midpoint, then the larger population). Candidates are taken
in the order: nearest observation, earlier dataset, row. A candidate within ``merge_km``
of an already-kept city of another dataset that shares a name with it (name or other
names, case-folded) is a duplicate and is dropped; Chandler's Seleucia and Modelski's
Ctesiphon, 5 km apart, stay two cities. Cities of one dataset are never merged. The
columns are:

- ``id``: ``100000 * dataset + city``;
- ``dataset``: 0 Chandler, 1 Modelski ancient, 2 Modelski modern;
- ``city``, ``year``, ``population``, ``certainty``;
- ``observations``: the number of observations in the window.

Rows are in ``id`` order, with ``meta`` as above. The product seeds the global cities
(``docs/global.md`` §3.1, G3: priority seeds of the unit generator).
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import NDArray

from eranshahr.data.cache import Product
from eranshahr.data.grid import check_bbox
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import RemoteFile
from eranshahr.data.sources.base import ExtractResult, SourceBase
from eranshahr.data.sources.pleiades import arrays_of
from eranshahr.data.vector import VectorTable

__all__ = [
    "REBA_DATASETS",
    "REBA_FILES",
    "REBA_LICENCE",
    "SEED_DATASETS",
    "Reba2016",
    "RebaCity",
    "city_meta",
    "read_reba_csv",
]

# NOTE: NC-SA data. Never redistribute the raw files or anything derived from them
# (cached products, exports, figures with the data); never commit them. See the module
# docstring and docs/requirements.md §6.
REBA_FILES: Final = {
    "chandler": RemoteFile(
        "https://ndownloader.figshare.com/files/5407640",
        "chandlerV2.csv",
        1416656,
        "5b8df64e46988b216988eef18b46ebc2cba57ecc1adc8a5c2e1e6d5b78068031",
    ),
    "modelski_ancient": RemoteFile(
        "https://ndownloader.figshare.com/files/5356132",
        "modelskiAncientV2.csv",
        16764,
        "71beafaacbdeb8d8fc156951521e9a14e20d6704b0d77be5528511c52fad3e1d",
    ),
    "modelski_modern": RemoteFile(
        "https://ndownloader.figshare.com/files/5407637",
        "modelskiModernV2.csv",
        15054,
        "927ee6a9122be6aded1a2f71ff5bb6f36312aae6a778574af47f4e8c65265726",
    ),
}
"""The figshare V2 files (doi:10.6084/m9.figshare.2059494, .2059497, .2059500), pinned."""
REBA_DATASETS: Final = tuple(REBA_FILES)
"""Dataset names in code order (``dataset`` column: 0, 1, 2)."""
SEED_DATASETS: Final = ("chandler", "modelski_ancient")
"""The datasets ``city_seeds`` reads by default (Modelski's modern set is 2000 CE)."""

REBA_LICENCE: Final = Licence(
    spdx="LicenseRef-Reba2016-NC-SA",
    attribution=(
        "Reba, M., Reitsma, F. & Seto, K. C. (2016): Spatializing 6,000 years of global "
        "urbanization from 3700 BC to AD 2000. Data from Chandler (1987) and Modelski (2003)"
    ),
    citation=(
        "Reba, M., Reitsma, F. & Seto, K. C.: Spatializing 6,000 years of global "
        "urbanization from 3700 BC to AD 2000. Sci. Data 3, 160034 (2016), "
        "doi:10.1038/sdata.2016.34; data: doi:10.6084/m9.figshare.2059494, "
        "doi:10.6084/m9.figshare.2059497, doi:10.6084/m9.figshare.2059500; "
        "NASA SEDAC doi:10.7927/H4ZG6QBX"
    ),
    redistribution=Redistribution.RESTRICTED,
    url="https://doi.org/10.7927/H4ZG6QBX",
    notes=(
        "Non-commercial, attribution, share-alike (NASA SEDAC use constraints; the "
        "figshare copies carry no licence). Used locally only: do not redistribute the "
        "data or products derived from them."
    ),
)


@dataclass(frozen=True, slots=True)
class RebaCity:
    """One row of a Reba et al. file."""

    row: int
    """1-based row in the file."""
    name: str
    other_names: tuple[str, ...]
    country: str
    lon: float
    lat: float
    certainty: float
    observations: tuple[tuple[float, float], ...]
    """``(year, population)``, years astronomical, in year order."""


def _year_of(column: str) -> float:
    era, _, number = column.strip().partition("_")
    n = float(number)
    if era == "BC":
        return 1.0 - n
    if era == "AD":
        return n
    raise ValueError(f"not a year column: {column!r}")


def _number(s: str) -> float:
    s = s.strip()  # also strips the no-break spaces of the files
    if not s:
        return math.nan
    try:
        return float(s)
    except ValueError:
        return math.nan


def read_reba_csv(path: Path) -> list[RebaCity]:
    """The cities of one Reba et al. CSV file (rows without valid coordinates are
    skipped; blank or non-numeric populations are left out)."""
    with path.open(encoding="cp1252", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return []
    header = [h.strip() for h in rows[0]]
    fixed = ["City", "OtherName", "Country", "Latitude", "Longitude", "Certainty"]
    if header[:6] != fixed:
        raise ValueError(f"{path.name}: unexpected columns {header[:6]}")
    years = [_year_of(h) for h in header[6:]]
    out = []
    for i, r in enumerate(rows[1:], start=1):
        if not any(c.strip() for c in r):
            continue
        lat, lon = _number(r[3]), _number(r[4])
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            continue
        obs = sorted(
            (y, p)
            for y, cell in zip(years, r[6:], strict=False)
            if not math.isnan(p := _number(cell))
        )
        others = tuple(s.strip() for s in r[1].split(",") if s.strip())
        out.append(
            RebaCity(i, r[0].strip(), others, r[2].strip(), lon, lat, _number(r[5]), tuple(obs))
        )
    return out


def city_meta(product_or_arrays: Any) -> list[dict[str, Any]]:
    """The per-row metadata (``name``, ``other_names``, ``country``, ``dataset``) of a
    Reba extract (a :class:`~eranshahr.data.cache.Product` or its arrays)."""
    raw = np.asarray(arrays_of(product_or_arrays)["meta"], dtype=np.uint8).tobytes()
    out: list[dict[str, Any]] = json.loads(raw.decode("utf-8"))
    return out


def _in_bbox(lon: float, bbox: Sequence[float]) -> float | None:
    """The city's longitude in the bbox's frame (+360 east of the antimeridian), or None."""
    x0, _y0, x1, _y1 = bbox
    if x1 > 180.0 and lon < x0 and x0 <= lon + 360.0 <= x1:
        lon += 360.0
    return lon if x0 <= lon <= x1 else None


def _meta(c: RebaCity, dataset: str) -> dict[str, Any]:
    return {
        "name": c.name,
        "other_names": list(c.other_names),
        "country": c.country,
        "dataset": dataset,
    }


def _names(meta: dict[str, Any]) -> set[str]:
    """A city's name and other names, case-folded (to match duplicates across files)."""
    return {s.casefold() for s in (meta["name"], *meta["other_names"]) if s}


def _haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lon1, lat1, lon2, lat2 = map(math.radians, (*a, *b))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


def _period(times: Sequence[float] | None, *, required: bool) -> tuple[float, float] | None:
    if times is None:
        if required:
            raise ValueError("city_seeds needs times = (first, last)")
        return None
    if len(times) != 2 or not float(times[0]) <= float(times[1]):
        raise ValueError(f"times must be (first, last), got {tuple(times)}")
    return float(times[0]), float(times[1])


def _table(
    rows: list[tuple[float, float, dict[str, float], dict[str, Any]]], columns: Sequence[str]
) -> dict[str, NDArray[Any]]:
    """Points ``(lon, lat, values, meta)`` as cache arrays with ``meta``."""
    pts = shapely.points([(r[0], r[1]) for r in rows]) if rows else []
    cols: dict[str, NDArray[Any]] = {}
    for name in columns:
        dtype = np.int64 if name in ("id", "dataset", "city", "observations") else np.float64
        cols[name] = np.array([r[2][name] for r in rows], dtype=dtype)
    arrays: dict[str, NDArray[Any]] = VectorTable(list(pts), cols).to_arrays()
    blob = json.dumps([r[3] for r in rows], ensure_ascii=False, sort_keys=True)
    arrays["meta"] = np.frombuffer(blob.encode("utf-8"), dtype=np.uint8).copy()
    return arrays


class Reba2016(SourceBase):
    """Reba et al. (2016) city populations (module docstring). NC-SA: local use only."""

    id = "reba2016"
    version = "v2"
    title = "Reba, Reitsma & Seto (2016) geocoded historical city populations"
    licence = REBA_LICENCE
    variables = (*REBA_DATASETS, "city_seeds")

    def __repr__(self) -> str:
        return "Reba2016()"

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        if variable in REBA_FILES:
            return (REBA_FILES[variable],)
        if variable == "city_seeds":
            return tuple(REBA_FILES[d] for d in SEED_DATASETS)
        return tuple(REBA_FILES.values())

    def _cities(self, paths: DataPaths, dataset: str) -> tuple[Path, list[RebaCity]]:
        (path,) = self.require(paths, dataset)
        return path, read_reba_csv(path)

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
        *,
        window: float = 100.0,
        merge_km: float = 10.0,
        datasets: Sequence[str] = SEED_DATASETS,
    ) -> Product:
        """Observations of one dataset, or ``city_seeds`` for the period ``times``
        (module docstring); ``window``, ``merge_km`` and ``datasets`` apply to
        ``city_seeds`` only."""
        self.check_variable(variable)
        bbox = check_bbox(bbox)
        if variable == "city_seeds":
            return self._seeds(paths, bbox, times, window, merge_km, tuple(datasets))
        period = _period(times, required=False)
        spec = self.spec(variable, bbox, period)

        def compute() -> ExtractResult:
            path, cities = self._cities(paths, variable)
            rows = []
            for c in cities:
                lon = _in_bbox(c.lon, bbox)
                if lon is None or not bbox[1] <= c.lat <= bbox[3]:
                    continue
                for year, pop in c.observations:
                    if period is None or period[0] <= year <= period[1]:
                        values = {
                            "city": c.row,
                            "year": year,
                            "population": pop,
                            "certainty": c.certainty,
                        }
                        rows.append((lon, c.lat, values, _meta(c, variable)))
            arrays = _table(rows, ("city", "year", "population", "certainty"))
            n_cities = len({r[2]["city"] for r in rows})
            prov = (
                f"Reba et al. 2016 {path.name}: {len(rows)} observations of {n_cities} "
                f"cities in {bbox}, years {period or 'all'}"
            )
            return ExtractResult(arrays, prov, (path,), {"count": len(rows)})

        return self.cached(paths, spec, compute)

    def _seeds(
        self,
        paths: DataPaths,
        bbox: tuple[float, float, float, float],
        times: Sequence[float] | None,
        window: float,
        merge_km: float,
        datasets: tuple[str, ...],
    ) -> Product:
        period = _period(times, required=True)
        assert period is not None
        if not datasets or any(d not in REBA_FILES for d in datasets):
            raise ValueError(f"datasets must be among {REBA_DATASETS}, got {datasets}")
        if window < 0 or merge_km < 0:
            raise ValueError(f"window and merge_km must be >= 0, got {window}, {merge_km}")
        options = {"window": float(window), "merge_km": float(merge_km), "datasets": list(datasets)}
        spec = self.spec("city_seeds", bbox, period, options)
        t0, t1 = period
        mid = 0.5 * (t0 + t1)

        def compute() -> ExtractResult:
            files = []
            cands = []
            for order, dataset in enumerate(datasets):
                path, cities = self._cities(paths, dataset)
                files.append(path)
                code = REBA_DATASETS.index(dataset)
                for c in cities:
                    lon = _in_bbox(c.lon, bbox)
                    if lon is None or not bbox[1] <= c.lat <= bbox[3]:
                        continue
                    near = [(y, p) for y, p in c.observations if t0 - window <= y <= t1 + window]
                    if not near:
                        continue
                    year, pop = min(
                        near, key=lambda o: (max(t0 - o[0], o[0] - t1, 0.0), abs(o[0] - mid), -o[1])
                    )
                    gap = max(t0 - year, year - t1, 0.0)
                    values = {
                        "id": 100000 * code + c.row,
                        "dataset": code,
                        "city": c.row,
                        "year": year,
                        "population": pop,
                        "certainty": c.certainty,
                        "observations": len(near),
                    }
                    key = (gap, abs(year - mid), order, c.row)
                    cands.append((key, (lon, c.lat, values, _meta(c, dataset))))
            cands.sort(key=lambda kc: kc[0])
            kept: list[tuple[float, float, dict[str, float], dict[str, Any]]] = []
            merged = 0
            for _key, row in cands:
                dup = any(
                    k[2]["dataset"] != row[2]["dataset"]
                    and _names(k[3]) & _names(row[3])
                    and _haversine_km((k[0], k[1]), (row[0], row[1])) <= merge_km
                    for k in kept
                )
                if dup:
                    merged += 1
                else:
                    kept.append(row)
            kept.sort(key=lambda r: r[2]["id"])
            columns = ("id", "dataset", "city", "year", "population", "certainty", "observations")
            arrays = _table(kept, columns)
            prov = (
                f"Reba et al. 2016 ({', '.join(datasets)}): {len(kept)} city seeds in {bbox} "
                f"for years {t0:g}..{t1:g} (observations within {window:g} years; "
                f"{merged} cross-dataset duplicates (same name within {merge_km:g} km) dropped)"
            )
            attrs = {"count": len(kept), "merged": merged}
            return ExtractResult(arrays, prov, tuple(files), attrs)

        return self.cached(paths, spec, compute)
