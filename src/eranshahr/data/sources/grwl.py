"""GRWL v01.01 (Global River Widths from Landsat; Allen & Pavelsky 2018): river centreline
points every 30 m with the wetted width at mean discharge (``width_m``), for rivers wider
than about 30 m.

The vector product is a 3.1 GB zip of shapefiles, one per tile of the International Map
of the World 1:1M grid: ``<N|S><band><zone>``, where ``band`` is a letter per 4° of
latitude from the equator (``A`` = 0-4°, ``H`` = 28-32°) and ``zone`` the 6° UTM zone
number (``38`` = 42-48° E); ``NH38`` covers 42-48° E, 28-32° N. :func:`tiles_for` lists the
tiles over a bbox.

**Fetch without the 3.1 GB download.** GDAL reads single members of the remote zip by
HTTP range requests (``/vsizip/{/vsicurl/<url>}/GRWL_vector_V01.01/NH38.shp``), so
``fetch`` reads only the attribute columns of the needed tiles and stores each as
``<raw>/grwl/tiles/<tile>.npz`` (points ``lon``, ``lat``, ``width_m``, ``lakeFlag``,
``nchannels``; a tile absent from the archive, e.g. open sea, is stored empty: the
archive's member list is read first from its central directory with a few range
requests). If the whole zip is in ``<raw>/grwl/`` it is read locally instead. Zenodo
rate-limits (HTTP 429): reads are retried with a back-off.

``lakeFlag``: 0 river, 1 lake/reservoir, 2 tidal river, 3 canal. Widths of lakes and
canals are not natural channel widths, so :mod:`eranshahr.data.rivers` keeps 0 and 2.

Licence CC BY 4.0 (Zenodo record 1297434).
"""

from __future__ import annotations

import io
import math
import os
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pyogrio
import pyogrio.errors
from numpy.typing import NDArray

from eranshahr.data.cache import Product, read_arrays, write_arrays
from eranshahr.data.grid import check_bbox
from eranshahr.data.licence import Licence, Redistribution
from eranshahr.data.paths import DataPaths
from eranshahr.data.source import USER_AGENT, FetchError, RemoteFile
from eranshahr.data.sources.base import ExtractResult, SourceBase
from eranshahr.data.vector import VectorTable

__all__ = ["GRWL_LICENCE", "GRWL_URL", "Grwl", "tile_bounds", "tiles_for"]

GRWL_URL: Final = "https://zenodo.org/api/records/1297434/files/GRWL_vector_V01.01.zip/content"
GRWL_ZIP: Final = "GRWL_vector_V01.01.zip"
GRWL_COLUMNS: Final = ("lon", "lat", "width_m", "lakeFlag", "nchannels")

GRWL_LICENCE: Final = Licence(
    spdx="CC-BY-4.0",
    attribution="GRWL v01.01 (Allen & Pavelsky 2018), Zenodo",
    citation=(
        "Allen, G. H., Pavelsky, T. M. (2018): Global extent of rivers and streams. "
        "Science 361(6402), 585-588, doi:10.1126/science.aat0636. Data: "
        "doi:10.5281/zenodo.1297434"
    ),
    redistribution=Redistribution.ATTRIBUTION,
    url="https://zenodo.org/records/1297434",
)

_BANDS: Final = "ABCDEFGHIJKLMNOPQRSTUV"


def tile_bounds(name: str) -> tuple[float, float, float, float]:
    """Lon/lat bounds of an IMW tile name such as ``NH38``."""
    hemi, band, zone = name[0], name[1], int(name[2:])
    k = _BANDS.index(band)
    lo, hi = 4.0 * k, 4.0 * (k + 1)
    lat0, lat1 = (lo, hi) if hemi == "N" else (-hi, -lo)
    lon0 = -180.0 + 6.0 * (zone - 1)
    return (lon0, lat0, lon0 + 6.0, lat1)


def tiles_for(bbox: Sequence[float]) -> tuple[str, ...]:
    """The IMW tiles overlapping ``bbox`` with positive area, sorted."""
    w, s, e, n = check_bbox(bbox)
    zones = range(math.floor((w + 180) / 6) + 1, math.ceil((e + 180) / 6) + 1)
    names = []
    for k0 in range(math.floor(s / 4), math.ceil(n / 4)):
        hemi = "N" if k0 >= 0 else "S"
        k = k0 if k0 >= 0 else -k0 - 1
        if k >= len(_BANDS):
            continue
        names += [f"{hemi}{_BANDS[k]}{z:02d}" for z in zones if 1 <= z <= 60]
    return tuple(sorted(names))


def _empty() -> dict[str, NDArray[Any]]:
    return {c: np.empty(0) for c in GRWL_COLUMNS}


class _HttpRange(io.RawIOBase):
    """A read-only, seekable view of a remote file through HTTP range requests (enough
    for :mod:`zipfile` to read an archive's central directory)."""

    def __init__(self, url: str, timeout: float = 60.0) -> None:
        self.url, self.timeout, self.pos = url, timeout, 0
        with self._get(0, 0) as resp:
            content_range = resp.headers.get("Content-Range", "")
        if "/" not in content_range:
            raise FetchError(f"{url}: server does not support range requests")
        self.size = int(content_range.rsplit("/", 1)[1])

    def _get(self, start: int, end: int) -> Any:
        headers = {"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}
        req = urllib.request.Request(self.url, headers=headers)
        return urllib.request.urlopen(req, timeout=self.timeout)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.pos + n, self.size)
        if end <= self.pos:
            return b""
        with self._get(self.pos, end - 1) as resp:
            data: bytes = resp.read()
        self.pos += len(data)
        return data


def _remote_members(url: str, retries: int = 6, backoff: float = 10.0) -> set[str]:
    """Names in a remote zip archive, read from its central directory."""
    delay = backoff
    for attempt in range(retries):
        try:
            with zipfile.ZipFile(_HttpRange(url)) as zf:
                return set(zf.namelist())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == retries - 1:
                raise FetchError(f"cannot list {url}: {exc}") from exc
            time.sleep(delay)
            delay *= 2
    raise FetchError(f"cannot list {url}")  # pragma: no cover


class Grwl(SourceBase):
    """GRWL v01.01 centreline widths (variable ``centrelines``)."""

    id = "grwl"
    version = "01.01"
    title = "GRWL v01.01 river centrelines with widths"
    licence = GRWL_LICENCE
    variables = ("centrelines",)

    retries: int = 6
    """Read attempts per tile (Zenodo answers HTTP 429 when busy)."""
    backoff: float = 10.0
    """Seconds before the first retry (doubling)."""

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]:
        """The whole archive (3.1 GB); :meth:`fetch` reads only the needed tiles."""
        return (RemoteFile(GRWL_URL, GRWL_ZIP),)

    def tile_path(self, paths: DataPaths, tile: str) -> Path:
        return paths.raw_dir(self.id, "tiles", f"{tile}.npz")

    def required_files(
        self,
        paths: DataPaths,
        variable: str | None = None,
        times: Sequence[float] | None = None,
        *,
        bbox: Sequence[float] | None = None,
    ) -> tuple[Path, ...]:
        if bbox is None:
            raise ValueError(f"{self.id}: required files depend on the bbox")
        return tuple(self.tile_path(paths, t) for t in tiles_for(bbox))

    def fetch(
        self,
        paths: DataPaths,
        variable: str | None = None,
        times: Sequence[float] | None = None,
        *,
        bbox: Sequence[float] | None = None,
    ) -> tuple[Path, ...]:
        """Store the attribute subset of every tile over ``bbox`` (required) under
        ``<raw>/grwl/tiles/``; tiles already stored are kept."""
        if bbox is None:
            raise ValueError(f"{self.id}: fetch needs bbox=...")
        local_zip = paths.raw_dir(self.id, GRWL_ZIP)
        todo = [t for t in tiles_for(bbox) if not self.tile_path(paths, t).is_file()]
        if todo:
            if local_zip.is_file():
                base = f"/vsizip/{local_zip.resolve()}"
                with zipfile.ZipFile(local_zip) as zf:
                    members = set(zf.namelist())
            else:
                base = "/vsizip/{/vsicurl/" + GRWL_URL + "}"
                members = _remote_members(GRWL_URL)
            for tile in todo:
                member = f"GRWL_vector_V01.01/{tile}.shp"
                arrays = self._read_tile(f"{base}/{member}") if member in members else _empty()
                write_arrays(self.tile_path(paths, tile), arrays)
        return tuple(self.tile_path(paths, t) for t in tiles_for(bbox))

    def _read_tile(self, path: str) -> dict[str, NDArray[Any]]:
        delay = self.backoff
        settings = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            # GDAL itself retries HTTP 429/5xx; and must not cache a failed open
            "GDAL_HTTP_MAX_RETRY": str(self.retries),
            "GDAL_HTTP_RETRY_DELAY": str(self.backoff),
            "CPL_VSIL_CURL_NON_CACHED": "/vsicurl/" + GRWL_URL,
        }
        previous = {k: os.environ.get(k) for k in settings}
        os.environ.update(settings)
        try:
            for attempt in range(self.retries):
                try:
                    meta, _f, _g, fields = pyogrio.raw.read(
                        path, columns=list(GRWL_COLUMNS), read_geometry=False
                    )
                except pyogrio.errors.DataSourceError as exc:
                    if attempt == self.retries - 1:
                        raise FetchError(f"GRWL: cannot read {path}: {exc}") from exc
                    time.sleep(delay)
                    delay *= 2
                    continue
                cols = dict(zip([str(n) for n in meta["fields"]], fields, strict=True))
                return {c: np.asarray(cols[c], dtype=np.float64) for c in GRWL_COLUMNS}
        finally:
            for k, v in previous.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        raise FetchError(f"GRWL: cannot read {path}")  # pragma: no cover (loop returns)

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
    ) -> Product:
        """Centreline points inside ``bbox`` from the fetched tiles: an attribute-only
        vector product with columns :data:`GRWL_COLUMNS` (sorted by lon, lat, width)."""
        self.check_variable(variable)
        bbox = check_bbox(bbox)
        spec = self.spec(variable, bbox, None)

        def compute() -> ExtractResult:
            files = self.required_files(paths, bbox=bbox)
            missing = [p.stem for p in files if not p.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{self.id}: tiles {missing} not fetched; run "
                    f"get_source('grwl').fetch(paths, bbox={tuple(bbox)})"
                )
            parts = [read_arrays(p) for p in files]
            cols = {c: np.concatenate([p[c] for p in parts]) for c in GRWL_COLUMNS}
            w, s, e, n = bbox
            inside = (
                (cols["lon"] >= w) & (cols["lon"] <= e) & (cols["lat"] >= s) & (cols["lat"] <= n)
            )
            cols = {c: v[inside] for c, v in cols.items()}
            order = np.lexsort((cols["width_m"], cols["lat"], cols["lon"]))
            table = VectorTable(
                np.full(len(order), None, dtype=object), {c: v[order] for c, v in cols.items()}
            )
            prov = f"GRWL v{self.version}: {len(table)} centreline points from tiles " + ",".join(
                p.stem for p in files
            )
            return ExtractResult(table.to_arrays(), prov, files, {"count": len(table)})

        return self.cached(paths, spec, compute)
