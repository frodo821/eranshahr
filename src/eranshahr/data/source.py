"""Data sources: what to download, how, and how to turn it into cached products.

A :class:`DataSource` describes one dataset at one version: its identity, its
:class:`~eranshahr.data.licence.Licence`, the files it needs (:class:`RemoteFile`, or a
:class:`ManualDownload` when the files cannot be fetched by a script), and how to
:meth:`~DataSource.extract` a product (a crop to a lon/lat box, cached under
``DataPaths.cache`` by :mod:`eranshahr.data.cache`).

Sources are plugins in the entry-point group ``eranshahr.datasources``
(:data:`eranshahr.plugins.DATASOURCES`): the factory takes no argument and returns a
``DataSource``. The built-in ones are ``chelsa_trace21k``, ``etopo2022``, ``hyde35``,
``hydrorivers``, ``grwl`` and ``naturalearth`` (:mod:`eranshahr.data.sources`);
:func:`get_source` looks one up by name.

Downloads (:func:`download`) go to ``<raw>/<source id>/`` through a ``.part`` file, resume
an interrupted transfer with an HTTP ``Range`` request, and check the size and SHA-256
when the source declares them (:class:`IntegrityError` otherwise, and the bad file is
removed). Nothing is downloaded implicitly: callers call :meth:`DataSource.fetch`.
"""

from __future__ import annotations

import hashlib
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, runtime_checkable

from eranshahr import plugins
from eranshahr.data.cache import Product
from eranshahr.data.licence import Licence
from eranshahr.data.paths import DataPaths

__all__ = [
    "USER_AGENT",
    "DataSource",
    "FetchError",
    "IntegrityError",
    "ManualDownload",
    "ManualDownloadRequired",
    "RemoteFile",
    "available_sources",
    "download",
    "fetch_files",
    "get_source",
]

USER_AGENT: Final = "eranshahr-data/0.1 (+https://pypi.org/project/eranshahr)"
"""Generic ``User-Agent`` of downloads (no personal details)."""

type Progress = Callable[[str, int, int | None], None]
"""``progress(filename, bytes_done, bytes_total_or_None)``."""


@dataclass(frozen=True, slots=True)
class RemoteFile:
    """One file to download: ``url``, the local ``filename`` (relative to the source's raw
    directory; may contain ``/``), and optionally its exact ``size`` (bytes) and
    ``sha256`` (lowercase hex) to check it against."""

    url: str
    filename: str
    size: int | None = None
    sha256: str | None = None

    def __post_init__(self) -> None:
        if (
            not self.filename
            or self.filename.startswith(("/", ".."))
            or ".." in Path(self.filename).parts
        ):
            raise ValueError(f"invalid local filename {self.filename!r}")


@dataclass(frozen=True, slots=True)
class ManualDownload:
    """Files that must be downloaded by hand (a browser behind a bot wall, a licence
    click-through): where to get them and where to put them."""

    landing_url: str
    """The page to open in a browser."""
    directory: str
    """Where to put the files, relative to ``DataPaths.raw`` (e.g. ``hyde35/base``)."""
    files: tuple[str, ...]
    """File names expected in that directory."""
    instructions: str
    """What to click, which variant to pick, any licence step."""

    def message(self, paths: DataPaths, missing: Sequence[str] | None = None) -> str:
        target = paths.raw / self.directory
        names = list(missing if missing is not None else self.files)
        lines = [
            "These files cannot be downloaded by a script; download them in a browser:",
            f"  1. open {self.landing_url}",
            *(f"     {line}" for line in self.instructions.strip().splitlines()),
            f"  2. put these files in {target}/ :",
            *(f"       - {name}" for name in names),
        ]
        return "\n".join(lines)


class ManualDownloadRequired(FileNotFoundError):  # noqa: N818 (reads as a condition)
    """Raw files that need a manual download are missing; ``str(err)`` says what to do."""

    def __init__(self, manual: ManualDownload, paths: DataPaths, missing: Sequence[str]) -> None:
        super().__init__(manual.message(paths, missing))
        self.manual = manual
        self.missing = tuple(missing)
        self.directory = paths.raw / manual.directory


class FetchError(OSError):
    """A download failed."""


class IntegrityError(FetchError):
    """A downloaded file does not have the declared size or SHA-256."""


@runtime_checkable
class DataSource(Protocol):
    """A dataset at a fixed version (the plugin contract of ``eranshahr.datasources``).

    - ``id``: plugin name and raw/cache sub-directory, ``version``: the dataset version
      pinned by this source (part of every cache key), ``title``, ``licence``.
    - ``variables``: what :meth:`extract` can produce.
    - ``remote_files(variable, times)``: the files needed for that selection
      (``variable=None``: all of them); empty when the source is manual-only.
    - ``manual``: a :class:`ManualDownload` when the files cannot be scripted, else
      ``None``.
    - ``fetch(paths, variable, times)``: make the needed raw files present (downloading
      what is missing, resuming partial files, checking integrity) and return their
      paths; for manual sources, check presence and raise :class:`ManualDownloadRequired`.
    - ``extract(paths, variable, bbox, times)``: read the raw files, crop to the lon/lat
      ``bbox`` and return the cached :class:`~eranshahr.data.cache.Product` (computed
      once, deterministic, keyed by source, version, variable, bbox, times and options).
      Missing raw files raise ``FileNotFoundError`` (``ManualDownloadRequired`` for manual
      sources) naming what to fetch.
    """

    @property
    def id(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def title(self) -> str: ...

    @property
    def licence(self) -> Licence: ...

    @property
    def variables(self) -> tuple[str, ...]: ...

    @property
    def manual(self) -> ManualDownload | None: ...

    def remote_files(
        self, variable: str | None = None, times: Sequence[float] | None = None
    ) -> tuple[RemoteFile, ...]: ...

    def fetch(
        self,
        paths: DataPaths,
        variable: str | None = None,
        times: Sequence[float] | None = None,
    ) -> tuple[Path, ...]: ...

    def extract(
        self,
        paths: DataPaths,
        variable: str,
        bbox: Sequence[float],
        times: Sequence[float] | None = None,
    ) -> Product: ...


def available_sources() -> tuple[str, ...]:
    """Names of every data source plugin (built-in and installed), sorted."""
    return plugins.names(plugins.DATASOURCES)


def get_source(name: str) -> DataSource:
    """Create the data source plugin ``name`` (``TypeError`` if it is not a
    :class:`DataSource`)."""
    obj = plugins.create(plugins.DATASOURCES, name)
    if not isinstance(obj, DataSource):
        raise TypeError(f"data source plugin {name!r} returned {type(obj).__name__}")
    return obj


def download(
    remote: RemoteFile,
    dest: str | os.PathLike[str],
    *,
    timeout: float = 60.0,
    chunk: int = 1 << 20,
    progress: Progress | None = None,
) -> Path:
    """Download ``remote`` to ``dest`` (a file path).

    An existing ``dest`` of the declared size (or of any size if none is declared) is
    kept as is (its SHA-256 is checked if declared). Otherwise bytes go to
    ``dest + ".part"``; an existing ``.part`` is resumed with ``Range: bytes=<n>-`` (or
    restarted if the server ignores the range). The finished file is checked (size,
    SHA-256) and renamed to ``dest``; a mismatch deletes it and raises
    :class:`IntegrityError`.
    """
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and (remote.size is None or target.stat().st_size == remote.size):
        _check(target, remote, delete=False)
        return target
    part = target.with_name(target.name + ".part")
    if target.is_file():  # wrong size: resume it as a partial file
        os.replace(target, part)
    done = part.stat().st_size if part.is_file() else 0
    if remote.size is not None and done > remote.size:
        part.unlink()
        done = 0
    if remote.size is None or done < remote.size:
        headers = {"User-Agent": USER_AGENT}
        if done:
            headers["Range"] = f"bytes={done}-"
        request = urllib.request.Request(remote.url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if done and status == 206 else "wb"
                if mode == "wb":
                    done = 0
                length = resp.headers.get("Content-Length")
                total = done + int(length) if length is not None else remote.size
                with open(part, mode) as out:
                    while block := resp.read(chunk):
                        out.write(block)
                        done += len(block)
                        if progress is not None:
                            progress(remote.filename, done, total)
                if length is not None and total is not None and done < total:
                    # The server closed the connection early without an error: keep
                    # the partial file so that the next call resumes it.
                    raise FetchError(
                        f"download of {remote.url} ended after {done} of {total} bytes; "
                        "call fetch again to resume"
                    )
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and done:  # range not satisfiable: already complete
                pass
            else:
                raise FetchError(f"download of {remote.url} failed: HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise FetchError(
                f"download of {remote.url} interrupted after {done} bytes ({exc}); "
                "call fetch again to resume"
            ) from exc
    _check(part, remote, delete=True)
    os.replace(part, target)
    return target


def _check(path: Path, remote: RemoteFile, *, delete: bool) -> None:
    size = path.stat().st_size
    problem = None
    if remote.size is not None and size != remote.size:
        problem = f"size {size} != expected {remote.size}"
    elif remote.sha256 is not None:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while block := f.read(1 << 20):
                h.update(block)
        if h.hexdigest() != remote.sha256.lower():
            problem = f"sha256 {h.hexdigest()} != expected {remote.sha256}"
    if problem is not None:
        if delete:
            path.unlink(missing_ok=True)
        raise IntegrityError(f"{remote.filename} from {remote.url}: {problem}")


def fetch_files(
    source_id: str,
    files: Sequence[RemoteFile],
    paths: DataPaths,
    *,
    progress: Progress | None = None,
) -> tuple[Path, ...]:
    """Download each of ``files`` into ``<raw>/<source_id>/`` (see :func:`download`)."""
    out = []
    for remote in files:
        out.append(download(remote, paths.raw_dir(source_id, remote.filename), progress=progress))
    return tuple(out)
