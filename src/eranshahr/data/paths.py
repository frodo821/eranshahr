"""Where downloaded and derived data live on disk.

Two directories, given explicitly as a :class:`DataPaths` (no hidden global state):

- ``raw``: files exactly as downloaded (or put there by hand), one sub-directory per data
  source (``raw/<source id>/...``). Deletable once extracted.
- ``cache``: deterministic derived products (crops, aggregated rasters, vector subsets,
  meshes, projected fields) keyed by their inputs, each with a JSON sidecar. Kept.

:meth:`DataPaths.default` reads the environment variable ``ERANSHAHR_DATA_DIR``
(``<dir>/raw`` and ``<dir>/cache``), else uses ``./data`` relative to the working
directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = ["DATA_DIR_ENV", "DataPaths"]

DATA_DIR_ENV: Final = "ERANSHAHR_DATA_DIR"
"""Environment variable naming the data directory (holding ``raw`` and ``cache``)."""


@dataclass(frozen=True, slots=True)
class DataPaths:
    """The raw-download and cache directories (created on demand, not on construction)."""

    raw: Path
    cache: Path

    def __init__(self, raw: str | os.PathLike[str], cache: str | os.PathLike[str]) -> None:
        object.__setattr__(self, "raw", Path(raw))
        object.__setattr__(self, "cache", Path(cache))

    @classmethod
    def under(cls, root: str | os.PathLike[str]) -> DataPaths:
        """``<root>/raw`` and ``<root>/cache``."""
        base = Path(root)
        return cls(base / "raw", base / "cache")

    @classmethod
    def default(cls) -> DataPaths:
        """From ``$ERANSHAHR_DATA_DIR`` if set (and not empty), else ``./data``."""
        root = os.environ.get(DATA_DIR_ENV) or "data"
        return cls.under(root)

    def raw_dir(self, source_id: str, *parts: str) -> Path:
        """``raw/<source_id>/<parts...>`` (not created)."""
        return self.raw.joinpath(source_id, *parts)

    def cache_dir(self, *parts: str) -> Path:
        """``cache/<parts...>`` (not created)."""
        return self.cache.joinpath(*parts)
