"""Deterministic on-disk cache of derived data products.

A *product* is a set of named numpy arrays (``<name>.npz``) plus a JSON *sidecar*
(``<name>.json``) recording where it came from. Its file name holds a key computed from
everything that determines its content (:func:`cache_key`): source id and version,
variable, lon/lat bbox, time selection and processing options. Same inputs, same key,
same bytes: arrays are written uncompressed in sorted order with fixed zip timestamps,
and the sidecar is canonical JSON without timestamps.

The sidecar holds the key's inputs, the licence, the provenance text, the source files
(name, size, SHA-256) and the SHA-256 of every array, so a product can be checked
(:func:`verify_product`) and attributed without the raw files.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.data.licence import Licence, Redistribution

__all__ = [
    "KEY_LENGTH",
    "Product",
    "SourceFile",
    "cache_key",
    "canonical_json",
    "file_sha256",
    "licence_from_json",
    "licence_json",
    "read_arrays",
    "read_product",
    "verify_product",
    "write_arrays",
    "write_product",
]

KEY_LENGTH: Final = 20
"""Hex digits of the SHA-256 kept in a cache key."""

_ZIP_DATE: Final = (1980, 1, 1, 0, 0, 0)


def canonical_json(obj: object) -> str:
    """JSON with sorted keys, no spaces and floats in ``repr`` form (deterministic)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


PROCESSING_VERSION: Final = 2
"""Version of the extraction/processing code baked into every cache key. 2: crops leave
out sliver cells (float32 grid offsets) and HYDE years follow its 365-day calendar."""


def cache_key(spec: Mapping[str, object]) -> str:
    """Hex key (:data:`KEY_LENGTH` digits) of a product's inputs. ``spec`` must be JSON
    data (tuples become lists); it should hold at least the source id and version, the
    variable, the bbox, the time selection and any processing option. Every key also
    includes :data:`PROCESSING_VERSION`, so a change to the extraction code that alters
    products (bump it then) never reuses a stale cache."""
    if "processing" in spec:
        raise ValueError("'processing' is reserved for PROCESSING_VERSION")
    keyed = {"processing": PROCESSING_VERSION, **spec}
    return hashlib.sha256(canonical_json(keyed).encode()).hexdigest()[:KEY_LENGTH]


def file_sha256(path: str | os.PathLike[str], *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _array_sha256(arr: NDArray[Any]) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def write_arrays(path: str | os.PathLike[str], arrays: Mapping[str, NDArray[Any]]) -> None:
    """Write ``arrays`` as an uncompressed ``.npz`` whose bytes depend only on the arrays
    (sorted names, fixed timestamps; object arrays are refused). Written to a temporary
    file and renamed, so a reader never sees a partial file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays):
            arr = np.ascontiguousarray(arrays[name])
            if arr.dtype.hasobject:
                raise TypeError(f"array {name!r}: object arrays cannot be cached")
            buf = io.BytesIO()
            np.lib.format.write_array(buf, arr, allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_DATE)
            info.external_attr = 0o644 << 16
            zf.writestr(info, buf.getvalue())
    os.replace(tmp, target)


def read_arrays(path: str | os.PathLike[str]) -> dict[str, NDArray[Any]]:
    """Arrays written by :func:`write_arrays` (read-only)."""
    with np.load(path, allow_pickle=False) as data:
        out = {name: np.array(data[name]) for name in data.files}
    for arr in out.values():
        arr.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True)
class SourceFile:
    """A raw input file of a product: name (relative to the source's raw directory),
    size in bytes and SHA-256."""

    name: str
    size: int
    sha256: str

    @classmethod
    def of(cls, path: Path, root: Path) -> SourceFile:
        try:
            name = path.relative_to(root).as_posix()
        except ValueError:
            name = path.name
        return cls(name, path.stat().st_size, file_sha256(path))


def licence_json(licence: Licence) -> dict[str, str]:
    out = asdict(licence)
    out["redistribution"] = str(licence.redistribution)
    return out


def licence_from_json(data: Mapping[str, str]) -> Licence:
    return Licence(
        spdx=data["spdx"],
        attribution=data["attribution"],
        citation=data["citation"],
        redistribution=Redistribution(data["redistribution"]),
        url=data.get("url", ""),
        notes=data.get("notes", ""),
    )


@dataclass(frozen=True, eq=False)
class Product:
    """A cached product: its arrays and sidecar metadata."""

    path: Path
    """The ``.npz`` file (the sidecar is the same path with ``.json``)."""
    key: str
    meta: Mapping[str, Any]
    """The sidecar: ``key``, ``spec`` (the key's inputs), ``licence``, ``provenance``,
    ``source_files``, ``arrays`` (SHA-256 per array) and source-specific ``attrs``."""

    @property
    def sidecar(self) -> Path:
        return self.path.with_suffix(".json")

    @property
    def licence(self) -> Licence:
        return licence_from_json(self.meta["licence"])

    @property
    def provenance(self) -> str:
        text: str = self.meta["provenance"]
        return text

    @property
    def attrs(self) -> Mapping[str, Any]:
        attrs: Mapping[str, Any] = self.meta.get("attrs", {})
        return attrs

    def arrays(self) -> dict[str, NDArray[Any]]:
        return read_arrays(self.path)


def _product_path(cache_dir: Path, stem: str, key: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)
    return cache_dir / f"{safe}-{key}.npz"


def write_product(
    cache_dir: str | os.PathLike[str],
    stem: str,
    spec: Mapping[str, object],
    arrays: Mapping[str, NDArray[Any]],
    *,
    licence: Licence,
    provenance: str,
    source_files: Sequence[SourceFile] = (),
    attrs: Mapping[str, object] | None = None,
) -> Product:
    """Write a product as ``<cache_dir>/<stem>-<key>.npz`` and its ``.json`` sidecar."""
    key = cache_key(spec)
    path = _product_path(Path(cache_dir), stem, key)
    write_arrays(path, arrays)
    meta: dict[str, Any] = {
        "key": key,
        "spec": json.loads(canonical_json(spec)),
        "licence": licence_json(licence),
        "provenance": provenance,
        "source_files": [asdict(f) for f in sorted(source_files, key=lambda f: f.name)],
        "arrays": {name: _array_sha256(np.asarray(arrays[name])) for name in sorted(arrays)},
        "attrs": json.loads(canonical_json(dict(attrs or {}))),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path.with_suffix(".json"))
    return Product(path, key, meta)


def read_product(
    cache_dir: str | os.PathLike[str], stem: str, spec: Mapping[str, object]
) -> Product | None:
    """The cached product for ``spec``, or ``None`` if it (or its sidecar) is missing."""
    key = cache_key(spec)
    path = _product_path(Path(cache_dir), stem, key)
    sidecar = path.with_suffix(".json")
    if not (path.is_file() and sidecar.is_file()):
        return None
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    if meta.get("key") != key:
        return None
    return Product(path, key, meta)


def verify_product(product: Product) -> bool:
    """Whether the arrays on disk still match the SHA-256 recorded in the sidecar."""
    try:
        arrays = product.arrays()
    except (OSError, ValueError):
        return False
    recorded: Mapping[str, str] = product.meta.get("arrays", {})
    if set(recorded) != set(arrays):
        return False
    return all(_array_sha256(arrays[n]) == recorded[n] for n in recorded)
