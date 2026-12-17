"""Stable, deterministic feature IDs.

A feature ID is a string ``"<namespace>:<key>"``:

- ``namespace`` names the kind of thing (``polity``, ``city``, ``road``, ...), matching
  ``[a-z][a-z0-9_]*``.
- ``key`` is either chosen by the author (``polity:sasanian``, ``city:42``), matching
  ``[A-Za-z0-9_.-]+``, or *derived* (``polity:~3fa9c2e1b04d7a65``) from parent IDs and an
  operation, such as the two faces produced by splitting a face.

IDs never involve randomness, wall-clock time or process state: the same scenario always
produces the same IDs, so label tables (names keyed by ID, kept outside the core) and
saved outputs stay valid across runs. The core never stores names; an author key is an
identifier, not a display name.
"""

from __future__ import annotations

import functools
import hashlib
import re
from collections.abc import Collection, Iterable
from typing import NewType

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "FeatureId",
    "derived_id",
    "feature_id",
    "geometry_salt",
    "is_derived",
    "key_of",
    "namespace_of",
    "next_id",
    "parse_id",
]

FeatureId = NewType("FeatureId", str)
"""``"<namespace>:<key>"``; build with :func:`feature_id` or :func:`derived_id`."""

_NAMESPACE = re.compile(r"[a-z][a-z0-9_]*")
_KEY = re.compile(r"[A-Za-z0-9_.\-]+")
_DERIVED = re.compile(r"~[0-9a-f]{16}")
_OPERATION = re.compile(r"[a-z][a-z0-9_]*")


def _check_namespace(namespace: str) -> str:
    if not _NAMESPACE.fullmatch(namespace):
        raise ValueError(f"invalid namespace {namespace!r}: must match [a-z][a-z0-9_]*")
    return namespace


def feature_id(namespace: str, key: str | int) -> FeatureId:
    """An author-chosen ID, e.g. ``feature_id("polity", "sasanian")`` or ``("city", 7)``."""
    _check_namespace(namespace)
    if isinstance(key, bool):
        raise TypeError("a key must be a str or int, not bool")
    if isinstance(key, int):
        if key < 0:
            raise ValueError(f"integer keys must be non-negative, got {key}")
        key = str(key)
    if not _KEY.fullmatch(key):
        raise ValueError(f"invalid key {key!r}: must match [A-Za-z0-9_.-]+")
    return FeatureId(f"{namespace}:{key}")


@functools.lru_cache(maxsize=1 << 16)
def parse_id(text: str) -> FeatureId:
    """Validate ``text`` as a feature ID (author-chosen or derived) and return it
    (memoised: a border state validates every unit's id at each change; G6 profile)."""
    namespace, sep, key = text.partition(":")
    if not sep:
        raise ValueError(f"invalid feature id {text!r}: expected '<namespace>:<key>'")
    _check_namespace(namespace)
    if not (_KEY.fullmatch(key) or _DERIVED.fullmatch(key)):
        raise ValueError(f"invalid feature id {text!r}: bad key {key!r}")
    return FeatureId(text)


def namespace_of(fid: FeatureId) -> str:
    return fid.partition(":")[0]


def key_of(fid: FeatureId) -> str:
    return fid.partition(":")[2]


def is_derived(fid: FeatureId) -> bool:
    """Whether ``fid`` was produced by :func:`derived_id`."""
    return key_of(fid).startswith("~")


def derived_id(
    parents: FeatureId | Iterable[FeatureId],
    operation: str,
    index: int = 0,
    *,
    namespace: str | None = None,
    salt: str = "",
) -> FeatureId:
    """The ID of the ``index``-th feature produced by ``operation`` on ``parents``.

    A pure function of its arguments: the parents are de-duplicated and sorted first, so
    ``merge(a, b)`` and ``merge(b, a)`` give the same ID. ``namespace`` defaults to the
    parents' common namespace (required if they differ). ``salt`` distinguishes repeated
    applications of the same operation to the same parents when that matters (for example
    the time of the change, formatted with ``repr``).

    The key is the first 64 bits of a BLAKE2b digest, written as ``~`` and 16 hex digits.
    """
    plist = [parents] if isinstance(parents, str) else list(parents)
    if not plist:
        raise ValueError("derived_id needs at least one parent")
    unique = sorted({parse_id(p) for p in plist})
    if namespace is None:
        spaces = {namespace_of(p) for p in unique}
        if len(spaces) != 1:
            raise ValueError(f"parents span namespaces {sorted(spaces)}; pass namespace=")
        namespace = spaces.pop()
    _check_namespace(namespace)
    if not _OPERATION.fullmatch(operation):
        raise ValueError(f"invalid operation {operation!r}: must match [a-z][a-z0-9_]*")
    if index < 0:
        raise ValueError(f"index must be non-negative, got {index}")
    payload = "\x1e".join(["\x1f".join(unique), operation, str(index), salt, namespace])
    digest = hashlib.blake2b(payload.encode(), digest_size=8).hexdigest()
    return FeatureId(f"{namespace}:~{digest}")


def geometry_salt(points: ArrayLike) -> str:
    """A ``salt`` for :func:`derived_id` that fingerprints coordinates (``(k, 2)`` metres).

    Used when the same operation on the same parents can produce different geometry, e.g.
    splitting a face along different paths: ``derived_id(f, "split", 0,
    salt=geometry_salt(path))``. The 16 hex digits are a BLAKE2b digest of the
    coordinates as little-endian float64 (``-0.0`` counts as ``0.0``), so they are
    identical across processes and platforms.
    """
    arr = np.ascontiguousarray(np.asarray(points, dtype="<f8") + 0.0)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"points must have shape (k, 2), got {arr.shape}")
    return hashlib.blake2b(arr.tobytes(), digest_size=8).hexdigest()


def next_id(namespace: str, taken: Collection[str]) -> FeatureId:
    """The author-style ID ``namespace:<k>`` with the smallest integer ``k >= 0`` not in
    ``taken``: deterministic allocation without hidden counters."""
    _check_namespace(namespace)
    used = set()
    prefix = f"{namespace}:"
    for fid in taken:
        if fid.startswith(prefix) and fid[len(prefix) :].isdigit():
            used.add(int(fid[len(prefix) :]))
    k = 0
    while k in used:
        k += 1
    return FeatureId(f"{prefix}{k}")
