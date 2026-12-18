"""Straits and land bridges per sea level (S0, ``docs/sea-level.md`` §7; extends the
``ocean-4`` openness table, ``docs/ocean-currents.md`` §5 4).

A :class:`Passage` is a box with two probes. For a **strait** the probes are the deepest
cells of two basin boxes and the threshold ``T`` is the closing level: the probes are
4-connected through cells below the sea level inside the box iff the level is above
``T`` (the sill). For a **land bridge** the probes are the highest cells of two land
boxes and the threshold ``B`` is the bridge level: the probes are 8-connected through
cells at or above the level inside the box iff the level is at or below ``B``. Both are
found by bisection to 0.01 m on an elevation window (rows northward). Only the box is
searched: a connection around it does not count (as in ``ocean-4``).

The literature values in :data:`PASSAGES` are the **references** of
``docs/p7-design.md`` §4.2 (all 要確認 there); they are compared, never used. The rule
(fixed before computing): a threshold inside the reference range **agrees**, within
10 m of it is **near**, else **disagrees**.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import scipy.ndimage as ndi
from numpy.typing import NDArray

__all__ = [
    "NEAR_M",
    "PASSAGES",
    "Passage",
    "Threshold",
    "Window",
    "agreement",
    "bridge_level",
    "closing_level",
    "joined_at",
    "passage_threshold",
    "states",
]

NEAR_M: Final = 10.0
_EIGHT: Final = np.ones((3, 3), dtype=bool)

type Box = tuple[float, float, float, float]
"""(west, south, east, north) degrees."""


@dataclass(frozen=True)
class Passage:
    """A strait or land bridge (module docstring). ``reference``: the literature range
    of the threshold (m; ``None`` where none was given), with ``reference_note``."""

    name: str
    kind: Literal["strait", "bridge"]
    box: Box
    probe_a: Box
    probe_b: Box
    reference: tuple[float, float] | None = None
    reference_note: str = ""


# fmt: off
PASSAGES: Final = (
    # land bridges: the probes are the highest cells of two land boxes
    Passage("Doggerland (England-France)", "bridge", (-6.0, 49.0, 9.0, 56.0),
            (-2.0, 51.0, 0.0, 53.0), (2.0, 49.5, 5.0, 50.5), (-30.0, -20.0),
            "Britain joined to the continent below about -20 to -30 m"),
    Passage("Beringia (Chukotka-Alaska)", "bridge", (-180.0, 60.0, -155.0, 70.0),
            (-178.0, 64.5, -172.0, 66.5), (-166.0, 64.5, -162.0, 66.0), (-55.0, -45.0),
            "land below about -50 m"),
    Passage("Sahul (New Guinea-Australia)", "bridge", (135.0, -16.0, 150.0, -1.0),
            (141.0, -7.0, 146.0, -4.0), (142.0, -16.0, 145.0, -13.0), (-15.0, -10.0),
            "Torres Strait land below about -10 to -15 m"),
    Passage("Sunda (Malaya-Sumatra)", "bridge", (95.0, -9.0, 120.0, 8.0),
            (101.0, 3.5, 102.5, 5.5), (100.0, -1.5, 101.5, 0.0), (-50.0, -40.0),
            "Sunda shelf largely land below about -40 to -50 m"),
    Passage("Sunda (Malaya-Borneo)", "bridge", (95.0, -9.0, 120.0, 8.0),
            (101.0, 3.5, 102.5, 5.5), (114.0, 0.0, 116.0, 2.5), (-50.0, -40.0),
            "Sunda shelf largely land below about -40 to -50 m"),
    Passage("Sunda (Malaya-Java)", "bridge", (95.0, -9.0, 120.0, 8.0),
            (101.0, 3.5, 102.5, 5.5), (109.5, -8.0, 111.0, -7.0), (-50.0, -40.0),
            "Sunda shelf largely land below about -40 to -50 m"),
    Passage("Bab el-Mandeb (Africa-Arabia)", "bridge", (41.0, 11.5, 45.5, 16.0),
            (41.5, 12.0, 42.5, 13.0), (43.5, 13.0, 44.5, 14.0), (-math.inf, -140.0),
            "no land bridge at any level of the last 120 kyr"),
    Passage("Lombok (Bali-Lombok)", "bridge", (115.2, -9.3, 116.4, -7.9),
            (115.2, -8.6, 115.6, -8.2), (116.0, -8.8, 116.4, -8.3), (-math.inf, -140.0),
            "never closes (deep): no land bridge"),
    Passage("Bosporus (Thrace-Anatolia)", "bridge", (28.5, 40.6, 29.6, 41.5),
            (28.6, 41.0, 28.9, 41.3), (29.2, 40.85, 29.55, 41.15), (-40.0, -30.0),
            "sill about -35 m (要確認)"),
    # straits (ocean-4's boxes and basins, scripts/ocean7_straits.py)
    Passage("Bab el-Mandeb", "strait", (41.0, 11.5, 45.5, 16.0),
            (41.5, 15.0, 42.5, 16.0), (44.0, 11.5, 45.5, 12.3), (-math.inf, -120.0),
            "remains a strait at every level of the last 120 kyr (p7-design §4.2)"),
    Passage("Hormuz", "strait", (54.5, 24.5, 58.5, 27.5),
            (54.5, 25.5, 55.5, 26.8), (57.5, 24.5, 58.5, 25.5)),
    Passage("Palk (Adam's Bridge)", "strait", (78.5, 8.0, 80.5, 10.5),
            (78.5, 8.0, 79.5, 8.6), (79.2, 9.6, 79.9, 10.2)),
    Passage("Sunda", "strait", (104.5, -7.5, 107.0, -5.0),
            (104.6, -7.5, 105.5, -6.8), (106.2, -5.5, 107.0, -5.0)),
    Passage("Karimata", "strait", (104.5, -5.5, 111.5, 2.5),
            (107.5, -5.0, 110.0, -4.5), (106.0, 1.0, 108.0, 2.0)),
    Passage("Lombok", "strait", (115.2, -9.3, 116.4, -7.9),
            (115.5, -9.3, 116.2, -9.0), (115.5, -8.1, 116.2, -7.9), (-math.inf, -140.0),
            "never closes over the last 120 kyr"),
    Passage("Torres", "strait", (140.5, -11.8, 145.0, -8.5),
            (140.5, -11.0, 141.3, -9.5), (144.0, -11.0, 145.0, -9.0), (-15.0, -10.0),
            "Torres Strait land below about -10 to -15 m"),
    Passage("Bass", "strait", (143.0, -42.0, 150.0, -37.0),
            (143.0, -40.5, 144.0, -39.0), (149.0, -40.0, 150.0, -38.5)),
    Passage("Korea (Tsushima)", "strait", (127.5, 32.5, 131.5, 36.5),
            (127.5, 32.5, 128.5, 33.2), (130.5, 35.8, 131.5, 36.5)),
    Passage("Tsugaru", "strait", (139.0, 40.8, 142.0, 42.0),
            (139.0, 41.0, 139.6, 41.8), (141.5, 41.0, 142.0, 41.8)),
    Passage("Bering", "strait", (-173.0, 62.5, -165.0, 68.5),
            (-173.0, 62.5, -170.0, 63.5), (-170.0, 67.5, -167.0, 68.5), (-55.0, -45.0),
            "Beringia land below about -50 m"),
    Passage("Gibraltar", "strait", (-7.0, 35.5, -4.5, 36.5),
            (-7.0, 35.5, -6.5, 36.0), (-5.0, 35.8, -4.5, 36.3)),
    Passage("Dardanelles", "strait", (25.5, 39.5, 28.0, 41.0),
            (25.5, 39.5, 26.0, 40.0), (27.4, 40.7, 27.9, 40.9)),
    Passage("Bosporus", "strait", (28.5, 40.6, 29.6, 41.5),
            (28.5, 40.7, 29.0, 40.9), (29.2, 41.3, 29.6, 41.5), (-40.0, -30.0),
            "sill about -35 m (要確認)"),
)
# fmt: on
"""The passages: land bridges named in ``docs/p7-design.md`` §4.2, and ``ocean-4``'s
fourteen straits (same boxes and basins)."""


@dataclass(frozen=True, eq=False)
class Window:
    """An elevation window (m, rows northward; NaN: no data) whose south-west corner
    is (``west``, ``south``), cells of ``d`` degrees."""

    z: NDArray[np.float32]
    west: float
    south: float
    d: float

    def cells(self, box: Box) -> tuple[slice, slice]:
        w, s, e, n = box
        r0 = round((s - self.south) / self.d)
        r1 = round((n - self.south) / self.d)
        c0 = round((w - self.west) / self.d)
        c1 = round((e - self.west) / self.d)
        ny, nx = self.z.shape
        if not (0 <= r0 < r1 <= ny and 0 <= c0 < c1 <= nx):
            raise ValueError(f"box {box} is outside the window")
        return slice(r0, r1), slice(c0, c1)

    def lonlat(self, rc: tuple[int, int]) -> tuple[float, float]:
        return (self.west + (rc[1] + 0.5) * self.d, self.south + (rc[0] + 0.5) * self.d)


def _probe(win: Window, box: Box, *, highest: bool) -> tuple[int, int]:
    rs, cs = win.cells(box)
    sub = win.z[rs, cs]
    if not np.isfinite(sub).any():
        raise ValueError(f"probe box {box} has no data")
    k = int(np.nanargmax(sub) if highest else np.nanargmin(sub))
    r, c = divmod(k, sub.shape[1])
    return rs.start + r, cs.start + c


def _bisect(joined: Callable[[float], bool], lo: float, hi: float, *, rising: bool) -> float:
    """The threshold of a monotone ``joined`` to 0.01 m. ``rising``: joined above it
    (returns the level just above, as ``ocean-4``); else joined at or below it (returns
    the highest joined level found)."""
    while hi - lo > 0.01:
        mid = 0.5 * (lo + hi)
        if joined(mid) == rising:
            hi = mid
        else:
            lo = mid
    return hi if rising else lo


def closing_level(
    z: NDArray[np.float32], a: tuple[int, int], b: tuple[int, int], *, lo: float = -2000.0,
    hi: float = 100.0,
) -> float:  # fmt: skip
    """Closing level of a strait between cells ``a`` and ``b`` of ``z`` (NaN if they are
    not joined at ``hi`` or already joined at ``lo``)."""

    def joined(level: float) -> bool:
        lab, _n = ndi.label(np.isfinite(z) & (z < level))
        return bool(lab[a] > 0 and lab[a] == lab[b])

    if not joined(hi) or joined(lo):
        return math.nan
    return _bisect(joined, lo, hi, rising=True)


def bridge_level(
    z: NDArray[np.float32], a: tuple[int, int], b: tuple[int, int], *, lo: float = -2000.0
) -> float:
    """Bridge level between land cells ``a`` and ``b`` of ``z``: the highest sea level at
    which they are joined by land (NaN if not even at ``lo``)."""

    def joined(level: float) -> bool:
        lab, _n = ndi.label(np.isfinite(z) & (z >= level), structure=_EIGHT)
        return bool(lab[a] > 0 and lab[a] == lab[b])

    hi = float(min(z[a], z[b])) + 0.02  # one probe is under water here: not joined
    if not joined(lo):
        return math.nan
    return _bisect(joined, lo, hi, rising=False)


@dataclass(frozen=True)
class Threshold:
    passage: str
    kind: str
    level: float
    probe_a: tuple[float, float]
    probe_b: tuple[float, float]
    probe_a_elev: float
    probe_b_elev: float


def passage_threshold(p: Passage, win: Window) -> Threshold:
    """The threshold of ``p`` on ``win`` (which must contain its box)."""
    rs, cs = win.cells(p.box)
    sub = Window(win.z[rs, cs], win.west + cs.start * win.d, win.south + rs.start * win.d, win.d)
    highest = p.kind == "bridge"
    a = _probe(sub, p.probe_a, highest=highest)
    b = _probe(sub, p.probe_b, highest=highest)
    level = bridge_level(sub.z, a, b) if highest else closing_level(sub.z, a, b)
    return Threshold(
        p.name, p.kind, level, sub.lonlat(a), sub.lonlat(b), float(sub.z[a]), float(sub.z[b])
    )


def joined_at(kind: str, threshold: float, level: float) -> bool:
    """Whether the passage joins its two sides at ``level``: a strait's two seas (level
    above the closing level), a bridge's two lands (level at or below the bridge
    level)."""
    if math.isnan(threshold):
        return False
    return level > threshold if kind == "strait" else level <= threshold


def agreement(threshold: float, reference: tuple[float, float] | None) -> str:
    """``agree`` / ``near`` / ``disagree`` / ``no reference`` (module docstring)."""
    if reference is None:
        return "no reference"
    lo, hi = reference
    if math.isnan(threshold):
        return "disagree"
    if lo <= threshold <= hi:
        return "agree"
    gap = lo - threshold if threshold < lo else threshold - hi
    return "near" if gap <= NEAR_M else "disagree"


def states(kind: str, threshold: float, levels: Sequence[int]) -> list[bool]:
    """:func:`joined_at` at each level."""
    return [joined_at(kind, threshold, float(lv)) for lv in levels]
