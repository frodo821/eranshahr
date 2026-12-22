"""The yield ramps ``y_i(t)`` of the P7 crops (``docs/p7-yield.md``): the dated factors
``r_k(t)`` of :class:`~eranshahr.systems.livelihoods_world.YieldRamp` per knowledge key,
relative to the mature yields of the global table (``WorldLandParams``, ~0 CE values).

Literature-derived and not fitted to any result. The labels (``docs/p7-yield.md`` §2):
"supported" (the number read in the source), "範囲だけ" (bounds, a proxy or a secondary
citation), "【仮置】" (no source). Most values are 範囲だけ, every shape is 【仮置】 except
the maize curve. Calendar years, astronomical (``-7050`` = 7050 BCE).

**Form** (all crops but maize): ``ln r`` linear from ``r0`` at the key's first
domestication completion (:func:`~eranshahr.data.domestication.first_year`) to 1 at
``D`` years later. Each key has one ramp in calendar time from its first centre: later
centres of the same key (sorghum and pearl millet 2050 BCE, African rice 50 BCE, yams
550 BCE, taro 5000 BCE) take the first centre's factor of their year (a limitation, §2).

**Maize**: Turchin et al. 2021 (The Holocene 31:1055, doi:10.1177/0959683621994644; ORA
accepted manuscript, Fig. 2a-b captions and p. 7) fit Kirkby 1973's Oaxaca data: yield
``Y = -0.03 L + 0.013 L²`` t/ha (``L`` cob length, cm) and ``L = 21.2 + 0.0031 (T - 5000)
+ 9.9e-8 (T - 5000)²`` (``T`` the signed year): 15 kg/ha at 3000 BCE, 116 at 2000 BCE,
624 at 0 CE; 800 kg/ha (the table's value) at about 422 CE. The points are the curve
every 250 years over the 800 kg/ha of the table; before 3000 BCE the curve is 0 or
negative (no data before 5000 BCE), and the factor is held at the 3000 BCE value (0.019,
【仮置】: a positive floor).
"""

from __future__ import annotations

from typing import Final

from eranshahr.systems.livelihoods_world import YieldRamp

__all__ = ["MAIZE_POINTS", "YIELD_RAMPS", "geometric"]


def geometric(start: float, r0: float, years: float) -> tuple[tuple[float, float], ...]:
    """``ln r`` linear from ``r0`` at ``start`` to 1 at ``start + years``."""
    return ((start, r0), (start + years, 1.0))


def _turchin(t: float) -> float:
    length = 21.2 + 0.0031 * (t - 5000.0) + 9.9e-8 * (t - 5000.0) ** 2
    return (-0.03 * length + 0.013 * length**2) / 0.8


MAIZE_POINTS: Final = (
    *((float(t), round(_turchin(float(t)), 4)) for t in range(-3000, 1, 250)),
    (422.0, 1.0),
)
"""Turchin et al. 2021's maize over the table's 800 kg/ha (module docstring; supported,
from the fitted curve: 0.019 at 3000 BCE, 0.145 at 2000 BCE, 0.779 at 0 CE)."""

# the first completions (data.domestication): winter cereals 7050 BCE, rice 4050 BCE,
# millet 5550 BCE, roots 7050 BCE, potato 2550 BCE, date palm 3050 BCE
_CEREALS, _RICE, _MILLET = -7050.0, -4050.0, -5550.0
_ROOTS, _POTATO, _DATES = -7050.0, -2550.0, -3050.0

_MAIN: Final = {
    # Araus et al. 2014 (doi:10.1038/ncomms4953) Suppl. Data 1, barley: about 0.42 t/ha at
    # 9.5-8.6 ka vs 0.78 at 3.2-2.0 ka (0.54; kernel weight about 0.5). r0 範囲だけ; D
    # 【仮置】 (barley at the late level by 8.0 ka, kernel weight by about 3 ka)
    "winter_cereals": (0.55, 2000.0),
    # Fuller 2020 (doi:10.14324/111.444.ai.2020.08) Table 1: 850 kg/ha early domestic; Qin &
    # Fuller 2019 (doi:10.1007/978-981-32-9256-7_9): Han about 1,000; Zheng et al. 2009
    # (doi:10.1038/npre.2009.2853.1): 830 -> 950 kg/ha over about 1,500 years. 範囲だけ
    "rice": (0.85, 1500.0),
    # Stevens, Zhuang & Fuller 2024 (doi:10.1017/ehs.2024.31) p. 13: yields "approximately
    # doubled over the course of the Yangshao era" (5000-3000 BC). 範囲だけ
    "millet": (0.5, 2500.0),
}
_LO: Final = {  # the slow, low end of the bands (docs/p7-yield.md §3)
    "winter_cereals": (0.5, 4000.0),
    "rice": (0.83, 2500.0),
    "millet": (0.5, 2500.0),
    # no source: the generic 【仮置】 ramp (docs/p7-yield.md §2.4)
    "roots": (0.5, 2000.0),
    "potato": (0.5, 2000.0),
    "date_palm": (0.5, 2000.0),
}
_HI: Final = {  # the fast, high end
    "winter_cereals": (0.65, 1000.0),
    "rice": (0.9, 1200.0),
    "millet": (0.6, 2000.0),
}
_START: Final = {
    "winter_cereals": _CEREALS, "rice": _RICE, "millet": _MILLET,
    "roots": _ROOTS, "potato": _POTATO, "date_palm": _DATES,
}  # fmt: skip


def _ramp(spec: dict[str, tuple[float, float]]) -> YieldRamp:
    pts = {k: geometric(_START[k], r0, d) for k, (r0, d) in spec.items()}
    return YieldRamp({**pts, "maize": MAIZE_POINTS})


YIELD_RAMPS: Final[dict[str, YieldRamp]] = {
    "main": _ramp(_MAIN),
    "lo": _ramp(_LO),
    "hi": _ramp(_HI),
}
"""``main``: the registered ramp; ``lo`` / ``hi``: the band ends (``docs/p7-yield.md``
§3). Roots, potato and the date palm have no ramp in ``main`` and ``hi`` (no source,
【仮置】) and the generic ``r0`` 0.5, ``D`` 2,000 years in ``lo``. Maize is the same
curve in all three (one fit, no band)."""
