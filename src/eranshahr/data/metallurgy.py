"""Metal tool centres and dates (``docs/p7-know.md`` §3): the knowledge keys ``copper``,
``bronze`` and ``iron`` of the general knowledge layer, placed like the domestication
centres (:mod:`eranshahr.data.domestication`; the owner accepted on 2026-12-22 that this
widens P7's scripted history beyond domestication). Literature-derived facts, not fitted to
any result.

**What a key means.** A key is switched on where and when **tools that change forest
clearing** were made: axes, adzes or bill-hooks of the metal used as working tools, not
only ornaments, awls, beads or ingots (the later swidden stage counts the clearing labour
by tool; ``docs/p7-swid.md`` §4: Carneiro 1979, stone 7-8 times the labour of steel).
The date is the earliest working tools of the metal at the centre (``tools``, cal BP);
the first smelting or working of the metal at all is kept for the record (``first``).
Whether copper and bronze axes cut the clearing labour materially, or only iron does, is
not decided here (the keys only exist; ``docs/p7-know.md`` §3.1).

**Can make and can use.** At a centre the key becomes both makeable and usable
(:class:`~eranshahr.systems.knowledge.KnownKeys`); can-use then spreads with the flows of
persons, can-make does not spread in this stage.

Dates in cal BP (``1950 - BP`` is the model's calendar year). Each centre carries the
range the sources allow and a status: ``"確認済み"`` (the value was read in a source:
abstract, text, table or figure as noted; DOIs verified on Crossref), ``"要確認"`` (not read
in a source, or resting on an assumption). Regions are coarse lon/lat boxes (【仮置】 at the
100 km mesh scale) around the named sites. Only centres dated before 0 CE are listed (the
P7 window ends at 0 CE).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import shapely

from eranshahr.data.domestication import BP_ZERO

__all__ = ["METAL_CENTRES", "METAL_KEYS", "MetalCentre"]

METAL_KEYS: Final = ("copper", "bronze", "iron")
"""The metal tool keys (``copper`` includes arsenical copper; ``bronze`` is tin bronze)."""


@dataclass(frozen=True)
class MetalCentre:
    """One centre (module docstring). Dates in cal BP: ``tools`` (the switch-on: the
    earliest working tools of the metal), ``tools_range`` ``(older, younger)``, ``first``
    (the first smelting or working of the metal, for the record; ``None``: not given)."""

    key: str
    name: str
    region: tuple[tuple[float, float], ...]
    """Polygon vertices (lon, lat) in degrees."""
    what: str
    """The tools (and sites) the date rests on."""
    tools: float
    tools_range: tuple[float, float]
    first: float | None
    sources: tuple[str, ...]
    """References (``docs/references.md``) with DOI and where the value is read."""
    status: str
    """``"確認済み"`` or ``"要確認"`` (module docstring)."""
    note: str = ""

    def __post_init__(self) -> None:
        if self.key not in METAL_KEYS:
            raise ValueError(f"unknown metal key {self.key!r}")
        old, young = self.tools_range
        if not old >= self.tools >= young:
            raise ValueError(f"{self.name}: tools {self.tools} outside its range")
        if self.status not in ("確認済み", "要確認"):
            raise ValueError(f"{self.name}: status {self.status!r}")
        if len(self.region) < 3:
            raise ValueError(f"{self.name}: a region needs three vertices")

    @property
    def year(self) -> float:
        """The switch-on year in the model's calendar (``1950 - tools``)."""
        return BP_ZERO - self.tools

    @property
    def polygon(self) -> shapely.Polygon:
        return shapely.Polygon(self.region)


def _box(w: float, s: float, e: float, n: float) -> tuple[tuple[float, float], ...]:
    return ((w, s), (e, s), (e, n), (w, n))


_RR21: Final = (
    "Radivojević & Roberts 2021 (J. World Prehist. 34:195, doi:10.1007/s10963-021-09155-7)"
)
_GARF14: Final = "Garfinkel et al. 2014 (PLoS ONE 9:e92591, doi:10.1371/journal.pone.0092591)"
_ROB09: Final = "Roberts, Thornton & Pigott 2009 (Antiquity 83:1012, doi:10.1017/s0003598x00099312)"
_ERB19: Final = "Erb-Satullo 2019 (J. Archaeol. Res. 27:557, doi:10.1007/s10814-019-09129-6)"
_CLIST21: Final = (
    "Clist 2021 (in Africa, the Cradle of Human Diversity, pp. 63-110, "
    "doi:10.1163/9789004500228_005)"
)


METAL_CENTRES: Final[tuple[MetalCentre, ...]] = (
    MetalCentre(
        "copper", "South-eastern Anatolia (Çayönü, Yumuktepe)", _box(33.0, 36.0, 42.0, 39.5),
        "copper axes and tools (Yumuktepe XVI); smelting in south-west Asia", 6_950.0,
        (7_450.0, 6_450.0), 8_950.0,
        (_ROB09 + ": abstract (a single invention of smelting in south-west Asia, early sixth "
         "millennium BC)",
         _GARF14 + ": text (native copper beads, PPNB; Tal-i Iblis crucible smelting in the "
         "first quarter of the fifth millennium BC)",
         _RR21 + ": p. 213 (Tal-i Iblis)",
         "Yumuktepe XVI copper axes about 5000 BC: a search snippet only (要確認)"),
        "要確認",
        "the tool date rests on an unread source; the box covers the Anatolian sites only "
        "(the Iranian plateau is a comparison, docs/p7-know.md §4.3)",
    ),
    MetalCentre(
        "copper", "Central Balkans and lower Danube (Vinča, KGK VI, Varna)",
        _box(19.0, 41.0, 29.0, 46.0),
        "hammer-axes and chisels (Pločnik hoard; a chisel AMS-dated 5040-4840 BC)", 6_950.0,
        (6_990.0, 6_650.0), 6_950.0,
        (_RR21 + ": p. 218 (Belovode slags about 5000 BC), p. 222 (Pločnik: four hammer-axes, "
         "25 chisels; chisel 5040-4840 BC), p. 248 (massive copper implements from about "
         "5000 BC)",
         "Radivojević et al. 2010 (J. Archaeol. Sci. 37:2775, doi:10.1016/j.jas.2010.06.012): "
         "not read"),
        "確認済み",
        "an independent Balkan origin (Radivojević) against a single south-west Asian "
        "invention (Roberts et al. 2009): both kept as centres; whether the hammer-axes were "
        "felling tools or display objects is not settled (the same paper)",
    ),
    MetalCentre(
        "copper", "Old Copper Complex (Lake Superior, western Great Lakes)",
        _box(-93.0, 43.0, -83.0, 49.5),
        "cold-hammered native copper axes, knives, projectiles (foragers)", 8_500.0,
        (9_000.0, 8_000.0), None,
        ("Pompeani et al. 2021 (Radiocarbon 63:513, doi:10.1017/rdc.2021.7): abstract "
         "(organic material with 15 artefacts 8,500-3,580 cal BP)",
         "Bebber & Key 2022 (Am. Antiq. 87:267, doi:10.1017/aaq.2021.121): abstract and text "
         "(origin about 8,100 RCYBP; mining from about 8,000 cal BP; axes among the tools)",
         "Bebber et al. 2019 (Sci. Rep. 9:5756, doi:10.1038/s41598-019-42185-y): text "
         "(copper knives no more efficient than chert; utilitarian copper abandoned by "
         "about 3,000 BP)"),
        "確認済み",
        "independent; no smelting. The older end of the range is a conversion of 8,100 RCYBP "
        "(【仮置】). The abandonment by about 3,000 BP is not modelled (no loss by disuse)",
    ),
    MetalCentre(
        "bronze", "Near East, Anatolia and the Caucasus (tin bronze)",
        _box(32.0, 30.0, 50.0, 40.0),
        "tin-bronze tools of the early third millennium BC", 4_950.0, (5_450.0, 4_450.0),
        5_450.0,
        ("Radivojević et al. 2013 (Antiquity 87:1030, doi:10.1017/s0003598x0004984x): abstract "
         "(tin bronze generally believed to appear in the Near East in the early third "
         "millennium BC)",
         _GARF14 + ": text, citing others (Caucasus tin bronze in the fourth millennium BC)"),
        "要確認",
        "the date is the appearance of tin bronze, not of dated working axes",
    ),
    MetalCentre(
        "iron", "Cyprus and the southern Levant", _box(32.0, 29.5, 36.5, 36.0),
        "iron tools with growing frequency in 12th-11th century BC contexts", 2_950.0,
        (3_150.0, 2_750.0), None,
        (_ERB19 + ": p. 558 (transition usually dated 1200-1000 BC), p. 566 (Cyprus and the "
         "southern Levant early adopters), p. 567 (expansion in Iron IIA, 10th-9th c. BC)",),
        "確認済み",
    ),
    MetalCentre(
        "iron", "Anatolia (Gordion, Kerkenes)", _box(28.0, 36.0, 42.0, 42.0),
        "extensive use of iron by the ninth century BC; agricultural implements later",
        2_800.0, (3_150.0, 2_550.0), None,
        (_ERB19 + ": p. 569 (Gordion: extensive use by the ninth century BC; Kerkenes: "
         "agricultural implements, 7th-6th c. BC)",),
        "確認済み",
    ),
    MetalCentre(
        "iron", "Central Ganga plain and eastern Vindhyas (Malhar)",
        _box(81.0, 24.0, 85.0, 27.0),
        "iron sickle, ploughshare and axe at Malhar", 3_750.0, (3_950.0, 2_750.0), None,
        ("Tewari 2003 (Antiquity 77:536, doi:10.1017/s0003598x00092590): text and Tables 1-2 "
         "(Malhar about 1882-1639 cal BC)",
         "the Painted Grey Ware view (iron about 1100-800 BC): secondary only (要確認)"),
        "確認済み",
        "contradiction: Tewari's early date (tools dated by phase, stratigraphy criticised) "
        "against the conventional 1000-800 BC; Tewari's value is used, the range covers both "
        "(要所有者確認)",
    ),
    MetalCentre(
        "iron", "China (cast-iron farm tools)", _box(108.0, 30.0, 118.0, 38.0),
        "cast-iron agricultural implements (adzes, hoes at Laohekou)", 2_500.0,
        (2_550.0, 2_350.0), 2_700.0,
        ("Liu & Wood 2025 (Internet Archaeol. 69, doi:10.11141/ia.69.14): text (cast iron used "
         "widely for agricultural implements about 600-500 BC; bloomery iron from the 8th "
         "century BC)",),
        "確認済み",
        "the Chinese Bronze Age had no significant metal farm tools (the same source): "
        "no bronze centre in China",
    ),
    MetalCentre(
        "iron", "Nok (central Nigeria)", _box(7.0, 8.8, 9.0, 10.5),
        "iron smelting furnaces (tools not dated directly)", 2_500.0, (2_750.0, 2_350.0), None,
        ("Junius (Nok Eisen, thesis, Frankfurt, doi:10.21248/gups.73974): abstract (all "
         "furnaces about the middle of the first millennium BCE)",
         "Fagg Rackham et al. 2017 (Afr. Archaeol. Rev. 34:321, doi:10.1007/s10437-017-9262-2): "
         "abstract"),
        "確認済み",
        "the date is smelting, assumed to be the first working tools; an independent "
        "sub-Saharan origin is debated (Alpern 2005, doi:10.1353/hia.2005.0003)",
    ),
    MetalCentre(
        "iron", "Western Central African Republic and northern Cameroon",
        _box(13.5, 2.5, 17.0, 7.5),
        "iron working (Gbabiri, Zili)", 2_650.0, (2_750.0, 2_350.0), None,
        (_CLIST21 + ": p. 77 (Gbabiri 2640 BP, Zili 2630 BP)",
         "Clist 2012 (J. Afr. Archaeol. 10:71, doi:10.3213/2191-5784-10205): abstract (a "
         "robust start after 800 cal BC)"),
        "確認済み",
        "smelting dates assumed to be the first working tools; Holl 2020's 3000-2500 BC is "
        "rejected by four published critiques (titles only)",
    ),
)  # fmt: skip
"""The centres (module docstring); values and their reading in ``docs/p7-know.md`` §4."""
