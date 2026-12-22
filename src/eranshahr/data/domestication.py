"""Domestication centres and dates (P7-4, ``docs/p7-agri.md`` §1, ``docs/p7-design.md`` §7.1).

The only scripted history of P7 (the owner's decision of 2026-12-18): where and when each
crop and herd animal the global livelihood table uses (the availability keys of
:mod:`eranshahr.systems.livelihoods_world`) became a domesticate, and the horse (the
owner's decision: an input, for the mounted herders of later stages). Literature-derived
facts, not fitted to any result.

**The date** that switches a key on at its centre is the **completion of domestication**
(the owner's decision 7 of ``docs/p7-design.md`` §12: the time from which the crop is a
food livelihood at the yields of the G4 table): the domestication syndrome fixed in the
archaeological record (non-shattering cereals predominant, domestic-size animals, domestic
cobs), not the first cultivation, which the table keeps for the record. Every date is in
calibrated years BP (before 1950); :meth:`DomesticationCentre.year` turns it into the
model's calendar year (``1950 - BP``, astronomical; the one-year offset around 0 is
ignored). Where a primary source gives no completion, the end of the bar of documented
morphological change in Larson et al. 2014 Fig. 2 ("the latest time by which
domestication occurred", read from the figure to about ±0.1 ka) is used. Each centre
carries the range the sources allow and a status: ``"確認済み"`` (the value was read in
the source: abstract, text or figure as noted; the DOIs verified on Crossref 2026-12-18),
``"要確認"`` (the value was not read in a source, or rests on an assumption).

**The region** is a coarse lon/lat polygon (degrees, 【仮置】 at the 100 km mesh scale)
around the sites the sources name; the key switches on at every mesh node inside it
(:func:`centre_nodes`; the nearest node to its centroid if none is inside).

**Keys without a centre.** ``qanat`` is a technique (first millennium BCE, Iran;
``crop_ranges``), not a domestication: it has no centre here, so with the crop knowledge
on it is never known (the owner's decision is pending, ``docs/p7-agri.md`` §6). The
region rules ``tsetse``, ``camelids`` and ``inhabited`` are not knowledge.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np
import shapely
from numpy.typing import NDArray

from eranshahr.mesh.spec import Mesh

__all__ = [
    "BP_ZERO",
    "DOMESTICATION_CENTRES",
    "KNOWLEDGE_KEYS",
    "DomesticationCentre",
    "centre_nodes",
    "centres_of",
    "first_year",
]

BP_ZERO: Final = 1950.0
"""Calendar year of 0 BP."""

KNOWLEDGE_KEYS: Final = (
    "winter_cereals",
    "rice",
    "millet",
    "roots",
    "maize",
    "potato",
    "date_palm",
    "livestock",
    "qanat",
    "horse",
)
"""The keys of the crop knowledge: every availability key the global livelihoods read
(``WORLD_LIVELIHOODS``' ``crop`` column and the herds' ``livestock``) and the horse."""


@dataclass(frozen=True)
class DomesticationCentre:
    """One centre (module docstring). Dates in cal BP: ``completion`` (the switch-on),
    ``completion_range`` ``(older, younger)``, ``cultivation`` (first cultivation or
    management, for the record; ``None``: not given)."""

    key: str
    """The knowledge key (:data:`KNOWLEDGE_KEYS`)."""
    name: str
    region: tuple[tuple[float, float], ...]
    """Polygon vertices (lon, lat) in degrees."""
    taxa: str
    completion: float
    completion_range: tuple[float, float]
    cultivation: float | None
    sources: tuple[str, ...]
    """References (``docs/references.md``) with DOI and where the value is read."""
    status: str
    """``"確認済み"`` or ``"要確認"`` (module docstring)."""
    note: str = ""

    def __post_init__(self) -> None:
        if self.key not in KNOWLEDGE_KEYS:
            raise ValueError(f"unknown knowledge key {self.key!r}")
        old, young = self.completion_range
        if not old >= self.completion >= young:
            raise ValueError(f"{self.name}: completion {self.completion} outside its range")
        if self.status not in ("確認済み", "要確認"):
            raise ValueError(f"{self.name}: status {self.status!r}")
        if len(self.region) < 3:
            raise ValueError(f"{self.name}: a region needs three vertices")

    @property
    def year(self) -> float:
        """The switch-on year in the model's calendar (``1950 - completion``)."""
        return BP_ZERO - self.completion

    @property
    def polygon(self) -> shapely.Polygon:
        return shapely.Polygon(self.region)


_LARSON: Final = "Larson et al. 2014 (PNAS 111:6139, doi:10.1073/pnas.1323964111)"
_FULLER14: Final = "Fuller et al. 2014 (PNAS 111:6147, doi:10.1073/pnas.1308937110)"
_TANNO: Final = "Tanno & Willcox 2006 (Science 311:1886, doi:10.1126/science.1124635)"
_ZEDER08: Final = "Zeder 2008 (PNAS 105:11597, doi:10.1073/pnas.0801317105)"
_ZEDER11: Final = "Zeder 2011 (Curr. Anthropol. 52:S221, doi:10.1086/659307)"


def _box(w: float, s: float, e: float, n: float) -> tuple[tuple[float, float], ...]:
    return ((w, s), (e, s), (e, n), (w, n))


DOMESTICATION_CENTRES: Final[tuple[DomesticationCentre, ...]] = (
    DomesticationCentre(
        "winter_cereals", "Fertile Crescent (wheat, barley)", _box(35.0, 32.0, 48.0, 38.5),
        "einkorn, emmer, barley", 9_000.0, (9_500.0, 8_300.0), 11_500.0,
        (_TANNO + ": abstract (non-shattering from about 9,500 BP, shattering still common "
         "about 7,500 BP)",
         _FULLER14 + ": Fig. 2 (einkorn, emmer, barley about 100 % non-shattering at "
         "8,500-8,300 BP)",
         _LARSON + ": Fig. 2 (morphological change: wheat 11.0-9.0, barley 10.5-9.0 ka)",
         _ZEDER11 + ": abstract (management from at least 11,500 cal BP)"),
        "確認済み",
    ),
    DomesticationCentre(
        "livestock", "Fertile Crescent (sheep, goat, cattle, pig)",
        _box(36.0, 32.0, 48.0, 39.0),
        "sheep, goat, cattle, pig", 9_000.0, (9_500.0, 8_000.0), 10_500.0,
        (_ZEDER08 + ": text (clear-cut morphological responses not evident until about "
         "9,500-9,000 BP; management from 11,000-10,500)",
         _LARSON + ": Fig. 2 (sheep, goat 9.8-8.0; cattle 10.25-8.0; pig 10.2-9.0 ka)",
         "Zeder & Hesse 2000 (Science 287:2254, doi:10.1126/science.287.5461.2254): "
         "abstract (managed goats at Ganj Dareh about 10,000 cal BP)"),
        "確認済み",
    ),
    DomesticationCentre(
        "livestock", "Central Andes (llama, alpaca)", _box(-76.0, -18.0, -66.0, -9.0),
        "llama, alpaca", 4_000.0, (6_000.0, 3_000.0), None,
        (_LARSON + ": Fig. 2 (morphological change: llama 6.0-4.0, alpaca 5.0-3.0 ka)",
         "Wheeler 1995 (Biol. J. Linn. Soc. 54:271, doi:10.1016/0024-4066(95)90021-7): "
         "no date in the abstract (要確認)"),
        "確認済み",
        "the Andean herds of the global table (the camelids' highland rule); 4,000 kept by "
        "the owner (2026-12-18) though Yacobaccio 2021 puts the first size change at "
        "about 7,100 cal BP (docs/p7-agri.md §8)",
    ),
    DomesticationCentre(
        "rice", "Lower Yangtze (Asian rice)", _box(116.0, 28.0, 122.5, 32.5),
        "Oryza sativa japonica", 6_000.0, (6_500.0, 5_000.0), 7_600.0,
        ("Fuller 2011 (Rice 4:78, doi:10.1007/s12284-011-9078-7): abstract (domestication "
         "finished around 6,500-6,000 years ago in China)",
         "Fuller et al. 2009 (Science 323:1607, doi:10.1126/science.1166605): abstract "
         "(non-shattering 27 % -> 39 % at 6,900-6,600 BP)",
         _FULLER14 + ": Fig. 2 (about 58 % at 5.9 ka, 90 % at 4.5 ka; weedy rice keeps "
         "the share below 100 %)",
         _LARSON + ": Fig. 2 (morphological change 7.55-5.0 ka)"),
        "確認済み",
    ),
    DomesticationCentre(
        "rice", "Inner Niger delta (African rice)", _box(-6.0, 13.0, -2.0, 16.5),
        "Oryza glaberrima", 2_000.0, (2_500.0, 2_000.0), 3_500.0,
        ("Cubry et al. 2018 (Curr. Biol. 28:2274, doi:10.1016/j.cub.2018.05.066): "
         "abstract (cultivation strongly expanded 2,000 years ago)",
         _LARSON + ": Fig. 2 (latest by about 2.05 ka)"),
        "確認済み",
    ),
    DomesticationCentre(
        "millet", "Northern China (broomcorn and foxtail millet)",
        _box(105.0, 33.0, 118.0, 40.5),
        "Panicum miliaceum, Setaria italica", 7_500.0, (8_000.0, 7_000.0), 10_300.0,
        (_FULLER14 + ": text (cultivars had evolved by 8000-7500 BP for north Chinese "
         "millets)",
         _LARSON + ": Fig. 2 (broomcorn 8.0, foxtail 7.4 ka)",
         "Lu et al. 2009 (PNAS 106:7367, doi:10.1073/pnas.0900158106): abstract (Cishan "
         "broomcorn millet 10,300-8,700 cal BP)",
         "Yang et al. 2012 (PNAS 109:3726, doi:10.1073/pnas.1115430109): abstract (millet "
         "use 11,500-9,500 cal BP)"),
        "確認済み",
    ),
    DomesticationCentre(
        "millet", "Eastern Sudan (sorghum)", _box(32.0, 13.0, 37.0, 17.5),
        "Sorghum bicolor", 4_000.0, (4_500.0, 3_700.0), 5_550.0,
        ("Winchell et al. 2017 (Curr. Anthropol. 58:673, doi:10.1086/693898): pp. 674-675 "
         "and Discussion (KG23 3600-3100 BC with wild and domestic types; domestic "
         "cultivar in India by 2000-1700 BC)",
         _LARSON + ": Fig. 2 (latest by 4.05 ka)"),
        "確認済み",
    ),
    DomesticationCentre(
        "millet", "Western Sahel (pearl millet)", _box(-3.0, 14.0, 3.0, 20.0),
        "Pennisetum glaucum", 4_000.0, (4_500.0, 3_500.0), 5_150.0,
        (_FULLER14 + ": text (non-shattering types predominated by 4000 BP)",
         _LARSON + ": Fig. 2 (morphological change 4.5-3.5 ka)",
         "Manning et al. 2011 (J. Archaeol. Sci. 38:312, doi:10.1016/j.jas.2010.09.007): "
         "title only (要確認)"),
        "確認済み",
    ),
    DomesticationCentre(
        "roots", "New Guinea highlands (taro, banana)", _box(138.0, -7.0, 147.0, -4.5),
        "Colocasia esculenta, Musa", 6_950.0, (6_950.0, 6_440.0), 10_000.0,
        ("Denham et al. 2003 (Science 301:189, doi:10.1126/science.1085255): abstract "
         "(cultivation from 10,220-9,910; mounds 6,950-6,440 cal BP)",
         _LARSON + ": Fig. 2 (management 7.0-4.1 ka, banana latest by about 4.0 ka)"),
        "確認済み",
        "vegetatively propagated, no morphological completion: the start of mounded "
        "cultivation at Kuk (a modelling choice)",
    ),
    DomesticationCentre(
        "roots", "South-western Amazonia (manioc)", _box(-67.0, -16.0, -61.0, -10.0),
        "Manihot esculenta", 9_000.0, (10_000.0, 7_000.0), 10_350.0,
        ("Isendahl 2011 (Lat. Am. Antiq. 22:452, doi:10.7183/1045-6635.22.4.452): "
         "abstract as summarised in docs/p7-agri.md §8 (domesticated manioc spread as "
         "early as about 10,000 years ago and certainly by 7000 BC, about 9,000 BP; "
         "available over most of the Neotropics by about 6,500 BP)",
         _LARSON + ": Fig. 2 (latest by 7.04 ka)",
         "Lombardo et al. 2020 (Nature 581:190, doi:10.1038/s41586-020-2162-7): text and "
         "Fig. 1 (Manihot phytoliths 10,350 cal BP, Llanos de Moxos)",
         "Piperno 2011 (Curr. Anthropol. 52:S453, doi:10.1086/659998): no date in the "
         "abstract (要確認)"),
        "確認済み",
        "completion 9,000 BP (Isendahl: certainly by 7000 BC; the owner's decision of "
        "2026-12-18, was Larson's 7,000); range: Isendahl's earliest (about 10,000) to "
        "Larson's 7.04 ka",
    ),
    DomesticationCentre(
        "roots", "West Africa (yams)", _box(0.0, 7.0, 6.0, 12.0),
        "Dioscorea rotundata", 2_500.0, (4_500.0, 1_500.0), None,
        ("Scarcelli et al. 2019 (Sci. Adv. 5:eaaw1947, doi:10.1126/sciadv.aaw1947): "
         "Results (cultivated population from about 2,500 generations ago, a generation "
         "set to one year; northern Benin)",),
        "要確認",
        "no archaeological or morphological date: a genetic estimate under an assumed "
        "generation time",
    ),
    DomesticationCentre(
        "maize", "Central Balsas valley (maize)", _box(-102.0, 17.0, -98.0, 19.5),
        "Zea mays", 8_700.0, (9_000.0, 4_300.0), 9_000.0,
        ("Piperno et al. 2009 (PNAS 106:5019, doi:10.1073/pnas.0812525106): abstract "
         "(maize at Xihuatoxtla 8,700 cal BP)",
         _FULLER14 + ": text (non-shattering phytoliths at 8,700 BP)",
         _LARSON + ": Fig. 2 (latest by 9.0 ka)",
         "Piperno & Flannery 2001 (PNAS 98:2101, doi:10.1073/pnas.98.4.2101): abstract "
         "(domestic cobs at Guilá Naquitz 6,250 BP)"),
        "確認済み",
        "the domestic form, not the full syndrome: Tehuacán cobs of 5,300-4,950 still "
        "carry shattering alleles and many-rowed cobs date about 4,300 (Kennett et al. "
        "2020, citing others); the G4 milpa yield is of later maize",
    ),
    DomesticationCentre(
        "potato", "Central Andes (potato, quinoa)", _box(-76.0, -18.0, -67.0, -12.0),
        "Solanum tuberosum, Chenopodium quinoa", 4_500.0, (5_000.0, 3_500.0), 7_000.0,
        (_LARSON + ": Fig. 2 (potato latest by 4.55 ka, quinoa 3.5 ka; exploitation "
         "about 7-5 ka)",
         "Spooner et al. 2005 (PNAS 102:14694, doi:10.1073/pnas.0507400102): text (a "
         "single origin in southern Peru; no date)"),
        "確認済み",
    ),
    DomesticationCentre(
        "date_palm", "Persian Gulf and Mesopotamia (date palm)",
        _box(44.0, 23.0, 56.0, 31.5),
        "Phoenix dactylifera", 5_000.0, (6_000.0, 4_500.0), 7_000.0,
        (_LARSON + ": Fig. 2 (latest by 5.04 ka; exploitation 7.0-6.0 ka)",
         "Tengberg 2012 (J. Arid Environ. 86:139, doi:10.1016/j.jaridenv.2011.11.022): "
         "not read (要確認)"),
        "確認済み",
        "the range is 【仮置】 (one tick in the figure)",
    ),
    DomesticationCentre(
        "horse", "Western lower Volga-Don (DOM2 horses)", _box(38.0, 46.0, 48.0, 52.0),
        "Equus caballus (DOM2)", 4_150.0, (4_200.0, 2_950.0), 5_450.0,
        ("Librado et al. 2021 (Nature 598:634, doi:10.1038/s41586-021-04018-9): text "
         "(DOM2 prominent after about 2200 BC; all other lineages replaced by 1500-1000 BC)",
         "Outram et al. 2009 (Science 323:1332, doi:10.1126/science.1168594): abstract "
         "(Botai harnessing and milking about 3500 BC)",
         "Gaunitz et al. 2018 (Science 360:111, doi:10.1126/science.aao3297): abstract "
         "(Botai horses not ancestral to domestic horses)"),
        "確認済み",
        "the DOM2 lineage; Botai's horses (about 5.45 ka) are not its ancestors",
    ),
)  # fmt: skip
"""The centres (module docstring); values are revised in ``docs/p7-agri.md`` §1."""


def centres_of(key: str, centres: Sequence[DomesticationCentre]) -> tuple[DomesticationCentre, ...]:
    return tuple(c for c in centres if c.key == key)


def first_year(key: str, centres: Sequence[DomesticationCentre]) -> float:
    """The earliest switch-on year of ``key`` (``inf`` without a centre: never)."""
    years = [c.year for c in centres_of(key, centres)]
    return min(years) if years else float("inf")


class HasPolygon(Protocol):
    """A centre's region (:class:`DomesticationCentre`,
    :class:`~eranshahr.data.metallurgy.MetalCentre`)."""

    @property
    def polygon(self) -> shapely.Polygon: ...


def centre_nodes(centre: HasPolygon, mesh: Mesh) -> NDArray[np.intp]:
    """The mesh nodes inside the centre's polygon (lon/lat of a sphere mesh; a planar
    mesh's own coordinates), or the node nearest its centroid if none is inside."""
    if mesh.is_sphere:
        from eranshahr.space.sphere import unit_to_lonlat

        xy = unit_to_lonlat(np.asarray(mesh.nodes, dtype=np.float64))
    else:
        xy = np.asarray(mesh.nodes, dtype=np.float64)[:, :2]
    poly = centre.polygon
    inside = shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
    if inside.any():
        out: NDArray[np.intp] = np.flatnonzero(inside).astype(np.intp)
        return out
    c = poly.centroid
    d = (xy[:, 0] - c.x) ** 2 + (xy[:, 1] - c.y) ** 2
    if mesh.is_sphere:
        from eranshahr.space.sphere import lonlat_to_unit

        p = lonlat_to_unit(np.array([[c.x, c.y]]))[0]
        d = -np.asarray(mesh.nodes, dtype=np.float64) @ p
    return np.array([int(np.argmin(d))], dtype=np.intp)
